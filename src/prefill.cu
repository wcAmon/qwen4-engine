// 提示的批次前向 (prefill):一次最多 TM 個 token,逐層執行,矩陣乘法全部走 tensor core,精度依官方量化定義:
//   in/out proj 為 MXFP8 (m16n8k32)、專家為 NVFP4 (m16n8k64)、其餘 (HC、共享專家、索引、n-gram) 為 BF16 (m16n8k16)。
// 與解碼路徑共用同一份權重檔與序列狀態 (GDN 狀態、卷積環、KV、索引鍵),結束後可直接接續 main_step。
//
// 記憶體佈局 TX (「fragment 友善」):矩陣 [T][K] 存成 [t/8][k/16][t%8][16]。MMA 的 B fragment (8 tokens × 16 欄)
// 恰為連續 256 bytes,每條 lane 讀連續 8 bytes,shared memory 不會有 bank 衝突。
// MMA 的 k 維可任意重排 (A、B 同步即可),故 8-bit tile 每 lane 的連續 4 欄直接當成一組 BF16 槽位,不必搬動資料。
#include "engine.h"
#include "kern.cuh"
#include "loader.h"
#include <cmath>

namespace q4 {
#ifndef Q4_ROT
#define Q4_ROT 1
#endif
#ifndef Q4_TM
#define Q4_TM 8064      // 7 波 × 48 SM × 24 token:HC 的 block 數剛好整除
#endif
constexpr int TM = Q4_TM, TPAD = TM + 64;          // 每批最多 token 數 (與補齊後的配置量)
#ifndef Q4_HN
#define Q4_HN 3
#endif
constexpr int HN = Q4_HN, HT = HN * 8, HW = 20;   // HC:每 block HT 個 token, 20 warps
constexpr int HSPLIT = 24;                        // token 組數不超過此值時,同一組拆給多個 SM (短提示)
HD int nitem(int T) { return T / 8 + 256; }      // (專家, ≤64 tokens) 工作項上限:T*8/64 + 每專家一個零頭
struct PreB {
  uint16_t *H, *X, *Y, *A, *XS, *Q, *XO; uint8_t *X4, *YE; uint4* X8; uint32_t* S8; uint16_t* XU; float *HNC, *INJ[2], *BA, *YSH, *IDX, *RW, *SG, *CUR; int *RID, *PL, *OFF, *CNT, *FILL; int4* ITEM; uint32_t *MASK, *LST; uint16_t* KEY; int mw; float inv[32];
};
struct PreP { int pos, T, acc, par; };
constexpr size_t SMEM_MAX = 101376;   // sm_121 每 block 的 shared memory 上限
static __constant__ PreB PB;

DEV size_t txi(int t, int K, int cb, int i) { return (size_t)(t >> 3) * K * 8 + cb * 128 + (t & 7) * 16 + i; }
DEV uint32_t pk2(float a, float b) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b)); return r; }   // 兩個 float -> BF16x2 (a 在低半)
DEV uint4 pk8(const float* f) { return make_uint4(pk2(f[0], f[1]), pk2(f[2], f[3]), pk2(f[4], f[5]), pk2(f[6], f[7])); }
DEV void mma16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint2 b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.x), "r"(b.y));
}
// MMA 結果 fragment 的第 e 個值:列 = g + 8*(e>>1),token = 2q + (e&1)
struct Fr { int tid, w, lane, g, q; DEV Fr() { tid = threadIdx.x; w = tid >> 5; lane = tid & 31; g = lane >> 2; q = lane & 3; } DEV int row(int e) const { return g + 8 * (e >> 1); } DEV int tok(int e) const { return 2 * q + (e & 1); } };

// 全域 -> shared 的非同步複製 (不經暫存器);sh_wait 之後才可見
DEV void cpa16(void* d, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((uint32_t)__cvta_generic_to_shared(d)), "l"(g)); }
DEV void cpa16p(void* d, const void* g, uint64_t pol) { asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"((uint32_t)__cvta_generic_to_shared(d)), "l"(g), "l"(pol)); }   // 指定 L2 汰換策略
DEV void sts4u(void* p, uint4 v, uint64_t pol) { asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory"); }
DEV void sh_wait() { asm volatile("cp.async.wait_all;" ::: "memory"); }
DEV void sh_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEV void sh_wait_grp() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }   // 只容許最近 N 組尚未完成
DEV void redb8(uint16_t* p, uint4 v) { asm volatile("red.relaxed.gpu.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"); }   // 8 個 BF16 的原子加
DEV void pfl2(const void* p) { asm volatile("prefetch.global.L2 [%0];" :: "l"(p)); }
DEV uint32_t cmp4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

constexpr float P20 = 1048576.f;
// 權重解碼成 BF16x2 (一次兩個值):位元搬移後即為「真值 × 2^-133 (S8) / 2^-120 (FP8)」的 BF16,再乘上補回指數的尺度。與逐值 FP32 解碼 + 捨入逐位元相同
DEV uint32_t mul2(uint32_t a, uint32_t b) { uint32_t r; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV uint32_t s8s(uint32_t c) { return (c & 255u) * 0x00100010u + ((S8_BASE + (113u << 23)) >> 16) * 0x10001u; }   // S8 尺度 × 2^113 (乘積 = 真值 × 2^-20)
DEV uint32_t f8s(uint32_t c) { return (c & 255u) * 0x00800080u + (120u << 7) * 0x10001u; }                       // MXFP8 尺度 × 2^120
template <bool FP8> DEV void dec8(uint32_t w, uint32_t s, uint32_t& lo, uint32_t& hi) {   // 8-bit tile 的一個 32-bit 字組 (4 欄) -> 兩個 BF16x2
  if constexpr (FP8) { const uint32_t a = __byte_perm(w, 0, 0x1404), b = __byte_perm(w, 0, 0x3424); lo = mul2((a & 0x80008000u) | ((a >> 4) & 0x07F007F0u), s); hi = mul2((b & 0x80008000u) | ((b >> 4) & 0x07F007F0u), s); }
  else { lo = mul2(__byte_perm(w, 0, 0x1100) & 0x807F807Fu, s); hi = mul2(__byte_perm(w, 0, 0x3322) & 0x807F807Fu, s); }
}

// ---------------------------------------------------------------- 詞嵌入 -> H (四路相同)
__global__ void p_embed(const uint16_t* emb, int T, int TP) {   // [T, TP) 為補齊列,清成 0 (各 kernel 以整組 token 計算)
  const Fr f; for (size_t i = (size_t)blockIdx.x * 768 + f.tid; i < (size_t)TP * 256; i += (size_t)gridDim.x * 768) { const int t = i >> 8, h = i & 255, r = h >> 1; const uint4 v = t < T ? *(const uint4*)(emb + (size_t)t * D + h * 8) : make_uint4(0, 0, 0, 0); for (int c = 0; c < HC; c++) *(uint4*)(PB.H + txi(t, HS, r * 4 + c, (h & 1) * 8)) = v; }
}
// 殘差更新 (不做 HC):h += xo * inj
__global__ void p_upd(int T, const float* inj) {
  const Fr f; for (size_t i = (size_t)blockIdx.x * 768 + f.tid; i < (size_t)T * 1024; i += (size_t)gridDim.x * 768) {
    const int t = i >> 10, h = i & 1023, cb = h >> 1, r = cb >> 2, c = cb & 3, o = (h & 1) * 8; uint4* p = (uint4*)(PB.H + txi(t, HS, cb, o)); float v[8], x[8]; ubf(*p, v); ubf(*(const uint4*)(PB.XO + txi(t, D, r, o)), x); const float a = inj[t * 4 + c]; for (int k = 0; k < 8; k++) v[k] = fmaf(x[k], a, v[k]); *p = pk8(v); }
}

// 位置 t 的最終多流 hidden -> GB.hout 第 0 列 (供 head_step 與 MTP)
__global__ void p_hout(int t) { for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < HS; i += gridDim.x * blockDim.x) GB.hout[i] = b2f(PB.H[txi(t, HS, i >> 4, i & 15)]); }

// ---------------------------------------------------------------- Hyper-connection
// 一個 block 完整處理 HT 個 token (down -> 激活 -> up -> 混合),不需跨 SM 歸約。H 要讀兩趟:HT 取小,使所有 SM 在途的 H 留在 L2,第二趟不必重讀 DRAM。
// 每個 token 組都要讀完整的權重,故每個 warp 同時保持 4-8 塊 tile 在途;H/XO 以非同步複製先進 shared memory
struct ShHc {
  struct Dn { uint16_t xs[HN][32][8][16], raw[HN][32][8][16], xo[HN][16][8][16]; float nw[32][16]; };
  struct Up { uint16_t hh[2][HN][8][16], xo[HN][8][16]; float nw[2][16], sg[HN][8][16]; };
  union { Dn d; Up u[HW]; float dp[HW][HN][4][32]; }; uint16_t xu[HN][16][8][16]; float inj[HT][4], ss[4][HT], nc[4][HT];
};
static_assert(sizeof(ShHc) <= SMEM_MAX);
struct T4d { uint4 v[4]; uint32_t s[4]; }; struct T4u { uint4 v[4]; uint2 s[2]; };
// PH = 0:一個 block 做完兩趟。token 組數少於 SM 數時拆成兩個 kernel,同一組由 sp 個 block 分攤:PH = 1 只做 down (依輸出列組拆),PH = 2 只做 up + 混合 (依 hidden 列組拆)。
// KP:PH = 1 時同一列組的 K 維再由 KP 個 warps 分攤 (每 block 只剩少數列組,單一 warp 依序載入 tile 會受限於記憶體延遲)。
// 拆分時各 block 都要讀同一份 H/XO/INJ,所以 H 的更新延到 PH = 2 才寫回 (每列只有一個 block 會碰),新的 INJ 寫到另一塊 (iw)
template <bool UPD, int PH, int KP = 1> __global__ __maxnreg__(96) void p_hc(const HcW W, const float* ir, float* iw, int sp) {
  extern __shared__ __align__(16) char smem[]; ShHc& S = *(ShHc*)smem; const Fr f; const int tb = PH ? blockIdx.x / sp : blockIdx.x, sub = PH ? blockIdx.x % sp : 0, t0 = tb * HT, w = f.w, NT = HW * 32;
  const int rot = Q4_ROT ? tb : 0;   // 所有 token 組讀同一份權重:以不同起點繞行,避免同時擠在少數幾個 L2 slice
  if (UPD) for (int i = f.tid; i < HT; i += NT) *(float4*)S.inj[i] = ld4(ir + (t0 + i) * 4);
  if constexpr (PH != 2) {
  constexpr int NTL = 16 / KP, BT = NTL < 4 ? NTL : 4, NQ = NTL / BT;   // 每段每 warp 的 tile 數、一次載入幾塊、分幾次
  const int wpb = PH ? (DNG + sp - 1) / sp : DNG, part = w % KP, gw = sub * wpb + w / KP; const bool act = w < wpb * KP && gw < DNG; float d[HN][4];
#pragma unroll
  for (int n = 0; n < HN; n++) for (int e = 0; e < 4; e++) d[n][e] = 0.f;
  for (int i = f.tid; i < 4 * HT; i += NT) S.ss[i / HT][i % HT] = 0.f;
  // 第 sg 段:16 個 hidden 列組 × 2 路 (cp) 的 H、更新量與權重 norm
  auto fetch = [&](int sg) { const int cp = sg >> 3, r0 = (sg & 7) * 16;
    for (int i = f.tid; i < HN * 512; i += NT) { const int n = i >> 9, cb = (i >> 4) & 31, r = i & 15; cpa16(&S.d.raw[n][cb][0][r * 8], PB.H + txi(t0 + n * 8, HS, (r0 + (cb >> 1)) * 4 + 2 * cp + (cb & 1), 0) + r * 8); }
    if (UPD) for (int i = f.tid; i < HN * 256; i += NT) { const int n = i >> 8, rr = (i >> 4) & 15, r = i & 15; cpa16(&S.d.xo[n][rr][0][r * 8], PB.XO + txi(t0 + n * 8, D, r0 + rr, 0) + r * 8); }
    for (int i = f.tid; i < 128; i += NT) { const int cb = i >> 2; cpa16(&S.d.nw[cb][(i & 3) * 4], W.nw + ((r0 + (cb >> 1)) * 4 + 2 * cp + (cb & 1)) * 16 + (i & 3) * 4); } };
  auto tiles = [&](int sg, int q) { T4d t;
#pragma unroll
    for (int k = 0; k < BT; k++) { const size_t ti = ((size_t)((sg & 7) * 16 + (q * BT + k) * KP + part) * 2 + (sg >> 3)) * DNG + gw; t.v[k] = *(const uint4*)(W.dn + ti * 32 + f.lane); t.s[k] = W.dns[ti * 8 + f.g]; } return t; };
  auto sgo = [&](int k) { return ((k >> 3 ^ (rot >> 3)) & 1) * 8 + ((k + rot) & 7); };
  fetch(sgo(0)); T4d cur; if (act) cur = tiles(sgo(0), 0);
#pragma unroll 1
  for (int ci = 0; ci < 2; ci++) {
    const int cp = sgo(ci * 8) >> 3; float acc[2][HN][4];
#pragma unroll
    for (int a = 0; a < 2; a++) for (int n = 0; n < HN; n++) for (int e = 0; e < 4; e++) acc[a][n][e] = 0.f;
#pragma unroll 1
    for (int ki = 0; ki < 8; ki++) {
      const int si = ci * 8 + ki, sg = sgo(si), kc = sg & 7, sn = sgo(min(si + 1, 15)); sh_wait(); __syncthreads();
#pragma unroll 1
      for (int i = f.tid; i < HN * 512; i += NT) {
        const int n = i >> 9, cb = (i >> 4) & 31, tt = (i >> 1) & 7, o = (i & 1) * 8, c = 2 * cp + (cb & 1), t = n * 8 + tt; float v[8]; ubf(*(const uint4*)&S.d.raw[n][cb][tt][o], v);
        if constexpr (UPD) { float x[8]; ubf(*(const uint4*)&S.d.xo[n][cb >> 1][tt][o], x); const float a = S.inj[t][c];
#pragma unroll
          for (int q = 0; q < 8; q++) v[q] = fmaf(x[q], a, v[q]);
          if (!PH) *(uint4*)(PB.H + txi(t0 + t, HS, (kc * 16 + (cb >> 1)) * 4 + c, o)) = pk8(v); }
        const float4 na = ld4(&S.d.nw[cb][o]), nb = ld4(&S.d.nw[cb][o + 4]); const float N[8] = {na.x, na.y, na.z, na.w, nb.x, nb.y, nb.z, nb.w}; float s = 0;
#pragma unroll
        for (int q = 0; q < 8; q++) { s = fmaf(v[q], v[q], s); v[q] *= N[q]; }
        atomicAdd(&S.ss[c][t], s); *(uint4*)&S.d.xs[n][cb][tt][o] = pk8(v);
      }
      __syncthreads(); if (si < 15) fetch(sn);
      if (act)
#pragma unroll 1
        for (int q = 0; q < NQ; q++) {
          const T4d tl = cur; cur = q < NQ - 1 ? tiles(sg, q + 1) : tiles(sn, 0);
#pragma unroll
          for (int k = 0; k < BT; k++) { const uint4 v = tl.v[k]; const uint32_t sc = tl.s[k]; const int rr = (q * BT + k) * KP + part; uint32_t a[8];
            dec8<false>(v.x, s8s(sc), a[0], a[2]); dec8<false>(v.y, s8s(sc >> 8), a[1], a[3]); dec8<false>(v.z, s8s(sc >> 16), a[4], a[6]); dec8<false>(v.w, s8s(sc >> 24), a[5], a[7]);
#pragma unroll
            for (int n = 0; n < HN; n++) { mma16(acc[0][n], a[0], a[1], a[2], a[3], *(const uint2*)&S.d.xs[n][rr * 2][f.g][4 * f.q]); mma16(acc[1][n], a[4], a[5], a[6], a[7], *(const uint2*)&S.d.xs[n][rr * 2 + 1][f.g][4 * f.q]); } }
        }
    }
    __syncthreads();
    if (f.tid < 2 * HT) { const int c = 2 * cp + f.tid / HT, t = f.tid % HT; S.nc[c][t] = rsqrtf(S.ss[c][t] * (1.f / D) + EPS); }
    __syncthreads();
#pragma unroll
    for (int n = 0; n < HN; n++) for (int e = 0; e < 4; e++) { const int t = n * 8 + f.tok(e); d[n][e] += acc[0][n][e] * S.nc[2 * cp][t] + acc[1][n][e] * S.nc[2 * cp + 1][t]; }
  }
  if constexpr (KP > 1) {
    __syncthreads(); if (act) for (int n = 0; n < HN; n++) for (int e = 0; e < 4; e++) S.dp[w][n][e][f.lane] = d[n][e];
    __syncthreads(); if (act && !part) for (int n = 0; n < HN; n++) for (int e = 0; e < 4; e++) for (int k = 1; k < KP; k++) d[n][e] += S.dp[w + k][n][e][f.lane];
  }
  if (act && !part)
#pragma unroll
    for (int n = 0; n < HN; n++) for (int e = 0; e < 4; e++) { const int row = gw * 16 + f.row(e), t = f.tok(e); const float v = d[n][e] * (P20 * 0.25f);
      if (row < 256) (PH ? PB.XU + (size_t)(tb * HN + n) * 2048 : &S.xu[n][0][0][0])[gw * 128 + t * 16 + f.row(e)] = f2b(silu(v)); else if (row < 260) iw[(t0 + n * 8 + t) * 4 + row - 256] = 2.f * sigm(v); }
  if (PH) { if (sub == 0 && f.tid < 4 * HT) PB.HNC[(t0 + f.tid % HT) * 4 + f.tid / HT] = S.nc[f.tid / HT][f.tid % HT]; return; }
  }
  if constexpr (PH == 2) { for (int i = f.tid; i < HN * 256; i += NT) cpa16(&S.xu[0][0][0][0] + i * 8, PB.XU + ((size_t)tb * HN * 256 + i) * 8); for (int i = f.tid; i < 4 * HT; i += NT) S.nc[i / HT][i % HT] = PB.HNC[(t0 + i % HT) * 4 + i / HT]; sh_wait(); }
  __syncthreads();
  // up 投影 + 混合:每 warp 一個 hidden 列組。MMA 結果先轉置到 shared memory,混合與讀寫 H/X 都用 16-byte 向量
  ShHc::Up& U = S.u[w]; constexpr int NV = (HN * 16 + 31) / 32; const int rb = PH ? (RG + sp - 1) / sp : RG, r1 = min(RG, (sub + 1) * rb);
  auto fu = [&](int r, int c) { for (int i = f.lane; i < HN * 16; i += 32) cpa16(&U.hh[c & 1][0][0][i * 8], PB.H + txi(t0 + (i >> 4) * 8, HS, r * 4 + c, 0) + (i & 15) * 8); if (PH == 2 && UPD && c == 0) for (int i = f.lane; i < HN * 16; i += 32) cpa16(&U.xo[0][0][i * 8], PB.XO + txi(t0 + (i >> 4) * 8, D, r, 0) + (i & 15) * 8); if (f.lane < 4) cpa16(&U.nw[c & 1][f.lane * 4], W.nw + (r * 4 + c) * 16 + f.lane * 4); };
  auto tu = [&](int r, int q) { T4u t; const size_t rc = r * 4 + (q >> 1);
#pragma unroll
    for (int k = 0; k < 4; k++) t.v[k] = *(const uint4*)(W.up + (rc * 8 + (q & 1) * 4 + k) * 32 + f.lane);
#pragma unroll
    for (int k = 0; k < 2; k++) t.s[k] = W.ups[(rc * 2 + k) * 8 + f.g]; return t; };
  auto ro = [&](int k) { return (k + rot * 8) & (RG - 1); }; if (sub * rb + w >= r1) return; T4u cu = tu(ro(sub * rb + w), 0);
#pragma unroll 1
  for (int ri = sub * rb + w; ri < r1; ri += HW) {
    const int r = ro(ri);
    float xa[NV][8]; fu(r, 0); sh_commit();
#pragma unroll
    for (int v = 0; v < NV; v++) for (int k = 0; k < 8; k++) xa[v][k] = 0.f;
#pragma unroll 1
    for (int c = 0; c < HC; c++) {
      if (c < 3) fu(r, c + 1); sh_commit(); float acc[HN][4];
#pragma unroll
      for (int n = 0; n < HN; n++) for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
#pragma unroll 1
      for (int q = 0; q < 2; q++) {
        const T4u tl = cu; const int nq = c * 2 + q + 1; cu = nq < 8 ? tu(r, nq) : tu(ro(ri + HW < r1 ? ri + HW : ri), 0);
#pragma unroll
        for (int k = 0; k < 4; k++) { const int kt = q * 4 + k, j = 8 * (kt >> 1); const uint4 v = tl.v[k]; const uint32_t s0 = s8s(tl.s[kt & 1].x >> j), s1 = s8s(tl.s[kt & 1].y >> j); uint32_t a[8];
          dec8<false>(v.x, s0, a[0], a[2]); dec8<false>(v.y, s1, a[1], a[3]); dec8<false>(v.z, s0, a[4], a[6]); dec8<false>(v.w, s1, a[5], a[7]);
#pragma unroll
          for (int n = 0; n < HN; n++) { mma16(acc[n], a[0], a[1], a[2], a[3], *(const uint2*)&S.xu[n][kt * 2][f.g][4 * f.q]); mma16(acc[n], a[4], a[5], a[6], a[7], *(const uint2*)&S.xu[n][kt * 2 + 1][f.g][4 * f.q]); } }
      }
#pragma unroll
      for (int n = 0; n < HN; n++) for (int e = 0; e < 4; e++) U.sg[n][f.tok(e)][f.row(e)] = sigm(acc[n][e] * P20);
      sh_wait_grp<1>(); __syncwarp();
#pragma unroll
      for (int v = 0; v < NV; v++) { const int i = f.lane + 32 * v; if (i >= HN * 16) break; const int n = i >> 4, tt = (i >> 1) & 7, o = (i & 1) * 8; float h[8]; ubf(*(const uint4*)&U.hh[c & 1][n][tt][o], h);
        if constexpr (PH == 2 && UPD) { float x[8]; ubf(*(const uint4*)&U.xo[n][tt][o], x); const float a = S.inj[n * 8 + tt][c]; for (int q = 0; q < 8; q++) h[q] = fmaf(x[q], a, h[q]); const uint4 pk = pk8(h); *(uint4*)(PB.H + txi(t0 + n * 8 + tt, HS, r * 4 + c, o)) = pk; ubf(pk, h); }
        const float4 sa = ld4(&U.sg[n][tt][o]), sb = ld4(&U.sg[n][tt][o + 4]), na = ld4(&U.nw[c & 1][o]), nb = ld4(&U.nw[c & 1][o + 4]); const float nc = S.nc[c][n * 8 + tt] * 0.25f;
        xa[v][0] += sa.x * h[0] * (na.x * nc); xa[v][1] += sa.y * h[1] * (na.y * nc); xa[v][2] += sa.z * h[2] * (na.z * nc); xa[v][3] += sa.w * h[3] * (na.w * nc); xa[v][4] += sb.x * h[4] * (nb.x * nc); xa[v][5] += sb.y * h[5] * (nb.y * nc); xa[v][6] += sb.z * h[6] * (nb.z * nc); xa[v][7] += sb.w * h[7] * (nb.w * nc); }
      __syncwarp();
    }
#pragma unroll
    for (int v = 0; v < NV; v++) { const int i = f.lane + 32 * v; if (i >= HN * 16) break; *(uint4*)(PB.X + txi(t0 + (i >> 4) * 8, D, r, 0) + (i & 15) * 8) = pk8(xa[v]); }
  }
}

// ---------------------------------------------------------------- 通用 GEMM:Y[T][G*16] = X[T][K] · W^T;一個 block = 64 tokens × gb 個列組 (每 warp 一組)
// block 順序:同一段權重先給所有 token 組用完再換下一段,權重只需從 DRAM 讀一次。X 每 256 欄一塊,雙緩衝非同步載入
enum { F_FP8 = 0, F_S8, F_BF };
struct GemP { const uint4* w; const void* sc; const uint16_t* x; void* y; int G, gb, nt; };   // nt: token 組數
// KS > 1:列組少時 (小批次) 每組的 K 維由 KS 個 warps 分攤,最後歸約;否則單一 warp 依序載入 tile 會受限於記憶體延遲
template <int F, bool BF, int KT, int PN, int KS> __global__ __maxnreg__(80) void p_gemm(const GemP P) {
  extern __shared__ __align__(16) char smem[]; uint16_t* xs = (uint16_t*)smem; const Fr f; const int g = blockIdx.x / P.nt * P.gb + f.w / KS, part = f.w % KS, tg = blockIdx.x % P.nt * 8; const bool act = f.w < P.gb * KS && g < P.G;
  constexpr int TC = F == F_BF ? 16 : 8; constexpr int KCB = KT * (F == F_BF ? 1 : 2), Wd = KT / PN / 16 ? KT / PN / 16 : 1; float acc[8][4];
#pragma unroll
  for (int n = 0; n < 8; n++) for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
  auto fetch = [&](int c, int b) { for (int i = f.tid; i < 8 * 256; i += blockDim.x) { const int n = i >> 8, cb = (i >> 4) & 15, r = i & 15; cpa16(&xs[(b * 8 + n) * 2048 + cb * 128 + r * 8], P.x + (size_t)(tg + n) * KCB * 128 + (c * 16 + cb) * 128 + r * 8); } };
  struct Tl { uint4 v; uint32_t a, b; };
  auto tile = [&](int kt) { Tl r; r.v = *(const uint4*)(P.w + ((size_t)kt * P.G + g) * 32 + f.lane); r.a = r.b = 0;
    if constexpr (F == F_FP8) { const int part = kt % PN, t4 = kt / PN >> 2; const uint32_t* sp = (const uint32_t*)P.sc + (((size_t)part * P.G + g) * 32 + f.g * 4 + t4 / Wd) * 2 * Wd + t4 % Wd; r.a = sp[0]; r.b = sp[Wd]; }
    if constexpr (F == F_S8) { const uint2 z = ((const uint2*)P.sc)[((size_t)(kt % PN) * P.G + g) * 8 + f.g]; r.a = z.x; r.b = z.y; } return r; };
  constexpr int NC = KT / TC; const int rot = Q4_ROT ? blockIdx.x : 0; auto co = [&](int k) { return (k + rot) & (NC - 1); };   // 共用同一段權重的 block 以不同起點繞行
  Tl nx; if (act) nx = tile(co(0) * TC + part); fetch(co(0), 0);
#pragma unroll 1
  for (int ci = 0; ci < NC; ci++) {
    const int k0 = co(ci) * TC, kn = co(min(ci + 1, NC - 1)) * TC; sh_wait(); __syncthreads(); if (ci + 1 < NC) fetch(kn / TC, ~ci & 1); const uint16_t* xb = &xs[(ci & 1) * 16384];
    if (act)
#pragma unroll 1
      for (int c = part; c < TC; c += KS) {
        const int kt = k0 + c; const Tl u = nx; nx = tile(c + KS < TC ? kt + KS : kn + part); const uint4 v = u.v;
        if constexpr (F == F_BF) {
#pragma unroll
          for (int n = 0; n < 8; n++) { const uint16_t* b = &xb[n * 2048 + c * 128 + f.g * 16]; mma16(acc[n], v.x, v.y, v.z, v.w, make_uint2(*(const uint32_t*)(b + 2 * f.q), *(const uint32_t*)(b + 8 + 2 * f.q))); }
        } else {
          const int j = 8 * (kt / PN & 3); const uint32_t s0 = F == F_FP8 ? f8s(u.a >> j) : s8s(u.a >> j), s1 = F == F_FP8 ? f8s(u.b >> j) : s8s(u.b >> j); uint32_t a[8];
          dec8<F == F_FP8>(v.x, s0, a[0], a[2]); dec8<F == F_FP8>(v.y, s1, a[1], a[3]); dec8<F == F_FP8>(v.z, s0, a[4], a[6]); dec8<F == F_FP8>(v.w, s1, a[5], a[7]);
#pragma unroll
          for (int n = 0; n < 8; n++) { const uint16_t* b = &xb[n * 2048 + c * 256 + f.g * 16 + 4 * f.q]; mma16(acc[n], a[0], a[1], a[2], a[3], *(const uint2*)b); mma16(acc[n], a[4], a[5], a[6], a[7], *(const uint2*)(b + 128)); }
        }
      }
  }
  // 輸出:先在 shared memory 轉置成連續向量 (零散的 2/4-byte 全域寫入很慢)
  __syncthreads();
  if constexpr (KS > 1) {   // 每 warp 4 KB,最多 16 個 warps
    float* d = (float*)smem + f.w * 1024;
    if (act)
#pragma unroll
      for (int n = 0; n < 8; n++) for (int e = 0; e < 4; e++) d[(n * 4 + e) * 32 + f.lane] = acc[n][e];
    __syncthreads();
    if (act && !part)
#pragma unroll
      for (int n = 0; n < 8; n++) for (int e = 0; e < 4; e++) for (int k = 1; k < KS; k++) acc[n][e] += d[k * 1024 + (n * 4 + e) * 32 + f.lane];
    __syncthreads();
  }
  if (!act || part) return; const float sc = F == F_S8 ? P20 : 1.f;
  if constexpr (BF) { uint16_t* o = xs + f.w * 1024;
#pragma unroll
    for (int n = 0; n < 8; n++) for (int e = 0; e < 4; e++) o[n * 128 + f.tok(e) * 16 + f.row(e)] = f2b(acc[n][e] * sc);
    __syncwarp();
#pragma unroll
    for (int k = 0; k < 4; k++) { const int i = k * 32 + f.lane; *(uint4*)((uint16_t*)P.y + ((size_t)(tg + (i >> 4)) * P.G + g) * 128 + (i & 15) * 8) = *(const uint4*)(o + i * 8); }
  } else { float* o = (float*)smem + f.w * 512;
#pragma unroll
    for (int h = 0; h < 2; h++) {
#pragma unroll
      for (int n = 0; n < 4; n++) for (int e = 0; e < 4; e++) o[n * 128 + f.tok(e) * 16 + f.row(e)] = acc[h * 4 + n][e] * sc;
      __syncwarp();
#pragma unroll
      for (int k = 0; k < 4; k++) { const int i = k * 32 + f.lane; st4((float*)P.y + ((size_t)(tg + h * 4 + (i >> 5)) * P.G + g) * 128 + (i & 31) * 4, ld4(o + i * 4)); }
      __syncwarp(); }
  }
}

// ---------------------------------------------------------------- MXFP8 GEMM (in_proj / out_proj)
// 這些層的權重與輸入激活在 checkpoint 的定義裡都是 MXFP8 (每 32 維共用一個 2 的冪次尺度),剛好對應硬體的區塊尺度 MMA:權重 tile 不必解碼、直接當 A fragment,尺度由 MMA 套用。
// 激活:[8-token 組][tile = 32 維][token][32 bytes],每個 token 內依 (q, 半) 重排,B fragment 一次 8-byte 載入;尺度:[8-token 組][8 個 tile][token][2 個字組,各 4 個 tile]
template <int H, int J> DEV void mma_mx8(float* d, const uint4& a, uint2 b, uint32_t sa, uint32_t sb) {   // sa: q=2H 供列 g、q=2H+1 供列 g+8;sb: q=H 供欄 g;取第 J 個 byte
  asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12, %13}, %11, {%12, %13};" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(sa), "r"(sb), "n"(J), "n"(H));
}
DEV uint32_t cv8(float a, float b, float c, float d) { uint16_t l, h; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(l) : "f"(b), "f"(a)); asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h) : "f"(d), "f"(c)); return l | (uint32_t)h << 16; }
__global__ void p_q8(const uint16_t* X, uint4* O, uint32_t* SC, int K, int T8) {   // BF16 -> MXFP8。每 warp 一個 8-token 組 × 256 維;lane = (token, tile 對)
  const Fr f; const int nc = K >> 8;
#pragma unroll 1
  for (int i = blockIdx.x * 24 + f.w; i < T8 * nc; i += gridDim.x * 24) {
    const int tg = i / nc, c = i % nc; uint32_t e = 0;
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int tl = f.q * 2 + j; const uint16_t* x = X + ((size_t)tg * K + (c * 256 + tl * 32)) * 8 + f.g * 16; float v[32], m = 0; ubf(*(const uint4*)x, v); ubf(*(const uint4*)(x + 8), v + 8); ubf(*(const uint4*)(x + 128), v + 16); ubf(*(const uint4*)(x + 136), v + 24);
#pragma unroll
      for (int k = 0; k < 32; k++) m = fmaxf(m, fabsf(v[k]));
      uint16_t u; asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %1;" : "=h"(u) : "f"(m * (1.f / 448.f))); const uint32_t ex = u & 255u; e |= ex << (8 * j); const float is = asf((254u - ex) << 23);
      uint32_t w[8];
#pragma unroll
      for (int k = 0; k < 8; k++) { const int d = (k >> 1) * 4 + (k & 1) * 16; w[k] = cv8(v[d] * is, v[d + 1] * is, v[d + 2] * is, v[d + 3] * is); }
      uint4* o = O + ((size_t)tg * (K >> 5) + c * 8 + tl) * 16 + f.g * 2; o[0] = make_uint4(w[0], w[1], w[2], w[3]); o[1] = make_uint4(w[4], w[5], w[6], w[7]);
    }
    const uint32_t e2 = __shfl_xor_sync(~0u, e, 1); if (!(f.q & 1)) SC[((size_t)tg * nc + c) * 16 + f.g * 2 + (f.q >> 1)] = e | e2 << 16;
  }
}
// 權重尺度重排成 [256 欄][列組][lane]:lane (g,q) 持有列 g+8*(q&1)、第 q>>1 半的 4 個 tile
template <int KT, int PN> __global__ void p_ws(const uint32_t* sc, uint32_t* o, int G) {
  const Fr f; constexpr int Wd = KT / PN / 16;
  for (int i = blockIdx.x * 24 + f.w; i < KT / 8 * G; i += gridDim.x * 24) { const int c = i / G, g = i % G; uint32_t r = 0; for (int j = 0; j < 4; j++) { const int kt = c * 8 + (f.q >> 1) * 4 + j, part = kt % PN, k = kt / PN, t4 = k >> 2; r |= (sc[(((size_t)part * G + g) * 32 + f.g * 4 + t4 / Wd) * 2 * Wd + t4 % Wd + Wd * (f.q & 1)] >> (8 * (k & 3)) & 255u) << (8 * j); } o[(size_t)i * 32 + f.lane] = r; }
}
struct Gem8 { const uint4* w; const uint32_t* sc; const uint4* x; const uint32_t* xs; uint16_t* y; int G, gb, nt, t8; bool tf; };   // gb: 每 block 的列組數;nt: 128-token 組數;t8: 8-token 組總數;tf: token 優先 (權重能整份留在 L2 時)
// 每 SM 同時放兩個 block (各 8 warps):一個在取資料、收尾或等 barrier 時,另一個可以用 MMA。X 每次載入 4 個 tile (128 維),雙緩衝
constexpr int G8W = 8;
struct ShG8 { union { struct { uint2 x[2][16][4][8][4]; uint32_t s[2][16][16]; }; uint16_t o[G8W][2048]; }; };   // x: [緩衝][8-token 組][tile][token][q]
template <int KT, int NG> __global__ __maxnreg__(128) void p_gemm8(const Gem8 P) {
  extern __shared__ __align__(16) char smem[]; ShG8& S = *(ShG8*)smem; const Fr f; constexpr int NC = KT / 8; const int nr = gridDim.x / P.nt, br = P.tf ? blockIdx.x % nr : blockIdx.x / P.nt, bt = P.tf ? blockIdx.x / nr : blockIdx.x % P.nt;
  const int g = br * P.gb + f.w, tg = bt * NG, ng = min(NG, P.t8 - tg); const bool act = f.w < P.gb && g < P.G; float acc[NG][4];
#pragma unroll
  for (int n = 0; n < NG; n++) for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
  const int rot = blockIdx.x >> 1; auto co = [&](int c) { return (min(c, NC - 1) + rot) & (NC - 1); };   // 共用同一段權重的 block 以不同起點繞行
  auto fetch = [&](int h) { if (h >= 2 * NC) return; const int c = co(h >> 1), H = h & 1, b = h & 1;   // 第 h 個半段 (4 tiles);尺度隨前半段一次取齊
    for (int i = f.tid; i < ng * 64; i += blockDim.x) cpa16((uint4*)S.x[b] + i, P.x + (size_t)(tg + (i >> 6)) * KT * 16 + c * 128 + H * 64 + (i & 63));
    if (!H) for (int i = f.tid; i < ng * 4; i += blockDim.x) cpa16((uint4*)S.s[(h >> 1) & 1] + i, P.xs + ((size_t)(tg + (i >> 2)) * NC + c) * 16 + (i & 3) * 4); };
  auto tile = [&](int p) { p = min(p, KT - 1); return *(const uint4*)(P.w + ((size_t)(co(p >> 3) * 8 + (p & 7)) * P.G + g) * 32 + f.lane); }; auto wsc = [&](int c) { return P.sc[((size_t)co(c) * P.G + g) * 32 + f.lane]; };
  uint4 n1, n2; uint32_t ns = 0; if (act) { n1 = tile(0); n2 = tile(1); ns = wsc(0); } fetch(0);
#pragma unroll 1
  for (int c = 0; c < NC; c++) {
    uint32_t sa = 0, sb[NG];
    auto half = [&]<int H>() {
      sh_wait(); __syncthreads(); fetch(2 * c + H + 1); if (!act) return;
      if (H == 0) { sa = ns; ns = wsc(c + 1);
#pragma unroll
        for (int n = 0; n < NG; n++) sb[n] = S.s[c & 1][n][f.g * 2 + (f.q & 1)]; }
      auto step = [&]<int J>() { const uint4 a = n1; n1 = n2; n2 = tile(c * 8 + H * 4 + J + 2);
#pragma unroll
        for (int n = 0; n < NG; n++) mma_mx8<H, J>(acc[n], a, S.x[H][n][J][f.g][f.q], sa, sb[n]); };
      step.template operator()<0>(); step.template operator()<1>(); step.template operator()<2>(); step.template operator()<3>(); };
    half.template operator()<0>(); half.template operator()<1>();
  }
  __syncthreads(); if (!act) return; uint16_t* o = S.o[f.w]; const uint64_t pol = polf();   // 輸出標為優先汰換,L2 留給 X
#pragma unroll
  for (int n = 0; n < NG; n++) for (int e = 0; e < 4; e++) o[n * 128 + f.tok(e) * 16 + f.row(e)] = f2b(acc[n][e]);
  __syncwarp();
#pragma unroll
  for (int k = 0; k < NG / 2; k++) { const int i = k * 32 + f.lane; if ((i >> 4) < ng) sts4u(P.y + ((size_t)(tg + (i >> 4)) * P.G + g) * 128 + (i & 15) * 8, *(const uint4*)(o + i * 8), pol); }
}

// ---------------------------------------------------------------- Gated DeltaNet 的時間遞迴 (分塊,全部走 tensor core)
// 每 block 一個 value head (狀態 S: 128 key 維 × 128 value 維),每批 32 個 token。批內的循序相依寫成三角系統 (E_ts = prod gamma_{s+1..t}, G = 前綴積):
//   R = beta V - beta G·(K S),  (I + N) D = R,  N = beta E (K K^T) 嚴格下三角;  O = G·(Q S) + U D,  U = E (Q K^T);  S <- g S + sum_s E_{31,s} k_s d_s
// N、U 只依賴 k、q、gamma、beta。解 D 時以 8 個 token 為一塊前代 (對角塊的逆只需 8×8)。
// warps 0-7:各持 16 個 value 維的 S (FP32,常駐暫存器),逐批推進;warps 8-11:提前一批備妥 k/q/v/z、N、U
HD int gdn_phys(int kind, int idx) { if (kind == 1) return idx; const int s = kind == 2 ? idx % NSM : idx < 64 ? idx >> 2 : 16 + (idx - 64) / 6; return s + NSM * (kind == 2 ? gdn_nv(s) + idx / NSM : 2 * gdn_nv(s) + (idx < 64 ? idx & 3 : (idx - 64) % 6)); }
struct ShScan {
  struct Buf { uint16_t k[4][8][8][16], q[4][8][8][16], kt[8][2][2][8][16], v[8][4][8][16], z[8][4][8][16], li[4][2][8][16], u[4][2][8][16]; float be[32], g1[32], tl[32]; } b[2];   // kt: k 的轉置;li: 前代用的係數塊
  float n[32][32], qk[32][32], lg[32], bt[32], c[32], su[32][8], gt[2];
};
static_assert(sizeof(ShScan) <= SMEM_MAX); constexpr int SCW = 12;
DEV void pbar() { asm volatile("bar.sync 1, 128;" ::: "memory"); }   // 4 個生產者 warps
DEV void cbar() { asm volatile("bar.sync 2, 256;" ::: "memory"); }   // 8 個計算 warps
DEV void scan_prod(const LayerW& L, const PreP& P, ShScan& S, const Fr& f, int vh, int nb) {
  constexpr int GI = GINP_G * 16; const int pw = f.w - 8, m = pw & 1, i = f.lane >> 1, h = f.lane & 1, kh = vh >> 1; const bool kq = pw < 2, lo = i < 8, isz = !kq && !lo;   // 每 lane 8 維 × 16 tokens。kq: lo=k 否則 q;其餘: lo=v 否則 z
  const int g = kq ? gdn_phys(0, (lo ? 128 : 0) + kh * 8 + (i & 7)) : gdn_phys(lo ? 1 : 2, vh * 8 + (i & 7)); float cw[8][4], nw[8];
#pragma unroll
  for (int d = 0; d < 8; d++) { const float4 c = L.conv[g * 16 + h * 8 + d]; cw[d][0] = isz ? 0.f : c.x; cw[d][1] = isz ? 0.f : c.y; cw[d][2] = isz ? 0.f : c.z; cw[d][3] = isz ? 1.f : c.w; nw[d] = L.cst[64 + (i & 7) * 16 + h * 8 + d]; }
  const float ca = L.cst[vh] * 1.4426950408889634f, cb = L.cst[32 + vh];
#pragma unroll 1
  for (int b = 0; b < nb; b++) {
    ShScan::Buf& B = S.b[b & 1]; const int t0 = b * 32 + m * 16, tb = t0 + (f.lane & 15); uint4 raw[19], pk[16];
#pragma unroll
    for (int x = 0; x < 19; x++) raw[x] = *(const uint4*)(PB.A + txi(t0 - 3 + x, GI, g, h * 8));   // 19 筆同時在途 (含前 3 個 token 的卷積歷史)
    const float lb = PB.BA[txi(tb, 64, vh >> 4, vh & 15)], la = PB.BA[txi(tb, 64, 2 + (vh >> 4), vh & 15)];
    if (b + 1 < nb) { pfl2(PB.A + txi(t0 + 32, GI, g, 0) + h * 64); pfl2(PB.A + txi(t0 + 40, GI, g, 0) + h * 64); }   // 下一批先進 L2
    float win[4][8]; ubf(raw[0], win[0]); ubf(raw[1], win[1]); ubf(raw[2], win[2]);
    uint16_t* dst = kq ? (lo ? &B.k[2 * m][i & 7][0][h * 8] : &B.q[2 * m][i & 7][0][h * 8]) : (lo ? &B.v[i & 7][2 * m][0][h * 8] : &B.z[i & 7][2 * m][0][h * 8]); const int sn = kq ? 1024 : 128;
#pragma unroll
    for (int x = 0; x < 16; x++) {
      ubf(raw[x + 3], win[(x + 3) & 3]); float o[8], ss = 0;
#pragma unroll
      for (int d = 0; d < 8; d++) { const float v = cw[d][0] * win[x & 3][d] + cw[d][1] * win[(x + 1) & 3][d] + cw[d][2] * win[(x + 2) & 3][d] + cw[d][3] * win[(x + 3) & 3][d]; o[d] = sigm(v) * (isz ? nw[d] : v); ss = fmaf(o[d], o[d], ss); }
      if (kq) { ss += sxr(ss, 1); ss += sxr(ss, 2); ss += sxr(ss, 4); ss += sxr(ss, 8); ss = rsqrtf(ss + EPS) * (lo ? 1.f : 0.08838834764831845f);
#pragma unroll
        for (int d = 0; d < 8; d++) o[d] *= ss; }
      pk[x] = pk8(o); *(uint4*)(dst + (x >> 3) * sn + (x & 7) * 16) = pk[x];
    }
    if (kq && lo)
#pragma unroll
      for (int d = 0; d < 8; d++) { uint32_t y[8];   // 轉置:每個 key 維連續放 16 個 token
#pragma unroll
        for (int x = 0; x < 8; x++) y[x] = __byte_perm(cmp4(pk[2 * x], d >> 1), cmp4(pk[2 * x + 1], d >> 1), d & 1 ? 0x7632 : 0x5410);
        uint16_t* p = B.kt[i][(d >> 1) & 1][m][((h * 8 + d) >> 2) * 2 + (d & 1)]; *(uint4*)p = make_uint4(y[0], y[1], y[2], y[3]); *(uint4*)(p + 8) = make_uint4(y[4], y[5], y[6], y[7]); }
    if (!kq && f.lane < 16) { const bool ok = tb < P.T; S.lg[tb & 31] = ok ? ca * softplus(la + cb) : 0.f; S.bt[tb & 31] = ok ? sigm(lb) : 0.f; }   // log2(gamma), beta
    pbar();
    if (pw < 3) {   // Gram 矩陣 (只需下三角)
      auto gram = [&](const uint16_t (*A)[8][8][16], int mm, int nn, float (*out)[32]) { float acc[4][4];
#pragma unroll
        for (int n = 0; n < 4; n++) for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
#pragma unroll
        for (int kt = 0; kt < 8; kt++) { const uint2 a = *(const uint2*)&A[2 * mm][kt][f.g][4 * f.q], c = *(const uint2*)&A[2 * mm + 1][kt][f.g][4 * f.q];
#pragma unroll
          for (int n = 0; n < 4; n++) if (n < nn) mma16(acc[n], a.x, c.x, a.y, c.y, *(const uint2*)&B.k[n][kt][f.g][4 * f.q]); }
#pragma unroll
        for (int n = 0; n < 4; n++) if (n < nn) for (int e = 0; e < 4; e++) out[mm * 16 + f.row(e)][n * 8 + f.tok(e)] = acc[n][e]; };
      if (pw == 0) { gram(B.k, 0, 2, S.n); gram(B.q, 0, 2, S.qk); } else gram(pw == 1 ? B.k : B.q, 1, 4, pw == 1 ? S.n : S.qk);
    } else {   // log2(gamma) 的前綴和 C:E_ts = 2^(C_t - C_s)
      float c = S.lg[f.lane];
#pragma unroll
      for (int k = 1; k < 32; k <<= 1) { const float u = __shfl_up_sync(~0u, c, k); if (f.lane >= k) c += u; }
      const float ce = __shfl_sync(~0u, c, 31); S.c[f.lane] = c; B.be[f.lane] = S.bt[f.lane]; B.g1[f.lane] = exp2f(c); B.tl[f.lane] = exp2f(ce - c); if (f.lane == 0) S.gt[b & 1] = exp2f(ce);
    }
    pbar();
    { const int s = f.lane; const float cs = S.c[s];   // 每個 warp 8 列 t:N (FP32) 與 U、前代的非對角塊 (BF16)
#pragma unroll
      for (int k = 0; k < 8; k++) { const int t = pw * 8 + k; const float e = exp2f(S.c[t] - cs), n = s < t ? S.bt[t] * S.n[t][s] * e : 0.f, u = s <= t ? S.qk[t][s] * e : 0.f; S.n[t][s] = n; B.u[pw][s >> 4][k][s & 15] = f2b(u); if (pw >= 2 && s < 16) B.li[pw][0][k][s] = f2b(-n); } }
    pbar();
    if (pw < 2) {   // 8×8 前代。warp 0: 四個對角塊的逆;warp 1: L11^-1 N10 與 L33^-1 N32
      const int c = f.lane & 7, bk = pw ? (f.lane >> 3) * 2 + 1 : f.lane >> 3; float X[8]; if (pw == 0 || f.lane < 16) {
#pragma unroll
        for (int t = 0; t < 8; t++) { const float* nr = &S.n[bk * 8 + t][bk * 8]; float a = pw ? S.n[bk * 8 + t][bk * 8 - 8 + c] : (t == c ? 1.f : 0.f);
#pragma unroll
          for (int k = 0; k < t; k += 4) { const float4 n = ld4(nr + k); a = fmaf(-n.x, X[k], a); if (k + 1 < t) a = fmaf(-n.y, X[k + 1], a); if (k + 2 < t) a = fmaf(-n.z, X[k + 2], a); if (k + 3 < t) a = fmaf(-n.w, X[k + 3], a); }
          X[t] = a; uint16_t* p = B.li[bk][bk >> 1][t]; if (pw) p[c] = f2b(-a); else { p[(bk & 1) * 8 + c] = f2b(t > c ? a : 0.f); if (!(bk & 1)) p[8 + c] = 0; } } }
    }
    __syncthreads();
  }
  __syncthreads();
}
DEV void fragA(const float (*r)[4], int n, uint32_t* a) { a[0] = pk2(r[n][0], r[n][1]); a[1] = pk2(r[n][2], r[n][3]); }   // 結果 fragment (value 維 × 8 token) -> 下一個 MMA 的 A fragment 的半邊
DEV uint2 bfr(const uint16_t* p, int q) { return make_uint2(*(const uint32_t*)(p + 2 * q), *(const uint32_t*)(p + 8 + 2 * q)); }
__global__ __maxnreg__(168) void p_scan(const LayerW L, const PreP P, int gli) {
  extern __shared__ __align__(16) char smem[]; ShScan& S = *(ShScan*)smem; const Fr f; const int vh = blockIdx.x, nb = (P.T + 31) >> 5;
  if (f.w >= 8) { scan_prod(L, P, S, f, vh, nb); return; }
  const int j = vh * 8 + f.w, un = f.w, M = P.acc; constexpr size_t ES = 256 * 4 * 32; float st[8][2][4]; auto sp = [&](int kt, int r) { return (float*)(SQ.gs + ((size_t)gli * 4 + f.q) * ES + j * 128 + (kt >> 1) * 32 + 2 * (f.g + 8 * r) + (kt & 1)); };
#pragma unroll
  for (int kt = 0; kt < 8; kt++) for (int r = 0; r < 2; r++) { const float4 v = ld4(sp(kt, r)); st[kt][0][2 * r] = v.x; st[kt][0][2 * r + 1] = v.y; st[kt][1][2 * r] = v.z; st[kt][1][2 * r + 1] = v.w; }
  if (M > 0) {   // 折入解碼路徑掛起的低秩更新
    const size_t old = (size_t)P.par * NGL + gli; float pc[NMAX][2], c = 1.f;
#pragma unroll
    for (int l = NMAX - 1; l >= 0; l--) if (l < M) { for (int r = 0; r < 2; r++) pc[l][r] = c * SQ.pd[(old * NMAX + l) * 4096 + j * 16 + f.g + 8 * r]; c *= SQ.pg[(old * NMAX + l) * 32 + vh]; }
#pragma unroll
    for (int kt = 0; kt < 8; kt++) for (int e = 0; e < 4; e++) { st[kt][0][e] *= c; st[kt][1][e] *= c; }
#pragma unroll
    for (int l = 0; l < NMAX; l++) if (l < M)
#pragma unroll
      for (int kt = 0; kt < 8; kt++) { const float4 k = ld4(SQ.pk + (old * NMAX + l) * 2048 + (vh >> 1) * 128 + kt * 16 + 4 * f.q); for (int r = 0; r < 2; r++) { st[kt][0][2 * r] += k.x * pc[l][r]; st[kt][0][2 * r + 1] += k.y * pc[l][r]; st[kt][1][2 * r] += k.z * pc[l][r]; st[kt][1][2 * r + 1] += k.w * pc[l][r]; } }
  }
  __syncthreads();
#pragma unroll 1
  for (int b = 0; b < nb; b++) {
    ShScan::Buf& B = S.b[b & 1]; const float gt = S.gt[b & 1]; float R[4][4], O[4][4]; uint32_t a[4][2];
#pragma unroll
    for (int n = 0; n < 4; n++) for (int e = 0; e < 4; e++) R[n][e] = O[n][e] = 0.f;
#pragma unroll
    for (int kt = 0; kt < 8; kt++) { const uint32_t a0 = pk2(st[kt][0][0], st[kt][0][1]), a1 = pk2(st[kt][0][2], st[kt][0][3]), a2 = pk2(st[kt][1][0], st[kt][1][1]), a3 = pk2(st[kt][1][2], st[kt][1][3]);
#pragma unroll
      for (int n = 0; n < 4; n++) { mma16(R[n], a0, a1, a2, a3, *(const uint2*)&B.k[n][kt][f.g][4 * f.q]); mma16(O[n], a0, a1, a2, a3, *(const uint2*)&B.q[n][kt][f.g][4 * f.q]); } }
#pragma unroll
    for (int n = 0; n < 4; n++) for (int e = 0; e < 4; e++) { const int t = n * 8 + f.tok(e); const float be = B.be[t], g1 = B.g1[t]; R[n][e] = be * (b2f(B.v[un][n][f.tok(e)][f.row(e)]) - g1 * R[n][e]); O[n][e] *= g1; }
#pragma unroll
    for (int n = 0; n < 4; n++) fragA(R, n, a[n]);   // 塊前代:R -> D
#pragma unroll
    for (int n = 0; n < 4; n++) { const int m = n >> 1; if (m) mma16(R[n], a[0][0], a[0][1], a[1][0], a[1][1], bfr(B.li[n][0][f.g], f.q)); if (m) fragA(R, n, a[n]);
      mma16(R[n], a[2 * m][0], a[2 * m][1], a[2 * m + 1][0], a[2 * m + 1][1], bfr(B.li[n][m][f.g], f.q)); fragA(R, n, a[n]); }
#pragma unroll
    for (int n = 0; n < 4; n++) for (int m = 0; m <= n >> 1; m++) mma16(O[n], a[2 * m][0], a[2 * m][1], a[2 * m + 1][0], a[2 * m + 1][1], bfr(B.u[n][m][f.g], f.q));
#pragma unroll
    for (int n = 0; n < 4; n++) { const float x = B.tl[n * 8 + 2 * f.q], y = B.tl[n * 8 + 2 * f.q + 1]; a[n][0] = pk2(R[n][0] * x, R[n][1] * y); a[n][1] = pk2(R[n][2] * x, R[n][3] * y); }
#pragma unroll
    for (int kt = 0; kt < 8; kt++) for (int h = 0; h < 2; h++) {
#pragma unroll
      for (int e = 0; e < 4; e++) st[kt][h][e] *= gt;
#pragma unroll
      for (int m = 0; m < 2; m++) mma16(st[kt][h], a[2 * m][0], a[2 * m][1], a[2 * m + 1][0], a[2 * m + 1][1], bfr(B.kt[kt][h][m][f.g], f.q)); }
    // 輸出:整個 value head 的 RMS 正規化 × z 閘
#pragma unroll
    for (int n = 0; n < 4; n++) for (int e = 0; e < 2; e++) { float s = O[n][e] * O[n][e] + O[n][e + 2] * O[n][e + 2]; s += sxr(s, 4); s += sxr(s, 8); s += sxr(s, 16); if (f.g == 0) S.su[n * 8 + 2 * f.q + e][un] = s; }
    cbar(); const float4 sx = ld4(S.su[f.lane]), sy = ld4(S.su[f.lane] + 4); const float nr = rsqrtf((sx.x + sx.y + sx.z + sx.w + sy.x + sy.y + sy.z + sy.w) * (1.f / 128) + EPS);   // lane = token
#pragma unroll
    for (int n = 0; n < 4; n++) for (int e = 0; e < 2; e++) { const float r = __shfl_sync(~0u, nr, n * 8 + 2 * f.q + e); for (int k = 0; k < 2; k++) { uint16_t* z = &B.z[un][n][2 * f.q + e][f.g + 8 * k]; *z = f2b(O[n][e + 2 * k] * b2f(*z) * r); } }
    __syncwarp();
#pragma unroll
    for (int k = 0; k < 2; k++) { const int i = k * 32 + f.lane; *(uint4*)(PB.Y + txi(b * 32 + (i >> 4) * 8, 4096, j, 0) + (i & 15) * 8) = *(const uint4*)&B.z[un][i >> 4][0][(i & 15) * 8]; }
    __syncthreads();
  }
#pragma unroll
  for (int kt = 0; kt < 8; kt++) for (int r = 0; r < 2; r++) st4(sp(kt, r), make_float4(st[kt][0][2 * r], st[kt][0][2 * r + 1], st[kt][1][2 * r], st[kt][1][2 * r + 1]));
}
// 卷積歷史:把環中最後 3 個 token 的 in_proj 輸出放到 A 的第 -3..-1 列
__global__ void p_hist(const PreP P, int gli) {
  const Fr f; constexpr int GI = GINP_G * 16; const float* ring = SQ.cring + (size_t)gli * CRING * GI;
  for (int i = blockIdx.x * 768 + f.tid; i < 3 * GI; i += gridDim.x * 768) { const int t = i / GI - 3, k = i % GI; PB.A[txi(t, GI, k >> 4, k & 15)] = f2b(ring[(size_t)((P.pos + t) & (CRING - 1)) * GI + k]); }
}
// 卷積歷史:把最後 4 個 token 的 in_proj 原始輸出寫回環
__global__ void p_ring(const PreP P, int gli) {
  const Fr f; float* ring = SQ.cring + (size_t)gli * CRING * GINP_G * 16; const int n = min(P.T, 4);
  for (int i = blockIdx.x * 768 + f.tid; i < n * GINP_G * 16; i += gridDim.x * 768) { const int t = P.T - n + i / (GINP_G * 16), k = i % (GINP_G * 16); ring[(size_t)((P.pos + t) & (CRING - 1)) * GINP_G * 16 + k] = b2f(PB.A[txi(t, GINP_G * 16, k >> 4, k & 15)]); }
}

// ---------------------------------------------------------------- QSA:KV、索引鍵、選塊、注意力
DEV void rope8(int lane, float* v, int p) {   // 每 lane 連續 8 維;前 64 維旋轉
#pragma unroll
  for (int d = 0; d < 8; d++) { const float o = sxr(v[d], 4); if (lane < 8) { const float a = (float)p * PB.inv[(lane & 3) * 8 + d], c = cosf(a), s = sinf(a); v[d] = lane < 4 ? v[d] * c - o * s : v[d] * c + o * s; } }
}
DEV void rope4(int lane, float* v, int p) {
#pragma unroll
  for (int d = 0; d < 4; d++) { const float o = sxr(v[d], 8); if (lane < 16) { const float a = (float)p * PB.inv[(lane & 7) * 4 + d], c = cosf(a), s = sinf(a); v[d] = lane < 8 ? v[d] * c - o * s : v[d] * c + o * s; } }
}
DEV void nrm8(int lane, float* v, const float* w, float extra) { float ss = 0;
#pragma unroll
  for (int d = 0; d < 8; d++) ss += v[d] * v[d]; ss = rsqrtf(wsum(ss) * (1.f / 256) + EPS) * extra;
#pragma unroll
  for (int d = 0; d < 8; d++) v[d] *= ss * w[lane * 8 + d]; }
DEV void nrm4(int lane, float* v, const float* w) { float ss = 0;
#pragma unroll
  for (int d = 0; d < 4; d++) ss += v[d] * v[d]; ss = rsqrtf(wsum(ss) * (1.f / 128) + EPS);
#pragma unroll
  for (int d = 0; d < 4; d++) v[d] *= ss * w[lane * 4 + d]; }
__global__ void p_kv(const LayerW L, const PreP P, int al, int kinds) {   // kinds: 2 (只有 K) 或 18 (加 16 個 q head)
  const Fr f; const size_t kb = (size_t)al * SQ.ctx;
  for (int i = blockIdx.x * 24 + f.w; i < P.T * kinds; i += gridDim.x * 24) {
    const int t = i / kinds, k = i % kinds, p = P.pos + t, g = k < 2 ? 512 + k * 16 : (k - 2) * 32; float v[8]; ubf(*(const uint4*)(PB.A + txi(t, AINP_G * 16, g + (f.lane >> 1), (f.lane & 1) * 8)), v);
    nrm8(f.lane, v, L.cst + (k < 2 ? 256 : 0), k < 2 ? 1.f : 1.f / 16); rope8(f.lane, v, p); *(uint4*)((k < 2 ? SQ.K + ((kb + p) * 2 + k) * 256 : PB.Q + ((size_t)t * 16 + k - 2) * 256) + f.lane * 8) = pk8(v);
  }
}
__global__ void p_v(const PreP P, int al) {   // V:4 個 key 一塊,塊內 [維度][4 key],注意力可直接當 MMA 的 A fragment 載入。每 warp 一塊;批次邊界上不屬於本批的 key 保留原值
  const Fr f; const size_t kb = (size_t)al * (SQ.ctx / 4); const int b0 = P.pos >> 2, nb = ((P.pos + P.T - 1) >> 2) - b0 + 1;
  for (int i = blockIdx.x * 24 + f.w; i < nb * 2; i += gridDim.x * 24) {
    const int b = b0 + (i >> 1), kh = i & 1, t0 = b * 4 - P.pos; uint4* o = (uint4*)(SQ.V + ((kb + b) * 2 + kh) * 1024 + f.lane * 32); uint32_t r[4][4], old[4][4];   // [key][維度對]
    if (t0 < 0 || t0 + 4 > P.T) for (int j = 0; j < 4; j++) { const uint4 v = o[j]; old[0][j] = __byte_perm(v.x, v.z, 0x5410); old[1][j] = __byte_perm(v.x, v.z, 0x7632); old[2][j] = __byte_perm(v.y, v.w, 0x5410); old[3][j] = __byte_perm(v.y, v.w, 0x7632); }
#pragma unroll
    for (int m = 0; m < 4; m++) { const int t = t0 + m; if (t >= 0 && t < P.T) { const uint4 v = *(const uint4*)(PB.A + txi(t, AINP_G * 16, 544 + kh * 16 + (f.lane >> 1), (f.lane & 1) * 8)); r[m][0] = v.x; r[m][1] = v.y; r[m][2] = v.z; r[m][3] = v.w; } else for (int j = 0; j < 4; j++) r[m][j] = old[m][j]; }
#pragma unroll
    for (int j = 0; j < 4; j++) o[j] = make_uint4(__byte_perm(r[0][j], r[1][j], 0x5410), __byte_perm(r[2][j], r[3][j], 0x5410), __byte_perm(r[0][j], r[1][j], 0x7632), __byte_perm(r[2][j], r[3][j], 0x7632));
  }
}
__global__ void p_ck(const LayerW L, const PreP P, int al) {   // 完成的 4-token 塊 -> 索引鍵;最後 4 個原始鍵寫回環
  const Fr f; float* ir = SQ.iring + (size_t)al * IRING * IDX_D; const int b0 = P.pos >> 2, nb = ((P.pos + P.T) >> 2) - b0;
  for (int i = blockIdx.x * 24 + f.w; i < nb + 4; i += gridDim.x * 24) {
    if (i >= nb) { const int t = P.T - 4 + i - nb; if (t >= 0) for (int d = 0; d < 4; d++) { const int k = f.lane * 4 + d; ir[((P.pos + t) & (IRING - 1)) * IDX_D + k + 0] = PB.IDX[txi(t, 640, 32 + (k >> 4), k & 15)]; } continue; }
    const int b = b0 + i; float v[4] = {0, 0, 0, 0}; for (int m = 0; m < 4; m++) { const int t = b * 4 + m - P.pos; for (int d = 0; d < 4; d++) { const int k = f.lane * 4 + d; v[d] += 0.25f * (t >= 0 ? PB.IDX[txi(t, 640, 32 + (k >> 4), k & 15)] : ir[((P.pos + t) & (IRING - 1)) * IDX_D + k]); } }
    nrm4(f.lane, v, L.cst + 640); rope4(f.lane, v, b * 4); *(uint2*)(SQ.ck + ((size_t)al * (SQ.ctx / 4) + b) * IDX_D + f.lane * 4) = make_uint2(pk2(v[0], v[1]), pk2(v[2], v[3]));
  }
}
// 選塊:每個 block 處理 16 個 token。分數 = sum_h relu(q_h · k_b) 以 MMA 計算,轉成 16 位保序鍵 (浮點位元的高段) 存到全域緩衝,同時建直方圖;再以第二層直方圖定出第 512 名的鍵值,寫出位元遮罩
constexpr int SG = 16;
struct ShSel { uint16_t q[8][8][8][16]; uint32_t h[SG][SBINS]; uint16_t st[24][SG][16]; int need[SG], thr[SG]; uint32_t cnt[SG]; };
static_assert(sizeof(ShSel) <= SMEM_MAX);
DEV uint32_t skey(float v) { const int k = (int)(__float_as_uint(v) >> 12) - (111 << 11); return (uint32_t)min(max(k, 1), 65535); }   // 5 位指數 (2^-16 .. 2^16) + 11 位尾數;0 保留給不可見的塊
__global__ __maxnreg__(80) void p_sel(const LayerW L, const PreP P, int al, int tb) {
  extern __shared__ __align__(16) char smem[]; ShSel& S = *(ShSel*)smem; const Fr f; Th th; th.lane = f.lane; const int t0 = tb + blockIdx.x * SG, nt = min(SG, P.T - t0), nbm = (P.pos + t0 + nt) >> 2, ng = (nbm + 15) >> 4, nw = (nbm + 31) >> 5;
  const uint16_t* ck = SQ.ck + (size_t)al * (SQ.ctx / 4) * IDX_D; uint16_t* KY = PB.KEY + (size_t)blockIdx.x * SG * PB.mw * 32;
  for (int i = f.w; i < SG * 4; i += 24) { const int t = i >> 2, h = i & 3; float v[4]; for (int d = 0; d < 4; d++) { const int k = h * 128 + f.lane * 4 + d; v[d] = t < nt ? PB.IDX[txi(t0 + t, 640, k >> 4, k & 15)] : 0.f; } nrm4(f.lane, v, L.cst + 512); rope4(f.lane, v, P.pos + t0 + t); uint16_t* o = &S.q[t >> 1][f.lane >> 2][(t & 1) * 4 + h][(f.lane & 3) * 4]; *(uint2*)o = make_uint2(pk2(v[0], v[1]), pk2(v[2], v[3])); }
  for (int i = f.tid; i < SG * SBINS; i += 768) S.h[0][i] = 0; if (f.tid < SG) S.cnt[f.tid] = 0; __syncthreads();
  // ---- 打分 ----
  const int rot = (blockIdx.x * 37) % ng; auto ld = [&](int i, int dd, int r) { return *(const uint4*)(ck + ((size_t)((i + rot) % ng) * 16 + f.g + r) * IDX_D + dd * 32 + 8 * f.q); };   // 各 block 從不同位置開始掃,避免擠在同一個 L2 slice
  uint4 na, nb; if (f.w < ng) { na = ld(f.w, 0, 0); nb = ld(f.w, 0, 8); }
#pragma unroll 1
  for (int i = f.w; i < ng; i += 24) {
    float acc[8][4]; const int b0 = (i + rot) % ng * 16;
#pragma unroll
    for (int n = 0; n < 8; n++) for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
#pragma unroll
    for (int dd = 0; dd < 4; dd++) { const uint4 a = na, b = nb; const int i2 = dd < 3 ? i : i + 24; if (i2 < ng) { na = ld(i2, (dd + 1) & 3, 0); nb = ld(i2, (dd + 1) & 3, 8); }
#pragma unroll
      for (int n = 0; n < 8; n++) { const uint4 x = *(const uint4*)&S.q[n][dd * 2 + (f.q >> 1)][f.g][8 * (f.q & 1)]; mma16(acc[n], a.x, b.x, a.y, b.y, make_uint2(x.x, x.y)); mma16(acc[n], a.z, b.z, a.w, b.w, make_uint2(x.z, x.w)); } }
    const int row = f.g + 8 * (f.q & 1), b = b0 + row; uint16_t* st = S.st[f.w][0];   // 每 lane 負責一個 (token, 塊)
#pragma unroll
    for (int n = 0; n < 8; n++) { const int t = 2 * n + (f.q >> 1); const float u0 = fmaxf(acc[n][0], 0.f) + fmaxf(acc[n][1], 0.f), u1 = fmaxf(acc[n][2], 0.f) + fmaxf(acc[n][3], 0.f); const bool hi = f.q & 1; const float v = (hi ? u1 : u0) + sxr(hi ? u0 : u1, 1); uint32_t k = 0; if (b < ((P.pos + t0 + t + 1) >> 2)) { k = skey(v); atomicAdd(&S.h[t][k >> 6], 1u); } st[t * 16 + row] = k; }
    __syncwarp(); *(uint4*)(KY + (size_t)(f.lane >> 1) * PB.mw * 32 + b0 + (f.lane & 1) * 8) = *(const uint4*)(st + f.lane * 8);
  }
  // ---- 定第 512 名 ----
  __syncthreads(); if (f.w < SG) { int b, a; find_top<SBINS>(th, S.h[f.w], IDX_TOPK, b, a, true); if (f.lane == 0) { S.thr[f.w] = SBINS - 1 - b; S.need[f.w] = IDX_TOPK - a; } }
  __syncthreads(); for (int i = f.tid; i < SG * 64; i += 768) S.h[i >> 6][i & 63] = 0; __syncthreads();
  auto key = [&](int t, int w, uint32_t* k) {
#pragma unroll
    for (int j = 0; j < 4; j++) { const uint4 v = *(const uint4*)(KY + ((size_t)t * PB.mw + w) * 32 + j * 8); for (int m = 0; m < 4; m++) k[j * 4 + m] = cmp4(v, m); } };
#pragma unroll 1
  for (int i = f.tid; i < SG * nw; i += 768) { const int t = i / nw, w = i % nw, b1 = S.thr[t]; uint32_t k[16]; key(t, w, k);
#pragma unroll
    for (int m = 0; m < 32; m++) { const uint32_t v = m & 1 ? k[m >> 1] >> 16 : k[m >> 1] & 0xFFFFu; if ((int)(v >> 6) == b1 && w * 32 + m < nbm && v) atomicAdd(&S.h[t][v & 63], 1u); } }
  __syncthreads(); if (f.w < SG) { int b, a; find_top<64>(th, S.h[f.w], S.need[f.w], b, a, true); if (f.lane == 0) { S.thr[f.w] = S.thr[f.w] * 64 + 63 - b; S.need[f.w] -= a; } } __syncthreads();
#pragma unroll 1
  for (int i = f.tid; i < SG * nw; i += 768) { const int t = i / nw, w = i % nw, nb = (P.pos + t0 + t + 1) >> 2; if (t >= nt) continue; uint32_t k[16], r = 0; key(t, w, k); const uint32_t thr = S.thr[t]; const int need = S.need[t];
#pragma unroll
    for (int m = 0; m < 32; m++) { const uint32_t v = m & 1 ? k[m >> 1] >> 16 : k[m >> 1] & 0xFFFFu; if (w * 32 + m < nb) { if (v > thr) r |= 1u << m; else if (v == thr && (int)atomicAdd(&S.cnt[t], 1u) < need) r |= 1u << m; } }
    PB.MASK[(size_t)(t0 + t) * PB.mw + w] = nb <= IDX_TOPK ? ~0u : r; }
}
// 一個 block = 連續 12 個 token × 8 個 query head (同一個 kv head)。
// 先把 12 個 token 所選塊的聯集收攏成清單 (相鄰 token 高度重疊),只掃清單上的塊,每輪 32 塊 = 128 個 key;成本因此幾乎與上下文長度無關。
// 兩組 warp 管線化並行:16 個 V-warp 各持有 16 維 × 96 個查詢的輸出、消化上一輪的權重;8 個 K-warp 算這一輪的分數。K 與 V 都只從 L2 載入一次、直接進暫存器,並提前載入以掩蓋延遲。
// 分數上界 75 (由正規化權重推得),故 exp(s - 20) 不會溢位,softmax 可直接累加、最後再除
constexpr int AG = 12, LCAP = AG * IDX_TOPK + 128;   // 每組 token 數;聯集清單上限
struct ShAtt { uint16_t q[AG][16][8][16], e[2][AG][8][8][16]; float z[AG][8]; uint32_t ls[4][32]; int n[24]; };   // ls: 清單的滑動視窗 (低 16 位 = 塊號,16+tk 位 = token tk 可見)
static_assert(sizeof(ShAtt) <= SMEM_MAX);
template <bool SP> __global__ __maxnreg__(80) void p_attn(const PreP P, int al) {
  extern __shared__ __align__(16) char smem[]; ShAtt& S = *(ShAtt*)smem; const Fr f; const int ng = gridDim.x >> 1, t0 = (int)(blockIdx.x % ng) * AG, kh = blockIdx.x / ng, nt = min(AG, P.T - t0), w = f.w; const size_t kb = (size_t)al * SQ.ctx;
  for (int i = f.tid; i < AG * 256; i += 768) { const int tk = i >> 8, h = (i >> 5) & 7, l = i & 31; cpa16(&S.q[tk][l >> 1][h][(l & 1) * 8], PB.Q + ((size_t)min(t0 + tk, P.T - 1) * 16 + kh * 8 + h) * 256 + l * 8); }
  if (f.tid < AG * 8) S.z[f.tid >> 3][f.tid & 7] = 0.f;
  // ---- 聯集清單 ----
  uint32_t* LS = PB.LST + (size_t)blockIdx.x * LCAP; const int lim = ((P.pos + t0 + nt - 1) >> 2) + 1; int n = 0;
  for (int w0 = 0; w0 * 32 < lim; w0 += 768) {
    const int b0 = (w0 + f.tid) * 32; uint32_t m[AG], u = 0;
#pragma unroll
    for (int i = 0; i < AG; i++) { m[i] = 0; if (b0 < lim && i < nt) { const int lo = ((P.pos + t0 + i + 1) >> 2) - b0; uint32_t v = SP ? PB.MASK[(size_t)(t0 + i) * PB.mw + (b0 >> 5)] : ~0u; if (lo < 32) v |= ~0u << max(lo, 0); m[i] = v; u |= v; } }   // 該 token 尚未成形的塊一律列入,再逐 key 判斷
    if (lim - b0 < 32) u = lim > b0 ? u & ((1u << (lim - b0)) - 1) : 0;
    const int c = __popc(u); int pre = c;
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) { const int o = __shfl_up_sync(~0u, pre, k); if (f.lane >= k) pre += o; }
    const int tot = __shfl_sync(~0u, pre, 31); if (f.lane == 0) S.n[w] = tot; __syncthreads(); int o = n + pre - c; for (int k = 0; k < 24; k++) { if (k < w) o += S.n[k]; n += S.n[k]; }
    for (uint32_t r = u; r; r &= r - 1) { const int b = __ffs(r) - 1; uint32_t v = 0;
#pragma unroll
      for (int i = 0; i < AG; i++) v |= (m[i] >> b & 1u) << i;
      LS[o++] = (uint32_t)(b0 + b) | v << 16; }
    __syncthreads();
  }
  const int nc = (n + 31) >> 5; for (int i = n + f.tid; i < nc * 32; i += 768) LS[i] = 0; __syncthreads();
  if (w < 2 && w < nc) S.ls[w][f.lane] = LS[w * 32 + f.lane]; sh_wait(); __syncthreads();
  if (w < 16) {
    // ---- V-warp:16 維 (列 g -> 維度 2g,列 g+8 -> 2g+1) × 96 個查詢 ----
    float o[AG][4];
#pragma unroll
    for (int i = 0; i < AG; i++) for (int e = 0; e < 4; e++) o[i][e] = 0.f;
    const uint4* V0 = (const uint4*)(SQ.V + (kb / 4 * 2 + kh) * 1024 + (w * 16 + 2 * f.g) * 4); auto va = [&](int k) { k = min(k, nc * 8 - 1); return V0[(size_t)(S.ls[(k >> 3) & 3][(k & 7) * 4 + f.q] & 0xFFFFu) * 256]; };
    uint4 n1 = va(0), n2 = va(1); uint32_t nl = 0;
#pragma unroll 1
    for (int s = 0; s <= nc; s++) {
      if (w == 0 && s + 2 < nc) nl = LS[(s + 2) * 32 + f.lane];
      if (s)
#pragma unroll 1
        for (int kg = 0; kg < 8; kg++) {
          const uint4 a = n1; n1 = n2; n2 = va(s * 8 - 6 + kg);
#pragma unroll
          for (int tk = 0; tk < AG; tk++) mma16(o[tk], a.x, a.z, a.y, a.w, *(const uint2*)&S.e[~s & 1][tk][kg][f.g][4 * f.q]);
        }
      if (w == 0 && s + 2 < nc) S.ls[(s + 2) & 3][f.lane] = nl;
      __syncthreads();
    }
    float* y = (float*)smem;   // q 與 e 都已用完:放 FP32 結果 [token][head][256]
#pragma unroll
    for (int tk = 0; tk < AG; tk++) for (int e = 0; e < 4; e++) y[(tk * 8 + f.tok(e)) * 256 + w * 16 + 2 * f.g + (e >> 1)] = o[tk][e] / S.z[tk][f.tok(e)];
  } else {
    // ---- K-warp:16 個 key × 96 個查詢的分數 ----
    const int kg = w - 16; const uint16_t* K0 = SQ.K + (kb * 2 + kh) * 256 + (f.g & 3) * 512 + 8 * f.q; auto ld = [&](uint32_t e, int dd) { return *(const uint4*)(K0 + (size_t)(e & 0xFFFFu) * 2048 + dd * 32); };
    uint32_t e0 = S.ls[0][kg * 4 + (f.g >> 2)], e1 = S.ls[0][kg * 4 + 2 + (f.g >> 2)]; uint4 na = ld(e0, 0), nb = ld(e1, 0);
#pragma unroll 1
    for (int s = 0; s <= nc; s++) {
      if (s < nc) {
        float acc[AG][4];
#pragma unroll
        for (int i = 0; i < AG; i++) for (int e = 0; e < 4; e++) acc[i][e] = 0.f;
        const int c1 = min(s + 1, nc - 1) & 3; const uint32_t f0 = S.ls[c1][kg * 4 + (f.g >> 2)], f1 = S.ls[c1][kg * 4 + 2 + (f.g >> 2)];
#pragma unroll 1
        for (int dd = 0; dd < 8; dd++) {
          const uint4 a = na, b = nb; na = ld(dd < 7 ? e0 : f0, (dd + 1) & 7); nb = ld(dd < 7 ? e1 : f1, (dd + 1) & 7);
#pragma unroll
          for (int tk = 0; tk < AG; tk++) { const uint4 x = *(const uint4*)&S.q[tk][dd * 2 + (f.q >> 1)][f.g][8 * (f.q & 1)]; mma16(acc[tk], a.x, b.x, a.y, b.y, make_uint2(x.x, x.y)); mma16(acc[tk], a.z, b.z, a.w, b.w, make_uint2(x.z, x.w)); }
        }
#pragma unroll
        for (int tk = 0; tk < AG; tk++) { float zz[2] = {0.f, 0.f}; const int pa = P.pos + t0 + tk;
#pragma unroll
          for (int e = 0; e < 4; e++) { const uint32_t en = e < 2 ? e0 : e1; const bool vis = (en >> (16 + tk) & 1u) && (int)((en & 0xFFFFu) * 4) + (f.g & 3) <= pa; float v; asm("ex2.approx.f32 %0, %1;" : "=f"(v) : "f"((acc[tk][e] - 20.f) * 1.4426950408889634f)); if (!vis) v = 0.f; S.e[s & 1][tk][kg][f.tok(e)][f.row(e)] = f2b(v); zz[e & 1] += v; }
#pragma unroll
          for (int m = 4; m < 32; m <<= 1) { zz[0] += sxr(zz[0], m); zz[1] += sxr(zz[1], m); }
          if (f.g == 0) { atomicAdd(&S.z[tk][2 * f.q], zz[0]); atomicAdd(&S.z[tk][2 * f.q + 1], zz[1]); } }
        e0 = f0; e1 = f1;
      }
      __syncthreads();
    }
  }
  __syncthreads();
  for (int i = f.tid; i < nt * 256; i += 768) { const int tk = i >> 8, h = (i >> 5) & 7, l = i & 31, t = t0 + tk, c = (kh * 8 + h) * 16 + (l >> 1); const float* y = (const float*)smem + (tk * 8 + h) * 256 + l * 8; float g[8]; ubf(*(const uint4*)(PB.A + txi(t, AINP_G * 16, (kh * 8 + h) * 32 + 16 + (l >> 1), (l & 1) * 8)), g);
#pragma unroll
    for (int d = 0; d < 8; d++) g[d] = sigm(g[d]) * y[d]; *(uint4*)(PB.Y + txi(t, 4096, c, (l & 1) * 8)) = pk8(g); }
}

// ---------------------------------------------------------------- MoE:路由 -> 依專家分組 -> 每組 ≤64 tokens 的 GEMM
__global__ void p_route1(const LayerW L, int tb, int nt) {   // 每個 warp 一個 token;處理 [tb, tb+nt),PB.YSH 只放這個子批
  const Fr f; for (int u = blockIdx.x * 24 + f.w; u < nt; u += gridDim.x * 24) { const int t = tb + u;
    float l[8], first = 0, sum = 0, wt[8]; int ids[8]; { const float* y = PB.YSH + txi(u, 1280, 64 + (f.lane >> 1), (f.lane & 1) * 8); const float4 a = ld4(y), b = ld4(y + 4); l[0] = a.x; l[1] = a.y; l[2] = a.z; l[3] = a.w; l[4] = b.x; l[5] = b.y; l[6] = b.z; l[7] = b.w; }
    for (int j = 0; j < TOPK; j++) {
      float v = NINF; int id = f.lane * 8; for (int k = 0; k < 8; k++) if (l[k] > v) { v = l[k]; id = f.lane * 8 + k; }
#pragma unroll
      for (int m = 1; m < 32; m <<= 1) { const float ov = sxr(v, m); const int oi = __shfl_xor_sync(~0u, id, m); if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; } }
      if (j == 0) first = v; wt[j] = expf(v - first); sum += wt[j]; ids[j] = id; if ((id >> 3) == f.lane) l[id & 7] = NINF;
    }
    if (f.lane < TOPK) { PB.RID[t * 8 + f.lane] = ids[f.lane]; PB.RW[t * 8 + f.lane] = wt[f.lane] / sum; atomicAdd(&PB.CNT[ids[f.lane]], 1); }
    float g = 0; for (int k = f.lane; k < 256; k += 32) { float x[8]; ubf(*(const uint4*)(PB.X + txi(t, D, k >> 1, (k & 1) * 8)), x); for (int d = 0; d < 8; d++) g += x[d] * L.sg[k * 8 + d]; } g = sigm(wsum(g));
    float o[8]; for (int h = 0; h < 2; h++) { const int c0 = f.lane * 16 + h * 8; const float* y = PB.YSH + txi(u, 1280, c0 >> 3, 0); const float4 a0 = ld4(y), a1 = ld4(y + 4), b0 = ld4(y + 8), b1 = ld4(y + 12); o[0] = silu(a0.x) * b0.x * g; o[1] = silu(a0.y) * b0.y * g; o[2] = silu(a0.z) * b0.z * g; o[3] = silu(a0.w) * b0.w * g; o[4] = silu(a1.x) * b1.x * g; o[5] = silu(a1.y) * b1.y * g; o[6] = silu(a1.z) * b1.z * g; o[7] = silu(a1.w) * b1.w * g; *(uint4*)(PB.XS + txi(t, DFF, f.lane, h * 8)) = pk8(o); }
  }
}
__global__ void p_route2(int ni) {   // 單一 block:前綴和 (每個專家的起點對齊 8) 與工作項
  __shared__ int c[256]; const int i = threadIdx.x; c[i] = PB.CNT[i]; PB.CNT[i] = 0; PB.FILL[i] = 0; __syncthreads(); if (i) return;
  int o = 0, n = 0; for (int e = 0; e < 256; e++) { PB.OFF[e] = o; for (int s = 0; s < c[e]; s += 64) PB.ITEM[n++] = make_int4(e, o + s, min(64, c[e] - s), 0); o += (c[e] + 7) & ~7; } for (; n < ni; n++) PB.ITEM[n] = make_int4(0, 0, 0, 0);
}
__global__ void p_route3(int T) { for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < T * 8; i += gridDim.x * blockDim.x) { const int e = PB.RID[i]; PB.PL[PB.OFF[e] + atomicAdd(&PB.FILL[e], 1)] = i; } }

// 專家的激活以「雙層 NVFP4」表示:x = q1 + q2,q2 是 q1 的量化殘差,各有自己的 16 維區塊尺度。誤差約 1% (官方語意的單層 NVFP4 約 9%),
// 而兩次區塊尺度 MMA 仍比一次 BF16 MMA 快一倍,且權重 tile 不必解碼、直接當 A fragment。
// 記錄格式:每 64 維 [q][q1 的兩個字組, q2 的兩個字組] 共 64 bytes,尺度 (q1, q2 各 4 bytes) 集中放在該記錄的末端
constexpr float FX = 16.f, FY = 8.f;   // 量化前的固定放大倍數,使區塊尺度落在 E4M3 的正規範圍
constexpr int XR = 288, YR = 576;      // 每 (token, 256 維) / 每 (token, 專家) 記錄的 bytes
template <int B> DEV void mma_nv4(float* d, const uint4& a, uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {   // sa: q=0 供列 g、q=1 供列 g+8;sb: q=B 供欄 g
  asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, %12};" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(sa), "r"(sb), "n"(B));
}
DEV uint32_t cv4(const float* v, float s) {   // 8 個 float × s -> E2M1
  uint32_t r = 0;
#pragma unroll
  for (int k = 0; k < 4; k++) { uint32_t t; asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u32.u8 %0, t; }" : "=r"(t) : "f"(v[2 * k] * s), "f"(v[2 * k + 1] * s)); r |= t << (8 * k); }
  return r;
}
DEV uint32_t q4m3(float s) { uint16_t c; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(c) : "f"(s)); return c & 127u; }
DEV float rcpa(float x) { float r; asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
// 每 lane 一個 16 維區塊 (第 m = lane&3 個,同一 quad 為同一段 64 維)。寫出該段的資料與尺度
template <bool EF> DEV void nv4x2(const Fr& f, const float* v, uint8_t* data, uint32_t* sc) {
  float r[16], a = 0; uint32_t w[2][2], b[2];
#pragma unroll
  for (int k = 0; k < 16; k++) { r[k] = v[k]; a = fmaxf(a, fabsf(v[k])); }
#pragma unroll
  for (int l = 0; l < 2; l++) { b[l] = q4m3(a * (1.f / 6.f)); const float sv = asf(b[l] << 20) * P120, is = b[l] ? rcpa(sv) : 0.f; w[l][0] = cv4(r, is); w[l][1] = cv4(r + 8, is);
    if (l == 0) { a = 0;
#pragma unroll
      for (int k = 0; k < 16; k++) { r[k] -= up4(w[0][k >> 3], k & 7) * 8.507059173023462e37f * sv; a = fmaxf(a, fabsf(r[k])); } } }
  const int m = f.q; const bool up = m & 2; const uint32_t o1 = __shfl_xor_sync(~0u, up ? w[0][0] : w[0][1], 2), o2 = __shfl_xor_sync(~0u, up ? w[1][0] : w[1][1], 2);   // 前半維度的 lane 寫 q=2m,後半的寫 q=2(m-2)+1
  uint8_t* dst = data + (up ? 2 * (m - 2) + 1 : 2 * m) * 16; const uint4 ov = up ? make_uint4(o1, w[0][1], o2, w[1][1]) : make_uint4(w[0][0], o1, w[1][0], o2); if (EF) sts4u(dst, ov, polf()); else *(uint4*)dst = ov;
#pragma unroll
  for (int l = 0; l < 2; l++) { b[l] <<= 8 * m; b[l] |= __shfl_xor_sync(~0u, b[l], 1); b[l] |= __shfl_xor_sync(~0u, b[l], 2); }
  if (m == 0) *(uint2*)sc = make_uint2(b[0], b[1]);
}
__global__ void p_x4(int T) {   // X (BF16) -> 雙層 NVFP4
  const Fr f; for (int i = blockIdx.x * 24 + f.w; i < T * 4; i += gridDim.x * 24) { const int t = i >> 2, tl = (i & 3) * 8 + f.g; const uint4* x = (const uint4*)(PB.X + txi(t, D, tl * 4 + f.q, 0)); float v[16]; ubf(x[0], v); ubf(x[1], v + 8);
#pragma unroll
    for (int k = 0; k < 16; k++) v[k] *= FX; uint8_t* r = PB.X4 + (size_t)t * 8 * XR + (tl >> 2) * XR; nv4x2<false>(f, v, r + (tl & 3) * 64, (uint32_t*)(r + 256 + (tl & 3) * 8)); }
}
// 權重尺度:每 lane 原本持有兩列 × 兩個 16 維區塊;與隔兩條的 lane 交換後,q=0/1 各有一列的 4 個尺度
DEV uint32_t wsf(const Fr& f, uint32_t s) { const uint32_t o = __shfl_xor_sync(~0u, s, 2); return __byte_perm(s, o, f.q & 1 ? 0x7351 : 0x6240); }
constexpr int EW = 24;
template <int NT> struct ShNv { uint4 d[8][NT][8][4], s[8][NT / 2][8]; };   // shared memory 中 64 筆記錄的 NT 個 tile:資料 [token 組][tile][token][q],尺度 [token 組][tile 對][token]。同一次載入的 32 條 lane 不撞 bank
template <int NT> DEV uint4* nvat(ShNv<NT>& S, int p, int k) { return k < NT * 4 ? &S.d[p >> 3][k >> 2][p & 7][k & 3] : &S.s[p >> 3][k - NT * 4][p & 7]; }   // 第 p 筆記錄的第 k 個 16-byte
template <int NT> DEV void mmanv(const Fr& f, const ShNv<NT>& S, int n, int k, float* acc, const uint4& a, uint32_t sa) { const uint4 b = S.d[n][k][f.g][f.q]; const uint32_t s = ((const uint32_t*)&S.s[n][k >> 1][f.g])[(k & 1) * 2 + (f.q & 1)]; mma_nv4<0>(acc, a, b.x, b.y, sa, s); mma_nv4<1>(acc, a, b.z, b.w, sa, s); }
struct ShEg { union { ShNv<4> x[2]; float y[64][192]; }; int tk[64]; };
template <int NG> DEV void expg_run(const Fr& f, ShEg& S, const uint4* E, int u, bool act, int ng, float (*acc)[4]) {
  const uint64_t pol = polf(); auto fetch = [&](int c, int b) { for (int i = f.tid; i < ng * 8 * (XR / 16); i += EW * 32) { const int p = i / (XR / 16), k = i % (XR / 16); cpa16(nvat(S.x[b], p, k), PB.X4 + ((size_t)S.tk[p] * 8 + c) * XR + k * 16); } };
  auto tile = [&](int kt) { return lds4(E + EX_GU / 16 + (min(kt, 31) * 64 + u) * 32 + f.lane, pol); }; auto scl = [&](int c) { c = min(c, 7); return E[EX_GUS / 16 + ((c >> 1) * 64 + u) * 32 + ((f.lane & ~1) | (c & 1))]; };
  uint4 n1, n2, ns; if (act) { n1 = tile(0); n2 = tile(1); ns = scl(0); } fetch(0, 0);
#pragma unroll 1
  for (int c = 0; c < 8; c++) {
    sh_wait(); __syncthreads(); if (c < 7) fetch(c + 1, ~c & 1);
    if (act) { const uint4 sb = ns; ns = scl(c + 1); const ShNv<4>& X = S.x[c & 1];
#pragma unroll
      for (int k = 0; k < 4; k++) { const uint4 a = n1; n1 = n2; n2 = tile(c * 4 + k + 2); const uint32_t sa = wsf(f, cmp4(sb, k));
#pragma unroll
        for (int n = 0; n < NG; n++) mmanv(f, X, n, k, acc[n], a, sa); } }
  }
}
__global__ __maxnreg__(80) void p_expG(const LayerW L) {   // 每工作項 3 個 block:列組 24 + 24 + 16 (每 64 個中間維度在同一個 block 內,才能就地量化)
  extern __shared__ __align__(16) char smem[]; ShEg& S = *(ShEg*)smem; const Fr f; const int4 it = PB.ITEM[blockIdx.x / 3]; const int part = blockIdx.x % 3, e = it.x, s0 = it.y, n = it.z, u = part * 24 + f.w, nt = part == 2 ? 2 : 3; if (!n) return; const bool act = u < 64; const int ng = (n + 7) >> 3;
  if (f.tid < 64) S.tk[f.tid] = PB.PL[s0 + (f.tid < n ? f.tid : 0)] >> 3; __syncthreads();
  const uint4* E = (const uint4*)(L.ex + (size_t)e * EX_BYTES); float acc[8][4];
#pragma unroll
  for (int k = 0; k < 8; k++) for (int j = 0; j < 4; j++) acc[k][j] = 0.f;
  if (ng > 4) expg_run<8>(f, S, E, u, act, ng, acc); else if (ng > 2) expg_run<4>(f, S, E, u, act, ng, acc); else if (ng > 1) expg_run<2>(f, S, E, u, act, ng, acc); else expg_run<1>(f, S, E, u, act, ng, acc);
  __syncthreads(); const float4 gs = L.gs[e];
  if (act)
#pragma unroll
    for (int k = 0; k < 8; k++) for (int j = 0; j < 2; j++) S.y[k * 8 + f.tok(j)][f.w * 8 + f.g] = silu(acc[k][j] * (gs.x / FX)) * (acc[k][j + 2] * (gs.y / FX)) * FY;
  __syncthreads(); const int cb = f.w * 8 + f.g, p = cb / nt, tl = cb % nt; if (p < n) { float v[16];
#pragma unroll
    for (int k = 0; k < 4; k++) { const float4 z = ld4(&S.y[p][tl * 64 + f.q * 16 + k * 4]); v[k * 4] = z.x; v[k * 4 + 1] = z.y; v[k * 4 + 2] = z.z; v[k * 4 + 3] = z.w; }
    uint8_t* r = PB.YE + (size_t)(s0 + p) * YR; const int g = part * 3 + tl; nv4x2<true>(f, v, r + g * 64, (uint32_t*)(r + 512 + g * 8)); }
}
// 128 個輸出列組分 6 趟 (22,22,21,21,21,21),一個 block 連做 HP 趟:趟數多則 YE 重讀少,但 XO 的工作集變大;批次較小時用 2 趟
struct ShEh { ShNv<8> y; uint16_t o[22][64][16]; float wt[64]; int tk[64]; };
static_assert(sizeof(ShEh) <= SMEM_MAX);
template <int HP, int NG> DEV void exph_run(const Fr& f, ShEh& S, const uint4* E, int part, int n, float gz) {
  const uint64_t pol = polf(); auto row = [&](int j) { const int P = part * HP + j; return P * 21 + min(P, 2) + f.w; }; const int np = f.w < 21 ? HP : part * HP < 2 ? min(2 - part * HP, HP) : 0;   // 本 warp 要做幾趟
  auto tile = [&](int t) { t = min(t, np * 8 - 1); return lds4(E + EX_DN / 16 + ((t & 7) * 128 + row(t >> 3)) * 32 + f.lane, pol); }; uint4 n1 = tile(0), n2 = tile(1), n3 = tile(2);
#pragma unroll 1
  for (int j = 0; j < np; j++) {
    const int r = row(j); uint4 sb[2]; float acc[NG][4];
#pragma unroll
    for (int h = 0; h < 2; h++) sb[h] = E[EX_DNS / 16 + r * 32 + ((f.lane & ~1) | h)];
#pragma unroll
    for (int k = 0; k < NG; k++) for (int i = 0; i < 4; i++) acc[k][i] = 0.f;
#pragma unroll
    for (int c = 0; c < 8; c++) { const uint4 a = n1; n1 = n2; n2 = n3; n3 = tile(j * 8 + c + 3); const uint32_t sa = wsf(f, cmp4(sb[c >> 2], c & 3));
#pragma unroll
      for (int k = 0; k < NG; k++) mmanv(f, S.y, k, c, acc[k], a, sa); }
#pragma unroll
    for (int k = 0; k < NG; k++) for (int i = 0; i < 4; i++) { const int p = k * 8 + f.tok(i); S.o[f.w][p][f.row(i)] = f2b(acc[k][i] * (gz * S.wt[p])); }   // 轉置後每 lane 兩次 16-byte 的向量原子加 (BF16)
    __syncwarp();
#pragma unroll
    for (int h = 0; h < (NG + 1) / 2; h++) { const int i = h * 32 + f.lane, p = i >> 1, o = (i & 1) * 8; if (p < n) redb8(PB.XO + txi(S.tk[p], D, r, o), *(const uint4*)(S.o[f.w][p] + o)); }   // 相鄰兩條 lane 合成一個 32-byte sector
    __syncwarp();
  }
}
template <int HP> __global__ __maxnreg__(80) void p_expH(const LayerW L, int ni) {   // block 順序:所有工作項的同一段輸出列一起做,使 XO 的工作集留在 L2
  extern __shared__ __align__(16) char smem[]; ShEh& S = *(ShEh*)smem; const Fr f; const int4 it = PB.ITEM[blockIdx.x % ni]; const int part = blockIdx.x / ni, e = it.x, s0 = it.y, n = it.z; if (!n) return; const int ng = (n + 7) >> 3;
  const uint64_t pol = polf(); for (int i = f.tid; i < n * (YR / 16); i += EW * 32) { const int p = i / (YR / 16), k = i % (YR / 16); cpa16p(nvat(S.y, p, k), PB.YE + (size_t)(s0 + p) * YR + k * 16, pol); }   // YE 標為優先汰換,L2 留給 X4 與 XO
  if (f.tid < 64) { const int q = f.tid < n ? PB.PL[s0 + f.tid] : 0; S.wt[f.tid] = f.tid < n ? PB.RW[q] : 0.f; S.tk[f.tid] = q >> 3; }
  sh_wait(); __syncthreads(); if (f.w >= 22) return; const uint4* E = (const uint4*)(L.ex + (size_t)e * EX_BYTES); const float gz = L.gs[e].z * (1.f / FY);
  if (ng > 4) exph_run<HP, 8>(f, S, E, part, n, gz); else if (ng > 2) exph_run<HP, 4>(f, S, E, part, n, gz); else if (ng > 1) exph_run<HP, 2>(f, S, E, part, n, gz); else exph_run<HP, 1>(f, S, E, part, n, gz);
}

// ---------------------------------------------------------------- PLE (第 1 層之前)
__global__ void p_ngx(const uint8_t* ng, float ngs, int T) { const Fr f; for (size_t i = (size_t)blockIdx.x * 768 + f.tid; i < (size_t)T * 256; i += (size_t)gridDim.x * 768) { const int t = i >> 8, h = i & 255; const uint2 w = *(const uint2*)(ng + (size_t)t * D + h * 8); float v[8]; up8(w.x, v); up8(w.y, v + 4); for (int k = 0; k < 8; k++) v[k] = v[k] * P120 * ngs; *(uint4*)(PB.X + txi(t, D, h >> 1, (h & 1) * 8)) = pk8(v); } }
// key: PB.A (BF16, [T][8192], 塊 = r*4+c), value: PB.YSH 借放 (FP32, [T][2048])。每個 block 8 個 token
__global__ void p_ple1(const PreP P, const float* inj) {
  __shared__ float s[8][13]; const Fr f; const PleW& W = MW.ple; const int t0 = blockIdx.x * 8; if (f.tid < 104) s[f.tid / 13][f.tid % 13] = 0; __syncthreads();
  for (int i = f.tid; i < 8 * 1024; i += 768) { const int tt = i >> 10, t = t0 + tt, h = i & 1023, cb = h >> 1, r = cb >> 2, c = cb & 3, o = (h & 1) * 8; uint4* hp = (uint4*)(PB.H + txi(t, HS, cb, o)); float v[8], k[8]; ubf(*hp, v); ubf(*(const uint4*)(PB.A + txi(t, HS, cb, o)), k); float x[8]; ubf(*(const uint4*)(PB.XO + txi(t, D, r, o)), x); const float *vl = PB.YSH + txi(t, D, r, o); const float a = inj[t * 4 + c]; float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int j = 0; j < 8; j++) { v[j] = fmaf(x[j], a, v[j]); s0 += k[j] * k[j]; s1 += v[j] * v[j]; s2 += k[j] * W.nk[cb * 16 + o + j] * v[j] * W.nq[cb * 16 + o + j]; s3 += vl[j] * vl[j]; } *hp = pk8(v); atomicAdd(&s[tt][c * 3], s0); atomicAdd(&s[tt][c * 3 + 1], s1); atomicAdd(&s[tt][c * 3 + 2], s2); if (c == 0) atomicAdd(&s[tt][12], s3); }
  __syncthreads(); float sg = 0; 
  for (int i = f.tid; i < 8 * 1024; i += 768) { const int tt = i >> 10, t = t0 + tt, h = i & 1023, cb = h >> 1, r = cb >> 2, c = cb & 3, o = (h & 1) * 8; const float* z = s[tt];
    const float rk = rsqrtf(z[c * 3] * (1.f / D) + EPS), rh = rsqrtf(z[c * 3 + 1] * (1.f / D) + EPS); float g = z[c * 3 + 2] * rk * rh * 0.022097086912079608f; g = copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g); sg = sigm(g); const float nv = rsqrtf(sg * sg * z[12] * (1.f / D) + EPS); const float* vl = PB.YSH + txi(t, D, r, o);
    for (int j = 0; j < 8; j++) PB.CUR[txi(t, HS, cb, o + j)] = sg * vl[j] * nv * W.nc[cb * 16 + o + j]; if (h < 8 && !(h & 1)) PB.SG[t * 4 + c] = sg; }
}
__global__ void p_ple2(const PreP P) {
  const Fr f; const PleW& W = MW.ple; auto cur = [&](int t, int o) { return t >= 0 ? PB.CUR[txi(t, HS, o >> 4, o & 15)] : SQ.pring[(size_t)((P.pos + t) & (PRING - 1)) * HS + o]; };
  for (size_t i = (size_t)blockIdx.x * 768 + f.tid; i < (size_t)P.T * HS; i += (size_t)gridDim.x * 768) { const int t = i / HS, o = i % HS, cb = o >> 4; const float4 cw = W.conv[o]; const float y = PB.SG[t * 4 + (cb & 3)] * PB.YSH[txi(t, D, cb >> 2, o & 15)] + silu(cw.x * cur(t - 9, o) + cw.y * cur(t - 6, o) + cw.z * cur(t - 3, o) + cw.w * cur(t, o)); uint16_t* h = PB.H + txi(t, HS, cb, o & 15); *h = f2b(b2f(*h) + y); }
}
__global__ void p_pring(const PreP P) { const Fr f; const int n = min(P.T, 16); for (int i = blockIdx.x * 768 + f.tid; i < n * HS; i += gridDim.x * 768) { const int t = P.T - n + i / HS, o = i % HS; SQ.pring[(size_t)((P.pos + t) & (PRING - 1)) * HS + o] = PB.CUR[txi(t, HS, o >> 4, o & 15)]; } }

// ---------------------------------------------------------------- MTP 的輸入:(最終多流 hidden, 下一個 token 的嵌入) -> H。只需要它的 KV,故只跑到 in_proj
__global__ void p_mtx(const uint16_t* emb, int T) {   // 正規化後的輸入放 PB.A:5 段 [TPAD][2048] (四路 + 嵌入);每 block 一個 token
  __shared__ float s[24][2]; const Fr f; const int t = blockIdx.x; float a = 0, b = 0; for (int i = f.tid; i < 1024; i += 768) { float v[8]; ubf(*(const uint4*)(PB.H + txi(t, HS, i >> 1, (i & 1) * 8)), v); for (float x : v) a += x * x; if (i < 256) { ubf(*(const uint4*)(emb + (size_t)t * D + i * 8), v); for (float x : v) b += x * x; } }
  a = wsum(a); b = wsum(b); if (f.lane == 0) { s[f.w][0] = a; s[f.w][1] = b; } __syncthreads(); a = b = 0; for (auto& x : s) { a += x[0]; b += x[1]; } a = rsqrtf(a * (1.f / HS) + EPS); b = rsqrtf(b * (1.f / D) + EPS); constexpr size_t SG5 = (size_t)TPAD * D;
  for (int i = f.tid; i < 1280; i += 768) { const int c = i >> 8, h = i & 255, r = h >> 1, o = (h & 1) * 8; float v[8]; ubf(c < 4 ? *(const uint4*)(PB.H + txi(t, HS, r * 4 + c, o)) : *(const uint4*)(emb + (size_t)t * D + h * 8), v); for (int j = 0; j < 8; j++) v[j] *= c < 4 ? a * MW.mnh[c * D + h * 8 + j] : b * MW.mne[h * 8 + j]; *(uint4*)(PB.A + c * SG5 + txi(t, D, r, o)) = pk8(v); }
}
__global__ void p_mth(int T) {   // H = fch·x_c + fce·e (FP32 暫存於 PB.CUR: 5 段)
  const Fr f; constexpr size_t SG5 = (size_t)TPAD * D; for (size_t i = (size_t)blockIdx.x * 768 + f.tid; i < (size_t)T * 1024; i += (size_t)gridDim.x * 768) { const int t = i >> 10, h = i & 1023, cb = h >> 1, r = cb >> 2, c = cb & 3, o = (h & 1) * 8; const size_t k = txi(t, D, r, o); float v[8]; for (int j = 0; j < 8; j++) v[j] = PB.CUR[c * SG5 + k + j] + PB.CUR[4 * SG5 + k + j]; *(uint4*)(PB.H + txi(t, HS, cb, o)) = pk8(v); }
}

// ================================================================ 主機端
static PreB pb{};
#ifndef Q4_GS
#define Q4_GS 2048
#endif
// 分子批發射:每次最多 GS 個 token,使 X 在掃過整份權重期間留在 L2
template <int F_, bool BF_, int KT_, int PN_> struct GmK {   // 一種權重格式的全部 KS 版本
  static constexpr int KM = F_ == F_BF ? 16 : 8;
  static void run(int gb, int n, const GemP& P, cudaStream_t s) { if (gb == 1) p_gemm<F_, BF_, KT_, PN_, KM><<<n, KM * 32, 65536, s>>>(P); else if (gb <= 4) p_gemm<F_, BF_, KT_, PN_, 4><<<n, gb * 128, 65536, s>>>(P); else p_gemm<F_, BF_, KT_, PN_, 1><<<n, gb * 32, 65536, s>>>(P); }
  static void setup() { auto a = [](auto k) { CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536)); }; a(p_gemm<F_, BF_, KT_, PN_, KM>); a(p_gemm<F_, BF_, KT_, PN_, 4>); a(p_gemm<F_, BF_, KT_, PN_, 1>); }
};
template <class K> static void gemm_run(K, const uint4* w, const void* sc, const uint16_t* x, void* y, int G, int KX, int eb, int T, cudaStream_t s) {
  for (int t0 = 0; t0 < T; t0 += Q4_GS) { const int nt = (std::min(T - t0, Q4_GS) + 63) / 64, nb = std::min(G, std::max((G + 23) / 24, (NSM + nt - 1) / nt)), gb = (G + nb - 1) / nb, n2 = (G + gb - 1) / gb; K::run(gb, n2 * nt, GemP{w, sc, x + (size_t)t0 * KX, (uint8_t*)y + (size_t)t0 * G * 16 * eb, G, gb, nt}, s); }
}
// MXFP8:先把激活量化一次,再做 GEMM。權重放得進 L2 時 (out_proj) 依 token 優先的順序,否則同一段權重先給所有 token 用完
template <int KT, int NG> static void gemm8_go(const uint4* w, const uint32_t* sc, uint16_t* y, int G, int t8, cudaStream_t s) {
  const int nt = (t8 + NG - 1) / NG, nb = std::min(G, std::max((G + G8W - 1) / G8W, (2 * NSM + nt - 1) / nt)), gb = (G + nb - 1) / nb, n2 = (G + gb - 1) / gb;
  p_gemm8<KT, NG><<<n2 * nt, std::max(gb, 4) * 32, sizeof(ShG8), s>>>(Gem8{w, sc, pb.X8, pb.S8, y, G, gb, nt, t8, (size_t)G * KT * 512 < (12u << 20)});
}
template <int KT> static void gemm8_run(const uint4* w, const uint32_t* sc, const uint16_t* x, uint16_t* y, int G, int T, cudaStream_t s) {
  const int t8 = (T + 7) / 8; p_q8<<<96, 768, 0, s>>>(x, pb.X8, pb.S8, KT * 32, t8); if (t8 <= 4) gemm8_go<KT, 4>(w, sc, y, G, t8, s); else gemm8_go<KT, 16>(w, sc, y, G, t8, s);
}
static const uint32_t *wsi_[NLAYER + 1], *wso_[NLAYER + 1];
constexpr GmK<F_S8, false, 64, 16> G_S8F; constexpr GmK<F_S8, true, 64, 16> G_S8B; constexpr GmK<F_S8, true, 16, 4> G_SHD; constexpr GmK<F_BF, false, 128, 1> G_BF;
void Engine::pre_init() {
  if (pre_ready_) return; pre_ready_ = true; const size_t T = TPAD; auto b16 = [&](size_t k) { return (uint16_t*)dalloc(k * T * 2); }; auto f32 = [&](size_t k) { return (float*)dalloc(k * T * 4); };
  pb.H = b16(HS); pb.X = b16(D); pb.Y = b16(4096); pb.A = (uint16_t*)dalloc((T + 8) * GINP_G * 32) + 8 * GINP_G * 16;   // 前 8 列給卷積歷史 (t = -3..-1)
  pb.XS = b16(DFF); pb.YE = (uint8_t*)dalloc((8 * T + 2048) * YR); pb.X4 = (uint8_t*)dalloc(T * 8 * XR); pb.Q = b16(4096); pb.XO = b16(D); pb.INJ[0] = f32(4); pb.INJ[1] = f32(4); pb.XU = (uint16_t*)dalloc((size_t)HSPLIT * HT * 512); pb.HNC = (float*)dalloc((size_t)HSPLIT * HT * 16); pb.BA = f32(64); pb.YSH = f32(D); pb.IDX = f32(640); pb.RW = f32(8); pb.SG = f32(4); pb.CUR = f32(5 * D);
  pb.RID = (int*)dalloc(T * 8 * 4); pb.PL = (int*)dalloc((8 * T + 2048) * 4); pb.OFF = (int*)dalloc(1024); pb.CNT = (int*)dalloc(1024); pb.FILL = (int*)dalloc(1024); pb.ITEM = (int4*)dalloc((nitem(TM) + 8) * 16); pb.mw = (o_.ctx / 4 + 31) / 32; pb.MASK = (uint32_t*)dalloc((size_t)pb.mw * T * 4); pb.KEY = (uint16_t*)dalloc((size_t)NSM * SG * pb.mw * 64, false); pb.LST = (uint32_t*)dalloc((size_t)((TM + AG - 1) / AG * 2) * LCAP * 4, false); for (int i = 0; i < 32; i++) pb.inv[i] = inv_[i];
  pb.X8 = (uint4*)dalloc(T * 4096); pb.S8 = (uint32_t*)dalloc(T * 128);
  for (int l = 0; l <= NLAYER; l++) { const LayerW& L = mw_.L[l]; const bool q = is_attn(l); const int g = q ? AINP_G : GINP_G; auto *a = (uint32_t*)dalloc((size_t)8 * g * 128, false), *b = (uint32_t*)dalloc((size_t)16 * RG * 128, false); if (q) p_ws<64, 2><<<48, 768, 0, s_>>>(L.inps, a, g); else p_ws<64, 1><<<48, 768, 0, s_>>>(L.inps, a, g); p_ws<128, 8><<<48, 768, 0, s_>>>(L.outs, b, RG); wsi_[l] = a; wso_[l] = b; }
  pemb_ = (uint16_t*)palloc((size_t)(T + 1) * D * 2); png_ = (uint8_t*)palloc(T * D);
  CK(cudaMemcpyToSymbol(PB, &pb, sizeof pb)); CK(cudaMemcpyToSymbol(MW, &mw_, sizeof mw_)); CK(cudaMemcpyToSymbol(GB, &gb_, sizeof gb_)); CK(cudaMemcpyToSymbol(SQ, &sq_, sizeof sq_)); auto sm = [](auto k, size_t b) { CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, b)); };
  sm(p_hc<true, 0>, sizeof(ShHc)); sm(p_hc<false, 0>, sizeof(ShHc)); sm(p_hc<true, 1, 2>, sizeof(ShHc)); sm(p_hc<false, 1, 2>, sizeof(ShHc)); sm(p_hc<true, 1, 4>, sizeof(ShHc)); sm(p_hc<false, 1, 4>, sizeof(ShHc)); sm(p_hc<true, 1, 16>, sizeof(ShHc)); sm(p_hc<false, 1, 16>, sizeof(ShHc)); sm(p_hc<true, 2>, sizeof(ShHc)); sm(p_hc<false, 2>, sizeof(ShHc)); sm(p_gemm8<64, 4>, sizeof(ShG8)); sm(p_gemm8<128, 4>, sizeof(ShG8)); sm(p_gemm8<64, 16>, sizeof(ShG8)); sm(p_gemm8<128, 16>, sizeof(ShG8)); G_S8F.setup(); G_S8B.setup(); G_SHD.setup(); G_BF.setup(); sm(p_scan, sizeof(ShScan)); sm(p_sel, sizeof(ShSel)); sm(p_attn<false>, sizeof(ShAtt)); sm(p_attn<true>, sizeof(ShAtt)); sm(p_expG, sizeof(ShEg)); sm(p_expH<1>, sizeof(ShEh)); sm(p_expH<2>, sizeof(ShEh));
}
int Engine::prefill_max() { return TM; }
// 處理 tok[0..n-1] (位置 pos()..),next = 第 n 個之後的 token (供 MTP 的 KV)。結束後狀態等同逐步解碼
void Engine::prefill(const int* tok, int n, int next) {
  pre_init(); if (n < 1 || n > TM || pos_ + n > o_.ctx) { fprintf(stderr, "prefill: 參數超界\n"); exit(1); } const double t0 = now(); const int p0 = pos_, T = n; const PreP P{p0, T, acc_, par_}; hist_.resize(pos_); hist_.insert(hist_.end(), tok, tok + n);
  std::vector<const uint8_t*> r((size_t)T * 16);
#pragma omp parallel for schedule(static)
  for (int j = 0; j < T; j++) { memcpy(pemb_ + (size_t)j * D, embed_ + (size_t)tok[j] * D, D * 2); ngram_ptrs({hist(p0 + j), hist(p0 + j - 1), hist(p0 + j - 2)}, &r[j * 16]); for (int h = 0; h < 16; h++) willneed(r[j * 16 + h], NG_DIM); }
  if (next >= 0) memcpy(pemb_ + (size_t)T * D, embed_ + (size_t)next * D, D * 2); else memset(pemb_ + (size_t)T * D, 0, D * 2);   // 未知時該位置的 MTP KV 之後由 draft_first 覆寫
  auto s = s_; const int nh = (T + HT - 1) / HT, t8 = (T + 63) / 64, ni = nitem(T); constexpr int B = 768;
  auto probe = [&](int l, int k, bool x) { if (pre_probe) { CK(cudaStreamSynchronize(s)); pre_probe(l, k, x ? (const void*)pb.X : (const void*)pb.XO, true); } }; auto lap = [&](const char* w) { if (pre_time) { CK(cudaStreamSynchronize(s)); const double t = now(); pre_ms[w] += (t - lap_) * 1e3; lap_ = t; } }; lap_ = now();
  auto gem = [&](auto k, const uint4* w, const void* sc, const uint16_t* x, void* y, int G, int K, int eb) { gemm_run(k, w, sc, x, y, G, K, eb, T, s); };   // K: X 的欄數;eb: 輸出元素 bytes
  int ij = 0; auto hc = [&](const HcW& W, bool upd) {   // ij:目前有效的 INJ 緩衝
    auto go = [&]<bool U>() {
      if (nh > HSPLIT) { p_hc<U, 0><<<nh, HW * 32, sizeof(ShHc), s>>>(W, pb.INJ[ij], pb.INJ[ij], 1); return; }
      const int sa = std::min(DNG, NSM / nh), sb = std::min(RG / 2, NSM / nh); const float* ir = pb.INJ[ij]; float* iw = pb.INJ[ij ^ 1];
      if (sa == DNG) p_hc<U, 1, 16><<<nh * sa, HW * 32, sizeof(ShHc), s>>>(W, ir, iw, sa); else if (sa > 3) p_hc<U, 1, 4><<<nh * sa, HW * 32, sizeof(ShHc), s>>>(W, ir, iw, sa); else p_hc<U, 1, 2><<<nh * sa, HW * 32, sizeof(ShHc), s>>>(W, ir, iw, sa);
      p_hc<U, 2><<<nh * sb, HW * 32, sizeof(ShHc), s>>>(W, ir, nullptr, sb); ij ^= 1; };
    if (upd) go.template operator()<true>(); else go.template operator()<false>(); lap(upd ? "HC (更新)" : "HC (不更新)"); };
  auto attn_in = [&](const LayerW& L, int al, bool full) {
    gemm8_run<64>(L.inp, wsi_[&L - mw_.L], pb.X, pb.A, AINP_G, T, s); gem(G_BF, L.idx, nullptr, pb.X, pb.IDX, IDX_G, D, 4); p_kv<<<480, B, 0, s>>>(L, P, al, full ? 18 : 2); p_v<<<96, B, 0, s>>>(P, al); p_ck<<<96, B, 0, s>>>(L, P, al); lap("QSA in_proj/KV"); };
  p_embed<<<480, B, 0, s>>>(pemb_, T, std::max(t8 * 64, nh * HT));
#pragma omp parallel for schedule(static)
  for (int j = 0; j < T; j++) for (int h = 0; h < 16; h++) memcpy(png_ + (size_t)j * D + h * NG_DIM, r[j * 16 + h], NG_DIM);
  lap("CPU 嵌入/n-gram");
  for (int l = 0; l < nlay; l++) {
    const LayerW& L = mw_.L[l];
    if (l == 1) {
      p_ngx<<<480, B, 0, s>>>(png_, ngs_, T); gem(G_S8B, mw_.ple.key, mw_.ple.keys, pb.X, pb.A, RG * 4, D, 2); gem(G_S8F, mw_.ple.val, mw_.ple.vals, pb.X, pb.YSH, RG, D, 4);
      p_ple1<<<(T + 7) / 8, B, 0, s>>>(P, pb.INJ[ij]); p_ple2<<<960, B, 0, s>>>(P); p_pring<<<96, B, 0, s>>>(P); lap("PLE");
    }
    hc(L.ha, l > 1); probe(l, 0, true);
    if (is_attn(l)) {
      attn_in(L, l >> 2, true); const bool sp = ((p0 + T) >> 2) > IDX_TOPK; if (sp) { for (int tb = 0; tb < T; tb += NSM * SG) p_sel<<<std::min(NSM, (T - tb + SG - 1) / SG), B, sizeof(ShSel), s>>>(L, P, l >> 2, tb); lap("QSA 選塊"); }
      const int na = (T + AG - 1) / AG * 2; if (sp) p_attn<true><<<na, B, sizeof(ShAtt), s>>>(P, l >> 2); else p_attn<false><<<na, B, sizeof(ShAtt), s>>>(P, l >> 2); lap("QSA 注意力");
      gemm8_run<128>(L.out, wso_[l], pb.Y, pb.XO, RG, T, s); lap("out_proj");
    } else {
      gemm8_run<64>(L.inp, wsi_[l], pb.X, pb.A, GINP_G, T, s); lap("GDN in_proj"); gem(G_BF, L.ba, nullptr, pb.X, pb.BA, 4, D, 4); lap("GDN ba"); p_hist<<<48, B, 0, s>>>(P, l - (l >> 2)); lap("GDN hist"); p_scan<<<GV, SCW * 32, sizeof(ShScan), s>>>(L, P, l - (l >> 2)); lap("GDN scan"); p_ring<<<48, B, 0, s>>>(P, l - (l >> 2)); lap("GDN ring");
      gemm8_run<128>(L.out, wso_[l], pb.Y, pb.XO, RG, T, s); lap("out_proj");
    }
    probe(l, 1, false); hc(L.hm, true); probe(l, 2, true);
    for (int tb = 0; tb < T; tb += 2048) { const int nt = std::min(2048, T - tb); gemm_run(G_S8F, L.sh, L.shs, pb.X + (size_t)tb * D, pb.YSH, 80, D, 4, nt, s); p_route1<<<(nt + 23) / 24, B, 0, s>>>(L, tb, nt); }   // 子批共用同一塊 YSH,使其不離開 L2
    p_route2<<<1, 256, 0, s>>>(ni); p_route3<<<48, B, 0, s>>>(T); gem(G_SHD, L.shd, L.shds, pb.XS, pb.XO, RG, DFF, 2); lap("共享專家/路由");
    p_x4<<<96, B, 0, s>>>(T); p_expG<<<ni * 3, EW * 32, sizeof(ShEg), s>>>(L); lap("專家 gate/up"); if (T > 5120) p_expH<1><<<ni * 6, EW * 32, sizeof(ShEh), s>>>(L, ni); else p_expH<2><<<ni * 3, EW * 32, sizeof(ShEh), s>>>(L, ni); lap("專家 down"); probe(l, 3, false);
  }
  if (nlay == NLAYER) {   // MTP 層的 KV
    p_upd<<<480, B, 0, s>>>(T, pb.INJ[ij]); if (next < 0) p_hout<<<11, B, 0, s>>>(T - 1); if (pre_probe) { hc(mw_.fin, false); probe(NLAYER, 0, true); }   // 驗證用:每個位置的最終輸出
    constexpr size_t SG5 = (size_t)TPAD * D; p_mtx<<<T, B, 0, s>>>(pemb_ + D, T); for (int c = 0; c < 5; c++) gem(G_S8F, c < 4 ? mw_.fch : mw_.fce, c < 4 ? mw_.fchs : mw_.fces, pb.A + c * SG5, pb.CUR + c * SG5, RG, D, 4);
    p_mth<<<480, B, 0, s>>>(T); hc(mw_.L[NLAYER].ha, false); attn_in(mw_.L[NLAYER], NLAYER >> 2, false); lap("MTP");
  }
  CK(cudaStreamSynchronize(s)); CK(cudaGetLastError()); pos_ += T; acc_ = 0; lastn_ = 0; last_us = (now() - t0) * 1e6;
}
}  // namespace q4
