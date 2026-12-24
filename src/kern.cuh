// 單一常駐 megakernel 的裝置端程式碼。
//
// 48 blocks (= 48 SM) × (24 計算 warps + NPFW 預抓 warps)。階段之間用 kernel 內的全域 barrier (~0.7us),不用 kernel launch (~2us+)。
// 一次前向同時處理 N 個連續位置(1 個已確定 token + N-1 個草稿),稠密權重只從 DRAM 讀一次。
// 殘差流 h 分散常駐在各 SM 的 shared memory:hidden 列組 r (16 列) 歸 SM r % 48。
#pragma once
#include "state.h"
#define DEV __device__ __forceinline__

namespace q4 {
constexpr float P64 = 18446744073709551616.f;   // 2^64:先放大 x,避免與 2^-120 的權重相乘落入 denormal
constexpr float IP64 = 1.f / P64;
constexpr float P62 = 4611686018427387904.f;    // 2^62
constexpr float P120 = 1.329227995784915872903807060280344576e36f;
constexpr float EPS = 1e-6f, NINF = -3.0e38f;

static __constant__ ModelW MW;
static __constant__ Glob GB;
static __constant__ SeqS SQ;

// ---------------------------------------------------------------- 小工具
DEV void bsync() { asm volatile("bar.sync 0, 768;" ::: "memory"); }       // 只有計算 warps 參與,不含預抓 warps
DEV void bsync_all() { asm volatile("bar.sync 1, %0;" :: "n"(NTHR + 32 * NPFW) : "memory"); }
// 串流資料 (權重、GDN 狀態) 用完即丟:標成 L2 evict_first,免得「預抓一次、使用一次」後的廢線擠掉剛預抓、還沒用到的線。
// 實測:計算端用一般載入時,預抓領先 8 MiB 就開始失誤;用 evict_first 可領先到 14 MiB (L2 共 24 MiB)。
DEV uint64_t polf() { uint64_t p; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
DEV uint4 lds4(const void* p, uint64_t pol) { uint4 v; asm volatile("ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol)); return v; }
DEV uint2 lds2(const void* p, uint64_t pol) { uint2 v; asm volatile("ld.global.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;" : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol)); return v; }
DEV uint32_t lds1(const void* p, uint64_t pol) { uint32_t v; asm volatile("ld.global.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol)); return v; }
DEV void sts4(void* p, float4 v, uint64_t pol) { asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory"); }
DEV float4 lds4f(const void* p, uint64_t pol) { const uint4 v = lds4(p, pol); return make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w)); }
DEV uint32_t ldg32(const char* p) { uint32_t v; asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
DEV float asf(uint32_t u) { return __uint_as_float(u); }
DEV float b2f(uint16_t b) { return asf((uint32_t)b << 16); }
DEV uint32_t f2b(float f) { uint32_t u = __float_as_uint(f); return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16; }   // BF16, round-to-nearest-even
DEV float sigm(float x) { float e, r; asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(x * -1.4426950408889634f)); asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(1.f + e)); return r; }   // 相對誤差 < 2e-6,無慢路徑分支
DEV float silu(float x) { return x * sigm(x); }
DEV float softplus(float x) { return x > 20.f ? x : log1pf(expf(x)); }
// float -> 保序的無號整數鍵;0 等同「負無限大」,故最大值緩衝可與加總緩衝一起清零
DEV uint32_t fkey(float f) { int i = __float_as_int(f); return (uint32_t)(i ^ ((i >> 31) & 0x7fffffff)) ^ 0x80000000u; }
DEV float unkey(uint32_t u) { int i = (int)(u ^ 0x80000000u); return __int_as_float(i ^ ((i >> 31) & 0x7fffffff)); }
DEV float4 ld4(const float* p) { return *(const float4*)p; }
DEV void st4(float* p, float4 v) { *(float4*)p = v; }
DEV float sxr(float v, int m) { return __shfl_xor_sync(~0u, v, m); }
DEV float wsum(float v) {
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) v += sxr(v, m);
  return v;
}

// ---------------------------------------------------------------- 權重位元 -> float
DEV void up8(uint32_t w, float* o) {   // FP8 E4M3;結果 = 真值 * 2^-120
  o[0] = asf((uint32_t)((int)(w << 24) >> 4) & 0x87F00000u); o[1] = asf((uint32_t)((int)(w << 16) >> 4) & 0x87F00000u);
  o[2] = asf((uint32_t)((int)(w << 8) >> 4) & 0x87F00000u);  o[3] = asf((uint32_t)((int)w >> 4) & 0x87F00000u);
}
DEV float up4(uint32_t w, int p) { return asf((uint32_t)((int)(w << (28 - 4 * p)) >> 6) & 0x81C00000u); }   // FP4 E2M1;真值 * 2^-126
DEV void us8(uint32_t w, float* o) {   // S8 符號-絕對值:7 位絕對值放進 denormal 尾數高位;結果 = 真值 * 2^-133
  o[0] = asf((uint32_t)((int)(w << 24) >> 8) & 0x807F0000u); o[1] = asf((uint32_t)((int)(w << 16) >> 8) & 0x807F0000u);
  o[2] = asf((uint32_t)((int)(w << 8) >> 8) & 0x807F0000u);  o[3] = asf((uint32_t)((int)w >> 8) & 0x807F0000u);
}
DEV float sc8(uint32_t c) { return asf(S8_BASE + (69u << 23) + ((c & 255u) << 20)); }   // S8 尺度 * 2^133 / 2^64 (x 已乘 2^64)
DEV float ui4(uint32_t w, int p) { uint32_t v = p <= 4 ? (w << (19 - 4 * p)) : (w >> (4 * p - 19)); return asf((v & 0x780000u) | 0x41800000u); }   // int4 (存成 +8) -> 24 + v
DEV void ubf(uint4 v, float* f) {
  f[0] = asf(v.x << 16); f[1] = asf(v.x & 0xFFFF0000u); f[2] = asf(v.y << 16); f[3] = asf(v.y & 0xFFFF0000u);
  f[4] = asf(v.z << 16); f[5] = asf(v.z & 0xFFFF0000u); f[6] = asf(v.w << 16); f[7] = asf(v.w & 0xFFFF0000u);
}
DEV float dot4(const float* f, float4 x, float a) { a = fmaf(f[0], x.x, a); a = fmaf(f[1], x.y, a); a = fmaf(f[2], x.z, a); return fmaf(f[3], x.w, a); }

// ---------------------------------------------------------------- 每 SM 的 shared memory
#ifndef Q4_PFR
#define Q4_PFR 24
#endif
constexpr int PFR = Q4_PFR;   // 每個預抓 warp 每批的 1 KiB 區塊數 (每個佔一個暫存器)
template <int N> struct alignas(16) Sm {
  float h[3][4][16][N];                    // 殘差流的本地切片(整個 kernel 期間常駐)
  float xo[3][16][N];                      // 上一個 block 的輸出(本地列)
  float inj[4][N], nc[4][N];
  float red[NWARP][16][N < 2 ? 2 : N];     // warp 間歸約暫存
  float xs[4][N];
  int pe[8 * N], pn[8 * N]; float pw[8 * N];   // (專家, 列, 權重) 依專家編號排序
  uint64_t pfq[NPFW][PFR]; uint32_t dem, routed, sink; int ug[2], uh[4];          // 預抓節流: 計算端已發出需求的 KiB 位置、已完成路由的層數;G/H 各輪的不重複專家數
  union {
    alignas(16) float x[N][4096];
    alignas(16) float hx[N][3][4][16];
    struct { alignas(16) float kq[6][N][2][128]; alignas(16) float pk[6][NMAX][128]; float kk[6][N][N], qk[6][N][N], gam[6][N], bet[6][N], pc[6][NMAX], pc0[6], pr[6][4][16][2 * N]; } d;
    alignas(16) float q[N][16][256];
    struct { alignas(16) float y[8 * N][512]; alignas(16) float ys[N][512]; } e;
    struct { alignas(16) float q[N][4][128]; uint32_t bins[N][SBINS]; } ix;
    struct { alignas(16) float x[4][2048]; alignas(16) float e[1][2048]; } m;
  };
  union {
    struct { float v[6][16][N], z[6][16][N]; } g;
    alignas(16) float att[N][16][44];
    float dn[8 * N][3][16];
    float mr[NWARP][16][4];
    uint32_t bins[N][LBINS];
  };
};

template <int N> DEV void adv(Sm<N>& S, int tid, uint32_t kib) { if (tid == 0) *(volatile uint32_t*)&S.dem = S.dem + kib; }

struct Th { int tid, w, lane, g, q, s; uint32_t tgt; volatile uint32_t* ctr; int prof; };
DEV uint64_t gtime() { uint64_t v; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v)); return v; }
DEV void stamp(const Th& t, int tag) { if (t.prof && t.s == 0) { uint64_t k = ++GB.prof[0]; GB.prof[k] = (uint64_t)tag << 56 | (gtime() & ((1ull << 56) - 1)); } }

// 全域 barrier。fence 由 thread 0 執行,透過 bsync 的同步關係涵蓋整個 block
DEV void gbar(Th& t, int tag) {
  bsync();
  t.tgt += NSM;
  if (t.tid == 0) { __threadfence(); atomicAdd((uint32_t*)t.ctr, 1u); while (*t.ctr < t.tgt) {} __threadfence(); stamp(t, tag); }
  bsync();
}
// 全部 SM 的 threads 分攤清零
DEV void zdist(const Th& t, float* p, int cnt) { for (int i = t.s * NTHR + t.tid; i < cnt; i += NSM * NTHR) p[i] = 0.f; }

// ---------------------------------------------------------------- 「16 列 × T tiles」GEMV 任務(一個 warp)
// 結果:4 條 q lane 都拿到列 g (a0) 與列 g+8 (a1)
template <int N> DEV void quad(float* a0, float* a1) {
#pragma unroll
  for (int n = 0; n < N; n++) { a0[n] += sxr(a0[n], 1); a1[n] += sxr(a1[n], 1); a0[n] += sxr(a0[n], 2); a1[n] += sxr(a1[n], 2); }
}
// MXFP8;x 已乘 2^64。w:本 lane 首個 tile,ts:tile 間距(uint4),欄 tile k = k0 + kst*t,sc:本 lane 的尺度字組
template <int N, int T> DEV void task_fp8(const Th& t, const uint4* __restrict__ w, size_t ts, int k0, int kst, const uint32_t* __restrict__ sc, const float (*x)[4096], float* a0, float* a1, uint32_t* dem, uint32_t kib) {
  constexpr int W = T / 16; uint32_t s[2 * W]; const uint64_t pol = polf();
  if constexpr (W >= 2) {
#pragma unroll
    for (int i = 0; i < 2 * W; i += 4) { const uint4 v = lds4(sc + i, pol); s[i] = v.x; s[i + 1] = v.y; s[i + 2] = v.z; s[i + 3] = v.w; }
  } else { const uint2 v = lds2(sc, pol); s[0] = v.x; s[1] = v.y; }
#pragma unroll
  for (int n = 0; n < N; n++) a0[n] = a1[n] = 0.f;
#pragma unroll 1
  for (int t4 = 0; t4 < T / 4; t4++) {
    uint4 v[4]; if (t.tid == 0) *(volatile uint32_t*)dem = *dem + kib;
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = lds4(w + (size_t)(t4 * 4 + j) * ts, pol);
    // 尺度分散在 4 條 q lane:t4 屬於 q = t4 / W 的那條
    uint32_t sa = s[0], sb = s[W];
#pragma unroll
    for (int i = 1; i < W; i++) if (t4 % W == i) { sa = s[i]; sb = s[W + i]; }
    const int src = (t.lane & ~3) | (t4 / W); sa = __shfl_sync(~0u, sa, src); sb = __shfl_sync(~0u, sb, src);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float f0[4], f1[4], f2[4], f3[4]; up8(v[j].x, f0); up8(v[j].y, f1); up8(v[j].z, f2); up8(v[j].w, f3);
      const float b0 = asf((((sa >> (8 * j)) & 255u) + 56u) << 23), b1 = asf((((sb >> (8 * j)) & 255u) + 56u) << 23);   // 2^(e-127) * 2^56 (= 2^120 / 2^64)
      const int col = 32 * (k0 + kst * (t4 * 4 + j)) + 4 * t.q;
#pragma unroll
      for (int n = 0; n < N; n++) {
        const float4 xa = ld4(&x[n][col]), xb = ld4(&x[n][col + 16]);
        a0[n] = fmaf(dot4(f2, xb, dot4(f0, xa, 0.f)), b0, a0[n]); a1[n] = fmaf(dot4(f3, xb, dot4(f1, xa, 0.f)), b1, a1[n]);
      }
    }
  }
  quad<N>(a0, a1);
}
// S8 × 4 tiles(累加,不含 quad);x 已乘 2^64。sc:列 g 的 4 個尺度 | 列 g+8 的 4 個尺度(4 條 q lane 讀同一份)
template <int N, int C> DEV void core_s8(const Th& t, const uint4* __restrict__ w, size_t ts, int k0, int kst, uint2 sc, const float (*x)[C], float* a0, float* a1) {
  uint4 v[4]; const uint64_t pol = polf();
#pragma unroll
  for (int j = 0; j < 4; j++) v[j] = lds4(w + (size_t)j * ts, pol);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    float f0[4], f1[4], f2[4], f3[4]; us8(v[j].x, f0); us8(v[j].y, f1); us8(v[j].z, f2); us8(v[j].w, f3);
    const float b0 = sc8(sc.x >> (8 * j)), b1 = sc8(sc.y >> (8 * j)); const int col = 32 * (k0 + kst * j) + 4 * t.q;
#pragma unroll
    for (int n = 0; n < N; n++) { const float4 xa = ld4(&x[n][col]), xb = ld4(&x[n][col + 16]); a0[n] = fmaf(dot4(f2, xb, dot4(f0, xa, 0.f)), b0, a0[n]); a1[n] = fmaf(dot4(f3, xb, dot4(f1, xa, 0.f)), b1, a1[n]); }
  }
}
template <int N, int T> DEV void task_bf16(const Th& t, const uint4* __restrict__ w, size_t ts, int k0, int kst, const float (*x)[4096], float* a0, float* a1) {
#pragma unroll
  for (int n = 0; n < N; n++) a0[n] = a1[n] = 0.f;
#pragma unroll 1
  for (int t4 = 0; t4 < T; t4 += 4) {
    uint4 v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = lds4(w + (size_t)(t4 + j) * ts, polf());
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int col = 16 * (k0 + kst * (t4 + j)) + 2 * t.q; float f[8]; ubf(v[j], f);   // x: 列 g 欄 0,1 | y: 列 g+8 欄 0,1 | z: 列 g 欄 8,9 | w: 列 g+8 欄 8,9
#pragma unroll
      for (int n = 0; n < N; n++) { const float2 xa = *(const float2*)&x[n][col], xb = *(const float2*)&x[n][col + 8];
        a0[n] = fmaf(f[5], xb.y, fmaf(f[4], xb.x, fmaf(f[1], xa.y, fmaf(f[0], xa.x, a0[n])))); a1[n] = fmaf(f[7], xb.y, fmaf(f[6], xb.x, fmaf(f[3], xa.y, fmaf(f[2], xa.x, a1[n])))); }
    }
  }
  quad<N>(a0, a1);
}
// NVFP4 × 單一向量 x (已乘 2^64);8 tiles 一組共用一次尺度載入。回傳值需再乘 2^62 * 全域尺度
template <int T8> DEV void task_fp4(const Th& t, const uint4* __restrict__ w, size_t ts, const uint4* __restrict__ sc, size_t ss, const float* x, float& r0, float& r1, uint32_t* dem, uint32_t kib) {
  float a0 = 0.f, a1 = 0.f;
#pragma unroll 1
  for (int c = 0; c < T8; c++) {
    if (t.tid == 0) *(volatile uint32_t*)dem = *dem + kib;
    const uint64_t pol = polf(); const uint4 sv = lds4(sc + (size_t)c * ss, pol); const uint32_t sw[4] = {sv.x, sv.y, sv.z, sv.w};
#pragma unroll 1
    for (int hf = 0; hf < 2; hf++) {
      uint4 v[4];
#pragma unroll
      for (int j = 0; j < 4; j++) v[j] = lds4(w + (size_t)(c * 8 + hf * 4 + j) * ts, pol);
      const int src = hf ? (t.lane | 1) : (t.lane & ~1);
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const uint32_t sb = __shfl_sync(~0u, sw[j], src);
        const float s0 = asf((sb & 255u) << 20) * P120, s1 = asf((sb << 12) & 0x0FF00000u) * P120, s2 = asf((sb << 4) & 0x0FF00000u) * P120, s3 = asf((sb >> 4) & 0x0FF00000u) * P120;
        const int col = 64 * (c * 8 + hf * 4 + j) + 8 * t.q;
        const float4 xa = ld4(x + col), xb = ld4(x + col + 4), xc = ld4(x + col + 32), xd = ld4(x + col + 36);
        const float X[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w}, Y[8] = {xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w};
        float p0 = 0, p1 = 0, p2 = 0, p3 = 0;
#pragma unroll
        for (int p = 0; p < 8; p++) { p0 = fmaf(up4(v[j].x, p), X[p], p0); p1 = fmaf(up4(v[j].y, p), X[p], p1); p2 = fmaf(up4(v[j].z, p), Y[p], p2); p3 = fmaf(up4(v[j].w, p), Y[p], p3); }
        a0 = fmaf(p2, s2, fmaf(p0, s0, a0)); a1 = fmaf(p3, s3, fmaf(p1, s1, a1));
      }
    }
  }
  a0 += sxr(a0, 1); a1 += sxr(a1, 1); r0 = a0 + sxr(a0, 2); r1 = a1 + sxr(a1, 2);
}

// ---------------------------------------------------------------- 共用小階段
// dst[n][c0 + c] = src[n*C + c] * f(n, c)
template <int N, int C, class F> DEV void load_x(const Th& t, const float* src, float (*x)[4096], int c0, F f) {
  for (int i = t.tid; i < N * C / 4; i += NTHR) { const int n = i / (C / 4), c = (i % (C / 4)) * 4; const float4 v = ld4(src + (size_t)n * C + c), m = f(n, c); st4(&x[n][c0 + c], make_float4(v.x * m.x, v.y * m.y, v.z * m.z, v.w * m.w)); }
}
// 向量前 64 維做 RoPE;每 lane 持有連續 E 維
template <int E> DEV void rope(const Th& t, float* v, const float* c, const float* s) {
  constexpr int HL = 32 / E;
#pragma unroll
  for (int d = 0; d < E; d++) { const float o = sxr(v[d], HL); if (t.lane < 2 * HL) { const int k = (t.lane & (HL - 1)) * E + d; v[d] = t.lane < HL ? v[d] * c[k] - o * s[k] : v[d] * c[k] + o * s[k]; } }
}
template <int E> DEV void vnorm(float* v, const float* w, const Th& t, float extra = 1.f) {   // RMSNorm(1+w),整個 warp 一個向量
  float ss = 0;
#pragma unroll
  for (int d = 0; d < E; d++) ss += v[d] * v[d];
  ss = rsqrtf(wsum(ss) * (1.f / (32 * E)) + EPS) * extra;
#pragma unroll
  for (int d = 0; d < E; d++) v[d] *= ss * w[t.lane * E + d];
}
DEV uint4 pack8bf(const float* v) { return make_uint4(f2b(v[0]) | f2b(v[1]) << 16, f2b(v[2]) | f2b(v[3]) << 16, f2b(v[4]) | f2b(v[5]) << 16, f2b(v[6]) | f2b(v[7]) << 16); }

template <int N> DEV void dump_x(const Th& t, int l, int k) { for (int i = t.s * NTHR + t.tid; i < N * D; i += NSM * NTHR) GB.dbg[((size_t)(l * 5 + k) * NMAX + i / D) * HS + i % D] = GB.X[i]; }
template <int N> DEV void dump_xo(const Th& t, const Sm<N>& S, int l, int k) { if (t.tid < 48) { const int sl = t.tid >> 4, i = t.tid & 15, r = t.s + NSM * sl; if (r < RG) for (int n = 0; n < N; n++) GB.dbg[((size_t)(l * 5 + k) * NMAX + n) * HS + r * 16 + i] = S.xo[sl][i][n]; } }

// ---------------------------------------------------------------- Hyper-connection
// 前半:h += xo*inj;各流範數歸約;down 投影 -> GB.down。含 2 個 barrier
template <int N> DEV void hc_a(Th& t, Sm<N>& S, const HcW& W, bool prev, float* hsave) {
  const int slot = t.tid >> 6, c = (t.tid >> 4) & 3, i = t.tid & 15, r = t.s + NSM * slot; const bool own = t.tid < 192 && r < RG;
  float sq[N];
#pragma unroll
  for (int n = 0; n < N; n++) { float v = 0; if (own) { v = S.h[slot][c][i][n]; if (prev) { v = fmaf(S.xo[slot][i][n], S.inj[c][n], v); S.h[slot][c][i][n] = v; } if (hsave) hsave[(size_t)n * HS + (r * 4 + c) * 16 + i] = v; } sq[n] = v * v; }
  if (t.w < 6) {
#pragma unroll
    for (int m = 1; m < 16; m <<= 1)
#pragma unroll
      for (int n = 0; n < N; n++) sq[n] += sxr(sq[n], m);
    if ((t.lane & 15) == 0) for (int n = 0; n < N; n++) S.red[t.w][t.lane >> 4][n] = sq[n];
  }
  zdist(t, GB.down, DNG * 16 * NMAX);
  const float nw = own ? W.nw[(r * 4 + c) * 16 + i] : 0.f;   // hc_norm 的 1+w
  bsync();
  if (t.tid < 4 * N) { const int cc = t.tid / N, n = t.tid % N; float v = 0; for (int k = 0; k < 3; k++) v += S.red[k * 2 + (cc >> 1)][cc & 1][n]; atomicAdd(&GB.z[(Z_SSQ + cc) * NMAX + n], v); }
  gbar(t, T_A0);
  if (t.tid < 4 * N) { const int cc = t.tid / N, n = t.tid % N; S.nc[cc][n] = rsqrtf(GB.z[(Z_SSQ + cc) * NMAX + n] * (1.f / D) + EPS); }
  bsync();
  if (own) for (int n = 0; n < N; n++) S.hx[n][slot][c][i] = S.h[slot][c][i][n] * S.nc[c][n] * nw * P64;
  bsync();
  adv(S, t.tid, K_DN);
  if (t.w < DNG) {
    float a0[N], a1[N];
#pragma unroll
    for (int n = 0; n < N; n++) a0[n] = a1[n] = 0.f;
    const uint64_t pol = polf(); uint4 v[6]; uint32_t sc[6]; const int ns = t.s + 2 * NSM < RG ? 3 : 2;
#pragma unroll
    for (int k = 0; k < 6; k++) if ((k >> 1) < ns) { const size_t ti = ((size_t)(t.s + NSM * (k >> 1)) * 2 + (k & 1)) * DNG + t.w; v[k] = lds4(W.dn + ti * 32 + t.lane, pol); sc[k] = lds1(W.dns + ti * 8 + t.g, pol); }
#pragma unroll
    for (int k = 0; k < 6; k++) if ((k >> 1) < ns) {
      float f0[4], f1[4], f2[4], f3[4]; us8(v[k].x, f0); us8(v[k].y, f1); us8(v[k].z, f2); us8(v[k].w, f3); const int sl = k >> 1, cp = k & 1;
      const float s0 = sc8(sc[k]), s1 = sc8(sc[k] >> 8), s2 = sc8(sc[k] >> 16), s3 = sc8(sc[k] >> 24);
#pragma unroll
      for (int n = 0; n < N; n++) { const float4 xa = ld4(&S.hx[n][sl][2 * cp][4 * t.q]), xb = ld4(&S.hx[n][sl][2 * cp + 1][4 * t.q]);
        a0[n] = fmaf(dot4(f2, xb, 0.f), s2, fmaf(dot4(f0, xa, 0.f), s0, a0[n])); a1[n] = fmaf(dot4(f3, xb, 0.f), s3, fmaf(dot4(f1, xa, 0.f), s1, a1[n])); }
    }
    quad<N>(a0, a1); const int row = t.w * 16 + t.g + 8 * t.q;
    if (t.q < 2 && row < 260) for (int n = 0; n < N; n++) atomicAdd(&GB.down[row * NMAX + n], t.q ? a1[n] : a0[n]);
  }
  gbar(t, T_A1);
}
// 後半:up 投影 + sigmoid 混合 -> GB.X;順便算 inj。含 1 個 barrier
template <int N> DEV void hc_b(Th& t, Sm<N>& S, const HcW& W, bool inject) {
  zdist(t, GB.z, Z_ROWS * NMAX);
  if (t.tid < 256) for (int n = 0; n < N; n++) S.x[n][t.tid] = silu(GB.down[t.tid * NMAX + n] * 0.25f) * P64;
  if (inject && t.tid >= 256 && t.tid < 260) for (int n = 0; n < N; n++) S.inj[t.tid - 256][n] = 2.f * sigm(GB.down[t.tid * NMAX + n] * 0.25f);
  bsync();
  const int slot = t.w >> 3, c = (t.w >> 1) & 3, part = t.w & 1, r = t.s + NSM * slot, i = t.g + 8 * (t.q & 1); const bool own = r < RG;
  float a0[N], a1[N], nw = 0;
#pragma unroll
  for (int n = 0; n < N; n++) a0[n] = a1[n] = 0.f;
  adv(S, t.tid, K_UP);
  if (own) { nw = W.nw[(r * 4 + c) * 16 + i]; const size_t rc = r * 4 + c; core_s8<N, 4096>(t, W.up + (rc * 8 + part) * 32 + t.lane, 64, part, 2, lds2(W.ups + (rc * 2 + part) * 8 + t.g, polf()), S.x, a0, a1); quad<N>(a0, a1); }
  if (own && t.q < 2) for (int n = 0; n < N; n++) S.red[t.w][i][n] = t.q ? a1[n] : a0[n];
  bsync();
  if (own && part == 0 && t.q < 2) for (int n = 0; n < N; n++) a0[n] = sigm(S.red[t.w][i][n] + S.red[t.w + 1][i][n]) * S.h[slot][c][i][n] * S.nc[c][n] * nw * 0.25f;
  bsync();
  if (own && part == 0 && t.q < 2) for (int n = 0; n < N; n++) S.red[t.w][i][n] = a0[n];
  bsync();
  if (own && (t.w & 7) == 0 && t.q < 2) for (int n = 0; n < N; n++) GB.X[(size_t)n * D + r * 16 + i] = S.red[t.w][i][n] + S.red[t.w + 2][i][n] + S.red[t.w + 4][i][n] + S.red[t.w + 6][i][n];
  gbar(t, T_HB);
}

// 輸出投影 (4096 -> 2048, MXFP8);x 已備妥於 S.x,結果留在本地 S.xo
template <int N> DEV void out_proj(Th& t, Sm<N>& S, const LayerW& L) {
  const int slot = t.w >> 3, part = t.w & 7, r = t.s + NSM * slot; float a0[N], a1[N];
  if (r < RG) { const size_t k = ((size_t)part * RG + r) * 32 + t.lane; task_fp8<N, 16>(t, L.out + k, (size_t)8 * RG * 32, part, 8, L.outs + k * 2, S.x, a0, a1, &S.dem, K_OUT / 4);
    if (t.q < 2) for (int n = 0; n < N; n++) S.red[t.w][t.g + 8 * t.q][n] = t.q ? a1[n] : a0[n]; }
  bsync();
  if (t.tid < 48) { const int sl = t.tid >> 4, i = t.tid & 15; for (int n = 0; n < N; n++) { float v = 0; if (t.s + NSM * sl < RG) for (int p = 0; p < 8; p++) v += S.red[sl * 8 + p][i][n]; S.xo[sl][i][n] = v; } }
  bsync();
}

// ---------------------------------------------------------------- Gated DeltaNet
// 狀態 S 存「S_base + 上一步掛起的低秩更新」:先把被接受的 M 個更新折入,再對 N 個新位置做遞迴,因此推測失敗不需回滾。
template <int N> DEV void gdn(Th& t, Sm<N>& S, const LayerW& L, const StepP& P, int gli) {
  // C: in_proj (FP8, 12288 列) + b/a (BF16, 64 列)
  load_x<N, D>(t, GB.X, S.x, 0, [](int, int) { return make_float4(P64, P64, P64, P64); });
  bsync();
  const int nv = gdn_nv(t.s); float a0[N], a1[N]; float* ring = SQ.cring + (size_t)gli * CRING * GINP_G * 16;
  if (t.w < 16) {
    const int g = t.s + NSM * t.w; const size_t k = (size_t)g * 32 + t.lane;
    task_fp8<N, 64>(t, L.inp + k, (size_t)GINP_G * 32, 0, 1, L.inps + k * 8, S.x, a0, a1, &S.dem, K_GI / 16);
    if (t.q < 2) {
      const int row = t.g + 8 * t.q; int kind, idx; gdn_slot(t.s, t.w, kind, idx); if (t.q) for (int n = 0; n < N; n++) a0[n] = a1[n];
      if (kind == 2) for (int n = 0; n < N; n++) S.g.z[t.w - nv][row][n] = sigm(a0[n]);
      else {
        const float4 cw = lds4f(L.conv + g * 16 + row, polf()); float hist[N + 3];
        for (int k = 0; k < 3; k++) hist[k] = ring[(size_t)((P.pos + k - 3) & (CRING - 1)) * GINP_G * 16 + g * 16 + row];
        for (int n = 0; n < N; n++) { hist[n + 3] = a0[n]; ring[(size_t)((P.pos + n) & (CRING - 1)) * GINP_G * 16 + g * 16 + row] = a0[n]; }
        for (int n = 0; n < N; n++) { const float o = silu(cw.x * hist[n] + cw.y * hist[n + 1] + cw.z * hist[n + 2] + cw.w * hist[n + 3]); if (kind == 1) S.g.v[t.w][row][n] = o; else GB.qk[(size_t)n * 4096 + idx * 16 + row] = o; }
      }
    }
  } else if (t.w < 19) {
    const int i = t.s + NSM * (t.w - 16);
    if (i < 128) { const int g = i & 3, part = i >> 2; task_bf16<N, 4>(t, L.ba + ((size_t)part * 4 + g) * 32 + t.lane, (size_t)32 * 4 * 32, part, 32, S.x, a0, a1);
      if (t.q < 2) for (int n = 0; n < N; n++) atomicAdd(&GB.z[(Z_BA + g * 16 + t.g + 8 * t.q) * NMAX + n], (t.q ? a1[n] : a0[n]) * IP64); }
  }
  gbar(t, T_GC);
  adv(S, t.tid, K_GS);
  // D: 狀態更新。單元組 j (0..255) = 16 個 value 維;每 SM 至多 6 組
  const int M = P.acc; const size_t old = (size_t)P.par * NGL + gli, neu = (size_t)(P.par ^ 1) * NGL + gli;
  for (int k = t.w; k < 6 * N * 2; k += NWARP) {   // q/k 正規化 (每 head 128 維)
    const int i = k / (2 * N), n = (k >> 1) % N, wh = k & 1; if (i >= nv) continue; const int j = t.s + NSM * i, kh = j >> 4;
    float4 v = ld4(GB.qk + (size_t)n * 4096 + (wh ? 0 : 2048) + kh * 128 + t.lane * 4); float ss = rsqrtf(wsum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w) + EPS); if (wh) ss *= 0.08838834764831845f;
    v.x *= ss; v.y *= ss; v.z *= ss; v.w *= ss; st4(&S.d.kq[i][n][wh][t.lane * 4], v);
    if (!wh && j == kh * 16) st4(SQ.pk + (neu * NMAX + n) * 2048 + kh * 128 + t.lane * 4, v);
  }
  if (M > 0) for (int k = t.w; k < 6 * M; k += NWARP) { const int i = k / M, l = k % M; if (i >= nv) continue; st4(&S.d.pk[i][l][t.lane * 4], ld4(SQ.pk + (old * NMAX + l) * 2048 + ((t.s + NSM * i) >> 4) * 128 + t.lane * 4)); }
  if (t.tid < 6 * N) { const int i = t.tid / N, n = t.tid % N; if (i < nv) { const int j = t.s + NSM * i, vh = j >> 3;
      const float gm = expf(L.cst[vh] * softplus(GB.z[(Z_BA + 32 + vh) * NMAX + n] + L.cst[32 + vh])); S.d.gam[i][n] = gm; S.d.bet[i][n] = sigm(GB.z[(Z_BA + vh) * NMAX + n]); if ((j & 7) == 0) SQ.pg[(neu * NMAX + n) * 32 + vh] = gm; } }
  if (t.tid >= 256 && t.tid < 262) { const int i = t.tid - 256; if (i < nv) { const int vh = (t.s + NSM * i) >> 3; float c = 1.f; for (int l = M - 1; l >= 0; l--) { S.d.pc[i][l] = c; c *= SQ.pg[(old * NMAX + l) * 32 + vh]; } S.d.pc0[i] = c; } }
  const int gi = t.w >> 2, kp = t.w & 3, u = t.lane >> 1, hf = t.lane & 1, j0 = t.s + NSM * gi; constexpr size_t ES = 256 * 4 * 32; float4 st[4]; float dl[NMAX]; float4* sp = SQ.gs + (size_t)gli * 4 * ES + ((size_t)j0 * 4 + kp) * 32 + t.lane;
  if (gi < nv) {
#pragma unroll
    for (int e = 0; e < 4; e++) st[e] = lds4f(sp + e * ES, polf());
    for (int l = 0; l < M; l++) dl[l] = SQ.pd[(old * NMAX + l) * 4096 + j0 * 16 + u];
  }
  bsync();
  for (int k = t.w; k < 6 * N * N * 2; k += NWARP) {   // Gram: kk[n][l] (l<n), qk[n][l] (l<=n)
    const int i = k / (2 * N * N), rr = k % (2 * N * N), wh = rr & 1, n = (rr >> 1) / N, l = (rr >> 1) % N; if (i >= nv || l > n || (!wh && l == n)) continue;
    const float4 a = ld4(&S.d.kq[i][n][wh][t.lane * 4]), b = ld4(&S.d.kq[i][l][0][t.lane * 4]); const float d = wsum(a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w); if (t.lane == 0) (wh ? S.d.qk : S.d.kk)[i][n][l] = d;
  }
  if (gi < nv) {
    const int kd = kp * 32 + hf * 16;
    if (M > 0) {
      const float c0 = S.d.pc0[gi]; for (int l = 0; l < M; l++) dl[l] *= S.d.pc[gi][l];
#pragma unroll
      for (int e = 0; e < 4; e++) {
        st[e].x *= c0; st[e].y *= c0; st[e].z *= c0; st[e].w *= c0;
        for (int l = 0; l < M; l++) { const float4 k = ld4(&S.d.pk[gi][l][kd + 4 * e]); st[e].x = fmaf(k.x, dl[l], st[e].x); st[e].y = fmaf(k.y, dl[l], st[e].y); st[e].z = fmaf(k.z, dl[l], st[e].z); st[e].w = fmaf(k.w, dl[l], st[e].w); }
        sts4(sp + e * ES, st[e], polf());
      }
    }
#pragma unroll
    for (int n = 0; n < N; n++) {
      float a = 0, b = 0;
#pragma unroll
      for (int e = 0; e < 4; e++) { const float4 kv = ld4(&S.d.kq[gi][n][0][kd + 4 * e]), qv = ld4(&S.d.kq[gi][n][1][kd + 4 * e]); a += st[e].x * kv.x + st[e].y * kv.y + st[e].z * kv.z + st[e].w * kv.w; b += st[e].x * qv.x + st[e].y * qv.y + st[e].z * qv.z + st[e].w * qv.w; }
      a += sxr(a, 1); b += sxr(b, 1); if (!hf) { S.d.pr[gi][kp][u][2 * n] = a; S.d.pr[gi][kp][u][2 * n + 1] = b; }
    }
  }
  bsync();
  if (t.w < nv && t.lane < 16) {   // 小矩陣遞迴:每個 value 維獨立
    const int i = t.w, uu = t.lane, jj = t.s + NSM * i, vh = jj >> 3; float de[N], cl[N], c0 = 1.f; const float nw = L.cst[64 + (jj & 7) * 16 + uu];
    for (int n = 0; n < N; n++) {
      float p = 0, r = 0; for (int k = 0; k < 4; k++) { p += S.d.pr[i][k][uu][2 * n]; r += S.d.pr[i][k][uu][2 * n + 1]; } p *= c0; r *= c0;
      for (int l = 0; l < n; l++) { p += cl[l] * S.d.kk[i][n][l] * de[l]; r += cl[l] * S.d.qk[i][n][l] * de[l]; }
      const float gm = S.d.gam[i][n]; de[n] = S.d.bet[i][n] * (S.g.v[i][uu][n] - gm * p); const float o = gm * r + S.d.qk[i][n][n] * de[n];
      c0 *= gm; for (int l = 0; l < n; l++) cl[l] *= gm; cl[n] = 1.f;
      SQ.pd[(neu * NMAX + n) * 4096 + jj * 16 + uu] = de[n]; GB.Y[(size_t)n * 4096 + jj * 16 + uu] = o * nw * S.g.z[i][uu][n];
      float ss = o * o;
#pragma unroll
      for (int m = 1; m < 16; m <<= 1) ss += __shfl_xor_sync(0xffffu, ss, m);
      if (uu == 0) atomicAdd(&GB.z[(Z_YSS + vh) * NMAX + n], ss);
    }
  }
  gbar(t, T_GD);
  // E: 每 head RMSNorm 的純量 + out_proj
  load_x<N, 4096>(t, GB.Y, S.x, 0, [](int n, int c) { const float s = rsqrtf(GB.z[(Z_YSS + (c >> 7)) * NMAX + n] * (1.f / 128) + EPS) * P64; return make_float4(s, s, s, s); });
  bsync();
  out_proj<N>(t, S, L);
}

// ---------------------------------------------------------------- QSA(稀疏注意力)
struct TokSel { int nb, tail, n, nblk; bool sp; };   // 查詢 n 可見的 4-key 塊:≤512 塊時即全部,否則 top-512 塊;未滿的尾塊 (tail 個 key) 永遠可見,放在最後
DEV TokSel tsel(int pos, int n) { TokSel r; r.n = n; r.nb = (pos + n + 1) >> 2; r.tail = (pos + n + 1) & 3; r.sp = r.nb > IDX_TOPK; r.nblk = (r.sp ? IDX_TOPK : r.nb) + (r.tail != 0); return r; }
DEV int blkof(const TokSel& r, int i) { return !r.sp ? i : i < IDX_TOPK ? GB.sel[r.n * IDX_TOPK + i] : r.nb; }

// 直方圖由高往低累計,找第一個使累計 >= target 的 bin(整個 warp 合作)。above = 嚴格高於該 bin 的個數
template <int B> DEV void find_top(const Th& t, const uint32_t* h, int target, int& bin, int& above, bool desc) {
  constexpr int E = B / 32; int v[E], s = 0;
  for (int e = 0; e < E; e++) { const int k = t.lane * E + e; v[e] = h[desc ? B - 1 - k : k]; s += v[e]; }
  int pre = s;
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) { const int o = __shfl_up_sync(~0u, pre, m); if (t.lane >= m) pre += o; }
  pre -= s; int hit = B, ab = 0;
  for (int e = 0; e < E; e++) { if (hit == B && pre + v[e] >= target) { hit = t.lane * E + e; ab = pre; } pre += v[e]; }
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) { const int oh = __shfl_xor_sync(~0u, hit, m), oa = __shfl_xor_sync(~0u, ab, m); if (oh < hit) { hit = oh; ab = oa; } }
  bin = hit; above = ab;
}

template <int N> DEV void qsa_select(Th& t, Sm<N>& S, const StepP& P, int al) {
  const int nbl = (P.pos + N) >> 2; const uint16_t* ck = SQ.ck + (size_t)al * (SQ.ctx / 4) * IDX_D; const size_t SC = SQ.ctx / 4; uint32_t* za = (uint32_t*)GB.za;
  for (int i = t.tid; i < N * 128; i += NTHR) st4(&S.ix.q[0][0][0] + i * 4, ld4(GB.iq + i * 4));
  for (int i = t.tid; i < N * SBINS; i += NTHR) S.ix.bins[0][i] = 0;
  bsync();
  float mx[N]; for (int n = 0; n < N; n++) mx[n] = 0.f;
  for (int b0 = t.s + NSM * t.w; b0 < nbl; b0 += NSM * NWARP * 4) {
    uint2 v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) { const int b = b0 + j * NSM * NWARP; if (b < nbl) v[j] = *(const uint2*)(ck + (size_t)b * IDX_D + t.lane * 4); }
#pragma unroll
    for (int j = 0; j < 4; j++) { const int b = b0 + j * NSM * NWARP; if (b >= nbl) break;
      const float k[4] = {asf(v[j].x << 16), asf(v[j].x & 0xFFFF0000u), asf(v[j].y << 16), asf(v[j].y & 0xFFFF0000u)};
      for (int n = 0; n < N; n++) {
        const float r0 = dot4(k, ld4(&S.ix.q[n][0][t.lane * 4]), 0.f), r1 = dot4(k, ld4(&S.ix.q[n][1][t.lane * 4]), 0.f), r2 = dot4(k, ld4(&S.ix.q[n][2][t.lane * 4]), 0.f), r3 = dot4(k, ld4(&S.ix.q[n][3][t.lane * 4]), 0.f);
        const bool b4 = t.lane & 16, b3 = t.lane & 8; float a = (b4 ? r2 : r0) + sxr(b4 ? r0 : r2, 16), c = (b4 ? r3 : r1) + sxr(b4 ? r1 : r3, 16); float r = (b3 ? c : a) + sxr(b3 ? a : c, 8);
        r += sxr(r, 4); r += sxr(r, 2); r += sxr(r, 1); r = fmaxf(r, 0.f); r += sxr(r, 8); r += sxr(r, 16);
        if (t.lane == 0) { const bool vis = b < ((P.pos + n + 1) >> 2); GB.score[n * SC + b] = vis ? r : -1.f; if (vis) mx[n] = fmaxf(mx[n], r); }
      } }
  }
  if (t.lane == 0) for (int n = 0; n < N; n++) atomicMax(&za[A_SMAX + n], fkey(mx[n]));
  gbar(t, T_ASEL);
  float scl[N]; for (int n = 0; n < N; n++) { const float m = unkey(za[A_SMAX + n]); scl[n] = m > 0 ? (SBINS - 0.01f) / m : 0.f; }
  for (int b = t.s + NSM * t.tid; b < nbl; b += NSM * NTHR) for (int n = 0; n < N; n++) { const float v = GB.score[n * SC + b]; if (v >= 0) atomicAdd(&S.ix.bins[n][min(SBINS - 1, (int)(v * scl[n]))], 1u); }
  bsync();
  for (int i = t.tid; i < N * SBINS; i += NTHR) if (S.ix.bins[0][i]) atomicAdd(&za[A_H1 + i], S.ix.bins[0][i]);
  gbar(t, T_ASEL);
  for (int i = t.tid; i < N * SBINS; i += NTHR) S.ix.bins[0][i] = za[A_H1 + i];
  bsync();
  if (t.w < N) { int b, a; find_top<SBINS>(t, S.ix.bins[t.w], IDX_TOPK, b, a, true); if (t.lane == 0) { S.pe[t.w] = SBINS - 1 - b; S.pn[t.w] = a; } }
  bsync();
  for (int i = t.tid; i < N * SBINS; i += NTHR) S.ix.bins[0][i] = 0;
  bsync();
  for (int b = t.s + NSM * t.tid; b < nbl; b += NSM * NTHR) for (int n = 0; n < N; n++) { const float v = GB.score[n * SC + b]; if (v < 0) continue; const float f = v * scl[n]; if (min(SBINS - 1, (int)f) == S.pe[n]) atomicAdd(&S.ix.bins[n][min(SBINS - 1, max(0, (int)((f - S.pe[n]) * SBINS)))], 1u); }
  bsync();
  for (int i = t.tid; i < N * SBINS; i += NTHR) if (S.ix.bins[0][i]) atomicAdd(&za[A_H2 + i], S.ix.bins[0][i]);
  gbar(t, T_ASEL);
  for (int i = t.tid; i < N * SBINS; i += NTHR) S.ix.bins[0][i] = za[A_H2 + i];
  bsync();
  if (t.w < N) { int b, a; find_top<SBINS>(t, S.ix.bins[t.w], IDX_TOPK - S.pn[t.w], b, a, true); if (t.lane == 0) { S.pw[t.w] = SBINS - 1 - b; S.pn[t.w] += a; } }
  bsync();
  for (int b = t.s + NSM * t.tid; b < nbl; b += NSM * NTHR) for (int n = 0; n < N; n++) { const float v = GB.score[n * SC + b]; if (v < 0) continue;
    const float f = v * scl[n]; const int b1 = min(SBINS - 1, (int)f), b2 = min(SBINS - 1, max(0, (int)((f - b1) * SBINS))), sb = (int)S.pw[n]; int sl = -1;
    if (b1 > S.pe[n] || (b1 == S.pe[n] && b2 > sb)) sl = atomicAdd(&za[A_SCNT + 2 * n], 1u); else if (b1 == S.pe[n] && b2 == sb) sl = S.pn[n] + atomicAdd(&za[A_SCNT + 2 * n + 1], 1u);
    if (sl >= 0 && sl < IDX_TOPK) GB.sel[n * IDX_TOPK + sl] = b; }
  gbar(t, T_ASEL);
}

template <int N> DEV void qsa(Th& t, Sm<N>& S, const LayerW& L, const StepP& P, int al) {
  const int pos = P.pos; const bool sparse = ((pos + N) >> 2) > IDX_TOPK; float a0[N], a1[N];
  // C': q/gate/k/v (FP8) + indexer (BF16)
  load_x<N, D>(t, GB.X, S.x, 0, [](int, int) { return make_float4(P64, P64, P64, P64); });
  bsync();
  {
    const int part = t.w & 1, g = t.s + NSM * (t.w >> 1), row = t.g + 8 * (t.q & 1); const size_t k = ((size_t)part * AINP_G + g) * 32 + t.lane;
    task_fp8<N, 32>(t, L.inp + k, (size_t)2 * AINP_G * 32, part, 2, L.inps + k * 4, S.x, a0, a1, &S.dem, K_AI / 8);
    if (t.q < 2) for (int n = 0; n < N; n++) S.red[t.w][row][n] = t.q ? a1[n] : a0[n];
    if (sparse) adv(S, t.tid, K_IDX);
    const int nt = sparse ? 1280 : 256;   // 稠密模式只需 raw key (列組 32..39)
    for (int i = t.s + NSM * t.w; i < nt; i += NSM * NWARP) { const int gi = sparse ? i % 40 : 32 + (i & 7), pt = sparse ? i / 40 : i >> 3;
      task_bf16<N, 4>(t, L.idx + ((size_t)pt * IDX_G + gi) * 32 + t.lane, (size_t)32 * IDX_G * 32, pt, 32, S.x, a0, a1);
      if (t.q < 2) for (int n = 0; n < N; n++) atomicAdd(&GB.z[(Z_IDX + gi * 16 + row) * NMAX + n], (t.q ? a1[n] : a0[n]) * IP64); }
    bsync();
    if (!part && t.q < 2) for (int n = 0; n < N; n++) { const float v = S.red[t.w][row][n] + S.red[t.w + 1][row][n]; const int o = (g & 15) * 16 + row;
        if (g < 512) { if (g & 16) GB.ag[n * 4096 + (g >> 5) * 256 + o] = sigm(v); else GB.aq[n * 4096 + (g >> 5) * 256 + o] = v; } else GB.akv[n * 1024 + ((g - 512) >> 4) * 256 + o] = v; }
  }
  gbar(t, T_AC);
  // D1: K/V 寫入快取、indexer 區塊鍵與查詢
  zdist(t, GB.za, A_TOTAL);
  const size_t kbase = (size_t)al * SQ.ctx;
  if (t.s == 0 && t.w < 2 * N) { const int n = t.w >> 1, kh = t.w & 1; float v[8]; for (int d = 0; d < 8; d++) v[d] = GB.akv[n * 1024 + kh * 256 + t.lane * 8 + d]; vnorm<8>(v, L.cst + 256, t); rope<8>(t, v, P.c[n], P.s[n]); *(uint4*)(SQ.K + ((kbase + pos + n) * 2 + kh) * 256 + t.lane * 8) = pack8bf(v); }
  if (t.s == 1 && t.w < 2 * N) { const int n = t.w >> 1, kh = t.w & 1; float v[8]; for (int d = 0; d < 8; d++) v[d] = GB.akv[n * 1024 + 512 + kh * 256 + t.lane * 8 + d]; uint16_t* o = SQ.V + ((kbase + pos + n) / 4 * 2 + kh) * 1024 + t.lane * 32 + ((pos + n) & 3); for (int d = 0; d < 8; d++) o[d * 4] = f2b(v[d]); }
  if (t.s == 2 && t.w < N) {
    const int n = t.w, p = pos + n; float* ir = SQ.iring + (size_t)al * IRING * IDX_D; float v[4] = {0, 0, 0, 0};
    for (int d = 0; d < 4; d++) ir[(p & (IRING - 1)) * IDX_D + t.lane * 4 + d] = GB.z[(Z_IDX + 512 + t.lane * 4 + d) * NMAX + n];
    if ((p & 3) == 3) {
      for (int k = p - 3; k <= p; k++) for (int d = 0; d < 4; d++) v[d] += 0.25f * (k >= pos ? GB.z[(Z_IDX + 512 + t.lane * 4 + d) * NMAX + k - pos] : ir[(k & (IRING - 1)) * IDX_D + t.lane * 4 + d]);
      vnorm<4>(v, L.cst + 640, t); rope<4>(t, v, P.bc, P.bs); *(uint2*)(SQ.ck + ((size_t)al * (SQ.ctx / 4) + (p >> 2)) * IDX_D + t.lane * 4) = make_uint2(f2b(v[0]) | f2b(v[1]) << 16, f2b(v[2]) | f2b(v[3]) << 16);
    }
  }
  if (sparse && t.s == 3 && t.w < 4 * N) { const int n = t.w >> 2, h = t.w & 3; float v[4]; for (int d = 0; d < 4; d++) v[d] = GB.z[(Z_IDX + h * 128 + t.lane * 4 + d) * NMAX + n]; vnorm<4>(v, L.cst + 512, t); rope<4>(t, v, P.c[n], P.s[n]); st4(GB.iq + (n * 4 + h) * 128 + t.lane * 4, make_float4(v[0], v[1], v[2], v[3])); }
  gbar(t, T_AD1);
  if (sparse) qsa_select<N>(t, S, P, al);
  // D2a: logits
  if (!sparse) adv(S, t.tid, pos);
  for (int i = t.w; i < 16 * N; i += NWARP) { const int n = i >> 4, h = i & 15; float v[8]; for (int d = 0; d < 8; d++) v[d] = GB.aq[n * 4096 + h * 256 + t.lane * 8 + d]; vnorm<8>(v, L.cst, t, 1.f / 16); rope<8>(t, v, P.c[n], P.s[n]); for (int d = 0; d < 8; d++) S.q[n][h][t.lane * 8 + d] = v[d]; }
  bsync();
  constexpr int TP = 24 / (4 * N); uint32_t* za = (uint32_t*)GB.za;
  if (t.w < 4 * N * TP) {
    const int tp = t.w / (4 * N), k = t.w % (4 * N), n = k >> 2, kh = (k >> 1) & 1, hh = k & 1; const TokSel ts = tsel(pos, n); const int nj = (ts.nblk - t.s + NSM - 1) / NSM;   // 本 SM 分到的塊數
    float q[4][8];
#pragma unroll
    for (int h = 0; h < 4; h++) { const float4 a = ld4(&S.q[n][kh * 8 + hh * 4 + h][t.lane * 8]), b = ld4(&S.q[n][kh * 8 + hh * 4 + h][t.lane * 8 + 4]); q[h][0] = a.x; q[h][1] = a.y; q[h][2] = a.z; q[h][3] = a.w; q[h][4] = b.x; q[h][5] = b.y; q[h][6] = b.z; q[h][7] = b.w; }
    float mx = NINF; const bool b4 = t.lane & 16, b3 = t.lane & 8; const int hd = kh * 8 + hh * 4 + (b4 ? 2 : 0) + (b3 ? 1 : 0);
#pragma unroll 1
    for (int j = tp; j < nj; j += TP) {
      const int gi = t.s + NSM * j, bk = blkof(ts, gi), nk = ts.tail && gi == ts.nblk - 1 ? ts.tail : 4; uint4 v[4];
#pragma unroll
      for (int b = 0; b < 4; b++) v[b] = *(const uint4*)(SQ.K + ((kbase + bk * 4 + b) * 2 + kh) * 256 + t.lane * 8);
#pragma unroll
      for (int b = 0; b < 4; b++) {
        float f[8], r[4]; ubf(v[b], f);
#pragma unroll
        for (int h = 0; h < 4; h++) { r[h] = 0;
#pragma unroll
          for (int d = 0; d < 8; d++) r[h] = fmaf(q[h][d], f[d], r[h]); }
        const float a = (b4 ? r[2] : r[0]) + sxr(b4 ? r[0] : r[2], 16), c = (b4 ? r[3] : r[1]) + sxr(b4 ? r[1] : r[3], 16); float z = (b3 ? c : a) + sxr(b3 ? a : c, 8); z += sxr(z, 4); z += sxr(z, 2); z += sxr(z, 1);
        if ((t.lane & 7) == 0) { if (b >= nk) z = NINF; S.att[n][hd][j * 4 + b] = z; mx = fmaxf(mx, z); }
      }
    }
    if ((t.lane & 7) == 0) atomicMax(&za[A_MAX + n * 16 + hd], fkey(mx));
  }
  gbar(t, T_AL);
  // D2b: softmax 權重 + V 加權和
  if (!sparse) adv(S, t.tid, pos);
  for (int i = t.w; i < 16 * N; i += NWARP) { const int n = i >> 4, h = i & 15; const TokSel ts = tsel(pos, n); const int nj = (ts.nblk - t.s + NSM - 1) / NSM * 4; const float m = unkey(za[A_MAX + n * 16 + h]); float z = 0; for (int j = t.lane; j < nj; j += 32) { const float e = expf(S.att[n][h][j] - m); S.att[n][h][j] = e; z += e; } z = wsum(z); if (t.lane == 0) atomicAdd(&GB.za[A_Z + n * 16 + h], z); }
  bsync();
  if (t.w < 4 * N) {
    const int n = t.w >> 2, kh = (t.w >> 1) & 1, hh = t.w & 1; const TokSel ts = tsel(pos, n); const int nj = (ts.nblk - t.s + NSM - 1) / NSM; float acc[4][8];
#pragma unroll
    for (int h = 0; h < 4; h++) for (int d = 0; d < 8; d++) acc[h][d] = 0.f;
#pragma unroll 1
    for (int j = 0; j < nj; j++) {
      const uint16_t* vp = SQ.V + ((kbase / 4 + blkof(ts, t.s + NSM * j)) * 2 + kh) * 1024 + t.lane * 32; uint4 v[4];   // 塊內 [維度][4 key]:每個 16-byte 向量是兩維 × 4 key
#pragma unroll
      for (int r = 0; r < 4; r++) v[r] = *(const uint4*)(vp + r * 8);
#pragma unroll
      for (int h = 0; h < 4; h++) { const float4 e = ld4(&S.att[n][kh * 8 + hh * 4 + h][j * 4]);
#pragma unroll
        for (int r = 0; r < 4; r++) { float f[8]; ubf(v[r], f); acc[h][2 * r] = fmaf(e.x, f[0], fmaf(e.y, f[1], fmaf(e.z, f[2], fmaf(e.w, f[3], acc[h][2 * r])))); acc[h][2 * r + 1] = fmaf(e.x, f[4], fmaf(e.y, f[5], fmaf(e.z, f[6], fmaf(e.w, f[7], acc[h][2 * r + 1])))); } }
    }
    if (nj > 0)
#pragma unroll
      for (int h = 0; h < 4; h++) for (int d = 0; d < 8; d++) atomicAdd(&GB.za[A_Y + n * 4096 + (kh * 8 + hh * 4 + h) * 256 + t.lane * 8 + d], acc[h][d]);
  }
  gbar(t, T_AV);
  // E'
  load_x<N, 4096>(t, GB.za + A_Y, S.x, 0, [](int n, int c) { const float s = P64 / GB.za[A_Z + n * 16 + (c >> 8)]; const float4 g = ld4(GB.ag + n * 4096 + c); return make_float4(g.x * s, g.y * s, g.z * s, g.w * s); });
  bsync();
  out_proj<N>(t, S, L);
}

// ---------------------------------------------------------------- MoE
template <int N> DEV void moe(Th& t, Sm<N>& S, const LayerW& L) {
  float a0[N], a1[N];
  // F: 共享專家 gate/up + router (S8)
  load_x<N, D>(t, GB.X, S.x, 0, [](int, int) { return make_float4(P64, P64, P64, P64); });
  bsync(); adv(S, t.tid, K_SH);
  for (int i = t.s + NSM * t.w; i < 1280 + N; i += NSM * NWARP) {
    if (i >= 1280) { const int n = i - 1280; float v = 0; for (int c = t.lane; c < D; c += 32) v += S.x[n][c] * L.sg[c]; v = wsum(v); if (t.lane == 0) GB.z[(Z_YSH + 1280) * NMAX + n] = v * IP64; break; }
    const int g = i % 80, part = i / 80, row = g * 16 + t.g + 8 * t.q; const size_t o = (size_t)part * 80 + g;
#pragma unroll
    for (int n = 0; n < N; n++) a0[n] = a1[n] = 0.f;
    core_s8<N, 4096>(t, L.sh + o * 32 + t.lane, (size_t)16 * 80 * 32, part, 16, lds2(L.shs + o * 8 + t.g, polf()), S.x, a0, a1); quad<N>(a0, a1);
    if (t.q < 2) for (int n = 0; n < N; n++) atomicAdd(&GB.z[(Z_YSH + row) * NMAX + n], t.q ? a1[n] : a0[n]);
  }
  gbar(t, T_MF);
  // G: 每個 SM 各自算出相同的 top-8,再分攤 512*N 個 (專家, 單元組) 任務
  if (t.w < N) {
    const int n = t.w; float l[8], first = 0, sum = 0, wt[8]; int ids[8]; for (int k = 0; k < 8; k++) l[k] = GB.z[(Z_YSH + 1024 + t.lane * 8 + k) * NMAX + n];
    for (int j = 0; j < TOPK; j++) {
      float v = NINF; int id = t.lane * 8; for (int k = 0; k < 8; k++) if (l[k] > v) { v = l[k]; id = t.lane * 8 + k; }
#pragma unroll
      for (int m = 1; m < 32; m <<= 1) { const float ov = sxr(v, m); const int oi = __shfl_xor_sync(~0u, id, m); if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; } }
      if (j == 0) first = v; wt[j] = expf(v - first); sum += wt[j]; ids[j] = id; if ((id >> 3) == t.lane) l[id & 7] = NINF;
    }
    if (t.lane < TOPK) { S.pe[n * 8 + t.lane] = ids[t.lane]; S.pw[n * 8 + t.lane] = wt[t.lane] / sum; }
  }
  bsync();
  constexpr int NP = 8 * N; int e = 0, rk = 0; float w = 0;
  if (t.tid < NP) { e = S.pe[t.tid]; w = S.pw[t.tid]; for (int p = 0; p < NP; p++) rk += S.pe[p] * 64 + p < e * 64 + t.tid; }
  bsync();
  if (t.tid < NP) { S.pe[rk] = e; S.pn[rk] = t.tid >> 3; S.pw[rk] = w; }
  bsync();
  if (t.tid < 6) {   // 各輪會碰到幾個不同專家 (預抓的位置計算)
    const bool gr = t.tid < 2; const int q = gr ? G_RND : H_RND, p0 = (gr ? t.tid : t.tid - 2) * q; int u = 0; for (int p = p0; p < NP && p < p0 + q; p++) u += p == p0 || S.pe[p] != S.pe[p - 1]; (gr ? S.ug[t.tid] : S.uh[t.tid - 2]) = u;
  }
  bsync(); if (t.tid == 0) { __threadfence_block(); *(volatile uint32_t*)&S.routed = S.routed + 1; }
  for (int i = t.s + NSM * t.w, rd = 0; i < 64 * NP; i += NSM * NWARP, rd++) {   // 同一專家的多個列在相鄰 SM 同時讀,由 L2 合併
    const int p = i >> 6, u = i & 63; const uint4* E = (const uint4*)(L.ex + (size_t)S.pe[p] * EX_BYTES); float g, up;
    task_fp4<4>(t, E + EX_GU / 16 + u * 32 + t.lane, 64 * 32, E + EX_GUS / 16 + u * 32 + t.lane, 64 * 32, S.x[S.pn[p]], g, up, &S.dem, S.ug[rd] * (K_EGU / 4));
    if (t.q == 0) { const float4 gs = L.gs[S.pe[p]]; GB.yex[p * DFF + u * 8 + t.g] = silu(g * P62 * gs.x) * (up * P62 * gs.y); }
  }
  gbar(t, T_MG);
  // H: down 投影;輸出列歸本地 SM
  for (int i = t.tid; i < NP * DFF / 4; i += NTHR) { const int p = i / (DFF / 4), c = (i % (DFF / 4)) * 4; const float s = S.pw[p] * L.gs[S.pe[p]].z * P64; const float4 v = ld4(GB.yex + p * DFF + c); st4(&S.e.y[p][c], make_float4(v.x * s, v.y * s, v.z * s, v.w * s)); }
  for (int i = t.tid; i < N * DFF; i += NTHR) { const int n = i / DFF, c = i % DFF, row = (c >> 3) * 16 + (c & 7); S.e.ys[n][c] = silu(GB.z[(Z_YSH + row) * NMAX + n]) * GB.z[(Z_YSH + row + 8) * NMAX + n] * sigm(GB.z[(Z_YSH + 1280) * NMAX + n]) * P64; }
  bsync();
  for (int i = t.w, rd = 0; i < 3 * NP; i += NWARP, rd++) { const int p = i / 3, sl = i % 3, r = t.s + NSM * sl; if (r >= RG) continue; adv(S, t.tid, S.uh[rd] * K_EDN); const uint4* E = (const uint4*)(L.ex + (size_t)S.pe[p] * EX_BYTES); float d0, d1;
    task_fp4<1>(t, E + EX_DN / 16 + r * 32 + t.lane, 128 * 32, E + EX_DNS / 16 + r * 32 + t.lane, 0, S.e.y[p], d0, d1, &S.sink, 0); if (t.q < 2) S.dn[p][sl][t.g + 8 * t.q] = (t.q ? d1 : d0) * P62; }
  adv(S, t.tid, K_SHD);
  const int slot = t.w >> 2, part = t.w & 3, r = t.s + NSM * slot;
  if (t.w < 12 && r < RG) { const size_t o = (size_t)part * RG + r;
#pragma unroll
    for (int n = 0; n < N; n++) a0[n] = a1[n] = 0.f;
    core_s8<N, DFF>(t, L.shd + o * 32 + t.lane, (size_t)4 * RG * 32, part, 4, lds2(L.shds + o * 8 + t.g, polf()), S.e.ys, a0, a1); quad<N>(a0, a1); if (t.q < 2) for (int n = 0; n < N; n++) S.red[t.w][t.g + 8 * t.q][n] = t.q ? a1[n] : a0[n]; }
  bsync();
  if (t.tid < 48 * N) { const int n = t.tid / 48, sl = (t.tid % 48) >> 4, i = t.tid & 15; float v = 0; if (t.s + NSM * sl < RG) { for (int p = 0; p < 4; p++) v += S.red[sl * 4 + p][i][n]; for (int p = 0; p < NP; p++) if (S.pn[p] == n) v += S.dn[p][sl][i]; } S.xo[sl][i][n] = v; }
  bsync();
}

// ---------------------------------------------------------------- PLE (n-gram 特徵注入,只在第 1 層)
// 四個正規化可由 Σkey²、Σh²、Σkey·h、Σvalue² 推得,故只需一次全域歸約
template <int N> DEV void ple(Th& t, Sm<N>& S, const StepP& P) {
  const PleW& W = MW.ple;
  if (t.tid == 0) { while (*(const volatile uint32_t*)P.ngf != P.ngv) {} __threadfence_system(); }
  bsync();
  for (int i = t.tid; i < N * D / 4; i += NTHR) { const int n = i / (D / 4), c = (i % (D / 4)) * 4; float f[4]; up8(*(const uint32_t*)(P.ng + n * D + c), f); const float s = P.ngs * P64; st4(&S.x[n][c], make_float4(f[0] * P120 * s, f[1] * P120 * s, f[2] * P120 * s, f[3] * P120 * s)); }
  bsync();
  float a0[N], a1[N]; const int sl = t.w / 5, sub = t.w % 5, r = t.s + NSM * sl; const bool own = t.w < 15 && r < RG;
#pragma unroll
  for (int n = 0; n < N; n++) a0[n] = a1[n] = 0.f;
  if (own) {
    const int G = sub < 4 ? RG * 4 : RG, g = sub < 4 ? r * 4 + sub : r; const uint4* w = sub < 4 ? W.key : W.val; const uint2* ws = sub < 4 ? W.keys : W.vals;
#pragma unroll 1
    for (int part = 0; part < 16; part++) { adv(S, t.tid, K_PLE / 16); const size_t o = (size_t)part * G + g; core_s8<N, 4096>(t, w + o * 32 + t.lane, (size_t)16 * G * 32, part, 16, lds2(ws + o * 8 + t.g, polf()), S.x, a0, a1); }
    quad<N>(a0, a1); if (t.q < 2) for (int n = 0; n < N; n++) S.red[t.w][t.g + 8 * t.q][n] = t.q ? a1[n] : a0[n];
  }
  bsync();
  const int slot = t.tid >> 6, c = (t.tid >> 4) & 3, i = t.tid & 15, rr = t.s + NSM * slot; const bool mine = t.tid < 192 && rr < RG; const int o = (rr * 4 + c) * 16 + i;
  if (mine) { const float nk = W.nk[o], nq = W.nq[o];
    for (int n = 0; n < N; n++) { float h = fmaf(S.xo[slot][i][n], S.inj[c][n], S.h[slot][c][i][n]); S.h[slot][c][i][n] = h; const float k = S.red[slot * 5 + c][i][n]; float s0 = k * k, s1 = h * h, s2 = k * nk * h * nq, v = S.red[slot * 5 + 4][i][n]; v *= v;
#pragma unroll
      for (int m = 1; m < 16; m <<= 1) { s0 += __shfl_xor_sync(~0u, s0, m); s1 += __shfl_xor_sync(~0u, s1, m); s2 += __shfl_xor_sync(~0u, s2, m); v += __shfl_xor_sync(~0u, v, m); }
      if (i == 0) { float* z = GB.z + Z_PLE * NMAX; atomicAdd(&z[(c * 3) * NMAX + n], s0); atomicAdd(&z[(c * 3 + 1) * NMAX + n], s1); atomicAdd(&z[(c * 3 + 2) * NMAX + n], s2); if (c == 0) atomicAdd(&z[12 * NMAX + n], v); } } }
  gbar(t, T_PLE);
  if (mine) {
    const float* z = GB.z + Z_PLE * NMAX; const float4 cw = W.conv[o]; const float nc = W.nc[o]; float cur[N];
    for (int n = 0; n < N; n++) {
      const float rk = rsqrtf(z[(c * 3) * NMAX + n] * (1.f / D) + EPS), rh = rsqrtf(z[(c * 3 + 1) * NMAX + n] * (1.f / D) + EPS); float g = z[(c * 3 + 2) * NMAX + n] * rk * rh * 0.022097086912079608f;   // 1/sqrt(2048)
      g = copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g); const float sg = sigm(g), ga = sg * S.red[slot * 5 + 4][i][n]; cur[n] = ga * rsqrtf(sg * sg * z[12 * NMAX + n] * (1.f / D) + EPS) * nc;
      const int p = P.pos + n; float hv[3]; for (int k = 0; k < 3; k++) { const int back = 9 - 3 * k; hv[k] = back <= n ? cur[n - back] : SQ.pring[(size_t)((p - back) & (PRING - 1)) * HS + o]; }
      SQ.pring[(size_t)(p & (PRING - 1)) * HS + o] = cur[n]; const float y = ga + silu(cw.x * hv[0] + cw.y * hv[1] + cw.z * hv[2] + cw.w * cur[n]); S.h[slot][c][i][n] += y;
      if (P.dbg) GB.dbg[((size_t)(1 * 5 + 4) * NMAX + n) * HS + c * D + rr * 16 + i] = y;
    }
  }
  bsync();
}

// 掃描之後:全域最大值 -> 直方圖 -> 取分數最高的約 want 個候選 -> 以原始 BF16 權重精算
template <int N, int NC> DEV void lm_pick(Th& t, Sm<N>& S, const StepP& P, float* mx) {
  uint32_t* z = (uint32_t*)GB.z;
#pragma unroll
  for (int n = 0; n < NC; n++) { float m = mx[n];
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) m = fmaxf(m, sxr(m, k)); if (t.lane == 0) atomicMax(&z[Z_LMAX * NMAX + n], fkey(m)); }
  gbar(t, T_LMS);
  const int rows = ((P.lmg - t.s + NSM - 1) / NSM) * 16;
#pragma unroll
  for (int n = 0; n < NC; n++) { mx[n] = unkey(z[Z_LMAX * NMAX + n]); for (int k = t.tid; k < rows; k += NTHR) { const int id = (t.s + NSM * (k >> 4)) * 16 + (k & 15); const float b = (mx[n] - GB.lg[(size_t)n * VOCAB + id]) * 8.f; if (b < LBINS) atomicAdd(&S.bins[n][(int)b], 1u); } }
  bsync();
  for (int i = t.tid; i < NC * LBINS; i += NTHR) if (S.bins[0][i]) atomicAdd(&z[(Z_LHIST + i % LBINS) * NMAX + i / LBINS], S.bins[0][i]);
  gbar(t, T_LMH);
  for (int i = t.tid; i < NC * LBINS; i += NTHR) S.bins[0][i] = z[(Z_LHIST + i % LBINS) * NMAX + i / LBINS];
  bsync();
  if (t.w < NC) { int b, a; find_top<LBINS>(t, S.bins[t.w], P.want, b, a, false); if (t.lane == 0) S.pe[t.w] = b; }
  bsync();
#pragma unroll
  for (int n = 0; n < NC; n++) for (int k = t.tid; k < rows; k += NTHR) { const int id = (t.s + NSM * (k >> 4)) * 16 + (k & 15); const float b = (mx[n] - GB.lg[(size_t)n * VOCAB + id]) * 8.f; if (b < LBINS && (int)b <= S.pe[n]) { const uint32_t sl = atomicAdd(&z[Z_CCNT * NMAX + n], 1u); if (sl < CAND) GB.cand[n * CAND + sl] = id; } }
  gbar(t, T_LMC);
  for (int i = t.s + NSM * t.w; i < NC * CAND; i += NSM * NWARP) { const int n = i / CAND, k = i % CAND; const int cnt = min((int)z[Z_CCNT * NMAX + n], CAND); if (k == 0 && t.lane == 0) P.ccnt[n] = cnt; if (k >= cnt) continue;
    const int id = GB.cand[n * CAND + k]; const uint4* w = (const uint4*)(MW.lmhead + (size_t)id * D) + t.lane; uint4 v[8]; float a = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = w[j * 32];
#pragma unroll
    for (int j = 0; j < 8; j++) { float f[8]; ubf(v[j], f); a = dot4(f + 4, ld4(&S.x[n][j * 256 + t.lane * 8 + 4]), dot4(f, ld4(&S.x[n][j * 256 + t.lane * 8]), a)); }
    a = wsum(a); if (t.lane == 0) { P.cid[n * CAND + k] = id; P.clog[n * CAND + k] = a; } }
}
// ---------------------------------------------------------------- lm_head:INT4 全表粗篩 -> 直方圖取候選 -> BF16 原始列精算
template <int N, int NC> DEV void lm_head(Th& t, Sm<N>& S, const StepP& P, int col0) {
  for (int i = t.tid; i < NC * D / 4; i += NTHR) { const int n = i / (D / 4), c = (i % (D / 4)) * 4; st4(&S.x[n][c], ld4(GB.X + (size_t)(col0 + n) * D + c)); }
  for (int i = t.tid; i < NC * LBINS; i += NTHR) S.bins[0][i] = 0;
  bsync();
  for (int i = t.w; i < 4 * NC; i += NWARP) { const int sg = i / NC, n = i % NC; float a = 0; for (int c = t.lane; c < 512; c += 32) a += S.x[n][sg * 512 + c]; a = wsum(a); if (t.lane == 0) S.xs[sg][n] = a * 24.f; }
  bsync();
  float mx[NC];
#pragma unroll
  for (int n = 0; n < NC; n++) mx[n] = NINF;
#pragma unroll 1
  for (int g = t.s + NSM * t.w; g < P.lmg; g += NSM * NWARP) {
    const uint64_t pol = polf(); const float4 s0 = lds4f(MW.lm4s + g * 16 + t.g, pol), s1 = lds4f(MW.lm4s + g * 16 + t.g + 8, pol); const float sa[4] = {s0.x, s0.y, s0.z, s0.w}, sb[4] = {s1.x, s1.y, s1.z, s1.w}; const uint4* w = MW.lm4 + (size_t)g * 32 + t.lane; float a0[NC], a1[NC];
#pragma unroll
    for (int n = 0; n < NC; n++) a0[n] = a1[n] = 0.f;
#pragma unroll 1
    for (int b = 0; b < 8; b++) {
      uint4 v[4]; float p0[NC], p1[NC]; adv(S, t.tid, 4 * K_LMT + (b == 0 ? K_LMS : 0));
#pragma unroll
      for (int j = 0; j < 4; j++) v[j] = lds4(w + (size_t)(b * 4 + j) * LMG * 32, pol);
#pragma unroll
      for (int n = 0; n < NC; n++) p0[n] = p1[n] = 0.f;
#pragma unroll
      for (int j = 0; j < 4; j++) { const int col = 64 * (b * 4 + j) + 8 * t.q;
#pragma unroll
        for (int hf = 0; hf < 2; hf++) { const uint32_t wa = hf ? v[j].z : v[j].x, wb = hf ? v[j].w : v[j].y; float f0[8], f1[8];
#pragma unroll
          for (int p = 0; p < 8; p++) { f0[p] = ui4(wa, p); f1[p] = ui4(wb, p); }
#pragma unroll
          for (int n = 0; n < NC; n++) { const float4 xa = ld4(&S.x[n][col + 32 * hf]), xb = ld4(&S.x[n][col + 32 * hf + 4]); p0[n] = dot4(f0 + 4, xb, dot4(f0, xa, p0[n])); p1[n] = dot4(f1 + 4, xb, dot4(f1, xa, p1[n])); } } }
      const float k0 = sa[b >> 1], k1 = sb[b >> 1];
#pragma unroll
      for (int n = 0; n < NC; n++) { a0[n] = fmaf(p0[n], k0, a0[n]); a1[n] = fmaf(p1[n], k1, a1[n]); }
    }
    quad<NC>(a0, a1);
    if (t.q < 2) for (int n = 0; n < NC; n++) { const float4 s = t.q ? s1 : s0; const float y = (t.q ? a1[n] : a0[n]) - (s.x * S.xs[0][n] + s.y * S.xs[1][n] + s.z * S.xs[2][n] + s.w * S.xs[3][n]); GB.lg[(size_t)n * VOCAB + g * 16 + t.g + 8 * t.q] = y; mx[n] = fmaxf(mx[n], y); }
  }
  lm_pick<N, NC>(t, S, P, mx);
}
// 草稿專用:x 先投影到 LRK 維,只掃低秩的 INT4 表。約 1% 的位置會漏掉真正的最大值,只影響草稿的命中率,不影響輸出分布
template <int N> DEV void lm_draft(Th& t, Sm<N>& S, const StepP& P, int col) {
  for (int i = t.tid; i < D / 4; i += NTHR) st4(&S.x[0][i * 4], ld4(GB.X + (size_t)col * D + i * 4));
  for (int i = t.tid; i < LBINS; i += NTHR) S.bins[0][i] = 0;
  bsync();
  for (int r = t.s + NSM * t.w; r < LRK; r += NSM * NWARP) { const uint4* w = (const uint4*)(MW.lmp + (size_t)r * D) + t.lane; float a = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) { float f[8]; ubf(w[j * 32], f); a = dot4(f + 4, ld4(&S.x[0][j * 256 + t.lane * 8 + 4]), dot4(f, ld4(&S.x[0][j * 256 + t.lane * 8]), a)); }
    a = wsum(a); if (t.lane == 0) GB.qk[r] = a; }
  gbar(t, T_LMP); float* xr = S.x[0] + D;
  for (int i = t.tid; i < LRK / 4; i += NTHR) st4(&xr[i * 4], ld4(GB.qk + i * 4));
  bsync();
  if (t.w < 4) { float a = 0; for (int c = t.lane; c < LRK / 4; c += 32) a += xr[t.w * (LRK / 4) + c]; a = wsum(a); if (t.lane == 0) S.xs[t.w][0] = a * 24.f; }
  bsync();
  float mx[1] = {NINF};
#pragma unroll 1
  for (int g = t.s + NSM * t.w; g < P.lmg; g += NSM * NWARP) {
    const uint64_t pol = polf(); const float4 s0 = lds4f(MW.lmrs + g * 16 + t.g, pol), s1 = lds4f(MW.lmrs + g * 16 + t.g + 8, pol); const float sa[4] = {s0.x, s0.y, s0.z, s0.w}, sb[4] = {s1.x, s1.y, s1.z, s1.w}; const uint4* w = MW.lmr + (size_t)g * 32 + t.lane; float a0[1] = {0.f}, a1[1] = {0.f}; constexpr int NT = LRK / 64; uint4 v[NT]; adv(S, t.tid, NT * K_LMT + K_LMS);
#pragma unroll
    for (int j = 0; j < NT; j++) v[j] = lds4(w + (size_t)j * LMG * 32, pol);
#pragma unroll
    for (int c = 0; c < 4; c++) { float p0 = 0, p1 = 0;
#pragma unroll
      for (int j = c * (NT / 4); j < (c + 1) * (NT / 4); j++)
#pragma unroll
        for (int hf = 0; hf < 2; hf++) { const uint32_t wa = hf ? v[j].z : v[j].x, wb = hf ? v[j].w : v[j].y; const float4 xa = ld4(&xr[64 * j + 8 * t.q + 32 * hf]), xb = ld4(&xr[64 * j + 8 * t.q + 32 * hf + 4]); float f0[8], f1[8];
#pragma unroll
          for (int p = 0; p < 8; p++) { f0[p] = ui4(wa, p); f1[p] = ui4(wb, p); }
          p0 = dot4(f0 + 4, xb, dot4(f0, xa, p0)); p1 = dot4(f1 + 4, xb, dot4(f1, xa, p1)); }
      a0[0] = fmaf(p0, sa[c], a0[0]); a1[0] = fmaf(p1, sb[c], a1[0]); }
    quad<1>(a0, a1);
    if (t.q < 2) { const float4 s = t.q ? s1 : s0; const float y = (t.q ? a1[0] : a0[0]) - (s.x * S.xs[0][0] + s.y * S.xs[1][0] + s.z * S.xs[2][0] + s.w * S.xs[3][0]); GB.lg[g * 16 + t.g + 8 * t.q] = y; mx[0] = fmaxf(mx[0], y); }
  }
  lm_pick<N, 1>(t, S, P, mx);
}

// ---------------------------------------------------------------- 預抓 warp
// 依計算端的使用順序把權重先碰進 L2 (24 MiB, LRU),讓 DRAM 在 barrier 與短階段期間也不閒置。
// 順序由主機端產生的區段表決定 (Engine::build_prog);計算端以 adv() 回報「已發出需求」的位置:
//   已被需求的部分直接跳過 (排隊時預抓只佔在途量的一小部分,追著抓沒有意義),領先上限為視窗 pfw (evict_first 之下可到 ~14 MiB)。
template <int N> struct Pf {
  Sm<N>& S; const int pw, s, lane; const uint32_t win;   // s:區塊起點 (SM + 48*預抓 warp)
  uint32_t pos, a; int k; uint32_t r[PFR];
  // 由 lane 0 的讀值廣播:整個 warp 必須看到同一個值才能一起分支,否則各 lane 的批次計數會錯開
  DEV uint32_t dem() const { return __shfl_sync(~0u, *(volatile uint32_t*)&S.dem, 0); }
  DEV uint32_t routed() const { return __shfl_sync(~0u, *(volatile uint32_t*)&S.routed, 0); }
  // 位址先排入 smem 佇列,湊滿一批後以「沒有分支的直線程式」一次發出:載入若分散在不同基本區塊,編譯器會逐筆等待完成
  DEV void flush() {
    __syncwarp(); const int n = k; k = 0; if (!n) return;
#pragma unroll
    for (int i = 0; i < PFR; i++) a ^= r[i];
#pragma unroll
    for (int i = 0; i < PFR; i++) { const uint64_t q = S.pfq[pw][i < n ? i : 0]; r[i] = ldg32((const char*)q + lane * 32); }
  }
  static constexpr int ST = NSM * NPFW;
  // 每個預抓 warp 負責第 s, s+ST, ... 個 1 KiB 區塊;一次由多條 lane 平行填入整批位址。lim > 0:路由完成數達 lim 就提早放棄 (PF_PARK)
  DEV void seg(const char* p, uint32_t kib, uint32_t lim = 0) {
    const int m = kib > (uint32_t)s ? (kib - s + ST - 1) / ST : 0;
#pragma unroll 1
    for (int j = 0; j < m;) {
      const int take = min(m - j, PFR - k); const uint32_t last = pos + s + ST * (j + take - 1), d = dem();
      if ((int)(d - last) > 0) { j += take; continue; }
      if ((int)(last + 1 - d) > (int)win) { flush(); while ((int)(last + 1 - dem()) > (int)win) if (lim && routed() >= lim) return; continue; }
      if (lim && routed() >= lim) return;
      if (lane < take) S.pfq[pw][k + lane] = (uint64_t)(p + ((size_t)(s + ST * (j + lane)) << 10));
      k += take; j += take; if (k == PFR) flush();
    }
    pos += kib;
  }
  DEV void experts(const char* ex) {   // 與 moe() 的 G、H 任務順序一致
    const int e0 = lane < 8 * N ? S.pe[lane] & (NEXP - 1) : 0; constexpr int NP = 8 * N;
#pragma unroll 1
    for (int p0 = 0; p0 < NP; p0 += G_RND)
#pragma unroll 1
      for (int c = 0; c < 4; c++) { int last = -1;
#pragma unroll 1
        for (int p = p0; p < NP && p < p0 + G_RND; p++) { const int e = __shfl_sync(~0u, e0, p); if (e == last) continue; last = e; const char* E = ex + (size_t)e * EX_BYTES;
#pragma unroll 1
          for (int h = 0; h < 2; h++) seg(E + (h ? EX_GU + ((size_t)c << 18) : EX_GUS + ((size_t)c << 15)), h ? 256 : 32); } }
#pragma unroll 1
    for (int p0 = 0; p0 < NP; p0 += H_RND) { int last = -1;
#pragma unroll 1
      for (int p = p0; p < NP && p < p0 + H_RND; p++) { const int e = __shfl_sync(~0u, e0, p); if (e != last) { last = e; seg(ex + (size_t)e * EX_BYTES + EX_DN, K_EDN); } } }
  }
};
template <int N> DEV void prefetch(Sm<N>& S, const StepP& P) {
  bsync_all(); if (!P.pfw) return;
  const int pw = (threadIdx.x >> 5) - NWARP; Pf<N> f{S, pw, (int)blockIdx.x + NSM * pw, (int)(threadIdx.x & 31), (uint32_t)P.pfw, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < PFR; i++) f.r[i] = 0;
  uint32_t nr = 0, park = 0;   // 已處理的路由數、提前抓的 KiB
#pragma unroll 1
  for (const PfE* q = P.prog;; q++) {
    const uint4 v = *(const uint4*)q; const char* p = (const char*)((uint64_t)v.y << 32 | v.x); uint32_t kib = v.z;
    if (v.w == PF_END || (v.w == PF_HEAD && P.nohead)) break;
    if (v.w == PF_HEAD) continue;
    if (v.w == PF_SKIP) { f.pos += kib; continue; }
    // 等路由時 DRAM 會閒置 ~30us/層:先抓專家之後必用的區段 (位置暫時當成緊接在 router 之後),路由一完成就回頭抓專家。
    // 提前抓的部分之後會再走訪一次 (L2 命中,成本極低,順便刷新 LRU)
    if (v.w == PF_PARK) { const uint32_t p0 = f.pos; f.seg(p, kib, nr + 1); f.pos = p0 + kib; park += kib; continue; }
    if (v.w == PF_EXP) { nr++; f.flush(); while (f.routed() < nr) {} __threadfence_block(); f.pos -= park; park = 0; f.experts(p); continue; }
    f.seg(p, v.w == PF_POS ? P.pos : kib);
  }
  f.flush();
#pragma unroll
  for (int i = 0; i < PFR; i++) f.a ^= f.r[i];
  if (f.a == 0x9E3779B9u) S.sink = f.a;
  if (P.prof && f.s == 0 && f.lane == 0) GB.prof[4000] = f.pos;
}

// ---------------------------------------------------------------- 一層與整體流程
template <int N> DEV void layer(Th& t, Sm<N>& S, const StepP& P, int l, bool prev) {
  const LayerW& L = MW.L[l];
  if (l == 1) { ple<N>(t, S, P); prev = false; }
  hc_a<N>(t, S, L.ha, prev, nullptr); hc_b<N>(t, S, L.ha, true); if (P.dbg) dump_x<N>(t, l, 0);
  if (is_attn(l)) qsa<N>(t, S, L, P, l >> 2); else gdn<N>(t, S, L, P, l - (l >> 2));
  if (P.dbg) dump_xo<N>(t, S, l, 1);
  hc_a<N>(t, S, L.hm, true, nullptr); hc_b<N>(t, S, L.hm, true); if (P.dbg) dump_x<N>(t, l, 2);
  moe<N>(t, S, L); if (P.dbg) dump_xo<N>(t, S, l, 3);
  if (P.dbg && t.s == 0 && t.tid < 8 * N) { int rk = 0; for (int q = 0; q < t.tid; q++) rk += S.pn[q] == S.pn[t.tid]; GB.dbg[((size_t)(l * 5 + 3) * NMAX + S.pn[t.tid]) * HS + 4096 + rk] = (float)S.pe[t.tid]; }   // 路由結果
}
template <int N> DEV void init(Th& t, Sm<N>& S, const StepP& P) {
  t.tid = threadIdx.x; t.w = t.tid >> 5; t.lane = t.tid & 31; t.g = t.lane >> 2; t.q = t.lane & 3; t.s = blockIdx.x; t.tgt = 0; t.ctr = GB.ctr + P.cpar * 32; t.prof = P.prof; if (t.tid == 0) { if (P.prof && t.s == 0) GB.prof[0] = 0; stamp(t, T_COUNT); S.dem = 0; S.routed = 0; }
  bsync_all();
  if (t.s == 0 && t.tid == 0) GB.ctr[(P.cpar ^ 1) * 32] = 0;
  zdist(t, GB.z, Z_ROWS * NMAX);
}
// 主模型:N 個位置,輸出每個位置的候選 logits;最終多流 hidden 存 GB.hout 供 MTP 使用。
// P.hsrc 非空 (且 nlay = 0):起點改為已算好的最終 hidden,只跑最後的 mixer 與 lm_head (批次前向結束後取得最後位置的 logits)
template <int N> __global__ void main_kernel(const StepP P) {
  extern __shared__ __align__(16) char smem[]; Sm<N>& S = *(Sm<N>*)smem; if (threadIdx.x >= NTHR) { prefetch<N>(S, P); return; }
  Th t; init<N>(t, S, P);
  if (t.tid < 192) { const int sl = t.tid >> 6, c = (t.tid >> 4) & 3, i = t.tid & 15, r = t.s + NSM * sl; for (int n = 0; n < N; n++) S.h[sl][c][i][n] = r >= RG ? 0.f : P.hsrc ? P.hsrc[(size_t)n * HS + (r * 4 + c) * 16 + i] : b2f(P.emb[n * D + r * 16 + i]); }
  gbar(t, T_EMB);
  for (int l = 0; l < P.nlay; l++) layer<N>(t, S, P, l, l > 0);
  hc_a<N>(t, S, MW.fin, !P.hsrc, GB.hout); hc_b<N>(t, S, MW.fin, false); if (P.dbg) dump_x<N>(t, NLAYER, 4);
  if (!P.nohead) lm_head<N, N>(t, S, P, 0);
  if (P.prof) { if (t.s == 0 && t.tid == 0) GB.prof[4001] = S.dem; gbar(t, T_END); }
}
// MTP 草稿:輸入 (h_t, embed(tok_{t+1})),只對最後一列算 lm_head
template <int N> __global__ void draft_kernel(const StepP P) {
  extern __shared__ __align__(16) char smem[]; Sm<N>& S = *(Sm<N>*)smem; if (threadIdx.x >= NTHR) { prefetch<N>(S, P); return; }
  Th t; init<N>(t, S, P);
  for (int n = 0; n < N; n++) {
    const float* src = P.hsrc + (size_t)(P.hcol + n) * HS; float s = 0, e = 0;
    for (int k = t.tid; k < HS; k += NTHR) s += src[k] * src[k];
    for (int k = t.tid; k < D; k += NTHR) { const float v = b2f(P.emb[n * D + k]); e += v * v; }
    s = wsum(s); e = wsum(e); if (t.lane == 0) { S.red[t.w][0][0] = s; S.red[t.w][1][0] = e; }
    bsync();
    s = 0; e = 0; for (int k = 0; k < NWARP; k++) { s += S.red[k][0][0]; e += S.red[k][1][0]; } s = rsqrtf(s * (1.f / HS) + EPS); e = rsqrtf(e * (1.f / D) + EPS);
    for (int k = t.tid; k < HS; k += NTHR) { const int c = k >> 11, d = k & (D - 1); S.m.x[c][d] = src[((d >> 4) * 4 + c) * 16 + (d & 15)] * s * MW.mnh[k] * P64; }
    for (int k = t.tid; k < D; k += NTHR) S.m.e[0][k] = b2f(P.emb[n * D + k]) * e * MW.mne[k] * P64;
    bsync();
    const int sl = t.w >> 3, kind = (t.w >> 2) & 1, p = t.w & 3, r = t.s + NSM * sl, i = t.g + 8 * (t.q & 1); float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0};
    if (r < RG) {
#pragma unroll 1
      for (int k = 0; k < 4; k++) { const int part = p + 4 * k; const size_t o = (size_t)part * RG + r; if (!kind) core_s8<4, 2048>(t, MW.fch + o * 32 + t.lane, (size_t)16 * RG * 32, part, 16, lds2(MW.fchs + o * 8 + t.g, polf()), S.m.x, a0, a1); else core_s8<1, 2048>(t, MW.fce + o * 32 + t.lane, (size_t)16 * RG * 32, part, 16, lds2(MW.fces + o * 8 + t.g, polf()), S.m.e, a0, a1); }
      quad<4>(a0, a1); if (t.q < 2) for (int c = 0; c < 4; c++) S.mr[t.w][i][c] = t.q ? a1[c] : a0[c];
    }
    bsync();
    if (t.tid < 192) { const int ss = t.tid >> 6, c = (t.tid >> 4) & 3, ii = t.tid & 15; float v = 0; if (t.s + NSM * ss < RG) for (int k = 0; k < 4; k++) v += S.mr[ss * 8 + k][ii][c] + S.mr[ss * 8 + 4 + k][ii][0]; S.h[ss][c][ii][n] = v; }
    bsync();
  }
  gbar(t, T_MIN);
  layer<N>(t, S, P, NLAYER, false);
  hc_a<N>(t, S, MW.mfin, true, GB.hm);
  if (!P.nohead) { hc_b<N>(t, S, MW.mfin, false); if (P.dbg) dump_x<N>(t, NLAYER, 4); if (MW.lmr) lm_draft<N>(t, S, P, N - 1); else lm_head<N, 1>(t, S, P, N - 1); }
  if (P.prof) { if (t.s == 0 && t.tid == 0) GB.prof[4001] = S.dem; gbar(t, T_END); }
}
}  // namespace q4
