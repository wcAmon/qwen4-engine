// 權重佈局定義 —— converter(CPU)與 kernel(GPU)共用的唯一真相來源。
//
// 核心單位是「tile」:16 列 × 512 bytes,由一個 warp 的 32 lanes 各讀 16 bytes。
//   FP4/INT4 : 16 × 64 欄   FP8/INT8 : 16 × 32 欄   BF16 : 16 × 16 欄
// lane = 4*g + q (g=0..7, q=0..3)。J = 每 32-bit 暫存器的欄數 (8/4/2):
//   w.x: 列 g   欄 J*q .. J*q+J-1          w.z: 列 g   欄 4J + J*q ..
//   w.y: 列 g+8 欄 J*q .. J*q+J-1          w.w: 列 g+8 欄 4J + J*q ..
// 這正是 tensor core m16n8k{64,32,16} 的 A fragment 排列,故 decode(SIMT)與
// prefill(MMA)共用同一份權重。
#pragma once
#include <cstdint>
#include <cstddef>
#ifdef __CUDACC__
#define HD __host__ __device__ __forceinline__
#else
#define HD inline
#endif

namespace q4 {
constexpr int NSM = 48;       // GB10: 48 SM,每 SM 一個 block
constexpr int NWARP = 24;     // 每 block 24 warps
constexpr int NTHR = NWARP * 32;
#ifndef Q4_NPFW
#define Q4_NPFW 1
#endif
constexpr int NPFW = Q4_NPFW; // 每 SM 的預抓 warps (72 暫存器/執行緒時,每個子分區最多 7 個 warp => 合計 28)
constexpr int D = 2048, HC = 4, LR = 256, HS = D * HC;
constexpr int NLAYER = 40, NEXP = 256, TOPK = 8, DFF = 512, VOCAB = 248320;
constexpr int RG = D / 16;    // hidden 維度的列組數 = 128;列組 r 歸 SM r%48 所有
constexpr int RSLOT = 3;      // 每 SM 最多 3 個列組 (48 列)
constexpr int DNG = 17;       // HC down 的列組: 256 down + 4 inject + 12 pad
constexpr int TILE = 512;
constexpr uint32_t S8_BASE = (127u - 34u) << 23;   // S8 尺度碼 c -> float 位元 S8_BASE + (c << 20)
// GDN
constexpr int GV = 32, GK = 16, GH = 128, GVD = GV * GH;   // 32 value heads, 16 key heads, 128 維
constexpr int GINP_G = 768;   // in_proj 列組: q128 k128 v256 z256
constexpr int CONVK = 4;
// QSA
constexpr int AH = 16, AKV = 2, AD = 256;
constexpr int AINP_G = 576;   // q_proj(q+gate) 512, k 32, v 32
constexpr int IDX_H = 4, IDX_D = 128, IDX_BLK = 4, IDX_TOPK = 512, IDX_G = 40;
constexpr int ROPE_D = 64;
// PLE
constexpr int PLE_K = 4, PLE_DIL = 3, NG_HEADS = 16, NG_DIM = 128;
constexpr int64_t NG_SHARD_ROWS = 1250028;
constexpr int EOS_NGRAM = 248044;
constexpr int LMG = VOCAB / 16;  // 15520
// q4.lowrank:[標頭 4 KiB][投影 LRK×2048 BF16][尺度 LMG×16×4 float][INT4 tiles LRK/64 × LMG × 512 bytes]
constexpr int LR_MAGIC = 0x524C3451, LR_WANT = 288; constexpr size_t LR_HEAD = 4096;

HD bool is_attn(int l) { return l >= NLAYER || (l & 3) == 3; }  // l==40 為 MTP 層

// GDN in_proj: SM s 的 16 個 slot -> 邏輯列組。kind: 0=qk 1=v 2=z
HD int gdn_nv(int s) { return s < 16 ? 6 : 5; }
HD void gdn_slot(int s, int slot, int& kind, int& idx) {
  int nv = gdn_nv(s);
  if (slot < nv) { kind = 1; idx = s + NSM * slot; }
  else if (slot < 2 * nv) { kind = 2; idx = s + NSM * (slot - nv); }
  else { kind = 0; idx = (s < 16 ? 4 * s : 64 + 6 * (s - 16)) + (slot - 2 * nv); }
}

// 檔案格式
struct Sec { char name[48]; uint64_t off, size; };
struct Hdr { char magic[8]; uint32_t version, nsec; uint64_t total; };
constexpr uint32_t FILE_VERSION = 6;

// 專家: 每個專家一塊連續記憶體
//   gate/up : [kt 32][u 64][512]  (unit-group u: 列 g=gate(8u+g), 列 g+8=up(8u+g))
//   gu 尺度 : [kc 4][u 64][lane 32][16B]
//   down    : [kt 8][r 128][512]
//   dn 尺度 : [r 128][lane 32][16B]
constexpr size_t EX_GU = 0, EX_GUS = EX_GU + 32 * 64 * 512, EX_DN = EX_GUS + 4 * 64 * 512, EX_DNS = EX_DN + 8 * 128 * 512;
constexpr size_t EX_BYTES = EX_DNS + 128 * 512;   // 1.6875 MiB
}  // namespace q4
