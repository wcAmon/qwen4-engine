// host 與 device 共用的結構:權重指標、序列狀態、全域交換緩衝、單步參數
#pragma once
#include <cuda_runtime.h>
#include "layout.h"

namespace q4 {
constexpr int NMAX = 4;       // 一次前向最多同時處理的連續位置 (1 個已確定 token + 3 個草稿)
constexpr int CRING = 16;     // GDN 短卷積歷史環 (需 >= 3 + 2*NMAX)
constexpr int PRING = 32;     // PLE 膨脹卷積歷史環 (需 >= 9 + 2*NMAX)
constexpr int IRING = 16;     // indexer raw key 環
constexpr int NAL = NLAYER / 4 + 1;      // QSA 層數 (含 MTP)
constexpr int NGL = NLAYER - NLAYER / 4; // GDN 層數
constexpr int CAND = 512;     // 每列輸出候選數上限
constexpr int LRK = 512;      // MTP 草稿的 lm_head 粗篩維度 (低秩投影,見 tools/q4lowrank.cu)
constexpr int LBINS = 256, SBINS = 1024;

constexpr size_t LR_BYTES = LR_HEAD + (size_t)LRK * D * 2 + (size_t)LMG * 256 + (size_t)(LRK / 64) * LMG * TILE;
struct HcW { const uint4* dn; const uint32_t* dns; const uint4* up; const uint2* ups; const float* nw; };
struct LayerW {
  HcW ha, hm;
  const uint4* inp; const uint32_t* inps; const float4* conv; const uint4 *ba, *idx, *out; const uint32_t* outs; const float* cst;
  const uint4* sh; const uint2* shs; const float* sg; const float4* gs; const uint4* shd; const uint2* shds;
  const uint8_t* ex;
};
struct PleW { const uint4* key; const uint2* keys; const uint4* val; const uint2* vals; const float *nk, *nq, *nc; const float4* conv; };
struct ModelW {
  LayerW L[NLAYER + 1]; PleW ple; HcW fin, mfin;
  const uint4* lm4; const float4* lm4s; const uint16_t* lmhead;
  const uint4* lmr; const float4* lmrs; const uint16_t* lmp;   // 低秩粗篩 (可為空):INT4 [LRK/64][LMG] tiles、每列 4 個尺度 (各 LRK/4 維)、投影矩陣 [LRK][2048] BF16
  const uint4* fce; const uint2* fces; const uint4* fch; const uint2* fchs; const float *mne, *mnh;
};

// 一條序列的狀態。GDN 層索引 gl = l - l/4;QSA 層索引 al = l/4 (MTP = 10)
struct SeqS {
  float4* gs;      // [NGL][t4][j256][kp4][lane32]   GDN 狀態 (FP32, 每層 2 MiB)
  float* cring;    // [NGL][CRING][768*16]           GDN 短卷積輸入
  float* pk;       // [2][NGL][NMAX][2048]           掛起更新:正規化後的 k
  float* pd;       // [2][NGL][NMAX][4096]           掛起更新:delta
  float* pg;       // [2][NGL][NMAX][32]             掛起更新:gamma
  float* pring;    // [PRING][8192]                  PLE 卷積輸入 ([r][c][16])
  uint16_t *K, *V; // BF16。K: [NAL][ctx][2][256];V: [NAL][ctx/4][2][256][4] (4 個 key 一塊、塊內轉置)
  uint16_t* ck;    // [NAL][ctx/4][128] BF16         壓縮索引鍵 (已 norm + RoPE)
  float* iring;    // [NAL][IRING][128]
  int ctx;
};

// 每次 hc_b 清零的歸約緩衝 (單位: 列,每列 NMAX 個 float)
enum { Z_SSQ = 0, Z_BA = Z_SSQ + 4, Z_YSS = Z_BA + 64, Z_IDX = Z_YSS + 32, Z_YSH = Z_IDX + 640, Z_LMAX = Z_YSH + 1281, Z_LHIST = Z_LMAX + 1, Z_CCNT = Z_LHIST + LBINS, Z_PLE = Z_CCNT + 1, Z_ROWS = Z_PLE + 13 };
// QSA 的 D1 階段清零 (單位: float)
enum { A_MAX = 0, A_Z = A_MAX + 16 * NMAX, A_SMAX = A_Z + 16 * NMAX, A_SCNT = A_SMAX + NMAX, A_H1 = A_SCNT + 2 * NMAX, A_H2 = A_H1 + SBINS * NMAX, A_Y = A_H2 + SBINS * NMAX, A_TOTAL = A_Y + 4096 * NMAX };

// 階段標籤 (剖析用):每個 barrier 結束一個階段
enum Tag { T_EMB, T_A0, T_A1, T_HB, T_GC, T_GD, T_AC, T_AD1, T_ASEL, T_AL, T_AV, T_MF, T_MG, T_PLE, T_LMS, T_LMH, T_LMC, T_END, T_MIN, T_LMP, T_COUNT };
struct Glob {
  uint32_t* ctr;             // [2][32] barrier 計數 (交替使用)
  float *z, *za, *down;      // 歸約緩衝: [Z_ROWS][NMAX], [A_TOTAL], [272][NMAX]
  float *X, *Y, *qk;         // [NMAX][2048], [NMAX][4096], [NMAX][4096]
  float *aq, *ag, *akv, *iq; // QSA: q[NMAX][4096] gate[NMAX][4096] kv[NMAX][2][512] indexer q[NMAX][4][128]
  float *yex;                // [8*NMAX][512] 專家中間激活
  float *hout, *hm;          // [NMAX][8192] 主模型 / MTP 的多流 hidden ([r][c][16])
  float *lg, *score;         // [NMAX][VOCAB], [NMAX][ctx/4]
  int *sel, *cand;           // [NMAX][512], [NMAX][CAND]
  float* dbg;                // [NLAYER+1][5][NMAX][8192]
  uint64_t* prof;            // 剖析: [0] 筆數, 之後每筆 (標籤 << 56 | 時間 ns)
};

// 預抓:每個區段的大小 (KiB)。計算端 adv() (發出載入時回報) 與主機端的區段表必須一致
constexpr uint32_t K_DN = 2176 + 136 + 32, K_UP = 2048 + 64, K_GI = 256 + 192 + 768 + 24576, K_GS = 2048, K_OUT = 256 + 8192, K_AI = 576 + 18432, K_IDX = 2560, K_SH = 80 + 2560, K_SHD = 32 + 1024, K_EGU = 1152, K_EDN = 576, K_PLE = 20480, K_LMT = 576, K_LMS = 288;
constexpr int LM_RND = NSM * NWARP;              // lm_head 掃描每輪的列組數
constexpr int G_RND = NSM * NWARP / 64, H_RND = NWARP / 3;   // MoE 的 G/H 每輪處理的 (專家,列) 組數
enum { PF_SEG = 0, PF_POS, PF_EXP, PF_HEAD, PF_END, PF_PARK, PF_SKIP };   // 一般區段;長度 = 位置 KiB (K/V);等路由後抓專家;lm_head 起點;結束;等路由期間先抓的後續區段;只前進位置不抓取 (最後一輪不足一整輪的部分)
struct PfE { uint64_t p; uint32_t kib, kind; };

struct StepP {
  int pos, acc, par, cpar;          // 起始位置、上一步被接受的列數、掛起緩衝奇偶、barrier 計數奇偶
  int nlay, dbg, want, lmg;         // 層數 (除錯)、傾印旗標、候選數目標、lm_head 掃描的列組數
  int nohead, hcol, prof, pfw;      // 略過 lm_head;(draft) 來源 hidden 的列;剖析旗標;預抓視窗 (KiB, 0 = 關)
  const PfE* prog;                  // 預抓區段表
  const float* hsrc;                // (draft) 來源 hidden: GB.hout 或 GB.hm
  float c[NMAX][32], s[NMAX][32];   // 各列位置的 RoPE cos/sin
  float bc[32], bs[32];             // 本步完成的 indexer 區塊起點的 RoPE
  const uint16_t* emb;              // [N][2048] BF16 (pinned)
  const uint8_t* ng; float ngs;     // [N][2048] FP8 n-gram 列 (pinned) 與其尺度
  const uint32_t* ngf; uint32_t ngv; // CPU 在 kernel 發射後才讀磁碟上的 n-gram 列;*ngf == ngv 表示已備妥 (PLE 在第 1 層才用到)
  int* cid; float* clog; int* ccnt; // 輸出 (pinned): 候選 id / 精確 logit / 個數
};
}  // namespace q4
