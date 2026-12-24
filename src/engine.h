// 引擎核心 (host 端):載入權重、管理序列狀態、發射 megakernel
#pragma once
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "kapi.h"
#include "safetensors.h"

namespace q4 {
struct IpcRec { char name[48]; cudaIpcMemHandle_t h; };
struct Cands { const int* id; const float* lg; int n; };   // 一個位置的候選 (未排序,logit 為 BF16 原始權重精算值)

class Engine {
 public:
  struct Opt { std::string ckpt, gb10; int ctx = 32768; bool dbg = false; int want = 128; bool verbose = true; };
  explicit Engine(const Opt& o);
  ~Engine();
  void reset();                                   // 開新序列
  int pos() const { return pos_; }                // 已確定的 token 數 (主模型狀態涵蓋 [0, pos))
  int ctx() const { return o_.ctx; }

  // 主模型前向:tok[0..n-1] 位於 pos()..pos()+n-1。呼叫後需以 accept(m) 告知其中前 m 個成立
  void main_step(const int* tok, int n, bool nohead = false);
  void accept(int m);
  // MTP:對剛接受的 m 個位置 (hidden 來自最近一次 main_step 的列 0..m-1) 補 KV 並產生草稿候選。
  // next[i] = 第 i 個位置的「下一個 token」;之後的 draft_more 以上一次草稿自身的 hidden 續推
  void draft_first(int p0, const int* next, int m, bool nohead = false);
  void draft_more(int p, int next);
  // 預告:token t0 (前兩個為 t1, t2) 即將成為輸入。它的 n-gram 列在磁碟上,下次 GPU 執行期間先送出讀取
  void hint(int t0, int t1, int t2) { hints_.push_back({t0, t1, t2}); }
  int hist(int p) const { return p >= 0 && p < (int)hist_.size() ? hist_[p] : EOS_NGRAM; }   // 已確定的第 p 個 token
  // 批次前向:tok[0..n-1] 接在 pos() 之後,next 為再下一個 token (-1 = 未知,即提示的結尾)。結束後可直接 main_step。n <= prefill_max()
  void prefill(const int* tok, int n, int next); static int prefill_max();
  void head_step();                                // prefill 之後呼叫:算出最後一個位置的候選 (cands(0)),其 hidden 也已備妥,可接 draft_first(pos() - 1, ..)
  void warmup() { pre_init(); }                    // 預先配置批次前向的緩衝 (否則第一次 prefill 時才做)
  std::function<void(int l, int kind, const void* buf, bool bf16)> pre_probe; int probe_n = 0; bool pre_time = false; std::map<std::string, double> pre_ms;   // 除錯/剖析
  Cands cands(int col) const { return {cid_ + col * CAND, clog_ + col * CAND, ccnt_[col]}; }

  // 除錯
  const float* dbg() const { return dbg_; }
  const float* dev_x() const { return gb_.X; }             // 最終 x (device)
  const uint16_t* dev_lmhead() const { return mw_.lmhead; }
  cudaStream_t stream() const { return s_; }
  const uint64_t* prof_data() const { return prof_; }
  bool prof = false; int pfw = getenv("Q4_PFW") ? atoi(getenv("Q4_PFW")) : 12288;   // 剖析開關;L2 預抓視窗 (KiB)
  int park = getenv("Q4_PARK") ? atoi(getenv("Q4_PARK")) : 5512;   // 等路由期間最多先抓多少後續資料 (KiB)
  int nlay = NLAYER;
  double last_us = 0;
  int lmg_main = LMG, lmg_draft = LMG;

 private:
  Opt o_; SafeTensors st_; ModelW mw_{}; Glob gb_{}; SeqS sq_{}; cudaStream_t s_ = nullptr;
  std::vector<void*> dev_, pin_; std::vector<int> hist_;
  int pos_ = 0, acc_ = 0, par_ = 0, cpar_ = 0, lastn_ = 0, lastm_ = 1;
  uint16_t* emb_ = nullptr; uint8_t* ng_ = nullptr; int* cid_ = nullptr; float* clog_ = nullptr; int* ccnt_ = nullptr; float* dbg_ = nullptr; uint64_t* prof_ = nullptr; const PfE* prog_[5]; const PfE* build_prog(bool draft, bool sparse, bool head = false); float ngs_ = 0; float inv_[32];
  const uint16_t* embed_ = nullptr; std::vector<const uint8_t*> shard_;
  uint8_t *dense_ = nullptr, *experts_ = nullptr;
  std::vector<IpcRec> ipc_; std::vector<void*> ipcp_; uint8_t* ipc_open(const std::string& name);
  bool pre_ready_ = false; uint16_t* pemb_ = nullptr; uint8_t* png_ = nullptr; double lap_ = 0; void pre_init();
  void* dalloc(size_t b, bool zero = true); void* palloc(size_t b);
  uint8_t* load_file(const std::string& path, std::vector<Sec>& secs);
  void bind(const std::vector<Sec>& d, const std::vector<Sec>& e);
  struct Tri { int64_t a, b, c; }; std::vector<Tri> hints_; uint32_t* ngf_ = nullptr; uint32_t ngv_ = 0;
  void ngram_ptrs(Tri t, const uint8_t** src) const; static void willneed(const void* p, size_t b);
  void base(StepP& P, int pos, int n);
  void launch(bool draft, int n, const StepP& P); void wait(); double t0_ = 0;
};
}  // namespace q4
