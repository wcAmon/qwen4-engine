#include "engine.h"
#include "loader.h"
#include <atomic>
#include <chrono>
#include <cmath>
#include <map>
#include <thread>

namespace q4 {
static const KernelApi* API[NMAX + 1] = {nullptr, &kapi1, &kapi2, &kapi3, &kapi4};

void* Engine::dalloc(size_t b, bool zero) { void* p; CK(cudaMalloc(&p, b)); if (zero) CK(cudaMemset(p, 0, b)); dev_.push_back(p); return p; }
void* Engine::palloc(size_t b) { void* p; CK(cudaMallocHost(&p, b)); memset(p, 0, b); pin_.push_back(p); return p; }

// 權重檔:區段表 + 內容。若環境變數 Q4_IPC 指向保持器 (tools/q4hold) 的把手檔,直接對映已在 GPU 的權重
uint8_t* Engine::load_file(const std::string& path, std::vector<Sec>& secs) {
  uint64_t total; read_secs(path, secs, total); if (ipc_.empty()) { uint8_t* d = load_dev(path, total, o_.verbose); dev_.push_back(d); return d; }
  return ipc_open(path.substr(path.rfind('/') + 1));
}
uint8_t* Engine::ipc_open(const std::string& name) {
  for (auto& r : ipc_) if (name == r.name) { void* p; CK(cudaIpcOpenMemHandle(&p, r.h, cudaIpcMemLazyEnablePeerAccess)); ipcp_.push_back(p); return (uint8_t*)p; }
  fprintf(stderr, "保持器沒有 %s\n", name.c_str()); exit(1);
}

void Engine::bind(const std::vector<Sec>& ds, const std::vector<Sec>& es) {
  std::map<std::string, uint8_t*> m; for (auto& s : ds) m[s.name] = dense_ + s.off;
  auto at = [&](const std::string& n) { auto i = m.find(n); if (i == m.end()) { fprintf(stderr, "缺少區段 %s\n", n.c_str()); exit(1); } return i->second; };
  auto hc = [&](const std::string& n) { HcW w; auto* d = at(n + ".dn"); w.dn = (uint4*)d; w.dns = (uint32_t*)(d + (size_t)RG * 2 * DNG * TILE); auto* u = at(n + ".up"); w.up = (uint4*)u; w.ups = (uint2*)(u + (size_t)RG * 4 * 8 * TILE); w.nw = (float*)at(n + ".nw"); return w; };
  auto fp8s = [](uint8_t* b, int G, int KT) { return (uint32_t*)(b + (size_t)KT * G * TILE); };
  struct S8 { uint4* w; uint2* s; }; auto s8 = [&](const std::string& n, int G, int C) { auto* b = at(n); return S8{(uint4*)b, (uint2*)(b + (size_t)(C / 32) * G * TILE)}; };
  for (int l = 0; l <= NLAYER; l++) {
    char o[8]; snprintf(o, sizeof o, "L%02d", l); std::string O = o; LayerW& L = mw_.L[l]; L.ha = hc(O + ".ha"); L.hm = hc(O + ".hm");
    std::string A = O + (is_attn(l) ? ".a" : ".g"); auto* in = at(A + ".inp"); L.inp = (uint4*)in; L.inps = fp8s(in, is_attn(l) ? AINP_G : GINP_G, 64); auto* ot = at(A + ".out"); L.out = (uint4*)ot; L.outs = fp8s(ot, RG, 128); L.cst = (float*)at(A + ".cst");
    if (is_attn(l)) L.idx = (uint4*)at(A + ".idx"); else { L.conv = (float4*)at(A + ".conv"); L.ba = (uint4*)at(A + ".ba"); }
    auto sh = s8(O + ".m.sh", 80, D); L.sh = sh.w; L.shs = sh.s; L.sg = (float*)at(O + ".m.sg"); L.gs = (float4*)at(O + ".m.gs"); auto sd = s8(O + ".m.shd", RG, DFF); L.shd = sd.w; L.shds = sd.s;
    const Sec& e0 = es[l * NEXP]; snprintf(o, sizeof o, "L%02d", l); if (std::string(e0.name) != O + ".e000" || es[l * NEXP + 255].off - e0.off != 255 * EX_BYTES) { fprintf(stderr, "專家檔順序錯誤\n"); exit(1); } L.ex = experts_ + e0.off;
  }
  auto k = s8("L01.p.key", RG * 4, D), v = s8("L01.p.val", RG, D); PleW& p = mw_.ple; p.key = k.w; p.keys = k.s; p.val = v.w; p.vals = v.s; p.nk = (float*)at("L01.p.nk"); p.nq = (float*)at("L01.p.nq"); p.nc = (float*)at("L01.p.nc"); p.conv = (float4*)at("L01.p.conv");
  mw_.fin = hc("F.h"); mw_.mfin = hc("M.h"); auto* lm = at("F.lm4"); mw_.lm4 = (uint4*)lm; mw_.lm4s = (float4*)(lm + (size_t)32 * LMG * TILE);
  auto e = s8("M.fce", RG, D), h = s8("M.fch", RG, D); mw_.fce = e.w; mw_.fces = e.s; mw_.fch = h.w; mw_.fchs = h.s; mw_.mne = (float*)at("M.ne"); mw_.mnh = (float*)at("M.nh");
}

Engine::Engine(const Opt& o) : o_(o), st_(o.ckpt) {
  CK(cudaSetDevice(0)); CK(cudaStreamCreate(&s_)); double t0 = now(); std::vector<Sec> d, e; o_.ctx = (o_.ctx + 3) & ~3;
  if (const char* q = getenv("Q4_IPC")) { FILE* f = fopen(q, "rb"); if (!f) { perror(q); exit(1); } IpcRec r; while (fread(&r, sizeof r, 1, f) == 1) ipc_.push_back(r); fclose(f); }
  dense_ = load_file(o.gb10 + "/q4.dense", d); experts_ = load_file(o.gb10 + "/q4.experts", e); bind(d, e);
  auto lap = [&](const char* w) { if (getenv("Q4_TIMING")) fprintf(stderr, "  [%.2f s] %s\n", now() - t0, w); }; lap("權重檔");
  const Tensor& lh = st_.get("lm_head.weight"); if (ipc_.empty()) { auto* lp = (uint16_t*)dalloc(lh.bytes, false); CK(cudaMemcpy(lp, lh.data, lh.bytes, cudaMemcpyHostToDevice)); mw_.lmhead = lp; } else mw_.lmhead = (uint16_t*)ipc_open("lm_head");
  lap("lm_head");
  { auto& t = st_.get("model.language_model.embed_tokens.weight"); embed_ = (const uint16_t*)t.data; willneed(t.data, t.bytes); } const std::string P = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
  for (int i = 0; st_.has(P + ".shard_" + std::to_string(i) + ".weight"); i++) { auto& t = st_.get(P + ".shard_" + std::to_string(i) + ".weight"); shard_.push_back(t.data); auto a = (uintptr_t)t.data & ~4095ull; madvise((void*)a, t.bytes, MADV_RANDOM); }
  { auto& t = st_.get(P + ".weight_scale"); if (t.dtype == "BF16") { uint32_t u = (uint32_t)*(const uint16_t*)t.data << 16; memcpy(&ngs_, &u, 4); } else memcpy(&ngs_, t.data, 4); }
  lap("n-gram 表對映");
  if (const std::string lp = o.gb10 + "/q4.lowrank"; access(lp.c_str(), R_OK) == 0 && !(getenv("Q4_LR") && !atoi(getenv("Q4_LR")))) {   // 草稿 lm_head 的低秩粗篩表 (可省略)
    int h[4] = {}; FILE* f = fopen(lp.c_str(), "rb"); if (fread(h, 4, 4, f) != 4 || h[0] != LR_MAGIC || h[1] != LRK || h[2] != LMG) { fprintf(stderr, "%s 格式不符,請重跑 q4lowrank\n", lp.c_str()); exit(1); } fclose(f);
    uint8_t* d = load_dev(lp, LR_BYTES, o.verbose); dev_.push_back(d); mw_.lmp = (uint16_t*)(d + LR_HEAD); mw_.lmrs = (float4*)(d + LR_HEAD + (size_t)LRK * D * 2); mw_.lmr = (uint4*)(d + LR_HEAD + (size_t)LRK * D * 2 + (size_t)LMG * 256);
  }
  const size_t F = 4, ctx = o_.ctx;
  gb_.ctr = (uint32_t*)dalloc(256); gb_.z = (float*)dalloc((size_t)Z_ROWS * NMAX * F); gb_.za = (float*)dalloc((size_t)A_TOTAL * F); gb_.down = (float*)dalloc((size_t)DNG * 16 * NMAX * F); gb_.X = (float*)dalloc(NMAX * D * F); gb_.Y = (float*)dalloc(NMAX * 4096 * F); gb_.qk = (float*)dalloc(NMAX * 4096 * F);
  gb_.aq = (float*)dalloc(NMAX * 4096 * F); gb_.ag = (float*)dalloc(NMAX * 4096 * F); gb_.akv = (float*)dalloc(NMAX * 1024 * F); gb_.iq = (float*)dalloc(NMAX * 512 * F); gb_.yex = (float*)dalloc(8 * NMAX * DFF * F); gb_.hout = (float*)dalloc((size_t)NMAX * HS * F); gb_.hm = (float*)dalloc((size_t)NMAX * HS * F);
  gb_.lg = (float*)dalloc((size_t)NMAX * VOCAB * F); gb_.score = (float*)dalloc(NMAX * (ctx / 4) * F); gb_.sel = (int*)dalloc(NMAX * IDX_TOPK * F); gb_.cand = (int*)dalloc(NMAX * CAND * F);
  sq_.ctx = ctx; sq_.gs = (float4*)dalloc((size_t)NGL << 21); sq_.cring = (float*)dalloc((size_t)NGL * CRING * GINP_G * 16 * F); sq_.pk = (float*)dalloc((size_t)2 * NGL * NMAX * 2048 * F); sq_.pd = (float*)dalloc((size_t)2 * NGL * NMAX * 4096 * F); sq_.pg = (float*)dalloc((size_t)2 * NGL * NMAX * 32 * F); sq_.pring = (float*)dalloc((size_t)PRING * HS * F);
  sq_.K = (uint16_t*)dalloc(ctx * NAL * 1024, false); sq_.V = (uint16_t*)dalloc(ctx * NAL * 1024); sq_.ck = (uint16_t*)dalloc((ctx / 4) * NAL * 256, false); sq_.iring = (float*)dalloc((size_t)NAL * IRING * IDX_D * F);
  lap("狀態配置");
  for (int k = 0; k < 2; k++) prog_[k] = build_prog(false, k); prog_[2] = build_prog(true, false); prog_[3] = build_prog(true, true); prog_[4] = build_prog(false, false, true);
  if (o_.dbg) { dbg_ = (float*)palloc((size_t)(NLAYER + 1) * 5 * NMAX * HS * F); gb_.dbg = dbg_; }
  prof_ = (uint64_t*)palloc(8 * 4096); gb_.prof = prof_;
  emb_ = (uint16_t*)palloc(NMAX * D * 2); ng_ = (uint8_t*)palloc(NMAX * D); cid_ = (int*)palloc(NMAX * CAND * 4); clog_ = (float*)palloc(NMAX * CAND * 4); ccnt_ = (int*)palloc(NMAX * 4); ngf_ = (uint32_t*)palloc(64);
  for (int i = 0; i < 32; i++) inv_[i] = (float)(1.0 / std::pow(1.0e7, 2.0 * i / 64));
  for (int n = 1; n <= NMAX; n++) API[n]->setup(mw_, gb_, sq_);
  lap("kernel 設定");
  CK(cudaStreamSynchronize(s_)); if (o_.verbose) { size_t f, t; cudaMemGetInfo(&f, &t); fprintf(stderr, "引擎就緒: %.1f s, ctx=%d\n", now() - t0, o_.ctx); }
}
// 預抓區段表:順序與大小必須和 kern.cuh 各階段的 adv() 一致 (t_bench 會核對兩端總和)
const PfE* Engine::build_prog(bool draft, bool sparse, bool head) {   // head:只有最後的 mixer 與 lm_head
  std::vector<PfE> v; auto seg = [&](const void* p, size_t kib, uint32_t k = PF_SEG) { v.push_back({(uint64_t)p, (uint32_t)kib, k}); };
  auto dn = [&](const HcW& w) { seg(w.dns, 136); seg(w.nw, 32); seg(w.dn, 2176); }; auto up = [&](const HcW& w) { seg(w.ups, 64); seg(w.up, 2048); };
  for (int l = draft ? NLAYER : 0; !head && l < (draft ? NLAYER + 1 : NLAYER); l++) {
    const LayerW& L = mw_.L[l];
    if (l == 1) for (int k = 0; k < 64; k++) { const int kt = (k >> 2) + 16 * (k & 3); seg(mw_.ple.key + (size_t)kt * RG * 4 * 32, 256); seg(mw_.ple.val + (size_t)kt * RG * 32, 64); }
    dn(L.ha); up(L.ha);
    if (is_attn(l)) { const size_t kb = (size_t)(l >> 2) * sq_.ctx * 512; seg(L.inps, 576); seg(L.inp, 18432); if (sparse) seg(L.idx, K_IDX); else { seg(sq_.K + kb, 0, PF_POS); seg(sq_.V + kb, 0, PF_POS); } }
    else { seg(L.ba, 256); seg(L.conv, 192); seg(L.inps, 768); seg(L.inp, 24576); seg((char*)sq_.gs + ((size_t)(l - (l >> 2)) << 21), K_GS); }
    seg(L.outs, 256); seg(L.out, 8192); dn(L.hm); up(L.hm); seg(L.shs, 80); seg(L.sh, 2560); seg(L.ex, 0, PF_EXP); seg(L.shds, 32); seg(L.shd, 1024);
  }
  const HcW& f = draft ? mw_.mfin : mw_.fin; dn(f); if (!draft) up(f); seg(nullptr, 0, PF_HEAD); if (draft) up(f);
  const int lmg = draft ? lmg_draft : lmg_main;
  const bool lr = draft && mw_.lmr; for (int g = 0; g < lmg; g += LM_RND) {   // 最後一輪不足一整輪:只抓有效部分 (否則會讀到配置範圍之外),位置照樣前進
    const int ng = std::min(LM_RND, lmg - g); auto part = [&](const void* p, uint32_t k) { const uint32_t e = (uint64_t)k * ng / LM_RND; seg(p, e); if (e < k) seg(nullptr, k - e, PF_SKIP); };
    part((lr ? mw_.lmrs : mw_.lm4s) + (size_t)g * 16, K_LMS); for (int kt = 0; kt < (lr ? LRK / 64 : 32); kt++) part((lr ? mw_.lmr : mw_.lm4) + ((size_t)kt * LMG + g) * 32, K_LMT);
  }
  seg(nullptr, 0, PF_END);
  if (park > 0) { std::vector<PfE> o; for (size_t i = 0; i < v.size(); i++) { if (v[i].kind == PF_EXP) { int left = park; for (size_t j = i + 1; left > 0 && v[j].kind == PF_SEG; j++) { PfE e = v[j]; e.kib = std::min<int>(e.kib, left); left -= e.kib; e.kind = PF_PARK; o.push_back(e); } } o.push_back(v[i]); } v.swap(o); }
  auto* d = (PfE*)dalloc(v.size() * sizeof(PfE), false); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(PfE), cudaMemcpyHostToDevice)); return d;
}

Engine::~Engine() { cudaStreamSynchronize(s_); for (void* p : ipcp_) cudaIpcCloseMemHandle(p); for (void* p : dev_) cudaFree(p); for (void* p : pin_) cudaFreeHost(p); cudaStreamDestroy(s_); }

void Engine::reset() {
  CK(cudaMemsetAsync(sq_.gs, 0, (size_t)NGL << 21, s_)); CK(cudaMemsetAsync(sq_.cring, 0, (size_t)NGL * CRING * GINP_G * 64, s_)); CK(cudaMemsetAsync(sq_.pring, 0, (size_t)PRING * HS * 4, s_)); CK(cudaMemsetAsync(sq_.iring, 0, (size_t)NAL * IRING * IDX_D * 4, s_));
  pos_ = acc_ = lastn_ = 0; hist_.clear();
}

// token (t0; 前文 t1, t2) 的 16 個 n-gram 雜湊列 (bigram 8 頭 + trigram 8 頭),各 128 bytes。前文跨過 EOS 或不存在時以 EOS 代替
void Engine::ngram_ptrs(Tri t, const uint8_t** src) const {
  static const int64_t M[3] = {23703573157769, 20109073645365, 8052911324071};
  static const int64_t V[16] = {10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};
  if (t.b == EOS_NGRAM) t.c = EOS_NGRAM;
  const int64_t b = (t.a * M[0]) ^ (t.b * M[1]), c = b ^ (t.c * M[2]); int64_t off = 0;
  for (int h = 0; h < 16; h++) { const int64_t id = (h < 8 ? b : c) % V[h] + off; off += V[h]; src[h] = shard_[id / NG_SHARD_ROWS] + (id % NG_SHARD_ROWS) * NG_DIM; }
}
void Engine::willneed(const void* p, size_t b) { const uintptr_t a = (uintptr_t)p & ~4095ull; madvise((void*)a, (uintptr_t)p + b - a, MADV_WILLNEED); }

void Engine::base(StepP& P, int pos, int n) {
  P.pos = pos; P.nlay = nlay; P.dbg = o_.dbg; P.prof = prof; P.pfw = nlay == NLAYER ? pfw : 0; P.prog = prog_[((pos + n) >> 2) > IDX_TOPK]; P.want = o_.want; P.cpar = cpar_; cpar_ ^= 1; P.cid = cid_; P.clog = clog_; P.ccnt = ccnt_; P.emb = emb_; P.ng = ng_; P.ngs = ngs_;
  for (int j = 0; j < n; j++) for (int i = 0; i < 32; i++) { float a = (float)(pos + j) * inv_[i]; P.c[j][i] = std::cos(a); P.s[j][i] = std::sin(a); }
  const int b = ((pos + n) >> 2) - 1; for (int i = 0; i < 32; i++) { float a = (float)(b * 4) * inv_[i]; P.bc[i] = std::cos(a); P.bs[i] = std::sin(a); }
}
void Engine::launch(bool draft, int n, const StepP& P) {
  t0_ = now(); CK(API[n]->launch(draft, P, s_));
  for (auto& t : hints_) { const uint8_t* r[16]; ngram_ptrs(t, r); for (auto* q : r) willneed(q, NG_DIM); } hints_.clear();   // GPU 忙碌時順便預讀
}
void Engine::wait() { CK(cudaStreamSynchronize(s_)); last_us = (now() - t0_) * 1e6; }

void Engine::main_step(const int* tok, int n, bool nohead) {
  if (n < 1 || n > NMAX || pos_ + n > o_.ctx) { fprintf(stderr, "main_step: 參數超界\n"); exit(1); }
  hist_.resize(pos_); hist_.insert(hist_.end(), tok, tok + n); StepP P{}; base(P, pos_, n); P.acc = acc_; P.par = par_; P.lmg = lmg_main; P.nohead = nohead;
  for (int j = 0; j < n; j++) memcpy(emb_ + j * D, embed_ + (size_t)tok[j] * D, D * 2);
  P.ngf = ngf_; P.ngv = ++ngv_; const uint8_t* r[NMAX][16]; for (int j = 0; j < n; j++) ngram_ptrs({hist(pos_ + j), hist(pos_ + j - 1), hist(pos_ + j - 2)}, r[j]);
  launch(false, n, P);   // 先發射,再讀 n-gram 列:平行送出全部讀取,然後才逐一觸碰
  for (int j = 0; j < n; j++) for (auto* q : r[j]) willneed(q, NG_DIM);
  for (int j = 0; j < n; j++) for (int h = 0; h < 16; h++) memcpy(ng_ + j * D + h * NG_DIM, r[j][h], NG_DIM);
  __atomic_store_n(ngf_, ngv_, __ATOMIC_RELEASE); wait(); par_ ^= 1; acc_ = 0; lastn_ = n;
}
void Engine::head_step() { StepP P{}; base(P, pos_ - 1, 1); P.nlay = 0; P.pfw = pfw; P.prog = prog_[4]; P.lmg = lmg_main; P.hsrc = gb_.hout; launch(false, 1, P); wait(); }
void Engine::accept(int m) { if (m < 0 || m > lastn_) { fprintf(stderr, "accept: 超界\n"); exit(1); } acc_ = m; pos_ += m; lastn_ = 0; hist_.resize(pos_); }
void Engine::draft_first(int p0, const int* next, int m, bool nohead) {
  if (m < 1 || m > NMAX || p0 < 0 || p0 + m > o_.ctx) { fprintf(stderr, "draft_first: 參數超界\n"); exit(1); }
  StepP P{}; base(P, p0, m); P.prog = prog_[2 + (((p0 + m) >> 2) > IDX_TOPK)]; P.lmg = lmg_draft; if (mw_.lmr) P.want = LR_WANT; P.nohead = nohead; P.hsrc = gb_.hout; P.hcol = 0; for (int j = 0; j < m; j++) memcpy(emb_ + j * D, embed_ + (size_t)next[j] * D, D * 2);
  launch(true, m, P); wait(); lastm_ = m;
}
void Engine::draft_more(int p, int next) { if (p < 1 || p >= o_.ctx) { fprintf(stderr, "draft_more: 參數超界\n"); exit(1); } StepP P{}; base(P, p, 1); P.prog = prog_[2 + (((p + 1) >> 2) > IDX_TOPK)]; P.lmg = lmg_draft; if (mw_.lmr) P.want = LR_WANT; P.hsrc = gb_.hm; P.hcol = lastm_ - 1; memcpy(emb_, embed_ + (size_t)next * D, D * 2); launch(true, 1, P); wait(); lastm_ = 1; }
}  // namespace q4
