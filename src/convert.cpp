// checkpoint (safetensors, NVFP4/MXFP8/BF16) -> 引擎專用 tile 佈局
//   q4.dense   : 每步必讀的權重,依執行順序排列
//   q4.experts : 41 層 × 256 專家
// 原為 FP4/FP8 者位元照搬;原為 BF16 的大矩陣編成 S8(8-bit 符號-絕對值 + 每 16/32 欄一個 1-byte 尺度)並回報 SNR。
#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <mutex>
#include <omp.h>
#include "layout.h"
#include "safetensors.h"
using namespace q4;

static inline float bf16(uint16_t v) { uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }
static std::vector<float> E4M3_POS;  // 正值表, index = 7-bit code
static void init_tables() {
  E4M3_POS.resize(127);
  for (int c = 0; c < 127; c++) { int e = c >> 3, m = c & 7; E4M3_POS[c] = e ? std::ldexp(1.f + m / 8.f, e - 7) : std::ldexp(m / 8.f, -6); }
}
static uint8_t e4m3_enc(float x) {  // 最近值
  float a = std::fabs(x); uint8_t s = std::signbit(x) ? 0x80 : 0;
  auto it = std::lower_bound(E4M3_POS.begin(), E4M3_POS.end(), a);
  if (it == E4M3_POS.end()) return s | 126;
  int i = it - E4M3_POS.begin();
  if (i > 0 && a - E4M3_POS[i - 1] < E4M3_POS[i] - a) i--;
  return s | i;
}
static const float E2M1_POS[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
static uint8_t e2m1_enc(float x) {
  float a = std::fabs(x); int b = 0; for (int i = 1; i < 8; i++) if (std::fabs(a - E2M1_POS[i]) < std::fabs(a - E2M1_POS[b])) b = i;
  return (std::signbit(x) ? 8 : 0) | b;
}

struct Snr { double s = 0, n = 0; void add(double sig, double noise) { s += sig; n += noise; } double db() const { return n > 0 ? 10 * std::log10(s / n) : 999; } };
static std::mutex g_mu; static std::vector<std::pair<std::string, double>> g_snr;
static void report(const std::string& n, const Snr& s) { std::lock_guard<std::mutex> l(g_mu); g_snr.push_back({n, s.db()}); }

// S8:8-bit 符號-絕對值 + 每區塊(32 或 16 欄)1 byte 尺度。尺度碼 c -> float 位元 S8_BASE + (c<<20),即 5 位指數 + 3 位尾數,範圍 2^-34..2^-2
static float s8_scale(int c) { uint32_t u = S8_BASE + ((uint32_t)c << 20); float f; memcpy(&f, &u, 4); return f; }
static uint8_t quant_s8(const float* w, int n, int stride, uint8_t* q, Snr& st) {
  float m = 0; double sig = 0; for (int i = 0; i < n; i++) { float v = w[(size_t)i * stride]; m = std::max(m, std::fabs(v)); sig += (double)v * v; }
  if (m == 0) { std::fill(q, q + n, 0); return 0; }
  float s = m / 127.f; uint32_t u; memcpy(&u, &s, 4); int c0 = u <= S8_BASE ? 0 : std::min<int>(255, (u - S8_BASE + 0xFFFFF) >> 20), bc = c0; double be = 1e300;
  for (int c = std::max(0, c0 - 1); c <= c0; c++) { double e = 0, f = s8_scale(c); for (int i = 0; i < n; i++) { double v = w[(size_t)i * stride], k = std::min(127.0, std::nearbyint(std::fabs(v) / f)); double d = std::fabs(v) - k * f; e += d * d; } if (e < be) { be = e; bc = c; } }
  double f = s8_scale(bc); for (int i = 0; i < n; i++) { float v = w[(size_t)i * stride]; int k = std::min(127, (int)std::nearbyint(std::fabs(v) / f)); q[i] = (uint8_t)(k | (std::signbit(v) ? 128 : 0)); }
  st.add(sig, be); return (uint8_t)bc;
}
// 4-bit: u4 = int4 + 8, 對裁剪點做 MSE 搜尋
static float quant_i4(const float* w, int n, uint8_t* q, Snr& st) {
  float m = 0; for (int i = 0; i < n; i++) m = std::max(m, std::fabs(w[i]));
  if (m == 0) { std::fill(q, q + n, 8); return 1.f; }
  float bs = m / 7.f; double be = 1e30;
  for (float c = 1.0f; c > 0.3f; c -= 0.05f) { float s = m * c / 7.5f; double e = 0; for (int i = 0; i < n; i++) { float k = std::clamp(std::nearbyint(w[i] / s), -8.f, 7.f); float d = w[i] - k * s; e += d * d; } if (e < be) { be = e; bs = s; } }
  double sig = 0; for (int i = 0; i < n; i++) { int k = std::clamp((int)std::lrint(w[i] / bs), -8, 7); q[i] = (uint8_t)(k + 8); sig += (double)w[i] * w[i]; }
  st.add(sig, be); return bs;
}

// tile 打包 (get(row 0..15, col 0..ncol-1) -> 元素位元)
template <class F> static void pack8(uint8_t* t, F get) {
  for (int g = 0; g < 8; g++) for (int q = 0; q < 4; q++) { uint8_t* l = t + (4 * g + q) * 16;
    for (int j = 0; j < 4; j++) { l[j] = get(g, 4 * q + j); l[4 + j] = get(g + 8, 4 * q + j); l[8 + j] = get(g, 16 + 4 * q + j); l[12 + j] = get(g + 8, 16 + 4 * q + j); } }
}
template <class F> static void pack4(uint8_t* t, F get) {
  for (int g = 0; g < 8; g++) for (int q = 0; q < 4; q++) { uint32_t* l = (uint32_t*)(t + (4 * g + q) * 16); uint32_t a = 0, b = 0, c = 0, d = 0;
    for (int j = 0; j < 8; j++) { a |= (uint32_t)get(g, 8 * q + j) << (4 * j); b |= (uint32_t)get(g + 8, 8 * q + j) << (4 * j); c |= (uint32_t)get(g, 32 + 8 * q + j) << (4 * j); d |= (uint32_t)get(g + 8, 32 + 8 * q + j) << (4 * j); }
    l[0] = a; l[1] = b; l[2] = c; l[3] = d; }
}
template <class F> static void pack16(uint8_t* t, F get) {
  for (int g = 0; g < 8; g++) for (int q = 0; q < 4; q++) { uint16_t* l = (uint16_t*)(t + (4 * g + q) * 16);
    for (int j = 0; j < 2; j++) { l[j] = get(g, 2 * q + j); l[2 + j] = get(g + 8, 2 * q + j); l[4 + j] = get(g, 8 + 2 * q + j); l[6 + j] = get(g + 8, 8 + 2 * q + j); } }
}

struct Task { std::string name; size_t size; std::function<void(uint8_t*)> fn; };
struct Out {
  std::vector<Task> tasks;
  void add(const std::string& n, size_t sz, std::function<void(uint8_t*)> f) { tasks.push_back({n, sz, std::move(f)}); }
  void write(const std::string& path, int nthreads) {
    size_t hdr = sizeof(Hdr) + tasks.size() * sizeof(Sec), off = (hdr + 4095) & ~4095ull; std::vector<Sec> secs(tasks.size());
    for (size_t i = 0; i < tasks.size(); i++) { memset(&secs[i], 0, sizeof(Sec)); if (tasks[i].name.size() >= 48) { fprintf(stderr, "名稱過長\n"); exit(1); } strcpy(secs[i].name, tasks[i].name.c_str()); secs[i].off = off; secs[i].size = tasks[i].size; off = (off + tasks[i].size + 4095) & ~4095ull; }
    std::string tmp = path + ".tmp"; int fd = open(tmp.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0 || ftruncate(fd, off)) { perror(tmp.c_str()); exit(1); }
    auto* p = (uint8_t*)mmap(nullptr, off, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0); if (p == MAP_FAILED) { perror("mmap out"); exit(1); }
    std::atomic<size_t> done{0};
#pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
    for (size_t i = 0; i < tasks.size(); i++) { tasks[i].fn(p + secs[i].off); size_t d = ++done; if (d % 200 == 0 || d == tasks.size()) { fprintf(stderr, "\r  %s: %zu/%zu", path.c_str(), d, tasks.size()); } }
    fprintf(stderr, "\n"); Hdr h{}; memcpy(h.magic, "Q4GB10", 7); h.version = FILE_VERSION; h.nsec = tasks.size(); h.total = off; memcpy(p, &h, sizeof h); memcpy(p + sizeof h, secs.data(), secs.size() * sizeof(Sec));
    if (msync(p, off, MS_SYNC)) { perror("msync"); exit(1); } munmap(p, off); close(fd);
    if (rename(tmp.c_str(), path.c_str())) { perror("rename"); exit(1); }
    fprintf(stderr, "  寫出 %s  %.3f GiB  %zu sections\n", path.c_str(), off / 1073741824.0, tasks.size());
  }
};

struct Conv {
  const SafeTensors& st; Out dense, ex; std::string P = "model.language_model.";
  explicit Conv(const SafeTensors& s) : st(s) {}
  std::vector<float> f32(const std::string& n) const { auto& t = st.get(n); if (t.dtype != "BF16") { fprintf(stderr, "%s 不是 BF16\n", n.c_str()); exit(1); } size_t k = t.bytes / 2; std::vector<float> v(k); auto* p = (const uint16_t*)t.data; for (size_t i = 0; i < k; i++) v[i] = bf16(p[i]); return v; }

  // ---- hyper-connection 單元 ----
  void hc(const std::string& o, const std::string& src, bool inject) {
    // down: [r][cp][rg 17][512] + 尺度 [r][cp][rg][g 8]{列 g 流 2cp, 列 g+8 流 2cp, 列 g 流 2cp+1, 列 g+8 流 2cp+1}
    dense.add(o + ".dn", (size_t)RG * 2 * DNG * (TILE + 32), [=, this](uint8_t* b) {
      auto d = f32(src + ".input_mix_weight_down.weight"); std::vector<float> inj; if (inject) inj = f32(src + ".block_inject_weight.weight");
      uint8_t* sb = b + (size_t)RG * 2 * DNG * TILE; Snr s; int used = inject ? 260 : 256;
      for (int r = 0; r < RG; r++) for (int cp = 0; cp < 2; cp++) for (int rg = 0; rg < DNG; rg++) { uint8_t q[16][32]; size_t ti = ((size_t)r * 2 + cp) * DNG + rg;
        for (int row = 0; row < 16; row++) for (int h = 0; h < 2; h++) { int R = rg * 16 + row; uint8_t c = 0; if (R < used) c = quant_s8((R < 256 ? &d[(size_t)R * HS] : &inj[(size_t)(R - 256) * HS]) + (2 * cp + h) * D + r * 16, 16, 1, &q[row][h * 16], s); else memset(&q[row][h * 16], 0, 16); sb[(ti * 8 + (row & 7)) * 4 + h * 2 + (row >> 3)] = c; }
        pack8(b + ti * TILE, [&](int row, int col) { return q[row][col]; }); }
      report(o + ".dn", s);
    });
    // up: [r][c][kt 8][512] + 尺度 [r][c][part 2][g 8][列 g: 4 tiles | 列 g+8: 4 tiles]
    dense.add(o + ".up", (size_t)RG * 4 * 8 * (TILE + 16), [=, this](uint8_t* b) {
      auto u = f32(src + ".input_mix_weight_up.weight"); uint8_t* sb = b + (size_t)RG * 4 * 8 * TILE; Snr s;
      for (int r = 0; r < RG; r++) for (int c = 0; c < 4; c++) for (int kt = 0; kt < 8; kt++) { uint8_t q[16][32]; size_t rc = r * 4 + c;
        for (int row = 0; row < 16; row++) sb[((rc * 2 + (kt & 1)) * 8 + (row & 7)) * 8 + (row >> 3) * 4 + (kt >> 1)] = quant_s8(&u[((size_t)c * D + r * 16 + row) * LR + kt * 32], 32, 1, q[row], s);
        pack8(b + (rc * 8 + kt) * TILE, [&](int row, int col) { return q[row][col]; }); }
      report(o + ".up", s);
    });
    rc_vec(o + ".nw", src + ".hc_norm.weight");
  }
  // 1+w, 排成 [r][c][16]
  void rc_vec(const std::string& o, const std::string& src) { dense.add(o, HS * 4, [=, this](uint8_t* b) { auto w = f32(src); auto* f = (float*)b; for (int r = 0; r < RG; r++) for (int c = 0; c < 4; c++) for (int i = 0; i < 16; i++) f[(r * 4 + c) * 16 + i] = 1 + w[c * D + r * 16 + i]; }); }
  void onep(const std::string& o, const std::string& src, bool add1 = true) { size_t n = st.get(src).bytes / 2; dense.add(o, n * 4, [=, this](uint8_t* b) { auto w = f32(src); auto* f = (float*)b; for (size_t i = 0; i < n; i++) f[i] = (add1 ? 1.f : 0.f) + w[i]; }); }

  // ---- FP8 (MXFP8) 矩陣:列組清單由 rowsrc 決定 ----
  struct RowRef { const uint8_t* w; const uint8_t* s; };   // 一列的 FP8 位元與 u8 指數
  struct Fp8Mat { std::vector<uint8_t> w, s; const uint8_t *pw, *ps; int C; RowRef row(int64_t r) const { return {pw + r * C, ps + r * (C / 32)}; } };
  Fp8Mat fp8mat(const std::string& n, const std::string& rep) const {
    auto& t = st.get(n + ".weight"); Fp8Mat m; m.C = t.shape[1];
    if (t.dtype == "F8_E4M3") { m.pw = t.data; m.ps = st.get(n + ".weight_scale").data; return m; }
    // BF16 -> MXFP8 (只用於 MTP 草稿層,不影響輸出正確性)
    auto f = f32(n + ".weight"); m.w.resize(f.size()); m.s.resize(f.size() / 32); Snr s;
    for (size_t b = 0; b < m.s.size(); b++) { float mx = 0; for (int i = 0; i < 32; i++) mx = std::max(mx, std::fabs(f[b * 32 + i])); int e = mx > 0 ? (int)std::ceil(std::log2(mx / 448.f)) : 0; m.s[b] = (uint8_t)(e + 127); double sg = 0, no = 0;
      for (int i = 0; i < 32; i++) { uint8_t c = e4m3_enc(std::ldexp(f[b * 32 + i], -e)); m.w[b * 32 + i] = c; float v = std::ldexp(E4M3_POS[c & 127], e) * (c & 128 ? -1 : 1); sg += f[b * 32 + i] * f[b * 32 + i]; no += (v - f[b * 32 + i]) * (v - f[b * 32 + i]); } s.add(sg, no); }
    m.pw = m.w.data(); m.ps = m.s.data(); report(rep + " (bf16->mxfp8)", s); return m;
  }
  // G 列組 × KT tiles(32 欄), P 個 K 切片(cyclic)。尺度緊接權重之後:[p][g][lane][KT/P/2 bytes]
  template <class RF> static void put_fp8(uint8_t* b, int G, int KT, int P, RF rowof) {
    int T = KT / P, per = T / 2; uint8_t* sb = b + (size_t)KT * G * TILE;
#pragma omp parallel for
    for (int g = 0; g < G; g++) { RowRef rr[16]; for (int i = 0; i < 16; i++) rr[i] = rowof(g, i);
      for (int kt = 0; kt < KT; kt++) pack8(b + ((size_t)kt * G + g) * TILE, [&](int row, int col) { return rr[row].w[kt * 32 + col]; });
      for (int p = 0; p < P; p++) for (int lane = 0; lane < 32; lane++) { int gg = lane >> 2, q = lane & 3; uint8_t* d = sb + (((size_t)p * G + g) * 32 + lane) * per;
        // lane q 持有 t 在 [q*T/4, (q+1)*T/4) 的尺度: 先列 gg, 後列 gg+8
        for (int j = 0; j < T / 4; j++) { int t = q * (T / 4) + j, kt = p + P * t; d[j] = rr[gg].s[kt]; d[T / 4 + j] = rr[gg + 8].s[kt]; } } }
  }
  static size_t fp8_size(int G, int KT) { return (size_t)KT * G * TILE + (size_t)KT * G * 16; }

  // ---- S8 矩陣: [kt][g][512] + 尺度 [part KT/4][g][g8 8][列 g: 4 tiles | 列 g+8: 4 tiles],tile kt = part + (KT/4)*t ----
  template <class RF> void put_s8(uint8_t* b, int G, int C, RF rowf, const std::string& nm) {
    int KT = C / 32, NP = KT / 4; uint8_t* sb = b + (size_t)KT * G * TILE; Snr tot;
#pragma omp parallel
    { Snr s;
#pragma omp for
      for (int g = 0; g < G; g++) for (int kt = 0; kt < KT; kt++) { uint8_t q[16][32]; int part = kt % NP, t = kt / NP;
        for (int i = 0; i < 16; i++) sb[(((size_t)part * G + g) * 8 + (i & 7)) * 8 + (i >> 3) * 4 + t] = quant_s8(rowf(g, i) + kt * 32, 32, 1, q[i], s);
        pack8(b + ((size_t)kt * G + g) * TILE, [&](int row, int col) { return q[row][col]; }); }
#pragma omp critical
      tot.add(s.s, s.n); }
    report(nm, tot);
  }
  static size_t s8_size(int G, int C) { return (size_t)(C / 32) * G * (TILE + 16); }

  void gdn(const std::string& o, const std::string& s) {
    dense.add(o + ".inp", fp8_size(GINP_G, 64), [=, this](uint8_t* b) {
      auto qkv = fp8mat(s + ".in_proj_qkv", o), z = fp8mat(s + ".in_proj_z", o);
      put_fp8(b, GINP_G, 64, 1, [&](int g, int i) { int kind, idx; gdn_slot(g % NSM, g / NSM, kind, idx); return kind == 2 ? z.row(idx * 16 + i) : qkv.row((kind == 1 ? 4096 : 0) + idx * 16 + i); });
    });
    dense.add(o + ".conv", (size_t)GINP_G * 16 * 16, [=, this](uint8_t* b) { auto c = f32(s + ".conv1d.weight"); auto* f = (float*)b; for (int g = 0; g < GINP_G; g++) { int kind, idx; gdn_slot(g % NSM, g / NSM, kind, idx); for (int i = 0; i < 16; i++) for (int t = 0; t < 4; t++) f[(g * 16 + i) * 4 + t] = kind == 2 ? 0.f : c[((kind == 1 ? 4096 : 0) + idx * 16 + i) * 4 + t]; } });
    dense.add(o + ".ba", (size_t)4 * 128 * TILE, [=, this](uint8_t* b) { auto* pb = (const uint16_t*)st.get(s + ".in_proj_b.weight").data; auto* pa = (const uint16_t*)st.get(s + ".in_proj_a.weight").data;
      for (int kt = 0; kt < 128; kt++) for (int g = 0; g < 4; g++) pack16(b + ((size_t)kt * 4 + g) * TILE, [&](int row, int col) { int r = g * 16 + row; return (r < 32 ? pb : pa)[(size_t)(r & 31) * D + kt * 16 + col]; }); });
    dense.add(o + ".out", fp8_size(RG, 128), [=, this](uint8_t* b) { auto m = fp8mat(s + ".out_proj", o); put_fp8(b, RG, 128, 8, [&](int g, int i) { return m.row(g * 16 + i); }); });
    dense.add(o + ".cst", (32 + 32 + 128) * 4, [=, this](uint8_t* b) { auto A = f32(s + ".A_log"), dt = f32(s + ".dt_bias"), n = f32(s + ".norm.weight"); auto* f = (float*)b; for (int i = 0; i < 32; i++) { f[i] = -std::exp(A[i]); f[32 + i] = dt[i]; } for (int i = 0; i < 128; i++) f[64 + i] = n[i]; });
  }
  void qsa(const std::string& o, const std::string& s) {
    dense.add(o + ".inp", fp8_size(AINP_G, 64), [=, this](uint8_t* b) { auto q = fp8mat(s + ".q_proj", o + ".q"), k = fp8mat(s + ".k_proj", o + ".k"), v = fp8mat(s + ".v_proj", o + ".v");
      put_fp8(b, AINP_G, 64, 2, [&](int g, int i) { return g < 512 ? q.row(g * 16 + i) : g < 544 ? k.row((g - 512) * 16 + i) : v.row((g - 544) * 16 + i); }); });
    dense.add(o + ".idx", (size_t)128 * IDX_G * TILE, [=, this](uint8_t* b) { auto* p = (const uint16_t*)st.get(s + ".indexer.index_qk_proj.weight").data; for (int kt = 0; kt < 128; kt++) for (int g = 0; g < IDX_G; g++) pack16(b + ((size_t)kt * IDX_G + g) * TILE, [&](int row, int col) { return p[(size_t)(g * 16 + row) * D + kt * 16 + col]; }); });
    dense.add(o + ".out", fp8_size(RG, 128), [=, this](uint8_t* b) { auto m = fp8mat(s + ".o_proj", o + ".o"); put_fp8(b, RG, 128, 8, [&](int g, int i) { return m.row(g * 16 + i); }); });
    dense.add(o + ".cst", (256 + 256 + 128 + 128) * 4, [=, this](uint8_t* b) { auto a = f32(s + ".q_norm.weight"), k = f32(s + ".k_norm.weight"), iq = f32(s + ".indexer.q_layernorm.weight"), ik = f32(s + ".indexer.k_layernorm.weight"); auto* f = (float*)b; for (int i = 0; i < 256; i++) { f[i] = 1 + a[i]; f[256 + i] = 1 + k[i]; } for (int i = 0; i < 128; i++) { f[512 + i] = 1 + iq[i]; f[640 + i] = 1 + ik[i]; } });
  }
  void mlp(const std::string& o, const std::string& s, bool mtp) {
    dense.add(o + ".sh", s8_size(80, D), [=, this](uint8_t* b) { auto g = f32(s + ".shared_expert.gate_proj.weight"), u = f32(s + ".shared_expert.up_proj.weight"), r = f32(s + ".gate.weight");
      put_s8(b, 80, D, [&](int gr, int i) -> const float* { return gr < 64 ? (i < 8 ? &g[(size_t)(gr * 8 + i) * D] : &u[(size_t)(gr * 8 + i - 8) * D]) : &r[(size_t)((gr - 64) * 16 + i) * D]; }, o + ".sh"); });
    onep(o + ".sg", s + ".shared_expert_gate.weight", false);
    dense.add(o + ".gs", NEXP * 16, [=, this](uint8_t* b) { auto* f = (float*)b; for (int e = 0; e < NEXP; e++) { static const char* nm[3] = {"gate_proj", "up_proj", "down_proj"}; for (int k = 0; k < 3; k++) f[e * 4 + k] = mtp ? mtp_gscale(s, e, k) : *(const float*)st.get(s + ".experts." + std::to_string(e) + "." + nm[k] + ".weight_scale_2").data; f[e * 4 + 3] = 0; } });
    dense.add(o + ".shd", s8_size(RG, DFF), [=, this](uint8_t* b) { auto d = f32(s + ".shared_expert.down_proj.weight"); put_s8(b, RG, DFF, [&](int g, int i) { return &d[(size_t)(g * 16 + i) * DFF]; }, o + ".shd"); });
  }
  // MTP 專家 BF16 -> NVFP4
  const uint16_t* mtp_ptr(const std::string& s, int e, int k) const { return k < 2 ? (const uint16_t*)st.get(s + ".experts.gate_up_proj").data + ((size_t)e * 1024 + k * 512) * D : (const uint16_t*)st.get(s + ".experts.down_proj").data + (size_t)e * D * DFF; }
  float mtp_gscale(const std::string& s, int e, int k) const { auto* p = mtp_ptr(s, e, k); float m = 0; for (size_t i = 0; i < (size_t)D * DFF; i++) m = std::max(m, std::fabs(bf16(p[i]))); return m / 6.f / 448.f; }
  struct Nv { std::vector<uint8_t> w, s; };
  Nv mtp_quant(const std::string& s, int e, int k, Snr& st2) const { auto* p = mtp_ptr(s, e, k); float g = mtp_gscale(s, e, k); size_t n = (size_t)D * DFF; Nv o; o.w.assign(n / 2, 0); o.s.resize(n / 16);
    for (size_t b = 0; b < n / 16; b++) { float m = 0, v[16]; for (int i = 0; i < 16; i++) { v[i] = bf16(p[b * 16 + i]); m = std::max(m, std::fabs(v[i])); } uint8_t sc = std::max<uint8_t>(1, e4m3_enc(m / 6.f / g)); o.s[b] = sc; float f = E4M3_POS[sc] * g; double sg = 0, no = 0;
      for (int i = 0; i < 16; i++) { uint8_t c = e2m1_enc(v[i] / f); o.w[b * 8 + i / 2] |= c << (4 * (i & 1)); float r = E2M1_POS[c & 7] * f * (c & 8 ? -1 : 1); sg += v[i] * v[i]; no += (r - v[i]) * (r - v[i]); } st2.add(sg, no); }
    return o; }

  void experts(int l, const std::string& s, bool mtp) {
    for (int e = 0; e < NEXP; e++) { char nm[48]; snprintf(nm, sizeof nm, "L%02d.e%03d", l, e);
      ex.add(nm, EX_BYTES, [=, this](uint8_t* b) {
        const uint8_t *w[3], *sc[3]; Nv nv[3]; Snr sn; static const char* pn[3] = {"gate_proj", "up_proj", "down_proj"};
        for (int k = 0; k < 3; k++) if (mtp) { nv[k] = mtp_quant(s, e, k, sn); w[k] = nv[k].w.data(); sc[k] = nv[k].s.data(); } else { std::string p = s + ".experts." + std::to_string(e) + "." + pn[k]; w[k] = st.get(p + ".weight").data; sc[k] = st.get(p + ".weight_scale").data; }
        if (mtp && e == 0) report("mtp.expert0 (bf16->nvfp4)", sn);
        // 列 0..7 = gate(8u+g), 列 8..15 = up(8u+g); 32-bit 字組直接搬
        auto put = [&](uint8_t* tb, int G, int KT, int C, auto rowp, auto rows) {
          for (int kt = 0; kt < KT; kt++) for (int gr = 0; gr < G; gr++) { auto* t = (uint32_t*)(tb + ((size_t)kt * G + gr) * TILE); for (int g = 0; g < 8; g++) { auto* a = (const uint32_t*)rowp(gr, g) + kt * 8; auto* c = (const uint32_t*)rowp(gr, g + 8) + kt * 8; for (int q = 0; q < 4; q++) { uint32_t* L = t + (4 * g + q) * 4; L[0] = a[q]; L[1] = c[q]; L[2] = a[4 + q]; L[3] = c[4 + q]; } } }
          (void)C; uint8_t* sb = tb + (size_t)KT * G * TILE;
          for (int kc = 0; kc < KT / 8; kc++) for (int gr = 0; gr < G; gr++) for (int lane = 0; lane < 32; lane++) { int g = lane >> 2, q = lane & 3; uint8_t* d = sb + (((size_t)kc * G + gr) * 32 + lane) * 16; auto *a = rows(gr, g), *c = rows(gr, g + 8);
            for (int t = 0; t < 4; t++) { int kt = kc * 8 + 4 * (q & 1) + t; d[4 * t] = a[4 * kt + (q >> 1)]; d[4 * t + 1] = c[4 * kt + (q >> 1)]; d[4 * t + 2] = a[4 * kt + 2 + (q >> 1)]; d[4 * t + 3] = c[4 * kt + 2 + (q >> 1)]; } } };
        put(b + EX_GU, 64, 32, D, [&](int u, int i) { return w[i >> 3] + (size_t)(u * 8 + (i & 7)) * (D / 2); }, [&](int u, int i) { return sc[i >> 3] + (size_t)(u * 8 + (i & 7)) * (D / 16); });
        put(b + EX_DN, RG, 8, DFF, [&](int r, int i) { return w[2] + (size_t)(r * 16 + i) * (DFF / 2); }, [&](int r, int i) { return sc[2] + (size_t)(r * 16 + i) * (DFF / 16); });
      }); }
  }
  void ple(const std::string& o, const std::string& s) {
    dense.add(o + ".key", s8_size(RG * 4, D), [=, this](uint8_t* b) { auto m = f32(s + ".key_proj.weight"); put_s8(b, RG * 4, D, [&](int g, int i) { return &m[(size_t)((g & 3) * D + (g >> 2) * 16 + i) * D]; }, o + ".key"); });
    dense.add(o + ".val", s8_size(RG, D), [=, this](uint8_t* b) { auto m = f32(s + ".value_proj.weight"); put_s8(b, RG, D, [&](int g, int i) { return &m[(size_t)(g * 16 + i) * D]; }, o + ".val"); });
    rc_vec(o + ".nk", s + ".norm_key.weight"); rc_vec(o + ".nq", s + ".norm_query.weight"); rc_vec(o + ".nc", s + ".norm_conv.weight");
    dense.add(o + ".conv", (size_t)HS * 16, [=, this](uint8_t* b) { auto c = f32(s + ".conv1d.weight"); auto* f = (float*)b; for (int r = 0; r < RG; r++) for (int cc = 0; cc < 4; cc++) for (int i = 0; i < 16; i++) for (int t = 0; t < 4; t++) f[(((r * 4 + cc) * 16) + i) * 4 + t] = c[(size_t)(cc * D + r * 16 + i) * 4 + t]; });
  }
  void layer(int l, const std::string& s, bool mtp) {
    char o[8]; snprintf(o, sizeof o, "L%02d", l); std::string O = o;
    if (l == 1) ple(O + ".p", s + ".ple");
    hc(O + ".ha", s + ".attn_hyper_connection", true);
    if (is_attn(l)) qsa(O + ".a", s + ".self_attn"); else gdn(O + ".g", s + ".linear_attn");
    hc(O + ".hm", s + ".mlp_hyper_connection", true);
    mlp(O + ".m", s + ".mlp", mtp); experts(l, s + ".mlp", mtp);
  }
  void all(int nl) {
    for (int l = 0; l < nl; l++) layer(l, P + "layers." + std::to_string(l), false);
    hc("F.h", P + "hyper_connection_mixer", false);
    // lm_head 4-bit 粗篩版: [kt 32][g 15520][512] + float[g][16][4] (每 512 欄一個尺度)
    dense.add("F.lm4", (size_t)32 * LMG * TILE + (size_t)LMG * 16 * 4 * 4, [=, this](uint8_t* b) {
      auto* p = (const uint16_t*)st.get("lm_head.weight").data; auto* sc = (float*)(b + (size_t)32 * LMG * TILE); Snr tot;
#pragma omp parallel
      { std::vector<uint8_t> q(16 * D); std::vector<float> f(D); Snr s;
#pragma omp for
        for (int g = 0; g < LMG; g++) { for (int i = 0; i < 16; i++) { for (int c = 0; c < D; c++) f[c] = bf16(p[(size_t)(g * 16 + i) * D + c]); for (int k = 0; k < 4; k++) sc[(g * 16 + i) * 4 + k] = quant_i4(&f[k * 512], 512, &q[i * D + k * 512], s); }
          for (int kt = 0; kt < 32; kt++) pack4(b + ((size_t)kt * LMG + g) * TILE, [&](int row, int col) { return q[row * D + kt * 64 + col]; }); }
#pragma omp critical
        tot.add(s.s, s.n); }
      report("F.lm4", tot); });
    layer(NLAYER, "mtp.layers.0", true); hc("M.h", "mtp.hyper_connection_mixer", false);
    dense.add("M.fce", s8_size(RG, D), [=, this](uint8_t* b) { auto m = f32("mtp.fc_embedding.weight"); put_s8(b, RG, D, [&](int g, int i) { return &m[(size_t)(g * 16 + i) * D]; }, "M.fce"); });
    dense.add("M.fch", s8_size(RG, D), [=, this](uint8_t* b) { auto m = f32("mtp.fc_hidden.weight"); put_s8(b, RG, D, [&](int g, int i) { return &m[(size_t)(g * 16 + i) * D]; }, "M.fch"); });
    onep("M.ne", "mtp.pre_fc_norm_embedding.weight"); onep("M.nh", "mtp.pre_fc_norm_hidden.weight");
  }
};

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "用法: q4convert <checkpoint 目錄> <輸出目錄> [層數=40] [dense|experts|all]\n"); return 1; }
  int nl = argc > 3 ? atoi(argv[3]) : NLAYER; std::string what = argc > 4 ? argv[4] : "all"; init_tables(); omp_set_max_active_levels(1);
  SafeTensors st(argv[1]); Conv c(st); c.all(nl); std::string o = argv[2]; mkdir(o.c_str(), 0755);
  if (what != "experts") c.dense.write(o + "/q4.dense", 10);
  if (what != "dense") c.ex.write(o + "/q4.experts", 10);
  std::sort(g_snr.begin(), g_snr.end(), [](auto& a, auto& b) { return a.second < b.second; });
  printf("重新編碼矩陣 SNR(最差 12 個,dB):\n"); for (size_t i = 0; i < g_snr.size() && i < 12; i++) printf("  %-34s %.1f\n", g_snr[i].first.c_str(), g_snr[i].second);
  double m = 0; int k = 0; for (auto& s : g_snr) if (s.first.find('(') == std::string::npos && s.first != "F.lm4") { m += s.second; k++; } if (k) printf("S8 矩陣平均 SNR: %.1f dB (%d 個)\n", m / k, k);
}
