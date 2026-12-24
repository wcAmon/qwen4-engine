// prefill 驗證:同一段 token 分別走「逐步解碼」與「批次 prefill」,逐層比較,再接續解碼比較 (驗證所有狀態)。
// 用法: t_pre <ckpt> <gb10> <ids 檔> cmp <長度> [切成幾批=1] [接續步數=8] [v]
//       t_pre <ckpt> <gb10> <ids 檔> time <長度> [重複=3] [ctx]        (ids 不足時循環使用)
#include "../src/engine.h"
#include <algorithm>
#include <cmath>
#include <string>
using namespace q4;
static const char* KN[4] = {"x_attn", "y_attn", "x_mlp", "y_mlp"};
static double rel(const float* x, const float* y, int n) { double a = 0, b = 1e-30; for (int i = 0; i < n; i++) { a += (double)(x[i] - y[i]) * (x[i] - y[i]); b += (double)y[i] * y[i]; } return std::sqrt(a / b); }
int main(int c, char** a) {
  std::vector<int> ids; { FILE* f = fopen(a[3], "rb"); int x; while (fread(&x, 4, 1, f) == 1) ids.push_back(x); fclose(f); } const std::string mode = a[4]; const int T = atoi(a[5]);
  Engine::Opt o; o.ckpt = a[1]; o.gb10 = a[2]; o.dbg = mode == "cmp"; o.ctx = c > 7 && mode == "time" ? atoi(a[7]) : std::max(4096, (T + 64 + 255) & ~255); while ((int)ids.size() < std::max(T + 64, o.ctx)) ids.push_back(ids[ids.size() % 2999]); Engine e(o);
  if (mode == "time") {
    const int R = c > 6 ? atoi(a[6]) : 3; for (int r = 0; r < R; r++) { e.reset(); double us = 0; for (int p = 0; p < T; p += Engine::prefill_max()) { const int n = std::min(T - p, Engine::prefill_max()); e.prefill(&ids[p], n, ids[p + n]); us += e.last_us; } printf("prefill %d tokens: %.1f ms = %.0f tok/s\n", T, us / 1e3, T / us * 1e6); }
    e.pre_time = true; e.reset(); double us = 0; for (int p = 0; p < T; p += Engine::prefill_max()) { const int n = std::min(T - p, Engine::prefill_max()); e.prefill(&ids[p], n, ids[p + n]); us += e.last_us; } printf("分段 (逐段同步,合計 %.1f ms):\n", us / 1e3); std::vector<std::pair<double, std::string>> v; for (auto& [k, x] : e.pre_ms) v.push_back({x, k}); std::sort(v.rbegin(), v.rend()); for (auto& [x, k] : v) printf("  %8.1f ms  %s\n", x, k.c_str()); return 0;
  }
  const int splits = c > 6 ? atoi(a[6]) : 1, tail = c > 7 ? atoi(a[7]) : 8; const bool verb = c > 8; const size_t W = D;
  std::vector<float> ref((size_t)T * NLAYER * 4 * W), aft((size_t)tail * NLAYER * 4 * W); auto at = [&](std::vector<float>& v, int t, int l, int k) { return &v[(((size_t)t * NLAYER + l) * 4 + k) * W]; }; auto grab = [&](std::vector<float>& v, int t, int n) { for (int j = 0; j < n; j++) for (int l = 0; l < NLAYER; l++) for (int k = 0; k < 4; k++) memcpy(at(v, t + j, l, k), e.dbg() + ((size_t)(l * 5 + k) * NMAX + j) * HS, W * 4); };
  e.reset(); for (int p = 0; p < T; p += 4) { const int n = std::min(4, T - p); e.main_step(&ids[p], n); grab(ref, p, n); e.accept(n); int nx[4]; for (int j = 0; j < n; j++) nx[j] = ids[p + j + 1]; e.draft_first(p, nx, n, true); }
  std::vector<std::vector<std::pair<int, float>>> dref; auto top = [&](Cands q) { std::vector<std::pair<int, float>> v; for (int i = 0; i < q.n; i++) v.push_back({q.id[i], q.lg[i]}); std::sort(v.begin(), v.end(), [](auto& x, auto& y) { return x.second > y.second; }); v.resize(std::min<size_t>(v.size(), 3)); return v; };
  auto cont = [&](std::vector<float>& v) { for (int j = 0; j < tail; j++) { e.main_step(&ids[T + j], 1); grab(v, j, 1); e.accept(1); int nx = ids[T + j + 1]; e.draft_first(T + j, &nx, 1); dref.push_back(top(e.cands(0))); } };
  cont(aft); auto d0 = dref; dref.clear();
  e.reset(); int p0 = 0; double err[NLAYER][4] = {}, mx[NLAYER][4] = {}; int worst[NLAYER][4] = {};
  e.pre_probe = [&](int l, int k, const void* buf, bool bf) { const int n = e.probe_n; std::vector<uint8_t> h((size_t)((n + 7) & ~7) * W * (bf ? 2 : 4)); cudaMemcpy(h.data(), buf, h.size(), cudaMemcpyDeviceToHost); std::vector<float> x(W);
    for (int t = 0; t < n; t++) { for (int i = 0; i < (int)W; i++) { const size_t q = (size_t)(t >> 3) * W * 8 + (i >> 4) * 128 + (t & 7) * 16 + (i & 15); if (bf) { const uint32_t u = (uint32_t)((uint16_t*)h.data())[q] << 16; memcpy(&x[i], &u, 4); } else x[i] = ((float*)h.data())[q]; } const double r = rel(x.data(), at(ref, p0 + t, l, k), W); err[l][k] += r; if (r > mx[l][k]) { mx[l][k] = r; worst[l][k] = p0 + t; } } };
  for (int s = 0; s < splits; s++) { const int q = (int)((long)T * (s + 1) / splits); e.probe_n = q - p0; e.prefill(&ids[p0], q - p0, ids[q]); p0 = q; }
  double av[4] = {}; for (int k = 0; k < 4; k++) for (int l = 0; l < NLAYER; l++) av[k] += err[l][k] / T / NLAYER; printf("[prefill T=%d 切 %d 批] 逐層平均相對差:", T, splits); for (int k = 0; k < 4; k++) printf(" %s %.2e", KN[k], av[k]); printf("\n");
  if (verb) for (int l = 0; l < NLAYER; l++) { printf("  L%02d", l); for (int k = 0; k < 4; k++) printf("  %s %.2e (最大 %.1e @%d)", KN[k], err[l][k] / T, mx[l][k], worst[l][k]); printf("\n"); }
  std::vector<float> b((size_t)tail * NLAYER * 4 * W); cont(b); double cv[4] = {}; for (int k = 0; k < 4; k++) for (int l = 0; l < NLAYER; l++) for (int j = 0; j < tail; j++) cv[k] += rel(at(b, j, l, k), at(aft, j, l, k), W) / tail / NLAYER; printf("[接續 %d 步解碼] 逐層平均相對差:", tail); for (int k = 0; k < 4; k++) printf(" %s %.2e", KN[k], cv[k]); printf("\n");
  if (verb) for (int l = 0; l < NLAYER; l++) { printf("  L%02d", l); for (int k = 0; k < 4; k++) { double r = 0; for (int j = 0; j < tail; j++) r += rel(at(b, j, l, k), at(aft, j, l, k), W) / tail; printf("  %s %.2e", KN[k], r); } printf("\n"); }
  int same = 0; for (int j = 0; j < tail; j++) { same += d0[j][0].first == dref[j][0].first; if (verb) printf("  MTP 步 %d: 解碼 %d (%.3f) / prefill 後 %d (%.3f)\n", j, d0[j][0].first, d0[j][0].second, dref[j][0].first, dref[j][0].second); } printf("[MTP] 接續 %d 步的草稿 top-1 一致 %d\n", tail, same); return 0;
}
