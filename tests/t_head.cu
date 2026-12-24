// 提示結尾的三種處理應得到相同分布:(a) 批次前向 + head_step  (b) 批次前向到倒數第二個 + main_step  (c) 全程逐步解碼。並量首字時間
// 用法: t_head <ckpt> <gb10> <ids 檔> [長度...]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include "gen.h"
#include "loader.h"
using namespace q4;
static std::map<int, double> lp(const Cands& c) { double m = -1e30, z = 0; for (int i = 0; i < c.n; i++) m = std::max(m, (double)c.lg[i]); for (int i = 0; i < c.n; i++) z += std::exp(c.lg[i] - m); std::map<int, double> r; for (int i = 0; i < c.n; i++) r[c.id[i]] = std::exp(c.lg[i] - m) / z; return r; }
static double tv(const std::map<int, double>& a, const std::map<int, double>& b) { double s = 0; for (auto& [k, v] : a) { auto it = b.find(k); s += std::fabs(v - (it == b.end() ? 0 : it->second)); } for (auto& [k, v] : b) if (!a.count(k)) s += v; return s / 2; }
static int top(const std::map<int, double>& a) { return std::max_element(a.begin(), a.end(), [](auto& x, auto& y) { return x.second < y.second; })->first; }
int main(int c, char** a) {
  std::vector<int> ids; { FILE* f = fopen(a[3], "rb"); int x; while (f && fread(&x, 4, 1, f) == 1) ids.push_back(x); } std::vector<int> Ts; for (int i = 4; i < c; i++) Ts.push_back(atoi(a[i])); if (Ts.empty()) Ts = {5, 9, 10, 17, 63, 200, 777};
  Engine::Opt o; o.ckpt = a[1]; o.gb10 = a[2]; o.verbose = false; o.ctx = 16384; Engine e(o); e.warmup(); Generator g(e); int bad = 0;
  for (int T : Ts) {
    double best = 1e9, bs = 1e9; std::map<int, double> A, B, C, H; std::vector<int> v(ids.begin(), ids.begin() + T);
    for (int r = 0; r < 5; r++) { e.reset(); const double t = now(); g.prefill(v); best = std::min(best, now() - t); }
    e.reset(); e.prefill(v.data(), T, -1); e.head_step(); A = lp(e.cands(0)); bs = std::min(bs, e.last_us);
    e.reset(); if (T > 1) e.prefill(v.data(), T - 1, v[T - 1]); e.main_step(&v[T - 1], 1); B = lp(e.cands(0));
    if (T <= 800) { e.reset(); for (int p = 0; p < T;) { const int m = std::min(NMAX, T - p); e.main_step(&v[p], m, p + m < T); e.accept(m); p += m; if (p == T) C = lp(e.cands(m - 1)); } }
    const double d1 = tv(A, B), d2 = C.empty() ? 0 : tv(A, C), d3 = C.empty() ? 0 : tv(B, C); printf("T=%5d: 首字 %.1f ms (輸出頭 %.2f ms) | 總變差 a-b %.3f  a-c %.3f  b-c %.3f | top1 %d %d %d (%.3f)\n", T, best * 1e3, bs * 1e-3, d1, d2, d3, top(A), top(B), C.empty() ? -1 : top(C), A[top(A)]); if (d1 > std::max(0.15, 2.5 * d3)) bad++;
  }
  printf(bad ? "!! 有 %d 個長度的分布差異過大\n" : "一致\n", bad); return bad != 0;
}
