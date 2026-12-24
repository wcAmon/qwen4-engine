// 重現性 / race 檢查:同一輸入重跑多次,逐 (步, 層, 階段) 比較。
// atomicAdd 的加總順序不固定,故允許 ~1e-7 的雜訊並隨深度平滑放大。已知的不連續點只有兩種:
//   (1) QSA 層的 K/V 以 BF16 存放,雜訊翻轉一個元素的捨入 => 該層 y_attn 跳到 ~1e-4;(2) 路由 (top-8) 翻轉。
// 除此之外的突然跳升 = race。
// 用法: t_det <ckpt> <gb10> <ids 檔> <每步列數> <步數> <重複>
#include "../src/engine.h"
#include <algorithm>
#include <cmath>
using namespace q4;
int main(int c, char** a) {
  Engine::Opt o; o.ckpt = a[1]; o.gb10 = a[2]; o.dbg = true; o.ctx = 4096; Engine e(o); std::vector<int> ids; { FILE* f = fopen(a[3], "rb"); int x; while (fread(&x, 4, 1, f) == 1) ids.push_back(x); fclose(f); }
  const int m = atoi(a[4]), steps = std::min<int>(atoi(a[5]), ids.size() / m), R = atoi(a[6]); static const char* K[4] = {"x_attn", "y_attn", "x_mlp", "y_mlp"};
  std::vector<float> base((size_t)steps * NLAYER * 4 * m * D); std::vector<int> rt((size_t)steps * NLAYER * m * 8); int bad = 0;
  for (int r = 0; r < R; r++) {
    e.reset(); double prev = 0, fin = 0, big = 0; int flips = 0; bool shown = false;
    for (int s = 0; s < steps; s++) {
      e.main_step(&ids[s * m], m); e.accept(m);
      for (int l = 0; l < NLAYER; l++) for (int k = 0; k < 4; k++) {
        if (k == 3) for (int n = 0; n < m; n++) for (int j = 0; j < 8; j++) { const int v = (int)e.dbg()[((size_t)(l * 5 + 3) * NMAX + n) * HS + 4096 + j]; int& b = rt[(((size_t)s * NLAYER + l) * m + n) * 8 + j]; if (!r) b = v; else if (b != v) { flips++; if (!shown) printf("  第 %d 次: 步 %d 層 %d 列 %d 路由翻轉 (此前最大差 %.1e)\n", r, s, l, n, prev); shown = true; } }
        double d = 0; for (int n = 0; n < m; n++) { const float* x = e.dbg() + ((size_t)(l * 5 + k) * NMAX + n) * HS; float* b = &base[((((size_t)s * NLAYER + l) * 4 + k) * m + n) * D]; if (!r) { memcpy(b, x, D * 4); continue; } double e1 = 0, e2 = 1e-30; for (int i = 0; i < D; i++) { e1 += (double)(x[i] - b[i]) * (x[i] - b[i]); e2 += (double)b[i] * b[i]; } d = std::max(d, std::sqrt(e1 / e2)); }
        if (r && !flips && d > 30 * std::max(prev, 2e-7) && !(k == 1 && is_attn(l) && d < 1e-3)) { printf("  第 %d 次: 步 %d 層 %d %s 無路由翻轉卻跳升 %.1e -> %.1e  <== 可疑\n", r, s, l, K[k], prev, d); bad++; }
        if (!flips) big = std::max(big, d);
        prev = std::max(prev, d); fin = d;
      }
    }
    if (r) printf("[N=%d 第 %d 次] 翻轉前最大相對差 %.1e, 路由翻轉 %d 次, 最後一步 %.1e\n", m, r, big, flips, fin); fflush(stdout);
  }
  printf(bad ? "可疑跳升 %d 處\n" : "無可疑跳升\n", bad); return bad != 0;
}
