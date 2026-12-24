// prefill 重現性:同一段輸入重跑多次,逐層逐階段比較,找出差異從哪裡開始、有多大。用法: t_pdet <ckpt> <gb10> <ids> <長度> [重複=3]
// 預期的不固定來源只有原子加的順序:HC 的範數 (FP32,第 0 層 x_attn 應 < 1e-4) 與專家輸出累加到 XO (BF16,第 0 層 y_mlp 應 < 2e-2)。
// 之後會隨深度放大到約 0.1~0.3:路由 (top-8) 在平手附近翻轉所致,是模型本身的性質 (與 HF FP32 的差距也是這個量級),品質請看 t_ref 的 NLL
#include "../src/engine.h"
#include <cmath>
using namespace q4;
int main(int c, char** a) {
  Engine::Opt o; o.ckpt = a[1]; o.gb10 = a[2]; o.verbose = false; o.ctx = 16384; Engine e(o); std::vector<int> ids; { FILE* f = fopen(a[3], "rb"); int x; while (fread(&x, 4, 1, f) == 1) ids.push_back(x); fclose(f); } const int T = atoi(a[4]), R = c > 5 ? atoi(a[5]) : 3; const size_t W = (size_t)((T + 7) & ~7) * D; static const char* K[4] = {"x_attn", "y_attn", "x_mlp", "y_mlp"};
  std::vector<std::vector<uint16_t>> base(NLAYER * 4 + 4); int bad = 0; auto f = [](uint16_t b) { const uint32_t u = (uint32_t)b << 16; float v; memcpy(&v, &u, 4); return v; };
  for (int r = 0; r < R; r++) { e.reset(); if (r) printf("[第 %d 次]", r); int shown = 0; e.pre_probe = [&](int l, int k, const void* p, bool) { std::vector<uint16_t> h(W); cudaMemcpy(h.data(), p, W * 2, cudaMemcpyDeviceToHost); auto& b = base[l * 4 + k]; if (!r) { b = h; return; } double e1 = 0, e2 = 1e-30; size_t nd = 0;
      for (size_t i = 0; i < W; i++) { if ((int)((i / (D * 8)) * 8 + ((i >> 4) & 7)) >= T) continue; const float x = f(h[i]), y = f(b[i]); nd += h[i] != b[i]; e1 += (double)(x - y) * (x - y); e2 += (double)y * y; }
      const double d = std::sqrt(e1 / e2); if (l == 0 && d > (k == 0 ? 1e-4 : 2e-2)) bad++; if ((nd && shown < 4) || (l % 10 == 9 && k == 3) || l == NLAYER) { printf(" L%02d.%s %.1e(%.1f%% 元素不同)", l, l == NLAYER ? "final" : K[k], d, 100. * nd / W); shown++; } }; e.prefill(ids.data(), T, ids[T]); if (r) printf("\n"); }
  printf(bad ? "第 0 層差異超過原子加順序所能解釋的範圍:可疑\n" : "第 0 層差異在預期範圍內\n"); return bad != 0;
}
