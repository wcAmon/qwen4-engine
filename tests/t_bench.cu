// 單步延遲與逐階段剖析。用法: t_bench <ckpt> <gb10> <ids 檔> <起始位置> [重複=40] [ctx]
#include "../src/engine.h"
#include <algorithm>
#include <map>
using namespace q4;
static const char* TN[] = {"embed", "HC-A0 注入+範數", "HC-A1 down", "HC-B up", "GDN-C in_proj", "GDN-D 狀態", "QSA-C 投影", "QSA-D1 KV寫入", "QSA 選塊", "QSA logits", "QSA values", "MoE-F 共享+router", "MoE-G 專家gate/up", "PLE", "LM int4 掃描", "LM 直方圖", "LM 取候選", "LM 精算/結尾", "MTP 輸入", "LM 低秩投影"};
int main(int c, char** a) {
  Engine::Opt o; o.ckpt = a[1]; o.gb10 = a[2]; int p0 = atoi(a[4]), rep = c > 5 ? atoi(a[5]) : 40; o.ctx = c > 6 ? atoi(a[6]) : 4096; Engine e(o);
  std::vector<int> ids; { FILE* f = fopen(a[3], "rb"); int x; while (fread(&x, 4, 1, f) == 1) ids.push_back(x); fclose(f); }
  e.reset(); while (e.pos() < p0) { int m = std::min(4, p0 - e.pos()), t[4]; for (int j = 0; j < m; j++) t[j] = ids[(e.pos() + j) % ids.size()]; int q = e.pos(); e.main_step(t, m, true); e.accept(m); int nx[4]; for (int j = 0; j < m; j++) nx[j] = ids[(q + j + 1) % ids.size()]; e.draft_first(q, nx, m, true); }
  for (int d = 0; d < 2; d++) for (int n = 1; n <= NMAX; n++) {
    std::vector<double> v; std::map<int, double> st; std::map<int, int> cnt; double tot = 0;
    for (int i = 0; i < rep + 4; i++) {
      e.prof = i >= rep / 2; int t[4], q = e.pos(); for (int j = 0; j < n; j++) t[j] = ids[(q + j) % ids.size()]; e.main_step(t, n); double us = e.last_us; if (d) { int nx[4]; for (int j = 0; j < n; j++) nx[j] = ids[(q + j + 1) % ids.size()]; e.draft_first(q, nx, n); us = e.last_us; }
      e.accept(1); if (i >= 4) v.push_back(us);
      if (e.prof) { const uint64_t* p = e.prof_data(); const uint64_t M = (1ull << 56) - 1; for (uint64_t k = 2; k <= p[0]; k++) { double dt = ((p[k] & M) - (p[k - 1] & M)) * 1e-3; st[p[k] >> 56] += dt; cnt[p[k] >> 56]++; tot += dt; } }
    }
    if (e.pfw && e.prof_data()[4000] != e.prof_data()[4001]) printf("!! 預抓位置不一致: 預抓端 %lu KiB, 計算端 %lu KiB\n", e.prof_data()[4000], e.prof_data()[4001]);
    std::sort(v.begin(), v.end()); int np = rep + 4 - rep / 2; printf("\n%s N=%d  位置 %d:中位數 %.0f us (最小 %.0f)  kernel 內 %.0f us\n", d ? "MTP 草稿" : "主模型", n, e.pos(), v[v.size() / 2], v[0], tot / np);
    if (!getenv("Q4_BRIEF")) for (auto& [k, x] : st) printf("   %-22s %8.1f us  %4.1f%%  (%3d 次, 每次 %6.2f us)\n", TN[k], x / np, 100 * x / tot, cnt[k] / np, x / cnt[k]);
  }
}
