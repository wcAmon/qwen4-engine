// 生成迴圈:MTP 推測解碼 + 拒絕取樣。輸出分布與逐 token 取樣相同 (greedy 時逐 token 完全等價於主模型的 argmax)。
#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <random>
#include "engine.h"

namespace q4 {
struct Sampling { float temp = 1.f, top_p = 0.95f; int top_k = 20; uint64_t seed = 0; int max_draft = NMAX - 1; };   // temp <= 0: greedy
struct GenStats { int prompt = 0, tokens = 0, steps = 0, drafted[NMAX] = {}, accepted[NMAX] = {}, cols[NMAX + 1] = {}; double prefill_s = 0, decode_s = 0, main_us = 0, draft_us = 0; };

// 經過 temperature -> top_k -> top_p 處理後的分布 (機率由大到小)
struct Dist {
  int id[CAND], n = 0; float p[CAND], conf = 0;   // conf: 處理前 (temp = 1) 的最大機率
  void build(const Cands& c, const Sampling& s) {
    int ix[CAND]; n = c.n; for (int i = 0; i < n; i++) ix[i] = i; if (!n) return;
    const int k = std::min(n, s.temp <= 0 ? 1 : s.top_k > 0 ? s.top_k : n); std::partial_sort(ix, ix + k, ix + n, [&](int a, int b) { return c.lg[a] != c.lg[b] ? c.lg[a] > c.lg[b] : c.id[a] < c.id[b]; });
    const float mx = c.lg[ix[0]]; double z = 0; for (int i = 0; i < n; i++) z += std::exp((double)(c.lg[i] - mx)); conf = 1.0 / z;
    if (s.temp <= 0) { n = 1; id[0] = c.id[ix[0]]; p[0] = 1; return; }
    double sum = 0; for (int i = 0; i < k; i++) { id[i] = c.id[ix[i]]; p[i] = std::exp((c.lg[ix[i]] - mx) / s.temp); sum += p[i]; }
    double cum = 0; int m = 0; while (m < k) { cum += p[m++] / sum; if (cum >= s.top_p) break; }   // 含跨過 top_p 的那一個
    n = m; for (int i = 0; i < m; i++) p[i] = p[i] / sum / cum;
  }
  float prob(int t) const { for (int i = 0; i < n; i++) if (id[i] == t) return p[i]; return 0; }
};

class Generator {
 public:
  explicit Generator(Engine& e) : e_(e) { for (auto& d : est_) for (int b = 0; b < NB; b++) { const float c = (b + 0.5f) / NB; d[b][0] = 4 * (0.15f + 0.8f * c); d[b][1] = 4; } }
  GenStats st;

  // 處理 prompt[e.pos() ..),並備妥最後一個位置的候選 (第一個輸出 token 由 generate 直接取樣)
  void prefill(const std::vector<int>& ids) {
    const double t0 = now(); const int end = (int)ids.size(); st = {}; rdy_ = 0; st.prompt = end - e_.pos(); if (end <= e_.pos()) { fprintf(stderr, "prefill: 沒有新的 token\n"); exit(1); }
    while (e_.pos() < end) {
      const int p = e_.pos(), r = end - p;
      if (r >= BATCH_MIN) { const int m = std::min(r, Engine::prefill_max()); const bool last = m == r; e_.prefill(&ids[p], m, last ? -1 : ids[p + m]); if (last) { e_.head_step(); rdy_ = 1; } continue; }   // 長段落走批次前向
      const int m = std::min(NMAX, r); const bool last = m == r; e_.main_step(&ids[p], m, !last); e_.accept(m); if (last) rdy_ = m; else e_.draft_first(p, &ids[p + 1], m, true);
    }
    last_ = ids.back(); st.prefill_s = now() - t0;
  }
  // 逐 token 呼叫 cb(token);cb 回傳 false 即停。回傳產生的 token 數。結束時所有已輸出的 token (除最後一個) 都在引擎狀態內
  int generate(const Sampling& s, int max_new, const std::function<bool(int)>& cb) {
    std::mt19937_64 rng(s.seed ? s.seed : std::random_device{}()); std::uniform_real_distribution<double> U(0, 1);
    auto draw = [&](const Dist& d) { double u = U(rng); for (int i = 0; i < d.n; i++) if ((u -= d.p[i]) < 0) return d.id[i]; return d.id[0]; };
    const double t0 = now(); int out = 0, nd = 0; int dr[NMAX], nx[NMAX]; Dist q[NMAX], p; const bool first = rdy_ > 0;
    for (bool go = true; go && out < max_new;) {
      int acc = 0, next = 0, p0, from = 0;   // 本輪成立的草稿數、其後的新 token、本輪起始位置、第一個要輸出的索引
      if (rdy_) {   // 提示最後 rdy_ 個位置剛算完:直接由最後一列取樣
        p0 = e_.pos() - rdy_; from = acc = rdy_ - 1; rdy_ = 0; p.build(e_.cands(acc), s); if (!p.n) { fprintf(stderr, "候選為空\n"); exit(1); } next = draw(p); for (int i = 0; i < acc; i++) nx[i] = e_.hist(p0 + 1 + i);
      } else {
        int tk[NMAX] = {last_}; nd = std::min({nd, max_new - out - 1, e_.ctx() - e_.pos() - 1}); if (nd < 0) break; for (int i = 0; i < nd; i++) tk[i + 1] = dr[i];
        p0 = e_.pos(); e_.main_step(tk, nd + 1); st.main_us += e_.last_us; st.steps++; st.cols[nd + 1]++;
        for (;; acc++) {
          p.build(e_.cands(acc), s); if (!p.n) { fprintf(stderr, "候選為空\n"); exit(1); } if (acc == nd) { next = draw(p); break; }
          const int d = dr[acc]; const float pd = p.prob(d), qd = q[acc].prob(d); const bool ok = U(rng) * qd < pd; learn(acc, q[acc].conf, ok); st.drafted[acc]++; st.accepted[acc] += ok; if (ok) continue;
          double z = 0; for (int i = 0; i < p.n; i++) z += p.p[i] = std::max(0.f, p.p[i] - q[acc].prob(p.id[i])); if (z > 0) for (int i = 0; i < p.n; i++) p.p[i] /= z; next = draw(p); break;   // 由殘差分布 (p - q)+ 重抽
        }
        e_.accept(acc + 1); for (int i = 0; i < acc; i++) nx[i] = dr[i];
      }
      nx[acc] = next; last_ = next; const int cur = e_.hist(p0 + acc); e_.hint(next, cur, e_.hist(p0 + acc - 1));
      for (int i = from; i <= acc && go; i++) { out++; go = cb(nx[i]) && out < max_new; }
      nd = 0; if (!go) { e_.draft_first(p0, nx, acc + 1, true); break; }   // 仍需補 MTP 的 KV,讓對話能接續
      const double v = ms_per_token(); double chain = 1; const int maxd = std::min({s.max_draft, NMAX - 1, e_.ctx() - e_.pos() - 1});   // 草稿也會寫入 KV,不可超出上下文
      e_.draft_first(p0, nx, acc + 1, maxd <= 0); st.draft_us += e_.last_us;
      for (int k = 0; k < maxd; k++) {
        q[k].build(e_.cands(0), s); if (!q[k].n) break; const double a = chain * estimate(k, q[k].conf); if (a * v < COL_MS) break;   // 多一列的成本大於期望收益
        dr[k] = draw(q[k]); nd = k + 1; chain = a; if (k + 1 < maxd) e_.hint(dr[k], k ? dr[k - 1] : next, k > 1 ? dr[k - 2] : k ? next : cur); if (k + 1 >= maxd || chain * mean(k + 1) * v < COL_MS + DRAFT_MS) break;
        e_.draft_more(p0 + acc + 1 + k, dr[k]); st.draft_us += e_.last_us;
      }
    }
    st.tokens += out - first; st.decode_s += now() - t0; return out;
  }

 private:
  static constexpr int BATCH_MIN = 7;    // 少於此數時逐步解碼路徑 (每 4 token 約 18 ms) 比批次路徑 (起跳約 33 ms) 快
  static constexpr int NB = 10; static constexpr double COL_MS = 1.7, DRAFT_MS = 0.75;   // 主模型每多一列、每多一次草稿的成本 (GB10 實測)
  Engine& e_; int last_ = 0, rdy_ = 0;   // rdy_ > 0:最近 rdy_ 個位置的 hidden 與最後一列的候選已備妥
  float est_[NMAX][NB][2];   // [深度][信心區間]{接受數, 次數},指數遺忘
  static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
  static int bin(float c) { return std::min(NB - 1, std::max(0, (int)(c * NB))); }
  void learn(int k, float c, bool ok) { auto& b = est_[k][bin(c)]; b[0] = b[0] * 0.98f + ok; b[1] = b[1] * 0.98f + 1; }
  double estimate(int k, float c) const { auto& b = est_[k][bin(c)]; return b[0] / b[1]; }
  double mean(int k) const { double a = 0, n = 0; for (auto& b : est_[k]) { a += b[0]; n += b[1]; } return a / n; }
  double ms_per_token() const { return st.steps < 8 ? 9.0 : (st.main_us + st.draft_us) * 1e-3 / std::max(1, st.steps + st.accepted[0] + st.accepted[1] + st.accepted[2]); }
};
}  // namespace q4
