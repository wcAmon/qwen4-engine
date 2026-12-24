// 產生 q4.lowrank:MTP 草稿專用的低秩 lm_head 粗篩表 (可省略;沒有它時草稿掃描完整的 INT4 表)。
// 做法:讓模型對多領域提示生成文字,收集主模型與 MTP 的最終 hidden x,再求 x^T W 的最佳 LRK 維近似 (分數誤差平方和最小):
//   Cx = E[x x^T] = L L^T、Cw = E[(w-m)(w-m)^T] (m 為列平均,對排名無影響),取 L^T Cw L 最大的 LRK 個特徵向量 U,
//   x' = U^T L^-1 x、w' = U^T L^T (w-m)。兩側各分攤特徵值的 1/4 次方,使 INT4 量化誤差最小。
// 用法: q4lowrank <ckpt> <gb10> [每題 token 數=700]      cuBLAS / cuSOLVER 只在這個離線工具使用
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <algorithm>
#include <cmath>
#include "../src/chat.h"
#include "../src/gen.h"
#include "../src/loader.h"
using namespace q4;
#define CX(x) do { const int e_ = (int)(x); if (e_) { fprintf(stderr, "數值函式庫錯誤 %d (第 %d 行)\n", e_, __LINE__); exit(1); } } while (0)
static const char* PROMPTS[] = {
  "請用繁體中文介紹台灣的地理與氣候，並說明對農業的影響。", "Explain how a transformer language model works to a curious high-school student.", "寫一個 Python 類別，實作 LRU cache，並附上單元測試與說明。",
  "Prove that there are infinitely many primes, then give a second, different proof.", "請比較咖啡與茶對健康的影響，列出優缺點並給出建議。", "Write a C++ function that parses a CSV line with quoted fields, and explain the edge cases.",
  "幫我規劃五天四夜的花蓮台東自由行，包含交通、住宿與美食建議。", "日本の四季について、それぞれの特徴と行事を紹介してください。", "Summarize the causes and consequences of the First World War in about 400 words.",
  "小明有 24 顆糖，分給三位朋友，比例為 1:2:3，請問每人各得多少？請詳細列出步驟，並出三題類似的練習題附解答。", "Write a TypeScript debounce utility with full type annotations and a React hook wrapper.", "請寫一封正式的商業電子郵件，向客戶說明產品延遲出貨的原因並提出補償方案。",
  "Give me a JSON object describing five fictional books (title, author, year, genres, rating), then write SQL to create and populate a table for them.", "請說明高血壓的成因、診斷標準與治療方式，並提供生活型態建議。", "Translate into Traditional Chinese and explain the grammar: \"Had I known you were coming, I would have baked a cake.\"", "寫一篇約五百字的短篇小說，主題是一位燈塔管理員與一隻貓。"};
static float i4(const float* w, int n, uint8_t* q) {   // u4 = int4 + 8,對裁剪點做 MSE 搜尋
  float m = 0; for (int i = 0; i < n; i++) m = std::max(m, std::fabs(w[i])); if (m == 0) { std::fill(q, q + n, 8); return 1.f; } float bs = m / 7.f, be = 1e30f;
  for (float c = 1.f; c > 0.3f; c -= 0.05f) { const float s = m * c / 7.5f; float e = 0; for (int i = 0; i < n; i++) { const float d = w[i] - std::clamp(std::nearbyint(w[i] / s), -8.f, 7.f) * s; e += d * d; } if (e < be) { be = e; bs = s; } }
  for (int i = 0; i < n; i++) q[i] = (uint8_t)(std::clamp((int)std::lrint(w[i] / bs), -8, 7) + 8); return bs;
}
int main(int c, char** a) {
  if (c < 3) { fprintf(stderr, "用法: q4lowrank <ckpt> <gb10> [每題 token 數]\n"); return 1; } setenv("Q4_LR", "0", 1); const int mx = c > 3 ? atoi(a[3]) : 700; std::vector<float> X; const float wm = std::sqrt(8.f); const size_t V = VOCAB; int n = 0;
  { Engine::Opt o; o.ckpt = a[1]; o.gb10 = a[2]; o.ctx = 4096; Engine e(o); Tokenizer tk(o.ckpt + "/tiktoken.model"); Generator g(e); Sampling s; s.seed = 7; std::vector<float> h(NMAX * D); int qi = 0; auto put = [&](const float* x, float w) { for (int i = 0; i < D; i++) X.push_back(x[i] * w); n++; };
    for (auto* u : PROMPTS) {
      ChatOpt co; co.effort = qi++ % 3 ? "high" : "low"; e.reset(); auto ids = render_chat(tk, {{"user", u, "", {}}}, co); const size_t np = ids.size(); g.prefill(ids); g.generate(s, mx, [&](int t) { ids.push_back(t); return t != TOK_IM_END && t != TOK_EOT; });
      e.reset(); for (size_t i = 0; i + 1 < ids.size();) { const int m = std::min<size_t>(4, ids.size() - 1 - i); e.main_step(&ids[i], m); CK(cudaMemcpy(h.data(), e.dev_x(), (size_t)m * D * 4, cudaMemcpyDeviceToHost)); for (int j = 0; j < m; j++) if (i + j + 1 >= np) put(&h[(size_t)j * D], 1.f); e.accept(m); e.draft_first(i, &ids[i + 1], m); if (i + m >= np) { CK(cudaMemcpy(h.data(), e.dev_x() + (size_t)(m - 1) * D, D * 4, cudaMemcpyDeviceToHost)); put(h.data(), wm); } i += m; }   // MTP 樣本較少且才是目標,加權 8 倍
      fprintf(stderr, "\r樣本 %d (%d/%zu 題)", n, qi, std::size(PROMPTS)); } }
  fprintf(stderr, "\n"); SafeTensors st(a[1]); const auto* wp = (const uint16_t*)st.get("lm_head.weight").data; std::vector<float> W(V * D); std::vector<double> mean(D, 0);
#pragma omp parallel for
  for (size_t r = 0; r < V; r++) for (int i = 0; i < D; i++) { const uint32_t u = (uint32_t)wp[r * D + i] << 16; memcpy(&W[r * D + i], &u, 4); }
  for (size_t r = 0; r < V; r++) for (int i = 0; i < D; i++) mean[i] += W[r * D + i] / V;
#pragma omp parallel for
  for (size_t r = 0; r < V; r++) for (int i = 0; i < D; i++) W[r * D + i] -= mean[i];
  cublasHandle_t h; CX(cublasCreate(&h)); cusolverDnHandle_t sh; CX(cusolverDnCreate(&sh)); const size_t DD = (size_t)D * D; float *dW, *dX, *dC; CK(cudaMalloc(&dW, V * D * 4)); CK(cudaMalloc(&dX, X.size() * 4)); CK(cudaMalloc(&dC, DD * 4)); CK(cudaMemcpy(dW, W.data(), V * D * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dX, X.data(), X.size() * 4, cudaMemcpyHostToDevice)); const float f1 = 1, f0 = 0; const double d1 = 1; std::vector<float> cf(DD); std::vector<double> A(DD), B(DD);
  CX(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, D, D, n, &f1, dX, D, dX, D, &f0, dC, D)); CK(cudaMemcpy(cf.data(), dC, DD * 4, cudaMemcpyDeviceToHost)); double tr = 0; for (size_t i = 0; i < DD; i++) A[i] = cf[i] / n; for (int i = 0; i < D; i++) tr += A[(size_t)i * D + i]; for (int i = 0; i < D; i++) A[(size_t)i * D + i] += 0.03 * tr / D;   // ridge:避免過度貼合樣本
  CX(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, D, D, V, &f1, dW, D, dW, D, &f0, dC, D)); CK(cudaMemcpy(cf.data(), dC, DD * 4, cudaMemcpyDeviceToHost)); for (size_t i = 0; i < DD; i++) B[i] = cf[i] / V;
  double *dA, *dB, *dT, *dS, *wk; int *info, lw, inf; for (double** p : {&dA, &dB, &dT}) CK(cudaMalloc(p, DD * 8)); CK(cudaMalloc(&dS, D * 8)); CK(cudaMalloc(&info, 4)); CK(cudaMemcpy(dA, A.data(), DD * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dB, B.data(), DD * 8, cudaMemcpyHostToDevice)); const auto LO = CUBLAS_FILL_MODE_LOWER; const auto NU = CUBLAS_DIAG_NON_UNIT;
  auto chk = [&](const char* w) { CK(cudaMemcpy(&inf, info, 4, cudaMemcpyDeviceToHost)); if (inf) { fprintf(stderr, "%s 失敗 (%d)\n", w, inf); exit(1); } };
  CX(cusolverDnDpotrf_bufferSize(sh, LO, D, dA, D, &lw)); CK(cudaMalloc(&wk, (size_t)lw * 8)); CX(cusolverDnDpotrf(sh, LO, D, dA, D, wk, lw, info)); chk("Cholesky 分解"); CK(cudaFree(wk));
  CX(cublasDtrmm(h, CUBLAS_SIDE_RIGHT, LO, CUBLAS_OP_N, NU, D, D, &d1, dA, D, dB, D, dT, D)); CX(cublasDtrmm(h, CUBLAS_SIDE_LEFT, LO, CUBLAS_OP_T, NU, D, D, &d1, dA, D, dT, D, dB, D));   // B = L^T Cw L
  CX(cusolverDnDsyevd_bufferSize(sh, CUSOLVER_EIG_MODE_VECTOR, LO, D, dB, D, dS, &lw)); CK(cudaMalloc(&wk, (size_t)lw * 8)); CX(cusolverDnDsyevd(sh, CUSOLVER_EIG_MODE_VECTOR, LO, D, dB, D, dS, wk, lw, info)); chk("特徵分解"); std::vector<double> ev(D); CK(cudaMemcpy(ev.data(), dS, D * 8, cudaMemcpyDeviceToHost));   // 由小到大
  CX(cublasDtrmm(h, CUBLAS_SIDE_LEFT, LO, CUBLAS_OP_N, NU, D, D, &d1, dA, D, dB, D, dT, D)); CX(cublasDtrsm(h, CUBLAS_SIDE_LEFT, LO, CUBLAS_OP_T, NU, D, D, &d1, dA, D, dB, D)); CK(cudaMemcpy(A.data(), dB, DD * 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(B.data(), dT, DD * 8, cudaMemcpyDeviceToHost));   // A = L^-T U、B = L U
  double tot = 0, cut = 0; for (int k = 0; k < D; k++) { tot += ev[k]; if (k < D - LRK) cut += ev[k]; } printf("分數標準差 %.2f, 截斷到 %d 維的殘差 %.2f\n", std::sqrt(tot), LRK, std::sqrt(cut));
  std::vector<uint8_t> out(LR_BYTES, 0); const int hd[4] = {LR_MAGIC, LRK, LMG, 1}; memcpy(out.data(), hd, sizeof hd); auto* P = (uint16_t*)&out[LR_HEAD]; auto* sc = (float*)&out[LR_HEAD + (size_t)LRK * D * 2]; auto* tl = &out[LR_HEAD + (size_t)LRK * D * 2 + (size_t)LMG * 256]; std::vector<float> Q((size_t)LRK * D);
  for (int k = 0; k < LRK; k++) { const size_t j = (size_t)(D - 1 - k) * D; const double r = std::pow(ev[D - 1 - k], 0.25); for (int i = 0; i < D; i++) { const float p = A[j + i] * r; uint32_t u; memcpy(&u, &p, 4); P[(size_t)k * D + i] = (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16); Q[(size_t)k * D + i] = B[j + i] / r; } }
  float *dQ, *dR; CK(cudaMalloc(&dQ, Q.size() * 4)); CK(cudaMalloc(&dR, V * LRK * 4)); CK(cudaMemcpy(dQ, Q.data(), Q.size() * 4, cudaMemcpyHostToDevice)); CX(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, LRK, V, D, &f1, dQ, D, dW, D, &f0, dR, LRK)); std::vector<float> R(V * LRK); CK(cudaMemcpy(R.data(), dR, R.size() * 4, cudaMemcpyDeviceToHost));
#pragma omp parallel for
  for (int g = 0; g < LMG; g++) { uint8_t q[16][LRK]; for (int i = 0; i < 16; i++) for (int k = 0; k < 4; k++) sc[((size_t)g * 16 + i) * 4 + k] = i4(&R[((size_t)g * 16 + i) * LRK + k * (LRK / 4)], LRK / 4, &q[i][k * (LRK / 4)]);
    for (int kt = 0; kt < LRK / 64; kt++) { auto* t = (uint32_t*)(tl + ((size_t)kt * LMG + g) * TILE); for (int l = 0; l < 32; l++) for (int w = 0; w < 4; w++) { uint32_t v = 0; for (int j = 0; j < 8; j++) v |= (uint32_t)q[(l >> 2) + 8 * (w & 1)][kt * 64 + 32 * (w >> 1) + 8 * (l & 3) + j] << (4 * j); t[l * 4 + w] = v; } } }
  const std::string fn = std::string(a[2]) + "/q4.lowrank", tmp = fn + ".tmp"; FILE* f = fopen(tmp.c_str(), "wb"); if (!f || fwrite(out.data(), 1, out.size(), f) != out.size() || fclose(f)) { perror(tmp.c_str()); return 1; } if (rename(tmp.c_str(), fn.c_str())) { perror(fn.c_str()); return 1; } printf("寫出 %s (%.1f MiB)\n", fn.c_str(), out.size() / 1048576.0);
}
