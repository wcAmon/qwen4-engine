// 與 HF 官方實作 (FP32/CPU) 對照:逐層相對誤差、argmax、精確 NLL、推測回滾、MTP。一次載入可跑多組。
// 用法: t_ref <ckpt> <gb10> <ref 目錄> <組>...   組 = A|B : 每步列數 [r=隨機錯誤草稿+回滾] [m=連 MTP] [v=逐層表] [@位置上限] [#先批次 prefill 的長度[/切成幾批]] [>只統計此位置之後],例 A:1v A:4rm B:4@600 B:4#2048/3
#include "../src/engine.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <random>
using namespace q4;
struct Bin { std::vector<int> d; std::vector<float> v; };
static bool rd(const std::string& p, Bin& b) { FILE* f = fopen(p.c_str(), "rb"); if (!f) return false; int n; size_t k = fread(&n, 4, 1, f); b.d.resize(n); k += fread(b.d.data(), 4, n, f); size_t c = 1; for (int x : b.d) c *= x; b.v.resize(c); k = fread(b.v.data(), 4, c, f); fclose(f); return k == c; }
static std::vector<int> ri(const std::string& p) { std::vector<int> v; FILE* f = fopen(p.c_str(), "rb"); if (!f) return v; int x; while (fread(&x, 4, 1, f) == 1) v.push_back(x); fclose(f); return v; }
// 全詞表精確 logits (BF16 原始 lm_head) -> NLL;每個 warp 一列
__global__ void k_logits(const float* x, const uint16_t* w, float* lg, int n) {
  for (int i = blockIdx.x * 8 + (threadIdx.x >> 5); i < n * VOCAB; i += gridDim.x * 8) { const int r = i % VOCAB, c = i / VOCAB, l = threadIdx.x & 31; float a = 0; for (int k = l; k < D; k += 32) a += x[(size_t)c * D + k] * __uint_as_float((uint32_t)w[(size_t)r * D + k] << 16); for (int m = 1; m < 32; m <<= 1) a += __shfl_xor_sync(~0u, a, m); if (!l) lg[i] = a; }
}
__global__ void k_max(const float* lg, int n, int* mx) { for (int i = blockIdx.x * 256 + threadIdx.x; i < n * VOCAB; i += gridDim.x * 256) { int v = __float_as_int(lg[i]); atomicMax(&mx[i / VOCAB], v ^ ((v >> 31) & 0x7fffffff)); } }
__global__ void k_sum(const float* lg, int n, const int* mx, double* z) { for (int c = 0; c < n; c++) { double s = 0; int m = mx[c]; float f = __int_as_float(m ^ ((m >> 31) & 0x7fffffff)); for (int i = blockIdx.x * 256 + threadIdx.x; i < VOCAB; i += gridDim.x * 256) s += exp((double)(lg[(size_t)c * VOCAB + i] - f)); atomicAdd(&z[c], s); } }

int main(int c, char** a) {
  Engine::Opt o; o.ckpt = a[1]; o.gb10 = a[2]; o.dbg = true; o.ctx = 4096; std::string R = a[3]; Engine e(o); float* lg; int* mx; double* z; cudaMalloc(&lg, (size_t)4 * VOCAB * 4); int* dmx; double* dz; cudaMalloc(&dmx, 16); cudaMalloc(&dz, 32); cudaMallocHost(&mx, 16); cudaMallocHost(&z, 32);
  for (int ai = 4; ai < c; ai++) {
    std::string spec = a[ai], T = spec.substr(0, 1); int cols = spec[2] - '0'; const bool rnd = spec.find('r') != spec.npos, mtp = spec.find('m') != spec.npos, tab = spec.find('v') != spec.npos;
    auto ids = ri(R + "/" + T + ".ids"), am = ri(R + "/" + T + ".argmax"), mam = ri(R + "/" + T + ".mtp_argmax"); Bin nr; rd(R + "/" + T + ".nll.bin", nr); int n = ids.size(), lim = n; if (auto q = spec.find('@'); q != spec.npos) lim = std::min(n, atoi(&spec[q + 1])); const int k0 = T == "A" ? 0 : n - 8;
    static const char* K[5] = {"x_attn", "y_attn", "x_mlp", "y_mlp", "ple"}; std::map<std::pair<int, int>, Bin> ref; std::map<std::pair<int, int>, std::pair<double, double>> err; std::map<std::pair<int, int>, std::vector<float>> perr; const bool bypos = spec.find('p') != spec.npos;
    if (lim > k0) for (int l = 0; l < NLAYER; l++) for (int k = 0; k < 5; k++) { char f[64]; snprintf(f, sizeof f, "/%s.L%02d.%s.bin", T.c_str(), l, K[k]); Bin b; if (rd(R + f, b)) ref[{l, k}] = std::move(b); }
    Bin fx; if (rd(R + "/" + T + ".final_x.bin", fx)) ref[{NLAYER, 4}] = fx;
    int hit = 0, tot = 0, steps = 0, mh = 0, mt = 0, nc = 0, top20 = 0; double us = 0, nll = 0, rnll = 0, dn = 0; std::mt19937 g(1); e.reset(); std::vector<double> lat;
    int pf = 0, npf = 1, from = 0; if (auto q = spec.find('#'); q != spec.npos) { pf = std::min(lim, atoi(&spec[q + 1])); if (auto w = spec.find('/', q); w != spec.npos) npf = atoi(&spec[w + 1]); } if (auto q = spec.find('>'); q != spec.npos) from = atoi(&spec[q + 1]);
    auto exact = [&](const float* x, int m) { cudaMemsetAsync(dmx, 0x80, 16, e.stream()); cudaMemsetAsync(dz, 0, 32, e.stream()); k_logits<<<1024, 256, 0, e.stream()>>>(x, e.dev_lmhead(), lg, m); k_max<<<256, 256, 0, e.stream()>>>(lg, m, dmx); k_sum<<<256, 256, 0, e.stream()>>>(lg, m, dmx, dz); cudaMemcpyAsync(mx, dmx, 16, cudaMemcpyDeviceToHost, e.stream()); cudaMemcpyAsync(z, dz, 32, cudaMemcpyDeviceToHost, e.stream()); cudaStreamSynchronize(e.stream()); };
    auto nllof = [&](int j, int pos, float f) { float t; cudaMemcpy(&t, lg + (size_t)j * VOCAB + ids[pos + 1], 4, cudaMemcpyDeviceToHost); return -(t - f - std::log(z[j])); }; auto maxv = [&](int j) { const int fi = mx[j] ^ ((mx[j] >> 31) & 0x7fffffff); float f; memcpy(&f, &fi, 4); return f; };
    if (pf) {   // 批次 prefill,並對每個位置的最終輸出計算精確 NLL
      std::vector<float> fx; int p0 = 0, cur = 0; e.pre_probe = [&](int l, int, const void* b, bool) { if (l != NLAYER) return; std::vector<uint16_t> h((size_t)((cur + 7) & ~7) * D); cudaMemcpy(h.data(), b, h.size() * 2, cudaMemcpyDeviceToHost); for (int t = 0; t < cur; t++) for (int i = 0; i < D; i++) { const uint32_t u = (uint32_t)h[(size_t)(t >> 3) * D * 8 + (i >> 4) * 128 + (t & 7) * 16 + (i & 15)] << 16; float v; memcpy(&v, &u, 4); fx.push_back(v); } };
      for (int b = 0; b < npf; b++) { const int q = (int)((long)pf * (b + 1) / npf); cur = q - p0; e.prefill(&ids[p0], cur, q < n ? ids[q] : ids[0]); p0 = q; } e.pre_probe = nullptr; float* dx; cudaMalloc(&dx, (size_t)4 * D * 4); double a = 0, r = 0, d2 = 0; int ok = 0, m = std::min(pf, n - 1); int* da; cudaMalloc(&da, 16);
      for (int p = 0; p < m; p += 4) { const int k = std::min(4, m - p); cudaMemcpy(dx, &fx[(size_t)p * D], (size_t)k * D * 4, cudaMemcpyHostToDevice); exact(dx, k); for (int j = 0; j < k; j++) { const float f = maxv(j); const double v = nllof(j, p + j, f); a += v; r += nr.v[p + j]; d2 += (v - nr.v[p + j]) * (v - nr.v[p + j]); float t; cudaMemcpy(&t, lg + (size_t)j * VOCAB + am[p + j], 4, cudaMemcpyDeviceToHost); ok += t == f; } }
      printf("\n[%s] prefill %d 個 token (%d 批): NLL %.4f vs HF-FP32 %.4f (差 %+.4f, 逐 token 差 RMS %.4f), argmax 一致 %d/%d = %.4f\n", spec.c_str(), pf, npf, a / m, r / m, (a - r) / m, std::sqrt(d2 / m), ok, m, (double)ok / m); cudaFree(dx); cudaFree(da);
    }
    int nst = 0; for (int p = pf; p < lim;) {
      const int m = std::min(cols, lim - p); int ok = m, tk[4]; for (int j = 0; j < m; j++) tk[j] = ids[p + j]; if (rnd) { ok = 1 + g() % m; for (int j = ok; j < m; j++) tk[j] = g() % 248000; }
      if (getenv("Q4_TRACE")) fprintf(stderr, "p=%d m=%d ok=%d\n", p, m, ok);
      e.main_step(tk, m); if (getenv("Q4_TRACE")) fprintf(stderr, "  main %.0f us\n", e.last_us); us += e.last_us; lat.push_back(e.last_us); steps++;
      exact(e.dev_x(), m);
      for (int j = 0; j < ok; j++) {
        if (p + j < from) continue;
        if (p + j >= k0) for (auto& [key, b] : ref) { int w = b.d[1]; const float *x = e.dbg() + ((size_t)(key.first * 5 + key.second) * NMAX + j) * HS, *y = &b.v[(size_t)(p + j - k0) * w]; auto& s = err[key]; double e1 = 0, e2 = 0; for (int i = 0; i < w; i++) { double d = x[i] - y[i]; e1 += d * d; e2 += (double)y[i] * y[i]; } s.first += e1; s.second += e2; if (bypos) perr[key].push_back(std::sqrt(e1 / e2)); }
        Cands q = e.cands(j); int b = 0; for (int i = 1; i < q.n; i++) if (q.lg[i] > q.lg[b]) b = i; hit += q.n && q.id[b] == am[p + j]; tot++; nc += q.n;
        const float f = maxv(j); if (q.n && std::fabs(q.lg[b] - f) < 1e-3f) top20++;   // 候選最大值 = 全表精確最大值?
        if (p + j + 1 < n) { const double v = nllof(j, p + j, f), r = nr.v[p + j]; nst++; nll += v; rnll += r; dn += (v - r) * (v - r); }
      }
      e.accept(ok);
      if (mtp) { int nx[4], mm = 0; for (int j = 0; j < ok && p + j + 1 < n; j++) nx[mm++] = ids[p + j + 1]; if (mm) { e.draft_first(p, nx, mm); if (getenv("Q4_TRACE")) fprintf(stderr, "  draft %.0f us\n", e.last_us); Cands q = e.cands(0); int b = 0; for (int i = 1; i < q.n; i++) if (q.lg[i] > q.lg[b]) b = i; mh += q.n && q.id[b] == mam[p + mm - 1]; mt++; } }
      p += ok;
    }
    if (!tot) continue; std::sort(lat.begin(), lat.end()); printf("\n[%s] %d 位置 / %d 步, 中位數 %.0f us/步, argmax 一致 %d/%d = %.4f, 候選含精確最大值 %d/%d (平均 %.0f 個)\n", spec.c_str(), tot, steps, lat[lat.size() / 2], hit, tot, (double)hit / tot, top20, tot, (double)nc / tot);
    const int nn = nst; printf("     NLL %.4f vs HF-FP32 %.4f (差 %+.4f, 逐 token 差 RMS %.4f)\n", nll / nn, rnll / nn, (nll - rnll) / nn, std::sqrt(dn / nn)); if (mt) printf("     MTP argmax 與 HF 一致 %d/%d = %.4f\n", mh, mt, (double)mh / mt);
    double avg[5] = {0}; int cnt[5] = {0}; for (auto& [k, v] : err) { double r = std::sqrt(v.first / v.second); if (k.first < NLAYER) { avg[k.second] += r; cnt[k.second]++; } } if (!err.empty()) { printf("     逐層平均相對誤差:"); for (int k = 0; k < 5; k++) printf(" %s %.2e", K[k], avg[k] / std::max(cnt[k], 1)); auto& v = err[{NLAYER, 4}]; printf(" final_x %.2e\n", std::sqrt(v.first / v.second)); }
    if (tab) for (int l = 0; l < NLAYER; l++) { printf("     %2d", l); for (int k = 0; k < 5; k++) { auto i = err.find({l, k}); if (i != err.end()) printf("  %s %.2e", K[k], std::sqrt(i->second.first / i->second.second)); } printf("\n"); }
    if (bypos) for (int l : {0, 1, 2, 3, 4, 7, 11}) for (int k = 0; k < 4; k++) { auto& v = perr[{l, k}]; printf("     L%02d %-6s", l, K[k]); for (size_t i = 0; i < v.size(); i += std::max<size_t>(1, v.size() / 16)) printf(" %.3f", v[i]); printf("\n"); }
    fflush(stdout);
  }
}
