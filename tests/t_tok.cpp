// tokenizer 測試:讀入以 [u32 長度][內容] 串接的字串檔,每行輸出一串 id;並檢查 decode(encode(s)) == s
#include "../src/tokenizer.h"
#include <chrono>
int main(int, char** a) {
  q4::Tokenizer t(a[1]); FILE* f = fopen(a[2], "rb"); uint32_t n; size_t bytes = 0, toks = 0; double sec = 0; int bad = 0;
  while (fread(&n, 4, 1, f) == 1) { std::string s(n, 0); if (n && fread(s.data(), 1, n, f) != n) break; auto t0 = std::chrono::steady_clock::now(); auto v = t.encode(s); sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); bytes += n; toks += v.size(); bad += t.decode(v) != s; for (int i : v) printf("%d ", i); puts(""); }
  fprintf(stderr, "%zu bytes, %zu tokens, %.1f MB/s, 還原失敗 %d\n", bytes, toks, bytes / sec / 1e6, bad); return bad != 0;
}
