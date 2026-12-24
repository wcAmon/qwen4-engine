// Qwen4 BPE tokenizer (tiktoken 格式詞表)。預切分以手寫比對器重現官方 regex 的回溯語意:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N} | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
// 一般文字永遠不會產生控制 token (特殊 token 只能由程式以 id 直接推入),因此內容無法注入協定標記。
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <string>
#include <string_view>
#include <vector>
#include "unicode_tables.h"

namespace q4 {
constexpr int TOK_EOT = 248044, TOK_IM_START = 248045, TOK_IM_END = 248046, TOK_TOOL_O = 248058, TOK_TOOL_C = 248059, TOK_THINK_O = 248068, TOK_THINK_C = 248069;

class Tokenizer {
 public:
  explicit Tokenizer(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb"); if (!f) { perror(path.c_str()); exit(1); }
    fseek(f, 0, SEEK_END); std::string s(ftell(f), 0); rewind(f); if (fread(s.data(), 1, s.size(), f) != s.size()) { fprintf(stderr, "讀取 %s 失敗\n", path.c_str()); exit(1); } fclose(f);
    int8_t d[256]; memset(d, -1, sizeof d); for (int i = 0; i < 64; i++) d[(uint8_t)"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"[i]] = i;
    off_.push_back(0); size_t p = 0;
    while (p < s.size()) {
      uint32_t acc = 0; int bits = 0; for (; p < s.size() && s[p] != ' '; p++) { const int v = d[(uint8_t)s[p]]; if (v < 0) continue; acc = acc << 6 | v; bits += 6; if (bits >= 8) { bits -= 8; blob_ += (char)(acc >> bits); acc &= (1u << bits) - 1; } }
      const int id = atoi(&s[p + 1]); if (id != (int)off_.size() - 1) { fprintf(stderr, "詞表 id 不連續: %d\n", id); exit(1); } off_.push_back(blob_.size());
      while (p < s.size() && s[p] != '\n') p++; p++;
    }
    tab_.assign(1 << 20, -1); for (int i = 0; i < size(); i++) { size_t h = hash(bytes(i)); while (tab_[h] >= 0) h = (h + 1) & (tab_.size() - 1); tab_[h] = i; }
  }
  int size() const { return (int)off_.size() - 1; }                                                           // 一般 token 數
  std::string_view bytes(int id) const { return id < 0 || id >= size() ? std::string_view() : std::string_view(blob_).substr(off_[id], off_[id + 1] - off_[id]); }   // 特殊 token 回傳空字串
  std::vector<int> encode(std::string_view s) const { std::vector<int> o; encode(s, o); return o; }
  void encode(std::string_view s, std::vector<int>& out) const { for (size_t p = 0; p < s.size();) { const size_t e = next_piece(s, p); bpe(s.substr(p, e - p), out); p = e; } }
  std::string decode(const std::vector<int>& v) const { std::string o; for (int i : v) o += bytes(i); return o; }

 private:
  std::string blob_; std::vector<uint32_t> off_; std::vector<int> tab_;
  size_t hash(std::string_view s) const { uint64_t h = 0x9E3779B97F4A7C15ull ^ s.size(); for (unsigned char c : s) { h = (h ^ c) * 0x100000001B3ull; h ^= h >> 29; } return h & (tab_.size() - 1); }
  int rank(std::string_view s) const { for (size_t h = hash(s);; h = (h + 1) & (tab_.size() - 1)) { const int i = tab_[h]; if (i < 0) return -1; if (bytes(i) == s) return i; } }

  // 解一個 UTF-8 碼點;非法位元組視為單獨的「其他」字元
  static uint32_t cp(std::string_view s, size_t p, int& n) {
    const uint8_t c = s[p]; n = 1; if (c < 0x80) return c; const int k = c >= 0xF0 && c < 0xF8 ? 4 : c >= 0xE0 && c < 0xF0 ? 3 : c >= 0xC2 && c < 0xE0 ? 2 : 0; if (!k || p + k > s.size()) return 0xFFFD;
    uint32_t v = c & (0x7F >> k); for (int i = 1; i < k; i++) { const uint8_t t = s[p + i]; if ((t & 0xC0) != 0x80) return 0xFFFD; v = v << 6 | (t & 63); } n = k; return v;
  }
  template <size_t K> static bool in(const uint32_t (&t)[K][2], uint32_t c) { size_t a = 0, b = K; while (a < b) { const size_t m = (a + b) / 2; if (c > t[m][1]) a = m + 1; else b = m; } return a < K && c >= t[a][0]; }
  enum { OTHER = 0, LET = 1, MARK = 2, NUM = 3, SPC = 4, NL = 5 };
  static int cls(uint32_t c) {
    if (c < 128) { if ((c | 32) >= 'a' && (c | 32) <= 'z') return LET; if (c >= '0' && c <= '9') return NUM; if (c == '\n' || c == '\r') return NL; return c == ' ' || (c >= 9 && c <= 13) ? SPC : OTHER; }
    if (c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000) return SPC;
    if (in(ULM, c)) return in(UL, c) ? LET : MARK; return in(UN, c) ? NUM : OTHER;
  }
  static int at(std::string_view s, size_t p, int& n) { if (p >= s.size()) { n = 0; return -1; } return cls(cp(s, p, n)); }

  static size_t next_piece(std::string_view s, size_t p) {
    int n, m; const int c = at(s, p, n);
    if (s[p] == '\'' && p + 1 < s.size()) {   // 縮寫 (不分大小寫;含 (?i) 的特例 ſ U+017F = s)
      const char a = s[p + 1] | 32, b = p + 2 < s.size() ? s[p + 2] | 32 : 0; if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return p + 3;
      if (a == 's' || a == 't' || a == 'm' || a == 'd') return p + 2; if (s.compare(p + 1, 2, "\xC5\xBF") == 0) return p + 3;
    }
    auto letters = [&](size_t q) { int k, t; while ((t = at(s, q, k)) == LET || t == MARK) q += k; return q; };
    if (c == LET || c == MARK) return letters(p);
    if (c != NL && c != NUM) { const int d = at(s, p + n, m); if (d == LET || d == MARK) return letters(p + n + m); }
    if (c == NUM) return p + n;
    size_t q = p; if (s[p] == ' ') { if (at(s, p + 1, m) == OTHER) q = p + 1; }
    if (q > p || c == OTHER) { int k; while (at(s, q, k) == OTHER) q += k; while (q < s.size() && (s[q] == '\r' || s[q] == '\n')) q++; return q; }
    size_t last = p, nl = 0; int k, t; q = p; while ((t = at(s, q, k)) == SPC || t == NL) { last = q; q += k; if (t == NL) nl = q; }   // 空白串:q=結尾, last=最後一個字元起點, nl=最後一個換行之後
    if (nl) return nl; if (q >= s.size()) return q; return last > p ? last : q;
  }

  void bpe(std::string_view s, std::vector<int>& out) const {
    if (const int r = rank(s); r >= 0) { out.push_back(r); return; }
    const int n = s.size();
    if (n < 200) {   // 短片段:線性掃描找最小 rank (同 rank 取最左)
      struct P { int st, r; }; P v[202]; int k = n + 1; auto pr = [&](int i, int skip) { return i + skip + 2 < k ? rank(s.substr(v[i].st, v[i + skip + 2].st - v[i].st)) : -1; };
      for (int i = 0; i <= n; i++) v[i] = {i, -1}; for (int i = 0; i < n; i++) v[i].r = pr(i, 0);
      for (;;) { int b = -1; for (int i = 0; i + 2 < k; i++) if (v[i].r >= 0 && (b < 0 || v[i].r < v[b].r)) b = i; if (b < 0) break;
        v[b].r = pr(b, 1); if (b > 0) v[b - 1].r = pr(b - 1, 1); memmove(v + b + 1, v + b + 2, (k - b - 2) * sizeof(P)); k--; }
      for (int i = 0; i + 1 < k; i++) out.push_back(rank(s.substr(v[i].st, v[i + 1].st - v[i].st))); return;
    }
    std::vector<int> nx(n + 1), pv(n + 1), rk(n + 1, -1); struct E { int r, i, e; }; auto gt = [](const E& a, const E& b) { return a.r != b.r ? a.r > b.r : a.i > b.i; }; std::priority_queue<E, std::vector<E>, decltype(gt)> h(gt);   // 長片段:堆積 + 鏈結串列
    for (int i = 0; i <= n; i++) { nx[i] = i + 1; pv[i] = i - 1; }
    auto push = [&](int i) { rk[i] = -1; if (i < 0 || i >= n || nx[i] >= n) return; const int e = nx[nx[i]], r = rank(s.substr(i, e - i)); rk[i] = r; if (r >= 0) h.push({r, i, e}); };
    for (int i = 0; i + 1 < n; i++) push(i);
    while (!h.empty()) { const E t = h.top(); h.pop(); if (rk[t.i] != t.r || nx[t.i] >= n || nx[nx[t.i]] != t.e) continue; const int j = nx[t.i]; nx[t.i] = t.e; if (t.e <= n) pv[t.e] = t.i; rk[j] = -1; push(t.i); if (pv[t.i] >= 0) push(pv[t.i]); }
    for (int i = 0; i < n; i = nx[i]) out.push_back(rank(s.substr(i, nx[i] - i)));
  }
};

// 串流輸出:一個 token 可能只含半個 UTF-8 字元,湊滿才吐出
class Utf8Stream {
  std::string b_;
 public:
  std::string put(std::string_view s) {
    b_ += s; size_t e = b_.size(), k = 0; while (k < 3 && k < e && (b_[e - 1 - k] & 0xC0) == 0x80) k++;
    if (k < e) { const uint8_t c = b_[e - 1 - k]; const size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1; if (need > k + 1) e -= k + 1; }
    std::string o = b_.substr(0, e); b_.erase(0, e); return o;
  }
  std::string flush() { std::string o; o.swap(b_); return o; }
};
}  // namespace q4
