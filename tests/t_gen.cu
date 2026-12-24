// 生成速度與接受率。用法: t_gen <ckpt> <gb10> <提示檔 (以 \n---\n 分隔)> <每題 token 數> [temp=0] [max_draft=3] [印出=0] [effort=high]
#include "../src/chat.h"
#include "../src/gen.h"
using namespace q4;
int main(int c, char** a) {
  Engine::Opt o; o.ckpt = a[1]; o.gb10 = a[2]; o.verbose = false; o.ctx = 8192; Engine e(o); Tokenizer tk(o.ckpt + "/tiktoken.model"); Generator g(e); Sampling s; const int mx = atoi(a[4]); s.temp = c > 5 ? atof(a[5]) : 0; s.max_draft = c > 6 ? atoi(a[6]) : 3; s.seed = 1; const bool pr = c > 7 && atoi(a[7]); ChatOpt co; if (c > 8) co.effort = a[8];
  std::string all; { FILE* f = fopen(a[3], "rb"); char b[4096]; size_t n; while ((n = fread(b, 1, 4096, f)) > 0) all.append(b, n); fclose(f); }
  GenStats T; int qi = 0; for (size_t p = 0; p < all.size();) {
    size_t q = all.find("\n---\n", p); if (q == all.npos) q = all.size(); std::string u = strip(all.substr(p, q - p)); p = q + 5; if (u.empty()) continue;
    e.reset(); auto ids = render_chat(tk, {{"user", u, "", {}}}, co); g.prefill(ids); std::vector<int> out; g.generate(s, mx, [&](int t) { out.push_back(t); return t != TOK_IM_END && t != TOK_EOT; });
    const auto& r = g.st; printf("[題 %d] 提示 %d tok, 產生 %d tok, %.1f tok/s, %.2f tok/步, 主 %.2f ms/步, 草稿 %.2f ms/步, 接受率", qi++, r.prompt, r.tokens, r.tokens / r.decode_s, (double)r.tokens / r.steps, r.main_us / r.steps * 1e-3, r.draft_us / r.steps * 1e-3); for (int k = 0; k < 3; k++) printf(" %d/%d=%.2f", r.accepted[k], r.drafted[k], r.drafted[k] ? (double)r.accepted[k] / r.drafted[k] : 0.0); printf(", 列數分布 %d/%d/%d/%d\n", r.cols[1], r.cols[2], r.cols[3], r.cols[4]);
    if (pr) { std::string x; for (int t : out) x += t == TOK_THINK_C ? "</think>" : std::string(tk.bytes(t)); printf("%s\n\n", x.c_str()); } fflush(stdout); T.tokens += r.tokens; T.decode_s += r.decode_s; T.steps += r.steps;
  }
  printf("合計 %d tok, %.1f tok/s, %.2f tok/步\n", T.tokens, T.tokens / T.decode_s, (double)T.tokens / T.steps);
}
