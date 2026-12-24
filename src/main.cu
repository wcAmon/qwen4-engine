// q4:Qwen4-35B-A3B 本機推論引擎的命令列介面。無提示時進入多輪對話;有提示 (參數、-f 或管線輸入) 時回答一次就結束
#include <csignal>
#include <iostream>
#include <iterator>
#include "chat.h"
#include "gen.h"
#include "loader.h"
using namespace q4;
static volatile sig_atomic_t g_stop = 0;
static void on_int(int) { if (g_stop) _exit(130); g_stop = 1; }
static const char* USAGE =
  "用法: q4 [選項] [提示...]\n"
  "  不給提示:多輪對話 (/new 開新對話, /exit 離開, Ctrl-C 中斷回答)\n"
  "  -f 檔案          把檔案內容接在提示之後\n"
  "  -s, --system 文字    系統提示\n"
  "  -t, --temp 1.0       取樣溫度 (0 = greedy)    --top-p 0.95    --top-k 20    --seed N\n"
  "  -n, --max 16384      最多產生的 token 數\n"
  "  -e, --effort high    思考強度: xhigh | high | low | off\n"
  "  -c, --ctx 32768      上下文長度 (每 1K token 約佔 23 MB)\n"
  "  --hide-think         不顯示思考過程    --quiet  不顯示統計    --force  略過記憶體檢查\n"
  "  --ckpt 目錄 (原始 checkpoint)    --model 目錄 (q4convert 的輸出)\n";
static double mem_avail_gb() { FILE* f = fopen("/proc/meminfo", "r"); char b[128]; double v = 0; while (f && fgets(b, sizeof b, f)) if (sscanf(b, "MemAvailable: %lf kB", &v) == 1) break; if (f) fclose(f); return v / 1048576; }

int main(int c, char** a) {
  const std::string home = getenv("HOME") ? getenv("HOME") : "."; Engine::Opt o; o.ckpt = home + "/models/qwen4-35b-a3b-nvfp4"; o.gb10 = home + "/models/qwen4-35b-a3b-gb10"; o.verbose = false; Sampling s; ChatOpt co; std::string prompt, sys, file; int mx = 16384; bool hide = false, quiet = false, force = false;
  for (int i = 1; i < c; i++) {
    const std::string k = a[i]; auto val = [&]() -> std::string { if (i + 1 >= c) { fprintf(stderr, "%s 需要參數\n", k.c_str()); exit(2); } return a[++i]; };
    if (k == "-h" || k == "--help") { fputs(USAGE, stdout); return 0; } else if (k == "-f") file = val(); else if (k == "-s" || k == "--system") sys = val(); else if (k == "-t" || k == "--temp") s.temp = atof(val().c_str()); else if (k == "--top-p") s.top_p = atof(val().c_str()); else if (k == "--top-k") s.top_k = atoi(val().c_str());
    else if (k == "--seed") s.seed = strtoull(val().c_str(), nullptr, 10); else if (k == "-n" || k == "--max") mx = atoi(val().c_str()); else if (k == "-e" || k == "--effort") co.effort = val(); else if (k == "-c" || k == "--ctx") o.ctx = atoi(val().c_str()); else if (k == "--hide-think") hide = true; else if (k == "--quiet") quiet = true; else if (k == "--force") force = true;
    else if (k == "--ckpt") o.ckpt = val(); else if (k == "--model") o.gb10 = val(); else if (k.size() > 1 && k[0] == '-') { fprintf(stderr, "不認得的選項 %s\n%s", k.c_str(), USAGE); return 2; } else prompt += (prompt.empty() ? "" : " ") + k;
  }
  if (co.effort != "xhigh" && co.effort != "high" && co.effort != "low" && co.effort != "off") { fprintf(stderr, "--effort 只接受 xhigh | high | low | off\n"); return 2; } if (o.ctx < 1024 || o.ctx > 262144 || mx < 1) { fprintf(stderr, "--ctx 需在 1024..262144,--max 需 >= 1\n"); return 2; }
  auto slurp = [](FILE* f) { std::string x; char b[65536]; size_t n; while ((n = fread(b, 1, sizeof b, f)) > 0) x.append(b, n); return x; };
  if (!file.empty()) { FILE* f = fopen(file.c_str(), "rb"); if (!f) { perror(file.c_str()); return 1; } prompt += (prompt.empty() ? "" : "\n\n") + slurp(f); fclose(f); } else if (prompt.empty() && !isatty(0)) prompt = slurp(stdin);
  // 統一記憶體由 CPU 與 GPU 共用:載入後剩餘太少會讓整個系統不穩,故低於 13 GiB 就不啟動
  const double need = (getenv("Q4_IPC") ? 2.0 : 22.0) + o.ctx * 21.1e-6, av = mem_avail_gb(); if (!force && av - need < 13) { fprintf(stderr, "可用記憶體 %.1f GiB,引擎約需 %.1f GiB,載入後會低於 13 GiB 的安全線。請先釋放記憶體,或以 --force 強制啟動\n", av, need); return 3; }
  const double t0 = now(); if (!quiet) fprintf(stderr, "載入中…"); Engine e(o); Tokenizer tk(o.ckpt + "/tiktoken.model"); Generator g(e); e.warmup(); if (!quiet) fprintf(stderr, "\r就緒 (%.1f 秒)\n", now() - t0); signal(SIGINT, on_int);
  const bool tty = isatty(1); std::vector<int> ids; auto reset = [&] { e.reset(); ids.clear(); };
  auto ask = [&](const std::string& u) {
    std::vector<Msg> ms; if (ids.empty()) { if (!sys.empty()) ms.push_back({"system", sys, "", {}}); ms.push_back({"user", u, "", {}}); ids = render_chat(tk, ms, co); }
    else { if (ids.back() != TOK_IM_END) ids.push_back(TOK_IM_END); tk.encode("\n", ids); ids.push_back(TOK_IM_START); tk.encode("user\n", ids); tk.encode(u, ids); ids.push_back(TOK_IM_END); tk.encode("\n", ids); ids.push_back(TOK_IM_START); tk.encode("assistant\n", ids); ids.push_back(TOK_THINK_O); if (co.effort == "off") ids.push_back(TOK_THINK_C); }   // 接續先前的狀態,只需處理新增的 token
    if ((int)ids.size() + 16 > e.ctx()) { fprintf(stderr, "內容共 %zu token,超過上下文 %d (可用 -c 加大)\n", ids.size(), e.ctx()); return false; }
    g_stop = 0; bool think = co.effort != "off"; double first = 0; const double t1 = now(); g.prefill(ids); if (think && !hide && tty) fputs("\033[2m", stdout);
    g.generate(s, mx, [&](int t) { if (first == 0) first = now() - t1; ids.push_back(t); if (t == TOK_IM_END || t == TOK_EOT) return false; if (t == TOK_THINK_C) { if (!hide) fputs(tty ? "\033[0m\n\n" : "\n</think>\n\n", stdout); think = false; } else if (!think || !hide) { const auto b = tk.bytes(t); fwrite(b.data(), 1, b.size(), stdout); } fflush(stdout); return !g_stop; });
    if (tty) fputs("\033[0m", stdout); printf("\n"); fflush(stdout); const auto& r = g.st; if (!quiet) fprintf(stderr, "[提示 %d tok, 首字 %.0f ms (預填 %.0f tok/s) | 產生 %d tok, %.1f tok/s, 每步 %.2f tok]%s\n", r.prompt, first * 1e3, r.prompt / r.prefill_s, r.tokens, r.tokens / r.decode_s, (double)r.tokens / std::max(1, r.steps), g_stop ? " 已中斷" : e.pos() + 1 >= e.ctx() ? " 已達上下文上限" : ""); return true; };
  if (!prompt.empty()) return ask(strip(prompt)) ? 0 : 1;
  if (!isatty(0)) { fputs(USAGE, stderr); return 2; }
  for (std::string l;;) { fputs("\n> ", stdout); fflush(stdout); if (!std::getline(std::cin, l)) { printf("\n"); return 0; } l = strip(l); if (l.empty()) continue; if (l == "/exit" || l == "/quit") return 0; if (l == "/new") { reset(); continue; } ask(l); }
}
