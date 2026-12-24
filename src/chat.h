// Qwen4 聊天協定 -> token id (對照官方 encoding_qwen4.py 的純文字路徑)。
// 控制 token 以 id 直接推入;每個資料片段獨立編碼且不辨識特殊字串,使用者內容無法注入協定標記。
#pragma once
#include "tokenizer.h"

namespace q4 {
struct ToolCall { std::string name; std::vector<std::pair<std::string, std::string>> args; };   // 參數值已轉成文字
struct Msg { std::string role, content, reasoning; std::vector<ToolCall> calls; };
struct ChatOpt { std::string effort = "high"; std::vector<std::string> tools; };                // effort: xhigh | high | low | off;tools: 每個工具 schema 的 JSON 文字

inline std::string strip(const std::string& s) { size_t a = 0, b = s.size(); auto w = [](unsigned char c) { return c == ' ' || (c >= 9 && c <= 13); }; while (a < b && w(s[a])) a++; while (b > a && w(s[b - 1])) b--; return s.substr(a, b - a); }

inline std::vector<int> render_chat(const Tokenizer& tk, std::vector<Msg> ms, const ChatOpt& o = {}, bool gen = true) {
  std::vector<int> v; auto t = [&](std::string_view s) { tk.encode(s, v); }; auto c = [&](int id) { v.push_back(id); };
  ms.insert(ms.begin(), Msg{"system", "Reasoning effort is set to " + o.effort + ".", "", {}});
  for (size_t i = 0; i < ms.size(); i++) {
    const Msg& m = ms[i]; c(TOK_IM_START);
    if (m.role == "assistant") {
      t("assistant\n"); c(TOK_THINK_O); t(strip(m.reasoning)); c(TOK_THINK_C); t(strip(m.content));
      for (auto& k : m.calls) { c(TOK_TOOL_O); t("\n"); std::string b = "<function=" + k.name + ">\n"; for (auto& [a, x] : k.args) b += "<parameter=" + a + ">\n" + x + "\n</parameter>\n"; t(b + "</function>\n"); c(TOK_TOOL_C); }
      c(TOK_IM_END); t("\n");
    } else if (m.role == "tool") { t("tool\n"); t(m.content); t("\n"); c(TOK_IM_END); t("\n"); }
    else {
      t(m.role == "user" ? "user\n" : "system\n"); t(m.content);
      if (i == 0 && !o.tools.empty()) {
        t("\n\n"); t("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for (auto& s : o.tools) { t(s); t("\n"); }
        t("</tools>\n\nIf you choose to call a function, use exactly this format:\n"); c(TOK_TOOL_O); t("\n");
        t("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n"); c(TOK_TOOL_C);
      }
      c(TOK_IM_END); t("\n");
    }
  }
  if (gen) { c(TOK_IM_START); t("assistant\n"); c(TOK_THINK_O); if (o.effort == "off") c(TOK_THINK_C); }
  return v;
}
}  // namespace q4
