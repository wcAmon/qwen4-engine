#!/usr/bin/env python3
"""對 OpenAI 相容端點量測首字時間、prefill 與單路解碼速度 (只用標準函式庫)。
用法: vs_vllm.py <url> <model> gen <提示檔> <token 數> <temp> | long <文字檔>..."""
import json, random, sys, time, urllib.request
url, model, mode = sys.argv[1:4]
def ask(content, n, temp, effort="high"):
    body = dict(model=model, messages=[dict(role="user", content=content)], max_tokens=n, temperature=temp, top_p=0.95, top_k=20, stream=True, stream_options=dict(include_usage=True), reasoning_effort=effort)
    r = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}); t0 = time.time(); first = last = None; use = {}
    for line in urllib.request.urlopen(r, timeout=300):
        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]": continue
        d = json.loads(line[6:]); use = d.get("usage") or use
        if d.get("choices") and any(d["choices"][0]["delta"].get(k) for k in ("content", "reasoning", "reasoning_content")): last = time.time(); first = first or last
    return first - t0, last - first, use["prompt_tokens"], use["completion_tokens"]
if mode == "gen":
    ps = [p.strip() for p in open(sys.argv[4], encoding="utf-8").read().split("\n---\n") if p.strip()]; n, temp = int(sys.argv[5]), float(sys.argv[6]); T = N = 0; f = []
    for p in ps: a, d, pt, ct = ask(p, n, temp); T += d; N += ct - 1; f.append(a); print(f"  提示 {pt} tok: 首字 {a*1e3:.0f} ms, {ct} tok, {(ct-1)/d:.1f} tok/s")
    print(f"合計 {N/T:.1f} tok/s, 首字中位數 {sorted(f)[len(f)//2]*1e3:.0f} ms")
else:
    for p in sys.argv[4:]: a, d, pt, ct = ask(f"[{random.random()}]\n" + open(p, encoding="utf-8", errors="replace").read() + "\n\nSummarize the text above in one sentence.", 32, 0); print(f"  提示 {pt} tok: 首字 {a:.2f} s ({pt/a:.0f} tok/s)", flush=True)
