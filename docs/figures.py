#!/usr/bin/env python3
"""產生 docs/img/*.svg。只用標準函式庫;數字都寫在各圖的函式裡,改完重跑即可。
標明「示意」的圖只表達先後關係,不代表實測時間。"""
import os, re
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "img")
INK, SUB, GRID, AXIS, SURF, PLANE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff", "#f4f5f7"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
PALE, PALE2, PALE3 = "#e6f0fd", "#fdebe1", "#dcf6f0"      # 各色的淡底,只用在示意圖的方塊
FONT = "system-ui,-apple-system,'Segoe UI','PingFang TC','Noto Sans TC','Noto Sans CJK TC','Microsoft JhengHei',sans-serif"

class Fig:
    def __init__(s, w, h, title, sub=""):
        s.w, s.h, s.b, s.title = w, h, [], title
        s.text(32, 40, title, 20, 600)
        if sub: s.text(32, 64, sub, 13, fill=SUB)
    def add(s, x): s.b.append(x)
    def text(s, x, y, t, size=13, weight=400, fill=INK, anchor="start", mono=False):
        t = re.sub(r"(?<=[\u3000-\u9fff」)])[,:;?](?=\s*\S|$)|[,:;?](?=\s*[\u4e00-\u9fff「])", lambda m: "，：；？"[",:;?".index(m[0])], str(t))   # 中文旁的標點用全形
        t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        f = " font-family=\"ui-monospace,Consolas,'Noto Sans Mono CJK TC',monospace\"" if mono else ""
        s.add(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{f}>{t}</text>')
    def rect(s, x, y, w, h, fill, rx=0, stroke=None, sw=1, dash=None):
        s.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}"' + (f' stroke="{stroke}" stroke-width="{sw}"' if stroke else "") + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")
    def line(s, x1, y1, x2, y2, c=AXIS, w=1, dash=None, arrow=False):
        s.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{w}"' + (f' stroke-dasharray="{dash}"' if dash else "") + (' marker-end="url(#a)"' if arrow else "") + "/>")
    def path(s, d, c=SUB, w=1.5, fill="none", arrow=False, dash=None):
        s.add(f'<path d="{d}" fill="{fill}" stroke="{c}" stroke-width="{w}" stroke-linejoin="round" stroke-linecap="round"' + (' marker-end="url(#a)"' if arrow else "") + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")
    def hbar(s, x, y, w, h, c):   # 基線方角、資料端 4px 圓角
        r = min(4, w / 2, h / 2); s.add(f'<path d="M{x:.1f} {y:.1f}h{w-r:.1f}a{r} {r} 0 0 1 {r} {r}v{h-2*r:.1f}a{r} {r} 0 0 1 -{r} {r}h-{w-r:.1f}z" fill="{c}"/>')
    def vbar(s, x, y0, w, h, c):
        r = min(4, w / 2, h / 2); s.add(f'<path d="M{x:.1f} {y0:.1f}v-{h-r:.1f}a{r} {r} 0 0 1 {r} -{r}h{w-2*r:.1f}a{r} {r} 0 0 1 {r} {r}v{h-r:.1f}z" fill="{c}"/>')
    def box(s, x, y, w, h, head, lines=(), fill=PALE, stroke=BLUE, size=14):
        s.rect(x, y, w, h, fill, 8, stroke, 1.2); n = len(lines); top = y + h / 2 - n * 9 + 5
        s.text(x + w / 2, top, head, size, 600, anchor="middle")
        for i, l in enumerate(lines): s.text(x + w / 2, top + 19 * (i + 1), l, 12, fill=SUB, anchor="middle")
    def legend(s, x, y, items):
        for c, t in items: s.rect(x, y - 10, 12, 12, c, 3); s.text(x + 18, y, t, 13, fill=SUB); x += 34 + sum(13 if ord(k) > 255 else 7.4 for k in t)
    def save(s, name):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {s.w} {s.h}" width="{s.w}" height="{s.h}" font-family="{FONT}" role="img"><title>{s.title}</title>'
                f'<defs><marker id="a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L8 4L0 8z" fill="{SUB}"/></marker></defs>'
                f'<rect width="{s.w}" height="{s.h}" rx="10" fill="{SURF}"/>')
        open(os.path.join(OUT, name), "w", encoding="utf-8").write(head + "\n" + "\n".join(s.b) + "\n</svg>\n")

def results():
    f = Fig(960, 400, "同一台機器、同一組提示、單一請求", "左:解碼速度,越長越好。右:送出提示到第一個字的時間,越短越好。")
    f.legend(32, 96, [(BLUE, "本引擎"), (ORANGE, "vLLM")])
    f.text(32, 136, "解碼速度 (tok/s)", 14, 600); x0, sc = 150, 260 / 120
    for i, (n, a, b) in enumerate([("greedy", 114, 43.5), ("temperature 1", 113, 41.9)]):
        y = 158 + i * 78; f.text(x0 - 12, y + 26, n, 13, anchor="end")
        f.hbar(x0, y, a * sc, 20, BLUE); f.text(x0 + a * sc + 8, y + 15, a, 13, 600); f.hbar(x0, y + 22, b * sc, 20, ORANGE); f.text(x0 + b * sc + 8, y + 37, b, 13)
    f.line(x0, 150, x0, 290, AXIS)
    f.text(500, 136, "首字時間 (秒)", 14, 600); x0, sc = 590, 290 / 20
    for i, (n, a, b) in enumerate([("2K token", "0.25", "0.40"), ("8K token", "0.87", "1.64"), ("32K token", "3.6", "6.1"), ("98K token", "12.0", "18.9")]):
        y = 158 + i * 56; f.text(x0 - 12, y + 24, n, 13, anchor="end")
        wa, wb = float(a) * sc, float(b) * sc; f.hbar(x0, y, wa, 18, BLUE); f.text(x0 + wa + 8, y + 14, a, 13, 600); f.hbar(x0, y + 20, wb, 18, ORANGE); f.text(x0 + wb + 8, y + 34, b, 13)
    f.line(x0, 150, x0, 372, AXIS); f.save("results.svg")

def budget():
    f = Fig(960, 392, "每產生一步,要從記憶體讀約 2.8 GB", "主模型一次前向 (1 個位置、上下文 2K 以上) 各部分的讀取量,單位 MiB。由引擎的預抓區段表加總而得。")
    rows = [("GDN 層 × 30 (含遞迴狀態)", 1063), ("MoE 專家 (每層 8 個)", 540), ("Hyper-connection", 353), ("QSA 層 × 10 (含選中的 KV)", 293), ("輸出頭 (INT4 粗篩表)", 246), ("共享專家與路由", 144), ("n-gram 投影 (PLE)", 20)]
    x0, sc = 240, 600 / 1100
    for v in (0, 250, 500, 750, 1000): f.line(x0 + v * sc, 90, x0 + v * sc, 350, GRID if v else AXIS); f.text(x0 + v * sc, 370, f"{v:,}", 12, fill=SUB, anchor="middle")
    for i, (n, v) in enumerate(rows): y = 98 + i * 36; f.text(x0 - 12, y + 15, n, 13, anchor="end"); f.hbar(x0, y, v * sc, 22, BLUE); f.text(x0 + v * sc + 8, y + 16, f"{v:,}", 13, 600)
    f.save("budget.svg")

def model():
    f = Fig(960, 470, "Qwen4-35B-A3B 的一次前向", "殘差流有 4 條,每個子層前後都由 hyper-connection (HC) 混合與寫回。")
    f.box(32, 100, 150, 66, "詞嵌入", ["複製成 4 條流"], PLANE, AXIS); f.line(182, 133, 214, 133, SUB, 1.5, arrow=True)
    f.rect(218, 88, 520, 262, SURF, 10, AXIS, 1.2, "6 4"); f.text(234, 112, "× 40 層", 14, 600); f.text(722, 112, "第 1 層之前另外注入 n-gram 特徵 (PLE)", 12, fill=SUB, anchor="end")
    f.box(236, 130, 96, 92, "HC", ["4 → 1 混合"], PLANE, AXIS); f.box(368, 130, 210, 42, "GDN (30 層)", [], PALE, BLUE); f.box(368, 180, 210, 42, "QSA (每 4 層的第 4 層)", [], PALE3, AQUA)
    f.line(332, 163, 364, 153, SUB, 1.5, arrow=True); f.line(332, 188, 364, 199, SUB, 1.5, arrow=True)
    f.text(594, 156, "線性注意力,狀態固定", 12, fill=SUB); f.text(594, 206, "稀疏注意力 + KV cache", 12, fill=SUB)
    f.path("M473 222 V236 H284 V250", arrow=True)
    f.box(236, 254, 96, 80, "HC", ["4 → 1 混合"], PLANE, AXIS); f.box(368, 254, 210, 80, "MoE", ["256 選 8 專家 (NVFP4)", "+ 1 個共享專家"], PALE2, ORANGE); f.line(332, 294, 364, 294, SUB, 1.5, arrow=True)
    f.text(594, 290, "每步只碰約 3% 的專家", 12, fill=SUB); f.text(594, 308, "但選到誰要算完才知道", 12, fill=SUB)
    f.path("M738 219 H760", arrow=True); f.box(764, 180, 164, 80, "HC 混合 → 輸出頭", ["248,320 個候選 token"], PLANE, AXIS)
    f.box(236, 384, 342, 56, "MTP 層 (QSA + MoE)", ["拿最後的隱藏狀態與新 token,猜再下一個 token"], PALE3, AQUA); f.path("M846 260 V412 H582", arrow=True); f.text(836, 402, "推測解碼用的草稿來源", 12, fill=SUB, anchor="end")
    f.save("model.svg")

def tile():
    f = Fig(960, 474, "權重的基本單位:512 bytes 的 tile", "NVFP4 的 tile 是 16 列 × 64 欄。一個 warp 的 32 條 lane 各用一次 16-byte 載入,剛好讀完一塊。")
    x0, y0, cw, rh = 84, 112, 62, 18
    own = {(0, 0): BLUE, (8, 0): BLUE, (0, 4): BLUE, (8, 4): BLUE, (2, 1): ORANGE, (10, 1): ORANGE, (2, 5): ORANGE, (10, 5): ORANGE}
    for r in range(16):
        f.text(x0 - 10, y0 + r * rh + 13, f"列 {r}", 11, fill=SUB, anchor="end")
        for c in range(8): f.rect(x0 + c * cw + 1, y0 + r * rh + 1, cw - 2, rh - 2, own.get((r, c), PLANE), 2)
    for c in range(8): f.text(x0 + c * cw + cw / 2, y0 - 8, f"{8*c}–{8*c+7}", 11, fill=SUB, anchor="middle")
    for (r, c), t in {(0, 0): "x", (8, 0): "y", (0, 4): "z", (8, 4): "w", (2, 1): "x", (10, 1): "y", (2, 5): "z", (10, 5): "w"}.items(): f.text(x0 + c * cw + cw / 2, y0 + r * rh + 13, t, 12, 700, SURF, "middle")
    f.text(x0 + 4 * cw, y0 + 16 * rh + 20, "每格 = 8 個 4-bit 權重 = 一個 32-bit 暫存器", 12, fill=SUB, anchor="middle")
    X = 616; f.rect(X, 116, 14, 14, BLUE, 3); f.text(X + 22, 128, "lane 0 (g = 0, q = 0)", 13, 600); f.rect(X, 142, 14, 14, ORANGE, 3); f.text(X + 22, 154, "lane 9 (g = 2, q = 1)", 13, 600)
    f.text(X, 190, "lane = 4·g + q", 14, mono=True); f.text(X, 214, "g 決定列 (g 與 g+8),q 決定欄", 13, fill=SUB)
    f.text(X, 254, "三種精度共用同一個形狀", 14, 600)
    for i, (a, b) in enumerate([("NVFP4 / INT4", "16 列 × 64 欄"), ("MXFP8 / INT8", "16 列 × 32 欄"), ("BF16", "16 列 × 16 欄")]): f.text(X, 280 + i * 23, a, 13); f.text(X + 140, 280 + i * 23, b, 13, fill=SUB)
    f.text(X, 370, "這也是 tensor core 指令 mma.sync", 13, fill=SUB); f.text(X, 389, "的 A 運算元排列,所以同一份權重", 13, fill=SUB); f.text(X, 408, "解碼 (SIMT) 與批次 (MMA) 都能用。", 13, fill=SUB)
    f.save("tile.svg")

def megakernel():
    f = Fig(960, 330, "用一個常駐 kernel 取代幾百次發射 (示意)", "一步有四百多個階段。階段之間的空檔從發射 kernel 的 2 µs 以上,縮短為全域 barrier 的約 0.7 µs。")
    W = [92, 60, 118, 74, 104]; names = ["HC", "HC", "in_proj", "狀態", "out_proj"]
    f.text(32, 116, "每階段發射一個 kernel", 14, 600); x = 32
    for w, n in zip(W, names): f.rect(x, 130, w, 40, PALE, 4, BLUE); f.text(x + w / 2, 155, n, 12, anchor="middle"); f.rect(x + w + 2, 130, 56, 40, ORANGE, 3); x += w + 60
    f.text(32, 222, "單一 kernel + 裝置端 barrier", 14, 600); x = 32
    for w, n in zip(W, names): f.rect(x, 236, w, 40, PALE, 4, BLUE); f.text(x + w / 2, 261, n, 12, anchor="middle"); f.rect(x + w + 2, 236, 16, 40, ORANGE, 3); x += w + 20
    f.line(x + 8, 256, 772, 256, SUB, 1.5, "4 4"); f.text(x + 100, 246, "省下的時間", 12, fill=SUB)
    f.legend(32, 308, [("#a9cbf5", "計算"), (ORANGE, "階段之間的空檔")]); f.save("megakernel.svg")

def prefetch():
    f = Fig(960, 384, "讓記憶體通道不要停 (示意)", "計算端有短階段、barrier 和等路由結果的空檔。專責的預抓執行緒在這些空檔繼續把後面的權重搬進 L2。")
    def row(y, segs, c, label):
        f.text(32, y + 19, label, 13)
        for a, b in segs: f.rect(150 + a, y, b - a, 28, c, 4)
    f.text(32, 108, "沒有預抓", 14, 600); f.rect(150, 122, 760, 28, PLANE, 4); f.rect(150, 158, 760, 28, PLANE, 4)
    seg = [(0, 170), (212, 262), (300, 352), (392, 560), (616, 760)]; row(122, seg, "#a9cbf5", "計算"); row(158, seg, BLUE, "DRAM 讀取")
    f.text(150 + 588, 177, "空等", 12, fill=SUB, anchor="middle")
    f.text(32, 228, "有預抓", 14, 600); f.rect(150, 242, 760, 28, PLANE, 4); f.rect(150, 278, 760, 28, PLANE, 4)
    row(242, [(0, 140), (176, 214), (246, 286), (320, 458), (506, 624)], "#a9cbf5", "計算"); row(278, [(0, 596)], BLUE, "DRAM 讀取")
    f.line(150 + 624, 234, 150 + 624, 314, SUB, 1.5, "6 4"); f.text(150 + 634, 296, "提早結束", 12, fill=SUB)
    f.text(150, 344, "計算端遇到已在 L2 的權重,讀取速度是 DRAM 的 6–7 倍,每一段都變短。", 13, fill=SUB); f.save("prefetch.svg")

def l2():
    f = Fig(960, 420, "預抓可以領先多遠?實測 L2 的保存能力", "先讀 A,再讀 B MiB 的其他資料,然後重讀 A。縱軸是重讀 A 的頻寬 (GB/s);掉到約 250 表示已被擠回 DRAM。")
    B = [0, 4, 8, 12, 16, 24, 32, 48, 64]; S = [("A = 4 MiB", BLUE, [1456, 1456, 1440, 1456, 1473, 269, 248, 247, 247]), ("A = 8 MiB", ORANGE, [1713, 1680, 1702, 1691, 620, 256, 256, 256, 255]), ("A = 12 MiB", AQUA, [1829, 1812, 1820, 617, 276, 257, 255, 256, 254])]
    x0, y0, w, h = 84, 356, 820, 236; X = lambda b: x0 + b / 64 * w; Y = lambda v: y0 - v / 2000 * h
    for v in (0, 500, 1000, 1500, 2000): f.line(x0, Y(v), x0 + w, Y(v), GRID if v else AXIS); f.text(x0 - 10, Y(v) + 4, f"{v:,}", 12, fill=SUB, anchor="end")
    for b in (0, 8, 16, 24, 32, 48, 64): f.text(X(b), y0 + 20, b, 12, fill=SUB, anchor="middle")
    f.text(x0 + w / 2, y0 + 44, "中間另外讀了多少資料 B (MiB)", 13, fill=SUB, anchor="middle"); f.legend(x0, 96, [(c, n) for n, c, _ in S])
    for n, c, v in S:
        f.path("M" + " L".join(f"{X(b):.1f} {Y(k):.1f}" for b, k in zip(B, v)), c, 2)
        for b, k in zip(B, v): f.add(f'<circle cx="{X(b):.1f}" cy="{Y(k):.1f}" r="4.5" fill="{c}" stroke="{SURF}" stroke-width="2"/>')
    f.line(X(24), Y(2000), X(24), y0, SUB, 1.5, "6 4"); f.text(X(24) + 8, Y(1850), "L2 總容量 24 MiB", 12, fill=SUB); f.save("l2.svg")

def columns():
    f = Fig(960, 360, "一次多算幾個位置,幾乎不用多搬權重", "主模型前向的實測時間 (ms)。稠密權重只從 DRAM 讀一次,就能給 N 個位置用。")
    for k, (t, v, mx) in enumerate([("每一步", [13.9, 15.7, 17.5, 18.9], 20), ("平均每個位置", [13.9, 7.9, 5.8, 4.7], 20)]):
        x0, y0, h = 84 + k * 450, 300, 176; f.text(x0 - 44, 100, t, 14, 600)
        for g in (0, 5, 10, 15, 20): f.line(x0, y0 - g / mx * h, x0 + 360, y0 - g / mx * h, GRID if g else AXIS); f.text(x0 - 10, y0 - g / mx * h + 4, g, 12, fill=SUB, anchor="end")
        for i, a in enumerate(v): x = x0 + 34 + i * 86; f.vbar(x, y0, 24, a / mx * h, BLUE); f.text(x + 12, y0 - a / mx * h - 8, a, 13, 600, anchor="middle"); f.text(x + 12, y0 + 20, f"N = {i+1}", 12, fill=SUB, anchor="middle")
    f.save("columns.svg")

def gdn():
    f = Fig(960, 400, "GDN 狀態延後一步提交,推測失敗也不用回滾", "遞迴狀態一旦更新就回不去。做法是先把更新「掛起」,等下一步知道哪些草稿成立再折入。")
    f.box(32, 100, 250, 74, "步驟 t", ["算 4 個位置:1 個已確定 + 3 個草稿"], PALE, BLUE); f.line(282, 137, 330, 137, SUB, 1.5, arrow=True)
    f.text(334, 104, "掛起的更新 (每個位置一筆)", 13, fill=SUB)
    for i, (n, ok) in enumerate([("確定", 1), ("草稿 1", 1), ("草稿 2", 0), ("草稿 3", 0)]): f.rect(334 + i * 88, 114, 80, 44, PALE3 if ok else SURF, 6, AQUA if ok else AXIS, 1.2, None if ok else "5 4"); f.text(374 + i * 88, 141, n, 13, 600 if ok else 400, INK if ok else SUB, "middle")
    f.text(462, 180, "✓ 驗證後成立", 13, anchor="middle"); f.text(594, 180, "✗ 直接丟棄", 13, fill=SUB, anchor="middle")
    f.box(32, 262, 250, 90, "狀態 S (每層 2 MiB)", ["存的是「上一步之前」的值", "本來就得從 DRAM 讀一次"], PLANE, AXIS)
    f.box(400, 262, 250, 90, "步驟 t + 1", ["① 折入成立的 2 筆,寫回 S", "② 用新的 S 算下 N 個位置"], PALE, BLUE)
    f.line(282, 307, 396, 307, SUB, 1.5, arrow=True); f.path("M418 190 V232 H500 V258", arrow=True)
    f.text(690, 290, "折入與讀取是同一趟:", 13); f.text(690, 311, "S 每步只讀一次、寫一次,", 13); f.text(690, 332, "沒有快照,也沒有重算。", 13); f.save("gdn.svg")

def spec():
    f = Fig(960, 430, "推測解碼的一輪", "驗證採拒絕取樣,輸出的機率分布和一次產生一個 token 相同。")
    f.box(32, 100, 220, 86, "① 主模型", ["輸入 1 個確定 token + k 個草稿", "13.9–18.9 ms"], PALE, BLUE); f.box(296, 100, 220, 86, "② 逐一驗證草稿", ["以 min(1, p/q) 的機率接受", "在 CPU 上做,微秒級"], PLANE, AXIS)
    f.box(560, 100, 368, 86, "③ 第一個被拒的位置", ["改從殘差分布 (p − q)⁺ 重抽一個 token；", "全數接受則從 p 多抽一個,等於白賺"], PLANE, AXIS)
    f.line(252, 143, 292, 143, SUB, 1.5, arrow=True); f.line(516, 143, 556, 143, SUB, 1.5, arrow=True)
    f.box(560, 262, 368, 86, "④ MTP 起草", ["一個草稿約 0.7 ms", "順便替剛成立的位置補上 MTP 的 KV"], PALE3, AQUA); f.line(744, 186, 744, 258, SUB, 1.5, arrow=True)
    f.box(236, 262, 280, 86, "⑤ 值得再猜一個嗎?", ["成立機率 × 每 token 時間", "> 多一個位置的成本 1.7 ms"], PALE2, ORANGE); f.line(560, 305, 520, 305, SUB, 1.5, arrow=True)
    f.path("M376 348 V384 H744 V352", arrow=True); f.text(560, 402, "值得:用草稿接著猜下一個 (最多 3 個)", 12, fill=SUB, anchor="middle"); f.path("M236 305 H142 V190", arrow=True); f.text(130, 250, "不值得", 12, fill=SUB, anchor="end"); f.save("spec.svg")

def lmhead():
    f = Fig(960, 270, "輸出頭:先用 INT4 粗篩,再用 BF16 精算", "24.8 萬列的 BF16 矩陣有約 1 GB,全讀一遍要 4 ms。粗篩只讀四分之一,而且最後的 logits 仍是精確值。")
    f.box(32, 104, 244, 100, "INT4 全表掃描", ["248,320 列,約 246 MiB", "得到近似分數"], PALE, BLUE); f.box(328, 104, 264, 100, "直方圖取候選", ["以最高分為基準分成 256 格", "累計到幾百個候選為止"], PLANE, AXIS); f.box(644, 104, 284, 100, "BF16 原始列精算", ["每位置最多 512 列 × 4 KB", "輸出的 logits 來自原始權重"], PALE3, AQUA)
    f.line(276, 154, 324, 154, SUB, 1.5, arrow=True); f.line(592, 154, 640, 154, SUB, 1.5, arrow=True); f.text(32, 240, "3,000 個位置的測試中,候選全部涵蓋了真正的最大值。", 13, fill=SUB); f.save("lmhead.svg")

def mma():
    f = Fig(960, 250, "不解壓縮,直接用低精度算", "單一 GB10 上 tensor core 的實測峰值 (TMAC/s)。權重越窄,一條指令涵蓋的欄數越多。")
    x0, sc = 250, 580 / 260
    for i, (n, v) in enumerate([("BF16 (m16n8k16)", 62.2), ("MXFP8 (m16n8k32)", 124.3), ("NVFP4 (m16n8k64)", 248.7)]): y = 100 + i * 42; f.text(x0 - 12, y + 16, n, 13, anchor="end"); f.hbar(x0, y, v * sc, 22, BLUE); f.text(x0 + v * sc + 8, y + 16, v, 13, 600)
    f.line(x0, 90, x0, 222, AXIS); f.save("mma.svg")

def scan():
    f = Fig(960, 430, "把 GDN 的時間遞迴改寫成分塊三角系統", "32 個 token 一批。原本第 t 個 token 要等第 t−1 個算完;改寫後只剩 8 × 8 的對角塊需要依序處理。")
    x0, y0, c = 64, 108, 9
    for bi in range(4):
        for bj in range(4):
            x, y = x0 + bj * 8 * c, y0 + bi * 8 * c
            if bj > bi: f.rect(x + 1, y + 1, 8 * c - 2, 8 * c - 2, PLANE, 3)
            elif bj < bi: f.rect(x + 1, y + 1, 8 * c - 2, 8 * c - 2, BLUE, 3)
            else: f.rect(x + 1, y + 1, 8 * c - 2, 8 * c - 2, PLANE, 3); f.path(f"M{x+2} {y+2} V{y+8*c-2} H{x+8*c-2} Z", ORANGE, 1, ORANGE)
    f.text(x0 + 16 * c, y0 + 32 * c + 24, "(I + N) 矩陣,32 × 32", 13, fill=SUB, anchor="middle")
    X = 410; f.text(X, 126, "(I + N) · D = R", 18, 600, mono=True); f.text(X, 154, "D 是 32 個 token 的狀態增量,N 由 K·Kᵀ、β、γ 算出。", 13, fill=SUB)
    f.rect(X, 184, 16, 16, ORANGE, 3); f.text(X + 26, 197, "對角塊:先求 8 × 8 的逆,再乘", 14, 600); f.text(X + 26, 218, "真正依序的部分只剩這裡,可以提前備妥", 13, fill=SUB)
    f.rect(X, 244, 16, 16, BLUE, 3); f.text(X + 26, 257, "非對角塊:一般矩陣乘法", 14, 600); f.text(X + 26, 278, "交給 tensor core", 13, fill=SUB)
    f.rect(X, 304, 16, 16, PLANE, 3, AXIS); f.text(X + 26, 317, "上三角:零,不必算", 14, 600); f.text(X + 26, 338, "未來的 token 不影響過去", 13, fill=SUB)
    f.text(X, 380, "狀態本身也只在每批結束時更新一次:S ← g·S + Σ (衰減) · k · d", 13, fill=SUB); f.save("scan.svg")

def prefill():
    f = Fig(960, 470, "處理 32K token 的提示,3.5 秒花在哪裡", "批次前向各部分的時間 (ms)。沒有單一熱點,另有約 0.3 秒分散在未列出的小項目。")
    rows = [("Hyper-connection", 650), ("專家 gate/up", 500), ("QSA 注意力", 430), ("專家 down", 375), ("GDN in_proj", 328), ("GDN 時間遞迴", 305), ("共享專家與路由", 215), ("out_proj", 205), ("QSA 投影與 KV", 160)]
    x0, sc = 180, 660 / 700
    for v in (0, 200, 400, 600): f.line(x0 + v * sc, 90, x0 + v * sc, 424, GRID if v else AXIS); f.text(x0 + v * sc, 444, v, 12, fill=SUB, anchor="middle")
    for i, (n, v) in enumerate(rows): y = 98 + i * 36; f.text(x0 - 12, y + 16, n, 13, anchor="end"); f.hbar(x0, y, v * sc, 22, BLUE); f.text(x0 + v * sc + 8, y + 16, v, 13, 600)
    f.save("prefill.svg")

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for g in (results, budget, model, tile, megakernel, prefetch, l2, columns, gdn, spec, lmhead, mma, scan, prefill): g()
