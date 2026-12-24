# qwen4-engine

專為 NVIDIA GB10 寫的 Qwen4-35B-A3B（NVFP4）推論引擎。純 CUDA + C++，執行時不依賴 Python、PyTorch 或 cuBLAS。一次服務一個對話，目標是最低延遲。

**想知道怎麼做出來的，請看圖文教學：[如何用 C++ 與 CUDA 做出 Qwen4-35B 極速推論引擎](docs/tutorial.md)**

![解碼與首字時間對照](docs/img/results.svg)

## 建置

需要 GB10（sm_121）、CUDA 13、g++ 13 以上，以及約 65 GB 磁碟空間。

```bash
hf download local-inference-lab/Qwen4-35B-A3B-NVFP4 --local-dir ~/models/qwen4-35b-a3b-nvfp4
make -j4
build/q4convert  ~/models/qwen4-35b-a3b-nvfp4 ~/models/qwen4-35b-a3b-gb10    # 轉成引擎的 tile 佈局，約 20 GB
build/q4lowrank  ~/models/qwen4-35b-a3b-nvfp4 ~/models/qwen4-35b-a3b-gb10    # 選用：草稿用的低秩輸出頭，約 3 分鐘
```

原始 checkpoint 執行時仍會用到（tokenizer、詞嵌入、n-gram 表、輸出頭），不可刪除。放在其他位置時，用 `--ckpt` 與 `--model` 指定。

## 使用

```bash
build/q4 "用一句話說明什麼是黑洞"        # 問一次
build/q4                                  # 多輪對話（/new 開新對話，/exit 離開，Ctrl-C 中斷回答）
build/q4 -f report.txt "摘要這份文件"     # 帶檔案
cat a.log | build/q4 -e off               # 管線輸入，不思考
```

`build/q4 --help` 有全部選項。預設取樣與官方一致（temperature 1.0、top-k 20、top-p 0.95）。

引擎約需 23 GiB 記憶體（32K 上下文）。GB10 的 CPU 與 GPU 共用記憶體，所以啟動時會檢查載入後是否還剩 13 GiB；不足就拒絕啟動並說明原因。

## 效能

同一台機器、同一組提示、單一請求。

| 項目 | 本引擎 | vLLM | 倍數 |
|---|---|---|---|
| 解碼，greedy | 114 tok/s | 43.5 tok/s | 2.6× |
| 解碼，temperature 1 | 113 tok/s | 41.9 tok/s | 2.7× |
| 首字，33–71 token 提示 | 49–61 ms | 63–81 ms | 1.3× |
| 首字，2K token | 0.25 s | 0.40 s | 1.6× |
| 首字，8K token | 0.87 s | 1.64 s | 1.9× |
| 首字，32K token | 3.6 s | 6.1 s | 1.7× |
| 首字，98K token | 12.0 s | 18.9 s | 1.6× |

vLLM 開啟 MTP（1 個草稿）、允許多路並行，經本機 HTTP 量測，沒有另外替單一請求調校。本引擎的解碼速度隨內容變動，約 95–135 tok/s；啟動約 9 秒。

## 正確性

以官方 Hugging Face 實作的 FP32 結果為基準，比較每個 token 的負對數似然（NLL）：

| 路徑 | 本引擎 | HF FP32 |
|---|---|---|
| 逐步解碼，3,000 token | 1.525 | 1.522 |
| 批次前向，2,990 token | 1.530 | 1.524 |

另以藏針測試驗證到 128K token。上表使用的長文沒有收錄；repo 內的 B 組是另一份文字，可以用同樣的方式重跑：

```bash
tests/ref.sh A:4rm B:4 'B:4#2990/3'
```

## 限制

- 一次只處理一個序列，沒有批次服務，也沒有 HTTP 介面。
- 只支援文字，不含視覺；不解析工具呼叫的輸出。
- greedy 的結果不保證每次逐字相同：浮點加總順序隨排程變動，可能翻轉少數專家的選擇。

## 測試與工具

| 指令 | 用途 |
|---|---|
| `tests/ref.sh <組>...` | 對照 HF 參考輸出（由 `tests/ref/hf_ref.py` 產生） |
| `tests/bench.sh <位置> [重複]` | 單步延遲，並核對預抓表與計算端是否一致 |
| `build/t_gen` | 生成速度與草稿接受率 |
| `build/t_pre` | 批次前向的時間分段，以及與逐步路徑的比較 |
| `build/t_head` | 提示結尾三種處理方式的一致性與首字時間 |
| `build/t_det`、`build/t_pdet` | 重跑的重現性（找資料競爭） |
| `tests/vs_vllm.py` | 量測任一 OpenAI 相容端點 |
| `make hw` | 編譯硬體微基準（頻寬、L2、tensor core） |
| `build/q4hold` | 開發用：常駐持有權重，設 `Q4_IPC=<把手檔>` 後 q4 約 0.6 秒啟動 |

環境變數：`Q4_LR=0` 關閉低秩草稿頭；`Q4_PFW=0` 關閉 L2 預抓；`Q4_PARK` 調整等待路由時的提前預抓量（KiB）。

## 授權

本專案的程式碼與文件採用 [Apache License 2.0](LICENSE)。Copyright 2026 wcAmon。

repo 不含模型權重。Qwen4-35B-A3B 與其 NVFP4 量化版由各自的作者以 Apache-2.0 釋出，請見模型頁面。
