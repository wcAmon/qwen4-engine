// 開發用權重保持器:把權重留在 GPU 並以 CUDA IPC 匯出,測試程式 (Q4_IPC=<把手檔>) 免重新載入 20 GB。
// 用法: q4hold <ckpt> <gb10> <把手檔>;收到 SIGTERM/SIGINT 即釋放
#include <csignal>
#include <cstring>
#include "../src/engine.h"
#include "../src/loader.h"
using namespace q4;
static volatile sig_atomic_t stop_ = 0;
int main(int c, char** a) {
  if (c < 4) return 1; signal(SIGTERM, [](int) { stop_ = 1; }); signal(SIGINT, [](int) { stop_ = 1; });
  std::string g = a[2], tmp = std::string(a[3]) + ".tmp"; FILE* f = fopen(tmp.c_str(), "wb"); if (!f) { perror(a[3]); return 1; }
  auto put = [&](const char* n, void* p) { IpcRec r{}; strcpy(r.name, n); CK(cudaIpcGetMemHandle(&r.h, p)); fwrite(&r, sizeof r, 1, f); };
  for (const char* n : {"q4.dense", "q4.experts"}) { std::vector<Sec> s; uint64_t t; read_secs(g + "/" + n, s, t); put(n, load_dev(g + "/" + n, t, true)); }
  { SafeTensors st(a[1]); auto& lh = st.get("lm_head.weight"); void* p; CK(cudaMalloc(&p, lh.bytes)); CK(cudaMemcpy(p, lh.data, lh.bytes, cudaMemcpyHostToDevice)); put("lm_head", p); }
  fclose(f); rename(tmp.c_str(), a[3]); fprintf(stderr, "保持器就緒 pid=%d\n", getpid()); while (!stop_) pause(); unlink(a[3]); return 0;
}
