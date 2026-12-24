// 權重檔讀取:區段表、多執行緒 pread -> pinned 暫存 -> device
#pragma once
#include <atomic>
#include <chrono>
#include <string>
#include <thread>
#include <vector>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>
#include "layout.h"
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA 錯誤 %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
namespace q4 {
inline double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
inline void read_secs(const std::string& path, std::vector<Sec>& secs, uint64_t& total) {
  int fd = open(path.c_str(), O_RDONLY); if (fd < 0) { perror(path.c_str()); exit(1); }
  Hdr h; if (pread(fd, &h, sizeof h, 0) != (ssize_t)sizeof h || memcmp(h.magic, "Q4GB10", 7) || h.version != FILE_VERSION) { fprintf(stderr, "%s 版本不符,請重跑 q4convert\n", path.c_str()); exit(1); }
  secs.resize(h.nsec); if (pread(fd, secs.data(), h.nsec * sizeof(Sec), sizeof h) != (ssize_t)(h.nsec * sizeof(Sec))) { perror("讀取區段表"); exit(1); } total = h.total; close(fd);
}
inline uint8_t* load_dev(const std::string& path, uint64_t total, bool verbose) {
  int fd = open(path.c_str(), O_RDONLY); if (fd < 0) { perror(path.c_str()); exit(1); } void* dv; CK(cudaMalloc(&dv, total)); auto* d = (uint8_t*)dv;
  constexpr size_t CH = 32u << 20; std::atomic<size_t> next{0}; std::vector<std::thread> th; double t0 = now();
  for (int i = 0; i < 6; i++) th.emplace_back([&] {
    void* b; CK(cudaMallocHost(&b, CH)); cudaStream_t s; CK(cudaStreamCreate(&s));
    for (;;) { size_t o = next.fetch_add(CH); if (o >= total) break; size_t n = std::min(CH, (size_t)total - o), g = 0;
      while (g < n) { ssize_t r = pread(fd, (char*)b + g, n - g, o + g); if (r <= 0) { perror("pread"); exit(1); } g += r; }
      CK(cudaMemcpyAsync(d + o, b, n, cudaMemcpyHostToDevice, s)); CK(cudaStreamSynchronize(s)); }
    CK(cudaStreamDestroy(s)); CK(cudaFreeHost(b)); });
  for (auto& t : th) t.join();
  if (verbose) fprintf(stderr, "載入 %s: %.2f GiB, %.1f s\n", path.c_str(), total / 1073741824.0, now() - t0);
  close(fd); return d;
}
}  // namespace q4
