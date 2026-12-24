// L2 汰換策略與 lm_head 存取樣式的頻寬
#include <cuda_runtime.h>
#include <cstdio>
#include <chrono>
#include <algorithm>
#include <vector>
#define DEV __device__ __forceinline__
DEV unsigned ldg(const char* p) { unsigned v; asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
constexpr int R = 16;
__global__ void touch(const char* p, size_t bytes, unsigned* sink) {   // 每 SM 1 warp, 32B/lane
  unsigned r[R], a = 0; const int lane = threadIdx.x & 31; size_t i = blockIdx.x; const size_t n = bytes >> 10;
#pragma unroll
  for (int k = 0; k < R; k++) { r[k] = i < n ? ldg(p + (i << 10) + lane * 32) : 0; i += gridDim.x; }
  while (i < n) {
#pragma unroll
    for (int k = 0; k < R; k++) { a ^= r[k]; r[k] = i < n ? ldg(p + (i << 10) + lane * 32) : 0; i += gridDim.x; }
  }
#pragma unroll
  for (int k = 0; k < R; k++) a ^= r[k];
  if (a == 0x12345678) *sink = a;
}
// 單一 kernel 內計時:先抓 A,再串流 B,再計時讀 A (每 warp 4 個 512B tile 在途)
__global__ void surv(const uint4* A, size_t na, const uint4* B, size_t nb, unsigned* ctr, unsigned long long* out, unsigned* sink) {
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31; const size_t st = (size_t)gridDim.x * (blockDim.x >> 5); uint4 a = {0, 0, 0, 0};
  auto rd = [&](const uint4* p, size_t bytes) { const size_t n = bytes >> 9; for (size_t i = blockIdx.x + (size_t)gridDim.x * w; i < n; i += 4 * st) { uint4 v[4];
#pragma unroll
      for (int j = 0; j < 4; j++) v[j] = i + j * st < n ? p[(i + j * st) * 32 + lane] : a;
#pragma unroll
      for (int j = 0; j < 4; j++) { a.x ^= v[j].x; a.y ^= v[j].y; a.z ^= v[j].z; a.w ^= v[j].w; } } if ((a.x ^ a.y ^ a.z ^ a.w) == 0x12345678) *sink = 1; };
  unsigned tg = 0; auto gb = [&] { __syncthreads(); tg += gridDim.x; if (threadIdx.x == 0) { __threadfence(); atomicAdd(ctr, 1u); while (*(volatile unsigned*)ctr < tg) {} } __syncthreads(); };
  auto now = [&] { unsigned long long v; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v)); return v; };
  gb(); rd(A, na); gb(); if (nb) rd(B, nb); gb(); const unsigned long long t0 = now(); rd(A, na); gb(); if (blockIdx.x == 0 && threadIdx.x == 0) *out = now() - t0;
}
// lm_head 樣式:[kt32][g][512] 每 warp 一個 g,4 tiles 在途
template <int MODE> __global__ void lm(const uint4* p, int G, unsigned* sink) {
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31; uint4 a = {0, 0, 0, 0}; const int st = gridDim.x * (blockDim.x >> 5);
  for (int g = blockIdx.x + gridDim.x * w; g < G; g += st) for (int b = 0; b < 8; b++) { uint4 v[4];
#pragma unroll
      for (int j = 0; j < 4; j++) { const size_t kt = b * 4 + j; const int blk = g / st, bs = min(st, G - blk * st); const size_t o = MODE == 0 ? kt * G + g : MODE == 1 ? (size_t)g * 32 + kt : (size_t)blk * st * 32 + kt * bs + (g - blk * st); v[j] = p[o * 32 + lane]; }
#pragma unroll
      for (int j = 0; j < 4; j++) { a.x ^= v[j].x; a.y ^= v[j].y; a.z ^= v[j].z; a.w ^= v[j].w; } }
  if ((a.x ^ a.y ^ a.z ^ a.w) == 0x12345678) *sink = 1;
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <class F> double med(F f, int n = 9) { std::vector<double> v; for (int i = 0; i < n; i++) v.push_back(f()); std::sort(v.begin(), v.end()); return v[n / 2]; }
int main() {
  const size_t B = 1ull << 30; char* p; unsigned *s, *ctr; unsigned long long* out; cudaMalloc(&p, B); cudaMalloc(&s, 4); cudaMalloc(&ctr, 4); cudaMallocHost(&out, 8); cudaMemset(p, 1, B); cudaDeviceSynchronize();
  int salt = 0;
  auto sv = [&](size_t a, size_t b) { return med([&] { salt = (salt + 1) % 6; cudaMemset(ctr, 0, 4); surv<<<48, 768>>>((uint4*)(p + ((size_t)salt * 128 << 20)), a, (uint4*)(p + ((size_t)salt * 128 << 20) + (32 << 20)), b, ctr, out, s); cudaDeviceSynchronize(); return *out * 1e-9; }); };
  for (size_t a : {4, 8, 12}) { printf("A=%2zu MiB 存活:", a); for (size_t b : {0, 4, 8, 12, 16, 24, 32, 48, 64}) printf("  B=%zu:%.0f", b, (a << 20) / sv(a << 20, b << 20) / 1e9); printf(" GB/s\n"); }
  auto t = [&](auto f) { cudaDeviceSynchronize(); double a = now(); f(); cudaDeviceSynchronize(); return now() - a; };
  const double lb = 15520.0 * 32 * 512;
  printf("lm [kt][g]: %.0f us (%.0f GB/s)\n", 1e6 * med([&] { return t([&] { lm<0><<<48, 768>>>((uint4*)p, 15520, s); }); }), lb / med([&] { return t([&] { lm<0><<<48, 768>>>((uint4*)p, 15520, s); }); }) / 1e9);
  printf("lm [g][kt]: %.0f us (%.0f GB/s)\n", 1e6 * med([&] { return t([&] { lm<1><<<48, 768>>>((uint4*)p, 15520, s); }); }), lb / med([&] { return t([&] { lm<1><<<48, 768>>>((uint4*)p, 15520, s); }); }) / 1e9);
  printf("lm [blk][kt][g]: %.0f us (%.0f GB/s)\n", 1e6 * med([&] { return t([&] { lm<2><<<48, 768>>>((uint4*)p, 15520, s); }); }), lb / med([&] { return t([&] { lm<2><<<48, 768>>>((uint4*)p, 15520, s); }); }) / 1e9);
  printf("touch 1 warp/SM: %.0f us\n", 1e6 * med([&] { return t([&] { touch<<<48, 32>>>(p, (size_t)lb, s); }); }));
}
