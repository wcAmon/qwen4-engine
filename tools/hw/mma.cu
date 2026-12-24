// 各種 MMA 的峰值吞吐 (每 SM 每 cycle 的 MAC 數);24 warps/SM,運算元在暫存器
#include <cuda_runtime.h>
#include <cstdio>
#define DEV __device__ __forceinline__
template <int M> DEV void mma(float* d, const unsigned* a, const unsigned* b) {
  if constexpr (M == 0) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  if constexpr (M == 1) asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  if constexpr (M == 2) { int* e = (int*)d; asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+r"(e[0]), "+r"(e[1]), "+r"(e[2]), "+r"(e[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])); }
  if constexpr (M == 3) asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0x7f7f7f7fu), "r"(0x7f7f7f7fu));
  if constexpr (M == 4) asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0x38383838u), "r"(0x38383838u));
}
template <int M> __global__ void bench(int it, unsigned* sink) {
  float d[8][4]; unsigned a[4] = {threadIdx.x, threadIdx.x * 3, 0x3f803f80u, 0x40004000u}, b[2] = {0x3f003f00u, threadIdx.x}; for (auto& x : d) for (auto& y : x) y = 0;
  for (int i = 0; i < it; i++) {
#pragma unroll
    for (int k = 0; k < 8; k++) mma<M>(d[k], a, b); }
  float s = 0; for (auto& x : d) for (auto& y : x) s += y; if (s == 1234.5f) *sink = 1;
}
template <int M> void run(const char* nm, double mac) {
  unsigned* s; cudaMalloc(&s, 4); const int it = 4000; cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1); bench<M><<<48, 768>>>(it, s); cudaDeviceSynchronize(); float best = 1e9; for (int r = 0; r < 3; r++) { cudaEventRecord(e0); bench<M><<<48, 768>>>(it, s); cudaEventRecord(e1); cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms, e0, e1); best = ms < best ? ms : best; }
  const double tot = 48.0 * 24 * it * 8 * mac; printf("%-34s %7.1f TMAC/s  (~%5.0f MAC/clk/SM @2.4GHz)  %6.1f 兆 mma/s\n", nm, tot / best / 1e9, tot / (best * 1e-3) / 48 / 2.4e9, tot / mac / best / 1e9);
}
int main() { run<0>("BF16 m16n8k16", 2048); run<1>("FP8 e4m3 m16n8k32", 4096); run<2>("INT8 m16n8k32", 4096); run<3>("MXFP8 block_scale m16n8k32", 4096); run<4>("NVFP4 block_scale m16n8k64", 8192); }
