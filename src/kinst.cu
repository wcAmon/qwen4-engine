// 以 -DQN=1..4 各編譯一次
#include "kapi.h"
#include "kern.cuh"
#include <cstdio>
#include <cstdlib>
#define CAT2(a, b) a##b
#define CAT(a, b) CAT2(a, b)
namespace q4 {
static void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { fprintf(stderr, "CUDA 錯誤 (%s, N=%d): %s\n", w, QN, cudaGetErrorString(e)); exit(1); } }
static void setup(const ModelW& m, const Glob& g, const SeqS& s) {
  ck(cudaMemcpyToSymbol(MW, &m, sizeof m), "MW"); ck(cudaMemcpyToSymbol(GB, &g, sizeof g), "GB"); ck(cudaMemcpyToSymbol(SQ, &s, sizeof s), "SQ");
  ck(cudaFuncSetAttribute(main_kernel<QN>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Sm<QN>)), "smem main");
  ck(cudaFuncSetAttribute(draft_kernel<QN>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Sm<QN>)), "smem draft");
}
static cudaError_t launch(bool draft, const StepP& p, cudaStream_t st) {
  if (draft) draft_kernel<QN><<<NSM, NTHR + 32 * NPFW, sizeof(Sm<QN>), st>>>(p); else main_kernel<QN><<<NSM, NTHR + 32 * NPFW, sizeof(Sm<QN>), st>>>(p);
  return cudaGetLastError();
}
extern const KernelApi CAT(kapi, QN) = {setup, launch, sizeof(Sm<QN>)};
}  // namespace q4
