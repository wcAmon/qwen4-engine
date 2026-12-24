// 每個 N (同時處理的位置數) 各自一個編譯單元,平行編譯;這裡是它們的共同介面
#pragma once
#include "state.h"
namespace q4 {
struct KernelApi { void (*setup)(const ModelW&, const Glob&, const SeqS&); cudaError_t (*launch)(bool draft, const StepP&, cudaStream_t); size_t smem; };
extern const KernelApi kapi1, kapi2, kapi3, kapi4;
}
