// 微基準: 頻寬 / ATS / kernel launch / in-kernel barrier
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <chrono>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#define CK(x) do{cudaError_t e=(x); if(e){printf("ERR %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); exit(1);} }while(0)
static double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}

// 每個 thread 讀一條 stride = nthreads*16B 的 16-byte 序列 (SM 內連續)
__global__ void rd16(const uint4* __restrict__ p, size_t n, uint32_t* out){
  size_t tid = (size_t)blockIdx.x*blockDim.x + threadIdx.x, step=(size_t)gridDim.x*blockDim.x;
  uint32_t a=0; 
  for(size_t i=tid;i<n;i+=step){ uint4 v=p[i]; a^=v.x^v.y^v.z^v.w; }
  if(a==0x12345678u) out[0]=a;
}
// 每個 block 連續讀一段 (GEMV 的真實 pattern): chunk = n/blocks
__global__ void rdchunk(const uint4* __restrict__ p, size_t n, uint32_t* out){
  size_t per=n/gridDim.x; const uint4* q=p+per*blockIdx.x; uint32_t a=0;
  for(size_t i=threadIdx.x;i<per;i+=blockDim.x){ uint4 v=q[i]; a^=v.x^v.y^v.z^v.w; }
  if(a==0x12345678u) out[0]=a;
}
__global__ void nop(uint32_t* p){ if(p==nullptr) return; if(threadIdx.x==0&&blockIdx.x==100000) p[0]++; }
// 全 SM barrier: 每 block 一個 thread 做 atomic, 然後 spin
__global__ void barrier_k(volatile uint32_t* ctr, int iters){
  for(int k=0;k<iters;k++){
    if(threadIdx.x==0){
      atomicAdd((uint32_t*)ctr,1u);
      uint32_t tgt=(uint32_t)(k+1)*gridDim.x;
      while(*ctr < tgt); __threadfence();
    }
    __syncthreads();
  }
}
int main(int argc,char**argv){
  cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr,0));
  printf("SMs=%d L2=%.1f MiB pageable=%d hostPT=%d integrated=%d concurrentKernels=%d\n",pr.multiProcessorCount,pr.l2CacheSize/1048576.0,pr.pageableMemoryAccess,pr.pageableMemoryAccessUsesHostPageTables,pr.integrated,pr.concurrentKernels);
  uint32_t* out; CK(cudaMalloc(&out,4096)); CK(cudaMemset(out,0,4096));
  size_t bytes=2ull<<30; int sm=pr.multiProcessorCount;
  auto run=[&](const char*nm,const void*p,size_t by,int mode,int blocks,int thr){
    size_t nn=by/16; double best=1e9;
    for(int r=0;r<4;r++){ cudaDeviceSynchronize(); double t=now();
      if(mode==0) rd16<<<blocks,thr>>>((const uint4*)p,nn,out); else rdchunk<<<blocks,thr>>>((const uint4*)p,nn,out);
      CK(cudaDeviceSynchronize()); double d=now()-t; if(d<best) best=d; }
    printf("%-34s blocks=%4d thr=%4d  %.1f GB/s\n",nm,blocks,thr,by/best/1e9);
  };
  void* d; CK(cudaMalloc(&d,bytes)); CK(cudaMemset(d,1,bytes)); CK(cudaDeviceSynchronize());
  for(int thr: {256,512,1024}) { run("cudaMalloc interleaved",d,bytes,0,sm,thr); run("cudaMalloc interleaved",d,bytes,0,sm*2,thr); }
  for(int thr: {256,512,1024}) { run("cudaMalloc per-block chunk",d,bytes,1,sm,thr); run("cudaMalloc per-block chunk",d,bytes,1,sm*4,thr);}
  // 小矩陣 (16 MiB): 看啟動/尾端效應
  for(size_t mb: {1,4,8,16,32}) { size_t by=mb<<20; double best=1e9; 
    for(int r=0;r<20;r++){ size_t off=((size_t)(r*37)%60)*(32ull<<20); cudaDeviceSynchronize(); double t=now(); rdchunk<<<sm*2,512>>>((const uint4*)((char*)d+off),by/16,out); cudaDeviceSynchronize(); double x=now()-t; if(x<best)best=x;} 
    printf("single %2zu MiB kernel: %.1f us -> %.1f GB/s\n",mb,best*1e6,by/best/1e9);} 
  // launch overhead
  { double t=now(); for(int i=0;i<20000;i++) nop<<<sm,64>>>(out); CK(cudaDeviceSynchronize()); printf("back-to-back nop launch: %.2f us each\n",(now()-t)/20000*1e6);
    double b=1e9; for(int i=0;i<200;i++){ double t0=now(); nop<<<sm,64>>>(out); cudaDeviceSynchronize(); double x=now()-t0; if(x<b)b=x;} printf("launch+sync roundtrip: %.2f us\n",b*1e6); }
  for(int thr: {32,512,1024}){ CK(cudaMemset(out,0,64)); cudaDeviceSynchronize(); double t=now(); barrier_k<<<sm,thr>>>(out,20000); CK(cudaDeviceSynchronize()); printf("in-kernel global barrier (%d blocks x %d thr): %.2f us each\n",sm,thr,(now()-t)/20000*1e6);} 
  CK(cudaFree(d));
  if(argc>1){ int fd=open(argv[1],O_RDONLY); struct stat st; fstat(fd,&st); size_t len=(size_t)st.st_size; if(len>bytes) len=bytes; 
    void* m=mmap(nullptr,len,PROT_READ,MAP_SHARED|MAP_POPULATE,fd,0); if(m==MAP_FAILED){perror("mmap");return 1;}
    madvise(m,len,MADV_HUGEPAGE); uint64_t s=0; for(size_t i=0;i<len;i+=4096) s+=*(volatile uint8_t*)((char*)m+i);
    run("mmap file via ATS interleaved",m,len,0,sm,512); run("mmap file via ATS chunk",m,len,1,sm*2,512); munmap(m,len); close(fd);} 
  { void* m=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); madvise(m,bytes,MADV_HUGEPAGE); memset(m,1,bytes); run("anon THP via ATS interleaved",m,bytes,0,sm,512); run("anon THP via ATS chunk",m,bytes,1,sm*2,512); munmap(m,bytes);} 
  return 0; }
