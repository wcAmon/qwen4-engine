# 純 CUDA + C++。make -j 會平行編譯各 N 的 kernel
CUDA ?= /usr/local/cuda
NVCC := $(CUDA)/bin/nvcc
B ?= build
NVF := -O3 -arch=sm_121 -std=c++20 -maxrregcount 72 -Isrc $(XF)
KOBJ := $(B)/k1.o $(B)/k2.o $(B)/k3.o $(B)/k4.o
KDEP := src/kern.cuh src/state.h src/layout.h src/kapi.h src/kinst.cu
all: $(B)/q4 $(B)/q4convert $(B)/t_ref $(B)/t_bench $(B)/t_det $(B)/t_pre $(B)/t_pdet $(B)/t_head $(B)/t_gen $(B)/t_tok $(B)/q4hold $(B)/q4lowrank
$(B):
	mkdir -p $(B)
$(B)/k%.o: $(KDEP) Makefile | $(B)
	$(NVCC) $(NVF) -DQN=$* -c -o $@ src/kinst.cu
$(B)/prefill.o: src/prefill.cu src/engine.h src/kern.cuh src/loader.h src/safetensors.h src/state.h src/layout.h src/kapi.h Makefile | $(B)
	$(NVCC) -O3 -gencode arch=compute_121a,code=sm_121a -std=c++20 -Isrc -Xcompiler -fopenmp $(XF) -c -o $@ src/prefill.cu
$(B)/engine.o: src/engine.cu src/engine.h src/loader.h src/safetensors.h src/state.h src/layout.h src/kapi.h Makefile | $(B)
	$(NVCC) $(NVF) -c -o $@ src/engine.cu
$(B)/q4convert: src/convert.cpp src/layout.h src/safetensors.h | $(B)
	g++ -O3 -march=native -std=c++20 -fopenmp -Wall -Wextra -o $@ src/convert.cpp
$(B)/q4: src/main.cu $(B)/engine.o $(B)/prefill.o $(KOBJ) src/gen.h src/chat.h src/tokenizer.h src/unicode_tables.h
	$(NVCC) $(NVF) -o $@ $< $(B)/engine.o $(B)/prefill.o $(KOBJ) -lgomp
$(B)/t_%: tests/t_%.cu $(B)/engine.o $(B)/prefill.o $(KOBJ)
	$(NVCC) $(NVF) -o $@ $< $(B)/engine.o $(B)/prefill.o $(KOBJ) -lgomp
$(B)/t_gen $(B)/t_head: src/gen.h src/chat.h src/tokenizer.h src/unicode_tables.h
$(B)/t_tok: tests/t_tok.cpp src/chat.h src/tokenizer.h src/unicode_tables.h | $(B)
	g++ -O3 -march=native -std=c++20 -Wall -Wextra -Wno-misleading-indentation -o $@ tests/t_tok.cpp
$(B)/q4hold: tools/q4hold.cu src/loader.h src/engine.h
	$(NVCC) $(NVF) -o $@ $<
$(B)/q4lowrank: tools/q4lowrank.cu $(B)/engine.o $(B)/prefill.o $(KOBJ) src/gen.h src/chat.h src/tokenizer.h src/unicode_tables.h
	$(NVCC) $(NVF) -Xcompiler "-fopenmp -march=native" -o $@ $< $(B)/engine.o $(B)/prefill.o $(KOBJ) -lcublas -lcusolver -lgomp
# 硬體微基準 (docs/tutorial.md 第 1 章)
hw: $(B)/hw_bandwidth $(B)/hw_l2 $(B)/hw_mma
$(B)/hw_%: tools/hw/%.cu | $(B)
	$(NVCC) -O3 -gencode arch=compute_121a,code=sm_121a -std=c++20 -o $@ $<
clean:
	rm -rf $(B)
.PHONY: all hw clean
.SECONDARY:
