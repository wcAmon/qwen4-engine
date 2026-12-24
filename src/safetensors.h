// 極簡 safetensors 讀取器 (mmap, 唯讀)
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <glob.h>

struct Tensor { std::string dtype; std::vector<int64_t> shape; const uint8_t* data = nullptr; size_t bytes = 0; };

class SafeTensors {
 public:
  explicit SafeTensors(const std::string& dir) {
    glob_t g; std::string pat = dir + "/*.safetensors";
    if (glob(pat.c_str(), 0, nullptr, &g)) { fprintf(stderr, "找不到 safetensors: %s\n", pat.c_str()); exit(1); }
    for (size_t i = 0; i < g.gl_pathc; i++) load(g.gl_pathv[i]);
    globfree(&g);
  }
  const Tensor& get(const std::string& n) const {
    auto it = m_.find(n);
    if (it == m_.end()) { fprintf(stderr, "缺少張量 %s\n", n.c_str()); exit(1); }
    return it->second;
  }
  bool has(const std::string& n) const { return m_.count(n) > 0; }
 private:
  std::unordered_map<std::string, Tensor> m_;
  void load(const char* path) {
    int fd = open(path, O_RDONLY); struct stat st;
    if (fd < 0 || fstat(fd, &st)) { perror(path); exit(1); }
    auto* p = (const uint8_t*)mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) { perror("mmap"); exit(1); }
    uint64_t hl; memcpy(&hl, p, 8);
    if (hl > (uint64_t)st.st_size - 8) { fprintf(stderr, "%s: header 損壞\n", path); exit(1); }
    parse((const char*)p + 8, hl, p + 8 + hl, (size_t)st.st_size - 8 - hl);
  }
  // header 結構固定: {"name":{"dtype":"X","shape":[..],"data_offsets":[a,b]},...}
  void parse(const char* s, size_t n, const uint8_t* base, size_t avail) {
    const char* e = s + n; const char* c = s;
    auto str = [&](void) { std::string r; while (c < e && *c != '"') c++; c++; while (c < e && *c != '"') { if (*c == '\\') c++; r += *c++; } c++; return r; };
    while (c < e && *c != '{') { c++; } c++;
    while (c < e) {
      while (c < e && *c != '"' && *c != '}') c++;
      if (c >= e || *c == '}') break;
      std::string name = str();
      while (*c != '{') c++;
      if (name == "__metadata__") { while (*c != '}') c++; c++; continue; }
      c++; Tensor t; uint64_t a = 0, b = 0;
      while (*c != '}') {
        std::string k = str(); while (*c != ':') c++; c++;
        while (*c == ' ') { c++; }
        if (*c == '"') { std::string v = str(); if (k == "dtype") t.dtype = v; }
        else if (*c == '[') { c++; std::vector<int64_t> v; while (*c != ']') { if (*c >= '0' && *c <= '9') v.push_back(strtoll(c, (char**)&c, 10)); else c++; } c++;
          if (k == "shape") t.shape = v; else if (k == "data_offsets") { a = v[0]; b = v[1]; } }
        while (*c == ',' || *c == ' ') c++;
      }
      c++;
      if (b > avail || a > b) { fprintf(stderr, "%s: 位移超界\n", name.c_str()); exit(1); }
      t.data = base + a; t.bytes = b - a; m_[name] = std::move(t);
    }
  }
};
