// Metadata-only harness for the private host build. No device or weight payloads.
#include "ggml.h"
#include "gguf.h"
#include "ggml-impl.h"
#include "htp-repack.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using ggml_backend_buffer_type_local = void *;
constexpr int opt_rt_repack = 1;
static size_t opt_mbuf_static;
static bool ggml_hexagon_tensor_is_tiled(const ggml_tensor * t) {
    return (uintptr_t(t->extra) & HTP_TENSOR_TILED) != 0;
}
static bool ggml_backend_buft_is_host(void *) { return false; }
#define ggml_backend_buffer_type_t ggml_backend_buffer_type_local
#define ggml_backend_buft_get_alloc_size ggml_backend_hexagon_buffer_type_get_alloc_size
#define ggml_backend_buft_get_alignment ggml_backend_hexagon_buffer_type_get_alignment
#include "planner.inc"

int main(int argc,char ** argv) {
    if (argc!=3) return 2;
    opt_mbuf_static=std::stoul(argv[2])<<20;
    ggml_context * header=nullptr;
    auto * meta=gguf_init_from_file(argv[1],{true,&header});
    if (!meta || !header) return 3;
    std::vector<ggml_tensor *> weights;
    std::string name;
    int selected=0;
    while (std::getline(std::cin,name)) {
        auto * w=ggml_get_tensor(header,name.c_str());
        if (!w || w->data || w->extra) return 4;
        weights.push_back(w);
        ggml_tensor node{};
        node.op=GGML_OP_MUL_MAT;
        node.src[0]=w;
        if (zaya_qkv(&node)) {
            std::cout<<name<<'\n';
            ++selected;
        }
        node.op=GGML_OP_MUL_MAT_ID;
        if (zaya_qkv(&node)) return 5;
    }
    if (weights.size()!=size_t(gguf_get_n_tensors(meta))) return 6;
    std::cout<<selected;
    for (auto & item:ggml_backend_hexagon_alloc_buffer_n_plan(nullptr,weights.data(),weights.size())) {
        // DMA64 rounds up to 2 MiB after the 4 KiB guard page.
        std::cout<<" "<<hex_round_up(hex_round_up(item.size,4096)+4096,2<<20);
    }
    std::cout<<std::endl;
    gguf_free(meta);
    ggml_free(header);
}
