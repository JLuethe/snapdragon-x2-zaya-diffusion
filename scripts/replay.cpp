// Compare next-token scores under different batch widths with the same input IDs.
// Build against llama.cpp 2aefca1. No speculative decoding, sampling, or rollback.
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Tokens = std::vector<llama_token>;

static void decode(llama_context * ctx, llama_batch_ext * batch, const Tokens & ids,
                   int first, int count, int pos, bool all) {
    llama_batch_ext_clear(batch);
    for (int j = 0; j < count; ++j) {
        auto row = llama_batch_ext_add_token(batch, 0, ids.at(first+j));
        llama_pos at = pos+j;
        llama_batch_ext_set_pos(batch, row, &at);
        if (all || j == count-1) llama_batch_ext_set_output_logits(batch, row, true);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
        throw std::runtime_error("decode failed");
    }
}

int main(int argc, char **argv) {
    if (argc != 4 || (std::string(argv[3]) != "repack" && std::string(argv[3]) != "plain")) {
        std::cerr << "replay MODEL.gguf CASES.txt repack|plain\n";
        return 2;
    }
    std::ifstream in(argv[2]);
    if (!in) return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = std::string(argv[3]) == "repack";
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto *vocab = llama_model_get_vocab(model);
    int words = llama_vocab_n_tokens(vocab);
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = 2048;
    cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = 4;
    auto *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    auto *batch = llama_batch_ext_init(ctx);
    std::cout.precision(9);
    std::cout << "case,width,position,top_id,second_id,margin,ordinary_id,ordinary_logit,tidar_id,tidar_logit,max_delta\n";
    std::string name;
    int bytes, target, other;
    while (in >> name >> bytes >> target >> other) {
        Tokens tokens(16);
        for (auto &token: tokens) in >> token;
        if (!in || bytes <= 0 || other < 0 || other >= words || in.get() != '\n') return 2;
        std::string text(bytes,' ');
        if (!in.read(text.data(),bytes) || target < 2 || target > 16) return 2;
        if (tokens[target-1] < 0 || tokens[target-1] >= words) return 2;
        Tokens prompt(bytes + 10);
        int n = llama_tokenize(vocab, text.data(), bytes, prompt.data(), prompt.size(), true, true);
        if (n <= 0) return 2;
        llama_memory_clear(llama_get_memory(ctx), true);
        for (int i=0;i<n;i+=2048) decode(ctx, batch, prompt, i, std::min(2048,n-i), i, false);
        std::vector<uint8_t> state(llama_state_seq_get_size(ctx, 0));
        if (llama_state_seq_get_data(ctx,state.data(),state.size(),0) != state.size()) return 3;
        std::vector<std::vector<float>> reference;
        for (int width: {1, 2, 4, 8, 16}) {
            llama_memory_clear(llama_get_memory(ctx), true);
            if (llama_state_seq_set_data(ctx,state.data(),state.size(),0) != state.size()) return 4;
            for (int i=0;i<target-1;i+=width) {
                decode(ctx,batch,tokens,i,width,n+i,true);
                for (int j=0;j<width && i+j<target-1;++j) {
                    const auto *logits = llama_get_logits_ith(ctx,j);
                    if (!logits) return 5;
                    const int k = i+j;
                    if (width == 1) reference.emplace_back(logits,logits+words);
                    float delta = 0;
                    int best=-1,second=-1;
                    for (int v=0;v<words;v++) {
                        if (!std::isfinite(logits[v])) return 6;
                        delta = std::max(delta, std::abs(logits[v]-reference[k][v]));
                        if (best<0 || logits[v]>logits[best]) { second=best; best=v; }
                        else if (second<0 || logits[v]>logits[second]) second=v;
                    }
                    auto ar = tokens.at(target-1);
                    std::cout << name << ',' << width << ',' << k+2 << ',' << best << ',' << second
                              << ',' << logits[best]-logits[second] << ',' << ar << ',' << logits[ar]
                              << ',' << other << ',' << logits[other] << ',' << delta << '\n';
                }
            }
            std::cout.flush();
        }
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
