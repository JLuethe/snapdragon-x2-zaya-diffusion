// Direct HTP0 functional fixture. No scheduler or CPU backend.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>
#include "chain.inc"

int main(int argc, char ** argv) {
    if (argc != 2 || !ggml_backend_load(argv[1])) return 2;
    auto * dev = ggml_backend_init_by_name("HTP0", nullptr);
    if (!dev || std::strcmp(ggml_backend_name(dev), "HTP0")) return 3;
    auto * ctx = ggml_init({4u << 20, nullptr, true});
    if (!ctx) return 4;
    constexpr int d = 256, vocab = 512, n = 7;
    auto matrix = [&]() { return ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d, vocab); };
    auto * w = matrix(), * m1 = matrix(), * m2 = matrix();
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, n);
    auto * seed = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    auto * base = ggml_mul_mat(ctx, w, x);
    auto * draft = llm_build_tidar_markov_chain(ctx, base, m1, m2, seed, 1, n);
    auto * target = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
    auto * scores = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 8);
    auto * experts = ggml_argmax(ctx, scores);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, experts);
    // Every position after the first mismatch contributes one to the rejected suffix.
    auto prefix = [&](ggml_tensor * ids) {
        auto fp = [&](ggml_tensor * t) { return ggml_cast(ctx, ggml_reshape_1d(ctx,t,n), GGML_TYPE_F32); };
        auto * delta = ggml_sub(ctx, fp(ids), fp(target));
        auto * rejected = ggml_step(ctx, ggml_cumsum(ctx, ggml_sqr(ctx, delta)));
        auto * count = ggml_scale_bias(ctx, ggml_sum_rows(ctx, rejected), -1, n);
        ggml_build_forward_expand(graph, count);
        return count;
    };
    auto * count = prefix(draft);
    auto * high = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
    auto * high_count = prefix(high);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
    if (!buf) return 5;
    int status = [&]() {
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto * t = ggml_graph_node(graph,i);
            if (!ggml_backend_supports_op(dev,t)) {
                std::fprintf(stderr,"Unsupported %d %s\n",i,ggml_op_desc(t));
                return 6;
            }
        }
        std::vector<ggml_fp16_t> a(d*vocab), b(d*vocab), c(d*vocab);
        float hidden[n*d] = {}, routes[8*16];
        for (int i = 0; i < n; ++i) {
            hidden[i*d+i] = 1;
            a[(3+i)*d+i] = ggml_fp32_to_fp16(4);
            a[(19+i)*d+i] = ggml_fp32_to_fp16(5);
            b[(2+i)*d+i] = ggml_fp32_to_fp16(1);
            c[(3+i)*d+i] = ggml_fp32_to_fp16(2);
        }
        std::fill_n(routes,128,-5.f);
        for (int i = 0; i < 8; ++i) {
            routes[i*16+i] = -1;
            routes[i*16+15] = i%2 ? -1 : -2;
        }
        int32_t first = 2;
        ggml_backend_tensor_set(seed,&first,0,sizeof first);
        ggml_backend_tensor_set(scores,routes,0,sizeof routes);
        ggml_backend_tensor_set(x,hidden,0,sizeof hidden);
        ggml_backend_tensor_set(w,a.data(),0,ggml_nbytes(w));
        ggml_backend_tensor_set(m1,b.data(),0,ggml_nbytes(m1));
        ggml_backend_tensor_set(m2,c.data(),0,ggml_nbytes(m2));
        for (int k = 0; k <= n; ++k) {
            int32_t ref[n], other[n], ids[n], ix[8];
            for (int i = 0; i < n; ++i) {
                ref[i] = 3+i;
                other[i] = i == k ? 236743 : ref[i];
            }
            if (k < n) ref[k] = 236744;
            ggml_backend_tensor_set(target,ref,0,sizeof ref);
            ggml_backend_tensor_set(high,other,0,sizeof other);
            if (ggml_backend_graph_compute(dev,graph) != GGML_STATUS_SUCCESS) return 7;
            float got, big;
            ggml_backend_tensor_get(count,&got,0,sizeof got);
            ggml_backend_tensor_get(high_count,&big,0,sizeof big);
            ggml_backend_tensor_get(draft,ids,0,sizeof ids);
            ggml_backend_tensor_get(experts,ix,0,sizeof ix);
            for (int i = 0; i < n; ++i) if (ids[i] != 3+i) {
                std::fprintf(stderr,"draft step %d got %d\n",i,ids[i]); return 8;
            }
            for (int i = 0; i < 8; ++i) if (ix[i] != i) {
                std::fprintf(stderr,"route row %d got %d\n",i,ix[i]); return 9;
            }
            if (got != k || big != k) {
                std::fprintf(stderr,"prefix %d got %g high %g\n",k,got,big); return 10;
            }
        }
        std::printf("matched 8 boundaries, %d nodes, %zu bytes\n",ggml_graph_n_nodes(graph),ggml_backend_buffer_get_size(buf));
        return 0;
    }();
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(dev);
    return status;
}
