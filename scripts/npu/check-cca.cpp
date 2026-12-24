// Small CPU test of the actual graph builder. No model file or device backend.
#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>

static ggml_tensor * paired(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    const int64_t n_embd_head=w->ne[0], n_group=w->ne[2], n_qk=x->ne[0];
    const int64_t n_t=x->ne[1]-1, n_seqs=x->ne[2];
#include "cca.inc"
    return nullptr;
}

int main() {
    constexpr int d=128, groups=10, width=d*groups;
    ggml_context * ctx = ggml_init({8u << 20, nullptr, false});
    if (!ctx) return 1;
    auto * x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,width,2);
    auto * w=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,d,d,groups,2);
    auto * b=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,width);
    auto * y=paired(ctx,x,w,b);
    if (!y || y->ne[0]!=width || ggml_nelements(y)!=width) return 2;
    auto * graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,y);
    auto * weights=static_cast<float *>(w->data);
    auto * input=static_cast<float *>(x->data);
    auto * bias=static_cast<float *>(b->data);
    for (int trial=0;trial<4;++trial) {
        // Small dyadic values keep dot products exact even with reassociation.
        for (int i=0;i<2*width;++i) input[i]=((i*11+trial)%23-11)/16.f;
        for (int i=0;i<width;++i) bias[i]=(i%13-6)/32.f;
        for (int i=0;i<2*d*width;++i) weights[i]=((i*7+trial)%19-9)/64.f;
        if (ggml_graph_compute_with_ctx(ctx,graph,1)!=GGML_STATUS_SUCCESS) return 3;
        for (int i=0;i<width;++i) {
            float expected=bias[i];
            for (int tap=0;tap<2;++tap) {
                for (int k=0;k<d;++k) {
                    expected+=weights[(tap*width+i)*d+k]*input[tap*width+(i/d)*d+k];
                }
            }
            if (static_cast<float *>(y->data)[i]!=expected) return 4;
        }
    }
    ggml_free(ctx);
    std::puts("5120 independent CPU convolution outputs matched");
}
