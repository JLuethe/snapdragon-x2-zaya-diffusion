// Check real HTP attention against deterministic synthetic inputs on each side of a microbatch boundary.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static bool probe(ggml_backend_t dev,int width) {
    auto * ctx=ggml_init({2u<<20,nullptr,true});
    if (!ctx) return false;
    constexpr int d=128, cap=256, heads=8;
    auto * q=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,d,width,heads);
    auto * k=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,d,cap,2);
    auto * v=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,d,cap,2);
    auto * mask=ggml_new_tensor_2d(ctx,GGML_TYPE_F16,cap,width);
    auto * out=ggml_flash_attn_ext(ctx,q,k,v,mask,1.f/sqrtf(d),0,0);
    auto * graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,out);
    auto * buf=ggml_backend_alloc_ctx_tensors(ctx,dev);
    if (!buf || !ggml_backend_supports_op(dev,out)) {
        fprintf(stderr,"Unsupported attention width %d\n",width);
        return false;
    }
    std::vector<float> query(d*width*heads), result(query.size()), baseline;
    std::vector<ggml_fp16_t> key(d*cap*2), value(key.size()), visibility(cap*width);
    // One nonzero query coordinate per head gives an analytic score for each visible row.
    for (int h=0;h<heads;++h) for (int t=0;t<width;++t)
        query[(h*width+t)*d+h]=4;
    for (int i=0;i<2*cap*d;++i) {
        key[i]=ggml_fp32_to_fp16((i%31-15)*0.0625f);
        value[i]=ggml_fp32_to_fp16((i%23-11)*0.0625f);
    }
    for (int t=0;t<width;++t) for (int j=0;j<cap;++j)
        visibility[t*cap+j]=ggml_fp32_to_fp16(j<127+t?0:-INFINITY);
    ggml_backend_tensor_set(q,query.data(),0,ggml_nbytes(q));
    ggml_backend_tensor_set(mask,visibility.data(),0,ggml_nbytes(mask));
    double max_error=0;
    for (int trial=0;trial<3;++trial) {
        if (trial==1) {
            // Future positions for row zero, including later valid rows of the same batch.
            for (int h=0;h<2;++h) for (int j=127;j<cap;++j) for (int i=0;i<d;++i) {
                key[(h*cap+j)*d+i]=ggml_fp32_to_fp16(4);
                value[(h*cap+j)*d+i]=ggml_fp32_to_fp16(2);
            }
        }
        if (trial==2) std::fill_n(value.begin(),d,ggml_fp32_to_fp16(8));
        ggml_backend_tensor_set(k,key.data(),0,ggml_nbytes(k));
        ggml_backend_tensor_set(v,value.data(),0,ggml_nbytes(v));
        if (ggml_backend_graph_compute(dev,graph)!=GGML_STATUS_SUCCESS) return false;
        ggml_backend_tensor_get(out,result.data(),0,ggml_nbytes(out));
        if (trial==0) baseline=result;
        if (trial==1 && !std::equal(result.begin(),result.begin()+heads*d,baseline.begin())) return false;
        if (trial==2 && std::abs(result[0]-baseline[0])<0.01) return false;
        for (int t=0;t<width;++t) for (int h=0;h<heads;++h) {
            double sums[d]={}, total=0;
            for (int j=0;j<127+t;++j) {
                int offset=((h/4)*cap+j)*d;
                double p=std::exp(4*ggml_fp16_to_fp32(key[offset+h])/std::sqrt(double(d)));
                total+=p;
                for (int i=0;i<d;++i) sums[i]+=p*ggml_fp16_to_fp32(value[offset+i]);
            }
            for (int i=0;i<d;++i) {
                double err=std::abs(result[(t*heads+h)*d+i]-sums[i]/total);
                if (!std::isfinite(err)) return false;
                max_error=std::max(err,max_error);
            }
        }
    }
    printf("width %d max_abs %.9g masked row invariant, visible control changed\n",width,max_error);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return max_error<=0.005;
}

int main(int argc,char ** argv) {
    if (argc!=2 || !ggml_backend_load(argv[1])) return 2;
    auto * dev=ggml_backend_init_by_name("HTP0",nullptr);
    if (!dev || strcmp(ggml_backend_name(dev),"HTP0")) return 3;
    bool ok=probe(dev,1) && probe(dev,8);
    ggml_backend_free(dev);
    return ok?0:4;
}
