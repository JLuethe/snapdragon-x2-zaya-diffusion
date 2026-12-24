// CPU-only test of the pinned Hexagon host packer. Read tiny slices from the GGUF.
#include "gguf.h"
#include "htp-repack.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>
#include <stdexcept>

static float fp(const uint8_t * p) {
    ggml_fp16_t h;
    memcpy(&h,p,sizeof h);
    return ggml_fp16_to_fp32(h);
}
static float half(float x) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(x)); }
static void require(bool ok) { if (!ok) throw std::runtime_error("tile mismatch or invalid fixture"); }

static void check(FILE * file, gguf_context * meta, ggml_context * ctx, const char * name, const float * input) {
    auto * t = ggml_get_tensor(ctx,name);
    require(t && t->ne[0]==2048 && t->ne[1]>=33);
    const bool q4 = t->type==GGML_TYPE_Q4_K, q6 = t->type==GGML_TYPE_Q6_K;
    require(q4 || q6 || t->type==GGML_TYPE_Q8_0);
    const int tile = q4 ? 640 : q6 ? 896 : 1088;
    const size_t stride = t->nb[1];
    const auto base = gguf_get_data_offset(meta)+gguf_get_tensor_offset(meta,gguf_find_tensor(meta,name));
    std::vector<uint8_t> raw(33*stride), grid(2*64*tile,0);
    ggml_tensor slice = *t;
    slice.ne[1]=33;
    slice.ne[2]=1;
    slice.nb[2]=slice.nb[3]=raw.size();
    slice.data=grid.data();
    int rounded=0, count=0;
    double rounding=0, err16=0, err32=0;
    for (int expert : {0, int(t->ne[2]-1)}) {
        for (int row=0; row<33; ++row) {
            size_t offset=base+expert*t->nb[2]+(row==32?t->ne[1]-1:row)*stride;
            require(!fseek(file,offset,SEEK_SET) && fread(raw.data()+row*stride,1,stride,file)==stride);
        }
        std::fill(grid.begin(),grid.end(),0);
        htp_repack_tensor_tiled(&slice,raw.data(),raw.size());
        for (int row=0; row<33; ++row) {
            float reference[2048];
            const auto * data=raw.data()+row*stride;
            ggml_get_type_traits(t->type)->to_float(data,reference,2048);
            const int r=row%32;
            double exact=0, unrounded=0;
            float acc16=0, acc32=0;
            for (int i=0;i<2048;++i) {
                const int j=i%32, k=(i/32)%8;
                auto * packed=grid.data()+(row/32*64+i/32)*tile;
                auto * b=data+(q4?144*(i/256):q6?210*(i/256):34*(i/32));
                const int pos=r*4+j%4;
                const int low=(packed[j/8*128+pos]>>(4*((j/4)%2)))&15;
                float scale, bias=0;
                int code;
                if (q6) {
                    code=low+16*((packed[512+j/16*128+pos]>>(2*((j/4)%4)))&3)-32;
                    int lo=(b[k/4*64+k%2*32+j]>>(4*((k/2)%2)))&15;
                    int hi=(b[128+k/4*32+j]>>(2*(k%4)))&3;
                    require(code==lo+16*hi-32);
                    scale=fp(b+208)*int8_t(b[192+(i%256)/16]);
                    require(half(scale)==fp(packed+768+2*(j/16*32+r)));
                } else if (q4) {
                    code=low;
                    require(code==((b[16+k/2*32+j]>>(4*(k%2)))&15));
                    auto * sc=b+4;
                    scale=fp(b)*(k<4?sc[k]&63:(sc[k+4]&15)+16*(sc[k-4]>>6));
                    bias=-fp(b+2)*(k<4?sc[k+4]&63:(sc[k+4]>>4)+16*(sc[k]>>6));
                    require(half(scale)==fp(packed+512+4*r) && half(bias)==fp(packed+514+4*r));
                } else {
                    code=int8_t(packed[j/4*128+pos]);
                    scale=fp(b);
                    require(code==int8_t(b[j+2]) && scale==fp(packed+1024+2*r));
                }
                require(reference[i]==code*scale+bias);
                float w=code*half(scale)+half(bias);
                rounded+=w!=reference[i];
                ++count;
                unrounded+=double(reference[i])*input[i];
                exact+=double(w)*input[i];
                acc16=half(std::fma(w,input[i],acc16));
                acc32=std::fma(w,input[i],acc32);
            }
            require(std::isfinite(acc16) && std::isfinite(acc32));
            rounding=std::max(rounding,std::abs(exact-unrounded));
            err16=std::max(err16,std::abs(exact-acc16));
            err32=std::max(err32,std::abs(exact-acc32));
        }
        if (t->ne[2]==1) break;
    }
    printf("%s,%d,%d,%.9g,%.9g,%.9g\n",name,count,rounded,rounding,err16,err32);
}

int main(int argc,char ** argv) try {
    require(argc==3);
    ggml_context * ctx=nullptr;
    auto * meta=gguf_init_from_file(argv[1],{true,&ctx});
    auto * file=fopen(argv[1],"rb");
    auto * probe=fopen(argv[2],"rb");
    float input[2048];
    require(meta && file && probe && fread(input,sizeof input,1,probe)==1);
    fclose(probe);
    puts("weight,codes_checked,values_changed,max_dot_shift_from_packing,max_half_acc_error,max_float_acc_error");
    for (const auto * name: {"token_embd.weight","blk.0.attn_q.weight","blk.0.attn_k.weight",
            "blk.0.attn_v.weight","blk.0.ffn_gate_up_exps.weight","blk.0.ffn_down_exps.weight","tidar_output.weight"})
        check(file,meta,ctx,name,input);
    fclose(file);
    gguf_free(meta);
    ggml_free(ctx);
    return 0;
} catch (const std::exception & e) { fprintf(stderr,"%s\n",e.what()); return 1; }
