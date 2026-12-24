// Replay the long prompt's distinct Q6_K rows as a compact flat HTP0 table.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "gguf.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <vector>
#include <set>
#include <stdexcept>

static void require(bool ok) { if (!ok) throw std::runtime_error("invalid lookup fixture or dispatch"); }

int main(int argc,char ** argv) try {
    require(argc==4);
    ggml_context * header=nullptr;
    auto * meta=gguf_init_from_file(argv[2],{true,&header});
    require(meta && header);
    auto * table=ggml_get_tensor(header,"token_embd.weight");
    require(table && table->type==GGML_TYPE_Q6_K && table->ne[0]==2048);
    const auto offset=gguf_get_data_offset(meta)+gguf_get_tensor_offset(meta,gguf_find_tensor(meta,table->name));
    std::set<int> ids;
    for (int i=2;i<=17;++i) {
        char path[4096];
        snprintf(path,sizeof path,"%s/%d--100000.bin",argv[3],i);
        auto * file=fopen(path,"rb");
        require(file);
        int token;
        while (fread(&token,4,1,file)==1) ids.insert(token);
        fclose(file);
    }
    require(ids.size()==16);
    auto * model=fopen(argv[2],"rb");
    require(model);
    std::vector<unsigned char> raw;
    for (int id:ids) {
        require(id>=0 && id<table->ne[1]);
        const size_t n=table->nb[1], start=raw.size();
        raw.resize(start+n);
        require(!fseek(model,offset+id*n,SEEK_SET) && fread(raw.data()+start,1,n,model)==n);
    }
    fclose(model);
    gguf_free(meta);
    ggml_free(header);
    require(ggml_backend_load(argv[1]));
    auto * dev=ggml_backend_init_by_name("HTP0",nullptr);
    require(dev && !strcmp(ggml_backend_name(dev),"HTP0"));
    for (int width:{1,7,8,16,24,128}) {
        auto * ctx=ggml_init({2u<<20,nullptr,true});
        require(ctx);
        auto * w=ggml_new_tensor_2d(ctx,GGML_TYPE_Q6_K,2048,16);
        auto * input=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,width);
        auto * out=ggml_get_rows(ctx,w,input);
        auto * graph=ggml_new_graph(ctx);
        ggml_build_forward_expand(graph,out);
        auto * buf=ggml_backend_alloc_ctx_tensors(ctx,dev);
        require(buf && ggml_backend_supports_op(dev,out) && ggml_nbytes(w)==raw.size());
        std::vector<int> slots(width);
        for (int i=0;i<width;++i) slots[i]=(i*7+15)%16;
        ggml_backend_tensor_set(w,raw.data(),0,raw.size());
        ggml_backend_tensor_set(input,slots.data(),0,ggml_nbytes(input));
        require(ggml_backend_graph_compute(dev,graph)==GGML_STATUS_SUCCESS);
        std::vector<float> actual(width*2048);
        ggml_backend_tensor_get(out,actual.data(),0,ggml_nbytes(out));
        int changed=0;
        float peak=0;
        for (int i=0;i<width;++i) {
            float expected[2048];
            ggml_get_type_traits(GGML_TYPE_Q6_K)->to_float(raw.data()+slots[i]*w->nb[1],expected,2048);
            for (int j=0;j<2048;++j) {
                float diff=std::abs(expected[j]-actual[i*2048+j]);
                require(std::isfinite(diff));
                changed+=diff!=0;
                peak=std::max(peak,diff);
            }
        }
        printf("width %d changed %d max_abs %.9g\n",width,changed,peak);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_free(dev);
    return 0;
} catch (const std::exception & e) { fprintf(stderr,"%s\n",e.what()); return 1; }
