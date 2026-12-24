// Isolated layer-zero replay. The CPU reference runs in a different process.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;
constexpr int D=2048;
static void check(bool ok,const string & msg) { if (!ok) throw runtime_error(msg); }
static string outdir;
static ggml_context * header;
static gguf_context * meta;
static FILE * model;
static ggml_backend_t dev;
static void read_file(string path,void * dest,size_t size) {
    FILE * f=fopen(path.c_str(),"rb");
    check(f && fread(dest,1,size,f)==size && fgetc(f)==EOF,path);
    fclose(f);
}
static void save(string name,const vector<float> & data) {
    for (auto v:data) check(isfinite(v),"non-finite "+name);
    FILE * f=fopen((outdir+"/"+name+".bin").c_str(),"wbx");
    check(f && fwrite(data.data(),sizeof(float),data.size(),f)==data.size(),name);
    check(fclose(f)==0,name);
}
struct Graph {
    ggml_context * ctx=ggml_init({4u<<20,nullptr,true});
    ggml_backend_buffer_t buf=nullptr;
    ggml_cgraph * graph=ggml_new_graph(ctx);
    ~Graph() {
        if (buf) ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_tensor * weight(const string & name) {
        auto * t=ggml_get_tensor(header,name.c_str());
        check(t && t->ne[0]==D && t->ne[2]==1 && t->ne[3]==1,name);
        return ggml_set_name(ggml_dup_tensor(ctx,t),name.c_str());
    }
    void load(ggml_tensor * t,bool reference=false) {
        auto idx=gguf_find_tensor(meta,t->name);
        check(idx>=0,t->name);
        auto off=gguf_get_data_offset(meta)+gguf_get_tensor_offset(meta,idx);
        vector<unsigned char> w(ggml_nbytes(t));
        check(!fseek(model,off,SEEK_SET) && fread(w.data(),1,w.size(),model)==w.size(),t->name);
        ggml_backend_tensor_set(t,w.data(),0,w.size());
        if (reference) {
            vector<float> decoded(ggml_nelements(t));
            if (t->type==GGML_TYPE_F32) memcpy(decoded.data(),w.data(),w.size());
            else ggml_get_type_traits(t->type)->to_float(w.data(),decoded.data(),decoded.size());
            save(t->name,decoded);
        }
    }
    void allocate(ggml_tensor * end) {
        ggml_build_forward_expand(graph,end);
        buf=ggml_backend_alloc_ctx_tensors(ctx,dev);
        check(buf,"allocation");
        for (int i=0;i<ggml_graph_n_nodes(graph);++i) {
            auto * node=ggml_graph_node(graph,i);
            check(ggml_backend_supports_op(dev,node),string("unsupported ")+ggml_op_desc(node));
        }
    }
    void compute() {
        check(ggml_backend_graph_compute(dev,graph)==GGML_STATUS_SUCCESS,"dispatch");
    }
    vector<float> values(ggml_tensor * t) {
        vector<float> v(ggml_nelements(t));
        if (t->type==GGML_TYPE_F32) ggml_backend_tensor_get(t,v.data(),0,ggml_nbytes(t));
        else {
            check(t->type==GGML_TYPE_F16,"unexpected type");
            vector<ggml_fp16_t> h(v.size());
            ggml_backend_tensor_get(t,h.data(),0,ggml_nbytes(t));
            ggml_fp16_to_fp32_row(h.data(),v.data(),v.size());
        }
        return v;
    }
};
static void scale(int n,bool cpu,bool half) {
    Graph g;
    auto * x=ggml_new_tensor_2d(g.ctx,half?GGML_TYPE_F16:GGML_TYPE_F32,D,n);
    auto * bias=g.weight("res_scale_in.bias");
    auto * mult=g.weight("res_scale_in.weight");
    auto * norm=g.weight("blk.0.attn_norm.weight");
    auto * a=ggml_add(g.ctx,x,bias);
    auto * b=ggml_mul(g.ctx,a,mult);
    auto * c=ggml_rms_norm(g.ctx,b,1e-5f);
    auto * d=ggml_mul(g.ctx,c,norm);
    for (auto * t:{a,b,c,d}) ggml_set_output(t);
    g.allocate(d);
    for (auto * t:{bias,mult,norm}) g.load(t,cpu && n==1 && !half);
    vector<float> input(D*n);
    read_file("local/npu/boundary-cpu/17-0.bin",input.data(),D*sizeof(float));
    for (int i=1;i<n;++i) copy_n(input.data(),D,input.data()+D*i);
    if (half) {
        vector<ggml_fp16_t> h(input.size());
        ggml_fp32_to_fp16_row(input.data(),h.data(),input.size());
        ggml_backend_tensor_set(x,h.data(),0,ggml_nbytes(x));
    } else ggml_backend_tensor_set(x,input.data(),0,ggml_nbytes(x));
    g.compute();
    string prefix=string(half?"half":"full")+to_string(n)+"-";
    for (auto item:{pair{"add",a},pair{"scale",b},pair{"rms",c},pair{"norm",d}})
        save(prefix+item.first,g.values(item.second));
}
static void project(char role,int n,bool cpu,const string & ref) {
    Graph g;
    auto * w=g.weight(string("blk.0.attn_")+role+".weight");
    auto * x=ggml_new_tensor_2d(g.ctx,GGML_TYPE_F32,D,n);
    auto * y=ggml_mul_mat(g.ctx,w,x);
    g.allocate(y);
    g.load(w,cpu && n==1);
    vector<float> input(D*n);
    read_file(ref+"/full"+to_string(n)+"-norm.bin",input.data(),input.size()*sizeof(float));
    ggml_backend_tensor_set(x,input.data(),0,ggml_nbytes(x));
    g.compute();
    save(string(1,role)+to_string(n),g.values(y));
}
// Precision path for one decode row. Flat blocks retain the GGUF scales.
// F32 row products and device reductions bypass dynamic activation quantization.
// Reconstruct the Q8_K activation grid in F32, using eight 256-value groups.
// The sign of the largest coordinate cancels when dequantizing symmetric codes.
// Adding and then removing 1.5*2^23 rounds small F32 codes to integer spacing.
static ggml_tensor * grid(ggml_context * ctx,ggml_tensor * x) {
    auto * blocks=ggml_reshape_2d(ctx,x,256,D/256);
    auto * magnitude=ggml_abs(ctx,blocks);
    auto * ids=ggml_reshape_2d(ctx,ggml_argmax(ctx,magnitude),1,D/256);
    auto * peaks=ggml_get_rows(ctx,ggml_reshape_3d(ctx,magnitude,1,256,D/256),ids);
    auto * safe=ggml_clamp(ctx,ggml_reshape_2d(ctx,peaks,1,D/256),1e-20f,1e20f);
    auto * units=ggml_scale(ctx,ggml_div(ctx,blocks,safe),127.f);
    auto * rounded=ggml_scale_bias(ctx,ggml_scale_bias(ctx,units,1,12582912.f),1,-12582912.f);
    return ggml_reshape_2d(ctx,ggml_mul(ctx,rounded,ggml_scale(ctx,safe,1.f/127)),D,1);
}
static void precise(char role,const string & ref,bool match) {
    Graph g;
    auto * w=g.weight(string("blk.0.attn_")+role+".weight");
    auto * idx=ggml_new_tensor_1d(g.ctx,GGML_TYPE_I32,w->ne[1]);
    auto * x=ggml_new_tensor_2d(g.ctx,GGML_TYPE_F32,D,1);
    auto * decoded=ggml_get_rows(g.ctx,w,idx);
    auto * activation=match?grid(g.ctx,x):x;
    auto * y=ggml_sum_rows(g.ctx,ggml_mul(g.ctx,decoded,activation));
    g.allocate(y);
    g.load(w);
    vector<int32_t> ids(w->ne[1]);
    for (int i=0;i<w->ne[1];++i) ids[i]=i;
    vector<float> input(D);
    read_file(ref+"/full1-norm.bin",input.data(),D*sizeof(float));
    ggml_backend_tensor_set(idx,ids.data(),0,ggml_nbytes(idx));
    ggml_backend_tensor_set(x,input.data(),0,ggml_nbytes(x));
    g.compute();
    if (match) save(string("grid-")+role,g.values(activation));
    save(string("precise-")+role,g.values(y));
}
#include "layer0-extra.inc"
int main(int argc,char ** argv) try {
    check(argc==6,"mode plugin model output reference");
    string mode=argv[1];
    bool cpu=mode=="cpu";
    outdir=argv[4];
    meta=gguf_init_from_file(argv[3],{true,&header});
    model=fopen(argv[3],"rb");
    check(meta && header && model,"model");
    if (cpu) dev=ggml_backend_cpu_init();
    else {
        check(ggml_backend_load(argv[2]),"plugin");
        dev=ggml_backend_init_by_name("HTP0",nullptr);
        check(dev && !strcmp(ggml_backend_name(dev),"HTP0"),"device");
    }
    if (mode=="pipeline" || mode=="held") pipeline(false,argv[5],mode=="held");
    else if (mode=="sum-hmx" || mode=="sum-hvx") accumulation();
    else if (mode=="precise" || mode=="match") {
        for (char role:string("qkv")) precise(role,argv[5],mode=="match");
    } else {
        for (int n:{1,8,16}) {
            scale(n,cpu,false);
            if (!cpu) scale(n,false,true);
            for (char role:string("qkv")) project(role,n,cpu,argv[5]);
        }
    }
    if (cpu) { pipeline(true,argv[5],false); pipeline(true,argv[5],true); }
    ggml_backend_free(dev);
    ggml_free(header);
    gguf_free(meta);
    fclose(model);
    puts("layer-zero replay complete");
    return 0;
} catch (const exception & e) { fprintf(stderr,"replay stopped: %s\n",e.what()); return 1; }
