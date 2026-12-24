// Use the previous CPU embedding fixture only as input. The graph computes
// scaling, normalization and all three projections without intermediate reads.
static void pipeline(bool cpu,const string & ref,bool held) {
    Graph g;
    auto * x=ggml_new_tensor_2d(g.ctx,GGML_TYPE_F32,D,1);
    auto * bias=g.weight("res_scale_in.bias");
    auto * scale=g.weight("res_scale_in.weight");
    auto * norm=g.weight("blk.0.attn_norm.weight");
    auto * scaled=ggml_mul(g.ctx,ggml_add(g.ctx,x,bias),scale);
    auto * weighted=ggml_mul(g.ctx,ggml_rms_norm(g.ctx,scaled,1e-5f),norm);
    auto * activation=cpu?weighted:grid(g.ctx,weighted);
    vector<ggml_tensor *> weights,ys;
    auto * ids=ggml_new_tensor_1d(g.ctx,GGML_TYPE_I32,1024);
    for (char role:string("qkv")) {
        auto * w=g.weight(string("blk.0.attn_")+role+".weight");
        weights.push_back(w);
        if (cpu) ys.push_back(ggml_mul_mat(g.ctx,w,activation));
        else {
            auto * index=ggml_view_1d(g.ctx,ids,w->ne[1],0);
            auto * rows=ggml_get_rows(g.ctx,w,index);
            ys.push_back(ggml_sum_rows(g.ctx,ggml_mul(g.ctx,rows,activation)));
        }
        ggml_build_forward_expand(g.graph,ys.back());
    }
    g.allocate(ys.back());
    for (auto * t:{bias,scale,norm}) g.load(t);
    for (auto * t:weights) g.load(t);
    if (!cpu) {
        vector<int> index(1024);
        for (int i=0;i<1024;++i) index[i]=i;
        ggml_backend_tensor_set(ids,index.data(),0,ggml_nbytes(ids));
    }
    vector<int> seen;
    vector<float> outputs;
    if (held) {
        // Deterministic disjoint sample of 64 vocabulary rows, frozen before dispatch.
        vector<float> data(64*D);
        if (cpu) {
            for (int i=2;i<=17;++i) {
                int width=i==17?1:i==16?9:128;
                vector<int> tokens(width);
                read_file("local/npu/boundary-cpu/"+to_string(i)+"--100000.bin",tokens.data(),width*sizeof(int));
                seen.insert(seen.end(),tokens.begin(),tokens.end());
            }
            auto * table=ggml_get_tensor(header,"token_embd.weight");
            check(table && table->type==GGML_TYPE_Q6_K && table->ne[0]==D && table->ne[1]==262147,"embedding");
            auto offset=gguf_get_data_offset(meta)+gguf_get_tensor_offset(meta,gguf_find_tensor(meta,table->name));
            vector<unsigned char> raw(table->nb[1]);
            int filled=0;
            for (int id=104729;filled<64;id=(id+4093)%262147) {
                if (find(seen.begin(),seen.end(),id)!=seen.end()) continue;
                seen.push_back(id);
                check(!fseek(model,offset+id*raw.size(),SEEK_SET) && fread(raw.data(),1,raw.size(),model)==raw.size(),"row");
                ggml_get_type_traits(table->type)->to_float(raw.data(),data.data()+filled*D,D);
                ++filled;
            }
            save("held-input",data);
        } else read_file(ref+"/held-input.bin",data.data(),data.size()*sizeof(float));
        for (int j=0;j<64;++j) {
            ggml_backend_tensor_set(x,data.data()+j*D,0,D*sizeof(float));
            g.compute();
            for (auto * y:ys) {
                auto result=g.values(y);
                outputs.insert(outputs.end(),result.begin(),result.end());
            }
        }
        save("held",outputs);
        return;
    }
    for (int i=2;i<=17;++i) {
        const int width=i==17?1:i==16?9:128;
        vector<int> tokens(width);
        vector<float> inputs(D*width);
        string path="local/npu/boundary-cpu/"+to_string(i);
        read_file(path+"--100000.bin",tokens.data(),width*sizeof(int));
        read_file(path+"-0.bin",inputs.data(),inputs.size()*sizeof(float));
        for (int j=0;j<width;++j) {
            if (find(seen.begin(),seen.end(),tokens[j])!=seen.end()) continue;
            seen.push_back(tokens[j]);
            ggml_backend_tensor_set(x,inputs.data()+j*D,0,D*sizeof(float));
            g.compute();
            for (auto * y:ys) {
                auto result=g.values(y);
                outputs.insert(outputs.end(),result.begin(),result.end());
            }
        }
    }
    check(seen.size()==16,"fixture changed");
    save("pipeline",outputs);
}

// Exactly representable operands. Compare adjacent and separated cancellation
// and an order reversal without quantized weights or dynamic Q8 input packing.
static void accumulation() {
    Graph g;
    constexpr int n=8, rows=256;
    auto * w=ggml_new_tensor_2d(g.ctx,GGML_TYPE_F16,D,rows);
    auto * x=ggml_new_tensor_2d(g.ctx,GGML_TYPE_F32,D,n);
    auto * y=ggml_mul_mat(g.ctx,w,x);
    g.allocate(y);
    vector<ggml_fp16_t> values(rows*D);
    for (int r=0;r<rows;++r) {
        float step=ldexpf(1.f,-10-r%5);
        for (int j=0;j<D;++j) {
            float v=step;
            switch ((r/5)%4) {
                case 0: v=j==0?1:j==D-1?-1:step; break;
                case 1: v=j==0?1:j==1?-1:step; break;
                case 2: v=j==D-1?1:j==0?-1:step; break;
                case 3: v=j==D-1?1:j==D-2?-1:step; break;
            }
            // The second half has an exact sum between representable half values.
            if (r>=128 && j==20) v=step*0.5f;
            values[r*D+j]=ggml_fp32_to_fp16(v);
        }
    }
    vector<float> ones(n*D,1.f);
    ggml_backend_tensor_set(w,values.data(),0,ggml_nbytes(w));
    ggml_backend_tensor_set(x,ones.data(),0,ggml_nbytes(x));
    g.compute();
    save("accumulation",g.values(y));
}
