// Keep the tied output projection tiled. Only the input lookup reads original Q6_K blocks.
static void zaya_flat_lookup(ggml_backend_sched_t sched, ggml_cgraph * graph) {
    const char * offset = getenv("ZAYA_FLAT_OFFSET");
    if (!offset) return;
    for (int i=0;i<graph->n_nodes;++i) {
        auto * op=graph->nodes[i];
        if (op->op!=GGML_OP_GET_ROWS || strcmp(op->src[0]->name,"token_embd.weight")) continue;
        auto * original=op->src[0];
        GGML_ASSERT(original->type==GGML_TYPE_Q6_K && original->ne[0]==2048 && original->ne[1]==262147);
        if (!sched->zaya_table) {
            auto * dev=sched->backends[0];
            GGML_ASSERT(strcmp(ggml_backend_name(dev),"HTP0")==0);
            sched->zaya_ctx=ggml_init({1u<<20,nullptr,true});
            GGML_ASSERT(sched->zaya_ctx);
            auto * table=ggml_new_tensor_2d(sched->zaya_ctx,GGML_TYPE_Q6_K,2048,262147);
            ggml_set_name(table,"zaya_flat_embedding");
            sched->zaya_buf=ggml_backend_alloc_ctx_tensors(sched->zaya_ctx,dev);
            GGML_ASSERT(sched->zaya_buf);
            ggml_backend_buffer_set_usage(sched->zaya_buf,GGML_BACKEND_BUFFER_USAGE_COMPUTE);
            FILE * file=fopen(getenv("ZAYA_FLAT_MODEL"),"rb");
            GGML_ASSERT(file && fseek(file,strtol(offset,nullptr,10),SEEK_SET)==0);
            std::vector<unsigned char> chunk(1680*512);
            for (size_t off=0;off<ggml_nbytes(table);off+=chunk.size()) {
                const size_t len=std::min(chunk.size(),ggml_nbytes(table)-off);
                GGML_ASSERT(fread(chunk.data(),1,len,file)==len);
                ggml_backend_tensor_set(table,chunk.data(),off,len);
            }
            GGML_ASSERT(fclose(file)==0);
            sched->zaya_table=table;
        }
        op->src[0]=sched->zaya_table;
    }
}
