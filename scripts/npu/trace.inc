// Included in an isolated ggml-backend.cpp at the scheduler dispatch site.
static FILE * zaya_log() {
    static FILE * file = [] {
        const char * path = getenv("ZAYA_TRACE");
        if (!path) return (FILE *) nullptr;
        auto * f = fopen(path, "wx");
        GGML_ASSERT(f);
        return f;
    }();
    return file;
}

static bool zaya_compute(ggml_tensor * t) {
    return !ggml_is_view_op(t->op) && t->op != GGML_OP_NONE && (t->flags & GGML_TENSOR_FLAG_COMPUTE);
}

static void zaya_dump(ggml_tensor * t, int graph, int index, size_t limit = 0) {
    size_t bytes = ggml_nbytes(t);
    if (limit && bytes > limit) bytes = limit;
    if (bytes == 0 || bytes > (8u << 20)) return;
    std::vector<unsigned char> data(bytes);
    ggml_backend_tensor_get(t, data.data(), 0, bytes);
    char name[4096];
    int len = snprintf(name, sizeof(name), "%s/%d-%d.bin", getenv("ZAYA_DUMP"), graph, index);
    GGML_ASSERT(len > 0 && (size_t) len < sizeof(name));
    FILE * f = fopen(name, "wx");
    GGML_ASSERT(f && fwrite(data.data(), 1, bytes, f) == bytes);
    GGML_ASSERT(fclose(f) == 0);
}

static void zaya_describe(FILE * f, int graph, int id, ggml_backend_sched_split * s, const char * dev) {
    for (int i = 0; i < s->graph.n_nodes; ++i) {
        auto * t = s->graph.nodes[i];
        fprintf(f, "N\t%d\t%d\t%d\t%s\t%d\t%s\t%s\t%s\t%lld,%lld,%lld,%lld\t%zu,%zu,%zu,%zu\t%zu",
                graph, id, s->i_start + i, dev, int(zaya_compute(t)), ggml_op_desc(t), t->name,
                ggml_type_name(t->type), (long long)t->ne[0], (long long)t->ne[1],
                (long long)t->ne[2], (long long)t->ne[3], t->nb[0], t->nb[1], t->nb[2], t->nb[3],
                (size_t)((uintptr_t)t->data % 128));
        for (auto * src : t->src) {
            if (src) fprintf(f, "\t%s", src->name);
        }
        fputc('\n', f);
    }
}
