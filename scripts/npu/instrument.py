"""Generate isolated scheduler diagnostics from the pinned ggml source."""
from pathlib import Path

source = Path('local/llama/ggml/src/ggml-backend.cpp').read_text()
def inject(anchor, code, after=False):
    global source
    if source.count(anchor) != 1:
        raise ValueError(anchor)
    source = source.replace(anchor, anchor+code if after else code+anchor)

inject('void ggml_backend_sched_split_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {',r"""
    if (getenv("ZAYA_ROUTE_GRAPH")) {
        for (int j = 0; j < graph->n_nodes; ++j) {
            auto * t = graph->nodes[j];
            if (zaya_retain(t)) ggml_set_output(t);
        }
    }
""", True)
inject('void ggml_backend_sched_split_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {',r"""
static bool zaya_retain(ggml_tensor * t) {
    return t->op == GGML_OP_ARGSORT || strcmp(ggml_op_desc(t), "STEP") == 0 ||
           strcmp(t->name, "result_output") == 0;
}

""")
start = 'static enum ggml_status ggml_backend_sched_compute_splits(ggml_backend_sched_t sched) {'
inject('enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, struct ggml_cgraph * cgraph) {',r'''
    if (getenv("ZAYA_STRICT") && strcmp(ggml_backend_name(backend), "HTP0") != 0) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            auto * t = cgraph->nodes[i];
            if (zaya_compute(t)) {
                fprintf(stderr, "NPU-only rejected direct %s on %s\n", ggml_op_desc(t), ggml_backend_name(backend));
                return GGML_STATUS_FAILED;
            }
        }
    }
''', True)
inject('enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, struct ggml_cgraph * cgraph) {', 'static bool zaya_compute(ggml_tensor *);\n')
inject(start, Path('scripts/npu/trace.inc').read_text()+'\n')
inject(start, r"""
    static thread_local int sequence = 0;
    int graph = ++sequence;
    FILE * trace = zaya_log();
    const char * target = getenv("ZAYA_ROUTE_GRAPH");
    bool capture = !getenv("ZAYA_STATE") && getenv("ZAYA_DUMP") && (target ? graph == atoi(target) : graph <= 3);
    int last = sched->n_splits ? sched->splits[sched->n_splits-1].i_end : 0;
    if (getenv("ZAYA_STRICT")) {
        for (int i = 0; i < sched->n_splits; i++) {
            auto & s = sched->splits[i];
            const char * dev = ggml_backend_name(sched->backends[s.backend_id]);
            if (strcmp(dev, "HTP0") == 0) continue;
            for (int j = 0; j < s.graph.n_nodes; j++) {
                auto * t = s.graph.nodes[j];
                if (zaya_compute(t)) {
                    fprintf(stderr, "NPU-only rejected %s %s on %s\n", ggml_op_desc(t), t->name, dev);
                    return GGML_STATUS_FAILED;
                }
            }
        }
    }
""", True)
inject('        // ensure the previous split',r"""
        if (trace) zaya_describe(trace, graph, split_id, split, ggml_backend_name(split_backend));
        size_t moved = 0;
        int64_t begin = ggml_time_us();
""")
for prefix in ('host_read_pending |= ', ''):
    inject('                '+prefix+'ggml_backend_sched_copy_input(sched, split, input_id);',
           '                moved += ggml_nbytes(input);\n')
inject('        if (!sched->callback_eval) {',r"""
        int64_t copied = ggml_time_us();
        const char * state = getenv("ZAYA_STATE");
        const bool inspect_state = state && (state[0] == 'a' ? (graph == 2 || graph == 8 || graph == 12)
                                                              : (graph == 1 || graph == 4 || graph == 7));
        if (inspect_state) {
            // Input index storage can be reused later in the same graph.
            ggml_backend_synchronize(split_backend);
            for (int j = 0; j < split->graph.n_nodes; ++j) {
                auto * t = split->graph.nodes[j];
                if (t->op == GGML_OP_SET_ROWS &&
                    (!strncmp(t->name, "cache_k_", 8) || !strncmp(t->name, "cache_v_", 8))) {
                    zaya_dump(t->src[1], graph, -(split->i_start + j));
                }
            }
        }
        if (capture && !target && split->i_end > last - 185 && !sched->callback_eval) {
            int first = 0;
            for (int j = 0; j < split->graph.n_nodes; ++j) {
                auto * t = split->graph.nodes[j];
                int index = split->i_start + j;
                bool dump = zaya_compute(t) && index >= last - 185;
                if (!dump && j+1 < split->graph.n_nodes) continue;
                ggml_cgraph gv = ggml_graph_view(&split->graph, first, j+1);
                auto status = ggml_backend_graph_compute(split_backend, &gv);
                if (status != GGML_STATUS_SUCCESS) return status;
                if (dump) zaya_dump(t, graph, index);
                first = j+1;
            }
        } else
""")
inject('        // record the event of this split',r"""
        if (trace) {
            int64_t submitted = ggml_time_us();
            ggml_backend_synchronize(split_backend);
            int64_t done = ggml_time_us();
            if (inspect_state) {
                for (int j = 0; j < split->graph.n_nodes; ++j) {
                    auto * t = split->graph.nodes[j];
                    if (!zaya_compute(t) || strncmp(t->name, "cache_", 6) != 0 ||
                        (t->op != GGML_OP_SET_ROWS && t->op != GGML_OP_CPY)) continue;
                    bool kv = t->name[6] == 'k' || t->name[6] == 'v';
                    int idx = split->i_start + j;
                    zaya_dump(t, graph, idx, kv ? 48 * t->nb[1] : 0);
                }
            }
            if (capture && target) {
                for (int j = 0; j < split->graph.n_nodes; ++j) {
                    auto * t = split->graph.nodes[j];
                    if (zaya_compute(t) && zaya_retain(t)) zaya_dump(t, graph, split->i_start + j);
                }
            }
            fprintf(trace, "S\t%d\t%d\t%s\t%zu\t%lld\t%lld\t%lld\n",
                    graph, split_id, ggml_backend_name(split_backend), moved,
                    (long long)(copied-begin), (long long)(submitted-copied), (long long)(done-submitted));
            fflush(trace);
        }
""")
Path('local/npu/ggml-backend.cpp').write_text(source)
