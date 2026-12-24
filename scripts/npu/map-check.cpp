// One direct HTP0 dispatch. No model or scheduler fallback.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <cstdio>
#include <cstring>
#include <exception>

int main(int argc, char ** argv) try {
    if (argc != 2 || !ggml_backend_load(argv[1])) return 2;
    auto * dev = ggml_backend_init_by_name("HTP0", nullptr);
    if (!dev || std::strcmp(ggml_backend_name(dev), "HTP0")) return 3;
    auto * ctx = ggml_init({2u << 20, nullptr, true});
    if (!ctx) return 4;
    constexpr int n = 1024;
    auto * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    auto * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    auto * c = ggml_add(ctx, a, b);
    ggml_set_name(c, "zaya_map_check");
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, c);
    int status = 5;
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
    if (buf && ggml_backend_supports_op(dev, c)) {
        float x[n], y[n], z[n] = {};
        for (int i = 0; i < n; ++i) {
            x[i] = i % 127;
            y[i] = 1 + i % 37;
        }
        ggml_backend_tensor_set(a, x, 0, sizeof x);
        ggml_backend_tensor_set(b, y, 0, sizeof y);
        if (ggml_backend_graph_compute(dev, graph) == GGML_STATUS_SUCCESS) {
            ggml_backend_tensor_get(c, z, 0, sizeof z);
            status = 0;
            for (int i = 0; i < n; ++i) {
                if (z[i] != x[i] + y[i]) status = 6;
            }
            if (!status) std::printf("HTP0 ADD matched %d elements, buffer %zu bytes\n",
                                     n, ggml_backend_buffer_get_size(buf));
        }
    }
    if (buf) ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(dev);
    return status;
}
catch (const std::exception & e) {
    std::fprintf(stderr, "HTP0 diagnostic failed: %s\n", e.what());
    return 7;
}
