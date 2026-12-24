        ggml_tensor * prev = ggml_view_3d(ctx, pair, n_embd_head, 1, n_group, pair->nb[1], pair->nb[2], 0);
        ggml_tensor * next = ggml_view_3d(ctx, pair, n_embd_head, 1, n_group, pair->nb[1], pair->nb[2], n_group * pair->nb[2]);
        ggml_tensor * both = ggml_permute(ctx, ggml_add(ctx, prev, next), 0, 2, 1, 3);
        ggml_tensor * bias = ggml_reshape_2d(ctx, b, n_embd_head, n_group);
        return ggml_reshape_3d(ctx, ggml_add(ctx, both, bias), n_qk, 1, 1);
    }
