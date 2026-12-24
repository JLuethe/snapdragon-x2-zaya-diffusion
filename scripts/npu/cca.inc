    // Single-step CCA. The history column and current column occupy adjacent
    // groups, in the same order as the two weight taps. Keep the two dot
    // products independent and add them before applying the original bias.
    if (n_t == 1 && n_seqs == 1 && n_qk == n_embd_head * n_group &&
            w->ne[1] == n_embd_head && ggml_is_contiguous(w) && ggml_is_contiguous(x)) {
        ggml_tensor * taps = ggml_reshape_3d(ctx, w, n_embd_head, n_embd_head, 2 * n_group);
        ggml_tensor * cols = ggml_reshape_3d(ctx, x, n_embd_head, 1, 2 * n_group);
        ggml_tensor * pair = ggml_mul_mat(ctx, taps, cols);
        ggml_tensor * prev = ggml_view_1d(ctx, pair, n_qk, 0);
        ggml_tensor * next = ggml_view_1d(ctx, pair, n_qk, n_group * pair->nb[2]);
        ggml_tensor * both = ggml_add(ctx, prev, next);
        return ggml_reshape_3d(ctx, ggml_add(ctx, both, b), n_qk, 1, 1);
    }
