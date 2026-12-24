"""Try a fitting vector kernel before padding small top-1 expert batches for HMX."""
from pathlib import Path

src=Path('local/llama/ggml/src/ggml-hexagon/htp-kparams.cpp').read_text()
anchor='    if (hmx_enabled && htp_matmul_is_hmx_eligible(src0, src1, dst, is_matmul_id, is_batched, flat_k_pad)) {'
solve,=[line for line in src.splitlines() if line.startswith('    htp_kparams_solve_hvx_mm(sess, src0, src1, dst,')]
assert src.count(anchor)==1
code="""    // ZAYA Q4_K_M, 16 experts, one selected, short verify/draft batches.
    if (is_matmul_id && is_tiled && ne02 == 16 && ne03 == 1 && ne10 == 2048 &&
        ne11 == 1 && ne13 == 1 && ne12 > 1 && ne12 <= 24 &&
        (wtype == GGML_TYPE_Q4_K || wtype == GGML_TYPE_Q6_K) &&
        !bias && !has_norm && !gate_elem_size && scale_mode == HTP_MM_SCALE_NONE) {
        auto saved = *kparams;
    """ + solve + """
        if (kparams->kernel_type != HTP_MM_KERNEL_UNSUPPORTED && kparams->vtcm_size <= vtcm_budget) {
            goto finalize;
        }
        *kparams = saved;
    }
"""
Path('local/npu/lib/experts.cpp').write_text(src.replace(anchor,code+anchor))
