"""Build a separate short-batch Q4_K/Q6_K dispatch experiment."""
from pathlib import Path

src = Path('local/llama/ggml/src/ggml-hexagon/htp-kparams.cpp').read_text()
anchor = '    if (m <= HTP_MM_HMX_MIN_NROWS) {'
if src.count(anchor) != 1:
    raise ValueError('unexpected eligibility logic')
# Leave long prefill, attention kernels and the Q8_0 draft projection alone.
# The normal HVX solver still checks shape and VTCM. Strict mode rejects CPU.
code = '''    if (m > 0 && m <= 24 && is_tiled &&
            (wtype == GGML_TYPE_Q4_K || wtype == GGML_TYPE_Q6_K)) {
        return false;
    }
'''
Path('local/npu/lib/vector.cpp').write_text(src.replace(anchor,code+anchor))
# Isolate the tied output projection. One-row ordinary decode already uses HVX.
head = '''    if (!is_matmul_id && is_tiled && wtype == GGML_TYPE_Q6_K &&
        ne00 == 2048 && ne01 == 262147 && m > 4 && m <= 24) {
        return false;
    }
'''
Path('local/npu/lib/vocab.cpp').write_text(src.replace(anchor,head+anchor))
