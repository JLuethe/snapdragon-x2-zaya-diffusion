#!/usr/bin/env bash
# Run from the repository root, with the converter's dependencies installed.
set -euo pipefail
: "${PYTHON:=python3}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
base=models/ZAYA1.5-8B-Diffusion-TiDAR
bf=$base-BF16.gguf
q4=$base-Q4_K_M.gguf
test "$(git -C local/llama rev-parse HEAD)" = 2aefca1ff323eda6bf667344c5b63e90704ae706
if [[ ! -f "$bf" ]]; then
    "$PYTHON" local/llama/convert_hf_to_gguf.py models/source --outtype bf16 --outfile "$bf.partial"
    python3 scripts/check_heads.py "$bf.partial"
    mv "$bf.partial" "$bf"
fi
python3 scripts/check_heads.py "$bf"
if [[ ! -f "$q4" ]]; then
    build/bin/llama-quantize --tensor-type 'tidar_output.weight=q8_0' \
        --tensor-type 'markov_w[12].weight=f16' "$bf" "$q4.partial" Q4_K_M 2
    python3 scripts/check_heads.py "$q4.partial"
    mv "$q4.partial" "$q4"
fi
python3 scripts/check_heads.py "$q4"
sha256sum "$bf" "$q4"
