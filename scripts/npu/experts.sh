#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
python3 scripts/npu/experts.py
src=local/llama/ggml
htp=$src/src/ggml-hexagon
inc=${HEXAGON_SDK_ROOT:-$HOME/Code/qvac-a16/hexagon-sdk}/incs
files=()
for file in "$htp"/*.cpp; do
    [[ $file == */htp-kparams.cpp ]] || files+=("$file")
done
out=local/npu/experts
mkdir -p "$out"
c++ -O2 -DNDEBUG -std=c++17 -fPIC -shared -DGGML_BACKEND_DL -DGGML_BACKEND_BUILD \
    -I"$src/include" -I"$src/src" -I"$htp" -I"$htp/htp" -Ilocal/hexagon/dsp -I"$inc" -I"$inc/stddef" \
    local/npu/lib/experts.cpp "${files[@]}" local/hexagon/htp_iface_stub.o -Lbuild/bin -lggml-base -ldl -pthread \
    -o "$out/new.so"
mv "$out/new.so" "$out/libggml-hexagon.so"
