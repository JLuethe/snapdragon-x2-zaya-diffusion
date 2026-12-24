#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
rev=2aefca1ff323eda6bf667344c5b63e90704ae706
[[ $(git -C local/llama rev-parse HEAD) == "$rev" ]]
git -C local/llama diff --exit-code HEAD -- ggml
build/bin/llama-server --version 2>&1 | grep -F "commit ${rev:0:7}"
mkdir -p local/npu/lib
python3 scripts/npu/instrument.py
src=local/llama/ggml
obj=build/ggml/src/CMakeFiles/ggml-base.dir
c++ -std=gnu++17 -fopenmp -O3 -fPIC -fvisibility=hidden -DNDEBUG -DGGML_BUILD -DGGML_SHARED \
    -DGGML_SCHED_MAX_COPIES=4 -DGGML_USE_OPENMP -I"$src/src" -I"$src/include" -Ibuild/ggml/src \
    -shared -Wl,-soname,libggml-base.so.1 local/npu/ggml-backend.cpp \
    "$obj"/{ggml.c,ggml.cpp,ggml-alloc.c,ggml-backend-meta.cpp,ggml-opt.cpp,ggml-threading.cpp,ggml-quants.c,gguf.cpp}.o \
    -o local/npu/lib/new.so
mv local/npu/lib/new.so local/npu/lib/libggml-base.so.1
python3 scripts/npu/host.py
inc=${HEXAGON_SDK_ROOT:-$HOME/Code/qvac-a16/hexagon-sdk}/incs
htp=$src/src/ggml-hexagon
files=()
for file in "$htp"/*.cpp; do
    [[ $file == */ggml-hexagon.cpp ]] || files+=("$file")
done
c++ -O2 -DNDEBUG -std=c++17 -fPIC -shared -DGGML_BACKEND_DL -DGGML_BACKEND_BUILD \
    -I"$src/include" -I"$src/src" -I"$htp" -I"$htp/htp" -Ilocal/hexagon/dsp -I"$inc" -I"$inc/stddef" \
    local/npu/lib/queue.cpp "${files[@]}" local/hexagon/htp_iface_stub.o -Lbuild/bin -lggml-base -ldl -pthread \
    -o local/npu/lib/queue.so
mv local/npu/lib/queue.so local/npu/lib/libggml-hexagon.so
