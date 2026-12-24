#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
rev=2aefca1ff323eda6bf667344c5b63e90704ae706
[[ $(git -C local/llama rev-parse HEAD) == "$rev" ]]
git -C local/llama diff --exit-code HEAD -- ggml
build/bin/llama-server --version 2>&1 | grep -F "commit ${rev:0:7}"
dest=local/npu/lib
if [[ ${1:-} == --routes-only ]]; then dest=local/npu/routes-lib; fi
if [[ ${1:-} == --boundary-only ]]; then dest=local/npu/boundary-lib; fi
mkdir -p "$dest"
python3 scripts/npu/instrument.py
src=local/llama/ggml
obj=build/ggml/src/CMakeFiles/ggml-base.dir
c++ -std=gnu++17 -fopenmp -O3 -fPIC -fvisibility=hidden -DNDEBUG -DGGML_BUILD -DGGML_SHARED \
    -DGGML_SCHED_MAX_COPIES=4 -DGGML_USE_OPENMP -I"$src/src" -I"$src/include" -Ibuild/ggml/src \
    -shared -Wl,-soname,libggml-base.so.1 local/npu/ggml-backend.cpp \
    "$obj"/{ggml.c,ggml.cpp,ggml-alloc.c,ggml-backend-meta.cpp,ggml-opt.cpp,ggml-threading.cpp,ggml-quants.c,gguf.cpp}.o \
    -o "$dest/new.so"
mv "$dest/new.so" "$dest/libggml-base.so.1"
if [[ "$dest" != local/npu/lib ]]; then exit 0; fi
python3 scripts/npu/host.py
scripts/npu/plugins.sh
