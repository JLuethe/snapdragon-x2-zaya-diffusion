#!/usr/bin/env bash
# Build only the CPU backend in a separate tree. Leave the stock checkout intact.
set -euo pipefail
cd "$(dirname "$0")/.."
revision=2aefca1ff323eda6bf667344c5b63e90704ae706
[[ $(git -C local/llama rev-parse HEAD) == "$revision" ]] || {
    echo "Expected llama.cpp $revision" >&2
    exit 1
}
build/bin/llama-server --version 2>&1 | grep -F "commit ${revision:0:7}"
work=$(mktemp -d "$PWD/local/consistent-build.XXXXXX")
git -C local/llama archive "$revision" | tar -xf - -C "$work"
patch --batch --fuzz=0 -d "$work" -p1 < patches/consistent-cpu.patch
cmake -S "$work" -B "$work/out" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF
cmake --build "$work/out" --target ggml-cpu -j 2
mkdir -p local/consistent
install -m 755 "$work/out/bin/libggml-cpu.so.1" "$work/new-backend"
mv "$work/new-backend" local/consistent/libggml-cpu.so.1
echo "Backend in local/consistent. Build files in $work"
