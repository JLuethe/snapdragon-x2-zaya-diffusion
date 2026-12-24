#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
src=local/llama/ggml
out=$(mktemp -d local/npu/cleanup.XXXXXX)
guard=(python3 ../snapdragon-x2-hexengine-lab/scripts/guard.py --monitor-memory --stop-c 75 --growth-gib 1 --seconds 90 -- taskset -c 0-3)
"${guard[@]}" scripts/npu/build.sh --boundary-only
"${guard[@]}" c++ -std=c++17 -O1 -Ilocal/npu -I"$src/include" -I"$src/src" -Ibuild/ggml/src \
    scripts/npu/cleanup.cpp build/ggml/src/CMakeFiles/ggml-base.dir/{ggml.c,ggml.cpp,ggml-alloc.c,ggml-backend-meta.cpp,ggml-opt.cpp,ggml-threading.cpp,ggml-quants.c,gguf.cpp}.o -fopenmp -Lbuild/bin -Wl,-rpath,"$PWD/build/bin" -lggml-cpu -lggml-base -o "$out/check"
"${guard[@]}" "$out/check"
