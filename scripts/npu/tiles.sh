#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
src=local/llama/ggml
hex=$src/src/ggml-hexagon
dest=$(mktemp -d local/npu/tiles.XXXXXX)
guard=(python3 ../snapdragon-x2-hexengine-lab/scripts/guard.py --monitor-memory --stop-c 75 --growth-gib 1 --seconds 90 -- taskset -c 0-3)
"${guard[@]}" c++ -std=c++17 -O2 -ffp-contract=off -I"$src/include" -I"$src/src" -I"$hex" -I"$hex/htp" \
    scripts/npu/tiles.cpp "$hex/htp-repack.cpp" -Lbuild/bin -Wl,-rpath,"$PWD/build/bin" -lggml-base -o "$dest/check"
"${guard[@]}" "$dest/check" models/ZAYA1.5-8B-Diffusion-TiDAR-Q4_K_M.gguf local/npu/boundary-cpu/17-0.bin >"$dest/tiles.csv"
cat "$dest/tiles.csv"
echo "$dest" >&2
