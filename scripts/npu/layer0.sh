#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
mode=${1:?choose cpu, hmx, hvx, precise, match, pipeline, held, sum-hmx or sum-hvx}
case "$mode" in cpu|hmx|hvx|precise|match|pipeline|held|sum-hmx|sum-hvx) ;; *) exit 2;; esac
out=$(mktemp -d "local/npu/layer0-$mode.XXXXXX")
echo "$out"
guard=(python3 ../snapdragon-x2-hexengine-lab/scripts/guard.py --monitor-memory --stop-c 75 --growth-gib 1 --seconds 90 -- taskset -c 0-3)
model=models/ZAYA1.5-8B-Diffusion-TiDAR-Q4_K_M.gguf
if [[ $mode == cpu ]]; then
    "${guard[@]}" c++ -std=c++17 -O2 -Ilocal/llama/ggml/include scripts/npu/layer0.cpp -Lbuild/bin -lggml -lggml-cpu -lggml-base -o "$out/replay"
    "${guard[@]}" env -i LD_LIBRARY_PATH="$PWD/build/bin" "$out/replay" cpu unused "$model" "$out" "$out"
    exit
fi
ref=${2:?supply CPU output directory}
test -s "$ref/v16.bin"
test -s "$ref/held.bin"
python3 -c 'from scripts.npu.run import check_device_access; check_device_access()'
plugin=$PWD/local/npu/safe/standard/libggml-hexagon.so
grep -aq 'ZAYA single-attempt buffer mapping failed' "$plugin"
rpc=${FASTRPC_LIB:-$PWD/../X2-NVIDIA-Nemotron-Labs-Dory2.0/.local/v04/rpc-lib}
dsp=$PWD/local/hexagon/dsp
if [[ -n ${3:-} ]]; then
    if [[ $mode == hmx && $3 == local/npu/fused.* && $3 != */../* ]]; then
        (cd "$3" && sha256sum -c build.sha256)
        plugin=$PWD/$3/libggml-hexagon.so
        grep -aq 'ZAYA single-attempt buffer mapping failed' "$plugin"
    else
        [[ ( $mode == pipeline || $mode == held ) && $3 == local/npu/pairwise.* && $3 != */../* ]]
    fi
    dsp=$PWD/$3
fi
[[ -f "$rpc/libcdsprpc.so" && -f "$dsp/libggml-htp-v81.so" ]]
mm=2
if [[ $mode == hvx || $mode == sum-hvx ]]; then mm=1; fi
[[ $(cat /sys/module/fastrpc/refcnt) == 0 ]]
sha256sum "$ref/replay" "$dsp/libggml-htp-v81.so" "$plugin" >"$out/build.sha256"
status=0
"${guard[@]}" env -i HOME="$HOME" PATH="$PATH" ADSP_LIBRARY_PATH="$dsp" \
    LD_LIBRARY_PATH="$PWD/local/npu/lib:$dsp:$rpc:$PWD/build/bin" GGML_HEXAGON_HOSTBUF=0 \
    GGML_HEXAGON_OPLOWER=0 GGML_HEXAGON_OPFUSION=0 ZAYA_FUSED_LAYERS=1 GGML_HEXAGON_MM_SELECT="$mm" \
    GGML_HEXAGON_VERBOSE=1 GGML_HEXAGON_PROFILE=1 ZAYA_STRICT=1 \
    "$ref/replay" "$mode" "$plugin" "$model" "$out" "$ref" >"$out/run.log" 2>&1 || status=$?
[[ $(cat /sys/module/fastrpc/refcnt) == 0 ]] || exit 9
if ((status)); then tail -6 "$out/run.log"; exit "$status"; fi
grep -E '^layer-zero replay complete|Sampled peak' "$out/run.log"
grep -Eq 'HTP0 profile-op .*cycles [1-9]' "$out/run.log"
if [[ $plugin == */fused.*/libggml-hexagon.so ]]; then
    [[ $(grep -Ec 'profile-op MUL_MAT[|].*[|]hvx-zaya-q8k .*cycles [1-9]' "$out/run.log") == 9 ]]
    exit
fi
python3 - "$out" "$mode" <<'PY'
import sys
from pathlib import Path
from scripts.npu.layer0_report import profile
print(profile(Path(sys.argv[1]),sys.argv[2].replace('-','_')))
PY
