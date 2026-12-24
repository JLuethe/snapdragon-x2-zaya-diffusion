#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
python3 -c 'from scripts.npu.run import check_device_access; check_device_access()'
name=attention
args=()
op=FLASH_ATTN_EXT
if [[ ${1:-} == --lookup ]]; then
    name=lookup
    args=(models/ZAYA1.5-8B-Diffusion-TiDAR-Q4_K_M.gguf local/npu/boundary-cpu)
    op=GET_ROWS
fi
out=$(mktemp -d "local/npu/$name.XXXXXX")
echo "$out"
plugin=$PWD/local/npu/safe/standard/libggml-hexagon.so
grep -aq 'ZAYA single-attempt buffer mapping failed' "$plugin"
rpc=${FASTRPC_LIB:-$PWD/../X2-NVIDIA-Nemotron-Labs-Dory2.0/.local/v04/rpc-lib}
dsp=$PWD/local/hexagon/dsp
[[ -f "$rpc/libcdsprpc.so" && -f "$dsp/libggml-htp-v81.so" ]]
guard=(python3 ../snapdragon-x2-hexengine-lab/scripts/guard.py --monitor-memory --stop-c 75 --growth-gib 1 --seconds 90 -- taskset -c 0-3)
"${guard[@]}" c++ -std=c++17 -O2 -Ilocal/llama/ggml/include "scripts/npu/$name.cpp" -Lbuild/bin -lggml -lggml-base -o "$out/check"
[[ $(cat /sys/module/fastrpc/refcnt) == 0 ]]
"${guard[@]}" env -i HOME="$HOME" PATH="$PATH" ADSP_LIBRARY_PATH="$dsp" \
    LD_LIBRARY_PATH="$PWD/local/npu/lib:$dsp:$rpc:$PWD/build/bin" GGML_HEXAGON_HOSTBUF=0 GGML_HEXAGON_OPLOWER=0 \
    GGML_HEXAGON_MM_SELECT=2 GGML_HEXAGON_VERBOSE=1 GGML_HEXAGON_PROFILE=1 ZAYA_STRICT=1 \
    "$out/check" "$plugin" "${args[@]}" >"$out/run.log" 2>&1 || { tail -10 "$out/run.log"; exit 1; }
[[ $(cat /sys/module/fastrpc/refcnt) == 0 ]]
grep -E '^width |Sampled peak' "$out/run.log"
[[ $(grep -Ec "HTP0 profile-op $op[|].*cycles [1-9]" "$out/run.log") == 6 ]]
if [[ "$name" == lookup ]]; then
    [[ $(grep -Ec 'profile-op GET_ROWS[|].*[|]flat .*cycles [1-9]' "$out/run.log") == 6 ]]
    [[ $(grep -Ec '^width (1|7|8|16|24|128) changed 0 max_abs 0$' "$out/run.log") == 6 ]]
else
    for kernel in hvx hmx-f16-pipe; do
        [[ $(grep -Ec "profile-op FLASH_ATTN_EXT[|].*[|]$kernel .*cycles [1-9]" "$out/run.log") == 3 ]]
    done
fi
