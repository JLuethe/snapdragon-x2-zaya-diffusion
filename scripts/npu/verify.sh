#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
python3 -c 'from scripts.npu.run import check_device_access; check_device_access()'
out=$(mktemp -d local/npu/verify.XXXXXX)
echo "$out"
plugin=$PWD/local/npu/safe/standard/libggml-hexagon.so
grep -aq 'ZAYA single-attempt buffer mapping failed' "$plugin"
rpc=${FASTRPC_LIB:-$PWD/../X2-NVIDIA-Nemotron-Labs-Dory2.0/.local/v04/rpc-lib}
dsp=$PWD/local/hexagon/dsp
[[ -f "$rpc/libcdsprpc.so" && -f "$dsp/libggml-htp-v81.so" ]]
guard=(python3 ../snapdragon-x2-hexengine-lab/scripts/guard.py --monitor-memory --stop-c 75 --growth-gib 1 --seconds 90 -- taskset -c 0-3)
python3 - "$out/chain.inc" <<'PYTHON'
import sys
from pathlib import Path
src = Path('local/llama/src/llama-graph.cpp').read_text()
start = src.index('ggml_tensor * llm_build_tidar_markov_chain(')
Path(sys.argv[1]).write_text(src[start:src.index('\n}',start)+2])
PYTHON
"${guard[@]}" c++ -std=c++17 -O2 -I"$out" -Ilocal/llama/ggml/include scripts/npu/verify.cpp -Lbuild/bin -lggml -lggml-base -o "$out/check"
[[ $(cat /sys/module/fastrpc/refcnt) == 0 ]]
"${guard[@]}" env -i HOME="$HOME" PATH="$PATH" ADSP_LIBRARY_PATH="$dsp" \
    LD_LIBRARY_PATH="$PWD/local/npu/lib:$dsp:$rpc:$PWD/build/bin" GGML_HEXAGON_HOSTBUF=0 GGML_HEXAGON_OPLOWER=0 \
    GGML_HEXAGON_MM_SELECT=2 GGML_HEXAGON_VERBOSE=1 GGML_HEXAGON_PROFILE=1 ZAYA_STRICT=1 \
    "$out/check" "$plugin" >"$out/run.log" 2>&1 || { tail -10 "$out/run.log"; exit 1; }
[[ $(cat /sys/module/fastrpc/refcnt) == 0 ]]
python3 - "$out/run.log" <<'PYTHON'
from scripts.npu.short_report import fixture
from pathlib import Path
import sys
print(fixture(Path(sys.argv[1]).read_text()))
PYTHON
grep 'Sampled peak' "$out/run.log"
