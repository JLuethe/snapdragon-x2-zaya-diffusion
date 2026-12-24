#!/usr/bin/env bash
# Build host-side variants only. No DSP session is opened.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ $(git -C local/llama rev-parse HEAD) == 2aefca1ff323eda6bf667344c5b63e90704ae706 ]]
git -C local/llama diff --exit-code HEAD -- ggml/src/ggml-hexagon
mkdir -p local/npu/{lib,safe}
python3 scripts/npu/plugin.py
python3 scripts/npu/experts.py
src=local/llama/ggml
htp=$src/src/ggml-hexagon
inc=${HEXAGON_SDK_ROOT:-$HOME/Code/qvac-a16/hexagon-sdk}/incs
out=local/npu/safe
compile_plugin_unit() {
    c++ -O2 -DNDEBUG -std=c++17 -fPIC -DGGML_BACKEND_DL -DGGML_BACKEND_BUILD \
        -I"$src/include" -I"$src/src" -I"$htp" -I"$htp/htp" -Ilocal/hexagon/dsp -I"$inc" -I"$inc/stddef" \
        -c "$1" -o "$out/$2.o"
}
common=()
for unit in htp-drv htp-fusion htp-lower htp-opnode htp-repack; do
    compile_plugin_unit "$htp/$unit.cpp" "$unit"
    common+=("$out/$unit.o")
done
compile_plugin_unit "$htp/htp-kparams.cpp" default
for unit in standard queue experts; do
    compile_plugin_unit "local/npu/lib/$unit.cpp" "$unit"
done
for variant in standard queue experts; do
    main=standard
    params=default
    if [[ $variant == queue ]]; then main=queue; fi
    if [[ $variant == experts ]]; then params=experts; fi
    mkdir -p "$out/$variant"
    c++ -shared "$out/$main.o" "$out/$params.o" "${common[@]}" local/hexagon/htp_iface_stub.o \
        -Lbuild/bin -lggml-base -ldl -pthread -o "$out/$variant/new.so"
    grep -aq 'ZAYA single-attempt buffer mapping failed' "$out/$variant/new.so"
    mv "$out/$variant/new.so" "$out/$variant/libggml-hexagon.so"
done
