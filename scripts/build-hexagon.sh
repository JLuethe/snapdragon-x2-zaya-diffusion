#!/usr/bin/env bash
# Build a matching v81 skel and a dynamically loaded ARM64 backend.
set -euo pipefail
cd "$(dirname "$0")/.."
export HEXAGON_SDK_ROOT=${HEXAGON_SDK_ROOT:-$HOME/Code/qvac-a16/hexagon-sdk}
export HEXAGON_TOOLS_ROOT=${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04}
export QEMU_LD_PREFIX=${QEMU_LD_PREFIX:-$HOME/Code/qvac-a16/x86-sysroot}
root=$PWD
src=$root/local/llama/ggml
htp=$src/src/ggml-hexagon
out=$root/local/hexagon
inc=$HEXAGON_SDK_ROOT/incs
mkdir -p "$out"
cd "$out"
sed 's/ -flto / /' "$htp/htp/cmake-toolchain.cmake" >toolchain.cmake
cmake -S "$htp/htp" -B dsp -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_TOOLCHAIN_FILE="$out/toolchain.cmake" -DHEXAGON_SDK_ROOT="$HEXAGON_SDK_ROOT" \
    -DHEXAGON_TOOLS_ROOT="$HEXAGON_TOOLS_ROOT" -DDSP_VERSION=v81 -DPREBUILT_LIB_DIR=toolv21_v81
cmake --build dsp -j2
cc -O2 -fPIC -Idsp -I"$inc" -I"$inc/stddef" -I"$htp/htp" -c dsp/htp_iface_stub.c
c++ -O2 -DNDEBUG -std=c++17 -fPIC -shared -DGGML_BACKEND_DL -DGGML_BACKEND_BUILD \
    -I"$src/include" -I"$src/src" -I"$htp/htp" -Idsp -I"$inc" -I"$inc/stddef" \
    "$htp"/*.cpp htp_iface_stub.o -L"$root/build/bin" -lggml-base -ldl -pthread \
    -o libggml-hexagon.so
