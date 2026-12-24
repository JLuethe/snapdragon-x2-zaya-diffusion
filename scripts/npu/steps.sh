#!/usr/bin/env bash
# Actual decode and verification rows, with host probability readout.
set -euo pipefail
cd "$(dirname "$0")/../.."
prefix=${1:?unique prefix}
shift
for mode in none draft-tidar draft-tidar-sf; do
    [[ $(cat /sys/module/fastrpc/refcnt) == 0 ]]
    python3 scripts/npu/run.py "$prefix-$mode" --target resident --layout --math fp16 --strict \
        --mode "$mode" --incremental "$@"
    [[ $(cat /sys/module/fastrpc/refcnt) == 0 ]]
done
