#!/usr/bin/env bash
# Diagnostic only. Read pre-sampler top-5 on the host instead of enabling backend sampling.
set -euo pipefail
cd "$(dirname "$0")/../.."
prefix=${1:?unique label required}
[[ $(cat /sys/module/fastrpc/refcnt) == 0 ]]
python3 scripts/npu/run.py "$prefix-cpu" --checkpoints-off --margins
for policy in standard experts f32; do
    flags=()
    case "$policy" in
        experts) flags=(--experts) ;;
        f32) flags=(--no-lower) ;;
    esac
    [[ $(cat /sys/module/fastrpc/refcnt) == 0 ]]
    python3 scripts/npu/run.py "$prefix-$policy" --margins --target resident --strict --layout --math fp16 "${flags[@]}"
    [[ $(cat /sys/module/fastrpc/refcnt) == 0 ]]
done
