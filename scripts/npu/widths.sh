#!/usr/bin/env bash
# One launch per shape. Stop on the first failed trial or driver count change.
set -euo pipefail
cd "$(dirname "$0")/../.."
prefix=${1:?supply a fresh trial prefix}
for n in 1 7 8 16 24; do
    for target in cpu block; do
        before=$(cat /sys/module/fastrpc/refcnt)
        python3 scripts/npu/run.py "$prefix-$target-$n" --target "$target" --layout --math fp16 \
            --trace --cases sequence --width "$n" --tokens 2
        [[ $(cat /sys/module/fastrpc/refcnt) == "$before" ]] || { echo "FastRPC reference count changed" >&2; exit 1; }
    done
done
