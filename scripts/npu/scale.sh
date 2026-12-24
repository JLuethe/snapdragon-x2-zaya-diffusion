#!/usr/bin/env bash
# Coverage probes only. Token agreement is evaluated separately.
set -euo pipefail
cd "$(dirname "$0")/../.."
prefix=${1:?supply a new prefix}
for count in 4 10 20 40; do
    before=$(cat /sys/module/fastrpc/refcnt)
    python3 scripts/npu/run.py "$prefix-$count" --target block --layout --math fp16 --trace \
        --blocks "$count" --width 8 --tokens 2 --cases sequence
    [[ $(cat /sys/module/fastrpc/refcnt) == "$before" ]] || { echo "FastRPC reference count changed" >&2; exit 1; }
    grep -q 'HTP0 profile-op MUL_MAT_ID.*cycles [1-9]' "local/npu/$prefix-$count/server.log"
done
