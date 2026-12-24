#!/usr/bin/env bash
# Deliberately omit the 18-core run after a thermal stop.
set -euo pipefail
cd "$(dirname "$0")/../.."
prefix=${1:?unique label required}
trial() {
    local suffix=$1
    shift
    [[ $(cat /sys/module/fastrpc/refcnt) == 0 ]]
    python3 scripts/npu/run.py "$prefix-$suffix" "$@"
    [[ $(cat /sys/module/fastrpc/refcnt) == 0 ]]
}
case ${2:-resident} in
    reference)
        trial cpu4 --repeat 2
        trial cpu12 --cores big --repeat 2
        trial one --target block --layout --math fp16 --repeat 2 ;;
    hybrid)
        for mode in draft-tidar draft-tidar-sf; do
            trial "$mode" --target head --mode "$mode"
        done ;;
    resident|profile|blocking|experts|raw|raw-standard)
        extra=()
        case ${2:-resident} in
            profile) extra=(--cases sequence --width 8 --tokens 9 --trace --queue) ;;
            blocking) extra=(--blocking) ;;
            experts) extra=(--experts) ;;
            raw) extra=(--experts --raw) ;;
            raw-standard) extra=(--raw) ;;
        esac
        for mode in none draft-tidar draft-tidar-sf; do
            trial "$mode" --target resident --layout --math fp16 --strict --sampling --mode "$mode" "${extra[@]}"
        done ;;
    *) exit 2 ;;
esac
