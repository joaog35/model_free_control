#!/usr/bin/env bash
set -euo pipefail
if [[ $# -gt 0 ]]; then
    export TD3_STUDY_OUT="$(realpath -m "$1")"
    shift
fi
cd "$(dirname "$0")"
export TD3_STUDY_OUT="${TD3_STUDY_OUT:-$PWD/results_td3_full}"
mkdir -p "$TD3_STUDY_OUT/logs"
set -o noclobber

lane() {
    local gpu="$1"
    shift
    local job trial seed dependency dependency_seed status=0
    for job in "$@"; do
        IFS=: read -r trial seed dependency dependency_seed <<< "$job"
        if [[ -n "$dependency" ]]; then
            while [[ ! -s "$TD3_STUDY_OUT/$dependency/$dependency_seed/last.pt" ]]; do
                sleep 15
            done
        fi
        bash run_td3_study.sh 250000 "$gpu:$trial:$seed" \
            >"$TD3_STUDY_OUT/logs/${trial}_${seed}.log" 2>&1 || status=1
    done
    return "$status"
}

if [[ "${1:-}" == --queue ]]; then
    lane 0 "$2" &
    first=$!
    lane 1 "$3" &
    second=$!
else
    lane 0 full_A:10 full_B:11 full_C:12 full_A:12 full_C:10 &
    first=$!
    lane 1 full_B:10 full_C:11 full_A:11 full_B:12 &
    second=$!
fi
status=0
wait "$first" || status=1
wait "$second" || status=1
exit "$status"
