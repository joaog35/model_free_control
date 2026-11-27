#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
budget="$1"
shift
pids=()
for job in "$@"; do
    IFS=: read -r gpu trial seed parent tag <<< "$job"
    args=()
    if [[ -n "$parent" ]]; then args+=(--parent "$parent"); fi
    if [[ -n "$tag" ]]; then args+=(--tag "$tag"); fi
    CUDA_VISIBLE_DEVICES="$gpu" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
        python -u td3_study.py train "$trial" --seed "$seed" --budget "$budget" "${args[@]}" &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
