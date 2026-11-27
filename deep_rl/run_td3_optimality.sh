#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/td3-optimality-mpl
mkdir -p results_td3_optimality/logs
set -o noclobber
if [[ "${1:-}" == --continue ]]; then
    # The two phase-one GPU lanes may already be running.
    for variant in reference fixed; do
        for seed in 10 11 12; do
            while [[ ! -s "results_td3_optimality/$variant/$seed/last.pt" ]]; do
                sleep 15
            done
        done
    done
    sleep 2
    python analyze_td3_optimality.py base
    base="$(python -c 'import json; print(json.load(open("results_td3_optimality/base_selection.json"))["chosen"])')"
    bash run_td3_optimality.sh "0:slow:10:$base,0:near:10:$base" "1:delay:10:$base,1:odd:10:$base"
    python analyze_td3_optimality.py confirmation
    read -r first second <<< "$(python -c 'import json; print(*json.load(open("results_td3_optimality/confirmation_selection.json"))["chosen"])')"
    bash run_td3_optimality.sh "0:$first:11:$base,0:$second:12:$base" "1:$second:11:$base,1:$first:12:$base"
    python analyze_td3_optimality.py evaluate
    python analyze_td3_optimality.py diagnose
    python report_td3_optimality.py
    exit
fi
pids=()
for lane in "$@"; do
    (
        IFS=, read -ra jobs <<< "$lane"
        for job in "${jobs[@]}"; do
            IFS=: read -r gpu variant seed base <<< "$job"
            CUDA_VISIBLE_DEVICES="$gpu" python -u td3_optimality.py "$variant" "$seed" \
                --base "${base:-reference}" >"results_td3_optimality/logs/${variant}_${seed}.log" 2>&1
        done
    ) &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
