#!/usr/bin/env bash
# Evaluate each complete cohort while the training queues keep running.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?Diretório do estudo}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/ddpg_td3_mpl}
for entry in vdp:A_g1 pendulum:A_g1 vdp:A_g099 pendulum:A_g099 vdp:B_g099 pendulum:B_g099 vdp:B_g098 pendulum:B_g098; do
    system=${entry%:*}
    condition=${entry#*:}
    cohort="$out/$system/$condition"
    if [[ -f "$cohort/evaluation/summary.csv" ]]; then continue; fi
    while :; do
        count=0
        for checkpoint in "$cohort"/{td3,ddpg}/{10,11,12}/last.pt; do
            if [[ -s "$checkpoint" ]]; then count=$((count+1)); fi
        done
        if (( count == 6 )); then break; fi
        sleep 30
    done
    python deep_rl/evaluate_measurement_noise.py "$out" --system "$system" --condition "$condition"
    python deep_rl/report_measurement_noise.py "$out"
    printf '%s %s avaliado\n' "$system" "$condition"
done
python deep_rl/evaluate_measurement_noise.py "$out" --plots
python deep_rl/report_measurement_noise.py "$out"
