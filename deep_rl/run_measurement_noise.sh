#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?Diretório inicializado do estudo}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/ddpg_td3_mpl}
mkdir -p "$out/logs"
queue() {
    local slot=$1 index=0 con system seed algo name
    for con in A_g099 B_g099 B_g098; do
        for system in vdp pendulum; do
            for seed in 10 11 12; do
                for algo in td3 ddpg; do
                    if (( index++ % 4 != slot )); then continue; fi
                    if [[ -f "$out/$system/$con/$algo/$seed/last.pt" ]]; then continue; fi
                    name="${system}_${con}_${algo}_${seed}"
                    (set -o noclobber
                     python -u deep_rl/measurement_noise_study.py "$out" --system "$system" \
                        --condition "$con" --algorithm "$algo" --seed "$seed" \
                        --device "cuda:$((slot / 2))" > "$out/logs/$name.log" 2>&1)
                    printf '%s concluído\n' "$name"
                done
            done
        done
    done
}
pids=()
for slot in 0 1 2 3; do queue "$slot" & pids+=("$!"); done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
