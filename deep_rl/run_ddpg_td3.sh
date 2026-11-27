#!/usr/bin/env bash
# Run paired experiments, assigning an equal number of queues per device.
set -euo pipefail
cd "$(dirname "$0")/.."
output=${1:?Informe um diretório novo para os resultados}
first=${2:-cuda:0}
second=${3:-cuda:1}
mode=${4:-both}
lanes=${LANES_PER_DEVICE:-1}
[[ "$lanes" =~ ^[1-9][0-9]*$ ]] || exit 2
case "$mode" in
  both) algorithms=(ddpg td3) ;;
  ddpg|td3) algorithms=("$mode") ;;
  *) exit 2 ;;
esac
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/ddpg_td3_mpl}
mkdir -p "$output/logs"
systems=(vdp pendulum vdp_g09_legacy vdp_g1_legacy vdp_g09_5s vdp_g09_10s vdp_g09_20s vdp_g0995 vdp_g0999)
queue() {
  local device=$1 parity=$2 index=0 system seed algorithm log
  for system in "${systems[@]}"; do
    for seed in 10 11 12; do
      for algorithm in "${algorithms[@]}"; do
        if (( index++ % (2 * lanes) == parity )); then
          log="$output/logs/${system}_${algorithm}_${seed}.log"
          if [[ -f "$output/$system/$algorithm/$seed/last.pt" ]]; then
            continue
          fi
          (set -o noclobber
           python -u deep_rl/compare_ddpg_td3.py "$system" "$algorithm" "$seed" \
             --output "$output" --device "$device" > "$log" 2>&1)
          tail -n 1 "$log"
        fi
      done
    done
  done
}
pids=()
for (( lane=0; lane<lanes; lane++ )); do
  queue "$first" "$((2 * lane))" &
  pids+=("$!")
  queue "$second" "$((2 * lane + 1))" &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done
exit "$failed"
