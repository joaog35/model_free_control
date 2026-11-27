#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python_bin=${PYTHON_BIN:-python}

run() {
    local material=$1 gpu=$2 part
    mkdir -p "$material"
    "$python_bin" -u executar.py "$material" benchmark --device cpu >>"$material/benchmark.txt" 2>&1
    "$python_bin" -u executar.py "$material" pinn --device cpu >>"$material/pinn.txt" 2>&1
    "$python_bin" -u treino.py "$material" 2 --device "$gpu" >>"$material/treino_T2_cuda.log" 2>&1
    "$python_bin" -u treino.py "$material" 10 --device cpu >>"$material/treino_T10.txt" 2>&1
    for part in mionet ablacao verificacao; do
        "$python_bin" -u executar.py "$material" "$part" --device cpu >>"$material/${part}.log" 2>&1
    done
}

"$python_bin" -u protocolo.py >piloto_reproducao.log 2>&1
run linear "${LINEAR_DEVICE:-cuda:0}" &
linear_pid=$!
run brauer "${BRAUER_DEVICE:-cuda:1}" &
brauer_pid=$!
status=0
wait "$linear_pid" || status=1
wait "$brauer_pid" || status=1
"$python_bin" relatar.py
exit "$status"
