#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python_bin=${PYTHON_BIN:-python}
run() {
    local material=$1 device=$2
    mkdir -p "$material"
    "$python_bin" -u executar.py "$material" benchmark --device cpu >>"$material/benchmark.txt" 2>&1
    "$python_bin" -u treino.py "$material" 2 --device "$device" >>"$material/treino_T2.log" 2>&1
    "$python_bin" -u treino.py "$material" 10 --device "$device" >>"$material/treino_T10.log" 2>&1
    "$python_bin" -u pontryagin.py "$material" --device "$device" >>"$material/pinn.txt" 2>&1
    "$python_bin" -u executar.py "$material" mionet --device cpu >>"$material/mionet.log" 2>&1
    "$python_bin" -u executar.py "$material" ablacao --device cpu >>"$material/ablacao.log" 2>&1
    "$python_bin" -u verificar.py "$material" >>"$material/verificacao.log" 2>&1
}
"$python_bin" -u protocolo.py
(run linear "${LINEAR_DEVICE:-cuda:0}") &
linear_pid=$!
(run brauer "${BRAUER_DEVICE:-cuda:1}") &
brauer_pid=$!
status=0
wait "$linear_pid" || status=1
wait "$brauer_pid" || status=1
"$python_bin" relatar.py
exit "$status"
