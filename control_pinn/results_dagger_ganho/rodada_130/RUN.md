# Rodada DAgger por ganho — concluída

Estado autoritativo: `status.json`; complete significa coleta, smoke, seis treinos
e relatório concluídos. Protocolo e hashes em `plan.json`.

A, uniforme e ganho partem do mesmo checkpoint, usam 130 épocas × 20 passos,
seeds 10 e 11. Alpha=beta=0, perdas da configuração A preservadas.
Coleção: 144 estados de treino em 16 trajetórias; cada solve IPOPT é feito uma vez.
Seleções: 48 rótulos cada, cotas 8/24/8/8, máximo 4 por trajetória, 25% de mistura.
Os conjuntos selecionados ficam fixos nas duas seeds. Somente u_IPOPT[0] é rótulo.

Históricos completos de custo em 64 casos de treino e 12 de validação ficam em
`seed_10|11/A|uniform|gain/replay_history.csv`. Seleção usa validação e inclui época 0.

```bash
tail -f results_dagger_ganho/rodada_130/supervisor.log
cat results_dagger_ganho/rodada_130/status.json
```

Relatório final: `relatorio_dagger_por_ganho.md`. Repetição independente:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python executar_dagger_por_ganho.py --launch --out results_dagger_ganho/repeticao_130
```

Execução concluída; ver `relatorio_dagger_por_ganho.md` e `final_checks.json`.
