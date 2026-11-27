# Testes atuais concluídos

O estado autoritativo está em `status.json`; `complete` significa que treinos,
intervenções das finalistas e relatório foram concluídos. Protocolo em `plan.json`.

130 épocas × 20 passos, seeds 10/11, três variantes A/B/C. Se A ficar até 2%
acima da melhor média B/C na seed 10, executa-se D_no_state nas duas seeds.
A loss de coestado/otimalidade permanece. Crítico escalar criado/ajustado/consultado
somente em B/C, com pesos pareados ao ator selecionado. A fase smoke já passou.

Os relatórios e tabelas finais estão nesta pasta, com nome
`relatorio_testes_mionet_atual.md`. O supervisor é destacado e continua sem uma
sessão de terminal. Há uma tentativa de preparação falha preservada em
`supervisor_failed_prepare.log`; ela não iniciou treino.

Acompanhamento:

```bash
tail -f results_mionet_atual/rodada_130/supervisor.log
cat results_mionet_atual/rodada_130/status.json
```

Progresso e melhor custo por braço: `seed_10|11/A|B|C|D_no_state/progress.json`.
As intervenções históricas já estão em `interventions/summary.csv` e `metrics.csv`.

Conclusão: 8 treinos completos, seeds 10/11, 2600 atualizações por braço, 576 intervenções. Relatório: `relatorio_testes_mionet_atual.md`. Verificações em `verification.json`.
