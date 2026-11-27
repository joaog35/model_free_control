# Comparação completa em execução

Execução iniciada em 2026-11-14. Supervisor destacado: ver `launch.json`.
O estado autoritativo está em `manifest.json`: running, complete ou failed.

- Mesmo checkpoint `results_sampling/full/adaptive/mionet.pt` nas três variantes.
- Atual: alpha=0, beta=0; minimização: alpha=1, beta=0; ambas: alpha=1, beta=10.
- 1000 épocas × 20 passos = 20000 atualizações do ator por braço.
- Seed 10, Adam reiniciado, LR 1e-4 até 1e-5; sem early stopping.
- Loss atual completa ativa, sem warmup/ramp; sem DAgger.
- T=2 s, dt=.0025 s, 40 elementos; mesmo dataset e partições originais.
- Crítico escalar nos braços ativos: 400 atualizações por época, largura 128,
  lote 256, LR=.001, replay em quatro casos de treino com vizinhanças dos sucessores.
- Uma política anterior congelada por braço durante toda a rodada.
- Seleção pelo custo acumulado médio em malha fechada nos 12 casos de validação.
- Teste nos 12 casos originais somente após seleção, com IPOPT existente.

Duas GPUs em paralelo. O terceiro braço inicia quando uma GPU fica livre.
Após os três terminarem, o supervisor gera `REPORT.md`, `comparison.csv`,
`comparison.json` e `validation.png`. Até isso ocorrer não há conclusão da comparação.
Os checkpoints selecionados são gravados atomicamente durante o treino.
A primeira tentativa em `results_hamiltonian/full` falhou antes de treinar devido
à configuração MKL/OpenMP do host. A execução válida está nesta pasta; o runner
fixa MKL_THREADING_LAYER=GNU para usar o OpenMP compatível com o PyTorch.

Acompanhar:

```bash
tail -f results_hamiltonian/full_run/current.log results_hamiltonian/full_run/minimize.log results_hamiltonian/full_run/supervisor.log
```

Quando `both.log` aparecer, acompanhar também esse arquivo.

Repetir sem sobrescrever:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_hamiltonian_full.py --launch --out results_hamiltonian/full_repeat
```

Regerar o relatório após completar:

```bash
python run_hamiltonian_full.py --arm report --out results_hamiltonian/full_run
```
