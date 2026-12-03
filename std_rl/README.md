# Van der Pol linearizado

O experimento usa a linearização na origem com discretização ZOH, ajuste por RLS e referência de Riccati. O preset [rls.json](rls.json) contém `mu=1`, `dt=0.1 s`, 150 passos, `initial=[1,0]`, `reference=[0,0]`, `gamma=1`, `Q=2I`, `R=1` e os parâmetros do ajuste, incluindo seed 123. O ganho padrão é o último do arquivo [dados.npz](results_section3/dados.npz).

A partir da raiz do repositório:

```bash
python std_rl/section3_lqr.py --mode eval --output-dir /tmp/lqr
python std_rl/section3_lqr.py --compare --config std_rl/rls.json --output-dir /tmp/lqr-comparacao
python std_rl/section3_lqr.py --mode train_eval --config std_rl/rls.json --checkpoint-dir /tmp/lqr-ganhos --output-dir /tmp/lqr-treino
python std_rl/section3_lqr.py --results DIRETORIO_IMPRESSO --output-dir /tmp/lqr-figuras
```

| Opção | Padrão |
| --- | --- |
| `--config` | `std_rl/rls.json` |
| `--mode` | `eval`; também aceita `train` e `train_eval` |
| `--algorithm` | `rls`; aceita `riccati` em avaliação |
| `--compare` | Desativado; compara RLS e Riccati quando fornecido |
| `--weights`, `--rls-weights` | Ganho arquivado acima |
| `--output-dir`, `--checkpoint-dir` | `runs/results` e `runs/checkpoints` |
| `--initialization`, `--initial-checkpoint` | `scratch` e nenhum arquivo; use `warm_start` para iniciar com um ganho salvo |
| `--device`, `--case` | `cpu` e condição inicial do JSON |
| `--results` | Ausente na execução de simulação; obrigatório para regenerar figuras |

O custo é uma soma discreta com o desconto do JSON. As figuras padrão são PNG e PDF, a 160 dpi. A regeneração exige o diretório de saída e aceita `--config` opcional com opções gráficas. Dependências em CPU são NumPy, SciPy, pandas e Matplotlib. Veja os [artefatos originais](results_section3/README.md).
