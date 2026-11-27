# Ablação curta: comparação discreta do Hamiltoniano

Checkpoint inicial: `results_sampling/full/adaptive/mionet.pt`.
Mesma seed, Adam novo e LR=1e-5 em todas as variantes. Duas épocas,
quatro passos por época. Warmup e ramp desativados igualmente para ativar
a loss atual completa, incluindo replay/custo, desde a primeira atualização.
T=2 s, dt=.0025 s, 40 elementos, 800 passos, todos os 12 casos de validação.
A época zero permanece candidata. Seleção por custo médio fechado de validação.
IPOPT reutilizado do dataset compatível. Hashes estão em `manifest.json`.

| Caso | IPOPT | Atual | Minimização | Ambos |
|---|---:|---:|---:|---:|
| 29 | 0.441539 | 0.620407 | 0.604103 | 0.612502 |
| 30 | 0.914277 | 2.219838 | 2.218461 | 2.213578 |
| 9 | 2.145608 | 4.242173 | 4.291890 | 4.260631 |
| 85 | 0.233418 | 1.161457 | 1.151003 | 1.155785 |
| 80 | 2.340052 | 2.499256 | 2.493371 | 2.496276 |
| 31 | 1.336561 | 1.640550 | 1.640139 | 1.641691 |
| 72 | 2.591925 | 4.231325 | 4.258695 | 4.247546 |
| 19 | 0.471974 | 2.332983 | 2.364511 | 2.352904 |
| 4 | 0.957637 | 1.711875 | 1.696725 | 1.697528 |
| 40 | 0.905931 | 1.655254 | 1.611743 | 1.631851 |
| 11 | 0.190560 | 0.296338 | 0.293825 | 0.295448 |
| 0 | 0.480025 | 1.443791 | 1.455972 | 1.453939 |

| Variante | alpha | beta | Época selecionada | J inicial | J selecionado | J último | IPOPT |
|---|---:|---:|---:|---:|---:|---:|---:|
| current | 0.0 | 0.0 | 2 | 2.027186 | 2.004604 | 2.004604 | 1.084125 |
| minimize | 1.0 | 0.0 | 2 | 2.027186 | 2.006703 | 2.006703 | 1.084125 |
| both | 1.0 | 10.0 | 2 | 2.027186 | 2.004973 | 2.004973 | 1.084125 |

## Estatísticas dos minibatches de melhoria

| Variante | Época | Média ΔH | Média ReLU | Fração ΔH>0 | RMSE crítico reservado |
|---|---:|---:|---:|---:|---:|
| minimize | 1 | -0.00009351 | 0.00000393 | 8.89% | 0.070882 |
| minimize | 2 | -0.00035486 | 0.00000855 | 11.13% | 0.030601 |
| both | 1 | -0.00009149 | 0.00000399 | 8.50% | 0.070882 |
| both | 2 | -0.00034434 | 0.00000548 | 7.91% | 0.030471 |

Neste ensaio, a loss atual teve o menor custo médio: 2.004604. Minimização e ambos ficaram respectivamente 0.1047% e 0.0184% acima. A nova loss não trouxe ganho médio neste orçamento curto, embora melhore alguns casos.

As estatísticas Hamiltonianas usam o crítico aproximado nos minibatches de treino,
não o valor exato. São observadas ao longo da atualização de cada época.
O RMSE reservado mede interpolação de retornos de continuações da política anterior,
com correlação temporal; não é teste independente de generalização do crítico.
Este ensaio tem oito atualizações e uma seed: verifica implementação e comportamento
local, sem demonstrar convergência, estabilidade ou superioridade da nova loss.
O custo de validação é o critério final; redução estimada de Delta H não basta.

## Reprodução

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest test_mionet_hamiltonian test_mionet test_mionet_additive test_mionet_sampling -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python compare_mionet_hamiltonian.py --checkpoint results_sampling/full/adaptive/mionet.pt --dataset results_mionet/dataset.npz --epochs 2 --steps 4 --critic-steps 400 --out results_hamiltonian/repeat
```

Documentação: `MIONET_HAMILTONIAN.md`. Configuração JSON para rodada isolada:
`config_mionet_hamiltonian_short.json`. Cada variante preserva checkpoints,
configuração resolvida, histórico, métricas por caso e resumo. `comparison.csv`
inclui selecionado e último nos mesmos 12 casos.
