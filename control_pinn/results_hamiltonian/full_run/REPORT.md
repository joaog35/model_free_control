# Comparação completa da loss Hamiltoniana

1000 épocas × 20 passos = 20000 atualizações por variante, sem parada antecipada.
Mesmo checkpoint inicial, seed, normalizações, loss auxiliar e orçamento do ator.
Política anterior congelada durante a rodada; crítico escalar reavaliado a cada época nos braços ativos.
T=2.0, dt=0.0025, 40 elementos.
Adam novo, LR=0.0001 até 1e-05.
Sem DAgger; alpha/beta: atual=(0,0), minimização=(1,0), ambos=(1,10).
Seleção pelo custo fechado médio nos 12 casos de validação, incluindo a época zero.
Teste reportado depois da seleção. IPOPT do dataset original compatível.
Custos na convenção sum do simulador. Hashes e dispositivos em manifest.json.

## validation

| Caso | IPOPT | Atual | Minimização | Ambos |
|---|---:|---:|---:|---:|
| 29 | 0.441539 | 0.655149 | 0.534276 | 0.544356 |
| 30 | 0.914277 | 2.620968 | 2.795513 | 2.567439 |
| 9 | 2.145608 | 3.379261 | 3.869605 | 3.375683 |
| 85 | 0.233418 | 0.758577 | 1.220764 | 1.059558 |
| 80 | 2.340052 | 2.382953 | 2.398872 | 2.408797 |
| 31 | 1.336561 | 1.740996 | 1.835898 | 1.780900 |
| 72 | 2.591925 | 4.929252 | 4.358840 | 4.731653 |
| 19 | 0.471974 | 3.521789 | 2.905968 | 3.111079 |
| 4 | 0.957637 | 1.339196 | 1.341533 | 1.411530 |
| 40 | 0.905931 | 1.166139 | 1.080403 | 1.201329 |
| 11 | 0.190560 | 0.213347 | 0.232009 | 0.227202 |
| 0 | 0.480025 | 1.105915 | 1.515000 | 1.336897 |

| Variante | Época | J selecionado | IPOPT | Gap | J último | Tempo treino (min) |
|---|---:|---:|---:|---:|---:|---:|
| current | 140 | 1.984461 | 1.084125 | 0.900335 | 2.239813 | 64.51 |
| minimize | 210 | 2.007389 | 1.084125 | 0.923263 | 2.018019 | 88.20 |
| both | 130 | 1.979701 | 1.084125 | 0.895576 | 2.047657 | 85.88 |

Redução de J de minimize contra a loss atual: -1.16%.

Redução de J de both contra a loss atual: 0.24%.
## test

| Caso | IPOPT | Atual | Minimização | Ambos |
|---|---:|---:|---:|---:|
| 63 | 0.966466 | 2.825845 | 2.406553 | 2.505911 |
| 27 | 0.409652 | 1.525914 | 1.706274 | 1.831805 |
| 47 | 0.221690 | 1.733208 | 1.329382 | 2.000612 |
| 73 | 1.484493 | 2.453164 | 2.663512 | 2.571113 |
| 46 | 0.993257 | 1.095697 | 1.073527 | 1.088513 |
| 59 | 0.725858 | 1.153552 | 0.985101 | 1.093561 |
| 68 | 0.064057 | 0.844430 | 0.667681 | 0.964624 |
| 52 | 0.190147 | 0.326571 | 0.407267 | 0.448752 |
| 15 | 0.311974 | 1.764607 | 2.048172 | 1.889148 |
| 54 | 1.535497 | 1.986044 | 2.005674 | 1.995127 |
| 32 | 0.867218 | 1.842310 | 1.978350 | 1.793390 |
| 67 | 0.204040 | 9.159672 | 7.254411 | 9.030360 |

| Variante | Época | J selecionado | IPOPT | Gap | J último | Tempo treino (min) |
|---|---:|---:|---:|---:|---:|---:|
| current | 140 | 2.225918 | 0.664529 | 1.561389 | 2.236242 | 64.51 |
| minimize | 210 | 2.043825 | 0.664529 | 1.379296 | 1.975689 | 88.20 |
| both | 130 | 2.267743 | 0.664529 | 1.603214 | 2.121079 | 85.88 |

Redução de J de minimize contra a loss atual: 8.18%.

Redução de J de both contra a loss atual: -1.88%.

## Estatísticas Hamiltonianas na época selecionada

| Variante | Época | Média ΔH | Média ReLU | Fração positiva | RMSE crítico reservado |
|---|---:|---:|---:|---:|---:|
| minimize | 210 | -0.00469104 | 0.00032290 | 28.28% | 0.021049 |
| both | 130 | -0.00325616 | 0.00010925 | 10.02% | 0.033776 |

As estatísticas Hamiltonianas são estimativas de minibatches. O RMSE do crítico mede interpolação de continuações de treino temporalmente correlacionadas. Uma seed e uma rodada não estabelecem robustez estatística nem garantias de estabilidade.

## Reprodução

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_hamiltonian_full.py --launch --out results_hamiltonian/full_repeat
```

O supervisor usa duas GPUs, registra PIDs/saídas e gera este relatório automaticamente após todos os braços. Pode-se executar cada braço separadamente com --arm current|minimize|both --device cuda:0 e finalizar com --arm report.
