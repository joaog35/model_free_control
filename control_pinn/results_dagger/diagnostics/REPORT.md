# Diagnósticos de avaliação da MIONet / DAgger

Execução sem treino, `model.eval()` e inferência sem gradientes. Configuração principal:
T=2 s, dt=0.0025 s, 800 passos, 40 elementos. Troca no passo 80 (t=0.2 s).
Coestado reconstruído, ator aditivo. Casos: primeiros quatro índices da partição
original de validação; nenhum caso foi escolhido pelo resultado.

Antes: `results_sampling/full/adaptive/mionet.pt`.
Depois: `results_dagger/full/dagger/mionet.pt`, época selecionada 440.
Os hashes dos checkpoints, dataset e rótulos estão em `results.json`.
O IPOPT completo é a trajetória original existente, reaplicada no FEM e
verificada contra estados e custo armazenados. Não é necessário resolvê-la novamente.
O híbrido aplica as primeiras 80 ações dessa solução e passa o estado FEM
realmente alcançado à rede. Todas as ações são limitadas antes da transição.
A referência futura e o tempo restante usam o índice original em todas as avaliações.

## Teste 1

48 rótulos históricos em treino e 16 novos rótulos em validação. Cada checkpoint
é avaliado no mesmo par de estados por rótulo. Os novos rótulos são obtidos
reotimizando sufixos a partir dos estados do rollout anterior ao DAgger,
com referência, forçamento e T originais. A seleção usa dois passos iniciais,
um de maior desvio e um posterior; o maior desvio também pode cair no início.
Os 16 rótulos de validação não foram usados para treino nem seleção de checkpoint.
`actions.csv` identifica cada caso/passo, uso no fine-tuning e número de sorteios
até a época selecionada, reconstruído com o RNG e a ordem do código de treino.
Todos os 48 rótulos históricos tiveram sorteios antes da época 440.

RMS espacial: raiz da média dos quadrados nas 40 células uniformes, em unidades
normalizadas de ação (multiplicar por 100000 para A/m²). A agregação abaixo é
raiz da média dos RMS espaciais ao quadrado, com peso igual para cada rótulo.

| Partição | Checkpoint | Trecho | n | Δu* | Erro no estado ótimo | Δu previsto | Erro da correção |
|---|---|---|---:|---:|---:|---:|---:|
| training | before | initial | 29 | 0.200574 | 0.061403 | 0.060303 | 0.170906 |
| training | before | remaining | 19 | 0.257854 | 0.031591 | 0.025389 | 0.236700 |
| training | after | initial | 29 | 0.200574 | 0.053287 | 0.138961 | 0.080279 |
| training | after | remaining | 19 | 0.257854 | 0.049163 | 0.202391 | 0.085529 |
| validation | before | initial | 10 | 0.347602 | 0.116577 | 0.086094 | 0.291371 |
| validation | before | remaining | 6 | 0.347649 | 0.042787 | 0.038172 | 0.317135 |
| validation | after | initial | 10 | 0.347602 | 0.149140 | 0.174593 | 0.214239 |
| validation | after | remaining | 6 | 0.347649 | 0.137674 | 0.179909 | 0.280048 |

## Teste 2

Custos na convenção principal `sum`, sem multiplicar por dt. Rastreamento é somente campo magnético (q_potential=0); peso terminal=0. Gap=J−J_IPOPT.

| Caso | Checkpoint | Rollout | J | Campo | Esforço | Gap | Recuperação |
|---|---|---|---:|---:|---:|---:|---:|
| 29 | before | ipopt | 0.441539 | 0.381074 | 0.060465 | 0.000000 | — |
| 29 | before | network | 0.773610 | 0.722781 | 0.050829 | 0.332071 | — |
| 29 | before | hybrid | 0.736519 | 0.675351 | 0.061168 | 0.294980 | 11.17% |
| 29 | after | ipopt | 0.441539 | 0.381074 | 0.060465 | 0.000000 | — |
| 29 | after | network | 0.543153 | 0.491338 | 0.051815 | 0.101614 | — |
| 29 | after | hybrid | 0.510945 | 0.449087 | 0.061858 | 0.069406 | 31.70% |
| 30 | before | ipopt | 0.914277 | 0.840043 | 0.074234 | 0.000000 | — |
| 30 | before | network | 2.202018 | 2.143102 | 0.058916 | 1.287741 | — |
| 30 | before | hybrid | 1.810532 | 1.734230 | 0.076302 | 0.896255 | 30.40% |
| 30 | after | ipopt | 0.914277 | 0.840043 | 0.074234 | 0.000000 | — |
| 30 | after | network | 2.360386 | 2.292451 | 0.067935 | 1.446109 | — |
| 30 | after | hybrid | 2.175314 | 2.097275 | 0.078039 | 1.261037 | 12.80% |
| 9 | before | ipopt | 2.145608 | 2.005260 | 0.140348 | 0.000000 | — |
| 9 | before | network | 3.935472 | 3.809146 | 0.126326 | 1.789865 | — |
| 9 | before | hybrid | 3.747206 | 3.608948 | 0.138258 | 1.601598 | 10.52% |
| 9 | after | ipopt | 2.145608 | 2.005260 | 0.140348 | 0.000000 | — |
| 9 | after | network | 3.682018 | 3.559858 | 0.122160 | 1.536410 | — |
| 9 | after | hybrid | 3.445792 | 3.306757 | 0.139035 | 1.300184 | 15.38% |
| 85 | before | ipopt | 0.233418 | 0.182770 | 0.050647 | 0.000000 | — |
| 85 | before | network | 1.299250 | 1.264496 | 0.034754 | 1.065832 | — |
| 85 | before | hybrid | 1.093043 | 1.041573 | 0.051470 | 0.859625 | 19.35% |
| 85 | after | ipopt | 0.233418 | 0.182770 | 0.050647 | 0.000000 | — |
| 85 | after | network | 1.051182 | 0.998911 | 0.052271 | 0.817765 | — |
| 85 | after | hybrid | 0.791094 | 0.738531 | 0.052562 | 0.557676 | 31.80% |

Recuperação calculada apenas se o gap original excede max(1e-7, 100*tol_IPOPT*max(1,abs(J_IPOPT))).

## Evolução após a troca

| Caso | Checkpoint | Gap t=.2 | Gap t=.4 | Gap t=1 | Gap t=2 |
|---|---|---:|---:|---:|---:|
| 29 | before | 0.000000 | 0.008467 | 0.115890 | 0.294980 |
| 29 | after | 0.000000 | 0.001715 | 0.027762 | 0.069406 |
| 30 | before | 0.000000 | 0.039093 | 0.306045 | 0.896255 |
| 30 | after | 0.000000 | 0.032943 | 0.422366 | 1.261037 |
| 9 | before | 0.000000 | 0.027254 | 0.280875 | 1.601598 |
| 9 | after | 0.000000 | 0.039671 | 0.497872 | 1.300184 |
| 85 | before | 0.000000 | 0.104077 | 0.373942 | 0.859625 |
| 85 | after | 0.000000 | 0.107433 | 0.371668 | 0.557676 |

![Gap acumulado](gap_over_time.png)

## Leitura

Erro da correção em training/initial: redução de 53.03%.

Erro da correção em training/remaining: redução de 63.87%.

Erro da correção em validation/initial: redução de 26.47%.

Erro da correção em validation/remaining: redução de 11.69%.

before: médias IPOPT=0.933710, rede=2.052588, híbrido=1.846825; recuperação agregada=18.39% (razão de somas de gaps).

after: médias IPOPT=0.933710, rede=1.909185, híbrido=1.730786; recuperação agregada=18.29% (razão de somas de gaps).

O DAgger melhorou a resposta aos desvios nos pares medidos, inclusive em validação.
A mudança ótima é relevante e a rede anterior reage pouco. Porém o erro no estado
ótimo de validação aumenta após DAgger, principalmente no restante do horizonte.
Melhor sensibilidade ao desvio não implica melhor ação absoluta em todo estado:
o custo piorou no caso 30. A melhora nos rótulos de treino é maior e não deve ser
interpretada como generalização. Quatro casos e uma coleta não estabelecem robustez
estatística nem isolam o efeito dos rótulos das demais atualizações do fine-tuning.

O híbrido reduz o excesso de custo nos quatro casos antes e depois, mas mantém
um gap substancial. As curvas e os marcos temporais mostram quanto se acumula
novamente após a troca; iniciar próximo à trajetória ótima não elimina os erros
de controle subsequentes.

## Reprodução

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python diagnose_mionet_dagger.py --before results_sampling/full/adaptive/mionet.pt --after results_dagger/full/dagger/mionet.pt --dataset results_mionet/dataset.npz --labels results_dagger/pilot/collection/labels.npz --cases 4 --out results_dagger/diagnostics
```

O comando reaproveita os 16 novos rótulos se o cache e hashes corresponderem.
Use outro `--out` para repetir a reotimização sem cache. Nenhum checkpoint é escrito.
Arquivos: `actions.csv`, `action_summary.csv`, `rollouts.csv`, `gap_over_time.csv`,
`hybrid_gap_landmarks.csv`, `gap_over_time.png`, `results.json` e trajetórias NPZ.
