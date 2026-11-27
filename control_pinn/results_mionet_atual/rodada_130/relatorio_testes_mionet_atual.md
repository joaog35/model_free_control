# Testes da MIONet atual: ablações e intervenções nos estados visitados

## Protocolo registrado antes dos resultados

Política anterior congelada e inicialização: `results_sampling/full/adaptive/mionet.pt`.
Referência de configuração: `results_hamiltonian/full_run/both/config_mionet_resolved.json`.
Cada braço usa 130 épocas × 20 passos = **2600 atualizações do ator**, sem parada
antecipada. Seeds 10 e 11; mesmos splits, normalizações, amostragem adaptativa,
replay, losses auxiliares e cadência de validação a cada 10 épocas.
A seleção inclui o checkpoint inicial e usa somente custo fechado médio de validação.
Os 12 casos são [29, 30, 9, 85, 80, 31, 72, 19, 4, 40, 11, 0]; a seed do split original é 42.
T=2 s, dt=.0025 s, 40 elementos, 800 passos, ações limitadas a ±1, gamma=1,
terminal_weight=0, convenção de custo `sum`. Não há DAgger neste treino.

A=(alpha=0,beta=0); B=(1,0); C=(1,10). Coestado e otimalidade permanecem
ativos em A. O crítico escalar é criado, ajustado e consultado somente em B/C:
400 updates por época, mesma regra de replay/vizinhanças em quatro casos de treino.
D_no_state é A com somente state_weight=0, preservando os demais termos.
Controle=1, estado=1 (ou 0 em D), custo=.25, gap²=.25, otimalidade=.1.
Warmup/ramp da loss são zero; warmup da amostragem adaptativa é cinco épocas.
Adam novo, LR=1e-4 até 1e-5. O cosseno percorre essas 130 épocas em todos os braços:
não se trata de reutilizar o prefixo de uma execução com scheduler de 1000 épocas.
Normalizações do checkpoint inicial são preservadas. Delta_H não recebe
normalização adicional; os demais termos seguem a configuração base.

**Regra de competitividade pré-registrada:** A deve ficar até 2% acima da melhor
média de B/C na seed 10. Resultado: A=2.027186, melhor B/C=2.027186;
A competitiva=True. A decisão e a margem estão em
`competitive_decision.json`; por essa regra a ablação de estado foi
executada nas duas seeds.
As três variantes A/B/C foram repetidas na seed 11, não apenas a vencedora.

## Teste rápido e rastreabilidade dos críticos

O teste rápido rodou A/B/C por uma época e duas atualizações em configuração
principal. Em A, um mock que rejeita a criação de HamiltonianRound confirmou
que nenhum crítico escalar foi criado. Os contadores de treino/consulta ficaram
zero. B/C passaram na verificação do pareamento dos checkpoints.
`smoke_checks.json` e `smoke/*/worker_checks.json` preservam as verificações.

Agora cada ator selecionado em B/C tem `value_critic_selected.pt`, com state_dict,
normalizações, hash do ator, hash da política anterior, actor_epoch e evaluation_epoch.
Os pesos são copiados e não são sobrescritos por avaliações de épocas posteriores.
Quando a seleção mantém a época zero, salva-se o crítico avaliado antes do primeiro
update, com actor_epoch=0 e evaluation_epoch=1; isso é identificado explicitamente.
O arquivo `value_critic.pt` continua sendo a avaliação mais recente, separado do par.
A/D não possuem esses arquivos de valor. Testes unitários cobrem preservação do par,
F não linear no estado/controle, alinhamento temporal, desconto e terminal.

## 1. Resultado das ablações

Valores menores de J são melhores. Diferenças pareadas são variante−A em cada
mesmo caso; valores negativos favorecem a variante. P90 usa interpolação linear
nos 12 valores pareados. Todos os resultados desta tabela são de validação.

| Seed | Variante | Época | J médio | J mediano | ΔJ médio vs A | ΔJ mediano | P90 ΔJ | Treino (min) | GPU pico alocado (MiB) | CPU pico RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | A | 0 | 2.027186 | 1.969373 | 0.000000 | 0.000000 | 0.000000 | 8.37 | 475.5 | 2178.9 |
| 10 | B | 0 | 2.027186 | 1.969373 | 0.000000 | 0.000000 | 0.000000 | 11.47 | 730.6 | 2408.1 |
| 10 | C | 0 | 2.027186 | 1.969373 | 0.000000 | 0.000000 | 0.000000 | 11.46 | 730.6 | 2420.1 |
| 10 | D_no_state | 0 | 2.027186 | 1.969373 | 0.000000 | 0.000000 | 0.000000 | 8.27 | 475.5 | 2191.0 |
| 11 | A | 0 | 2.027186 | 1.969373 | 0.000000 | 0.000000 | 0.000000 | 8.40 | 475.5 | 2188.5 |
| 11 | B | 0 | 2.027186 | 1.969373 | 0.000000 | 0.000000 | 0.000000 | 11.61 | 730.6 | 2408.1 |
| 11 | C | 20 | 2.021324 | 1.673966 | -0.005862 | -0.127510 | 0.419882 | 11.66 | 730.6 | 2409.5 |
| 11 | D_no_state | 0 | 2.027186 | 1.969373 | 0.000000 | 0.000000 | 0.000000 | 8.27 | 475.5 | 2189.1 |

Tempos de treino sincronizam CUDA no começo/fim e incluem ajuste do crítico, validações e salvamentos durante o loop. `worker_minutes` inclui carregamento e avaliações finais. Memória GPU é o pico do alocador PyTorch durante o loop, após reset das estatísticas; memória reservada também está em `ablation_summary.csv`. CPU RSS é o pico do processo até o fim do treino e inclui importações/dados. Jobs executados simultaneamente em GPUs separadas; tempos são de parede por processo, não tempo de GPU exclusivo.

| Seed | Variante | Crítico escalar | Updates escalares | Consultas | Tempo refresh (s) | Tempo consultas (s) |
|---|---|---|---:|---:|---:|---:|
| 10 | A | False | 0 | 0 | 0.00 | 0.00 |
| 10 | B | True | 52000 | 2600 | 126.50 | 58.64 |
| 10 | C | True | 52000 | 2600 | 126.91 | 58.31 |
| 10 | D_no_state | False | 0 | 0 | 0.00 | 0.00 |
| 11 | A | False | 0 | 0 | 0.00 | 0.00 |
| 11 | B | True | 52000 | 2600 | 128.03 | 60.45 |
| 11 | C | True | 52000 | 2600 | 128.44 | 60.29 |
| 11 | D_no_state | False | 0 | 0 | 0.00 | 0.00 |

A coluna consultas conta chamadas em lote do termo de melhoria: cada chamada compara os dois sucessores e pode realizar duas avaliações da rede de valor. A vale zero em ambas as contagens. Os tempos dos subcomponentes são de parede e podem se sobrepor à execução assíncrona de CUDA; não devem ser somados como tempos exclusivos de kernels. A remoção do crítico é comprovada também pela ausência de criação, updates e consultas, além das diferenças medidas de tempo e memória.

Seed 10: A economizou 27.0% do tempo e 34.9% do pico GPU em relação a B; diferença de J de A contra B: +0.00%.

Seed 10: A economizou 27.0% do tempo e 34.9% do pico GPU em relação a C; diferença de J de A contra C: +0.00%.

Seed 11: A economizou 27.7% do tempo e 34.9% do pico GPU em relação a B; diferença de J de A contra B: +0.00%.

Seed 11: A economizou 28.0% do tempo e 34.9% do pico GPU em relação a C; diferença de J de A contra C: +0.29%.

### Seleção versus última época

| Seed | Variante | Melhor época | J selecionado | J época 130 |
|---|---|---:|---:|---:|
| 10 | A | 0 | 2.027186 | 2.261062 |
| 10 | B | 0 | 2.027186 | 2.208429 |
| 10 | C | 0 | 2.027186 | 2.172763 |
| 10 | D_no_state | 0 | 2.027186 | 2.268904 |
| 11 | A | 0 | 2.027186 | 2.226262 |
| 11 | B | 0 | 2.027186 | 2.206867 |
| 11 | C | 20 | 2.021324 | 2.121427 |
| 11 | D_no_state | 0 | 2.027186 | 2.253784 |

Mantiveram a inicialização: seed 10 / A, seed 10 / B, seed 10 / C, seed 10 / D_no_state, seed 11 / A, seed 11 / B, seed 11 / D_no_state. Nesses braços, a competitividade não é evidência de um refinamento melhor: nenhuma atualização foi aceita pelo critério de validação. As 2600 atualizações foram executadas mesmo assim e seu custo foi medido.

### Diferenças pareadas que isolam cada retirada

| Seed | Comparação | Média ΔJ | Mediana ΔJ | P90 ΔJ | Casos melhores /12 |
|---|---|---:|---:|---:|---:|
| 10 | B - A | 0.000000 | 0.000000 | 0.000000 | 0 |
| 10 | C - A | 0.000000 | 0.000000 | 0.000000 | 0 |
| 10 | C - B | 0.000000 | 0.000000 | 0.000000 | 0 |
| 10 | D_no_state - A | 0.000000 | 0.000000 | 0.000000 | 0 |
| 11 | B - A | 0.000000 | 0.000000 | 0.000000 | 0 |
| 11 | C - A | -0.005862 | -0.127510 | 0.419882 | 8 |
| 11 | C - B | -0.005862 | -0.127510 | 0.419882 | 8 |
| 11 | D_no_state - A | 0.000000 | 0.000000 | 0.000000 | 0 |

### Custo por caso e destaque do caso 19

Seed 10:

| Caso | IPOPT | A | B | C | D_no_state |
|---|---:|---:|---:|---:|---:|
| 29 | 0.441539 | 0.773609 | 0.773609 | 0.773609 | 0.773609 |
| 30 | 0.914277 | 2.202018 | 2.202018 | 2.202018 | 2.202018 |
| 9 | 2.145608 | 3.935470 | 3.935470 | 3.935470 | 3.935470 |
| 85 | 0.233418 | 1.299250 | 1.299250 | 1.299250 | 1.299250 |
| 80 | 2.340052 | 2.570119 | 2.570119 | 2.570119 | 2.570119 |
| 31 | 1.336561 | 1.678361 | 1.678361 | 1.678361 | 1.678361 |
| 72 | 2.591925 | 4.064284 | 4.064284 | 4.064284 | 4.064284 |
| **19** | 0.471974 | 2.112613 | 2.112613 | 2.112613 | 2.112613 |
| 4 | 0.957637 | 1.867843 | 1.867843 | 1.867843 | 1.867843 |
| 40 | 0.905931 | 2.070903 | 2.070903 | 2.070903 | 2.070903 |
| 11 | 0.190560 | 0.332702 | 0.332702 | 0.332702 | 0.332702 |
| 0 | 0.480025 | 1.419065 | 1.419065 | 1.419065 | 1.419065 |

Seed 11:

| Caso | IPOPT | A | B | C | D_no_state |
|---|---:|---:|---:|---:|---:|
| 29 | 0.441539 | 0.773609 | 0.773609 | 0.508153 | 0.773609 |
| 30 | 0.914277 | 2.202018 | 2.202018 | 2.525550 | 2.202018 |
| 9 | 2.145608 | 3.935470 | 3.935470 | 4.032922 | 3.935470 |
| 85 | 0.233418 | 1.299250 | 1.299250 | 0.833477 | 1.299250 |
| 80 | 2.340052 | 2.570119 | 2.570119 | 2.421571 | 2.570119 |
| 31 | 1.336561 | 1.678361 | 1.678361 | 1.650747 | 1.678361 |
| 72 | 2.591925 | 4.064284 | 4.064284 | 4.494872 | 4.064284 |
| **19** | 0.471974 | 2.112613 | 2.112613 | 3.512622 | 2.112613 |
| 4 | 0.957637 | 1.867843 | 1.867843 | 1.697184 | 1.867843 |
| 40 | 0.905931 | 2.070903 | 2.070903 | 1.196423 | 2.070903 |
| 11 | 0.190560 | 0.332702 | 0.332702 | 0.226230 | 0.332702 |
| 0 | 0.480025 | 1.419065 | 1.419065 | 1.156141 | 1.419065 |

Caso 19 histórico: inicial=2.112614, candidata da época 130=3.111078, IPOPT=0.471974. Comparar com as linhas em destaque acima; as novas execuções têm scheduler de 130 épocas e não precisam reproduzir o checkpoint histórico.

Custos médios no split de teste, avaliados após a seleção por validação (não usados na regra de competitividade):

| Seed | Variante | J teste | IPOPT teste |
|---|---|---:|---:|
| 10 | A | 2.625250 | 0.664529 |
| 10 | B | 2.625250 | 0.664529 |
| 10 | C | 2.625250 | 0.664529 |
| 10 | D_no_state | 2.625250 | 0.664529 |
| 11 | A | 2.625250 | 0.664529 |
| 11 | B | 2.625250 | 0.664529 |
| 11 | C | 2.341823 | 0.664529 |
| 11 | D_no_state | 2.625250 | 0.664529 |

![Históricos de validação](validacao_ablacoes.png)

## 2. Intervenções independentes com ações IPOPT

Cada intervenção parte do estado realmente visitado pela política naquele
corte, com referência, forçamento e instante absoluto originais. A continuação
base permanece na própria rede. A intervenção aplica 1 ou 8 ações da sequência
IPOPT reotimizada a partir do mesmo estado e depois volta à mesma rede.
Cada corte é independente; intervenções em 5/10/25% não são acumuladas entre si.
O bloco de oito passos dura 0,02 s; um passo dura 0,0025 s.

Usou-se `diagnostico_mionet.py` para a configuração/dados e os rollouts históricos
compatíveis, verificados por hashes e estados. Os caches antigos tinham só a
primeira ação; foi necessário resolver novamente para obter as oito ações.
A primeira ação e o custo do sufixo foram conferidos contra o cache existente.
Quando um checkpoint selecionado tem exatamente os mesmos pesos, buffers e
configuração de inferência da política histórica, as sequências de oito ações
são reutilizadas após verificar estados e hashes. Essas repetições não são
evidências independentes de ganho; a equivalência consta nos metadados.
Sequências, estados, hashes, status, tempo e resíduos estão em
`interventions/sequence_*.npz`. Nenhum desses rótulos de validação entra em treino.
As finalistas são A e a melhor entre B/C em cada seed, mais D quando executada.

As continuações e o FEM são avaliados em float64 para evitar cancelamento em
pequenas diferenças; os pesos dos checkpoints são os mesmos. Isso pode produzir
pequenos desvios em relação às tabelas float32 do treino. O núcleo
`intervention_returns` só usa F_k, custo escalar, terminal e política, permitindo
reutilização com dinâmica não linear (coberta por teste sintético).

Recuperação relativa ao corte = J_rede_restante − J_intervenção_restante.
Recuperação no custo completo = gamma^k × recuperação relativa. A fração divide
a recuperação completa pelo gap completo daquela política/caso, se maior que
max(1e-7,100*tol_IPOPT*max(1,|J_IPOPT|)). Como gamma=1 neste benchmark, as duas
recuperações coincidem. Frações abaixo são médias das razões por caso, não razão
de médias. Ganhos não são somáveis entre cortes. Tolerância também define se
uma intervenção é considerada benéfica. A continuação sem intervenção foi
conferida contra o rollout completo em todos os cortes.

| Política | Corte | Bloco | Média recuperada | Mediana | P10 | P90 | Casos benéficos /12 | Fração média do gap | rho Spearman erro/ganho |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| historical_previous | 5% | 1 | 0.045081 | 0.026049 | 0.003000 | 0.132749 | 12 | 3.91% | 0.951 |
| historical_previous | 5% | 8 | 0.125101 | 0.070436 | 0.006629 | 0.361274 | 12 | 10.40% | 0.937 |
| historical_previous | 10% | 1 | 0.029774 | 0.018419 | 0.001834 | 0.077799 | 12 | 2.60% | 0.979 |
| historical_previous | 10% | 8 | 0.092530 | 0.054691 | 0.004171 | 0.250622 | 12 | 7.69% | 0.937 |
| historical_previous | 25% | 1 | 0.021352 | 0.015271 | 0.002998 | 0.050613 | 12 | 2.12% | 0.909 |
| historical_previous | 25% | 8 | 0.061678 | 0.044824 | 0.010975 | 0.124983 | 12 | 6.37% | 0.937 |
| historical_candidate | 5% | 1 | 0.049200 | 0.014089 | 0.000377 | 0.166877 | 12 | 3.69% | 0.993 |
| historical_candidate | 5% | 8 | 0.164157 | 0.040711 | 0.001415 | 0.533823 | 12 | 11.93% | 0.993 |
| historical_candidate | 10% | 1 | 0.038315 | 0.012026 | 0.000285 | 0.114356 | 11 | 2.89% | 0.979 |
| historical_candidate | 10% | 8 | 0.140898 | 0.037353 | 0.000742 | 0.462613 | 11 | 9.78% | 0.972 |
| historical_candidate | 25% | 1 | 0.027480 | 0.007833 | 0.000126 | 0.090250 | 11 | 2.09% | 0.979 |
| historical_candidate | 25% | 8 | 0.076948 | 0.032632 | 0.000706 | 0.249058 | 12 | 6.10% | 0.986 |
| seed_10_A | 5% | 1 | 0.045081 | 0.026049 | 0.003000 | 0.132749 | 12 | 3.91% | 0.951 |
| seed_10_A | 5% | 8 | 0.125101 | 0.070436 | 0.006629 | 0.361274 | 12 | 10.40% | 0.937 |
| seed_10_A | 10% | 1 | 0.029774 | 0.018419 | 0.001834 | 0.077799 | 12 | 2.60% | 0.979 |
| seed_10_A | 10% | 8 | 0.092530 | 0.054691 | 0.004171 | 0.250622 | 12 | 7.69% | 0.937 |
| seed_10_A | 25% | 1 | 0.021352 | 0.015271 | 0.002998 | 0.050613 | 12 | 2.12% | 0.909 |
| seed_10_A | 25% | 8 | 0.061678 | 0.044824 | 0.010975 | 0.124983 | 12 | 6.37% | 0.937 |
| seed_10_B | 5% | 1 | 0.045081 | 0.026049 | 0.003000 | 0.132749 | 12 | 3.91% | 0.951 |
| seed_10_B | 5% | 8 | 0.125101 | 0.070436 | 0.006629 | 0.361274 | 12 | 10.40% | 0.937 |
| seed_10_B | 10% | 1 | 0.029774 | 0.018419 | 0.001834 | 0.077799 | 12 | 2.60% | 0.979 |
| seed_10_B | 10% | 8 | 0.092530 | 0.054691 | 0.004171 | 0.250622 | 12 | 7.69% | 0.937 |
| seed_10_B | 25% | 1 | 0.021352 | 0.015271 | 0.002998 | 0.050613 | 12 | 2.12% | 0.909 |
| seed_10_B | 25% | 8 | 0.061678 | 0.044824 | 0.010975 | 0.124983 | 12 | 6.37% | 0.937 |
| seed_10_D_no_state | 5% | 1 | 0.045081 | 0.026049 | 0.003000 | 0.132749 | 12 | 3.91% | 0.951 |
| seed_10_D_no_state | 5% | 8 | 0.125101 | 0.070436 | 0.006629 | 0.361274 | 12 | 10.40% | 0.937 |
| seed_10_D_no_state | 10% | 1 | 0.029774 | 0.018419 | 0.001834 | 0.077799 | 12 | 2.60% | 0.979 |
| seed_10_D_no_state | 10% | 8 | 0.092530 | 0.054691 | 0.004171 | 0.250622 | 12 | 7.69% | 0.937 |
| seed_10_D_no_state | 25% | 1 | 0.021352 | 0.015271 | 0.002998 | 0.050613 | 12 | 2.12% | 0.909 |
| seed_10_D_no_state | 25% | 8 | 0.061678 | 0.044824 | 0.010975 | 0.124983 | 12 | 6.37% | 0.937 |
| seed_11_A | 5% | 1 | 0.045081 | 0.026049 | 0.003000 | 0.132749 | 12 | 3.91% | 0.951 |
| seed_11_A | 5% | 8 | 0.125101 | 0.070436 | 0.006629 | 0.361274 | 12 | 10.40% | 0.937 |
| seed_11_A | 10% | 1 | 0.029774 | 0.018419 | 0.001834 | 0.077799 | 12 | 2.60% | 0.979 |
| seed_11_A | 10% | 8 | 0.092530 | 0.054691 | 0.004171 | 0.250622 | 12 | 7.69% | 0.937 |
| seed_11_A | 25% | 1 | 0.021352 | 0.015271 | 0.002998 | 0.050613 | 12 | 2.12% | 0.909 |
| seed_11_A | 25% | 8 | 0.061678 | 0.044824 | 0.010975 | 0.124983 | 12 | 6.37% | 0.937 |
| seed_11_C | 5% | 1 | 0.049783 | 0.015608 | 0.002689 | 0.165713 | 12 | 4.60% | 1.000 |
| seed_11_C | 5% | 8 | 0.158099 | 0.045843 | 0.007047 | 0.552321 | 12 | 13.39% | 0.979 |
| seed_11_C | 10% | 1 | 0.034373 | 0.012231 | 0.001242 | 0.120840 | 12 | 2.92% | 0.979 |
| seed_11_C | 10% | 8 | 0.128254 | 0.039241 | 0.003247 | 0.476857 | 12 | 9.92% | 0.979 |
| seed_11_C | 25% | 1 | 0.030154 | 0.014180 | 0.000262 | 0.079492 | 12 | 2.41% | 0.923 |
| seed_11_C | 25% | 8 | 0.090954 | 0.040983 | 0.001024 | 0.212169 | 11 | 7.24% | 0.923 |
| seed_11_D_no_state | 5% | 1 | 0.045081 | 0.026049 | 0.003000 | 0.132749 | 12 | 3.91% | 0.951 |
| seed_11_D_no_state | 5% | 8 | 0.125101 | 0.070436 | 0.006629 | 0.361274 | 12 | 10.40% | 0.937 |
| seed_11_D_no_state | 10% | 1 | 0.029774 | 0.018419 | 0.001834 | 0.077799 | 12 | 2.60% | 0.979 |
| seed_11_D_no_state | 10% | 8 | 0.092530 | 0.054691 | 0.004171 | 0.250622 | 12 | 7.69% | 0.937 |
| seed_11_D_no_state | 25% | 1 | 0.021352 | 0.015271 | 0.002998 | 0.050613 | 12 | 2.12% | 0.909 |
| seed_11_D_no_state | 25% | 8 | 0.061678 | 0.044824 | 0.010975 | 0.124983 | 12 | 6.37% | 0.937 |

![Distribuições históricas](intervencoes_historicas.png)

![Distribuições das finalistas](intervencoes_finalistas.png)

![Erro de ação versus ganho](erro_acao_ganho.png)

Intervenções históricas com piora mensurável: caso 29, corte 10%, bloco 1: -0.00003724; caso 29, corte 10%, bloco 8: -0.00005513; caso 80, corte 25%, bloco 1: -0.00002836. As perdas pequenas não foram truncadas para zero.

Na candidata histórica, aos 5%, os três casos com maior erro de ação recuperaram em média 0.513154 com oito ações, contra 0.001133 nos três de menor erro. A estratificação usa erro antes de observar o ganho e é descritiva nesses mesmos 12 casos, sem selecionar casos de treino. Detalhes em `interventions/error_gain_strata.csv`.

### Gap já comprometido com continuação ótima

G(k)=custo antes do corte + gamma^k J_IPOPT_restante(z_k) − J_IPOPT_completo.
Os cortes de 5/10/25% usam sufixos convergidos a partir dos estados realmente
atingidos. Em zero usa-se o custo IPOPT original compatível; no final, o gap
fechado completo. Esses extremos são identidades verificadas, sem novo solve
em k=0. O diagnóstico anterior já havia validado esse extremo por reotimização.

| Política | Corte | G médio | Fração média do gap final |
|---|---:|---:|---:|
| historical_previous | 5% | 0.107552 | 12.73% |
| historical_previous | 10% | 0.194264 | 20.23% |
| historical_previous | 25% | 0.362742 | 35.49% |
| historical_candidate | 5% | 0.112799 | 19.15% |
| historical_candidate | 10% | 0.213726 | 26.91% |
| historical_candidate | 25% | 0.425063 | 43.21% |
| seed_10_A | 5% | 0.107552 | 12.73% |
| seed_10_A | 10% | 0.194264 | 20.23% |
| seed_10_A | 25% | 0.362742 | 35.49% |
| seed_10_B | 5% | 0.107552 | 12.73% |
| seed_10_B | 10% | 0.194264 | 20.23% |
| seed_10_B | 25% | 0.362742 | 35.49% |
| seed_10_D_no_state | 5% | 0.107552 | 12.73% |
| seed_10_D_no_state | 10% | 0.194264 | 20.23% |
| seed_10_D_no_state | 25% | 0.362742 | 35.49% |
| seed_11_A | 5% | 0.107552 | 12.73% |
| seed_11_A | 10% | 0.194264 | 20.23% |
| seed_11_A | 25% | 0.362742 | 35.49% |
| seed_11_C | 5% | 0.114658 | 22.89% |
| seed_11_C | 10% | 0.212711 | 31.27% |
| seed_11_C | 25% | 0.413917 | 47.09% |
| seed_11_D_no_state | 5% | 0.107552 | 12.73% |
| seed_11_D_no_state | 10% | 0.194264 | 20.23% |
| seed_11_D_no_state | 25% | 0.362742 | 35.49% |

![Gap comprometido nas finalistas](gap_finalistas.png)

### Caso 19 e locais prioritários para novos rótulos

| Política | Corte | Erro de ação RMS | Ganho 1 passo | Ganho 8 passos |
|---|---:|---:|---:|---:|
| historical_previous | 5% | 0.610566 | 0.138844 | 0.378126 |
| historical_previous | 10% | 0.610684 | 0.102781 | 0.331602 |
| historical_previous | 25% | 0.439448 | 0.057115 | 0.140503 |
| historical_candidate | 5% | 0.643393 | 0.178240 | 0.572657 |
| historical_candidate | 10% | 0.627716 | 0.121173 | 0.494584 |
| historical_candidate | 25% | 0.495122 | 0.096118 | 0.265548 |
| seed_10_A | 5% | 0.610566 | 0.138844 | 0.378126 |
| seed_10_A | 10% | 0.610684 | 0.102781 | 0.331602 |
| seed_10_A | 25% | 0.439448 | 0.057115 | 0.140503 |
| seed_10_B | 5% | 0.610566 | 0.138844 | 0.378126 |
| seed_10_B | 10% | 0.610684 | 0.102781 | 0.331602 |
| seed_10_B | 25% | 0.439448 | 0.057115 | 0.140503 |
| seed_10_D_no_state | 5% | 0.610566 | 0.138844 | 0.378126 |
| seed_10_D_no_state | 10% | 0.610684 | 0.102781 | 0.331602 |
| seed_10_D_no_state | 25% | 0.439448 | 0.057115 | 0.140503 |
| seed_11_A | 5% | 0.610566 | 0.138844 | 0.378126 |
| seed_11_A | 10% | 0.610684 | 0.102781 | 0.331602 |
| seed_11_A | 25% | 0.439448 | 0.057115 | 0.140503 |
| seed_11_C | 5% | 0.627257 | 0.176253 | 0.591450 |
| seed_11_C | 10% | 0.627263 | 0.139990 | 0.573209 |
| seed_11_C | 25% | 0.591529 | 0.138022 | 0.403902 |
| seed_11_D_no_state | 5% | 0.610566 | 0.138844 | 0.378126 |
| seed_11_D_no_state | 10% | 0.610684 | 0.102781 | 0.331602 |
| seed_11_D_no_state | 25% | 0.439448 | 0.057115 | 0.140503 |

A correlação avalia somente 12 casos por corte; não é prova causal universal. A intervenção é uma referência oracular: a ação IPOPT foi calculada com continuação ótima, mas após o bloco volta-se à rede. Portanto, não há garantia teórica de ganho para toda amostra. Valores negativos foram preservados.

## 3. Conclusões para a próxima decisão

- Seed 10: menor J de validação em A (2.027186); A permaneceu dentro da margem de 2% da melhor variante com crítico (B).
- Seed 11: menor J de validação em C (2.021324); A permaneceu dentro da margem de 2% da melhor variante com crítico (C).

**Limite da interpretação do refinamento:** 7/8 braços mantiveram a época zero. Neles, os atores selecionados são funcionalmente a mesma política inicial; as tabelas de custo empatadas não demonstram que o treinamento de A ou D produziu um ator melhor. Mostram que o critério rejeitou o refinamento, após gastar o orçamento medido. Assim, confirmar uma retirada em treino mais longo continua importante, e D não discrimina uma vantagem de aprendizado da perda de estado neste ensaio.

**Retirada a priorizar:** os termos do crítico escalar, mantendo inicialmente a loss base de controle/coestado/otimalidade. A foi competitiva nas duas seeds e economizou trabalho medido. Isso não prova ausência de utilidade em outro regime; justifica confirmar a retirada em orçamento mais longo e mais seeds antes de pagar continuamente pelo crítico.

**Perda de estado do replay:** sua retirada não melhorou a média consistentemente nas duas seeds; não removê-la como decisão confirmada. Os demais custos/erros de replay permanecem ativos em D; não se trata de remover todo replay.

**Teste e cauda não devem ser escondidos pela competitividade média de validação:**
Seed 10: C reduz J de teste em 0.00% contra A; no caso 19 da validação, A=2.112613 e C=2.112613 (diferença +0.000000). Seed 11: C reduz J de teste em 10.80% contra A; no caso 19 da validação, A=2.112613 e C=3.512622 (diferença +1.400009). Isso limita uma decisão definitiva de retirada: há um ganho de teste em uma seed, mas não uma melhora uniforme entre seeds/casos. O teste foi apenas reportado após seleção; não alterou a regra condicional.

**ReLU adicional:** não mostrou vantagem média consistente sobre B nas duas seeds. Não aumentar beta somente por observar baixa atividade; o diagnóstico anterior também encontrou erros de ordenação.

**Investir em correções nos estados visitados:** no corte histórico mais favorável (5%), oito ações recuperaram em média 0.164157, mediana 0.040711, com 12/12 casos benéficos e 11.93% do gap recuperado em média por caso. A associação erro/ganho nesse corte teve rho=0.993. Isso é evidência direta de correções úteis, separada da qualidade do crítico de valor.

**Próxima coleta DAgger:** priorizar estados visitados de maior erro/maior ganho estimado no início; ordenar os cortes por ganho oracular médio observado: 5%, 10%, 25%. Manter cobertura do restante, pois o gap continua crescendo. Usar blocos curtos/simulações de teste para escolher estados onde o ganho é positivo; erro RMS alto é um bom sinal neste conjunto, mas não substitui medir a utilidade da correção. A coleta e os rótulos de treinamento devem ser gerados exclusivamente nos casos do split de TREINO com a política finalista congelada; os casos de validação, inclusive 19, permanecem apenas para avaliação. As intervenções são testes oraculares, não prova de que uma rede aprenderá integralmente os ganhos.

**Componentes a manter por enquanto:** supervisão de controle, custo/gap de replay, coestado e otimalidade da base. A retirada do crítico escalar é a confirmação prioritária pelo custo/competitividade; a retirada isolada da perda de estado não ganhou suporte neste orçamento, por isso não a aplicar como decisão confirmada. Os componentes restantes não foram ablatidos individualmente e sua manutenção é uma referência operacional, não prova de necessidade de cada um.

Duas seeds e 12 casos não estabelecem robustez estatística. O scheduler percorreu o cosseno em 130 épocas; confirmar uma retirada em orçamento longo também deve distinguir esse efeito da execução histórica com cosseno de 1000 épocas. Não somar recuperações de intervenções independentes nem comparar a média das frações com a razão de médias. A recomendação de componentes é relativa ao benchmark e ao orçamento de 130 épocas.

## Verificações finais

8 treinos concluídos; 28 testes automatizados passaram; 576 intervenções avaliadas. Foram recalculadas 108 sequências IPOPT e reutilizadas 180 sequências completas de políticas comprovadamente equivalentes. Todos os solves convergiram; resíduo máximo FEM registrado=6.66e-16. G(k) foi monotônico nos cortes em todos os casos/políticas, e os inputs históricos permaneceram intactos. Nenhum teste ficou bloqueado. Ver `verification.json`.

## Reprodução, checkpoints e métricas

Comandos executados (a tentativa inicial de preparação falhou antes do treino
por comparação tuple/list no JSON; foi corrigida e preservada em
`supervisor_failed_prepare.log`):

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest test_testes_mionet_atual test_diagnostico_mionet test_mionet_hamiltonian -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python testes_mionet_atual.py --launch --out results_mionet_atual/rodada_130
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python testes_mionet_atual.py --mode intervene --historical-only --out results_mionet_atual/rodada_130
```

Para repetir sem sobrescrever, use `--out results_mionet_atual/repeticao_130`.
O supervisor primeiro roda smoke, depois agenda os braços/seeds em duas GPUs,
registra a decisão condicional D, executa as intervenções das finalistas e gera
este relatório. O modo `--mode worker --seed 10 --variant A --device cuda:0`
permite execução de um braço em pasta nova. O modo `--mode report` regenera o
relatório sem treinar; `--mode intervene` reutiliza sequências/custos compatíveis.

Checkpoints: `seed_10|11/A|B|C|D_no_state/mionet.pt` (selecionado),
`mionet_last.pt` (último), `value_critic_selected.pt` (par em B/C).
Cada braço contém configuração resolvida, summary, perdas, validações,
`per_case_metrics.json`, `worker_checks.json` e `progress.json`.
Hashes e protocolo: `plan.json`, `status.json`, `launch.json`.
Métricas: `ablation_summary.csv`, `ablation_per_case.csv`, `paired_comparisons.csv`,
`critic_work.csv`, `interventions/metrics.csv`, `interventions/summary.csv`,
`interventions/gap_cuts.csv`, `interventions/policies.json`.

Nenhum checkpoint histórico foi sobrescrito. Nenhum rótulo de validação foi usado
para ajustar ator/crítico. Os solves necessários às intervenções e os hashes
estão preservados na pasta própria desta rodada.
