# TD3 × DDPG com técnicas de treinamento compartilhadas

As políticas foram avaliadas sem ruído em teste separado, com as seeds 10, 11 e 12 para cada algoritmo e condição. Cada valor após ± é o DP amostral das médias por seed.

## Van der Pol

| Métrica | TD3 | DDPG |
|---|---:|---:|
| Custo descontado | 3,489 ± 0,278 | 3,181 ± 0,035 |
| Custo sem desconto | 3,489 ± 0,278 | 3,181 ± 0,035 |
| Estabilização (%) | 100,0 ± 0,0 | 100,0 ± 0,0 |
| Esforço ∫u² dt | 1,256 ± 0,146 | 1,168 ± 0,094 |
| Saturação (%) | 0,00 ± 0,00 | 0,00 ± 0,00 |
| Falhas / rollouts | 0/114 | 0/114 |
| Interações por seed | 250 000 | 250 000 |
| Rodadas de crítico por seed | 249 001 | 249 001 |
| Passos de otimizadores dos críticos por seed | 498 002 | 249 001 |
| Passos de otimizador do ator por seed | 124 500 | 249 001 |
| Parâmetros do ator | 123 205 | 123 205 |
| Parâmetros de cada crítico | 122 101 | 122 101 |
| Parâmetros online | 367 407 | 245 306 |
| Parâmetros incluindo alvos | 734 814 | 490 612 |
| Tempo por treino (s) | 509,7 ± 1,1 | 859,4 ± 52,4 |

O custo médio do DDPG foi 8,8% menor. Os custos médios por seed do DDPG tiveram DP de 0,035, frente a 0,278 no TD3.
As diferenças pareadas de custo descontado (DDPG − TD3) nas seeds 10, 11 e 12 foram -0,271, -0,078, -0,573. O DDPG teve custo menor em 3/3 sementes.

| Grupo do teste | Custo TD3 | Custo DDPG | Estabilização TD3 | Estabilização DDPG |
|---|---:|---:|---:|---:|
| domain | 9,427 ± 0,745 | 8,589 ± 0,107 | 100,0 ± 0,0% | 100,0 ± 0,0% |
| near | 0,024 ± 0,008 | 0,027 ± 0,015 | 100,0 ± 0,0% | 100,0 ± 0,0% |

| Seed | Passo selecionado TD3 | Passo selecionado DDPG | Validação TD3 | Validação DDPG |
|---|---:|---:|---:|---:|
| 10 | 250 000 | 230 000 | 5,768 | 5,525 |
| 11 | 230 000 | 230 000 | 5,610 | 5,459 |
| 12 | 230 000 | 70 000 | 6,189 | 5,581 |

Na seed 12 do DDPG, o custo de validação foi 5,581 no checkpoint selecionado e 31,297 ao final do orçamento. O custo do teste descreve as políticas selecionadas por validação. A curva mostra a variabilidade ao longo do treino.

Nos 3 casos coincidentes com a referência numérica, o custo de referência médio foi 11,032. Os gaps médios foram 1,849 (18,85%) no TD3 e 0,796 (7,56%) no DDPG.

[Validação](vdp/evaluation/validation.png) · [Estados](vdp/evaluation/states.png) · [Controle](vdp/evaluation/control.png) · [Fase](vdp/evaluation/phase.png) · [Distribuição](vdp/evaluation/distribution.png) · [Por caso](vdp/evaluation/cases.csv) · [Por semente](vdp/evaluation/seeds.csv)

## Pêndulo invertido

| Métrica | TD3 | DDPG |
|---|---:|---:|
| Custo descontado | 12,153 ± 2,206 | 8,712 ± 0,035 |
| Custo sem desconto | 12,153 ± 2,206 | 8,712 ± 0,035 |
| Estabilização (%) | 85,4 ± 3,6 | 100,0 ± 0,0 |
| Esforço ∫u² dt | 12,402 ± 2,314 | 8,363 ± 0,136 |
| Saturação (%) | 14,92 ± 4,98 | 8,37 ± 1,01 |
| Falhas / rollouts | 0/48 | 0/48 |
| Interações por seed | 100 000 | 100 000 |
| Rodadas de crítico por seed | 99 001 | 99 001 |
| Passos de otimizadores dos críticos por seed | 198 002 | 99 001 |
| Passos de otimizador do ator por seed | 49 500 | 99 001 |
| Parâmetros do ator | 123 607 | 123 607 |
| Parâmetros de cada crítico | 122 501 | 122 501 |
| Parâmetros online | 368 609 | 246 108 |
| Parâmetros incluindo alvos | 737 218 | 492 216 |
| Tempo por treino (s) | 190,3 ± 0,7 | 289,5 ± 81,1 |

O custo médio do DDPG foi 28,3% menor. Os custos médios por seed do DDPG tiveram DP de 0,035, frente a 2,206 no TD3.
As diferenças pareadas de custo descontado (DDPG − TD3) nas seeds 10, 11 e 12 foram -3,575, -5,588, -1,159. O DDPG teve custo menor em 3/3 sementes.

| Grupo do teste | Custo TD3 | Custo DDPG | Estabilização TD3 | Estabilização DDPG |
|---|---:|---:|---:|---:|
| A/B | 14,501 ± 3,580 | 11,279 ± 0,059 | 100,0 ± 0,0% | 100,0 ± 0,0% |
| inédito | 11,818 ± 2,025 | 8,346 ± 0,032 | 83,3 ± 4,1% | 100,0 ± 0,0% |

| Seed | Passo selecionado TD3 | Passo selecionado DDPG | Validação TD3 | Validação DDPG |
|---|---:|---:|---:|---:|
| 10 | 90 000 | 20 000 | 11,080 | 7,446 |
| 11 | 80 000 | 100 000 | 12,948 | 7,418 |
| 12 | 50 000 | 90 000 | 7,840 | 7,413 |

Nos 16 casos coincidentes com a referência numérica, o custo de referência médio foi 8,088. Os gaps médios foram 4,065 (36,59%) no TD3 e 0,624 (12,90%) no DDPG.

A diferença DDPG − TD3 na estabilização foi de 14,6 pontos percentuais. A redução relativa no esforço foi de 32,6%.

[Validação](pendulum/evaluation/validation.png) · [Estados](pendulum/evaluation/states.png) · [Controle](pendulum/evaluation/control.png) · [Fase](pendulum/evaluation/phase.png) · [Distribuição](pendulum/evaluation/distribution.png) · [Por caso](pendulum/evaluation/cases.csv) · [Por semente](pendulum/evaluation/seeds.csv)

## Condições históricas de Van der Pol

Cada linha usa três sementes por método e 20 mil interações por semente. Consulte o custo sem desconto e a estabilização ao interpretar os descontos fortes.

| Condição | γ | Jγ TD3 | Jγ DDPG | J₁ TD3 | J₁ DDPG | Sucesso TD3 / DDPG |
|---|---:|---:|---:|---:|---:|---:|
| [vdp_g09_legacy](vdp_g09_legacy/evaluation/summary.csv) | 0,900 | 0,435 ± 0,000 | 0,437 ± 0,003 | 26,510 ± 0,274 | 28,020 ± 1,380 | 0,0% / 0,0% |
| [vdp_g1_legacy](vdp_g1_legacy/evaluation/summary.csv) | 1,000 | 23,622 ± 2,250 | 33,510 ± 5,876 | 23,622 ± 2,250 | 33,510 ± 5,876 | 0,0% / 0,0% |
| [vdp_g09_5s](vdp_g09_5s/evaluation/summary.csv) | 0,900 | 0,435 ± 0,001 | 0,438 ± 0,003 | 141,439 ± 3,838 | 148,088 ± 1,733 | 0,0% / 0,0% |
| [vdp_g09_10s](vdp_g09_10s/evaluation/summary.csv) | 0,900 | 0,438 ± 0,006 | 0,440 ± 0,007 | 141,874 ± 7,722 | 147,050 ± 2,467 | 0,0% / 0,0% |
| [vdp_g09_20s](vdp_g09_20s/evaluation/summary.csv) | 0,900 | 0,434 ± 0,000 | 0,436 ± 0,002 | 138,948 ± 0,750 | 146,139 ± 3,841 | 0,0% / 0,0% |
| [vdp_g0995](vdp_g0995/evaluation/summary.csv) | 0,995 | 8,761 ± 0,731 | 8,357 ± 0,733 | 119,624 ± 11,148 | 93,971 ± 43,757 | 0,0% / 0,0% |
| [vdp_g0999](vdp_g0999/evaluation/summary.csv) | 0,999 | 55,689 ± 2,207 | 54,460 ± 8,989 | 141,109 ± 3,064 | 124,326 ± 33,074 | 0,0% / 0,0% |

O DDPG teve custo descontado menor em 2/7 estratos curtos.
Nenhum método atingiu o critério de estabilização nesses estratos.

Nos estratos curtos, o desconto e a janela alteram a interpretação do custo. Cada diferença é calculada dentro da própria condição. Os CSVs por estrato contêm esforço, saturação, falhas, tempo, parâmetros e contagem de atualizações.

As diferenças medem a transferência da configuração inteira sob as respectivas regras de atualização. Com três sementes, a dispersão entre execuções e os pares individuais são centrais para a leitura dos resultados.

- `vdp_g09_legacy`. [Validação](vdp_g09_legacy/evaluation/validation.png) · [Estados](vdp_g09_legacy/evaluation/states.png) · [Controle](vdp_g09_legacy/evaluation/control.png) · [Fase](vdp_g09_legacy/evaluation/phase.png) · [Distribuição](vdp_g09_legacy/evaluation/distribution.png) · [Por caso](vdp_g09_legacy/evaluation/cases.csv) · [Por semente](vdp_g09_legacy/evaluation/seeds.csv)
- `vdp_g1_legacy`. [Validação](vdp_g1_legacy/evaluation/validation.png) · [Estados](vdp_g1_legacy/evaluation/states.png) · [Controle](vdp_g1_legacy/evaluation/control.png) · [Fase](vdp_g1_legacy/evaluation/phase.png) · [Distribuição](vdp_g1_legacy/evaluation/distribution.png) · [Por caso](vdp_g1_legacy/evaluation/cases.csv) · [Por semente](vdp_g1_legacy/evaluation/seeds.csv)
- `vdp_g09_5s`. [Validação](vdp_g09_5s/evaluation/validation.png) · [Estados](vdp_g09_5s/evaluation/states.png) · [Controle](vdp_g09_5s/evaluation/control.png) · [Fase](vdp_g09_5s/evaluation/phase.png) · [Distribuição](vdp_g09_5s/evaluation/distribution.png) · [Por caso](vdp_g09_5s/evaluation/cases.csv) · [Por semente](vdp_g09_5s/evaluation/seeds.csv)
- `vdp_g09_10s`. [Validação](vdp_g09_10s/evaluation/validation.png) · [Estados](vdp_g09_10s/evaluation/states.png) · [Controle](vdp_g09_10s/evaluation/control.png) · [Fase](vdp_g09_10s/evaluation/phase.png) · [Distribuição](vdp_g09_10s/evaluation/distribution.png) · [Por caso](vdp_g09_10s/evaluation/cases.csv) · [Por semente](vdp_g09_10s/evaluation/seeds.csv)
- `vdp_g09_20s`. [Validação](vdp_g09_20s/evaluation/validation.png) · [Estados](vdp_g09_20s/evaluation/states.png) · [Controle](vdp_g09_20s/evaluation/control.png) · [Fase](vdp_g09_20s/evaluation/phase.png) · [Distribuição](vdp_g09_20s/evaluation/distribution.png) · [Por caso](vdp_g09_20s/evaluation/cases.csv) · [Por semente](vdp_g09_20s/evaluation/seeds.csv)
- `vdp_g0995`. [Validação](vdp_g0995/evaluation/validation.png) · [Estados](vdp_g0995/evaluation/states.png) · [Controle](vdp_g0995/evaluation/control.png) · [Fase](vdp_g0995/evaluation/phase.png) · [Distribuição](vdp_g0995/evaluation/distribution.png) · [Por caso](vdp_g0995/evaluation/cases.csv) · [Por semente](vdp_g0995/evaluation/seeds.csv)
- `vdp_g0999`. [Validação](vdp_g0999/evaluation/validation.png) · [Estados](vdp_g0999/evaluation/states.png) · [Controle](vdp_g0999/evaluation/control.png) · [Fase](vdp_g0999/evaluation/phase.png) · [Distribuição](vdp_g0999/evaluation/distribution.png) · [Por caso](vdp_g0999/evaluation/cases.csv) · [Por semente](vdp_g0999/evaluation/seeds.csv)

## Seleção por validação

Foram inspecionados os códigos dos ambientes, as configurações serializadas, as curvas de validação e os arquivos `best.pt` e `last.pt`. O [inventário de validação](historical_validation.csv) registra a condição, o orçamento, o custo, o escore e os passos do primeiro colocado em cada execução histórica. Os escores só são comparados dentro do protocolo que os produziu. Os conjuntos de teste e as referências numéricas ficaram fora da seleção.

| Sistema | Configuração transferida | Evidência histórica de validação | Melhor checkpoint individual |
|---|---|---|---|
| Van der Pol, μ=1, γ=1, coleta contínua | `slow`, construída sobre `fixed` | A 250 mil interações com validação de 80 s, escores médios dos melhores checkpoints de aproximadamente 5,86 (`slow`), 6,92 (`fixed`), 6,88 (`delay`) e 170,35 (`reference`). `near` e `odd` tinham apenas a seed de triagem, com 10,42 e 20,32. | Seed 11, 230 mil interações, escore ≈ 5,61 |
| Pêndulo, γ=1 e coleta estacionária | `tau_fast` | A 100 mil interações e validação de 10 s, os menores custos médios em três sementes foram 10,62 (`tau_fast`), 13,49 (`rates`) e 16,79 (`baseline`). O TD3 original de 250 mil teve melhor validação individual de 16,25. | Seed 12, 50 mil interações, custo ≈ 7,84 |

Cada semente usa seu próprio checkpoint vencedor. No Van der Pol principal, a ordem é número de falhas e o custo sem desconto acrescido de quatro segundos à taxa de custo nos últimos 20% do rollout. Domínio e perturbações recebem pesos iguais, com oito estados do domínio e 12 perturbações da seed 65109. A origem é um diagnóstico de validação. No pêndulo, venceu o menor custo médio determinístico em 20 estados iniciais fixos e simétricos. Em ambos, o primeiro checkpoint prevalece em caso de empate. A curva usa o custo médio de rollout antes da penalidade de cauda. O escore efetivamente usado na seleção está nos CSVs de validação.

As condições históricas de coleta/terminação e descontos de Van der Pol foram mantidas em sete estratos de 20 mil interações por treino. O orçamento define uma comparação pareada de retenção das técnicas do estudo curto. O TD3 `full_A` de 250 mil é a reprodução de orçamento completo da mesma configuração legada de γ=1. Os checkpoints congelados anteriores de γ=0,9/1 em μ=1, com até duas sementes por condição, pertencem às condições legadas. O checkpoint de μ=0,15 e γ=0,99 tem outra planta e não dispõe de seleção histórica separada por validação. As imagens de desconto do pêndulo com γ=0,99 não fornecem uma segunda coorte de TD3 treinado e selecionado por validação. O experimento residual com nominal ficou fora da seleção model-free.

| ID | γ | Coleta | Corte no alvo | Fonte das técnicas |
|---|---:|---:|---|---|
| `vdp_g09_legacy` | 0,9 | 5 s | Terminal legado | `legacy` |
| `vdp_g1_legacy` | 1 | 5 s | Terminal legado | `legacy_g1` |
| `vdp_g09_5s` | 0,9 | 5 s | Truncamento | `continuous` |
| `vdp_g09_10s` | 0,9 | 10 s | Truncamento | `2T` |
| `vdp_g09_20s` | 0,9 | 20 s | Truncamento | `4T` |
| `vdp_g0995` | 0,995 | 5 s | Truncamento | `no_wd_g0995` |
| `vdp_g0999` | 0,999 | 5 s | Truncamento | `g0999` |

Os estratos usam as seis condições fixas de validação do estudo curto, rollout de 20 s a cada 5 mil interações e a mesma penalidade de cauda de quatro segundos. Para γ=0,995, `no_wd_g0995` foi selecionado frente a `g0995` por escore histórico de 124,11 ante 173,25. Os demais estratos têm uma configuração de triagem por combinação de desconto, corte e comprimento de bloco. O teste dura 5 s para as condições terminais legadas e 20 s para as estacionárias. A origem, comum à validação histórica, foi excluída do teste.

## Técnicas compartilhadas na comparação principal

- **Ator.** MLP com camadas ReLU de 400 e 300 unidades e BatchNorm na entrada e nas duas camadas ocultas. As estatísticas de BatchNorm ficam fixas nas médias iniciais zero e variâncias iniciais um. Os parâmetros afins aprendem. A ação tem a forma $u_{max}\tanh[h(s)-h(0)]$, com zero exato na observação de equilíbrio. A mesma transformação vale na coleta, no alvo, na loss do ator e na avaliação. Atores nascem com a mesma inicialização em cada par.
- **Cada crítico.** Camadas ReLU de 400 e 300 unidades e saída escalar. A ação entra após a primeira camada. Estado dividido por 2 e ação dividida por 4 dentro do crítico, sem recorte e sem BatchNorm. O replay preserva observações e ações na escala antes dessas divisões. O primeiro crítico tem inicialização pareada. Em todas as redes as camadas internas usam uniforme ±1/√fan-in e a saída usa uniforme ±0,003. Os alvos começam como cópias dos respectivos modelos online.
- **Otimização.** Adam com parâmetros padrão além das taxas, 3×10⁻⁵ no ator e 10⁻³ por crítico, MSE de Bellman, zero weight decay e sem clipping de gradiente ou calendário de taxas. O ator segue o gradiente de `-Q1` no TD3 e de `-Q` no DDPG. Polyak com τ=0,001 no Van der Pol e 0,005 no pêndulo, por atualização dos alvos.
- **Coleta model-free.** Replay circular com capacidade de 10⁶, amostra uniforme com reposição em lotes de 64, alvos de um passo e uma rodada de atualizações de críticos por interação a partir da transição 1.000, inclusive. As primeiras mil ações são uniformes dentro dos limites. Depois, OU em unidades físicas com σ=0,5, θ=0,15, passo interno 1 e reset a cada bloco. A ação exploratória saturada que entra na dinâmica é a gravada no replay. Sem escalonamento adicional de recompensa, currículo de resets, reflexão de replay, supervisão de ações ou inicialização a partir de políticas treinadas.
- **Van der Pol.** Observação ($x_1,x_2$), μ=1, RK4 float32 com Δt=0,01 s, ação constante por passo em [−4,4], recompensa $-\Delta t[2(x_1^2+x_2^2)+u^2]$ avaliada no estado anterior. Resets uniformes em [−2,2]², blocos de 500 passos e truncamento com bootstrap no último próximo estado real. Validação a cada 10 mil interações de 250 mil. Teste sem ruído de 80 s em 38 pontos fixos de seed 72841, 14 de domínio e 24 perturbações. Nos três primeiros casos de domínio, a conferência entre integradores em lote e escalar na seed 12 deu igualdade ponto a ponto para os dois algoritmos durante 80 s.
- **Pêndulo.** Observação ($\sin\theta,\cos\theta-1,\omega$) com equilíbrio superior em θ=0 módulo 2π. Planta $\dot\theta=\omega$, $\dot\omega=9{,}81\sin\theta + u - 0{,}1\omega$, com m=l=1. Torque em [−2,2] N·m, Δt=0,02 s e coleta com RK4. O custo por passo é $\Delta t[2(1-\cos\theta)+0{,}1\omega^2+0{,}01u^2]$. Resets uniformes em [−π,π]×[−2,2], blocos de 500 passos e bootstrap no corte. Validação com RK4 a cada 10 mil interações de 100 mil. No teste de 10 s, ambos usam o integrador DOP853 de passo fixo a 0,02 s já usado pela referência IPOPT histórica, com o mesmo torque retido por passo. As 16 condições fixas foram lidas do teste congelado da ablação.
- **Horizonte.** As duas políticas principais são estacionárias e observam o estado sem relógio. γ=1 nas duas tarefas. Os cortes de coleta são temporais, sem penalidade terminal ou reclassificação como término físico. Nos estratos legados, a transição de corte tem máscara terminal e custo terminal zero, com a observação histórica sem relógio.

Nos estratos curtos, o ator tem BatchNorm treinável em modo de treino e saída `tanh` sem centragem. O crítico usa BatchNorm e taxas de 10⁻⁴/10⁻³ para ator/crítico. Em `vdp_g0995`, o weight decay foi zero e a suavização TD3 estava desativada. Nos demais estratos curtos, weight decay do crítico 0,01 e suavização no TD3 com desvio padrão 0,8 e recorte ±2, antes da saturação física. O resto segue as configurações e defaults serializados em `run.json`.

## Diferenças dos algoritmos

O DDPG tem um crítico online e um alvo. O alvo é $r+\gamma(1-d)Q'(s',\pi'(s'))$; não há mínimo nem perturbação na ação alvo. Ator e alvos atualizam a cada rodada de crítico. O TD3 tem dois críticos online, dois alvos e usa o mínimo dos Qs alvo. Ator e alvos atualizam a cada duas rodadas. Nos TD3 principais a suavização já era zero por configuração, portanto esse recurso não distingue os dois métodos nessas comparações. Mantivemos o τ por atualização e a cadência efetiva de Polyak mudou com a frequência de atualização dos alvos. Não foi feita busca adicional de hiperparâmetros de DDPG.

## Métricas e referências

Custo descontado $J_\gamma=\sum_k \gamma^k c_k$ e custo físico $J_1=\sum_k c_k$, com $c_k$ incluindo Δt. Em γ=1 essas métricas coincidem. Esforço é $\sum_k \Delta t\,u_k^2$. Saturação é a fração de ações com `abs(u) >= limite - 1e-5`. Sucesso no Van der Pol exige norma do estado ≤0,001 em toda a cauda de 20% da janela. No pêndulo, exige `abs(wrap(θ)) < 0.1 rad` e `abs(ω) < 0.2 rad/s` em todo o último segundo. Estado ou ação não finitos contam como falha, e no Van der Pol norma acima de 100 também conta. Falhas recebem custo infinito. A distribuição acumulada inclui as falhas no denominador. O relatório usa DP amostral entre médias por seed, e a distribuição mostra as combinações seed × condição inicial. As figuras ilustram casos mediano e mais custoso pela média conjunta das seis políticas nos estados de domínio (todos os estados no pêndulo), com escalas comuns. As curvas de validação mostram média, DP e linhas individuais. No Van der Pol principal, o eixo de custo usa escala logarítmica acima de 1, com origem preservada.

O IPOPT do pêndulo usa a mesma função objetivo, janela, condições e limites no teste de 10 s. No Van der Pol principal, o gap usa apenas os três casos de domínio coincidentes de 80 s da referência restrita por shooting discreto, com inicialização que inclui uma solução IPOPT. A coluna usada é o custo reaplicado em RK4. Essas referências são soluções numéricas locais. Elas entram somente após a seleção, por correspondência de condição inicial. Os estratos curtos não têm gap à referência dessas janelas.

## Reproduzir

Comandos da raiz. Ambiente usado para os novos treinos e avaliação com Python 3.12.13, PyTorch 2.12.1+cu130, NumPy 2.5.2, SciPy 1.18.0, Matplotlib 3.11.0 e CasADi 3.8.2. Os antigos checkpoints dão origem aos arquivos copiados por `reuse_td3_comparison.py`, que verifica o calendário, a configuração e o passo vencedor e grava SHA-256. O DDPG usou duas RTX 5090, dois processos por GPU. Os TD3 faltantes dos estratos curtos usaram CPU em paralelo. Tempos do DDPG e do TD3 novo incluem a validação durante o treino. Para o TD3 histórico do Van der Pol, o tempo é uma estimativa pela diferença de mtimes entre `run.json` e `last.pt`; para o pêndulo histórico, pelo cronômetro do treino. Dispositivos e concorrência tornam esses tempos descritivos.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR=/tmp/ddpg_td3_mpl
OUT=deep_rl/results_ddpg_td3_repro
(cd deep_rl && python -m unittest -v test_matched_ddpg test_pendulum_ablation test_td3_centering test_td3_termination test_td3_optimality)
python deep_rl/reuse_td3_comparison.py "$OUT"
python deep_rl/audit_ddpg_td3.py "$OUT"
LANES_PER_DEVICE=2 bash deep_rl/run_ddpg_td3.sh "$OUT" cuda:0 cuda:1 ddpg
LANES_PER_DEVICE=5 bash deep_rl/run_ddpg_td3.sh "$OUT" cpu cpu td3
python deep_rl/evaluate_ddpg_td3.py "$OUT"
python deep_rl/report_ddpg_td3.py "$OUT"
```

Cada execução mantém `run.json`, `validation.csv`, `best.pt` e `last.pt`. Em `evaluation/`, estão as métricas por rollout e por semente, comparações pareadas, agregados por grupo, condições iniciais, trajetórias e figuras. Os resultados históricos permaneceram nos diretórios de origem. A primeira rodada em CPU foi interrompida ao disponibilizar CUDA e está arquivada separadamente.
