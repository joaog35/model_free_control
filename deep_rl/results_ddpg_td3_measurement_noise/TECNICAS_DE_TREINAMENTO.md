# Técnicas de treinamento dos modelos selecionados por validação

Este relatório descreve os checkpoints `best.pt` nas três sementes (10, 11 e 12) de cada algoritmo e condição. As receitas auxiliares vieram de `slow` para o Van der Pol e `tau_fast` para o pêndulo. Os custos da tabela de teste permitem comparar os métodos dentro de cada condição. [Relatório completo](REPORT.md)

## Técnicas compartilhadas

- **Ator.** MLP com ReLU e camadas ocultas de 400 e 300 unidades. BatchNorm na entrada e nas duas camadas ocultas, com médias móveis fixas em zero, variâncias fixas em um e parâmetros afins aprendidos. A ação é dada por `u_max × tanh(h(y) − h(0))`, garantindo ação nula para a observação de equilíbrio, inclusive no ator alvo.
- **Crítico.** MLP com ReLU e camadas ocultas de 400 e 300 unidades. A observação é dividida por 2 e a ação física por 4, sem recorte das entradas. A ação entra após a primeira camada e o crítico opera sem BatchNorm. Cada crítico do TD3 usa essa mesma arquitetura.
- **Inicialização e otimização.** Inicialização uniforme em ±1/√fan-in nas camadas internas e ±0,003 na saída. Ator e primeiro crítico têm inicializações pareadas por semente. As redes-alvo começam como cópias das redes online. Adam com taxa de 3×10⁻⁵ no ator e 10⁻³ em cada crítico, MSE no alvo de Bellman, taxas constantes, sem weight decay nem clipping de gradientes.
- **Coleta e replay.** As primeiras 1.000 ações são uniformes nos limites do sistema. A exploração posterior usa Ornstein–Uhlenbeck em unidades físicas, com σ = 0,5, θ = 0,15, passo interno 1 e reset a cada bloco. Replay circular de 1 milhão de transições, amostra uniforme com reposição em lotes de 64, retorno de um passo e uma rodada de crítico por interação a partir da transição 1.000, inclusive.
- **Horizonte e recompensa.** Blocos de 500 passos com truncamento e bootstrap a partir da última observação antes do reset. Política estacionária sem relógio. A recompensa é o negativo do custo físico do passo, usando estado verdadeiro e ação saturada efetivamente aplicada, sem reescala adicional. Treinamento model-free, sem supervisão por IPOPT.
- **Medição.** Nos casos ruidosos, o sensor aplica erros gaussianos independentes de média zero antes das normalizações. A observação seguinte do replay é a mesma usada na decisão seguinte. Dinâmica sem ruído de processo. Os geradores de medição são separados dos de reset, exploração e replay.

## Diferenças entre algoritmos

| Técnica | TD3 | DDPG |
|---|---|---|
| Críticos online | Dois, inicializados independentemente | Um |
| Alvo de Bellman | Mínimo dos dois críticos alvo | Valor do único crítico alvo |
| Ator e redes-alvo | Atualização a cada duas rodadas de críticos | Atualização a cada rodada de crítico |
| Ação alvo | Suavização configurada em zero | Ação determinística do ator alvo |

O coeficiente de Polyak é compartilhado por atualização dentro de cada sistema. Como os alvos são atualizados com cadências diferentes, o DDPG aplica Polyak mais vezes no mesmo orçamento.

## Diferenças entre sistemas

| Configuração | Van der Pol | Pêndulo invertido |
|---|---|---|
| Receita | `slow`, crítico com escalas fixas e taxa reduzida do ator | `tau_fast`, mesma configuração de redes e taxas com atualização Polyak mais rápida |
| Interações por semente / τ | 250.000 / 0,001 | 100.000 / 0,005 |
| Observação | (x₁, x₂) | (sin θ, cos θ − 1, ω), com equilíbrio superior em θ = 0 módulo 2π |
| Desvios padrão de medição | (0,02, 0,02) nas coordenadas físicas | (0,02 rad, 0,05 rad/s), aplicados antes do seno e cosseno |
| Coleta | μ = 1, RK4 float32, Δt = 0,01 s, u ∈ [−4, 4], resets uniformes em [−2, 2]² | m = l = 1, g = 9,81, b = 0,1, RK4, Δt = 0,02 s, u ∈ [−2, 2] N·m, resets uniformes em [−π, π] × [−2, 2] |
| Custo por passo | Δt·[2(x₁² + x₂²) + u²] | Δt·[2(1 − cos θ) + 0,1ω² + 0,01u²] |
| Seleção a cada 10 mil interações | Em 80 s, primeiro minimiza falhas e depois J₁ + 4 vezes a taxa média de custo no quinto final. Domínio e perturbações têm peso igual no escore. | Menor custo descontado médio em 10 s. |

Nas condições ruidosas, a seleção usou três realizações fixas por estado inicial. O teste foi separado da validação, sem OU, com doze realizações por estado inicial nos casos ruidosos. A condição γ = 1 sem ruído reutilizou os treinos compatíveis do primeiro estudo.

## Checkpoints selecionados e custos de teste

Os passos de seleção aparecem na ordem das sementes 10, 11 e 12. Os custos são médias de teste dos três checkpoints selecionados por algoritmo.

| Sistema | γ e medição | Passos TD3 | Passos DDPG | Jγ TD3 | Jγ DDPG |
|---|---|---|---|---:|---:|
| Van der Pol | 1 · limpo | [250 000, 230 000, 230 000](vdp/A_g1/evaluation/by_seed.csv) | [230 000, 230 000, 70 000](vdp/A_g1/evaluation/by_seed.csv) | 3,489 | 3,181 |
| Van der Pol | 0,99 · limpo | [200 000, 250 000, 250 000](vdp/A_g099/evaluation/by_seed.csv) | [30 000, 120 000, 130 000](vdp/A_g099/evaluation/by_seed.csv) | 1,476 | 1,509 |
| Van der Pol | 0,99 · ruidoso | [220 000, 150 000, 220 000](vdp/B_g099/evaluation/by_seed.csv) | [140 000, 70 000, 90 000](vdp/B_g099/evaluation/by_seed.csv) | 1,584 | 1,510 |
| Van der Pol | 0,98 · ruidoso | [110 000, 240 000, 150 000](vdp/B_g098/evaluation/by_seed.csv) | [170 000, 240 000, 170 000](vdp/B_g098/evaluation/by_seed.csv) | 0,929 | 0,943 |
| Pêndulo invertido | 1 · limpo | [90 000, 80 000, 50 000](pendulum/A_g1/evaluation/by_seed.csv) | [20 000, 100 000, 90 000](pendulum/A_g1/evaluation/by_seed.csv) | 12,153 | 8,712 |
| Pêndulo invertido | 0,99 · limpo | [100 000, 90 000, 100 000](pendulum/A_g099/evaluation/by_seed.csv) | [70 000, 100 000, 90 000](pendulum/A_g099/evaluation/by_seed.csv) | 4,049 | 4,028 |
| Pêndulo invertido | 0,99 · ruidoso | [100 000, 100 000, 90 000](pendulum/B_g099/evaluation/by_seed.csv) | [60 000, 30 000, 100 000](pendulum/B_g099/evaluation/by_seed.csv) | 4,309 | 4,064 |
| Pêndulo invertido | 0,98 · ruidoso | [100 000, 90 000, 100 000](pendulum/B_g098/evaluation/by_seed.csv) | [60 000, 70 000, 40 000](pendulum/B_g098/evaluation/by_seed.csv) | 2,544 | 2,467 |

Os hiperparâmetros foram conferidos nos 48 arquivos `run.json`. As configurações detalhadas ficam ao lado de cada `best.pt`, em `<sistema>/<condição>/<algoritmo>/<semente>/`.
