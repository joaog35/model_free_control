# TD3 × DDPG com ruído de medição

Comparação de quatro condições por sistema, com três sementes por algoritmo.

As células mostram média ± DP entre sementes. Em medições ruidosas, o valor após a barra é a média dos DPs entre realizações do sensor, calculados por par (semente de treinamento, condição inicial).

## Van der Pol

### γ = 1 · sem ruído de medição

| Checkpoint | Método | Jγ | J₁ | Estabilização (%) | ∫u² dt | Saturação (%) | Falhas |
|---|---|---:|---:|---:|---:|---:|---:|
| Melhor por validação | TD3 | 3,489 ± 0,278 | 3,489 ± 0,278 | 100,0 ± 0,0 | 1,256 ± 0,146 | 0,00 ± 0,00 | 0/114 |
| Melhor por validação | DDPG | 3,181 ± 0,035 | 3,181 ± 0,035 | 100,0 ± 0,0 | 1,168 ± 0,094 | 0,00 ± 0,00 | 0/114 |
| Final | TD3 | 3,568 ± 0,190 | 3,568 ± 0,190 | 100,0 ± 0,0 | 1,299 ± 0,149 | 0,00 ± 0,00 | 0/114 |
| Final | DDPG | 11,842 ± 14,758 | 11,842 ± 14,758 | 33,3 ± 57,7 | 4,133 ± 4,937 | 0,00 ± 0,00 | 0/114 |

Melhor por validação. A diferença DDPG − TD3 foi -0,307 em Jγ, -0,307 em J₁ e 0,000 p.p. na estabilização.
Final. A diferença DDPG − TD3 foi 8,273 em Jγ, 8,273 em J₁ e -66,667 p.p. na estabilização.

[Por condição e realização](vdp/A_g1/evaluation/cases.csv) · [Por semente](vdp/A_g1/evaluation/by_seed.csv) · [Agregados](vdp/A_g1/evaluation/summary.csv)

### γ = 0.99 · sem ruído de medição

| Checkpoint | Método | Jγ | J₁ | Estabilização (%) | ∫u² dt | Saturação (%) | Falhas |
|---|---|---:|---:|---:|---:|---:|---:|
| Melhor por validação | TD3 | 1,476 ± 0,020 | 4,674 ± 2,052 | 90,4 ± 16,7 | 1,507 ± 0,738 | 0,00 ± 0,00 | 0/114 |
| Melhor por validação | DDPG | 1,509 ± 0,064 | 5,393 ± 2,409 | 100,0 ± 0,0 | 1,252 ± 0,159 | 0,00 ± 0,00 | 0/114 |
| Final | TD3 | 1,479 ± 0,019 | 11,318 ± 13,544 | 72,8 ± 47,1 | 3,698 ± 4,532 | 0,00 ± 0,00 | 0/114 |
| Final | DDPG | 1,486 ± 0,007 | 15,011 ± 6,609 | 43,9 ± 19,8 | 4,802 ± 2,084 | 0,00 ± 0,00 | 0/114 |

Melhor por validação. A diferença DDPG − TD3 foi 0,033 em Jγ, 0,720 em J₁ e 9,649 p.p. na estabilização.
Final. A diferença DDPG − TD3 foi 0,007 em Jγ, 3,693 em J₁ e -28,947 p.p. na estabilização.

[Por condição e realização](vdp/A_g099/evaluation/cases.csv) · [Por semente](vdp/A_g099/evaluation/by_seed.csv) · [Agregados](vdp/A_g099/evaluation/summary.csv)

### γ = 0.99 · medições ruidosas

| Checkpoint | Método | Jγ | J₁ | Estabilização (%) | ∫u² dt | Saturação (%) | Falhas |
|---|---|---:|---:|---:|---:|---:|---:|
| Melhor por validação | TD3 | 1,584 ± 0,083 / 0,002 | 15,996 ± 20,251 / 0,034 | 0,0 ± 0,0 / 0,0 | 5,231 ± 6,165 / 0,014 | 0,00 ± 0,00 / 0,00 | 0/1368 |
| Melhor por validação | DDPG | 1,510 ± 0,021 / 0,001 | 4,075 ± 0,494 / 0,016 | 0,0 ± 0,0 / 0,0 | 1,590 ± 0,333 / 0,010 | 0,00 ± 0,00 / 0,00 | 0/1368 |
| Final | TD3 | 1,606 ± 0,097 / 0,003 | 41,980 ± 32,257 / 2,105 | 0,0 ± 0,0 / 0,0 | 13,885 ± 10,380 / 0,675 | 0,00 ± 0,00 / 0,00 | 0/1368 |
| Final | DDPG | 1,657 ± 0,114 / 0,004 | 57,863 ± 50,751 / 0,099 | 0,0 ± 0,0 / 0,0 | 19,195 ± 16,015 / 0,037 | 0,00 ± 0,00 / 0,00 | 0/1368 |

Melhor por validação. A diferença DDPG − TD3 foi -0,074 em Jγ, -11,921 em J₁ e 0,000 p.p. na estabilização.
Final. A diferença DDPG − TD3 foi 0,051 em Jγ, 15,883 em J₁ e 0,000 p.p. na estabilização.

[Por condição e realização](vdp/B_g099/evaluation/cases.csv) · [Por semente](vdp/B_g099/evaluation/by_seed.csv) · [Agregados](vdp/B_g099/evaluation/summary.csv)

### γ = 0.98 · medições ruidosas

| Checkpoint | Método | Jγ | J₁ | Estabilização (%) | ∫u² dt | Saturação (%) | Falhas |
|---|---|---:|---:|---:|---:|---:|---:|
| Melhor por validação | TD3 | 0,929 ± 0,025 / 0,000 | 6,581 ± 2,125 / 0,026 | 0,0 ± 0,0 / 0,0 | 1,480 ± 0,059 / 0,008 | 0,00 ± 0,00 / 0,00 | 0/1368 |
| Melhor por validação | DDPG | 0,943 ± 0,018 / 0,001 | 4,992 ± 1,879 / 0,013 | 0,0 ± 0,0 / 0,0 | 1,594 ± 0,107 / 0,008 | 0,00 ± 0,00 / 0,00 | 0/1368 |
| Final | TD3 | 0,961 ± 0,009 / 0,001 | 26,725 ± 31,367 / 0,250 | 0,0 ± 0,0 / 0,0 | 7,533 ± 9,264 / 0,078 | 0,00 ± 0,00 / 0,00 | 0/1368 |
| Final | DDPG | 0,942 ± 0,030 / 0,001 | 37,180 ± 28,718 / 0,046 | 0,0 ± 0,0 / 0,0 | 12,034 ± 8,839 / 0,019 | 0,00 ± 0,00 / 0,00 | 0/1368 |

Melhor por validação. A diferença DDPG − TD3 foi 0,014 em Jγ, -1,589 em J₁ e 0,000 p.p. na estabilização.
Final. A diferença DDPG − TD3 foi -0,019 em Jγ, 10,455 em J₁ e 0,000 p.p. na estabilização.

[Por condição e realização](vdp/B_g098/evaluation/cases.csv) · [Por semente](vdp/B_g098/evaluation/by_seed.csv) · [Agregados](vdp/B_g098/evaluation/summary.csv)

### Efeito do ruído com γ = 0,99

| Método | Checkpoint | Δ Jγ | Δ J₁ | Δ estabilização (p.p.) |
|---|---|---:|---:|---:|
| TD3 | Melhor por validação | 0,108 | 11,322 | -90,351 |
| TD3 | Final | 0,127 | 30,661 | -72,807 |
| DDPG | Melhor por validação | 0,001 | -1,319 | -100,000 |
| DDPG | Final | 0,171 | 42,852 | -43,860 |

Variação calculada como ruidoso menos limpo. A comparação inclui a exposição ao ruído durante o treino e durante o teste.

| Método | Final − melhor em Jγ sem ruído | Final − melhor em Jγ com ruído |
|---|---:|---:|
| TD3 | 0,003 | 0,022 |
| DDPG | -0,023 | 0,147 |

Melhor por validação. TD3 apresentou o maior aumento de Jγ na transição para medições ruidosas (0,108).
Final. DDPG apresentou o maior aumento de Jγ na transição para medições ruidosas (0,171).

| Método | Validação final − melhor sem ruído | Validação final − melhor com ruído |
|---|---:|---:|
| TD3 | 7,159 ± 12,399 | 32,240 ± 38,245 |
| DDPG | 10,480 ± 10,142 | 56,508 ± 52,261 |

A diferença de validação usa o critério de seleção de cada sistema. As curvas mostram a evolução entre os checkpoints.

Com ruído, o checkpoint final do TD3 variou 25,984 em J₁ e 0,000 p.p. em estabilização frente ao selecionado.
Com ruído, o checkpoint final do DDPG variou 53,788 em J₁ e 0,000 p.p. em estabilização frente ao selecionado.

[Sem ruído, melhores](vdp/trajectories_A_best.png) · [Sem ruído, finais](vdp/trajectories_A_last.png) · [Ruído de medição, melhores](vdp/trajectories_B_best.png) · [Ruído de medição, finais](vdp/trajectories_B_last.png) · [Validação](vdp/validation.png)

## Pêndulo invertido

### γ = 1 · sem ruído de medição

| Checkpoint | Método | Jγ | J₁ | Estabilização (%) | ∫u² dt | Saturação (%) | Falhas |
|---|---|---:|---:|---:|---:|---:|---:|
| Melhor por validação | TD3 | 12,153 ± 2,206 | 12,153 ± 2,206 | 85,4 ± 3,6 | 12,402 ± 2,314 | 14,92 ± 4,98 | 0/48 |
| Melhor por validação | DDPG | 8,712 ± 0,035 | 8,712 ± 0,035 | 100,0 ± 0,0 | 8,363 ± 0,136 | 8,37 ± 1,01 | 0/48 |
| Final | TD3 | 12,586 ± 2,093 | 12,586 ± 2,093 | 85,4 ± 3,6 | 11,946 ± 1,452 | 19,46 ± 2,73 | 0/48 |
| Final | DDPG | 8,694 ± 0,059 | 8,694 ± 0,059 | 66,7 ± 57,7 | 11,209 ± 5,010 | 8,47 ± 1,16 | 0/48 |

Melhor por validação. A diferença DDPG − TD3 foi -3,441 em Jγ, -3,441 em J₁ e 14,583 p.p. na estabilização.
Final. A diferença DDPG − TD3 foi -3,892 em Jγ, -3,892 em J₁ e -18,750 p.p. na estabilização.

[Por condição e realização](pendulum/A_g1/evaluation/cases.csv) · [Por semente](pendulum/A_g1/evaluation/by_seed.csv) · [Agregados](pendulum/A_g1/evaluation/summary.csv)

### γ = 0.99 · sem ruído de medição

| Checkpoint | Método | Jγ | J₁ | Estabilização (%) | ∫u² dt | Saturação (%) | Falhas |
|---|---|---:|---:|---:|---:|---:|---:|
| Melhor por validação | TD3 | 4,049 ± 0,029 | 9,631 ± 1,086 | 93,8 ± 6,2 | 9,143 ± 1,403 | 10,38 ± 6,16 | 0/48 |
| Melhor por validação | DDPG | 4,028 ± 0,010 | 8,578 ± 0,227 | 100,0 ± 0,0 | 8,716 ± 0,545 | 12,47 ± 0,92 | 0/48 |
| Final | TD3 | 4,048 ± 0,029 | 9,641 ± 1,086 | 93,8 ± 6,2 | 9,182 ± 1,408 | 10,61 ± 5,94 | 0/48 |
| Final | DDPG | 4,025 ± 0,002 | 8,469 ± 0,038 | 100,0 ± 0,0 | 8,576 ± 0,612 | 12,56 ± 0,92 | 0/48 |

Melhor por validação. A diferença DDPG − TD3 foi -0,021 em Jγ, -1,053 em J₁ e 6,250 p.p. na estabilização.
Final. A diferença DDPG − TD3 foi -0,023 em Jγ, -1,172 em J₁ e 6,250 p.p. na estabilização.

[Por condição e realização](pendulum/A_g099/evaluation/cases.csv) · [Por semente](pendulum/A_g099/evaluation/by_seed.csv) · [Agregados](pendulum/A_g099/evaluation/summary.csv)

### γ = 0.99 · medições ruidosas

| Checkpoint | Método | Jγ | J₁ | Estabilização (%) | ∫u² dt | Saturação (%) | Falhas |
|---|---|---:|---:|---:|---:|---:|---:|
| Melhor por validação | TD3 | 4,309 ± 0,186 / 0,003 | 12,035 ± 1,182 / 0,005 | 87,5 ± 0,0 / 0,0 | 16,472 ± 1,448 / 0,266 | 16,85 ± 2,13 / 0,15 | 0/576 |
| Melhor por validação | DDPG | 4,064 ± 0,017 / 0,001 | 9,822 ± 0,909 / 0,007 | 93,8 ± 6,2 / 0,0 | 11,919 ± 0,555 / 0,188 | 7,23 ± 2,76 / 0,13 | 0/576 |
| Final | TD3 | 4,439 ± 0,040 / 0,003 | 13,684 ± 1,768 / 0,007 | 83,3 ± 7,2 / 0,0 | 17,957 ± 1,302 / 0,278 | 20,39 ± 5,11 / 0,16 | 0/576 |
| Final | DDPG | 4,128 ± 0,069 / 0,002 | 10,675 ± 1,075 / 0,071 | 89,6 ± 3,6 / 0,0 | 15,219 ± 3,580 / 0,320 | 7,64 ± 6,28 / 0,18 | 0/576 |

Melhor por validação. A diferença DDPG − TD3 foi -0,245 em Jγ, -2,213 em J₁ e 6,250 p.p. na estabilização.
Final. A diferença DDPG − TD3 foi -0,311 em Jγ, -3,009 em J₁ e 6,250 p.p. na estabilização.

[Por condição e realização](pendulum/B_g099/evaluation/cases.csv) · [Por semente](pendulum/B_g099/evaluation/by_seed.csv) · [Agregados](pendulum/B_g099/evaluation/summary.csv)

### γ = 0.98 · medições ruidosas

| Checkpoint | Método | Jγ | J₁ | Estabilização (%) | ∫u² dt | Saturação (%) | Falhas |
|---|---|---:|---:|---:|---:|---:|---:|
| Melhor por validação | TD3 | 2,544 ± 0,032 / 0,003 | 16,480 ± 0,967 / 0,102 | 72,7 ± 3,5 / 0,6 | 18,420 ± 0,176 / 0,294 | 20,37 ± 9,31 / 0,16 | 0/576 |
| Melhor por validação | DDPG | 2,467 ± 0,002 / 0,001 | 10,968 ± 1,132 / 0,046 | 91,7 ± 3,6 / 0,0 | 13,483 ± 1,308 / 0,235 | 5,78 ± 1,22 / 0,19 | 0/576 |
| Final | TD3 | 2,540 ± 0,025 / 0,007 | 17,009 ± 1,883 / 0,637 | 62,3 ± 21,5 / 5,3 | 20,337 ± 3,251 / 1,113 | 20,36 ± 9,32 / 0,64 | 0/576 |
| Final | DDPG | 2,501 ± 0,004 / 0,001 | 13,869 ± 0,376 / 0,063 | 72,2 ± 15,6 / 9,6 | 18,183 ± 2,601 / 0,409 | 6,08 ± 3,06 / 0,16 | 0/576 |

Melhor por validação. A diferença DDPG − TD3 foi -0,078 em Jγ, -5,511 em J₁ e 18,924 p.p. na estabilização.
Final. A diferença DDPG − TD3 foi -0,039 em Jγ, -3,140 em J₁ e 9,896 p.p. na estabilização.

[Por condição e realização](pendulum/B_g098/evaluation/cases.csv) · [Por semente](pendulum/B_g098/evaluation/by_seed.csv) · [Agregados](pendulum/B_g098/evaluation/summary.csv)

### Efeito do ruído com γ = 0,99

| Método | Checkpoint | Δ Jγ | Δ J₁ | Δ estabilização (p.p.) |
|---|---|---:|---:|---:|
| TD3 | Melhor por validação | 0,260 | 2,404 | -6,250 |
| TD3 | Final | 0,391 | 4,043 | -10,417 |
| DDPG | Melhor por validação | 0,036 | 1,244 | -6,250 |
| DDPG | Final | 0,103 | 2,206 | -10,417 |

Variação calculada como ruidoso menos limpo. A comparação inclui a exposição ao ruído durante o treino e durante o teste.

| Método | Final − melhor em Jγ sem ruído | Final − melhor em Jγ com ruído |
|---|---:|---:|
| TD3 | -0,000 | 0,130 |
| DDPG | -0,003 | 0,064 |

Melhor por validação. TD3 apresentou o maior aumento de Jγ na transição para medições ruidosas (0,260).
Final. TD3 apresentou o maior aumento de Jγ na transição para medições ruidosas (0,391).

| Método | Validação final − melhor sem ruído | Validação final − melhor com ruído |
|---|---:|---:|
| TD3 | 0,002 ± 0,003 | 0,087 ± 0,151 |
| DDPG | 0,007 ± 0,008 | 0,080 ± 0,132 |

A diferença de validação usa o critério de seleção de cada sistema. As curvas mostram a evolução entre os checkpoints.

Com ruído, o checkpoint final do TD3 variou 1,649 em J₁ e -4,167 p.p. em estabilização frente ao selecionado.
Com ruído, o checkpoint final do DDPG variou 0,852 em J₁ e -4,167 p.p. em estabilização frente ao selecionado.

[Sem ruído, melhores](pendulum/trajectories_A_best.png) · [Sem ruído, finais](pendulum/trajectories_A_last.png) · [Ruído de medição, melhores](pendulum/trajectories_B_best.png) · [Ruído de medição, finais](pendulum/trajectories_B_last.png) · [Validação](pendulum/validation.png)

## Protocolo

O Grupo A é determinístico, com γ = 1 e 0,99. O Grupo B usa dinâmica determinística e medições com ruído, com γ = 0,99 e 0,98. Jγ compara algoritmos dentro da mesma condição. J₁ mantém o custo físico em todas as condições. Não há busca de hiperparâmetros. Os treinos novos foram encaminhados às duas RTX 5090, em até dois processos por GPU. Em γ = 1 sem ruído, foram copiadas as seis execuções por sistema do estudo anterior, com os mesmos orçamentos, sementes e validações.

Foram usados os orçamentos de 250 mil (`slow`) e 100 mil (`tau_fast`) interações para Van der Pol e pêndulo, respectivamente, a cada semente 10, 11 e 12. O ator usa 400 e 300 unidades, ReLU, BatchNorm com estatísticas fixas e centragem dos logits no equilíbrio antes da tanh. Cada crítico tem 400 e 300 unidades, recebe a ação após a primeira camada, divide a observação por 2 e a ação por 4. As camadas internas têm inicialização uniforme ±1/√fan-in, as saídas ±0,003. Adam usa 3×10⁻⁵ no ator e 10⁻³ no crítico, sem calendário, weight decay ou clipping. O replay guarda a ação já limitada e pares de observações consecutivas. A capacidade é 10⁶, com amostra uniforme de 64 com reposição e alvo de um passo. O aquecimento tem mil ações uniformes. O OU usa σ = 0,5, θ = 0,15 e passo interno 1 e é zerado a cada bloco. Os alvos usam bootstrap após truncamentos. Ambos recebem somente a observação corrente e o OU é desligado na avaliação.

O DDPG usa um crítico e faz atualizações do ator e dos alvos a cada rodada. O TD3 usa dois críticos e o mínimo dos alvos, com atraso 2. A suavização de ação alvo do TD3 é zero em todas as condições. Por atualização dos alvos, τ = 0,001 no Van der Pol e 0,005 no pêndulo. A aprendizagem usa apenas as transições coletadas.

- **Van der Pol.** μ = 1, Δt = 0,01 s e RK4 float32, ação em [−4, 4]. Custo Δt·[2(x₁²+x₂²)+u²]. Resets uniformes em [−2,2]² e blocos de 500 passos. A medição é o estado físico somado a dois erros gaussianos independentes com σ = (0,02, 0,02).
- **Pêndulo.** m = l = 1, g = 9,81, b = 0,1, Δt = 0,02 s, torque em [−2, 2] N·m, topo em θ = 0 módulo 2π. Custo Δt·[2(1−cos θ)+0,1ω²+0,01u²]. Resets uniformes em [−π,π] × [−2,2] e blocos de 500 passos. RK4 na coleta e validação, DOP853 de passo fixo no teste histórico. Os desvios padrão de sensor são 0,02 rad e 0,05 rad/s. Os erros são adicionados a θ e ω antes da formação de (sin θmed, cos θmed−1, ωmed).

As recompensas e as métricas usam o estado verdadeiro e a ação aplicada. Cada observação de chegada é reutilizada no passo seguinte dentro do bloco e no replay. A chegada do último passo ainda é medida para bootstrap. O reset inicia uma nova observação. Os geradores históricos independentes de inicialização (PyTorch), reset (NumPy), replay (NumPy), ações uniformes (seed+2) e OU (seed+1) foram preservados. A medição usa um gerador NumPy separado. Seeds de treino são 71000+seed no Van der Pol e 71100+seed no pêndulo. Para validação e teste, são 81021 e 91021 no Van der Pol e 81022 e 91022 no pêndulo. Os bancos de avaliação repetem os mesmos erros entre métodos, sementes, checkpoints e descontos no Grupo B.

O calendário de validação usa avaliações a cada 10 mil interações. No Van der Pol, primeiro vêm as falhas e depois a média com peso igual de domínio e perturbações de J₁ + 4 vezes a taxa de custo no quinto final, durante 80 s. O pêndulo usa o custo descontado médio em 10 s. Na condição ruidosa, cada caso tem três realizações fixas para seleção. O primeiro checkpoint prevalece no empate. O teste usa respectivamente 38 e 16 condições históricas e doze realizações por condição inicial quando ruidoso. As avaliações limpas têm uma realização. Melhor e final usam os mesmos pontos e realizações.

O sucesso do Van der Pol exige norma ≤0,001 no quinto final, e o do pêndulo exige erro angular periódico <0,1 rad e velocidade absoluta <0,2 rad/s no último segundo. Isso é calculado no estado verdadeiro. Saturação conta ações com módulo a menos de 10⁻⁵ do limite. Valores não finitos, e norma acima de 100 no Van der Pol, contam como falhas com custo infinito. O DP entre realizações é zero por convenção nas condições determinísticas.

As figuras sobrepõem os algoritmos na semente 10 e usam o primeiro caso do conjunto fixo e a realização de teste de índice zero. A comparação numérica usa as três sementes e todos os casos e realizações. No pêndulo, θ₀ = 2,65 rad e ω₀ = −3,50 rad/s. Essa velocidade fica fora dos resets originais. A série angular é contínua e o torque é mostrado por degraus. O IPOPT nominal determinístico aparece nos painéis compatíveis do pêndulo, com γ = 1 e 0,99, usando a referência histórica de 10 s. Em medições ruidosas, ele é uma referência nominal de problema determinístico. Na [figura atualizada do pêndulo](figuras_melhores/pendulum_ruido_medicao.png), o painel de γ = 0,98 inclui uma nova referência nominal para a mesma condição inicial, passo e limites. O custo numérico é 3.4117684253, com seis inicializações aceitas e verificação por reaplicação. [Diagnósticos do IPOPT](pendulum/B_g098/nominal_ipopt.json). Os gráficos e métricas foram obtidos após a seleção dos checkpoints.

Nas figuras atualizadas do Van der Pol, o IPOPT nominal usa o mesmo caso de 80 s, custo por etapa, limites e mapa RK4, em precisão dupla. A referência foi resolvida separadamente para γ = 1, 0.99 e 0.98, com custos 7.391464, 3.209102 e 1.869052, respectivamente. As duas inicializações de cada problema foram aceitas pelo solver. O painel ruidoso de γ = 0.99 usa a mesma referência nominal do painel limpo. Os dois sistemas usam DDPG em azul contínuo, TD3 em verde tracejado e IPOPT em laranja. [γ = 1](vdp/A_g1/nominal_ipopt.json) · [γ = 0.99](vdp/A_g099/nominal_ipopt.json) · [γ = 0.98](vdp/B_g098/nominal_ipopt.json)

## Reproduzir

Use um diretório novo. Os valores das intensidades podem ser alterados com `--vdp-sigma` e `--pendulum-sigma` na inicialização. Os arquivos de execução registram configuração e origem. Cada avaliação contém métricas por rollout, agregados por semente e arquivos NPZ com estados e ações para cada checkpoint.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR=/tmp/ddpg_td3_mpl
OUT=deep_rl/results_ddpg_td3_measurement_noise_repro
python deep_rl/measurement_noise_study.py "$OUT" --init
bash deep_rl/run_measurement_noise.sh "$OUT"
python deep_rl/evaluate_measurement_noise.py "$OUT"
python deep_rl/pendulum_nominal_reference.py "$OUT"
for COND in A_g1 A_g099 B_g098; do
  python deep_rl/vdp_nominal_reference.py "$OUT" "$COND"
done
python deep_rl/evaluate_measurement_noise.py "$OUT" --best-figures "$OUT/figuras_melhores"
python deep_rl/report_measurement_noise.py "$OUT"
(cd deep_rl && python -m unittest -v test_measurement_noise test_matched_ddpg test_td3_termination)
```
