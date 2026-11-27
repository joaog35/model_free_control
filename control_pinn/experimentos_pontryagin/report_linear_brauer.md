# Controle ótimo da difusão magnética nas plantas linear e Brauer

Comparação em 2 s de IPOPT, OCP-PINN contínua de Pontryagin, MIONet e evolução sem controle. A avaliação em 10 s compara redes MIONet treinadas especificamente para esse horizonte.

## Modelo físico e discretização

Com a = a_s z, Bᵧ = −aₓ e sⱼ(x) = sen(jπx/L), as duas plantas resolvem

```text
σ a_t − ∂ₓ[ν(|Bᵧ|) aₓ] = j_s u + j_ext
z_t = σ⁻¹ ∂ₓ[ν(a_s |zₓ|) zₓ] + (j_s/(σ a_s)) u + f
f = j_ext/(σ a_s)
```

A convenção anterior normaliza a fonte por (j_s) e usa (j_{ext}/j_s=0,02s_1).
Aqui isso equivale a (j_{ext}=2000s_1) A/m², ganho de atuação
0,7575758 s⁻¹ e (f=0,01515152s_1) s⁻¹.
A fonte também atua na simulação com (u=0).

Parâmetros comuns de 2 s. (L=0,1) m, 24 elementos P1, 23 graus de liberdade interiores,
(Δt=0,02) s, 100 intervalos, (γ=1), Dirichlet homogêneo,
(σ=6×10^6) S/m, (j_s=10^5) A/m², (a_s=0,022) T·m e
(B_s=1,1) T. O controle adimensional é constante
por elemento e intervalo, sem limite de amplitude. As fontes são montadas por
Gauss de dois pontos. A referência é estática.

A planta linear usa (ν=400) m/H, (D=6,666667e-05) m²/s,
(μ=1/ν=0,0025) H/m e (μ_r=1989,437).
A avaliação antiga usava (μ_r=100) e a lei artificial (D(z)=D_0(1+0,5z^2)).
A planta Brauer usa (ν(B)=k_1e^{k_2 B^2}+k_3), com
(k_1=3,8) m/H, (k_2=2,17) T⁻² e (k_3=396,2) m/H para aço
laminado a frio. A lei clássica cresce sem limite a campos altos.
[Brauer, IEEE Transactions on Magnetics 11(1), p. 81, 1975](https://doi.org/10.1109/TMAG.1975.1058555) ·
[Cálculo FEM com os mesmos coeficientes](https://journals.aps.org/prab/abstract/10.1103/9mnn-w7lj)

Para (h=L/24), seja (Gz) a diferença nodal direita menos esquerda por
elemento com os extremos preenchidos por zero. A implementação usa
(B_k=-a_sGz_k/h) e (K_k=Gᵀ diag(ν(B_k))G/h). Euler
semi-implícito resolve

```text
(M + Δt K_k/σ) z_(k+1) = M z_k + Δt (j_s/(σ a_s)) (H u_k + F_(k+1))
```

(M) é a massa P1 consistente, (H) é o operador de carga P0 e (F) é a
carga P1 de (j_{ext}/j_s). O fluxo usa a inclinação futura e a relutividade
elementar do início do passo. O autograd propaga pela relutividade defasada.
A convenção do custo soma os estágios (k=0, …, N-1) sem multiplicar por
(Δt), com (Q=(a_s/B_s)^2 K/L), (K=GᵀG/h), (R=(0,01/24)I) e
penalidade terminal ((0,03/Δt)e_Nᵀ Qe_N). A razão (a_s/B_s)
foi preservada ao mudar a escala.

### Piloto de campo

A 0,05 T, (ν_{Brauer}=400,02067) m/H. Esta rodada
adota as escalas fixadas no enunciado. O piloto arquivado da seleção original
usou 80 pares independentes, incluindo amplitudes e frequência extrapoladas.
Entre as escalas candidatas escolheu a maior com pico de (|B_y|) inicial
ou de referência até 1,85 T, exigindo que (ν) no P90 desses picos fosse
pelo menos 10% acima de 400 m/H. Em seguida verificou o replay IPOPT nos oito
perfis de maior pico, com critério de até 2 T. Escalas congeladas antes do treino.

Na escala selecionada, o máximo nos perfis foi 1,6 T, o P90
1,357 T, (ν) máxima 1375 m/H e a razão
(ν(P90)/ν(0)) foi 1,507. O maior pico no
replay IPOPT piloto foi 1,6 T.
Sem controle, o piloto chegou a 2,581 T.
A faixa nominal de até 2 T orienta a interpretação física. Todas as
excursões são mantidas na simulação com a exponencial original, inclusive
quando a discretização defasada levar a um campo acima dessa faixa.

[Protocolo, perfis piloto, versões e candidatos](protocolo.json)

## OCP-PINN contínua e condições de Pontryagin

A especificação das seções 6.2 e 6.3 foi fornecida no enunciado. O PDF
não estava entre os arquivos do repositório. A implementação aproveita a rede
espaço-temporal existente. A matriz de frequências, as sementes, o orçamento,
a colocação e o esquema de otimização abaixo foram definidos para esta rodada.

### Custo e derivação do adjunto

O integrando espacial é ℓ = qₐe² + c_B eₓ² + ρᵤu², com
e = z − r, c_B = q_B(a_s/B_s)², qₐ = 0, q_B = 1 e ρᵤ = 0,01.
Com produto interno ⟨v,w⟩ = (1/L)∫₀ᴸ vw dx, o custo contínuo integra
a média espacial de ℓ em t e acrescenta w_T = 0,03 s vezes a média
espacial terminal de qₐe² + c_Beₓ². Assim, J_c é aproximado por Δt·J_soma
via regra temporal à esquerda para os estágios, com o termo terminal
multiplicado por w_T. O IPOPT, os professores, o refinamento e os replays
usam J_soma. Multiplicar por Δt preserva os minimizadores na mesma malha.

Escreva A(z) = σ⁻¹∂ₓ[ν(a_s|zₓ|)zₓ]. A variação de seu fluxo na direção
v é ν_d(b)vₓ, pois d[ν(a_s|s|)s]/ds = ν(b)+bν′(b). Logo
A′(z)v = σ⁻¹∂ₓ[ν_d(b)vₓ]. A integração por partes em x para v e p nulos
nos extremos dá ⟨p,A′(z)v⟩ = −(1/(Lσ))∫ ν_d(b)pₓvₓ dx
= ⟨A′(z)p,v⟩. Na planta linear ν_d = 400 m/H. Em Brauer,
ν_d(b) = k₁ exp(k₂ b²)(1+2k₂ b²) + k₃. A derivada é suave em b = 0
por depender de (a_s zₓ)². A implementação diferencia os fluxos
ν(b)zₓ e ν_d(b)Pₓ completos, sem limitar a exponencial.

O Lagrangiano adiciona ∫⟨p,A(z)+g(u+f_J)−z_t⟩ dt a J_c. A variação do
estado tem termo temporal interno p_t e termo terminal −p(T)δz(T).
A variação de ℓ em z é 2qₐe − 2c_Beₓₓ no produto interno espacial.
Com p = TP, a estacionariedade em u dá 2ρᵤu + gTP = 0.
Os resíduos implementados em unidades físicas de x e t são

~~~text
R_state      = z_t − σ⁻¹∂ₓ[ν(b)zₓ] − g(u + f_J)
R_adjoint    = −T P_t − (T/σ)∂ₓ[ν_d(b)Pₓ] − 2qₐe + 2c_B eₓₓ
R_optimality = u + gT P/(2ρᵤ)
R_initial    = z(x,0) − z₀(x)
R_terminal   = P(x,T) − (2w_T/T)[qₐe(x,T) − c_B eₓₓ(x,T)]
~~~

Aqui f_J = j_ext/j_s e g = j_s/(σ a_s). As referências r e rₓₓ da PINN
são senoidais analíticas. No FEM todos os métodos usam r nodal P1 e
r_B = −a_s rₓ constante por elemento. A rede trabalha com (x/L,t/T)
e o autograd aplica a regra da cadeia a partir de (x,t) físicos, incluindo
1/L, 1/L² e 1/T.

### Rede, colocação e perda

A entrada inclui dois valores lineares 2ξ − 1, 2τ − 1 e 18 Fourier features,
na ordem cossenos e senos da matriz Ω. As nove linhas determinísticas de Ω
são (j/2,0), j = 1,…,6, e (0,f), f ∈ {0,25, 0,5, 1}.
São frequências axiais em ciclos por unidade normalizada, sem amostragem
aleatória. Os hertz temporais são 0,125, 0,25 e 0,5. A seed 817 governa
a inicialização e as primeiras sequências de colocação. A MLP conjunta
20–64–64–64–3 tem 9.859 parâmetros e tanh nas três ocultas, Xavier normal nas ocultas,
vieses zero e camada linear de saída inicialmente zero. A construção da
MLP usa parâmetros float32 antes da conversão para float64.
Os campos z = s_z·4ξ(1−ξ)·ẑ e P = s_P·4ξ(1−ξ)·P̂ satisfazem
as bordas exatamente. O controle é a terceira saída livre. As condições
inicial e terminal entram na perda. O treino é em malha aberta, sem rótulos
ou medições, com custo de replay calculado apenas na avaliação.

A perda é L_state + 5 L_adjoint + 2 L_optimality + 10 L_initial +
10 L_terminal + L_data, com L_data = 0. Cada termo é a média dos
quadrados de seu resíduo na sua própria colocação. Os argumentos das
médias são TR_state/s_state, R_adjoint/s_adjoint, R_optimality/s_u,
R_initial/s_z e R_terminal/s_P. As escalas fixas por caso são

~~~text
κ = q_B (a_s/(B_s L))²       α_D = D_ref T/L²        D_ref = 400/σ
q_eff = qₐ + κ π²            β = gT
s_z = max(1, max_nós |z₀|, Σ |coeficientes de r|)
s_P = max(2 q_eff s_z/(α_D π²+1), (2w_T/T) q_eff s_z, 10⁻⁸)
s_state = s_z max(1, α_D π²)
s_adjoint = max(1, 2 q_eff s_z)
s_u = 1
~~~

A fase Adam usa 3.000 épocas float64, lote completo, betas (0,9,0,999),
epsilon 10⁻⁸ e taxa em cosseno de 10⁻³ a 10⁻⁵. A colocação usa 1.024
pontos Sobol embaralhados no interior, com tempo uniforme para metade e
tempo normalizado ao quadrado para a outra metade. Há 128 pontos
equidistantes fixos em t = 0 e 64 pontos Sobol em T. A cada 250 épocas
o interior e o terminal são reamostrados com seed 817 + época. Para
seleção, o conjunto fixo de 2.048 pontos interiores uniformes e 128
terminais tem seed 100817, e usa os mesmos pontos iniciais do treino.
A cada 100 épocas e no início registra-se a perda neste conjunto.
O gradiente Adam registrado é avaliado antes da atualização da época.

A segunda fase parte do melhor Adam pela perda ponderada de seleção.
Usa L-BFGS com Wolfe forte, memória 50, taxa 1, tolerância de gradiente
10⁻¹⁰ e de mudança 10⁻¹⁴. A colocação com seed 50817 fica fixa.
São seis blocos com até 150 iterações e 300 avaliações por bloco, mantendo
o estado do otimizador. A seleção considera os iterados aceitos avaliados
no fim de cada bloco. Limite de orçamento e parada pelo gradiente são
reportados separadamente. A seleção usa a perda de colocação de
validação, independentemente do custo FEM.

Após congelar os pesos, diagnosticou-se o modelo com novos pontos
Sobol de interior, terminal e inicial (2.048/128/256), seeds
272097/272098/272099, além de 257 instantes em cada borda. As perdas
de treino e seleção são adimensionais. Os resíduos brutos correspondem
à escala de cada equação. O de estado está em s⁻¹. O campo de erro
entre previsão e replay é reconstruído a partir do potencial nodal.

[Implementação da PINN](pontryagin.py) · [Plantas e IPOPT](plantas.py) · [Supervisão e refinamento da MIONet](treino.py) · [Verificação numérica](verificar.py)

## Resultados lado a lado

As duas plantas compartilham a relutividade de baixo campo de 400 m/H,
a malha, as escalas físicas, os perfis, o custo e a força externa. O modelo
de Brauer avalia a relutividade por célula a partir do campo reconstruído.
Cada planta tem professores IPOPT e checkpoints MIONet próprios. O IPOPT
é um benchmark numérico local.

### Casos ilustrativos de 2 s

| Caso | Método | J linear | J Brauer | ΔJ Brauer−linear [%] | Gap linear [%] | Gap Brauer [%] |
| --- | --- | --- | --- | --- | --- | --- |
| caso_1 | IPOPT | 1,782 | 1,782 | -0,0181 | 0 | 0 |
| caso_1 | OCP-PINN | 1,845 | 1,844 | -0,02656 | 3,525 | 3,516 |
| caso_1 | MIONet | 1,855 | 1,857 | 0,105 | 4,091 | 4,219 |
| caso_1 | Sem controle | 16,11 | 16,04 | -0,4394 | 804 | 800,2 |
| caso_2 | IPOPT | 0,5439 | 0,544 | 0,001537 | 0 | 0 |
| caso_2 | OCP-PINN | 0,5532 | 0,5531 | -0,01989 | 1,704 | 1,682 |
| caso_2 | MIONet | 0,5774 | 0,5563 | -3,657 | 6,156 | 2,272 |
| caso_2 | Sem controle | 4,716 | 4,716 | 4,815e-07 | 766,9 | 766,9 |
| caso_3 | IPOPT | 1,088 | 1,088 | -0,01181 | 0 | 0 |
| caso_3 | OCP-PINN | 1,161 | 1,16 | -0,05176 | 6,637 | 6,595 |
| caso_3 | MIONet | 1,105 | 1,114 | 0,8007 | 1,513 | 2,338 |
| caso_3 | Sem controle | 12,44 | 12,39 | -0,3449 | 1043 | 1039 |
| caso_4 | IPOPT | 0,9628 | 0,9603 | -0,257 | 0 | 0 |
| caso_4 | OCP-PINN | 1,063 | 1,049 | -1,247 | 10,38 | 9,285 |
| caso_4 | MIONet | 1,227 | 1,112 | -9,343 | 27,45 | 15,84 |
| caso_4 | Sem controle | 11,89 | 11,76 | -1,093 | 1135 | 1125 |

### Generalização de 2 s

| Grupo | Alteração | Mediana linear [%] | Mediana Brauer [%] | P90 linear [%] | P90 Brauer [%] | Falhas linear/Brauer |
| --- | --- | --- | --- | --- | --- | --- |
| ID | todos | 8,133 | 6,867 | 26,67 | 29,94 | 0/0 |
| amplitude | todos | 18,11 | 17,58 | 73,48 | 44,49 | 0/0 |
| frequencia | todos | 83,36 | 90,05 | 913,3 | 1026 | 0/0 |
| grade | todos | 7,022 | 4,724 | 65,97 | 36,38 | 0/0 |
| amplitude | initial | 6,468 | 6,08 | 18,27 | 21,8 | 0/0 |
| amplitude | reference | 35,79 | 23,1 | 88,28 | 58,64 | 0/0 |
| frequencia | initial | 34,74 | 33,25 | 71,29 | 81,99 | 0/0 |
| frequencia | reference | 187,4 | 188,1 | 1291 | 1292 | 0/0 |

### Campo e atuação tardia

![Relutividades e faixa de campo](figuras/curvas_constitutivas.png)

[Relutividades e faixa de campo em PDF](figuras/curvas_constitutivas.pdf)

**Linear**. Pico absoluto geral de 1,79 T e do IPOPT de 1,79 T. O IPOPT visitou relutividades até 400 m/H, razão máxima/mínima 1. Houve 0 trajetórias acima de 2 T.
O corte comum foi 0,54 s (tolerância IPOPT). IPOPT teve RMS de u de 0,1076 antes dos últimos cinco passos e 0,07157 nesses passos. OCP-PINN teve RMS de u de 0,1075 antes dos últimos cinco passos e 0,09618 nesses passos. MIONet teve RMS de u de 0,08086 antes dos últimos cinco passos e 0,05607 nesses passos.

**Brauer**. Pico absoluto geral de 2,937 T e do IPOPT de 1,79 T. O IPOPT visitou relutividades até 4362 m/H, razão máxima/mínima 10,91. Houve 3 trajetórias acima de 2 T.
O corte comum foi 0,54 s (tolerância IPOPT). IPOPT teve RMS de u de 0,108 antes dos últimos cinco passos e 0,07189 nesses passos. OCP-PINN teve RMS de u de 0,1078 antes dos últimos cinco passos e 0,09674 nesses passos. MIONet teve RMS de u de 0,1202 antes dos últimos cinco passos e 0,07413 nesses passos.

### Ablação de 10 s

| Caso | Método | J linear | J Brauer | Gap linear [%] | Gap Brauer [%] |
| --- | --- | --- | --- | --- | --- |
| caso_1 | IPOPT | 1,783 | 1,782 | 0 | 0 |
| caso_1 | Supervisionada | 9,613 | 9,677 | 439,3 | 442,9 |
| caso_1 | Refinada | 9,017 | 8,508 | 405,8 | 377,4 |
| caso_2 | IPOPT | 0,545 | 0,5451 | 0 | 0 |
| caso_2 | Supervisionada | 1,305 | 1,304 | 139,5 | 139,3 |
| caso_2 | Refinada | 0,8812 | 0,9549 | 61,67 | 75,19 |
| caso_3 | IPOPT | 1,096 | 1,096 | 0 | 0 |
| caso_3 | Supervisionada | 5,795 | 5,774 | 428,5 | 426,7 |
| caso_3 | Refinada | 5,525 | 6,336 | 403,9 | 477,9 |
| caso_4 | IPOPT | 1,008 | 1,006 | 0 | 0 |
| caso_4 | Supervisionada | 16,75 | 16,69 | 1562 | 1559 |
| caso_4 | Refinada | 16,47 | 16,15 | 1534 | 1505 |

### Leitura dos resultados

A maior diferença relativa de custo IPOPT entre plantas nos casos ilustrativos foi 0,257%, no caso 4. A relutividade Brauer variou mais do que o custo total. Os gaps das MIONets também refletem o ajuste e a generalização de dois modelos treinados separadamente.

No grupo dentro da distribuição, o gap mediano foi 8,133% na planta linear e 6,867% na Brauer. Os respectivos P90 foram 26,67% e 29,94%.

Na planta linear, 4/4 replays OCP-PINN foram finitos e 4/4 chegaram ao limite do orçamento L-BFGS. Os gaps ficaram entre 1,704% e 10,38%.

Na planta linear, a extrapolação de amplitude teve gap mediano de 6,468% ao alterar o estado inicial e 35,79% ao alterar a referência.

Na planta linear, a extrapolação de frequência teve gap mediano de 34,74% ao alterar o estado inicial e 187,4% ao alterar a referência.

Em 10 s, o refinamento da planta linear reduziu o custo em 4/4 casos. A redução da soma dos custos foi 4,699%.

Na planta brauer, 4/4 replays OCP-PINN foram finitos e 4/4 chegaram ao limite do orçamento L-BFGS. Os gaps ficaram entre 1,682% e 9,285%.

Na planta brauer, a extrapolação de amplitude teve gap mediano de 6,08% ao alterar o estado inicial e 23,1% ao alterar a referência.

Na planta brauer, a extrapolação de frequência teve gap mediano de 33,25% ao alterar o estado inicial e 188,1% ao alterar a referência.

Em 10 s, o refinamento da planta brauer reduziu o custo em 3/4 casos. A redução da soma dos custos foi 4,479%.

A ablação de 10 s ainda apresenta gaps altos em relação ao IPOPT. As tabelas mostram o efeito do refinamento por caso.

## Planta Linear

### Treinamentos

#### MIONet

Cada planta usa seu próprio professor IPOPT. Os exemplos são
((z_k,z_{ref},x_e,t_k,u^*_{k,e})) da mesma trajetória e instante. A
divisão é por caso inteiro. Os rótulos são as ações reaplicadas na planta
correspondente. Há 64/12 casos de treino/validação em 2 s, com 6.400/1.200
snapshots e 24 alvos por snapshot. Em 10 s são 32/8 casos, com 16.000/4.000
snapshots disponíveis. Os perfis geradores coincidem entre as plantas.

As branches recebem 23 valores nodais internos do estado e 33 valores
da referência em posições equidistantes, interpolados em P1 com extremos
fixos em zero. Cada sensor usa média e desvio-padrão populacional
calculados no treino, com piso (10^{-6}) no desvio. O trunk recebe
(2x_e/L-1,2t_k/T-1), com (x_e) no centro do elemento. Cada uma das três
redes usa três camadas ocultas de 128 unidades com tanh e saída linear
de dimensão 128. O controle é a soma do produto componente a componente
das duas branches e do trunk, mais um viés escalar. São 156.417 parâmetros.
Inicialização Xavier normal, vieses zero, inicialização em float32 e
treino em float64. A perda de supervisão é a média de
(((u-u^*)/1)^2) sobre casos, passos amostrados e células.

Adam usa betas (0,9, 0,999), epsilon (10^{-8}), sem decaimento de pesos.
Em 2 s são 3.000 épocas, lotes de 16 casos por até 16 instantes,
permutação por época, taxa inicial 0,001, cosseno até (10^{-6}) e validação
na primeira época, a cada 10 épocas e no final. Em 10 s são 300 épocas,
lotes de 8 casos por 32 instantes, 128 instantes por caso e época,
incluindo os 16 iniciais e os 16 finais, taxa inicial 0,0002, mesmo piso e
validação a cada 5 épocas e na primeira. O orçamento de épocas é fixo.
O checkpoint é o mínimo custo médio finito de validação em malha fechada
no horizonte inteiro. Normalizadores e pesos ficam congelados nos testes.

O refinamento de 10 s parte do melhor supervisionado da mesma planta.
Em cada época inicializa três rollouts de 24 passos no estado do professor
em cada caso de treino. As janelas são a inicial, uma intermediária
sorteada uniformemente entre os inícios admissíveis e a final. A perda
é (J_{início}+(452/24)J_{meio}+J_{fim}+MSE(u,u^*)), com terminal
apenas na última janela e MSE em estados do professor nas três janelas.
Adam faz uma atualização por época, por 240 épocas, taxa (6×10^{-5})
com cosseno até (2×10^{-6}), clip da norma do gradiente em 1,
e descarta atualização com custo ou gradiente não finito. Valida desde a
época zero e a cada cinco épocas com o mesmo critério de seleção.

| Fase | Dispositivo | Época selecionada / registrada | J validação | J professor | Validações inválidas | Tempo total [s] |
| --- | --- | --- | --- | --- | --- | --- |
| Supervisão 2 s | cuda:0 NVIDIA GeForce RTX 5090 | 900 / 3000 | 1,453 | 1,408 | 0 | 159 |
| Supervisão 10 s | cuda:0 NVIDIA GeForce RTX 5090 | 55 / 300 | 8,454 | 1,083 | 0 | 15,38 |
| Refinamento 10 s | cuda:0 NVIDIA GeForce RTX 5090 | 20 / 240 | 7,997 | 1,083 | 0 | 17,24 |

**Supervisão 2 s** · [Histórico](linear/treino_T2/training_metrics.json) · [Melhor checkpoint](linear/treino_T2/best.pt) · [Último checkpoint](linear/treino_T2/last.pt)

SHA-256 do melhor `181a24142a8288096fd388f12c43956f1064e66f876942432a965fdcb82b93e7` e do último `039658ea2cca95c9e7148459c7f0d1c7425cf46424651c3d7afde090c994a218`.

**Supervisão 10 s** · [Histórico](linear/treino_T10/training_metrics.json) · [Melhor checkpoint](linear/treino_T10/best.pt) · [Último checkpoint](linear/treino_T10/last.pt)

SHA-256 do melhor `b47c8317673a6bf2ea14a69643d1feaaa7d6a68fb95c37f3858ac00810c65534` e do último `427dc1cce3f0635d3ea74dbf2a15c752723d56fa82a429d806687248c15d65e9`.

**Refinamento 10 s** · [Histórico](linear/treino_T10/refined/training_metrics.json) · [Melhor checkpoint](linear/treino_T10/refined/best.pt) · [Último checkpoint](linear/treino_T10/refined/last.pt)

SHA-256 do melhor `74af56050d839e0afcaeddd313eff51f6bb8a5e624ed180dee7fac3e9a5621f8` e do último `26f1ed0698cce64b3eedfa50837dc4b579fe19b3026c1703cd9ae8b63987c5ed`.

**2 s** · [Configuração](linear/treino_T2/config.json) · [Divisão](linear/treino_T2/perfis_treino_validacao.json) · [Sensores e normalizadores](linear/treino_T2/sensores_normalizadores.json) · [Dados](linear/treino_T2/dataset.npz) · [Diagnóstico dos professores](linear/treino_T2/professores.json).

**10 s** · [Configuração](linear/treino_T10/config.json) · [Divisão](linear/treino_T10/perfis_treino_validacao.json) · [Sensores e normalizadores](linear/treino_T10/sensores_normalizadores.json) · [Dados](linear/treino_T10/dataset.npz) · [Diagnóstico dos professores](linear/treino_T10/professores.json).

![Custo de validação e seleção dos checkpoints](linear/figuras/selecao_checkpoint.png)

[Custo de validação e seleção dos checkpoints em PDF](linear/figuras/selecao_checkpoint.pdf)

![Perdas supervisionadas e de refinamento da MIONet](linear/figuras/historico_mionet.png)

[Perdas supervisionadas e de refinamento da MIONet em PDF](linear/figuras/historico_mionet.pdf)

#### Diagnósticos da OCP-PINN contínua


| Caso | Replay | Status | Iter. | ∥∇∥∞ | RMSE previsão/replay z | Maior RMS espacial z | RMSE previsão/replay B [T] | Treino [s] | Dispositivo |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| caso_1 | finito | limite_iteracoes | 900 | 0,01038 | 0,02774 | 0,03032 | 0,02649 | 109 | cuda:0 |
| caso_2 | finito | limite_iteracoes | 900 | 0,003483 | 0,01456 | 0,01595 | 0,01011 | 43,08 | cuda:0 |
| caso_3 | finito | limite_iteracoes | 900 | 0,01909 | 0,02325 | 0,02647 | 0,02825 | 43,48 | cuda:0 |
| caso_4 | finito | limite_iteracoes | 900 | 0,02836 | 0,02222 | 0,02668 | 0,03353 | 44,24 | cuda:0 |

| Caso | Condição | RMS normalizado | RMS bruto | Máximo absoluto bruto |
| --- | --- | --- | --- | --- |
| caso_1 | state | 0,007486 | 0,003743 | 0,0246 |
| caso_1 | adjoint | 0,004837 | 0,004837 | 0,07638 |
| caso_1 | optimality | 0,004587 | 0,004587 | 0,02858 |
| caso_1 | initial | 0,0005362 | 0,0005362 | 0,0009911 |
| caso_1 | terminal | 0,0005053 | 0,0003526 | 0,0006874 |
| caso_2 | state | 0,004004 | 0,002002 | 0,01316 |
| caso_2 | adjoint | 0,002443 | 0,002443 | 0,01196 |
| caso_2 | optimality | 0,002166 | 0,002166 | 0,01663 |
| caso_2 | initial | 0,0001454 | 0,0001454 | 0,0002685 |
| caso_2 | terminal | 0,0001521 | 0,0001061 | 0,0002421 |
| caso_3 | state | 0,009646 | 0,004823 | 0,03518 |
| caso_3 | adjoint | 0,006012 | 0,006012 | 0,05606 |
| caso_3 | optimality | 0,006299 | 0,006299 | 0,04591 |
| caso_3 | initial | 0,0006419 | 0,0006419 | 0,001597 |
| caso_3 | terminal | 0,00136 | 0,0009487 | 0,001602 |
| caso_4 | state | 0,01247 | 0,006233 | 0,03337 |
| caso_4 | adjoint | 0,008073 | 0,008073 | 0,08341 |
| caso_4 | optimality | 0,009355 | 0,009355 | 0,07763 |
| caso_4 | initial | 0,003251 | 0,003251 | 0,007322 |
| caso_4 | terminal | 0,001604 | 0,001119 | 0,001864 |

- caso_1 · seleção lbfgs 900, perda de seleção 0,0002113, gradiente ∞ registrado 0,01038, máximos de borda de z e P 0 e 0. SHA-256 4fff5c992a28dd8f22769d02d15d678b51ecbf31e1073a0937b35752a2f86807. [Configuração](linear/dados/caso_1_OCP-PINN_config.json) · [Histórico](linear/dados/caso_1_OCP-PINN_historico.json) · [Pontos e resíduos](linear/dados/caso_1_OCP-PINN_residuos.npz) · [Pesos](linear/dados/caso_1_OCP-PINN.pt)
- caso_2 · seleção lbfgs 900, perda de seleção 5,634e-05, gradiente ∞ registrado 0,003483, máximos de borda de z e P 0 e 0. SHA-256 8c0a10caca397e9e54ffc3665438c73bc56f341d94f27cc1e412e3382e21d8a3. [Configuração](linear/dados/caso_2_OCP-PINN_config.json) · [Histórico](linear/dados/caso_2_OCP-PINN_historico.json) · [Pontos e resíduos](linear/dados/caso_2_OCP-PINN_residuos.npz) · [Pesos](linear/dados/caso_2_OCP-PINN.pt)
- caso_3 · seleção lbfgs 900, perda de seleção 0,0003868, gradiente ∞ registrado 0,01909, máximos de borda de z e P 0 e 0. SHA-256 8a8b0ebaffba5a261991a9fa8495dcac36e1f590ced1f201ddb5f687fc3935c0. [Configuração](linear/dados/caso_3_OCP-PINN_config.json) · [Histórico](linear/dados/caso_3_OCP-PINN_historico.json) · [Pontos e resíduos](linear/dados/caso_3_OCP-PINN_residuos.npz) · [Pesos](linear/dados/caso_3_OCP-PINN.pt)
- caso_4 · seleção lbfgs 900, perda de seleção 0,0007597, gradiente ∞ registrado 0,02836, máximos de borda de z e P 0 e 0. SHA-256 d42ac50658ddc204b50bbe68ca26f267df89d9fc24b5e9e480df1d4e50849164. [Configuração](linear/dados/caso_4_OCP-PINN_config.json) · [Histórico](linear/dados/caso_4_OCP-PINN_historico.json) · [Pontos e resíduos](linear/dados/caso_4_OCP-PINN_residuos.npz) · [Pesos](linear/dados/caso_4_OCP-PINN.pt)

![Componentes da perda OCP-PINN e validação](linear/figuras/historico_ocp_pinn.png)

[Componentes da perda OCP-PINN e validação em PDF](linear/figuras/historico_ocp_pinn.pdf)

[Resíduos independentes em CSV](linear/residuos_pinn.csv)


### Casos ilustrativos de 2 s

O IPOPT é um benchmark numérico de otimização local, com transcrição de
múltiplos tiros, tolerância global e de restrições de 10⁻⁹ e até 1.000
iterações. A inicialização usa replay com controle zero na planta linear
e replay com ação de Riccati de baixo campo na planta Brauer. O programa
reaplica as ações, compara estados e custo com a solução do NLP, e exige
erro máximo de estado ≤ 10⁻⁷ e concordância de custo com tolerâncias
absoluta 10⁻⁹ e relativa 10⁻⁷. A MIONet lê o estado atualizado a cada passo
e a OCP-PINN fornece u nos centros dos elementos em tₖ, mantido em cada célula e em todo o intervalo Δt.

O RMS espacial de z usa √(eᵀMe/L), com M consistente. O RMS do campo e do
controle usa a média quadrática das 24 células de mesmo comprimento.
Os RMSE temporais de potencial e campo usam a regra trapezoidal. Os
erros terminais são RMS espaciais. O potencial físico em T·m é a_s vezes
o erro normalizado de z. O esforço é Δt vezes a soma dos quadrados do
RMS espacial do controle. O pico é o maior |u| em toda a trajetória.

Nas figuras de campo, a interpolação cúbica PCHIP passa pelos centros
dos elementos e é estendida com valor constante até as bordas.
Essa reconstrução visual também se aplica à referência.
As métricas usam o campo FEM constante por elemento.

| Caso | z₀ | zref |
| --- | --- | --- |
| 1 | 0,8 s₁ + 0,3 s₂ | 0 |
| 2 | 0 | 0,5 s₁ |
| 3 | 0,8 s₁ + 0,2 s₂ | 0,35 s₁ − 0,18 s₂ |
| 4 | 0,6 s₁ + 0,25 s₂ + 0,15 s₄ + 0,08 s₅ | 0,35 s₁ − 0,15 s₂ + 0,1 s₄ |

#### Caso 1

| Método | J | Gap [%] | RMSE z | RMSE B [T] | z terminal | B terminal [T] | Esforço [s] | Pico \|u\| | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IPOPT | 1,782 | 0 | 0,1342 | 0,1016 | 0,002131 | 0,001474 | 1,659 | 7,016 | Solve_Succeeded |
| OCP-PINN | 1,845 | 3,525 | 0,1302 | 0,09922 | 0,02739 | 0,02382 | 1,864 | 7,471 | limite_iteracoes |
| MIONet | 1,855 | 4,091 | 0,1309 | 0,1032 | 0,02735 | 0,03293 | 1,752 | 6,857 | executado |
| Sem controle | 16,11 | 804 | 0,5646 | 0,4383 | 0,53 | 0,3959 | 0 | 0 | executado |

| Método | Solução ou treino [s] | Inferência [s] | Replay e métricas [s] | Avaliação total [s] |
| --- | --- | --- | --- | --- |
| IPOPT | 0,02129 | — | 0,001115 | 0,001115 |
| OCP-PINN | 109 | 0,001124 | 0,001221 | 0,001221 |
| MIONet | — | 0,01218 | 0,001474 | 0,01366 |
| Sem controle | — | — | 0,00105 | 0,00105 |

![Perfis iniciais e de referência](linear/figuras/caso_1_perfis.png)

[Perfis iniciais e de referência em PDF](linear/figuras/caso_1_perfis.pdf)

![Campo em espaço e tempo](linear/figuras/caso_1_campo.png)

[Campo em espaço e tempo em PDF](linear/figuras/caso_1_campo.pdf)

![Erros, norma do controle e custo acumulado](linear/figuras/caso_1_curvas.png)

[Erros, norma do controle e custo acumulado em PDF](linear/figuras/caso_1_curvas.pdf)

#### Caso 2

| Método | J | Gap [%] | RMSE z | RMSE B [T] | z terminal | B terminal [T] | Esforço [s] | Pico \|u\| | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IPOPT | 0,5439 | 0 | 0,08108 | 0,05608 | 0,002455 | 0,001698 | 0,5188 | 2,969 | Solve_Succeeded |
| OCP-PINN | 0,5532 | 1,704 | 0,07847 | 0,05428 | 0,01298 | 0,009067 | 0,57 | 3,112 | limite_iteracoes |
| MIONet | 0,5774 | 6,156 | 0,08314 | 0,05941 | 0,02609 | 0,0227 | 0,5214 | 3,183 | executado |
| Sem controle | 4,716 | 766,9 | 0,3428 | 0,2371 | 0,333 | 0,2303 | 0 | 0 | executado |

| Método | Solução ou treino [s] | Inferência [s] | Replay e métricas [s] | Avaliação total [s] |
| --- | --- | --- | --- | --- |
| IPOPT | 0,007846 | — | 0,001117 | 0,001117 |
| OCP-PINN | 43,08 | 0,0008539 | 0,001141 | 0,001141 |
| MIONet | — | 0,01092 | 0,001263 | 0,01219 |
| Sem controle | — | — | 0,001034 | 0,001034 |

![Perfis iniciais e de referência](linear/figuras/caso_2_perfis.png)

[Perfis iniciais e de referência em PDF](linear/figuras/caso_2_perfis.pdf)

![Campo em espaço e tempo](linear/figuras/caso_2_campo.png)

[Campo em espaço e tempo em PDF](linear/figuras/caso_2_campo.pdf)

![Erros, norma do controle e custo acumulado](linear/figuras/caso_2_curvas.png)

[Erros, norma do controle e custo acumulado em PDF](linear/figuras/caso_2_curvas.pdf)

#### Caso 3

| Método | J | Gap [%] | RMSE z | RMSE B [T] | z terminal | B terminal [T] | Esforço [s] | Pico \|u\| | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IPOPT | 1,088 | 0 | 0,08502 | 0,07879 | 0,003131 | 0,004162 | 0,9972 | 6,226 | Solve_Succeeded |
| OCP-PINN | 1,161 | 6,637 | 0,08337 | 0,07809 | 0,02633 | 0,02532 | 1,159 | 6,68 | limite_iteracoes |
| MIONet | 1,105 | 1,513 | 0,08595 | 0,08046 | 0,01348 | 0,01406 | 0,986 | 6,033 | executado |
| Sem controle | 12,44 | 1043 | 0,3763 | 0,3852 | 0,3402 | 0,3446 | 0 | 0 | executado |

| Método | Solução ou treino [s] | Inferência [s] | Replay e métricas [s] | Avaliação total [s] |
| --- | --- | --- | --- | --- |
| IPOPT | 0,007535 | — | 0,001062 | 0,001062 |
| OCP-PINN | 43,48 | 0,0008068 | 0,001107 | 0,001107 |
| MIONet | — | 0,01072 | 0,001216 | 0,01194 |
| Sem controle | — | — | 0,001032 | 0,001032 |

![Perfis iniciais e de referência](linear/figuras/caso_3_perfis.png)

[Perfis iniciais e de referência em PDF](linear/figuras/caso_3_perfis.pdf)

![Campo em espaço e tempo](linear/figuras/caso_3_campo.png)

[Campo em espaço e tempo em PDF](linear/figuras/caso_3_campo.pdf)

![Erros, norma do controle e custo acumulado](linear/figuras/caso_3_curvas.png)

[Erros, norma do controle e custo acumulado em PDF](linear/figuras/caso_3_curvas.pdf)

#### Caso 4

| Método | J | Gap [%] | RMSE z | RMSE B [T] | z terminal | B terminal [T] | Esforço [s] | Pico \|u\| | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IPOPT | 0,9628 | 0 | 0,06168 | 0,07347 | 0,003909 | 0,008696 | 0,857 | 6,383 | Solve_Succeeded |
| OCP-PINN | 1,063 | 10,38 | 0,06116 | 0,07422 | 0,01815 | 0,02198 | 1,038 | 7,212 | limite_iteracoes |
| MIONet | 1,227 | 27,45 | 0,07782 | 0,09931 | 0,04254 | 0,08213 | 0,6367 | 4,744 | executado |
| Sem controle | 11,89 | 1135 | 0,2941 | 0,3763 | 0,2604 | 0,3454 | 0 | 0 | executado |

| Método | Solução ou treino [s] | Inferência [s] | Replay e métricas [s] | Avaliação total [s] |
| --- | --- | --- | --- | --- |
| IPOPT | 0,007661 | — | 0,00104 | 0,00104 |
| OCP-PINN | 44,24 | 0,0008171 | 0,001099 | 0,001099 |
| MIONet | — | 0,01084 | 0,001232 | 0,01207 |
| Sem controle | — | — | 0,001006 | 0,001006 |

![Perfis iniciais e de referência](linear/figuras/caso_4_perfis.png)

[Perfis iniciais e de referência em PDF](linear/figuras/caso_4_perfis.pdf)

![Campo em espaço e tempo](linear/figuras/caso_4_campo.png)

[Campo em espaço e tempo em PDF](linear/figuras/caso_4_campo.pdf)

![Erros, norma do controle e custo acumulado](linear/figuras/caso_4_curvas.png)

[Erros, norma do controle e custo acumulado em PDF](linear/figuras/caso_4_curvas.pdf)

#### Controle tardio no caso 4

Corte comum em **0,54 s** (tolerância IPOPT). O critério procura erro relativo RMS espacial de z ≤ 5% em todos os instantes restantes, por pelo menos 20 intervalos. O erro relativo IPOPT mínimo foi 0,08833% e terminou em 1,409%. Limites simétricos comuns entre painéis de ±7,212 no mapa completo e ±0,3122 no ampliado.

| Método | Erro z RMS médio | Erro relativo médio [%] | Erro B RMS médio [T] | RMS u | Pico \|u\| | RMS espacial mínimo u | RMS u antes dos últimos 5 passos | RMS u últimos 5 passos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IPOPT | 0,00224 | 0,8074 | 0,002065 | 0,1055 | 0,29 | 0,04142 | 0,1076 | 0,07157 |
| OCP-PINN | 0,02106 | 7,589 | 0,02927 | 0,1068 | 0,2966 | 0,09444 | 0,1075 | 0,09618 |
| MIONet | 0,03365 | 12,13 | 0,05478 | 0,07941 | 0,3122 | 0,05563 | 0,08086 | 0,05607 |
| Sem controle | 0,2827 | 101,9 | 0,3606 | 0 | 0 | 0 | 0 | 0 |

Houve ação distribuída mensurável em todos os intervalos após o corte para IPOPT, OCP-PINN, MIONet. O critério foi RMS espacial mínimo de u acima de 10⁻⁸.

![Controle no horizonte completo](linear/figuras/caso_4_controle_completo.png)

[Controle no horizonte completo em PDF](linear/figuras/caso_4_controle_completo.pdf)

![Controle na janela após o corte](linear/figuras/caso_4_controle_janela.png)

[Controle na janela após o corte em PDF](linear/figuras/caso_4_controle_janela.pdf)

![Superfície do controle](linear/figuras/caso_4_superficie_u.png)

[Superfície do controle em PDF](linear/figuras/caso_4_superficie_u.pdf)

![Superfície do campo e referência em malha](linear/figuras/caso_4_superficie_B.png)

[Superfície do campo e referência em malha em PDF](linear/figuras/caso_4_superficie_B.pdf)

### Generalização em 2 s

Seed 20261123. O gerador usa coeficientes uniformes. O estado inicial tem
modos 1 e 2 nos intervalos ±1 e ±0,4, modo 3 ou 4 equiprovável em ±0,2
com inclusão 0,8 e modo 5 em ±0,1 com inclusão 0,5. A referência tem modos
1 e 2 em ±0,6 e ±0,2 e modo 3 ou 4 equiprovável em ±0,1 com inclusão 0,8.
A amplitude extrapolada substitui o coeficiente do modo 1 por módulo
uniforme de 1,1 a 1,5 vezes seu limite, com sinal aleatório. A frequência
adiciona 0,05 do modo 6. Os primeiros 15 pares de cada extrapolação
alteram o estado inicial e os demais alteram a referência. A grade
15 × 15 usa A em [−1,5 a 1,5] e C em [−0,9 a 0,9] com segundos modos 0,2
e −0,15 respectivamente. A verificação compara cada par nodal completo
com atol 10⁻¹⁰ e rtol zero entre as partições do mesmo horizonte.

Gap = 100 × (J_MIONet − J_IPOPT)/J_IPOPT. As estatísticas percentuais
usam pares válidos com J_IPOPT > 10⁻¹⁰. A proporção até 10% usa o mesmo
denominador. Falhas e custos próximos de zero aparecem separadamente.
Os tempos de inferência incluem a codificação de referência e o cálculo
do trunk uma vez por caso, mais a branch de estado e a leitura a cada
passo. Avaliação MIONet inclui inferência, simulação e montagem do resultado.

| Grupo | Alteração | Pares | Gaps válidos | Média [%] | Mediana [%] | P90 [%] | ≤10% [%] | Falhas | J≈0 | Média \|ΔJ\| (J≈0) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ID | Todos | 100 | 100 | 16,73 | 8,133 | 26,67 | 62 | 0 | 0 | — |
| amplitude | Todos | 30 | 30 | 28,87 | 18,11 | 73,48 | 33,33 | 0 | 0 | — |
| frequencia | Todos | 30 | 30 | 260,5 | 83,36 | 913,3 | 6,667 | 0 | 0 | — |
| grade | Todos | 225 | 225 | 23,93 | 7,022 | 65,97 | 56,44 | 0 | 0 | — |
| amplitude | Inicial | 15 | 15 | 10,57 | 6,468 | 18,27 | 66,67 | 0 | 0 | — |
| amplitude | Referência | 15 | 15 | 47,17 | 35,79 | 88,28 | 0 | 0 | 0 | — |
| frequencia | Inicial | 15 | 15 | 37,68 | 34,74 | 71,29 | 13,33 | 0 | 0 | — |
| frequencia | Referência | 15 | 15 | 483,3 | 187,4 | 1291 | 0 | 0 | 0 | — |

Gaps negativos observados em 0 pares. A auditoria gravou 0 reinicializações IPOPT. [Auditoria dos gaps negativos](linear/auditoria_gaps_negativos.json)

| Método | Operação | n | Mediana [s] | P90 [s] |
| --- | --- | --- | --- | --- |
| IPOPT | guess_s | 160 | 0,0009965 | 0,001011 |
| IPOPT | solve_s | 160 | 0,007562 | 0,007671 |
| IPOPT | evaluation_s | 160 | 0,001057 | 0,00111 |
| MIONet | inference_s | 160 | 0,01087 | 0,01115 |
| MIONet | replay_and_metrics_s | 160 | 0,001252 | 0,001329 |
| MIONet | evaluation_s | 160 | 0,01211 | 0,01244 |
| Sem controle | evaluation_s | 160 | 0,001016 | 0,001043 |

![Distribuição acumulada dos gaps](linear/figuras/generalizacao_distribuicao.png)

[Distribuição acumulada dos gaps em PDF](linear/figuras/generalizacao_distribuicao.pdf)

![Grade A × C](linear/figuras/generalizacao_grade.png)

[Grade A × C em PDF](linear/figuras/generalizacao_grade.pdf)

### Faixa visitada e verificação numérica

| Método | Trajetórias | B min [T] | B max [T] | \|B\| min [T] | \|B\| max [T] | ν min [m/H] | ν max [m/H] | ν max/min | Trajetórias >2 T |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Todos | 1171 | -1,79 | 1,666 | 0 | 1,79 | 400 | 400 | 1 | 0 |
| IPOPT | 389 | -1,79 | 1,666 | 0 | 1,79 | 400 | 400 | 1 | 0 |
| OCP-PINN | 4 | -1,408 | 0,705 | 0 | 1,408 | 400 | 400 | 1 | 0 |
| MIONet | 389 | -1,79 | 1,666 | 0 | 1,79 | 400 | 400 | 1 | 0 |
| Sem controle | 389 | -1,79 | 1,666 | 0 | 1,79 | 400 | 400 | 1 | 0 |

![Curvas constitutivas e faixa visitada](figuras/curvas_constitutivas.png)

[Curvas constitutivas e faixa visitada em PDF](figuras/curvas_constitutivas.pdf)

Nos 17 replays comparados com os mesmos controles e estados iniciais, as maiores diferenças NumPy–PyTorch foram 0 em z e 1,776e-15 no custo. [Comparação NumPy–PyTorch](linear/verificacao/numpy_pytorch.json)

Na redução de Δt para 0,01 s, cada ação original é mantida por dois passos.
A comparação do custo usa Δt·J para manter a mesma unidade de soma temporal
e peso terminal. As diferenças máximas em z e B são medidas nos instantes
comuns. O IPOPT também é resolvido na grade fina partindo do replay fino.

| Caso | Método | Máx. \|Δz\| | Máx. \|ΔB\| [T] | Pico grosso/fino [T] | Δ(dt·J) [%] | IPOPT fino dt·J | Status fino |
| --- | --- | --- | --- | --- | --- | --- | --- |
| caso_1 | IPOPT | 0,000527 | 0,0006441 | 0,9613 / 0,9613 | -2,903 | 0,03459 | Solve_Succeeded |
| caso_1 | OCP-PINN | 0,0005654 | 0,000722 | 0,9613 / 0,9613 | -2,737 | — | — |
| caso_1 | MIONet | 0,0005315 | 0,0008871 | 0,9613 / 0,9613 | -2,771 | — | — |
| caso_1 | Sem controle | 0,0001386 | 0,0001834 | 0,9613 / 0,9613 | -0,1226 | — | — |
| caso_4 | IPOPT | 0,001022 | 0,002893 | 1,408 / 1,408 | -5,005 | 0,01827 | Solve_Succeeded |
| caso_4 | OCP-PINN | 0,001162 | 0,003606 | 1,408 / 1,408 | -4,243 | — | — |
| caso_4 | MIONet | 0,0009189 | 0,00239 | 1,408 / 1,408 | -3,846 | — | — |
| caso_4 | Sem controle | 0,0005481 | 0,0016 | 1,408 / 1,408 | -0,1686 | — | — |
| amplitude_006 | IPOPT | 0,0005769 | 0,001619 | 1,79 / 1,79 | -2,646 | 0,05209 | Solve_Succeeded |
| amplitude_006 | MIONet | 0,0005359 | 0,00195 | 1,79 / 1,79 | -1,692 | — | — |
| amplitude_006 | Sem controle | 0,0003576 | 0,001029 | 1,79 / 1,79 | -0,1255 | — | — |
| amplitude_011 | IPOPT | 0,0008455 | 0,00206 | 1,666 / 1,666 | -4,241 | 0,02393 | Solve_Succeeded |
| amplitude_011 | MIONet | 0,0007898 | 0,001819 | 1,666 / 1,666 | -3,573 | — | — |
| amplitude_011 | Sem controle | 0,000352 | 0,0008622 | 1,666 / 1,666 | -0,4601 | — | — |
| frequencia_020 | IPOPT | 0,00129 | 0,00423 | 0,7709 / 0,7709 | -4,304 | 0,02617 | Solve_Succeeded |
| frequencia_020 | MIONet | 0,00102 | 0,003092 | 0,7709 / 0,7709 | -1,304 | — | — |
| frequencia_020 | Sem controle | 0,0003764 | 0,001086 | 0,7709 / 0,7709 | -0,2081 | — | — |

[Resultados da redução de passo e trajetórias NPZ](linear/verificacao/)

#### Tangente, adjunto e refinamento espacial

A derivada da forma fraca do operador instantâneo foi testada com diferenças centrais de passo 10⁻⁶ em quatro estados, incluindo dois de campo inicial intenso. O maior erro relativo do tangente foi 3,482e-10. O maior erro de dualidade normalizado foi 1,028e-10. [Teste de tangente e adjunto](linear/verificacao/adjunto.json)

O refinamento manteve o mesmo controle P0 físico por repetição nas células e subpassos. Os perfis analíticos foram reamostrados nos nós finos. O potencial foi comparado nos nós comuns, e o campo fino foi promediado em cada célula grossa. As diferenças medem a sensibilidade numérica do replay para a mesma ação, mantendo o controlador fixo. Houve 0 falhas nos 42 replays refinados.

| Caso | Método | Elementos | Δt [s] | Pico original [T] | Pico refinado [T] | Máx. Δz | Máx. ΔB [T] | Δ(dt·J) [%] | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| caso_1 | IPOPT | 48 | 0,02 | 0,9613 | 0,966 | 0,001707 | 0,002084 | 0,2688 | executado |
| caso_1 | OCP-PINN | 48 | 0,02 | 0,9613 | 0,966 | 0,001832 | 0,002337 | 0,02324 | executado |
| caso_1 | MIONet | 48 | 0,02 | 0,9613 | 0,966 | 0,001718 | 0,002885 | 0,322 | executado |
| caso_1 | Sem controle | 48 | 0,02 | 0,9613 | 0,966 | 0,0004482 | 0,000593 | 0,254 | executado |
| caso_4 | IPOPT | 48 | 0,02 | 1,408 | 1,441 | 0,003232 | 0,009134 | 0,9047 | executado |
| caso_4 | OCP-PINN | 48 | 0,02 | 1,408 | 1,441 | 0,003682 | 0,01161 | -0,2638 | executado |
| caso_4 | MIONet | 48 | 0,02 | 1,408 | 1,441 | 0,002894 | 0,007608 | 1,388 | executado |
| caso_4 | Sem controle | 48 | 0,02 | 1,408 | 1,441 | 0,001739 | 0,005068 | 0,6047 | executado |
| amplitude_006 | IPOPT | 48 | 0,02 | 1,79 | 1,813 | 0,001836 | 0,005086 | 0,2376 | executado |
| amplitude_006 | MIONet | 48 | 0,02 | 1,79 | 1,813 | 0,001708 | 0,006282 | 0,5728 | executado |
| amplitude_006 | Sem controle | 48 | 0,02 | 1,79 | 1,813 | 0,001137 | 0,003263 | 0,2067 | executado |
| amplitude_011 | IPOPT | 48 | 0,02 | 1,666 | 1,685 | 0,002701 | 0,00659 | 0,6808 | executado |
| amplitude_011 | MIONet | 48 | 0,02 | 1,666 | 1,685 | 0,002536 | 0,005806 | 1,251 | executado |
| amplitude_011 | Sem controle | 48 | 0,02 | 1,666 | 1,685 | 0,001127 | 0,002756 | 0,7862 | executado |
| caso_1 | IPOPT | 48 | 0,01 | 0,9613 | 0,966 | 0,001183 | 0,001444 | -2,643 | executado |
| caso_1 | OCP-PINN | 48 | 0,01 | 0,9613 | 0,966 | 0,00127 | 0,001625 | -2,723 | executado |
| caso_1 | MIONet | 48 | 0,01 | 0,9613 | 0,966 | 0,001193 | 0,002006 | -2,457 | executado |
| caso_1 | Sem controle | 48 | 0,01 | 0,9613 | 0,966 | 0,0003104 | 0,0004107 | 0,1313 | executado |
| caso_4 | IPOPT | 48 | 0,01 | 1,408 | 1,441 | 0,002242 | 0,006359 | -4,166 | executado |
| caso_4 | OCP-PINN | 48 | 0,01 | 1,408 | 1,441 | 0,002554 | 0,008198 | -4,571 | executado |
| caso_4 | MIONet | 48 | 0,01 | 1,408 | 1,441 | 0,001999 | 0,00534 | -2,506 | executado |
| caso_4 | Sem controle | 48 | 0,01 | 1,408 | 1,441 | 0,0012 | 0,003498 | 0,4327 | executado |
| amplitude_006 | IPOPT | 48 | 0,01 | 1,79 | 1,813 | 0,001271 | 0,003534 | -2,419 | executado |
| amplitude_006 | MIONet | 48 | 0,01 | 1,79 | 1,813 | 0,001188 | 0,004402 | -1,125 | executado |
| amplitude_006 | Sem controle | 48 | 0,01 | 1,79 | 1,813 | 0,0007849 | 0,002252 | 0,08042 | executado |
| amplitude_011 | IPOPT | 48 | 0,01 | 1,666 | 1,685 | 0,001875 | 0,004585 | -3,607 | executado |
| amplitude_011 | MIONet | 48 | 0,01 | 1,666 | 1,685 | 0,00176 | 0,004028 | -2,359 | executado |
| amplitude_011 | Sem controle | 48 | 0,01 | 1,666 | 1,685 | 0,0007787 | 0,001904 | 0,3228 | executado |
| caso_1 | IPOPT | 24 | 0,005 | 0,9613 | 0,9613 | 0,000791 | 0,0009667 | -4,331 | executado |
| caso_1 | OCP-PINN | 24 | 0,005 | 0,9613 | 0,9613 | 0,0008486 | 0,001085 | -4,08 | executado |
| caso_1 | MIONet | 24 | 0,005 | 0,9613 | 0,9613 | 0,0007982 | 0,001333 | -4,135 | executado |
| caso_1 | Sem controle | 24 | 0,005 | 0,9613 | 0,9613 | 0,000208 | 0,0002753 | -0,184 | executado |
| caso_4 | IPOPT | 24 | 0,005 | 1,408 | 1,408 | 0,001539 | 0,004355 | -7,435 | executado |
| caso_4 | OCP-PINN | 24 | 0,005 | 1,408 | 1,408 | 0,001749 | 0,005437 | -6,278 | executado |
| caso_4 | MIONet | 24 | 0,005 | 1,408 | 1,408 | 0,001382 | 0,003607 | -5,725 | executado |
| caso_4 | Sem controle | 24 | 0,005 | 1,408 | 1,408 | 0,0008241 | 0,002407 | -0,2523 | executado |
| amplitude_006 | IPOPT | 24 | 0,005 | 1,79 | 1,79 | 0,0008675 | 0,002438 | -3,95 | executado |
| amplitude_006 | MIONet | 24 | 0,005 | 1,79 | 1,79 | 0,0008066 | 0,002943 | -2,531 | executado |
| amplitude_006 | Sem controle | 24 | 0,005 | 1,79 | 1,79 | 0,0005376 | 0,001548 | -0,1882 | executado |
| amplitude_011 | IPOPT | 24 | 0,005 | 1,666 | 1,666 | 0,001271 | 0,003099 | -6,306 | executado |
| amplitude_011 | MIONet | 24 | 0,005 | 1,666 | 1,666 | 0,001187 | 0,002736 | -5,332 | executado |
| amplitude_011 | Sem controle | 24 | 0,005 | 1,666 | 1,666 | 0,0005288 | 0,001295 | -0,6899 | executado |

[Replays refinados, picos e status](linear/verificacao/refinamento_espaco_tempo.json)

### Ablação separada de 10 s

O horizonte de 500 intervalos usa a mesma física, fonte, escala, malha,
custo e perfis ilustrativos. Os checkpoints foram treinados para esse
horizonte e os controles do IPOPT foram resolvidos e reaplicados para
os mesmos casos. A supervisão e o refinamento são avaliados em malha
fechada desde t = 0 por todo o horizonte.

| Caso | Método | Status | J | Gap [%] | RMSE z | RMSE B [T] | z terminal | B terminal [T] | Esforço [s] | Pico \|u\| |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| caso_1 | IPOPT | Solve_Succeeded | 1,783 | 0 | 0,06002 | 0,04545 | 0,002055 | 0,001422 | 1,661 | 7,016 |
| caso_1 | Supervisionada | executado | 9,613 | 439,3 | 0,1328 | 0,142 | 0,6106 | 0,4976 | 1,945 | 3,987 |
| caso_1 | Refinada | executado | 9,017 | 405,8 | 0,1301 | 0,1378 | 0,5704 | 0,4918 | 1,74 | 3,881 |
| caso_2 | IPOPT | Solve_Succeeded | 0,545 | 0 | 0,03626 | 0,02508 | 0,002408 | 0,001665 | 0,521 | 2,969 |
| caso_2 | Supervisionada | executado | 1,305 | 139,5 | 0,04874 | 0,04967 | 0,1184 | 0,08541 | 0,5099 | 3,179 |
| caso_2 | Refinada | executado | 0,8812 | 61,67 | 0,04385 | 0,03882 | 0,07339 | 0,05409 | 0,4629 | 3,033 |
| caso_3 | IPOPT | Solve_Succeeded | 1,096 | 0 | 0,03802 | 0,03524 | 0,003146 | 0,004167 | 1,013 | 6,226 |
| caso_3 | Supervisionada | executado | 5,795 | 428,5 | 0,07091 | 0,1146 | 0,03377 | 0,04543 | 0,5848 | 2,17 |
| caso_3 | Refinada | executado | 5,525 | 403,9 | 0,0806 | 0,1113 | 0,2623 | 0,1927 | 0,5942 | 2,109 |
| caso_4 | IPOPT | Solve_Succeeded | 1,008 | 0 | 0,02759 | 0,03286 | 0,003915 | 0,008697 | 0,947 | 6,383 |
| caso_4 | Supervisionada | executado | 16,75 | 1562 | 0,1007 | 0,1996 | 0,2064 | 0,2217 | 0,3028 | 1,122 |
| caso_4 | Refinada | executado | 16,47 | 1534 | 0,09747 | 0,1984 | 0,0663 | 0,1701 | 0,1762 | 1,084 |

[Trajetórias, configuração, métricas e tempos da ablação](linear/ablacao_T10/)

### Execução e reprodução

Resultados principais presentes em 1171/1171 avaliações, com 0 falhas de simulação ou solução. Ablação com 12/12 replays válidos. Os status de parada das OCP-PINNs são reportados separadamente.


- [Configuração física do FEM](linear/dados/configuracao.json) · [Perfis nodais dos testes](linear/casos.json)
- [Trajetórias NPZ, status JSON e pesos OCP-PINN](linear/dados/) · [Métricas por caso](linear/metricas_por_caso.csv)
- [Gaps por caso](linear/gaps_por_caso.csv) · [Estatísticas](linear/estatisticas_generalizacao.csv) · [Faixas](linear/faixas_campo.csv) · [Tempos](linear/tempos_generalizacao.csv)
- [Log de benchmarks](linear/benchmark.txt) · [Log de PINN](linear/pinn.txt) · [Log de MIONet 2 s](linear/treino_T2.log) · [Log de treino 10 s](linear/treino_T10.log)
- [Log de avaliação MIONet](linear/mionet.log) · [Log de ablação](linear/ablacao.log) · [Log de verificação](linear/verificacao.log)
- [Ambiente de execução](ambiente.json) · [Identificação dos checkpoints](linear/identificacao_checkpoints.json)

Seeds de piloto, treino, validação, teste, inicialização das MIONets e
refinamento são 86431, 52731, 69433, 20261123, 10 e 51. A OCP-PINN usa 817.
IPOPT e os replays FEM foram executados na CPU. Os registros por
caso e por horizonte identificam as GPUs de treino. Os datasets IPOPT,
checkpoints e replays desta rodada foram gerados nesta avaliação.

A partir da raiz do repositório, com o ambiente de bibliotecas indicado,
o comando abaixo reproduz o fluxo. Os estágios completos reconhecem os
artefatos existentes. Para recalcular tudo, use uma cópia do projeto sem
os subdiretórios de resultados deste experimento e sem o protocolo gerado.

```bash
PYTHON_BIN=python bash control_pinn/experimentos_pontryagin/reproduzir.sh
```

[Script de reprodução](reproduzir.sh)

## Planta Brauer

### Treinamentos

#### MIONet

Cada planta usa seu próprio professor IPOPT. Os exemplos são
((z_k,z_{ref},x_e,t_k,u^*_{k,e})) da mesma trajetória e instante. A
divisão é por caso inteiro. Os rótulos são as ações reaplicadas na planta
correspondente. Há 64/12 casos de treino/validação em 2 s, com 6.400/1.200
snapshots e 24 alvos por snapshot. Em 10 s são 32/8 casos, com 16.000/4.000
snapshots disponíveis. Os perfis geradores coincidem entre as plantas.

As branches recebem 23 valores nodais internos do estado e 33 valores
da referência em posições equidistantes, interpolados em P1 com extremos
fixos em zero. Cada sensor usa média e desvio-padrão populacional
calculados no treino, com piso (10^{-6}) no desvio. O trunk recebe
(2x_e/L-1,2t_k/T-1), com (x_e) no centro do elemento. Cada uma das três
redes usa três camadas ocultas de 128 unidades com tanh e saída linear
de dimensão 128. O controle é a soma do produto componente a componente
das duas branches e do trunk, mais um viés escalar. São 156.417 parâmetros.
Inicialização Xavier normal, vieses zero, inicialização em float32 e
treino em float64. A perda de supervisão é a média de
(((u-u^*)/1)^2) sobre casos, passos amostrados e células.

Adam usa betas (0,9, 0,999), epsilon (10^{-8}), sem decaimento de pesos.
Em 2 s são 3.000 épocas, lotes de 16 casos por até 16 instantes,
permutação por época, taxa inicial 0,001, cosseno até (10^{-6}) e validação
na primeira época, a cada 10 épocas e no final. Em 10 s são 300 épocas,
lotes de 8 casos por 32 instantes, 128 instantes por caso e época,
incluindo os 16 iniciais e os 16 finais, taxa inicial 0,0002, mesmo piso e
validação a cada 5 épocas e na primeira. O orçamento de épocas é fixo.
O checkpoint é o mínimo custo médio finito de validação em malha fechada
no horizonte inteiro. Normalizadores e pesos ficam congelados nos testes.

O refinamento de 10 s parte do melhor supervisionado da mesma planta.
Em cada época inicializa três rollouts de 24 passos no estado do professor
em cada caso de treino. As janelas são a inicial, uma intermediária
sorteada uniformemente entre os inícios admissíveis e a final. A perda
é (J_{início}+(452/24)J_{meio}+J_{fim}+MSE(u,u^*)), com terminal
apenas na última janela e MSE em estados do professor nas três janelas.
Adam faz uma atualização por época, por 240 épocas, taxa (6×10^{-5})
com cosseno até (2×10^{-6}), clip da norma do gradiente em 1,
e descarta atualização com custo ou gradiente não finito. Valida desde a
época zero e a cada cinco épocas com o mesmo critério de seleção.

| Fase | Dispositivo | Época selecionada / registrada | J validação | J professor | Validações inválidas | Tempo total [s] |
| --- | --- | --- | --- | --- | --- | --- |
| Supervisão 2 s | cuda:1 NVIDIA GeForce RTX 5090 | 630 / 3000 | 1,464 | 1,408 | 0 | 172,1 |
| Supervisão 10 s | cuda:1 NVIDIA GeForce RTX 5090 | 55 / 300 | 8,411 | 1,083 | 40 | 19,9 |
| Refinamento 10 s | cuda:1 NVIDIA GeForce RTX 5090 | 15 / 240 | 7,985 | 1,083 | 0 | 54,06 |

**Supervisão 2 s** · [Histórico](brauer/treino_T2/training_metrics.json) · [Melhor checkpoint](brauer/treino_T2/best.pt) · [Último checkpoint](brauer/treino_T2/last.pt)

SHA-256 do melhor `b935d33851cc4f95ff81ec3a1ef5a1bd45e27b4d65dc7bc40178f226d36548b6` e do último `7db714f16fdda282e5061022b76e9996c88c2e47a6ec0f3fff6976484761f44f`.

**Supervisão 10 s** · [Histórico](brauer/treino_T10/training_metrics.json) · [Melhor checkpoint](brauer/treino_T10/best.pt) · [Último checkpoint](brauer/treino_T10/last.pt)

SHA-256 do melhor `cb43b0b7950e9e7d0cf90f4fce9a52e88a1184b41ec9ea67c689d01128842f9e` e do último `05780c27ebab199b82846393e515c8dc48660cb751c68a03301b4ab317dacc22`.

**Refinamento 10 s** · [Histórico](brauer/treino_T10/refined/training_metrics.json) · [Melhor checkpoint](brauer/treino_T10/refined/best.pt) · [Último checkpoint](brauer/treino_T10/refined/last.pt)

SHA-256 do melhor `2dc2f9acbd0d26c6e271b5ad51a0d56799e722876dc1a0852941797938e4c63d` e do último `08ffdd68eac00d8b098484f261eb6e5324f55cc57b33c34c3cbac7d7fa9ff205`.

**2 s** · [Configuração](brauer/treino_T2/config.json) · [Divisão](brauer/treino_T2/perfis_treino_validacao.json) · [Sensores e normalizadores](brauer/treino_T2/sensores_normalizadores.json) · [Dados](brauer/treino_T2/dataset.npz) · [Diagnóstico dos professores](brauer/treino_T2/professores.json).

**10 s** · [Configuração](brauer/treino_T10/config.json) · [Divisão](brauer/treino_T10/perfis_treino_validacao.json) · [Sensores e normalizadores](brauer/treino_T10/sensores_normalizadores.json) · [Dados](brauer/treino_T10/dataset.npz) · [Diagnóstico dos professores](brauer/treino_T10/professores.json).

![Custo de validação e seleção dos checkpoints](brauer/figuras/selecao_checkpoint.png)

[Custo de validação e seleção dos checkpoints em PDF](brauer/figuras/selecao_checkpoint.pdf)

![Perdas supervisionadas e de refinamento da MIONet](brauer/figuras/historico_mionet.png)

[Perdas supervisionadas e de refinamento da MIONet em PDF](brauer/figuras/historico_mionet.pdf)

#### Diagnósticos da OCP-PINN contínua


| Caso | Replay | Status | Iter. | ∥∇∥∞ | RMSE previsão/replay z | Maior RMS espacial z | RMSE previsão/replay B [T] | Treino [s] | Dispositivo |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| caso_1 | finito | limite_iteracoes | 900 | 0,005727 | 0,02773 | 0,03027 | 0,02648 | 132,3 | cuda:1 |
| caso_2 | finito | limite_iteracoes | 900 | 0,001837 | 0,01452 | 0,01588 | 0,01008 | 60,43 | cuda:1 |
| caso_3 | finito | limite_iteracoes | 900 | 0,005455 | 0,02328 | 0,02644 | 0,02824 | 57,29 | cuda:1 |
| caso_4 | finito | limite_iteracoes | 900 | 0,05341 | 0,02132 | 0,02567 | 0,03157 | 94,72 | cuda:1 |

| Caso | Condição | RMS normalizado | RMS bruto | Máximo absoluto bruto |
| --- | --- | --- | --- | --- |
| caso_1 | state | 0,007553 | 0,003776 | 0,02622 |
| caso_1 | adjoint | 0,004962 | 0,004962 | 0,07741 |
| caso_1 | optimality | 0,00464 | 0,00464 | 0,02787 |
| caso_1 | initial | 0,0004984 | 0,0004984 | 0,001003 |
| caso_1 | terminal | 0,0004863 | 0,0003393 | 0,0006519 |
| caso_2 | state | 0,004079 | 0,002039 | 0,01364 |
| caso_2 | adjoint | 0,002466 | 0,002466 | 0,01201 |
| caso_2 | optimality | 0,002255 | 0,002255 | 0,01736 |
| caso_2 | initial | 0,0001663 | 0,0001663 | 0,0003695 |
| caso_2 | terminal | 0,0001491 | 0,0001041 | 0,0002415 |
| caso_3 | state | 0,009775 | 0,004888 | 0,03664 |
| caso_3 | adjoint | 0,00608 | 0,00608 | 0,05491 |
| caso_3 | optimality | 0,006424 | 0,006424 | 0,04752 |
| caso_3 | initial | 0,000736 | 0,000736 | 0,001778 |
| caso_3 | terminal | 0,001356 | 0,0009461 | 0,001593 |
| caso_4 | state | 0,01284 | 0,006418 | 0,06115 |
| caso_4 | adjoint | 0,00861 | 0,00861 | 0,07819 |
| caso_4 | optimality | 0,01067 | 0,01067 | 0,1085 |
| caso_4 | initial | 0,003886 | 0,003886 | 0,007125 |
| caso_4 | terminal | 0,001556 | 0,001086 | 0,001796 |

- caso_1 · seleção lbfgs 900, perda de seleção 0,000217, gradiente ∞ registrado 0,005727, máximos de borda de z e P 0 e 0. SHA-256 ed0c0cc2f1f2c6b820b9e10e1030a747fe194039de33c8b1653fd1dd7b6e6a3a. [Configuração](brauer/dados/caso_1_OCP-PINN_config.json) · [Histórico](brauer/dados/caso_1_OCP-PINN_historico.json) · [Pontos e resíduos](brauer/dados/caso_1_OCP-PINN_residuos.npz) · [Pesos](brauer/dados/caso_1_OCP-PINN.pt)
- caso_2 · seleção lbfgs 900, perda de seleção 5,831e-05, gradiente ∞ registrado 0,001837, máximos de borda de z e P 0 e 0. SHA-256 5999e7ccef54f6a525197828b822832cd1711de5fdeb86f7611c0fe24b7c3a74. [Configuração](brauer/dados/caso_2_OCP-PINN_config.json) · [Histórico](brauer/dados/caso_2_OCP-PINN_historico.json) · [Pontos e resíduos](brauer/dados/caso_2_OCP-PINN_residuos.npz) · [Pesos](brauer/dados/caso_2_OCP-PINN.pt)
- caso_3 · seleção lbfgs 900, perda de seleção 0,0003978, gradiente ∞ registrado 0,005455, máximos de borda de z e P 0 e 0. SHA-256 ecae934b0d42ba77ebdf8c48d7121d5d0aff3ec79286b4b83a6911c934720d52. [Configuração](brauer/dados/caso_3_OCP-PINN_config.json) · [Histórico](brauer/dados/caso_3_OCP-PINN_historico.json) · [Pontos e resíduos](brauer/dados/caso_3_OCP-PINN_residuos.npz) · [Pesos](brauer/dados/caso_3_OCP-PINN.pt)
- caso_4 · seleção lbfgs 900, perda de seleção 0,001285, gradiente ∞ registrado 0,05341, máximos de borda de z e P 0 e 0. SHA-256 d3bc2e34962f925e137855c16a6096f88c9a9139f3876d2c2cf3bf4c4c6bc072. [Configuração](brauer/dados/caso_4_OCP-PINN_config.json) · [Histórico](brauer/dados/caso_4_OCP-PINN_historico.json) · [Pontos e resíduos](brauer/dados/caso_4_OCP-PINN_residuos.npz) · [Pesos](brauer/dados/caso_4_OCP-PINN.pt)

![Componentes da perda OCP-PINN e validação](brauer/figuras/historico_ocp_pinn.png)

[Componentes da perda OCP-PINN e validação em PDF](brauer/figuras/historico_ocp_pinn.pdf)

[Resíduos independentes em CSV](brauer/residuos_pinn.csv)


### Casos ilustrativos de 2 s

O IPOPT é um benchmark numérico de otimização local, com transcrição de
múltiplos tiros, tolerância global e de restrições de 10⁻⁹ e até 1.000
iterações. A inicialização usa replay com controle zero na planta linear
e replay com ação de Riccati de baixo campo na planta Brauer. O programa
reaplica as ações, compara estados e custo com a solução do NLP, e exige
erro máximo de estado ≤ 10⁻⁷ e concordância de custo com tolerâncias
absoluta 10⁻⁹ e relativa 10⁻⁷. A MIONet lê o estado atualizado a cada passo
e a OCP-PINN fornece u nos centros dos elementos em tₖ, mantido em cada célula e em todo o intervalo Δt.

O RMS espacial de z usa √(eᵀMe/L), com M consistente. O RMS do campo e do
controle usa a média quadrática das 24 células de mesmo comprimento.
Os RMSE temporais de potencial e campo usam a regra trapezoidal. Os
erros terminais são RMS espaciais. O potencial físico em T·m é a_s vezes
o erro normalizado de z. O esforço é Δt vezes a soma dos quadrados do
RMS espacial do controle. O pico é o maior |u| em toda a trajetória.

Nas figuras de campo, a interpolação cúbica PCHIP passa pelos centros
dos elementos e é estendida com valor constante até as bordas.
Essa reconstrução visual também se aplica à referência.
As métricas usam o campo FEM constante por elemento.

| Caso | z₀ | zref |
| --- | --- | --- |
| 1 | 0,8 s₁ + 0,3 s₂ | 0 |
| 2 | 0 | 0,5 s₁ |
| 3 | 0,8 s₁ + 0,2 s₂ | 0,35 s₁ − 0,18 s₂ |
| 4 | 0,6 s₁ + 0,25 s₂ + 0,15 s₄ + 0,08 s₅ | 0,35 s₁ − 0,15 s₂ + 0,1 s₄ |

#### Caso 1

| Método | J | Gap [%] | RMSE z | RMSE B [T] | z terminal | B terminal [T] | Esforço [s] | Pico \|u\| | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IPOPT | 1,782 | 0 | 0,1342 | 0,1016 | 0,002131 | 0,001474 | 1,659 | 7,016 | Solve_Succeeded |
| OCP-PINN | 1,844 | 3,516 | 0,1302 | 0,09921 | 0,02731 | 0,02382 | 1,864 | 7,471 | limite_iteracoes |
| MIONet | 1,857 | 4,219 | 0,1312 | 0,1036 | 0,02912 | 0,04385 | 1,738 | 7,175 | executado |
| Sem controle | 16,04 | 800,2 | 0,5638 | 0,4374 | 0,5288 | 0,3945 | 0 | 0 | executado |

| Método | Solução ou treino [s] | Inferência [s] | Replay e métricas [s] | Avaliação total [s] |
| --- | --- | --- | --- | --- |
| IPOPT | 0,03123 | — | 0,005462 | 0,005462 |
| OCP-PINN | 132,3 | 0,002426 | 0,005659 | 0,005659 |
| MIONet | — | 0,01244 | 0,006389 | 0,01883 |
| Sem controle | — | — | 0,005337 | 0,005337 |

![Perfis iniciais e de referência](brauer/figuras/caso_1_perfis.png)

[Perfis iniciais e de referência em PDF](brauer/figuras/caso_1_perfis.pdf)

![Campo em espaço e tempo](brauer/figuras/caso_1_campo.png)

[Campo em espaço e tempo em PDF](brauer/figuras/caso_1_campo.pdf)

![Erros, norma do controle e custo acumulado](brauer/figuras/caso_1_curvas.png)

[Erros, norma do controle e custo acumulado em PDF](brauer/figuras/caso_1_curvas.pdf)

#### Caso 2

| Método | J | Gap [%] | RMSE z | RMSE B [T] | z terminal | B terminal [T] | Esforço [s] | Pico \|u\| | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IPOPT | 0,544 | 0 | 0,08108 | 0,05608 | 0,002464 | 0,001704 | 0,5188 | 2,969 | Solve_Succeeded |
| OCP-PINN | 0,5531 | 1,682 | 0,07851 | 0,05431 | 0,01289 | 0,009014 | 0,5693 | 3,108 | limite_iteracoes |
| MIONet | 0,5563 | 2,272 | 0,0794 | 0,05596 | 0,01286 | 0,02049 | 0,5451 | 3,138 | executado |
| Sem controle | 4,716 | 766,9 | 0,3428 | 0,2371 | 0,333 | 0,2303 | 0 | 0 | executado |

| Método | Solução ou treino [s] | Inferência [s] | Replay e métricas [s] | Avaliação total [s] |
| --- | --- | --- | --- | --- |
| IPOPT | 0,00832 | — | 0,005526 | 0,005526 |
| OCP-PINN | 60,43 | 0,0008325 | 0,005406 | 0,005406 |
| MIONet | — | 0,01138 | 0,006115 | 0,01749 |
| Sem controle | — | — | 0,005246 | 0,005246 |

![Perfis iniciais e de referência](brauer/figuras/caso_2_perfis.png)

[Perfis iniciais e de referência em PDF](brauer/figuras/caso_2_perfis.pdf)

![Campo em espaço e tempo](brauer/figuras/caso_2_campo.png)

[Campo em espaço e tempo em PDF](brauer/figuras/caso_2_campo.pdf)

![Erros, norma do controle e custo acumulado](brauer/figuras/caso_2_curvas.png)

[Erros, norma do controle e custo acumulado em PDF](brauer/figuras/caso_2_curvas.pdf)

#### Caso 3

| Método | J | Gap [%] | RMSE z | RMSE B [T] | z terminal | B terminal [T] | Esforço [s] | Pico \|u\| | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IPOPT | 1,088 | 0 | 0,08502 | 0,07879 | 0,003145 | 0,004177 | 0,997 | 6,225 | Solve_Succeeded |
| OCP-PINN | 1,16 | 6,595 | 0,08329 | 0,07805 | 0,02583 | 0,02511 | 1,159 | 6,675 | limite_iteracoes |
| MIONet | 1,114 | 2,338 | 0,08794 | 0,0834 | 0,01338 | 0,01472 | 0,924 | 5,773 | executado |
| Sem controle | 12,39 | 1039 | 0,3757 | 0,3845 | 0,3393 | 0,3435 | 0 | 0 | executado |

| Método | Solução ou treino [s] | Inferência [s] | Replay e métricas [s] | Avaliação total [s] |
| --- | --- | --- | --- | --- |
| IPOPT | 0,008271 | — | 0,005454 | 0,005454 |
| OCP-PINN | 57,29 | 0,000813 | 0,00531 | 0,00531 |
| MIONet | — | 0,01138 | 0,006201 | 0,01758 |
| Sem controle | — | — | 0,005238 | 0,005238 |

![Perfis iniciais e de referência](brauer/figuras/caso_3_perfis.png)

[Perfis iniciais e de referência em PDF](brauer/figuras/caso_3_perfis.pdf)

![Campo em espaço e tempo](brauer/figuras/caso_3_campo.png)

[Campo em espaço e tempo em PDF](brauer/figuras/caso_3_campo.pdf)

![Erros, norma do controle e custo acumulado](brauer/figuras/caso_3_curvas.png)

[Erros, norma do controle e custo acumulado em PDF](brauer/figuras/caso_3_curvas.pdf)

#### Caso 4

| Método | J | Gap [%] | RMSE z | RMSE B [T] | z terminal | B terminal [T] | Esforço [s] | Pico \|u\| | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IPOPT | 0,9603 | 0 | 0,06166 | 0,07343 | 0,00393 | 0,008736 | 0,8532 | 6,363 | Solve_Succeeded |
| OCP-PINN | 1,049 | 9,285 | 0,06098 | 0,07363 | 0,01826 | 0,02195 | 1,026 | 7,165 | limite_iteracoes |
| MIONet | 1,112 | 15,84 | 0,07277 | 0,09158 | 0,02934 | 0,04314 | 0,6593 | 4,735 | executado |
| Sem controle | 11,76 | 1125 | 0,2922 | 0,3743 | 0,2584 | 0,3443 | 0 | 0 | executado |

| Método | Solução ou treino [s] | Inferência [s] | Replay e métricas [s] | Avaliação total [s] |
| --- | --- | --- | --- | --- |
| IPOPT | 0,0143 | — | 0,005438 | 0,005438 |
| OCP-PINN | 94,72 | 0,001135 | 0,005489 | 0,005489 |
| MIONet | — | 0,01102 | 0,006018 | 0,01704 |
| Sem controle | — | — | 0,005224 | 0,005224 |

![Perfis iniciais e de referência](brauer/figuras/caso_4_perfis.png)

[Perfis iniciais e de referência em PDF](brauer/figuras/caso_4_perfis.pdf)

![Campo em espaço e tempo](brauer/figuras/caso_4_campo.png)

[Campo em espaço e tempo em PDF](brauer/figuras/caso_4_campo.pdf)

![Erros, norma do controle e custo acumulado](brauer/figuras/caso_4_curvas.png)

[Erros, norma do controle e custo acumulado em PDF](brauer/figuras/caso_4_curvas.pdf)

#### Controle tardio no caso 4

Corte comum em **0,54 s** (tolerância IPOPT). O critério procura erro relativo RMS espacial de z ≤ 5% em todos os instantes restantes, por pelo menos 20 intervalos. O erro relativo IPOPT mínimo foi 0,08965% e terminou em 1,416%. Limites simétricos comuns entre painéis de ±7,165 no mapa completo e ±0,3374 no ampliado.

| Método | Erro z RMS médio | Erro relativo médio [%] | Erro B RMS médio [T] | RMS u | Pico \|u\| | RMS espacial mínimo u | RMS u antes dos últimos 5 passos | RMS u últimos 5 passos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IPOPT | 0,002241 | 0,8077 | 0,002072 | 0,106 | 0,2901 | 0,04161 | 0,108 | 0,07189 |
| OCP-PINN | 0,02025 | 7,299 | 0,02785 | 0,1071 | 0,3009 | 0,09502 | 0,1078 | 0,09674 |
| MIONet | 0,02405 | 8,668 | 0,04045 | 0,1177 | 0,3374 | 0,07406 | 0,1202 | 0,07413 |
| Sem controle | 0,2807 | 101,2 | 0,3591 | 0 | 0 | 0 | 0 | 0 |

Houve ação distribuída mensurável em todos os intervalos após o corte para IPOPT, OCP-PINN, MIONet. O critério foi RMS espacial mínimo de u acima de 10⁻⁸.

![Controle no horizonte completo](brauer/figuras/caso_4_controle_completo.png)

[Controle no horizonte completo em PDF](brauer/figuras/caso_4_controle_completo.pdf)

![Controle na janela após o corte](brauer/figuras/caso_4_controle_janela.png)

[Controle na janela após o corte em PDF](brauer/figuras/caso_4_controle_janela.pdf)

![Superfície do controle](brauer/figuras/caso_4_superficie_u.png)

[Superfície do controle em PDF](brauer/figuras/caso_4_superficie_u.pdf)

![Superfície do campo e referência em malha](brauer/figuras/caso_4_superficie_B.png)

[Superfície do campo e referência em malha em PDF](brauer/figuras/caso_4_superficie_B.pdf)

### Generalização em 2 s

Seed 20261123. O gerador usa coeficientes uniformes. O estado inicial tem
modos 1 e 2 nos intervalos ±1 e ±0,4, modo 3 ou 4 equiprovável em ±0,2
com inclusão 0,8 e modo 5 em ±0,1 com inclusão 0,5. A referência tem modos
1 e 2 em ±0,6 e ±0,2 e modo 3 ou 4 equiprovável em ±0,1 com inclusão 0,8.
A amplitude extrapolada substitui o coeficiente do modo 1 por módulo
uniforme de 1,1 a 1,5 vezes seu limite, com sinal aleatório. A frequência
adiciona 0,05 do modo 6. Os primeiros 15 pares de cada extrapolação
alteram o estado inicial e os demais alteram a referência. A grade
15 × 15 usa A em [−1,5 a 1,5] e C em [−0,9 a 0,9] com segundos modos 0,2
e −0,15 respectivamente. A verificação compara cada par nodal completo
com atol 10⁻¹⁰ e rtol zero entre as partições do mesmo horizonte.

Gap = 100 × (J_MIONet − J_IPOPT)/J_IPOPT. As estatísticas percentuais
usam pares válidos com J_IPOPT > 10⁻¹⁰. A proporção até 10% usa o mesmo
denominador. Falhas e custos próximos de zero aparecem separadamente.
Os tempos de inferência incluem a codificação de referência e o cálculo
do trunk uma vez por caso, mais a branch de estado e a leitura a cada
passo. Avaliação MIONet inclui inferência, simulação e montagem do resultado.

| Grupo | Alteração | Pares | Gaps válidos | Média [%] | Mediana [%] | P90 [%] | ≤10% [%] | Falhas | J≈0 | Média \|ΔJ\| (J≈0) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ID | Todos | 100 | 100 | 22,94 | 6,867 | 29,94 | 62 | 0 | 0 | — |
| amplitude | Todos | 30 | 30 | 21,89 | 17,58 | 44,49 | 30 | 0 | 0 | — |
| frequencia | Todos | 30 | 30 | 267,4 | 90,05 | 1026 | 3,333 | 0 | 0 | — |
| grade | Todos | 225 | 225 | 12,92 | 4,724 | 36,38 | 66,67 | 0 | 0 | — |
| amplitude | Inicial | 15 | 15 | 12,29 | 6,08 | 21,8 | 53,33 | 0 | 0 | — |
| amplitude | Referência | 15 | 15 | 31,49 | 23,1 | 58,64 | 6,667 | 0 | 0 | — |
| frequencia | Inicial | 15 | 15 | 38,65 | 33,25 | 81,99 | 6,667 | 0 | 0 | — |
| frequencia | Referência | 15 | 15 | 496,2 | 188,1 | 1292 | 0 | 0 | 0 | — |

Gaps negativos observados em 0 pares. A auditoria gravou 0 reinicializações IPOPT. [Auditoria dos gaps negativos](brauer/auditoria_gaps_negativos.json)

| Método | Operação | n | Mediana [s] | P90 [s] |
| --- | --- | --- | --- | --- |
| IPOPT | guess_s | 160 | 0,009688 | 0,009904 |
| IPOPT | solve_s | 160 | 0,01132 | 0,01201 |
| IPOPT | evaluation_s | 160 | 0,005423 | 0,005526 |
| MIONet | inference_s | 160 | 0,01128 | 0,01179 |
| MIONet | replay_and_metrics_s | 160 | 0,00613 | 0,006546 |
| MIONet | evaluation_s | 160 | 0,01739 | 0,01834 |
| Sem controle | evaluation_s | 160 | 0,005266 | 0,005379 |

![Distribuição acumulada dos gaps](brauer/figuras/generalizacao_distribuicao.png)

[Distribuição acumulada dos gaps em PDF](brauer/figuras/generalizacao_distribuicao.pdf)

![Grade A × C](brauer/figuras/generalizacao_grade.png)

[Grade A × C em PDF](brauer/figuras/generalizacao_grade.pdf)

### Faixa visitada e verificação numérica

| Método | Trajetórias | B min [T] | B max [T] | \|B\| min [T] | \|B\| max [T] | ν min [m/H] | ν max [m/H] | ν max/min | Trajetórias >2 T |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Todos | 1171 | -2,937 | 2,646 | 0 | 2,937 | 400 | 5,117e+08 | 1,279e+06 | 3 |
| IPOPT | 389 | -1,79 | 1,666 | 0 | 1,79 | 400 | 4362 | 10,91 | 0 |
| OCP-PINN | 4 | -1,408 | 0,705 | 0 | 1,408 | 400 | 677,3 | 1,693 | 0 |
| MIONet | 389 | -2,24 | 1,666 | 0 | 2,24 | 400 | 2,048e+05 | 512 | 1 |
| Sem controle | 389 | -2,937 | 2,646 | 0 | 2,937 | 400 | 5,117e+08 | 1,279e+06 | 2 |

![Curvas constitutivas e faixa visitada](figuras/curvas_constitutivas.png)

[Curvas constitutivas e faixa visitada em PDF](figuras/curvas_constitutivas.pdf)

Nos 17 replays comparados com os mesmos controles e estados iniciais, as maiores diferenças NumPy–PyTorch foram 3,091e-12 em z e 2,59e-12 no custo. [Comparação NumPy–PyTorch](brauer/verificacao/numpy_pytorch.json)

Na redução de Δt para 0,01 s, cada ação original é mantida por dois passos.
A comparação do custo usa Δt·J para manter a mesma unidade de soma temporal
e peso terminal. As diferenças máximas em z e B são medidas nos instantes
comuns. O IPOPT também é resolvido na grade fina partindo do replay fino.

| Caso | Método | Máx. \|Δz\| | Máx. \|ΔB\| [T] | Pico grosso/fino [T] | Δ(dt·J) [%] | IPOPT fino dt·J | Status fino |
| --- | --- | --- | --- | --- | --- | --- | --- |
| caso_1 | IPOPT | 0,0005235 | 0,0005887 | 0,9613 / 0,9613 | -2,902 | 0,03458 | Solve_Succeeded |
| caso_1 | OCP-PINN | 0,0005621 | 0,000687 | 0,9613 / 0,9613 | -2,738 | — | — |
| caso_1 | MIONet | 0,0005795 | 0,001077 | 0,9613 / 0,9613 | -2,781 | — | — |
| caso_1 | Sem controle | 0,0001358 | 0,0001664 | 0,9613 / 0,9613 | -0,1239 | — | — |
| caso_4 | IPOPT | 0,00271 | 0,01639 | 1,408 / 1,408 | -4,976 | 0,01823 | Solve_Succeeded |
| caso_4 | OCP-PINN | 0,002689 | 0,01641 | 1,408 / 1,408 | -4,36 | — | — |
| caso_4 | MIONet | 0,002678 | 0,01633 | 1,408 / 1,408 | -4,178 | — | — |
| caso_4 | Sem controle | 0,001821 | 0,01244 | 1,408 / 1,408 | -0,146 | — | — |
| amplitude_006 | IPOPT | 0,1037 | 0,7013 | 1,79 / 1,79 | -2,361 | 0,05182 | Solve_Succeeded |
| amplitude_006 | MIONet | 0,2241 | 2,234 | 2,24 / 3,063 | -5,613 | — | — |
| amplitude_006 | Sem controle | 0,327 | 2,937 | 2,937 / 3,275 | -2,865 | — | — |
| amplitude_011 | IPOPT | 0,02868 | 0,171 | 1,666 / 1,666 | -4,088 | 0,02367 | Solve_Succeeded |
| amplitude_011 | MIONet | 0,03649 | 0,2499 | 1,666 / 1,666 | -2,927 | — | — |
| amplitude_011 | Sem controle | 0,1894 | 1,362 | 2,646 / 1,666 | -1,267 | — | — |
| frequencia_020 | IPOPT | 0,001288 | 0,004198 | 0,7709 / 0,7709 | -4,303 | 0,02617 | Solve_Succeeded |
| frequencia_020 | MIONet | 0,001043 | 0,003067 | 0,7709 / 0,7709 | -1,251 | — | — |
| frequencia_020 | Sem controle | 0,000372 | 0,001045 | 0,7709 / 0,7709 | -0,2073 | — | — |

Os picos acima de 2 T foram sensíveis à redução do passo. As trajetórias correspondentes estão fora da faixa nominal de interpretação da lei constitutiva, e seus picos dependem da discretização defasada.

[Resultados da redução de passo e trajetórias NPZ](brauer/verificacao/)

#### Tangente, adjunto e refinamento espacial

A derivada da forma fraca do operador instantâneo foi testada com diferenças centrais de passo 10⁻⁶ em quatro estados, incluindo dois de campo inicial intenso. O maior erro relativo do tangente foi 1,555e-10. O maior erro de dualidade normalizado foi 2,865e-11. [Teste de tangente e adjunto](brauer/verificacao/adjunto.json)

O refinamento manteve o mesmo controle P0 físico por repetição nas células e subpassos. Os perfis analíticos foram reamostrados nos nós finos. O potencial foi comparado nos nós comuns, e o campo fino foi promediado em cada célula grossa. As diferenças medem a sensibilidade numérica do replay para a mesma ação, mantendo o controlador fixo. Houve 1 falhas nos 42 replays refinados.

| Caso | Método | Elementos | Δt [s] | Pico original [T] | Pico refinado [T] | Máx. Δz | Máx. ΔB [T] | Δ(dt·J) [%] | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| caso_1 | IPOPT | 48 | 0,02 | 0,9613 | 0,966 | 0,001706 | 0,002085 | 0,2687 | executado |
| caso_1 | OCP-PINN | 48 | 0,02 | 0,9613 | 0,966 | 0,001831 | 0,002345 | 0,02344 | executado |
| caso_1 | MIONet | 48 | 0,02 | 0,9613 | 0,966 | 0,001891 | 0,003415 | 0,4159 | executado |
| caso_1 | Sem controle | 48 | 0,02 | 0,9613 | 0,966 | 0,0004418 | 0,0005854 | 0,2522 | executado |
| caso_4 | IPOPT | 48 | 0,02 | 1,408 | 1,441 | 0,003092 | 0,008702 | 0,8895 | executado |
| caso_4 | OCP-PINN | 48 | 0,02 | 1,408 | 1,441 | 0,003501 | 0,01035 | -0,1814 | executado |
| caso_4 | MIONet | 48 | 0,02 | 1,408 | 1,441 | 0,002925 | 0,01298 | 1,222 | executado |
| caso_4 | Sem controle | 48 | 0,02 | 1,408 | 1,441 | 0,001455 | 0,01108 | 0,5515 | executado |
| amplitude_006 | IPOPT | 48 | 0,02 | 1,79 | 1,813 | 0,05996 | 0,3166 | 2,436 | executado |
| amplitude_006 | MIONet | 48 | 0,02 | 2,24 | 3,066 | 0,2312 | 1,48 | 14,35 | executado |
| amplitude_006 | Sem controle | 48 | 0,02 | 2,937 | 3,583 | 0,3053 | 1,818 | 9,646 | executado |
| amplitude_011 | IPOPT | 48 | 0,02 | 1,666 | 1,685 | 0,002897 | 0,02332 | 0,6349 | executado |
| amplitude_011 | MIONet | 48 | 0,02 | 1,666 | 1,685 | 0,005098 | 0,05107 | 1,047 | executado |
| amplitude_011 | Sem controle | 48 | 0,02 | 2,646 | 3,876 | 0,1859 | 1,078 | 11,15 | executado |
| caso_1 | IPOPT | 48 | 0,01 | 0,9613 | 0,966 | 0,001185 | 0,00151 | -2,642 | executado |
| caso_1 | OCP-PINN | 48 | 0,01 | 0,9613 | 0,966 | 0,001272 | 0,00168 | -2,724 | executado |
| caso_1 | MIONet | 48 | 0,01 | 0,9613 | 0,966 | 0,001325 | 0,002394 | -2,372 | executado |
| caso_1 | Sem controle | 48 | 0,01 | 0,9613 | 0,966 | 0,0003068 | 0,0004325 | 0,1282 | executado |
| caso_4 | IPOPT | 48 | 0,01 | 1,408 | 1,441 | 0,00337 | 0,01779 | -4,141 | executado |
| caso_4 | OCP-PINN | 48 | 0,01 | 1,408 | 1,441 | 0,003736 | 0,01973 | -4,599 | executado |
| caso_4 | MIONet | 48 | 0,01 | 1,408 | 1,441 | 0,004149 | 0,02191 | -3,003 | executado |
| caso_4 | Sem controle | 48 | 0,01 | 1,408 | 1,441 | 0,002483 | 0,01703 | 0,4035 | executado |
| amplitude_006 | IPOPT | 48 | 0,01 | 1,79 | 3,038 | 0,09081 | 0,6074 | 5,193 | executado |
| amplitude_006 | MIONet | 48 | 0,01 | 2,24 | 4,385 | 0,2717 | 2,128 | 8,255 | executado |
| amplitude_006 | Sem controle | 48 | 0,01 | 2,937 | — | — | — | — | falha |
| amplitude_011 | IPOPT | 48 | 0,01 | 1,666 | 1,685 | 0,02835 | 0,1524 | -3,46 | executado |
| amplitude_011 | MIONet | 48 | 0,01 | 1,666 | 1,685 | 0,03396 | 0,2107 | -1,862 | executado |
| amplitude_011 | Sem controle | 48 | 0,01 | 2,646 | 3,612 | 0,2244 | 1,615 | 8,004 | executado |
| caso_1 | IPOPT | 24 | 0,005 | 0,9613 | 0,9613 | 0,0007856 | 0,0008834 | -4,33 | executado |
| caso_1 | OCP-PINN | 24 | 0,005 | 0,9613 | 0,9613 | 0,0008435 | 0,001032 | -4,081 | executado |
| caso_1 | MIONet | 24 | 0,005 | 0,9613 | 0,9613 | 0,0008708 | 0,001628 | -4,149 | executado |
| caso_1 | Sem controle | 24 | 0,005 | 0,9613 | 0,9613 | 0,0002039 | 0,0002498 | -0,1858 | executado |
| caso_4 | IPOPT | 24 | 0,005 | 1,408 | 1,408 | 0,003799 | 0,02253 | -7,388 | executado |
| caso_4 | OCP-PINN | 24 | 0,005 | 1,408 | 1,408 | 0,003807 | 0,02274 | -6,45 | executado |
| caso_4 | MIONet | 24 | 0,005 | 1,408 | 1,408 | 0,003643 | 0,02142 | -6,212 | executado |
| caso_4 | Sem controle | 24 | 0,005 | 1,408 | 1,408 | 0,002337 | 0,01562 | -0,2185 | executado |
| amplitude_006 | IPOPT | 24 | 0,005 | 1,79 | 1,79 | 0,07215 | 0,3809 | -3,935 | executado |
| amplitude_006 | MIONet | 24 | 0,005 | 2,24 | 3,108 | 0,1814 | 1,516 | -11,04 | executado |
| amplitude_006 | Sem controle | 24 | 0,005 | 2,937 | 3,539 | 0,2905 | 2,273 | -5,157 | executado |
| amplitude_011 | IPOPT | 24 | 0,005 | 1,666 | 1,666 | 0,02587 | 0,1366 | -6,045 | executado |
| amplitude_011 | MIONet | 24 | 0,005 | 1,666 | 1,666 | 0,02823 | 0,1788 | -4,307 | executado |
| amplitude_011 | Sem controle | 24 | 0,005 | 2,646 | 1,666 | 0,1924 | 1,371 | -1,329 | executado |

Em amplitude_006, método Sem controle, 48 elementos e Δt = 0,01 s, o solver registrou `A singular matrix detected: slice(s) [0] are singular.`. A falha ocorreu com a mesma ação física da malha grossa.

[Replays refinados, picos e status](brauer/verificacao/refinamento_espaco_tempo.json)

### Ablação separada de 10 s

O horizonte de 500 intervalos usa a mesma física, fonte, escala, malha,
custo e perfis ilustrativos. Os checkpoints foram treinados para esse
horizonte e os controles do IPOPT foram resolvidos e reaplicados para
os mesmos casos. A supervisão e o refinamento são avaliados em malha
fechada desde t = 0 por todo o horizonte.

| Caso | Método | Status | J | Gap [%] | RMSE z | RMSE B [T] | z terminal | B terminal [T] | Esforço [s] | Pico \|u\| |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| caso_1 | IPOPT | Solve_Succeeded | 1,782 | 0 | 0,06002 | 0,04545 | 0,002055 | 0,001422 | 1,66 | 7,016 |
| caso_1 | Supervisionada | executado | 9,677 | 442,9 | 0,1338 | 0,1424 | 0,6189 | 0,5039 | 1,967 | 3,992 |
| caso_1 | Refinada | executado | 8,508 | 377,4 | 0,1235 | 0,1337 | 0,5306 | 0,4582 | 1,701 | 3,882 |
| caso_2 | IPOPT | Solve_Succeeded | 0,5451 | 0 | 0,03626 | 0,02508 | 0,002417 | 0,001672 | 0,521 | 2,969 |
| caso_2 | Supervisionada | executado | 1,304 | 139,3 | 0,0486 | 0,04965 | 0,1158 | 0,08364 | 0,5107 | 3,186 |
| caso_2 | Refinada | executado | 0,9549 | 75,19 | 0,04437 | 0,04113 | 0,04864 | 0,04439 | 0,4588 | 3,027 |
| caso_3 | IPOPT | Solve_Succeeded | 1,096 | 0 | 0,03802 | 0,03524 | 0,003159 | 0,004182 | 1,013 | 6,225 |
| caso_3 | Supervisionada | executado | 5,774 | 426,7 | 0,07164 | 0,1143 | 0,04142 | 0,04818 | 0,593 | 2,197 |
| caso_3 | Refinada | executado | 6,336 | 477,9 | 0,09438 | 0,1184 | 0,3947 | 0,2921 | 0,785 | 2,185 |
| caso_4 | IPOPT | Solve_Succeeded | 1,006 | 0 | 0,02758 | 0,03284 | 0,003936 | 0,008738 | 0,9439 | 6,363 |
| caso_4 | Supervisionada | executado | 16,69 | 1559 | 0,1006 | 0,1992 | 0,2224 | 0,2305 | 0,3189 | 1,154 |
| caso_4 | Refinada | executado | 16,15 | 1505 | 0,09456 | 0,1963 | 0,1156 | 0,1809 | 0,2097 | 1,126 |

[Trajetórias, configuração, métricas e tempos da ablação](brauer/ablacao_T10/)

### Execução e reprodução

Resultados principais presentes em 1171/1171 avaliações, com 0 falhas de simulação ou solução. Ablação com 12/12 replays válidos. Os status de parada das OCP-PINNs são reportados separadamente.


- [Configuração física do FEM](brauer/dados/configuracao.json) · [Perfis nodais dos testes](brauer/casos.json)
- [Trajetórias NPZ, status JSON e pesos OCP-PINN](brauer/dados/) · [Métricas por caso](brauer/metricas_por_caso.csv)
- [Gaps por caso](brauer/gaps_por_caso.csv) · [Estatísticas](brauer/estatisticas_generalizacao.csv) · [Faixas](brauer/faixas_campo.csv) · [Tempos](brauer/tempos_generalizacao.csv)
- [Log de benchmarks](brauer/benchmark.txt) · [Log de PINN](brauer/pinn.txt) · [Log de MIONet 2 s](brauer/treino_T2.log) · [Log de treino 10 s](brauer/treino_T10.log)
- [Log de avaliação MIONet](brauer/mionet.log) · [Log de ablação](brauer/ablacao.log) · [Log de verificação](brauer/verificacao.log)
- [Ambiente de execução](ambiente.json) · [Identificação dos checkpoints](brauer/identificacao_checkpoints.json)

Seeds de piloto, treino, validação, teste, inicialização das MIONets e
refinamento são 86431, 52731, 69433, 20261123, 10 e 51. A OCP-PINN usa 817.
IPOPT e os replays FEM foram executados na CPU. Os registros por
caso e por horizonte identificam as GPUs de treino. Os datasets IPOPT,
checkpoints e replays desta rodada foram gerados nesta avaliação.

A partir da raiz do repositório, com o ambiente de bibliotecas indicado,
o comando abaixo reproduz o fluxo. Os estágios completos reconhecem os
artefatos existentes. Para recalcular tudo, use uma cópia do projeto sem
os subdiretórios de resultados deste experimento e sem o protocolo gerado.

```bash
PYTHON_BIN=python bash control_pinn/experimentos_pontryagin/reproduzir.sh
```

[Script de reprodução](reproduzir.sh)
