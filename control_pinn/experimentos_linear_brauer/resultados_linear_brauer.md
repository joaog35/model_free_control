# Controle da difusão magnética em plantas linear e Brauer

Relatório consolidado dos experimentos de 2 s e da ablação de 10 s. As tabelas comparativas são seguidas da formulação, dos métodos de treino, dos resultados detalhados por planta e dos arquivos de reprodução.

## Comparação direta

As duas plantas compartilham a relutividade de baixo campo de 400 m/H,
a malha, as escalas físicas, os perfis, o custo e a força externa. O modelo
de Brauer avalia a relutividade por célula a partir do campo reconstruído.
Cada planta tem professores IPOPT e checkpoints MIONet próprios. O IPOPT
é um benchmark numérico local.

### Casos ilustrativos de 2 s

| Caso | Método | J linear | J Brauer | ΔJ Brauer−linear [%] | Gap linear [%] | Gap Brauer [%] |
| --- | --- | --- | --- | --- | --- | --- |
| caso_1 | IPOPT | 1,782 | 1,782 | -0,0181 | 0 | 0 |
| caso_1 | OCP-PINN | 1,782 | 1,782 | -0,01833 | 0,00491 | 0,004673 |
| caso_1 | MIONet | 1,855 | 1,857 | 0,105 | 4,091 | 4,219 |
| caso_1 | Sem controle | 16,11 | 16,04 | -0,4394 | 804 | 800,2 |
| caso_2 | IPOPT | 0,5439 | 0,544 | 0,001537 | 0 | 0 |
| caso_2 | OCP-PINN | 0,544 | 0,544 | 0,001432 | 0,005418 | 0,005313 |
| caso_2 | MIONet | 0,5774 | 0,5563 | -3,657 | 6,156 | 2,272 |
| caso_2 | Sem controle | 4,716 | 4,716 | 4,815e-07 | 766,9 | 766,9 |
| caso_3 | IPOPT | 1,088 | 1,088 | -0,01181 | 0 | 0 |
| caso_3 | OCP-PINN | 1,088 | 1,088 | -0,01306 | 0,009601 | 0,008357 |
| caso_3 | MIONet | 1,105 | 1,114 | 0,8007 | 1,513 | 2,338 |
| caso_3 | Sem controle | 12,44 | 12,39 | -0,3449 | 1043 | 1039 |
| caso_4 | IPOPT | 0,9628 | 0,9603 | -0,257 | 0 | 0 |
| caso_4 | OCP-PINN | 0,9632 | 0,9608 | -0,2527 | 0,04671 | 0,05101 |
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
O corte comum foi 0,54 s (tolerância IPOPT). IPOPT teve RMS de u de 0,1076 antes dos últimos cinco passos e 0,07157 nesses passos. OCP-PINN teve RMS de u de 0,1079 antes dos últimos cinco passos e 0,08146 nesses passos. MIONet teve RMS de u de 0,08086 antes dos últimos cinco passos e 0,05607 nesses passos.

**Brauer**. Pico absoluto geral de 2,937 T e do IPOPT de 1,79 T. O IPOPT visitou relutividades até 4362 m/H, razão máxima/mínima 10,91. Houve 3 trajetórias acima de 2 T.
O corte comum foi 0,54 s (tolerância IPOPT). IPOPT teve RMS de u de 0,108 antes dos últimos cinco passos e 0,07189 nesses passos. OCP-PINN teve RMS de u de 0,1082 antes dos últimos cinco passos e 0,08352 nesses passos. MIONet teve RMS de u de 0,1202 antes dos últimos cinco passos e 0,07413 nesses passos.

### Ablação de 10 s

| Caso | Método | J linear | J Brauer | Gap linear [%] | Gap Brauer [%] |
| --- | --- | --- | --- | --- | --- |
| caso_1 | IPOPT | 1,783 | 1,782 | 0 | 0 |
| caso_1 | Supervisionada | 28,55 | 27,26 | 1502 | 1429 |
| caso_1 | Refinada | 19,39 | 18,17 | 987,7 | 919,6 |
| caso_2 | IPOPT | 0,545 | 0,5451 | 0 | 0 |
| caso_2 | Supervisionada | 1,49 | 1,584 | 173,3 | 190,6 |
| caso_2 | Refinada | 1,117 | 1,151 | 105 | 111,1 |
| caso_3 | IPOPT | 1,096 | 1,096 | 0 | 0 |
| caso_3 | Supervisionada | 8,626 | 11,15 | 686,7 | 917 |
| caso_3 | Refinada | 9,185 | 13,3 | 737,7 | 1113 |
| caso_4 | IPOPT | 1,008 | 1,006 | 0 | 0 |
| caso_4 | Supervisionada | 16,24 | 17,08 | 1512 | 1598 |
| caso_4 | Refinada | 14,23 | 14,66 | 1312 | 1357 |

### Leitura dos resultados

A maior diferença relativa de custo IPOPT entre plantas nos casos ilustrativos foi 0,257%, no caso 4. A relutividade Brauer variou mais do que o custo total. Os gaps das MIONets também refletem o ajuste e a generalização de dois modelos treinados separadamente.

No grupo dentro da distribuição, o gap mediano foi 8,133% na planta linear e 6,867% na Brauer. Os respectivos P90 foram 26,67% e 29,94%.

Na planta linear, 4/4 replays OCP-PINN foram finitos e 4/4 chegaram ao limite de iterações. Os gaps ficaram entre 0,00491% e 0,04671%.

Na planta linear, a extrapolação de amplitude teve gap mediano de 6,468% ao alterar o estado inicial e 35,79% ao alterar a referência.

Na planta linear, a extrapolação de frequência teve gap mediano de 34,74% ao alterar o estado inicial e 187,4% ao alterar a referência.

Em 10 s, o refinamento da planta linear reduziu o custo em 3/4 casos. A redução da soma dos custos foi 20,01%.

Na planta brauer, 4/4 replays OCP-PINN foram finitos e 4/4 chegaram ao limite de iterações. Os gaps ficaram entre 0,004673% e 0,05101%.

Na planta brauer, a extrapolação de amplitude teve gap mediano de 6,08% ao alterar o estado inicial e 23,1% ao alterar a referência.

Na planta brauer, a extrapolação de frequência teve gap mediano de 33,25% ao alterar o estado inicial e 188,1% ao alterar a referência.

Em 10 s, o refinamento da planta brauer reduziu o custo em 3/4 casos. A redução da soma dos custos foi 17,14%.

A ablação de 10 s ainda apresenta gaps altos em relação ao IPOPT. A melhora de custo agregado convive com piora no caso 3 em ambas as plantas.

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

A 0,05 T, (ν_{Brauer}=400,02067) m/H. O piloto
independente usou 80 pares, incluindo amplitudes e frequência extrapoladas.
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

## Treinamentos

### MIONet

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

### Linear

| Fase | Dispositivo | Época selecionada / registrada | J validação | J professor | Validações inválidas | Tempo total [s] |
| --- | --- | --- | --- | --- | --- | --- |
| Supervisão 2 s | cuda:0 NVIDIA GeForce RTX 5090 | 900 / 3000 | 1,453 | 1,408 | 0 | 131,3 |
| Supervisão 10 s | cpu  | 65 / 300 | 8,88 | 1,083 | 0 | 47,27 |
| Refinamento 10 s | cpu  | 15 / 240 | 7,723 | 1,083 | 0 | 25,05 |

**Supervisão 2 s** · [Histórico](linear/treino_T2/training_metrics.json) · [Melhor checkpoint](linear/treino_T2/best.pt) · [Último checkpoint](linear/treino_T2/last.pt)

SHA-256 do melhor `ab9883f6fd548005a310e201909373aae14dd84058eeff7ef814b33039e6e0b4` e do último `5160b6c0235ba472eccefa543581effd24c280cfc081454abc6f8dc92dd04c5b`.

**Supervisão 10 s** · [Histórico](linear/treino_T10/training_metrics.json) · [Melhor checkpoint](linear/treino_T10/best.pt) · [Último checkpoint](linear/treino_T10/last.pt)

SHA-256 do melhor `dc7260a2d902f3e7dbdb5577fe85ae902486bc28ff2250f3c9078561531550dd` e do último `1b101711496b74cccde2070df6de842eff5c3a0a0532b0169570e0e6af58a9d8`.

**Refinamento 10 s** · [Histórico](linear/treino_T10/refined/training_metrics.json) · [Melhor checkpoint](linear/treino_T10/refined/best.pt) · [Último checkpoint](linear/treino_T10/refined/last.pt)

SHA-256 do melhor `a1f046176cf769823135cb2474f5954cf765d773835a4a070e787d787728ff7d` e do último `d1d3a8c541e8fa647139cf12b26e65aad39c4756c40fc796d78061403252f884`.

**2 s** · [Configuração](linear/treino_T2/config.json) · [Divisão](linear/treino_T2/perfis_treino_validacao.json) · [Sensores e normalizadores](linear/treino_T2/sensores_normalizadores.json) · [Dados](linear/treino_T2/dataset.npz) · [Diagnóstico dos professores](linear/treino_T2/professores.json).

**10 s** · [Configuração](linear/treino_T10/config.json) · [Divisão](linear/treino_T10/perfis_treino_validacao.json) · [Sensores e normalizadores](linear/treino_T10/sensores_normalizadores.json) · [Dados](linear/treino_T10/dataset.npz) · [Diagnóstico dos professores](linear/treino_T10/professores.json).

![Custo de validação e seleção dos checkpoints](linear/figuras/selecao_checkpoint.png)

[Custo de validação e seleção dos checkpoints em PDF](linear/figuras/selecao_checkpoint.pdf)

#### OCP-PINN discreta

Rede independente em cada caso ilustrativo, sem rótulos IPOPT.
Entrada (τ=t/T), exponenciais (e^{-aτ}) para (a=2,8,32,128)
e (e^{-a(1-τ)}) para (a=8,32,128). Camadas 8–64–64–47 com tanh
nas duas ocultas e saída linear (7.791 parâmetros). As 24 primeiras saídas
em (t_k) são (u_k), as outras 23 em (t_1, …, t_N) são
(ẑ_1, …, ẑ_N). A saída inicial de estado é substituída
pela condição inicial. Inicialização padrão de `torch.nn.Linear` em
float32, convertida para float64, seed 817.

Minimiza (J(z^{sim},u)+(1/(N+1)) Σ_k
(ẑ_k-z^{sim}_k)ᵀ M(ẑ_k-z^{sim}_k)/L), com estado
(z^{sim}) do rollout diferenciável. L-BFGS usa passo inicial 1,
memória 35, busca forte de Wolfe, máximo de 450 iterações e 562 avaliações
na chamada, tolerâncias internas de gradiente (10^{-9}) e mudança
(10^{-13}). O diagnóstico de gradiente usa norma infinita e limiar
(10^{-6}). A perda e a consistência são reavaliadas após a otimização.
O custo reportado vem do replay em NumPy. A execução de uma trajetória
finita e o desacordo entre estados previsto e executado são registrados
à parte do status do otimizador.

| Caso | Replay | Status | Iter. | ∥∇∥∞ | RMSE previsão/replay z | Maior RMS espacial z | RMSE previsão/replay B [T] | Treino [s] | Dispositivo |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| caso_1 | finito | limite_iteracoes | 450 | 0,0004869 | 0,003396 | 0,01868 | 0,03257 | 4,773 | cpu |
| caso_2 | finito | limite_iteracoes | 450 | 0,0003259 | 0,00199 | 0,006212 | 0,01954 | 4,499 | cpu |
| caso_3 | finito | limite_iteracoes | 450 | 0,0006713 | 0,005152 | 0,03616 | 0,03534 | 4,066 | cpu |
| caso_4 | finito | limite_iteracoes | 450 | 0,005714 | 0,005996 | 0,02638 | 0,05132 | 3,814 | cpu |

- caso_1 · [Histórico](linear/dados/caso_1_OCP-PINN_historico.json) · [Pesos](linear/dados/caso_1_OCP-PINN.pt) · SHA-256 `c944cc05a0906d9be759f50002c38b2d487f949903b072976c43e3ccecd424bf`
- caso_2 · [Histórico](linear/dados/caso_2_OCP-PINN_historico.json) · [Pesos](linear/dados/caso_2_OCP-PINN.pt) · SHA-256 `6811765a8e915dd2574db7c3addae4b47ac22303eb5a852ef29a51a883bf2a69`
- caso_3 · [Histórico](linear/dados/caso_3_OCP-PINN_historico.json) · [Pesos](linear/dados/caso_3_OCP-PINN.pt) · SHA-256 `f3df3f2e76ec306b671bc1b56ded6b3ed16ea3d8fa2d487b1d4aa614692d1b85`
- caso_4 · [Histórico](linear/dados/caso_4_OCP-PINN_historico.json) · [Pesos](linear/dados/caso_4_OCP-PINN.pt) · SHA-256 `0e69a02bc6f02667bc7314b5c9df2a7259bce1f8cf178b5a9f417eeafb0d92af`

### Brauer

| Fase | Dispositivo | Época selecionada / registrada | J validação | J professor | Validações inválidas | Tempo total [s] |
| --- | --- | --- | --- | --- | --- | --- |
| Supervisão 2 s | cuda:1 NVIDIA GeForce RTX 5090 | 630 / 3000 | 1,464 | 1,408 | 0 | 135 |
| Supervisão 10 s | cpu  | 65 / 300 | 8,805 | 1,083 | 42 | 48,53 |
| Refinamento 10 s | cpu  | 10 / 240 | 7,42 | 1,083 | 0 | 30,25 |

**Supervisão 2 s** · [Histórico](brauer/treino_T2/training_metrics.json) · [Melhor checkpoint](brauer/treino_T2/best.pt) · [Último checkpoint](brauer/treino_T2/last.pt)

SHA-256 do melhor `1fb1b548aebb5b7ee305c262c8ce9d86fe61ac6ae02f1129c2e7a5eae6619e95` e do último `d8a9fcc464159e8cfdd961a34d670415f3c002925289a36af861b70c1de6213e`.

**Supervisão 10 s** · [Histórico](brauer/treino_T10/training_metrics.json) · [Melhor checkpoint](brauer/treino_T10/best.pt) · [Último checkpoint](brauer/treino_T10/last.pt)

SHA-256 do melhor `43b726ff45862a88834cc67687d5df3173bd441d9eae9a79ffef3f25528f2273` e do último `19e861971ebb3bedac69232cd1a2cc11578ee3a5ffec0abd134ec907f6dba406`.

**Refinamento 10 s** · [Histórico](brauer/treino_T10/refined/training_metrics.json) · [Melhor checkpoint](brauer/treino_T10/refined/best.pt) · [Último checkpoint](brauer/treino_T10/refined/last.pt)

SHA-256 do melhor `46aa290daa938d2fac1f3341581d92f2bef2ca4bd7f3e6d5d5501711214a3b65` e do último `8eac0bf3e5009305798395314c7ed1ce43cd427b72edb9da325d64c3ff892bb9`.

**2 s** · [Configuração](brauer/treino_T2/config.json) · [Divisão](brauer/treino_T2/perfis_treino_validacao.json) · [Sensores e normalizadores](brauer/treino_T2/sensores_normalizadores.json) · [Dados](brauer/treino_T2/dataset.npz) · [Diagnóstico dos professores](brauer/treino_T2/professores.json).

**10 s** · [Configuração](brauer/treino_T10/config.json) · [Divisão](brauer/treino_T10/perfis_treino_validacao.json) · [Sensores e normalizadores](brauer/treino_T10/sensores_normalizadores.json) · [Dados](brauer/treino_T10/dataset.npz) · [Diagnóstico dos professores](brauer/treino_T10/professores.json).

![Custo de validação e seleção dos checkpoints](brauer/figuras/selecao_checkpoint.png)

[Custo de validação e seleção dos checkpoints em PDF](brauer/figuras/selecao_checkpoint.pdf)

#### OCP-PINN discreta

Rede independente em cada caso ilustrativo, sem rótulos IPOPT.
Entrada (τ=t/T), exponenciais (e^{-aτ}) para (a=2,8,32,128)
e (e^{-a(1-τ)}) para (a=8,32,128). Camadas 8–64–64–47 com tanh
nas duas ocultas e saída linear (7.791 parâmetros). As 24 primeiras saídas
em (t_k) são (u_k), as outras 23 em (t_1, …, t_N) são
(ẑ_1, …, ẑ_N). A saída inicial de estado é substituída
pela condição inicial. Inicialização padrão de `torch.nn.Linear` em
float32, convertida para float64, seed 817.

Minimiza (J(z^{sim},u)+(1/(N+1)) Σ_k
(ẑ_k-z^{sim}_k)ᵀ M(ẑ_k-z^{sim}_k)/L), com estado
(z^{sim}) do rollout diferenciável. L-BFGS usa passo inicial 1,
memória 35, busca forte de Wolfe, máximo de 450 iterações e 562 avaliações
na chamada, tolerâncias internas de gradiente (10^{-9}) e mudança
(10^{-13}). O diagnóstico de gradiente usa norma infinita e limiar
(10^{-6}). A perda e a consistência são reavaliadas após a otimização.
O custo reportado vem do replay em NumPy. A execução de uma trajetória
finita e o desacordo entre estados previsto e executado são registrados
à parte do status do otimizador.

| Caso | Replay | Status | Iter. | ∥∇∥∞ | RMSE previsão/replay z | Maior RMS espacial z | RMSE previsão/replay B [T] | Treino [s] | Dispositivo |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| caso_1 | finito | limite_iteracoes | 450 | 0,0009711 | 0,003448 | 0,0185 | 0,03206 | 9,821 | cpu |
| caso_2 | finito | limite_iteracoes | 450 | 0,0001676 | 0,002102 | 0,006321 | 0,02051 | 8,355 | cpu |
| caso_3 | finito | limite_iteracoes | 450 | 0,0007267 | 0,005097 | 0,02882 | 0,03578 | 7,868 | cpu |
| caso_4 | finito | limite_iteracoes | 450 | 0,001022 | 0,005924 | 0,0268 | 0,05243 | 7,865 | cpu |

- caso_1 · [Histórico](brauer/dados/caso_1_OCP-PINN_historico.json) · [Pesos](brauer/dados/caso_1_OCP-PINN.pt) · SHA-256 `319ce9d03495eb0097f5f00421b0a29c4c9281fc76d188de1a4a23c0cd608762`
- caso_2 · [Histórico](brauer/dados/caso_2_OCP-PINN_historico.json) · [Pesos](brauer/dados/caso_2_OCP-PINN.pt) · SHA-256 `9a2fd792a383d4796c31ace1bb63b92ba17b7f982eae9d301eb311d5eaffd7a7`
- caso_3 · [Histórico](brauer/dados/caso_3_OCP-PINN_historico.json) · [Pesos](brauer/dados/caso_3_OCP-PINN.pt) · SHA-256 `f2052552bfdd5c310a551b123435e160c7680f6ed8d997dc356a87a73cf32d61`
- caso_4 · [Histórico](brauer/dados/caso_4_OCP-PINN_historico.json) · [Pesos](brauer/dados/caso_4_OCP-PINN.pt) · SHA-256 `9bee930ffd4378ba73b39adbdea4363dcc19e4822b3eb12200fc7aa77e71908b`

## Casos ilustrativos de 2 s

O IPOPT é um benchmark numérico de otimização local, com transcrição de
múltiplos tiros, tolerância global e de restrições de 10⁻⁹ e até 1.000
iterações. A inicialização usa replay com controle zero na planta linear
e replay com ação de Riccati de baixo campo na planta Brauer. O programa
reaplica as ações, compara estados e custo com a solução do NLP, e exige
erro máximo de estado ≤ 10⁻⁷ e concordância de custo com tolerâncias
absoluta 10⁻⁹ e relativa 10⁻⁷. A MIONet lê o estado atualizado a cada passo
e a OCP-PINN aplica a sequência aprendida.

O RMS espacial de z usa √(eᵀMe/L), com M consistente. O RMS do campo e do
controle usa a média quadrática das 24 células de mesmo comprimento.
Os RMSE temporais de potencial e campo usam a regra trapezoidal. Os
erros terminais são RMS espaciais. O potencial físico em T·m é a_s vezes
o erro normalizado de z. O esforço é Δt vezes a soma dos quadrados do
RMS espacial do controle. O pico é o maior |u| em toda a trajetória.

| Caso | z₀ | zref |
| --- | --- | --- |
| 1 | 0,8 s₁ + 0,3 s₂ | 0 |
| 2 | 0 | 0,5 s₁ |
| 3 | 0,8 s₁ + 0,2 s₂ | 0,35 s₁ − 0,18 s₂ |
| 4 | 0,6 s₁ + 0,25 s₂ + 0,15 s₄ + 0,08 s₅ | 0,35 s₁ − 0,15 s₂ + 0,1 s₄ |

### Linear

#### Caso 1

| Método | J | Gap [%] | RMSE z | RMSE B [T] | z terminal | B terminal [T] | Esforço [s] | Pico \|u\| | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IPOPT | 1,782 | 0 | 0,1342 | 0,1016 | 0,002131 | 0,001474 | 1,659 | 7,016 | Solve_Succeeded |
| OCP-PINN | 1,782 | 0,00491 | 0,1342 | 0,1016 | 0,002226 | 0,001712 | 1,659 | 6,993 | limite_iteracoes |
| MIONet | 1,855 | 4,091 | 0,1309 | 0,1032 | 0,02735 | 0,03293 | 1,752 | 6,857 | executado |
| Sem controle | 16,11 | 804 | 0,5646 | 0,4383 | 0,53 | 0,3959 | 0 | 0 | executado |

| Método | Solução ou treino [s] | Inferência [s] | Replay e métricas [s] | Avaliação total [s] |
| --- | --- | --- | --- | --- |
| IPOPT | 0,02477 | — | 0,001262 | 0,001262 |
| OCP-PINN | 4,773 | — | — | 0,001596 |
| MIONet | — | 0,0116 | 0,001337 | 0,01293 |
| Sem controle | — | — | 0,001123 | 0,001123 |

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
| OCP-PINN | 0,544 | 0,005418 | 0,08111 | 0,0561 | 0,002511 | 0,001814 | 0,5185 | 2,951 | limite_iteracoes |
| MIONet | 0,5774 | 6,156 | 0,08314 | 0,05941 | 0,02609 | 0,0227 | 0,5214 | 3,183 | executado |
| Sem controle | 4,716 | 766,9 | 0,3428 | 0,2371 | 0,333 | 0,2303 | 0 | 0 | executado |

| Método | Solução ou treino [s] | Inferência [s] | Replay e métricas [s] | Avaliação total [s] |
| --- | --- | --- | --- | --- |
| IPOPT | 0,00893 | — | 0,00127 | 0,00127 |
| OCP-PINN | 4,499 | — | — | 0,001598 |
| MIONet | — | 0,01062 | 0,001184 | 0,0118 |
| Sem controle | — | — | 0,001143 | 0,001143 |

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
| OCP-PINN | 1,088 | 0,009601 | 0,08498 | 0,07877 | 0,003123 | 0,004274 | 0,9981 | 6,186 | limite_iteracoes |
| MIONet | 1,105 | 1,513 | 0,08595 | 0,08046 | 0,01348 | 0,01406 | 0,986 | 6,033 | executado |
| Sem controle | 12,44 | 1043 | 0,3763 | 0,3852 | 0,3402 | 0,3446 | 0 | 0 | executado |

| Método | Solução ou treino [s] | Inferência [s] | Replay e métricas [s] | Avaliação total [s] |
| --- | --- | --- | --- | --- |
| IPOPT | 0,009028 | — | 0,001242 | 0,001242 |
| OCP-PINN | 4,066 | — | — | 0,001413 |
| MIONet | — | 0,01025 | 0,001143 | 0,0114 |
| Sem controle | — | — | 0,001122 | 0,001122 |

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
| OCP-PINN | 0,9632 | 0,04671 | 0,06173 | 0,07351 | 0,003342 | 0,007126 | 0,857 | 6,357 | limite_iteracoes |
| MIONet | 1,227 | 27,45 | 0,07782 | 0,09931 | 0,04254 | 0,08213 | 0,6367 | 4,744 | executado |
| Sem controle | 11,89 | 1135 | 0,2941 | 0,3763 | 0,2604 | 0,3454 | 0 | 0 | executado |

| Método | Solução ou treino [s] | Inferência [s] | Replay e métricas [s] | Avaliação total [s] |
| --- | --- | --- | --- | --- |
| IPOPT | 0,009165 | — | 0,001346 | 0,001346 |
| OCP-PINN | 3,814 | — | — | 0,001436 |
| MIONet | — | 0,009534 | 0,001085 | 0,01062 |
| Sem controle | — | — | 0,001173 | 0,001173 |

![Perfis iniciais e de referência](linear/figuras/caso_4_perfis.png)

[Perfis iniciais e de referência em PDF](linear/figuras/caso_4_perfis.pdf)

![Campo em espaço e tempo](linear/figuras/caso_4_campo.png)

[Campo em espaço e tempo em PDF](linear/figuras/caso_4_campo.pdf)

![Erros, norma do controle e custo acumulado](linear/figuras/caso_4_curvas.png)

[Erros, norma do controle e custo acumulado em PDF](linear/figuras/caso_4_curvas.pdf)

#### Controle tardio no caso 4

Corte comum em **0,54 s** (tolerância IPOPT). O critério procura erro relativo RMS espacial de z ≤ 5% em todos os instantes restantes, por pelo menos 20 intervalos. O erro relativo IPOPT mínimo foi 0,08833% e terminou em 1,409%. Limites simétricos comuns entre painéis de ±6,383 no mapa completo e ±0,3122 no ampliado.

| Método | Erro z RMS médio | Erro relativo médio [%] | Erro B RMS médio [T] | RMS u | Pico \|u\| | RMS espacial mínimo u | RMS u antes dos últimos 5 passos | RMS u últimos 5 passos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IPOPT | 0,00224 | 0,8074 | 0,002065 | 0,1055 | 0,29 | 0,04142 | 0,1076 | 0,07157 |
| OCP-PINN | 0,002409 | 0,8682 | 0,002564 | 0,1063 | 0,3076 | 0,0683 | 0,1079 | 0,08146 |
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

### Brauer

#### Caso 1

| Método | J | Gap [%] | RMSE z | RMSE B [T] | z terminal | B terminal [T] | Esforço [s] | Pico \|u\| | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IPOPT | 1,782 | 0 | 0,1342 | 0,1016 | 0,002131 | 0,001474 | 1,659 | 7,016 | Solve_Succeeded |
| OCP-PINN | 1,782 | 0,004673 | 0,1342 | 0,1016 | 0,002328 | 0,00179 | 1,659 | 6,99 | limite_iteracoes |
| MIONet | 1,857 | 4,219 | 0,1312 | 0,1036 | 0,02912 | 0,04385 | 1,738 | 7,175 | executado |
| Sem controle | 16,04 | 800,2 | 0,5638 | 0,4374 | 0,5288 | 0,3945 | 0 | 0 | executado |

| Método | Solução ou treino [s] | Inferência [s] | Replay e métricas [s] | Avaliação total [s] |
| --- | --- | --- | --- | --- |
| IPOPT | 0,03173 | — | 0,005516 | 0,005516 |
| OCP-PINN | 9,821 | — | — | 0,006098 |
| MIONet | — | 0,01182 | 0,006197 | 0,01802 |
| Sem controle | — | — | 0,005344 | 0,005344 |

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
| OCP-PINN | 0,544 | 0,005313 | 0,0811 | 0,05609 | 0,002479 | 0,001774 | 0,5187 | 2,956 | limite_iteracoes |
| MIONet | 0,5563 | 2,272 | 0,0794 | 0,05596 | 0,01286 | 0,02049 | 0,5451 | 3,138 | executado |
| Sem controle | 4,716 | 766,9 | 0,3428 | 0,2371 | 0,333 | 0,2303 | 0 | 0 | executado |

| Método | Solução ou treino [s] | Inferência [s] | Replay e métricas [s] | Avaliação total [s] |
| --- | --- | --- | --- | --- |
| IPOPT | 0,008051 | — | 0,005664 | 0,005664 |
| OCP-PINN | 8,355 | — | — | 0,005882 |
| MIONet | — | 0,01096 | 0,005899 | 0,01686 |
| Sem controle | — | — | 0,005642 | 0,005642 |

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
| OCP-PINN | 1,088 | 0,008357 | 0,08499 | 0,07876 | 0,00313 | 0,004266 | 0,998 | 6,2 | limite_iteracoes |
| MIONet | 1,114 | 2,338 | 0,08794 | 0,0834 | 0,01338 | 0,01472 | 0,924 | 5,773 | executado |
| Sem controle | 12,39 | 1039 | 0,3757 | 0,3845 | 0,3393 | 0,3435 | 0 | 0 | executado |

| Método | Solução ou treino [s] | Inferência [s] | Replay e métricas [s] | Avaliação total [s] |
| --- | --- | --- | --- | --- |
| IPOPT | 0,008077 | — | 0,005373 | 0,005373 |
| OCP-PINN | 7,868 | — | — | 0,005821 |
| MIONet | — | 0,01098 | 0,005892 | 0,01687 |
| Sem controle | — | — | 0,005303 | 0,005303 |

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
| OCP-PINN | 0,9608 | 0,05101 | 0,06173 | 0,07354 | 0,003175 | 0,006966 | 0,8515 | 6,341 | limite_iteracoes |
| MIONet | 1,112 | 15,84 | 0,07277 | 0,09158 | 0,02934 | 0,04314 | 0,6593 | 4,735 | executado |
| Sem controle | 11,76 | 1125 | 0,2922 | 0,3743 | 0,2584 | 0,3443 | 0 | 0 | executado |

| Método | Solução ou treino [s] | Inferência [s] | Replay e métricas [s] | Avaliação total [s] |
| --- | --- | --- | --- | --- |
| IPOPT | 0,01393 | — | 0,0053 | 0,0053 |
| OCP-PINN | 7,865 | — | — | 0,005803 |
| MIONet | — | 0,01063 | 0,005849 | 0,01648 |
| Sem controle | — | — | 0,005283 | 0,005283 |

![Perfis iniciais e de referência](brauer/figuras/caso_4_perfis.png)

[Perfis iniciais e de referência em PDF](brauer/figuras/caso_4_perfis.pdf)

![Campo em espaço e tempo](brauer/figuras/caso_4_campo.png)

[Campo em espaço e tempo em PDF](brauer/figuras/caso_4_campo.pdf)

![Erros, norma do controle e custo acumulado](brauer/figuras/caso_4_curvas.png)

[Erros, norma do controle e custo acumulado em PDF](brauer/figuras/caso_4_curvas.pdf)

#### Controle tardio no caso 4

Corte comum em **0,54 s** (tolerância IPOPT). O critério procura erro relativo RMS espacial de z ≤ 5% em todos os instantes restantes, por pelo menos 20 intervalos. O erro relativo IPOPT mínimo foi 0,08965% e terminou em 1,416%. Limites simétricos comuns entre painéis de ±6,363 no mapa completo e ±0,3374 no ampliado.

| Método | Erro z RMS médio | Erro relativo médio [%] | Erro B RMS médio [T] | RMS u | Pico \|u\| | RMS espacial mínimo u | RMS u antes dos últimos 5 passos | RMS u últimos 5 passos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IPOPT | 0,002241 | 0,8077 | 0,002072 | 0,106 | 0,2901 | 0,04161 | 0,108 | 0,07189 |
| OCP-PINN | 0,002499 | 0,9008 | 0,002619 | 0,1067 | 0,3055 | 0,07402 | 0,1082 | 0,08352 |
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

## Generalização em 2 s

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

### Linear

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
| IPOPT | guess_s | 160 | 0,001135 | 0,00121 |
| IPOPT | solve_s | 160 | 0,009289 | 0,009706 |
| IPOPT | evaluation_s | 160 | 0,001293 | 0,001357 |
| MIONet | inference_s | 160 | 0,0104 | 0,01065 |
| MIONet | replay_and_metrics_s | 160 | 0,001132 | 0,001215 |
| MIONet | evaluation_s | 160 | 0,01152 | 0,01182 |
| Sem controle | evaluation_s | 160 | 0,001188 | 0,001269 |

![Distribuição acumulada dos gaps](linear/figuras/generalizacao_distribuicao.png)

[Distribuição acumulada dos gaps em PDF](linear/figuras/generalizacao_distribuicao.pdf)

![Grade A × C](linear/figuras/generalizacao_grade.png)

[Grade A × C em PDF](linear/figuras/generalizacao_grade.pdf)

### Brauer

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
| IPOPT | guess_s | 160 | 0,009705 | 0,009794 |
| IPOPT | solve_s | 160 | 0,01082 | 0,01145 |
| IPOPT | evaluation_s | 160 | 0,005349 | 0,005394 |
| MIONet | inference_s | 160 | 0,0107 | 0,01082 |
| MIONet | replay_and_metrics_s | 160 | 0,00583 | 0,005896 |
| MIONet | evaluation_s | 160 | 0,01653 | 0,0167 |
| Sem controle | evaluation_s | 160 | 0,005317 | 0,005357 |

![Distribuição acumulada dos gaps](brauer/figuras/generalizacao_distribuicao.png)

[Distribuição acumulada dos gaps em PDF](brauer/figuras/generalizacao_distribuicao.pdf)

![Grade A × C](brauer/figuras/generalizacao_grade.png)

[Grade A × C em PDF](brauer/figuras/generalizacao_grade.pdf)

## Faixa visitada e verificação numérica

### Linear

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
| caso_1 | OCP-PINN | 0,0005271 | 0,0006417 | 0,9613 / 0,9613 | -2,903 | — | — |
| caso_1 | MIONet | 0,0005315 | 0,0008871 | 0,9613 / 0,9613 | -2,771 | — | — |
| caso_1 | Sem controle | 0,0001386 | 0,0001834 | 0,9613 / 0,9613 | -0,1226 | — | — |
| caso_4 | IPOPT | 0,001022 | 0,002893 | 1,408 / 1,408 | -5,005 | 0,01827 | Solve_Succeeded |
| caso_4 | OCP-PINN | 0,001025 | 0,002922 | 1,408 / 1,408 | -5,003 | — | — |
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

[Resultados da redução de passo e trajetórias NPZ](linear/verificacao)

### Brauer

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
| caso_1 | OCP-PINN | 0,0005237 | 0,0005928 | 0,9613 / 0,9613 | -2,902 | — | — |
| caso_1 | MIONet | 0,0005795 | 0,001077 | 0,9613 / 0,9613 | -2,781 | — | — |
| caso_1 | Sem controle | 0,0001358 | 0,0001664 | 0,9613 / 0,9613 | -0,1239 | — | — |
| caso_4 | IPOPT | 0,00271 | 0,01639 | 1,408 / 1,408 | -4,976 | 0,01823 | Solve_Succeeded |
| caso_4 | OCP-PINN | 0,00271 | 0,01645 | 1,408 / 1,408 | -4,974 | — | — |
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

Os picos acima de 2 T foram sensíveis à redução do passo. No caso amplitude_006, os picos aumentaram na grade fina com as ações MIONet mantidas por dois passos e também na evolução sem controle. Esses picos estão fora da faixa nominal e dependem da discretização defasada.

[Resultados da redução de passo e trajetórias NPZ](brauer/verificacao)

## Ablação separada de 10 s

O horizonte de 500 intervalos usa a mesma física, fonte, escala, malha,
custo e perfis ilustrativos. Os checkpoints foram treinados para esse
horizonte e os controles do IPOPT foram resolvidos e reaplicados para
os mesmos casos. A supervisão e o refinamento são avaliados em malha
fechada desde t = 0 por todo o horizonte.

### Linear

| Caso | Método | Status | J | Gap [%] | RMSE z | RMSE B [T] | z terminal | B terminal [T] | Esforço [s] | Pico \|u\| |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| caso_1 | IPOPT | Solve_Succeeded | 1,783 | 0 | 0,06002 | 0,04545 | 0,002055 | 0,001422 | 1,661 | 7,016 |
| caso_1 | Supervisionada | executado | 28,55 | 1502 | 0,3047 | 0,2464 | 1,53 | 1,146 | 4,557 | 4,244 |
| caso_1 | Refinada | executado | 19,39 | 987,7 | 0,2298 | 0,2028 | 1,152 | 0,9229 | 3,167 | 4,04 |
| caso_2 | IPOPT | Solve_Succeeded | 0,545 | 0 | 0,03626 | 0,02508 | 0,002408 | 0,001665 | 0,521 | 2,969 |
| caso_2 | Supervisionada | executado | 1,49 | 173,3 | 0,0555 | 0,05195 | 0,215 | 0,1537 | 0,6604 | 3,365 |
| caso_2 | Refinada | executado | 1,117 | 105 | 0,03968 | 0,04478 | 0,03436 | 0,03952 | 0,5255 | 3,129 |
| caso_3 | IPOPT | Solve_Succeeded | 1,096 | 0 | 0,03802 | 0,03524 | 0,003146 | 0,004167 | 1,013 | 6,226 |
| caso_3 | Supervisionada | executado | 8,626 | 686,7 | 0,1221 | 0,1357 | 0,6573 | 0,4938 | 1,474 | 2,769 |
| caso_3 | Refinada | executado | 9,185 | 737,7 | 0,1354 | 0,1405 | 0,7046 | 0,5389 | 1,419 | 2,664 |
| caso_4 | IPOPT | Solve_Succeeded | 1,008 | 0 | 0,02759 | 0,03286 | 0,003915 | 0,008697 | 0,947 | 6,383 |
| caso_4 | Supervisionada | executado | 16,24 | 1512 | 0,08351 | 0,1965 | 0,09059 | 0,1806 | 0,3548 | 1,805 |
| caso_4 | Refinada | executado | 14,23 | 1312 | 0,08312 | 0,184 | 0,0819 | 0,1593 | 0,2816 | 1,64 |

[Trajetórias, configuração, métricas e tempos da ablação](linear/ablacao_T10)

### Brauer

| Caso | Método | Status | J | Gap [%] | RMSE z | RMSE B [T] | z terminal | B terminal [T] | Esforço [s] | Pico \|u\| |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| caso_1 | IPOPT | Solve_Succeeded | 1,782 | 0 | 0,06002 | 0,04545 | 0,002055 | 0,001422 | 1,66 | 7,016 |
| caso_1 | Supervisionada | executado | 27,26 | 1429 | 0,2965 | 0,2406 | 1,491 | 1,114 | 4,434 | 4,244 |
| caso_1 | Refinada | executado | 18,17 | 919,6 | 0,2212 | 0,1958 | 1,12 | 0,8915 | 3,146 | 4,081 |
| caso_2 | IPOPT | Solve_Succeeded | 0,5451 | 0 | 0,03626 | 0,02508 | 0,002417 | 0,001672 | 0,521 | 2,969 |
| caso_2 | Supervisionada | executado | 1,584 | 190,6 | 0,05868 | 0,05389 | 0,2292 | 0,1644 | 0,6744 | 3,371 |
| caso_2 | Refinada | executado | 1,151 | 111,1 | 0,03998 | 0,04537 | 0,05326 | 0,05296 | 0,5464 | 3,14 |
| caso_3 | IPOPT | Solve_Succeeded | 1,096 | 0 | 0,03802 | 0,03524 | 0,003159 | 0,004182 | 1,013 | 6,225 |
| caso_3 | Supervisionada | executado | 11,15 | 917 | 0,151 | 0,1544 | 0,8157 | 0,6122 | 1,818 | 2,946 |
| caso_3 | Refinada | executado | 13,3 | 1113 | 0,1844 | 0,1692 | 0,9454 | 0,7184 | 1,924 | 2,893 |
| caso_4 | IPOPT | Solve_Succeeded | 1,006 | 0 | 0,02758 | 0,03284 | 0,003936 | 0,008738 | 0,9439 | 6,363 |
| caso_4 | Supervisionada | executado | 17,08 | 1598 | 0,08737 | 0,2014 | 0,1264 | 0,1797 | 0,3887 | 1,794 |
| caso_4 | Refinada | executado | 14,66 | 1357 | 0,08833 | 0,1863 | 0,2232 | 0,2097 | 0,379 | 1,682 |

[Trajetórias, configuração, métricas e tempos da ablação](brauer/ablacao_T10)

## Execução e reprodução

Por planta, foram concluídas 1.171 de 1.171 avaliações principais, sem falhas de simulação ou solução, e os 12 replays da ablação foram válidos. Os status de parada das OCP-PINNs são reportados separadamente.


### Arquivos da planta linear

- [Configuração física e opções OCP-PINN](linear/dados/configuracao.json) · [Perfis nodais dos testes](linear/casos.json)
- [Trajetórias NPZ, status JSON e pesos OCP-PINN](linear/dados) · [Métricas por caso](linear/metricas_por_caso.csv)
- [Gaps por caso](linear/gaps_por_caso.csv) · [Estatísticas](linear/estatisticas_generalizacao.csv) · [Faixas](linear/faixas_campo.csv) · [Tempos](linear/tempos_generalizacao.csv)
- [Log de benchmarks](linear/benchmark.txt) · [Log de PINN](linear/pinn.txt) · [Log de MIONet 2 s](linear/treino_T2_cuda.log) · [Log de treino 10 s](linear/treino_T10.txt)
- [Log de avaliação MIONet](linear/mionet.log) · [Log de ablação](linear/ablacao.log) · [Log de verificação](linear/verificacao.log)
- [Identificação dos checkpoints](linear/identificacao_checkpoints.json)

### Arquivos da planta Brauer

- [Configuração física e opções OCP-PINN](brauer/dados/configuracao.json) · [Perfis nodais dos testes](brauer/casos.json)
- [Trajetórias NPZ, status JSON e pesos OCP-PINN](brauer/dados) · [Métricas por caso](brauer/metricas_por_caso.csv)
- [Gaps por caso](brauer/gaps_por_caso.csv) · [Estatísticas](brauer/estatisticas_generalizacao.csv) · [Faixas](brauer/faixas_campo.csv) · [Tempos](brauer/tempos_generalizacao.csv)
- [Log de benchmarks](brauer/benchmark.txt) · [Log de PINN](brauer/pinn.txt) · [Log de MIONet 2 s](brauer/treino_T2_cuda.log) · [Log de treino 10 s](brauer/treino_T10.txt)
- [Log de avaliação MIONet](brauer/mionet.log) · [Log de ablação](brauer/ablacao.log) · [Log de verificação](brauer/verificacao.log)
- [Identificação dos checkpoints](brauer/identificacao_checkpoints.json)

### Ambiente e comando

[Ambiente de execução](ambiente.json)

Seeds de piloto, treino, validação, teste, inicialização das MIONets e
refinamento são 86431, 52731, 69433, 20261123, 10 e 51. A OCP-PINN usa 817.
O piloto, o IPOPT, a OCP-PINN, os treinos de 10 s e os replays de teste
usaram CPU. Os novos treinos completos de 2 s foram iniciados do zero
em CUDA a partir dos datasets IPOPT já gerados. Os checkpoints CPU de
2 s interrompidos estão arquivados em separado.

A partir da raiz do repositório, com o ambiente de bibliotecas indicado,
o comando abaixo reproduz o fluxo. Os estágios completos reconhecem os
artefatos existentes. Para recalcular tudo, use uma cópia do projeto sem
os subdiretórios de resultados deste experimento e sem o protocolo gerado.

```bash
PYTHON_BIN=python bash control_pinn/experimentos_linear_brauer/reproduzir.sh
```

[Script de reprodução](reproduzir.sh)
