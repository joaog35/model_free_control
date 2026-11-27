# Controle da difusão magnética · brauer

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

[Protocolo, perfis piloto, versões e candidatos](../protocolo.json)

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

| Fase | Dispositivo | Época selecionada / registrada | J validação | J professor | Validações inválidas | Tempo total [s] |
| --- | --- | --- | --- | --- | --- | --- |
| Supervisão 2 s | cuda:1 NVIDIA GeForce RTX 5090 | 630 / 3000 | 1,464 | 1,408 | 0 | 135 |
| Supervisão 10 s | cpu  | 65 / 300 | 8,805 | 1,083 | 42 | 48,53 |
| Refinamento 10 s | cpu  | 10 / 240 | 7,42 | 1,083 | 0 | 30,25 |

**Supervisão 2 s** · [Histórico](treino_T2/training_metrics.json) · [Melhor checkpoint](treino_T2/best.pt) · [Último checkpoint](treino_T2/last.pt)

SHA-256 do melhor `1fb1b548aebb5b7ee305c262c8ce9d86fe61ac6ae02f1129c2e7a5eae6619e95` e do último `d8a9fcc464159e8cfdd961a34d670415f3c002925289a36af861b70c1de6213e`.

**Supervisão 10 s** · [Histórico](treino_T10/training_metrics.json) · [Melhor checkpoint](treino_T10/best.pt) · [Último checkpoint](treino_T10/last.pt)

SHA-256 do melhor `43b726ff45862a88834cc67687d5df3173bd441d9eae9a79ffef3f25528f2273` e do último `19e861971ebb3bedac69232cd1a2cc11578ee3a5ffec0abd134ec907f6dba406`.

**Refinamento 10 s** · [Histórico](treino_T10/refined/training_metrics.json) · [Melhor checkpoint](treino_T10/refined/best.pt) · [Último checkpoint](treino_T10/refined/last.pt)

SHA-256 do melhor `46aa290daa938d2fac1f3341581d92f2bef2ca4bd7f3e6d5d5501711214a3b65` e do último `8eac0bf3e5009305798395314c7ed1ce43cd427b72edb9da325d64c3ff892bb9`.

**2 s** · [Configuração](treino_T2/config.json) · [Divisão](treino_T2/perfis_treino_validacao.json) · [Sensores e normalizadores](treino_T2/sensores_normalizadores.json) · [Dados](treino_T2/dataset.npz) · [Diagnóstico dos professores](treino_T2/professores.json).

**10 s** · [Configuração](treino_T10/config.json) · [Divisão](treino_T10/perfis_treino_validacao.json) · [Sensores e normalizadores](treino_T10/sensores_normalizadores.json) · [Dados](treino_T10/dataset.npz) · [Diagnóstico dos professores](treino_T10/professores.json).

![Custo de validação e seleção dos checkpoints](figuras/selecao_checkpoint.png)

[Custo de validação e seleção dos checkpoints em PDF](figuras/selecao_checkpoint.pdf)

### OCP-PINN discreta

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

- caso_1 · [Histórico](dados/caso_1_OCP-PINN_historico.json) · [Pesos](dados/caso_1_OCP-PINN.pt) · SHA-256 `319ce9d03495eb0097f5f00421b0a29c4c9281fc76d188de1a4a23c0cd608762`
- caso_2 · [Histórico](dados/caso_2_OCP-PINN_historico.json) · [Pesos](dados/caso_2_OCP-PINN.pt) · SHA-256 `9a2fd792a383d4796c31ace1bb63b92ba17b7f982eae9d301eb311d5eaffd7a7`
- caso_3 · [Histórico](dados/caso_3_OCP-PINN_historico.json) · [Pesos](dados/caso_3_OCP-PINN.pt) · SHA-256 `f2052552bfdd5c310a551b123435e160c7680f6ed8d997dc356a87a73cf32d61`
- caso_4 · [Histórico](dados/caso_4_OCP-PINN_historico.json) · [Pesos](dados/caso_4_OCP-PINN.pt) · SHA-256 `9bee930ffd4378ba73b39adbdea4363dcc19e4822b3eb12200fc7aa77e71908b`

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

### Caso 1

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

![Perfis iniciais e de referência](figuras/caso_1_perfis.png)

[Perfis iniciais e de referência em PDF](figuras/caso_1_perfis.pdf)

![Campo em espaço e tempo](figuras/caso_1_campo.png)

[Campo em espaço e tempo em PDF](figuras/caso_1_campo.pdf)

![Erros, norma do controle e custo acumulado](figuras/caso_1_curvas.png)

[Erros, norma do controle e custo acumulado em PDF](figuras/caso_1_curvas.pdf)

### Caso 2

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

![Perfis iniciais e de referência](figuras/caso_2_perfis.png)

[Perfis iniciais e de referência em PDF](figuras/caso_2_perfis.pdf)

![Campo em espaço e tempo](figuras/caso_2_campo.png)

[Campo em espaço e tempo em PDF](figuras/caso_2_campo.pdf)

![Erros, norma do controle e custo acumulado](figuras/caso_2_curvas.png)

[Erros, norma do controle e custo acumulado em PDF](figuras/caso_2_curvas.pdf)

### Caso 3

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

![Perfis iniciais e de referência](figuras/caso_3_perfis.png)

[Perfis iniciais e de referência em PDF](figuras/caso_3_perfis.pdf)

![Campo em espaço e tempo](figuras/caso_3_campo.png)

[Campo em espaço e tempo em PDF](figuras/caso_3_campo.pdf)

![Erros, norma do controle e custo acumulado](figuras/caso_3_curvas.png)

[Erros, norma do controle e custo acumulado em PDF](figuras/caso_3_curvas.pdf)

### Caso 4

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

![Perfis iniciais e de referência](figuras/caso_4_perfis.png)

[Perfis iniciais e de referência em PDF](figuras/caso_4_perfis.pdf)

![Campo em espaço e tempo](figuras/caso_4_campo.png)

[Campo em espaço e tempo em PDF](figuras/caso_4_campo.pdf)

![Erros, norma do controle e custo acumulado](figuras/caso_4_curvas.png)

[Erros, norma do controle e custo acumulado em PDF](figuras/caso_4_curvas.pdf)

### Controle tardio no caso 4

Corte comum em **0,54 s** (tolerância IPOPT). O critério procura erro relativo RMS espacial de z ≤ 5% em todos os instantes restantes, por pelo menos 20 intervalos. O erro relativo IPOPT mínimo foi 0,08965% e terminou em 1,416%. Limites simétricos comuns entre painéis de ±6,363 no mapa completo e ±0,3374 no ampliado.

| Método | Erro z RMS médio | Erro relativo médio [%] | Erro B RMS médio [T] | RMS u | Pico \|u\| | RMS espacial mínimo u | RMS u antes dos últimos 5 passos | RMS u últimos 5 passos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IPOPT | 0,002241 | 0,8077 | 0,002072 | 0,106 | 0,2901 | 0,04161 | 0,108 | 0,07189 |
| OCP-PINN | 0,002499 | 0,9008 | 0,002619 | 0,1067 | 0,3055 | 0,07402 | 0,1082 | 0,08352 |
| MIONet | 0,02405 | 8,668 | 0,04045 | 0,1177 | 0,3374 | 0,07406 | 0,1202 | 0,07413 |
| Sem controle | 0,2807 | 101,2 | 0,3591 | 0 | 0 | 0 | 0 | 0 |

Houve ação distribuída mensurável em todos os intervalos após o corte para IPOPT, OCP-PINN, MIONet. O critério foi RMS espacial mínimo de u acima de 10⁻⁸.

![Controle no horizonte completo](figuras/caso_4_controle_completo.png)

[Controle no horizonte completo em PDF](figuras/caso_4_controle_completo.pdf)

![Controle na janela após o corte](figuras/caso_4_controle_janela.png)

[Controle na janela após o corte em PDF](figuras/caso_4_controle_janela.pdf)

![Superfície do controle](figuras/caso_4_superficie_u.png)

[Superfície do controle em PDF](figuras/caso_4_superficie_u.pdf)

![Superfície do campo e referência em malha](figuras/caso_4_superficie_B.png)

[Superfície do campo e referência em malha em PDF](figuras/caso_4_superficie_B.pdf)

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

Gaps negativos observados em 0 pares. A auditoria gravou 0 reinicializações IPOPT. [Auditoria dos gaps negativos](auditoria_gaps_negativos.json)

| Método | Operação | n | Mediana [s] | P90 [s] |
| --- | --- | --- | --- | --- |
| IPOPT | guess_s | 160 | 0,009705 | 0,009794 |
| IPOPT | solve_s | 160 | 0,01082 | 0,01145 |
| IPOPT | evaluation_s | 160 | 0,005349 | 0,005394 |
| MIONet | inference_s | 160 | 0,0107 | 0,01082 |
| MIONet | replay_and_metrics_s | 160 | 0,00583 | 0,005896 |
| MIONet | evaluation_s | 160 | 0,01653 | 0,0167 |
| Sem controle | evaluation_s | 160 | 0,005317 | 0,005357 |

![Distribuição acumulada dos gaps](figuras/generalizacao_distribuicao.png)

[Distribuição acumulada dos gaps em PDF](figuras/generalizacao_distribuicao.pdf)

![Grade A × C](figuras/generalizacao_grade.png)

[Grade A × C em PDF](figuras/generalizacao_grade.pdf)

## Faixa visitada e verificação numérica

| Método | Trajetórias | B min [T] | B max [T] | \|B\| min [T] | \|B\| max [T] | ν min [m/H] | ν max [m/H] | ν max/min | Trajetórias >2 T |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Todos | 1171 | -2,937 | 2,646 | 0 | 2,937 | 400 | 5,117e+08 | 1,279e+06 | 3 |
| IPOPT | 389 | -1,79 | 1,666 | 0 | 1,79 | 400 | 4362 | 10,91 | 0 |
| OCP-PINN | 4 | -1,408 | 0,705 | 0 | 1,408 | 400 | 677,3 | 1,693 | 0 |
| MIONet | 389 | -2,24 | 1,666 | 0 | 2,24 | 400 | 2,048e+05 | 512 | 1 |
| Sem controle | 389 | -2,937 | 2,646 | 0 | 2,937 | 400 | 5,117e+08 | 1,279e+06 | 2 |

![Curvas constitutivas e faixa visitada](../figuras/curvas_constitutivas.png)

[Curvas constitutivas e faixa visitada em PDF](../figuras/curvas_constitutivas.pdf)

Nos 17 replays comparados com os mesmos controles e estados iniciais, as maiores diferenças NumPy–PyTorch foram 3,091e-12 em z e 2,59e-12 no custo. [Comparação NumPy–PyTorch](verificacao/numpy_pytorch.json)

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

[Resultados da redução de passo e trajetórias NPZ](verificacao/)

## Ablação separada de 10 s

O horizonte de 500 intervalos usa a mesma física, fonte, escala, malha,
custo e perfis ilustrativos. Os checkpoints foram treinados para esse
horizonte e os controles do IPOPT foram resolvidos e reaplicados para
os mesmos casos. A supervisão e o refinamento são avaliados em malha
fechada desde t = 0 por todo o horizonte.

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

[Trajetórias, configuração, métricas e tempos da ablação](ablacao_T10/)

## Execução e reprodução

Resultados principais presentes em 1171/1171 avaliações, com 0 falhas de simulação ou solução. Ablação com 12/12 replays válidos. Os status de parada das OCP-PINNs são reportados separadamente.


- [Configuração física e opções OCP-PINN](dados/configuracao.json) · [Perfis nodais dos testes](casos.json)
- [Trajetórias NPZ, status JSON e pesos OCP-PINN](dados/) · [Métricas por caso](metricas_por_caso.csv)
- [Gaps por caso](gaps_por_caso.csv) · [Estatísticas](estatisticas_generalizacao.csv) · [Faixas](faixas_campo.csv) · [Tempos](tempos_generalizacao.csv)
- [Log de benchmarks](benchmark.txt) · [Log de PINN](pinn.txt) · [Log de MIONet 2 s](treino_T2_cuda.log) · [Log de treino 10 s](treino_T10.txt)
- [Log de avaliação MIONet](mionet.log) · [Log de ablação](ablacao.log) · [Log de verificação](verificacao.log)
- [Ambiente de execução](../ambiente.json) · [Identificação dos checkpoints](identificacao_checkpoints.json)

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

[Script de reprodução](../reproduzir.sh)
