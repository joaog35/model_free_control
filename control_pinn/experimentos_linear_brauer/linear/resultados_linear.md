# Controle da difusão magnética · linear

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
| Supervisão 2 s | cuda:0 NVIDIA GeForce RTX 5090 | 900 / 3000 | 1,453 | 1,408 | 0 | 131,3 |
| Supervisão 10 s | cpu  | 65 / 300 | 8,88 | 1,083 | 0 | 47,27 |
| Refinamento 10 s | cpu  | 15 / 240 | 7,723 | 1,083 | 0 | 25,05 |

**Supervisão 2 s** · [Histórico](treino_T2/training_metrics.json) · [Melhor checkpoint](treino_T2/best.pt) · [Último checkpoint](treino_T2/last.pt)

SHA-256 do melhor `ab9883f6fd548005a310e201909373aae14dd84058eeff7ef814b33039e6e0b4` e do último `5160b6c0235ba472eccefa543581effd24c280cfc081454abc6f8dc92dd04c5b`.

**Supervisão 10 s** · [Histórico](treino_T10/training_metrics.json) · [Melhor checkpoint](treino_T10/best.pt) · [Último checkpoint](treino_T10/last.pt)

SHA-256 do melhor `dc7260a2d902f3e7dbdb5577fe85ae902486bc28ff2250f3c9078561531550dd` e do último `1b101711496b74cccde2070df6de842eff5c3a0a0532b0169570e0e6af58a9d8`.

**Refinamento 10 s** · [Histórico](treino_T10/refined/training_metrics.json) · [Melhor checkpoint](treino_T10/refined/best.pt) · [Último checkpoint](treino_T10/refined/last.pt)

SHA-256 do melhor `a1f046176cf769823135cb2474f5954cf765d773835a4a070e787d787728ff7d` e do último `d1d3a8c541e8fa647139cf12b26e65aad39c4756c40fc796d78061403252f884`.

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
| caso_1 | finito | limite_iteracoes | 450 | 0,0004869 | 0,003396 | 0,01868 | 0,03257 | 4,773 | cpu |
| caso_2 | finito | limite_iteracoes | 450 | 0,0003259 | 0,00199 | 0,006212 | 0,01954 | 4,499 | cpu |
| caso_3 | finito | limite_iteracoes | 450 | 0,0006713 | 0,005152 | 0,03616 | 0,03534 | 4,066 | cpu |
| caso_4 | finito | limite_iteracoes | 450 | 0,005714 | 0,005996 | 0,02638 | 0,05132 | 3,814 | cpu |

- caso_1 · [Histórico](dados/caso_1_OCP-PINN_historico.json) · [Pesos](dados/caso_1_OCP-PINN.pt) · SHA-256 `c944cc05a0906d9be759f50002c38b2d487f949903b072976c43e3ccecd424bf`
- caso_2 · [Histórico](dados/caso_2_OCP-PINN_historico.json) · [Pesos](dados/caso_2_OCP-PINN.pt) · SHA-256 `6811765a8e915dd2574db7c3addae4b47ac22303eb5a852ef29a51a883bf2a69`
- caso_3 · [Histórico](dados/caso_3_OCP-PINN_historico.json) · [Pesos](dados/caso_3_OCP-PINN.pt) · SHA-256 `f3df3f2e76ec306b671bc1b56ded6b3ed16ea3d8fa2d487b1d4aa614692d1b85`
- caso_4 · [Histórico](dados/caso_4_OCP-PINN_historico.json) · [Pesos](dados/caso_4_OCP-PINN.pt) · SHA-256 `0e69a02bc6f02667bc7314b5c9df2a7259bce1f8cf178b5a9f417eeafb0d92af`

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
| OCP-PINN | 1,782 | 0,00491 | 0,1342 | 0,1016 | 0,002226 | 0,001712 | 1,659 | 6,993 | limite_iteracoes |
| MIONet | 1,855 | 4,091 | 0,1309 | 0,1032 | 0,02735 | 0,03293 | 1,752 | 6,857 | executado |
| Sem controle | 16,11 | 804 | 0,5646 | 0,4383 | 0,53 | 0,3959 | 0 | 0 | executado |

| Método | Solução ou treino [s] | Inferência [s] | Replay e métricas [s] | Avaliação total [s] |
| --- | --- | --- | --- | --- |
| IPOPT | 0,02477 | — | 0,001262 | 0,001262 |
| OCP-PINN | 4,773 | — | — | 0,001596 |
| MIONet | — | 0,0116 | 0,001337 | 0,01293 |
| Sem controle | — | — | 0,001123 | 0,001123 |

![Perfis iniciais e de referência](figuras/caso_1_perfis.png)

[Perfis iniciais e de referência em PDF](figuras/caso_1_perfis.pdf)

![Campo em espaço e tempo](figuras/caso_1_campo.png)

[Campo em espaço e tempo em PDF](figuras/caso_1_campo.pdf)

![Erros, norma do controle e custo acumulado](figuras/caso_1_curvas.png)

[Erros, norma do controle e custo acumulado em PDF](figuras/caso_1_curvas.pdf)

### Caso 2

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

![Perfis iniciais e de referência](figuras/caso_2_perfis.png)

[Perfis iniciais e de referência em PDF](figuras/caso_2_perfis.pdf)

![Campo em espaço e tempo](figuras/caso_2_campo.png)

[Campo em espaço e tempo em PDF](figuras/caso_2_campo.pdf)

![Erros, norma do controle e custo acumulado](figuras/caso_2_curvas.png)

[Erros, norma do controle e custo acumulado em PDF](figuras/caso_2_curvas.pdf)

### Caso 3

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

![Perfis iniciais e de referência](figuras/caso_3_perfis.png)

[Perfis iniciais e de referência em PDF](figuras/caso_3_perfis.pdf)

![Campo em espaço e tempo](figuras/caso_3_campo.png)

[Campo em espaço e tempo em PDF](figuras/caso_3_campo.pdf)

![Erros, norma do controle e custo acumulado](figuras/caso_3_curvas.png)

[Erros, norma do controle e custo acumulado em PDF](figuras/caso_3_curvas.pdf)

### Caso 4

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

![Perfis iniciais e de referência](figuras/caso_4_perfis.png)

[Perfis iniciais e de referência em PDF](figuras/caso_4_perfis.pdf)

![Campo em espaço e tempo](figuras/caso_4_campo.png)

[Campo em espaço e tempo em PDF](figuras/caso_4_campo.pdf)

![Erros, norma do controle e custo acumulado](figuras/caso_4_curvas.png)

[Erros, norma do controle e custo acumulado em PDF](figuras/caso_4_curvas.pdf)

### Controle tardio no caso 4

Corte comum em **0,54 s** (tolerância IPOPT). O critério procura erro relativo RMS espacial de z ≤ 5% em todos os instantes restantes, por pelo menos 20 intervalos. O erro relativo IPOPT mínimo foi 0,08833% e terminou em 1,409%. Limites simétricos comuns entre painéis de ±6,383 no mapa completo e ±0,3122 no ampliado.

| Método | Erro z RMS médio | Erro relativo médio [%] | Erro B RMS médio [T] | RMS u | Pico \|u\| | RMS espacial mínimo u | RMS u antes dos últimos 5 passos | RMS u últimos 5 passos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IPOPT | 0,00224 | 0,8074 | 0,002065 | 0,1055 | 0,29 | 0,04142 | 0,1076 | 0,07157 |
| OCP-PINN | 0,002409 | 0,8682 | 0,002564 | 0,1063 | 0,3076 | 0,0683 | 0,1079 | 0,08146 |
| MIONet | 0,03365 | 12,13 | 0,05478 | 0,07941 | 0,3122 | 0,05563 | 0,08086 | 0,05607 |
| Sem controle | 0,2827 | 101,9 | 0,3606 | 0 | 0 | 0 | 0 | 0 |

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
| ID | Todos | 100 | 100 | 16,73 | 8,133 | 26,67 | 62 | 0 | 0 | — |
| amplitude | Todos | 30 | 30 | 28,87 | 18,11 | 73,48 | 33,33 | 0 | 0 | — |
| frequencia | Todos | 30 | 30 | 260,5 | 83,36 | 913,3 | 6,667 | 0 | 0 | — |
| grade | Todos | 225 | 225 | 23,93 | 7,022 | 65,97 | 56,44 | 0 | 0 | — |
| amplitude | Inicial | 15 | 15 | 10,57 | 6,468 | 18,27 | 66,67 | 0 | 0 | — |
| amplitude | Referência | 15 | 15 | 47,17 | 35,79 | 88,28 | 0 | 0 | 0 | — |
| frequencia | Inicial | 15 | 15 | 37,68 | 34,74 | 71,29 | 13,33 | 0 | 0 | — |
| frequencia | Referência | 15 | 15 | 483,3 | 187,4 | 1291 | 0 | 0 | 0 | — |

Gaps negativos observados em 0 pares. A auditoria gravou 0 reinicializações IPOPT. [Auditoria dos gaps negativos](auditoria_gaps_negativos.json)

| Método | Operação | n | Mediana [s] | P90 [s] |
| --- | --- | --- | --- | --- |
| IPOPT | guess_s | 160 | 0,001135 | 0,00121 |
| IPOPT | solve_s | 160 | 0,009289 | 0,009706 |
| IPOPT | evaluation_s | 160 | 0,001293 | 0,001357 |
| MIONet | inference_s | 160 | 0,0104 | 0,01065 |
| MIONet | replay_and_metrics_s | 160 | 0,001132 | 0,001215 |
| MIONet | evaluation_s | 160 | 0,01152 | 0,01182 |
| Sem controle | evaluation_s | 160 | 0,001188 | 0,001269 |

![Distribuição acumulada dos gaps](figuras/generalizacao_distribuicao.png)

[Distribuição acumulada dos gaps em PDF](figuras/generalizacao_distribuicao.pdf)

![Grade A × C](figuras/generalizacao_grade.png)

[Grade A × C em PDF](figuras/generalizacao_grade.pdf)

## Faixa visitada e verificação numérica

| Método | Trajetórias | B min [T] | B max [T] | \|B\| min [T] | \|B\| max [T] | ν min [m/H] | ν max [m/H] | ν max/min | Trajetórias >2 T |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Todos | 1171 | -1,79 | 1,666 | 0 | 1,79 | 400 | 400 | 1 | 0 |
| IPOPT | 389 | -1,79 | 1,666 | 0 | 1,79 | 400 | 400 | 1 | 0 |
| OCP-PINN | 4 | -1,408 | 0,705 | 0 | 1,408 | 400 | 400 | 1 | 0 |
| MIONet | 389 | -1,79 | 1,666 | 0 | 1,79 | 400 | 400 | 1 | 0 |
| Sem controle | 389 | -1,79 | 1,666 | 0 | 1,79 | 400 | 400 | 1 | 0 |

![Curvas constitutivas e faixa visitada](../figuras/curvas_constitutivas.png)

[Curvas constitutivas e faixa visitada em PDF](../figuras/curvas_constitutivas.pdf)

Nos 17 replays comparados com os mesmos controles e estados iniciais, as maiores diferenças NumPy–PyTorch foram 0 em z e 1,776e-15 no custo. [Comparação NumPy–PyTorch](verificacao/numpy_pytorch.json)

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

[Resultados da redução de passo e trajetórias NPZ](verificacao/)

## Ablação separada de 10 s

O horizonte de 500 intervalos usa a mesma física, fonte, escala, malha,
custo e perfis ilustrativos. Os checkpoints foram treinados para esse
horizonte e os controles do IPOPT foram resolvidos e reaplicados para
os mesmos casos. A supervisão e o refinamento são avaliados em malha
fechada desde t = 0 por todo o horizonte.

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
