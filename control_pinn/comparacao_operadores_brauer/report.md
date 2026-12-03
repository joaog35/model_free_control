# Comparação em malha fechada na difusão magnética de Brauer

## 1. Modelos e configuração comum

A referência MIONet é o `best.pt` Brauer de 2 s publicado no experimento de Pontryagin, selecionado na época 630 pela validação original. PNO e FNO usam os checkpoints finais do experimento de operadores sobre o mesmo conjunto Brauer. Os três foram congelados antes dos testes. [Relatório Brauer](../experimentos_pontryagin/report_linear_brauer.md) · [Relatório PNO/FNO](../neural_operators/RELATORIO.md).

- **MIONet** · `control_pinn/experimentos_pontryagin/brauer/treino_T2/best.pt` · SHA-256 `b935d33851cc4f95ff81ec3a1ef5a1bd45e27b4d65dc7bc40178f226d36548b6`. [best.pt](../experimentos_pontryagin/brauer/treino_T2/best.pt) · [Configuração](../experimentos_pontryagin/brauer/treino_T2/config.json) · [Log](../experimentos_pontryagin/brauer/treino_T2/training_metrics.json).
- **PNO** · `control_pinn/neural_operators/results/pno/last.pt` · SHA-256 `7967446ffa6be8262b6468097411ea1c39dc2c6bb7a0ce2e9145c92aa7643ef8`. [last.pt](../neural_operators/results/pno/last.pt) · [Configuração](../neural_operators/results/pno/config.json) · [Log](../neural_operators/results/pno/runtime.json).
- **FNO** · `control_pinn/neural_operators/results/fno/last.pt` · SHA-256 `450b00646839f536f74f1e4a07cc658c2acfa1e3ebbfcc03eb094e1b2da738da`. [last.pt](../neural_operators/results/fno/last.pt) · [Configuração](../neural_operators/results/fno/config.json) · [Log](../neural_operators/results/fno/runtime.json).

A planta P1 usa L = 0,1 m, 24 elementos, 23 graus de liberdade internos, Δt = 0,02 s, T = 2 s e γ = 1. A relutividade em cada elemento é ν(B) = 3,8 exp(2,17 B²) + 396,2, avaliada no estado anterior. O potencial físico é 0,022 z, com condição de Dirichlet homogênea nas extremidades. A escala de campo é 1,1 T. A ação P0 por elemento multiplica 10⁵ A/m², sem limite configurado. A fonte externa estática tem amplitude normalizada 0,02 e modo 1. A referência estática entra como potencial normalizado. A planta avalia tanto o campo de referência quanto o campo de estado pela derivada do potencial P1.

Cada rede avança a própria trajetória FEM em malha fechada. A MIONet aplica os encoders, a interpolação e os normalizadores originais dos sensores. A PNO recebe o estado nodal e a referência P1 interpolada em 33 sensores. A FNO avalia ambos os potenciais nos centros dos elementos por média dos nós adjacentes, inclusive os nós de fronteira. Todos os adaptadores partem dos mesmos vetores FEM, com os normalizadores congelados nos pesos e buffers arquivados. [Sensores e normalizadores da MIONet](../experimentos_pontryagin/brauer/treino_T2/sensores_normalizadores.json) · [Adaptadores PNO/FNO](../neural_operators/models.py).

Com eₖ = zₖ − r, o custo normalizado é **J = Σₖ₌₀⁹⁹ (eₖᵀQeₖ + uₖᵀRuₖ) + (0,03/0,02)e₁₀₀ᵀQe₁₀₀**. Q representa apenas o rastreamento quadrático do campo e R usa o peso de controle 0,01. A convenção `sum` soma os estágios com multiplicador 1, com fator terminal 1,5. As ações foram reaplicadas à planta FEM para calcular J.

O IPOPT resolve o mesmo problema discreto por múltiplos tiros. A partida usa Riccati afim para o modelo de baixa intensidade e replay Brauer. A tolerância do solver e a de restrições são 10⁻⁹, com limite de 1.000 iterações. O IPOPT é uma referência numérica local. Nesta execução houve 386/386 referências válidas (cache local 386). A maior diferença absoluta entre o J do solver e o J do replay foi 1,1e-10 e a maior diferença nodal entre suas trajetórias foi 5,56e-10. Houve 0 gaps negativos. [Auditoria](auditoria_gaps_negativos.json).

### 1.1. Dados, notação e artefatos auditados

O arquivo Brauer de 2 s contém 64 casos de treino (seed 52731) e 12 de validação (seed 69433), separados por trajetória. Em cada caso há 101 estados nodais e 100 ações. Para MIONet e FNO, o par supervisionado no instante $k$ é $(z^{*}_{c,k},u^{*}_{c,k})$, com referência estática $r_c$ e $k=0,\ldots,99$. O asterisco indica o professor IPOPT local. O dataset guarda o estado do replay FEM das ações do professor. Os formatos de `states`, `references` e `controls` são $(64,101,23)$, $(64,101,23)$ e $(64,100,24)$ no treino, e $(12,101,23)$, $(12,101,23)$ e $(12,100,24)$ na validação. As referências repetidas no eixo temporal são lidas no índice zero. A PNO usa $z^{*}_{c,0}$ e $r_c$ para iniciar seus próprios rollouts e gerar alvos. [Dataset](../experimentos_pontryagin/brauer/treino_T2/dataset.npz) · [Geração dos dados](../experimentos_pontryagin/treino.py#L53) · [Log dos professores](../experimentos_pontryagin/brauer/treino_T2/professores.json).

Nas tabelas, $b$ é o tamanho do batch, $s$ o número de tempos consultados, $p$ a dimensão latente ou seu índice, e $j$ o índice do elemento, com centro $x_j=(j+1/2)h$, $h=L/24$ e $j=0,\ldots,23$. $N=100$, $t_k=k\Delta t$ e $\tau_k=t_k/T$. As camadas densas atuam no último eixo, preservando os eixos de batch e consulta. Cada entrada ou saída de dimensão $d$ na coluna de uma camada densa representa um vetor em $\mathbb R^d$ por amostra ou consulta. Denote por $S_{33}\in\mathbb R^{33\times23}$ a avaliação da interpolação P1 em 33 pontos equidistantes de $0$ a $L$, com bordas de potencial zero. Os normalizadores por componente nesta seção usam média empírica e desvio padrão populacional com piso $10^{-6}$, salvo as duas escalas RMS especificadas para a PNO.

Os nomes, dimensões e contagens abaixo foram verificados por carregamento estrito dos três checkpoints com o mesmo carregador da comparação e inspeção de `named_parameters()`, buffers e logs. Na MIONet, a configuração incorporada coincide com o `config.json` após converter tuplas em listas. Os oito buffers exportados em `sensores_normalizadores.json` coincidem exatamente com os do `best.pt`. Os dois `last.pt` auditados têm `model`, `optimizer`, `history`, `cpu_rng` e `cuda_rng`. Os argumentos de construção vêm do `config.json` ao lado de cada checkpoint. A configuração incorporada de PNO e FNO não foi recuperada, pois esses dois arquivos não têm a chave `config`. Os históricos incorporados coincidem com os respectivos `history.json`. O estado final dos otimizadores confirma as taxas e contagens de passos de PNO e FNO. As versões exatas de PyTorch e CUDA das duas execuções de operadores não constam nos logs de treino individuais. As versões da avaliação constam na seção 5. [Carregador da comparação](avaliar_operadores.py#L118) · [Configurações e hashes da avaliação](configuracao.json) · [Normalizadores da MIONet](../experimentos_pontryagin/brauer/treino_T2/sensores_normalizadores.json).

### 1.2. MIONet

#### Arquitetura

O branch de estado recebe os 23 nós internos ($S_z=I_{23}$). O branch de referência recebe $S_{33}r_c$. Para cada branch, a média e o desvio são ajustados **depois** da aplicação do sensor. O ajuste do estado usa todos os 6.400 estados pré-ação de treino. O de referência usa uma referência por caso, totalizando 64 perfis. A trunk recebe $(2x_j/L-1,\,2t_k/T-1)$ a partir de coordenadas físicas $(x_j,t_k)$, sem padronização estatística. As Fourier features estão desabilitadas e seus dois buffers de modos têm comprimento zero. As camadas densas usam Xavier normal nas matrizes e vieses inicialmente nulos. A construção com o dtype padrão precede a conversão para float64. [Implementação de sensores e arquitetura](../mionet_supervised.py#L128) · [Implementação de MLP e coordenadas](../deeponet_model.py#L33).

| Sub-rede | Camada ou operação | Entrada | Saída | Ativação | Viés | Parâmetros |
|---|---|---:|---:|---|---|---:|
| Estado | `state_branch.0` | 23 | 128 | tanh | Sim | 3.072 |
| Estado | `state_branch.2` | 128 | 128 | tanh | Sim | 16.512 |
| Estado | `state_branch.4` | 128 | 128 | tanh | Sim | 16.512 |
| Estado | `state_branch.6` | 128 | 128 | Identidade | Sim | 16.512 |
| Referência | `reference_branch.0` | 33 | 128 | tanh | Sim | 4.352 |
| Referência | `reference_branch.2` | 128 | 128 | tanh | Sim | 16.512 |
| Referência | `reference_branch.4` | 128 | 128 | tanh | Sim | 16.512 |
| Referência | `reference_branch.6` | 128 | 128 | Identidade | Sim | 16.512 |
| Trunk | `trunk.0` | 2 | 128 | tanh | Sim | 384 |
| Trunk | `trunk.2` | 128 | 128 | tanh | Sim | 16.512 |
| Trunk | `trunk.4` | 128 | 128 | tanh | Sim | 16.512 |
| Trunk | `trunk.6` | 128 | 128 | Identidade | Sim | 16.512 |
| Combinação | Hadamard dos branches | Dois vetores de 128 | 128 | — | — | 0 |
| Combinação | Produto interno com trunk e `bias` escalar | Dois vetores de 128 | 1 por consulta | Identidade | Sim, compartilhado | 1 |
| **Total** | | | | | | **156.417** |

Para as saídas $a(z)$ e $d(r)$ dos branches e a saída $q(x,t)$ da trunk, a política usa

$$
\hat u_{c,k,j}=\beta+\left\langle a(z_{c,k})\odot d(r_c),q(x_j,t_k)\right\rangle
              =\beta+\sum_{p=1}^{128}a_p(z_{c,k})\,d_p(r_c)\,q_p(x_j,t_k).
$$

No treino, os formatos são $(b,s,128)$ para o estado, $(b,128)$ para a referência (expandida em $s$) e $(s,24,128)$ para a trunk. A contração retorna $(b,s,24)$. Em cada passo online, as 24 consultas espaciais retornam diretamente os 24 controles P0. O `bound` é a identidade porque `action_limit=null`. A saída está em unidades de $u$, com $j_s=10^5\ \mathrm{A/m^2}$ para conversão física. A escala unitária da loss atua somente no erro supervisionado. [Combinação e regra de inferência](../mionet_supervised.py#L174).

#### Perda e treinamento

Para um lote de casos $\mathcal C$ e um conjunto de tempos $\mathcal T$ compartilhado pelos casos desse lote,

$$
\mathcal L_{\mathrm{MIONet}}
=\frac{1}{|\mathcal C|\,|\mathcal T|\,24}
 \sum_{c\in\mathcal C}\sum_{k\in\mathcal T}\sum_{j=0}^{23}
 \left(\frac{\hat u_{c,k,j}(z^*_{c,k},r_c)-u^*_{c,k,j}}{s_u}\right)^2,
\qquad s_u=1.
$$

| Nome no código | Expressão | Peso | Escala | Fase |
|---|---|---:|---|---|
| `loss` | $\operatorname{mean}_{c,k,j}[((\hat u-u^*)/s_u)^2]$ | 1 | `control_scale` escalar $s_u=1$ | Supervisão, épocas 1–3.000 |
| `train_mse` e `validation_mse` | $\operatorname{mean}_{c,k,j}[(\hat u-u^*)^2]$ | — | Ação normalizada fisicamente, sem escala estatística | Registro |
| `validation_loss` | $\operatorname{mean}_{c,k,j}[((\hat u-u^*)/s_u)^2]$ | — | $s_u=1$ | Registro em validação |
| `validation_cost`, `teacher_cost`, `validation_gap` | Médias de $J_{\theta,c}$, $J^*_c$ e $J_{\theta,c}-J^*_c$ | — | Custo físico discretizado $J$ | Validação, com seleção por `validation_cost` |

O MSE dá o mesmo peso a cada caso, instante e célula do lote. A loss usa estados e ações arquivados, sem fator $1/2$, $\Delta t$, quadratura, supervisão em $k=N$ ou gradientes pela planta. A validação usa os 1.200 pares do professor para medir o MSE e executa separadamente 12 rollouts próprios sob `no_grad` para obter $J_{\theta,c}$. O checkpoint avaliado corresponde exclusivamente à supervisão. Nenhum termo de $J$ entrou na atualização dos pesos. [Função supervised](../experimentos_pontryagin/treino.py#L117) · [Validação e custo](../mionet_supervised.py#L200).

| Hiperparâmetro | Configuração e execução observadas |
|---|---|
| Casos e snapshots | Treino 64 × 100 = 6.400 pares por época. Validação 12 × 100 = 1.200 pares e 12 rollouts por avaliação. |
| Sementes e execução | PyTorch 10. Dados 52731 / 69433. Float64, RTX 5090 `cuda:1`, uma thread em CPU. |
| Otimizador | Adam, $\beta_1=0{,}9$, $\beta_2=0{,}999$, $\epsilon=10^{-8}$, weight decay 0, AMSGrad desabilitado, conforme a chamada e os padrões do Adam. O `best.pt` não serializa os momentos nem o scheduler. |
| Taxa | Cosseno por época, $\ell_e=10^{-6}+\tfrac{1}{2}(10^{-3}-10^{-6})[1+\cos(\pi(e-1)/3000)]$ para o primeiro passo da época $e$ e todo seu lote de atualizações. O scheduler executa após cada época e atinge $10^{-6}$ após a época 3.000. |
| Lotes e tempos | Permutação dos 64 casos em quatro lotes de 16. Cada lote de casos ganha uma permutação independente dos 100 tempos, dividida em seis blocos de 16 e um de 4. Cada passo usa 256 ou 64 pares. Todos os tempos de ação são visitados uma vez por caso e época. |
| Orçamento e passos | 3.000 épocas concluídas com 28 passos por época. Pelo laço, 84.000 passos ao todo e 17.640 até a época 630. |
| Regularização | Sem clipping, amortecimento ou termo de regularização explícito. |
| Seleção e tempo | Menor $J$ médio finito em malha fechada, validado na primeira época e a cada 10 até a 3.000. `best.pt` da época 630 aos 28,460300 s. A execução completa de supervisão registra **172,063958 s**. |

[Configuração arquivada](../experimentos_pontryagin/brauer/treino_T2/config.json) · [Histórico e ambiente](../experimentos_pontryagin/brauer/treino_T2/training_metrics.json).

### 1.3. PNO

#### Arquitetura e lei de controle

O estado entra pelos 23 nós internos e a referência por $S_{33}r$. O terceiro branch recebe o escalar $\tau_k=k/N$, sem Fourier features nem normalizador estatístico de tempo. Os três vetores de 64 são concatenados, em ordem estado–referência–tempo, para produzir $\xi\in\mathbb R^{192}$. As duas cabeças têm pesos distintos. A primeira retorna $\hat V_\theta=\sigma_V H_V(\xi)$ após remover o último eixo unitário. A segunda retorna $\hat\eta_\theta=\sigma_\lambda H_\eta(\xi)\in\mathbb R^{23}$, covetor na base dos nós internos, previsto **no instante $k$** e treinado para representar **$\lambda_{k+1}$**. A aproximação de $\lambda_k$ usada no ajuste é o gradiente $\nabla_z\hat V_\theta(z_k,r,\tau_k)$ na coordenada nodal normalizada fisicamente, antes da padronização interna. Na inferência de $u_k$, a cabeça de valor fica fora do caminho de cálculo. Os MLPs usam Xavier normal e vieses inicialmente nulos. A última matriz de `eta_head` é zerada após inicialização, produzindo $\hat\eta=0$ e ação zero na partida do treino. [Classe PNO](../neural_operators/models.py#L20) · [Construtor de MLP](../deeponet_model.py#L33).

| Sub-rede | Camada ou operação | Entrada | Saída | Ativação | Viés | Parâmetros |
|---|---|---:|---:|---|---|---:|
| Estado | `state_branch.0` | 23 | 64 | tanh | Sim | 1.536 |
| Estado | `state_branch.2` | 64 | 64 | Identidade | Sim | 4.160 |
| Referência | `reference_branch.0` | 33 | 64 | tanh | Sim | 2.176 |
| Referência | `reference_branch.2` | 64 | 64 | Identidade | Sim | 4.160 |
| Tempo | `time_branch.0` | 1 | 64 | tanh | Sim | 128 |
| Tempo | `time_branch.2` | 64 | 64 | Identidade | Sim | 4.160 |
| Fusão | Concatenação | Três vetores de 64 | 192 | — | — | 0 |
| Valor | `value_head.0` | 192 | 64 | tanh | Sim | 12.352 |
| Valor | `value_head.2` | 64 | 64 | tanh | Sim | 4.160 |
| Valor | `value_head.4` | 64 | 1 | Identidade | Sim | 65 |
| Coestado seguinte | `eta_head.0` | 192 | 64 | tanh | Sim | 12.352 |
| Coestado seguinte | `eta_head.2` | 64 | 64 | tanh | Sim | 4.160 |
| Coestado seguinte | `eta_head.4` | 64 | 23 | Identidade | Sim | 1.495 |
| Política | Dois sistemas lineares FEM e multiplicação por $-1/2$ | $z_k,\hat\eta_k\in\mathbb R^{23}$ | 24 | Identidade | — | 0 |
| **Total** | | | | | | **50.904** |

Sejam $M\in\mathbb R^{23\times23}$ a massa P1, $E\in\mathbb R^{24\times23}$ a diferença nodal por elemento com bordas homogêneas, $G\in\mathbb R^{23\times24}$ a matriz de carga P0 e $f_k\in\mathbb R^{23}$ o vetor FEM da fonte. Com $a_s=0{,}022$, $q_u=j_s/(\sigma a_s)$, $\sigma=6\times10^6\ \mathrm{S/m}$ e $\nu(B)=3{,}8\exp(2{,}17 B^2)+396{,}2$, o passo e sua derivada parcial no controle são

$$
\begin{aligned}
A(z)&=M+\frac{\Delta t}{h\sigma}\,E^\top\,\operatorname{diag}\!\big(\nu(-a_s Ez/h)\big)\,E,\\
D&=\Delta t\,q_uG,\qquad
F_k(z,u)=A(z)^{-1}\big(Mz+Du+\Delta t\,q_u f_k\big),\qquad
B_d(z)=\partial_u F_k(z,u)=A(z)^{-1}D.
\end{aligned}
$$

O estágio tem gradiente de controle $2w_kRu_k$, com $w_k=1$ neste experimento. A inferência monta $A(z_k)$, resolve $A(z_k)^\top v_k=\hat\eta_k$ (`solve_ex`), forma $D^\top v_k=B_d(z_k)^\top\hat\eta_k$ e resolve $(w_k R)y_k=D^\top v_k$ (`solve`). A ação final é $u_k=-y_k/2$, sem saturação nem escala estatística de ações. Isso aplica o transposto de $B_d$ sem formar explicitamente $A^{-1}$ ou $B_d$. O avanço da planta usa essa ação e constitui uma solução linear adicional, medida na parcela FEM. [Montagem da planta](../experimentos_pontryagin/plantas.py#L62) · [Lei de controle e pullback](../neural_operators/models.py#L56).

A adaptação do método de Zhang et al. explora o vínculo entre coestado e política via Pontryagin em um problema determinístico de um único controlador, sobre estados FEM finitos e dinâmica discreta. As saídas aprendidas são o valor e o covetor do passo seguinte. A política vem da estacionariedade quadrática discreta, e a regressão usa uma passagem adjunta na própria trajetória e consistência com o gradiente de valor. A formulação do artigo trata jogos diferenciais com restrições paramétricas de estado. [Zhang et al., PMLR 242, 2024](https://proceedings.mlr.press/v242/zhang24f.html).

#### Alvos, perdas e amortecimento

Denote $e_k=z_k-r$, $\ell_k=w_k(e_k^\top Qe_k+u_k^\top Ru_k)$ e $\phi=w_T e_N^\top Qe_N$, com $w_k=1$ e $w_T=1{,}5$. A matriz física de rastreamento é $Q=(a_s/B_s)^2K/L$ com $K=E^\top E/h$, $B_s=1{,}1\,\mathrm T$ e peso de potencial zero. A de esforço é $R=(0{,}01/24)I_{24}$. A quadratura espacial entra nessas matrizes e nas cargas FEM. O fator $\Delta t$ entra em $F_k$ e em $w_T=0{,}03/\Delta t$, enquanto o estágio é uma soma sem multiplicação adicional por $\Delta t$. Os fatores 2 vêm da derivação dessas formas quadráticas, que não têm $1/2$. [Construção de Q e R](../magnetic_diffusion_numeric.py#L273) · [Multiplicadores discretos](../nonlinear_magnetic_model.py#L128).

Em cada rodada, o modelo corrente executa um rollout fechado em cada um dos 64 casos de treino sob `no_grad`. Os 24 casos sorteados sem reposição nessa rodada fornecem 2.400 transições e 24 estados terminais. Na passagem reversa nos casos sorteados, o código constrói os alvos $V_k,\lambda_k$ e o diagnóstico $\rho_k$:

$$
\begin{aligned}
V_N &= \phi,\qquad \lambda_N=2w_TQe_N,\\
V_k &= \ell_k+V_{k+1},\\
\lambda_k &= 2w_kQe_k+(\partial_z F_k(z_k,u_k))^\top\lambda_{k+1},\\
\rho_k &= 2w_kRu_k+(\partial_u F_k(z_k,u_k))^\top\lambda_{k+1},\qquad k=N-1,\ldots,0.
\end{aligned}
$$

Esses são custos futuros coletados e adjuntos para a sequência coletada com os controles mantidos fixos na derivada parcial em $z_k$. O VJP atravessa $F_k$, incluindo a dependência da exponencial de Brauer em $z_k$. Em cada VJP, $z_k$ e $u_k$ são tensores independentes, destacados e tornados diferenciáveis localmente. Os alvos empilhados são destacados do grafo. O ajuste da rede não retropropaga pela planta nem pelo rollout. Os gradientes $\nabla_z\hat V_\theta$ chamados na loss usam `create_graph=True` e, na consistência, $z_{k+1}$ é fixado no estado coletado. O gradiente paramétrico da consistência passa tanto pela cabeça $\eta$ quanto pelo gradiente da cabeça de valor. [Rollout e adjuntos](../neural_operators/run.py#L32) · [Passo de ajuste](../neural_operators/run.py#L92).

O primeiro conjunto de 24 rollouts fixa as médias e desvios dos 2.424 estados nodais, incluindo os terminais, e das 24 referências interpoladas. Também fixa duas escalas RMS com piso $10^{-6}$. $\sigma_V=\sqrt{\operatorname{mean}_{c,k}(V_{c,k}^2)}=9{,}434646702384516$ usa os 101 tempos de cada caso. $\sigma_\lambda=\sqrt{\operatorname{mean}_{c,k,i}(\lambda_{c,k,i}^2)}=1{,}4481683456539924$ usa os 101 tempos e os 23 componentes. São os valores em `value_scale` e `adjoint_scale` no checkpoint. Ambos permanecem fixos após a primeira rodada. [Regra de ajuste dos buffers](../neural_operators/models.py#L37) · [Momento de ajuste dos buffers](../neural_operators/run.py#L216) · [Checkpoint PNO](../neural_operators/results/pno/last.pt).

Para o lote de transições $\mathcal B$, denote por $\langle a\rangle_{\mathcal B}$ a média de um escalar em suas transições e por $\langle a\rangle_{\mathcal E}$ a média nos 24 terminais da rodada, recalculados em cada atualização. $g_k=\nabla_z\hat V_\theta(z_k,r,\tau_k)$ e $g_{k+1}=\nabla_z\hat V_\theta(z_{k+1},r,\tau_{k+1})$. A divisão por 23 nas perdas vetoriais reproduz a média por transição e por componente nodal. Os índices de caso foram omitidos dentro das médias.

| Nome no código | Termo matemático | Peso | Escala | Fase |
|---|---|---:|---|---|
| `value` | $L_V=\langle(\hat V_k-V_k)^2\rangle_{\mathcal B}/\sigma_V^2$ | 1 | RMS de valor | Rodadas 1–35 |
| `eta` | $L_\eta=\langle\lVert\hat\eta_k-\lambda_{k+1}\rVert_2^2\rangle_{\mathcal B}/(23\sigma_\lambda^2)$ | 2 | RMS de adjunto | Rodadas 1–35 |
| `gradient` | $L_g=\langle\lVert g_k-\lambda_k\rVert_2^2\rangle_{\mathcal B}/(23\sigma_\lambda^2)$ | 1 | RMS de adjunto | Rodadas 1–35 |
| `terminal_value` | $L_{V,T}=\langle(\hat V_N-V_N)^2\rangle_{\mathcal E}/\sigma_V^2$ | 1 | RMS de valor | Rodadas 1–35 |
| `terminal_gradient` | $L_{g,T}=\langle\lVert g_N-\lambda_N\rVert_2^2\rangle_{\mathcal E}/(23\sigma_\lambda^2)$ | 1 | RMS de adjunto | Rodadas 1–35 |
| `consistency` | $L_{\rm cons}=\langle\lVert\hat\eta_k-g_{k+1}\rVert_2^2\rangle_{\mathcal B}/(23\sigma_\lambda^2)$ | 0,1 | RMS de adjunto | Rodadas 1–35 |
| `stationarity_rms` | $\sqrt{\operatorname{mean}_{c,k,j}(\rho_{c,k,j}^2)}$ | — | Resíduo de estacionariedade sem reescala | Diagnóstico nos 24 casos da rodada |
| `rollout_J_mean` | $\operatorname{mean}_{c}(V_{c,0})$ | — | $J$ | Diagnóstico nos 24 casos sorteados |
| `accepted_training_J_mean` | $\operatorname{mean}_{c}J_c$ da política aceita | — | $J$ | Aceitação de pesos, 64 casos |

$$
\mathcal L_{\mathrm{PNO}}
=L_V+2L_\eta+L_g+L_{V,T}+L_{g,T}+0{,}1L_{\rm cons}.
$$

Os seis coeficientes permanecem constantes. O resíduo de estacionariedade fica fora do dicionário que compõe a loss e é registrado como diagnóstico. O custo médio de treino controla a aceitação de pesos fora da diferenciação. Nenhum fator de quadratura, $1/2$ ou $\Delta t$ adicional é aplicado às médias quadráticas da loss. A condição terminal entra uma vez em cada alvo de custo futuro e os dois termos de supervisão terminal são calculados em todos os minibatches. A consistência também usa a avaliação em $\tau_N=1$ quando $k=N-1$.

Ao fim de cada rodada, com os pesos iniciais $\theta_{\rm ant}$ e proposta do Adam $\theta_{\rm prop}$, o teste começa em $\alpha=1$ e segue $\alpha=2^{-a}$ para $a=0,\ldots,9$. O primeiro candidato $\theta_\alpha=(1-\alpha)\theta_{\rm ant}+\alpha\theta_{\rm prop}$ com rollout finito e $J$ médio nos 64 casos menor ou igual ao da política anterior é aceito. Na falta de candidato, os pesos são restaurados ($\alpha=0$). O Adam conserva seus momentos e contador mesmo quando a interpolação reduz ou rejeita o passo em pesos. $\alpha$ é um coeficiente de atualização, separado dos pesos da loss. O histórico conta 1 rodada com $\alpha=1$, 1 com $1/2$, 5 com $1/4$, 11 com $1/8$, 12 com $1/16$, 3 com $1/32$, 1 com $1/128$ e 1 rejeitada. A última usa $1/16$. [Função de aceitação](../neural_operators/run.py#L130) · [Histórico](../neural_operators/results/pno/history.json).

| Hiperparâmetro | Configuração e execução observadas |
|---|---|
| Casos e snapshots | Rollouts de 64 casos por rodada. Alvos em 24 casos sorteados, com 2.400 transições e 24 terminais por rodada. A divisão separada de 12 casos não é usada para ajuste, aceitação ou seleção. O diagnóstico arquivado pós-treino usa seus três primeiros casos, 100 ações por caso. |
| Sementes e execução | PyTorch 10. Dados 52731 / 69433. Float64, RTX 5090 `cuda:0`, uma thread em CPU. |
| Otimizador | Adam, taxa constante $3\times10^{-4}$, $\beta_1=0{,}9$, $\beta_2=0{,}999$, $\epsilon=10^{-8}$, weight decay 0, AMSGrad desabilitado. |
| Lotes e tempos | Duas passagens por rodada, cada uma com permutação independente das 2.400 transições dos 24 casos. `batch_size=256`, nove lotes completos e um de 96 por passagem. Todos os 100 tempos de ação por caso. Os 24 terminais entram em cada lote. |
| Orçamento e passos | 35 rodadas concluídas, 20 atualizações Adam por rodada e 700 no total, confirmadas no estado do otimizador. |
| Regularização e amortecimento | Sem clipping ou penalização explícita dos pesos. Até 10 tentativas de amortecimento ao fim de cada rodada. Os sistemas lineares calculam a ação e os VJPs do modelo físico, enquanto os pesos da rede são ajustados pelo Adam. |
| Seleção e tempo | `last.pt` da rodada 35, após o teste de aceitação. Tempo arquivado da execução **17,094138 s**. |

Há um artefato separado `pno_first_attempt` com duas rodadas registradas antes de um rollout não finito, na execução sem amortecimento. Ele não integra o histórico ou o tempo do checkpoint avaliado. A primeira linha da execução avaliada reproduz os alvos e as perdas da primeira rodada dessa tentativa e o Adam confirma 700 passos em 35 rodadas na execução amortecida. [Configuração PNO](../neural_operators/results/pno/config.json) · [Ambiente PNO](../neural_operators/results/pno/runtime.json) · [Tentativa inicial](../neural_operators/results/pno_first_attempt/history.json) · [Relato da execução](../neural_operators/RELATORIO.md).

### 1.4. FNO

#### Arquitetura

O adaptador põe $z_0^{\rm nó}=z_{24}^{\rm nó}=0$ nas bordas de cada perfil nodal (aqui o índice é espacial) e toma a média dos dois nós incidentes em cada elemento. Faz o mesmo com $r$. A ordem dos canais de entrada é estado observado no centro e padronizado, referência observada no centro e padronizada, $x_j/L$, $\tau_k$. O relógio é replicado nos 24 centros. Os formatos são $(b,C_{\rm ch},n_x)$ com canais no segundo eixo e espaço no último. As médias e desvios do estado e da ação usam os 6.400 snapshots de treino, por célula. Os da referência usam os 64 perfis de treino, por célula. O lifting precede o padding de quatro zeros em cada lado e a projeção sucede o recorte das mesmas quatro posições. [Adaptador e FNO](../neural_operators/models.py#L86) · [Normalização e montagem dos rótulos](../neural_operators/run.py#L202).

| Sub-rede | Camada ou operação | Entrada | Saída | Ativação | Viés | Parâmetros armazenados |
|---|---|---|---|---|---|---:|
| Adaptador | Nós P1 → centros, padronização e stack | Dois $(b,23)$, posições $(24)$ e relógio $(b)$ | $(b,4,24)$ | — | — | 0 |
| Lifting | `lift`, Conv1d $1\times1$ | $(b,4,24)$ | $(b,16,24)$ | Identidade | Sim | 80 |
| Padding | Quatro zeros por lado | $(b,16,24)$ | $(b,16,32)$ | — | — | 0 |
| Bloco 0 | rFFT, `blocks.0.weight` nos modos 0–7, zeros, irFFT | $(b,16,32)$ | $(b,16,32)$ | Identidade | Não | 4.096 |
| Bloco 0 | `blocks.0.local`, Conv1d $1\times1$ | $(b,16,32)$ | $(b,16,32)$ | Identidade | Sim | 272 |
| Bloco 0 | Soma dos dois caminhos | Dois $(b,16,32)$ | $(b,16,32)$ | GELU | Não | 0 |
| Bloco 1 | rFFT, `blocks.1.weight` nos modos 0–7, zeros, irFFT | $(b,16,32)$ | $(b,16,32)$ | Identidade | Não | 4.096 |
| Bloco 1 | `blocks.1.local`, Conv1d $1\times1$ | $(b,16,32)$ | $(b,16,32)$ | Identidade | Sim | 272 |
| Bloco 1 | Soma dos dois caminhos | Dois $(b,16,32)$ | $(b,16,32)$ | GELU | Não | 0 |
| Bloco 2 | rFFT, `blocks.2.weight` nos modos 0–7, zeros, irFFT | $(b,16,32)$ | $(b,16,32)$ | Identidade | Não | 4.096 |
| Bloco 2 | `blocks.2.local`, Conv1d $1\times1$ | $(b,16,32)$ | $(b,16,32)$ | Identidade | Sim | 272 |
| Bloco 2 | Soma dos dois caminhos | Dois $(b,16,32)$ | $(b,16,32)$ | GELU | Não | 0 |
| Bloco 3 | rFFT, `blocks.3.weight` nos modos 0–7, zeros, irFFT | $(b,16,32)$ | $(b,16,32)$ | Identidade | Não | 4.096 |
| Bloco 3 | `blocks.3.local`, Conv1d $1\times1$ | $(b,16,32)$ | $(b,16,32)$ | Identidade | Sim | 272 |
| Bloco 3 | Soma dos dois caminhos | Dois $(b,16,32)$ | $(b,16,32)$ | GELU | Não | 0 |
| Cropping | Índices espaciais `4:28` | $(b,16,32)$ | $(b,16,24)$ | — | — | 0 |
| Projeção | `project.0`, Conv1d $1\times1$ | $(b,16,24)$ | $(b,16,24)$ | GELU (`project.1`) | Sim | 272 |
| Projeção | `project.2`, Conv1d $1\times1$ | $(b,16,24)$ | $(b,1,24)$ | Identidade | Sim | 17 |
| Saída | `squeeze(1)` e despadronização | $(b,1,24)$ | $(b,24)$ | Identidade | — | 0 |
| **Total** | | | | | | **17.841** |

Em cada bloco, a `rfft` atua no último eixo, com comprimento $32$, e dá 17 frequências não negativas. `view_as_complex` interpreta a dimensão final 2 do tensor real $(16,16,8,2)$ como partes real e imaginária, dando $W\in\mathbb C^{16\times16\times8}$ com ordem canal de entrada, canal de saída, modo. Para $m=0,\ldots,7$ e canal de saída $o$,

$$
Y_{b,o,m}=\sum_{i=1}^{16} X_{b,i,m}W_{i,o,m},
\qquad Y_{b,o,m}=0\ \text{para }m=8,\ldots,16.
$$

`irfft` volta a 32 pontos. Ambas as FFTs usam a convenção padrão `backward` do PyTorch, sem escala na direta e com $1/32$ na inversa. O bloco é $\operatorname{GELU}(\operatorname{Conv}_{1\times1}(x)+\operatorname{irfft}(Y))$, com GELU exata ($x\Phi(x)$). O caminho local é uma mistura aprendida ponto a ponto. O bloco não acrescenta uma conexão identidade $+x$. Os pesos espectrais são inicializados por `randn/16` e as convoluções usam a inicialização padrão de `Conv1d`. A saída da projeção é $\hat y_{c,k,j}$, convertida para controle por $\hat u_{c,k,j}=\mu_{u,j}+s_{u,j}\hat y_{c,k,j}$, sem saturação. [Bloco espectral](../neural_operators/models.py#L70) · [Conversão da saída](../neural_operators/models.py#L114).

O total é a soma de `numel()` somente sobre os tensores que são parâmetros do modelo. MIONet e PNO armazenam respectivamente 156.417 e 50.904 escalares reais. Cada bloco da FNO tem 2.048 coeficientes complexos representados por 4.096 escalares reais, somando 8.192 coeficientes complexos ou 16.384 escalares reais armazenados nos quatro blocos. Lifting, caminhos locais e projeção acrescentam 1.457 escalares reais, totalizando 17.841. Essa é a contagem real **armazenada**, que inclui 1.024 componentes imaginárias de modo zero (256 por bloco). A entrada FFT de modo zero é real e a inversa descarta a parte imaginária de saída nesse modo, logo essas 1.024 componentes não afetam a função computada. Restam 16.817 escalares armazenados com caminho funcional após essa exclusão, sem alegar identificabilidade da parametrização. Buffers de médias, desvios, sensores e coordenadas estão excluídos de todas as contagens.

#### Perda e treinamento

O alvo da rede durante a supervisão é o controle IPOPT padronizado célula a célula. Para a lista de pares caso–instante $\mathcal B$ em cada lote,

$$
y^{*}_{c,k,j}=\frac{u^{*}_{c,k,j}-\mu_{u,j}}{s_{u,j}},\qquad
\mathcal L_{\mathrm{FNO}}
=\frac{1}{24|\mathcal B|}\sum_{(c,k)\in\mathcal B}\sum_{j=0}^{23}
\big(\hat y_{c,k,j}(z^{*}_{c,k},r_c,\tau_k)-y^{*}_{c,k,j}\big)^2.
$$

| Nome no código | Expressão | Peso | Escala | Fase |
|---|---|---:|---|---|
| `loss` / `supervised_loss` | $\operatorname{mean}_{(c,k),j}[(\hat y-y^*)^2]$ | 1 | Desvio de ação $s_{u,j}$ por célula, piso $10^{-6}$ | Supervisão, épocas 1–25 |
| `validation_loss` | Mesma expressão sobre 1.200 pares da validação | — | Mesmos buffers do treino | Registro a cada época |
| `refinement_objective` | Ramo opcional sem execução neste histórico | — | — | 0 épocas |

A média é uniforme por snapshot e por célula no espaço padronizado. Em unidades de $u$, isso equivale a ponderar o erro quadrático por $s_{u,j}^{-2}$. O log de treino agrega os MSEs dos minibatches com peso proporcional ao número de snapshots. Não há fator $1/2$, $\Delta t$, ponderação de quadratura ou termo no estado terminal no ajuste supervisionado. O código otimiza apenas o MSE, com rótulos arquivados e sem retropropagação pela planta. `fno.refinement` não consta da configuração avaliada, e todas as 25 linhas trazem somente os campos da fase supervisionada. [Implementação de MSE e refinamento opcional](../neural_operators/run.py#L149) · [Ramos do loop de treino](../neural_operators/run.py#L234).

| Hiperparâmetro | Configuração e execução observadas |
|---|---|
| Casos e snapshots | Treino 64 × 100 = 6.400 pares por época. Validação 12 × 100 = 1.200 pares por época. |
| Sementes e execução | PyTorch 10. Dados 52731 / 69433. Float64, RTX 5090 `cuda:1`, uma thread em CPU. |
| Otimizador | Adam, taxa constante $2\times10^{-3}$, $\beta_1=0{,}9$, $\beta_2=0{,}999$, $\epsilon=10^{-8}$, weight decay 0, AMSGrad desabilitado. |
| Lotes e tempos | Snapshot é um par caso–instante com 24 controles. Permutação dos 6.400 snapshots a cada época e 50 lotes de 128, usando os 100 tempos de ação por caso. |
| Orçamento e passos | 25 épocas concluídas, 1.250 atualizações Adam confirmadas no estado do otimizador. |
| Regularização | Sem clipping, amortecimento ou regularização explícita nesta fase. |
| Seleção e tempo | `last.pt` da época 25, último estado da execução. O MSE de validação é registrado a cada época. Tempo arquivado **2,678619 s**. |

[Configuração FNO](../neural_operators/results/fno/config.json) · [Histórico FNO](../neural_operators/results/fno/history.json) · [Ambiente FNO](../neural_operators/results/fno/runtime.json).

## 2. Caso com três frequências

O caso `tres_modos` usa z₀ = 0,8 s₁ − 0,3 s₂ + 0,15 s₃ e r = 0,4 s₁ + 0,15 s₂ − 0,08 s₃, com sₘ(x) = sen(mπx/L). Os coeficientes se referem ao potencial normalizado. O perfil de campo de referência é Bᵣₑ𝒻 = −0,022 ∂ₓr, com a derivada da interpolação P1. [Coeficientes e perfis nodais](caso_ilustrativo.json).

| Método | J | Rastreamento | Controle | Terminal | ΔJ | Gap [%] | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| IPOPT | 1,625732 | 0,9003768 | 0,7253211 | 3,404295e-05 | — | — | Solve_Succeeded |
| MIONet | 2,269704 | 1,735772 | 0,5194313 | 0,01450107 | 0,6439722 | 39,61122 | executado |
| PNO | 2,797958 | 2,425334 | 0,3641034 | 0,008521023 | 1,172226 | 72,10451 | executado |
| FNO | 1,640843 | 0,9621126 | 0,6787187 | 1,172376e-05 | 0,01511104 | 0,9294913 | executado |

Neste caso, MIONet e PNO gastaram menos em controle que o IPOPT, mas o maior custo de rastreamento elevou J. A FNO ficou próxima do custo de referência. Nas curvas, o custo de cada estágio entra no fim do seu intervalo e o terminal entra uma única vez em t = 2 s. Nos mapas, Bᵧ mostra o estado no início de cada intervalo e u é mantido durante esse intervalo. O perfil terminal de Bᵧ aparece à direita do campo de referência, consta no NPZ e participa do limite comum de cor dos mapas. Os mapas mostram os valores constantes por elemento, com escalas simétricas completas. A linha inferior mostra o erro de cada operador em relação ao IPOPT por elemento e intervalo de tempo, com uma escala de cor comum aos três operadores em cada figura. Para o campo, usa-se o erro absoluto. Para o controle, usa-se 100 vezes a diferença absoluta dividida pelo módulo da ação do IPOPT no mesmo elemento e intervalo. Células com ação de referência nula ficam em branco. A escala de cor do erro percentual é linear até 1% e logarítmica acima desse valor.

![Potenciais normalizados e campo físico de referência](figuras/perfis.png)

[Versão PDF](figuras/perfis.pdf)

![Custos acumulados por método](figuras/custo_acumulado.png)

[Versão PDF](figuras/custo_acumulado.pdf)

![Campos magnéticos reaplicados à planta](figuras/campo.png)

[Versão PDF](figuras/campo.pdf)

![Controles reaplicados à planta](figuras/controle.png)

[Versão PDF](figuras/controle.pdf)

## 3. Generalização em ID, amplitude e frequência

Os casos reutilizam o arquivo Brauer original com seed 20261123. Os suportes dos perfis **iniciais e de referência** coincidem para as três redes, pois compartilham os mesmos 64 pares de treino e 12 de validação. As redes viram distribuições internas diferentes de estados ao longo do tempo, conforme o protocolo de treinamento. A auditoria comparou pares completos de potenciais físicos na malha P1, com atol = 10⁻¹⁰, rtol = 0 e extremos homogêneos implícitos. Foram verificados os 386 casos contra treino, validação e entre si. Nenhuma coincidência foi encontrada. [Casos Brauer de origem](../experimentos_pontryagin/brauer/casos.json) · [Gerador](../experimentos_pontryagin/protocolo.py).

- **ID** · 100 pares inéditos do amostrador de treino. Em z₀, s₁ e s₂ são sempre sorteados com limites de módulo 1 e 0,4. Um modo de {3, 4} é sorteado com probabilidade 0,8 e limite 0,2, e s₅ entra com probabilidade 0,5 e limite 0,1. Em r, os limites são 0,6 e 0,2 para s₁ e s₂, e 0,1 para um modo de {3, 4} com probabilidade 0,8. As amplitudes são uniformes nos intervalos simétricos.
- **Amplitude** · 30 pares. O modo 1 de z₀ é substituído nos primeiros 15 e o de r nos últimos 15. O novo módulo é uniforme de 1,1 a 1,5 vezes o limite correspondente, com sinal sorteado.
- **Frequência** · 30 pares. Soma-se 0,05 s₆ a z₀ nos primeiros 15 e a r nos últimos 15. O modo 6 está fora do suporte dos perfis sorteados para os três treinos.

O código confirma as contagens e alterações documentadas. Os pares base usam índices consecutivos 0–99, 100–129 e 130–159. Os quatro exemplos ilustrativos arquivados têm outra composição modal, por isso o exemplo de três frequências foi fixado com os coeficientes acima.

ΔJ = J − Jᵢₚₒₚₜ e gap = 100 ΔJ/Jᵢₚₒₚₜ. Com Jᵢₚₒₚₜ ≤ 1e-10, o gap fica indefinido e J e ΔJ permanecem disponíveis. Houve 0 referências válidas abaixo ou no limiar. As estatísticas de custo, ΔJ e gap são condicionais aos valores finitos de cada métrica. A fração até 10% usa o número de referências com denominador válido e conta falhas da rede fora do limite. Na ECDF, falhas nessa mesma base têm massa em +∞. As falhas de referência aparecem na linha IPOPT de cada grupo. Falhas totais por método nesta avaliação: zero para os quatro métodos.

| Grupo | Método | Válidos/total | Falhas | Gaps finitos/base | Gap médio / mediano / P90 [%] | Até 10% | J médio / mediano | ΔJ médio / mediano |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ID | IPOPT | 100/100 | 0 | — | — | — | 1,45 / 1,09 | — |
| ID | MIONet | 100/100 | 0 | 100/100 | 22,9 / 6,87 / 29,9 | 62/100 (62%) | 1,56 / 1,19 | 0,112 / 0,0752 |
| ID | PNO | 100/100 | 0 | 100/100 | 77,9 / 52,3 / 191 | 3/100 (3%) | 2,12 / 1,74 | 0,664 / 0,477 |
| ID | FNO | 100/100 | 0 | 100/100 | 0,553 / 0,364 / 1,29 | 100/100 (100%) | 1,46 / 1,1 | 0,0061 / 0,00449 |
| Amplitude | IPOPT | 30/30 | 0 | — | — | — | 2,94 / 2,47 | — |
| Amplitude | MIONet | 30/30 | 0 | 30/30 | 21,9 / 17,6 / 44,5 | 9/30 (30%) | 3,35 / 3,08 | 0,416 / 0,317 |
| Amplitude | PNO | 30/30 | 0 | 30/30 | 89,7 / 55,7 / 219 | 1/30 (3,33%) | 4,53 / 4,22 | 1,59 / 1,26 |
| Amplitude | FNO | 30/30 | 0 | 30/30 | 0,605 / 0,381 / 1,07 | 30/30 (100%) | 2,95 / 2,48 | 0,0119 / 0,00933 |
| Frequência | IPOPT | 30/30 | 0 | — | — | — | 1,43 / 1,35 | — |
| Frequência | MIONet | 30/30 | 0 | 30/30 | 267 / 90,1 / 1,03e+03 | 1/30 (3,33%) | 2,78 / 2,66 | 1,35 / 1,38 |
| Frequência | PNO | 30/30 | 0 | 30/30 | 288 / 144 / 967 | 0/30 (0%) | 3,1 / 2,94 | 1,67 / 1,72 |
| Frequência | FNO | 30/30 | 0 | 30/30 | 8,55 / 2,99 / 30,8 | 24/30 (80%) | 1,47 / 1,4 | 0,0436 / 0,0475 |

### Perfis modificados em amplitude e frequência

| Grupo | Método | Válidos/total | Falhas | Gaps finitos/base | Gap médio / mediano / P90 [%] | Até 10% | J médio / mediano | ΔJ médio / mediano |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Amplitude · z₀ | IPOPT | 15/15 | 0 | — | — | — | 3,88 / 3,04 | — |
| Amplitude · z₀ | MIONet | 15/15 | 0 | 15/15 | 12,3 / 6,08 / 21,8 | 8/15 (53,3%) | 4,22 / 4,11 | 0,343 / 0,25 |
| Amplitude · z₀ | PNO | 15/15 | 0 | 15/15 | 44,4 / 28,3 / 87,2 | 1/15 (6,67%) | 5,34 / 5,29 | 1,47 / 1,17 |
| Amplitude · z₀ | FNO | 15/15 | 0 | 15/15 | 0,464 / 0,299 / 0,888 | 15/15 (100%) | 3,89 / 3,06 | 0,0144 / 0,0107 |
| Amplitude · r | IPOPT | 15/15 | 0 | — | — | — | 1,99 / 1,77 | — |
| Amplitude · r | MIONet | 15/15 | 0 | 15/15 | 31,5 / 23,1 / 58,6 | 1/15 (6,67%) | 2,48 / 2,08 | 0,49 / 0,469 |
| Amplitude · r | PNO | 15/15 | 0 | 15/15 | 135 / 113 / 272 | 0/15 (0%) | 3,72 / 2,59 | 1,72 / 1,43 |
| Amplitude · r | FNO | 15/15 | 0 | 15/15 | 0,746 / 0,436 / 1,19 | 15/15 (100%) | 2 / 1,77 | 0,00934 / 0,00656 |
| Frequência · z₀ | IPOPT | 15/15 | 0 | — | — | — | 1,74 / 1,37 | — |
| Frequência · z₀ | MIONet | 15/15 | 0 | 15/15 | 38,6 / 33,2 / 82 | 1/15 (6,67%) | 2,17 / 1,59 | 0,433 / 0,415 |
| Frequência · z₀ | PNO | 15/15 | 0 | 15/15 | 93,7 / 80,4 / 170 | 0/15 (0%) | 2,77 / 2,46 | 1,03 / 0,796 |
| Frequência · z₀ | FNO | 15/15 | 0 | 15/15 | 1,47 / 1,23 / 3,07 | 15/15 (100%) | 1,76 / 1,4 | 0,0173 / 0,0153 |
| Frequência · r | IPOPT | 15/15 | 0 | — | — | — | 1,12 / 1,33 | — |
| Frequência · r | MIONet | 15/15 | 0 | 15/15 | 496 / 188 / 1,29e+03 | 0/15 (0%) | 3,4 / 3,55 | 2,28 / 2,21 |
| Frequência · r | PNO | 15/15 | 0 | 15/15 | 482 / 219 / 1,28e+03 | 0/15 (0%) | 3,43 / 3,11 | 2,31 / 2,25 |
| Frequência · r | FNO | 15/15 | 0 | 15/15 | 15,6 / 6,34 / 43 | 9/15 (60%) | 1,19 / 1,41 | 0,0698 / 0,0674 |

O grupo com s₆ teve gap mediano maior que o ID nas três redes. Para a FNO, a mediana passou de 0,364% para 2,99%, com uma cauda de casos acima de 10%. Nos subgrupos de frequência, as três redes tiveram ΔJ mediano maior nos pares com r modificado. Cada subgrupo tem pares distintos e a comparação descreve essas amostras. No ID, o maior gap da MIONet ocorre em `ID_053`. Nesse caso, J do IPOPT é 0,0255 e ΔJ é 0,213. A escala do denominador ajuda a interpretar a cauda percentual.

O eixo de gaps é logarítmico simétrico, com zero preservado. A linha pontilhada marca 10%.

![Distribuição acumulada dos gaps de custo](figuras/distribuicao.png)

[Versão PDF](figuras/distribuicao.pdf)

## 4. Grade de condição inicial e referência

A grade usa 15 valores uniformes de A em [−1,5, 1,5] na horizontal e 15 de C em [−0,9, 0,9] na vertical. Os perfis são z₀ = A s₁ + 0,2 s₂ e r = C s₁ − 0,15 s₂. O retângulo tracejado marca os limites de treino [−1, 1] e [−0,6, 0,6]. As matrizes usam linha C e coluna A. A barra de cor comum usa `SymLogNorm`, com trecho linear até 1% nesta grade e logarítmico acima. A escala começa em zero nesta avaliação e inclui todos os gaps observados.

![Mapas de calor de gap percentual na grade](figuras/grade.png)

[Versão PDF](figuras/grade.pdf)

| Grupo | Método | Válidos/total | Falhas | Gaps finitos/base | Gap médio / mediano / P90 [%] | Até 10% | J médio / mediano | ΔJ médio / mediano |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Dentro | IPOPT | 81/81 | 0 | — | — | — | 1,46 / 1,05 | — |
| Dentro | MIONet | 81/81 | 0 | 81/81 | 3,8 / 2,62 / 6,48 | 77/81 (95,1%) | 1,49 / 1,11 | 0,0393 / 0,0319 |
| Dentro | PNO | 81/81 | 0 | 81/81 | 21,8 / 17,4 / 39,7 | 13/81 (16%) | 1,7 / 1,25 | 0,24 / 0,212 |
| Dentro | FNO | 81/81 | 0 | 81/81 | 0,263 / 0,237 / 0,485 | 81/81 (100%) | 1,46 / 1,05 | 0,00326 / 0,00258 |
| A fora | IPOPT | 54/54 | 0 | — | — | — | 4,41 / 4,1 | — |
| A fora | MIONet | 54/54 | 0 | 54/54 | 4,3 / 2,32 / 9,75 | 49/54 (90,7%) | 4,55 / 4,17 | 0,141 / 0,0952 |
| A fora | PNO | 54/54 | 0 | 54/54 | 21,6 / 13,6 / 48,6 | 13/54 (24,1%) | 5,18 / 4,91 | 0,769 / 0,632 |
| A fora | FNO | 54/54 | 0 | 54/54 | 0,259 / 0,217 / 0,41 | 54/54 (100%) | 4,42 / 4,11 | 0,0136 / 0,00757 |
| C fora | IPOPT | 54/54 | 0 | — | — | — | 2,55 / 1,87 | — |
| C fora | MIONet | 54/54 | 0 | 54/54 | 27,8 / 19,5 / 63,2 | 13/54 (24,1%) | 3,02 / 2,31 | 0,474 / 0,358 |
| C fora | PNO | 54/54 | 0 | 54/54 | 133 / 84,9 / 279 | 0/54 (0%) | 4,53 / 4,19 | 1,98 / 1,85 |
| C fora | FNO | 54/54 | 0 | 54/54 | 0,522 / 0,505 / 0,806 | 54/54 (100%) | 2,56 / 1,87 | 0,012 / 0,00673 |
| A e C fora | IPOPT | 36/36 | 0 | — | — | — | 5,5 / 4,5 | — |
| A e C fora | MIONet | 36/36 | 0 | 36/36 | 24 / 14,8 / 54,9 | 11/36 (30,6%) | 6,22 / 5,03 | 0,717 / 0,538 |
| A e C fora | PNO | 36/36 | 0 | 36/36 | 104 / 56,8 / 237 | 0/36 (0%) | 8,06 / 6,41 | 2,55 / 2,15 |
| A e C fora | FNO | 36/36 | 0 | 36/36 | 0,651 / 0,618 / 1 | 36/36 (100%) | 5,54 / 4,53 | 0,0383 / 0,0204 |

A grade testa uma única seção bidimensional do espaço funcional. Nela, a FNO mantém gaps abaixo de 1,4% nas quatro regiões. Para MIONet e PNO, o maior gap mediano ocorre quando apenas C está fora. Já a maior mediana de ΔJ de ambas ocorre quando A e C estão fora, região com J de referência mais alto. [Matrizes com custos, gaps e status](grade.npz).

## 5. Gastos computacionais

Avaliação no AMD Ryzen 9 9900X 12-Core Processor, dispositivo `cpu`, precisão float64, lote 1 e uma thread para PyTorch e BLAS. Python 3.12.13, PyTorch 2.12.1+cu130, NumPy 2.5.1, SciPy 1.18.0 e CasADi 3.8.2. A comparação mede latência online de um caso por vez. A seed 20261125 sorteou quatro casos por grupo e quatro da grade, com dois por perfil alterado nos grupos de extrapolação. Incluiu-se o caso ilustrativo. Cada um dos 17 casos foi repetido 3 vezes por método, após aquecimento de um episódio ou resolução por método. Foi usado `perf_counter_ns` nas janelas online e `perf_counter` no solver. Os três métodos usaram as mesmas condições de execução.

Cada linha informa média ± desvio padrão amostral das repetições, com peso igual por episódio em cada grupo. O agregado reúne todos os casos e repetições com peso igual, incluindo o ilustrativo uma vez por repetição. O tempo por ação é a inferência acumulada dividida pelas ações tentadas no episódio. A inferência inclui preparação da referência, normalização, adaptadores e conversões de tensores. Para a MIONet, a preparação inclui a avaliação do trunk e a codificação da referência. Para a PNO, inclui nas ações a montagem de A(z), a aplicação de B_dᵀ por solve transposto e o solve com R. O total é inferência + FEM + outros custos do laço. A preparação já faz parte da inferência. O carregamento dos três checkpoints levou 14,38 ms à parte. Figuras, escrita de resultados e replay para conferência dos custos ficam fora da latência online das redes.

| Grupo | Método | Casos | Medições | Status | Ação [ms] | Inferência [ms] | Prep. [ms] | FEM [ms] | Outros [ms] | Total [ms] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ilustrativo | MIONet | 1 | 3 | executado ×3 | 0,09551 ± 0,00593 | 9,551 ± 0,593 | 6,547 ± 0,583 | 2,792 ± 0,00207 | 0,02275 ± 0,000529 | 12,37 ± 0,595 |
| Ilustrativo | PNO | 1 | 3 | executado ×3 | 0,09191 ± 0,000549 | 9,191 ± 0,0549 | 0,003113 ± 0,000131 | 3,49 ± 0,0418 | 0,03004 ± 0,000415 | 12,71 ± 0,0418 |
| Ilustrativo | FNO | 1 | 3 | executado ×3 | 0,1566 ± 0,000271 | 15,66 ± 0,0271 | 0,003293 ± 7,57e-05 | 3,889 ± 0,0174 | 0,03551 ± 0,000661 | 19,59 ± 0,0332 |
| ID | MIONet | 4 | 12 | executado ×12 | 0,09376 ± 0,00335 | 9,376 ± 0,335 | 6,369 ± 0,33 | 2,77 ± 0,0225 | 0,02329 ± 0,000817 | 12,17 ± 0,343 |
| ID | PNO | 4 | 12 | executado ×12 | 0,09188 ± 0,000497 | 9,188 ± 0,0497 | 0,002688 ± 0,000211 | 3,48 ± 0,0317 | 0,03009 ± 0,000637 | 12,7 ± 0,0597 |
| ID | FNO | 4 | 12 | executado ×12 | 0,1573 ± 0,00124 | 15,73 ± 0,124 | 0,003352 ± 0,000114 | 3,856 ± 0,035 | 0,0356 ± 0,00119 | 19,62 ± 0,139 |
| Amplitude | MIONet | 4 | 12 | executado ×12 | 0,09244 ± 0,00036 | 9,244 ± 0,036 | 6,239 ± 0,0379 | 2,774 ± 0,0353 | 0,02354 ± 0,000922 | 12,04 ± 0,0581 |
| Amplitude | PNO | 4 | 12 | executado ×12 | 0,09192 ± 0,000859 | 9,192 ± 0,0859 | 0,002682 ± 0,000196 | 3,463 ± 0,041 | 0,02962 ± 0,000581 | 12,68 ± 0,114 |
| Amplitude | FNO | 4 | 12 | executado ×12 | 0,1576 ± 0,00125 | 15,76 ± 0,125 | 0,003446 ± 0,000199 | 3,863 ± 0,0249 | 0,03573 ± 0,00171 | 19,66 ± 0,136 |
| Frequência | MIONet | 4 | 12 | executado ×12 | 0,09328 ± 0,00281 | 9,328 ± 0,281 | 6,32 ± 0,272 | 2,769 ± 0,0279 | 0,02361 ± 0,000817 | 12,12 ± 0,281 |
| Frequência | PNO | 4 | 12 | executado ×12 | 0,09177 ± 0,000314 | 9,177 ± 0,0314 | 0,002747 ± 0,000125 | 3,473 ± 0,0366 | 0,03047 ± 0,000878 | 12,68 ± 0,0541 |
| Frequência | FNO | 4 | 12 | executado ×12 | 0,1574 ± 0,000556 | 15,74 ± 0,0556 | 0,003435 ± 0,000171 | 3,883 ± 0,0304 | 0,03578 ± 0,00124 | 19,65 ± 0,0602 |
| Grade | MIONet | 4 | 12 | executado ×12 | 0,09284 ± 0,00248 | 9,284 ± 0,248 | 6,285 ± 0,229 | 2,756 ± 0,0291 | 0,02331 ± 0,000625 | 12,06 ± 0,259 |
| Grade | PNO | 4 | 12 | executado ×12 | 0,09146 ± 0,000794 | 9,146 ± 0,0794 | 0,00266 ± 0,000132 | 3,446 ± 0,023 | 0,0301 ± 0,000841 | 12,62 ± 0,0931 |
| Grade | FNO | 4 | 12 | executado ×12 | 0,1573 ± 0,000815 | 15,73 ± 0,0815 | 0,003429 ± 0,00026 | 3,872 ± 0,0301 | 0,03572 ± 0,000754 | 19,63 ± 0,102 |
| Agregado | MIONet | 17 | 51 | executado ×51 | 0,09322 ± 0,00275 | 9,322 ± 0,275 | 6,317 ± 0,267 | 2,769 ± 0,0286 | 0,0234 ± 0,00079 | 12,11 ± 0,282 |
| Agregado | PNO | 17 | 51 | executado ×51 | 0,09177 ± 0,000649 | 9,177 ± 0,0649 | 0,002719 ± 0,000193 | 3,467 ± 0,0354 | 0,03007 ± 0,000764 | 12,67 ± 0,0847 |
| Agregado | FNO | 17 | 51 | executado ×51 | 0,1573 ± 0,000974 | 15,73 ± 0,0974 | 0,003408 ± 0,000188 | 3,87 ± 0,0306 | 0,03569 ± 0,0012 | 19,64 ± 0,109 |

Para o IPOPT, a mesma amostra foi resolvida novamente para medir tempo real. O total inclui a inicialização, a chamada ao solver, o replay e as verificações. [Medições brutas](timings.csv) · [IDs amostrados e ambiente](configuracao.json).

| Grupo | Método | Casos | Medições | Status | Solver [ms] | Inicialização [ms] | Replay [ms] | Total [ms] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ilustrativo | IPOPT | 1 | 3 | Solve_Succeeded ×3 | 10,75 ± 0,176 | 9,41 ± 0,0605 | 5,165 ± 0,0125 | 26,18 ± 0,264 |
| ID | IPOPT | 4 | 12 | Solve_Succeeded ×12 | 9,463 ± 1,41 | 9,261 ± 0,0497 | 5,116 ± 0,0377 | 24,71 ± 1,43 |
| Amplitude | IPOPT | 4 | 12 | Solve_Succeeded ×12 | 11,45 ± 1,27 | 9,314 ± 0,0359 | 5,143 ± 0,0371 | 26,77 ± 1,22 |
| Frequência | IPOPT | 4 | 12 | Solve_Succeeded ×12 | 10,74 ± 0,0529 | 9,326 ± 0,0383 | 5,147 ± 0,0279 | 26,07 ± 0,0979 |
| Grade | IPOPT | 4 | 12 | Solve_Succeeded ×12 | 10,08 ± 1,19 | 9,307 ± 0,0771 | 5,125 ± 0,0365 | 25,36 ± 1,24 |
| Agregado | IPOPT | 17 | 51 | Solve_Succeeded ×51 | 10,45 ± 1,28 | 9,308 ± 0,0619 | 5,135 ± 0,036 | 25,75 ± 1,31 |

### Treino e geração de dados

| Modelo | Parâmetros reais | Treino total [s] | GPU registrada |
|---|---:|---:|---|
| MIONet | 156417 | 172,064 | cuda:1 · NVIDIA GeForce RTX 5090 |
| PNO | 50904 | 17,0941 | cuda:0 · NVIDIA GeForce RTX 5090 |
| FNO | 17841 | 2,67862 | cuda:1 · NVIDIA GeForce RTX 5090 |

Cada tempo de treino é o total de uma execução arquivada. A MIONet foi supervisionada em ações do IPOPT e validada em malha fechada durante 3.000 épocas. A PNO usou 35 rodadas com alvos de valor e coestado derivados de rollouts próprios, com amortecimento de atualizações. A FNO fez 25 épocas de supervisão de ações IPOPT, sem refinamento. O conjunto comum registrou 0,643 s de solve e 0,333 s de replay para os 64 professores de treino, e 0,113 s de solve e 0,0621 s de replay para os 12 professores de validação. Esses tempos são somas das etapas registradas e o custo do conjunto é compartilhado. [Log dos professores](../experimentos_pontryagin/brauer/treino_T2/professores.json).

## 6. Conclusões

A FNO obteve os menores gaps medianos entre as redes em ID, amplitude e frequência, além do menor J no caso ilustrativo. A frequência foi o grupo com maior gap mediano para as três redes. Na amostra de tempo em CPU, MIONet teve a menor latência média de episódio (12,11 ms). Os checkpoints foram treinados com alvos, números de atualizações e critérios de seleção diferentes. Os resultados comparam essas políticas congeladas e uma referência local para o problema discreto.

## Reprodução

A partir da raiz do repositório, usando o ambiente Python com PyTorch, NumPy, SciPy, Matplotlib e CasADi/IPOPT:

```bash
python control_pinn/comparacao_operadores_brauer/avaliar_operadores.py
python control_pinn/comparacao_operadores_brauer/avaliar_operadores.py --report-only
```

A avaliação valida os caches pelo problema, assinatura, par de perfis, status e custo do replay. As temporizações do solver sempre fazem novas resoluções. [Configuração](configuracao.json) · [Casos com IDs e coeficientes](casos.json) · [Métricas CSV](metricas.csv) · [Métricas JSON](metricas.json) · [Trajetórias FEM](figuras/trajetorias_ilustrativo.npz) · [Matrizes da grade](grade.npz).
