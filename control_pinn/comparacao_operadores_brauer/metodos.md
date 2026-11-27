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
