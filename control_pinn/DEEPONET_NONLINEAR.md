# DeepONet não linear em malha fechada

Entrada própria: `magnetic_diffusion_feedback_nonlinear.py`. A variante anterior de branch afim e seus resultados são preservados.

## Dinâmica compartilhada

O modelo atual do projeto é linear. `nonlinear_magnetic_model.py` reutiliza suas matrizes FEM P1, malha, quadratura de Gauss de dois pontos, cargas de controle/forçamento e matrizes Q/R. Com `dynamics.nonlinear_strength=0`, o passo é exatamente o Euler implícito linear existente, e o professor chama diretamente `solve_magnetic_ipopt`.

Para exercitar uma dinâmica realmente não linear, foi acrescentado o benchmark explícito D(z)=D0(1+βz²), β≥0. Esta é uma extensão configurável do benchmark, não uma propriedade preexistente do material. O coeficiente é calculado no estado do início do passo e a difusão é implícita no estado seguinte (Euler semi-implícito, difusividade defasada):

```
[M + dt*D0*K(z_k)] z_{k+1}
  = M*z_k + dt*input_rate*(control_load*u_k + forcing_load[k])
```

Em cada elemento com valores nodais a,b (incluindo as extremidades zero), a quadratura dá `c_e=1+β*(a²+a*b+b²)/3`. Se D contém as diferenças nodais por elemento, `K(z)=D.T*diag(c_e/h)*D`. O sistema é definido positivo para β≥0. NumPy, PyTorch e as restrições CasADi usam essa MESMA equação, com controle constante por célula durante `[t_k,t_{k+1})`. O caso β=0 recupera as matrizes Ad/Bd do simulador original.

O caso completo usa β=0,5, 24 células, T=2 s e dt=0,02 s. A escolha de dt é registrada no JSON; nenhuma comparação mistura malhas ou passos diferentes. A condição de contorno do potencial continua sendo Dirichlet zero.

## Rede, professor e treino

A branch MLP recebe somente os 23 coeficientes espaciais atuais do estado, sem tempo restante e sem referência. A trunk MLP recebe `(x/L,t_k/T)` com tempo ABSOLUTO do horizonte original. A configuração completa tem branch e trunk com três camadas ocultas de 128 neurônios e dimensão latente 128. O produto interno produz um controle por célula. O cache da trunk compartilha suas avaliações de coordenadas, preservando o grafo; a branch é reavaliada uma vez em CADA passo com o estado recém-simulado. Se houver limites, a ação aplicada é `limit*tanh(raw/limit)`.

Uma única referência é fixada no JSON pelos campos `problem.reference_*`. É a mesma em todos os casos de treino, validação, teste, IPOPT e checkpoints:

```
r(x,t) = 0.3*sin(pi*x/L) + 0.1*sin(2*pi*x/L)*sin(2*pi*t+0.4)
L = 0.1 m
```

O professor do pré-treino é SEMPRE IPOPT, inclusive para o benchmark linear. Os dados preservam os IDs e as condições iniciais separadas ANTES de extrair estados/tempos/ações. O primeiro teste é explícito, não uma amostra de treinamento: `z0(x)=0.8*sin(3*pi*x/L)`, com modo espacial 3, diferente dos modos 1 e 2 da referência. A amostragem dos outros casos reutiliza `operator_config.sample_problem`; somente os perfis iniciais são aproveitados, sem amostrar a referência.

Após o pré-treino MSE do campo de controle, o ajuste usa o custo original em rollouts COMPLETOS. Não há truncamento ou detach dos estados realimentados. O custo de etapa é avaliado em z_k, usa Q/R originais, `stage_multiplier*gamma**k` e o terminal é `gamma**N*stage_multiplier*terminal_weight/dt` vezes a penalidade de estado em T. Todo o caminho estado→branch→controle→simulador→novo estado participa do gradiente. O refinamento opcional L-BFGS usa a mesma loss por rollout, incluindo a regularização configurada.

## Coestado e estacionariedade

`stationarity` reconstrói p_N, p_k e g_k com autograd, usando cópias independentes dos argumentos de cada passo. `clone` preserva a conexão externa ao rollout; não é usado detach ao ativar a loss. Assim, o cálculo de D_z F e D_u F não inclui a derivada da política, mas a diferenciação EXTERNA da loss inclui a política e as derivadas de segunda ordem da dinâmica/custo.

Os custos ell_k e Phi já incluem os pesos discretos e descontos do custo TOTAL original. Portanto g é a derivada do custo em relação à sequência de controles tratada como independente, e não a derivada total de um controle pela política. Sem limites, o resíduo é g. Com limites, usa-se `(u-clamp(u-alpha*g,-limit,limit))/alpha`. alpha deve ser positivo.

```
L_total = mean(J_rollout) + stationarity_weight * mean(residual**2)
```

A média do resíduo inclui casos, passos e componentes de controle. O peso é 10 na configuração positiva. Com peso zero, o resíduo continua calculado e registrado, usando cópias destacadas somente para essa medição, sem custo de diferenciação de segunda ordem no treino. A seleção do checkpoint depende exclusivamente do menor custo médio de rollout na validação, em todas as fases.

## DAgger

`dagger.rounds` tem padrão zero na configuração completa. Quando positivo, cada estado visitado durante os rollouts selecionados de TREINO é rotulado por uma nova solução IPOPT em `[t_k,T]`, mantendo o relógio absoluto, a referência, o forçamento e o terminal. O primeiro campo de controle é agregado à MSE original; depois o treino supervisionado e o ajuste por rollout continuam. Os mesmos casos de validação são usados em todas as rodadas. `collection_cases`, quando fornecido, limita a coleta aos primeiros casos de treino; omitido, coleta todos. Nenhum estado de validação/teste é agregado. A configuração smoke executa uma rodada completa: 6 exemplos originais + 6 visitados = 12.

## Comandos

Execute na raiz do repositório. Neste ambiente, CUDA só está acessível FORA do sandbox; o processo deve ter acesso aos dispositivos NVIDIA. Os comandos abaixo não instalam pacotes nem alteram drivers.

```bash
# Gerar os dados IPOPT (CPU), ou deixar o comando train gerá-los automaticamente.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python magnetic_diffusion_feedback_nonlinear.py generate --config config_deeponet_nonlinear.json --output results_deeponet_nonlinear_full_v2

# Treinar com a regularização positiva do JSON, usando GPU.
python magnetic_diffusion_feedback_nonlinear.py train --config config_deeponet_nonlinear.json --output results_deeponet_nonlinear_full_v2 --device cuda:0

# Avaliar por recarga do checkpoint; gera exatamente um mapa de controle.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl-nonlinear python magnetic_diffusion_feedback_nonlinear.py evaluate --checkpoint results_deeponet_nonlinear_full_v2/best.pt --output results_deeponet_nonlinear_full_v2/evaluation --device cpu

# Sem regularização: mesmo custo, resíduo ainda registrado.
python magnetic_diffusion_feedback_nonlinear.py train --config config_deeponet_nonlinear.json --output results_deeponet_nonlinear_zero --device cuda:0 --stationarity-weight 0
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl-nonlinear python magnetic_diffusion_feedback_nonlinear.py evaluate --checkpoint results_deeponet_nonlinear_zero/best.pt --output results_deeponet_nonlinear_zero/evaluation --device cpu

# Refinamento opcional da MESMA loss por rollout completo.
python magnetic_diffusion_feedback_nonlinear.py refine --checkpoint results_deeponet_nonlinear_full_v2/best.pt --output results_deeponet_nonlinear_full_v2 --device cuda:0 --steps 500

# DAgger opcional, com IPOPT para cada estado visitado.
python magnetic_diffusion_feedback_nonlinear.py train --config config_deeponet_nonlinear.json --output results_deeponet_nonlinear_dagger --device cuda:0 --dagger-rounds 1

# Smoke CPU, com resíduo positivo e uma rodada DAgger.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl-nonlinear python magnetic_diffusion_feedback_nonlinear.py train --config config_deeponet_nonlinear_smoke.json --output results_deeponet_nonlinear_smoke --device cpu
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl-nonlinear python -m unittest test_nonlinear_feedback -v

# Relatório/curvas de treino; não cria mapas de outros testes.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl-nonlinear python report_nonlinear_feedback.py results_deeponet_nonlinear_full_v2
```

## Artefatos e verificações

`dataset.npz` contém as divisões/IDs, estados, controles e custos IPOPT. A assinatura impede reutilização com dinâmica/referência/divisão diferentes. `best.pt` guarda arquitetura, pesos, referência, T, dinâmica e fase selecionada. `runtime.json` registra dispositivo, GPU e versão CUDA. `training_metrics.json`/`progress.json` registram custo de validação e estacionariedade; `refinement_metrics.json` registra L-BFGS quando executado. `evaluation/metrics.json` contém custo da rede/IPOPT, gap e normas RMS/L2 do resíduo por caso, inclusive o resíduo do próprio IPOPT.

`evaluation/test_control_map.png` tem tempo horizontal, posição vertical e campos assinados. Os dois controles compartilham limites e uma barra comum, centrados em zero. A diferença tem barra própria. As bordas exatas de células/intervalos são usadas, sem interpolação. Os dois controladores partem da mesma condição inicial e seguem suas próprias trajetórias em malha fechada/otimizada. `evaluation/test_rollouts.npz` preserva estados, controles, referência, malha, tempos e resíduos.

Três testes CPU verificam: mapa/custo NumPy=PyTorch, limite linear=simulador/IPOPT preexistentes, IPOPT com início t>0, pré-treino/ajuste positivo/DAgger/carregamento/mapa, projeção de caixa e diferenciação externa da estacionariedade. A maior diferença entre g e diferenças finitas do custo independente foi 8,28e-11; g coincidiu com autograd direto. A derivada externa em um peso da branch foi -0,0001521097713, contra -0,0001521097710 por diferenças finitas.

A dinâmica não linear gera um NLP não convexo: IPOPT fornece uma referência numérica local convergida, sem certificado global. Seus resíduos e viabilidade são conferidos; não se afirma garantia de ótimo global.
