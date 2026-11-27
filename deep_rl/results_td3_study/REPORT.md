# TD3 no oscilador de Van der Pol

## Implementação e procedência

O ponto de entrada de treino dos checkpoints TD3 é `deep_rl/train_td3.py`, que reutiliza `VanDerPolControlado` de `train_ddpg.py` e o ator, o replay e a atualização Polyak de `ddpg_fun.py`. O avaliador `eval_controler.py` aponta para `td3_vdp.pt` e usa o ator online, com avaliação de 5 s em `[0,5, −0,5]`. O gerador `gerar_figuras_tcc.py` aponta para `td3_vdp_mu1_gamma09_seed10.pt`, também com janela padrão de 5 s, em `[1, 0]`. A tabela vem dos metadados serializados. Os cinco checkpoints e os resultados anteriores foram preservados.

| Checkpoint | μ | γ | Modo gravado | Seeds | Orçamento por seed |
|---|---:|---:|---|---|---:|
| `td3_vdp.pt` | 0,15 | 0,99 | Contínuo | 10 | 250.000 |
| `td3_vdp_mu1_gamma09_seed*.pt` | 1 | 0,9 | Finito legado | 10, 11 | 250.000 |
| `td3_vdp_mu1_gamma1_seed*.pt` | 1 | 1 | Finito legado | 10, 11 | 250.000 |

- As equações da planta são ẋ₁ = x₂ e ẋ₂ = μ(1 − x₁²)x₂ − x₁ + u. A planta usa RK4 em float32, com ação constante por passo de 0,01 s. Cada reset sorteia uniformemente em [−2, 2]². O agente limita o controle aplicado a [−4, 4].
- A recompensa é −Δt·[2(x₁² + x₂²) + u²], calculada com o estado anterior ao passo e a ação aplicada. O ator minimiza −Q₁, consistente com a maximização de recompensa e com a minimização de custo. Esses cinco atores calculam o controle total. O experimento separado em `nominal_control.py` aprende um resíduo e calcula a recompensa com a soma saturada do nominal com o resíduo. Seu `best.pt` foi escolhido pelo menor custo médio na validação e ficou na política nominal inicial. O nominal ficou fora da triagem model-free.
- O ator recebe (x₁, x₂), passa por camadas de 400 e 300 unidades com BatchNorm e produz uma ação limitada por tanh. Cada crítico recebe o mesmo estado e concatena a ação física depois da primeira camada de 400 unidades. Nenhuma das cinco políticas históricas recebe indicação temporal.
- Foram 500 episódios de 500 passos (5 s), 1.000 ações iniciais uniformes e 249.001 atualizações de críticos. Há um update por transição a partir da transição 1.000, em lotes de 64, com replay de até 10⁶ entradas. O OU gravado usa σ = 0,5, θ = 0,15, passo interno 1 por amostra e reset por episódio. O valor de 0,1 gravado para o ruído gaussiano é inativo no OU.
- As taxas Adam são 10⁻⁴ (ator) e 10⁻³ (críticos), com weight decay de 10⁻² nos críticos. A cada duas atualizações de críticos, há um update do ator e dos três alvos por Polyak (τ = 0,001). Os buffers flutuantes de BatchNorm também recebem Polyak, e os contadores são copiados. A suavização histórica do alvo usa gaussiano com σ = 0,8 em unidades físicas, recortado em ±2 antes da saturação da ação. O alvo usa o menor dos dois Qs. O script histórico salva o último checkpoint.
- O replay original tem um escalar `done` usado como máscara de término. No modo contínuo, os cortes de coleta deixam a máscara em zero. No finito legado, o último passo tem máscara um. Em ambos, o próximo estado inserido vem do integrador antes do reset.

## Diagnóstico dos checkpoints congelados

Avaliei sem ruído, com três recortes da mesma trajetória (5, 10 e 20 s). As dez condições iniciais incluem os dois pontos usados pelos scripts existentes, outros pontos do domínio, três perturbações pequenas e a origem. A taxa final é a média da densidade de custo no último quinto da janela. A norma final abaixo é o RMS no mesmo quinto, médio entre condições iniciais. Custos de estado e controle, médias e dispersão de estado no trecho final, norma no último ponto, saturação e falhas estão no CSV.

| μ | γ | Seed | Custo sem desconto 5 / 10 / 20 s | Custo descontado 20 s | Estado + controle aos 20 s | Norma final | Taxa final | u(0) |
|---:|---:|---:|---|---:|---|---:|---:|---:|
| 0,15 | 0,99 | 10 | 21,28 / 41,91 / 88,65 | 4,18 | 86,81 + 1,85 | 1,49 | 4,95 | +0,337 |
| 1 | 0,9 | 10 | 23,99 / 57,57 / 139,56 | 0,391 | 139,50 + 0,060 | 2,01 | 8,13 | +0,051 |
| 1 | 0,9 | 11 | 24,46 / 61,07 / 142,60 | 0,392 | 142,48 + 0,124 | 2,00 | 7,98 | −0,090 |
| 1 | 1 | 10 | 16,55 / 32,67 / 76,75 | 76,75 | 73,08 + 3,67 | 1,48 | 4,65 | −0,095 |
| 1 | 1 | 11 | 18,80 / 38,64 / 96,45 | 96,45 | 94,85 + 1,60 | 1,73 | 6,12 | −0,015 |

Não houve saturação pela tolerância de 10⁻⁵, falha numérica ou norma acima de 100. O estado cresce inicialmente a partir de perturbações pequenas e depois oscila com amplitude significativa. Por exemplo, partindo de zero no caso μ=1, γ=0,9, seed 10, o RMS final é 1,98 e a dispersão em torno do centro da própria janela é 1,76. Isso caracteriza oscilação persistente na janela, com mais evidência para essa leitura que para convergência lenta ou assentamento num equilíbrio deslocado. O controle inicial diferente de zero implica que a origem não é um equilíbrio da malha fechada nesses checkpoints. Um centro médio diferente de zero ao longo de 4 s pode refletir a fase da oscilação. O termo de estado domina a conta, e o maior custo em 20 s é coerente com a duração adicional sob custo instantâneo persistente. Para γ=0,9 a métrica descontada quase não vê esse trecho.

## Correção e desenho experimental

A tarefa de estabilização foi tratada como contínua e as fronteiras de coleta como truncamentos. A máscara armazenada no replay representa apenas `terminated`; um corte temporal mantém o bootstrap a partir do último estado real antes do reset. A planta não possui outra condição terminal física neste estudo. Transições não finitas abortam o treino. No modo `finite` corrigido, ator e críticos recebem o tempo restante normalizado, inclusive zero no próximo estado terminal, e o custo terminal adotado é zero. `legacy_finite` preserva as duas entradas e o corte histórico apenas para a reprodução. Os testes cobrem alvos normais, truncados e terminais, os estados armazenados no replay e o relógio finito. Também foi executado um treino curto no modo finito, com recarga e simulação do ator.

Os ensaios foram executados nas duas RTX 5090 com 20.000 transições por seed e 19.001 updates dos críticos. Esse orçamento é 8% do original. A comparação T, 2T, 4T manteve 0,01 s, 40, 20 e 10 blocos de coleta, respectivamente, com as mesmas janelas de validação. Mudar o comprimento dos blocos também muda a frequência de resets e, portanto, a cobertura da distribuição de coleta. Cada alteração de γ corresponde a treinar outra política. A escala de e-folding −Δt/ln γ é 0,0949 s para 0,9, 0,9950 s para 0,99, 1,9950 s para 0,995 e 9,9950 s para 0,999. Para γ=1, ela é infinita.

A validação usa seis condições fixas, com avaliações determinísticas de 20 s a cada 5.000 transições. O melhor checkpoint minimiza, primeiro, o número de falhas e depois a soma do custo médio sem desconto e quatro segundos à taxa de custo do trecho final. A avaliação final usa outros 11 estados iniciais, incluindo a origem como caso fixo em ambos os conjuntos. A seleção usa só a validação. Foram usados os mesmos pontos de avaliação por seed e por configuração. Falhas de rollout recebem custo e métricas de cauda infinitos, ainda que ocorram cedo. Os desvios padrão na avaliação final são calculados sobre as médias por seed. Custos descontados de γ diferentes são informados para diagnóstico. A comparação de desempenho usa o custo comum sem desconto.

## Resultados da triagem

A tabela usa o melhor checkpoint da seed comum 10. Os custos correspondem à validação de 20 s. Exceto quando indicado, as variantes preservam os hiperparâmetros originais.

| Ensaio | Alteração e referência imediata | Transições do checkpoint | Custo | Taxa final | Escore |
|---|---|---:|---:|---:|---:|
| `legacy` | Reprodução dos parâmetros de γ=0,9, com orçamento reduzido | 15.000 | 137,47 | 8,00 | 169,46 |
| `legacy_g1` | Reprodução dos parâmetros de γ=1, com orçamento reduzido | 20.000 | 142,24 | 7,09 | 170,61 |
| `continuous` | Preserva bootstrap em relação a `legacy` | 5.000 | 139,54 | 8,00 | 171,53 |
| `2T` | Blocos de 10 s em relação a `continuous` | 5.000 | 125,49 | 7,73 | 156,40 |
| `4T` | Blocos de 20 s em relação a `continuous` | 5.000 | 136,42 | 7,96 | 168,27 |
| `g0995` | γ=0,995 em relação a `continuous` | 5.000 | 141,15 | 8,03 | 173,25 |
| `g0999` | γ=0,999 em relação a `continuous` | 15.000 | 141,59 | 7,09 | 169,94 |
| `g1` | γ=1 em relação a `continuous` | 5.000 | 141,67 | 8,09 | 174,02 |
| `g1_local_noise` | Suavização atenuada por min(‖x′‖/0,3, 1) em relação a `g1` | 15.000 | 143,73 | 7,09 | 172,10 |
| `g1_quiet` | Suavização desativada em relação a `g1` | 10.000 | 141,56 | 7,55 | 171,76 |
| `near` | 25% de probabilidade de reset em [−0,15, 0,15]² sobre `g1_quiet` | 15.000 | 133,05 | 8,07 | 165,32 |
| `decay` | OU decresce linearmente até 20% da amplitude sobre `g1_quiet` | 5.000 | 140,16 | 8,01 | 172,18 |
| `origin` | Multiplica a ação por min(‖x‖/0,1, 1) sobre `g1_quiet` | 10.000 | 120,69 | 6,40 | 146,29 |
| `rescale` | Recompensa no replay ×10 sobre `g1_quiet` | 20.000 | 121,81 | 6,98 | 149,74 |
| `faster_target` | τ=0,005 sobre `g1_quiet` | 20.000 | 116,42 | 6,39 | 141,97 |
| `no_wd` | Weight decay dos críticos de 0,01 para zero sobre `g1_quiet` | 10.000 | 95,84 | 6,65 | 122,45 |
| `no_wd_standard` | Reativa suavização padrão em `no_wd` | 5.000 | 112,89 | 6,73 | 139,81 |
| `no_wd_g0995` | γ=0,995 sobre `no_wd` | 10.000 | 98,53 | 6,39 | 124,11 |
| `no_wd_fast` | τ=0,005 sobre `no_wd` | 15.000 | 93,93 | 5,02 | 114,02 |
| `no_wd_origin` | Atenuação por norma e u(0)=0 sobre `no_wd` | 10.000 | 89,33 | 5,54 | 111,50 |

- **Truncamento e horizonte.** A correção torna o alvo do problema contínuo consistente, mas seu efeito isolado no controle foi pequeno. Com o orçamento fixo, 2T teve o melhor custo a 20 s na seed comum entre T, 2T e 4T (120,24 contra 140,11 e 132,60 no teste). A taxa final foi 7,97, comparada a 8,18 e 8,22. Aos 40 e 80 s, 4T ainda tem taxa próxima de 8,2. Esse resultado aponta para persistência da oscilação e não justificou adotar blocos mais longos como padrão.
- **Desconto e suavização.** Com os críticos originais, aumentar γ não melhorou claramente o escore. Com weight decay zero e suavização desligada, γ=0,995 e γ=1 ficaram próximos na seed comum. Retirar a suavização teve efeito modesto com weight decay original. Com weight decay zero, reativá-la piorou o escore em 17,36 na seed comum. Essa comparação tem uma seed. As duas variantes de ruído alteram a suavização padrão do TD3. Na origem com ação determinística zero, o gaussiano recortado gera uma ação de avaliação de Q com termo de esforço esperado positivo (cerca de 0,63 por unidade de tempo). É plausível que ruído persistente dificulte um valor acumulado finito em γ=1. Essa conta descreve a ação usada no alvo. A transição no replay continua sendo a da ação de coleta, e o experimento não identifica a divergência do valor infinito nem separa todos os efeitos da suavização.
- **Origem e exploração.** Resets pequenos reduziram o custo na validação, com taxa final ainda próxima de 8. Reduzir OU não trouxe ganho. O fator aplicado à ação mantém a saturação física e garante u(0)=0 por construção, sem acrescentar um controlador nominal. Em `no_wd_origin` e `no_wd`, os pesos e buffers do ator da seed 10 no checkpoint de 10.000 transições são idênticos. O ganho observado nessa comparação inclui o efeito da transformação local durante a avaliação. As trajetórias a partir de perturbações pequenas ainda oscilam.
- **Críticos.** O custo por amostra já inclui 0,01 s. O critic recebe a ação física e normaliza o estado com BatchNorm. A hipótese de regularização excessiva ou propagação lenta foi testada alterando separadamente a escala de recompensa, o weight decay e a velocidade do alvo, com tamanho de rede fixo. Na seed 10, `g1_quiet` terminou com Q₁ médio −0,75, alvo absoluto máximo de 0,93, erro TD absoluto médio de 0,037 e gradiente de Q₁ de 0,015 na última amostra diagnóstica. Para `no_wd`, as últimas medições são −0,60, 1,52, 0,019 e 0,088. Para `rescale`, são −2,29, 5,09, 0,128 e 0,58, em unidades de recompensa alteradas. Para `no_wd_fast`, os mesmos números são −2,79, 5,51, 0,044 e 0,44 (arredondados, veja o CSV). A maior amplitude do Q acompanhou o alvo mais rápido, com sensibilidade elevada entre seeds. Não se observou explosão numérica na triagem. Taxa menor do ator e `policy_delay=4` ficaram fora da execução. Foram mantidos os valores históricos. Os registros da primeira bateria amostraram updates sem etapa do ator. As baterias seguintes deslocaram a amostragem para registrar também a norma de gradiente do ator. As losses são diagnósticos, e a seleção usa controle em simulação.

## Avaliação final em condições separadas

A configuração recomendada, `no_wd_origin`, venceu na seed de triagem e foi a mais consistente entre as duas finalistas com escores próximos. Na validação de três seeds, o escore foi 118,73 ± 7,43, com pior seed 126,33. A variante com alvo mais rápido teve menor média, 117,35 ± 35,70, com pior seed 154,59. A recomendação prioriza o pior resultado, menor dispersão e equilíbrio na origem. A avaliação abaixo usa 11 estados e três seeds por configuração.

| Configuração | Custo sem desconto 20 s | Norma no trecho final | Taxa de custo final | Seeds com falha |
|---|---:|---:|---:|---:|
| Legado γ=0,9 | 136,27 ± 2,66 | 2,025 ± 0,012 | 8,211 ± 0,093 | 0/3 |
| Legado γ=1 | 136,35 ± 4,72 | 1,982 ± 0,091 | 7,927 ± 0,620 | 0/3 |
| Sem weight decay, alvo sem ruído | 109,19 ± 13,96 | 1,774 ± 0,019 | 6,564 ± 0,197 | 0/3 |
| Recomendado, com u(0)=0 | 99,76 ± 11,55 | 1,613 ± 0,035 | 5,978 ± 0,150 | 0/3 |
| Sem weight decay, alvo sem ruído e τ=0,005 | 95,85 ± 28,28 | 1,605 ± 0,242 | 5,550 ± 1,435 | 0/3 |

A redução de custo do recomendado frente à reprodução γ=0,9 foi de 26,8% aos 20 s e ocorreu nas três seeds. Nos seis pontos de domínio mais afastados, o custo sem desconto caiu de 160,45 para 131,31 (18,2%). Nas quatro perturbações pequenas, caiu de 107,31 para 77,36, com desvio padrão de 35,13 no recomendado. Na origem exata, o custo médio caiu de 107,05 para zero e u(0)=0 nas três seeds. Não houve saturação ou falhas nesses ensaios. A taxa final de 5,98 segue alta e a norma final de 1,61 evidencia que a estabilização geral permanece incompleta. A versão com alvo mais rápido atingiu o menor custo médio no teste, mas com custos individuais de 94,51, 124,77 e 68,26 e com saída não nula na origem.

A comparação inclui os históricos congelados nos mesmos 11 estados. Para μ=1, γ=0,9, as duas seeds históricas tiveram custos de 136,97 e 139,73 aos 20 s. Para μ=1, γ=1, as históricas de orçamento integral atingiram 72,58 e 89,80, abaixo dos 99,76 do recomendado de orçamento reduzido. O checkpoint com μ=0,15 pertence a outra planta e obteve 93,83. O estudo de retreino se concentrou nos checkpoints recentes com μ=1. Assim, o ganho confirmado é frente às reproduções de mesmo orçamento. O desempenho do modo contínuo proposto com 250 mil transições, a estabilidade para horizontes indefinidos e a hipótese sobre a finitude de Q com γ=1 permanecem em aberto. Simulações finitas e a propriedade u(0)=0 não constituem um certificado de estabilidade local ou global.

## Reprodução

Execute da raiz do repositório, com PyTorch CUDA e acesso aos dispositivos NVIDIA. Estes comandos criam execuções identificadas por `_repro` em um destino novo. O launcher aceita `GPU:configuração:seed:configuração-base:destino`.

```bash
(cd deep_rl && OMP_NUM_THREADS=1 python -m unittest -v test_td3_termination)

bash deep_rl/run_td3_study.sh 20000 \
  0:legacy:10::legacy_repro 1:legacy:11::legacy_repro 0:legacy:12::legacy_repro \
  1:legacy_g1:10::legacy_g1_repro 0:legacy_g1:11::legacy_g1_repro 1:legacy_g1:12::legacy_g1_repro

bash deep_rl/run_td3_study.sh 20000 \
  0:no_wd_origin:10:g1_quiet:no_wd_origin_repro \
  0:no_wd_origin:11:g1_quiet:no_wd_origin_repro \
  1:no_wd_origin:12:g1_quiet:no_wd_origin_repro

python deep_rl/td3_study.py evaluate \
  deep_rl/results_td3_study/no_wd_origin_repro/10/best.pt \
  deep_rl/results_td3_study/evaluacao_repro_seed10

python deep_rl/plot_td3_study.py legacy_repro no_wd_origin_repro \
  --also legacy_g1_repro --evaluate --output deep_rl/results_td3_study/comparacao_repro
```

O comando abaixo reavalia os checkpoints entregues e gera as tabelas e gráficos.

```bash
python deep_rl/plot_td3_study.py legacy no_wd_origin \
  --also legacy_g1 --also no_wd --also no_wd_fast \
  --also continuous --also 2T --also 4T --evaluate
```

- [CSV da triagem](comparison/experiments.csv), [resumo final](comparison/holdout_summary.csv), [resumo por grupo de estados](comparison/holdout_by_initial_group.csv) e [métricas por trajetória](comparison/holdout_trajectories.csv).
- [Diagnóstico histórico](comparison/historical_trajectories.csv) e [históricos no conjunto final](comparison/historical_holdout_trajectories.csv).
- [Séries temporais da comparação](comparison/comparacao_dominio_tempo.png), [retrato de fase](comparison/comparacao_dominio_fase.png), [séries partindo da origem](comparison/comparacao_origem_tempo.png), [validação](comparison/validacao.png) e [críticos](comparison/criticos.png).
- Cada rodada guarda `run.json`, `validation.csv`, `critics.csv`, `best.pt` e `last.pt`. Os `trace.npz` das avaliações incluem estados até o último passo e as ações aplicadas. Os metadados de avaliação registram a grade inicial e o caminho do checkpoint.
