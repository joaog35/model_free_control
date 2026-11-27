# TD3 para Van der Pol e a referência ótima numérica

## Configuração e desenho

A referência é a configuração C da rodada completa. O código lê as configurações e os metadados de `deep_rl/results_td3_full/full_C/{10,11,12}/last.pt`. O ambiente tem μ=1, Δt=0,01 s, RK4 com ação mantida durante o passo e custo Δt·[2(x₁²+x₂²)+u²]. O controle total é limitado a ±4. O desconto é 1. Os 500 blocos de 500 transições terminam por truncamento com bootstrap. Cada execução faz 249.001 atualizações de críticos, com minibatch de 64, capacidade de replay 10⁶, mil passos iniciais uniformes e exploração OU (θ=0,15, σ=0,5). A suavização do alvo e o weight decay dos críticos são zero. A taxa base do ator é 10⁻⁴, a dos críticos é 10⁻³, o atraso é 2 e τ=0,001. Os três BatchNorm do ator operam com estatísticas fixas e parâmetros afins treináveis.

A referência foi repetida para oferecer as mesmas oportunidades de seleção a cada 10 mil transições no calendário comum de 80 s. Os checkpoints originais C foram reutilizados no diagnóstico, incluindo os estáveis das seeds 11 e 12 e os instáveis. A variante `fixed` substitui os BatchNorm de ambos os críticos por identidades e escala internamente estados por 2 e ações por 4, sem clipping. As camadas lineares e suas larguras foram preservadas. É uma alteração conjunta de normalização e arquitetura de normalização. O replay mantém estados e ações físicos.

As ablações usam a base escolhida na primeira etapa. Cada uma muda um fator. `slow` usa taxa do ator de 3×10⁻⁵. `delay` atualiza o ator e os alvos a cada quatro atualizações dos críticos, mantendo o mesmo τ por atualização. `near` escolhe exatamente 125 dos 500 episódios para resets com ângulo uniforme e raio log-uniforme entre 0,001 e 0,15. Os demais resets e o OU preservam a configuração de base. `odd` usa 4·tanh[(h(x)−h(−x))/2], com pesos compartilhados e gradiente nos dois termos. Usa a mesma normalização fixa do ator e a mesma correção numérica de zero já usada pela centragem. O ator ímpar entra na coleta, no alvo, na loss e na execução, com configuração persistida no checkpoint.

A validação usa seed própria 65109, com oito estados de domínio e 12 perturbações divididas igualmente entre raios 0,1, 0,01 e 0,001. O teste usa seed 72841, 14 estados de domínio e 24 perturbações. Em cada conjunto a origem é um diagnóstico separado. Os estados de domínio foram sorteados em [−2,2]² com norma inicial ≥ 0,5. O escore de validação soma o custo de 80 s e quatro vezes a taxa de custo final, com peso igual para domínio e perturbações. Cada execução grava `best.pt`, `last.pt` e, quando a validação encontra um candidato estável pelo raio espectral e sem falhas, `stable.pt`. Uma falha mantém custo infinito. A seleção da base e das confirmações usa as curvas de validação. Os testes de desempenho reportam separadamente as seeds presentes. Uma seed de treino corresponde a um dado independente para o cálculo de dispersão.

A cobertura usa todas as transições coletadas e os minibatches reais de atualização em intervalos de mil transições. A fração amostrada no replay é uma estimativa por subamostragem temporal. As tabelas de resets guardam as coordenadas físicas iniciais. A análise de cobertura compara a ocupação por raio, e a preservação da distribuição de resets fora da mistura não assegura ocupação igual em toda a planta.

## Diagnóstico dos críticos

Os críticos online usam BatchNorm em modo treino na regressão de Bellman. A loss do ator passa pelo Q₁ online temporariamente em modo de avaliação, com pesos de Q₁ congelados e gradiente passando pela ação. Os dois críticos alvo e o ator alvo fazem inferência em modo de avaliação. A simulação usa apenas o ator congelado. Estatísticas dos alvos são atualizadas por Polyak.

Para medir dependência de contexto foram usadas cópias descartáveis, dois pares fixos de estado e ação por checkpoint e doze lotes sintéticos por par. A amplitude observada em modo treino descreve a regressão de Bellman. O ator consulta o crítico em outro modo. O replay original não estava entre os artefatos. A ordenação usa seis estados, 17 ações equiespaçadas e a ação do ator. Após o primeiro passo roda-se a política gravada por 20 ou 80 s. Calculam-se Spearman entre Q e o negativo do custo, excesso de custo da ação que maximiza Q sobre o melhor ponto da grade e concordância de sinal do gradiente. As diferenças finitas variam a ação em 0,001, 0,01 e 0,05 e discriminam derivadas abaixo das tolerâncias 10⁻⁶ e 10⁻⁴. Esse desenho testa uma decisão seguida da política vigente. Uma cauda de custo positivo evidencia a limitação da aproximação por janela finita.

## Referência numérica

O projeto já tinha `std_rl/van_der_pol_aux.py::solve_vdp_chebyshev`. Seu problema pseudoespectral não impõe ±4 e usa quadratura e dinâmica diferentes do integrador de avaliação. Usei sua trajetória de 20 s como uma das inicializações, junto com o LQR do modelo linearizado. As duas foram refinadas por L-BFGS-B sobre o custo discreto, com o mesmo RK4, passo, pesos e limite do TD3. O controle a cada passo é parametrizado como 4·tanh(vₖ−Kxₖ/4) para manter o rollout numericamente condicionado. O vetor residual v é otimizado para cada condição inicial e horizonte. A realimentação neste solucionador serve à referência numérica e ficou fora dos treinos.

São três condições do domínio e uma de cada raio, definidas por índices fixos do teste, com soluções independentes a 20 e 80 s que são reutilizadas para todos os atores. O adjunto discreto usa diferenças centrais nas derivadas do passo e foi conferido por uma derivada direcional do custo. O custo exibido é recalculado com `VanDerPolControlado` em float32. A precisão é aferida pelo gradiente residual, concordância entre duas inicializações, diferença entre objetivo float64 e simulação float32 e convergência reportada pelo otimizador. Os 24 refinamentos (dois por caso e janela) retornaram sucesso, com diferença máxima de 1,69×10⁻⁶ entre custos das inicializações, 5,07×10⁻⁶ entre reavaliação float32 e objetivo float64 e 2,15×10⁻⁹ no teste direcional do adjunto. Essas soluções são referências numéricas locais. A diferença relativa é registrada para custos de referência ≥10⁻⁴. A separação transiente/cauda usa os primeiros 80% e os últimos 20% da janela.

## Reprodução

Os comandos abaixo são executados da raiz. Os treinos usam duas RTX 5090 e um processo por GPU. Os diagnósticos e a referência numérica usam CPU.

```bash
(cd deep_rl && OMP_NUM_THREADS=1 python -m unittest -v test_td3_termination test_td3_centering test_td3_optimality)
bash deep_rl/run_td3_optimality.sh 0:reference:10,0:reference:11,0:reference:12 1:fixed:10,1:fixed:11,1:fixed:12
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 python deep_rl/diagnose_td3_optimality.py --historical
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 python deep_rl/solve_td3_reference.py
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 python deep_rl/analyze_td3_optimality.py base
```

A segunda fase e as confirmações estão registradas no relatório a partir dos resultados da validação. Use um novo destino nos treinos individuais com `python deep_rl/td3_optimality.py <variante> <seed> --base <base> --output <caminho>`. Os lançamentos em lote recusam sobrepor logs já existentes.

O launcher aceita `bash deep_rl/run_td3_optimality.sh --continue` para escolher a base e encadear a triagem, as confirmações e a avaliação a partir da primeira bateria. Uma correção de serialização converteu escalares NumPy de metadados da primeira bateria para tipos nativos aceitos pelo carregador weights-only. Essa conversão preservou os tensores e o calendário de treino. As tabelas dos resultados podem ser reconstruídas com `python deep_rl/analyze_td3_optimality.py evaluate` e o relatório com `python deep_rl/report_td3_optimality.py`.

## Execuções e seleção

A base da etapa 2 foi **fixed**, com o menor escore médio de validação entre as três seeds. As ablações **slow e delay** foram escolhidas para confirmação pelo escore da seed 10.

| Conf. | Seed | Escore best | Escore last | Variação last−best | Estáveis / 25 | ρ best | ρ last |
|---|---:|---:|---:|---:|---:|---:|---:|
| reference | 10 | 152,50 | 202,71 | 50,21 | 4 | 0,9998965 | 1,0019578 |
| reference | 11 | 15,38 | 15,38 | 0,00 | 2 | 0,9981081 | 0,9981081 |
| reference | 12 | 343,17 | 360,07 | 16,90 | 3 | 0,9998502 | 0,9975645 |
| fixed | 10 | 7,48 | 46,54 | 39,06 | 14 | 0,9968384 | 0,9976073 |
| fixed | 11 | 6,59 | 18,74 | 12,14 | 13 | 0,9982364 | 0,9991445 |
| fixed | 12 | 6,68 | 6,68 | 0,00 | 9 | 0,9990907 | 0,9990907 |
| slow | 10 | 5,77 | 5,77 | 0,00 | 16 | 0,9947631 | 0,9947631 |
| slow | 11 | 5,61 | 5,98 | 0,37 | 16 | 0,9977952 | 0,9990176 |
| slow | 12 | 6,19 | 6,26 | 0,07 | 11 | 0,9981480 | 0,9991878 |
| delay | 10 | 7,56 | 7,56 | 0,00 | 10 | 0,9946576 | 0,9946576 |
| delay | 11 | 7,34 | 7,34 | 0,00 | 3 | 0,9992950 | 0,9992950 |
| delay | 12 | 5,74 | 5,74 | 0,00 | 8 | 0,9899429 | 0,9899429 |
| near | 10 | 10,42 | 30,67 | 20,25 | 11 | 0,9938679 | 0,9880751 |
| odd | 10 | 20,32 | 76,50 | 56,17 | 1 | 1,0064950 | 1,0056790 |

## Críticos e decisão de uma ação

As medianas de Spearman, excesso de custo e sensibilidades agregam os seis estados por seed disponível. A coluna de concordância usa passo 0,01 e tolerância 10⁻⁴. Os arquivos detalham os outros passos, Q₂ e o menor crítico alvo.

| Conf. | Checkpoint | Janela (s) | Seeds | Spearman | Excesso da ação de Q₁ | Excesso da ação do ator | Sinal concordante | Amplitude Q₁ em treino | Inversões de sinal / casos |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| historical | best | 20 | 3 | 0,906 | 0,02103 | 0,00698 | 11/16 | 2,69000 | 5/6 |
| historical | best | 80 | 3 | 0,869 | 0,02056 | 0,01331 | 12/17 | 2,69000 | 5/6 |
| historical | last | 20 | 3 | 0,755 | 0,03944 | 0,01776 | 7/16 | 2,62837 | 5/6 |
| historical | last | 80 | 3 | 0,751 | 0,04202 | 0,02020 | 6/16 | 2,62837 | 5/6 |
| reference | best | 20 | 3 | 0,672 | 0,04445 | 0,00694 | 5/15 | 2,38867 | 5/6 |
| reference | best | 80 | 3 | 0,664 | 0,06552 | 0,00489 | 5/15 | 2,38867 | 5/6 |
| reference | last | 20 | 3 | 0,755 | 0,03944 | 0,01776 | 7/16 | 2,62837 | 5/6 |
| reference | last | 80 | 3 | 0,751 | 0,04202 | 0,02020 | 6/16 | 2,62837 | 5/6 |
| fixed | best | 20 | 3 | 0,967 | 0,00252 | 0,00247 | 3/14 | 0,00000 | 0/6 |
| fixed | best | 80 | 3 | 0,975 | 0,00102 | 0,00102 | 3/14 | 0,00000 | 0/6 |
| fixed | last | 20 | 3 | 0,935 | 0,00373 | 0,00373 | 3/15 | 0,00000 | 0/6 |
| fixed | last | 80 | 3 | 0,935 | 0,00373 | 0,00373 | 3/15 | 0,00000 | 0/6 |
| slow | best | 20 | 3 | 0,979 | 0,00121 | 0,00000 | 5/15 | 0,00000 | 0/6 |
| slow | best | 80 | 3 | 0,979 | 0,00121 | 0,00000 | 5/15 | 0,00000 | 0/6 |
| slow | last | 20 | 3 | 0,979 | 0,00176 | 0,00017 | 4/15 | 0,00000 | 0/6 |
| slow | last | 80 | 3 | 0,979 | 0,00176 | 0,00018 | 4/15 | 0,00000 | 0/6 |
| delay | best | 20 | 3 | 0,977 | 0,00247 | 0,00079 | 5/13 | 0,00000 | 0/6 |
| delay | best | 80 | 3 | 0,977 | 0,00247 | 0,00087 | 5/13 | 0,00000 | 0/6 |
| delay | last | 20 | 3 | 0,977 | 0,00247 | 0,00079 | 5/13 | 0,00000 | 0/6 |
| delay | last | 80 | 3 | 0,977 | 0,00247 | 0,00087 | 5/13 | 0,00000 | 0/6 |
| near | best | 20 | 1 | 0,879 | 0,00303 | 0,00220 | 0/4 | 0,00000 | 0/2 |
| near | best | 80 | 1 | 0,879 | 0,00303 | 0,00220 | 0/4 | 0,00000 | 0/2 |
| near | last | 20 | 1 | 0,909 | 0,00274 | 0,00176 | 3/5 | 0,00000 | 0/2 |
| near | last | 80 | 1 | 0,909 | 0,00274 | 0,00176 | 3/5 | 0,00000 | 0/2 |
| odd | best | 20 | 1 | 0,832 | 0,03673 | 0,01963 | 2/5 | 0,00000 | 0/2 |
| odd | best | 80 | 1 | 0,832 | 0,03660 | 0,01955 | 2/5 | 0,00000 | 0/2 |
| odd | last | 20 | 1 | 0,944 | 0,04390 | 0,02000 | 2/5 | 0,00000 | 0/2 |
| odd | last | 80 | 1 | 0,944 | 0,04390 | 0,02000 | 2/5 | 0,00000 | 0/2 |

## Teste a 80 s e diferença para a referência numérica

Nas colunas de teste geral, as médias e desvios padrão são entre seeds. O gap usa os três casos numéricos do domínio e os três casos de perturbação separadamente. A parcela de cauda usa os últimos 16 s, nos mesmos três casos do domínio. A coluna de seeds inclui apenas o checkpoint indicado.

| Conf. | Checkpoint | Seeds | Custo domínio | Custo perturbações | Gap domínio | Gap perturbações | Cauda do TD3 no domínio | Falhas |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| reference | best | 3 | 320,31 ± 311,99 | 0,3737 ± 0,3960 | 312,33 ± 312,07 | 0,2737 ± 0,4204 | 61,60 ± 65,17 | 0 |
| reference | stable | 3 | 320,31 ± 311,99 | 0,3737 ± 0,3960 | 312,33 ± 312,07 | 0,2737 ± 0,4204 | 61,60 ± 65,17 | 0 |
| reference | last | 3 | 315,71 ± 333,20 | 46,4671 ± 80,2496 | 306,66 ± 334,07 | 46,8915 ± 81,1860 | 60,99 ± 69,90 | 0 |
| fixed | best | 3 | 11,66 ± 1,07 | 0,2497 ± 0,3154 | 3,93 ± 0,83 | 0,2652 ± 0,3805 | 0,00 ± 0,00 | 0 |
| fixed | stable | 3 | 11,66 ± 1,07 | 0,2497 ± 0,3154 | 3,93 ± 0,83 | 0,2652 ± 0,3805 | 0,00 ± 0,00 | 0 |
| fixed | last | 3 | 33,71 ± 25,06 | 13,2841 ± 17,1190 | 26,92 ± 24,45 | 14,4585 ± 18,3329 | 5,42 ± 5,52 | 0 |
| slow | best | 3 | 9,43 ± 0,74 | 0,0245 ± 0,0081 | 1,85 ± 0,98 | 0,0095 ± 0,0125 | 0,00 ± 0,00 | 0 |
| slow | stable | 3 | 9,43 ± 0,74 | 0,0245 ± 0,0081 | 1,85 ± 0,98 | 0,0095 ± 0,0125 | 0,00 ± 0,00 | 0 |
| slow | last | 3 | 9,64 ± 0,50 | 0,0280 ± 0,0115 | 2,25 ± 0,82 | 0,0134 ± 0,0159 | 0,00 ± 0,00 | 0 |
| delay | best | 3 | 11,28 ± 1,90 | 0,0399 ± 0,0223 | 3,56 ± 1,88 | 0,0307 ± 0,0260 | 0,00 ± 0,00 | 0 |
| delay | stable | 3 | 11,28 ± 1,90 | 0,0399 ± 0,0223 | 3,56 ± 1,88 | 0,0307 ± 0,0260 | 0,00 ± 0,00 | 0 |
| delay | last | 3 | 11,28 ± 1,90 | 0,0399 ± 0,0223 | 3,56 ± 1,88 | 0,0307 ± 0,0260 | 0,00 ± 0,00 | 0 |
| near | best | 1 | 15,94 | 2,8745 | 8,59 | 1,4414 | 0,00 | 0 |
| near | stable | 1 | 15,94 | 2,8745 | 8,59 | 1,4414 | 0,00 | 0 |
| near | last | 1 | 38,85 | 14,0611 | 31,44 | 10,3447 | 6,30 | 0 |
| odd | best | 1 | 22,93 | 14,0703 | 14,81 | 13,9905 | 3,03 | 0 |
| odd | stable | 1 | 134,42 | 0,2769 | 127,22 | 0,2002 | 24,74 | 0 |
| odd | last | 1 | 77,88 | 64,4147 | 69,86 | 64,7407 | 14,45 | 0 |

## Cobertura das transições

As bins abaixo usam raio 0,15 para separar a vizinhança. As frações são médias entre as seeds disponíveis em cada execução.

| Conf. | Seeds | Resets da mistura | Visitados com ‖x‖<0,15 | Amostrados com ‖x‖<0,15 | Visitados com ‖x‖≥0,5 |
|---|---:|---:|---:|---:|---:|
| reference | 3 | 0,00% | 0,29% | 0,22% | 97,45% |
| fixed | 3 | 0,00% | 1,78% | 0,88% | 81,89% |
| slow | 3 | 0,00% | 4,97% | 1,80% | 72,71% |
| delay | 3 | 0,00% | 0,84% | 0,41% | 92,09% |
| near | 1 | 25,00% | 6,28% | 4,15% | 65,29% |
| odd | 1 | 0,00% | 2,73% | 1,46% | 73,33% |

## Arquivos

- [Resumo de treino por seed](run_summary.csv), [seleção da base](base_selection.json) e [seleção de confirmações](confirmation_selection.json).
- [Rankings e gradientes dos críticos](diagnostics/summary.csv), com CSVs detalhados por checkpoint.
- [Estabilidade](evaluation/stability.csv), [métricas por trajetória](evaluation/trajectories.csv), [métricas por seed e grupo](evaluation/groups.csv) e [resumo](evaluation/summary.csv).
- [Diferenças para a referência](evaluation/optimality_gaps.csv), [diferença por seed](evaluation/optimality_by_seed.csv), [soluções numéricas](numerical/reference.csv) e [convergência por inicialização](numerical/solver_starts.csv).
- [Curvas de validação](plots/validacao.png), [críticos](plots/criticos.png), [cobertura](plots/cobertura.png) e trajetórias dos casos [0](plots/referencia_caso_0.png), [6](plots/referencia_caso_6.png), [12](plots/referencia_caso_12.png), [14](plots/referencia_caso_14.png), [22](plots/referencia_caso_22.png) e [30](plots/referencia_caso_30.png).

## Conclusões

Foram concluídos **14 treinos de 250.000 transições** nas duas RTX 5090. A referência C repetida produziu pesos e buffers finais idênticos aos artefatos históricos nas seis redes e nas três seeds. As oito verificações automatizadas passaram. Nenhuma trajetória do teste final falhou. Os resultados anteriores foram preservados.

### O crítico melhora a escolha de ações, mas ainda erra a direção local

Nos melhores checkpoints, a mediana de Spearman de Q₁ a 80 s passou de **0,664 para 0,975** com escalas fixas e retirada de BatchNorm. O excesso mediano de custo da ação que maximiza Q₁ caiu de **0,06552 para 0,00102**. Nos lotes sintéticos de treino dos melhores checkpoints da referência, trocar os outros elementos inverteu o sinal do gradiente em cinco dos seis pares fixos. A amplitude mediana de Q₁ foi 2,389. Na variante de escala fixa, a amplitude medida e as inversões caíram a zero. Em modo de avaliação o par fixo já era independente do lote nos críticos históricos.

O ganho na ordenação da grade não se estendeu automaticamente às inclinações perto da ação do ator. Com passo 0,01 e tolerância 10⁻⁴, a 80 s houve concordância de sinal em 5/15 casos informativos na referência, 3/14 em `fixed`, 5/15 em `slow` e 5/13 em `delay`. O ator `slow` escolheu ações próximas à melhor ação da grade no diagnóstico, com excesso mediano de custo de 2,85×10⁻⁶. Isso descreve as ações aplicadas sob as respectivas políticas congeladas. A regressão, a sensibilidade ao lote e as políticas subsequentes mudaram entre variantes. O experimento identifica o efeito da combinação de remover BatchNorm e fixar escalas, sem separar os dois componentes. A grade avalia uma decisão inicial. A cauda positiva em vários rollouts históricos impede interpretar seu custo de 80 s como retorno exato sem desconto.

### A menor taxa do ator reduziu o gap nas três seeds

Nos três casos do domínio com referência numérica, o custo médio de referência foi **11,03** a 80 s. Pelos melhores checkpoints de cada seed, a configuração C custou **323,37**, os críticos de escala fixa **14,97**, e a escala fixa com menor taxa do ator **12,88**. O gap caiu de **312,33 para 3,93** na primeira alteração e para **1,85** com a menor taxa. Este último custo ficou 16,8% acima da referência numérica. Os gaps pareados por seed de `slow` foram 1,46, 1,12 e 2,97, frente a 4,87, 3,28 e 3,65 da base, respectivamente.

A degradação do escore entre o melhor e o último checkpoint na base foi 39,06, 12,14 e 0. Com a menor taxa, ficou em 0, 0,37 e 0,07. Houve 43 snapshots localmente estáveis e sem falha entre 75 validações, contra 36 na base. Os melhores e os últimos checkpoints foram localmente estáveis nas três seeds de `slow`. Para ambos, todos os **42 testes de domínio e 72 testes de perturbação** mantiveram norma ≤10⁻³ no último quinto de 80 s.

`delay` eliminou a degradação medida pelo escore, com `best.pt` e `last.pt` nas mesmas transições em todas as seeds. O gap médio dos melhores ficou em 3,56, com ganho frente à base em duas seeds e piora na seed 11. Seu escore de validação venceu a base em uma seed. Houve 21 snapshots localmente estáveis em 75, embora os três últimos sejam localmente estáveis. Assim, o atraso trouxe benefício à qualidade do último checkpoint, com evidência mista de ganho adicional em custo e com menor frequência de estabilidade durante o treino. O comparativo registra também a menor frequência de atualizações dos alvos ao aumentar o atraso.

### Cobertura adicional e ator ímpar

Na seed 10, os resets próximos aumentaram de **2,44% para 6,28%** a fração visitada com ‖x‖<0,15 e de **1,17% para 4,15%** a amostrada no replay. A ocupação coletada com ‖x‖≥0,5 caiu de 78,49% para 65,29%, apesar da cobertura preservada nos resets uniformes. O melhor checkpoint da mistura foi localmente estável, mas o custo médio de domínio do teste foi 15,94 versus 12,88 na base da mesma seed, e o gap nos três casos numéricos de domínio subiu de 4,87 para 8,59. O teste das perturbações também teve custo maior. A experiência adicional perto da origem ficou demonstrada. O ganho de estabilização com esse desenho de coleta ficou sem confirmação.

O ator ímpar preservou ação nula na origem e simetria, mas seu melhor checkpoint na seed 10 foi localmente instável e teve gap de 14,81 nos três casos numéricos do domínio, com cauda média de 3,03. Apenas um dos 25 snapshots de validação foi localmente estável. Tanto o resultado do ator ímpar quanto o dos resets próximos são preliminares de uma seed.

### De onde vem o custo restante

Nos casos numéricos do domínio, o custo de cauda médio de C foi **61,60**, dos quais praticamente todo o valor é adicional ao controle numérico na mesma janela. O custo de cauda de `fixed` selecionado caiu para cerca de 1,9×10⁻⁵ e o de `slow` para 5,6×10⁻¹¹. O gap restante de `slow`, cerca de **1,85**, concentrou-se antes dos últimos 16 s. O custo do último checkpoint da base ainda incluía 5,42 de cauda média nesses casos, coerente com sua degradação. As tabelas separam os dois trechos da janela e preservam as diferenças por condição inicial. A cauda baixa e a concordância numérica entre inicializações sustentam a comparação nos casos medidos. A distância para uma política globalmente ótima no domínio inteiro permanece desconhecida.
