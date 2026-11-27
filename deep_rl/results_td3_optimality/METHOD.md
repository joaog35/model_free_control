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
