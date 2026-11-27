# Comparação dos amostradores: full

Arquitetura aditiva e coestado reconstruído em todos os modos. Mesmos dados,
semente, malha, horizonte, normalização, pesos de loss e número de perfis
supervisionados por passo (128). Seleção de
casos preservada; gerador dos novos tempos separado do gerador do treino.
Somente os instantes da supervisão de controle mudam. As configurações
resolvidas foram conferidas automaticamente, permitindo apenas diferenças no
bloco control_sampling e índice da GPU. Não houve ajuste de loss por modo.

O orçamento máximo e o critério de parada são os mesmos. Havendo parada
antecipada, o número efetivo de épocas e amostras pode diferir, como mostrado
na tabela. A comparação pequena usa exatamente 120 épocas em cada modo.
Até o orçamento comum de 240 épocas, os melhores custos de
validação são: {'current': 4.7181581656138105, 'initial': 5.028469314177831, 'adaptive': 4.364013582468033}.

Checkpoint escolhido pelo custo médio fechado de validação, nunca pelo RMSE.
Avaliação em todos os casos de teste desde t=0 até T. O gap é calculado entre
médias: (J médio da política - J médio IPOPT)/abs(J médio IPOPT).

| Modo | J teste | J IPOPT | Gap absoluto | Gap relativo | RMSE supervisão: primeiros 10% | RMSE supervisão: restante | Melhor época | Épocas executadas |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| current | 4.742740 | 0.664529 | 4.078211 | 613.70% | 0.153361 | 0.078555 | 90 | 240 |
| initial | 2.985308 | 0.664529 | 2.320779 | 349.24% | 0.164642 | 0.055706 | 780 | 930 |
| adaptive | 2.625250 | 0.664529 | 1.960721 | 295.05% | 0.150999 | 0.047851 | 640 | 790 |

RMSE de supervisão: previsão e ação IPOPT no mesmo estado IPOPT. A tabela
seguinte inclui também o RMSE da sequência em malha fechada contra a sequência
IPOPT, para a qual os estados das duas trajetórias podem ser diferentes.
Todos os RMSEs usam o perfil completo de controle.

| Modo | Amostras nos primeiros 10% | Amostras em k=0 | Amostras nos últimos 10% | Total de perfis | RMSE fechado: primeiros 10% | RMSE fechado: restante |
|---|---:|---:|---:|---:|---:|---:|
| current | 31.63% | 3.53% | 5.16% | 614400 | 0.097031 | 0.027893 |
| initial | 46.04% | 0.57% | 5.98% | 2380800 | 0.079681 | 0.019839 |
| adaptive | 49.07% | 0.73% | 5.59% | 2022400 | 0.078387 | 0.019263 |

A mistura não significa que exatamente 40% das amostras totais cairão no
transitório: os componentes adaptativo e uniforme também podem selecioná-lo.
Os histogramas incluem todo o treino. O NPZ por época permite restringir a
análise até a época do checkpoint. Mistura inicial começa na primeira época;
mistura adaptativa usa cinco épocas do amostrador anterior para estimar EMAs.

Mudança de custo em relação a current: initial
**37.06%**, adaptive
**44.65%** (positivo = redução).
Resultados de uma única semente; não representam significância estatística.

Dataset: `results_mionet/dataset.npz`. SHA256: `185b68d76718120997a962dc22c569b8fb2ca249aa462443ce41c51811cb957e`.
Histogramas completos: `sampling_histogram.csv`; gráficos:
`sampling_comparison.png`; métricas: `comparison.csv` e `comparison.json`.
As EMAs por caso/faixa e contagens estão em `control_sampling.npz` dentro
de cada modo, junto com os checkpoints e históricos originais do pipeline.

Para reproduzir os ensaios e o smoke, consulte `MIONET_CONTROL_SAMPLING.md`
na raiz do repositório. Nenhum checkpoint de ensaios anteriores foi sobrescrito.
