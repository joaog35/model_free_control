# Comparação dos amostradores: small

Arquitetura aditiva e coestado reconstruído em todos os modos. Mesmos dados,
semente, malha, horizonte, normalização, pesos de loss e número de perfis
supervisionados por passo (64). Seleção de
casos preservada; gerador dos novos tempos separado do gerador do treino.
Somente os instantes da supervisão de controle mudam. As configurações
resolvidas foram conferidas automaticamente, permitindo apenas diferenças no
bloco control_sampling e índice da GPU. Não houve ajuste de loss por modo.

O orçamento máximo e o critério de parada são os mesmos. Havendo parada
antecipada, o número efetivo de épocas e amostras pode diferir, como mostrado
na tabela. A comparação pequena usa exatamente 120 épocas em cada modo.
Até o orçamento comum de 120 épocas, os melhores custos de
validação são: {'current': 0.5209563244134188, 'initial': 0.5049646385014057, 'adaptive': 0.5073228199034929}.

Checkpoint escolhido pelo custo médio fechado de validação, nunca pelo RMSE.
Avaliação em todos os casos de teste desde t=0 até T. O gap é calculado entre
médias: (J médio da política - J médio IPOPT)/abs(J médio IPOPT).

| Modo | J teste | J IPOPT | Gap absoluto | Gap relativo | RMSE supervisão: primeiros 10% | RMSE supervisão: restante | Melhor época | Épocas executadas |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| current | 0.327029 | 0.138133 | 0.188896 | 136.75% | 0.137928 | 0.081099 | 110 | 120 |
| initial | 0.312828 | 0.138133 | 0.174695 | 126.47% | 0.120197 | 0.068281 | 110 | 120 |
| adaptive | 0.314679 | 0.138133 | 0.176546 | 127.81% | 0.126462 | 0.074946 | 95 | 120 |

RMSE de supervisão: previsão e ação IPOPT no mesmo estado IPOPT. A tabela
seguinte inclui também o RMSE da sequência em malha fechada contra a sequência
IPOPT, para a qual os estados das duas trajetórias podem ser diferentes.
Todos os RMSEs usam o perfil completo de controle.

| Modo | Amostras nos primeiros 10% | Amostras em k=0 | Amostras nos últimos 10% | Total de perfis | RMSE fechado: primeiros 10% | RMSE fechado: restante |
|---|---:|---:|---:|---:|---:|---:|
| current | 31.60% | 9.81% | 5.07% | 61440 | 0.096059 | 0.013554 |
| initial | 46.22% | 4.48% | 5.94% | 61440 | 0.095295 | 0.014493 |
| adaptive | 49.10% | 5.93% | 6.11% | 61440 | 0.096942 | 0.013167 |

A mistura não significa que exatamente 40% das amostras totais cairão no
transitório: os componentes adaptativo e uniforme também podem selecioná-lo.
Os histogramas incluem todo o treino. O NPZ por época permite restringir a
análise até a época do checkpoint. Mistura inicial começa na primeira época;
mistura adaptativa usa cinco épocas do amostrador anterior para estimar EMAs.

Mudança de custo em relação a current: initial
**4.34%**, adaptive
**3.78%** (positivo = redução).
Resultados de uma única semente; não representam significância estatística.

Dataset: `results_stage1/small_baseline/dataset.npz`. SHA256: `df92f8c98fef52606f9d3f3517d29bf253e7c187103822a0d140dbcd787c5cac`.
Histogramas completos: `sampling_histogram.csv`; gráficos:
`sampling_comparison.png`; métricas: `comparison.csv` e `comparison.json`.
As EMAs por caso/faixa e contagens estão em `control_sampling.npz` dentro
de cada modo, junto com os checkpoints e históricos originais do pipeline.

Para reproduzir os ensaios e o smoke, consulte `MIONET_CONTROL_SAMPLING.md`
na raiz do repositório. Nenhum checkpoint de ensaios anteriores foi sobrescrito.
