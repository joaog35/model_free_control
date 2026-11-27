# DAgger com ator aditivo e amostragem adaptativa

## Configuração

```json
"dagger": {
  "enabled": true,
  "fraction": 0.25,
  "labels_path": null,
  "collection_cases": 12,
  "steps_per_case": 4,
  "seed": 701
}
```

O campo é opcional e desabilitado por padrão, preservando configurações e
checkpoints anteriores. DAgger requer ator `additive`, coestado `reconstructed`
e `control_sampling.mode="adaptive"`. Os JSONs fornecidos mantêm a mistura
40/40/20, 32 faixas, EMA 0.9 e cinco épocas de aquecimento do amostrador.

A mistura **40/40/20 se aplica aos exemplos originais**: os 75% originais
continuam com essa amostragem; os 25% DAgger são sorteados uniformemente entre
os rótulos agregados. A proporção pode ser alterada por `dagger.fraction`.
Não há loss nova. O MSE de controle usa a média sobre o lote concatenado,
com o mesmo número total de perfis do baseline. Os escores adaptativos são
atualizados apenas com erros nos estados originais IPOPT, sem misturar os
erros de estados DAgger nessa EMA. O histograma do amostrador cobre somente
a parcela original; `fine_tuning.dagger_profiles` registra a parcela DAgger.

## Coleta e rotulagem

Uma política fixa, identificada por SHA256 do checkpoint, controla cada caso
do conjunto de treino desde t=0 até T. O cache `rollouts_<sha>.npz` guarda
os estados FEM e a sequência de ações efetivamente aplicada. O estado X[k]
é o perfil **antes** da ação U[k], respeitando a dinâmica original.

São escolhidos até 12 casos sem reposição e até quatro passos distintos por
caso, sempre 1 <= k < N: dois uniformes nos primeiros 10%, um com maior
desvio restante em norma FEM de estado contra a trajetória IPOPT e um uniforme
no restante do horizonte. Em malhas curtas, podem existir menos passos elegíveis.

O solver existente agora aceita:

```python
solution = solve_magnetic_ipopt(problem, x0=z_pi[k],
                                initial_controls=u_pi[k:], start=k)
label = solution["U"][0]
```

`problem.T` permanece o terminal original. Referências e forçamento são
indexados por k..N; a fase temporal não é reiniciada. O custo do sufixo usa
desconto relativo: gamma**0 no primeiro estágio e gamma**(N-k) no terminal.
O custo absoluto desse trecho no objetivo original é gamma**k vezes esse
custo relativo. Ambas as convenções, soma e integral, são preservadas.
O warm start é primal, com os controles aplicados e estados calculados pelo
FEM; não são reutilizados multiplicadores duais IPOPT.

Somente soluções com convergência reportada pelo IPOPT e trajetória finita,
resíduo dinâmico <=1e-6, erro inicial <=1e-7 e violação de limite <=1e-7 são
aceitas. Cada rótulo é salvo atomicamente após aceitação.

`labels.npz` contém estado, primeira ação ótima distribuída, caso, passo,
SHA256/caminho do checkpoint, custo do sufixo, tempo de solução e assinatura
do dataset. Caso/passo recuperam janela de referência e tempo restante pelo
`FeedbackData` existente. Planos são separados por checkpoint. Falhas são
registradas em `failures.jsonl` quando ocorrem; retomar repete apenas consultas
sem rótulo válido. Estados e ações de consultas já concluídas são reutilizados.

## Fine-tuning e comparação

`train_operator(..., initial_checkpoint=...)` carrega ambos os networks e
todos os normalizadores do checkpoint. **Não reajusta a normalização**.
Adam e o scheduler são reiniciados igualmente nos dois braços, pois os
checkpoints anteriores não armazenam o estado desses otimizadores.
As EMAs do amostrador também são reestimadas igualmente, com warmup de cinco
épocas; o NPZ final do pré-treino não corresponde necessariamente à época
do melhor checkpoint e não é restaurado como se fosse seu estado.

O coestado, a condição de otimalidade e o replay usam os lotes e rotinas
anteriores. Apenas o lote da supervisão do ator recebe exemplos DAgger.
Uma fonte aleatória separada realiza a mistura sem alterar os sorteios do
coestado/replay. Os exemplos DAgger substituem exemplos originais, mantendo
o tamanho total: 96 originais + 32 DAgger no lote principal de 128 perfis.

A comparação usa `patience=0` e seleção por `mean_cost` na validação.
Inclui o checkpoint inicial como candidato da época zero. O piloto tem
30 épocas x 20 passos = **600 atualizações em cada braço**, LR inicial
1e-4 e final 1e-5. As perdas físicas estão ativas desde o início, como no
checkpoint avançado. Seus pesos e demais parâmetros são iguais nos braços.

## Comandos executados

Smoke, carregando um checkpoint pequeno treinado:

```bash
python dagger_mionet.py --mode compare \
  --checkpoint results_sampling/small/adaptive/mionet.pt \
  --dataset results_stage1/small_baseline/dataset.npz \
  --config config_mionet_dagger_smoke.json \
  --out results_dagger/smoke --device cpu
```

Piloto completo: coleta, verificação do sufixo e comparação dos dois braços:

```bash
python dagger_mionet.py --mode compare \
  --checkpoint results_sampling/full/adaptive/mionet.pt \
  --dataset results_mionet/dataset.npz \
  --config config_mionet_dagger_pilot.json \
  --out results_dagger/pilot --device cuda:0
```

Para uma nova execução no servidor sem sobrescrever esta, use outro `--out`,
como `results_dagger/pilot_server`. O programa recusa sobrescrever checkpoints
de fine-tuning existentes.

Para coletar ou retomar **sem treinar**:

```bash
python dagger_mionet.py --mode collect \
  --checkpoint results_sampling/full/adaptive/mionet.pt \
  --dataset results_mionet/dataset.npz \
  --config config_mionet_dagger_pilot.json \
  --out results_dagger/pilot_server/collection --device cuda:0
```

Para comparar usando esses rótulos já salvos:

```bash
python dagger_mionet.py --mode compare \
  --checkpoint results_sampling/full/adaptive/mionet.pt \
  --dataset results_mionet/dataset.npz \
  --config config_mionet_dagger_pilot.json \
  --collection-dir results_dagger/pilot_server/collection \
  --out results_dagger/pilot_server --device cuda:0
```

## Rodadas seguintes

Mantenha o mesmo `--collection-dir` para acumular os rótulos e mude o checkpoint
de coleta e o diretório do novo treino. `mionet_last.pt` contém os pesos após
as atualizações; `mionet.pt` é o melhor pela validação e pode ainda ser a época
zero quando o fine-tuning não melhorar. Exemplo de uma rodada com os pesos
efetivamente atualizados:

```bash
python dagger_mionet.py --mode collect \
  --checkpoint results_dagger/pilot_server/dagger/mionet_last.pt \
  --dataset results_mionet/dataset.npz \
  --config config_mionet_dagger_pilot.json \
  --out results_dagger/pilot_server/collection --device cuda:0

python dagger_mionet.py --mode train \
  --checkpoint results_dagger/pilot_server/dagger/mionet_last.pt \
  --dataset results_mionet/dataset.npz \
  --config config_mionet_dagger_pilot.json \
  --collection-dir results_dagger/pilot_server/collection \
  --out results_dagger/round2 --device cuda:0
```

Cada plano identifica seu checkpoint e os rótulos antigos permanecem válidos
no arquivo agregado. A mesma coleta com outro seed/número de casos requer
outro diretório ou um checkpoint de outra rodada, para não alterar um plano
parcial já persistido.

## Verificações

```bash
python -m unittest -v test_mionet_dagger test_mionet test_mionet_additive test_mionet_sampling
```

Os testes novos cobrem referências variáveis, forçamento não nulo, gamma=0.93,
terminal não nulo, soma/integral, sufixo de um passo, seleção sem k=0/N,
falhas/repetição, retomada sem novas consultas, estados antes da ação,
carregamento do checkpoint, proporção do lote e agregação de uma segunda rodada.

Resultados obtidos: `results_dagger/REPORT.md`; métricas completas de validação
e parcelas do custo: `results_dagger/pilot/comparison.json`. O piloto não
mostrou ganho no checkpoint escolhido pela validação.

## Comparação de orçamento completo

`config_mionet_dagger_full.json` amplia o fine-tuning para 1000 épocas de 20
passos, sem parada antecipada: 20.000 atualizações por braço. Mantém o checkpoint
inicial, os 48 rótulos válidos do piloto, proporção DAgger 25%, amostragem
adaptativa e todos os pesos. É uma rodada de coleta com orçamento de treino
ampliado. Os otimizadores reiniciam de forma igual nos dois braços.

Com duas GPUs, os primeiros dois comandos podem rodar simultaneamente:

```bash
python run_dagger_full.py --arm original_only --device cuda:0
python run_dagger_full.py --arm dagger --device cuda:1
python run_dagger_full.py --arm report
```

As saídas ficam em `results_dagger/full/`. Para repetir preservando esses
checkpoints, acrescente `--out results_dagger/full_repeat` aos três comandos.
O relatório inclui validação e teste, sempre selecionando pesos pelo custo
fechado de validação. O relatório também verifica igualdade das atualizações,
do total de perfis supervisionados e dos hashes das entradas.
