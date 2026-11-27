# Amostragem opcional da supervisão do ator aditivo

Implementada em `mionet_sampling.py` e integrada somente à supervisão de controle.
O modo padrão `current` preserva o amostrador anterior. Tanto na configuração
pequena quanto na principal, os checkpoints current reproduziram exatamente
os baselines anteriores, tensor a tensor (diferença máxima zero).

## Opção do JSON

```json
"control_sampling": {
  "mode": "adaptive",
  "initial_fraction": 0.1,
  "initial_weight": 0.4,
  "adaptive_weight": 0.4,
  "uniform_weight": 0.2,
  "bins": 32,
  "ema_decay": 0.9,
  "warmup_epochs": 5,
  "epsilon": 1e-8
}
```

`current`: rotina anterior; `initial`: 40% no transitório e 60% uniformes;
`adaptive`: mistura 40/40/20 após cinco épocas da rotina anterior. As faixas
adaptativas têm probabilidade proporcional ao seu número de passos vezes
sqrt(epsilon+EMA do MSE). Escores não observados usam uma média neutra dos
escores observados. Todas as células são usadas no escore; o passo N não tem
controle e não é sorteado. Duplicatas de caso/faixa são agregadas por média no
lote antes da atualização da EMA com decaimento 0.9.

Prioridades usam o mesmo forward da perda supervisionada: ação prevista no
estado IPOPT z_star[k] contra u_star[k]. Os resíduos são destacados do grafo.
Não são usados erros de ação em estados de replay para construir prioridades.
A seleção de casos, os sorteios do coestado e do replay foram preservados,
usando um gerador independente para os novos tempos do ator. A rotina de
Pontryagin permanece no lote anterior; o novo lote muda apenas control_loss.
Nenhuma perda nova, arquitetura ou peso de loss foi introduzido.

## Ensaios

Todos usam ator aditivo, coestado reconstruído, seed de treino 10, sampling
seed 42 e o mesmo NPZ dentro de cada tamanho. Os pesos e a normalização são
os mesmos; checkpoint selecionado exclusivamente pelo custo médio fechado de
validação. Avaliação de teste desde t=0 até T em todos os casos da partição.

Pequena: 12 elementos, T=2, dt=0.02, 12/4/4 casos, CPU float32, 120 épocas
x 8 passos, 64 perfis de controle por lote em todos os modos.

| Modo | Custo fechado teste | IPOPT | Gap absoluto | Gap relativo | RMSE nos estados IPOPT: 0–10% | RMSE nos estados IPOPT: restante | Melhor época/total |
|---|---:|---:|---:|---:|---:|---:|---:|
| current | 0.327029 | 0.138133 | 0.188896 | 136.75% | 0.137928 | 0.081099 | 110/120 |
| initial | 0.312828 | 0.138133 | 0.174695 | 126.47% | 0.120197 | 0.068281 | 110/120 |
| adaptive | 0.314679 | 0.138133 | 0.176546 | 127.81% | 0.126462 | 0.074946 | 95/120 |

Principal: 40 elementos, T=2, dt=0.0025, 64/12/12 casos, CUDA float32,
até 1000 épocas x 20 passos, paciência 150, 128 perfis por lote em todos os
modos. current/adaptive usaram GPU 0, initial usou GPU 1; ambas RTX 5090.

| Modo | Custo fechado teste | IPOPT | Gap absoluto | Gap relativo | RMSE nos estados IPOPT: 0–10% | RMSE nos estados IPOPT: restante | Melhor época/total |
|---|---:|---:|---:|---:|---:|---:|---:|
| current | 4.742740 | 0.664529 | 4.078211 | 613.70% | 0.153361 | 0.078555 | 90/240 |
| initial | 2.985308 | 0.664529 | 2.320779 | 349.24% | 0.164642 | 0.055706 | 780/930 |
| adaptive | 2.625250 | 0.664529 | 1.960721 | 295.05% | 0.150999 | 0.047851 | 640/790 |

Redução do custo principal frente a current: initial **37.06%**;
adaptive **44.65%**. O modelo adaptativo ainda apresenta custo
acima do IPOPT. Os resultados são de uma única semente.

O orçamento máximo e a regra de parada foram iguais, mas o número efetivo de
épocas foi diferente. Assim, o ganho final principal não deve ser interpretado
como ganho sob número idêntico de atualizações. A comparação pequena tem
orçamento efetivo idêntico. Até 240 épocas, os melhores custos de validação
principais foram: current **4.718158**, initial **5.028469**, adaptive
**4.364014**. Não foram recuperados checkpoints antigos para medir custos
de teste nesse corte; essa comparação de orçamento comum usa a validação.

## Histogramas e interpretação

| Modo principal | Perfis nos primeiros 10% | Perfis em k=0 | Perfis nos últimos 10% | Perfis totais |
|---|---:|---:|---:|---:|
| current | 31.63% | 3.53% | 5.16% | 614400 |
| initial | 46.04% | 0.57% | 5.98% | 2380800 |
| adaptive | 49.07% | 0.73% | 5.59% | 2022400 |

A mistura aumenta a exposição à faixa inicial inteira, mas não necessariamente
ao instante k=0. O amostrador anterior com potência 2 já concentra bastante
massa no primeiro passo. A variante initial melhorou o custo fechado e o
RMSE tardio, mas piorou o RMSE inicial nos estados IPOPT. A adaptativa melhorou
ambos os RMSEs supervisionados nesta execução principal. As métricas em malha
fechada, cujos estados podem divergir dos estados IPOPT, estão nos relatórios
por tamanho e JSONs. Os histogramas representam todo o treino; há um histograma
por época no NPZ para restringir a análise à época selecionada.

Gráficos: `small/sampling_comparison.png` e `full/sampling_comparison.png`.
Histogramas CSV: `small/sampling_histogram.csv` e `full/sampling_histogram.csv`.
EMAs e histogramas por caso/época: `control_sampling.npz` em cada diretório.
Métricas completas: `small/comparison.json` e `full/comparison.json`.

## Verificação

Smoke de sete épocas concluído com treino, replay realimentado, reconstrução
e carregamento do checkpoint. A fase adaptativa começou na época 6: 1280
perfis de warmup; 202 sorteios do componente inicial, 214 adaptativos e 96
uniformes nas duas épocas finais. A melhor época foi 2: o smoke verifica a
execução da fase adaptativa, não convergência do checkpoint nessa fase.

20/20 testes MIONet passaram. Suíte ampla: 35/37; permanecem as duas falhas
anteriores do DeepONet (`test_arbitrary_sine_counts_and_empty_profiles` e
`test_generation_resume_training_reload_and_physical_replay`). Logs em `logs/`.
O comparador verificou contagens de observações, histogramas, exclusão de
validação/teste das prioridades e escolha do checkpoint pelo custo médio.
Os RMSEs por trecho recompõem os MSEs totais nas três partições de cada ensaio
(`audit.json`). Os arquivos de dados e checkpoints anteriores mantiveram
seus hashes (`run_manifest.json`); a regressão do baseline está em
`baseline_regression.json`.

## Arquivos e reprodução

Modificados: `mionet_config.py`, `magnetic_diffusion_mionet.py`.
Adicionados: `mionet_sampling.py`, `test_mionet_sampling.py`,
`compare_mionet_sampling.py`, `MIONET_CONTROL_SAMPLING.md`, sete configurações
`config_mionet_sampling_*.json` e artefatos em `results_sampling/`.
A rede de coestado, o modelo FEM e as classes de replay não foram alterados.

Comandos exatos, configurações e descrição das métricas:
`MIONET_CONTROL_SAMPLING.md` na raiz. Os comandos principais executados foram:

```bash
python magnetic_diffusion_mionet.py --config config_mionet_sampling_full_current.json --mode all --dataset results_mionet/dataset.npz --out results_sampling/full/current --device cuda:0
python magnetic_diffusion_mionet.py --config config_mionet_sampling_full_initial.json --mode all --dataset results_mionet/dataset.npz --out results_sampling/full/initial --device cuda:1
python magnetic_diffusion_mionet.py --config config_mionet_sampling_full_adaptive.json --mode all --dataset results_mionet/dataset.npz --out results_sampling/full/adaptive --device cuda:0
python compare_mionet_sampling.py --size full
```

Use diretórios de saída diferentes em novas repetições para preservar estes
checkpoints. O comparador aceita `--root` com o novo diretório pai.
