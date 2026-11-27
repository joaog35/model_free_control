# Ator aditivo para difusão magnética

Ative com `mionet.control.architecture = "additive"`. Os valores aceitos são
`product` e `additive`; campo ausente resolve para `product`, inclusive no
carregamento de checkpoints antigos. A arquitetura fica no JSON do checkpoint,
e `load_operator` a recupera antes de carregar os pesos com validação estrita.

O ator aditivo calcula, antes da transformação de saída:

```
u_ref = <B_ref((reference-reference_mean)/reference_scale), T_ref(x,tau)>/sqrt(d) + bias
Kz    = <W_state (state_sensors/state_scale), T_feedback(x,tau)>/sqrt(d)
u_raw = u_ref - Kz
```

`W_state` é uma camada linear sem viés. A média armazenada do estado não é
subtraída nesse caminho: K(x,tau)z é linear no perfil físico amostrado e zero
para perfil zero. O caminho de feedback não recebe referência; o caminho da
referência não recebe estado. O viés escalar pertence ao caminho de referência.
Um MLP de coordenadas compartilhado recebe as Fourier features existentes de
`(x,tau)` e produz dois vetores de dimensão latente d. Não existe branch de
contexto no modo aditivo; o horizonte entra diretamente na trunk. Os campos
`state_hidden` e `context_hidden` continuam sendo usados pelo modo `product`;
no aditivo a projeção de estado é linear e não há branch de contexto.

A interface permanece `(state_sensors, future_reference, remaining_time, x)`
com saída `[casos, posições]`. O limite `action_limit*tanh(u_raw)` é aplicado
uma única vez, depois da subtração. Sem limite, aplica-se a escala de saída
original uma única vez. `additive_components` expõe `(u_ref, Kz)` para inspeção.

O modo `product` preserva as operações, nomes e formas dos pesos anteriores,
incluindo sua trunk em `(x,t)` absoluto. A rede de coestado continua sendo a
MIONet produto. Reconstrução adjunta, normalização, perdas, otimizadores,
replay FEM e API de inferência não foram alterados. As três configurações
aditivas fornecidas usam `feedback.replay_adjoint = "reconstructed"`.

## Ensaios executados

Não há AGENTS.md no workspace ou nos diretórios pesquisados acima dele.
Foram inspecionados o README, o modelo, a configuração, o treino, o replay,
a inferência e os testes existentes antes de consolidar a implementação.

```bash
python -m unittest -v test_mionet test_mionet_additive
python -m unittest -v test_mionet test_mionet_additive test_deeponet test_cost_and_fourier

python magnetic_diffusion_mionet.py --config config_mionet_smoke_additive.json --mode all --dataset results_stage1/smoke/dataset.npz --out results_additive/smoke

python magnetic_diffusion_mionet.py --config config_mionet_small_additive.json --mode all --dataset results_stage1/small_baseline/dataset.npz --out results_additive/small

python summarize_mionet_additive.py
```

O smoke completou geração de ações realimentadas, treino com replay e adjunta
reconstruída, seleção/carregamento do checkpoint e avaliação. A melhor época
foi 2. Os dados IPOPT foram reutilizados, sem nova geração.

Os 13 testes de MIONet passaram. Os testes novos verificam forma, limite,
transformação única, superposição e zero do feedback mesmo com média de
estado não nula, independência dos caminhos, gradiente de custo pelo rollout
para ambos os caminhos e ambas as saídas da trunk, checkpoints antigos e novos,
treino com replay e concordância com a inferência online. O ambiente numérico
expõe observações float32; a comparação com o rollout float64 usa tolerância
1e-7 por esse motivo.

Na suíte completa, 28/30 passaram. Permanecem os dois problemas já registrados
na etapa anterior: `test_arbitrary_sine_counts_and_empty_profiles` solicita
perfil inicial vazio, rejeitado pelo modelo numérico; e
`test_generation_resume_training_reload_and_physical_replay` não atinge o
limiar de RMSE do DeepONet (0.260710 contra 0.240258). Os logs estão em
`results_additive/logs/`.

## Comparação curta

Foi reutilizado `results_stage1/paired_reconstructed/mionet.pt` como `product`.
A configuração resolvida foi comparada com a do ensaio aditivo: diferem
somente em `mionet.control.architecture`. O checkpoint antigo foi carregado
e reavaliado, reproduzindo o custo anterior.

Ambos: 12 elementos, T=2, dt=0.02, 100 passos, split 12/4/4, semente de
amostragem 42 e treino 10, 120 épocas de 8 passos, CPU/float32/uma thread,
mesmos pesos de perdas, mesma arquitetura de coestado e adjunta reconstruída.
Sem parada antecipada; seleção pelo custo médio fechado na validação, a cada
5 épocas. Replays e avaliação desde t=0 até T. O dataset compartilhado é
`results_stage1/small_baseline/dataset.npz`; seu SHA256 é
`df92f8c98fef52606f9d3f3517d29bf253e7c187103822a0d140dbcd787c5cac`.

| Ator | Época selecionada | J teste médio | J IPOPT médio | Gap absoluto | Gap relativo | RMSE controle | Parâmetros ator | Treino (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| product | 120 | 1.547707 | 0.138133 | 1.409574 | 1020.45% | 0.073115 | 13,857 | 13.99 |
| additive | 110 | 0.327029 | 0.138133 | 0.188896 | 136.75% | 0.032986 | 10,593 | 12.28 |

Redução do custo médio: **78.87%**. Os tempos são de execuções distintas;
o tempo de product foi reaproveitado do ensaio anterior. O RMSE de controle
compara todas as ações da política com as do IPOPT nos mesmos casos de teste.
O gap relativo é a diferença entre médias dividida pelo custo médio IPOPT.

| Parcela média do custo | product | additive | IPOPT |
|---|---:|---:|---:|
| Rastreamento do campo | 1.545782 | 0.322650 | 0.132415 |
| Esforço de controle | 0.001925 | 0.004379 | 0.005718 |

As parcelas usam os pesos físicos, a convenção de custo e o desconto do
problema. A parcela de potencial é zero nesta configuração. O script verifica
que a soma das parcelas reproduz o custo FEM, incluindo eventual termo
terminal. Valores completos e métricas por caso estão em
`results_additive/comparison.json` e `results_additive/per_case_comparison.json`.

Este resultado usa uma única semente e quatro casos de teste. O número de
parâmetros do ator também mudou; não foi realizado ajuste de largura para
igualar capacidade. A arquitetura do coestado é a mesma, mas o consumo do
gerador aleatório na construção do ator difere, portanto usar a mesma semente
não implica pesos iniciais idênticos do coestado entre arquiteturas.

## Treino completo no servidor

```bash
python magnetic_diffusion_mionet.py \
  --config config_mionet_full_additive.json \
  --mode all \
  --dataset results_mionet/dataset.npz \
  --out results_additive/full
```

Esse JSON mantém 40 elementos, T=2, dt=0.0025, até 1000 épocas de 20 passos,
adjunta reconstruída e replay desde t=0. A assinatura do dataset principal
existente foi validada. `device=auto` usa CUDA se disponível; pode-se
acrescentar `--device cuda` para exigi-la. A paciência é 150 épocas; para
orçamento fixo de 1000 épocas, use `training.patience=0` nos dois modos.
O treino completo aditivo não foi executado nesta rodada.

Para avaliar posteriormente, recuperando a arquitetura do checkpoint:

```bash
python magnetic_diffusion_mionet.py \
  --mode evaluate \
  --checkpoint results_additive/full/mionet.pt \
  --dataset results_mionet/dataset.npz \
  --out results_additive/full
```

Os resultados e checkpoints existentes foram preservados. Para novas repetições,
escolha outro diretório em `--out`.

## Arquivos desta alteração

Modificados: `mionet_model.py`, `mionet_config.py`.

Adicionados: `test_mionet_additive.py`, `config_mionet_smoke_additive.json`,
`config_mionet_small_additive.json`, `config_mionet_full_additive.json`,
`summarize_mionet_additive.py`, este documento e artefatos em `results_additive/`.
