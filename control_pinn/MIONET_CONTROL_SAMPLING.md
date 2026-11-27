# Amostragem temporal da supervisão do ator

O novo campo opcional `control_sampling` altera somente os instantes da perda
supervisionada de controle. Arquitetura aditiva, coestado reconstruído, perdas,
normalização e rollout FEM são os mesmos nos três modos. Configurações e
checkpoints antigos recebem `mode="current"` e continuam carregando.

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

- `current`: amostrador anterior, `floor(rand**time_sampling_power * N)`.
- `initial`: 40% uniformes nos primeiros 10% e 60% uniformes no horizonte.
  A configuração fornecida usa pesos 0.4/0/0.6. Se apenas o modo for alterado,
  o peso adaptativo não utilizado é transferido para cobertura uniforme.
- `adaptive`: primeiras cinco épocas com os instantes anteriores; a partir da
  sexta, mistura 40/40/20. Os pesos indicam probabilidades, não cotas exatas
  em cada lote. Todas as épocas, inclusive o warmup, atualizam os escores.

`control_sampling.warmup_epochs` é independente de `loss.warmup_epochs` e
da rampa das perdas físicas; esses parâmetros anteriores foram preservados.

Para cada caso i e faixa b, o escore vem do MSE do perfil completo de ação:

```
mse = mean_cells((actor(z_IPOPT[k], reference_window[k], tau[k]) - u_IPOPT[k])**2)
EMA[i,b] <- 0.9*EMA[i,b] + 0.1*mean(mse observed in this batch for i,b)
P(bin=b | case=i) ∝ number_of_steps[b] * sqrt(epsilon + EMA[i,b])
```

A primeira observação inicializa a EMA da faixa. Duplicatas caso/faixa no
mesmo lote são agregadas pela média antes de uma atualização, tornando o
resultado independente da ordem das linhas. Faixas sem observações usam a
média das EMAs observadas dos casos de treino (ou 1 antes de qualquer dado).
O marcador interno dessas faixas é NaN, distinto de um erro observado zero.
Há no máximo 32 faixas e nunca mais faixas que passos. A correção por tamanho
faz escores iguais corresponderem a uma distribuição uniforme sobre passos,
mesmo quando as faixas têm comprimentos diferentes. Dentro da faixa escolhida,
o passo é uniforme. O terminal N não é amostrado porque não tem ação.

Os resíduos são destacados do mesmo forward usado na supervisão, sem um
forward adicional apenas para calcular prioridade. O perfil completo entra
no escore mesmo quando a loss usa um subconjunto espacial. Nas malhas dos
ensaios, todas as células já entram na loss.

A seleção original de casos é preservada. O novo sorteio de tempos usa um
gerador separado (`training.seed+1729`), sem alterar os sorteios do coestado,
subconjuntos espaciais ou seleções de replay. A condição de Pontryagin continua
usando o lote temporal anterior e o coestado previsto. Só `control_loss`
recebe o novo lote; o replay segue diferenciável e a reconstrução adjunta usa
as rotinas anteriores. Não há correção de importância: a mistura muda
intencionalmente a distribuição da supervisão, mantendo seus pesos de loss.

## Métricas e artefatos

Cada treino salva:

- `control_sampling.npz`: histograma por época e passo, histograma por caso e
  passo, contagens dos componentes por época, limites das faixas, EMAs,
  números de observações e índices dos casos de treino.
- `control_sampling_summary.json`: configuração, número de amostras,
  proporção no transitório e época de início da prioridade adaptativa.
- `training_summary.json` e históricos de validação: RMSE nos primeiros 10%
  e no restante do horizonte, além do custo fechado e gap IPOPT anteriores.

As métricas `supervised_initial_control_rmse` e
`supervised_remaining_control_rmse` avaliam a previsão nos estados IPOPT,
comparando ações no mesmo estado. As métricas `closed_loop_initial_control_rmse`
e `closed_loop_remaining_control_rmse` comparam a sequência em malha fechada
com a sequência IPOPT; nesse caso as trajetórias de estado podem divergir.
Ambas usam todas as células. O custo fechado é calculado desde t=0 até T
em todos os casos da partição e seleciona o melhor checkpoint por validação.

O amostrador anterior já privilegia tempos iniciais: com potência 2, cerca de
31.6% dos sorteios caem nos primeiros 10%. Priorizar essa faixa não equivale
a priorizar o primeiro passo isolado. Na malha de 800 passos, a probabilidade
anterior de k=0 é aproximadamente 3.54%, enquanto na mistura 40/60 é 0.575%.
Os histogramas por passo permitem observar essa diferença, além da cobertura
da faixa inteira e do final do horizonte.

O número de perfis supervisionados por passo de otimização continua sendo
`training.functions_per_batch * costate.adjoint_steps_per_batch`.
Os tempos do coestado permanecem os anteriores, apesar do nome do segundo
parâmetro também definir o número de snapshots de controle já no baseline.

## Comandos

Smoke com sete épocas, cinco de warmup e duas com a mistura adaptativa:

```bash
python magnetic_diffusion_mionet.py --config config_mionet_sampling_smoke.json --mode all --dataset results_stage1/smoke/dataset.npz --out results_sampling/smoke
python -m unittest -v test_mionet test_mionet_additive test_mionet_sampling
```

Comparação pequena (mesmos 12/4/4 casos e 120 épocas de 8 passos):

```bash
python magnetic_diffusion_mionet.py --config config_mionet_sampling_small_current.json --mode all --dataset results_stage1/small_baseline/dataset.npz --out results_sampling/small/current
python magnetic_diffusion_mionet.py --config config_mionet_sampling_small_initial.json --mode all --dataset results_stage1/small_baseline/dataset.npz --out results_sampling/small/initial
python magnetic_diffusion_mionet.py --config config_mionet_sampling_small_adaptive.json --mode all --dataset results_stage1/small_baseline/dataset.npz --out results_sampling/small/adaptive
python compare_mionet_sampling.py --size small
```

Comparação principal (64/12/12 casos, até 1000 épocas de 20 passos,
parada antecipada após 150 épocas sem melhora):

```bash
python magnetic_diffusion_mionet.py --config config_mionet_sampling_full_current.json --mode all --dataset results_mionet/dataset.npz --out results_sampling/full/current --device cuda:0
python magnetic_diffusion_mionet.py --config config_mionet_sampling_full_initial.json --mode all --dataset results_mionet/dataset.npz --out results_sampling/full/initial --device cuda:1
python magnetic_diffusion_mionet.py --config config_mionet_sampling_full_adaptive.json --mode all --dataset results_mionet/dataset.npz --out results_sampling/full/adaptive --device cuda:0
python compare_mionet_sampling.py --size full
```

Com uma GPU, use `--device cuda:0` em todos e execute em sequência. Sem GPU,
use `--device cpu`. Para novas repetições, escolha saídas diferentes e informe
o diretório pai ao comparador com `--root`. Os dados IPOPT existentes são
reutilizados; os checkpoints anteriores são preservados.

O comparador verifica igualdade dos demais parâmetros, número de perfis por
lote, contagens dos histogramas, passagem para a fase adaptativa e seleção
do checkpoint pelo custo de validação. Gera `comparison.json`,
`comparison.csv`, `sampling_histogram.csv` e `sampling_comparison.png` em
cada diretório de comparação. Os histogramas são agregados de todo o treino;
o NPZ por época permite restringi-los até a época do checkpoint selecionado.

## Testes

São verificados warmup, mistura, cobertura terminal, correção pelo tamanho das
faixas, escores neutros, isolamento entre casos e partições, agregação da EMA,
MSE do forward supervisionado com o perfil completo, invariância da perda de
otimalidade, configuração, identidade do dataset e um treino smoke que chega
à fase adaptativa e recarrega o checkpoint aditivo.

Os resultados numéricos dos ensaios estão em `results_sampling/REPORT.md`.
