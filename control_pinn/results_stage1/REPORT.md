# Etapa 1: adjunta reconstruída no replay

Implementada somente a etapa 1 inspirada na supervisão de coestado de Zhang et al. (https://proceedings.mlr.press/v242/zhang24f.html).

## Implementação

`feedback.replay_adjoint` aceita `one_step` (padrão, baseline preservado) ou `reconstructed`.
A variante substitui apenas `adjoint_loss` nas amostras do replay pela MSE normalizada contra a reconstrução completa, mantendo o peso `costate.adjoint_weight=0.1` e a mistura com as perdas do professor. Os alvos são calculados uma vez por atualização do buffer, sem gradiente, com a sequência de ações fixada. A recorrência usa as matrizes FEM e a convenção de desconto relativo do código, incluindo a condição terminal. O controle continua usando o coestado previsto no próximo estado; o rollout de custo continua diferenciável. O modo padrão de replay aleatório também suporta sufixos completos até T.

## Protocolo

Não havia configurações smoke/pequena no workspace. Foram adicionadas configurações explícitas, mantendo `config_mionet.json` como configuração principal, com somente o novo seletor no valor padrão.

Pequena: T=2 s, dt=0.02 s, 12 elementos FEM, 100 passos; redes com 13.857 parâmetros cada; 12/4/4 casos treino/validação/teste; professor IPOPT (todos os 20 solves bem-sucedidos); sementes de amostragem 42 e treino 10. Ambos os ensaios usam exatamente o mesmo NPZ e as mesmas partições. SHA256 do NPZ: `df92f8c98fef52606f9d3f3517d29bf253e7c187103822a0d140dbcd787c5cac`.

Orçamento idêntico: CPU, float32, uma thread, 120 épocas × 8 passos, sem parada antecipada, mesmos pesos, warmup de 10 épocas e rampa de 30. Replays completos desde t=0 nas duas variantes (`replay_start=initial`). Seleção exclusivamente pelo custo médio de validação a cada 5 épocas; ambos selecionaram época 120. Avaliação em todos os 4 casos de teste, em malha fechada desde 0 até T. As duas configurações pequenas diferem somente em `feedback.replay_adjoint`.

Smoke: T=0.12, dt=0.02, condição terminal com peso 0.3, 3/2/2 casos, 2 épocas; pipeline generate/train/evaluate concluído, incluindo replay reconstruído. Melhor checkpoint: época 0 (o smoke verifica a execução, não convergência).

## Resultados pequenos

| Variante | J teste médio | J IPOPT médio | Gap absoluto | Gap relativo | RMS projetado, P previsto | RMS projetado, P reconstruído | Treino (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 1.598954 | 0.138133 | 1.460821 | 1057.55% | 0.672244 | 0.981657 | 14.48 |
| reconstructed | 1.547707 | 0.138133 | 1.409574 | 1020.45% | 0.688184 | 0.976611 | 13.99 |

Redução de custo: **3.205%** (0.0512473). O gap relativo é calculado a partir das médias, não como média de percentuais por caso. O resíduo projetado é RMS(u - projeção(-gamma Bdᵀ M P_next / (2 s r_cell))) sobre todos os passos, células e casos. A coluna P reconstruído usa a adjunta exata da trajetória de teste com ações fixadas, reconstruída independentemente em NumPy; a coluna P previsto é a raiz da `optimality_loss` existente (escala de controle = 1).

A variante reduziu modestamente o custo e o resíduo com a adjunta exata, mas piorou o resíduo calculado com P previsto. Ambos os custos ainda estão muito acima do IPOPT. Uma única semente e quatro casos de teste não demonstram robustez estatística. O ensaio principal não foi executado nesta rodada, conforme o escopo solicitado.

## Testes

`python -m unittest -v test_mionet`: 8/8 passaram. A nova verificação compara a recorrência Torch com `reconstruct_costate`, testa as convenções sum/integral, gamma=0.93, condição terminal não nula, equivalência de sufixo, alvo destacado e isolamento dos gradientes. Os testes existentes também verificam a adjunta contra o gradiente do custo completo, diferenças finitas, IPOPT e o gradiente de custo pelo feedback.

Suíte ampla: 23/25 passaram. Permanecem duas falhas em funcionalidades preexistentes do DeepONet: `test_arbitrary_sine_counts_and_empty_profiles` solicita estado inicial vazio, rejeitado pelo modelo numérico; `test_generation_resume_training_reload_and_physical_replay` não atingiu o limiar de redução de RMSE (0.260710, limiar 0.240258) na configuração smoke adicionada. Não foram alterados esses componentes para acomodar os testes. Logs completos em `logs/tests.log` e `logs/tests_mionet.log`.

## Comandos executados

```bash
python -m unittest -v test_mionet test_deeponet test_cost_and_fourier
python magnetic_diffusion_mionet.py --config config_mionet_smoke.json --mode all --out results_stage1/smoke
python magnetic_diffusion_mionet.py --config config_mionet_small_baseline.json --mode all --out results_stage1/small_baseline
python magnetic_diffusion_mionet.py --config config_mionet_small_reconstructed.json --mode all --dataset results_stage1/small_baseline/dataset.npz --out results_stage1/small_reconstructed
# Repetição sequencial para tempos sem concorrência entre os treinos:
python magnetic_diffusion_mionet.py --config config_mionet_small_baseline.json --mode all --dataset results_stage1/small_baseline/dataset.npz --out results_stage1/paired_baseline
python magnetic_diffusion_mionet.py --config config_mionet_small_reconstructed.json --mode all --dataset results_stage1/small_baseline/dataset.npz --out results_stage1/paired_reconstructed
python -m unittest -v test_mionet
python summarize_mionet_stage1.py
```

Os resultados reportados são de `paired_baseline` e `paired_reconstructed`, executados sequencialmente; a primeira comparação produziu os mesmos custos e checkpoints. Para preservar estes resultados ao reproduzir, use novos diretórios de saída. `comparison.json` contém os valores completos. Cada diretório tem configurações resolvidas, histórico, métricas por caso, avaliação e checkpoints melhor/último. `results_mionet` foi preservado.

## Arquivos

Alterados: `magnetic_diffusion_mionet.py`, `mionet_model.py`, `mionet_config.py`, `config_mionet.json`, `test_mionet.py`.
Adicionados: `config_mionet_smoke.json`, `config_mionet_small_baseline.json`, `config_mionet_small_reconstructed.json`, `config_smoke.json` (suporte aos testes DeepONet existentes), `summarize_mionet_stage1.py` e artefatos em `results_stage1/`. `mionet_data.py` foi inspecionado e reutilizado sem alterações.
