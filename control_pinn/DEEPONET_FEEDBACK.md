# DeepONet de realimentação com referência fixa

Entrada própria: `magnetic_diffusion_feedback.py`. Configuração de exemplo e smoke CPU: `config_deeponet_feedback.json` (8 células, 8 passos, 30 épocas + 10 por rodada DAgger). Para um treino maior, aumente malha, horizonte, casos e épocas no JSON. Cada checkpoint corresponde a uma única referência e horizonte; mudá-los exige treinamento novo.

Reutilização: `deeponet_model.py` fornece MLP e seleção de dispositivo/dtype; `operator_config.sample_problem` gera condições iniciais por somas de senos; `magnetic_diffusion_numeric.py` fornece FEM, mapa efetivo, Riccati, IPOPT e avaliação do custo. A DeepONet preexistente em `magnetic_diffusion_deeponet.py` usa condições iniciais/referências como funções de entrada; esta variante recebe somente o estado espacial atual.

A branch é exatamente `[1,z]`, sem parâmetros ou compressão. `z` contém todos os coeficientes nodais internos do simulador (os extremos são Dirichlet zero). O indicador de tempo restante da observação RL não é coeficiente espacial e não entra na branch. A trunk tanh tem três camadas de 64 neurônios e n+1 saídas. Suas entradas são x/L e t/T, com t absoluto no horizonte original. Cada ação contém um valor por célula, aplicado durante um passo.

O professor armazena K e v uma vez por execução, com `u=-Kz+v`. A rotina existente implementa a função valor `z'Pz+2p'z+c`, incluindo a referência, forçamento, desconto e termo terminal. O custo usa Q e R do FEM, com a quadratura espacial do baseline, penalidade de estado no início do passo e terminal `stage_multiplier*terminal_weight/dt`. O IPOPT usa a mesma malha e Euler implícito: não houve diferença de discretização. `start=k` conserva a referência original e o terminal T, sem reiniciar seu relógio.

Os IDs de condições iniciais são separados antes da extração. `split_initials.npz` registra as condições de cada divisão; `original_train.npz`, `validation_data.npz` e `test_data.npz` guardam exemplos rotulados separados. Perturbações são somas de senos e cada perfil recebe um novo rótulo. DAgger usa apenas condições iniciais de treino, agrega os estados visitados aos dados existentes e mantém a loss MSE. A validação usa sempre os mesmos rollouts e seleciona o menor gap médio absoluto de custo entre todas as épocas/rodadas. Cada rodada começa da melhor rede disponível, mantendo o otimizador Adam. A rede escolhida pode ser anterior à última rodada se esta piorar a validação.

Comandos a partir da raiz do repositório:

```bash
# Sem DAgger (padrão zero)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl-feedback python magnetic_diffusion_feedback.py train --config config_deeponet_feedback.json --device cpu --output results_deeponet_feedback
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl-feedback python magnetic_diffusion_feedback.py evaluate --checkpoint results_deeponet_feedback/best.pt --device cpu --output results_deeponet_feedback/evaluation

# Com uma rodada DAgger
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl-feedback python magnetic_diffusion_feedback.py train --config config_deeponet_feedback.json --device cpu --dagger-rounds 1 --output results_deeponet_feedback_dagger
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl-feedback python magnetic_diffusion_feedback.py evaluate --checkpoint results_deeponet_feedback_dagger/best.pt --device cpu --output results_deeponet_feedback_dagger/reloaded_evaluation

# Testes rápidos
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl-feedback python -m unittest test_deeponet_feedback -v
```

`best.pt` contém pesos, JSON, referência e T. `training_metrics.json` registra seleção e agregação; `ipopt_verification.json` contém as comparações de ação nos passos 0, 4 e 7. `evaluation/metrics.json` contém custos/gaps por condição e RMSE contra o professor nos estados visitados pela rede. `representative.png` e `disturbance.png` mostram erro de seguimento e controle; os NPZ correspondentes permitem reconstruir os gráficos. Ambos os controladores recebem a mesma injeção senoidal no passo 4. O erro exibido é sqrt(e'Qe), coerente com o custo. A injeção é uma descontinuidade externa; o resíduo de dinâmica calculado pela rotina base nesse cenário inclui essa injeção.

Verificação CPU: 2 testes passaram, cobrindo afinidade da branch, replay do mapa efetivo e custo, novos rótulos perturbados, treinamento, DAgger (32+16=48 no teste mínimo), carregamento e rollout. No exemplo entregue: 128+64=192 exemplos; gap médio de validação 0,177142 → 0,165288; gap médio de teste 0,213158 → 0,175611. A maior diferença de ação Riccati/IPOPT foi 3,123e-15, com referência não nula, forçamento, desconto e custo terminal. A avaliação independente do checkpoint reproduziu os resultados. Este treino curto verifica a implementação; os gaps relativos ainda são altos e não demonstram aproximação ótima convergida.

Arquivos fonte criados: `magnetic_diffusion_feedback.py`, `config_deeponet_feedback.json`, `test_deeponet_feedback.py`, este documento. Artefatos nas pastas `results_deeponet_feedback/` e `results_deeponet_feedback_dagger/`. Nenhum arquivo preexistente foi alterado por esta implementação.


## Execução completa posterior

A configuração `config_deeponet_feedback_full.json` e o relatório `results_deeponet_feedback_full/REPORT.md` documentam o treinamento completo. A implementação agora oferece MSE equivalente por estatísticas suficientes, cache da trunk, scheduler, progresso persistido, refinamento L-BFGS (`refine`) e mapas de controle espaço-tempo. `report_deeponet_feedback.py` gera curvas de treino e comparação de custos. O modelo final usa 40 células e T=2 s e obteve gap relativo médio de 0,459% nas 24 condições de teste.
