# Repetição dos treinos completos de MIONet

Foram treinados do zero os atores product e additive, com adjunta reconstruída
e os JSONs completos existentes. Os resultados do usuário foram preservados.

## Protocolo

40 elementos FEM, T=2, dt=0.0025, 800 passos; splits 64/12/12, sementes 42
(amostragem) e 10 (treino); mesmo NPZ IPOPT, referência, pesos de perdas e
arquitetura de coestado. A comparação de configurações resolvidas permite
apenas diferenças de arquitetura do ator e índice do dispositivo CUDA.
Checkpoint selecionado pelo custo médio fechado de validação a cada 10 épocas.
Orçamento: até 1000 épocas x 20 passos, com paciência 150. Os dois treinos
usaram GPUs RTX 5090 distintas simultaneamente (aditivo GPU 0; produto GPU 1).
Os tempos são de parede, medidos pelo treino; as GPUs eram do mesmo modelo.

O primeiro lançamento em CPU foi interrompido ao confirmar que o sandbox
ocultava a GPU. Ele está em `additive/`, não é um ensaio concluído e não entra
na comparação. Os treinos completos foram executados fora do sandbox para
acessar CUDA. Não foram alterados arquitetura, hiperparâmetros ou perdas nesta
rodada. Os 13 testes de MIONet passaram (`logs/tests.log`).

Dataset: `results_mionet/dataset.npz`; SHA256 `185b68d76718120997a962dc22c569b8fb2ca249aa462443ce41c51811cb957e`.
Todos os 12 casos de teste foram avaliados desde t=0 até T. Checkpoints
selecionados foram carregados e seus custos conferidos novamente em CPU;
pequenas diferenças float32 entre dispositivos são registradas no JSON.
Os arquivos de entrada e checkpoints anteriores mantiveram seus hashes.

## Resultados

| Execução | J teste | J IPOPT | Gap absoluto | Gap relativo | RMSE controle | Melhor época | Épocas executadas | Treino (min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| product_previous | 7.106498 | 0.664529 | 6.441969 | 969.40% | 0.055746 | 120 | 270 | 19.71 |
| additive_user | 4.742740 | 0.664529 | 4.078211 | 613.70% | 0.040518 | 90 | 240 | 13.65 |
| product_new | 7.106498 | 0.664529 | 6.441969 | 969.40% | 0.055746 | 120 | 270 | 21.37 |
| additive_new | 4.742740 | 0.664529 | 4.078211 | 613.70% | 0.040518 | 90 | 240 | 15.03 |

Redução de custo no novo par: **33.26%**.
Reprodução tensor a tensor dos dois checkpoints anteriores:
**sim**.
No par anterior: **33.26%**.
O aditivo melhorou 9 dos 12 casos de teste.
O gap relativo é (média J - média J_IPOPT)/abs(média J_IPOPT), e o RMSE cobre
todas as ações, células e passos dos casos de teste.

| Execução | Parcela de rastreamento do campo | Parcela de esforço |
|---|---:|---:|
| product_previous | 7.059570 | 0.046922 |
| additive_user | 4.691997 | 0.050743 |
| product_new | 7.059570 | 0.046922 |
| additive_new | 4.691997 | 0.050743 |

As parcelas foram reconstruídas nos rollouts dos checkpoints, com os pesos e
a convenção de custo do FEM. A parcela de potencial é zero neste problema.
O JSON também registra os resíduos projetados com coestado previsto e com a
adjunta reconstruída da trajetória de teste. As métricas por caso estão em
`per_case_comparison.json`, a tabela em `comparison.csv` e o gráfico em
`comparison.png`.

## Interpretação

O ganho de 78.87% reportado antes pertencia ao ensaio pequeno, com 12 elementos,
100 passos, redes menores e 12/4/4 casos. Ele não era uma previsão para a
configuração principal. O treino principal usa 40 elementos, 800 passos,
redes maiores e 64/12/12 casos. Custos de ensaios com malhas temporais diferentes
também não devem ser comparados diretamente, pois a convenção é soma.

A configuração completa permite até 1000 épocas, mas a parada antecipada
pode encerrá-la antes. Isso é diferente de executar exatamente 1000 épocas:
nesse caso seria necessário definir `training.patience=0` nos dois modos.
Essa alteração de orçamento não foi feita nesta reprodução. Os resultados
ainda usam uma única semente; o custo do aditivo permanece acima do IPOPT.

## Comandos

```bash
python magnetic_diffusion_mionet.py --config config_mionet_full_additive.json --mode all --dataset results_mionet/dataset.npz --out results_full_comparison/additive_cuda
python magnetic_diffusion_mionet.py --config config_mionet_full_reconstructed.json --mode all --dataset results_mionet/dataset.npz --out results_full_comparison/product_cuda --device cuda:1
python -m unittest -v test_mionet test_mionet_additive
python compare_mionet_full_runs.py
```

Os comandos de treino precisam de acesso à GPU. Logs completos em `logs/`.
Para reproduzir sem sobrescrever estes novos resultados, use outros diretórios.
Foi adicionado apenas o script `compare_mionet_full_runs.py` e os artefatos
desta comparação; o código de treino não foi modificado.
