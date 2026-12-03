# Controle model-free e difusão magnética

Os experimentos são executados pelos scripts de suas pastas originais. Os comandos abaixo partem da raiz do clone. Use Python 3.12 com NumPy, SciPy, Matplotlib e pandas. TD3/DDPG e os experimentos de difusão usam também PyTorch. As referências não lineares e a geração dos professores FEM usam CasADi com IPOPT.

| Experimento | Instruções |
| --- | --- |
| LQR por RLS no Van der Pol linearizado | [std_rl](std_rl/README.md) |
| Van der Pol e pêndulo invertido por TD3/DDPG | [deep_rl](deep_rl/README.md) |
| FEM, MIONet e OCP-PINN na difusão linear e de Brauer | [experimentos_linear_brauer](control_pinn/experimentos_linear_brauer/README.md) |
| Variante polinomial da difusão | [experimentos_mionet_ocp_pinns](control_pinn/experimentos_mionet_ocp_pinns/README.md) |
| MIONet, PNO e FNO | [comparacao_operadores_brauer](control_pinn/comparacao_operadores_brauer/README.md) |

`eval` usa os pesos do preset ou de `--weights`. `train` cria uma execução em `--checkpoint-dir`. `train_eval` avalia o checkpoint selecionado pelo treino atual. Os modos com treino usam inicialização `scratch` por padrão. As instruções locais descrevem os formatos aceitos para ajuste ou retomada. Nas rotinas com PyTorch, use `--device cpu` ou `--device cuda:0` em um ambiente CUDA compatível.

As opções da chamada prevalecem sobre o JSON e os padrões do script. Caminhos relativos no JSON partem do próprio arquivo. Caminhos relativos da chamada partem do diretório corrente. Os catálogos locais `pesos.json` usam caminhos relativos ao catálogo. Copie e edite um preset na pasta dele ou ajuste os caminhos quando movê-lo.

Sem destinos explícitos, os novos resultados vão para `runs/results` e os modelos para `runs/checkpoints`, a partir do diretório corrente. Cada execução cria uma subpasta e imprime seu caminho. `config.json` e `metrics.json` registram as condições efetivas, pesos, hashes, custos e falhas. Os NPZs contêm tempo, estados, controles e, conforme o experimento, malha, referências e diagnósticos. Os scripts de figuras aceitam esse caminho em `--results` e um novo destino em `--output-dir`.

Para conferir os arquivos originais preservados:

```bash
(cd std_rl && sha256sum -c --quiet pesos.sha256)
(cd deep_rl && sha256sum -c --quiet pesos.sha256)
(cd control_pinn && sha256sum -c --quiet pesos.sha256)
```
