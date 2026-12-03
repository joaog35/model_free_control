# Comparações finais de difusão magnética

| Comparação | JSON a editar | Script de comparação | Script de figuras |
| --- | --- | --- | --- |
| OCP-PINN × MIONet, linear | [linear.json](experimentos_linear_brauer/linear.json) | `experimentos_linear_brauer/executar.py` | `experimentos_linear_brauer/relatar.py` |
| OCP-PINN × MIONet, Brauer | [brauer.json](experimentos_linear_brauer/brauer.json) | `experimentos_linear_brauer/executar.py` | `experimentos_linear_brauer/relatar.py` |
| OCP-PINN × MIONet, caso polinomial arquivado | [polynomial.json](experimentos_mionet_ocp_pinns/polynomial.json) | `experimentos_mionet_ocp_pinns/avaliar.py` | `experimentos_mionet_ocp_pinns/relatorio.py` |
| MIONet × PNO × FNO, Brauer | [operadores.json](comparacao_operadores_brauer/operadores.json) | `comparacao_operadores_brauer/avaliar_operadores.py` | `comparacao_operadores_brauer/relatorio_operadores.py` |

As pastas `experimentos_pontryagin`, `neural_operators`, `results_mionet_supervised_full` e `results_deeponet_nonlinear_full_v2` fornecem pesos, normalizadores, professores, dados ou código usados pelos comparadores. Os caminhos dos pesos permanecem os do acervo. As pastas de retreinos exploratórios e as outras famílias de resultados foram removidas.

A partir da raiz do repositório:

```bash
C=control_pinn
L="$C/experimentos_linear_brauer"
P="$C/experimentos_mionet_ocp_pinns"
O="$C/comparacao_operadores_brauer"

python "$L/executar.py" --config "$L/linear.json" --output-dir /tmp/difusao-linear
python "$L/executar.py" --config "$L/brauer.json" --output-dir /tmp/difusao-brauer
python "$P/avaliar.py" --compare --config "$P/polynomial.json" --output-dir /tmp/difusao-polinomial
python "$O/avaliar_operadores.py" --compare --config "$O/operadores.json" --output-dir /tmp/operadores

python "$L/treino.py" --mode eval --config "$L/linear.json" --algorithm mionet --output-dir /tmp/mionet
python "$L/treino.py" --mode train_eval --config "$L/pinn_curto.json" --checkpoint-dir /tmp/difusao-pesos --output-dir /tmp/pinn
python "$C/neural_operators/run.py" --mode eval --config "$O/operadores.json" --algorithm pno --output-dir /tmp/pno
python "$L/relatar.py" --results DIRETORIO_IMPRESSO --config "$L/graficos_execucao.json" --output-dir /tmp/difusao-figuras
python "$O/relatorio_operadores.py" --results DIRETORIO_IMPRESSO --output-dir /tmp/operadores-figuras
```

| Opção | Padrão na interface por JSON |
| --- | --- |
| `--config` | `brauer.json` na comparação linear/Brauer, `polynomial.json` ou `operadores.json` nas demais |
| `--case` | Ausente; usa o perfil inicial e a referência definidos diretamente no preset. Nos presets T2 linear/Brauer, correspondem ao caso 1 |
| `--mode`, `--algorithm` | `eval` na interface por modos; método do JSON, normalmente `mionet` |
| `--weights`, `--mionet-weights`, `--ocp-pinn-weights`, `--pno-weights`, `--fno-weights` | Seleção original do preset, com caminhos no `pesos.json` local |
| `--output-dir`, `--checkpoint-dir` | `runs/results` e `runs/checkpoints` |
| `--device` | `cpu`; use `cuda:0` para PyTorch com CUDA |
| `--initialization`, `--initial-checkpoint` | `scratch` e nenhum arquivo durante o treino |
| `--results` | Obrigatório na regeneração; `--config` gráfico é opcional e a configuração salva é o padrão |

No JSON, `problem` define planta, malha, horizontes em s, escalas físicas, custo e limites. `initial` e `reference` definem os perfis. `plots` define formatos (PNG e PDF por padrão), dpi (160), unidades do controle e janelas. O custo da legenda é o do horizonte completo. A PINN é uma solução de caso em malha aberta. Para condições novas, `eval` calcula o custo por replay na planta escolhida e identifica a transferência.

Veja as instruções de [difusão linear/Brauer](experimentos_linear_brauer/README.md), da [variante polinomial](experimentos_mionet_ocp_pinns/README.md) e dos [operadores](comparacao_operadores_brauer/README.md) para treino, testes cruzados e pesos específicos. Dependências são NumPy, SciPy, PyTorch, Matplotlib e CasADi/IPOPT.
