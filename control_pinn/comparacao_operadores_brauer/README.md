# MIONet, PNO e FNO na planta Brauer

`operadores.json` contém o caso ilustrativo de três modos. A MIONet desta comparação vem de `../experimentos_pontryagin/brauer/treino_T2/best.pt`. FNO e PNO vêm de `../neural_operators/results/{fno,pno}/last.pt`, com seus próprios buffers e configurações. Os três treinos arquivados usam seed 10. A configuração, custos, tempos, figuras e conjuntos ID/amplitude/frequência e grade estão no [relatório original](report.md).

MIONet e FNO computam a ação com os perfis do estado obtido no rollout e da referência. A PNO aprende valor/coestado e constrói a ação com a condição de estacionariedade, a matriz de ação da planta e o passo FEM. O custo usa a mesma quadratura, fonte, malha e convenção para os três métodos. O protocolo dos pesos PNO/FNO exige referência estática e a malha, as escalas e o relógio compatíveis com o treino.

```bash
C=control_pinn/comparacao_operadores_brauer
N=control_pinn/neural_operators
for A in mionet pno fno; do
  python "$N/run.py" --mode eval --algorithm "$A" --device cpu
done
for A in pno fno; do
  python "$N/run.py" --mode train --algorithm "$A" --config "$C/treino_curto.json" --checkpoint-dir /tmp/operadores-pesos
  python "$N/run.py" --mode train_eval --algorithm "$A" --config "$C/treino_curto.json" --checkpoint-dir /tmp/operadores-pesos --output-dir /tmp/operadores
done
python "$N/run.py" --mode train --algorithm mionet --config "$C/mionet_curto.json" --checkpoint-dir /tmp/operadores-pesos
python "$N/run.py" --mode train_eval --algorithm mionet --config "$C/mionet_curto.json" --checkpoint-dir /tmp/operadores-pesos --output-dir /tmp/operadores

python "$C/avaliar_operadores.py" --compare --output-dir /tmp/comparacao-operadores
python "$C/avaliar_operadores.py" --config "$C/operadores.json" --output-dir /tmp/comparacao-operadores \
  --mionet-weights control_pinn/experimentos_pontryagin/brauer/treino_T2/best.pt \
  --fno-weights "$N/results/fno/last.pt" --pno-weights "$N/results/pno/last.pt"
python "$N/run.py" --mode eval --algorithm pno --weights "$N/results/pno/last.pt"
python "$C/relatorio_operadores.py" --results DIRETORIO_DA_EXECUCAO --output-dir /tmp/operadores-figuras
```

Para outros perfis, copie `operadores.json` e edite `initial` e `reference`, ou escolha o identificador de `casos.json` com `--case`. Os padrões de unidades e opções gráficas seguem o [experimento linear/Brauer](../experimentos_linear_brauer/README.md). Os comandos históricos `avaliar_operadores.py --output DESTINO` e `avaliar_operadores.py --output DESTINO --report-only` operam sobre o protocolo completo e seus resultados.

O treino de FNO/PNO usa `dataset`, o `config.json` ao lado dele e `dataset_signature`. O treino PNO usa os rollouts próprios para os alvos de valor e coestado. A FNO usa ações IPOPT do arquivo de supervisão. `training_config` controla arquitetura, seed, lotes, taxas de aprendizado, épocas e rodadas. Para prosseguir de um `last.pt` de treino com estado do otimizador e RNG, use `--initialization resume --initial-checkpoint CAMINHO` com orçamento ampliado no JSON. A forma posicional e as dependências estão descritas em [neural_operators](../neural_operators/README.md). Use `--device cuda:0` com PyTorch CUDA.
