# Difusão não linear com lei polinomial

O preset `polynomial.json` usa o FEM polinomial original. A MIONet é `../results_mionet_supervised_full/best.pt`, selecionada na época 2570 com a arquitetura, as Fourier features e os normalizadores do checkpoint. A PINN usa `dados/caso_1_OCP-PINN.pt` por padrão e tem seed 817. Os perfis e pesos dos demais casos estão em `casos.json` e `pesos.json`. As figuras de referência, campo, erros, controles e generalização estão em [resultados_mionet_ocp_pinns.md](resultados_mionet_ocp_pinns.md) e em `figuras/`.

```bash
C=control_pinn/experimentos_mionet_ocp_pinns
python "$C/avaliar.py" --mode eval --algorithm mionet --device cpu
python "$C/avaliar.py" --mode eval --algorithm ocp-pinn --device cpu
python "$C/avaliar.py" --mode eval --algorithm ocp-pinn --config "$C/polynomial_caso_4.json" \
  --weights "$C/dados/caso_4_OCP-PINN.pt" --output-dir /tmp/polinomial-caso4
python "$C/avaliar.py" --compare --output-dir /tmp/polinomial
python "$C/avaliar.py" --compare --config "$C/polynomial_caso_4.json" --output-dir /tmp/polinomial \
  --mionet-weights control_pinn/results_mionet_supervised_full/best.pt --ocp-pinn-weights "$C/dados/caso_4_OCP-PINN.pt"
python "$C/avaliar.py" --mode train --config "$C/mionet_polinomial_curto.json" --checkpoint-dir /tmp/polinomial-pesos
python "$C/avaliar.py" --mode train_eval --config "$C/mionet_polinomial_curto.json" \
  --checkpoint-dir /tmp/polinomial-pesos --output-dir /tmp/polinomial
python "$C/avaliar.py" --mode train_eval --algorithm ocp-pinn --config "$C/polynomial_caso_4.json" \
  --checkpoint-dir /tmp/polinomial-pesos --output-dir /tmp/polinomial
python "$C/relatorio.py" --results DIRETORIO_DA_EXECUCAO --output-dir /tmp/polinomial-figuras
```

Para mudar o caso, copie um preset e edite `initial`, `reference`, `beta` e `problem`. `training_config` aponta para o JSON do treino supervisionado original. Em treino de PINN, `pinn.max_iter` limita o L-BFGS. A avaliação de uma PINN com pesos de outro caso aplica as ações em malha aberta na planta do JSON e registra a transferência. `--device cuda:0` seleciona GPU compatível. Unidades, saídas, condições e janelas de gráficos seguem o [experimento linear/Brauer](../experimentos_linear_brauer/README.md).
