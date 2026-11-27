# Treinamento completo da DeepONet em malha fechada

Execução em CPU, float64, semente 10. Arquitetura mantida: branch [1,z], trunk tanh 3×64. Referência fixa mantida da configuração de exemplo, com modos espaciais 1 e 2, amplitudes 0,3 e 0,1 e frequências 0 e 1 Hz.

Malha: 40 células, 39 coeficientes espaciais de estado e 40 controles. Horizonte T=2 s, dt=0,01 s, 200 passos. 128 condições iniciais de treino, 24 de validação e 24 de teste. Condições separadas antes da extração dos exemplos. Controle irrestrito, desconto 0,99 por passo e peso terminal 0,03.

Foram executadas 1.200 épocas Adam e duas rodadas DAgger de 400 épocas cada, seguidas de refinamento L-BFGS com limite de 1.000 iterações internas. Dados iniciais: 76.800 exemplos, incluindo duas perturbações senoidais por estado. Cada DAgger acrescentou 25.600 exemplos; total final: 128.000. Validação escolheu o checkpoint pelo menor gap médio absoluto de custo. O teste foi utilizado somente na avaliação.

A MSE foi calculada por estatísticas suficientes agrupadas no tempo para reduzir o custo computacional da branch afim. Testes verificaram igualdade da loss e de seus gradientes com a MSE direta, tolerância 1e-12. O cache da trunk preserva a atualização da branch com o novo estado em cada passo; foi comparado com a avaliação direta da rede.

## Resultados nas 24 condições de teste

| Medida | Valor |
|---|---:|
| Custo médio da rede | 0.258271821 |
| Custo médio ótimo | 0.257447584 |
| Gap absoluto médio | 0.000824237 |
| Média dos gaps relativos individuais | 0.4588% |
| Mediana dos gaps relativos | 0.3872% |
| Maior gap relativo | 1.4829% |
| Média do RMSE da ação nos estados da rede | 0.00655673 |

A média dos gaps relativos é a média de (J_rede-J_otimo)/J_otimo por condição; difere da razão entre os custos médios.

Caso representativo (primeiro ID de teste, sem seleção posterior): J_rede=0.419946450, J_otimo=0.419285645, gap=0.1576%. Com a mesma perturbação no tempo t=1 s para ambos os controladores, o gap foi 0.1559%.

O ótimo é a política Riccati discreta com seguimento de referência. O IPOPT foi conferido no mesmo problema nos tempos 0, 1 e 1,99 s; maior diferença no primeiro campo de controle: 3,109e-14. Ambas as soluções usam a mesma discretização FEM/Euler implícito, quadratura e custo terminal. O dt desta execução é 0,01 s; o baseline do projeto permite outras configurações, inclusive 0,0025 s, mas não foram misturadas discretizações nesta comparação.

## Gráficos

Espaço no eixo horizontal, tempo no vertical e controle pela cor. Rede e ótimo compartilham limites de cor; o painel da diferença tem escala própria. Cada controlador usa os estados da sua própria trajetória em malha fechada, partindo da mesma condição inicial. O RMSE de ação nas métricas usa o ótimo avaliado nos mesmos estados visitados pela rede.

- [Horizonte completo](evaluation/representative_control_maps.png)
- [Ampliação inicial, 0 a 0,2 s](evaluation/representative_control_maps_initial.png)
- [Após transiente, 0,05 a 2 s](evaluation/representative_control_maps_after_transient.png)
- [Cenário com perturbação](evaluation/disturbance_control_maps.png)
- [Erro de seguimento com perturbação](evaluation/disturbance.png)
- [Curvas de treinamento](learning_curves.png)
- [Custos por condição de teste](test_cost_comparison.png)

Também há versões PDF e mapas para todos os 24 casos de teste. O pico inicial de controle domina a escala do horizonte completo; as ampliações tornam visíveis os controles menores durante o restante do horizonte.

## Reprodução

A partir da raiz do repositório:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl-feedback python magnetic_diffusion_feedback.py train --config config_deeponet_feedback_full.json --device cpu --output results_deeponet_feedback_full
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl-feedback python magnetic_diffusion_feedback.py refine --checkpoint results_deeponet_feedback_full/best.pt --output results_deeponet_feedback_full --device cpu --steps 1000
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl-feedback python magnetic_diffusion_feedback.py evaluate --checkpoint results_deeponet_feedback_full/best.pt --output results_deeponet_feedback_full/evaluation --device cpu
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl-feedback python report_deeponet_feedback.py results_deeponet_feedback_full
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl-feedback python -m unittest test_deeponet_feedback -v
```

Dois testes passaram. A avaliação independente recarregou o checkpoint e reproduziu as métricas do refinamento. `best.pt` contém o modelo final; `adam_best.pt` preserva o modelo anterior ao refinamento. `config.json` registra o treino Adam/DAgger e o JSON do checkpoint também registra o refinamento. `training.log`, `refinement.log`, `training_metrics.json`, `refinement_metrics.json`, `report_summary.json` e `evaluation/metrics.json` registram a execução.
