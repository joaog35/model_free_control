# Difusão magnética linear e de Brauer

O FEM original usa potencial normalizado `z` em nós interiores, potencial zero nas bordas e ação normalizada `u` por célula. O campo físico é `B_y = -a_s d_x z` em tesla e a densidade de corrente de controle é `j_s u` em A/m². A evolução sem controle conserva a fonte externa e fixa `u=0`.

| Preset | MIONet | OCP-PINN | Figuras e resultados |
| --- | --- | --- | --- |
| `linear.json` | `linear/treino_T2/best.pt` | `linear/dados/caso_1_OCP-PINN.pt` | `linear/figuras` |
| `brauer.json` | `brauer/treino_T2/best.pt` | `brauer/dados/caso_1_OCP-PINN.pt` | `brauer/figuras` |
| `*_T10_*.json` | `treino_T10/best.pt` ou `treino_T10/refined/best.pt` da planta | Caso T2 selecionado explicitamente para replay, quando aplicável | [Comparação e ablação](comparacao_linear_brauer.md) |

A seleção T2/T10 consta em `identificacao_checkpoints.json` de cada planta. A seed da MIONet é 10, a de amostragem de treino 52731, a de validação 69433, a de teste 20261123 e a da PINN 817. `pesos.json` e os arquivos `*.caso.json` associam os pesos puros das PINNs aos casos originais. Para os quatro casos, use `--case caso_1` a `--case caso_4` ou os respectivos presets.

```bash
C=control_pinn/experimentos_linear_brauer
for P in linear brauer; do
  python "$C/treino.py" --mode eval --algorithm mionet --config "$C/$P.json" --device cpu
  python "$C/treino.py" --mode eval --algorithm ocp-pinn --config "$C/$P.json" --device cpu
done

# Planta Brauer com normalizadores e pesos da MIONet linear.
python "$C/treino.py" --mode eval --algorithm mionet --config "$C/brauer.json" \
  --weights "$C/linear/treino_T2/best.pt" --output-dir /tmp/linear-em-brauer
# Planta linear com normalizadores e pesos da MIONet Brauer.
python "$C/treino.py" --mode eval --algorithm mionet --config "$C/linear.json" \
  --weights "$C/brauer/treino_T2/best.pt" --output-dir /tmp/brauer-em-linear

python "$C/treino.py" --mode train --algorithm mionet --config "$C/mionet_curto.json" --checkpoint-dir /tmp/difusao-pesos
python "$C/treino.py" --mode train_eval --algorithm mionet --config "$C/mionet_curto.json" --checkpoint-dir /tmp/difusao-pesos --output-dir /tmp/difusao-resultados
python "$C/treino.py" --mode train --algorithm ocp-pinn --config "$C/pinn_curto.json" --checkpoint-dir /tmp/difusao-pesos
python "$C/treino.py" --mode train_eval --algorithm ocp-pinn --config "$C/pinn_curto.json" --checkpoint-dir /tmp/difusao-pesos --output-dir /tmp/difusao-resultados

python "$C/executar.py" --config "$C/brauer.json" --case caso_4 --output-dir /tmp/campo-e-controle
python "$C/executar.py" --config "$C/brauer_caso_4.json" --output-dir /tmp/campo-e-controle \
  --mionet-weights "$C/brauer/treino_T2/best.pt" --ocp-pinn-weights "$C/brauer/dados/caso_4_OCP-PINN.pt"

python "$C/relatar.py" --results DIRETORIO_DA_EXECUCAO --config "$C/graficos_execucao.json" --output-dir /tmp/controle-janelado
```

`problem` define comprimento em m, malha, `T,dt` em s, condutividade em S/m, `potential_scale` em T·m, `magnetic_field_scale` em T, `current_density_scale` em A/m² e limites em unidades normalizadas. No preset T2, há 24 elementos, 23 estados, 33 sensores da referência, passo 0,02 s e horizonte 2 s. A fonte é `forcing_amplitude * current_density_scale`, com modo e frequência configuráveis. Na planta linear a relutividade é `1/(MU_0*relative_permeability)`. Em Brauer, `brauer_coefficients` contém os três coeficientes de `k1 exp(k2 B²) + k3`. A permeabilidade de baixo campo deve ser consistente com `k1+k3`. Os pesos do custo, o desconto, a convenção `sum` ou `integral` e o termo terminal estão em `problem`.

Copie o preset para escolher `initial` e `reference` como vetores nos nós interiores, séries de modos `{"1": 0.8, "2": 0.2}` ou arquivos NPY. A referência pode conter a malha completa de tempo × nós, ou usar amplitudes, fases e frequências de `problem` quando se omite `reference`. A MIONet usa o estado obtido pela própria ação. A malha, as escalas e os sensores do checkpoint precisam ser compatíveis. O JSON da planta de avaliação é independente dos dados usados no treinamento.

A PINN aplica uma programação em malha aberta. Ao mudar planta, condição inicial, referência ou horizonte, a avaliação marca `transferencia_replay` e registra eventual extrapolação do tempo de treino. O custo vem da aplicação das ações à planta FEM. A previsão de estado da PINN fica no NPZ para diagnóstico. Para obter outra solução de caso, use `train` ou `train_eval`. As opções L-BFGS, seed e arquitetura da PINN pertencem a `pinn`; `training_config` da MIONet contém distribuição de perfis, tamanhos dos lotes de dados, redes, normalização, perdas e épocas. Ambos aceitam `warm_start` com `--initial-checkpoint` compatível e novo otimizador.

A comparação resolve IPOPT nas condições da chamada. As figuras distinguem erro contra a referência de erro contra IPOPT. Edite `plots.formats`, `dpi`, `physical_control` e `window` para escolher formatos, resolução, unidades, limites `time` e `space`, `positions` e `instants`. As legendas do controle janelado usam o custo do horizonte completo. Os scripts históricos `executar.py` e `relatar.py` conservam as chamadas antigas para protocolos arquivados. Dependências e seleção CPU/GPU constam no [README principal](../../README.md).
