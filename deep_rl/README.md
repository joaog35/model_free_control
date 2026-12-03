# TD3 e DDPG

`compare_ddpg_td3.py` treina Van der Pol e `pendulum_td3.py` treina o pêndulo. As avaliações e comparações usam os atores congelados com arquitetura e buffers do checkpoint. São necessárias NumPy, SciPy, PyTorch e Matplotlib, além de CasADi/IPOPT quando `methods` inclui `ipopt`.

| Preset | Desconto | Medição |
| --- | --- | --- |
| `A_g1` | 1 | Estado exato |
| `A_g099` | 0,99 | Estado exato |
| `B_g099` | 0,99 | Ruído gaussiano de medição pareado |
| `B_g098` | 0,98 | Ruído gaussiano de medição pareado |

Os padrões das chamadas abaixo são os atores `best.pt` selecionados pela validação da seed 10 de `results_ddpg_td3_measurement_noise/{vdp,pendulum}/A_g1/{td3,ddpg}/10/`. Nesta condição, os atores são os da comparação pareada original. Para as demais condições, use os presets pelo nome ou os JSONs junto aos atores das seeds 11 e 12 e variantes `last`. [pesos.json](pesos.json) liga cada par ao treino original. Os gráficos e tabelas históricos continuam nos diretórios de resultados e em [tabelas_custos_td3_ddpg.tex](tabelas_custos_td3_ddpg.tex). Os protocolos do ruído estão em [metodo_measurement_noise.md](metodo_measurement_noise.md).

```bash
D=deep_rl
for A in td3 ddpg; do
  python "$D/compare_ddpg_td3.py" --mode eval --algorithm "$A" --device cpu
  python "$D/pendulum_td3.py" --mode eval --algorithm "$A" --device cpu
  python "$D/compare_ddpg_td3.py" --mode train --algorithm "$A" --config "$D/vanderpol_${A}_curto.json" --checkpoint-dir /tmp/vdp-modelos
  python "$D/pendulum_td3.py" --mode train --algorithm "$A" --config "$D/pendulum_${A}_curto.json" --checkpoint-dir /tmp/pend-modelos
  python "$D/compare_ddpg_td3.py" --mode train_eval --algorithm "$A" --config "$D/vanderpol_${A}_curto.json" --checkpoint-dir /tmp/vdp-modelos --output-dir /tmp/vdp-avaliacao
  python "$D/pendulum_td3.py" --mode train_eval --algorithm "$A" --config "$D/pendulum_${A}_curto.json" --checkpoint-dir /tmp/pend-modelos --output-dir /tmp/pend-avaliacao
done
python "$D/evaluate_ddpg_td3.py" --compare --output-dir /tmp/vdp
python "$D/pendulum_evaluate.py" --compare --output-dir /tmp/pendulo

W="$D/results_ddpg_td3_measurement_noise/vdp/B_g099"
python "$D/evaluate_ddpg_td3.py" --config "$D/vanderpol_B_g099_10_best.json" --case 0 --output-dir /tmp/vdp-ruido \
  --td3-weights "$W/td3/10/best.pt" --ddpg-weights "$W/ddpg/10/best.pt"
python "$D/compare_ddpg_td3.py" --mode eval --algorithm td3 --config "$D/vanderpol_B_g099_10_best.json" --weights "$W/td3/10/best.pt"

W="$D/results_ddpg_td3_measurement_noise/pendulum/B_g098"
python "$D/pendulum_evaluate.py" --config "$D/pendulum_B_g098_10_best.json" --case 0 --output-dir /tmp/pendulo-ruido \
  --td3-weights "$W/td3/10/best.pt" --ddpg-weights "$W/ddpg/10/best.pt"
```

Para mudar condições, copie um preset e edite `initial`, os parâmetros de `plant`, o horizonte `T` e `dt` em segundos. No pêndulo, ângulo e velocidade angular usam rad e rad/s, e `u_max` é um limite de torque. O custo de rastreamento é o custo do problema original em torno da origem. `J_gamma` e `J_1` incluem o passo de tempo. As legendas seguem o desconto do preset. Para as mesmas condições, os métodos recebem a mesma realização selecionada por `measurement.seed`, caso e réplica. `measurement.sigma` está nas unidades dos estados.

`training_config` pode apontar para um JSON único ou para um por método. Um arquivo de treino especifica parâmetros da planta de treino, seeds, replay, exploração, atualizações, validação e seleção. Os JSONs junto aos checkpoints documentam os valores históricos. Os JSONs `*_curto.json` apontam para orçamentos pequenos independentes. O treino TD3/DDPG inicia replay e otimizadores novos. Para inicializar atores e críticos, use `--initialization warm_start --initial-checkpoint CAMINHO` com um checkpoint completo da mesma arquitetura. Use `--device cuda:0` para GPU. Os presets `*_comparacao_curta.json` recalculam IPOPT no mesmo horizonte dos dois atores.

Para regenerar em outra pasta, execute `python deep_rl/plot_td3_study.py --results DIRETORIO_DA_EXECUCAO --output-dir /tmp/figuras-rl`. Os protocolos arquivados completos continuam nos scripts de avaliação e de relatórios de cada estudo.

## JSONs principais e opções padrão

Use [vanderpol.json](vanderpol.json) para o oscilador e [pendulo.json](pendulo.json) para o pêndulo. Edite `plant`, `initial` e `measurement.enabled` para executar o teste desejado com os mesmos atores. `false` é o padrão nos dois JSONs. Com `true`, o vetor `measurement.sigma` tem desvios padrão de `[0.02,0.02]` para Van der Pol e `[0.02,0.05]` para o pêndulo, salvo edição. O ruído é pareado entre TD3 e DDPG, com seeds padrão 91021 e 91022. A dinâmica recebe a ação calculada a partir da observação, mantendo o estado físico sem ruído de processo.

```bash
python deep_rl/evaluate_ddpg_td3.py --config deep_rl/vanderpol.json --output-dir /tmp/vdp
python deep_rl/pendulum_evaluate.py --config deep_rl/pendulo.json --output-dir /tmp/pendulo
python deep_rl/plot_td3_study.py --results DIRETORIO_IMPRESSO --output-dir /tmp/rl-figuras
```

| Opção | Padrão |
| --- | --- |
| `--config` | `deep_rl/vanderpol.json` ou `deep_rl/pendulo.json`, conforme o script |
| `--case` | Ausente; a condição é `initial` no JSON |
| `--compare` | Seleciona o comparador por JSON com o preset padrão quando omitido `--config` |
| `--mode`, `--algorithm` | `eval` na interface por modos e `td3` como primeiro método |
| `--weights`, `--td3-weights`, `--ddpg-weights` | Atores originais da seed 10 em `A_g1` para o JSON principal |
| `--device` | `cpu` |
| `--output-dir`, `--checkpoint-dir` | `runs/results` e `runs/checkpoints` |
| `--initialization`, `--initial-checkpoint` | `scratch` e nenhum arquivo |
| `--results` | Obrigatório na regeneração; por padrão reaplica PNG/PDF a 160 dpi do JSON salvo |

Para usar os modelos já treinados com ruído ou outro desconto, selecione os presets históricos da tabela. Para mudar somente a medição do teste, edite `measurement` no JSON principal.
