## Protocolo

O Grupo A é determinístico, com γ = 1 e 0,99. O Grupo B usa dinâmica determinística e medições com ruído, com γ = 0,99 e 0,98. Jγ compara algoritmos dentro da mesma condição. J₁ mantém o custo físico em todas as condições. Não há busca de hiperparâmetros. Os treinos novos foram encaminhados às duas RTX 5090, em até dois processos por GPU. Em γ = 1 sem ruído, foram copiadas as seis execuções por sistema do estudo anterior, com os mesmos orçamentos, sementes e validações.

Foram usados os orçamentos de 250 mil (`slow`) e 100 mil (`tau_fast`) interações para Van der Pol e pêndulo, respectivamente, a cada semente 10, 11 e 12. O ator usa 400 e 300 unidades, ReLU, BatchNorm com estatísticas fixas e centragem dos logits no equilíbrio antes da tanh. Cada crítico tem 400 e 300 unidades, recebe a ação após a primeira camada, divide a observação por 2 e a ação por 4. As camadas internas têm inicialização uniforme ±1/√fan-in, as saídas ±0,003. Adam usa 3×10⁻⁵ no ator e 10⁻³ no crítico, sem calendário, weight decay ou clipping. O replay guarda a ação já limitada e pares de observações consecutivas. A capacidade é 10⁶, com amostra uniforme de 64 com reposição e alvo de um passo. O aquecimento tem mil ações uniformes. O OU usa σ = 0,5, θ = 0,15 e passo interno 1 e é zerado a cada bloco. Os alvos usam bootstrap após truncamentos. Ambos recebem somente a observação corrente e o OU é desligado na avaliação.

O DDPG usa um crítico e faz atualizações do ator e dos alvos a cada rodada. O TD3 usa dois críticos e o mínimo dos alvos, com atraso 2. A suavização de ação alvo do TD3 é zero em todas as condições. Por atualização dos alvos, τ = 0,001 no Van der Pol e 0,005 no pêndulo. A aprendizagem usa apenas as transições coletadas.

- **Van der Pol.** μ = 1, Δt = 0,01 s e RK4 float32, ação em [−4, 4]. Custo Δt·[2(x₁²+x₂²)+u²]. Resets uniformes em [−2,2]² e blocos de 500 passos. A medição é o estado físico somado a dois erros gaussianos independentes com σ = (0,02, 0,02).
- **Pêndulo.** m = l = 1, g = 9,81, b = 0,1, Δt = 0,02 s, torque em [−2, 2] N·m, topo em θ = 0 módulo 2π. Custo Δt·[2(1−cos θ)+0,1ω²+0,01u²]. Resets uniformes em [−π,π] × [−2,2] e blocos de 500 passos. RK4 na coleta e validação, DOP853 de passo fixo no teste histórico. Os desvios padrão de sensor são 0,02 rad e 0,05 rad/s. Os erros são adicionados a θ e ω antes da formação de (sin θmed, cos θmed−1, ωmed).

As recompensas e as métricas usam o estado verdadeiro e a ação aplicada. Cada observação de chegada é reutilizada no passo seguinte dentro do bloco e no replay. A chegada do último passo ainda é medida para bootstrap. O reset inicia uma nova observação. Os geradores históricos independentes de inicialização (PyTorch), reset (NumPy), replay (NumPy), ações uniformes (seed+2) e OU (seed+1) foram preservados. A medição usa um gerador NumPy separado. Seeds de treino são 71000+seed no Van der Pol e 71100+seed no pêndulo. Para validação e teste, são 81021 e 91021 no Van der Pol e 81022 e 91022 no pêndulo. Os bancos de avaliação repetem os mesmos erros entre métodos, sementes, checkpoints e descontos no Grupo B.

O calendário de validação usa avaliações a cada 10 mil interações. No Van der Pol, primeiro vêm as falhas e depois a média com peso igual de domínio e perturbações de J₁ + 4 vezes a taxa de custo no quinto final, durante 80 s. O pêndulo usa o custo descontado médio em 10 s. Na condição ruidosa, cada caso tem três realizações fixas para seleção. O primeiro checkpoint prevalece no empate. O teste usa respectivamente 38 e 16 condições históricas e doze realizações por condição inicial quando ruidoso. As avaliações limpas têm uma realização. Melhor e final usam os mesmos pontos e realizações.

O sucesso do Van der Pol exige norma ≤0,001 no quinto final, e o do pêndulo exige erro angular periódico <0,1 rad e velocidade absoluta <0,2 rad/s no último segundo. Isso é calculado no estado verdadeiro. Saturação conta ações com módulo a menos de 10⁻⁵ do limite. Valores não finitos, e norma acima de 100 no Van der Pol, contam como falhas com custo infinito. O DP entre realizações é zero por convenção nas condições determinísticas.

As figuras sobrepõem os algoritmos na semente 10 e usam o primeiro caso do conjunto fixo e a realização de teste de índice zero. A comparação numérica usa as três sementes e todos os casos e realizações. No pêndulo, θ₀ = 2,65 rad e ω₀ = −3,50 rad/s. Essa velocidade fica fora dos resets originais. A série angular é contínua e o torque é mostrado por degraus. O IPOPT nominal determinístico aparece nos painéis compatíveis do pêndulo, com γ = 1 e 0,99, usando a referência histórica de 10 s. Em medições ruidosas, ele é uma referência nominal de problema determinístico. Na [figura atualizada do pêndulo](figuras_melhores/pendulum_ruido_medicao.png), o painel de γ = 0,98 inclui uma nova referência nominal para a mesma condição inicial, passo e limites. O custo numérico é 3.4117684253, com seis inicializações aceitas e verificação por reaplicação. [Diagnósticos do IPOPT](pendulum/B_g098/nominal_ipopt.json). Os gráficos e métricas foram obtidos após a seleção dos checkpoints.

Nas figuras atualizadas do Van der Pol, o IPOPT nominal usa o mesmo caso de 80 s, custo por etapa, limites e mapa RK4, em precisão dupla. A referência foi resolvida separadamente para γ = 1, 0.99 e 0.98, com custos 7.391464, 3.209102 e 1.869052, respectivamente. As duas inicializações de cada problema foram aceitas pelo solver. O painel ruidoso de γ = 0.99 usa a mesma referência nominal do painel limpo. Os dois sistemas usam DDPG em azul contínuo, TD3 em verde tracejado e IPOPT em laranja. [γ = 1](vdp/A_g1/nominal_ipopt.json) · [γ = 0.99](vdp/A_g099/nominal_ipopt.json) · [γ = 0.98](vdp/B_g098/nominal_ipopt.json)

## Reproduzir

Use um diretório novo. Os valores das intensidades podem ser alterados com `--vdp-sigma` e `--pendulum-sigma` na inicialização. Os arquivos de execução registram configuração e origem. Cada avaliação contém métricas por rollout, agregados por semente e arquivos NPZ com estados e ações para cada checkpoint.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR=/tmp/ddpg_td3_mpl
OUT=deep_rl/results_ddpg_td3_measurement_noise_repro
python deep_rl/measurement_noise_study.py "$OUT" --init
bash deep_rl/run_measurement_noise.sh "$OUT"
python deep_rl/evaluate_measurement_noise.py "$OUT"
python deep_rl/pendulum_nominal_reference.py "$OUT"
for COND in A_g1 A_g099 B_g098; do
  python deep_rl/vdp_nominal_reference.py "$OUT" "$COND"
done
python deep_rl/evaluate_measurement_noise.py "$OUT" --best-figures "$OUT/figuras_melhores"
python deep_rl/report_measurement_noise.py "$OUT"
(cd deep_rl && python -m unittest -v test_measurement_noise test_matched_ddpg test_td3_termination)
```
