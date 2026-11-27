# Relatório diagnóstico da MIONet em malha fechada

## Escopo, checkpoints e auditoria do sinal

Benchmark: difusão magnética, T=2 s, dt=0,0025 s, 800 passos e 40 elementos.
Doze casos fixos de validação da partição original (seed do dataset 42), na ordem:
29, 30, 9, 85, 80, 31, 72, 19, 4, 40, 11, 0. Seed do diagnóstico: 20261114.
Os mesmos casos, condições iniciais e referências são usados em todos os rollouts.
O cálculo diagnóstico usa float64 e matrizes FEM reconstruídas em float64 para
reduzir cancelamento em diferenças de um passo. Os pesos originais float32 são
convertidos para float64; não se altera a política por treino nessa avaliação.
Os custos podem diferir dos logs originais no arredondamento.

- Política anterior: `results_sampling/full/adaptive/mionet.pt`.
- Candidata selecionada: `results_hamiltonian/full_run/both/mionet.pt`, época 130.
- Crítico persistido: `results_hamiltonian/full_run/both/value_critic.pt`, última avaliação da época 1000.
- Configuração: `results_hamiltonian/full_run/both/config_mionet_resolved.json`.
- Logs: `results_hamiltonian/full_run/both/loss_history.csv`, `validation_history.csv`, `training_summary.json`, `both.log` na pasta da execução.
- Hashes, casos e tolerância: `results_hamiltonian/diagnostico/inputs.json`.

**Limitação histórica:** não foi arquivado o crítico da época 130. Portanto,
não é possível reconstituir exatamente o delta_H histórico desse checkpoint.
O crítico persistido ainda avalia a mesma política anterior congelada, mas seus
pesos/cobertura são os da época 1000. O diagnóstico o identifica como
`saved_epoch1000`, sem atribuir seus erros ao crítico da época 130.
Um segundo crítico (`refit_diagnostic`) foi reavaliado com 2000 passos, mesma
política anterior e vizinhanças da candidata selecionada em quatro casos de TREINO.
Nenhum alvo de validação foi usado nesse ajuste; metadados em `critic_refit/metadata.json`.
Esse segundo crítico é um teste diagnóstico, não o crítico histórico faltante.

A expressão efetiva, em `mionet_hamiltonian.py:improvement` e
`HamiltonianRound.terms`, é:

```text
S_i(z,k,u) = ell_k(z,u) + gamma * V_i(k+1, F_k(z,u), ref_futura_seguinte)
delta_H = S_i(z,k,u_candidata) - S_i(z,k,u_anterior)
loss_extra = 1 * mean(delta_H) + 10 * mean(relu(delta_H))
```

No terminal usa-se Phi diretamente. Não entra coestado reconstruído nessa ReLU.
A rede de coestado permanece nos termos auxiliares da loss atual.
O núcleo de comparação simula F_k explicitamente: não usa aproximação B*u
nem supõe afinidade no estado/controle. `continuation_comparison` recebe
callbacks de transição, custos e políticas e foi testado também com F não linear.

Custo imediato escalar do perfil inteiro:
`ell = stage_multiplier * (erro' Q erro + r/n_cells * sum(u²))`.
`Phi = stage_multiplier/dt * terminal_weight * erro_N' Q erro_N`.
Neste benchmark gamma=1, convenção `sum`, terminal_weight=0, limites ±1.
Não há normalização adicional de delta_H nem divisão por dt.
A ReLU é aplicada por transição antes da média. A ação anterior não tem gradiente;
o crítico tem parâmetros congelados, preservando a derivada em seu sucessor novo.

Pesos da loss atual: controle=1.0, estado=1.0, custo=0.25, gap²=0.25, otimalidade=0.1. Escala de custo=1.01733983; escala de ação=1.00000000. Controle e otimalidade são divididos pela escala de ação ao quadrado; estado/custo pela escala de custo; gap² pela escala de custo ao quadrado. Warmup=0, ramp=0: fator físico ativo desde o início. Replay com custo a cada 4 atualizações; nos demais passos esse custo não contribui. Clipping global de gradiente=1.0. A amostragem adaptativa tem warmup próprio de 5 épocas, diferente do aquecimento da loss.

O crítico tem normalização de entradas por RMS com piso 0,01 e escala de saída 0.372167, fixadas na primeira época. Isso não normaliza delta_H na loss. O crítico reavaliado usa os casos de treino [69, 1, 48, 3] e teve RMSE reservado 0.011117; essa reserva é temporalmente correlacionada e mede interpolação.

No experimento original, o RMSE reservado do crítico era 0.033776 na época selecionada e 0.007671 na época 1000. Os logs desses erros existem; os pesos da época selecionada não.

## 1. Custos pareados nos mesmos casos

| Caso | Anterior | Candidata | IPOPT | Candidata − anterior |
|---|---:|---:|---:|---:|
| 29 | 0.773609 | 0.544356 | 0.441539 | -0.229253 |
| 30 | 2.202018 | 2.567439 | 0.914277 | 0.365421 |
| 9 | 3.935471 | 3.375669 | 2.145608 | -0.559803 |
| 85 | 1.299250 | 1.059559 | 0.233418 | -0.239691 |
| 80 | 2.570120 | 2.408799 | 2.340052 | -0.161321 |
| 31 | 1.678362 | 1.780904 | 1.336561 | 0.102542 |
| 72 | 4.064286 | 4.731654 | 2.591925 | 0.667368 |
| 19 | 2.112614 | 3.111078 | 0.471974 | 0.998464 |
| 4 | 1.867843 | 1.411531 | 0.957637 | -0.456312 |
| 40 | 2.070904 | 1.201332 | 0.905931 | -0.869572 |
| 11 | 0.332702 | 0.227202 | 0.190560 | -0.105500 |
| 0 | 1.419066 | 1.336897 | 0.480025 | -0.082168 |
| **Média** | 2.027187 | 1.979702 | 1.084125 | -0.047485 |
| **Mediana** | 1.969373 | 1.596217 | 0.910104 | -0.133410 |

A candidata reduz o custo em 8/12 casos. A mediana da diferença é pareada; não é a diferença entre medianas. Diferenças por caso e gaps contra IPOPT: `costs.csv`.

Gap anterior−IPOPT: média 0.943062, mediana 1.002436. Gap candidata−IPOPT: média 0.895576, mediana 0.640018.

## 2. Ordenação estimada versus continuação simulada

Em cada estado visitado pela anterior ou candidata, ambas as ações partem do
mesmo estado, passo e referência. Compara-se candidata por um passo + anterior
até T contra anterior desde o primeiro passo. O custo é relativo ao passo k,
com gamma e Phi completos. A janela adicional de oito passos dura 0,02 s:
a candidata age em malha fechada nessa janela, depois a anterior. Nessa extensão,
o estimador inclui custos simulados da janela e V_i no seu fim; não é a loss
histórica de um passo. No último passo há somente a janela de um passo.

Amostras k=0,1,4,12,24,40,60,79,80,160,400,720,799: oito instantes iniciais
(0–10%) e cinco posteriores. Para testar ações próximas, aplicam-se também
perturbações senoidais ±0,02 no primeiro perfil da anterior, projetadas em ±1.
Após esse primeiro passo a política anterior continua, inclusive no teste
com bootstrap após oito passos. Não são escolhas de ações obtidas via IPOPT.

Tolerância por comparação: `1e-7 + 1e-8*max(1,|J_a|,|J_b|)`.
Valores dentro da tolerância são empates. Concordância abaixo é entre pares
com ambos os sinais não nulos. Falsa penalidade: H>tol e ΔJ<−tol.
Piora que passa: H≤tol e ΔJ>tol (inclui empate estimado). A ReLU histórica usa
zero exato; a tolerância serve apenas à classificação diagnóstica.
Todos os pares, magnitudes, origens e empates estão em `ranking.csv`.

| Crítico | Trecho | Janela | n | Pares decisivos | Sinais corretos | Penaliza melhora | Deixa piora passar | Empates ΔJ / ΔH | Mediana abs(ΔJ) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| saved_epoch1000 | initial | 1 | 192 | 192 | 59.9% | 29 | 48 | 0 / 0 | 9.13e-04 |
| saved_epoch1000 | initial | 8 | 192 | 192 | 72.9% | 13 | 39 | 0 / 0 | 6.08e-03 |
| saved_epoch1000 | remaining | 1 | 120 | 120 | 69.2% | 18 | 19 | 0 / 0 | 3.30e-04 |
| saved_epoch1000 | remaining | 8 | 96 | 96 | 70.8% | 15 | 13 | 0 / 0 | 4.20e-03 |
| refit_diagnostic | initial | 1 | 192 | 192 | 53.1% | 23 | 67 | 0 / 0 | 9.13e-04 |
| refit_diagnostic | initial | 8 | 192 | 192 | 50.0% | 24 | 72 | 0 / 0 | 6.08e-03 |
| refit_diagnostic | remaining | 1 | 120 | 120 | 72.5% | 11 | 22 | 0 / 0 | 3.30e-04 |
| refit_diagnostic | remaining | 8 | 96 | 96 | 65.6% | 9 | 24 | 0 / 0 | 4.20e-03 |

Perturbações próximas, janela de um passo:

| Crítico | Trecho | Perturbação | n | Concordância decisiva | Penaliza melhora | Deixa piora passar |
|---|---|---|---:|---:|---:|---:|
| saved_epoch1000 | initial | perturb_plus | 192 | 41.7% | 62 | 50 |
| saved_epoch1000 | initial | perturb_minus | 192 | 43.8% | 33 | 75 |
| saved_epoch1000 | remaining | perturb_plus | 120 | 56.7% | 32 | 20 |
| saved_epoch1000 | remaining | perturb_minus | 120 | 56.8% | 19 | 32 |
| refit_diagnostic | initial | perturb_plus | 192 | 47.4% | 44 | 57 |
| refit_diagnostic | initial | perturb_minus | 192 | 57.3% | 38 | 44 |
| refit_diagnostic | remaining | perturb_plus | 120 | 53.3% | 23 | 33 |
| refit_diagnostic | remaining | perturb_minus | 120 | 52.5% | 33 | 23 |

![Ordenação estimada versus simulada](results_hamiltonian/diagnostico/delta_H_vs_delta_J.png)

Ações quase iguais (RMS da diferença <0,01): 6/312 pares. As perturbações admissíveis foram incluídas em todos os pares, cobrindo também esses casos.

## 3. Atividade e gradientes que chegam ao ator

Normas L2 dos gradientes dos termos **já ponderados**, antes de clipping,
no mesmo lote fixo de 64 estados de TREINO (75% nos primeiros 10%).
O custo de replay usa duas trajetórias de treino completas e suas referências.
`start` é cópia da anterior, `selected` é o ator da época 130, `short_1/8`
são cópias após 1/8 atualizações instrumentadas com supervisão + termo assinado
+ ReLU. Essa prova curta isola esses sinais; não reproduz todas as atualizações
de coestado e replay do treino completo. Usa o crítico persistido da época 1000
congelado e não substitui logs históricos. O gráfico também mostra atividade
real das 1000 épocas do experimento original.

| Momento | Fração ativa | Média abs(ΔH) | Norma ReLU ×10 | Norma assinado ×1 | Norma custo replay ×0,25 | Norma estado replay ×1 |
|---|---:|---:|---:|---:|---:|---:|
| start | 0.00% | 0.000e+00 | 0.00000 | 0.20342 | 16.18418 | 64.89639 |
| short_1 | 26.56% | 3.269e-03 | 0.39716 | 0.25831 | 9.93472 | 39.92478 |
| short_8 | 18.75% | 1.802e-02 | 0.04703 | 0.08628 | 5.56004 | 21.91442 |
| selected | 32.81% | 6.715e-03 | 0.40129 | 0.52238 | 6.17524 | 24.90874 |

Na candidata selecionada, a norma ReLU é 6.50% da norma do custo de replay quando esse custo está ativo. Comparações de norma não medem alinhamento nem cancelamento entre gradientes. O replay só entra a cada quatro passos; a ReLU entra em todos.

Ações idênticas deram delta_H=0 e ReLU=0. O termo assinado ainda tem derivada não nula nessa igualdade, como esperado: o ramo anterior está sem gradiente. Na candidata, o caminho isolado V(F(z,u)) teve norma 0.521777; com detach no sucessor, 0.000000. O gradiente da amostra com ReLU ativa foi 0.625514. Os parâmetros do crítico permaneceram congelados, sem gradiente acumulado. Não foi encontrado bloqueio do caminho de derivação.

![Atividade e gradientes](results_hamiltonian/diagnostico/atividade_gradientes_relu.png)

## 4. Onde o gap para IPOPT se forma

Para cada política e caso, reotimiza-se em k=0,40,80,200 a partir do estado
FEM realmente atingido. `solve_magnetic_ipopt(..., start=k)` preserva referência,
forçamento, T, limites e discretização originais. Custo restante tem desconto
relativo ao corte. G(k)=prefixo + gamma^k*sufixo − J_IPOPT completo.
O prefixo exclui Phi; no fim acrescenta-se gamma^N*Phi diretamente.
O endpoint k=0 foi resolvido novamente; k=N é calculado exatamente.
A fração usa cada gap final individual, somente acima de
`max(1e-7,100*tol_IPOPT*max(1,|J_IPOPT|))`.

| Política | Corte | G médio | Fração média do gap final | Fração mediana |
|---|---:|---:|---:|---:|
| previous | 0% | -0.000000 | -0.00% | -0.00% |
| previous | 5% | 0.107552 | 12.73% | 12.32% |
| previous | 10% | 0.194264 | 20.23% | 19.44% |
| previous | 25% | 0.362742 | 35.49% | 32.71% |
| previous | 100% | 0.943062 | 100.00% | 100.00% |
| candidate | 0% | -0.000000 | -0.00% | -0.00% |
| candidate | 5% | 0.112799 | 19.15% | 14.50% |
| candidate | 10% | 0.213726 | 26.91% | 25.86% |
| candidate | 25% | 0.425063 | 43.21% | 43.04% |
| candidate | 100% | 0.895576 | 100.00% | 100.00% |

Status dos cortes: {"terminal_exact": 24, "Solve_Succeeded": 96}. Todos os extremos aceitos foram verificados com tolerância de pelo menos 1e-6. Status, resíduos e tempos por solve estão em `gap_cuts.csv`; estados e primeiras ações em `solve_*.npz`.

![Gap comprometido por corte](results_hamiltonian/diagnostico/gap_por_corte.png)

## 5. Ajuste supervisionado curto e erro nos próprios estados

Uma cópia da candidata foi ajustada em quatro trajetórias de TREINO do IPOPT,
600 atualizações Adam, LR=1e-4, lote 128, 75% das amostras no início.
Coestado e crítico não são ajustados. Validação não participa da supervisão.
A comparação antes/depois usa TODOS os estados dessas trajetórias e dos
12 casos de validação, e separa início/restante. Saturação significa |u|≥0,95,
medida por componente de ação. A divisão de erros perto/fora do limite usa
a ação-alvo do IPOPT, evitando confundir saturação predita com a alvo.

| Conjunto | Trecho | Ator | RMS ação | Alvo perto do limite | Predição perto do limite | RMS perto do limite | RMS interior |
|---|---|---|---:|---:|---:|---:|---:|
| fit_train | initial | before | 0.06070 | 5.984% | 4.688% | 0.07373 | 0.05977 |
| fit_train | initial | after | 0.02066 | 5.984% | 4.672% | 0.05263 | 0.01667 |
| fit_train | remaining | before | 0.03248 | 0.000% | 0.000% | — | 0.03248 |
| fit_train | remaining | after | 0.01006 | 0.000% | 0.000% | — | 0.01006 |
| validation | initial | before | 0.13071 | 5.911% | 3.794% | 0.14512 | 0.12975 |
| validation | initial | after | 0.14858 | 5.911% | 3.979% | 0.17328 | 0.14688 |
| validation | remaining | before | 0.04246 | 0.000% | 0.000% | — | 0.04246 |
| validation | remaining | after | 0.03969 | 0.000% | 0.000% | — | 0.03969 |

| Caso | J antes | J após ajuste | IPOPT | Diferença pareada |
|---|---:|---:|---:|---:|
| 29 | 0.544356 | 0.567761 | 0.441539 | 0.023405 |
| 30 | 2.567439 | 3.002409 | 0.914277 | 0.434970 |
| 9 | 3.375669 | 4.633516 | 2.145608 | 1.257847 |
| 85 | 1.059559 | 1.030849 | 0.233418 | -0.028710 |
| 80 | 2.408799 | 2.423001 | 2.340052 | 0.014202 |
| 31 | 1.780904 | 1.836836 | 1.336561 | 0.055933 |
| 72 | 4.731654 | 5.386998 | 2.591925 | 0.655344 |
| 19 | 3.111078 | 4.171279 | 0.471974 | 1.060201 |
| 4 | 1.411531 | 1.297636 | 0.957637 | -0.113895 |
| 40 | 1.201332 | 1.073758 | 0.905931 | -0.127574 |
| 11 | 0.227202 | 0.273031 | 0.190560 | 0.045829 |
| 0 | 1.336897 | 1.428334 | 0.480025 | 0.091437 |

Média em malha fechada: 1.979702 → 2.260451; mediana pareada da alteração: 0.050881.

Em cada corte 5/10/25% da candidata selecionada, compara-se antes e depois
com a primeira ação IPOPT daquele MESMO estado. Além disso, os cortes do ator
ajustado são reotimizados em seus próprios estados, com status em
`solve_fitted_*.npz`. Assim não se usa a ação da trajetória ótima original
como alvo para um estado diferente.

| Origem dos estados | Ator | Corte | RMS da ação contra IPOPT reotimizado |
|---|---|---:|---:|
| selected_candidate_cuts | before | 5% | 0.369991 |
| selected_candidate_cuts | before | 10% | 0.354898 |
| selected_candidate_cuts | before | 25% | 0.289962 |
| selected_candidate_cuts | after | 5% | 0.368924 |
| selected_candidate_cuts | after | 10% | 0.359880 |
| selected_candidate_cuts | after | 25% | 0.300230 |
| fitted_actor_cuts | after | 5% | 0.382127 |
| fitted_actor_cuts | after | 10% | 0.379267 |
| fitted_actor_cuts | after | 25% | 0.336443 |

Comparação no mesmo instante, antes do ajuste (RMS agregado entre os 12 casos):

| Corte | Estados ótimos originais | Estados visitados, IPOPT reotimizado |
|---|---:|---:|
| 5% | 0.057946 | 0.369991 |
| 10% | 0.066670 | 0.354898 |
| 25% | 0.041579 | 0.289962 |

Saturação nos rollouts efetivos (componentes com |u|≥0,95):

| Ator | Primeiros 10% | Restante |
|---|---:|---:|
| anterior | 3.406% | 0.000% |
| candidata | 3.682% | 0.000% |
| ajustada | 4.008% | 0.000% |

Os 36 solves adicionais nos estados do ator ajustado convergiram: {'Solve_Succeeded'}. Status e resíduos também estão em `fitted_solve_status.csv`.

## 6. Conclusão e próximo teste

**Primeira alteração recomendada: treinar e validar o crítico pelas diferenças
entre ações, antes de aumentar beta ou trocar a arquitetura do ator.**

1. **O avaliador ainda ordena mal ações admissíveis.** No começo do horizonte,
   com o crítico persistido, só 59,9% dos 192 pares candidata/anterior de um passo
   tiveram sinal correto. Houve 29 penalizações de melhoras reais e 48 pioras
   deixadas passar. Para perturbações ±0,02, a concordância foi apenas 41,7% e
   43,8%. Esses efeitos não estão enterrados na tolerância: a mediana de |ΔJ|
   da candidata foi 9,13e-4, contra tolerância da ordem de 1e-7. Há sinal real,
   mas a diferença estimada é pouco confiável.
2. **Mais ajuste escalar do crítico não resolveu a ordenação.** A reavaliação
   de 2000 passos teve RMSE reservado de 0,01112 nos retornos, porém concordância
   inicial de só 53,1% e 67 pioras deixadas passar. Isso não prova que todo crítico
   falhará; mostra que reduzir o MSE escalar nesse conjunto estreito de quatro
   casos não basta para obter diferenças/derivadas úteis em validação. O crítico
   histórico da época 130 não foi preservado, de modo que essas medições não
   estabelecem qual foi sua taxa exata de erro durante o treino original.
3. **Não há bloqueio de gradiente; a escala é uma hipótese secundária.** O caminho
   V(F(z,u)) até o ator está ativo, desaparece ao destacar o sucessor e não
   atualiza os parâmetros do crítico. No lote da candidata, a norma da ReLU já
   ponderada é 0,401, ante 6,175 do custo e 24,909 do erro de estado de replay.
   Isso pode reduzir sua influência nos passos com replay, mas multiplicar um
   guardião que frequentemente erra o sinal pode piorar o controle. A comparação
   é local e anterior ao clipping global; não mede a direção resultante do update.
4. **A janela ajuda parcialmente, sem substituir um crítico melhor.** Oito passos
   (0,02 s) elevaram a concordância inicial do crítico persistido de 59,9% a 72,9%
   e a mediana do efeito simulado de 9,13e-4 a 6,08e-3. Ainda restaram 13 falsas
   penalizações e 39 pioras não penalizadas. O crítico reavaliado não melhorou
   com essa janela (50,0%). Portanto, uma janela maior deve ser validada por
   ordenação simulada, não assumida como correção universal.
5. **Há evidência forte de cobertura/generalização do ator.** A supervisão de
   quatro trajetórias reduziu o RMS inicial de treino de 0,06070 a 0,02066,
   mas piorou o RMS inicial de validação de 0,13071 a 0,14858 e o custo fechado
   médio de 1,97970 a 2,26045 (+14,18%). Aos 5% do horizonte, o erro da candidata
   nos estados ótimos é 0,05795; nos seus próprios estados, contra a ação IPOPT
   reotimizada ali, é 0,36999. A amostragem apenas sobre trajetórias ótimas não
   cobre bem as correções requeridas em malha fechada. Não é uma demonstração
   de incapacidade de representação: o ator conseguiu reduzir bastante o erro
   nas trajetórias usadas para ajuste; uma hipótese de teto arquitetural exigiria
   um teste de capacidade/convergência adicional.
6. **Saturação não explica a maior parte do problema.** No início, só 3,68% dos
   componentes do rollout da candidata estão acima de 95% do limite; no restante,
   a fração é zero. O erro continua no interior admissível. O gap também continua
   se formando depois do transitório: na candidata, a fração média comprometida
   é 19,1% aos 5%, 26,9% aos 10% e 43,2% aos 25% do horizonte. Essa média de razões
   não deve ser confundida com a razão entre gaps médios; G(k) mede o custo já
   inevitável se a continuação fosse ótima, não o custo acumulado bruto até k.

**Próximo ensaio concreto:** manter ator, política anterior, alpha/beta e orçamento
do ator fixos. Acrescentar ao ajuste do crítico um alvo contrastivo baseado em
continuações simuladas da política anterior: para pares de sucessores obtidos
por F_k(z,u_a) e F_k(z,u_b), supervisionar a diferença de retornos (ou da margem
S_i(u_a)−S_i(u_b)), além do valor escalar. Usar ações da candidata e perturbações
admissíveis, cobrindo início e restante. Primeiro manter os mesmos casos de treino
para isolar o efeito desse alvo; depois testar separadamente ampliar a cobertura
de casos/referências e estados. Nenhum alvo de validação deve entrar no ajuste.
A avaliação deve medir erros de sinal e falsas penalizações em estados reservados,
e não apenas RMSE de V. Um alvo operacional inicial seria concordância acima de
90% nos pares não empatados, antes de aumentar o peso da penalidade.

Depois de o estimador ordenar as ações com confiabilidade, testar a janela de
oito passos e calibrar beta pelas normas ponderadas, cada alteração isoladamente.
Para o ator, o próximo teste é incluir supervisão de correções nos estados visitados
(como DAgger), mantendo casos de validação intocados; só depois faria sentido
atribuir o erro restante à arquitetura aditiva e comparar outra arquitetura.
As conclusões são diagnósticas para estes 12 casos e uma seed, não garantias
estatísticas ou de estabilidade.

## Reprodução e arquivos

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest test_diagnostico_mionet test_mionet_hamiltonian -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python diagnostico_mionet.py --seed 20261114 --out results_hamiltonian/diagnostico --phase all
```

O diagnóstico não escreve nos checkpoints do experimento. Os caches de cortes
e do ajuste supervisionado são reutilizados quando inputs/seed correspondem;
para uma execução independente use outro `--out`. A fase ranking repete as
continuações simuladas, mantendo o crítico reavaliado em cache.
Também é possível executar `--phase ranking|gradients|cuts|fit|report`.
A fase fit depende dos rótulos da fase cuts. A política anterior e a candidata
podem ser trocadas por argumentos `--previous`, `--candidate`, `--critic` e `--dataset`.
A interpretação final específica desta execução está em `results_hamiltonian/diagnostico/interpretacao.md`.

Arquivos por caso: `costs.csv`, `ranking.csv`, `ranking_summary.csv`,
`gap_cuts.csv`, `supervised_action_errors.csv`, `supervised_costs.csv`,
`on_policy_action_errors.csv`. Logs e metadados: `gradients.csv`,
`historical_activity.csv`, `critic_refit/metadata.json`, `fit_config.json`,
`summary.json`, `inputs.json` e NPZ dos solves/rollouts.
Cópias ajustadas: `supervised_actor_state.pt`, `short_instrumented_actor_state.pt`;
carregar seus state_dict com a configuração/normalizações da candidata.
O crítico exato da época 130 é o único insumo histórico faltante; nenhum dos
quatro testes foi bloqueado por isso, mas a atribuição histórica exata é limitada.
