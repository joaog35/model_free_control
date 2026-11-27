# Ablações model-free de TD3 no pêndulo invertido

## Resultado

**A atualização Polyak mais rápida (`tau_fast`, (	au=0{,}005)) foi a melhor alteração.** Com 100 mil interações por execução, reduziu o custo médio de validação em **36,7%** nas três seeds, de 16,788 para 10,623. A taxa média de estabilização subiu de 68,3% para 88,3%. O checkpoint selecionado foi o da seed 12 em **50 mil interações**, com custo de validação 7,840 e 20/20 estabilizações. O último checkpoint da mesma execução teve custo 9,184. Ao todo, 18 treinos nas duas RTX 5090 somaram 1,8 milhão de interações e 1.782.018 atualizações dos críticos. A soma dos tempos registrados por execução foi 3.998 s, com execuções paralelas.

### Triagem e confirmação

| Variante | Interações no melhor checkpoint | Custo médio de validação | Estabilização | Pior $J$ |
|---|---:|---:|---:|---:|
| `tau_fast` | 90.000 | 11,080 | 85% | 39,964 |
| `rates` | 100.000 | 13,966 | 75% | 39,963 |
| `smooth02` | 100.000 | 14,538 | 70% | 39,961 |
| `smooth01` | 100.000 | 15,737 | 70% | 39,963 |
| `baseline` | 100.000 | 16,404 | 70% | 39,963 |
| `mirror` | 100.000 | 16,445 | 70% | 39,963 |
| `hold01` | 100.000 | 17,282 | 60% | 39,963 |
| `curriculum` | 100.000 | 19,350 | 45% | 39,963 |
| `odd` | 100.000 | 21,356 | 40% | 38,223 |
| `decay` | 100.000 | 22,129 | 25% | 49,219 |
| `hold03` | 100.000 | 25,632 | 20% | 39,947 |
| `delay4` | 100.000 | 34,186 | 5% | 39,955 |

| Variante confirmada | $J$ seed 10 | $J$ seed 11 | $J$ seed 12 | $J$ médio ± DP | Estabilização média ± DP |
|---|---:|---:|---:|---:|---:|
| `baseline` | 16,404 | 17,948 | 16,011 | 16,788 ± 1,024 | 68,3% ± 7,6 p.p. |
| `tau_fast` | 11,080 | 12,948 | 7,840 | 10,623 ± 2,585 | 88,3% ± 10,4 p.p. |
| `rates` | 13,966 | 15,307 | 11,193 | 13,488 ± 2,098 | 71,7% ± 15,3 p.p. |

- **Redes alvo.** Nos seis estados diagnósticos por seed, o erro absoluto médio entre $Q_1$ e o retorno de 10 s caiu de 12,84 para 6,57 com `tau_fast`. O desacordo de minibatch entre críticos subiu de 0,0056 para 0,0776, e o erro absoluto de Bellman amostrado de $Q_1$ subiu de 0,0057 para 0,0611. O padrão é compatível com alvos que propagam custo mais rapidamente. Um resíduo menor contra o alvo corrente, por si só, não indicou uma política melhor. A fração média do replay na região (|e_	heta|<0{,}1, |omega|<0{,}2) subiu de 1,34% para 15,98%, com a mesma distribuição de resets. O experimento testa o efeito de (	au); a calibração e a cobertura observadas não isolam o mecanismo.
- **Taxas, atraso e suavização.** `rates` reduziu o custo nas três seeds, com ganho médio de 19,7%. A estabilização da seed 11 caiu de 60% para 55%. A suavização 0,20 superou 0,10 e a baseline na triagem, com a mesma taxa de estabilização da baseline. Atraso 4 teve pouco progresso até 100 mil passos. Esses três testes de atraso e suavização foram feitos em uma seed.
- **Currículo.** Em 60 mil passos, o custo chegou a 27,69 ante 35,51 da baseline. Ao final do orçamento, havia 5,01% de estados perto da origem no replay, ante 1,69%, porém o custo e a taxa de estabilização ficaram atrás da baseline. O ganho inicial não persistiu nesse calendário.
- **Simetria e exploração.** Refletir metade do minibatch mudou pouco o custo (16,445 ante 16,404). A equivariância do ator zerou a diferença de custo entre pares na validação da seed 10, com custo médio maior e 40% de estabilização. Os testes com retenção de ruído e com decaimento do OU ficaram atrás do OU original. A comparação de 0,10 s e 0,30 s favoreceu a retenção mais curta.

### Teste congelado

| Método | A/B $J$ médio | A/B estabilizou | 14 inéditos $J$ médio | Inéditos estabilizou | Todos $J$ médio | Todos estabilizou | Gap médio absoluto / relativo ao IPOPT |
|---|---:|---:|---:|---:|---:|---:|---:|
| LQR | 37,963 | 0/2 | 26,959 | 4/14 | 28,335 | 4/16 | 20,247 / 250,3% |
| TD3 original | 31,868 | 1/2 | 16,702 | 5/14 | 18,597 | 6/16 | 10,509 / 129,9% |
| TD3 selecionado | 11,285 | 2/2 | 9,665 | 12/14 | 9,867 | 14/16 | 1,779 / 22,0% |
| IPOPT | 10,770 | 2/2 | 7,705 | 14/14 | 8,088 | 16/16 | 0 / 0% |

Nos 16 testes, o custo do representante caiu **46,9%** frente ao TD3 original. As três seeds de `tau_fast` estabilizaram A e B. Entre seeds, o custo médio dos 16 testes foi **12,153 ± 2,206**, e a estabilização, **85,4% ± 3,6 p.p.** Nos 14 inéditos, esses valores foram 11,818 ± 2,025 e 83,3% ± 4,1 p.p. Os gaps relativos agregados usam a razão entre médias, e não a média dos percentuais individuais.

| Caso | $J$ TD3 original | $J$ TD3 selecionado | $J$ IPOPT | Gap absoluto / relativo do selecionado |
|---|---:|---:|---:|---:|
| A (2,65 e −3,50) | 38,963 | 11,308 | 10,770 | 0,538 / 5,0% |
| B (−2,65 e 3,50) | 24,772 | 11,263 | 10,770 | 0,493 / 4,6% |

O TD3 selecionado retorna à vertical nos dois casos com sequências de torque aproximadamente espelhadas. Em B, a chegada do TD3 original a aproximadamente $-2\pi$ já contava como estabilização. O ganho está no custo e na manobra de chegada. As duas falhas do selecionado foram o par perto da posição inferior com (|	heta_0|=2{,}99) e $|\omega_0|=0{,}12$. No lado positivo, o erro final ainda foi de 2,956 rad. No lado negativo, o erro final ficou em −0,002 rad, mas a trajetória chegou tarde para satisfazer todo o último segundo.

As 96 tentativas do IPOPT passaram nas verificações. Nas 16 escolhidas, o resíduo dinâmico máximo foi (6{,}01	imes10^{-13}), sem violação de torque. A projeção numérica alterou o torque em no máximo (3{,}07	imes10^{-11}) N m. A reaplicação independente teve diferença máxima de custo de (3{,}91	imes10^{-6}) e manteve as 16 estabilizações. A comparação mede distância à referência local encontrada, com a mesma malha e custo.

### Arquivos

- [Triagem](screen.csv), [confirmação](confirmation.csv) e [seleção congelada](frozen.json).
- [Métricas finais por condição](evaluation/metrics.csv), [variabilidade entre seeds](evaluation/summary.csv) e [validação numérica do IPOPT](evaluation/ipopt_attempts.csv).
- [Curvas da triagem](evaluation/validation_screen.png) e [da confirmação](evaluation/validation_confirm.png), [gráficos de A/B](evaluation/time_01.png) e [gráficos e trajetórias das condições inéditas](evaluation/).
- [Melhor checkpoint](confirm/tau_fast/12/best.pt), [último checkpoint da seed selecionada](confirm/tau_fast/12/last.pt) e [teste de regressão](tests.log).

## O que foi testado

A [auditoria](AUDIT.md) documenta a dinâmica, a periodicidade, os sinais, o replay, o truncamento e a relação entre os objetivos do TD3 e do IPOPT. A baseline de triagem reproduziu exatamente as seis redes do checkpoint anterior de 100 mil interações da seed 10, incluindo buffers.

As variantes partem diretamente da baseline e mantêm os mesmos resets, atualizações, arquitetura, custo, desconto e exploração, exceto nas mudanças indicadas. Os resets da baseline cobrem uniformemente $[-\pi,\pi]\times[-2,2]$. As taxas da baseline são $3\times10^{-5}$ para o ator e $10^{-3}$ para os críticos, com atraso 2 e suavização alvo zero.

| Variante | Mudança em relação à baseline |
|---|---|
| `curriculum` | 35% de probabilidade de reset em uma caixa perto da vertical e 65% na distribuição original. Um novo melhor custo abaixo de 34, 27 e 20 expande a caixa, respectivamente. Os limites em módulo de ângulo e velocidade são (0,15; 0,25), (0,35; 0,50), (0,70; 1,00) e (1,35; 1,50). |
| `mirror` | Reflete cada transição amostrada com probabilidade 0,5, usando o mesmo minibatch de 64 e preservando recompensa e bootstrap. |
| `hold01` | Ruído gaussiano com a amplitude estacionária do OU, mantido por 0,10 s. |
| `hold03` | O mesmo ruído de `hold01`, mantido por 0,30 s. |
| `decay` | OU com amplitude multiplicada por um fator que cai linearmente de 1 a 0,30 após o aquecimento. |
| `rates` | Taxas de $10^{-4}$ para ator e $3\times10^{-4}$ para críticos. A mudança conjunta não identifica o efeito isolado de cada taxa. |
| `delay4` | Atualiza ator e alvos a cada quatro atualizações dos críticos. |
| `smooth01` | Ruído gaussiano no torque alvo TD3, desvio normalizado 0,10 e recorte ±0,50. |
| `smooth02` | Mesmo ruído alvo, com desvio normalizado 0,20. |
| `odd` | Ator estruturalmente equivarante à reflexão do pêndulo, sem aumento de dados no replay. |
| `tau_fast` | Polyak com `tau=0.005` diante da diferença observada entre Q e retorno de rollout, preservando a frequência das atualizações. |

No OU, o parâmetro de difusão na escala normalizada $u/u_{max}$ é 0,25 e o desvio estacionário é $0{,}25/\sqrt{2\cdot0{,}15}=0{,}4564$. Os testes com retenção de ruído sorteiam uma perturbação com esse desvio, mantêm somente a perturbação por cinco ou quinze passos, recalculam o torque do ator a cada passo e reiniciam o calendário a cada reset. No decaimento o parâmetro final de difusão na escala normalizada é 0,075. O ruído dos alvos é independente da exploração de coleta. A fração diagnóstica de ações perto do limite usa $|u|\ge0{,}99u_{max}$. A tabela final também registra a fração em saturação com tolerância de $10^{-6}$ N m.

## Desenho, seleção e diagnósticos

Cada execução tem 100 mil transições reais em 200 blocos e 99.001 atualizações de críticos. O replay espelhado não acrescenta interações ou atualizações. Foi feita triagem com seed 10 nas duas RTX 5090. As duas alterações com menor custo médio de validação passam à confirmação nas seeds 11 e 12, com a baseline nas mesmas três seeds e orçamento. Um candidato é elegível se superar a baseline em pelo menos duas seeds pareadas e reduzir a média das três em pelo menos 1%. A escolha entre elegíveis usa apenas essa média. O checkpoint de cada treino é o de menor custo médio nas mesmas 20 condições fixas de validação, medido sem exploração a cada 10 mil interações. O representante para a comparação final é o de menor custo de validação entre as três seeds da variante escolhida. O TD3 original é o checkpoint da seed 11 selecionado no estudo anterior, executado pelo seu protocolo de 250 mil passos. Essa comparação com o original complementa a ablação pareada de 100 mil passos.

A estabilização exige erro periódico menor que 0,1 rad e velocidade em módulo menor que 0,2 rad/s ao longo do último segundo. Os CSVs registram custos de coleta por bloco, estabilização, erros finais, ações próximas do limite, piores casos, diferença média de custo nos pares espelhados, estatísticas dos logits e gradiente do ator na última atualização antes da validação, médias dos críticos, desacordo, resíduos de Bellman e histogramas do replay por ângulo e velocidade. Seis estados de validação são usados para comparar os dois Qs com o retorno de 10 s da própria política e, separadamente, com esse retorno acrescido do valor alvo na cauda. Essa segunda métrica diagnostica bootstrap. Ela não usa o IPOPT e tampouco é um valor de referência independente do crítico.

A avaliação mantém A e B como diagnósticos e usa um grupo de 14 condições inéditas, separado da validação e do teste anterior. LQR, TD3 original, TD3 selecionado e IPOPT usam o mesmo custo discreto e simulador de avaliação. Os torques do IPOPT são reaplicados em malha aberta na mesma cadência, inclusive no integrador com subpassos usado para a conferência independente. As inicializações incluem controles zero, LQR, ambos os TD3 e duas partidas por energia. Nenhuma dessas soluções entra no treino. A referência é local e admite soluções diferentes conforme a inicialização.

## Reprodução

Execute a partir da raiz, em ambiente com PyTorch CUDA, NumPy, SciPy, CasADi com IPOPT e Matplotlib. Use um novo diretório.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
python deep_rl/pendulum_ablation_study.py screen --root /tmp/pendulum_ablation_repro
python deep_rl/pendulum_ablation_study.py confirm --root /tmp/pendulum_ablation_repro
python deep_rl/pendulum_ablation_study.py evaluate --root /tmp/pendulum_ablation_repro
(cd deep_rl && python -m unittest -v test_pendulum_ablation test_td3_termination test_td3_centering test_td3_optimality)
```

`screen/` e `confirm/` armazenam os logs, `run.json`, diagnósticos e checkpoints `best.pt` e `last.pt` de cada execução. O congelamento de seleção é gravado em `frozen.json` antes da avaliação final.
