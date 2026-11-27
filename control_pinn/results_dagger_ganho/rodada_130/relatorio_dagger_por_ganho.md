# DAgger priorizado pelo ganho de custo

## Pergunta e protocolo

Compara-se A (somente dados originais), DAgger uniforme e DAgger por ganho,
com a mesma coleção de estados do ator inicial congelado, rótulos por faixa,
limite por trajetória e proporção DAgger. A configuração é
`results_mionet_atual/rodada_130/seed_10/A/config_mionet_resolved.json` e todos começam de `results_sampling/full/adaptive/mionet.pt`.
Seeds de treino 10 e 11; uma única rodada, sem atualizar a coleção ou a seleção
com os atores candidatos. Alpha=beta=0: nenhum crítico escalar de valor é criado.
Supervisão de controle, estado, custo de replay, gap², coestado e otimalidade
mantêm os pesos da configuração A. Normalizações são preservadas; Adam é novo,
LR=1e-4 até 1e-5, coseno de 130 épocas, 20 passos por época, clipping 1 e sem
parada antecipada. A seleção por custo médio fechado de validação inclui a época 0.
Validação a cada 10 épocas e no fim; o teste é avaliado após selecionar o checkpoint.
T=2 s, dt=.0025 s, 800 passos, 40 elementos, gamma=1, terminal_weight=0,
convenção de custo `sum`, ações limitadas a ±1.

Cada treino executou **2600 atualizações**. O lote supervisionado tem 128 perfis:
A usa 128 originais; os dois DAgger usam 96 originais + 32 da seleção fixa (25%).
Cada braço DAgger expôs 83200 perfis DAgger, amostrados uniformemente entre seus
48 rótulos selecionados. Os ganhos não ponderam a loss e não alteram a frequência
de amostragem depois da seleção: a diferença entre os tratamentos é a seleção.
As losses de coestado/replay mantêm o pipeline original e seus alvos.

## Coleção comum e alinhamento

Seed da coleção=20261115; seed da seleção uniforme=20261116.
Casos de TREINO: [6, 35, 75, 23, 26, 57, 36, 83, 49, 71, 53, 7, 86, 38, 37, 24].
Instantes k=8,24,40,56,72,180,220,400,640, em 16 trajetórias e referências.
A maior cobertura é 5–10%; também há estados antes de 5%, perto de 25% e no
restante. Não há estados de validação/teste na coleção.

Foram planejados 144 estados, obtidos 144 rótulos válidos,
com 0 falhas. Quantidade de solves convergidos:
144; tempo total de solves=92.06 s;
tempo de coleta incluindo rollouts/intervenções=110.70 s.
Cada estado é resolvido uma vez; execuções posteriores usam o cache. O plano,
checkpoint, assinatura do dataset, seeds, estados, primeira ação e sequência
auxiliar, status e resíduos estão em `collection/plan.json`, `common_labels.npz`
e `solve_*.npz`. O cache original é congelado e verificado por hashes.

O baseline de cada estado usa G_k do rollout original, calculado de trás para
frente por G_N=Phi e G_k=ell_k+gamma*G_(k+1). Ele não é reestimado por um crítico
nem ressimulado para cada solve. A intervenção aplica até oito ações IPOPT
(0,02 s) e volta à MESMA política congelada a partir do estado realmente atingido.
`ganho = G_k − J_intervenção`, relativo ao corte, incluindo desconto e terminal.
Na rede, a única supervisão nova é u_IPOPT[0] para o estado z_pi[k] ANTES da ação.
Não se usam como rótulos os outros sete controles nem estados da trajetória IPOPT.

`intervention_cost` recebe callbacks F_k(z,u), custo escalar, terminal e política,
sem hipótese de dinâmica afim. O benchmark usa a transição FEM existente, com
referência e forçamento alinhados ao k original. O teste sintético cobre F não
linear em estado/controle, desconto e Phi não nulos. A avaliação da coleta usa
float64, enquanto o refinamento mantém float32 da configuração A.

O teste de alinhamento verificou todos os 96 rótulos das duas seleções e 64
amostras do misturador de produção: estado antes da ação, caso, instante, alvo
igual à primeira ação reotimizada e janelas futuras em k e k+1. Os três smoke
executaram uma época e duas atualizações, com normalizações preservadas e
histórico de replay de treino/validação. Ver `alignment_checks.json` e `smoke_checks.json`.

## Seleções com orçamento igual

Cotas por braço: 8 antes de 5%, 24 entre 5–10%, 8 perto de 25%, 8 no restante;
48 rótulos no total; máximo global de quatro rótulos distintos por trajetória.
A seleção uniforme sorteia independentemente dentro de cada faixa e rejeita
conjuntos que violam o limite, obtendo uma amostra uniforme condicionada a essas
restrições. A seleção por ganho maximiza a soma dos ganhos sob as mesmas cotas
via programação inteira. As restrições acoplam as faixas: não é simplesmente
pegar os maiores de cada faixa ignorando o limite por trajetória.
Índices são fixados uma vez e reutilizados nas seeds 10/11; portanto, a repetição
mede a variabilidade do refinamento, não uma nova coleção/seleção uniforme.
Os índices, estados e alvos selecionados estão em `uniform_selection.json`,
`gain_selection.json`, `uniform_labels.npz` e `gain_labels.npz`.

| Seleção | Faixa | n | Trajetórias na faixa | Ganho médio | Mediana | P10 | P90 | Positivos (>1e-7) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| uniform | before_5 | 8 | 8 | 0.011370 | 0.007870 | 0.003238 | 0.026437 | 8 |
| uniform | from_5_to_10 | 24 | 16 | 0.030646 | 0.010191 | 0.002406 | 0.097445 | 24 |
| uniform | around_25 | 8 | 8 | 0.045448 | 0.018273 | 0.004136 | 0.114159 | 7 |
| uniform | remaining | 8 | 8 | 0.026840 | 0.021225 | 0.010316 | 0.046128 | 8 |
| gain | before_5 | 8 | 6 | 0.082243 | 0.068394 | 0.029545 | 0.155901 | 8 |
| gain | from_5_to_10 | 24 | 12 | 0.034617 | 0.015217 | 0.007710 | 0.098611 | 24 |
| gain | around_25 | 8 | 5 | 0.106230 | 0.096002 | 0.027162 | 0.207561 | 8 |
| gain | remaining | 8 | 7 | 0.038355 | 0.035554 | 0.021651 | 0.058383 | 8 |

uniform: 16 trajetórias distintas; máximo observado=4; ganho médio selecionado=0.029266.

gain: 13 trajetórias distintas; máximo observado=4; ganho médio selecionado=0.055113.

A exposição por faixa foi reconstruída com o RNG de produção: as listas de rótulos têm a mesma ordem de faixas e os mesmos índices aleatórios de mistura em uniforme/ganho. Assim, a contagem por faixa é igual em cada lote da mesma seed, não apenas em expectativa. Seed 10: [13775, 41451, 14092, 13882] perfis por faixa, total 83200. Seed 11: [13860, 41489, 13977, 13874] perfis por faixa, total 83200. Auditoria em `label_exposure_audit.json`.

As listas compartilham 22/48 rótulos; os outros diferem pela seleção. O alinhamento verificou 96 entradas (48 por lista), incluindo as compartilhadas.

Aumentar o ganho da seleção é consequência do objetivo e não prova de melhor aprendizado. A avaliação abaixo usa casos de validação/teste não usados na seleção. Ganhos negativos, quando presentes, não são truncados.

![Ganhos selecionados](ganhos_selecionados.png)

## Custos dos checkpoints selecionados e da última época

### validation

| Seed | Braço | Época | J médio | J mediano | IPOPT médio | Gap médio | J última época | Treino (min) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 10 | A | 0 (inicial) | 2.027186 | 1.969373 | 1.084125 | 0.943061 | 2.261062 | 8.71 |
| 10 | uniform | 0 (inicial) | 2.027186 | 1.969373 | 1.084125 | 0.943061 | 2.131524 | 8.80 |
| 10 | gain | 0 (inicial) | 2.027186 | 1.969373 | 1.084125 | 0.943061 | 2.126648 | 8.80 |
| 11 | A | 0 (inicial) | 2.027186 | 1.969373 | 1.084125 | 0.943061 | 2.226262 | 8.77 |
| 11 | uniform | 10 | 2.024319 | 1.625586 | 1.084125 | 0.940194 | 2.151639 | 8.82 |
| 11 | gain | 20 | 1.949655 | 1.656616 | 1.084125 | 0.865529 | 2.110216 | 8.79 |

### test

| Seed | Braço | Época | J médio | J mediano | IPOPT médio | Gap médio | J última época | Treino (min) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 10 | A | 0 (inicial) | 2.625250 | 2.438833 | 0.664529 | 1.960721 | — | 8.71 |
| 10 | uniform | 0 (inicial) | 2.625250 | 2.438833 | 0.664529 | 1.960721 | — | 8.80 |
| 10 | gain | 0 (inicial) | 2.625250 | 2.438833 | 0.664529 | 1.960721 | — | 8.80 |
| 11 | A | 0 (inicial) | 2.625250 | 2.438833 | 0.664529 | 1.960721 | — | 8.77 |
| 11 | uniform | 10 | 2.340676 | 1.802632 | 0.664529 | 1.676147 | — | 8.82 |
| 11 | gain | 20 | 2.196931 | 1.962481 | 0.664529 | 1.532402 | — | 8.79 |

### train

| Seed | Braço | Época | J médio | J mediano | IPOPT médio | Gap médio | J última época | Treino (min) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 10 | A | 0 (inicial) | 1.448170 | 1.211602 | 1.017340 | 0.430830 | 1.080006 | 8.71 |
| 10 | uniform | 0 (inicial) | 1.448170 | 1.211602 | 1.017340 | 0.430830 | 1.090700 | 8.80 |
| 10 | gain | 0 (inicial) | 1.448170 | 1.211602 | 1.017340 | 0.430830 | 1.091898 | 8.80 |
| 11 | A | 0 (inicial) | 1.448170 | 1.211602 | 1.017340 | 0.430830 | 1.080703 | 8.77 |
| 11 | uniform | 10 | 1.205839 | 0.909017 | 1.017340 | 0.188499 | 1.092195 | 8.82 |
| 11 | gain | 20 | 1.211302 | 0.888247 | 1.017340 | 0.193962 | 1.093691 | 8.79 |

**Desempenho do checkpoint inicial**, sem refinamento aceito: seed 10/A, seed 10/uniform, seed 10/gain, seed 11/A. O orçamento completo foi executado mesmo quando a época zero venceu.

A coluna de última época registra o custo do ator final, antes de recarregar o selecionado. O tempo inclui os monitores comuns a todos os braços. O teste da última época não foi usado para escolher pesos e não foi executado adicionalmente.

## Diferenças pareadas: seleção por ganho versus uniforme e versus A

Valores negativos favorecem o primeiro braço. P90 é o percentil 90 das diferenças por caso (interpolação linear), não a diferença entre P90 dos custos.

| Split | Seed | Comparação | Média ΔJ | Mediana ΔJ | P90 ΔJ | Casos melhores | Redução relativa da média |
|---|---:|---|---:|---:|---:|---:|---:|
| train | 10 | gain - uniform | 0.000000 | 0.000000 | 0.000000 | 0/64 | 0.00% |
| train | 10 | uniform - A | 0.000000 | 0.000000 | 0.000000 | 0/64 | 0.00% |
| train | 10 | gain - A | 0.000000 | 0.000000 | 0.000000 | 0/64 | 0.00% |
| validation | 10 | gain - uniform | 0.000000 | 0.000000 | 0.000000 | 0/12 | 0.00% |
| validation | 10 | uniform - A | 0.000000 | 0.000000 | 0.000000 | 0/12 | 0.00% |
| validation | 10 | gain - A | 0.000000 | 0.000000 | 0.000000 | 0/12 | 0.00% |
| test | 10 | gain - uniform | 0.000000 | 0.000000 | 0.000000 | 0/12 | 0.00% |
| test | 10 | uniform - A | 0.000000 | 0.000000 | 0.000000 | 0/12 | 0.00% |
| test | 10 | gain - A | 0.000000 | 0.000000 | 0.000000 | 0/12 | 0.00% |
| train | 11 | gain - uniform | 0.005464 | 0.004516 | 0.078095 | 27/64 | -0.45% |
| train | 11 | uniform - A | -0.242332 | -0.154425 | 0.002481 | 56/64 | 16.73% |
| train | 11 | gain - A | -0.236868 | -0.175185 | 0.007112 | 56/64 | 16.36% |
| validation | 11 | gain - uniform | -0.074664 | -0.032963 | 0.075347 | 9/12 | 3.69% |
| validation | 11 | uniform - A | -0.002867 | -0.119342 | 0.419522 | 8/12 | 0.14% |
| validation | 11 | gain - A | -0.077532 | -0.175591 | 0.177352 | 9/12 | 3.82% |
| test | 11 | gain - uniform | -0.143746 | 0.022716 | 0.129547 | 5/12 | 6.14% |
| test | 11 | uniform - A | -0.284573 | -0.325502 | 0.530594 | 10/12 | 10.84% |
| test | 11 | gain - A | -0.428319 | -0.386257 | -0.045474 | 11/12 | 16.32% |

## Histórico de replay em treino e validação

Os históricos medem o custo fechado completo em TODOS os 64 casos de treino e 12 de validação, na época zero e a cada dez épocas. Não são custos em estado ótimo nem médias das parcelas normalizadas da loss. O monitor de treino consulta somente o ator, sem coestado/valor; não atualiza parâmetros nem normalizações. A seleção continua usando somente validação. `replay_per_case_history.csv` permite acompanhar cada caso.

![Replay treino e validação](replay_treino_validacao.png)

![Caso 19 ao longo do refinamento](caso_19_historico.png)

## Casos difíceis e custos por caso

Os difíceis são os três maiores gaps do baseline A na seed 10 de cada split, definidos sem olhar o resultado DAgger. O caso 19 de validação é incluído explicitamente.

validation, seed 10:

| Caso | Difícil | IPOPT | A | Uniforme | Por ganho | Ganho − uniforme |
|---|---|---:|---:|---:|---:|---:|
| 29 |  | 0.441539 | 0.773609 | 0.773609 | 0.773609 | 0.000000 |
| 30 |  | 0.914277 | 2.202018 | 2.202018 | 2.202018 | 0.000000 |
| 9 | sim | 2.145608 | 3.935470 | 3.935470 | 3.935470 | 0.000000 |
| 85 |  | 0.233418 | 1.299250 | 1.299250 | 1.299250 | 0.000000 |
| 80 |  | 2.340052 | 2.570119 | 2.570119 | 2.570119 | 0.000000 |
| 31 |  | 1.336561 | 1.678361 | 1.678361 | 1.678361 | 0.000000 |
| 72 | sim | 2.591925 | 4.064284 | 4.064284 | 4.064284 | 0.000000 |
| **19** | sim | 0.471974 | 2.112613 | 2.112613 | 2.112613 | 0.000000 |
| 4 |  | 0.957637 | 1.867843 | 1.867843 | 1.867843 | 0.000000 |
| 40 |  | 0.905931 | 2.070903 | 2.070903 | 2.070903 | 0.000000 |
| 11 |  | 0.190560 | 0.332702 | 0.332702 | 0.332702 | 0.000000 |
| 0 |  | 0.480025 | 1.419065 | 1.419065 | 1.419065 | 0.000000 |

validation, seed 11:

| Caso | Difícil | IPOPT | A | Uniforme | Por ganho | Ganho − uniforme |
|---|---|---:|---:|---:|---:|---:|
| 29 |  | 0.441539 | 0.773609 | 0.627973 | 0.585474 | -0.042499 |
| 30 |  | 0.914277 | 2.202018 | 2.285755 | 2.241700 | -0.044055 |
| 9 | sim | 2.145608 | 3.935470 | 3.462260 | 3.754309 | 0.292049 |
| 85 |  | 0.233418 | 1.299250 | 0.932713 | 0.972766 | 0.040053 |
| 80 |  | 2.340052 | 2.570119 | 2.417137 | 2.396352 | -0.020785 |
| 31 |  | 1.336561 | 1.678361 | 1.640013 | 1.622805 | -0.017208 |
| 72 | sim | 2.591925 | 4.064284 | 4.521116 | 4.256933 | -0.264183 |
| **19** | sim | 0.471974 | 2.112613 | 3.777959 | 3.312591 | -0.465369 |
| 4 |  | 0.957637 | 1.867843 | 1.611159 | 1.690428 | 0.079269 |
| 40 |  | 0.905931 | 2.070903 | 1.321482 | 1.274106 | -0.047375 |
| 11 |  | 0.190560 | 0.332702 | 0.239654 | 0.216226 | -0.023427 |
| 0 |  | 0.480025 | 1.419065 | 1.454607 | 1.072168 | -0.382439 |

test, seed 10:

| Caso | Difícil | IPOPT | A | Uniforme | Por ganho | Ganho − uniforme |
|---|---|---:|---:|---:|---:|---:|
| 63 | sim | 0.966466 | 3.091060 | 3.091060 | 3.091060 | 0.000000 |
| 27 |  | 0.409652 | 1.862699 | 1.862699 | 1.862699 | 0.000000 |
| 47 | sim | 0.221690 | 2.410607 | 2.410607 | 2.410607 | 0.000000 |
| 73 |  | 1.484493 | 3.151610 | 3.151610 | 3.151610 | 0.000000 |
| 46 |  | 0.993257 | 1.101227 | 1.101227 | 1.101227 | 0.000000 |
| 59 |  | 0.725858 | 2.467058 | 2.467058 | 2.467058 | 0.000000 |
| 68 |  | 0.064057 | 0.867915 | 0.867915 | 0.867915 | 0.000000 |
| 52 |  | 0.190147 | 0.483451 | 0.483451 | 0.483451 | 0.000000 |
| 15 |  | 0.311974 | 2.270447 | 2.270447 | 2.270447 | 0.000000 |
| 54 |  | 1.535497 | 2.773526 | 2.773526 | 2.773526 | 0.000000 |
| 32 |  | 0.867218 | 2.849467 | 2.849467 | 2.849467 | 0.000000 |
| 67 | sim | 0.204040 | 8.173929 | 8.173929 | 8.173929 | 0.000000 |

test, seed 11:

| Caso | Difícil | IPOPT | A | Uniforme | Por ganho | Ganho − uniforme |
|---|---|---:|---:|---:|---:|---:|
| 63 | sim | 0.966466 | 3.091060 | 4.184108 | 2.613696 | -1.570412 |
| 27 |  | 0.409652 | 1.862699 | 1.341595 | 1.457808 | 0.116213 |
| 47 | sim | 0.221690 | 2.410607 | 1.747600 | 2.283082 | 0.535482 |
| 73 |  | 1.484493 | 3.151610 | 2.654362 | 2.783988 | 0.129626 |
| 46 |  | 0.993257 | 1.101227 | 1.082357 | 1.059398 | -0.022959 |
| 59 |  | 0.725858 | 2.467058 | 1.133475 | 1.258070 | 0.124596 |
| 68 |  | 0.064057 | 0.867915 | 1.459545 | 1.498639 | 0.039094 |
| 52 |  | 0.190147 | 0.483451 | 0.398838 | 0.405176 | 0.006337 |
| 15 |  | 0.311974 | 2.270447 | 2.251717 | 2.095600 | -0.156117 |
| 54 |  | 1.535497 | 2.773526 | 1.857665 | 1.986502 | 0.128837 |
| 32 |  | 0.867218 | 2.849467 | 1.956682 | 1.938461 | -0.018221 |
| 67 | sim | 0.204040 | 8.173929 | 8.020173 | 6.982751 | -1.037422 |

## Conclusão

**validation:** a seleção por ganho reduziu o custo médio contra a uniforme em 1/2 seeds. Seed 10: ΔJ=+0.000000, redução=0.00%, mediana pareada=+0.000000, P90=+0.000000. Seed 11: ΔJ=-0.074664, redução=3.69%, mediana pareada=-0.032963, P90=+0.075347. O resultado não demonstrou redução repetida nas duas seeds.

**test:** a seleção por ganho reduziu o custo médio contra a uniforme em 1/2 seeds. Seed 10: ΔJ=+0.000000, redução=0.00%, mediana pareada=+0.000000, P90=+0.000000. Seed 11: ΔJ=-0.143746, redução=6.14%, mediana pareada=+0.022716, P90=+0.129547. O resultado não demonstrou redução repetida nas duas seeds.

**Próxima decisão:** não tratar o maior ganho oracular médio dos rótulos como evidência suficiente de melhor generalização. A vantagem sobre a seleção uniforme não foi repetida em todos os splits/seeds; manter a uniforme como referência e estudar cobertura/redistribuição do orçamento antes de adotar a prioridade por ganho como padrão.

**Limite da interpretação:** 4/6 treinos selecionaram a época zero. Quando duas estratégias mantêm essa época, a igualdade de custo é da mesma política inicial, não prova de equivalência das seleções nem de que uma delas aprendeu melhor. O ensaio então não demonstrou ganho selecionado com esse orçamento; os custos finais e os históricos continuam mostrando o comportamento do refinamento.

**Heterogeneidade por caso:**

Caso 19, seed 10: A=2.112613, uniforme=2.112613, ganho=2.112613. 

Na seed 11, o ganho médio de teste ocorre apesar de melhorar somente 5/12 casos e ter mediana pareada +0.022716 e P90 +0.129547. As duas maiores reduções foram nos casos 63 (-1.570412) e 67 (-1.037422); portanto, não há dominância uniforme por caso.

Caso 19, seed 11: A=2.112613, uniforme=3.777959, ganho=3.312591. Mesmo a seleção por ganho piorou esse caso contra o ator inicial. 

Há um sinal promissor de redução da média com priorização, mas ele depende da seed neste ensaio. Confirmar com novas seeds de treino e novas coleções/sorteios antes de adotar a estratégia como padrão.

A igualdade de orçamento controla quantidade, cotas, limite e mistura, mas a seleção por ganho muda quais trajetórias/estados entram no ajuste. Os monitores e tabelas distinguem melhora de treino, validação e teste; épocas zero são resultados da política inicial. Não se usaram casos de validação/teste para coletar, priorizar ou ajustar rótulos. Duas seeds de treino não medem variabilidade da coleção nem do sorteio uniforme, que permaneceram fixos.

**Verificações:** 33 testes automatizados passaram; os 144 solves convergiram; alinhamento e preservação das normalizações passaram nos três smoke e nos seis treinos. Nenhum teste ficou bloqueado.

## Reprodução e arquivos

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest test_dagger_por_ganho test_testes_mionet_atual test_diagnostico_mionet test_mionet_hamiltonian test_mionet test_mionet_additive test_mionet_sampling test_mionet_dagger
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python executar_dagger_por_ganho.py --mode collect --out results_dagger_ganho/rodada_130
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python executar_dagger_por_ganho.py --launch --out results_dagger_ganho/rodada_130
```

Para repetir independentemente, use outro `--out`, por exemplo
`results_dagger_ganho/repeticao_130`. O modo all inclui coleção/cache, smoke,
seis treinos em duas GPUs e relatório. A execução usa `--mode worker --arm A|uniform|gain
--seed 10|11 --device cuda:0` internamente, com os mesmos argumentos de entrada.
`--mode report` regenera somente o relatório; `--mode collect` reutiliza solves.

Checkpoints: `seed_10|11/A|uniform|gain/mionet.pt` e `mionet_last.pt`.
Configurações resolvidas, `training_summary.json`, `per_case_metrics.json`,
`validation_history.csv`, `loss_history.csv`, `replay_history.csv`,
`replay_per_case_history.csv`, `worker_checks.json` e `progress.json` por braço.
Métricas agregadas: `cost_summary.csv`, `cost_per_case.csv`, `paired_summary.csv`,
`paired_per_case.csv`, `replay_history_all.csv`, `selected_gain_distribution.csv`.
A coleção e os índices estão em `collection/`; hashes/protocolo em `plan.json`
e `status.json`. O cache é validado contra checkpoint, dataset e plano.
Nenhum checkpoint histórico é sobrescrito.
