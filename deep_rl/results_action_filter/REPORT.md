# Filtragem causal da ação de TD3 e DDPG

Foram usados exclusivamente os 48 checkpoints `best.pt` do estudo de ruído de medição, com pesos congelados e seeds 10, 11 e 12. Cada filtro foi simulado em malha fechada. Cada linha de seleção corresponde a uma combinação de sistema, condição e algoritmo.

A_g1 e A_g099 são as condições limpas com γ = 1 e 0.99. B_g099 e B_g098 usam medições ruidosas com γ = 0.99 e 0.98, respectivamente.

## Validação

A tabela mostra o custo, a suavidade e a escolha **α selecionado**. Sᵤ é a média de Δu² entre passos consecutivos do controle aplicado. No Van der Pol, o escore dá peso igual aos grupos de domínio e perturbações e soma J₁ à taxa média de custo no quinto final multiplicada por 4 s. A ordenação usa primeiro as falhas. No pêndulo, usa-se Jγ médio. Cada seed tem o mesmo peso, e empates mantêm o maior α. A escolha foi gravada antes da etapa de teste. [Escolhas congeladas](selection.json)

| Sistema | Condição | Método | α | Falhas | Jγ | J₁ | Escore VdP | Sᵤ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Van der Pol | [A_g1](vdp/A_g1/td3/validation_summary.csv) | TD3 | 1 | 0 | 4.4656 | 4.4656 | 5.8557 | 2.8228e-06 |
| Van der Pol | [A_g1](vdp/A_g1/td3/validation_summary.csv) | TD3 | 0.8 | 0 | 4.4623 | 4.4623 | 5.8514 | 2.8232e-06 |
| Van der Pol | [A_g1](vdp/A_g1/td3/validation_summary.csv) | TD3 | 0.5 | 0 | 4.4526 | 4.4526 | 5.8386 | 2.8315e-06 |
| Van der Pol | [A_g1](vdp/A_g1/td3/validation_summary.csv) | TD3 | **0.2** | 0 | 4.4172 | 4.4172 | 5.7923 | 2.8643e-06 |
| Van der Pol | [A_g1](vdp/A_g1/ddpg/validation_summary.csv) | DDPG | 1 | 0 | 4.211 | 4.211 | 5.5212 | 2.9687e-06 |
| Van der Pol | [A_g1](vdp/A_g1/ddpg/validation_summary.csv) | DDPG | 0.8 | 0 | 4.2088 | 4.2088 | 5.5183 | 2.9728e-06 |
| Van der Pol | [A_g1](vdp/A_g1/ddpg/validation_summary.csv) | DDPG | 0.5 | 0 | 4.2024 | 4.2024 | 5.51 | 2.9867e-06 |
| Van der Pol | [A_g1](vdp/A_g1/ddpg/validation_summary.csv) | DDPG | **0.2** | 0 | 4.1802 | 4.1802 | 5.4809 | 2.9973e-06 |
| Van der Pol | [A_g099](vdp/A_g099/td3/validation_summary.csv) | TD3 | 1 | 0 | 1.9353 | 4.7334 | 6.223 | 1.8474e-06 |
| Van der Pol | [A_g099](vdp/A_g099/td3/validation_summary.csv) | TD3 | **0.8** | 0 | 1.9354 | 4.7301 | 6.2187 | 1.8508e-06 |
| Van der Pol | [A_g099](vdp/A_g099/td3/validation_summary.csv) | TD3 | 0.5 | 0 | 1.9358 | 4.8843 | 6.3587 | 1.8645e-06 |
| Van der Pol | [A_g099](vdp/A_g099/td3/validation_summary.csv) | TD3 | 0.2 | 0 | 1.9374 | 4.8634 | 6.3229 | 1.9229e-06 |
| Van der Pol | [A_g099](vdp/A_g099/ddpg/validation_summary.csv) | DDPG | 1 | 0 | 1.9801 | 6.7708 | 8.8722 | 2.0243e-06 |
| Van der Pol | [A_g099](vdp/A_g099/ddpg/validation_summary.csv) | DDPG | 0.8 | 0 | 1.9801 | 6.7672 | 8.8676 | 2.0258e-06 |
| Van der Pol | [A_g099](vdp/A_g099/ddpg/validation_summary.csv) | DDPG | 0.5 | 0 | 1.9803 | 6.7575 | 8.855 | 2.0359e-06 |
| Van der Pol | [A_g099](vdp/A_g099/ddpg/validation_summary.csv) | DDPG | **0.2** | 0 | 1.9815 | 6.7349 | 8.826 | 2.0862e-06 |
| Van der Pol | [B_g099](vdp/B_g099/td3/validation_summary.csv) | TD3 | 1 | 0 | 2.0362 | 16.885 | 18.983 | 0.0084642 |
| Van der Pol | [B_g099](vdp/B_g099/td3/validation_summary.csv) | TD3 | 0.8 | 0 | 2.0357 | 16.772 | 18.866 | 0.0044837 |
| Van der Pol | [B_g099](vdp/B_g099/td3/validation_summary.csv) | TD3 | 0.5 | 0 | 2.0365 | 16.661 | 18.751 | 0.0013936 |
| Van der Pol | [B_g099](vdp/B_g099/td3/validation_summary.csv) | TD3 | **0.2** | 0 | 2.0438 | 16.593 | 18.685 | 0.00018734 |
| Van der Pol | [B_g099](vdp/B_g099/ddpg/validation_summary.csv) | DDPG | 1 | 0 | 1.9764 | 5.2903 | 6.8391 | 0.0095483 |
| Van der Pol | [B_g099](vdp/B_g099/ddpg/validation_summary.csv) | DDPG | 0.8 | 0 | 1.9748 | 5.1609 | 6.6958 | 0.0050527 |
| Van der Pol | [B_g099](vdp/B_g099/ddpg/validation_summary.csv) | DDPG | 0.5 | 0 | 1.974 | 5.0273 | 6.5468 | 0.0015694 |
| Van der Pol | [B_g099](vdp/B_g099/ddpg/validation_summary.csv) | DDPG | **0.2** | 0 | 1.9778 | 4.9114 | 6.4119 | 0.00021173 |
| Van der Pol | [B_g098](vdp/B_g098/td3/validation_summary.csv) | TD3 | 1 | 0 | 1.211 | 7.5037 | 9.7898 | 0.0042262 |
| Van der Pol | [B_g098](vdp/B_g098/td3/validation_summary.csv) | TD3 | 0.8 | 0 | 1.2108 | 7.4427 | 9.7249 | 0.0022428 |
| Van der Pol | [B_g098](vdp/B_g098/td3/validation_summary.csv) | TD3 | 0.5 | 0 | 1.2108 | 7.3733 | 9.6487 | 0.00069849 |
| Van der Pol | [B_g098](vdp/B_g098/td3/validation_summary.csv) | TD3 | **0.2** | 0 | 1.2117 | 7.2928 | 9.5532 | 9.4224e-05 |
| Van der Pol | [B_g098](vdp/B_g098/ddpg/validation_summary.csv) | DDPG | 1 | 0 | 1.2219 | 6.0089 | 7.7728 | 0.0095305 |
| Van der Pol | [B_g098](vdp/B_g098/ddpg/validation_summary.csv) | DDPG | 0.8 | 0 | 1.2216 | 5.8808 | 7.6382 | 0.0050525 |
| Van der Pol | [B_g098](vdp/B_g098/ddpg/validation_summary.csv) | DDPG | 0.5 | 0 | 1.2219 | 5.7506 | 7.5004 | 0.0015714 |
| Van der Pol | [B_g098](vdp/B_g098/ddpg/validation_summary.csv) | DDPG | **0.2** | 0 | 1.2253 | 5.6491 | 7.3889 | 0.00021112 |
| Pêndulo invertido | [A_g1](pendulum/A_g1/td3/validation_summary.csv) | TD3 | **1** | 0 | 10.623 | 10.623 | — | 0.011268 |
| Pêndulo invertido | [A_g1](pendulum/A_g1/td3/validation_summary.csv) | TD3 | 0.8 | 0 | 10.796 | 10.796 | — | 0.010643 |
| Pêndulo invertido | [A_g1](pendulum/A_g1/td3/validation_summary.csv) | TD3 | 0.5 | 0 | 11.131 | 11.131 | — | 0.0090325 |
| Pêndulo invertido | [A_g1](pendulum/A_g1/td3/validation_summary.csv) | TD3 | 0.2 | 0 | 11.72 | 11.72 | — | 0.0050804 |
| Pêndulo invertido | [A_g1](pendulum/A_g1/ddpg/validation_summary.csv) | DDPG | **1** | 0 | 7.4259 | 7.4259 | — | 0.011815 |
| Pêndulo invertido | [A_g1](pendulum/A_g1/ddpg/validation_summary.csv) | DDPG | 0.8 | 0 | 7.4326 | 7.4326 | — | 0.010543 |
| Pêndulo invertido | [A_g1](pendulum/A_g1/ddpg/validation_summary.csv) | DDPG | 0.5 | 0 | 7.4504 | 7.4504 | — | 0.0081963 |
| Pêndulo invertido | [A_g1](pendulum/A_g1/ddpg/validation_summary.csv) | DDPG | 0.2 | 0 | 7.5002 | 7.5002 | — | 0.0045017 |
| Pêndulo invertido | [A_g099](pendulum/A_g099/td3/validation_summary.csv) | TD3 | **1** | 0 | 3.3486 | 8.2308 | — | 0.0095625 |
| Pêndulo invertido | [A_g099](pendulum/A_g099/td3/validation_summary.csv) | TD3 | 0.8 | 0 | 3.3492 | 8.2354 | — | 0.0085452 |
| Pêndulo invertido | [A_g099](pendulum/A_g099/td3/validation_summary.csv) | TD3 | 0.5 | 0 | 3.3546 | 8.3323 | — | 0.0066902 |
| Pêndulo invertido | [A_g099](pendulum/A_g099/td3/validation_summary.csv) | TD3 | 0.2 | 0 | 3.3879 | 8.7016 | — | 0.0040823 |
| Pêndulo invertido | [A_g099](pendulum/A_g099/ddpg/validation_summary.csv) | DDPG | **1** | 0 | 3.3168 | 7.5156 | — | 0.021008 |
| Pêndulo invertido | [A_g099](pendulum/A_g099/ddpg/validation_summary.csv) | DDPG | 0.8 | 0 | 3.3176 | 7.5206 | — | 0.018015 |
| Pêndulo invertido | [A_g099](pendulum/A_g099/ddpg/validation_summary.csv) | DDPG | 0.5 | 0 | 3.3215 | 7.5336 | — | 0.012961 |
| Pêndulo invertido | [A_g099](pendulum/A_g099/ddpg/validation_summary.csv) | DDPG | 0.2 | 0 | 3.3361 | 7.5711 | — | 0.0066303 |
| Pêndulo invertido | [B_g099](pendulum/B_g099/td3/validation_summary.csv) | TD3 | 1 | 0 | 3.6287 | 11.985 | — | 0.78646 |
| Pêndulo invertido | [B_g099](pendulum/B_g099/td3/validation_summary.csv) | TD3 | **0.8** | 0 | 3.6275 | 11.973 | — | 0.4086 |
| Pêndulo invertido | [B_g099](pendulum/B_g099/td3/validation_summary.csv) | TD3 | 0.5 | 0 | 3.6278 | 11.961 | — | 0.12764 |
| Pêndulo invertido | [B_g099](pendulum/B_g099/td3/validation_summary.csv) | TD3 | 0.2 | 0 | 3.667 | 12.206 | — | 0.019825 |
| Pêndulo invertido | [B_g099](pendulum/B_g099/ddpg/validation_summary.csv) | DDPG | **1** | 0 | 3.4058 | 8.6203 | — | 0.47916 |
| Pêndulo invertido | [B_g099](pendulum/B_g099/ddpg/validation_summary.csv) | DDPG | 0.8 | 0 | 3.4121 | 8.7038 | — | 0.25396 |
| Pêndulo invertido | [B_g099](pendulum/B_g099/ddpg/validation_summary.csv) | DDPG | 0.5 | 0 | 3.4233 | 8.8569 | — | 0.082515 |
| Pêndulo invertido | [B_g099](pendulum/B_g099/ddpg/validation_summary.csv) | DDPG | 0.2 | 0 | 3.5026 | 9.8817 | — | 0.014927 |
| Pêndulo invertido | [B_g098](pendulum/B_g098/td3/validation_summary.csv) | TD3 | **1** | 0 | 2.0615 | 15.157 | — | 0.33399 |
| Pêndulo invertido | [B_g098](pendulum/B_g098/td3/validation_summary.csv) | TD3 | 0.8 | 0 | 2.0618 | 15.192 | — | 0.17553 |
| Pêndulo invertido | [B_g098](pendulum/B_g098/td3/validation_summary.csv) | TD3 | 0.5 | 0 | 2.0652 | 15.448 | — | 0.055184 |
| Pêndulo invertido | [B_g098](pendulum/B_g098/td3/validation_summary.csv) | TD3 | 0.2 | 0 | 2.082 | 17.315 | — | 0.008825 |
| Pêndulo invertido | [B_g098](pendulum/B_g098/ddpg/validation_summary.csv) | DDPG | 1 | 0 | 1.9912 | 9.7936 | — | 0.46312 |
| Pêndulo invertido | [B_g098](pendulum/B_g098/ddpg/validation_summary.csv) | DDPG | **0.8** | 0 | 1.991 | 9.8478 | — | 0.2454 |
| Pêndulo invertido | [B_g098](pendulum/B_g098/ddpg/validation_summary.csv) | DDPG | 0.5 | 0 | 1.9923 | 10.2 | — | 0.078444 |
| Pêndulo invertido | [B_g098](pendulum/B_g098/ddpg/validation_summary.csv) | DDPG | 0.2 | 0 | 2.0245 | 12.092 | — | 0.013637 |

O filtro melhorou o critério da validação em **10/16** combinações. Onde α = 1 venceu, a filtragem avaliada ficou sem ganho no critério de seleção.

## Teste separado

Cada célula apresenta média ± DP entre sementes / DP médio entre realizações do sensor. Esse último DP é calculado por par de semente e condição inicial, e vale zero por convenção no caso determinístico. As métricas por rollout, os agregados por seed e os contadores de falhas estão nos CSVs de cada combinação.

### Van der Pol

| Condição | Método | Variante | α | Jγ | J₁ | Estab. (%) | Esforço | Saturação (%) | Falhas | Sᵤ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [A_g1](vdp/A_g1/td3/test_summary.csv) | TD3 | Original | 1 | 3.4886 ± 0.27751 / 0 | 3.4886 ± 0.27751 / 0 | 100 ± 0 / 0 | 1.2563 ± 0.14599 / 0 | 0 ± 0 / 0 | 0/114 | 3.8515e-06 ± 1.0586e-06 / 0 |
| [A_g1](vdp/A_g1/td3/test_summary.csv) | TD3 | Selecionado | 0.2 | 3.4245 ± 0.22179 / 0 | 3.4245 ± 0.22179 / 0 | 100 ± 0 / 0 | 1.2859 ± 0.16657 / 0 | 0 ± 0 / 0 | 0/114 | 3.9308e-06 ± 1.261e-06 / 0 |
| [A_g1](vdp/A_g1/ddpg/test_summary.csv) | DDPG | Original | 1 | 3.1812 ± 0.034585 / 0 | 3.1812 ± 0.034585 / 0 | 100 ± 0 / 0 | 1.1681 ± 0.093586 / 0 | 0 ± 0 / 0 | 0/114 | 3.7029e-06 ± 1.3741e-06 / 0 |
| [A_g1](vdp/A_g1/ddpg/test_summary.csv) | DDPG | Selecionado | 0.2 | 3.1438 ± 0.037829 / 0 | 3.1438 ± 0.037829 / 0 | 100 ± 0 / 0 | 1.205 ± 0.10301 / 0 | 0 ± 0 / 0 | 0/114 | 3.7786e-06 ± 1.3859e-06 / 0 |
| [A_g099](vdp/A_g099/td3/test_summary.csv) | TD3 | Original | 1 | 1.4762 ± 0.01951 / 0 | 4.6739 ± 2.0522 / 0 | 90.351 ± 16.713 / 0 | 1.5075 ± 0.73815 / 0 | 0 ± 0 / 0 | 0/114 | 2.1739e-06 ± 4.7872e-07 / 0 |
| [A_g099](vdp/A_g099/td3/test_summary.csv) | TD3 | Selecionado | 0.8 | 1.4764 ± 0.019061 / 0 | 4.6695 ± 2.0522 / 0 | 90.351 ± 16.713 / 0 | 1.5085 ± 0.73829 / 0 | 0 ± 0 / 0 | 0/114 | 2.1768e-06 ± 4.8429e-07 / 0 |
| [A_g099](vdp/A_g099/ddpg/test_summary.csv) | DDPG | Original | 1 | 1.5089 ± 0.064409 / 0 | 5.3935 ± 2.409 / 0 | 100 ± 0 / 0 | 1.2524 ± 0.15878 / 0 | 0 ± 0 / 0 | 0/114 | 2.0751e-06 ± 6.0297e-07 / 0 |
| [A_g099](vdp/A_g099/ddpg/test_summary.csv) | DDPG | Selecionado | 0.2 | 1.5097 ± 0.063314 / 0 | 5.344 ± 2.4685 / 0 | 100 ± 0 / 0 | 1.2696 ± 0.16923 / 0 | 0 ± 0 / 0 | 0/114 | 2.1552e-06 ± 6.6541e-07 / 0 |
| [B_g099](vdp/B_g099/td3/test_summary.csv) | TD3 | Original | 1 | 1.5838 ± 0.083034 / 0.0024184 | 15.996 ± 20.251 / 0.033644 | 0 ± 0 / 0 | 5.2305 ± 6.1652 / 0.013888 | 0 ± 0 / 0 | 0/1368 | 0.0084533 ± 0.0062617 / 0.0001703 |
| [B_g099](vdp/B_g099/td3/test_summary.csv) | TD3 | Selecionado | 0.2 | 1.5882 ± 0.081543 / 0.0027462 | 15.649 ± 20.406 / 0.03164 | 0 ± 0 / 0 | 4.959 ± 6.3698 / 0.010892 | 0 ± 0 / 0 | 0/1368 | 0.00018753 ± 0.00013735 / 3.1205e-06 |
| [B_g099](vdp/B_g099/ddpg/test_summary.csv) | DDPG | Original | 1 | 1.5097 ± 0.021439 / 0.0011882 | 4.0749 ± 0.49443 / 0.016012 | 0 ± 0 / 0 | 1.5896 ± 0.33329 / 0.0097679 | 0 ± 0 / 0 | 0/1368 | 0.0091378 ± 0.0032536 / 0.00025809 |
| [B_g099](vdp/B_g099/ddpg/test_summary.csv) | DDPG | Selecionado | 0.2 | 1.5127 ± 0.02244 / 0.0011596 | 3.7063 ± 0.41733 / 0.012751 | 0 ± 0 / 0 | 1.2964 ± 0.23208 / 0.0049534 | 0 ± 0 / 0 | 0/1368 | 0.00020275 ± 7.0716e-05 / 4.8138e-06 |
| [B_g098](vdp/B_g098/td3/test_summary.csv) | TD3 | Original | 1 | 0.9287 ± 0.025418 / 0.00036332 | 6.5812 ± 2.1252 / 0.026233 | 0 ± 0 / 0 | 1.4799 ± 0.059033 / 0.0077337 | 0 ± 0 / 0 | 0/1368 | 0.0042228 ± 0.004378 / 8.6052e-05 |
| [B_g098](vdp/B_g098/td3/test_summary.csv) | TD3 | Selecionado | 0.2 | 0.93026 ± 0.026856 / 0.0003989 | 6.3254 ± 2.1107 / 0.024786 | 0 ± 0 / 0 | 1.3272 ± 0.10281 / 0.00612 | 0 ± 0 / 0 | 0/1368 | 9.445e-05 ± 9.6221e-05 / 1.6119e-06 |
| [B_g098](vdp/B_g098/ddpg/test_summary.csv) | DDPG | Original | 1 | 0.94291 ± 0.018303 / 0.00067562 | 4.9918 ± 1.8792 / 0.012634 | 0 ± 0 / 0 | 1.5936 ± 0.10673 / 0.0077689 | 0 ± 0 / 0 | 0/1368 | 0.0095145 ± 0.0013676 / 0.000194 |
| [B_g098](vdp/B_g098/ddpg/test_summary.csv) | DDPG | Selecionado | 0.2 | 0.94744 ± 0.016177 / 0.00074777 | 4.6073 ± 1.9029 / 0.0099191 | 0 ± 0 / 0 | 1.2765 ± 0.10922 / 0.0040721 | 0 ± 0 / 0 | 0/1368 | 0.00021111 ± 3.0446e-05 / 3.6083e-06 |

[Gráfico sem ruído](vdp_A.png) · [Gráfico com ruído de medição](vdp_B.png)

### Pêndulo invertido

| Condição | Método | Variante | α | Jγ | J₁ | Estab. (%) | Esforço | Saturação (%) | Falhas | Sᵤ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [A_g1](pendulum/A_g1/td3/test_summary.csv) | TD3 | Original | 1 | 12.153 ± 2.2058 / 0 | 12.153 ± 2.2058 / 0 | 85.417 ± 3.6084 / 0 | 12.402 ± 2.314 / 0 | 14.917 ± 4.9826 / 0 | 0/48 | 0.012838 ± 0.001875 / 0 |
| [A_g1](pendulum/A_g1/td3/test_summary.csv) | TD3 | Selecionado | 1 | 12.153 ± 2.2058 / 0 | 12.153 ± 2.2058 / 0 | 85.417 ± 3.6084 / 0 | 12.402 ± 2.314 / 0 | 14.917 ± 4.9826 / 0 | 0/48 | 0.012838 ± 0.001875 / 0 |
| [A_g1](pendulum/A_g1/ddpg/test_summary.csv) | DDPG | Original | 1 | 8.7124 ± 0.034688 / 0 | 8.7124 ± 0.034688 / 0 | 100 ± 0 / 0 | 8.3629 ± 0.13611 / 0 | 8.3708 ± 1.0125 / 0 | 0/48 | 0.013669 ± 0.00067082 / 0 |
| [A_g1](pendulum/A_g1/ddpg/test_summary.csv) | DDPG | Selecionado | 1 | 8.7124 ± 0.034688 / 0 | 8.7124 ± 0.034688 / 0 | 100 ± 0 / 0 | 8.3629 ± 0.13611 / 0 | 8.3708 ± 1.0125 / 0 | 0/48 | 0.013669 ± 0.00067082 / 0 |
| [A_g099](pendulum/A_g099/td3/test_summary.csv) | TD3 | Original | 1 | 4.0489 ± 0.028912 / 0 | 9.6307 ± 1.0856 / 0 | 93.75 ± 6.25 / 0 | 9.1431 ± 1.4035 / 0 | 10.383 ± 6.1571 / 0 | 0/48 | 0.0096816 ± 0.00058658 / 0 |
| [A_g099](pendulum/A_g099/td3/test_summary.csv) | TD3 | Selecionado | 1 | 4.0489 ± 0.028912 / 0 | 9.6307 ± 1.0856 / 0 | 93.75 ± 6.25 / 0 | 9.1431 ± 1.4035 / 0 | 10.383 ± 6.1571 / 0 | 0/48 | 0.0096816 ± 0.00058658 / 0 |
| [A_g099](pendulum/A_g099/ddpg/test_summary.csv) | DDPG | Original | 1 | 4.0278 ± 0.0096914 / 0 | 8.5778 ± 0.22719 / 0 | 100 ± 0 / 0 | 8.7158 ± 0.54458 / 0 | 12.471 ± 0.91518 / 0 | 0/48 | 0.022836 ± 0.0041224 / 0 |
| [A_g099](pendulum/A_g099/ddpg/test_summary.csv) | DDPG | Selecionado | 1 | 4.0278 ± 0.0096914 / 0 | 8.5778 ± 0.22719 / 0 | 100 ± 0 / 0 | 8.7158 ± 0.54458 / 0 | 12.471 ± 0.91518 / 0 | 0/48 | 0.022836 ± 0.0041224 / 0 |
| [B_g099](pendulum/B_g099/td3/test_summary.csv) | TD3 | Original | 1 | 4.3088 ± 0.18627 / 0.0027935 | 12.035 ± 1.1816 / 0.0048482 | 87.5 ± 0 / 0 | 16.472 ± 1.4485 / 0.2658 | 16.854 ± 2.1289 / 0.15125 | 0/576 | 0.8032 ± 0.16977 / 0.058495 |
| [B_g099](pendulum/B_g099/td3/test_summary.csv) | TD3 | Selecionado | 0.8 | 4.3084 ± 0.18795 / 0.0047985 | 12.061 ± 1.2308 / 0.08835 | 87.153 ± 0.60141 / 0.81094 | 15.26 ± 1.7893 / 0.33224 | 16.628 ± 2.1528 / 0.17166 | 0/576 | 0.41708 ± 0.085431 / 0.02904 |
| [B_g099](pendulum/B_g099/ddpg/test_summary.csv) | DDPG | Original | 1 | 4.0636 ± 0.017221 / 0.00089943 | 9.8222 ± 0.90916 / 0.0065473 | 93.75 ± 6.25 / 0 | 11.919 ± 0.55474 / 0.18754 | 7.2347 ± 2.7641 / 0.13084 | 0/576 | 0.48549 ± 0.25143 / 0.037734 |
| [B_g099](pendulum/B_g099/ddpg/test_summary.csv) | DDPG | Selecionado | 1 | 4.0636 ± 0.017221 / 0.00089943 | 9.8222 ± 0.90916 / 0.0065473 | 93.75 ± 6.25 / 0 | 11.919 ± 0.55474 / 0.18754 | 7.2347 ± 2.7641 / 0.13084 | 0/576 | 0.48549 ± 0.25143 / 0.037734 |
| [B_g098](pendulum/B_g098/td3/test_summary.csv) | TD3 | Original | 1 | 2.5444 ± 0.0316 / 0.0030074 | 16.48 ± 0.96651 / 0.10184 | 72.743 ± 3.4679 / 0.60141 | 18.42 ± 0.17575 / 0.29417 | 20.367 ± 9.3059 / 0.15917 | 0/576 | 0.32523 ± 0.051647 / 0.027529 |
| [B_g098](pendulum/B_g098/td3/test_summary.csv) | TD3 | Selecionado | 1 | 2.5444 ± 0.0316 / 0.0030074 | 16.48 ± 0.96651 / 0.10184 | 72.743 ± 3.4679 / 0.60141 | 18.42 ± 0.17575 / 0.29417 | 20.367 ± 9.3059 / 0.15917 | 0/576 | 0.32523 ± 0.051647 / 0.027529 |
| [B_g098](pendulum/B_g098/ddpg/test_summary.csv) | DDPG | Original | 1 | 2.4665 ± 0.0020378 / 0.0005628 | 10.968 ± 1.1317 / 0.046022 | 91.667 ± 3.6084 / 0 | 13.483 ± 1.3082 / 0.23488 | 5.7778 ± 1.2218 / 0.18812 | 0/576 | 0.45838 ± 0.18156 / 0.036046 |
| [B_g098](pendulum/B_g098/ddpg/test_summary.csv) | DDPG | Selecionado | 0.8 | 2.4661 ± 0.0015883 / 0.00049276 | 11.06 ± 1.27 / 0.033222 | 91.493 ± 3.4679 / 0.60141 | 12.861 ± 1.6282 / 0.19751 | 5.7097 ± 1.3772 / 0.16667 | 0/576 | 0.24257 ± 0.094235 / 0.017878 |

[Gráfico sem ruído](pendulum_A.png) · [Gráfico com ruído de medição](pendulum_B.png)

### Variação selecionado − original

As variações são calculadas dentro de cada combinação. A estabilização e a saturação estão em pontos percentuais.

| Sistema | Condição | Método | α | ΔJγ | ΔJ₁ | ΔEstab. | ΔEsforço | ΔSaturação | ΔSᵤ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Van der Pol | A_g1 | TD3 | 0.2 | -0.064048 | -0.064048 | +0 | +0.029673 | +0 | +7.9311e-08 |
| Van der Pol | A_g1 | DDPG | 0.2 | -0.037446 | -0.037446 | +0 | +0.036983 | +0 | +7.5659e-08 |
| Van der Pol | A_g099 | TD3 | 0.8 | +0.00014317 | -0.004378 | +0 | +0.0010209 | +0 | +2.9446e-09 |
| Van der Pol | A_g099 | DDPG | 0.2 | +0.00075406 | -0.049497 | +0 | +0.017251 | +0 | +8.01e-08 |
| Van der Pol | B_g099 | TD3 | 0.2 | +0.0043879 | -0.34713 | +0 | -0.27149 | +0 | -0.0082658 |
| Van der Pol | B_g099 | DDPG | 0.2 | +0.0029118 | -0.36853 | +0 | -0.29321 | +0 | -0.0089351 |
| Van der Pol | B_g098 | TD3 | 0.2 | +0.0015655 | -0.25573 | +0 | -0.15268 | +0 | -0.0041284 |
| Van der Pol | B_g098 | DDPG | 0.2 | +0.0045333 | -0.38449 | +0 | -0.31712 | +0 | -0.0093034 |
| Pêndulo invertido | A_g1 | TD3 | 1 | +0 | +0 | +0 | +0 | +0 | +0 |
| Pêndulo invertido | A_g1 | DDPG | 1 | +0 | +0 | +0 | +0 | +0 | +0 |
| Pêndulo invertido | A_g099 | TD3 | 1 | +0 | +0 | +0 | +0 | +0 | +0 |
| Pêndulo invertido | A_g099 | DDPG | 1 | +0 | +0 | +0 | +0 | +0 | +0 |
| Pêndulo invertido | B_g099 | TD3 | 0.8 | -0.00037109 | +0.025623 | -0.34722 | -1.2125 | -0.22604 | -0.38612 |
| Pêndulo invertido | B_g099 | DDPG | 1 | +0 | +0 | +0 | +0 | +0 | +0 |
| Pêndulo invertido | B_g098 | TD3 | 1 | +0 | +0 | +0 | +0 | +0 | +0 |
| Pêndulo invertido | B_g098 | DDPG | 0.8 | -0.00045151 | +0.091782 | -0.17361 | -0.62153 | -0.068056 | -0.21581 |

Entre as 10 escolhas com α < 1, Sᵤ caiu em 6, o esforço caiu em 6, Jγ caiu em 4 e J₁ caiu em 8. A variação de Sᵤ mede oscilações de passo a passo. O esforço mede a energia quadrática acumulada do comando. A média móvel também atrasa a resposta, o que pode elevar o custo ou diminuir a estabilização mesmo quando Sᵤ cai.

#### Efeito no custo físico

- **Van der Pol · B_g098 · DDPG**. Com α = 0.2, J₁ foi de 4.9918 para 4.6073, Sᵤ de 0.0095145 para 0.00021111 e o esforço de 1.5936 para 1.2765. A estabilização variou +0 p.p. [Detalhes](vdp/B_g098/ddpg/test_summary.csv)
- **Pêndulo invertido · B_g098 · DDPG**. Com α = 0.8, J₁ foi de 10.968 para 11.06, Sᵤ de 0.45838 para 0.24257 e o esforço de 13.483 para 12.861. A estabilização variou -0.17361 p.p. [Detalhes](pendulum/B_g098/ddpg/test_summary.csv)

A estabilização aumentou em 0 combinações filtradas e caiu em 2.

## Protocolo e reprodução

- Primeira ação aplicada igual à primeira proposta da rede, limitada ao intervalo físico. A seguir, aplica-se (1 − α)·u anterior + α·v atual. O estado do filtro reinicia a cada rollout. O teste gera uma trajetória independente para α = 1 e outra para o α selecionado.
- Plantas, custos, passos de tempo, ângulos, integradores e limites foram mantidos. No pêndulo, RK4 na validação e DOP853 de passo fixo no teste. Medições são geradas sobre o estado que resulta da ação filtrada. O OU de exploração ficou desligado.
- Condições iniciais e sementes de sensor vieram do estudo anterior. Foram usadas três realizações por caso ruidoso na validação e doze no teste. Os hashes dos bancos de teste foram conferidos com o estudo anterior. A validação sem filtro foi conferida contra o simulador anterior com seed 10. No teste, as trajetórias e métricas de α = 1 das três seeds foram comparadas com os arquivos salvos, com tolerâncias de 2×10⁻⁶ absoluta e relativa.
- Cada combinação registra os hashes dos checkpoints, os `run.json` de origem, os protocolos de validação e teste, CSVs de métricas e NPZs. Os NPZs guardam `states`, `proposals` e `actions`, organizados por realização, condição inicial e passo. Arquivos `original_*.npz` guardam a referência independente do teste.
- As figuras usam seed 10, primeiro caso e primeira realização, com θ₀ = 2.65 rad e ω₀ = −3.50 rad/s no pêndulo. DDPG em azul, TD3 em verde, original pontilhado e selecionado em linha contínua. IPOPT nominal em laranja nos casos compatíveis. Quando α = 1 é selecionado, as duas curvas coincidem.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR=/tmp/ddpg_td3_mpl
OUT=deep_rl/results_action_filter_repro
python deep_rl/action_filter_study.py "$OUT"
python deep_rl/report_action_filter.py "$OUT"
```
