# DeepONet não linear com condições iniciais variadas

Foram avaliados 22 perfis inéditos com o checkpoint `best.pt` da iteração 490 do L-BFGS, em CPU. O modelo, a referência e o horizonte são os da avaliação original. Cada perfil foi comparado com uma solução local convergida do IPOPT.

Os perfis seguem $z_0(x)=\sum_i a_i\sin(m_i\pi x/L)$, com $L=0{,}1$ m. Cada combinação de faixa e quantidade de senoides recebeu duas amostras. As amplitudes têm sinais aleatórios e foram normalizadas para RMS espacial contínuo de 0,4 do estado adimensional. A semente foi 20261119. Os modos 1 a 5 cobrem a faixa de treino e os modos 6 a 12 extrapolam essa faixa. A faixa mista exige pelo menos um modo de cada faixa.

## Resumo por faixa e quantidade de senoides

| Faixa | Senoides | Casos | Diferença média para IPOPT | Maior diferença |
|---|---:|---:|---:|---:|
| Baixa | 1 | 2 | 3.658% | 5.451% |
| Baixa | 2 | 2 | 9.181% | 10.987% |
| Baixa | 3 | 2 | 10.725% | 18.668% |
| Baixa | 5 | 2 | 7.867% | 7.948% |
| Alta | 1 | 2 | 4.664% | 6.249% |
| Alta | 2 | 2 | 12.927% | 20.108% |
| Alta | 3 | 2 | 4.809% | 5.015% |
| Alta | 5 | 2 | 8.490% | 10.162% |
| Mista | 2 | 2 | 8.454% | 10.178% |
| Mista | 3 | 2 | 7.632% | 10.187% |
| Mista | 5 | 2 | 10.614% | 13.746% |

A diferença média foi 8.093%, com mediana de 7.097% e intervalo de 1.866% a 20.108%. O maior valor ocorreu no caso 12. O maior resíduo absoluto da dinâmica no IPOPT foi 1.49e-10.

A diferença percentual é calculada como $100(J_{\mathrm{rede}}/J_{\mathrm{IPOPT}}-1)$. O RMS de estacionariedade é o da trajetória da rede.

## Resultados por condição inicial

| Caso | Faixa | Modos | Amplitudes | Custo DeepONet | Custo IPOPT | Diferença | RMS de estacionariedade |
|---:|---|---|---|---:|---:|---:|---:|
| 1 | Baixa | 2 | -0.56568542 | 0.33110999 | 0.32504400 | 1.866% | 5.169e-04 |
| 2 | Baixa | 2 | +0.56568542 | 0.26413962 | 0.25048662 | 5.451% | 1.067e-03 |
| 3 | Baixa | 2, 4 | +0.43793711, +0.35806576 | 0.59498115 | 0.55411325 | 7.375% | 1.504e-03 |
| 4 | Baixa | 4, 5 | +0.31914093, -0.46706431 | 1.54243748 | 1.38974315 | 10.987% | 2.336e-03 |
| 5 | Baixa | 1, 2, 4 | +0.30019090, +0.38435598, -0.28662852 | 0.42234186 | 0.35590150 | 18.668% | 2.008e-03 |
| 6 | Baixa | 1, 2, 5 | -0.44226451, +0.24798529, +0.25080948 | 0.48095327 | 0.46793956 | 2.781% | 6.847e-04 |
| 7 | Baixa | 1, 2, 3, 4, 5 | -0.29703639, -0.27426981, +0.21329147, +0.22716654, -0.24381872 | 0.74992250 | 0.69470880 | 7.948% | 1.682e-03 |
| 8 | Baixa | 1, 2, 3, 4, 5 | +0.24961480, +0.15094445, +0.28883946, -0.27599053, +0.27442525 | 0.82079202 | 0.76149401 | 7.787% | 1.687e-03 |
| 9 | Alta | 12 | +0.56568542 | 7.63604520 | 7.40800339 | 3.078% | 1.953e-03 |
| 10 | Alta | 10 | -0.56568542 | 5.84389264 | 5.50016636 | 6.249% | 3.037e-03 |
| 11 | Alta | 10, 11 | +0.44888690, -0.34423909 | 6.18649204 | 5.85034362 | 5.746% | 2.890e-03 |
| 12 | Alta | 6, 8 | -0.43439140, +0.36235909 | 3.38980201 | 2.82230249 | 20.108% | 4.704e-03 |
| 13 | Alta | 9, 11, 12 | -0.30955970, -0.36308663, -0.30387644 | 6.47613206 | 6.16688601 | 5.015% | 2.676e-03 |
| 14 | Alta | 10, 11, 12 | -0.32480264, +0.27048347, +0.37595470 | 6.86100578 | 6.55904425 | 4.604% | 2.907e-03 |
| 15 | Alta | 6, 7, 8, 10, 11 | -0.27444463, -0.21115483, +0.23270771, -0.25613624, +0.28343452 | 4.73654291 | 4.29960003 | 10.162% | 3.817e-03 |
| 16 | Alta | 6, 9, 10, 11, 12 | -0.20460446, +0.29437369, -0.29266564, +0.27935776, -0.16669496 | 5.57257581 | 5.21690517 | 6.818% | 3.259e-03 |
| 17 | Mista | 5, 9 | +0.37472577, +0.42376951 | 3.47822112 | 3.25891833 | 6.729% | 2.577e-03 |
| 18 | Mista | 5, 8 | +0.33870313, +0.45307857 | 3.24727952 | 2.94730468 | 10.178% | 3.112e-03 |
| 19 | Mista | 4, 10, 11 | -0.29717123, -0.36672234, +0.31177554 | 4.78334834 | 4.55226936 | 5.076% | 2.693e-03 |
| 20 | Mista | 4, 5, 6 | +0.33768255, +0.38582603, +0.23897440 | 1.63386560 | 1.48281321 | 10.187% | 2.655e-03 |
| 21 | Mista | 1, 2, 7, 10, 11 | -0.27590651, +0.17659440, +0.26266243, +0.26381785, -0.27221059 | 3.65135844 | 3.39717394 | 7.482% | 2.672e-03 |
| 22 | Mista | 2, 3, 4, 7, 9 | +0.18666875, +0.23984600, -0.24084754, -0.27442340, -0.30710410 | 2.67486523 | 2.35161411 | 13.746% | 3.309e-03 |

SHA-256 do checkpoint `67ed1cf4e5f674b9d03264e998f910d4d7187384b4952ef0135ec43c131a6294`.
