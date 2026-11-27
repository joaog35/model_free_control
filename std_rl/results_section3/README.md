# Experimento da Seção 3

Reprodução a partir da raiz: `python std_rl/section3_lqr.py`.

Planta linearizada com ZOH, u=Kx; avaliação por RLS sem projeção de Theta. Cada lote usa 400 novas transições, trajetória contínua, theta carregado e P reiniciado. A coleta sem exploração é somente diagnóstico.

Rotinas reutilizadas: `linearized_vdp_lqr` (inclui `linearize_discretize_vdp` e `solve_discrete_lqr_positive_convention`), `generate_exploration_data` (também para simulação), `rls`, `s_vec`, `vector_to_symmetric_matrix`. Gráficos adaptam o padrão Matplotlib de `van_der_pol_lin.py`; seus gráficos e rollouts originais específicos da planta não linear não se aplicam aqui.

Convenção: s_vec extrai o triângulo superior sem escala; os parâmetros fora da diagonal são divididos por dois na reconstrução. Assim psi.T @ theta representa a diferença de formas quadráticas.

| j | K[0] | K[1] | Custo médio infinito | Raio espectral |
|---|---|---|---|---|
| 0 | 0.0000000000 | -1.5000000000 | 90.4289942081 | 0.9734871818 |
| 1 | -0.4022111387 | -4.2111509871 | 66.1684101021 | 0.9509719839 |
| 2 | -0.5726711013 | -3.1498536419 | 58.6206315533 | 0.8817645595 |
| 3 | -0.5608575000 | -2.8871767466 | 58.2673394749 | 0.8972321833 |
| 4 | -0.5141594495 | -2.8538548199 | 58.2229809071 | 0.8990410458 |
| 5 | -0.4864568024 | -2.8403697946 | 58.2139517607 | 0.8997459040 |
| 6 | -0.4836846666 | -2.8389816168 | 58.2138225941 | 0.8998186687 |
| 7 | -0.4827625581 | -2.8385141731 | 58.2138113457 | 0.8998432032 |
| 8 | -0.4826103688 | -2.8384393339 | 58.2138110125 | 0.8998471177 |

Riccati: [[-0.4825696449968946, -2.8384205452623608]]; custo médio 58.213810996832.
Parada após 8 atualizações; última variação 0.00016959505; erro final 4.484908e-05.

Custos individuais nas três condições iniciais, configuração completa e diagnósticos de cada lote: `resumo.json`. Matrizes Psi, ganhos e respostas: `dados.npz`.

sem_exploracao: posto 3; valores singulares: 0.7063484109, 0.4088960058, 0.1379680035, 2.805290565e-16, 1.924190792e-16, 9.992482712e-17.

com_exploracao: posto 6; valores singulares: 2.732678664, 0.7746966611, 0.5007985915, 0.2568618451, 0.1890316488, 0.05779658125.

Figuras:
- [convergencia_politicas.pdf](convergencia_politicas.pdf)
- [convergencia_politicas.png](convergencia_politicas.png)
- [resposta_malha_fechada.pdf](resposta_malha_fechada.pdf)
- [resposta_malha_fechada.png](resposta_malha_fechada.png)
- [efeito_exploracao.pdf](efeito_exploracao.pdf)
- [efeito_exploracao.png](efeito_exploracao.png)
