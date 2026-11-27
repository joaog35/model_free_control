# Execução inicial em malha fechada

A planta é a Brauer do arquivo `experimentos_pontryagin/brauer/treino_T2`. A avaliação usou os três primeiros casos da partição reservada de 12 casos, com 100 ações por caso. O custo (J) é o da planta, em escala normalizada. A soma dos estágios tem multiplicador 1 e o termo terminal tem multiplicador `0,03 / 0,02 = 1,5` sobre a quadrática de rastreamento. O RMS de campo usa (B_y=-a_s\partial_x z) e a derivada da referência P1, em tesla. A média quadrática pondera cada um dos 100 intervalos por `dt` e cada elemento por seu comprimento, dividindo por `T L`. Pico e RMS do controle são dados em unidades de `u`. Multiplique por `10⁵ A/m²` para obter a densidade de corrente aplicada. A latência média por ação exclui as cinco primeiras ações de cada caso, inclui os encoders, a rede e as transferências do estado e da ação entre host e GPU. Referência e relógio já estão no dispositivo. O avanço FEM fica fora da medição.

## PNO

Adaptação discreta para uma planta FEM, inspirada no operador de valor e coestado de Zhang et al. Três branches de largura 64 para estado, referência e tempo, com saídas escalar e nodal. Foram executadas 35 rodadas com 24 casos para os alvos por rodada, duas passagens pelos alvos por rodada, com lotes de 256 snapshots, Adam com taxa inicial `3e-4` e até dez tentativas de amortecimento por rodada. A rede tem 50.904 parâmetros. Treinou em 17,09 s na RTX 5090 `cuda:0`, em float64, seed 10. [Zhang et al.](https://proceedings.mlr.press/v242/zhang24f.html)

- Caso 0. (J=1,75646), RMS de campo 0,13664 T, controle pico/RMS 3,24335/0,45944, latência 0,393 ms por ação.
- Caso 1. (J=0,31103), RMS de campo 0,05403 T, controle pico/RMS 2,26166/0,25950, latência 0,397 ms por ação.
- Caso 2. (J=0,62161), RMS de campo 0,07559 T, controle pico/RMS 2,51877/0,38444, latência 0,392 ms por ação.

Foram 3 rollouts válidos e 0 falhos. A latência inclui a montagem de (A(z)) com a relutividade de Brauer, a solução transposta para aplicar (B_d^T) e a solução de (R). Nos três casos, o RMS de `eta − lambda[k+1]` ficou entre 0,207 e 0,389, e o de `grad_z V − lambda[k]` entre 0,282 e 0,430. A diferença RMS entre `eta` e o gradiente de valor no próximo estado foi de 0,172 a 0,223. O resíduo RMS de estacionariedade com o adjunto retropropagado ficou entre 0,00303 e 0,00571. Os erros terminais de valor absoluto e gradiente RMS ficaram entre 0,0504 e 0,2132 e entre 0,0932 e 0,2451, respectivamente. As diferenças finitas do teste direcional produziram erros absolutos de `2,04e-11` em `z` e `2,46e-10` em `u`.

A primeira tentativa, com atualização integral dos pesos, parou após gerar um rollout de treino não finito. A execução com amortecimento completou as 35 rodadas, com custo médio de treino aceito de 1,950 na última rodada. Os resíduos dos casos reservados indicam que a política ainda se afasta das condições discretas de otimalidade.

## FNO

FNO 1D com largura 16, quatro blocos, oito modos, padding de quatro posições por lado e projeção para 24 controles. Foram executadas 25 épocas, lotes de 128 snapshots, Adam com taxa `2e-3`, supervisão por ações arquivadas de 64 casos e refinamento desligado. A rede tem 17.841 parâmetros reais treináveis, contando as duas componentes dos pesos complexos. Treinou em 2,68 s na RTX 5090 `cuda:1`, em float64, seed 10. [Li et al.](https://arxiv.org/abs/2010.08895)

- Caso 0. (J=0,75147), RMS de campo 0,07164 T, controle pico/RMS 6,83230/0,57208, latência 0,466 ms por ação.
- Caso 1. (J=0,12321), RMS de campo 0,02932 T, controle pico/RMS 2,52832/0,22837, latência 0,466 ms por ação.
- Caso 2. (J=0,36838), RMS de campo 0,04969 T, controle pico/RMS 3,64495/0,40536, latência 0,465 ms por ação.

Foram 3 rollouts válidos e 0 falhos. O caso 0 teve o maior pico de corrente dos casos avaliados para esta política. O MSE supervisionado normalizado na partição de validação foi 0,00286 ao fim do treino.
