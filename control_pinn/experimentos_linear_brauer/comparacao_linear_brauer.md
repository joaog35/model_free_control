# Difusão magnética linear e Brauer

As duas plantas compartilham a relutividade de baixo campo de 400 m/H,
a malha, as escalas físicas, os perfis, o custo e a força externa. O modelo
de Brauer avalia a relutividade por célula a partir do campo reconstruído.
Cada planta tem professores IPOPT e checkpoints MIONet próprios. O IPOPT
é um benchmark numérico local.

## Casos ilustrativos de 2 s

| Caso | Método | J linear | J Brauer | ΔJ Brauer−linear [%] | Gap linear [%] | Gap Brauer [%] |
| --- | --- | --- | --- | --- | --- | --- |
| caso_1 | IPOPT | 1,782 | 1,782 | -0,0181 | 0 | 0 |
| caso_1 | OCP-PINN | 1,782 | 1,782 | -0,01833 | 0,00491 | 0,004673 |
| caso_1 | MIONet | 1,855 | 1,857 | 0,105 | 4,091 | 4,219 |
| caso_1 | Sem controle | 16,11 | 16,04 | -0,4394 | 804 | 800,2 |
| caso_2 | IPOPT | 0,5439 | 0,544 | 0,001537 | 0 | 0 |
| caso_2 | OCP-PINN | 0,544 | 0,544 | 0,001432 | 0,005418 | 0,005313 |
| caso_2 | MIONet | 0,5774 | 0,5563 | -3,657 | 6,156 | 2,272 |
| caso_2 | Sem controle | 4,716 | 4,716 | 4,815e-07 | 766,9 | 766,9 |
| caso_3 | IPOPT | 1,088 | 1,088 | -0,01181 | 0 | 0 |
| caso_3 | OCP-PINN | 1,088 | 1,088 | -0,01306 | 0,009601 | 0,008357 |
| caso_3 | MIONet | 1,105 | 1,114 | 0,8007 | 1,513 | 2,338 |
| caso_3 | Sem controle | 12,44 | 12,39 | -0,3449 | 1043 | 1039 |
| caso_4 | IPOPT | 0,9628 | 0,9603 | -0,257 | 0 | 0 |
| caso_4 | OCP-PINN | 0,9632 | 0,9608 | -0,2527 | 0,04671 | 0,05101 |
| caso_4 | MIONet | 1,227 | 1,112 | -9,343 | 27,45 | 15,84 |
| caso_4 | Sem controle | 11,89 | 11,76 | -1,093 | 1135 | 1125 |

## Generalização de 2 s

| Grupo | Alteração | Mediana linear [%] | Mediana Brauer [%] | P90 linear [%] | P90 Brauer [%] | Falhas linear/Brauer |
| --- | --- | --- | --- | --- | --- | --- |
| ID | todos | 8,133 | 6,867 | 26,67 | 29,94 | 0/0 |
| amplitude | todos | 18,11 | 17,58 | 73,48 | 44,49 | 0/0 |
| frequencia | todos | 83,36 | 90,05 | 913,3 | 1026 | 0/0 |
| grade | todos | 7,022 | 4,724 | 65,97 | 36,38 | 0/0 |
| amplitude | initial | 6,468 | 6,08 | 18,27 | 21,8 | 0/0 |
| amplitude | reference | 35,79 | 23,1 | 88,28 | 58,64 | 0/0 |
| frequencia | initial | 34,74 | 33,25 | 71,29 | 81,99 | 0/0 |
| frequencia | reference | 187,4 | 188,1 | 1291 | 1292 | 0/0 |

## Campo e atuação tardia

![Relutividades e faixa de campo](figuras/curvas_constitutivas.png)

[Relutividades e faixa de campo em PDF](figuras/curvas_constitutivas.pdf)

**Linear**. Pico absoluto geral de 1,79 T e do IPOPT de 1,79 T. O IPOPT visitou relutividades até 400 m/H, razão máxima/mínima 1. Houve 0 trajetórias acima de 2 T.
O corte comum foi 0,54 s (tolerância IPOPT). IPOPT teve RMS de u de 0,1076 antes dos últimos cinco passos e 0,07157 nesses passos. OCP-PINN teve RMS de u de 0,1079 antes dos últimos cinco passos e 0,08146 nesses passos. MIONet teve RMS de u de 0,08086 antes dos últimos cinco passos e 0,05607 nesses passos.

**Brauer**. Pico absoluto geral de 2,937 T e do IPOPT de 1,79 T. O IPOPT visitou relutividades até 4362 m/H, razão máxima/mínima 10,91. Houve 3 trajetórias acima de 2 T.
O corte comum foi 0,54 s (tolerância IPOPT). IPOPT teve RMS de u de 0,108 antes dos últimos cinco passos e 0,07189 nesses passos. OCP-PINN teve RMS de u de 0,1082 antes dos últimos cinco passos e 0,08352 nesses passos. MIONet teve RMS de u de 0,1202 antes dos últimos cinco passos e 0,07413 nesses passos.

## Ablação de 10 s

| Caso | Método | J linear | J Brauer | Gap linear [%] | Gap Brauer [%] |
| --- | --- | --- | --- | --- | --- |
| caso_1 | IPOPT | 1,783 | 1,782 | 0 | 0 |
| caso_1 | Supervisionada | 28,55 | 27,26 | 1502 | 1429 |
| caso_1 | Refinada | 19,39 | 18,17 | 987,7 | 919,6 |
| caso_2 | IPOPT | 0,545 | 0,5451 | 0 | 0 |
| caso_2 | Supervisionada | 1,49 | 1,584 | 173,3 | 190,6 |
| caso_2 | Refinada | 1,117 | 1,151 | 105 | 111,1 |
| caso_3 | IPOPT | 1,096 | 1,096 | 0 | 0 |
| caso_3 | Supervisionada | 8,626 | 11,15 | 686,7 | 917 |
| caso_3 | Refinada | 9,185 | 13,3 | 737,7 | 1113 |
| caso_4 | IPOPT | 1,008 | 1,006 | 0 | 0 |
| caso_4 | Supervisionada | 16,24 | 17,08 | 1512 | 1598 |
| caso_4 | Refinada | 14,23 | 14,66 | 1312 | 1357 |

## Leitura dos resultados

A maior diferença relativa de custo IPOPT entre plantas nos casos ilustrativos foi 0,257%, no caso 4. A relutividade Brauer variou mais do que o custo total. Os gaps das MIONets também refletem o ajuste e a generalização de dois modelos treinados separadamente.

No grupo dentro da distribuição, o gap mediano foi 8,133% na planta linear e 6,867% na Brauer. Os respectivos P90 foram 26,67% e 29,94%.

Na planta linear, 4/4 replays OCP-PINN foram finitos e 4/4 chegaram ao limite de iterações. Os gaps ficaram entre 0,00491% e 0,04671%.

Na planta linear, a extrapolação de amplitude teve gap mediano de 6,468% ao alterar o estado inicial e 35,79% ao alterar a referência.

Na planta linear, a extrapolação de frequência teve gap mediano de 34,74% ao alterar o estado inicial e 187,4% ao alterar a referência.

Em 10 s, o refinamento da planta linear reduziu o custo em 3/4 casos. A redução da soma dos custos foi 20,01%.

Na planta brauer, 4/4 replays OCP-PINN foram finitos e 4/4 chegaram ao limite de iterações. Os gaps ficaram entre 0,004673% e 0,05101%.

Na planta brauer, a extrapolação de amplitude teve gap mediano de 6,08% ao alterar o estado inicial e 23,1% ao alterar a referência.

Na planta brauer, a extrapolação de frequência teve gap mediano de 33,25% ao alterar o estado inicial e 188,1% ao alterar a referência.

Em 10 s, o refinamento da planta brauer reduziu o custo em 3/4 casos. A redução da soma dos custos foi 17,14%.

A ablação de 10 s ainda apresenta gaps altos em relação ao IPOPT. A melhora de custo agregado convive com piora no caso 3 em ambas as plantas.

[Relatório linear](linear/resultados_linear.md) · [Relatório Brauer](brauer/resultados_brauer.md)
