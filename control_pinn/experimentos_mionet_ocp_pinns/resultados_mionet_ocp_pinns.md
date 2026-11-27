# IPOPT, OCP-PINN e MIONet na difusão magnética não linear

Foram avaliados quatro casos ilustrativos, 160 pares inéditos e 225 pontos de uma grade. Houve 0 falhas de execução nos 160 pares. O gap mediano da MIONet foi **3,236%** em distribuição, **16,81%** na extrapolação de amplitude e **283,3%** na de frequência. O IPOPT fornece um benchmark numérico local para a dinâmica discretizada.

## Planta, custo e modelos

A planta usa L = 0,1 m, 24 elementos lineares P1, dt = 0,02 s, T = 2 s, γ = 1 e Dirichlet homogêneo nas duas extremidades. A integração usa Euler semi-implícito com difusividade avaliada no estado anterior e quadratura de Gauss de dois pontos. O controle é constante por elemento e passo, sem limite imposto. A força externa estática de amplitude normalizada 0,02 no modo 1 é a mesma do treinamento e também atua na evolução sem controle.

A permeabilidade relativa é 100, a condutividade é 6e+06 S/m, a escala do potencial é 0,001 T·m, a escala de campo é 0,05 T e a de corrente é 1e+05 A/m². A difusividade é 0,001326 m²/s multiplicada por (1 + 0,5 z²). O estado é z = a/aₛ e o campo Bᵧ = −aₛ dz/dx é constante por elemento.

O custo na convenção de soma é Σₖ₌₀⁹⁹ (eₖᵀQeₖ + uₖᵀRuₖ) + (0,03/0,02)e₁₀₀ᵀQe₁₀₀, com e = z − zref, Q = (aₛ/Bₛ)²K/L e R = (0,01/24)I. K é a rigidez FEM. O peso direto do potencial é zero e o peso do campo normalizado é um. O custo acumulado incorpora o terminal em T. As normas espaciais são RMS no comprimento. O potencial usa a matriz de massa FEM e o campo e o controle usam quadratura exata por elemento. O RMSE temporal dos estados usa a regra trapezoidal e o esforço é a integral de ‖u‖².

- **MIONet supervisionada.** Checkpoint da época 2570, SHA-256 `27b32c651061a86934b25285c142d66801101b356dfa2d63945f64872d9db885`. Os branches recebem o estado simulado e a referência estática. Sensores, normalizadores e pesos permanecem congelados. O trunk usa tempo absoluto em segundos e posição. O simulador recebe a ação a cada passo. [Checkpoint](../results_mionet_supervised_full/best.pt)
- **IPOPT.** NLP parametrizado pelos perfis, iniciado com a trajetória sem controle. O controle resolvido é reaplicado na planta NumPy e o estado e o custo do replay são conferidos contra o NLP.
- **OCP-PINN discreta.** A OCP-PINN contínua do repositório usa dinâmica linear. A adaptação usa uma rede temporal que prediz os coeficientes FEM de estado e controle e impõe a condição inicial na saída. A dinâmica não linear é incorporada ao custo em um rollout diferenciável. A perda soma o custo do rollout e o erro quadrático espacial médio da previsão de estado frente ao rollout, com peso unitário. Treina-se uma rede por caso, em float64, com L-BFGS, busca forte de Wolfe e até 450 iterações, sem rótulos do IPOPT. O controle aprendido é reaplicado na planta NumPy.

## Casos ilustrativos

Os perfis usam sⱼ(x) = sin(jπx/L), amostrado nos nós da malha.

| Caso | z₀ | zref |
| --- | --- | --- |
| 1 · Regulação | 0,8 s₁ + 0,3 s₂ | 0 |
| 2 · Formação | 0 | 0,5 s₁ |
| 3 · Mudança de forma | 0,8 s₁ + 0,2 s₂ | 0,35 s₁ − 0,18 s₂ |
| 4 · Frequências espaciais | 0,6 s₁ + 0,25 s₂ + 0,15 s₄ + 0,08 s₅ | 0,35 s₁ − 0,15 s₂ + 0,1 s₄ |

### Caso 1

| Método | J | Gap [%] | RMSE z | RMSE B [mT] | Erro terminal z | Erro terminal B [mT] | Esforço [s] | Pico de u em módulo | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IPOPT | 0,2252 | 0 | 0,04367 | 1,598 | 0,0006513 | 0,02048 | 0,04928 | 2,467 | Solve_Succeeded |
| OCP-PINN | 0,2267 | 0,6909 | 0,04418 | 1,62 | 0,004492 | 0,2824 | 0,04656 | 2,338 | limite_iteracoes |
| MIONet | 0,2258 | 0,2957 | 0,04332 | 1,592 | 0,001771 | 0,1141 | 0,05209 | 2,553 | executado |
| Sem controle | 4,584 | 1936 | 0,327 | 10,57 | 0,2039 | 6,412 | 0 | 0 | executado |

![Perfis iniciais e de referência](figuras/caso_1_perfis.png)

[Perfis iniciais e de referência em PDF](figuras/caso_1_perfis.pdf)

![Campo simulado e referência estática](figuras/caso_1_campo.png)

[Campo simulado e referência estática em PDF](figuras/caso_1_campo.pdf)

![Erros espaciais, controle e custo acumulado](figuras/caso_1_curvas.png)

[Erros espaciais, controle e custo acumulado em PDF](figuras/caso_1_curvas.pdf)

### Caso 2

| Método | J | Gap [%] | RMSE z | RMSE B [mT] | Erro terminal z | Erro terminal B [mT] | Esforço [s] | Pico de u em módulo | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IPOPT | 0,05913 | 0 | 0,02564 | 0,8061 | 0,0006688 | 0,02109 | 0,01699 | 1,264 | Solve_Succeeded |
| OCP-PINN | 0,05952 | 0,6544 | 0,02606 | 0,82 | 0,0026 | 0,1433 | 0,01595 | 1,207 | limite_iteracoes |
| MIONet | 0,05954 | 0,6848 | 0,02556 | 0,8055 | 0,001912 | 0,07852 | 0,01789 | 1,288 | executado |
| Sem controle | 2,355 | 3883 | 0,2421 | 7,61 | 0,1875 | 5,895 | 0 | 0 | executado |

![Perfis iniciais e de referência](figuras/caso_2_perfis.png)

[Perfis iniciais e de referência em PDF](figuras/caso_2_perfis.pdf)

![Campo simulado e referência estática](figuras/caso_2_campo.png)

[Campo simulado e referência estática em PDF](figuras/caso_2_campo.pdf)

![Erros espaciais, controle e custo acumulado](figuras/caso_2_curvas.png)

[Erros espaciais, controle e custo acumulado em PDF](figuras/caso_2_curvas.pdf)

### Caso 3

| Método | J | Gap [%] | RMSE z | RMSE B [mT] | Erro terminal z | Erro terminal B [mT] | Esforço [s] | Pico de u em módulo | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IPOPT | 0,1693 | 0 | 0,02986 | 1,397 | 0,0006203 | 0,03631 | 0,02904 | 1,976 | Solve_Succeeded |
| OCP-PINN | 0,1709 | 0,9649 | 0,03022 | 1,419 | 0,004511 | 0,2034 | 0,02738 | 1,873 | limite_iteracoes |
| MIONet | 0,1715 | 1,316 | 0,03025 | 1,416 | 0,00598 | 0,3445 | 0,02925 | 1,997 | executado |
| Sem controle | 3,827 | 2161 | 0,1829 | 9,649 | 0,1337 | 8,089 | 0 | 0 | executado |

![Perfis iniciais e de referência](figuras/caso_3_perfis.png)

[Perfis iniciais e de referência em PDF](figuras/caso_3_perfis.pdf)

![Campo simulado e referência estática](figuras/caso_3_campo.png)

[Campo simulado e referência estática em PDF](figuras/caso_3_campo.pdf)

![Erros espaciais, controle e custo acumulado](figuras/caso_3_curvas.png)

[Erros espaciais, controle e custo acumulado em PDF](figuras/caso_3_curvas.pdf)

### Caso 4

| Método | J | Gap [%] | RMSE z | RMSE B [mT] | Erro terminal z | Erro terminal B [mT] | Esforço [s] | Pico de u em módulo | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IPOPT | 0,1963 | 0 | 0,02415 | 1,49 | 0,000701 | 0,0628 | 0,03876 | 1,468 | Solve_Succeeded |
| OCP-PINN | 0,1981 | 0,9168 | 0,02449 | 1,512 | 0,002149 | 0,1576 | 0,0371 | 1,413 | limite_iteracoes |
| MIONet | 0,2455 | 25,09 | 0,02995 | 1,886 | 0,01377 | 0,9944 | 0,02953 | 1,068 | executado |
| Sem controle | 5,778 | 2844 | 0,1569 | 11,87 | 0,1364 | 11,14 | 0 | 0 | executado |

![Perfis iniciais e de referência](figuras/caso_4_perfis.png)

[Perfis iniciais e de referência em PDF](figuras/caso_4_perfis.pdf)

![Campo simulado e referência estática](figuras/caso_4_campo.png)

[Campo simulado e referência estática em PDF](figuras/caso_4_campo.pdf)

![Erros espaciais, controle e custo acumulado](figuras/caso_4_curvas.png)

[Erros espaciais, controle e custo acumulado em PDF](figuras/caso_4_curvas.pdf)

### Convergência e discrepância da OCP-PINN

O critério de convergência foi gradiente final em norma infinita ≤ 1e-06. Foi atingido em 0/4 casos. As trajetórias válidas após treino foram 4/4. Entre os casos ilustrativos com gap calculável, o caso 4 teve gap MIONet de 25,09%. A tabela mede diretamente a diferença entre o estado previsto e o simulado com o controle aprendido.

| Caso | Iterações | Gradiente final | RMSE z | Maior RMS espacial z | RMSE B [mT] | Máx. nodal z | Dispositivo |
| --- | --- | --- | --- | --- | --- | --- | --- |
| caso_1 | 450 | 0,004211 | 0,01004 | 0,07794 | 2,88 | 0,1461 | cpu |
| caso_2 | 450 | 0,002841 | 0,007087 | 0,0413 | 2,938 | 0,09856 | cpu |
| caso_3 | 450 | 0,002938 | 0,007946 | 0,05192 | 2,56 | 0,1014 | cpu |
| caso_4 | 450 | 0,004342 | 0,007377 | 0,04565 | 2,679 | 0,1025 | cpu |

## Atuação no caso 4

O corte comum foi **0,04 s**, identificado como **tolerância IPOPT**. O critério procura o primeiro nó a partir do qual o erro espacial de potencial, dividido pela norma da referência, permanece até 5% até T. A janela precisa conter pelo menos 20 passos (0,40 s). A alternativa usa o último terço do horizonte, arredondado para cima ao próximo nó. O primeiro cruzamento persistente foi 0,04 s (— indica ausência). O menor erro relativo do IPOPT foi 0,08054% e o terminal foi 0,2527%.

A escala completa usa ±1,468 e a escala da janela usa ±0,2209. Cada limite vem do maior módulo entre os três métodos na sua janela. As escalas são divergentes e centradas em zero.

![Figura A · Controle no horizonte completo](figuras/caso_4_controle_completo.png)

[Figura A · Controle no horizonte completo em PDF](figuras/caso_4_controle_completo.pdf)

![Figura B · Controle após o corte com escala ampliada](figuras/caso_4_controle_janela.png)

[Figura B · Controle após o corte com escala ampliada em PDF](figuras/caso_4_controle_janela.pdf)

| Método | Erro z médio | Erro z máx. | Erro z médio relativo [%] | Erro B médio [mT] | Erro B máx. [mT] | RMS de ‖u‖ | Pico de u | RMS de ‖u‖ antes dos 0,10 s finais | RMS de ‖u‖ nos 0,10 s finais |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IPOPT | 0,0002827 | 0,004735 | 0,1019 | 0,02773 | 0,1604 | 0,1017 | 0,1925 | 0,1017 | 0,1014 |
| OCP-PINN | 0,001703 | 0,01114 | 0,6139 | 0,114 | 0,8039 | 0,1017 | 0,1936 | 0,1017 | 0,101 |
| MIONet | 0,01301 | 0,0387 | 4,689 | 0,9217 | 2,692 | 0,09625 | 0,2209 | 0,09634 | 0,09469 |
| Sem controle | 0,1477 | 0,2969 | 53,25 | 11,64 | 16,81 | 0 | 0 | 0 | 0 |

- **IPOPT** manteve erro médio de 0,1019% da norma da referência, com RMS de atuação de 0,1017 na janela. Nos 0,10 s finais, a variação do RMS foi de -0,2868% frente ao restante da janela.

- **OCP-PINN** manteve erro médio de 0,6139% da norma da referência, com RMS de atuação de 0,1017 na janela. Nos 0,10 s finais, a variação do RMS foi de -0,6837% frente ao restante da janela.

- **MIONet** manteve erro médio de 4,689% da norma da referência, com RMS de atuação de 0,09625 na janela. Nos 0,10 s finais, a variação do RMS foi de -1,709% frente ao restante da janela.

### Superfícies 3D

As superfícies usam câmera e limites comuns por grandeza. A malha espacial preserva os degraus entre elementos. No tempo, o controle é constante por intervalo e o campo liga os estados nos nós simulados. A malha escura marca o campo da referência estática.

![Superfícies do controle simulado](figuras/caso_4_superficie_u.png)

[Superfícies do controle simulado em PDF](figuras/caso_4_superficie_u.pdf)

![Superfícies do campo simulado e malha de referência](figuras/caso_4_superficie_B.png)

[Superfícies do campo simulado e malha de referência em PDF](figuras/caso_4_superficie_B.pdf)

Na superfície de controle, o pico no horizonte foi 1,468 no IPOPT, 1,413 na OCP-PINN e 1,068 na MIONet. A janela ampliada mostra a estrutura espacial da ação tardia. A proximidade do campo à malha de referência pode ser quantificada pelos erros médios da janela, de 0,02773, 0,114, 0,9217 mT na ordem IPOPT, OCP-PINN e MIONet.

## Generalização a 2 s

A condição inicial usa as faixas simétricas ±1,0 no modo 1, ±0,4 no modo 2, ±0,2 em um dos modos 3 ou 4 (escolha equiprovável, inclusão 0,8) e ±0,1 no modo 5 (inclusão 0,5). A referência usa ±0,6 no modo 1, ±0,2 no modo 2 e ±0,1 em um dos modos 3 ou 4 (escolha equiprovável, inclusão 0,8). Os demais termos têm inclusão 1. Os coeficientes são uniformes nas faixas.

A seed da amostragem inédita é 20261123. O grupo ID usa o amostrador do treinamento. Cada grupo de extrapolação modifica a condição inicial em 15 pares e a referência nos outros 15. A extrapolação em amplitude substitui o coeficiente do modo 1 por 1,1 a 1,5 vezes o limite de módulo, com sinal sorteado. A extrapolação em frequência soma 0,05 s₆, ausente dos dois branches no gerador original. A separação foi verificada por pares nodais completos contra as divisões arquivadas, com tolerância absoluta 10⁻¹⁰, e entre os casos desta avaliação.

O gap é 100(J_MIONet − J_IPOPT)/J_IPOPT. Para J_IPOPT ≤ 10⁻¹⁰, só se reporta a diferença de custo. Média, mediana, P90 e fração até 10% usam pares válidos acima dessa tolerância. A taxa de falhas usa todos os casos programados.

| Grupo | N | Com gap | Média [%] | Mediana [%] | P90 [%] | Gap ≤ 10% [%] | Falhas (n, %) | Custo próximo de zero (n) | Dif. absoluta média nesses casos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ID | 100 | 100 | 7,609 | 3,236 | 16,9 | 77 | 0 (0%) | 0 | — |
| amplitude | 30 | 30 | 48,23 | 16,81 | 140,9 | 36,67 | 0 (0%) | 0 | — |
| frequencia | 30 | 30 | 1022 | 283,3 | 2882 | 33,33 | 0 (0%) | 0 | — |
| grade | 225 | 225 | 28,32 | 5,9 | 79,91 | 64,89 | 0 (0%) | 0 | — |

![Distribuição acumulada por grupo](figuras/generalizacao_distribuicao.png)

[Distribuição acumulada por grupo em PDF](figuras/generalizacao_distribuicao.pdf)

A grade 15 × 15 usa z₀ = A s₁ + 0,2 s₂ e zref = C s₁ − 0,15 s₂, com A entre −1,5 e 1,5 e C entre −0,9 e 0,9. O retângulo traçado delimita as faixas originais de amplitude do modo 1. Cor e marcadores usam a mesma legenda em toda a grade.

![Mapa de generalização nos coeficientes A e C](figuras/generalizacao_grade.png)

[Mapa de generalização nos coeficientes A e C em PDF](figuras/generalizacao_grade.pdf)

O maior gap foi 5324% em `frequencia_021`, com J_IPOPT = 0,04247 e J_MIONet = 2,303. Foram preservados 0 gaps negativos. A auditoria registrou 0 reinicializações a partir do replay da MIONet. O gatilho é gap abaixo de −0,01% e diferença absoluta acima de 10⁻⁸. [Auditoria](auditoria_gaps_negativos.json)

### Efeito do perfil modificado

| Extrapolação | Perfil | N com gap | Mediana do gap [%] | Mediana de ΔJ |
| --- | --- | --- | --- | --- |
| amplitude | Condição inicial | 15 | 8,895 | 0,0324 |
| amplitude | Referência | 15 | 50,22 | 0,2024 |
| frequencia | Condição inicial | 15 | 7,57 | 0,01235 |
| frequencia | Referência | 15 | 1197 | 2,261 |

Nestes conjuntos, mudanças na referência aumentaram o gap mediano mais que mudanças no estado inicial, tanto em amplitude como em frequência. Na extrapolação de frequência, a diferença também aparece no custo absoluto. Os resultados são consistentes com a hipótese de que acompanhar um modo ausente na referência exige uma ação persistente que a rede representa mal. Os desenhos dos grupos permitem comparar desempenhos amostrais, com pares de base sorteados separadamente.

### Métricas complementares dos testes

Medianas por método e grupo, calculadas sobre simulações válidas.

| Grupo | Método | N | RMSE z | RMSE B [mT] | Erro terminal z | Erro terminal B [mT] | Esforço [s] | Pico de u em módulo |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ID | IPOPT | 100 | 0,03176 | 1,437 | 0,0009596 | 0,04596 | 0,0295 | 1,833 |
| ID | MIONet | 100 | 0,0331 | 1,551 | 0,006038 | 0,302 | 0,02865 | 1,753 |
| ID | Sem controle | 100 | 0,2604 | 11,01 | 0,2455 | 10,23 | 0 | 0 |
| amplitude | IPOPT | 30 | 0,05434 | 1,904 | 0,001784 | 0,06357 | 0,0782 | 2,876 |
| amplitude | MIONet | 30 | 0,07279 | 2,599 | 0,01908 | 0,7998 | 0,04722 | 2,083 |
| amplitude | Sem controle | 30 | 0,4755 | 15,83 | 0,4314 | 14,31 | 0 | 0 |
| frequencia | IPOPT | 30 | 0,03273 | 1,563 | 0,001058 | 0,06597 | 0,04478 | 2,208 |
| frequencia | MIONet | 30 | 0,05534 | 5,107 | 0,04015 | 4,441 | 0,03072 | 1,744 |
| frequencia | Sem controle | 30 | 0,2662 | 12,82 | 0,2507 | 12,02 | 0 | 0 |
| grade | IPOPT | 225 | 0,04526 | 1,713 | 0,001397 | 0,05057 | 0,05812 | 2,654 |
| grade | MIONet | 225 | 0,0605 | 2,158 | 0,007136 | 0,2443 | 0,04421 | 2,24 |
| grade | Sem controle | 225 | 0,4091 | 14,48 | 0,3543 | 12,54 | 0 | 0 |

## Ablação pareada a 10 s

O par de checkpoints supervisionado e refinado mais próximo de 2 s usa 10 s. A ablação reaplica os quatro perfis ilustrativos no problema de 10 s, com 500 passos de 0,02 s e o horizonte original dos dois modelos. Os outros pares arquivados são de 15 e 20 s. Cada checkpoint foi congelado.

| Caso | J IPOPT | J supervisionada | J refinada | Gap sup. [%] | Gap ref. [%] | Status IPOPT |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0,226 | 0,2286 | 0,2267 | 1,185 | 0,3096 | Solve_Succeeded |
| 2 | 0,06 | 0,06301 | 0,06146 | 5,022 | 2,438 | Solve_Succeeded |
| 3 | 0,1763 | 0,1909 | 0,1858 | 8,258 | 5,351 | Solve_Succeeded |
| 4 | 0,2378 | 0,4589 | 0,3501 | 93 | 47,26 | Solve_Succeeded |

[Checkpoints, tempos e custos](ablacao_T10/resultados.json) · [Trajetórias](ablacao_T10/) · [Log](execucao_ablacao.txt)

## Tempos e limitações

Os tempos são de parede, em segundos. A solução IPOPT exclui montagem do NLP e replay. A avaliação MIONet inclui inferência e simulação. A avaliação OCP-PINN inclui predição dos coeficientes e replay.

| Caso | IPOPT solução | IPOPT replay | OCP-PINN treino | OCP-PINN avaliação | MIONet inferência | MIONet avaliação |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0,0343 | 0,00618 | 8,92 | 0,006524 | 0,01058 | 0,01791 |
| 2 | 0,01123 | 0,006364 | 8,812 | 0,006362 | 0,01034 | 0,01745 |
| 3 | 0,01418 | 0,006113 | 8,515 | 0,006368 | 0,01026 | 0,01771 |
| 4 | 0,01434 | 0,006589 | 8,365 | 0,006276 | 0,01025 | 0,01736 |

| Método | Operação nos 160 pares | N | Mediana [s] | P90 [s] |
| --- | --- | --- | --- | --- |
| IPOPT | solve_s | 160 | 0,01407 | 0,01455 |
| IPOPT | evaluation_s | 160 | 0,006199 | 0,006302 |
| MIONet | inference_s | 160 | 0,009988 | 0,01017 |
| MIONet | evaluation_s | 160 | 0,01709 | 0,01728 |

O treinamento histórico da MIONet supervisionada levou 134,645 s em uma RTX 5090. A avaliação congelada e o IPOPT rodaram em CPU com uma thread por operação. Parte das medições ocorreu durante execuções simultâneas, de modo que os tempos descrevem esta sessão. [Metadados do treino](../results_mionet_supervised_full/training_metrics.json)

Os treinos OCP-PINN registrados rodaram em CPU antes da solicitação de GPU. O driver do host lista duas RTX 5090, mas os dispositivos NVIDIA não estão expostos em /dev da sessão. A tentativa com CUDA retornou indisponibilidade. A repetição em GPU ficou pendente. [Diagnóstico CUDA](verificacao_cuda.txt)

Houve 0 falhas de execução em 1171 execuções principais. O maior desvio nodal entre solução IPOPT e replay foi 2,289e-09. No caso 1, o custo também foi conferido com o solver não linear original do repositório. A avaliação cobre uma malha, um passo temporal e um modelo de difusividade. Os resultados OCP-PINN dependem da parametrização e do orçamento L-BFGS empregados.

## Dados e reprodução

- [Configuração, seeds e checkpoint](configuracao.json) · [Casos e perfis nodais](casos.json)
- [Métricas e status por método e caso](metricas_por_caso.csv) · [Gaps e diferenças absolutas](gaps_por_caso.csv) · [Estatísticas por grupo](estatisticas_generalizacao.csv)
- [Critério e escalas da janela](criterio_janela_caso_4.json) · [Métricas da janela](janela_caso_4.csv)
- [Trajetórias NPZ, status JSON, pesos e históricos da PINN](dados/) · [Caso 4 IPOPT](dados/caso_4_IPOPT.npz) · [Caso 4 OCP-PINN](dados/caso_4_OCP-PINN.npz) · [Caso 4 MIONet](dados/caso_4_MIONet.npz)
- [Log IPOPT e avaliações](execucao_ipopt.txt) · [Log OCP-PINN](execucao_pinn.txt)

Os NPZ guardam estados internos X, controle U, campo por elemento, campo de referência e custo acumulado. A OCP-PINN também guarda pinn_prediction. Os eixos da malha são reconstruídos pela configuração. Os scripts reutilizam cache compatível para as execuções concluídas.

Execute em control_pinn com NumPy, SciPy, PyTorch, CasADi/IPOPT e Matplotlib.

```bash
python experimentos_mionet_ocp_pinns/avaliar.py --parte ipopt
python experimentos_mionet_ocp_pinns/avaliar.py --parte pinn --pinn-device cuda:0
python experimentos_mionet_ocp_pinns/ablacao.py
python experimentos_mionet_ocp_pinns/relatorio.py
```

Use `--pinn-device cpu` para reproduzir os resultados OCP-PINN registrados em CPU. Em uma sessão com duas GPUs, execute os casos 1 e 2 com `--pinn-device cuda:0 --caso-pinn 1 2` e os casos 3 e 4 com `--pinn-device cuda:1 --caso-pinn 3 4`. Use `--parte pinn` nas duas execuções. Rode o gerador após os treinos para atualizar o relatório.
