# Pêndulo invertido com torque limitado

## Resultados

A seed **11** venceu pela validação, com custo médio de **16,249** em 220.000 interações. O melhor checkpoint da seed 10 ficou em 16,404 em 100.000 interações. Os checkpoints finais, a 250.000 interações, custaram 20,102 e 18,734, respectivamente. Cada treino concluiu 249.001 atualizações dos críticos.

| Método | Custo médio nos 16 testes | Estabilizou no último segundo |
|---|---:|---:|
| LQR | 23,5296 | 6/16 |
| TD3 | 13,0394 | 6/16 |
| IPOPT | 6,9325 | 16/16 |

O TD3 reduziu o custo médio do LQR em **44,6%** e ficou **88,1%** acima da referência do IPOPT, usando a razão entre custos médios. LQR e TD3 empataram em número de estabilizações, com três casos em comum. O TD3 estabilizou três casos em que o LQR falhou, incluindo \(\theta_0=1{,}5\), \(\omega_0=0\). Em três casos estabilizados pelo LQR, o TD3 terminou perto de \(\theta=-0{,}134\) rad, com velocidade praticamente nula, fora da tolerância angular. A política centrada zera a ação no equilíbrio superior, mas pode ter resposta assimétrica e convergir a outros equilíbrios. Em \(\theta_0=-0{,}5\), \(\omega_0=0\), o TD3 estabilizou com custo **1,48%** acima da referência.

O ganho do LQR foi \(K=[22{,}8073,7{,}1740]\). Nos seis casos que estabilizou, seu custo ficou muito próximo da referência (gap de até 0,014%). Nos dez restantes, o torque ficou saturado durante toda a janela. O projeto quadrático local não produz uma manobra de swing-up. Em \(\theta_0=0{,}5\) rad com velocidade zero, por exemplo, até o maior torque contrário deixa uma aceleração inicial para longe do topo, \(9{,}81\sin(0{,}5)-2\approx2{,}70\) rad/s². A mudança de sinal e o momento de aplicação do torque passam a ser decisivos. Perto da posição inferior, em \(\theta_0=\pm(\pi-0{,}1)\), o IPOPT alternou o torque para acumular energia e estabilizou de ambos os lados, enquanto LQR e TD3 permaneceram próximos da posição inferior.

### Custo e estabilização por condição inicial

| θ₀ (rad) | ω₀ (rad/s) | J LQR | J TD3 | J IPOPT | Métodos que estabilizaram |
|---:|---:|---:|---:|---:|---|
| 0.100 | 0.000 | 0.01085 | 0.01186 | 0.01085 | LQR, TD3, IPOPT |
| -0.100 | 0.000 | 0.01085 | 0.34073 | 0.01085 | LQR, IPOPT |
| 0.500 | 0.000 | 34.06882 | 5.41209 | 5.02285 | IPOPT |
| -0.500 | 0.000 | 34.06882 | 5.09716 | 5.02285 | TD3, IPOPT |
| 1.500 | 0.000 | 38.05467 | 18.88513 | 9.33255 | TD3, IPOPT |
| -1.500 | 0.000 | 38.05467 | 10.10584 | 9.33255 | IPOPT |
| 3.042 | 0.000 | 39.97491 | 39.97491 | 21.04670 | IPOPT |
| -3.042 | 0.000 | 39.97491 | 39.95215 | 21.04670 | IPOPT |
| 0.150 | -0.350 | 0.00866 | 0.01064 | 0.00866 | LQR, TD3, IPOPT |
| -0.150 | 0.350 | 0.00866 | 0.34859 | 0.00866 | LQR, IPOPT |
| 0.500 | -1.500 | 0.08385 | 0.08877 | 0.08384 | LQR, TD3, IPOPT |
| -0.500 | 1.500 | 0.08385 | 0.42579 | 0.08384 | LQR, IPOPT |
| 1.500 | 1.000 | 38.07247 | 14.24600 | 9.18499 | IPOPT |
| -1.500 | -1.000 | 38.07247 | 9.99531 | 9.18499 | IPOPT |
| 2.650 | -3.500 | 37.96285 | 38.96297 | 10.76959 | IPOPT |
| -2.650 | 3.500 | 37.96285 | 24.77231 | 10.76959 | TD3, IPOPT |

### Validação numérica

O IPOPT forneceu pelo menos uma solução aceita em cada condição. Das 80 tentativas, 78 passaram. Duas partidas de torque zero atingiram o limite de 900 iterações, nos casos com \(\theta_0=\pm0{,}15\) e velocidade inicial contrária de módulo 0,35 rad/s. Entre as 16 soluções escolhidas, o maior resíduo dinâmico foi \(1{,}37\times10^{-12}\), a maior correção de torque foi \(7{,}34\times10^{-11}\) N m e não houve violação do limite. A maior diferença absoluta por componente entre o rollout em passo fixo e a reaplicação de maior precisão foi 0,01151, e a maior diferença de custo foi \(4{,}15\times10^{-6}\). As 16 reaplicações também estabilizaram. Esses resultados comparam as trajetórias testadas a uma referência numérica local.

- [Métricas completas por condição e método](evaluation/metrics.csv), incluindo parcelas de estado e controle, gap relativo, erros finais e saturação.
- [Tentativas e validação do IPOPT](evaluation/ipopt_attempts.csv) e [configuração da comparação](evaluation/comparison.json).
- [Curva de validação](evaluation/validation.png), [retratos de fase](evaluation/phase.png) e [séries temporais](evaluation/time_1.png) a [time_8.png](evaluation/time_8.png). Os gráficos usam o ângulo contínuo. Valores próximos de \(\pm2\pi\) também representam a posição superior.
- [Trajetórias](evaluation/) em `case_01.npz` a `case_16.npz`, com estados e torques dos três métodos e os dados da reaplicação de maior precisão.
- [Treino, configuração e checkpoints da seed 10](seed10/) e [da seed 11](seed11/).


## Protocolo reaproveitado

A última avaliação do Van der Pol foi [TD3 e a referência ótima numérica](../results_td3_optimality/REPORT.md). Em [rollouts independentes de 80 s no domínio](../results_td3_optimality/evaluation/groups.csv), a média dos melhores checkpoints de cada seed foi 9,427 para **slow**, 11,282 para delay e 11,660 para fixed. Nos três casos com referência numérica, slow também teve o menor custo médio, 12,88 ante 11,03 da referência e 14,97 da base fixed. Os [resultados por seed](../results_td3_optimality/evaluation/optimality_by_seed.csv), a [configuração efetiva](../results_td3_optimality/slow/11/run.json), os checkpoints e o [script das ablações](../td3_optimality.py) permitem identificar e recuperar o protocolo.

- **Política direta centrada.** A ação é (u_{\max}\tanh[h(o)-h(0)]). As observações são (o=(\sin\theta,\cos\theta-1,\omega)), de modo que o equilíbrio superior corresponde à entrada zero. As larguras 400/300 e os três BatchNorm com estatísticas fixas e parâmetros afins treináveis são as do ator original.
- **Críticos e atualização.** Os dois críticos mantêm as larguras 400/300, sem BatchNorm, com divisão das observações por 2 e dos torques físicos por 4, preservando as escalas numéricas de slow. A ação entra na segunda camada. O alvo usa o menor dos dois críticos alvo, sem ruído de suavização. Adam usa taxa (3\times10^{-5}) para o ator e (10^{-3}) para cada crítico, sem weight decay. Há uma atualização dos críticos por transição a partir da transição 1.000, com minibatch 64, replay uniforme de capacidade (10^6), atraso 2 para ator e alvos e Polyak (\tau=0{,}001).
- **Coleta.** Cada seed usa 250.000 interações em 500 blocos de 500 passos, com 1.000 torques iniciais uniformes em ([-2,2]) e ruído OU no restante ((\theta_{OU}=0{,}15), (\sigma_{OU}=0{,}5), passo interno 1 e reset por bloco). O torque saturado entra na dinâmica e no replay. Os resets sorteiam (\theta\) em ([-\pi,\pi]) e (\omega\) em ([-2,2]), uniformemente. Os blocos truncam a coleta e preservam o bootstrap a partir do último estado anterior ao reset. Cada treino inicializa pesos novos e usa exclusivamente as recompensas da planta.
- **Seleção.** A rodada anterior salvava best por escore de 80 s com parcela adicional de cauda e pesos por grupo, e também um candidato condicionado à estabilidade local. Aqui, a cada 10.000 interações, avalia-se o custo médio (J) em 20 condições fixas, distintas das 16 de teste. O checkpoint com menor (J) de validação é salvo como best em cada seed. A mesma regra escolhe a seed para o teste. last guarda o estado após as 250.000 interações. As duas seeds foram lançadas em paralelo em duas RTX 5090.

## Formulação e comparação

A planta é uma haste sem massa com massa pontual. Foi usada diretamente a dinâmica (\dot\theta=\omega), (\dot\omega=(g/l)\sin\theta+(u-b\omega)/(ml^2)). Os parâmetros são (m=l=1), (g=9{,}81), (b=0{,}1), (|u|\le2), (\Delta t=0{,}02) s, com ângulo contínuo na integração. A janela (T=10) s avalia as duas políticas estacionárias. A referência IPOPT tem acesso à condição inicial e otimiza os 500 torques de cada janela em malha aberta. O custo é a soma de retângulos à esquerda, (J=\Delta t\sum_k\gamma^k[2(1-\cos\theta_k)+0{,}1\omega_k^2+0{,}01u_k^2]), com (\gamma=1) e custo terminal zero. O estado terminal é livre. A recompensa do TD3 é o negativo do custo de estágio ponderado por (\Delta t), antes do avanço do estado.

O LQR estacionário usa discretização exata por retenção de ordem zero da linearização superior. A Riccati discreta usa (\sqrt\gamma A_d\), (\sqrt\gamma B_d\), (Q=\mathrm{diag}(1,0{,}1)) e (R=0{,}01). Multiplicar (Q) e (R) pelo mesmo (\Delta t) preserva o ganho. A ação (u=-K[\operatorname{wrap}(\theta),\omega]^\top) é saturada antes de simular a planta não linear. Estabilização exige (|\operatorname{wrap}(\theta)|<0{,}1) rad e (|\omega|<0{,}2) rad/s em todas as amostras do último segundo, incluindo a final. A fração de saturação usa distância de até (10^{-6}) N m do limite.

O treino e a validação do checkpoint usam RK4 com um passo por ação. Na comparação final os três métodos usam o mesmo Runge–Kutta explícito de ordem oito em passo fixo, com o tableau DOP853. A referência CasADi/IPOPT usa múltiplos disparos nesse mesmo mapa, com custo avaliado nos estados pré-passo. Foram usadas cinco inicializações por condição, zero, LQR, TD3 e duas de controle por energia. Esta última técnica serve à inicialização da referência.

A dinâmica em malha aberta perto da vertical superior amplifica defeitos numéricos de múltiplos disparos. Para exportar a solução, uma passada de projeção corrige cada torque proporcionalmente ao desvio da trajetória otimizada, usando o ganho LQR e respeitando a saturação. O torque resultante é gravado e reaplicado **em malha aberta**, sem nova correção, em dois integradores. O teste independente usa SciPy DOP853 adaptativo com passo interno de no máximo (\Delta t/4), mantendo cada torque fixo por (\Delta t). O CSV guarda objetivo, resíduos, custo reaplicado e custo de maior precisão para cada tentativa. A aceitação exige sucesso do solver, resíduo dinâmico, inicial e de limites abaixo de (10^{-8}), correção de torque abaixo de (10^{-5}), concordância com a trajetória otimizada a (10^{-4}) e com o integrador independente a 0,02 no máximo absoluto por componente. A tabela usa a melhor tentativa aceita pelo custo do simulador comum. O valor é uma referência numérica local.

## Reprodução

A partir da raiz, em ambiente com NumPy, SciPy, PyTorch, CasADi com IPOPT e Matplotlib. Os dois treinos podem rodar em paralelo.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
python deep_rl/pendulum_td3.py --seed 10 --device cuda:0 --output /tmp/pendulum_repro/seed10 &
p10=$!
python deep_rl/pendulum_td3.py --seed 11 --device cuda:1 --output /tmp/pendulum_repro/seed11 &
p11=$!
wait "$p10"
wait "$p11"
python deep_rl/pendulum_evaluate.py --output /tmp/pendulum_repro/evaluation \
    /tmp/pendulum_repro/seed10 /tmp/pendulum_repro/seed11
```

Os diretórios de saída devem ser novos. Parâmetros físicos, pesos, limite, passo, desconto, (T), seed e orçamento podem ser alterados pela linha de comando. As configurações das duas execuções e os checkpoints estão em [seed10](seed10/) e [seed11](seed11/).
