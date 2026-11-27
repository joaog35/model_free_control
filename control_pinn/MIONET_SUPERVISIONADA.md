# MIONet supervisionada para controle da difusão magnética

O experimento com 10, 15 e 20 s está no [relatório de horizontes longos](MIONET_HORIZONTES_LONGOS.md).

## Configuração física

O experimento parte da DeepONet não linear de `results_deeponet_nonlinear_full_v2`. Usa a mesma malha FEM P1 de 24 células em 0,1 m, condições de Dirichlet homogêneas para o potencial, Euler semi-implícito com a difusividade avaliada no estado corrente, `nonlinear_strength=0.5`, IPOPT, forçamento, pesos de custo e penalidade terminal. São 100 ações, com passo de 0,02 s e fim fixo em 2 s. O desconto é 1. A configuração original tem `action_limit=null`. Quando há um limite configurado, a saída é `limit * tanh(raw / limit)`.

As duas entradas são o potencial normalizado atual `z = a / potential_scale` e o alvo estático de potencial normalizado `r`. A branch do estado lê os 23 nós interiores. A branch da referência lê 33 sensores uniformes, interpolados no perfil FEM P1 com os extremos nulos. O campo usado no custo e nos mapas segue a mesma transformação física do simulador, `B_y = -Δa/Δx` em cada célula. A trunk avalia o centro de cada atuador e o tempo absoluto, com ambas as coordenadas escaladas para [−1,1]. As três MLPs usam três camadas ocultas de largura 128 com tanh. A saída é o produto elemento a elemento dos três vetores latentes de tamanho 128, somado com um viés escalar. O JSON mantém as Fourier features configuráveis e desligadas, como na referência não linear mais recente.

## Dados, perda e seleção

Há 64 casos de treino, 12 de validação e 12 de teste, com somas de modos espaciais amostradas para a condição inicial e para a referência. A divisão é feita por caso completo e as referências de validação e teste são inéditas em relação ao treino. O dataset guarda os tempos absolutos, os perfis nodais de referência, os estados do professor `z_star`, os controles do professor `u_star` e os custos. Cada uma das 100 ações tem como entrada o estado `z_star[k]` do mesmo instante. `u_star[k]` é o alvo. Os estados completos de ambos os rollouts são usados também na comparação física. Cada trajetória IPOPT precisa passar pelas verificações de convergência, dinâmica, condição inicial, finitude e limites. O maior resíduo discreto observado foi 2,63×10⁻¹⁰. A menor distância L2 entre um perfil de teste e um perfil de treino, nos nós interiores, foi 0,1006 em unidades de potencial normalizado.

Cada sensor é padronizado por média e desvio padrão calculados só no treino, com piso de 10⁻⁶ no desvio. Os parâmetros de normalização ficam nos checkpoints. A perda é exclusivamente a média de `((u_pred - u_star) / s_u)²`, com `s_u=1` em unidades de controle normalizado, equivalente à escala física de 100.000 A/m². Custo, trajetória, PDE, coestado, estacionariedade, crítico e DAgger estão desligados. O orçamento supervisionado replica as 3.000 épocas, Adam com taxa inicial 0,001, cosseno até 10⁻⁶ e até 256 snapshots por lote. O MSE de treino reúne todos os snapshots usados nas atualizações da época. O MSE de validação usa todos os snapshots de validação com os pesos fixos ao fim da época. O checkpoint `best.pt` minimiza o custo médio dos rollouts de validação, medidos a cada 10 épocas e também na primeira. `last.pt` registra a última época.

No histórico local da DeepONet, da época 630 à 3.000 da fase supervisionada, a MSE de treino caiu de 2,07×10⁻⁴ para 1,46×10⁻⁶ enquanto o custo em malha fechada de validação subiu de 0,6255 para 232,38. Depois do ajuste com custo e estacionariedade, o custo ficou em 0,1776. O refinamento L-BFGS registrou 0,1755 para um custo IPOPT de 0,1710. Esse histórico mostra que baixar a MSE nos estados do professor pode coexistir com pior controle nos estados visitados pela rede. O histórico foi medido com a referência temporal da DeepONet. [Histórico de treinamento da DeepONet](results_deeponet_nonlinear_full_v2/training_metrics.json) · [Resumo da DeepONet](results_deeponet_nonlinear_full_v2/report_summary.json)

O estudo anterior de amostragem temporal da MIONet também registrou ordenações diferentes por erro e por custo. Naquele estudo, a variante `initial` teve RMSE supervisionado inicial de 0,1646 e custo de teste de 2,9853, comparados a 0,1534 e 4,7427 na variante `current`. Esse estudo manteve outras perdas ativas e usou outra configuração física. [Comparação de amostragem](results_sampling/full/comparison.csv)

## Comparações

- `test` contém referências estáticas inéditas e mede a generalização principal da MIONet.
- `legacy` usa a referência temporal original em três condições iniciais inéditas para a DeepONet. O primeiro par reproduz o teste arquivado da DeepONet com condição inicial no modo 3 e reaproveita sua solução IPOPT. A MIONet desta configuração aceita um perfil estático ao longo do episódio.
- `frozen` fixa o perfil temporal original em `r(x,0)`, com as mesmas três condições iniciais de `legacy`. As duas redes são avaliadas contra o mesmo IPOPT estático. Para a DeepONet, essa é uma transferência fora da sua referência de treino.

O MSE supervisionado é medido nos estados IPOPT. Os outros resultados são obtidos em malha fechada, com uma nova consulta após cada passo do simulador. O gap relativo divide o gap de custo por `max(abs(J_IPOPT), 1e-10)`. O esforço inclui RMS do controle e integral de `u²` pela malha e pelo tempo. A saturação é medida a partir de 99% do limite quando aplicável. A inferência individual inclui a transferência das entradas e da saída, com aquecimento fora da medição e passo do simulador fora do cronômetro.

## Resultados medidos

O teste de fluxo executou duas épocas na RTX 5090 em `cuda:0`. O treino principal completou 3.000 épocas em 134,64 s em outra RTX 5090, `cuda:1`, com PyTorch 2.12.1, CUDA 13.0, float64 e 156.417 parâmetros. O tempo de treino exclui geração IPOPT e avaliação final. Os três testes do simulador e da DeepONet não linear passaram. As avaliações também confrontaram o custo e os estados dos rollouts PyTorch com o replay NumPy.

| Época | MSE de treino | MSE de validação | Custo em malha fechada na validação |
|---:|---:|---:|---:|
| 1 | 3,095×10⁻² | 2,089×10⁻² | 6,28562 |
| 2.570, selecionada por custo | 4,715×10⁻⁶ | 3,518×10⁻⁴ | 0,21772 |
| 2.800, menor MSE de validação | 4,049×10⁻⁶ | 3,250×10⁻⁴ | 0,21941 |
| 3.000, última | 2,978×10⁻⁶ | 3,281×10⁻⁴ | 0,21870 |

O custo IPOPT de validação foi 0,20360. A época selecionada ficou 6,66% acima desse custo. Entre as épocas 2.570 e 2.800, o MSE de validação caiu 7,60% enquanto o custo de validação aumentou 0,78%. O treino reduziu as duas métricas em relação ao início, mas elas selecionariam checkpoints diferentes. [Histórico de treino](results_mionet_supervised_full/training_metrics.json) · [Curvas](results_mionet_supervised_full/training.png)

| Cenário | Política | Casos | Custo IPOPT médio | Custo da política médio | Diferença absoluta média | Gap relativo médio por caso | MSE nos estados IPOPT |
|---|---|---:|---:|---:|---:|---:|---:|
| Teste estático inédito | MIONet | 12 | 0,22152 | 0,22789 | 0,00637 | 6,20% | 2,301×10⁻⁴ |
| Referência congelada | MIONet | 3 | 0,57889 | 0,65378 | 0,07489 | 6,90% | 3,136×10⁻³ |
| Referência congelada | DeepONet | 3 | 0,57889 | 1,12568 | 0,54678 | 257,68% | 2,405×10⁻³ |
| Referência temporal original | DeepONet | 3 | 0,57945 | 0,61624 | 0,03680 | 3,89% | 1,347×10⁻³ |

No teste principal, a diferença entre os custos médios foi 2,87% do custo médio IPOPT. O RMSE do campo em relação à referência foi 2,128 mT na MIONet e 2,067 mT no IPOPT. O RMS do controle normalizado foi 0,1334 na MIONet e 0,1426 no IPOPT. O MSE entre as trajetórias de controle em malha fechada foi 3,389×10⁻⁴. Não houve falhas numéricas. A saturação é inaplicável com o limite original desativado. Na RTX 5090, a API de ação levou em média 0,499 ms por passo, com p95 de 0,509 ms.

No cenário congelado, o custo médio da MIONet foi 41,9% menor que o da DeepONet, embora o MSE nos estados IPOPT da MIONet tenha sido maior. No cenário original, a DeepONet reproduziu o custo arquivado de 1,27656 no teste com modo inicial 3. As duas comparações usam o checkpoint refinado da DeepONet e o mesmo simulador.

O caso 87 representa a mediana superior do gap relativo (2,31%). O caso 85 teve os maiores gaps absoluto e relativo (0,01791 e 29,84%). Os mapas exibem os controles com escala de cores compartilhada, o erro de controle e a evolução dos campos contra a referência. [Caso 87](results_mionet_supervised_full/test_case_87.png) · [Caso 85](results_mionet_supervised_full/test_case_85.png) · [Métricas por caso](results_mionet_supervised_full/test_metrics.json)

Artefatos da execução principal. [Melhor checkpoint](results_mionet_supervised_full/best.pt) · [Último checkpoint](results_mionet_supervised_full/last.pt) · [Dataset IPOPT](results_mionet_supervised_full/dataset.npz) · [Perfis e verificações IPOPT](results_mionet_supervised_full/dataset_summary.json) · [Trajetórias de teste](results_mionet_supervised_full/test_rollouts.npz)

## Condições iniciais e referências testadas

Cada entrada da tabela indica o modo espacial e sua amplitude no potencial normalizado. O modo $m$ corresponde a $\sin(m\pi x/L)$, com $L=0{,}1$ m. Some os termos da coluna para obter o perfil completo. As amplitudes estão arredondadas a seis casas. [Coeficientes completos](results_mionet_supervised_full/dataset_summary.json)

| Caso | Condição inicial $z_0$ | Referência estática inédita $r$ |
|---:|---|---|
| 76 | 1 = -0,903269, 2 = -0,127083, 3 = -0,074969, 5 = +0,073671 | 1 = -0,207268, 2 = +0,081110, 4 = -0,020463 |
| 77 | 1 = +0,479349, 2 = +0,313355, 4 = +0,007112 | 1 = -0,288814, 2 = -0,190038, 3 = -0,081758 |
| 78 | 1 = +0,701299, 2 = -0,010842, 4 = +0,100585 | 1 = +0,404748, 2 = -0,075813, 4 = +0,058708 |
| 79 | 1 = +0,734900, 2 = +0,156549, 4 = -0,146442, 5 = +0,010139 | 1 = +0,305257, 2 = -0,113007, 3 = -0,020585 |
| 80 | 1 = -0,810725, 2 = +0,161477 | 1 = +0,291767, 2 = +0,019851, 3 = +0,014183 |
| 81 | 1 = +0,796037, 2 = +0,098612, 3 = +0,068619, 5 = -0,001384 | 1 = +0,555162, 2 = +0,135843, 4 = +0,005630 |
| 82 | 1 = -0,880113, 2 = -0,177473, 3 = -0,116317, 5 = -0,038791 | 1 = -0,019901, 2 = -0,051101 |
| 83 | 1 = +0,698454, 2 = +0,038512, 3 = -0,197196 | 1 = +0,425091, 2 = -0,111766, 4 = +0,074874 |
| 84 | 1 = -0,441538, 2 = -0,200228, 4 = +0,189145, 5 = +0,040033 | 1 = +0,362605, 2 = +0,136660, 4 = -0,023882 |
| 85 | 1 = -0,989961, 2 = +0,106889, 3 = +0,028363 | 1 = -0,526840, 2 = +0,081145, 3 = -0,035991 |
| 86 | 1 = -0,767577, 2 = +0,190825, 3 = -0,156026 | 1 = +0,257868, 2 = +0,048684 |
| 87 | 1 = +0,677694, 2 = -0,393514, 4 = -0,051501 | 1 = -0,439535, 2 = +0,037326 |

Os casos congelados 88–90 usam $r(x,0)=0{,}3\sin(\pi x/L)+0{,}038941834\sin(2\pi x/L)$, uma referência inédita para a MIONet. Os casos 91–93 usam a referência temporal original da DeepONet, $r(x,t)=0{,}3\sin(\pi x/L)+0{,}1\sin(2\pi x/L)\sin(2\pi t+0{,}4)$. Cada par abaixo compartilha a condição inicial.

| Caso congelado | Caso temporal | Condição inicial $z_0$ |
|---:|---:|---|
| 88 | 91 | 3 = +0,800000 |
| 89 | 92 | 1 = +0,135301, 2 = -0,037650, 3 = -0,191845, 5 = +0,034259 |
| 90 | 93 | 1 = -0,942130, 2 = +0,196940, 4 = -0,176378, 5 = -0,016230 |

## Mapas comparativos com custo e erro IPOPT

Cada figura mostra controle, campo físico e erro de controle em relação ao IPOPT. Os painéis exibem o custo de cada política, o gap absoluto e percentual, o RMSE de controle e o RMSE do campo em relação à trajetória IPOPT. As escalas de controle e de campo são compartilhadas entre os métodos dentro de cada caso. Nos casos 88 e 89, os mapas incluem as duas redes e o IPOPT na mesma figura.

| Caso | Critério | IPOPT | MIONet (gap) | DeepONet (gap) |
|---|---|---:|---:|---:|
| [85](results_mionet_supervised_full/comparacoes/caso_85.png) | Maior gap da MIONet no teste principal | 0,06002 | 0,07793 (+29,84%) | — |
| [87](results_mionet_supervised_full/comparacoes/caso_87.png) | Mediana superior do gap no teste principal | 0,45817 | 0,46877 (+2,31%) | — |
| [88](results_mionet_supervised_full/comparacoes/caso_88.png) | Maior gap absoluto da MIONet na referência congelada | 1,17233 | 1,39026 (+18,59%) | 1,78813 (+52,53%) |
| [89](results_mionet_supervised_full/comparacoes/caso_89.png) | Maior gap relativo da DeepONet na referência congelada | 0,08311 | 0,08383 (+0,87%) | 0,59302 (+613,57%) |
| [91](results_mionet_supervised_full/comparacoes/caso_91.png) | Caso arquivado da DeepONet com referência temporal | 1,17294 | — | 1,27656 (+8,83%) |

Reproduza esses mapas com os checkpoints e dados já salvos, a partir de `control_pinn`.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg python plot_supervised_comparison.py
```

## Reprodução

Execute na raiz do repositório com o ambiente PyTorch/CUDA e CasADi/IPOPT instalado. Troque os índices CUDA conforme as GPUs disponíveis.

```bash
cd control_pinn
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -m unittest test_nonlinear_feedback -q
python mionet_supervised.py train --smoke --device cuda:0 --output results_mionet_supervised_smoke
python mionet_supervised.py evaluate --device cuda:0 --output results_mionet_supervised_smoke
python mionet_supervised.py train --device cuda:1 --output results_mionet_supervised_full
python mionet_supervised.py evaluate --device cuda:1 --output results_mionet_supervised_full
```

`train` gera o dataset automaticamente se ele ainda não existir. Use `generate` para executar apenas o professor numérico. Para manter os artefatos de uma execução anterior, use outro diretório em `--output`. A interface de inferência é `controller.action(state_now, reference, time_now)`. `load_controller(path, device)` devolve o controlador, a planta PyTorch, o simulador NumPy e os metadados. Os vetores de entrada seguem a ordem dos nós interiores da malha e o tempo é dado em segundos.
