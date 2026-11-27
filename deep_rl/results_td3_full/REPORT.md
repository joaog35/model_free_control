# TD3 para Van der Pol com orçamento completo

## Desenho experimental

A rodada usa os scripts do estudo anterior e grava resultados independentes em `deep_rl/results_td3_full`. A, B e C usam μ=1, γ=1, passo de 0,01 s e 500 blocos de 500 transições por execução. Cada configuração tem seeds 10, 11 e 12, 250 mil transições e 249.001 atualizações dos críticos. O ator e as redes alvo atualizam a cada duas atualizações dos críticos, com τ=0,001. Mantive Adam com taxas de 10⁻⁴ e 10⁻³ para ator e críticos, respectivamente, minibatch de 64, replay de capacidade 10⁶, warmup uniforme de mil ações e uma atualização por transição a partir da transição 1.000. O processo OU usa σ=0,5 e θ=0,15 em unidades físicas, com passo interno 1 e reset a cada bloco.

A planta usa RK4 em float32 com ação constante por passo. O controle total é limitado a ±4. A recompensa é o negativo de Δt·[2(x₁²+x₂²)+u²], com o estado anterior ao passo e a ação física aplicada. O treino mantém resets uniformes em [−2, 2]², a arquitetura original com camadas de 400 e 300 unidades, os mesmos limites e o mesmo custo físico sem reescala. As políticas são model-free. A planta entra no simulador e no diagnóstico local.

| Configuração | Limite de coleta | Weight decay de Q | Suavização do alvo | BatchNorm do ator | Política |
|---|---|---:|---|---|---|
| A, `full_A` | Término legado aos 5 s | 0,01 | σ=0,8 em unidades físicas, recorte ±2 | Estatísticas de lote na atualização do ator | Ator original, sem tempo restante |
| B, `full_B` | Truncamento com bootstrap | 0 | Zero | Estatísticas fixas em todos os caminhos | Ator original, sem transformação por norma |
| C, `full_C` | Truncamento com bootstrap | 0 | Zero | Mesmo tratamento de B | 4·tanh[hθ(x)−hθ(0)] |

A reproduz exclusivamente `legacy_g1`. Nas seeds 10 e 11, os pesos e buffers das seis redes de `last.pt` (ator, dois críticos e três alvos) coincidiram exatamente com os checkpoints históricos correspondentes. O corte histórico de bootstrap ao fim de 5 s depende da posição no episódio, que o ator e os críticos de A desconhecem. B e C preservam o bootstrap usando o estado após o último passo antes do reset. A comparação A–B mede o efeito conjunto das mudanças, inclusive o tratamento de BatchNorm. A comparação B–C isola a centragem.

## Consistência da política

Em B e C, os três BatchNorm do ator usam as médias móveis iniciais zero e variâncias iniciais um, inclusive durante a loss do ator. Os pesos e vieses afins continuam treináveis. O crítico mantém o mesmo tratamento histórico de BatchNorm. Em C, a origem é anexada ao lote e avaliada na mesma passagem pela rede de logits. A subtração antes da tanh preserva os gradientes pelas duas avaliações. Um teste com a primeira implementação encontrou resíduos de 1,49×10⁻⁸ e 3,73×10⁻⁸ na origem quando o kernel arredondou de forma ligeiramente diferente linhas idênticas em float32. A política final cancela esse resíduo para entrada exatamente nula, com uma correção sem gradiente que mantém a derivada dos dois logits. As execuções afetadas de C foram arquivadas e refeitas. Os pesos e buffers das seis redes da seed 11 coincidiram exatamente entre a primeira execução e a repetição, nos checkpoints selecionado e final. [Auditoria de arredondamento](roundoff_audit/README.md) A ação determinística é a mesma na coleta, no alvo, na loss do ator e na avaliação. Coleta adiciona OU à ação e aplica saturação antes da planta e do replay. O campo `centered_actor` no checkpoint é lido pelo avaliador, inclusive se ele carregar o ator alvo.

Os testes verificam zero na origem, limites, independência da composição do lote, concordância entre coleta, alvo, atualização do ator e recarga, gradiente através dos dois termos, ganho linear conhecido e armazenamento da ação saturada usada pela planta. Também comparam o Jacobiano calculado por autograd com a forma polinomial de RK4 para uma planta linearizada com ação retida durante o passo.

A transformação anterior por norma estava ativa em `Ator.forward` para ator online e ator alvo. Portanto entrava na coleta, no alvo e na loss, além da avaliação. A auditoria dos artefatos de 20 mil passos encontrou atores, alvos e ambos os críticos idênticos entre `no_wd` e `no_wd_origin` nos três pares de `best.pt` (10 mil passos nas seeds 10 e 11 e 15 mil na 12). Nos `last.pt` de 20 mil, as quatro redes diferem na seed 10 e são idênticas nas outras duas. Isso demonstra que a formulação podia afetar o aprendizado. A coincidência até os checkpoints selecionados é compatível com o fator igual a um nos estados relevantes à coleta e às atualizações. O replay dessas execuções não foi preservado para contar visitas à região de ativação. A centragem nova substitui a atenuação por norma e preserva a primeira derivada dos logits na origem, quando ela existe.

## Seleção, avaliação e diagnóstico local

As três variantes usam as mesmas seis condições iniciais de validação do estudo anterior, uma avaliação determinística de 20 s a cada 5 mil transições e ordenação por número de falhas seguido de custo médio sem desconto mais quatro vezes a taxa média de custo no último quinto. Essa parcela equivale a acrescentar quatro segundos à taxa observada. Cada execução fornece o melhor checkpoint pela regra e o último checkpoint após 250 mil passos. As duas GPUs executaram os trabalhos em duas filas, com até um treino simultâneo por GPU.

A avaliação usa 35 condições iniciais e uma única trajetória de 80 s por condição, recortada também em 20 e 40 s. Inclui os 11 estados do teste anterior mais 24 perturbações em oito direções e em três raios (0,1, 0,01 e 0,001). Os resultados são separados em seis estados de domínio, 28 perturbações e origem exata. A origem é um diagnóstico estrutural, também presente na validação. As outras condições pertencem ao conjunto de avaliação. Cada falha por estado não finito, ação não finita ou norma acima de 100 recebe custo infinito. Os desvios padrão são amostrais entre as médias de cada seed. O relatório compara custos também com a origem excluída.

O diagnóstico verifica u(0) e a norma de F_cl(0) na implementação float32. Para equilíbrios encontrados, calcula du/dx e o Jacobiano de F_cl por autograd em float64, mantendo a mesma ação nos quatro estágios RK4. Confere diferenças finitas centrais em cinco passos de 10⁻³ até 10⁻⁷, em float64 e usando o simulador real de float32. Também compara derivadas laterais em float64. O teste de raio espectral usa margem de pelo menos 10⁻⁶ e considera discrepâncias de precisão. Diferenças muito pequenas em float32 podem perder precisão ao subtrair logits quase iguais. Por isso, a conferência em float32 prioriza passos maiores que já concordam com a derivada de float64. Autovalores só são interpretados para um ponto de equilíbrio, e a classificação se refere à vizinhança local do mapa amostrado, com suavidade e separação suficiente da fronteira.

## Reprodução e arquivos

Os comandos assumem PyTorch com CUDA, acesso às duas GPUs, NumPy e Matplotlib. Use um diretório novo para preservar os resultados entregues. Execute a partir da raiz do repositório.

```bash
(cd deep_rl && OMP_NUM_THREADS=1 python -m unittest -v test_td3_termination test_td3_centering)
bash deep_rl/run_td3_full.sh deep_rl/results_td3_full_repro
python deep_rl/evaluate_td3_full.py --root deep_rl/results_td3_full_repro --full --historical --summarize
python deep_rl/plot_td3_full.py --root deep_rl/results_td3_full_repro
python deep_rl/report_td3_full.py --root deep_rl/results_td3_full_repro
```

Para reavaliar somente um checkpoint treinado e exportar a trajetória, a tabela local e as diferenças finitas:

```bash
python deep_rl/evaluate_td3_full.py --root deep_rl/results_td3_full_repro \
  --checkpoint deep_rl/results_td3_full/full_C/10/best.pt --variant full_C --seed 10
```

Os cálculos de resumo podem ser refeitos sobre os dados entregues com `python deep_rl/evaluate_td3_full.py --summarize`. O renderizador `python deep_rl/report_td3_full.py` usa a seção de método deste relatório e os CSVs da rodada completa.

- [Configurações e seleção por execução](evaluation/runs.csv), logs em `logs/` e `run.json`, `validation.csv`, `critics.csv`, `best.pt` e `last.pt` em cada pasta de seed.
- [Métricas por trajetória](evaluation/trajectories.csv), [resultados por seed](evaluation/per_seed.csv) e [médias com dispersão](evaluation/summary.csv).
- [Equilíbrio, ganhos e autovalores](evaluation/stability.csv) e [conferência por diferenças finitas](evaluation/finite_differences.csv). Cada `trace.npz` contém os estados físicos e as ações aplicadas.
- [Validação](plots/validacao.png), diagnósticos dos críticos [A](plots/criticos_A.png), [B](plots/criticos_B.png) e [C](plots/criticos_C.png).
- [Séries no domínio](plots/dominio_seed10_tempo.png), [retrato de fase](plots/dominio_seed10_fase.png), [ampliação das perturbações](plots/perturbacoes_ampliadas.png), [perturbações em 80 s](plots/perturbacoes_80s.png) e [custo em função do horizonte](plots/custo_horizonte.png). As pastas também incluem as figuras individuais para todas as seeds.

## Resultados por horizonte

Média ± desvio padrão entre as três seeds dos melhores checkpoints. A coluna de falhas conta trajetórias e seeds com falha. A norma é o RMS do último quinto.

| Inicial | Janela (s) | Config. | Custo sem desconto | Norma RMS final | Taxa de custo final | Falhas / seeds |
|---|---:|---|---:|---:|---:|---:|
| Domínio | 20 | A | 96,16 ± 9,11 | 1,4810 ± 0,0857 | 4,6119 ± 0,4969 | 0 / 0 |
| Domínio | 20 | B | 48,99 ± 15,63 | 0,7000 ± 0,3774 | 1,5306 ± 1,1288 | 0 / 0 |
| Domínio | 20 | C | 76,44 ± 62,54 | 0,9319 ± 0,8377 | 3,2624 ± 3,5562 | 0 / 0 |
| Domínio | 40 | A | 190,32 ± 18,98 | 1,4812 ± 0,0842 | 4,6386 ± 0,4700 | 0 / 0 |
| Domínio | 40 | B | 79,60 ± 38,45 | 0,7097 ± 0,3894 | 1,5296 ± 1,1529 | 0 / 0 |
| Domínio | 40 | C | 142,91 ± 136,16 | 0,9397 ± 0,8718 | 3,3345 ± 3,7108 | 0 / 0 |
| Domínio | 80 | A | 379,25 ± 39,33 | 1,4929 ± 0,0871 | 4,7122 ± 0,4955 | 0 / 0 |
| Domínio | 80 | B | 139,50 ± 83,86 | 0,7033 ± 0,3889 | 1,5105 ± 1,1541 | 0 / 0 |
| Domínio | 80 | C | 275,28 ± 282,82 | 0,9345 ± 0,8660 | 3,3119 ± 3,6737 | 0 / 0 |
| Perturbações | 20 | A | 32,81 ± 23,67 | 1,1623 ± 0,3068 | 3,2324 ± 1,3612 | 0 / 0 |
| Perturbações | 20 | B | 22,52 ± 19,09 | 0,4855 ± 0,4704 | 0,9992 ± 1,4743 | 0 / 0 |
| Perturbações | 20 | C | 0,34 ± 0,13 | 0,0611 ± 0,0242 | 0,0203 ± 0,0097 | 0 / 0 |
| Perturbações | 40 | A | 123,12 ± 39,47 | 1,5103 ± 0,1214 | 4,8182 ± 0,7170 | 0 / 0 |
| Perturbações | 40 | B | 37,08 ± 37,56 | 0,4367 ± 0,3812 | 0,7779 ± 1,0788 | 0 / 0 |
| Perturbações | 40 | C | 0,86 ± 0,45 | 0,0770 ± 0,0354 | 0,0282 ± 0,0183 | 0 / 0 |
| Perturbações | 80 | A | 311,81 ± 58,68 | 1,4985 ± 0,0927 | 4,7452 ± 0,5368 | 0 / 0 |
| Perturbações | 80 | B | 65,44 ± 75,49 | 0,4099 ± 0,3436 | 0,6829 ± 0,9234 | 0 / 0 |
| Perturbações | 80 | C | 2,22 ± 1,14 | 0,0958 ± 0,0254 | 0,0367 ± 0,0158 | 0 / 0 |
| Origem exata | 20 | A | 21,51 ± 33,48 | 0,7732 ± 0,6634 | 1,8990 ± 2,4909 | 0 / 0 |
| Origem exata | 20 | B | 22,76 ± 19,20 | 0,4856 ± 0,4707 | 1,0002 ± 1,4763 | 0 / 0 |
| Origem exata | 20 | C | 0,00 ± 0,00 | 0,0000 ± 0,0000 | 0,0000 ± 0,0000 | 0 / 0 |
| Origem exata | 40 | A | 102,01 ± 58,85 | 1,5086 ± 0,1268 | 4,7984 ± 0,7615 | 0 / 0 |
| Origem exata | 40 | B | 37,33 ± 37,54 | 0,4367 ± 0,3812 | 0,7781 ± 1,0792 | 0 / 0 |
| Origem exata | 40 | C | 0,00 ± 0,00 | 0,0000 ± 0,0000 | 0,0000 ± 0,0000 | 0 / 0 |
| Origem exata | 80 | A | 290,85 ± 77,63 | 1,4990 ± 0,0930 | 4,7448 ± 0,5415 | 0 / 0 |
| Origem exata | 80 | B | 65,69 ± 75,40 | 0,4097 ± 0,3436 | 0,6827 ± 0,9231 | 0 / 0 |
| Origem exata | 80 | C | 0,00 ± 0,00 | 0,0000 ± 0,0000 | 0,0000 ± 0,0000 | 0 / 0 |

Na tabela seguinte, o custo exclui a origem. A última coluna mostra o custo do checkpoint de 250 mil passos, avaliado nos mesmos estados. O melhor checkpoint é escolhido pela validação de 20 s.

| Config. | Seed | Transições em best.pt | Custo 80 s best | Estado + esforço | Norma RMS final | Taxa final | Custo 80 s last |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 10 | 220000 | 295,05 | 277,55 + 17,50 | 1,4450 | 4,4321 | 345,63 |
| A | 11 | 220000 | 387,40 | 372,05 + 15,35 | 1,6034 | 5,3508 | 440,65 |
| A | 12 | 240000 | 288,67 | 271,31 + 17,37 | 1,4442 | 4,4352 | 321,65 |
| B | 10 | 200000 | 38,90 | 28,33 + 10,57 | 0,2573 | 0,2159 | 208,48 |
| B | 11 | 90000 | 41,95 | 33,59 + 8,37 | 0,3179 | 0,5030 | 222,00 |
| B | 12 | 25000 | 154,68 | 116,99 + 37,69 | 0,8097 | 1,7679 | 312,54 |
| C | 10 | 215000 | 40,04 | 22,96 + 17,08 | 0,2072 | 0,4757 | 158,21 |
| C | 11 | 245000 | 7,11 | 4,64 + 2,47 | 0,1232 | 0,0541 | 5,42 |
| C | 12 | 215000 | 104,08 | 96,86 + 7,21 | 0,4010 | 1,3142 | 120,80 |

## Equilíbrio e estabilidade local

| Config. | Seed | u(0) | ‖F_cl(0)‖ | ∂u/∂x na origem | Autovalores | ρ | Diagnóstico |
|---|---:|---:|---:|---|---|---:|---|
| A | 10 | 0,0020563 | 0,00002067 | —/— | — | — | Origem fora do equilíbrio |
| A | 11 | -0,1492880 | 0,00150036 | —/— | — | — | Origem fora do equilíbrio |
| A | 12 | -0,0007645 | 0,00000768 | —/— | — | — | Origem fora do equilíbrio |
| B | 10 | 0,5487247 | 0,00551475 | —/— | — | — | Origem fora do equilíbrio |
| B | 11 | -0,7766981 | 0,00780591 | —/— | — | — | Origem fora do equilíbrio |
| B | 12 | -0,5656410 | 0,00568476 | —/— | — | — | Origem fora do equilíbrio |
| C | 10 | 0,0000000 | 0,00000000 | -1,37843/-0,93891 | 1.000222223-0.015459131i, 1.000222223+0.015459131i | 1,000341682 | Localmente instável |
| C | 11 | 0,0000000 | 0,00000000 | -2,25793/-0,54246 | 1.002192345-0.017961574i, 1.002192345+0.017961574i | 1,002353289 | Localmente instável |
| C | 12 | 0,0000000 | 0,00000000 | -1,44018/-0,83628 | 1.000736426-0.015642814i, 1.000736426+0.015642814i | 1,000858677 | Localmente instável |

## Interpretação dos resultados

- **Mesmo orçamento.** Em 80 s e excluindo a origem, a diferença de custo em relação a A foi -75,7% para B e -84,4% para C. Nas condições do domínio, a diferença para C foi -27,4%. Sinal negativo indica redução de custo.
- **Efeito da centragem.** C reduziu o custo nas perturbações em relação a B em 96,6%. O RMS final médio passou de 0,40986 para 0,09579. Para raio 0,001, a norma final média relativa ao raio inicial foi 336,9288 em B e 58,0201 em C. Essas comparações excluem a origem exata.
- **Oscilações e custo em A.** 102/102 trajetórias tiveram dispersão temporal do estado acima de 0,05 nos últimos 16 s. Em 0/102, a taxa de custo nesse trecho ficou em 10⁻³ ou menos. Em 0/102, o estado permaneceu praticamente estacionário fora da origem (dispersão ≤0,001 e RMS >0,01). Em média, J(80)−J(40) foi 188,73 e a taxa final foi 4,73935. Esses valores medem persistência na janela observada.
- **Oscilações e custo em B.** 74/102 trajetórias tiveram dispersão temporal do estado acima de 0,05 nos últimos 16 s. Em 0/102, a taxa de custo nesse trecho ficou em 10⁻³ ou menos. Em 28/102, o estado permaneceu praticamente estacionário fora da origem (dispersão ≤0,001 e RMS >0,01). Em média, J(80)−J(40) foi 33,93 e a taxa final foi 0,82892. Esses valores medem persistência na janela observada.
- **Oscilações e custo em C.** 86/102 trajetórias tiveram dispersão temporal do estado acima de 0,05 nos últimos 16 s. Em 8/102, a taxa de custo nesse trecho ficou em 10⁻³ ou menos. Em 0/102, o estado permaneceu praticamente estacionário fora da origem (dispersão ≤0,001 e RMS >0,01). Em média, J(80)−J(40) foi 24,48 e a taxa final foi 0,61463. Esses valores medem persistência na janela observada.
- **Estabilidade local.** Entre os três melhores checkpoints de C, 0 foram classificados como localmente estáveis e 3 como localmente instáveis. Nos checkpoints finais a contagem foi 2/3. A classificação exige equilíbrio e margem em torno de ρ=1. O raio espectral descreve comportamento local. As trajetórias de domínio avaliam outras regiões da malha fechada.
- **Custo e variabilidade.** Usando a soma descritiva da média e de um desvio padrão do custo a 80 s fora da origem, C teve o menor valor. A, B e C obtiveram 378,96, 144,50 e 99,72, respectivamente. Os três valores individuais constam na tabela por seed.
- **Condições do domínio.** Usando somente os seis estados de domínio, B teve o melhor compromisso pelo mesmo critério. B apresentou custo 139,50 ± 83,86 e C apresentou 275,28 ± 282,82. A média conjunta fora da origem dá peso maior às perturbações, que são 28 dos 34 estados dessa comparação.

## Diagnósticos dos críticos

Resumo das amostras após 200 mil transições, agregando as três seeds por configuração. As taxas de atualização e a escala da recompensa são iguais.

| Config. | Mediana de Q₁ médio | Máximo absoluto do alvo | Mediana do erro TD₁ absoluto médio | Mediana da norma do gradiente de Q₁ |
|---|---:|---:|---:|---:|
| A | -7,482 | 11,930 | 0,1190 | 1,1718 |
| B | -6,359 | 11,507 | 0,1248 | 1,7349 |
| C | -6,317 | 11,411 | 0,1208 | 1,8066 |

Os diagnósticos do crítico registram a escala e o erro da atualização de valor. A escolha dos checkpoints usa as trajetórias de validação.

## Comparação com os artefatos históricos

Todos os números abaixo excluem a origem e usam os mesmos estados de teste. Os artefatos de μ=1 têm o mesmo orçamento desta rodada, exceto a variante da triagem de 20 mil. Os históricos originais usam o último checkpoint. A triagem usa seleção por validação longa. O checkpoint com μ=0,15 pertence a outra planta.

| Artefato | Seeds | Checkpoint | Custo a 20 s | Custo a 40 s | Custo a 80 s | Taxa final a 80 s |
|---|---:|---|---:|---:|---:|---:|
| μ=1, γ=0,9 | 2 | last | 120,26 | 284,88 | 614,06 | 8,2426 |
| μ=1, γ=1 | 2 | last | 58,97 | 170,94 | 393,14 | 5,5974 |
| μ=0,15, γ=0,99 | 1 | last | 48,17 | 162,27 | 472,90 | 8,0531 |
| Triagem de 20 mil com fator por norma | 3 | best | 85,47 | 217,09 | 481,37 | 6,6092 |
| A, reprodução atual | 3 | last | 67,57 | 168,54 | 369,31 | 5,0476 |
| B, contínuo | 3 | best | 27,19 | 44,58 | 78,51 | 0,8289 |
| C, centrado | 3 | best | 13,77 | 25,93 | 50,41 | 0,6146 |
