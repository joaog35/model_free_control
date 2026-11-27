# Reseleção do TD3 para Van der Pol

**A seleção original de 20 s deixou de escolher os dois únicos checkpoints localmente estáveis da rodada completa.** Ambos eram `last.pt` de C, nas seeds 11 e 12. A seleção de 80 s recuperou os dois. O efeito em condições afastadas depende fortemente da seed. A seed 11 atraiu todos os 30 estados de domínio até 200 s. A seed 12 atraiu as 48 perturbações, mas manteve oscilações nos 30 estados de domínio.

## Inventário e estabilidade

As pastas oficiais de A, B e C contêm 18 checkpoints, todos `best.pt` ou `last.pt`, sem outros snapshots intermediários. Os 18 atores são distintos pelo hash de tensores, buffers e parâmetros de avaliação. Os pontos intermediários das curvas de validação registram métricas. Os pesos correspondentes só estão disponíveis quando foram preservados em um dos dois arquivos. O arquivo de auditoria de arredondamento contém dois atores com tensores iguais aos oficiais da seed 11 e uma execução interrompida da seed 12, com snapshot a 35 mil transições, anterior à correção de zero exato. Esses arquivos estão identificados separadamente e excluídos da seleção das execuções oficiais. Nenhum checkpoint foi alterado ou treinado nesta análise.

Todos os candidatos A e B têm ação não nula na origem. Para eles, a tabela registra a ação, o vetor de deslocamento em um passo e a ausência de equilíbrio. Todos os candidatos C têm ação e deslocamento exatamente nulos. O Jacobiano de C mede o mapa RK4 com a ação retida durante o passo de 0,01 s. A classificação usa autograd em float64, diferenças finitas centrais em float64 e float32 em cinco passos de 10⁻³ a 10⁻⁷, conferência lateral em float64 e margem espectral de pelo menos 10⁻⁶. As matrizes, autovalores e erros numéricos estão nos CSVs.

| Candidato de C | Seed | Transições | Raio espectral | log(ρ)/Δt (s⁻¹) | Diagnóstico |
|---|---:|---:|---:|---:|---|
| best | 10 | 215.000 | 1,000341682 | +0,03416 | Instável |
| last | 10 | 250.000 | 1,001957777 | +0,19559 | Instável |
| best | 11 | 245.000 | 1,002353289 | +0,23505 | Instável |
| last | 11 | 250.000 | 0,998108053 | −0,18937 | Estável |
| best | 12 | 215.000 | 1,000858677 | +0,08583 | Instável |
| last | 12 | 250.000 | 0,997564507 | −0,24385 | Estável |

## Seleção de 80 s

A validação foi gerada pela seed 93017, com 12 pontos uniformes em [−2, 2]² condicionados a ‖x‖≥0,5 e 24 perturbações em direções sorteadas, oito em cada raio 0,1, 0,01 e 0,001. Todos os seis candidatos oficiais de C foram simulados deterministamente até 80 s. A origem exata foi registrada separadamente. O escore dá peso 0,5 a cada grupo e soma custo sem desconto e quatro segundos à taxa média de custo no último quinto. A seleção foi gravada antes da avaliação final.

| Seed | Escolhido | Escore | Custo de domínio na validação | Custo das perturbações na validação |
|---|---|---:|---:|---:|
| 10 | Sem elegível | — | — | — |
| 11 | last.pt | 14,410 | 28,632 | 0,1873 |
| 12 | last.pt | 359,369 | 684,177 | 0,0238 |

Os dois elegíveis passaram sem falhas e foram os únicos elegíveis em suas seeds. Não houve disputa entre dois candidatos estáveis na mesma seed. A melhora perto da origem evidencia o efeito do filtro de estabilidade. Este inventário não permite medir separadamente o ganho de ranquear candidatos estáveis por 80 s em vez de 20 s.

## Teste independente

A seed 74183 gerou 30 estados de domínio e 48 perturbações em novas direções, 16 por raio. Todas as políticas usam os mesmos casos, incluindo a origem como diagnóstico separado. A avaliação em lote aplica a mesma política gravada e o mesmo integrador. Em todas as políticas, a checagem inicial usou o simulador anterior em três condições. Para os dois escolhidos, a checagem adicional cobriu seis condições até 200 s, com erro absoluto máximo de 5,96×10⁻⁸ em estado e 2,38×10⁻⁷ em ação. Trajetórias que ultrapassam norma 100 ou têm valor não finito recebem custo infinito. Não houve falhas.

| Referência | Seeds | Domínio 20 s | Domínio 80 s | Perturbações 20 s | Perturbações 80 s |
|---|---:|---:|---:|---:|---:|
| A best original | 3 | 93,736 | 377,350 | 32,594 | 311,050 |
| B best original | 3 | 47,373 | 137,408 | 22,412 | 65,352 |
| C best original | 3 | 74,455 | 272,957 | 0,3555 | 2,1823 |
| C last | 3 | 85,733 | 315,741 | 1,6383 | 46,4066 |
| C selecionado | **2** | 95,769 | 355,124 | 0,1404 | 0,1509 |

A tabela resume médias entre seeds. Os desvios padrão, parcelas de custo, normas, saturação e números de falhas estão em `test_summary.csv`. A comparação pareada a 80 s separa a mudança de checkpoint da ausência da seed 10.

| Seed | Domínio C best → escolhido, 80 s | Perturbações C best → escolhido, 80 s | Domínio escolhido, 200 s | Perturbações escolhidas, 200 s |
|---|---:|---:|---:|---:|
| 11 | 19,725 → 27,389 | 3,5259 → 0,2753 | 27,389 | 0,2753 |
| 12 | 580,123 → 682,860 | 1,6882 → 0,0265 | 1.711,855 | 0,0265 |

- **Perturbações.** Nos dois escolhidos, 96 de 96 trajetórias de perturbação permaneceram abaixo de ‖x‖=10⁻³ durante todo o último quinto da janela de 80 s. O custo ficou praticamente constante entre 80 e 200 s. Os melhores checkpoints originais de C mantiveram oscilações nas perturbações.
- **Domínio, seed 11.** Aos 80 s o escolhido custou mais que o `best.pt` original, mas sua taxa de custo final caiu de 0,05419 para 0,000033. Até 200 s, 30 de 30 estados permaneceram abaixo de 10⁻³ no último quinto, com custo acumulado praticamente constante após 80 s. O teste a 200 s foi reservado aos escolhidos. A comparação direta com os demais termina em 80 s.
- **Domínio, seed 12.** A política é localmente estável e atraiu todas as pequenas perturbações testadas, mas 0 de 30 estados afastados atingiram o mesmo critério aos 200 s. A taxa de custo final ficou em aproximadamente 8,575 e o custo acumulado cresceu para 1.711,855. Os retratos de fase e a dispersão na cauda indicam oscilações persistentes.
- **Limite do resultado.** A estabilidade local favorece o controle de perturbações pequenas, mas a região de atração continua dependente da seed. A cobertura do domínio de treino não ficou resolvida. Os resultados finitos permitem comparar os casos testados e não delimitam a região de atração de forma exata.

## Arquivos e reprodução

Execute a partir da raiz, com PyTorch, NumPy e Matplotlib. O script exige um diretório novo para preservar os resultados.

```bash
MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python deep_rl/reselect_td3.py \
  --source deep_rl/results_td3_full --output deep_rl/results_td3_reselection_repro
```

- [Inventário oficial](inventory.csv), [arquivo de auditoria](archived_checkpoints.csv), [estabilidade](stability.csv), [diferenças finitas](finite_differences.csv) e [checagem de simulação a 200 s](simulator_check_200s.csv).
- [Conjunto de validação](validation.json), [escores](validation_scores.csv), [seleção por seed](selection.json) e [conjunto de teste](test.json).
- [Métricas por trajetória](test_trajectories.csv), [por grupo e seed](test_groups.csv) e [resumo com dispersão e número de seeds](test_summary.csv).
- [Trajetórias da seed 11](trajetorias_seed11.png), [trajetórias da seed 12](trajetorias_seed12.png), [perturbações da seed 11](perturbacoes_seed11.png) e [perturbações da seed 12](perturbacoes_seed12.png).
