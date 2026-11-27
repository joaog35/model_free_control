# MIONet em horizontes de 10, 15 e 20 s

## Protocolo

Mantive a dinâmica não linear, a mesma malha de 24 células, o integrador, o forçamento, as condições de contorno e o funcional do teste de 2 s. O passo continuou em 0,02 s, resultando em 500, 750 e 1.000 ações. O final do episódio foi fixado no horizonte de cada experimento. As políticas observaram o novo estado a cada passo do integrador. O professor IPOPT foi resolvido para o horizonte completo de cada caso, com a penalidade terminal no novo tempo final.

Usei os casos 76, 85 e 87 do relatório principal. São, respectivamente, o primeiro caso de teste, o de maior gap e o representativo da mediana superior de gap em 2 s. As condições iniciais e as referências estáticas inéditas são idênticas em todos os horizontes. [Perfis dos casos](MIONET_SUPERVISIONADA.md#condições-iniciais-e-referências-testadas)

1. **Pesos congelados.** Avaliei o checkpoint de 2 s alimentando a trunk com o tempo absoluto e, em outra execução, com o relógio reescalado $2t/T$. Em ambos os casos, o simulador avançou no tempo físico. O tempo reescalado manteve as coordenadas da trunk dentro da faixa de treino.
2. **Ajuste supervisionado.** Para cada horizonte, usei 32 perfis do conjunto original de treino e 8 de validação, com novas trajetórias IPOPT. Ajustei os pesos de 2 s por 300 épocas, com a mesma arquitetura e normalizações. A cada época, usei 128 snapshots por caso, incluindo os 16 primeiros e os 16 últimos passos. A época zero equivale ao checkpoint congelado com relógio reescalado. A seleção usou o custo do rollout no horizonte completo.
3. **Refinamento em malha fechada.** Partindo do checkpoint escolhido no ajuste supervisionado, fiz 240 épocas com Adam. A perda somou o MSE supervisionado ao custo físico de três trechos de 24 passos realimentados. Os trechos cobrem início, uma janela intermediária amostrada e o final com penalidade terminal. A janela intermediária foi ponderada pelo número de passos que representa. Cada trecho começa no estado IPOPT do seu instante inicial. A seleção comparou as épocas pelo custo em validação no horizonte completo, incluindo a época zero.

## Resultados de teste

A extrapolação direta do tempo absoluto produziu custos entre 63 e 1.299, para custos IPOPT entre 0,071 e 0,473. Reescalar o relógio reduziu fortemente essa discrepância, mas o gap acumulado do caso 85 continuou crescendo com o horizonte. Nas tabelas, cada gap é relativo ao custo IPOPT do mesmo caso. O gap médio é a média aritmética dos três gaps individuais.

| T (s) | IPOPT médio | Reescalado médio | MSE ajustado médio | Refinado médio | Gap médio reescalado | Gap médio refinado | RMSE campo reescalado (mT) | RMSE campo refinado (mT) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0,24278 | 0,30251 | 0,30251 | 0,27084 | 54,70% | 23,01% | 1,125 | 1,041 |
| 15 | 0,24745 | 0,36477 | 0,36477 | 0,30416 | 98,92% | 45,95% | 1,018 | 0,910 |
| 20 | 0,25212 | 0,47556 | 0,47556 | 0,31362 | 174,51% | 44,33% | 1,013 | 0,795 |

O RMSE de campo mede o rastreamento da referência. Os links na tabela por caso abrem os mapas do controle, do erro de controle e do campo físico para o modelo refinado. Os custos do controle congelado com relógio absoluto aparecem sem percentual pela magnitude da extrapolação. Os arquivos JSON incluem esses gaps completos.

| T (s) | Caso e mapa | IPOPT | Congelado, tempo absoluto | Congelado, tempo reescalado (gap) | Ajuste MSE (gap) | Refinado (gap) |
|---:|---|---:|---:|---:|---:|---:|
| 10 | [76](results_mionet_extended_10/refined/evaluation/T10_76_absolute.png) | 0,19314 | 91,99 | 0,20004 (3,57%) | 0,20004 (3,57%) | 0,19931 (3,19%) |
| 10 | [85](results_mionet_extended_10/refined/evaluation/T10_85_absolute.png) | 0,07056 | 102,77 | 0,17325 (145,53%) | 0,17325 (145,53%) | 0,11135 (57,81%) |
| 10 | [87](results_mionet_extended_10/refined/evaluation/T10_87_absolute.png) | 0,46462 | 63,27 | 0,53424 (14,98%) | 0,53424 (14,98%) | 0,50184 (8,01%) |
| 15 | [76](results_mionet_extended_15/refined/evaluation/T15_76_absolute.png) | 0,19654 | 547,40 | 0,21037 (7,04%) | 0,21037 (7,04%) | 0,20252 (3,04%) |
| 15 | [85](results_mionet_extended_15/refined/evaluation/T15_85_absolute.png) | 0,07715 | 534,86 | 0,27808 (260,44%) | 0,27808 (260,44%) | 0,16931 (119,45%) |
| 15 | [87](results_mionet_extended_15/refined/evaluation/T15_87_absolute.png) | 0,46866 | 497,67 | 0,60586 (29,28%) | 0,60586 (29,28%) | 0,54064 (15,36%) |
| 20 | [76](results_mionet_extended_20/refined/evaluation/T20_76_absolute.png) | 0,19994 | 1298,06 | 0,22852 (14,30%) | 0,22852 (14,30%) | 0,21199 (6,03%) |
| 20 | [85](results_mionet_extended_20/refined/evaluation/T20_85_absolute.png) | 0,08374 | 1028,58 | 0,46383 (453,89%) | 0,46383 (453,89%) | 0,17584 (109,98%) |
| 20 | [87](results_mionet_extended_20/refined/evaluation/T20_87_absolute.png) | 0,47270 | 1103,06 | 0,73433 (55,35%) | 0,73433 (55,35%) | 0,55304 (17,00%) |

- [Custo acumulado e erro de rastreamento no caso 85](results_mionet_extended_frozen/comparacao_caso_85.png)
- [Curvas de seleção pelo custo em malha fechada](results_mionet_extended_frozen/validacao.png)
- [Pesos congelados em 10 e 15 s](results_mionet_extended_frozen/metrics.json) · [Pesos congelados em 20 s](results_mionet_extended_frozen_20/metrics.json)
- Checkpoints refinados de [10 s](results_mionet_extended_10/refined/best.pt), [15 s](results_mionet_extended_15/refined/best.pt) e [20 s](results_mionet_extended_20/refined/best.pt).

## Mapas do controle persistente

Em 20 s, os mapas abaixo usam uma escala de cores para os primeiros 2 s e outra para o resto do horizonte. Cada janela compartilha a mesma escala entre IPOPT e MIONet, sem recorte de amplitudes. No caso 85, a faixa de controle normalizado vai de −1,290 a +1,290 no transiente e de −0,098 a +0,098 após 2 s. [Caso 76](results_mionet_extended_20/refined/evaluation/controle_persistente/caso_76.png) · [Caso 85](results_mionet_extended_20/refined/evaluation/controle_persistente/caso_85.png) · [Caso 87](results_mionet_extended_20/refined/evaluation/controle_persistente/caso_87.png)

## Seleção na validação

| T (s) | Dispositivo | Época MSE selecionada | Época refinada selecionada | IPOPT | Antes de ajustar | MSE na época final, custo fechado | Refinado selecionado, custo fechado |
|---:|---|---:|---:|---:|---:|---:|---:|
| 10 | cuda:0 | 0 | 155 | 0,20872 | 0,28076 | 16,42515 | 0,24945 |
| 15 | cuda:1 | 0 | 95 | 0,21336 | 0,36044 | 52,41061 | 0,27640 |
| 20 | cuda:0 | 0 | 155 | 0,21801 | 0,50114 | 59,05685 | 0,30312 |

O ajuste só por MSE selecionou a época zero nos três horizontes. Em 20 s, o refinamento reduziu o custo médio de teste de 0,47556 para 0,31362 e o RMSE médio de rastreamento de 1,013 para 0,795 mT. O caso 85 ainda custou 0,17584 contra 0,08374 do IPOPT. O erro de rastreamento persistente aparece na curva de custo acumulado. Nenhum dos rollouts registrou falha numérica.

Os três casos de teste permaneceram fora do treino e da seleção. Os resultados medem os perfis escolhidos e o regime de referência estática. Os checkpoints de 2 s foram preservados.

## Reprodução

Execute em `control_pinn`. Os índices CUDA podem ser ajustados às GPUs disponíveis. Use diretórios novos para manter os artefatos de uma execução anterior.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python evaluate_long_mionet.py --horizons 10 15 --output results_mionet_extended_frozen
python evaluate_long_mionet.py --horizons 20 --output results_mionet_extended_frozen_20

for T in 10 15 20; do
    out="results_mionet_extended_${T}"
    teacher=results_mionet_extended_frozen
    gpu=cuda:0
    if [ "$T" = 15 ]; then gpu=cuda:1; fi
    if [ "$T" = 20 ]; then teacher=results_mionet_extended_frozen_20; fi
    python train_long_mionet.py prepare --horizon "$T" --output "$out"
    python train_long_mionet.py train --device "$gpu" --output "$out"
    python evaluate_long_mionet.py --horizons "$T" --checkpoint "$out/best.pt" \
        --teachers "$teacher" --output "$out/evaluation"
    python train_long_mionet.py refine --device "$gpu" --output "$out"
    python evaluate_long_mionet.py --horizons "$T" --checkpoint "$out/refined/best.pt" \
        --teachers "$teacher" --output "$out/refined/evaluation"
done

python plot_long_mionet_summary.py
python plot_mionet_steady_control.py
```
