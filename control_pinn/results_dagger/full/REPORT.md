# Comparação completa DAgger: uma rodada de coleta, treino de orçamento fixo

Checkpoint inicial: `results_sampling/full/adaptive/mionet.pt`; SHA256 `59f5278edfadcc353c9638232064d7731c323995842794999364eb3dcd10ce9c`.
Malha: 40 elementos, T=2.0, dt=0.0025,
64/12/12 casos;
ator aditivo e coestado reconstruído. Ambos os braços usam o mesmo checkpoint,
normalizadores, seed 10, pesos de loss, Adam reiniciado
e LR 0.0001 até 1e-05.
Amostragem adaptativa 40/40/20 nos dados originais, EMA 0.9 e warmup 5.

**1000 épocas x 20 passos = 20000 atualizações por braço**, sem parada
antecipada. Lote total de 128 perfis. O DAgger usa 96 originais e 32 rótulos
novos por lote; o controle usa 128 originais. Total de 2560000 perfis
em cada braço. Somente a supervisão de controle recebe os rótulos DAgger.
Coestado, otimalidade e replay seguem o pipeline existente.

Foram reutilizados os 48 rótulos convergidos do piloto,
coletados com esse mesmo checkpoint e sem consultar validação/teste. Não houve
nova coleta nem atualização do conjunto durante esta execução: é uma rodada
com orçamento de treino ampliado. Tempo histórico da coleta (incluindo a
verificação de retomada): 34.98518742100714 s.

O checkpoint inicial (época zero) permanece candidato. A seleção usa somente
o custo fechado médio de validação. Todos os casos são simulados desde t=0
até T. O teste é reportado após a seleção, sem escolher pesos pelo teste.

## validation

Fonte: J=2.027186; IPOPT=1.084125.

| Braço | J fechado | Gap absoluto | Gap relativo | Campo | Esforço | Época selecionada | Treino (min) |
|---|---:|---:|---:|---:|---:|---:|---:|
| original_only | 1.984461 | 0.900335 | 83.05% | 1.910667 | 0.073795 | 140 | 63.95 |
| dagger | 1.981317 | 0.897191 | 82.76% | 1.905379 | 0.075939 | 440 | 64.27 |

Redução DAgger contra fine-tuning original: **0.16%**.

## test

Fonte: J=2.625251; IPOPT=0.664529.

| Braço | J fechado | Gap absoluto | Gap relativo | Campo | Esforço | Época selecionada | Treino (min) |
|---|---:|---:|---:|---:|---:|---:|---:|
| original_only | 2.225918 | 1.561389 | 234.96% | 2.167151 | 0.058767 | 140 | 63.95 |
| dagger | 2.190804 | 1.526275 | 229.68% | 2.129393 | 0.061411 | 440 | 64.27 |

Redução DAgger contra fine-tuning original: **1.58%**.

## Reprodução

```bash
python run_dagger_full.py --arm original_only --device cuda:0
python run_dagger_full.py --arm dagger --device cuda:1
python run_dagger_full.py --arm report
```

Os braços foram executados simultaneamente em duas RTX 5090; os tempos são
de parede por processo. Para reproduzir sem sobrescrever estes checkpoints,
use `--out results_dagger/full_repeat` nos três comandos. Com uma GPU, execute
os dois braços em sequência com `--device cuda:0`.

Configuração: `config_mionet_dagger_full.json`. Os rótulos foram reutilizados
de `results_dagger/pilot/collection/labels.npz`. Comandos de coleta, retomada
e novas rodadas estão em `MIONET_DAGGER.md`. Mais rodadas de coleta não foram
executadas nesta comparação. Checkpoints anteriores foram preservados.

Resultados completos: `comparison.json`, `comparison.csv`, `validation.png`.
Cada braço tem `mionet.pt`, `mionet_last.pt`, métricas por partição/caso e
histórico de validação. Os hashes de entrada são conferidos pelo relatório.
O ensaio usa uma única semente e o conjunto de 48 rótulos; os resultados não
estabelecem robustez estatística ou superioridade para outras coletas.
