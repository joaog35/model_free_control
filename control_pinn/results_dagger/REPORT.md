# DAgger: implementação e piloto

Implementado sem mudar a arquitetura aditiva, a reconstrução de coestado,
a condição de otimalidade ou o replay FEM. A supervisão de controle mantém
lote total fixo e usa 75% de dados originais com amostragem adaptativa 40/40/20
mais 25% de exemplos DAgger sorteados do agregado. Os escores adaptativos
continuam sendo medidos nos estados IPOPT originais, sem contaminar a EMA
com estados DAgger distintos no mesmo caso/passo.

## Resultado principal: não houve ganho neste piloto

Checkpoint fonte: `results_sampling/full/adaptive/mionet.pt`, SHA256
`59f5278edfadcc353c9638232064d7731c323995842794999364eb3dcd10ce9c`. Os 12 casos de validação foram avaliados em malha fechada desde
0 até T=2, com 40 elementos e dt=0.0025. Nenhum caso de validação foi
rotulado ou usado para atualizar prioridades.

| Modelo selecionado | J validação | Gap absoluto IPOPT | Gap relativo | Rastreamento do campo | Esforço de controle |
|---|---:|---:|---:|---:|---:|
| initial_checkpoint | 2.027186 | 0.943061 | 86.99% | 1.954365 | 0.072821 |
| original_only | 2.027186 | 0.943061 | 86.99% | 1.954365 | 0.072821 |
| dagger | 2.027186 | 0.943061 | 86.99% | 1.954365 | 0.072821 |
| IPOPT | 1.084125 | 0 | 0% | 1.002643 | 0.081482 |

Ambos os fine-tunings executaram **600 atualizações** (30 épocas x 20),
com o mesmo checkpoint inicial, semente, LR, tamanho total de lote, perdas,
normalização congelada, novo Adam e scheduler iguais. O braço DAgger consumiu
19.200 perfis novos e 57.600 originais; o controle consumiu 76.800 originais.
A mistura de dados foi a única diferença de treinamento entre os braços.
O amostrador adaptativo reiniciou sua EMA igualmente nos braços e chegou à
fase 40/40/20 na época 6.

O checkpoint da **época zero** foi o melhor em ambos os braços: nenhum
superou o custo inicial 2.027186 na validação. A última época teve custos
2.279746 (originais) e 2.248863 (DAgger), ambos superiores ao inicial.
Os parâmetros do último ator mudaram (diferença máxima 0.018283 e 0.021587,
respectivamente), comprovando que houve treino; os checkpoints selecionados
retiveram os pesos iniciais. Esse resultado não demonstra benefício do DAgger
com 48 rótulos e estes hiperparâmetros. A métrica desta tabela é **validação**,
diferente do custo de teste 2.625250 reportado anteriormente para a fonte.

## Coleta

12 casos de treino sorteados sem reposição, quatro passos distintos por caso,
sem k=0 ou N: dois nos primeiros 10%, um de maior desvio FEM e um uniforme
no restante. O checkpoint ficou fixo durante os rollouts. Cache completo dos
estados antes das ações e dos controles aplicados em `pilot/collection/`.

**48/48 rótulos válidos, zero falhas; coleta: 34.985 s**. Apenas a primeira
ação distribuída da reotimização de k até o T original foi adicionada à base.
Retomada real da coleta: **48 rótulos reutilizados, zero rótulos novos**, sem
repetir os IPOPTs correspondentes (`logs/resume.log`). O arquivo próprio é
`pilot/collection/labels.npz`, com estado, ação, caso, passo e proveniência.
Falhas, quando houver, são anexadas a `failures.jsonl`. Escritas de rótulos,
planos e progresso são atômicas; rótulos válidos são salvos após cada consulta.

## Sufixo e alinhamento

No caso 69, referência variável com frequência 0.23207777 Hz, reotimizado a
partir do passo 266 (t=0.665) até T=2:

- erro máximo da primeira ação: **5.008e-14**;
- custo do sufixo: **0.005314463473765379**;
- diferença para o custo da cauda original: **4.250e-17**.

`start=k` preserva os índices globais da referência e do forçamento. O custo
retornado usa desconto relativo ao passo k, incluindo o terminal original.
Testes adicionais exercitam gamma=0.93, terminal não nulo, soma e integral,
forçamento variável e sufixo de apenas uma ação.

## Smoke

Checkpoint pequeno treinado `results_sampling/small/adaptive/mionet.pt`;
coleta de dois casos, oito rótulos válidos, zero falhas, **0.210 s**. Cada
braço executou 14 atualizações, lote de 64 perfis, 16 deles DAgger no braço
misto: 224 exposições DAgger ao todo. Ambos carregaram o checkpoint fonte e
entraram na fase adaptativa na época 6. O melhor custo de validação permaneceu
0.507323, época zero, nos dois braços. O smoke verifica o pipeline completo,
não convergência em somente 14 atualizações.

23 testes direcionados passaram; suíte ampla: 38/40. Permanecem os dois
problemas anteriores do DeepONet: perfil inicial vazio rejeitado e limiar de
redução de RMSE não alcançado. Os três testes DAgger também passaram após
incluir a verificação de agregação de uma segunda rodada. Logs em `logs/`.

## Arquivos e comandos

Modificados: `magnetic_diffusion_numeric.py` (solver/rollout de sufixo),
`magnetic_diffusion_mionet.py` (carga de pesos e mistura do lote),
`mionet_config.py` (opção dagger, desabilitada por padrão).
Adicionados: `mionet_dagger.py`, `dagger_mionet.py`, `test_mionet_dagger.py`,
`config_mionet_dagger_smoke.json`, `config_mionet_dagger_pilot.json`,
`MIONET_DAGGER.md` e artefatos em `results_dagger/`.

Comando do piloto e comparação executados:

```bash
python dagger_mionet.py --mode compare --checkpoint results_sampling/full/adaptive/mionet.pt --dataset results_mionet/dataset.npz --config config_mionet_dagger_pilot.json --out results_dagger/pilot --device cuda:0
```

Para reproduzir, use outro `--out`, por exemplo `results_dagger/pilot_server`.
Configuração, smoke, retomada, coleta separada, treino e rodadas adicionais:
`MIONET_DAGGER.md` na raiz. Os checkpoints e datasets anteriores foram preservados.
