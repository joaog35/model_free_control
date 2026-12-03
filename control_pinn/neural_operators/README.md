# Operadores de controle da difusão magnética

Execute da raiz do repositório, no ambiente Python com PyTorch, NumPy, SciPy e CasADi. A opção `--device` permite escolher a GPU. O padrão `auto` usa CUDA quando disponível.

```bash
python control_pinn/neural_operators/run.py pno train --device cuda:0
python control_pinn/neural_operators/run.py pno evaluate --device cuda:0
python control_pinn/neural_operators/run.py fno train --device cuda:1
python control_pinn/neural_operators/run.py fno evaluate --device cuda:1
```

Use `--output DIRETORIO` nas duas etapas para criar outra execução. Use `train --resume` para retomar do último checkpoint e da configuração arquivada nessa saída. O diretório padrão é `results/<modelo>`, dentro deste diretório. Cada execução grava `last.pt` com pesos, normalizadores, estado do otimizador, RNG e histórico. `config.json`, `runtime.json` e `history.json` registram a configuração, o ambiente, as verificações e o treino. A avaliação grava `evaluation.json` e `case_*.npz` com as trajetórias. Veja [o relatório da execução inicial](RELATORIO.md).

## Planta e entradas

O orquestrador lê a configuração e os perfis já amostrados no experimento Brauer `treino_T2`. O mesmo módulo `plantas.py` fornece a versão diferenciável para treino e o passo NumPy/SciPy original para os rollouts de avaliação. A malha tem 25 nós, 23 graus de liberdade internos e 24 centros para o controle P0. Os 33 sensores de referência da PNO são interpolações do mesmo perfil P1. A FNO avalia o P1 do estado e da referência nos 24 centros, incluindo a contribuição das duas bordas nulas na interpolação. Os outros canais da FNO são `x/L` e `t/T`. O padding espectral é removido antes da saída e o controle vale também nos elementos adjacentes às bordas.

A planta arquivada confirma `L=0,1 m`, `T=2 s`, `dt=0,02 s`, `gamma=1`, `sigma=6e6 S/m`, `a_s=0,022`, `j_s=1e5 A/m²`, escala de campo `1,1 T` e ação sem limites. A fonte externa é o primeiro seno espacial estático, de amplitude `0,02 j_s`. Os coeficientes de Brauer são `3,8`, `2,17` e `396,2`. O peso de rastreamento do campo é 1, o do potencial é 0, o de controle é 0,01 e o terminal é 0,03 na parametrização original. A montagem converte esses pesos em `Q` e `R` antes de calcular o custo.

## PNO discreta

Para (D=dt\,(j_s/(\sigma a_s))\,B_{\rm FEM}) e a matriz do passo (A(z)) montada com Brauer, vale (F=f_d+B_du), com (f_d=A(z)^{-1}(Mz+\text{fonte})) e (B_d=A(z)^{-1}D). A política aplica (D^TA(z)^{-T}\eta) por solução linear, seguida de (-\frac12 R^{-1}) por outra solução linear. A implementação incorpora `stage_multiplier` na quadrática. Nesta configuração ele vale 1. O passo avançado usa a ação assim obtida e o estado corrente.

Os alvos são gerados novamente a cada rodada, a partir de trajetórias da política corrente, e destacados do grafo. A recorrência usa VJPs do passo com entradas de estado e controle independentes. Assim, a derivada em relação a (z_k) atravessa a montagem de (A(z_k)), incluindo a exponencial de Brauer, e mantém (u_k) fixo. O adjunto é um covetor dos graus de liberdade internos, na base nodal definida pelo custo discreto. Os gradientes de valor são calculados em relação a (z) antes de normalizá-lo, com a regra da cadeia aplicada pelo autograd. As escalas são ajustadas no primeiro lote de trajetórias de treino e mantidas fixas. A consistência opcional deriva (V) no próximo estado coletado e permite gradientes nos dois operadores durante a regressão. A atualização proposta é amortecida quando necessário, usando finitude e redução do custo médio nos 64 casos de treino como critérios de aceitação. O amortecimento interpola os pesos da rede. O otimizador mantém seus momentos.

## FNO em realimentação

Os normalizadores dos perfis e ações são ajustados somente nos 64 casos completos de treino. Os 12 casos de validação ficam separados por trajetória. A perda supervisionada usa a ação normalizada por elemento. O refinamento por janelas fechadas pode ser ligado em `fno.refinement.epochs`, com comprimento, quantidade de casos, taxa e peso supervisionado configuráveis. As janelas começam em estados arquivados do treino e usam a política para todas as ações subsequentes. Em avaliação, a FNO recebe somente o estado corrente, a referência e o relógio.

## Avaliação por JSON e comparação

Os exemplos de `--mode eval`, `train` e `train_eval`, os checkpoints originais e os gráficos regenerados estão no [README da comparação Brauer](../comparacao_operadores_brauer/README.md). O notebook `reproducao_operadores_brauer.ipynb` usa o bundle `pesos_operadores_brauer_3_seeds.pt` que o acompanha nesta pasta. Os presets de comparação leem os checkpoints individuais indicados no catálogo local.
