## Conclusões

Foram concluídos **14 treinos de 250.000 transições** nas duas RTX 5090. A referência C repetida produziu pesos e buffers finais idênticos aos artefatos históricos nas seis redes e nas três seeds. As oito verificações automatizadas passaram. Nenhuma trajetória do teste final falhou. Os resultados anteriores foram preservados.

### O crítico melhora a escolha de ações, mas ainda erra a direção local

Nos melhores checkpoints, a mediana de Spearman de Q₁ a 80 s passou de **0,664 para 0,975** com escalas fixas e retirada de BatchNorm. O excesso mediano de custo da ação que maximiza Q₁ caiu de **0,06552 para 0,00102**. Nos lotes sintéticos de treino dos melhores checkpoints da referência, trocar os outros elementos inverteu o sinal do gradiente em cinco dos seis pares fixos. A amplitude mediana de Q₁ foi 2,389. Na variante de escala fixa, a amplitude medida e as inversões caíram a zero. Em modo de avaliação o par fixo já era independente do lote nos críticos históricos.

O ganho na ordenação da grade não se estendeu automaticamente às inclinações perto da ação do ator. Com passo 0,01 e tolerância 10⁻⁴, a 80 s houve concordância de sinal em 5/15 casos informativos na referência, 3/14 em `fixed`, 5/15 em `slow` e 5/13 em `delay`. O ator `slow` escolheu ações próximas à melhor ação da grade no diagnóstico, com excesso mediano de custo de 2,85×10⁻⁶. Isso descreve as ações aplicadas sob as respectivas políticas congeladas. A regressão, a sensibilidade ao lote e as políticas subsequentes mudaram entre variantes. O experimento identifica o efeito da combinação de remover BatchNorm e fixar escalas, sem separar os dois componentes. A grade avalia uma decisão inicial. A cauda positiva em vários rollouts históricos impede interpretar seu custo de 80 s como retorno exato sem desconto.

### A menor taxa do ator reduziu o gap nas três seeds

Nos três casos do domínio com referência numérica, o custo médio de referência foi **11,03** a 80 s. Pelos melhores checkpoints de cada seed, a configuração C custou **323,37**, os críticos de escala fixa **14,97**, e a escala fixa com menor taxa do ator **12,88**. O gap caiu de **312,33 para 3,93** na primeira alteração e para **1,85** com a menor taxa. Este último custo ficou 16,8% acima da referência numérica. Os gaps pareados por seed de `slow` foram 1,46, 1,12 e 2,97, frente a 4,87, 3,28 e 3,65 da base, respectivamente.

A degradação do escore entre o melhor e o último checkpoint na base foi 39,06, 12,14 e 0. Com a menor taxa, ficou em 0, 0,37 e 0,07. Houve 43 snapshots localmente estáveis e sem falha entre 75 validações, contra 36 na base. Os melhores e os últimos checkpoints foram localmente estáveis nas três seeds de `slow`. Para ambos, todos os **42 testes de domínio e 72 testes de perturbação** mantiveram norma ≤10⁻³ no último quinto de 80 s.

`delay` eliminou a degradação medida pelo escore, com `best.pt` e `last.pt` nas mesmas transições em todas as seeds. O gap médio dos melhores ficou em 3,56, com ganho frente à base em duas seeds e piora na seed 11. Seu escore de validação venceu a base em uma seed. Houve 21 snapshots localmente estáveis em 75, embora os três últimos sejam localmente estáveis. Assim, o atraso trouxe benefício à qualidade do último checkpoint, com evidência mista de ganho adicional em custo e com menor frequência de estabilidade durante o treino. O comparativo registra também a menor frequência de atualizações dos alvos ao aumentar o atraso.

### Cobertura adicional e ator ímpar

Na seed 10, os resets próximos aumentaram de **2,44% para 6,28%** a fração visitada com ‖x‖<0,15 e de **1,17% para 4,15%** a amostrada no replay. A ocupação coletada com ‖x‖≥0,5 caiu de 78,49% para 65,29%, apesar da cobertura preservada nos resets uniformes. O melhor checkpoint da mistura foi localmente estável, mas o custo médio de domínio do teste foi 15,94 versus 12,88 na base da mesma seed, e o gap nos três casos numéricos de domínio subiu de 4,87 para 8,59. O teste das perturbações também teve custo maior. A experiência adicional perto da origem ficou demonstrada. O ganho de estabilização com esse desenho de coleta ficou sem confirmação.

O ator ímpar preservou ação nula na origem e simetria, mas seu melhor checkpoint na seed 10 foi localmente instável e teve gap de 14,81 nos três casos numéricos do domínio, com cauda média de 3,03. Apenas um dos 25 snapshots de validação foi localmente estável. Tanto o resultado do ator ímpar quanto o dos resets próximos são preliminares de uma seed.

### De onde vem o custo restante

Nos casos numéricos do domínio, o custo de cauda médio de C foi **61,60**, dos quais praticamente todo o valor é adicional ao controle numérico na mesma janela. O custo de cauda de `fixed` selecionado caiu para cerca de 1,9×10⁻⁵ e o de `slow` para 5,6×10⁻¹¹. O gap restante de `slow`, cerca de **1,85**, concentrou-se antes dos últimos 16 s. O custo do último checkpoint da base ainda incluía 5,42 de cauda média nesses casos, coerente com sua degradação. As tabelas separam os dois trechos da janela e preservam as diferenças por condição inicial. A cauda baixa e a concordância numérica entre inicializações sustentam a comparação nos casos medidos. A distância para uma política globalmente ótima no domínio inteiro permanece desconhecida.
