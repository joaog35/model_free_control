**Primeira alteração recomendada: treinar e validar o crítico pelas diferenças
entre ações, antes de aumentar beta ou trocar a arquitetura do ator.**

1. **O avaliador ainda ordena mal ações admissíveis.** No começo do horizonte,
   com o crítico persistido, só 59,9% dos 192 pares candidata/anterior de um passo
   tiveram sinal correto. Houve 29 penalizações de melhoras reais e 48 pioras
   deixadas passar. Para perturbações ±0,02, a concordância foi apenas 41,7% e
   43,8%. Esses efeitos não estão enterrados na tolerância: a mediana de |ΔJ|
   da candidata foi 9,13e-4, contra tolerância da ordem de 1e-7. Há sinal real,
   mas a diferença estimada é pouco confiável.
2. **Mais ajuste escalar do crítico não resolveu a ordenação.** A reavaliação
   de 2000 passos teve RMSE reservado de 0,01112 nos retornos, porém concordância
   inicial de só 53,1% e 67 pioras deixadas passar. Isso não prova que todo crítico
   falhará; mostra que reduzir o MSE escalar nesse conjunto estreito de quatro
   casos não basta para obter diferenças/derivadas úteis em validação. O crítico
   histórico da época 130 não foi preservado, de modo que essas medições não
   estabelecem qual foi sua taxa exata de erro durante o treino original.
3. **Não há bloqueio de gradiente; a escala é uma hipótese secundária.** O caminho
   V(F(z,u)) até o ator está ativo, desaparece ao destacar o sucessor e não
   atualiza os parâmetros do crítico. No lote da candidata, a norma da ReLU já
   ponderada é 0,401, ante 6,175 do custo e 24,909 do erro de estado de replay.
   Isso pode reduzir sua influência nos passos com replay, mas multiplicar um
   guardião que frequentemente erra o sinal pode piorar o controle. A comparação
   é local e anterior ao clipping global; não mede a direção resultante do update.
4. **A janela ajuda parcialmente, sem substituir um crítico melhor.** Oito passos
   (0,02 s) elevaram a concordância inicial do crítico persistido de 59,9% a 72,9%
   e a mediana do efeito simulado de 9,13e-4 a 6,08e-3. Ainda restaram 13 falsas
   penalizações e 39 pioras não penalizadas. O crítico reavaliado não melhorou
   com essa janela (50,0%). Portanto, uma janela maior deve ser validada por
   ordenação simulada, não assumida como correção universal.
5. **Há evidência forte de cobertura/generalização do ator.** A supervisão de
   quatro trajetórias reduziu o RMS inicial de treino de 0,06070 a 0,02066,
   mas piorou o RMS inicial de validação de 0,13071 a 0,14858 e o custo fechado
   médio de 1,97970 a 2,26045 (+14,18%). Aos 5% do horizonte, o erro da candidata
   nos estados ótimos é 0,05795; nos seus próprios estados, contra a ação IPOPT
   reotimizada ali, é 0,36999. A amostragem apenas sobre trajetórias ótimas não
   cobre bem as correções requeridas em malha fechada. Não é uma demonstração
   de incapacidade de representação: o ator conseguiu reduzir bastante o erro
   nas trajetórias usadas para ajuste; uma hipótese de teto arquitetural exigiria
   um teste de capacidade/convergência adicional.
6. **Saturação não explica a maior parte do problema.** No início, só 3,68% dos
   componentes do rollout da candidata estão acima de 95% do limite; no restante,
   a fração é zero. O erro continua no interior admissível. O gap também continua
   se formando depois do transitório: na candidata, a fração média comprometida
   é 19,1% aos 5%, 26,9% aos 10% e 43,2% aos 25% do horizonte. Essa média de razões
   não deve ser confundida com a razão entre gaps médios; G(k) mede o custo já
   inevitável se a continuação fosse ótima, não o custo acumulado bruto até k.

**Próximo ensaio concreto:** manter ator, política anterior, alpha/beta e orçamento
do ator fixos. Acrescentar ao ajuste do crítico um alvo contrastivo baseado em
continuações simuladas da política anterior: para pares de sucessores obtidos
por F_k(z,u_a) e F_k(z,u_b), supervisionar a diferença de retornos (ou da margem
S_i(u_a)−S_i(u_b)), além do valor escalar. Usar ações da candidata e perturbações
admissíveis, cobrindo início e restante. Primeiro manter os mesmos casos de treino
para isolar o efeito desse alvo; depois testar separadamente ampliar a cobertura
de casos/referências e estados. Nenhum alvo de validação deve entrar no ajuste.
A avaliação deve medir erros de sinal e falsas penalizações em estados reservados,
e não apenas RMSE de V. Um alvo operacional inicial seria concordância acima de
90% nos pares não empatados, antes de aumentar o peso da penalidade.

Depois de o estimador ordenar as ações com confiabilidade, testar a janela de
oito passos e calibrar beta pelas normas ponderadas, cada alteração isoladamente.
Para o ator, o próximo teste é incluir supervisão de correções nos estados visitados
(como DAgger), mantendo casos de validação intocados; só depois faria sentido
atribuir o erro restante à arquitetura aditiva e comparar outra arquitetura.
As conclusões são diagnósticas para estes 12 casos e uma seed, não garantias
estatísticas ou de estabilidade.
