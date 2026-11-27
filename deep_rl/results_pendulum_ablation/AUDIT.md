# Auditoria do TD3 no pêndulo invertido

## Contrato do ambiente e do objetivo

- A dinâmica implementada é `theta_dot = omega` e `omega_dot = (g/l)*sin(theta) + (u-b*omega)/(m*l²)`. O ângulo integrado é contínuo. A vertical superior é $0$ módulo $2\pi$ e a inferior é $\pi$ módulo $2\pi$. Com $m=l=1$, $g=9{,}81$ e $b=0{,}1$, os torques são limitados a ±2 N m.
- O custo angular é $2(1-\cos\theta)$. O ator e os dois críticos recebem $(\sin\theta,\cos\theta-1,\omega)$. O deslocamento do cosseno leva a observação exatamente a zero na origem, o que permite centrar a saída do ator. O ângulo contínuo permanece disponível no simulador e nas figuras. Incluí-lo como entrada quebraria a invariância periódica do objetivo.
- A janela de validação e teste é $T=10$ s, 500 passos de 0,02 s. `gamma=1`, custo terminal zero e quadratura pelo retângulo à esquerda. O TD3 treina uma política estacionária, sem relógio na observação. Todos os resets de 500 passos são truncamentos da coleta, armazenando a próxima observação antes do reset e preservando o bootstrap. Não há término verdadeiro na coleta.
- O ator limita o sinal determinístico com tanh e escala física de 2 N m. Durante a exploração, o ruído é somado em torque físico e a ação é saturada antes da dinâmica. A mesma ação saturada entra no custo de controle e no replay. Ambos os críticos dividem as observações por 2 e a ação física por 4, herdando o protocolo `slow`. A recompensa é $r_k=-\Delta t[2(1-\cos\theta_k)+0{,}1\omega_k^2+0{,}01u_k^2]$. O alvo é $r_k+\gamma(1-d_k)\min_i Q'_i(s_{k+1},\pi'(s_{k+1})+\epsilon)$, com a ação alvo recortada. A loss do ator minimiza `-Q1`. Os sinais são coerentes.
- O CasADi/IPOPT otimiza o mesmo custo e os mesmos 500 intervalos de retenção de torque, com restrições iguais e estado final livre. O IPOPT tem uma janela finita para cada condição inicial. O TD3 aprende com bootstrap para a tarefa continuada e é medido nessa janela. A soma de recompensas a 10 s e o valor continuado do crítico podem diferir, em especial com desconto unitário e cauda persistente. A coleta usa RK4 e a comparação usa o mesmo DOP853 de passo fixo para todos os métodos, como no experimento anterior. A verificação independente da referência usa DOP853 com subpassos.
- A auditoria não encontrou erro que exija uma nova baseline física, uma troca de representação ou uma redefinição do horizonte. A baseline reproduz a implementação anterior. As intervenções preservam a planta, o custo e o desconto.

## Os casos A e B do gráfico anterior

| Caso | Inicial | θ contínuo final | Erro periódico final | ω final | Custo | Estabilizou |
|---|---|---:|---:|---:|---:|---|
| A | (2,65; −3,50) | 3,37680 | −2,90639 | 1,84163 | 38,96297 | Não |
| B | (−2,65; 3,50) | −6,27989 | 0,00330 | 0,00142 | 24,77231 | Sim |

B chegou ao alvo físico, pois $\theta=-2\pi$ equivale a $\theta=0$. Seu custo vem da trajetória de chegada. A diferença entre os casos reflete a política e a manobra executada. A centragem força ação nula na origem, mas permite assimetria em torno dela.

## Verificação estrutural

Para torque retido, o campo e o integrador satisfazem $f(-x,-u)=-f(x,u)$. o custo e os limites preservam a reflexão. O sinal de término depende apenas do calendário de coleta. Foi realizada uma checagem com 4.096 transições amostradas além de um teste que compara todas as saídas de um minibatch refletido com suas originais. No espaço observado a transformação é $(s,c,v)\mapsto(-s,c,-v)$. recompensa e flag terminal ficam iguais. A aplicação no replay é uma hipótese estrutural adicional e conta zero interações novas.

Em `odd`, a reflexão é aplicada estruturalmente no ator, $u/u_{max}=\tanh[(h(o)-h(So))/2]$. A hipótese de equivariância é mais forte que espelhar dados. Ela também impõe ação zero no ponto exatamente inferior e em repouso, que é fixo pela reflexão. As ablações mantêm a política direta e usam exclusivamente recompensas do ambiente.

No checkpoint original, o primeiro torque foi −2,000 N m em A e −1,998 N m em B. A fração de ações com (|u|\ge1{,}98) foi 94,8% em A e 43,8% em B. Os percentis 95 de magnitude antes da tanh foram 23,26 e 20,45. Nos estados visitados em A, a média de (|\pi(o)+\pi(So)|) foi 3,99 N m, próxima do máximo de 4 N m. O par de críticos estimou aproximadamente −8,18 para a primeira ação em A e −8,24 em B. Esses valores ficaram próximos entre críticos e distantes dos retornos medidos na janela de 10 s (−38,96 e −24,77). A discrepância entre o valor continuado estimado e o retorno finito é um diagnóstico, e o acordo entre críticos não garante calibração. Os resultados mostram saturação e quebra da simetria no ator aprendido, mas não identificam uma causa única para seus pesos.
