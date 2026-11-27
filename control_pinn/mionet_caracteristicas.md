# MIONet para controle da difusão magnética não linear

A MIONet prevê o controle distribuído de corrente \(u(x,t)\) a partir do potencial normalizado atual \(z=a/a_s\), da referência estática de potencial \(z_{\mathrm{ref}}\) e das coordenadas de consulta. Em malha fechada, a planta avança um passo com a ação prevista e a rede recebe o novo estado para calcular a próxima ação. A saída da rede é exclusivamente o controle. O treinamento usa ações do IPOPT e, no refinamento, o custo físico do rollout.

O caso de 2 s usa 24 elementos FEM lineares em \(L=0{,}1\,\mathrm m\), passo de \(0{,}02\,\mathrm s\), Euler semi-implícito com difusividade avaliada no estado corrente e potencial nulo nas bordas. O refinamento para 10, 15 e 20 s mantém a planta e o passo de tempo. [Configuração de 2 s](config_mionet_supervised.json) · [Experimentos em horizontes longos](MIONET_HORIZONTES_LONGOS.md)

## Funções de treino e entradas dos branches

Cada caso é gerado a partir de um perfil inicial e de uma referência estática, ambos com amplitudes em unidades de potencial normalizado:

$$
z_0(x)=\sum_j A_j\sin(m_j\pi x/L),\qquad
z_{\mathrm{ref}}(x)=\sum_j C_j\sin(n_j\pi x/L).
$$

| Perfil | Termos sorteados |
|---|---|
| Inicial | Modos 1 e 2, com amplitudes em \([-1,1]\) e \([-0{,}4,0{,}4]\). Um termo no modo 3 ou 4 ocorre com probabilidade 0,8 e amplitude em \([-0{,}2,0{,}2]\). O modo 5 ocorre com probabilidade 0,5 e amplitude em \([-0{,}1,0{,}1]\). |
| Referência | Modos 1 e 2, com amplitudes em \([-0{,}6,0{,}6]\) e \([-0{,}2,0{,}2]\). Um termo no modo 3 ou 4 ocorre com probabilidade 0,8 e amplitude em \([-0{,}1,0{,}1]\). |

- **Branch de estado.** Recebe \(z_k\) nos 23 nós internos da malha. No treino supervisionado, o estado de entrada no passo \(k\) é \(z_k^\star\) do IPOPT e o alvo é \(u_k^\star\) do mesmo passo. No rollout, a entrada é o estado gerado pela planta sob o controle da MIONet.
- **Branch de referência.** Recebe 33 amostras uniformes da referência estática em \([0,L]\), obtidas por interpolação FEM do perfil nodal com extremos nulos. O mesmo vetor é usado ao longo do episódio.

Cada sensor é padronizado pela média e pelo desvio padrão calculados no treino, com piso de \(10^{-6}\) para o desvio. O campo de referência utilizado no custo e nos mapas é \(B_{y,\mathrm{ref}}=-a_s\partial_x z_{\mathrm{ref}}\). [Configuração da amostragem](config_mionet_supervised.json) · [Relatório do treino supervisionado](MIONET_SUPERVISIONADA.md)

## Branches, trunk e composição

Os dois branches e a trunk são MLPs com três camadas ocultas de largura 128, ativação tanh e saída de dimensão 128. A trunk recebe a posição \(x\) no centro do elemento de controle e o tempo \(t\), com ambas as coordenadas escaladas para \([-1,1]\) no treino de 2 s. As Fourier features estão desligadas. Nos ajustes em horizontes longos, a trunk recebe o relógio reescalado \(2t/T\) em segundos, mantendo a faixa temporal do treino original.

Com \(\widetilde{\mathbf z}_k\) e \(\widetilde{\mathbf r}\) os vetores padronizados dos sensores, a rede calcula

$$
u_{\mathrm{raw}}(x,t_k)=b+
\sum_{\ell=1}^{128} B_{z,\ell}(\widetilde{\mathbf z}_k)
B_{\mathrm{ref},\ell}(\widetilde{\mathbf r})\,T_\ell(x,t_k).
$$

Nos experimentos descritos, \(u=u_{\mathrm{raw}}\), pois o limite de atuação está desativado. Se um limite \(u_{\max}\) for configurado, a rede aplica \(u=u_{\max}\tanh(u_{\mathrm{raw}}/u_{\max})\). [Implementação da rede](mionet_supervised.py#L139) · [Relógio em horizontes longos](MIONET_HORIZONTES_LONGOS.md#protocolo)

## Perdas e seleção do checkpoint

**Treino de 2 s e ajuste supervisionado em 10, 15 e 20 s.** A perda é o MSE do controle previsto nos estados do professor:

$$
\mathcal L_{\mathrm{sup}}=
\operatorname{MSE}\!\left(\frac{u_\theta(z_k^\star,z_{\mathrm{ref}},t_k)-u_k^\star}{s_u}\right),
\qquad s_u=1.
$$

A média é calculada sobre snapshots e elementos de controle. O checkpoint é escolhido pelo custo em malha fechada no conjunto de validação. [Atualização supervisionada](mionet_supervised.py#L265)

**Refinamento em 10, 15 e 20 s.** A perda soma o MSE supervisor e o custo físico de três rollouts diferenciáveis de 24 passos cada. Seja \(N=T/\Delta t\), \(H=24\) e \(m\) o início de uma janela intermediária sorteada. Então

$$
\mathcal L_{\mathrm{ref}}=\mathcal L_{\mathrm{sup}}
+J_{0:H}+\frac{N-2H}{H}J_{m:m+H}+J_{N-H:N}.
$$

Cada trecho começa no estado IPOPT do seu primeiro passo. A partir daí, a planta recebe a ação da rede e o gradiente passa pelos estados realimentados. O custo de estágio usa o erro \(e_k=z_k-z_{\mathrm{ref}}\) e o esforço de controle:

$$
\ell_k=e_k^\top Qe_k+u_k^\top Ru_k.
$$

Os custos \(J\) somam os estágios com os pesos temporais da planta. O último trecho também inclui o custo terminal do erro de rastreamento. O MSE é calculado nos snapshots IPOPT das mesmas três janelas. A seleção usa o custo de validação em malha fechada no horizonte completo. [Implementação do refinamento](train_long_mionet.py#L57)
