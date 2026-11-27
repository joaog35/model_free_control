# Refinamento discreto com comparação da política anterior

Referência: Wang e Wu, *Physics-informed reinforcement learning for optimal
control of nonlinear systems*, AIChE Journal (2024),
https://doi.org/10.1002/aic.18542, Eqs. (20)–(23).
Este código adapta a comparação do artigo ao horizonte finito discreto pedido.
Usa um simulador diferenciável; não é uma reprodução do algoritmo model-free
contínuo do artigo nem transfere suas garantias de estabilidade.

Para cada chamada de `train_operator(..., initial_checkpoint=...)`, uma cópia
congelada do ator inicial define pi_i durante toda a rodada. A rede de valor é
nova nessa chamada: não se reutiliza um crítico avaliado para outra política.
O ator continua sendo a MIONet existente. A rede de coestado permanece apenas
nos termos auxiliares já existentes; não substitui o crítico escalar V_i.

`mionet_hamiltonian.discrete_scores` e `improvement` aceitam callbacks
F(z,u,k), ell(z,u,k), V(z,k), Phi(z,k). F pode ser não linear tanto no estado
quanto na ação. Não há aproximação por B*u, gradiente de coestado nem hipótese
de afinidade nessa comparação. Cada callback de custo retorna um escalar por
transição, incluindo o perfil distribuído inteiro.

O adaptador FEM usa a mesma transição de `FeedbackPlant` e a ação admissível
produzida pela MIONet (tanh com o limite do problema). Para generalizar, os
callbacks devem incluir a mesma projeção/parametrização admissível do simulador.
Ele calcula explicitamente os dois sucessores, mantendo alinhados caso,
passo absoluto, janela futura e forçamento. O crítico recebe estado, estado
quadrado, referência futura e k/N como entradas de uma MLP escalar; não há
hipótese quadrática imposta à saída. As normalizações são fixadas na primeira
avaliação da rodada.

## Custos e gradientes

ell_k = stage_multiplier * (erro' Q erro + r/n_cells * sum(u²)).
Phi = stage_multiplier/dt * terminal_weight * erro_N' Q erro_N.
Portanto, G_N=Phi e G_k=ell_k+gamma*G_(k+1), relativos ao instante k,
sem desconto absoluto gamma^k incorporado nos alvos. Isso preserva tanto
`sum` quanto `integral`, e o desconto do simulador. A avaliação no terminal
usa Phi diretamente, sem consultar a rede de valor.

S_i = ell_k + gamma V_i(k+1,F_k(z,u),ref_futura_seguinte).
Delta H = S_i(u_candidata)-S_i(u_anterior).
Loss = loss_atual + alpha*mean(Delta H) + beta*mean(relu(Delta H)).
Não há divisão adicional dos termos Hamiltonianos pela escala do custo.

A contribuição anterior usa `no_grad`. O crítico fica em `eval` e com todos
os parâmetros `requires_grad=False` durante a atualização do ator. A avaliação
no sucessor candidato NÃO usa `no_grad` nem `detach`: a derivada atravessa o
crítico e F até o ator. O custo imediato mantém seu próprio caminho de gradiente.
O V no estado atual cancela e não precisa ser calculado para a comparação.

## Cobertura do crítico

A cada época, gera-se replay da candidata em quatro casos de TREINO (configurável).
São amostrados os sucessores nos passos 1, ceil(10% N), floor(N/2), N−1 e
suas vizinhanças com perturbações gaussianas ±epsilon. A partir de cada um,
a continuação completa segue exclusivamente o ator anterior congelado,
com referência/forçamento no instante absoluto correto. Todos os estados
intermediários dessas continuações recebem retornos Monte Carlo de trás
para frente. Mantém-se também replay completo da política anterior desde t=0.
O crítico é treinado antes das atualizações do ator em cada época e fica
congelado entre essas atualizações. O replay do ator combina amostras
supervisionadas e esses estados de replay/vizinhança.

O erro de interpolação do crítico é registrado em 1/5 das amostras reservadas,
sem usá-las na otimização do crítico. Esses estados são temporalmente
correlacionados e não constituem evidência de generalização a outros casos.
Os casos de validação não geram alvos do crítico.

`loss_history.csv` registra `hamiltonian_mean`, `hamiltonian_relu` e
`hamiltonian_positive_fraction`. As métricas são dos minibatches usados nas
atualizações (média por época), não uma certificação global da política.
`training_summary.json` inclui o erro do crítico por época; `value_critic.pt`
registra seus pesos, normalizações e hash da política anterior.
A seleção de `mionet.pt` exige `mean_cost` em malha fechada na validação;
a época zero permanece candidata. `mionet_last.pt` permite inspecionar
atualizações rejeitadas. A avaliação padrão `assess` não calcula estatísticas
Hamiltonianas; seus campos Hamiltonianos zero são placeholders, use o histórico.

## Configuração e execução

Configurações antigas recebem `hamiltonian.alpha=0` e `beta=0`. Nesse caso,
não se cria nem treina a rede de valor, e o objetivo anterior é preservado.
Exemplo completo: `config_mionet_hamiltonian_short.json`.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest test_mionet_hamiltonian test_mionet test_mionet_additive test_mionet_sampling -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python compare_mionet_hamiltonian.py --checkpoint results_sampling/full/adaptive/mionet.pt --dataset results_mionet/dataset.npz --epochs 2 --steps 4 --critic-steps 400 --out results_hamiltonian/repeat
```

Três variantes: atual (alpha=beta=0), minimização (alpha=1,beta=0) e ambas
(alpha=1,beta=10). Mesmo checkpoint, seed, casos, loss auxiliar, Adam novo,
LR=1e-5 e orçamento de oito atualizações do ator. Warmup e ramp são desativados
igualmente nas três variantes para exercitar a loss atual completa desde o início. Crítico escalar: 400 passos
por época, largura 128, lote 256, LR=.001. Todos os 12 casos de validação são
avaliados no horizonte e malha principais, sem gerar novo dataset IPOPT.
O script preserva resultados existentes e exige outro `--out` para repetir.

Uma rodada isolada, configurável por JSON:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python magnetic_diffusion_mionet.py --mode train --config config_mionet_hamiltonian_short.json --initial-checkpoint results_sampling/full/adaptive/mionet.pt --dataset results_mionet/dataset.npz --out results_hamiltonian/custom_round
```

Para a rodada seguinte, aponte `--initial-checkpoint` ao checkpoint selecionado
na rodada anterior e use outra pasta de saída. Isso congela a nova referência
e reavalia seu crítico desde o início.

## Comparação com orçamento completo

`run_hamiltonian_full.py` e `config_mionet_hamiltonian_full.json` executam as
três variantes com 1000 épocas × 20 passos, LR 1e-4 até 1e-5, validação a cada
10 épocas e seleção por custo fechado médio, sem early stopping. O supervisor
pode rodar destacado em duas GPUs e escreve o relatório de validação/teste,
as tabelas por caso e a curva de custo automaticamente ao fim dos três braços.
A referência permanece o mesmo checkpoint inicial durante toda essa rodada;
o crítico é atualizado a cada época, sempre para a política anterior congelada.
Não há DAgger nessa comparação.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_hamiltonian_full.py --launch --out results_hamiltonian/full_repeat
```

A execução iniciada está em `results_hamiltonian/full_run`; `manifest.json`
registra estado, hashes dos dados/checkpoint/código, PIDs e dispositivos.
`RUN.md` descreve acompanhamento. Resultados finais só ficam disponíveis
quando o estado for `complete`. Uma tentativa anterior em `full` falhou antes
de treinar por conflito MKL/OpenMP do host; o runner agora usa a camada GNU.
