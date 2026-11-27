"""Texto dos relatórios, produzido a partir das métricas dos replays."""

from plantas import ROOT, K1, K2, K3, NU0, reluctivity
from relatar import figure, fmt, num, table


def setup(protocol, data):
    c = data['model'].config
    p = protocol['selected']
    trial = protocol['pilot_replays']
    return rf"""
## Modelo físico e discretização

Com a = a_s z, Bᵧ = −aₓ e sⱼ(x) = sen(jπx/L), as duas plantas resolvem

```text
σ a_t − ∂ₓ[ν(|Bᵧ|) aₓ] = j_s u + j_ext
z_t = σ⁻¹ ∂ₓ[ν(a_s |zₓ|) zₓ] + (j_s/(σ a_s)) u + f
f = j_ext/(σ a_s)
```

A convenção anterior normaliza a fonte por (j_s) e usa (j_{{ext}}/j_s=0,02s_1).
Aqui isso equivale a (j_{{ext}}=2000s_1) A/m², ganho de atuação
{fmt(data['model'].input_rate, 7)} s⁻¹ e (f={fmt(.02*data['model'].input_rate, 7)}s_1) s⁻¹.
A fonte também atua na simulação com (u=0).

Parâmetros comuns de 2 s. (L=0,1) m, 24 elementos P1, 23 graus de liberdade interiores,
(Δt=0,02) s, 100 intervalos, (γ=1), Dirichlet homogêneo,
(σ=6×10^6) S/m, (j_s=10^5) A/m², (a_s={fmt(c.potential_scale)}) T·m e
(B_s={fmt(c.magnetic_field_scale)}) T. O controle adimensional é constante
por elemento e intervalo, sem limite de amplitude. As fontes são montadas por
Gauss de dois pontos. A referência é estática.

A planta linear usa (ν={fmt(NU0)}) m/H, (D={fmt(NU0/c.conductivity, 7)}) m²/s,
(μ=1/ν=0,0025) H/m e (μ_r={fmt(c.relative_permeability, 7)}).
A avaliação antiga usava (μ_r=100) e a lei artificial (D(z)=D_0(1+0,5z^2)).
A planta Brauer usa (ν(B)=k_1e^{{k_2 B^2}}+k_3), com
(k_1={fmt(K1)}) m/H, (k_2={fmt(K2)}) T⁻² e (k_3={fmt(K3)}) m/H para aço
laminado a frio. A lei clássica cresce sem limite a campos altos.
[Brauer, IEEE Transactions on Magnetics 11(1), p. 81, 1975](https://doi.org/10.1109/TMAG.1975.1058555) ·
[Cálculo FEM com os mesmos coeficientes](https://journals.aps.org/prab/abstract/10.1103/9mnn-w7lj)

Para (h=L/24), seja (Gz) a diferença nodal direita menos esquerda por
elemento com os extremos preenchidos por zero. A implementação usa
(B_k=-a_sGz_k/h) e (K_k=Gᵀ diag(ν(B_k))G/h). Euler
semi-implícito resolve

```text
(M + Δt K_k/σ) z_(k+1) = M z_k + Δt (j_s/(σ a_s)) (H u_k + F_(k+1))
```

(M) é a massa P1 consistente, (H) é o operador de carga P0 e (F) é a
carga P1 de (j_{{ext}}/j_s). O fluxo usa a inclinação futura e a relutividade
elementar do início do passo. O autograd propaga pela relutividade defasada.
A convenção do custo soma os estágios (k=0, …, N-1) sem multiplicar por
(Δt), com (Q=(a_s/B_s)^2 K/L), (K=GᵀG/h), (R=(0,01/24)I) e
penalidade terminal ((0,03/Δt)e_Nᵀ Qe_N). A razão (a_s/B_s)
foi preservada ao mudar a escala.

### Piloto de campo

A 0,05 T, (ν_{{Brauer}}={fmt(float(reluctivity(.05)), 8)}) m/H. O piloto
independente usou 80 pares, incluindo amplitudes e frequência extrapoladas.
Entre as escalas candidatas escolheu a maior com pico de (|B_y|) inicial
ou de referência até 1,85 T, exigindo que (ν) no P90 desses picos fosse
pelo menos 10% acima de 400 m/H. Em seguida verificou o replay IPOPT nos oito
perfis de maior pico, com critério de até 2 T. Escalas congeladas antes do treino.

Na escala selecionada, o máximo nos perfis foi {fmt(p['max_T'])} T, o P90
{fmt(p['p90_T'])} T, (ν) máxima {fmt(p['peak_nu'])} m/H e a razão
(ν(P90)/ν(0)) foi {fmt(p['p90_peak_nu_ratio'])}. O maior pico no
replay IPOPT piloto foi {fmt(max(r['optimal_max_T'] for r in trial))} T.
Sem controle, o piloto chegou a {fmt(max(r['zero_max_T'] for r in trial))} T.
A faixa nominal de até 2 T orienta a interpretação física. Todas as
excursões são mantidas na simulação com a exponencial original, inclusive
quando a discretização defasada levar a um campo acima dessa faixa.

[Protocolo, perfis piloto, versões e candidatos](../protocolo.json)
"""


def training(data):
    out = """
## Treinamentos

### MIONet

Cada planta usa seu próprio professor IPOPT. Os exemplos são
((z_k,z_{ref},x_e,t_k,u^*_{k,e})) da mesma trajetória e instante. A
divisão é por caso inteiro. Os rótulos são as ações reaplicadas na planta
correspondente. Há 64/12 casos de treino/validação em 2 s, com 6.400/1.200
snapshots e 24 alvos por snapshot. Em 10 s são 32/8 casos, com 16.000/4.000
snapshots disponíveis. Os perfis geradores coincidem entre as plantas.

As branches recebem 23 valores nodais internos do estado e 33 valores
da referência em posições equidistantes, interpolados em P1 com extremos
fixos em zero. Cada sensor usa média e desvio-padrão populacional
calculados no treino, com piso (10^{-6}) no desvio. O trunk recebe
(2x_e/L-1,2t_k/T-1), com (x_e) no centro do elemento. Cada uma das três
redes usa três camadas ocultas de 128 unidades com tanh e saída linear
de dimensão 128. O controle é a soma do produto componente a componente
das duas branches e do trunk, mais um viés escalar. São 156.417 parâmetros.
Inicialização Xavier normal, vieses zero, inicialização em float32 e
treino em float64. A perda de supervisão é a média de
(((u-u^*)/1)^2) sobre casos, passos amostrados e células.

Adam usa betas (0,9, 0,999), epsilon (10^{-8}), sem decaimento de pesos.
Em 2 s são 3.000 épocas, lotes de 16 casos por até 16 instantes,
permutação por época, taxa inicial 0,001, cosseno até (10^{-6}) e validação
na primeira época, a cada 10 épocas e no final. Em 10 s são 300 épocas,
lotes de 8 casos por 32 instantes, 128 instantes por caso e época,
incluindo os 16 iniciais e os 16 finais, taxa inicial 0,0002, mesmo piso e
validação a cada 5 épocas e na primeira. O orçamento de épocas é fixo.
O checkpoint é o mínimo custo médio finito de validação em malha fechada
no horizonte inteiro. Normalizadores e pesos ficam congelados nos testes.

O refinamento de 10 s parte do melhor supervisionado da mesma planta.
Em cada época inicializa três rollouts de 24 passos no estado do professor
em cada caso de treino. As janelas são a inicial, uma intermediária
sorteada uniformemente entre os inícios admissíveis e a final. A perda
é (J_{início}+(452/24)J_{meio}+J_{fim}+MSE(u,u^*)), com terminal
apenas na última janela e MSE em estados do professor nas três janelas.
Adam faz uma atualização por época, por 240 épocas, taxa (6×10^{-5})
com cosseno até (2×10^{-6}), clip da norma do gradiente em 1,
e descarta atualização com custo ou gradiente não finito. Valida desde a
época zero e a cada cinco épocas com o mesmo critério de seleção.

"""
    entries = data['training']
    out += table(('Fase', 'Dispositivo', 'Época selecionada / registrada', 'J validação',
                  'J professor', 'Validações inválidas', 'Tempo total [s]'), [
        (r['label'], f"{r['device']} {r.get('gpu') or ''}",
         f"{r['selected']['epoch']} / {r['history'][-1]['epoch']}",
         num(r['selected'], 'validation_cost'), num(r['selected'], 'teacher_cost'),
         sum(h.get('validation_cost') is None for h in r['history']), num(r, 'training_seconds'))
        for r in entries
    ])
    for r in entries:
        d = r['directory']
        out += (f"\n**{r['label']}** · [Histórico]({d}/training_metrics.json) · "
                f"[Melhor checkpoint]({d}/best.pt) · [Último checkpoint]({d}/last.pt)\n\n"
                f"SHA-256 do melhor `{r['best_sha256']}` e do último `{r['last_sha256']}`.\n")
    for horizon in (2,10):
        d = f'treino_T{horizon}'
        out += (f"\n**{horizon} s** · [Configuração]({d}/config.json) · "
                f"[Divisão]({d}/perfis_treino_validacao.json) · [Sensores e normalizadores]({d}/sensores_normalizadores.json) · "
                f"[Dados]({d}/dataset.npz) · [Diagnóstico dos professores]({d}/professores.json).\n")
    if entries:
        out += '\n' + figure('selecao_checkpoint', 'Custo de validação e seleção dos checkpoints')
    out += r"""
### OCP-PINN discreta

Rede independente em cada caso ilustrativo, sem rótulos IPOPT.
Entrada (τ=t/T), exponenciais (e^{-aτ}) para (a=2,8,32,128)
e (e^{-a(1-τ)}) para (a=8,32,128). Camadas 8–64–64–47 com tanh
nas duas ocultas e saída linear (7.791 parâmetros). As 24 primeiras saídas
em (t_k) são (u_k), as outras 23 em (t_1, …, t_N) são
(ẑ_1, …, ẑ_N). A saída inicial de estado é substituída
pela condição inicial. Inicialização padrão de `torch.nn.Linear` em
float32, convertida para float64, seed 817.

Minimiza (J(z^{sim},u)+(1/(N+1)) Σ_k
(ẑ_k-z^{sim}_k)ᵀ M(ẑ_k-z^{sim}_k)/L), com estado
(z^{sim}) do rollout diferenciável. L-BFGS usa passo inicial 1,
memória 35, busca forte de Wolfe, máximo de 450 iterações e 562 avaliações
na chamada, tolerâncias internas de gradiente (10^{-9}) e mudança
(10^{-13}). O diagnóstico de gradiente usa norma infinita e limiar
(10^{-6}). A perda e a consistência são reavaliadas após a otimização.
O custo reportado vem do replay em NumPy. A execução de uma trajetória
finita e o desacordo entre estados previsto e executado são registrados
à parte do status do otimizador.
"""
    pin = [r for r in data['rows'] if r['method'] == 'OCP-PINN']
    out += '\n' + table(('Caso', 'Replay', 'Status', 'Iter.', '∥∇∥∞', 'RMSE previsão/replay z',
                           'Maior RMS espacial z', 'RMSE previsão/replay B [T]', 'Treino [s]', 'Dispositivo'), [
        (r['case'], 'finito' if r['valid'] else 'falha', r['status'], r.get('iterations', '—'),
         num(r, 'grad_linf'), num(r, 'prediction_replay_z_rms'), num(r, 'prediction_replay_z_max_t'),
         num(r, 'prediction_replay_B_rms_T'), num(r, 'training_s'), r.get('training_device', '—'))
        for r in pin
    ])
    for r in pin:
        if 'weights_sha256' in r:
            stem = f"dados/{r['case']}_OCP-PINN"
            out += f"\n- {r['case']} · [Histórico]({stem}_historico.json) · [Pesos]({stem}.pt) · SHA-256 `{r['weights_sha256']}`"
    return out + '\n'


def test_results(data):
    out = """
## Casos ilustrativos de 2 s

O IPOPT é um benchmark numérico de otimização local, com transcrição de
múltiplos tiros, tolerância global e de restrições de 10⁻⁹ e até 1.000
iterações. A inicialização usa replay com controle zero na planta linear
e replay com ação de Riccati de baixo campo na planta Brauer. O programa
reaplica as ações, compara estados e custo com a solução do NLP, e exige
erro máximo de estado ≤ 10⁻⁷ e concordância de custo com tolerâncias
absoluta 10⁻⁹ e relativa 10⁻⁷. A MIONet lê o estado atualizado a cada passo
e a OCP-PINN aplica a sequência aprendida.

O RMS espacial de z usa √(eᵀMe/L), com M consistente. O RMS do campo e do
controle usa a média quadrática das 24 células de mesmo comprimento.
Os RMSE temporais de potencial e campo usam a regra trapezoidal. Os
erros terminais são RMS espaciais. O potencial físico em T·m é a_s vezes
o erro normalizado de z. O esforço é Δt vezes a soma dos quadrados do
RMS espacial do controle. O pico é o maior |u| em toda a trajetória.

"""
    out += table(('Caso', 'z₀', 'zref'), [
        (1, '0,8 s₁ + 0,3 s₂', '0'),
        (2, '0', '0,5 s₁'),
        (3, '0,8 s₁ + 0,2 s₂', '0,35 s₁ − 0,18 s₂'),
        (4, '0,6 s₁ + 0,25 s₂ + 0,15 s₄ + 0,08 s₅', '0,35 s₁ − 0,15 s₂ + 0,1 s₄'),
    ])
    for case in ('caso_1','caso_2','caso_3','caso_4'):
        out += f"\n### Caso {case[-1]}\n\n"
        out += table(('Método', 'J', 'Gap [%]', 'RMSE z', 'RMSE B [T]', 'z terminal',
                      'B terminal [T]', 'Esforço [s]', 'Pico |u|', 'Status'), [
            (m, *(num(r,k) for k in ('J','gap_pct','z_rmse','B_rmse_T','z_terminal',
                                      'B_terminal_T','effort_u2_s','u_peak')), r['status'])
            for m,r in data['cases'][case].items()
        ])
        out += '\n' + table(('Método', 'Solução ou treino [s]', 'Inferência [s]', 'Replay e métricas [s]', 'Avaliação total [s]'), [
            (m, num(r,'solve_s' if m=='IPOPT' else 'training_s'), num(r,'inference_s'),
             num(r,'replay_and_metrics_s') if m!='OCP-PINN' else '—', num(r,'evaluation_s'))
            for m,r in data['cases'][case].items()
        ])
        for suffix, title in (('perfis','Perfis iniciais e de referência'), ('campo','Campo em espaço e tempo'),
                              ('curvas','Erros, norma do controle e custo acumulado')):
            out += '\n' + figure(f'{case}_{suffix}',title)
    w = data['window']
    if w:
        out += (f"\n### Controle tardio no caso 4\n\nCorte comum em **{num(w,'cut_s')} s** "
                f"({w['source']}). O critério procura erro relativo RMS espacial de z ≤ 5% em todos "
                f"os instantes restantes, por pelo menos 20 intervalos. O erro relativo IPOPT "
                f"mínimo foi {num(w,'minimum_ipopt_relative_pct')}% e terminou em "
                f"{num(w,'terminal_ipopt_relative_pct')}%. Limites simétricos comuns entre painéis "
                f"de ±{num(w,'full_color_limit')} no mapa completo e ±{num(w,'late_color_limit')} no ampliado.\n\n")
        out += table(('Método', 'Erro z RMS médio', 'Erro relativo médio [%]', 'Erro B RMS médio [T]',
                      'RMS u', 'Pico |u|', 'RMS espacial mínimo u', 'RMS u antes dos últimos 5 passos', 'RMS u últimos 5 passos'), [
            (r['method'], *(num(r,k) for k in ('z_mean','relative_z_mean_pct','B_mean_T','u_rms',
                                              'u_peak','u_min_spatial_rms','u_rms_before_last_5','u_rms_last_5')))
            for r in data['windows']
        ])
        active = [r['method'] for r in data['windows'] if r['u_min_spatial_rms'] > 1e-8]
        if active:
            out += ("\nHouve ação distribuída mensurável em todos os intervalos após o corte para "
                    + ', '.join(active) + ". O critério foi RMS espacial mínimo de u acima de 10⁻⁸.\n")
        for name, title in (('controle_completo','Controle no horizonte completo'), ('controle_janela','Controle na janela após o corte'),
                            ('superficie_u','Superfície do controle'), ('superficie_B','Superfície do campo e referência em malha')):
            out += '\n' + figure(f'caso_4_{name}',title)
    return out


def generalization(data):
    out = """
## Generalização em 2 s

Seed 20261123. O gerador usa coeficientes uniformes. O estado inicial tem
modos 1 e 2 nos intervalos ±1 e ±0,4, modo 3 ou 4 equiprovável em ±0,2
com inclusão 0,8 e modo 5 em ±0,1 com inclusão 0,5. A referência tem modos
1 e 2 em ±0,6 e ±0,2 e modo 3 ou 4 equiprovável em ±0,1 com inclusão 0,8.
A amplitude extrapolada substitui o coeficiente do modo 1 por módulo
uniforme de 1,1 a 1,5 vezes seu limite, com sinal aleatório. A frequência
adiciona 0,05 do modo 6. Os primeiros 15 pares de cada extrapolação
alteram o estado inicial e os demais alteram a referência. A grade
15 × 15 usa A em [−1,5 a 1,5] e C em [−0,9 a 0,9] com segundos modos 0,2
e −0,15 respectivamente. A verificação compara cada par nodal completo
com atol 10⁻¹⁰ e rtol zero entre as partições do mesmo horizonte.

Gap = 100 × (J_MIONet − J_IPOPT)/J_IPOPT. As estatísticas percentuais
usam pares válidos com J_IPOPT > 10⁻¹⁰. A proporção até 10% usa o mesmo
denominador. Falhas e custos próximos de zero aparecem separadamente.
Os tempos de inferência incluem a codificação de referência e o cálculo
do trunk uma vez por caso, mais a branch de estado e a leitura a cada
passo. Avaliação MIONet inclui inferência, simulação e montagem do resultado.

"""
    out += table(('Grupo','Alteração','Pares','Gaps válidos','Média [%]','Mediana [%]','P90 [%]',
                  '≤10% [%]','Falhas','J≈0','Média |ΔJ| (J≈0)'), [
        (r['group'], {'initial':'Inicial','reference':'Referência','':'Todos'}[r['modified']],
         r['n'], r['n_gap'], *(num(r,k) for k in ('mean','median','p90','within_10_pct')),
         r['failures'],r['n_near_zero'],num(r,'near_zero_mean_abs_delta')) for r in data['stats']
    ])
    out += (f"\nGaps negativos observados em {len(data['negatives'])} pares. A auditoria "
            f"gravou {len(data['restarts'])} reinicializações IPOPT. "
            "[Auditoria dos gaps negativos](auditoria_gaps_negativos.json)\n\n")
    out += table(('Método','Operação','n','Mediana [s]','P90 [s]'), [
        (r['method'],r['operation'],r['n'],num(r,'median_s'),num(r,'p90_s')) for r in data['timing']
    ])
    out += '\n' + figure('generalizacao_distribuicao','Distribuição acumulada dos gaps')
    out += '\n' + figure('generalizacao_grade','Grade A × C')
    return out


def validation(data):
    rows = data['ranges']
    out = '\n## Faixa visitada e verificação numérica\n\n'
    out += table(('Método','Trajetórias','B min [T]','B max [T]','|B| min [T]','|B| max [T]',
                  'ν min [m/H]','ν max [m/H]','ν max/min','Trajetórias >2 T'), [
        (r['method'],r['n'],*(num(r,k) for k in ('min_B_T','max_B_T','min_abs_B_T','max_abs_B_T',
          'min_nu','max_nu','nu_ratio')),r['excursions_over_2T']) for r in rows])
    out += '\n' + figure('curvas_constitutivas','Curvas constitutivas e faixa visitada','../figuras')
    concordance = data['concordance']
    if concordance:
        out += (f"\nNos {len(concordance)} replays comparados com os mesmos controles e estados iniciais, "
                f"as maiores diferenças NumPy–PyTorch foram {fmt(max(r['max_z'] for r in concordance))} em z "
                f"e {fmt(max(r['abs_cost'] for r in concordance))} no custo. "
                "[Comparação NumPy–PyTorch](verificacao/numpy_pytorch.json)\n")
    if data['sensitivity']:
        out += """
Na redução de Δt para 0,01 s, cada ação original é mantida por dois passos.
A comparação do custo usa Δt·J para manter a mesma unidade de soma temporal
e peso terminal. As diferenças máximas em z e B são medidas nos instantes
comuns. O IPOPT também é resolvido na grade fina partindo do replay fino.

"""
        out += table(('Caso','Método','Máx. |Δz|','Máx. |ΔB| [T]','Pico grosso/fino [T]','Δ(dt·J) [%]',
                      'IPOPT fino dt·J','Status fino'), [
            (r['case'],r['method'],num(r,'max_abs_z'),num(r,'max_abs_B_T'),
             f"{num(r,'peak_coarse_B_T')} / {num(r,'peak_fine_B_T')}",
             num(r,'integrated_cost_delta_pct'),num(r,'reoptimized_integrated_cost'),
             r.get('reoptimized_status','—'))
            for r in data['sensitivity']
        ])
        if any(r.get('peak_coarse_B_T', 0) > 2 for r in data['sensitivity']):
            out += ("\nOs picos acima de 2 T foram sensíveis à redução do passo. No caso amplitude_006, "
                    "os picos aumentaram na grade fina com as ações MIONet mantidas por dois passos "
                    "e também na evolução sem controle. Esses picos estão fora da faixa nominal "
                    "e dependem da discretização defasada.\n")
        out += '\n[Resultados da redução de passo e trajetórias NPZ](verificacao/)\n'
    return out


def long_horizon(data):
    out = """
## Ablação separada de 10 s

O horizonte de 500 intervalos usa a mesma física, fonte, escala, malha,
custo e perfis ilustrativos. Os checkpoints foram treinados para esse
horizonte e os controles do IPOPT foram resolvidos e reaplicados para
os mesmos casos. A supervisão e o refinamento são avaliados em malha
fechada desde t = 0 por todo o horizonte.

"""
    out += table(('Caso','Método','Status','J','Gap [%]','RMSE z','RMSE B [T]',
                  'z terminal','B terminal [T]','Esforço [s]','Pico |u|'), [
        (r['case'],r['method'],r['status'],*(num(r,k) for k in ('J','gap_pct','z_rmse','B_rmse_T',
                          'z_terminal','B_terminal_T','effort_u2_s','u_peak'))) for r in data['ablation']
    ])
    return out + '\n[Trajetórias, configuração, métricas e tempos da ablação](ablacao_T10/)\n'


def completion(data):
    rows = data['rows']
    missing = [r for r in rows if r['status']=='ausente']
    failures = [r for r in rows if not r['valid'] and r['status']!='ausente']
    out = (f"\n## Execução e reprodução\n\nResultados principais presentes "
           f"em {len(rows)-len(missing)}/{len(rows)} avaliações, com {len(failures)} falhas "
           f"de simulação ou solução. Ablação com {sum(r['valid'] for r in data['ablation'])}/12 "
           "replays válidos. Os status de parada das OCP-PINNs são reportados separadamente.\n\n")
    out += """
- [Configuração física e opções OCP-PINN](dados/configuracao.json) · [Perfis nodais dos testes](casos.json)
- [Trajetórias NPZ, status JSON e pesos OCP-PINN](dados/) · [Métricas por caso](metricas_por_caso.csv)
- [Gaps por caso](gaps_por_caso.csv) · [Estatísticas](estatisticas_generalizacao.csv) · [Faixas](faixas_campo.csv) · [Tempos](tempos_generalizacao.csv)
- [Log de benchmarks](benchmark.txt) · [Log de PINN](pinn.txt) · [Log de MIONet 2 s](treino_T2_cuda.log) · [Log de treino 10 s](treino_T10.txt)
- [Log de avaliação MIONet](mionet.log) · [Log de ablação](ablacao.log) · [Log de verificação](verificacao.log)
- [Ambiente de execução](../ambiente.json) · [Identificação dos checkpoints](identificacao_checkpoints.json)

Seeds de piloto, treino, validação, teste, inicialização das MIONets e
refinamento são 86431, 52731, 69433, 20261123, 10 e 51. A OCP-PINN usa 817.
O piloto, o IPOPT, a OCP-PINN, os treinos de 10 s e os replays de teste
usaram CPU. Os novos treinos completos de 2 s foram iniciados do zero
em CUDA a partir dos datasets IPOPT já gerados. Os checkpoints CPU de
2 s interrompidos estão arquivados em separado.

A partir da raiz do repositório, com o ambiente de bibliotecas indicado,
o comando abaixo reproduz o fluxo. Os estágios completos reconhecem os
artefatos existentes. Para recalcular tudo, use uma cópia do projeto sem
os subdiretórios de resultados deste experimento e sem o protocolo gerado.

```bash
PYTHON_BIN=python bash control_pinn/experimentos_linear_brauer/reproduzir.sh
```

[Script de reprodução](../reproduzir.sh)
"""
    return out


def individual(protocol, data):
    material = data['material']
    report = (f"# Controle da difusão magnética · {material}\n" + setup(protocol,data)
              + training(data) + test_results(data) + generalization(data)
              + validation(data) + long_horizon(data) + completion(data))
    (data['root']/f'resultados_{material}.md').write_text(report, encoding='utf-8')


def comparison(protocol, linear, brauer):
    out = """# Difusão magnética linear e Brauer

As duas plantas compartilham a relutividade de baixo campo de 400 m/H,
a malha, as escalas físicas, os perfis, o custo e a força externa. O modelo
de Brauer avalia a relutividade por célula a partir do campo reconstruído.
Cada planta tem professores IPOPT e checkpoints MIONet próprios. O IPOPT
é um benchmark numérico local.

## Casos ilustrativos de 2 s

"""
    out += table(('Caso','Método','J linear','J Brauer','ΔJ Brauer−linear [%]',
                  'Gap linear [%]','Gap Brauer [%]'), [
        (case, m, num(l,'J'), num(b,'J'),
         fmt(100*(b['J']/l['J']-1) if l['valid'] and b['valid'] and l['J'] else None),
         num(l,'gap_pct'), num(b,'gap_pct'))
        for case in linear['cases'] if case.startswith('caso_')
        for m,l in linear['cases'][case].items() for b in [brauer['cases'][case][m]]
    ])
    out += '\n## Generalização de 2 s\n\n'
    out += table(('Grupo','Alteração','Mediana linear [%]','Mediana Brauer [%]',
                  'P90 linear [%]','P90 Brauer [%]','Falhas linear/Brauer'), [
        (l['group'],l['modified'] or 'todos',num(l,'median'),num(b,'median'),
         num(l,'p90'),num(b,'p90'),f"{l['failures']}/{b['failures']}")
        for l,b in zip(linear['stats'],brauer['stats'])
    ])
    out += '\n## Campo e atuação tardia\n\n' + figure('curvas_constitutivas','Relutividades e faixa de campo')
    for data in (linear,brauer):
        material=data['material']
        ranges={r['method']:r for r in data['ranges']}
        r=ranges['Todos']
        opt=ranges['IPOPT']
        out += (f"\n**{material.capitalize()}**. Pico absoluto geral de {num(r,'max_abs_B_T')} T "
                f"e do IPOPT de {num(opt,'max_abs_B_T')} T. O IPOPT visitou relutividades "
                f"até {num(opt,'max_nu')} m/H, razão máxima/mínima {num(opt,'nu_ratio')}. "
                f"Houve {r['excursions_over_2T']} trajetórias acima de 2 T.\n")
        if data['window']:
            w=data['window']
            out += (f"O corte comum foi {num(w,'cut_s')} s ({w['source']}). "
                    + ' '.join(f"{row['method']} teve RMS de u de {num(row,'u_rms_before_last_5')} "
                               f"antes dos últimos cinco passos e {num(row,'u_rms_last_5')} nesses passos."
                               for row in data['windows'] if row['method']!='Sem controle') + '\n')
    out += '\n## Ablação de 10 s\n\n'
    out += table(('Caso','Método','J linear','J Brauer','Gap linear [%]','Gap Brauer [%]'), [
        (l['case'],l['method'],num(l,'J'),num(b,'J'),num(l,'gap_pct'),num(b,'gap_pct'))
        for l,b in zip(linear['ablation'],brauer['ablation'])
    ])
    out += '\n' + discussion(linear,brauer)
    out += """
[Relatório linear](linear/resultados_linear.md) · [Relatório Brauer](brauer/resultados_brauer.md)
"""
    (ROOT/'comparacao_linear_brauer.md').write_text(out, encoding='utf-8')


def discussion(linear, brauer):
    changes = []
    for case in ('caso_1', 'caso_2', 'caso_3', 'caso_4'):
        jl = linear['cases'][case]['IPOPT'].get('J')
        jb = brauer['cases'][case]['IPOPT'].get('J')
        if jl and jb is not None:
            changes.append((abs(100*(jb/jl-1)), case))
    lines = ['## Leitura dos resultados']
    if changes:
        peak, case = max(changes)
        lines.append(f"A maior diferença relativa de custo IPOPT entre plantas nos casos "
                     f"ilustrativos foi {fmt(peak)}%, no caso {case[-1]}. A relutividade "
                     "Brauer variou mais do que o custo total. Os gaps das MIONets também "
                     "refletem o ajuste e a generalização de dois modelos treinados separadamente.")
    a, b = linear['stats'][0], brauer['stats'][0]
    lines.append(f"No grupo dentro da distribuição, o gap mediano foi {num(a,'median')}% "
                 f"na planta linear e {num(b,'median')}% na Brauer. Os respectivos P90 foram "
                 f"{num(a,'p90')}% e {num(b,'p90')}%.")
    for data in (linear,brauer):
        material = data['material']
        pins = [r for r in data['rows'] if r['method']=='OCP-PINN']
        valid = [r for r in pins if r['valid']]
        capped = sum(r['status']=='limite_iteracoes' for r in valid)
        gaps = [r['gap_pct'] for r in valid if r.get('gap_pct') is not None]
        if gaps:
            lines.append(f"Na planta {material}, {len(valid)}/4 replays OCP-PINN foram finitos e "
                         f"{capped}/4 chegaram ao limite de iterações. Os gaps ficaram entre "
                         f"{fmt(min(gaps))}% e {fmt(max(gaps))}%.")
        for group in ('amplitude','frequencia'):
            split = [r for r in data['stats'] if r['group']==group and r['modified']]
            ini, ref = split
            lines.append(f"Na planta {material}, a extrapolação de {group.replace('frequencia','frequência')} "
                         f"teve gap mediano de {num(ini,'median')}% ao alterar o estado inicial e "
                         f"{num(ref,'median')}% ao alterar a referência.")
        sup = {r['case']:r['J'] for r in data['ablation'] if r['method']=='Supervisionada' and r['valid']}
        ref = {r['case']:r['J'] for r in data['ablation'] if r['method']=='Refinada' and r['valid']}
        if sup.keys() == ref.keys() and sup:
            count = sum(ref[k]<j for k,j in sup.items())
            reduction = 100*(1-sum(ref.values())/sum(sup.values()))
            lines.append(f"Em 10 s, o refinamento da planta {material} reduziu o custo em {count}/{len(sup)} "
                         f"casos. A redução da soma dos custos foi {fmt(reduction)}%.")
    lines.append("A ablação de 10 s ainda apresenta gaps altos em relação ao IPOPT. "
                 "A melhora de custo agregado convive com piora no caso 3 em ambas as plantas.")
    return '\n\n'.join(lines) + '\n'
