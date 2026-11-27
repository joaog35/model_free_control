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

A 0,05 T, (ν_{{Brauer}}={fmt(float(reluctivity(.05)), 8)}) m/H. Esta rodada
adota as escalas fixadas no enunciado. O piloto arquivado da seleção original
usou 80 pares independentes, incluindo amplitudes e frequência extrapoladas.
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
        out += '\n' + figure('historico_mionet', 'Perdas supervisionadas e de refinamento da MIONet')
    out += '\n### Diagnósticos da OCP-PINN contínua\n\n'
    pin = [r for r in data['rows'] if r['method'] == 'OCP-PINN']
    out += '\n' + table(('Caso', 'Replay', 'Status', 'Iter.', '∥∇∥∞', 'RMSE previsão/replay z',
                           'Maior RMS espacial z', 'RMSE previsão/replay B [T]', 'Treino [s]', 'Dispositivo'), [
        (r['case'], 'finito' if r['valid'] else 'falha', r['status'], r.get('iterations', '—'),
         num(r, 'grad_linf'), num(r, 'prediction_replay_z_rms'), num(r, 'prediction_replay_z_max_t'),
         num(r, 'prediction_replay_B_rms_T'), num(r, 'training_s'), r.get('training_device', '—'))
        for r in pin
    ])
    out += '\n' + table(('Caso','Condição','RMS normalizado','RMS bruto','Máximo absoluto bruto'), [
        (r['case'],name,num(value,'normalized_rmse'),num(value,'raw_rmse'),num(value,'raw_linf'))
        for r in pin for name,value in r.get('diagnostic', {}).items() if name != 'boundary'
    ])
    for r in pin:
        if 'weights_sha256' in r:
            stem = f"dados/{r['case']}_OCP-PINN"
            border = r['diagnostic']['boundary']
            selected = r['selected']
            out += (f"\n- {r['case']} · seleção {selected['phase']} {selected['step']}, "
                    f"perda de seleção {num(selected,'validation_loss')}, gradiente ∞ registrado "
                    f"{num(selected,'gradient_linf')}, máximos de borda de z e P "
                    f"{num(border,'z_linf')} e {num(border,'P_linf')}. SHA-256 {r['weights_sha256']}. "
                    f"[Configuração]({stem}_config.json) · [Histórico]({stem}_historico.json) · "
                    f"[Pontos e resíduos]({stem}_residuos.npz) · [Pesos]({stem}.pt)")
    if any('weights_sha256' in r for r in pin):
        out += '\n\n' + figure('historico_ocp_pinn', 'Componentes da perda OCP-PINN e validação')
        out += '\n[Resíduos independentes em CSV](residuos_pinn.csv)\n'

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
e a OCP-PINN fornece u nos centros dos elementos em tₖ, mantido em cada célula e em todo o intervalo Δt.

O RMS espacial de z usa √(eᵀMe/L), com M consistente. O RMS do campo e do
controle usa a média quadrática das 24 células de mesmo comprimento.
Os RMSE temporais de potencial e campo usam a regra trapezoidal. Os
erros terminais são RMS espaciais. O potencial físico em T·m é a_s vezes
o erro normalizado de z. O esforço é Δt vezes a soma dos quadrados do
RMS espacial do controle. O pico é o maior |u| em toda a trajetória.

Nas figuras de campo, a interpolação cúbica PCHIP passa pelos centros
dos elementos e é estendida com valor constante até as bordas.
Essa reconstrução visual também se aplica à referência.
As métricas usam o campo FEM constante por elemento.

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
             num(r,'evaluation_s') if m=='OCP-PINN' else num(r,'replay_and_metrics_s'), num(r,'evaluation_s'))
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
            out += ("\nOs picos acima de 2 T foram sensíveis à redução do passo. "
                    "As trajetórias correspondentes estão fora da faixa nominal de interpretação "
                    "da lei constitutiva, e seus picos dependem da discretização defasada.\n")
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
- [Configuração física do FEM](dados/configuracao.json) · [Perfis nodais dos testes](casos.json)
- [Trajetórias NPZ, status JSON e pesos OCP-PINN](dados/) · [Métricas por caso](metricas_por_caso.csv)
- [Gaps por caso](gaps_por_caso.csv) · [Estatísticas](estatisticas_generalizacao.csv) · [Faixas](faixas_campo.csv) · [Tempos](tempos_generalizacao.csv)
- [Log de benchmarks](benchmark.txt) · [Log de PINN](pinn.txt) · [Log de MIONet 2 s](treino_T2.log) · [Log de treino 10 s](treino_T10.log)
- [Log de avaliação MIONet](mionet.log) · [Log de ablação](ablacao.log) · [Log de verificação](verificacao.log)
- [Ambiente de execução](../ambiente.json) · [Identificação dos checkpoints](identificacao_checkpoints.json)

Seeds de piloto, treino, validação, teste, inicialização das MIONets e
refinamento são 86431, 52731, 69433, 20261123, 10 e 51. A OCP-PINN usa 817.
IPOPT e os replays FEM foram executados na CPU. Os registros por
caso e por horizonte identificam as GPUs de treino. Os datasets IPOPT,
checkpoints e replays desta rodada foram gerados nesta avaliação.

A partir da raiz do repositório, com o ambiente de bibliotecas indicado,
o comando abaixo reproduz o fluxo. Os estágios completos reconhecem os
artefatos existentes. Para recalcular tudo, use uma cópia do projeto sem
os subdiretórios de resultados deste experimento e sem o protocolo gerado.

```bash
PYTHON_BIN=python bash control_pinn/experimentos_pontryagin/reproduzir.sh
```

[Script de reprodução](../reproduzir.sh)
"""
    return out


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
    return out.split('\n',1)[1].split('[Relatório linear]',1)[0].strip()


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
        capped = sum(r['status'] in {'limite_iteracoes','limite_avaliacoes'} for r in valid)
        gaps = [r['gap_pct'] for r in valid if r.get('gap_pct') is not None]
        if gaps:
            lines.append(f"Na planta {material}, {len(valid)}/4 replays OCP-PINN foram finitos e "
                         f"{capped}/4 chegaram ao limite do orçamento L-BFGS. Os gaps ficaram entre "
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
                 "As tabelas mostram o efeito do refinamento por caso.")
    return '\n\n'.join(lines) + '\n'


PONTRYAGIN = r"""
## OCP-PINN contínua e condições de Pontryagin

A especificação das seções 6.2 e 6.3 foi fornecida no enunciado. O PDF
não estava entre os arquivos do repositório. A implementação aproveita a rede
espaço-temporal existente. A matriz de frequências, as sementes, o orçamento,
a colocação e o esquema de otimização abaixo foram definidos para esta rodada.

### Custo e derivação do adjunto

O integrando espacial é ℓ = qₐe² + c_B eₓ² + ρᵤu², com
e = z − r, c_B = q_B(a_s/B_s)², qₐ = 0, q_B = 1 e ρᵤ = 0,01.
Com produto interno ⟨v,w⟩ = (1/L)∫₀ᴸ vw dx, o custo contínuo integra
a média espacial de ℓ em t e acrescenta w_T = 0,03 s vezes a média
espacial terminal de qₐe² + c_Beₓ². Assim, J_c é aproximado por Δt·J_soma
via regra temporal à esquerda para os estágios, com o termo terminal
multiplicado por w_T. O IPOPT, os professores, o refinamento e os replays
usam J_soma. Multiplicar por Δt preserva os minimizadores na mesma malha.

Escreva A(z) = σ⁻¹∂ₓ[ν(a_s|zₓ|)zₓ]. A variação de seu fluxo na direção
v é ν_d(b)vₓ, pois d[ν(a_s|s|)s]/ds = ν(b)+bν′(b). Logo
A′(z)v = σ⁻¹∂ₓ[ν_d(b)vₓ]. A integração por partes em x para v e p nulos
nos extremos dá ⟨p,A′(z)v⟩ = −(1/(Lσ))∫ ν_d(b)pₓvₓ dx
= ⟨A′(z)p,v⟩. Na planta linear ν_d = 400 m/H. Em Brauer,
ν_d(b) = k₁ exp(k₂ b²)(1+2k₂ b²) + k₃. A derivada é suave em b = 0
por depender de (a_s zₓ)². A implementação diferencia os fluxos
ν(b)zₓ e ν_d(b)Pₓ completos, sem limitar a exponencial.

O Lagrangiano adiciona ∫⟨p,A(z)+g(u+f_J)−z_t⟩ dt a J_c. A variação do
estado tem termo temporal interno p_t e termo terminal −p(T)δz(T).
A variação de ℓ em z é 2qₐe − 2c_Beₓₓ no produto interno espacial.
Com p = TP, a estacionariedade em u dá 2ρᵤu + gTP = 0.
Os resíduos implementados em unidades físicas de x e t são

~~~text
R_state      = z_t − σ⁻¹∂ₓ[ν(b)zₓ] − g(u + f_J)
R_adjoint    = −T P_t − (T/σ)∂ₓ[ν_d(b)Pₓ] − 2qₐe + 2c_B eₓₓ
R_optimality = u + gT P/(2ρᵤ)
R_initial    = z(x,0) − z₀(x)
R_terminal   = P(x,T) − (2w_T/T)[qₐe(x,T) − c_B eₓₓ(x,T)]
~~~

Aqui f_J = j_ext/j_s e g = j_s/(σ a_s). As referências r e rₓₓ da PINN
são senoidais analíticas. No FEM todos os métodos usam r nodal P1 e
r_B = −a_s rₓ constante por elemento. A rede trabalha com (x/L,t/T)
e o autograd aplica a regra da cadeia a partir de (x,t) físicos, incluindo
1/L, 1/L² e 1/T.

### Rede, colocação e perda

A entrada inclui dois valores lineares 2ξ − 1, 2τ − 1 e 18 Fourier features,
na ordem cossenos e senos da matriz Ω. As nove linhas determinísticas de Ω
são (j/2,0), j = 1,…,6, e (0,f), f ∈ {0,25, 0,5, 1}.
São frequências axiais em ciclos por unidade normalizada, sem amostragem
aleatória. Os hertz temporais são 0,125, 0,25 e 0,5. A seed 817 governa
a inicialização e as primeiras sequências de colocação. A MLP conjunta
20–64–64–64–3 tem 9.859 parâmetros e tanh nas três ocultas, Xavier normal nas ocultas,
vieses zero e camada linear de saída inicialmente zero. A construção da
MLP usa parâmetros float32 antes da conversão para float64.
Os campos z = s_z·4ξ(1−ξ)·ẑ e P = s_P·4ξ(1−ξ)·P̂ satisfazem
as bordas exatamente. O controle é a terceira saída livre. As condições
inicial e terminal entram na perda. O treino é em malha aberta, sem rótulos
ou medições, com custo de replay calculado apenas na avaliação.

A perda é L_state + 5 L_adjoint + 2 L_optimality + 10 L_initial +
10 L_terminal + L_data, com L_data = 0. Cada termo é a média dos
quadrados de seu resíduo na sua própria colocação. Os argumentos das
médias são TR_state/s_state, R_adjoint/s_adjoint, R_optimality/s_u,
R_initial/s_z e R_terminal/s_P. As escalas fixas por caso são

~~~text
κ = q_B (a_s/(B_s L))²       α_D = D_ref T/L²        D_ref = 400/σ
q_eff = qₐ + κ π²            β = gT
s_z = max(1, max_nós |z₀|, Σ |coeficientes de r|)
s_P = max(2 q_eff s_z/(α_D π²+1), (2w_T/T) q_eff s_z, 10⁻⁸)
s_state = s_z max(1, α_D π²)
s_adjoint = max(1, 2 q_eff s_z)
s_u = 1
~~~

A fase Adam usa 3.000 épocas float64, lote completo, betas (0,9,0,999),
epsilon 10⁻⁸ e taxa em cosseno de 10⁻³ a 10⁻⁵. A colocação usa 1.024
pontos Sobol embaralhados no interior, com tempo uniforme para metade e
tempo normalizado ao quadrado para a outra metade. Há 128 pontos
equidistantes fixos em t = 0 e 64 pontos Sobol em T. A cada 250 épocas
o interior e o terminal são reamostrados com seed 817 + época. Para
seleção, o conjunto fixo de 2.048 pontos interiores uniformes e 128
terminais tem seed 100817, e usa os mesmos pontos iniciais do treino.
A cada 100 épocas e no início registra-se a perda neste conjunto.
O gradiente Adam registrado é avaliado antes da atualização da época.

A segunda fase parte do melhor Adam pela perda ponderada de seleção.
Usa L-BFGS com Wolfe forte, memória 50, taxa 1, tolerância de gradiente
10⁻¹⁰ e de mudança 10⁻¹⁴. A colocação com seed 50817 fica fixa.
São seis blocos com até 150 iterações e 300 avaliações por bloco, mantendo
o estado do otimizador. A seleção considera os iterados aceitos avaliados
no fim de cada bloco. Limite de orçamento e parada pelo gradiente são
reportados separadamente. A seleção usa a perda de colocação de
validação, independentemente do custo FEM.

Após congelar os pesos, diagnosticou-se o modelo com novos pontos
Sobol de interior, terminal e inicial (2.048/128/256), seeds
272097/272098/272099, além de 257 instantes em cada borda. As perdas
de treino e seleção são adimensionais. Os resíduos brutos correspondem
à escala de cada equação. O de estado está em s⁻¹. O campo de erro
entre previsão e replay é reconstruído a partir do potencial nodal.
"""


def consolidated(protocol, results):
    import re

    def local(text, material):
        def move(match):
            destination = match[2]
            if destination.startswith(('https://','http://','#')):
                return match[0]
            path = destination[3:] if destination.startswith('../') else f'{material}/{destination}'
            return f'{match[1]}{path}{match[3]}'
        return re.sub(r'(\]\()([^()\n]+)(\))', move, text)

    sections = [
        '# Controle ótimo da difusão magnética nas plantas linear e Brauer',
        'Comparação em 2 s de IPOPT, OCP-PINN contínua de Pontryagin, MIONet e evolução sem controle. '
        'A avaliação em 10 s compara redes MIONet treinadas especificamente para esse horizonte.',
        local(setup(protocol,results[0]), results[0]['material']).strip(),
        PONTRYAGIN.strip(),
        '[Implementação da PINN](pontryagin.py) · [Plantas e IPOPT](plantas.py) · '
        '[Supervisão e refinamento da MIONet](treino.py) · [Verificação numérica](verificar.py)',
    ]
    if len(results) == 2:
        sections.append('## Resultados lado a lado\n\n' +
                        re.sub(r'^## ', '### ', comparison(protocol,*results),flags=re.M))
    for data in results:
        material = data['material']
        content = (training(data)+test_results(data)+generalization(data)+validation(data)
                   +spatial_verification(data)+long_horizon(data)+completion(data))
        content = re.sub(r'^(#{2,5})(?= )',r'\1#',content,flags=re.M)
        sections.append(f'## Planta {material.capitalize()}\n\n'+local(content,material).strip())
    (ROOT/'report_linear_brauer.md').write_text('\n\n'.join(sections)+'\n',encoding='utf-8')


def spatial_verification(data):
    import json
    root = data['root']
    operator_path = root/'verificacao'/'adjunto.json'
    refinement_path = root/'verificacao'/'refinamento_espaco_tempo.json'
    if not operator_path.exists() or not refinement_path.exists():
        return ''
    operator = json.loads(operator_path.read_text())
    refinements = json.loads(refinement_path.read_text())
    failed = [r for r in refinements if not r['valid']]
    out = (
        '\n### Tangente, adjunto e refinamento espacial\n\n'
        'A derivada da forma fraca do operador instantâneo foi testada com diferenças centrais '
        'de passo 10⁻⁶ em quatro estados, incluindo dois de campo inicial intenso. '
        f'O maior erro relativo do tangente foi {fmt(max(r["relative_tangent_error"] for r in operator))}. '
        f'O maior erro de dualidade normalizado foi {fmt(max(r["normalized_adjoint_error"] for r in operator))}. '
        '[Teste de tangente e adjunto](verificacao/adjunto.json)\n\n'
        'O refinamento manteve o mesmo controle P0 físico por repetição nas células e subpassos. '
        'Os perfis analíticos foram reamostrados nos nós finos. O potencial foi comparado nos nós '
        'comuns, e o campo fino foi promediado em cada célula grossa. As diferenças medem a '
        'sensibilidade numérica do replay para a mesma ação, mantendo o controlador fixo.'
        f' Houve {len(failed)} falhas nos {len(refinements)} replays refinados.\n\n')
    out += table(('Caso','Método','Elementos','Δt [s]','Pico original [T]','Pico refinado [T]',
                 'Máx. Δz','Máx. ΔB [T]','Δ(dt·J) [%]','Status'), [
        (r['case'],r['method'],r['elements'],num(r,'dt_s'),num(r,'coarse_peak_B_T'),
         num(r,'peak_B_T'),num(r,'max_delta_z'),num(r,'max_delta_B_T'),
         num(r,'integrated_cost_delta_pct'),'executado' if r['valid'] else 'falha') for r in refinements
    ])
    if failed:
        for row in failed:
            out += (f"\nEm {row['case']}, método {row['method']}, {row['elements']} elementos e "
                    f"Δt = {num(row,'dt_s')} s, o solver registrou `{row['error']}`. "
                    "A falha ocorreu com a mesma ação física da malha grossa.\n")
    return out + '\n[Replays refinados, picos e status](verificacao/refinamento_espaco_tempo.json)\n'
