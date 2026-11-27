"""Texto e tabelas do relatório, preenchidos com os resultados da execução."""
import json

import numpy as np

from avaliar import FLOOR, ROOT, SOURCE


def f(value, digits=4):
    return '—' if value is None else f'{value:.{digits}g}'.replace('.', ',')


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join('---' for _ in headers) + ' |',
                      *['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]]) + '\n'


def fig(name, title):
    return f'![{title}](figuras/{name}.png)\n\n[{title} em PDF](figuras/{name}.pdf)\n'


def render(settings, model, results, all_rows, gaps, stats, late, window, negatives):
    c = model.config
    groups = ('ID', 'amplitude', 'frequencia')
    summary = {row['group']: row for row in stats}
    n_test = sum(summary[g]['n'] for g in groups)
    failures_test = sum(summary[g]['failures'] for g in groups)
    text = [
        '# IPOPT, OCP-PINN e MIONet na difusão magnética não linear\n',
        f'Foram avaliados quatro casos ilustrativos, {n_test} pares inéditos e {summary["grade"]["n"]} '
        f'pontos de uma grade. Houve {failures_test} falhas de execução nos {n_test} pares. '
        f'O gap mediano da MIONet foi **{f(summary["ID"]["median"])}%** em distribuição, '
        f'**{f(summary["amplitude"]["median"])}%** na extrapolação de amplitude e '
        f'**{f(summary["frequencia"]["median"])}%** na de frequência. '
        'O IPOPT fornece um benchmark numérico local para a dinâmica discretizada.\n',
        '## Planta, custo e modelos\n',
        f'A planta usa L = {f(c.length)} m, {c.n_elements} elementos lineares P1, dt = {f(c.dt)} s, '
        f'T = {f(c.T)} s, γ = {f(c.gamma)} e Dirichlet homogêneo nas duas extremidades. '
        'A integração usa Euler semi-implícito com difusividade avaliada no estado anterior '
        'e quadratura de Gauss de dois pontos. O controle é constante por elemento e passo, '
        'sem limite imposto. A força externa estática de amplitude normalizada 0,02 no modo 1 '
        'é a mesma do treinamento e também atua na evolução sem controle.\n',
        f'A permeabilidade relativa é {f(c.relative_permeability)}, a condutividade é '
        f'{f(c.conductivity)} S/m, a escala do potencial é {f(c.potential_scale)} T·m, '
        f'a escala de campo é {f(c.magnetic_field_scale)} T e a de corrente é '
        f'{f(c.current_density_scale)} A/m². A difusividade é {f(model.diffusivity)} m²/s '
        f'multiplicada por (1 + {f(model.beta)} z²). O estado é z = a/aₛ e o campo '
        'Bᵧ = −aₛ dz/dx é constante por elemento.\n',
        'O custo na convenção de soma é Σₖ₌₀⁹⁹ (eₖᵀQeₖ + uₖᵀRuₖ) + (0,03/0,02)e₁₀₀ᵀQe₁₀₀, '
        'com e = z − zref, Q = (aₛ/Bₛ)²K/L e R = (0,01/24)I. K é a rigidez FEM. O peso '
        'direto do potencial é zero e o peso do campo normalizado é um. O custo acumulado '
        'incorpora o terminal em T. As normas espaciais são RMS no comprimento. O potencial usa '
        'a matriz de massa FEM e o campo e o controle usam quadratura exata por elemento. '
        'O RMSE temporal dos estados usa a regra trapezoidal e o esforço é a integral de ‖u‖².\n',
        f'- **MIONet supervisionada.** Checkpoint da época {settings["checkpoint_epoch"]}, '
        f'SHA-256 `{settings["checkpoint_sha256"]}`. Os branches recebem o estado simulado '
        'e a referência estática. Sensores, normalizadores e pesos permanecem congelados. O trunk '
        'usa tempo absoluto em segundos e posição. O simulador recebe a ação a cada passo. '
        '[Checkpoint](../results_mionet_supervised_full/best.pt)\n'
        '- **IPOPT.** NLP parametrizado pelos perfis, iniciado com a trajetória sem controle. '
        'O controle resolvido é reaplicado na planta NumPy e o estado e o custo do replay são '
        'conferidos contra o NLP.\n'
        '- **OCP-PINN discreta.** A OCP-PINN contínua do repositório usa dinâmica linear. '
        'A adaptação usa uma rede temporal que prediz os coeficientes FEM de estado e controle '
        'e impõe a condição inicial na saída. A dinâmica não linear é incorporada ao custo em '
        'um rollout diferenciável. A perda soma o custo do rollout e o erro quadrático espacial '
        'médio da previsão de estado frente ao rollout, com peso unitário. Treina-se uma rede '
        'por caso, em float64, com L-BFGS, busca forte de Wolfe e até 450 iterações, sem rótulos '
        'do IPOPT. O controle aprendido é reaplicado na planta NumPy.\n',
        '## Casos ilustrativos\n',
        'Os perfis usam sⱼ(x) = sin(jπx/L), amostrado nos nós da malha.\n',
        table(['Caso', 'z₀', 'zref'], [
            ('1 · Regulação', '0,8 s₁ + 0,3 s₂', '0'),
            ('2 · Formação', '0', '0,5 s₁'),
            ('3 · Mudança de forma', '0,8 s₁ + 0,2 s₂', '0,35 s₁ − 0,18 s₂'),
            ('4 · Frequências espaciais', '0,6 s₁ + 0,25 s₂ + 0,15 s₄ + 0,08 s₅',
             '0,35 s₁ − 0,15 s₂ + 0,1 s₄')])]
    keys = ('z_rmse', 'B_rmse_T', 'z_terminal', 'B_terminal_T', 'effort_u2_s', 'u_peak')
    labels = ['RMSE z', 'RMSE B [mT]', 'Erro terminal z', 'Erro terminal B [mT]',
              'Esforço [s]', 'Pico de u em módulo']
    scales = (1, 1000, 1, 1000, 1, 1)
    for i in range(1, 5):
        name = f'caso_{i}'
        rows = results[name]
        a = rows['IPOPT'].get('J', 0.)
        text += [f'### Caso {i}\n',
                 table(['Método', 'J', 'Gap [%]', *labels, 'Status'], [
                     (method, f(row.get('J')), f(100*(row['J']/a-1)) if row['valid'] and a > FLOOR else '—',
                      *(f(row[key]*scale) if row['valid'] else '—' for key, scale in zip(keys, scales)),
                      row['status']) for method, row in rows.items()]),
                 fig(f'{name}_perfis', 'Perfis iniciais e de referência'),
                 fig(f'{name}_campo', 'Campo simulado e referência estática'),
                 fig(f'{name}_curvas', 'Erros espaciais, controle e custo acumulado')]
    predictions = [r for r in all_rows if r['method'] == 'OCP-PINN']
    converged = sum(r.get('grad_linf', float('inf')) <= settings['pinn_gradient_tolerance'] for r in predictions)
    gaps_case = {r['case']: r['gap_pct'] for r in gaps if r['group'] == 'ilustrativo'}
    text += ['### Convergência e discrepância da OCP-PINN\n',
             f'O critério de convergência foi gradiente final em norma infinita ≤ '
             f'{settings["pinn_gradient_tolerance"]:.0e}. Foi atingido em {converged}/{len(predictions)} '
             f'casos. As trajetórias válidas após treino foram {sum(r["valid"] for r in predictions)}/'
             f'{len(predictions)}. Entre os casos ilustrativos com gap calculável, o caso 4 teve '
             f'gap MIONet de {f(gaps_case.get("caso_4"))}%. A tabela mede diretamente a diferença '
             'entre o estado previsto e o simulado com o controle aprendido.\n',
             table(['Caso', 'Iterações', 'Gradiente final', 'RMSE z', 'Maior RMS espacial z',
                    'RMSE B [mT]', 'Máx. nodal z', 'Dispositivo'], [
                 (r['case'], r.get('iterations', '—'), f(r.get('grad_linf')),
                  f(r.get('prediction_replay_z_rms')), f(r.get('prediction_replay_z_max_t')),
                  f(1000*r['prediction_replay_B_rms_T']) if r['valid'] else '—',
                  f(r.get('prediction_linf')), r.get('training_device', '—')) for r in predictions]),
             '## Atuação no caso 4\n',
             f'O corte comum foi **{f(window["cut_s"])} s**, identificado como **{window["source"]}**. '
             'O critério procura o primeiro nó a partir do qual o erro espacial de potencial, '
             'dividido pela norma da referência, permanece até 5% até T. A janela precisa conter '
             'pelo menos 20 passos (0,40 s). A alternativa usa o último terço do horizonte, '
             'arredondado para cima ao próximo nó. '
             f'O primeiro cruzamento persistente foi {f(window["first_persistent_crossing_s"])} s '
             f'(— indica ausência). O menor erro relativo do IPOPT foi '
             f'{f(window["minimum_ipopt_relative_pct"])}% e o terminal foi '
             f'{f(window["terminal_ipopt_relative_pct"])}%.\n',
             f'A escala completa usa ±{f(window["full_color_limit"])} e a escala da janela usa '
             f'±{f(window["late_color_limit"])}. Cada limite vem do maior módulo entre os três '
             'métodos na sua janela. As escalas são divergentes e centradas em zero.\n',
             fig('caso_4_controle_completo', 'Figura A · Controle no horizonte completo'),
             fig('caso_4_controle_janela', 'Figura B · Controle após o corte com escala ampliada'),
             table(['Método', 'Erro z médio', 'Erro z máx.', 'Erro z médio relativo [%]',
                    'Erro B médio [mT]', 'Erro B máx. [mT]', 'RMS de ‖u‖', 'Pico de u',
                    'RMS de ‖u‖ antes dos 0,10 s finais', 'RMS de ‖u‖ nos 0,10 s finais'], [
                     (r['method'], f(r['z_mean']), f(r['z_max']), f(r['relative_z_mean_pct']),
                      f(1000*r['B_mean_T']), f(1000*r['B_max_T']), f(r['u_rms']), f(r['u_peak']),
                      f(r['u_rms_before_last_5']), f(r['u_rms_last_5'])) for r in late])]
    for r in late:
        if r['method'] == 'Sem controle':
            continue
        before = r['u_rms_before_last_5']
        variation = 100*(r['u_rms_last_5']/before-1) if before else None
        text.append(f'- **{r["method"]}** manteve erro médio de '
                    f'{f(r["relative_z_mean_pct"])}% da norma da referência, '
                    f'com RMS de atuação de {f(r["u_rms"])} na janela. Nos 0,10 s finais, '
                    f'a variação do RMS foi de {f(variation)}% frente ao restante da janela.\n')
    text += ['### Superfícies 3D\n',
             'As superfícies usam câmera e limites comuns por grandeza. A malha espacial preserva '
             'os degraus entre elementos. No tempo, o controle é constante por intervalo e o campo '
             'liga os estados nos nós simulados. A malha escura marca o campo da referência estática.\n',
             fig('caso_4_superficie_u', 'Superfícies do controle simulado'),
             fig('caso_4_superficie_B', 'Superfícies do campo simulado e malha de referência')]
    case4 = results['caso_4']
    if all(case4[m]['valid'] for m in ('IPOPT', 'OCP-PINN', 'MIONet')):
        text.append(f'Na superfície de controle, o pico no horizonte foi '
                    f'{f(case4["IPOPT"]["u_peak"])} no IPOPT, '
                    f'{f(case4["OCP-PINN"]["u_peak"])} na OCP-PINN e '
                    f'{f(case4["MIONet"]["u_peak"])} na MIONet. A janela ampliada mostra a '
                    'estrutura espacial da ação tardia. A proximidade do campo à malha de referência '
                    f'pode ser quantificada pelos erros médios da janela, de '
                    f'{", ".join(f(1000*r["B_mean_T"]) for r in late if r["method"] != "Sem controle")} mT '
                    'na ordem IPOPT, OCP-PINN e MIONet.\n')

    text += ['## Generalização a 2 s\n',
             'A condição inicial usa as faixas simétricas ±1,0 no modo 1, ±0,4 no modo 2, '
             '±0,2 em um dos modos 3 ou 4 (escolha equiprovável, inclusão 0,8) e '
             '±0,1 no modo 5 (inclusão 0,5). A referência usa ±0,6 no modo 1, ±0,2 '
             'no modo 2 e ±0,1 em um dos modos 3 ou 4 (escolha equiprovável, inclusão 0,8). '
             'Os demais termos têm inclusão 1. Os coeficientes são uniformes nas faixas.\n',
             f'A seed da amostragem inédita é {settings["evaluation_seed"]}. O grupo ID usa o '
             'amostrador do treinamento. Cada grupo de extrapolação modifica a condição inicial em '
             '15 pares e a referência nos outros 15. A extrapolação em amplitude substitui o '
             'coeficiente do modo 1 por 1,1 a 1,5 vezes o limite de módulo, com sinal sorteado. '
             'A extrapolação em frequência soma 0,05 s₆, ausente dos dois branches no gerador original. '
             'A separação foi verificada por pares nodais completos contra as divisões arquivadas, '
             'com tolerância absoluta 10⁻¹⁰, e entre os casos desta avaliação.\n',
             'O gap é 100(J_MIONet − J_IPOPT)/J_IPOPT. Para J_IPOPT ≤ 10⁻¹⁰, '
             'só se reporta a diferença de custo. Média, mediana, P90 e fração até 10% usam '
             'pares válidos acima dessa tolerância. A taxa de falhas usa todos os casos programados.\n',
             table(['Grupo', 'N', 'Com gap', 'Média [%]', 'Mediana [%]', 'P90 [%]', 'Gap ≤ 10% [%]',
                    'Falhas (n, %)', 'Custo próximo de zero (n)', 'Dif. absoluta média nesses casos'], [
                     (r['group'], r['n'], r['n_gap'], f(r['mean']), f(r['median']), f(r['p90']),
                      f(r['within_10_pct']), f'{r["failures"]} ({f(r["failure_pct"])}%)', r['n_near_zero'],
                      f(r['near_zero_mean_abs_delta'])) for r in stats]),
             fig('generalizacao_distribuicao', 'Distribuição acumulada por grupo'),
             'A grade 15 × 15 usa z₀ = A s₁ + 0,2 s₂ e zref = C s₁ − 0,15 s₂, '
             'com A entre −1,5 e 1,5 e C entre −0,9 e 0,9. O retângulo traçado delimita '
             'as faixas originais de amplitude do modo 1. Cor e marcadores usam a mesma '
             'legenda em toda a grade.\n',
             fig('generalizacao_grade', 'Mapa de generalização nos coeficientes A e C')]
    selected = [r for r in gaps if r['gap_pct'] is not None]
    if selected:
        worst = max(selected, key=lambda r: r['gap_pct'])
        text += [f'O maior gap foi {f(worst["gap_pct"])}% em `{worst["case"]}`, '
                 f'com J_IPOPT = {f(worst["J_IPOPT"])} e J_MIONet = {f(worst["J_MIONet"])}. '
                 f'Foram preservados {negatives[0]} gaps negativos. A auditoria registrou '
                 f'{negatives[1]} reinicializações a partir do replay da MIONet. O gatilho é '
                 'gap abaixo de −0,01% e diferença absoluta acima de 10⁻⁸. '
                 '[Auditoria](auditoria_gaps_negativos.json)\n']
    subgroups = []
    for group in ('amplitude', 'frequencia'):
        for family, label in [('initial', 'Condição inicial'), ('reference', 'Referência')]:
            rows = [r for r in selected if r['group'] == group and r['modified'] == family]
            subgroups.append((group, label, len(rows), f(np.median([r['gap_pct'] for r in rows])),
                              f(np.median([r['delta_J'] for r in rows]))))
    text += ['### Efeito do perfil modificado\n',
             table(['Extrapolação', 'Perfil', 'N com gap', 'Mediana do gap [%]', 'Mediana de ΔJ'],
                   subgroups),
             'Nestes conjuntos, mudanças na referência aumentaram o gap mediano mais que '
             'mudanças no estado inicial, tanto em amplitude como em frequência. Na extrapolação '
             'de frequência, a diferença também aparece no custo absoluto. Os resultados são '
             'consistentes com a hipótese de que acompanhar um modo ausente na referência exige '
             'uma ação persistente que a rede representa mal. Os desenhos dos grupos permitem '
             'comparar desempenhos amostrais, com pares de base sorteados separadamente.\n']
    text += ['### Métricas complementares dos testes\n',
             'Medianas por método e grupo, calculadas sobre simulações válidas.\n']
    complement = []
    for group in (*groups, 'grade'):
        for method in ('IPOPT', 'MIONet', 'Sem controle'):
            rows = [r for r in all_rows if r['group'] == group and r['method'] == method and r['valid']]
            complement.append((group, method, len(rows), *(f(scale*np.median([r[key] for r in rows]))
                               if rows else '—' for key, scale in zip(keys, scales))))
    text.append(table(['Grupo', 'Método', 'N', *labels], complement))

    text += ['## Ablação pareada a 10 s\n']
    ablation = ROOT / 'ablacao_T10' / 'resultados.json'
    if ablation.exists():
        run = json.loads(ablation.read_text())
        ablated = []
        for i in range(1, 5):
            a, b, d = [r for r in run['rows'] if r['case'] == i]
            ablated.append((i, f(a['J']), f(b['J']), f(d['J']), f(100*(b['J']/a['J']-1)),
                            f(100*(d['J']/a['J']-1)), a['status']))
        text += ['O par de checkpoints supervisionado e refinado mais próximo de 2 s usa 10 s. '
                 'A ablação reaplica os quatro perfis ilustrativos no problema de 10 s, com 500 passos '
                 'de 0,02 s e o horizonte original dos dois modelos. Os outros pares arquivados são '
                 'de 15 e 20 s. Cada checkpoint foi congelado.\n',
                 table(['Caso', 'J IPOPT', 'J supervisionada', 'J refinada', 'Gap sup. [%]',
                        'Gap ref. [%]', 'Status IPOPT'], ablated),
                 '[Checkpoints, tempos e custos](ablacao_T10/resultados.json) · '
                 '[Trajetórias](ablacao_T10/) · [Log](execucao_ablacao.txt)\n']
    else:
        text.append('A ablação ficou pendente.\n')

    operations = [('IPOPT', 'solve_s'), ('IPOPT', 'evaluation_s'), ('OCP-PINN', 'training_s'),
                  ('OCP-PINN', 'evaluation_s'), ('MIONet', 'inference_s'), ('MIONet', 'evaluation_s')]
    text += ['## Tempos e limitações\n',
             'Os tempos são de parede, em segundos. A solução IPOPT exclui montagem do NLP e replay. '
             'A avaliação MIONet inclui inferência e simulação. A avaliação OCP-PINN inclui '
             'predição dos coeficientes e replay.\n',
             table(['Caso', 'IPOPT solução', 'IPOPT replay', 'OCP-PINN treino', 'OCP-PINN avaliação',
                    'MIONet inferência', 'MIONet avaliação'], [
                     (i, *(f(results[f'caso_{i}'][m].get(key)) for m, key in operations))
                     for i in range(1, 5)])]
    durations = []
    for method, key in operations:
        values = [r[key] for r in all_rows if r['method'] == method and r['group'] in groups
                  and r['valid'] and key in r]
        if values:
            durations.append((method, key, len(values), f(np.median(values)), f(np.percentile(values, 90))))
    text.append(table(['Método', 'Operação nos 160 pares', 'N', 'Mediana [s]', 'P90 [s]'], durations))
    historical = json.loads((SOURCE / 'training_metrics.json').read_text())
    text += [f'O treinamento histórico da MIONet supervisionada levou '
             f'{f(historical["training_seconds"], 6)} s em uma RTX 5090. A avaliação congelada '
             'e o IPOPT rodaram em CPU com uma thread por operação. Parte das medições '
             'ocorreu durante execuções simultâneas, de modo que os tempos descrevem '
             'esta sessão. [Metadados do treino](../results_mionet_supervised_full/training_metrics.json)\n']
    if any(r.get('training_device') == 'cpu' for r in predictions):
        text += ['Os treinos OCP-PINN registrados rodaram em CPU antes da solicitação de GPU. '
                 'O driver do host lista duas RTX 5090, mas os dispositivos NVIDIA não estão '
                 'expostos em /dev da sessão. A tentativa com CUDA retornou indisponibilidade. '
                 'A repetição em GPU ficou pendente. [Diagnóstico CUDA](verificacao_cuda.txt)\n']
    valid_ipopt = [r for r in all_rows if r['method'] == 'IPOPT' and r['valid']]
    failures = [r for r in all_rows if not r['valid']]
    text += [f'Houve {len(failures)} falhas de execução em {len(all_rows)} execuções principais. '
             f'O maior desvio nodal entre solução IPOPT e replay foi '
             f'{f(max((r["solver_replay_linf"] for r in valid_ipopt), default=None))}. '
             'No caso 1, o custo também foi conferido com o solver não linear original do '
             'repositório. A avaliação cobre uma malha, um passo temporal e um modelo de difusividade. '
             'Os resultados OCP-PINN dependem da parametrização e do orçamento L-BFGS empregados.\n',
             '## Dados e reprodução\n',
             '- [Configuração, seeds e checkpoint](configuracao.json) · [Casos e perfis nodais](casos.json)\n'
             '- [Métricas e status por método e caso](metricas_por_caso.csv) · '
             '[Gaps e diferenças absolutas](gaps_por_caso.csv) · '
             '[Estatísticas por grupo](estatisticas_generalizacao.csv)\n'
             '- [Critério e escalas da janela](criterio_janela_caso_4.json) · '
             '[Métricas da janela](janela_caso_4.csv)\n'
             '- [Trajetórias NPZ, status JSON, pesos e históricos da PINN](dados/) · '
             '[Caso 4 IPOPT](dados/caso_4_IPOPT.npz) · [Caso 4 OCP-PINN](dados/caso_4_OCP-PINN.npz) · '
             '[Caso 4 MIONet](dados/caso_4_MIONet.npz)\n'
             '- [Log IPOPT e avaliações](execucao_ipopt.txt) · [Log OCP-PINN](execucao_pinn.txt)\n',
             'Os NPZ guardam estados internos X, controle U, campo por elemento, campo de referência '
             'e custo acumulado. A OCP-PINN também guarda pinn_prediction. Os eixos da malha são '
             'reconstruídos pela configuração. Os scripts reutilizam cache compatível para as '
             'execuções concluídas.\n',
             'Execute em control_pinn com NumPy, SciPy, PyTorch, CasADi/IPOPT e Matplotlib.\n',
             '```bash\n'
             'python experimentos_mionet_ocp_pinns/avaliar.py --parte ipopt\n'
             'python experimentos_mionet_ocp_pinns/avaliar.py --parte pinn --pinn-device cuda:0\n'
             'python experimentos_mionet_ocp_pinns/ablacao.py\n'
             'python experimentos_mionet_ocp_pinns/relatorio.py\n'
             '```\n',
             'Use `--pinn-device cpu` para reproduzir os resultados OCP-PINN registrados em CPU. '
             'Em uma sessão com duas GPUs, execute os casos 1 e 2 com '
             '`--pinn-device cuda:0 --caso-pinn 1 2` e os casos 3 e 4 com '
             '`--pinn-device cuda:1 --caso-pinn 3 4`. Use `--parte pinn` nas duas execuções. '
             'Rode o gerador após os treinos para atualizar o relatório.\n']
    (ROOT / 'resultados_mionet_ocp_pinns.md').write_text('\n'.join(text), encoding='utf-8')
