"""Gera o relatório e as figuras a partir dos resultados da avaliação."""
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, SymLogNorm, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np

MODELS = ('MIONet', 'PNO', 'FNO')
METHODS = ('IPOPT', *MODELS)
COLORS = dict(IPOPT='#202124', MIONet='#0072B2', PNO='#D55E00', FNO='#009E73')
GROUPS = dict(ilustrativo='Ilustrativo', ID='ID', amplitude='Amplitude',
              frequencia='Frequência', grade='Grade')
REGIONS = ('Dentro', 'A fora', 'C fora', 'A e C fora')


def load(path):
    return json.loads(path.read_text())


def save(fig, folder, name):
    for suffix in ('png', 'pdf'):
        fig.savefig(folder / f'{name}.{suffix}', dpi=180)
    plt.close(fig)


def illustration(data, folder):
    x, t = data['x_nodes'], data['t']
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), layout='constrained')
    for key, label in [('z0', r'Initial condition $z_0$'), ('r', r'Reference $r$')]:
        axes[0].plot(x, np.r_[0, data[key], 0], label=label)
    axes[0].set(xlabel='Position [m]', ylabel='Normalized potential')
    axes[0].legend()
    axes[1].stairs(data['B_ref'], x, baseline=None, color='0.15')
    axes[1].set(xlabel='Position [m]', ylabel=r'Reference magnetic field $B_{ref}$ [T]')
    for m in METHODS:
        key = f'{m}_magnetic_field'
        if key in data:
            axes[2].stairs(data[key][-1], x, baseline=None, label=m, color=COLORS[m])
    axes[2].set(xlabel='Position [m]', ylabel=r'Final magnetic field $B_y(x,T)$ [T]')
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.set_xlim(x[0], x[-1])
    save(fig, folder, 'perfis')

    fig, ax = plt.subplots(figsize=(7.5, 4), layout='constrained')
    for m in METHODS:
        key = f'{m}_cumulative_cost'
        if key in data:
            ax.step(t, data[key], where='post', label=m, color=COLORS[m])
    ax.set(xlim=(0, t[-1]), xlabel='Time [s]', ylabel='Cumulative cost J')
    ax.legend()
    ax.grid(alpha=.2)
    save(fig, folder, 'custo_acumulado')

    trajectory_maps(data, folder)


def trajectory_maps(data, folder):
    x, t = data['x_nodes'], data['t']
    for key, label, name in [('magnetic_field', r'Magnetic field $B_y$ [T]', 'campo'),
                             ('U', r'Control $u$ [$10^5$ A/m²]', 'controle')]:
        fields = {m: data[f'{m}_{key}'] for m in METHODS if f'{m}_{key}' in data}
        scale = max((np.abs(values).max() for values in fields.values()), default=0) or 1
        norm = TwoSlopeNorm(vmin=-scale, vcenter=0, vmax=scale)
        fig, axes = plt.subplots(2, 4, sharex=True, sharey=True,
                                 figsize=(12, 7), layout='constrained')
        for m, ax in zip(METHODS, axes[0]):
            if m in fields:
                ax.pcolormesh(x, t, fields[m][:len(t)-1],
                              cmap='RdBu_r', norm=norm, shading='flat')
            else:
                ax.text(.5, .5, 'Invalid trajectory', ha='center', transform=ax.transAxes)
            ax.set(title=m, xlabel='Position [m]', xlim=(x[0], x[-1]), ylim=(t[0], t[-1]))
            ax.tick_params(labelbottom=True)
        axes[0, 0].set_ylabel('Time [s]')
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='RdBu_r'), ax=axes[0], label=label)

        errors = {m: np.abs(fields[m][:len(t)-1] - fields['IPOPT'][:len(t)-1])
                  for m in MODELS if m in fields and 'IPOPT' in fields}
        error_title = 'Absolute error'
        error_label = r'Absolute error in $B_y$ [T]'
        if key == 'U':
            error_title = 'Absolute percentage error'
            error_label = 'Absolute percentage error [%]'
            if errors:
                reference = np.ma.masked_equal(np.abs(fields['IPOPT'][:len(t)-1]), 0)
                errors = {m: 100 * error / reference for m, error in errors.items()}
        axes[1, 0].set_axis_off()
        axes[1, 0].text(.5, .5, f'{error_title}\nrelative to IPOPT',
                        ha='center', va='center', transform=axes[1, 0].transAxes)
        max_error = max((np.ma.asarray(error).compressed().max(initial=0)
                         for error in errors.values()), default=0)
        error_norm = Normalize(vmin=0, vmax=max_error or 1)
        if key == 'U':
            error_norm = SymLogNorm(linthresh=1, vmin=0, vmax=max_error or 1)
        for m, ax in zip(MODELS, axes[1, 1:]):
            ax.set_xlabel('Position [m]')
            if m in errors:
                plot = ax.pcolormesh(x, t, errors[m], cmap='magma',
                                     norm=error_norm, shading='flat')
            else:
                ax.text(.5, .5, 'Error unavailable', ha='center', transform=ax.transAxes)
        axes[1, 1].set_ylabel('Time [s]')
        axes[1, 1].tick_params(labelleft=True)
        if errors:
            fig.colorbar(plot, ax=axes[1], label=error_label,
                         ticks=None if max_error else [0])
        save(fig, folder, name)


def values(rows, key):
    return np.array([r[key] for r in rows if r.get(key) is not None], dtype=float)


def distribution(rows, folder):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), layout='constrained')
    for col, (group, ecdf) in enumerate(zip(('ID', 'amplitude', 'frequencia'), axes)):
        group_rows = [r for r in rows if r['group'] == group]
        all_gaps = values(group_rows, 'gap_pct')
        xmin = min(0, all_gaps.min()) if all_gaps.size else 0
        xmax = max(10, all_gaps.max()) * 1.12 if all_gaps.size else 10
        for m in MODELS:
            selected = [r for r in group_rows if r['method'] == m]
            n = sum(r['denominator_valid'] for r in selected)
            gaps = np.sort(values(selected, 'gap_pct'))
            if n:
                ecdf.step(np.r_[xmin, gaps, xmax], np.r_[0, np.arange(1, len(gaps)+1)/n, len(gaps)/n],
                          where='post', color=COLORS[m])
            failed = sum(not r['valid'] and r['denominator_valid'] for r in selected)
            ecdf.plot([], [], color=COLORS[m], label=f'{m} · {failed}/{n} failures')
        title = {'ID': 'In-distribution (ID)', 'amplitude': 'Amplitude extrapolation',
                 'frequencia': 'Frequency extrapolation'}[group]
        ecdf.set(title=title, ylim=(0, 1.03), ylabel='Cumulative fraction' if col == 0 else '',
                 xlabel='Relative cost difference\nrelative to IPOPT [%]',
                 xlim=(xmin, xmax), xscale='symlog')
        ecdf.legend(loc='lower right', fontsize=8)
        ecdf.axvline(10, color='0.45', linestyle=':', linewidth=1)
        ecdf.grid(axis='x', alpha=.2)
    save(fig, folder, 'distribuicao')


def grid(rows, folder, output, a_limit, c_limit, *, cmap=None):
    a = np.array(sorted({r['A'] for r in rows}))
    c = np.array(sorted({r['C'] for r in rows}))
    assert len(a) == len(c) == 15
    gaps = values(rows, 'gap_pct')
    lower = min(0., gaps.min()) if gaps.size else 0.
    upper = max(1., gaps.max()) if gaps.size else 1.
    norm = SymLogNorm(linthresh=1, vmin=lower, vmax=upper)
    if cmap is None:
        cmap = LinearSegmentedColormap.from_list(
            'blue_light_green', [(0, '#071c3b'), (.5, '#17466d'), (.75, '#458f8a'), (1, '#c5f3a2')])
    fig, axes = plt.subplots(1, 3, sharex=True, sharey=True,
                             figsize=(12, 4.4), layout='constrained')
    matrices = {'A': a, 'C': c}
    for m in METHODS:
        selected = {(r['C'], r['A']): r for r in rows if r['method'] == m}
        for key in ('J', 'delta_J', 'gap_pct', 'valid', 'status', 'benchmark_valid', 'denominator_valid'):
            cells = [[selected[y, x].get(key) for x in a] for y in c]
            if key in ('J', 'delta_J', 'gap_pct'):
                matrices[f'{m}_{key}'] = np.array(cells, dtype=float)
            else:
                matrices[f'{m}_{key}'] = np.array(cells)
    for m, ax in zip(MODELS, axes):
        plot = ax.pcolormesh(a, c, matrices[f'{m}_gap_pct'], shading='nearest',
                             cmap=cmap, norm=norm)
        ax.add_patch(Rectangle((-a_limit, -c_limit), 2*a_limit, 2*c_limit,
                               fill=False, ls='--', lw=1.4, ec='0.12'))
        xx, yy = np.meshgrid(a, c)
        benchmark = matrices[f'{m}_benchmark_valid']
        valid = matrices[f'{m}_valid']
        denominator = matrices[f'{m}_denominator_valid']
        for mask, marker in [(~benchmark, 's'), (benchmark & ~valid, 'x'),
                             (benchmark & valid & ~denominator, 'o')]:
            ax.scatter(xx[mask], yy[mask], marker=marker, color='0.25', s=19)
        ax.set(title=m, xlabel=r'$A$ · initial condition')
    axes[0].set_ylabel(r'$C$ · reference')
    fig.colorbar(plot, ax=axes, label='Relative cost difference relative to IPOPT [%]')
    handles = [Patch(facecolor='none', edgecolor='0.12', linestyle='--', label='Training bounds'),
               *[Line2D([], [], color='0.25', marker=marker, linestyle='none', label=label)
                 for marker, label in [('s', 'Invalid IPOPT solution'), ('x', 'Neural operator failure'), ('o', 'Undefined relative difference')]]]
    fig.legend(handles=handles, loc='outside lower center', ncols=4, fontsize=8)
    save(fig, folder, 'grade')
    np.savez_compressed(output / 'grade.npz', **matrices)


def fmt(x, digits=3):
    return '—' if x is None else f'{x:.{digits}g}'.replace('.', ',')


def stats(rows, key):
    data = values(rows, key)
    return [float(np.mean(data)), float(np.median(data)),
            float(np.percentile(data, 90))] if data.size else [None]*3


def cost_table(sections):
    lines = [
        '| Grupo | Método | Válidos/total | Falhas | Gaps finitos/base | Gap médio / mediano / P90 [%] | Até 10% | J médio / mediano | ΔJ médio / mediano |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for label, rows in sections:
        for m in METHODS:
            sel = [r for r in rows if r['method'] == m]
            n, valid = len(sel), sum(r['valid'] for r in sel)
            g = values(sel, 'gap_pct')
            den = sum(r['denominator_valid'] for r in sel)
            gap = f'{len(g)}/{den}' if m != 'IPOPT' else '—'
            threshold = f'{int(sum(g <= 10))}/{den} ({fmt(100*sum(g <= 10)/den)}%)' if den and m != 'IPOPT' else '—'
            columns = [label, m, f'{valid}/{n}', n-valid, gap,
                       ' / '.join(map(fmt, stats(sel, 'gap_pct'))) if m != 'IPOPT' else '—',
                       threshold, ' / '.join(map(fmt, stats(sel, 'J')[:2])),
                       ' / '.join(map(fmt, stats(sel, 'delta_J')[:2])) if m != 'IPOPT' else '—']
            lines.append('| ' + ' | '.join(map(str, columns)) + ' |')
    return '\n'.join(lines)


def timings_table(rows, methods, keys):
    labels = dict(action_ms='Ação', inference_ms='Inferência', prep_ms='Prep.',
                  plant_ms='FEM', total_ms='Total', overhead_ms='Outros',
                  solve_ms='Solver', guess_ms='Inicialização', replay_ms='Replay')
    head = ['Grupo', 'Método', 'Casos', 'Medições', 'Status', *[labels[k] + ' [ms]' for k in keys]]
    result = ['| ' + ' | '.join(head) + ' |', '| ' + ' | '.join(['---']*len(head)) + ' |']
    for group in (*GROUPS, 'agregado'):
        for m in methods:
            sel = [r for r in rows if r['method'] == m and (r['group'] == group or group == 'agregado')]
            for valid in (True, False):
                subset = [r for r in sel if r['valid'] == valid]
                if not subset:
                    continue
                status = ', '.join(f'{s} ×{n}' for s, n in Counter(r['status'] for r in subset).items())
                cells = [GROUPS.get(group, 'Agregado'), m, len({r['case'] for r in subset}), len(subset), status]
                for key in keys:
                    v = values(subset, key)
                    cells.append(f'{fmt(v.mean(), 4)} ± {fmt(v.std(ddof=1), 3)}' if len(v) > 1
                                 else f'{fmt(v[0], 4)} ± —' if len(v) else '—')
                result.append('| ' + ' | '.join(map(str, cells)) + ' |')
    return '\n'.join(result)


def embedded(name, alt):
    return f'![{alt}](figuras/{name}.png)\n\n[Versão PDF](figuras/{name}.pdf)'


def region(row, a, c):
    outside_a, outside_c = abs(row['A']) > a + 1e-12, abs(row['C']) > c + 1e-12
    return REGIONS[outside_a + 2*outside_c]


def generate(output: Path):
    settings = load(output / 'configuracao.json')
    methods = Path(__file__).with_name('metodos.md').read_text(encoding='utf-8').strip()
    rows = load(output / 'metricas.json')
    timing = load(output / 'timings.json')
    sample = load(output / 'caso_ilustrativo.json')
    group_rows = {g: [r for r in rows if r['group'] == g] for g in GROUPS}
    a, c = settings['limit_A'], settings['limit_C']
    folder = output / 'figuras'
    folder.mkdir(exist_ok=True)
    with np.load(folder / 'trajetorias_ilustrativo.npz') as data:
        illustration(data, folder)
    distribution(rows, folder)
    grid(group_rows['grade'], folder, output, a, c)

    illustrative_table = [
        '| Método | J | Rastreamento | Controle | Terminal | ΔJ | Gap [%] | Status |',
        '|---|---:|---:|---:|---:|---:|---:|---|']
    for r in group_rows['ilustrativo']:
        nums = [fmt(r.get(key), 7) for key in ('J', 'tracking', 'control', 'terminal', 'delta_J', 'gap_pct')]
        illustrative_table.append('| ' + ' | '.join([r['method'], *nums, r['status']]) + ' |')

    offsets = [('ID', group_rows['ID']), ('Amplitude', group_rows['amplitude']),
               ('Frequência', group_rows['frequencia'])]
    subgroups = [(f'{GROUPS[g]} · {label}', [r for r in group_rows[g] if r['modified'] == slot])
                 for g in ('amplitude', 'frequencia') for slot, label in [('initial', 'z₀'), ('reference', 'r')]]
    regions = [(name, [r for r in group_rows['grade'] if region(r, a, c) == name]) for name in REGIONS]

    ref = [r for r in rows if r['method'] == 'IPOPT']
    valid_ref = [r for r in ref if r['valid']]
    solver_diff = max(abs(r['solver_J'] - r['J']) for r in valid_ref)
    replay_diff = max(r['solver_replay_linf'] for r in valid_ref)
    audits = load(output / 'auditoria_gaps_negativos.json')
    missing = sum(r['valid'] and not r['denominator_valid'] for r in ref)
    fails = Counter(r['method'] for r in rows if not r['valid'])
    origins = Counter(r.get('origin') for r in valid_ref)
    coverage = ', '.join(f'{o} {n}' for o, n in origins.items())

    root_links = {
        'MIONet': ('../experimentos_pontryagin/brauer/treino_T2', 'training_metrics.json'),
        'PNO': ('../neural_operators/results/pno', 'runtime.json'),
        'FNO': ('../neural_operators/results/fno', 'runtime.json'),
    }
    model_lines = []
    offline_lines = ['| Modelo | Parâmetros reais | Treino total [s] | GPU registrada |',
                     '|---|---:|---:|---|']
    for m in MODELS:
        info = settings['network_checkpoints'][m]
        root, log = root_links[m]
        checkpoint = Path(info['path']).name
        logs = info['offline']
        model_lines.append(f'- **{m}** · `{info["path"]}` · SHA-256 `{info["sha256"]}`. '
                           f'[{checkpoint}]({root}/{checkpoint}) · [Configuração]({root}/config.json) · [Log]({root}/{log}).')
        offline_lines.append(f'| {m} | {info["parameters"]} | {fmt(logs["seconds"], 6)} | {logs["device"]} · {logs["gpu"]} |')

    def median_gap(group, method):
        return fmt(stats([r for r in group_rows[group] if r['method'] == method], 'gap_pct')[1])

    def id_gap_example():
        mionet = [r for r in group_rows['ID'] if r['method'] == 'MIONet' and r.get('gap_pct') is not None]
        worst = max(mionet, key=lambda r: r['gap_pct'])
        return (f'No ID, o maior gap da MIONet ocorre em `{worst["case"]}`. '
                f'Nesse caso, J do IPOPT é {fmt(worst["J_IPOPT"])} e ΔJ é {fmt(worst["delta_J"])}. '
                'A escala do denominador ajuda a interpretar a cauda percentual.')

    best = {m: np.mean(values([r for r in timing if r['method'] == m and r['valid']], 'total_ms'))
            for m in MODELS}
    fastest = min(best, key=best.get)
    text = f"""# Comparação em malha fechada na difusão magnética de Brauer

## 1. Modelos e configuração comum

A referência MIONet é o `best.pt` Brauer de 2 s publicado no experimento de Pontryagin, selecionado na época {settings['network_checkpoints']['MIONet']['offline']['selected_epoch']} pela validação original. PNO e FNO usam os checkpoints finais do experimento de operadores sobre o mesmo conjunto Brauer. Os três foram congelados antes dos testes. [Relatório Brauer](../experimentos_pontryagin/report_linear_brauer.md) · [Relatório PNO/FNO](../neural_operators/RELATORIO.md).

{chr(10).join(model_lines)}

A planta P1 usa L = 0,1 m, 24 elementos, 23 graus de liberdade internos, Δt = 0,02 s, T = 2 s e γ = 1. A relutividade em cada elemento é ν(B) = 3,8 exp(2,17 B²) + 396,2, avaliada no estado anterior. O potencial físico é 0,022 z, com condição de Dirichlet homogênea nas extremidades. A escala de campo é 1,1 T. A ação P0 por elemento multiplica 10⁵ A/m², sem limite configurado. A fonte externa estática tem amplitude normalizada 0,02 e modo 1. A referência estática entra como potencial normalizado. A planta avalia tanto o campo de referência quanto o campo de estado pela derivada do potencial P1.

Cada rede avança a própria trajetória FEM em malha fechada. A MIONet aplica os encoders, a interpolação e os normalizadores originais dos sensores. A PNO recebe o estado nodal e a referência P1 interpolada em 33 sensores. A FNO avalia ambos os potenciais nos centros dos elementos por média dos nós adjacentes, inclusive os nós de fronteira. Todos os adaptadores partem dos mesmos vetores FEM, com os normalizadores congelados nos pesos e buffers arquivados. [Sensores e normalizadores da MIONet](../experimentos_pontryagin/brauer/treino_T2/sensores_normalizadores.json) · [Adaptadores PNO/FNO](../neural_operators/models.py).

Com eₖ = zₖ − r, o custo normalizado é **J = Σₖ₌₀⁹⁹ (eₖᵀQeₖ + uₖᵀRuₖ) + (0,03/0,02)e₁₀₀ᵀQe₁₀₀**. Q representa apenas o rastreamento quadrático do campo e R usa o peso de controle 0,01. A convenção `sum` soma os estágios com multiplicador 1, com fator terminal 1,5. As ações foram reaplicadas à planta FEM para calcular J.

O IPOPT resolve o mesmo problema discreto por múltiplos tiros. A partida usa Riccati afim para o modelo de baixa intensidade e replay Brauer. A tolerância do solver e a de restrições são 10⁻⁹, com limite de 1.000 iterações. O IPOPT é uma referência numérica local. Nesta execução houve {len(valid_ref)}/{len(ref)} referências válidas ({coverage}). A maior diferença absoluta entre o J do solver e o J do replay foi {fmt(solver_diff)} e a maior diferença nodal entre suas trajetórias foi {fmt(replay_diff)}. Houve {len(audits)} gaps negativos. [Auditoria](auditoria_gaps_negativos.json).

{methods}

## 2. Caso com três frequências

O caso `{sample['case']}` usa z₀ = 0,8 s₁ − 0,3 s₂ + 0,15 s₃ e r = 0,4 s₁ + 0,15 s₂ − 0,08 s₃, com sₘ(x) = sen(mπx/L). Os coeficientes se referem ao potencial normalizado. O perfil de campo de referência é Bᵣₑ𝒻 = −0,022 ∂ₓr, com a derivada da interpolação P1. [Coeficientes e perfis nodais](caso_ilustrativo.json).

{chr(10).join(illustrative_table)}

Neste caso, MIONet e PNO gastaram menos em controle que o IPOPT, mas o maior custo de rastreamento elevou J. A FNO ficou próxima do custo de referência. Nas curvas, o custo de cada estágio entra no fim do seu intervalo e o terminal entra uma única vez em t = 2 s. Nos mapas, Bᵧ mostra o estado no início de cada intervalo e u é mantido durante esse intervalo. O perfil terminal de Bᵧ aparece à direita do campo de referência, consta no NPZ e participa do limite comum de cor dos mapas. Os mapas mostram os valores constantes por elemento, com escalas simétricas completas. A linha inferior mostra o erro de cada operador em relação ao IPOPT por elemento e intervalo de tempo, com uma escala de cor comum aos três operadores em cada figura. Para o campo, usa-se o erro absoluto. Para o controle, usa-se 100 vezes a diferença absoluta dividida pelo módulo da ação do IPOPT no mesmo elemento e intervalo. Células com ação de referência nula ficam em branco. A escala de cor do erro percentual é linear até 1% e logarítmica acima desse valor.

{embedded('perfis', 'Potenciais normalizados e campo físico de referência')}

{embedded('custo_acumulado', 'Custos acumulados por método')}

{embedded('campo', 'Campos magnéticos reaplicados à planta')}

{embedded('controle', 'Controles reaplicados à planta')}

## 3. Generalização em ID, amplitude e frequência

Os casos reutilizam o arquivo Brauer original com seed {settings['seed']}. Os suportes dos perfis **iniciais e de referência** coincidem para as três redes, pois compartilham os mesmos 64 pares de treino e 12 de validação. As redes viram distribuições internas diferentes de estados ao longo do tempo, conforme o protocolo de treinamento. A auditoria comparou pares completos de potenciais físicos na malha P1, com atol = 10⁻¹⁰, rtol = 0 e extremos homogêneos implícitos. Foram verificados os 386 casos contra treino, validação e entre si. Nenhuma coincidência foi encontrada. [Casos Brauer de origem](../experimentos_pontryagin/brauer/casos.json) · [Gerador](../experimentos_pontryagin/protocolo.py).

- **ID** · 100 pares inéditos do amostrador de treino. Em z₀, s₁ e s₂ são sempre sorteados com limites de módulo 1 e 0,4. Um modo de {{3, 4}} é sorteado com probabilidade 0,8 e limite 0,2, e s₅ entra com probabilidade 0,5 e limite 0,1. Em r, os limites são 0,6 e 0,2 para s₁ e s₂, e 0,1 para um modo de {{3, 4}} com probabilidade 0,8. As amplitudes são uniformes nos intervalos simétricos.
- **Amplitude** · 30 pares. O modo 1 de z₀ é substituído nos primeiros 15 e o de r nos últimos 15. O novo módulo é uniforme de 1,1 a 1,5 vezes o limite correspondente, com sinal sorteado.
- **Frequência** · 30 pares. Soma-se 0,05 s₆ a z₀ nos primeiros 15 e a r nos últimos 15. O modo 6 está fora do suporte dos perfis sorteados para os três treinos.

O código confirma as contagens e alterações documentadas. Os pares base usam índices consecutivos 0–99, 100–129 e 130–159. Os quatro exemplos ilustrativos arquivados têm outra composição modal, por isso o exemplo de três frequências foi fixado com os coeficientes acima.

ΔJ = J − Jᵢₚₒₚₜ e gap = 100 ΔJ/Jᵢₚₒₚₜ. Com Jᵢₚₒₚₜ ≤ {settings['gap_floor']:.0e}, o gap fica indefinido e J e ΔJ permanecem disponíveis. Houve {missing} referências válidas abaixo ou no limiar. As estatísticas de custo, ΔJ e gap são condicionais aos valores finitos de cada métrica. A fração até 10% usa o número de referências com denominador válido e conta falhas da rede fora do limite. Na ECDF, falhas nessa mesma base têm massa em +∞. As falhas de referência aparecem na linha IPOPT de cada grupo. Falhas totais por método nesta avaliação: {dict(fails) if fails else 'zero para os quatro métodos'}.

{cost_table(offsets)}

### Perfis modificados em amplitude e frequência

{cost_table(subgroups)}

O grupo com s₆ teve gap mediano maior que o ID nas três redes. Para a FNO, a mediana passou de {median_gap('ID', 'FNO')}% para {median_gap('frequencia', 'FNO')}%, com uma cauda de casos acima de 10%. Nos subgrupos de frequência, as três redes tiveram ΔJ mediano maior nos pares com r modificado. Cada subgrupo tem pares distintos e a comparação descreve essas amostras. {id_gap_example()}

O eixo de gaps é logarítmico simétrico, com zero preservado. A linha pontilhada marca 10%.

{embedded('distribuicao', 'Distribuição acumulada dos gaps de custo')}

## 4. Grade de condição inicial e referência

A grade usa 15 valores uniformes de A em [−1,5, 1,5] na horizontal e 15 de C em [−0,9, 0,9] na vertical. Os perfis são z₀ = A s₁ + 0,2 s₂ e r = C s₁ − 0,15 s₂. O retângulo tracejado marca os limites de treino [−1, 1] e [−0,6, 0,6]. As matrizes usam linha C e coluna A. A barra de cor comum usa `SymLogNorm`, com trecho linear até 1% nesta grade e logarítmico acima. A escala começa em zero nesta avaliação e inclui todos os gaps observados.

{embedded('grade', 'Mapas de calor de gap percentual na grade')}

{cost_table(regions)}

A grade testa uma única seção bidimensional do espaço funcional. Nela, a FNO mantém gaps abaixo de 1,4% nas quatro regiões. Para MIONet e PNO, o maior gap mediano ocorre quando apenas C está fora. Já a maior mediana de ΔJ de ambas ocorre quando A e C estão fora, região com J de referência mais alto. [Matrizes com custos, gaps e status](grade.npz).

## 5. Gastos computacionais

Avaliação no {settings['cpu']}, dispositivo `{settings['device']}`, precisão float64, lote {settings['batch']} e uma thread para PyTorch e BLAS. Python {settings['python']}, PyTorch {settings['torch']}, NumPy {settings['numpy']}, SciPy {settings['scipy']} e CasADi {settings['casadi']}. A comparação mede latência online de um caso por vez. A seed {settings['timing_seed']} sorteou quatro casos por grupo e quatro da grade, com dois por perfil alterado nos grupos de extrapolação. Incluiu-se o caso ilustrativo. Cada um dos {len(settings['timing_cases'])} casos foi repetido {settings['repeats']} vezes por método, após aquecimento de um episódio ou resolução por método. Foi usado `perf_counter_ns` nas janelas online e `perf_counter` no solver. Os três métodos usaram as mesmas condições de execução.

Cada linha informa média ± desvio padrão amostral das repetições, com peso igual por episódio em cada grupo. O agregado reúne todos os casos e repetições com peso igual, incluindo o ilustrativo uma vez por repetição. O tempo por ação é a inferência acumulada dividida pelas ações tentadas no episódio. A inferência inclui preparação da referência, normalização, adaptadores e conversões de tensores. Para a MIONet, a preparação inclui a avaliação do trunk e a codificação da referência. Para a PNO, inclui nas ações a montagem de A(z), a aplicação de B_dᵀ por solve transposto e o solve com R. O total é inferência + FEM + outros custos do laço. A preparação já faz parte da inferência. O carregamento dos três checkpoints levou {fmt(settings['checkpoint_load_ms'], 4)} ms à parte. Figuras, escrita de resultados e replay para conferência dos custos ficam fora da latência online das redes.

{timings_table(timing, MODELS, ('action_ms', 'inference_ms', 'prep_ms', 'plant_ms', 'overhead_ms', 'total_ms'))}

Para o IPOPT, a mesma amostra foi resolvida novamente para medir tempo real. O total inclui a inicialização, a chamada ao solver, o replay e as verificações. [Medições brutas](timings.csv) · [IDs amostrados e ambiente](configuracao.json).

{timings_table(timing, ('IPOPT',), ('solve_ms', 'guess_ms', 'replay_ms', 'total_ms'))}

### Treino e geração de dados

{chr(10).join(offline_lines)}

Cada tempo de treino é o total de uma execução arquivada. A MIONet foi supervisionada em ações do IPOPT e validada em malha fechada durante 3.000 épocas. A PNO usou 35 rodadas com alvos de valor e coestado derivados de rollouts próprios, com amortecimento de atualizações. A FNO fez 25 épocas de supervisão de ações IPOPT, sem refinamento. O conjunto comum registrou {fmt(settings['data_cost']['train']['solve_s'])} s de solve e {fmt(settings['data_cost']['train']['evaluation_s'])} s de replay para os 64 professores de treino, e {fmt(settings['data_cost']['validation']['solve_s'])} s de solve e {fmt(settings['data_cost']['validation']['evaluation_s'])} s de replay para os 12 professores de validação. Esses tempos são somas das etapas registradas e o custo do conjunto é compartilhado. [Log dos professores](../experimentos_pontryagin/brauer/treino_T2/professores.json).

## 6. Conclusões

A FNO obteve os menores gaps medianos entre as redes em ID, amplitude e frequência, além do menor J no caso ilustrativo. A frequência foi o grupo com maior gap mediano para as três redes. Na amostra de tempo em CPU, {fastest} teve a menor latência média de episódio ({fmt(best[fastest], 4)} ms). Os checkpoints foram treinados com alvos, números de atualizações e critérios de seleção diferentes. Os resultados comparam essas políticas congeladas e uma referência local para o problema discreto.

## Reprodução

A partir da raiz do repositório, usando o ambiente Python com PyTorch, NumPy, SciPy, Matplotlib e CasADi/IPOPT:

```bash
python control_pinn/comparacao_operadores_brauer/avaliar_operadores.py
python control_pinn/comparacao_operadores_brauer/avaliar_operadores.py --report-only
```

A avaliação valida os caches pelo problema, assinatura, par de perfis, status e custo do replay. As temporizações do solver sempre fazem novas resoluções. [Configuração](configuracao.json) · [Casos com IDs e coeficientes](casos.json) · [Métricas CSV](metricas.csv) · [Métricas JSON](metricas.json) · [Trajetórias FEM](figuras/trajetorias_ilustrativo.npz) · [Matrizes da grade](grade.npz).
"""
    (output / 'report.md').write_text(text, encoding='utf-8')


if __name__ == "__main__":
    import sys
    from pathlib import Path

    if any(arg == "--results" or arg.startswith("--results=") for arg in sys.argv[1:]):
        sys.path.insert(0, str((Path(__file__).resolve().parent / '..').resolve()))
        from figuras_execucao import main as render_saved

        render_saved()
    else:
        raise SystemExit('Informe --results ou use avaliar_operadores.py --report-only')
