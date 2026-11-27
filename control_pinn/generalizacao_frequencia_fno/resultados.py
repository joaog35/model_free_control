"""Agrega os gaps individuais e gera os artefatos do teste modal."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from avaliar_operadores import write_csv

GROUPS = {'A': 'Condição inicial (A)', 'B': 'Referência (B)', 'AB': 'Conjunta (A + B)'}


def summarize(settings, rows):
    n = settings['n_base']
    rng = np.random.default_rng(settings['bootstrap_seed'])
    indices = rng.integers(n, size=(settings['resamples'], n))
    result = []
    for m in range(settings['m_min'], settings['m_max'] + 1):
        selected = {g: sorted((r for r in rows if r['m'] == m and r['group'] == g),
                              key=lambda r: r['base_id']) for g in ('A', 'B')}
        expected_ids = [f'base_{i:03}' for i in range(n)]
        assert all([r['base_id'] for r in group] == expected_ids for group in selected.values())
        matrix = np.array([[r['gap_pct'] for r in selected[g]] for g in ('A', 'B')],
                          dtype=float).T
        selected['AB'] = selected['A'] + selected['B']
        for group, data in zip(GROUPS, (matrix[:, :1], matrix[:, 1:], matrix), strict=True):
            group_rows = selected[group]
            valid = data[np.isfinite(data)]
            draws = data[indices]
            counts = np.isfinite(draws).sum(axis=(1, 2))
            means = np.nansum(draws, axis=(1, 2))[counts > 0] / counts[counts > 0]
            ci = np.percentile(means, (2.5, 97.5)).tolist() if means.size else [None, None]
            result.append(dict(m=m, group=group, total=len(group_rows), valid=int(valid.size),
                               conditioned=0 < valid.size < len(group_rows),
                               failed_FNO=sum(not r['fno_valid'] for r in group_rows),
                               failed_IPOPT=sum(not r['ipopt_valid'] for r in group_rows),
                               denominator_below_floor=sum(r['denominator_below_floor'] for r in group_rows),
                               mean_gap_pct=float(valid.mean()) if valid.size else None,
                               ci95_low_pct=ci[0], ci95_high_pct=ci[1], bootstrap_valid=len(means),
                               min_gap_pct=float(valid.min()) if valid.size else None,
                               max_gap_pct=float(valid.max()) if valid.size else None))
    return result


def plot(output, summary, symlog=False):
    fig, ax = plt.subplots(figsize=(8.2, 4.8), layout='constrained')
    for (group, label), color, marker in zip(GROUPS.items(), ('#17679a', '#af4c1d', '#238063'),
                                             ('o', 's', 'D'), strict=True):
        points = [r for r in summary if r['group'] == group]
        x = [r['m'] for r in points]
        means, low, high = (np.array([r[key] for r in points], dtype=float)
                            for key in ('mean_gap_pct', 'ci95_low_pct', 'ci95_high_pct'))
        ax.fill_between(x, low, high, color=color, alpha=.13)
        plot_label = {'B': 'Referência (C)', 'AB': 'Conjunta (A + C)'}.get(group, label)
        line, = ax.plot(x, means, color=color, marker=marker, linewidth=1.6, label=plot_label)
        np.testing.assert_array_equal(line.get_xdata(), x)
        np.testing.assert_array_equal(line.get_ydata(), means)
    partial = {r['m'] for r in summary if r['valid'] < r['total']}
    ax.set_xticks(x, [f'{m}*' if m in partial else str(m) for m in x])
    if partial:
        ax.set_xlabel('Índice modal m\n* Casos sem gap definido. Médias calculadas sobre os casos válidos.')
    else:
        ax.set_xlabel('Índice modal m')
    ax.set_ylabel('Gap médio de custo [%]')
    if symlog:
        ax.set_yscale('symlog', linthresh=1)
    ax.grid(axis='y', alpha=.25)
    ax.legend(title='IC 95%')
    name = 'gap_medio_frequencia_symlog' if symlog else 'gap_medio_frequencia'
    for extension in ('png', 'pdf'):
        fig.savefig(output / f'{name}.{extension}', dpi=300)
    plt.close(fig)


def number(value):
    return '—' if value is None else f'{value:.3g}'.replace('.', ',')


def trend(summary, group):
    points = [r for r in summary if r['group'] == group and r['mean_gap_pct'] is not None]
    if len(points) < 2:
        return f'**{GROUPS[group]}** teve menos de duas frequências com média definida.'
    first, last = points[0], points[-1]
    peak = max(points, key=lambda r: r['mean_gap_pct'])
    drops = [f"{a['m']}→{b['m']}" for a, b in zip(points, points[1:])
             if b['mean_gap_pct'] < a['mean_gap_pct']]
    decreases = f" Houve quedas em {', '.join(drops)}." if drops else ' A série observada foi não decrescente.'
    return (f"**{GROUPS[group]}** passou de {number(first['mean_gap_pct'])}% em "
            f"m={first['m']} para {number(last['mean_gap_pct'])}% em m={last['m']}, com pico de "
            f"{number(peak['mean_gap_pct'])}% em m={peak['m']}.{decreases}")


def deliver(output, settings, rows, audits):
    summary = summarize(settings, rows)
    write_csv(output / 'agregado.csv', summary)
    plot(output, summary)
    magnitudes = [abs(r['mean_gap_pct']) for r in summary if r['mean_gap_pct']]
    symlog = bool(magnitudes and max(magnitudes) > 30 * min(magnitudes))
    if symlog:
        plot(output, summary, symlog=True)
    n_el = settings['problem']['n_elements']
    m_min, m_max = settings['m_min'], settings['m_max']
    factor = .05 * settings['problem']['potential_scale'] * np.pi / settings['problem']['length']
    table = ['| m | Grupo | Válidos/total | Falhas FNO/IPOPT | J IPOPT ≤ 1e-10 | Média [%] | IC 95% [%] |',
             '|---:|:---|---:|---:|---:|---:|:---|']
    for r in summary:
        table.append(f"| {r['m']} | {r['group']} | {r['valid']}/{r['total']} | "
                     f"{r['failed_FNO']}/{r['failed_IPOPT']} | {r['denominator_below_floor']} | "
                     f"{number(r['mean_gap_pct'])} | [{number(r['ci95_low_pct'])}, "
                     f"{number(r['ci95_high_pct'])}] |")
    trends = '\n'.join(f'- {trend(summary, group)}' for group in GROUPS)
    conditional = ('As médias com válidos abaixo do total são condicionadas aos gaps definidos.'
                   if any(r['valid'] < r['total'] for r in summary)
                   else 'Todos os casos entraram nas médias.')
    plot_links = '[PNG a 300 dpi](gap_medio_frequencia.png) · [PDF](gap_medio_frequencia.pdf)'
    if symlog:
        plot_links += ' · Versão symlog em [PNG](gap_medio_frequencia_symlog.png) e [PDF](gap_medio_frequencia_symlog.pdf)'
    checkpoint = settings['checkpoint']
    source = next(p for p in settings['sources'] if p.endswith('/avaliar_operadores.py'))
    script = 'control_pinn/generalizacao_frequencia_fno/avaliar_frequencia.py'
    report = f"""# Generalização modal da FNO na difusão magnética de Brauer

A FNO congelada de [`last.pt`](../../{checkpoint}) foi avaliada em malha fechada com seu próprio estado simulado e com os adaptadores do [avaliador Brauer](../../{source}). O replay do IPOPT e da FNO usa a mesma planta FEM P1 de {n_el} elementos, horizonte de 2 s, passo de 0,02 s e custo completo com termo terminal. O IPOPT é uma referência numérica local.

Para cada m de {m_min} a {m_max}, foram usados os mesmos {settings['n_base']} pares-base inéditos do amostrador ID, com seed {settings['base_seed']}. A acrescenta o modo ao potencial inicial e B à referência, com amplitude normalizada de {number(settings['amplitude'])}. A média conjunta dá peso igual aos gaps individuais definidos dos dois grupos. Os ICs pontuais de 95% são percentis de {settings['resamples']} reamostragens, com seed {settings['bootstrap_seed']} e A/B do mesmo ID mantidos juntos no bootstrap conjunto.

## Resultados

{plot_links}

{chr(10).join(table)}

{conditional} A [auditoria](auditoria_gaps_negativos.json) registrou {len(audits)} diferenças de custo negativas. Para diferenças abaixo de −1e-8 com gap inferior a −0,01% ou indefinido, a auditoria repete o solver com partida Riccati e com partida pela trajetória da FNO. A tabela preserva os gaps originais.

{trends}

Um acréscimo de amplitude fixa no potencial gera amplitude de campo contínuo proporcional a m, de {number(factor*m_min)} T em m={m_min} até {number(factor*m_max)} T em m={m_max}. No FEM, o campo da perturbação é a derivada por elemento da interpolação P1. Na malha usada, uma onda ocupa de {number(2*n_el/m_min)} a {number(2*n_el/m_max)} elementos na faixa testada. Os resultados combinam frequência, aumento da amplitude do campo e resolução espacial. As médias descrevem esta malha e estes pares. Os ICs são pontuais por frequência. O índice físico m conta meias-ondas no domínio e os {settings['fno_spectral_modes']} modos espectrais são a quantidade de coeficientes retidos nas camadas da rede.

## Reprodução

Na raiz do repositório, usando o ambiente Python com NumPy, SciPy, PyTorch, Matplotlib e CasADi/IPOPT:

```bash
python {script} --m-max {m_max} --workers {settings['workers']}
```

[Configuração e hashes](configuracao.json) · [Pares e coeficientes](casos.json) · [CSV individual](casos_individuais.csv) · [Tabela agregada](agregado.csv)
"""
    (output / 'RELATORIO.md').write_text(report, encoding='utf-8')
