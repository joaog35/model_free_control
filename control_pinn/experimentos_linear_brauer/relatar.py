"""Relatórios e gráficos a partir dos replays congelados."""
from protocolo import ROOT, pilot, dump, sha
from plantas import Plant, Benchmark, problem, reluctivity, NU0
from executar import stem_for
from avaliar import FLOOR
import relatorio as plots

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

METHODS = ('IPOPT', 'OCP-PINN', 'MIONet', 'Sem controle')
GROUPS = ('ID', 'amplitude', 'frequencia', 'grade')
TRAININGS = (
    ('Supervisão 2 s', 'treino_T2'),
    ('Supervisão 10 s', 'treino_T10'),
    ('Refinamento 10 s', 'treino_T10/refined'),
)


def fmt(value, precision=4):
    if value is None:
        return '—'
    return f'{value:.{precision}g}'.replace('.', ',')


def table(headers, rows):
    def line(cells):
        return '| ' + ' | '.join(str(cell).replace('|', r'\|') for cell in cells) + ' |'

    return '\n'.join([line(headers), line(['---'] * len(headers)), *map(line, rows)]) + '\n'


def figure(name, title, prefix='figuras'):
    return f'![{title}]({prefix}/{name}.png)\n\n[{title} em PDF]({prefix}/{name}.pdf)\n'


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def csv_save(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def num(row, key, scale=1.):
    value = row.get(key)
    return fmt(scale*value if value is not None else None)


def stage_training(root):
    output = []
    for label, stage in TRAININGS:
        path = root/stage
        record = read(path/'training_metrics.json')
        checkpoint = path/'best.pt'
        last = path/'last.pt'
        if not record or not checkpoint.exists():
            continue
        row = dict(record, label=label, directory=stage, best_sha256=sha(checkpoint),
                   last_sha256=sha(last) if last.exists() else None)
        output.append(row)
    dump(root/'identificacao_checkpoints.json', [
        {k: v for k, v in row.items() if k != 'history'} for row in output])
    if not output:
        return output
    fig, axes = plt.subplots(1, len(output), squeeze=False, figsize=(4*len(output), 3.25),
                             layout='constrained')
    for ax, row in zip(axes[0], output):
        valid = [entry for entry in row['history'] if entry.get('validation_cost') is not None]
        ax.semilogy([r['epoch'] for r in valid], [r['validation_cost'] for r in valid], label='Malha fechada')
        ax.semilogy([r['epoch'] for r in valid], [r['teacher_cost'] for r in valid], '--', label='IPOPT')
        ax.scatter(row['selected']['epoch'], row['selected']['validation_cost'],
                   s=20, color='#c65522', label='Selecionado')
        ax.set(title=row['label'], xlabel='Época', ylabel='Custo médio na validação')
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    plots.save(fig, 'selecao_checkpoint')
    return output


def summarize(gaps):
    rows = []
    scopes = [(g, '') for g in GROUPS] + [(g, family) for g in GROUPS[1:3]
                                         for family in ('initial', 'reference')]
    for group, family in scopes:
        selected = [r for r in gaps if r['group'] == group and (not family or r['modified'] == family)]
        valid = np.array([r['gap_pct'] for r in selected if r['gap_pct'] is not None])
        near = [r['abs_delta_J'] for r in selected if r['near_zero']]
        failures = sum(r['failed'] for r in selected)
        row = dict(group=group, modified=family, n=len(selected), n_gap=len(valid), failures=failures,
                   failure_pct=100*failures/len(selected), n_near_zero=len(near),
                   near_zero_mean_abs_delta=float(np.mean(near)) if near else None)
        ops = dict(mean=np.mean, median=np.median, p90=lambda v: np.percentile(v, 90),
                   within_10_pct=lambda v: 100*np.mean(v <= 10),
                   minimum=np.min, maximum=np.max)
        row.update({k: float(op(valid)) if len(valid) else None for k, op in ops.items()})
        rows.append(row)
    return rows


def audit(root, model, cases, gaps):
    negative = [r for r in gaps if r['gap_pct'] is not None and r['gap_pct'] < 0]
    relevant = [r for r in negative if r['gap_pct'] < -.01 and r['abs_delta_J'] > 1e-8]
    restarts = []
    if relevant:
        solver = Benchmark(model)
        by_id = {case['case']: case for case in cases}
        for row in relevant:
            ident = row['case']
            case = by_id[ident]
            model.reference_states[:] = case['ref']
            initial = np.array(case['z0'])
            try:
                with np.load(stem_for(root/'dados', ident, 'MIONet').with_suffix('.npz')) as data:
                    guess = model.replay(data['U'], initial)
                result, status = solver.solve(model, initial, guess)
                restarts.append(dict(case=ident, original_J=row['J_IPOPT'], J_MIONet=row['J_MIONet'],
                                     restart_J=result['J'], **status))
            except RuntimeError as error:
                restarts.append(dict(case=ident, status='falha', error=str(error)))
    dump(root/'auditoria_gaps_negativos.json', dict(negative=negative, restarts=restarts))
    return negative, restarts


def field_summary(rows):
    ranges = []
    for method in ('Todos', *METHODS):
        data = [r for r in rows if r['valid'] and (method == 'Todos' or r['method'] == method)]
        if not data:
            continue
        ranges.append(dict(method=method, n=len(data),
                           min_B_T=min(r['B_min_T'] for r in data), max_B_T=max(r['B_max_T'] for r in data),
                           min_abs_B_T=min(r['abs_B_min_T'] for r in data),
                           max_abs_B_T=max(r['abs_B_max_T'] for r in data),
                           min_nu=min(r['nu_min'] for r in data), max_nu=max(r['nu_max'] for r in data),
                           excursions_over_2T=sum(r['abs_B_max_T'] > 2 for r in data)))
        ranges[-1]['nu_ratio'] = ranges[-1]['max_nu']/ranges[-1]['min_nu']
    return ranges


def ablation(root, scale, material, cases):
    folder = root/'ablacao_T10'
    result = []
    if not folder.exists():
        return result
    model = Plant(problem(scale, 10), material)
    prior = plots.DATA
    plots.DATA = folder
    try:
        for case in cases[:4]:
            rows = [plots.metrics(model, case, label)[0]
                    for label in ('IPOPT', 'Supervisionada', 'Refinada')]
            benchmark = rows[0].get('J')
            for row in rows:
                row['gap_pct'] = 100*(row['J']/benchmark-1) if row['valid'] and benchmark and benchmark>FLOOR else None
            result += rows
    finally:
        plots.DATA = prior
    csv_save(folder/'metricas.csv', result)
    return result


def gather(material, protocol):
    root = ROOT/material
    events = read(root/'casos.json')
    if not events:
        return None
    scale = protocol['selected']['a_s']
    model = Plant(problem(scale), material)
    plots.ROOT, plots.DATA, plots.FIG = root, root/'dados', root/'figuras'
    plots.FIG.mkdir(exist_ok=True)
    cases, gaps, rows, windows = {}, [], [], []
    for case in events:
        by_method, series = {}, {}
        for method in METHODS:
            if method == 'OCP-PINN' and case['group'] != 'ilustrativo':
                continue
            row, raw = plots.metrics(model, case, method)
            if row['valid'] and 'evaluation_s' in row:
                row['replay_and_metrics_s'] = row['evaluation_s'] - row.get('inference_s', 0.)
            rows.append(row)
            by_method[method] = row
            if raw is not None:
                series[method] = raw
        cases[case['case']] = by_method
        gap = plots.comparison(case, by_method)
        gaps.append(gap)
        for row in by_method.values():
            benchmark = gap['J_IPOPT']
            row['gap_pct'] = (100*(row['J']/benchmark-1)
                              if row['valid'] and benchmark is not None and benchmark > FLOOR else None)
        if case['group'] == 'ilustrativo':
            plots.case_figures(model, case, series)
            if case['case'] == 'caso_4' and all(m in series for m in METHODS[:3]):
                windows, window = plots.window_figures(model, case, series)
                start = np.searchsorted(model.t, window['cut_s'])
                for row in windows:
                    row['u_min_spatial_rms'] = float(series[row['method']]['u'][start:].min())
                csv_save(root/'janela_caso_4.csv', windows)
    stats = summarize(gaps)
    negatives, restarts = audit(root, model, events, gaps)
    ranges = field_summary(rows)
    timing = []
    for method, key in [('IPOPT', 'guess_s'), ('IPOPT', 'solve_s'), ('IPOPT', 'evaluation_s'),
                        ('MIONet', 'inference_s'), ('MIONet', 'replay_and_metrics_s'),
                        ('MIONet', 'evaluation_s'), ('Sem controle', 'evaluation_s')]:
        values = [r[key] for r in rows if r['method'] == method and r['group'] in GROUPS[:3]
                  and r['valid'] and key in r]
        if values:
            timing.append(dict(method=method, operation=key, n=len(values),
                               median_s=float(np.median(values)), p90_s=float(np.percentile(values,90))))
    csv_save(root/'metricas_por_caso.csv', rows)
    csv_save(root/'gaps_por_caso.csv', gaps)
    csv_save(root/'estatisticas_generalizacao.csv', stats)
    csv_save(root/'faixas_campo.csv', ranges)
    csv_save(root/'tempos_generalizacao.csv', timing)
    plots.generalization_figures(gaps, protocol['sampling'])
    training = stage_training(root)
    return dict(root=root, material=material, model=model, cases=cases, rows=rows, gaps=gaps,
                stats=stats, ranges=ranges, timing=timing, windows=windows,
                window=window if windows else None, negatives=negatives, restarts=restarts,
                ablation=ablation(root, scale, material, events), training=training,
                sensitivity=read(root/'verificacao'/'sensibilidade.json', []),
                concordance=read(root/'verificacao'/'numpy_pytorch.json', []))


def constitutive(data):
    plots.FIG = ROOT/'figuras'
    plots.FIG.mkdir(exist_ok=True)
    ranges = {d['material']: d['ranges'][0] for d in data if d['ranges']}
    peak = max([1.65, *(r['max_abs_B_T'] for r in ranges.values())])
    b = np.linspace(0, peak*1.025, 650)
    fig, ax = plt.subplots(figsize=(8, 4.2), layout='constrained')
    colors = ('#1b476a', '#c65522')
    for material, color in zip(('linear', 'brauer'), colors):
        ax.semilogy(b, reluctivity(b, material), color=color, label=f'Curva {material}')
        if material in ranges:
            r = ranges[material]
            ax.axvline(r['max_abs_B_T'], color=color, linestyle='--', alpha=.75,
                       label=f'Pico simulado {material}')
    ax.axvspan(0, min(peak, .05), color='#666666', alpha=.15, label='0 a 0,05 T')
    ax.set(xlabel='|Bᵧ| [T]', ylabel='Relutividade ν [m/H]')
    ax.legend()
    ax.grid(alpha=.25)
    plots.save(fig, 'curvas_constitutivas')


def main():
    torch.set_num_threads(1)
    protocol = pilot()
    results = [summary for material in ('linear','brauer') if (summary := gather(material, protocol))]
    constitutive(results)
    from texto import individual, comparison
    for summary in results:
        individual(protocol, summary)
    if len(results) == 2:
        comparison(protocol, *results)


if __name__ == '__main__':
    import sys
    from pathlib import Path

    if any(arg == "--results" or arg.startswith("--results=") for arg in sys.argv[1:]):
        sys.path.insert(0, str((Path(__file__).resolve().parent / '..').resolve()))
        from figuras_execucao import main as render_saved

        render_saved()
    else:
        main()
