"""Calcula métricas FEM, gera figuras e consolida o relatório."""
from avaliar import Benchmark, FLOOR, ROOT, SOURCE, dump, load_controller
import csv
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, SymLogNorm
from matplotlib.patches import Rectangle
import numpy as np
from scipy.interpolate import PchipInterpolator
import torch

FIG = ROOT / 'figuras'
DATA = ROOT / 'dados'
METHODS = ('IPOPT', 'OCP-PINN', 'MIONet', 'Sem controle')
COLORS = dict(zip(METHODS, ('#1b476a', '#c65522', '#13796d', '#777777')))
GROUPS = ('ID', 'amplitude', 'frequencia')


def save(fig, name):
    for suffix in ('png', 'pdf'):
        fig.savefig(FIG / f'{name}.{suffix}', dpi=220, bbox_inches='tight')
    plt.close(fig)


def csv_save(name, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with (ROOT / f'{name}.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def rms_z(model, value):
    return np.sqrt(np.maximum(0, np.einsum('...i,ij,...j->...', value, model.mass, value)
                              / model.config.length))


def rms_cell(value):
    return np.sqrt(np.mean(value**2, axis=-1))


def trap_mean(value):
    return ((value[1:] + value[:-1]) / 2).mean()


def metrics(model, case, method):
    stem = DATA / f'{case["case"]}_{method.replace(" ", "_")}'
    marker = stem.with_suffix('.json')
    status = (json.loads(marker.read_text()) if marker.exists() else
              dict(valid=False, status='ausente'))
    row = {**status, 'case': case['case'], 'method': method, 'group': case['group'],
           'modified': case.get('modified'), 'A': case.get('A'), 'C': case.get('C')}
    row.pop('signature', None)
    if not row['valid']:
        return row, None
    with np.load(stem.with_suffix('.npz')) as cached:
        raw = dict(cached)
    ez = rms_z(model, raw['X'] - case['ref'])
    eb = rms_cell(raw['magnetic_field'] - raw['reference_magnetic_field'])
    u = rms_cell(raw['U'])
    np.testing.assert_allclose(raw['cumulative_cost'][-1], row['J'], rtol=1e-12)
    row.update(z_rmse=np.sqrt(trap_mean(ez**2)), B_rmse_T=np.sqrt(trap_mean(eb**2)),
               z_terminal=ez[-1], B_terminal_T=eb[-1], u_rms=np.sqrt(np.mean(u**2)),
               effort_u2_s=model.config.dt*np.sum(u**2), u_peak=abs(raw['U']).max())
    if 'pinn_prediction' in raw:
        error = raw['pinn_prediction'] - raw['X']
        dp = rms_z(model, error)
        db = rms_cell(-model.config.potential_scale*(error @ model.difference.T)/model.h)
        row.update(prediction_replay_z_rms=np.sqrt(trap_mean(dp**2)),
                   prediction_replay_z_max_t=dp.max(),
                   prediction_replay_B_rms_T=np.sqrt(trap_mean(db**2)))
    return row, {**raw, 'ez': ez, 'eb': eb, 'u': u}


def symmetric(arrays):
    return max(1e-12, max(float(abs(a).max()) for a in arrays))


def smooth_field(model, field):
    """Interpolate cell-center samples for display with constant edge extensions."""
    x = np.linspace(model.x[0], model.x[-1], 8 * model.m + 1)
    sample_x = np.r_[model.x[0], model.x_control, model.x[-1]]
    samples = np.concatenate((field[..., :1], field, field[..., -1:]), axis=-1)
    return x, PchipInterpolator(sample_x, samples, axis=-1)(x)


def plot_maps(model, panels, t, label, name, smooth=False, control_errors=()):
    limit = symmetric([a for _, a in panels])
    fig = plt.figure(figsize=(2.7*len(panels)+.8, 7.1 if control_errors else 3.55),
                     layout='constrained')
    rows = fig.subfigures(2, 1) if control_errors else (fig,)
    axes = rows[0].subplots(1, len(panels), sharex=True, sharey=True, squeeze=False)
    for ax, (title, array) in zip(axes[0], panels):
        x, values = smooth_field(model, array) if smooth else (model.x, array)
        mesh = ax.pcolormesh(x, t, values, cmap='RdBu_r', vmin=-limit, vmax=limit,
                             shading='gouraud' if smooth else 'auto', rasterized=True)
        ax.set(title=title, xlabel='x [m]')
    axes[0, 0].set_ylabel('t [s]')
    rows[0].colorbar(mesh, ax=axes, label=label)
    if control_errors:
        errors = rows[1].subplots(1, len(control_errors), sharex=True, sharey=True, squeeze=False)[0]
        error_limit = symmetric([array for _, array in control_errors])
        norm = SymLogNorm(linthresh=0.01*error_limit, vmin=0, vmax=error_limit)
        for ax, (title, array) in zip(errors, control_errors):
            mesh = ax.pcolormesh(model.x, model.t, array, cmap='magma', norm=norm,
                                 shading='flat', rasterized=True)
            ax.set(title=title, xlabel='x [m]')
        errors[0].set_ylabel('t [s]')
        rows[1].colorbar(mesh, ax=errors, label='Erro absoluto |u − u_IPOPT| [1]')
    save(fig, name)
    return limit


def case_field_figure(model, case, series, smooth=False, control_error=False):
    t = model.t
    ref = -model.config.potential_scale * (model.difference @ case['ref']) / model.h
    panels = [(method, v['magnetic_field']) for method, v in series.items()]
    panels.append(('Referência estática', np.tile(ref, (len(t), 1))))
    errors = []
    if control_error and 'IPOPT' in series:
        baseline = series['IPOPT']['U']
        labels = (('MIONet', 'Erro MIONet'), ('OCP-PINN', 'Erro OCP-PINN'),
                  ('Sem controle', 'Erro sem controle'))
        errors = [(title, np.abs(series[method]['U'] - baseline))
                  for method, title in labels if method in series]
    plot_times = t if smooth else np.r_[t[0], (t[1:]+t[:-1])/2, t[-1]]
    plot_maps(model, panels, plot_times, 'Bᵧ [T]', f'{case["case"]}_campo',
              smooth=smooth, control_errors=errors)


def case_figures(model, case, series, smooth=False, control_error=False):
    t, x = model.t, model.x
    name = case['case']
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), layout='constrained')
    for profile, label in [(case['z0'], 'Inicial'), (case['ref'], 'Referência estática')]:
        z = np.r_[0., profile, 0.]
        axes[0].plot(x, z, label=label)
        field = -model.config.potential_scale*np.diff(z)/model.h
        if smooth:
            axes[1].plot(*smooth_field(model, field), label=label)
        else:
            axes[1].stairs(field, x, label=label)
    for ax, ylabel in zip(axes, ('Potencial normalizado z [1]', 'Campo Bᵧ [T]')):
        ax.set(xlabel='x [m]', ylabel=ylabel)
        ax.legend()
        ax.grid(alpha=.25)
    save(fig, f'{name}_perfis')

    case_field_figure(model, case, series, smooth=smooth, control_error=control_error)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout='constrained', sharex=True)
    for method, v in series.items():
        style = dict(color=COLORS[method], label=method)
        axes[0, 0].plot(t, v['ez'], **style)
        axes[0, 1].plot(t, v['eb'], **style)
        axes[1, 0].stairs(v['u'], t, **style)
        axes[1, 1].plot(t, v['cumulative_cost'], **style)
    for ax, ylabel in zip(axes.flat, ('Erro espacial de z [1]', 'Erro espacial de Bᵧ [T]',
                                     'Norma espacial de u [1]', 'Custo acumulado [1]')):
        ax.set(ylabel=ylabel, xlabel='t [s]')
        ax.grid(alpha=.25)
    axes[0, 0].legend(ncol=2, fontsize=8)
    save(fig, f'{name}_curvas')


def surfaces(model, series, key, name, smooth=False):
    control = key == 'U'
    panels = [(method, series[method][key]) for method in METHODS[:3] if method in series]
    ref = None if control else next(iter(series.values()))['reference_magnetic_field'][0]
    limit = symmetric([v for _, v in panels] + ([] if control else [ref]))
    norm = Normalize(-limit, limit)
    smooth = smooth and not control
    x = smooth_field(model, ref)[0] if smooth else np.repeat(model.x, 2)[1:-1]
    t = np.repeat(model.t, 2)[1:-1] if control else model.t
    xx, tt = np.meshgrid(x, t)
    fig = plt.figure(figsize=(13.5, 4.3))
    grid = fig.add_gridspec(1, len(panels)+1, width_ratios=[1]*len(panels)+[.055],
                            left=.02, right=.92, top=.91, bottom=.08, wspace=.23)
    axes = []
    for i, (method, data) in enumerate(panels, 1):
        ax = fig.add_subplot(grid[0, i-1], projection='3d')
        axes.append(ax)
        zz = smooth_field(model, data)[1] if smooth else np.repeat(data, 2, axis=1)
        if control:
            zz = np.repeat(zz, 2, axis=0)
        ax.plot_surface(xx, tt, zz, rstride=1, cstride=1, cmap='RdBu_r', norm=norm,
                        linewidth=0, shade=False, rasterized=True)
        if ref is not None:
            ref_line = smooth_field(model, ref)[1] if smooth else np.repeat(ref, 2)
            ref_grid = np.broadcast_to(ref_line, xx.shape)
            ax.plot_wireframe(xx, tt, ref_grid, rstride=20, cstride=24 if smooth else 6, color='#222222',
                              linewidth=.55, alpha=.8, label='Referência')
        ax.view_init(elev=28, azim=-57)
        ax.set(xlim=(0, model.config.length), ylim=(0, model.config.T), zlim=(-limit, limit),
               xlabel='x [m]', ylabel='t [s]', title=method,
               xticks=[0, .025, .05, .075, .1], yticks=[0, .5, 1, 1.5, 2],
               zticks=np.linspace(-limit, limit, 5))
        ax.tick_params(labelsize=8, pad=1)
        ax.zaxis.set_major_formatter('{x:.3f}' if not control else '{x:.2f}')
    if ref is not None:
        axes[0].legend(loc='upper left', fontsize=7)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='RdBu_r'), cax=fig.add_subplot(grid[0, -1]),
                 label='u [1]' if control else 'Bᵧ [T]')
    save(fig, name)


def generalization_figures(gaps, sampling):
    fig, ax = plt.subplots(figsize=(7.7, 4.4), layout='constrained')
    for group, color in zip(GROUPS, ('#1b476a', '#c65522', '#13796d')):
        values = np.sort([r['gap_pct'] for r in gaps if r['group'] == group and r['gap_pct'] is not None])
        if len(values):
            ax.step(np.r_[values[0], values], np.arange(len(values)+1)/len(values),
                    where='post', label=f'{group} (n={len(values)})', color=color)
    ax.set_xscale('symlog', linthresh=10)
    ax.axvline(10, color='#555555', linestyle='--', linewidth=1, label='10%')
    ax.set(xlabel='Gap de custo [%] · escala logarítmica simétrica', ylabel='Fração acumulada')
    ax.grid(alpha=.25)
    ax.legend()
    save(fig, 'generalizacao_distribuicao')

    rows = [r for r in gaps if r['group'] == 'grade']
    a = np.unique([r['A'] for r in rows])
    c = np.unique([r['C'] for r in rows])
    matrix = np.full((len(c), len(a)), np.nan)
    fig, ax = plt.subplots(figsize=(7.8, 5.3), layout='constrained')
    for row in rows:
        if row['gap_pct'] is not None:
            matrix[np.searchsorted(c, row['C']), np.searchsorted(a, row['A'])] = row['gap_pct']
    finite = matrix[np.isfinite(matrix)]
    lo = min(0., float(finite.min())) if len(finite) else 0
    hi = max(10., float(finite.max())) if len(finite) else 10
    mesh = ax.pcolormesh(a, c, matrix, shading='nearest', cmap='viridis',
                         norm=SymLogNorm(linthresh=10, vmin=lo, vmax=hi), rasterized=True)
    for flag, marker, color, label in [('failed', 'x', '#e92357', 'Falha'),
                                       ('near_zero', 'o', '#111111', 'Custo IPOPT próximo de zero')]:
        selected = [r for r in rows if r[flag]]
        ax.scatter([r['A'] for r in selected], [r['C'] for r in selected], marker=marker,
                   color=color, label=f'{label} ({len(selected)})', zorder=4)
    (a0, a1), (c0, c1) = [next(term['amplitude'] for term in sampling[f'{family}_terms']
                            if term['spatial_modes'] == [1]) for family in ('initial', 'reference')]
    ax.add_patch(Rectangle((a0, c0), a1-a0, c1-c0, fill=False, lw=1.8, linestyle='--',
                           edgecolor='white', label='Faixas de treino do modo 1'))
    ax.set(xlabel='A em z₀ [1]', ylabel='C em r [1]')
    ax.legend(fontsize=8, facecolor='#dedede', framealpha=1)
    fig.colorbar(mesh, ax=ax, label='Gap [%] · escala logarítmica simétrica')
    save(fig, 'generalizacao_grade')


def comparison(case, rows):
    a, b = (rows[m] for m in ('IPOPT', 'MIONet'))
    failed = not (a['valid'] and b['valid'])
    near = not failed and a['J'] <= FLOOR
    delta = None if failed else b['J'] - a['J']
    return dict(**{key: case.get(key) for key in ('case', 'group', 'modified', 'A', 'C')},
                J_IPOPT=a.get('J'), J_MIONet=b.get('J'), failed=failed, near_zero=near,
                delta_J=delta, abs_delta_J=None if delta is None else abs(delta),
                gap_pct=None if failed or near else 100*delta/a['J'],
                status_IPOPT=a['status'], status_MIONet=b['status'])


def summarize(gaps):
    rows = []
    for group in (*GROUPS, 'grade'):
        selected = [r for r in gaps if r['group'] == group]
        valid = np.array([r['gap_pct'] for r in selected if r['gap_pct'] is not None])
        failures = sum(r['failed'] for r in selected)
        near = [r['abs_delta_J'] for r in selected if r['near_zero']]
        row = dict(group=group, n=len(selected), n_gap=len(valid), failures=failures,
                   failure_pct=100*failures/len(selected), n_near_zero=len(near),
                   near_zero_mean_abs_delta=float(np.mean(near)) if near else None)
        for key, fn in dict(mean=np.mean, median=np.median, p90=lambda a: np.percentile(a, 90),
                            within_10_pct=lambda a: 100*np.mean(a <= 10), minimum=np.min,
                            maximum=np.max).items():
            row[key] = float(fn(valid)) if len(valid) else None
        rows.append(row)
    return rows


def audit(model, cases, gaps):
    negative = [r for r in gaps if r['gap_pct'] is not None and r['gap_pct'] < 0]
    relevant = [r for r in negative if r['gap_pct'] < -.01 and r['abs_delta_J'] > 1e-8]
    restarts = []
    if relevant:
        benchmark = Benchmark(model)
        case_by_id = {case['case']: case for case in cases}
        for row in relevant:
            case = case_by_id[row['case']]
            model.reference_states[:] = case['ref']
            initial = np.array(case['z0'])
            with np.load(DATA / f'{row["case"]}_MIONet.npz') as cached:
                feasible = model.replay(cached['U'], initial)
            try:
                result, status = benchmark.solve(model, initial, feasible)
                restarts.append(dict(case=row['case'], original_J=row['J_IPOPT'],
                                     J_MIONet=row['J_MIONet'], restart_J=result['J'], **status))
            except RuntimeError as error:
                restarts.append(dict(case=row['case'], status='falha', error=str(error)))
    dump(ROOT / 'auditoria_gaps_negativos.json', dict(negative=negative, restarts=restarts))
    return len(negative), len(restarts)


def window_figures(model, case, series, smooth=False):
    ref_norm = rms_z(model, np.array(case['ref']))
    relative = series['IPOPT']['ez']/ref_norm
    indices = np.flatnonzero(np.maximum.accumulate(relative[::-1])[::-1] <= .05)
    cutoff = int(indices[0]) if len(indices) and len(model.t)-1-indices[0] >= 20 else None
    k = int(np.searchsorted(model.t, 2*model.config.T/3)) if cutoff is None else cutoff
    full, late = [plot_maps(model, [(method, series[method]['U'][start:]) for method in METHODS[:3]
                                    if method in series], model.t[start:], 'Controle normalizado u [1]',
                            f'caso_4_controle_{suffix}')
                  for suffix, start in [('completo', 0), ('janela', k)]]
    surfaces(model, series, 'U', 'caso_4_superficie_u')
    surfaces(model, series, 'magnetic_field', 'caso_4_superficie_B', smooth=smooth)
    rows = []
    for method, raw in series.items():
        z, b, u = raw['ez'][k:], raw['eb'][k:], raw['u'][k:]
        rows.append(dict(method=method, z_mean=trap_mean(z), z_max=z.max(),
                         relative_z_mean_pct=100*trap_mean(z)/ref_norm,
                         B_mean_T=trap_mean(b), B_max_T=b.max(),
                         u_rms=np.sqrt(np.mean(u**2)), u_peak=abs(raw['U'][k:]).max(),
                         u_rms_before_last_5=np.sqrt(np.mean(u[:-5]**2)),
                         u_rms_last_5=np.sqrt(np.mean(u[-5:]**2))))
    window = dict(cut_s=model.t[k], threshold=.05, min_intervals=20,
                  source='janela final' if cutoff is None else 'tolerância IPOPT',
                  first_persistent_crossing_s=float(model.t[indices[0]]) if len(indices) else None,
                  minimum_ipopt_relative_pct=100*float(relative.min()),
                  terminal_ipopt_relative_pct=100*float(relative[-1]),
                  full_color_limit=full, late_color_limit=late)
    csv_save('janela_caso_4', rows)
    dump(ROOT / 'criterio_janela_caso_4.json', window)
    return rows, window


def main():
    FIG.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    _, _, model, _ = load_controller(SOURCE / 'best.pt', 'cpu')
    settings = json.loads((ROOT / 'configuracao.json').read_text())
    cases = json.loads((ROOT / 'casos.json').read_text())
    results, all_rows, gaps, illustrative = {}, [], [], {}
    for case in cases:
        name = case['case']
        series, rows = {}, {}
        for method in METHODS:
            if method == 'OCP-PINN' and case['group'] != 'ilustrativo':
                continue
            row, raw = metrics(model, case, method)
            rows[method] = row
            all_rows.append(row)
            if raw is not None:
                series[method] = raw
        results[name] = rows
        gaps.append(comparison(case, rows))
        if case['group'] == 'ilustrativo':
            case_figures(model, case, series)
            illustrative[name] = series
    stats = summarize(gaps)
    csv_save('metricas_por_caso', all_rows)
    csv_save('gaps_por_caso', gaps)
    csv_save('estatisticas_generalizacao', stats)
    negatives = audit(model, cases, gaps)
    generalization_figures(gaps, settings['mionet']['sampling'])
    case4 = next(case for case in cases if case['case'] == 'caso_4')
    late, window = window_figures(model, case4, illustrative['caso_4'])
    from texto_relatorio import render
    render(settings, model, results, all_rows, gaps, stats, late, window, negatives)


if __name__ == '__main__':
    import sys
    from pathlib import Path

    if any(arg == "--results" or arg.startswith("--results=") for arg in sys.argv[1:]):
        sys.path.insert(0, str((Path(__file__).resolve().parent / '..').resolve()))
        from figuras_execucao import main as render_saved

        render_saved()
    else:
        main()
