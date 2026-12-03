"""Regenera figuras usando somente os resultados salvos."""
import argparse
from pathlib import Path

import numpy as np

from execucao import execution_dir, read


def render(results, output, settings, metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    formats = settings.get('formats', ['png', 'pdf'])
    if not formats or any(fmt not in ('png', 'pdf', 'svg') for fmt in formats):
        raise ValueError('plots.formats deve listar png, pdf ou svg')
    entries = {}
    for path in sorted(results.glob('*.npz')):
        with np.load(path, allow_pickle=False) as archive:
            entries[path.stem] = dict(archive)

    def save(fig, name):
        fig.tight_layout()
        for fmt in formats:
            fig.savefig(output / f'{name}.{fmt}', dpi=settings.get('dpi', 160))
        plt.close(fig)

    def label(method):
        row = metrics[method]
        criterion = r'$J_1$' if row.get('gamma', 1.) == 1 else r'$J_\gamma$'
        return f"{method} · {criterion} total = {row['J']:.6g}"

    def maps(name, panels, units):
        limit = max(float(np.max(np.abs(values))) for _, _, _, values in panels) or 1.
        fig, axes = plt.subplots(1, len(panels), figsize=(4.7*len(panels), 3.7),
                                 squeeze=False, layout='constrained')
        for ax, (title, x, t, values) in zip(axes[0], panels):
            mesh = ax.pcolormesh(x, t, values, shading='auto', cmap='RdBu_r',
                                 vmin=-limit, vmax=limit)
            ax.set(xlabel='x (m)', ylabel='t (s)', title=title)
        fig.colorbar(mesh, ax=list(axes[0]), label=units)
        for fmt in formats:
            fig.savefig(output / f'{name}.{fmt}', dpi=settings.get('dpi', 160))
        plt.close(fig)

    history_path = results / 'training_history.json'
    if history_path.exists():
        for index, (name, history) in enumerate(read(history_path).items()):
            if isinstance(history, list):
                rows = history
            elif 'riccati_gain_errors' in history:
                rows = [{'Erro de ganho': error} for error in history['riccati_gain_errors']]
            elif 'evaluations' in history:
                rows = history['evaluations']
            else:
                rows = history.get('history', [])
            if not rows:
                continue
            fig, ax = plt.subplots()
            for key in ('loss', 'validation_loss', 'validation_cost', 'cost', 'J',
                        'rollout_J_mean', 'mean_cost', 'Erro de ganho'):
                if key in rows[0]:
                    values = [float(row[key]) if row.get(key) is not None else np.nan for row in rows]
                    ax.plot(np.arange(len(values))+1, values, label=key)
            if ax.lines:
                ax.set(xlabel='Registro de treino', title=name)
                ax.legend(fontsize='small')
                save(fig, f'convergencia_{index:02}')
            else:
                plt.close(fig)
    if not entries:
        return

    if 'magnetic_field' in next(iter(entries.values())):
        control_key, control_units = ('U_physical', 'j (A/m²)') if settings.get('physical_control') else (
            'U', 'u normalizado')
        first = next(iter(entries.values()))
        benchmark = entries.get('ipopt')
        fields = [(label(name), row['x_field'], row['t'], row['magnetic_field'])
                  for name, row in entries.items()]
        fields.append(('Referência prescrita', first['x_field'], first['t'],
                       first['reference_magnetic_field']))
        maps('campo', fields, 'Bᵧ (T)')
        maps('erro_campo_referencia', [(label(name), row['x_field'], row['t'],
              row['magnetic_field_error']) for name, row in entries.items()], 'Erro (T)')
        if benchmark is not None:
            maps('erro_campo_ipopt', [(label(name), row['x_field'], row['t'],
                 row['magnetic_field']-benchmark['magnetic_field'])
                 for name, row in entries.items()], 'Erro vs. IPOPT (T)')
        maps('controle', [(label(name), row['x_control'], row['t'][:-1], row[control_key])
             for name, row in entries.items()], control_units)
        if benchmark is not None:
            maps('erro_controle_ipopt', [(label(name), row['x_control'], row['t'][:-1],
                 row[control_key] - benchmark[control_key]) for name, row in entries.items()],
                 f'Erro vs. IPOPT ({control_units})')
        window = settings.get('window', {})
        x = first['x_control']
        control_times = first['t'][:-1]
        t_bounds = window.get('time', [control_times[0], first['t'][-1]])
        x_bounds = window.get('space', [x[0], x[-1]])
        t_mask = (control_times >= t_bounds[0]) & (control_times <= t_bounds[1])
        x_mask = (x >= x_bounds[0]) & (x <= x_bounds[1])
        if not t_mask.any() or not x_mask.any():
            raise ValueError('plots.window precisa incluir uma célula espacial e um instante')
        maps('controle_janelado', [(label(name), x[x_mask], control_times[t_mask],
             row[control_key][np.ix_(t_mask, x_mask)]) for name, row in entries.items()], control_units)
        positions = window.get('positions', [window.get('position', x[len(x)//2])])
        if not positions:
            raise ValueError('plots.window.positions requer pelo menos uma posição')
        fig, axes = plt.subplots(len(positions), 1, squeeze=False, sharex=True)
        for ax, position in zip(axes[:, 0], positions):
            index = int(np.argmin(abs(x - float(position))))
            for name, row in entries.items():
                ax.step(row['t'][:-1], row[control_key][:, index], where='post', label=label(name))
            ax.set(ylabel=control_units, title=f'Controle em x = {x[index]:.4g} m')
            if 'time' in window:
                ax.set_xlim(window['time'])
        axes[-1, 0].set_xlabel('t (s)')
        axes[0, 0].legend(fontsize='small')
        save(fig, 'controle_series')
        if 'space' in window or 'instants' in window:
            instants = window.get('instants', [first['t'][len(first['t'])//2]])
            for index, instant in enumerate(instants):
                fig, ax = plt.subplots()
                k = int(np.argmin(abs(first['t'][:-1] - float(instant))))
                for name, row in entries.items():
                    ax.plot(x, row[control_key][k], label=label(name))
                ax.set(xlabel='x (m)', ylabel=control_units, title=f't = {first["t"][k]:.4g} s')
                if 'space' in window:
                    ax.set_xlim(window['space'])
                ax.legend(fontsize='small')
                save(fig, f'controle_corte_{index:02}')
    else:
        for name, key, units in [('estados', 'X', 'Estado'), ('controle', 'U', 'Controle'),
                                 ('erro', 'state_error', 'Erro')]:
            if key not in next(iter(entries.values())):
                continue
            first = next(iter(entries.values()))[key]
            components = 1 if first.ndim == 1 else first.shape[-1]
            fig, axes = plt.subplots(components, 1, squeeze=False, sharex=True)
            for method, row in entries.items():
                series = row[key].reshape(len(row[key]), components)
                for i, ax in enumerate(axes[:, 0]):
                    ax.plot(row['t'][:len(series)], series[:, i], label=label(method))
                    ax.set_ylabel(f'{units} {i+1}' if components > 1 else units)
            axes[-1, 0].set_xlabel('t (s)')
            axes[0, 0].legend(fontsize='small')
            save(fig, name)
    fig, ax = plt.subplots()
    for name, row in entries.items():
        ax.plot(row['t'], row['cumulative_cost'], label=label(name))
    ax.set(xlabel='t (s)', ylabel='Custo acumulado')
    ax.legend(fontsize='small')
    save(fig, 'custo_acumulado')


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--results', required=True, type=Path)
    cli.add_argument('--config', type=Path)
    cli.add_argument('--output-dir', required=True, type=Path)
    args = cli.parse_args(argv)
    settings = read(args.config) if args.config else read(args.results / 'config.json').get('plots', {})
    out = execution_dir(args.output_dir.resolve())
    render(args.results, out, settings, read(args.results / 'metrics.json'))
    print(out)


if __name__ == '__main__':
    main()
