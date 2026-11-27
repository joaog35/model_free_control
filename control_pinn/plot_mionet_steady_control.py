"""Show initial and persistent control with separate, shared color scales."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def generate(root, horizon, split_time, cases):
    evaluation = root / 'refined' / 'evaluation'
    config = json.loads((root / 'config.json').read_text())
    metrics = json.loads((evaluation / 'metrics.json').read_text())['cases']
    output = evaluation / 'controle_persistente'
    output.mkdir(exist_ok=True)
    with np.load(evaluation / f'T{horizon:g}_rollouts.npz') as data:
        times = data['times']
        split = int(np.searchsorted(times, split_time))
        if not 0 < split < len(times) - 1:
            raise ValueError('Split time must leave at least one action in each window')
        for case in cases:
            row = next(r for r in metrics if r['case_id'] == case)
            teacher = data[f'{case}_teacher_controls']
            policy = data[f'{case}_absolute_controls']
            x = np.linspace(0, config['problem'].get('length', 0.1), teacher.shape[1] + 1)
            fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), layout='constrained', sharey=True)
            for col, (start, end, label) in enumerate([
                (0, split, 'Transiente inicial'), (split, len(times) - 1, 'Controle persistente')
            ]):
                limit = max(abs(u[start:end]).max() for u in (teacher, policy))
                for i, (name, u) in enumerate((('IPOPT', teacher), ('MIONet', policy))):
                    ax = axes[i, col]
                    image = ax.pcolormesh(times[start:end+1], x, u[start:end].T,
                                          cmap='RdBu_r', vmin=-limit, vmax=limit)
                    ax.set_title(f'{name} · {label}')
                    if not col:
                        ax.set_ylabel('Posição (m)')
                    if i:
                        ax.set_xlabel('Tempo (s)')
                fig.colorbar(image, ax=axes[:, col], label='Controle normalizado')
            fig.suptitle(f'Caso {case} · T = {horizon:g} s · Referência estática inédita\n'
                         f'Custo IPOPT {row["teacher_cost"]:.5f} · MIONet {row["cost"]:.5f} '
                         f'({row["relative_cost_gap"]:+.2%})')
            fig.savefig(output / f'caso_{case}.png', dpi=160)
            plt.close(fig)
            plot_regime(output / f'caso_{case}_regime.png', case, times, x, split,
                        teacher, policy)


def plot_regime(path, case, times, x, start, teacher, policy):
    # Include zero on the shared scale, using the full palette for the signed range.
    low = min(0., teacher[start:].min(), policy[start:].min())
    high = max(0., teacher[start:].max(), policy[start:].max())
    sample = min(np.searchsorted(times, max(times[start], times[-1] / 2), side='right') - 1,
                 len(teacher) - 1)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout='constrained', sharey=True,
                             gridspec_kw={'width_ratios': [1, 1, .85]})
    for ax, u, name, color in zip(axes[:2], (teacher, policy), ('IPOPT', 'MIONet'),
                                  ('#0072b2', '#d55e00')):
        mesh = ax.pcolormesh(times[start:], x, u[start:].T, cmap='viridis', vmin=low, vmax=high)
        ax.axvline(times[sample], color='white', linestyle='--', linewidth=1)
        ax.set(title=name, xlabel='Tempo (s)')
        axes[2].stairs(u[sample], x, orientation='horizontal', baseline=None,
                       label=name, color=color, linewidth=2)
    axes[0].set_ylabel('Posição (m)')
    axes[2].axvline(0, color='black', linestyle=':', linewidth=1)
    axes[2].set(title=f'Perfil em {times[sample]:g} s', xlabel='Controle normalizado')
    axes[2].grid(alpha=.25)
    axes[2].legend()
    fig.colorbar(mesh, ax=list(axes[:2]), label='Controle normalizado')
    fig.suptitle(f'Caso {case} · controle persistente a partir de {times[start]:g} s')
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results_mionet_extended_20'))
    parser.add_argument('--horizon', type=float, default=20)
    parser.add_argument('--split-time', type=float, default=2)
    parser.add_argument('--cases', type=int, nargs='+', default=[76, 85, 87])
    args = parser.parse_args()
    generate(args.root, args.horizon, args.split_time, args.cases)
