"""Compare the original, time-rescaled, and tuned policies using saved rollouts."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mionet_supervised import make_plant, physical_field


def plot(root, horizons):
    fig, axes = plt.subplots(len(horizons), 2, squeeze=False, figsize=(11, 3 * len(horizons)),
                             layout='constrained')
    case_id = 85
    for (cost_axis, error_axis), horizon in zip(axes, horizons):
        tuned = root / f'results_mionet_extended_{horizon}'
        frozen = root / ('results_mionet_extended_frozen_20' if horizon == 20
                         else 'results_mionet_extended_frozen')
        model = make_plant(json.loads((tuned / 'config.json').read_text()))
        with np.load(frozen / f'T{horizon}_rollouts.npz') as before, np.load(
                tuned / 'refined' / 'evaluation' / f'T{horizon}_rollouts.npz') as after:
            reference = before[f'{case_id}_reference']
            model.reference_states = reference
            times = before['times']
            for label, source, variant, line in [
                ('IPOPT', before, 'teacher', '--'),
                ('Checkpoint de 2 s com tempo reescalado', before, 'rescaled', '-'),
                ('MIONet refinada em malha fechada', after, 'absolute', '-'),
            ]:
                z = source[f'{case_id}_{variant}_states']
                u = source[f'{case_id}_{variant}_controls']
                result = model.result(z, u)
                field_error = 1000 * np.sqrt(np.mean(physical_field(model, z - reference)**2, axis=1))
                cost_axis.plot(times, result['cumulative_cost'], line, label=label)
                error_axis.plot(times, field_error, line, label=label)
            for axis in (cost_axis, error_axis):
                axis.set(xlabel='Tempo (s)')
                axis.grid(alpha=.25)
            cost_axis.set(title=f'{horizon} s · custo acumulado', ylabel='J')
            error_axis.set(title=f'{horizon} s · erro de rastreamento do campo', ylabel='RMS (mT)')
            error_axis.set_yscale('log')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Caso 85 · Referência estática inédita')
    fig.savefig(root / 'results_mionet_extended_frozen' / 'comparacao_caso_85.png', dpi=160)
    plt.close(fig)


def plot_validation(root, horizons):
    fig, axes = plt.subplots(1, len(horizons), figsize=(4.2 * len(horizons), 4),
                             squeeze=False, layout='constrained')
    for ax, horizon in zip(axes[0], horizons):
        tuned = root / f'results_mionet_extended_{horizon}'
        for path, label in ((tuned, 'MSE'), (tuned / 'refined', 'Refinamento')):
            report = json.loads((path / 'training_metrics.json').read_text())
            history = report['history']
            ax.plot([r['epoch'] for r in history], [r['validation_cost'] for r in history], label=label)
            selected = report['selected']
            ax.scatter(selected['epoch'], selected['validation_cost'], s=20)
        ax.axhline(history[0]['teacher_cost'], color='grey', linestyle='--', label='IPOPT')
        ax.set(title=f'T = {horizon} s', xlabel='Época da fase', ylabel='Custo de validação em malha fechada',
               yscale='log')
        ax.legend(fontsize=8)
    fig.savefig(root / 'results_mionet_extended_frozen' / 'validacao.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--horizons', nargs='+', type=int, default=[10, 15, 20])
    horizons = parser.parse_args().horizons
    plot(Path('.'), horizons)
    plot_validation(Path('.'), horizons)
