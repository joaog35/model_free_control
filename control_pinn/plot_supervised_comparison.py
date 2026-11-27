"""Render selected feedback comparisons from the completed MIONet experiment."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from magnetic_diffusion_feedback_nonlinear import load_checkpoint
from mionet_supervised import physical_field, rms


CASES = {
    85: 'Referência estática inédita · maior gap da MIONet',
    87: 'Referência estática inédita · gap mediano da MIONet',
    88: 'Referência congelada · maior gap absoluto da MIONet neste cenário',
    89: 'Referência congelada · maior gap relativo da DeepONet neste cenário',
    91: 'Referência temporal original · teste arquivado da DeepONet',
}


def plot_case(path, model, times, case_id, reference, trajectories, teacher_cost):
    teacher_z, teacher_u, _ = trajectories['IPOPT']
    fields = {name: physical_field(model, z) for name, (z, _, _) in trajectories.items()}
    reference_field = physical_field(model, reference)
    state_edges = np.r_[times[0], (times[:-1] + times[1:]) / 2, times[-1]]
    control_limit = max(abs(u).max() for _, u, _ in trajectories.values())
    field_limit = max(abs(v).max() for v in [*fields.values(), reference_field])
    error_limit = max(abs(u - teacher_u).max() for _, u, _ in trajectories.values())
    fig, axes = plt.subplots(len(trajectories), 3, figsize=(13, 2.6 * len(trajectories)),
                             layout='constrained', sharex=True, sharey=True)
    error_axes = []

    def panel(ax, values, edges, limit, title):
        ax.set_title(title, fontsize=11)
        return ax.pcolormesh(edges, model.x, values.T, cmap='RdBu_r',
                             vmin=-max(limit, 1e-12), vmax=max(limit, 1e-12))

    for i, (name, (_, u, cost)) in enumerate(trajectories.items()):
        gap = cost - teacher_cost
        relative = 100 * gap / max(abs(teacher_cost), 1e-10)
        delta = u - teacher_u
        control = panel(axes[i, 0], u, times, control_limit, f'{name} · custo {cost:.5f}')
        field = panel(axes[i, 2], fields[name], state_edges, field_limit,
                      f'Campo {name}\nRMSE vs. IPOPT {1000 * rms(fields[name] - fields["IPOPT"]):.3f} mT')
        if name == 'IPOPT':
            panel(axes[i, 1], reference_field, state_edges, field_limit, 'Campo de referência')
        else:
            error_axes.append(axes[i, 1])
            error = panel(axes[i, 1], delta, times, error_limit,
                          f'ΔJ {gap:+.5f} ({relative:+.2f}%)\nRMSE de u {rms(delta):.4f}')
        axes[i, 0].set_ylabel('Posição (m)')
    for ax in axes[-1]:
        ax.set_xlabel('Tempo (s)')
    fig.colorbar(control, ax=list(axes[:, 0]), shrink=0.90, label='Controle normalizado')
    fig.colorbar(error, ax=error_axes, shrink=0.85, label='Erro de controle vs. IPOPT')
    fig.colorbar(field, ax=[axes[0, 1], *axes[:, 2]], shrink=0.90, label='Campo magnético (T)')
    fig.suptitle(f'Caso {case_id} · {CASES[case_id]}')
    fig.savefig(path, dpi=160)
    plt.close(fig)


@torch.no_grad()
def generate(root):
    metrics = json.loads((root / 'test_metrics.json').read_text())
    config = json.loads((root / 'config.json').read_text())
    legacy, plant, model, _ = load_checkpoint(config['evaluation']['deeponet_checkpoint'], 'cpu')
    output = root / 'comparacoes'
    output.mkdir(exist_ok=True)
    with np.load(root / 'dataset.npz') as data, np.load(root / 'test_rollouts.npz') as rollouts:
        for case_id in CASES:
            rows = [row for row in metrics['cases'] if row['case_id'] == case_id]
            split = rows[0]['split']
            index = np.flatnonzero(data[f'{split}_ids'] == case_id).item()
            teacher_z = data[f'{split}_states'][index]
            teacher_u = data[f'{split}_controls'][index]
            reference = data[f'{split}_references'][index]
            teacher_cost = float(data[f'{split}_costs'][index])
            trajectories = {'IPOPT': (teacher_z, teacher_u, teacher_cost)}
            model.reference_states = reference
            for row in rows:
                name = row['policy']
                if name == 'MIONet':
                    z, u = (rollouts[f'{case_id}_{key}'] for key in ('states', 'controls'))
                else:
                    initial = torch.as_tensor(teacher_z[:1], dtype=plant.mass.dtype)
                    z, u = (values[0].numpy() for values in legacy.feedback(plant, initial))
                replay = model.replay(u, teacher_z[0])
                np.testing.assert_allclose(replay['X'], z, rtol=1e-8, atol=1e-9)
                np.testing.assert_allclose(replay['J'], row['cost'], rtol=1e-8)
                trajectories[name] = (z, u, row['cost'])
            plot_case(output / f'caso_{case_id}.png', model, data['times'], case_id,
                      reference, trajectories, teacher_cost)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results_mionet_supervised_full'))
    generate(parser.parse_args().output)
