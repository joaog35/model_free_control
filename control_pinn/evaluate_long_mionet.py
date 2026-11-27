"""Evaluate a frozen static-reference controller beyond its training horizon."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from mionet_supervised import case_metrics, load_controller, make_plant, plot_maps
from nonlinear_magnetic_model import solve_nonlinear_ipopt
from operator_config import write_json
from operator_data import save_npz


def evaluate(checkpoint, source, output, horizons, ids, device, teachers=None):
    net, _, _, saved = load_controller(checkpoint, device)
    config = saved['config']
    records = []
    output.mkdir(parents=True, exist_ok=True)
    with np.load(source / 'dataset.npz') as data:
        profiles = {int(i): (z[0], r[0]) for i, z, r in zip(
            data['test_ids'], data['test_states'], data['test_references'])}
    base = make_plant(config).config
    for horizon in horizons:
        model = make_plant(config, replace(base, T=horizon))
        cached = {}
        if teachers is not None:
            with np.load(teachers / f'T{horizon:g}_rollouts.npz') as data:
                np.testing.assert_array_equal(data['times'], model.t)
                cached = {key: data[key] for key in data.files}
        case_data = {}
        for case_id in ids:
            initial, ref = profiles[case_id]
            model.reference_states = np.repeat(ref[None], model.config.n_steps + 1, axis=0)
            if cached:
                np.testing.assert_array_equal(cached[f'{case_id}_reference'], model.reference_states)
                teacher = model.result(cached[f'{case_id}_teacher_states'],
                                       cached[f'{case_id}_teacher_controls'])
            else:
                teacher = solve_nonlinear_ipopt(model, initial)
            case_data[f'{case_id}_teacher_states'] = teacher['X']
            case_data[f'{case_id}_teacher_controls'] = teacher['U']
            case_data[f'{case_id}_reference'] = model.reference_states
            for mode in ('absolute', 'rescaled'):
                if horizon == base.T and mode == 'rescaled':
                    continue
                clock = model.t[:-1] if mode == 'absolute' else model.t[:-1] * base.T / horizon
                states, actions = [initial], []
                with torch.no_grad():
                    features = net.encode('reference', net.tensor(ref))
                    trunk = net.trunk_grid(net.tensor(clock))
                    for k, matrix in enumerate(trunk):
                        state = net.encode('state', net.tensor(states[-1]))
                        action = net.bound(net.bias + (state * features) @ matrix.T).cpu().numpy()
                        if not np.isfinite(action).all():
                            break
                        actions.append(action)
                        states.append(model.transition(states[-1], action, k))
                        if not np.isfinite(states[-1]).all():
                            break
                z, u = np.array(states), np.array(actions)
                cost = model.result(z, u)['J'] if len(u) == len(clock) else float('nan')
                row = case_metrics(model, z, u, model.reference_states, teacher['X'],
                                   teacher['U'], cost, teacher['J'], 1e-10)
                row.update(horizon=horizon, case_id=case_id, clock=mode,
                           teacher_residual=teacher['max_dynamics_residual'])
                records.append(row)
                print(json.dumps(row), flush=True)
                if row['numerical_failure']:
                    continue
                case_data[f'{case_id}_{mode}_states'] = z
                case_data[f'{case_id}_{mode}_controls'] = u
                title = (f'T={horizon:g} s · Caso {case_id} · {mode}\n'
                         f'Custo MIONet {cost:.5f} | IPOPT {teacher["J"]:.5f} | '
                         f'ΔJ {row["cost_gap"]:+.5f} ({row["relative_cost_gap"]:+.2%})')
                plot_maps(output / f'T{horizon:g}_{case_id}_{mode}.png', model, title,
                          (teacher['X'], teacher['U'], z, u, model.reference_states))
            write_json(output / 'metrics.json', dict(checkpoint=str(checkpoint), cases=records))
        save_npz(output / f'T{horizon:g}_rollouts.npz', times=model.t, **case_data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('results_mionet_supervised_full'))
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--teachers', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--horizons', nargs='+', type=float, default=[10, 15])
    parser.add_argument('--cases', type=int, nargs='+', default=[76, 85, 87])
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    evaluate(args.checkpoint or args.source / 'best.pt', args.source, args.output,
             args.horizons, args.cases, args.device, args.teachers)
