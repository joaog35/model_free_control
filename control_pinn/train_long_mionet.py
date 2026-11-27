"""Prepare horizon-specific IPOPT labels and tune the short-horizon weights."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch

from mionet_supervised import (
    dataset_signature, load_controller, make_plant, split_tensors, train, validate,
)
from nonlinear_magnetic_model import solve_nonlinear_ipopt
from operator_config import write_json
from operator_data import save_npz


def label(job):
    config, split, identifier, initial, reference = job
    model = make_plant(config)
    model.reference_states = np.repeat(reference[None], model.config.n_steps + 1, axis=0)
    result = solve_nonlinear_ipopt(model, initial)
    return split, identifier, result['X'], model.reference_states, result['U'], result['J'], result['max_dynamics_residual']


def prepare(source, output, horizon, workers):
    config = json.loads((source / 'config.json').read_text())
    config['problem']['T'] = horizon
    config['dataset'].update(train_cases=32, validation_cases=8, test_cases=3)
    config['training'].update(epochs=300, validate_every=5, pretrain_learning_rate=0.0002,
                              cases_per_batch=8, snapshots_per_case_epoch=128, edge_snapshots=16)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'long_config.json', config)
    if (output / 'dataset.npz').exists():
        return
    data = {'signature': np.array(dataset_signature(config)), 'times': make_plant(config).t}
    rng = np.random.default_rng(39)
    jobs = []
    with np.load(source / 'dataset.npz') as short:
        for split in ('train', 'validation'):
            n = config['dataset'][split + '_cases']
            indices = rng.choice(len(short[f'{split}_ids']), n, replace=False)
            jobs += [(config, split, i, z[0], r[0]) for i, z, r in zip(
                short[f'{split}_ids'][indices], short[f'{split}_states'][indices],
                short[f'{split}_references'][indices])]
    rows = {split: [] for split in ('train', 'validation')}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork')) as pool:
        for split, i, z, r, u, cost, residual in pool.map(label, jobs):
            rows[split].append((i, z, r, u, cost, residual))
            print(f'T={horizon:g} {split} case {i}: J={cost:.6g}, residual={residual:.3g}', flush=True)
    for split, cases in rows.items():
        for key, column in zip(('ids', 'states', 'references', 'controls', 'costs', 'residuals'), zip(*cases)):
            data[f'{split}_{key}'] = np.array(column)
    save_npz(output / 'dataset.npz', **data)


def refine(output, device):
    """Optimize tracking and effort on short differentiable feedback rollouts."""
    net, plant, _, checkpoint = load_controller(output / 'best.pt', device)
    with np.load(output / 'dataset.npz') as data:
        states, refs, controls, _ = split_tensors(net, data, 'train')
        validation = split_tensors(net, data, 'validation')
    destination = output / 'refined'
    destination.mkdir(exist_ok=True)
    torch.manual_seed(51)
    rng = np.random.default_rng(51)
    optimizer = torch.optim.Adam(net.parameters(), lr=6e-5)
    epochs, length = 240, 24
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=2e-6)
    count = plant.problem.n_steps
    middle_count = count - 2 * length
    history, best = [], None

    def segment(start):
        z = states[:, start]
        r = refs[:, 0]
        encoded = net.encode('reference', r)
        positions = net.trunk_grid(net.times[start:start + length])
        total = z.new_zeros(len(z))
        for k, matrix in enumerate(positions, start):
            u = net.bound(net.bias + (net.encode('state', z) * encoded) @ matrix.T)
            error = z - r
            total = total + plant.weights[k] * ((error @ plant.Q * error).sum(-1)
                                                + (u @ plant.R * u).sum(-1))
            z = plant.step(z, u, k)
        if start + length == count:
            error = z - r
            total = total + plant.terminal_multiplier * (error @ plant.Q * error).sum(-1)
        return total.mean()

    for epoch in range(epochs + 1):
        objective = None
        if epoch:
            net.train()
            middle = int(rng.integers(length, count - 2 * length + 1))
            indices = torch.cat([torch.arange(start, start + length, device=net.times.device)
                                 for start in (0, middle, count - length)])
            mse = (net.snapshots(states[:, indices], refs[:, 0], net.times[indices])
                   - controls[:, indices]).square().mean()
            loss = (segment(0) + segment(middle) * (middle_count / length)
                    + segment(count - length) + mse)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            objective = float(loss.detach())
        if epoch % 5 == 0:
            net.eval()
            row = dict(epoch=epoch, objective=objective, **validate(net, plant, validation, 1.0))
            history.append(row)
            if best is None or row['validation_cost'] < best['validation_cost']:
                best = row
                torch.save(dict(checkpoint, state_dict=net.state_dict(), metrics=row),
                           destination / 'best.pt')
            torch.save(dict(checkpoint, state_dict=net.state_dict(), metrics=row),
                       destination / 'last.pt')
            write_json(destination / 'training_metrics.json',
                       dict(device=str(net.bias.device), epochs=epochs, segment_steps=length,
                            history=history, selected=best))
            print(json.dumps(row), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'train', 'refine'))
    parser.add_argument('--source', type=Path, default=Path('results_mionet_supervised_full'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--horizon', type=float)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.source, args.output, args.horizon, args.workers)
    elif args.command == 'refine':
        refine(args.output, args.device)
    else:
        if not (args.output / 'dataset.npz').exists():
            parser.error('Run prepare for this output directory before training')
        config = json.loads((args.output / 'long_config.json').read_text())
        train(config, args.output, args.device, initial_checkpoint=args.source / 'best.pt')
