"""Fixed-reference affine-branch DeepONet, supervised by discrete tracking DP."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from deeponet_model import mlp, runtime
from magnetic_diffusion_numeric import (ProblemConfig, LinearMagneticModel, _result,
                                        solve_magnetic_riccati, solve_magnetic_ipopt)
from operator_config import sample_problem, write_json


class FeedbackDeepONet(nn.Module):
    def __init__(self, plant):
        super().__init__()
        self.trunk = mlp(2, [64, 64, 64], plant.n + 1, 'tanh')
        self.register_buffer('positions', torch.tensor(plant.x_control / plant.config.length))
        self.T = plant.config.T

    def forward(self, z, times):
        # One affine branch evaluation per state; one trunk query per control cell.
        branch = torch.cat((torch.ones_like(z[:, :1]), z), dim=1)
        x = self.positions.expand(len(z), -1)
        t = (times / self.T)[:, None].expand_as(x)
        tau = self.trunk(torch.stack((x, t), dim=-1))
        return torch.einsum('bi,bmi->bm', branch, tau)


class Teacher:
    def __init__(self, config):
        if config.action_limit is not None:
            raise ValueError('Tracking Riccati requires action_limit=null')
        self.plant = LinearMagneticModel(config)
        result = solve_magnetic_riccati(config)
        self.K, self.v = result['K'], -result['feedforward']

    def action(self, z, k):
        return -self.K[k] @ z + self.v[k]


def network_action(net, z, k, plant):
    parameter = next(net.parameters())
    with torch.no_grad():
        return net(torch.as_tensor(z[None], device=parameter.device, dtype=parameter.dtype),
                   torch.tensor([k * plant.config.dt], device=parameter.device,
                                dtype=parameter.dtype))[0].cpu().numpy()


def trunk_coefficients(net, plant):
    """Cache the fixed trunk grid; feedback still uses the freshly simulated state."""
    parameter = next(net.parameters())
    times = torch.arange(plant.config.n_steps, device=parameter.device,
                         dtype=parameter.dtype) / plant.config.n_steps
    x = net.positions.expand(len(times), -1)
    with torch.no_grad():
        return net.trunk(torch.stack((x, times[:, None].expand_as(x)), -1)).cpu().numpy()


def rollout(teacher, initial, net=None, disturbance=None, coefficients=None):
    p = teacher.plant
    if net is not None and coefficients is None:
        coefficients = trunk_coefficients(net, p)
    states, controls = [initial.copy()], []
    for k in range(p.config.n_steps):
        u = teacher.action(states[-1], k) if net is None else coefficients[k] @ np.r_[1., states[-1]]
        z = p.transition(states[-1], u, k)
        if disturbance is not None and k + 1 == p.config.n_steps // 2:
            z = z + disturbance
        controls.append(u)
        states.append(z)
    return _result(p, states, controls)


def cases(config, plant):
    # Split identities BEFORE trajectory extraction; references are never sampled.
    groups, offset = {}, 0
    sampling = dict(config['sampling'], reference_terms=[])
    for split in ('train', 'validation', 'test'):
        count = config['dataset'][split + '_cases']
        if count < 1:
            raise ValueError('Every split requires at least one initial condition')
        groups[split] = [LinearMagneticModel(sample_problem(
            {'problem': config['problem'], 'sampling': sampling}, i)).initial_state()
            for i in range(offset, offset + count)]
        offset += count
    return groups


def examples(teacher, initials, rng, perturbations, amplitude, net=None):
    p = teacher.plant
    zs, ts, us = [], [], []
    for initial in initials:
        trajectory = rollout(teacher, initial, net)
        for k, z in enumerate(trajectory['X'][:-1]):
            profiles = [z]
            for _ in range(perturbations):
                modes = np.arange(1, min(p.n, 4) + 1)
                delta = np.sin(np.pi * p.x[1:-1, None] / p.config.length * modes) @ rng.normal(0, amplitude, len(modes))
                profiles.append(z + delta)
            for profile in profiles:
                zs.append(profile); ts.append(k * p.config.dt)
                us.append(teacher.action(profile, k))
    return np.asarray(zs), np.asarray(ts), np.asarray(us)


def compare(teacher, initials, net, disturbance=None):
    rows, trajectories = [], []
    coefficients = trunk_coefficients(net, teacher.plant)
    for i, z in enumerate(initials):
        learned = rollout(teacher, z, net, disturbance, coefficients)
        optimal = rollout(teacher, z, disturbance=disturbance)
        labels = np.array([teacher.action(state, k) for k, state in enumerate(learned['X'][:-1])])
        gap = learned['J'] - optimal['J']
        rows.append(dict(case=i, network_cost=learned['J'], teacher_cost=optimal['J'],
                         gap=gap, relative_gap=gap / max(abs(optimal['J']), 1e-12),
                         action_rmse=float(np.sqrt(np.mean((learned['U'] - labels)**2)))))
        trajectories.append((learned, optimal))
    return rows, trajectories


def verify_ipopt(teacher, initials):
    p = teacher.plant
    rows = []
    for i, k in enumerate((0, p.config.n_steps // 2, p.config.n_steps - 1)):
        z = initials[i % len(initials)]
        result = solve_magnetic_ipopt(p.config, x0=z, start=k)
        error = float(np.max(np.abs(result['U'][0] - teacher.action(z, k))))
        if error > 1e-5:
            raise AssertionError(f'IPOPT suffix action mismatch: {error}')
        rows.append(dict(start_step=k, time=k*p.config.dt, max_action_error=error,
                         ipopt_cost=result['J']))
    return rows


def load_checkpoint(path, device='auto'):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    config = checkpoint['config']
    dev, dtype = runtime(config['training'], device)
    teacher = Teacher(ProblemConfig(**config['problem']))
    net = FeedbackDeepONet(teacher.plant).to(device=dev, dtype=dtype)
    net.load_state_dict(checkpoint['state_dict']); net.eval()
    return net, teacher, config


def mse_statistics(data, plant, device, dtype):
    """Sufficient statistics for the exact supervised field MSE, grouped by time."""
    z, times, actions = [torch.as_tensor(a, device=device, dtype=dtype) for a in data]
    branch = torch.cat((torch.ones_like(z[:, :1]), z), 1)
    indices = torch.round(times / plant.config.dt).long()
    count = torch.bincount(indices, minlength=plant.config.n_steps).to(dtype)
    gram = torch.zeros((len(count), plant.n+1, plant.n+1), device=device, dtype=dtype)
    cross = torch.zeros((len(count), plant.n+1, plant.m), device=device, dtype=dtype)
    square = torch.zeros(len(count), device=device, dtype=dtype)
    # Bound temporary storage for larger datasets.
    for batch in torch.arange(len(z), device=device).split(1024):
        b = branch[batch]
        gram.index_add_(0, indices[batch], b[:, :, None] * b[:, None, :])
        cross.index_add_(0, indices[batch], b[:, :, None] * actions[batch, None, :])
        square.index_add_(0, indices[batch], actions[batch].square().sum(1))
    return gram, cross, square, count


def statistics_loss(net, statistics, indices, plant):
    gram, cross, square, count = [a[indices] for a in statistics]
    times = indices.to(net.positions.dtype) / plant.config.n_steps
    x = net.positions.expand(len(indices), -1)
    tau = net.trunk(torch.stack((x, times[:, None].expand_as(x)), -1))
    error = (torch.einsum('bmi,bij,bmj->b', tau, gram, tau)
             - 2 * torch.einsum('bmi,bim->b', tau, cross) + square)
    return error.sum() / (count.sum() * plant.m)


def evaluate(path, directory, device='auto'):
    net, teacher, config = load_checkpoint(path, device)
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    groups = cases(config, teacher.plant)
    rows, trajectories = compare(teacher, groups['test'], net)
    p = teacher.plant
    disturbance = config['evaluation']['disturbance_amplitude'] * np.sin(2*np.pi*p.x[1:-1]/p.config.length)
    disturbed, disturbed_traj = compare(teacher, groups['test'][:1], net, disturbance)
    metrics = dict(test=rows, disturbance=disturbed, disturbance_step=p.config.n_steps//2,
                   mean_gap=float(np.mean([r['gap'] for r in rows])),
                   mean_relative_gap=float(np.mean([r['relative_gap'] for r in rows])),
                   mean_action_rmse=float(np.mean([r['action_rmse'] for r in rows])))
    write_json(directory/'metrics.json', metrics)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for name, pair in [('representative', trajectories[0]), ('disturbance', disturbed_traj[0])]:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        arrays = {}
        for label, result in zip(('network', 'teacher'), pair):
            error = result['tracking_error']
            tracking = np.sqrt(np.maximum(0, np.einsum('bi,ij,bj->b', error, p.Q, error)))
            axes[0].plot(p.t, tracking, label=label)
            axes[1].plot(p.x_control, result['U'][p.config.n_steps//2], label=label)
            arrays[label+'_states'] = result['X']; arrays[label+'_controls'] = result['U']
            arrays[label+'_tracking_error'] = tracking
        axes[0].set(xlabel='t (s)', ylabel='sqrt(e^T Q e)')
        axes[1].set(xlabel='x (m)', ylabel='u at T/2')
        if name == 'disturbance': axes[0].axvline(p.t[p.config.n_steps//2], color='grey', linestyle='--')
        for ax in axes: ax.legend()
        fig.tight_layout(); fig.savefig(directory/(name+'.png')); plt.close(fig)
        np.savez(directory/(name+'.npz'), t=p.t, **arrays)
        plot_control_maps(p, pair, directory / (name+'_control_maps.png'), name)
        if p.config.T > .2:
            plot_control_maps(p, pair, directory / (name+'_control_maps_initial.png'), name,
                              time_window=(0., .2))
            plot_control_maps(p, pair, directory / (name+'_control_maps_after_transient.png'), name,
                              time_window=(.05, p.config.T))
    # Every held-out initial condition gets its own directly comparable maps.
    for i, pair in enumerate(trajectories):
        plot_control_maps(p, pair, directory / f'test_{i:03d}_control_maps.png', f'test {i}')
    return metrics


def plot_control_maps(plant, pair, path, title, time_window=None):
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    network, teacher = pair
    lo, hi = 0, plant.config.n_steps
    if time_window is not None:
        lo = max(0, int(round(time_window[0] / plant.config.dt)))
        hi = min(hi, int(round(time_window[1] / plant.config.dt)))
    controls = [result['U'][lo:hi] for result in pair]
    difference = controls[0] - controls[1]
    limit = max(float(np.max(np.abs(field))) for field in controls)
    limit = max(limit, 1e-12)
    error_limit = max(float(np.max(np.abs(difference))), 1e-12)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True,
                             layout='constrained')
    fields = (*controls, difference)
    for ax, values, label, bound in zip(axes, fields,
            ('Rede em malha fechada', 'Ótimo (Riccati)', 'Diferença: rede − ótimo'),
            (limit, limit, error_limit)):
        mesh = ax.pcolormesh(plant.x, plant.t[lo:hi+1], values, shading='flat', cmap='RdBu_r',
                            norm=TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound), rasterized=True)
        ax.set(xlabel='Espaço x (m)', title=label)
        fig.colorbar(mesh, ax=ax, label='Controle u' if ax is not axes[2] else 'Δu')
        if title == 'disturbance' and lo <= plant.config.n_steps//2 <= hi:
            ax.axhline(plant.t[plant.config.n_steps//2], color='black', linestyle='--', linewidth=.8)
    axes[0].set_ylabel('Tempo t (s)')
    relative = (network['J']-teacher['J']) / max(abs(teacher['J']), 1e-12)
    window_label = '' if time_window is None else f' | t ∈ [{plant.t[lo]:g}, {plant.t[hi]:g}] s'
    fig.suptitle(f'{title}{window_label} | J rede={network["J"]:.6g}, J ótimo={teacher["J"]:.6g}, gap={relative:.2%}')
    fig.savefig(path, dpi=180)
    fig.savefig(Path(path).with_suffix('.pdf'))
    plt.close(fig)


def train(config, directory):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    c = copy.deepcopy(config)
    settings = c['training']
    for value in (settings['epochs'], settings['batch_size'], c['dagger']['epochs']):
        if not isinstance(value, int) or value < 1:
            raise ValueError('Epoch and batch counts must be positive integers')
    if c['dagger']['rounds'] < 0 or c['dataset']['perturbations'] < 0:
        raise ValueError('DAgger rounds and perturbation counts must be nonnegative')
    torch.manual_seed(settings['seed']); rng = np.random.default_rng(settings['seed'])
    device, dtype = runtime(settings)
    teacher = Teacher(ProblemConfig(**c['problem']))
    if teacher.plant.config.n_steps < 2:
        raise ValueError('At least two steps are required for the intermediate disturbance')
    groups = cases(c, teacher.plant)
    write_json(directory/'config.json', c)
    write_json(directory/'ipopt_verification.json', verify_ipopt(teacher, groups['test']))
    np.savez(directory/'split_initials.npz', **{k: np.array(v) for k,v in groups.items()})
    data = examples(teacher, groups['train'], rng, c['dataset']['perturbations'], c['dataset']['perturbation_amplitude'])
    np.savez(directory/'original_train.npz', states=data[0], times=data[1], actions=data[2])
    # Held-out labeled trajectories stay separate and never enter DAgger/training.
    for split in ('validation', 'test'):
        held_out = examples(teacher, groups[split], np.random.default_rng(settings['seed'] + 1),
                            c['dataset']['perturbations'], c['dataset']['perturbation_amplitude'])
        np.savez(directory/(split+'_data.npz'), states=held_out[0],
                 times=held_out[1], actions=held_out[2])
    net = FeedbackDeepONet(teacher.plant).to(device=device, dtype=dtype)
    optimizer = torch.optim.Adam(net.parameters(), lr=settings['learning_rate'])
    best, history, aggregation = float('inf'), [], []
    checkpoint = directory/'best.pt'
    for round_index in range(c.get('dagger', {}).get('rounds', 0) + 1):
        if round_index:
            # Collect from the selected policy; continue training and optimizer state.
            selected = torch.load(checkpoint, map_location=device, weights_only=False)
            net.load_state_dict(selected['state_dict'])
            if 'optimizer_state_dict' in selected:
                optimizer.load_state_dict(selected['optimizer_state_dict'])
            extra = examples(teacher, groups['train'], rng, 0, 0, net)
            before = len(data[0]); data = tuple(np.concatenate((a,b)) for a,b in zip(data,extra))
            aggregation.append(dict(round=round_index, before=before, collected=len(extra[0]), after=len(data[0])))
        grouped = settings.get('grouped_mse', False)
        tensors = mse_statistics(data, teacher.plant, device, dtype) if grouped else [
            torch.as_tensor(a, device=device, dtype=dtype) for a in data]
        epochs = settings['epochs'] if round_index == 0 else c['dagger']['epochs']
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=.5, patience=settings.get('lr_patience', 20),
            min_lr=settings.get('min_learning_rate', 1e-6))
        last_improvement = 0
        for epoch in range(epochs):
            net.train(); losses=[]
            size = teacher.plant.config.n_steps if grouped else len(data[0])
            batch_size = settings.get('time_batch_size', 16) if grouped else settings['batch_size']
            for indices in torch.randperm(size, device=device).split(batch_size):
                if grouped:
                    loss = statistics_loss(net, tensors, indices, teacher.plant)
                else:
                    prediction = net(tensors[0][indices], tensors[1][indices])
                    loss = (prediction-tensors[2][indices]).square().mean()
                optimizer.zero_grad(); loss.backward(); optimizer.step(); losses.append(loss.item())
            if (epoch + 1) % settings.get('validate_every', 1) and epoch + 1 != epochs:
                continue
            net.eval()
            rows, _ = compare(teacher, groups['validation'], net)
            score = float(np.mean([r['gap'] for r in rows]))
            record = dict(round=round_index, epoch=epoch+1, mse=float(np.mean(losses)), validation_mean_gap=score,
                          validation_mean_relative_gap=float(np.mean([r['relative_gap'] for r in rows])),
                          learning_rate=optimizer.param_groups[0]['lr'], examples=len(data[0]))
            history.append(record)
            if np.isfinite(score) and score < best:
                best = score
                last_improvement = epoch + 1
                torch.save(dict(state_dict=net.state_dict(), optimizer_state_dict=optimizer.state_dict(), config=c, reference={k:v for k,v in c['problem'].items() if k.startswith('reference_')}, T=teacher.plant.config.T, selection=record), checkpoint)
            scheduler.step(score)
            write_json(directory/'progress.json', dict(latest=record, best_validation_gap=best, aggregation=aggregation))
            print(json.dumps(record), flush=True)
            if epoch + 1 - last_improvement >= settings.get('patience', epochs + 1):
                break
    np.savez(directory/'training_data.npz', states=data[0], times=data[1], actions=data[2])
    write_json(directory/'training_metrics.json', dict(history=history, aggregation=aggregation, best_validation_gap=best))
    return evaluate(checkpoint, directory/'evaluation', settings['device'])


def refine(checkpoint, directory, steps=1000, device='auto'):
    """Deterministic L-BFGS polish on the aggregated supervised training set."""
    import shutil
    directory = Path(directory)
    net, teacher, config = load_checkpoint(checkpoint, device)
    source = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if not (directory/'adam_best.pt').exists():
        shutil.copy2(checkpoint, directory/'adam_best.pt')
    data_file = np.load(directory/'training_data.npz')
    data = tuple(data_file[key] for key in ('states', 'times', 'actions'))
    parameter = next(net.parameters())
    statistics = mse_statistics(data, teacher.plant, parameter.device, parameter.dtype)
    indices = torch.arange(teacher.plant.config.n_steps, device=parameter.device)
    groups = cases(config, teacher.plant)
    baseline, _ = compare(teacher, groups['validation'], net)
    best = float(np.mean([r['gap'] for r in baseline]))
    optimizer = torch.optim.LBFGS(net.parameters(), lr=1., max_iter=10,
                                  history_size=50, line_search_fn='strong_wolfe',
                                  tolerance_grad=1e-12, tolerance_change=1e-14)
    history = []
    for iteration in range(0, steps, 10):
        def closure():
            optimizer.zero_grad()
            loss = statistics_loss(net, statistics, indices, teacher.plant)
            loss.backward()
            return loss
        net.train(); optimizer.step(closure); net.eval()
        rows, _ = compare(teacher, groups['validation'], net)
        score = float(np.mean([r['gap'] for r in rows]))
        record = dict(iteration=iteration+10, mse=float(closure().detach()),
                      validation_mean_gap=score,
                      validation_mean_relative_gap=float(np.mean([r['relative_gap'] for r in rows])))
        history.append(record)
        if np.isfinite(score) and score < best:
            best = score
            config['refinement'] = dict(method='L-BFGS', requested_iterations=steps,
                                        selection=record)
            torch.save(dict(state_dict=net.state_dict(), config=config,
                            reference=source['reference'], T=net.T, selection=record),
                       directory/'best.pt')
        write_json(directory/'refinement_metrics.json', dict(history=history, best_validation_gap=best))
        if (iteration+10) % 100 == 0:
            print(json.dumps(record), flush=True)
    return evaluate(directory/'best.pt', directory/'evaluation', device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['train', 'evaluate', 'refine'])
    parser.add_argument('--config', default='config_deeponet_feedback.json')
    parser.add_argument('--output', default='results_deeponet_feedback')
    parser.add_argument('--checkpoint')
    parser.add_argument('--dagger-rounds', type=int)
    parser.add_argument('--device', default=None)
    parser.add_argument('--steps', type=int, default=1000)
    args = parser.parse_args()
    if args.command == 'train':
        config = json.loads(Path(args.config).read_text())
        if args.dagger_rounds is not None: config['dagger']['rounds'] = args.dagger_rounds
        if args.device: config['training']['device'] = args.device
        print(json.dumps(train(config, args.output), indent=2))
    elif args.command == 'refine':
        if not args.checkpoint: parser.error('--checkpoint is required for refine')
        print(json.dumps(refine(args.checkpoint, args.output, args.steps, args.device or 'auto'), indent=2))
    else:
        if not args.checkpoint: parser.error('--checkpoint is required for evaluate')
        print(json.dumps(evaluate(args.checkpoint, args.output, args.device or 'auto'), indent=2))


if __name__ == '__main__':
    main()
