"""Two-input feedback MIONet with IPOPT control supervision."""
import argparse
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from deeponet_model import FourierFeatures, mlp, runtime
from magnetic_diffusion_feedback_nonlinear import load_checkpoint as load_deeponet
from magnetic_diffusion_numeric import ProblemConfig, initial_profile
from nonlinear_magnetic_model import (
    DifferentiableNonlinearMagneticModel, NonlinearMagneticModel, solve_nonlinear_ipopt,
)
from operator_config import sample_problem, write_json
from operator_data import save_npz


SPLITS = ('train', 'validation', 'test', 'frozen', 'legacy')


def make_plant(config, problem=None):
    return NonlinearMagneticModel(
        problem or ProblemConfig(**config['problem']), config['dynamics']['nonlinear_strength'])


def dataset_signature(config):
    keys = ('problem', 'dynamics', 'sampling', 'dataset', 'evaluation')
    return hashlib.sha256(json.dumps({k: config[k] for k in keys}, sort_keys=True).encode()).hexdigest()


def original_teacher(config, model, initial):
    """Reuse the archived, converged IPOPT test for the original reference."""
    root = Path(config['evaluation']['deeponet_checkpoint']).parent
    if not all((root / name).exists() for name in ('dataset.npz', 'dataset_summary.json', 'config.json')):
        return None
    settings = json.loads((root / 'config.json').read_text())
    original = make_plant(settings)
    if original.config != ProblemConfig(**config['problem']) or original.beta != model.beta:
        return None
    with np.load(root / 'dataset.npz') as data:
        matches = np.flatnonzero(np.all(np.isclose(data['test_initials'], initial, atol=1e-12, rtol=0), axis=1))
        if not matches.size:
            return None
        index = matches[0]
        case_id = int(data['test_ids'][index])
        records = json.loads((root / 'dataset_summary.json').read_text())['cases']
        record = next(row for row in records if row['case_id'] == case_id and row['split'] == 'test')
        result = model.result(data['test_states'][index], data['test_controls'][index],
                              iterations=record['iterations'])
        if not np.isclose(result['J'], data['test_costs'][index], atol=1e-9, rtol=1e-8):
            raise RuntimeError('Archived IPOPT objective does not match the original problem')
        return result


def generate(config, root):
    signature = dataset_signature(config)
    path = root / 'dataset.npz'
    if path.exists():
        with np.load(path) as saved:
            if str(saved['signature']) != signature:
                raise ValueError('Use a new output directory for this dataset configuration')
            return {key: saved[key] for key in saved.files}

    base = ProblemConfig(**config['problem'])
    if any(np.any(np.asarray(term.get('temporal_frequency_hz', 0)) != 0)
           for term in config['sampling']['reference_terms']):
        raise ValueError('The supervised policy requires static reference terms')
    arrays, summaries = {'signature': np.array(signature)}, []
    offset = 0
    for split in SPLITS:
        rows = []
        count = (config['dataset'][split + '_cases'] if split in SPLITS[:3]
                 else config['evaluation']['compatible_cases'])
        for index in range(count):
            # Both comparison suites use exactly the same held-out initial profiles.
            case_id = offset + index
            seed_id = case_id - count if split == 'legacy' else case_id
            case = sample_problem(config, seed_id)
            if split in ('frozen', 'legacy'):
                if index == 0:
                    case = replace(case, **{key: config['evaluation'][key]
                                           for key in ('initial_modes', 'initial_mode_numbers')})
                case = replace(case, reference_modes=base.reference_modes,
                               reference_mode_numbers=base.reference_mode_numbers,
                               reference_phases=base.reference_phases,
                               reference_frequencies=base.reference_frequencies if split == 'legacy' else ())
            model = make_plant(config, case)
            initial = initial_profile(model.x[1:-1], case)
            archived = original_teacher(config, model, initial) if split == 'legacy' else None
            result = archived if archived is not None else solve_nonlinear_ipopt(model, initial)
            states, controls = result['X'], result['U']
            bound = 0. if case.action_limit is None else max(0., abs(controls).max() - case.action_limit)
            residual = result['max_dynamics_residual']
            if (not np.isfinite(states).all() or not np.isfinite(controls).all()
                    or not np.isfinite(result['J']) or not np.isfinite(residual)
                    or residual > 1e-7 or bound > 1e-7
                    or abs(states[0] - initial).max() > 1e-7):
                raise RuntimeError(f'Inadmissible IPOPT solution for case {case_id}')
            rows.append(dict(ids=case_id, states=states, controls=controls,
                             references=model.reference_states, costs=result['J']))
            summaries.append(dict(case_id=case_id, split=split, iterations=result['iterations'],
                                  source='archived_ipopt' if archived is not None else 'ipopt',
                                  dynamics_residual=residual, bound_violation=float(bound),
                                  initial_modes=case.initial_modes, initial_mode_numbers=case.initial_mode_numbers,
                                  reference_modes=case.reference_modes, reference_mode_numbers=case.reference_mode_numbers,
                                  reference_frequencies=case.reference_frequencies,
                                  reference_phases=case.reference_phases))
            print(f'IPOPT {split} {index + 1}/{count}: J={result["J"]:.6g}', flush=True)
        for key in rows[0]:
            arrays[f'{split}_{key}'] = np.array([row[key] for row in rows])
        offset += count
    arrays['times'] = model.t
    for split in ('validation', 'test', 'frozen'):
        for ref in arrays[split + '_references'][:, 0]:
            if np.any(np.all(np.isclose(arrays['train_references'][:, 0], ref, atol=1e-10, rtol=0), axis=1)):
                raise ValueError(f'{split} reference appears in training')
    save_npz(path, **arrays)
    write_json(root / 'dataset_summary.json', dict(signature=signature, cases=summaries))
    return arrays


def interpolation_matrix(problem, count):
    if count is None:
        return np.eye(problem.n_elements - 1)
    if not isinstance(count, int) or count < 3:
        raise ValueError('Sensor count must be at least three or null for interior FEM nodes')
    nodes = np.linspace(0, problem.length, problem.n_elements + 1)
    sensors = np.linspace(0, problem.length, count)
    return np.array([np.interp(sensors, nodes, basis)
                     for basis in np.eye(len(nodes))[1:-1]]).T


class SupervisedMIONet(nn.Module):
    def __init__(self, config, model):
        super().__init__()
        settings, problem = config['model'], model.config
        self.limit = problem.action_limit
        latent = settings['latent_dim']
        for name in ('state', 'reference'):
            sensors = interpolation_matrix(problem, config['sensors'][name + '_points'])
            self.register_buffer(name + '_sensors', torch.tensor(sensors))
            self.register_buffer(name + '_mean', torch.zeros(sensors.shape[0]))
            self.register_buffer(name + '_scale', torch.ones(sensors.shape[0]))
            setattr(self, name + '_branch', mlp(sensors.shape[0],
                    settings.get(name + '_hidden', settings['branch_hidden']), latent, settings['activation']))
        self.features = FourierFeatures(problem, settings['fourier_features'])
        self.trunk = mlp(self.features.output_dim, settings['trunk_hidden'], latent, settings['activation'])
        self.bias = nn.Parameter(torch.zeros(()))
        self.register_buffer('positions', torch.tensor(model.x_control))
        self.register_buffer('times', torch.tensor(model.t[:-1]))

    def tensor(self, value):
        return torch.as_tensor(value, device=self.bias.device, dtype=self.bias.dtype)

    def fit_normalization(self, states, references, settings):
        if settings['enabled']:
            for name, profiles in [('state', states), ('reference', references)]:
                sensors = getattr(self, name + '_sensors')
                values = profiles.flatten(0, -2) @ sensors.T
                getattr(self, name + '_mean').copy_(values.mean(0))
                getattr(self, name + '_scale').copy_(values.std(0, correction=0).clamp_min(settings['floor']))

    def encode(self, name, profiles):
        values = profiles @ getattr(self, name + '_sensors').T
        normalized = (values - getattr(self, name + '_mean')) / getattr(self, name + '_scale')
        return getattr(self, name + '_branch')(normalized)

    def trunk_grid(self, times):
        times = times.reshape(-1)
        x = self.positions.expand(len(times), -1)
        coords = torch.stack((x, times[:, None].expand_as(x)), -1)
        return self.trunk(self.features(coords.flatten(0, 1))).reshape(len(times), len(self.positions), -1)

    def bound(self, raw):
        return raw if self.limit is None else self.limit * torch.tanh(raw / self.limit)

    def snapshots(self, states, refs, times):
        latent = self.encode('state', states) * self.encode('reference', refs)[:, None, :]
        return self.bound(self.bias + torch.einsum('btp,txp->btx', latent, self.trunk_grid(times)))

    @torch.no_grad()
    def action(self, state_now, reference, time_now):
        """Accept interior nodal z and r, plus absolute time in seconds."""
        z = self.tensor(state_now)
        r = self.tensor(reference)
        trunk = self.trunk_grid(self.tensor(time_now))[0]
        return self.bound(self.bias + (self.encode('state', z) * self.encode('reference', r)) @ trunk.T)


def split_tensors(net, arrays, split):
    return [net.tensor(arrays[f'{split}_{key}']) for key in ('states', 'references', 'controls', 'costs')]


@torch.no_grad()
def rollout(net, plant, initial, references):
    encoded = net.encode('reference', references)
    trunk = net.trunk_grid(net.times)
    states, controls = [initial], []
    for k in range(plant.problem.n_steps):
        latent = net.encode('state', states[-1]) * encoded
        controls.append(net.bound(net.bias + latent @ trunk[k].T))
        states.append(plant.step(states[-1], controls[-1], k))
    return torch.stack(states, 1), torch.stack(controls, 1)


def rollout_cost(plant, states, controls, references):
    error = states - references
    stage = (error[:, :-1] @ plant.Q * error[:, :-1]).sum(-1)
    effort = (controls @ plant.R * controls).sum(-1)
    return ((stage + effort) * plant.weights).sum(-1) + plant.terminal_multiplier * (
        error[:, -1] @ plant.Q * error[:, -1]).sum(-1)


@torch.no_grad()
def validate(net, plant, sample, scale):
    states, refs, controls, costs = sample
    prediction = net.snapshots(states[:, :-1], refs[:, 0], net.times)
    closed_states, closed_controls = rollout(net, plant, states[:, 0], refs[:, 0])
    closed_cost = rollout_cost(plant, closed_states, closed_controls, refs)
    if not torch.isfinite(closed_cost).all():
        raise RuntimeError('Nonfinite validation rollout')
    return dict(validation_mse=float((prediction - controls).square().mean()),
                validation_loss=float(((prediction - controls) / scale).square().mean()),
                validation_cost=float(closed_cost.mean()), teacher_cost=float(costs.mean()),
                validation_gap=float((closed_cost - costs).mean()))


def setup(config, device=None):
    target, dtype = runtime(config['training'], device)
    numerical = make_plant(config)
    net = SupervisedMIONet(config, numerical).to(device=target, dtype=dtype)
    plant = DifferentiableNonlinearMagneticModel(numerical).to(device=target, dtype=dtype)
    return net, plant, numerical


def train(config, root, device=None, initial_checkpoint=None):
    settings = config['training']
    torch.manual_seed(settings['seed'])
    net, plant, _ = setup(config, device)
    arrays = generate(config, root)
    states, refs, controls, _ = split_tensors(net, arrays, 'train')
    val = split_tensors(net, arrays, 'validation')
    if initial_checkpoint is None:
        net.fit_normalization(states[:, :-1], refs[:, 0], config['normalization'])
    else:
        source = torch.load(initial_checkpoint, map_location='cpu', weights_only=True)
        weights = dict(source['state_dict'], times=net.times)
        net.load_state_dict(weights)
    runtime_info = dict(device=str(net.bias.device), dtype=str(net.bias.dtype),
                        gpu=torch.cuda.get_device_name(net.bias.device) if net.bias.is_cuda else None,
                        torch_version=torch.__version__, cuda_version=torch.version.cuda,
                        parameters=sum(p.numel() for p in net.parameters()))
    write_json(root / 'runtime.json', runtime_info)
    write_json(root / 'config.json', config)
    optimizer = torch.optim.Adam(net.parameters(), lr=settings['pretrain_learning_rate'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, settings['epochs'], eta_min=settings['min_learning_rate'])
    history, best = [], None
    scale = config['loss']['control_scale']
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Positive finite control_scale required')
    cases_per_batch = settings['cases_per_batch']
    times_per_batch = settings['supervised_batch_size'] // cases_per_batch
    started = time.perf_counter()
    for epoch in range(0 if initial_checkpoint is not None else 1, settings['epochs'] + 1):
        net.train()
        squared_error = net.bias.new_zeros(())
        case_order = torch.randperm(len(states), device=net.bias.device)
        time_count = min(settings.get('snapshots_per_case_epoch', len(net.times)), len(net.times))
        edge = min(settings.get('edge_snapshots', 0), time_count // 2)
        all_steps = torch.arange(len(net.times), device=net.times.device)
        for cases in case_order.split(cases_per_batch) if epoch else ():
            time_order = torch.randperm(len(net.times), device=net.bias.device)
            if time_count < len(net.times):
                interior = time_order[(time_order >= edge) & (time_order < len(net.times) - edge)]
                time_order = torch.cat((all_steps[:edge], interior[:time_count - 2 * edge],
                                        all_steps[len(net.times) - edge:]))
                time_order = time_order[torch.randperm(len(time_order), device=net.bias.device)]
            for steps in time_order.split(times_per_batch):
                sampled = states[cases[:, None], steps]
                target = controls[cases[:, None], steps]
                residual = net.snapshots(sampled, refs[cases, 0], net.times[steps]) - target
                loss = (residual / scale).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                squared_error += residual.detach().square().sum()
        if epoch:
            scheduler.step()
        if epoch <= 1 or epoch % settings['validate_every'] == 0 or epoch == settings['epochs']:
            net.eval()
            train_mse = float(squared_error / (len(states) * time_count * controls.shape[-1])) if epoch else None
            row = dict(epoch=epoch, train_mse=train_mse,
                       **validate(net, plant, val, scale), elapsed_seconds=time.perf_counter() - started)
            history.append(row)
            checkpoint = dict(config=config, state_dict=net.state_dict(), metrics=row,
                              dataset_signature=str(arrays['signature']))
            if best is None or row['validation_cost'] < best['validation_cost']:
                best = row
                torch.save(checkpoint, root / 'best.pt')
            torch.save(checkpoint, root / 'last.pt')
            write_json(root / 'training_metrics.json', dict(
                history=history, selected=best, training_seconds=row['elapsed_seconds'], **runtime_info))
            print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('generate', 'train', 'evaluate'))
    parser.add_argument('--config', default='config_mionet_supervised.json', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    if args.command == 'evaluate':
        evaluate(root, args.device)
        return
    config = json.loads(args.config.read_text())
    if args.smoke:
        config['dataset'].update(train_cases=3, validation_cases=2, test_cases=2)
        config['training'].update(epochs=2, validate_every=1, cases_per_batch=3)
        config['evaluation']['compatible_cases'] = 1
    if args.command == 'generate':
        generate(config, root)
    else:
        train(config, root, args.device)


def physical_field(model, states):
    return -model.config.potential_scale * np.diff(np.pad(states, ((0, 0), (1, 1))), axis=1) / model.h


def rms(value):
    return float(np.sqrt(np.mean(np.square(value))))


def case_metrics(model, states, actions, refs, teacher_z, teacher_u, cost, teacher_cost, floor):
    finite = np.isfinite(states).all() and np.isfinite(actions).all() and np.isfinite(cost)
    limit = model.config.action_limit
    row = dict(teacher_cost=float(teacher_cost), numerical_failure=not bool(finite),
               teacher_tracking_rmse_tesla=rms(physical_field(model, teacher_z - refs)),
               teacher_control_effort_rms=rms(teacher_u),
               teacher_saturation_fraction=None if limit is None else float((abs(teacher_u) >= .99 * limit).mean()))
    if not finite:
        return row
    gap = float(cost - teacher_cost)
    row.update(cost=float(cost), cost_gap=gap, absolute_cost_gap=abs(gap),
               relative_cost_gap=gap / max(abs(float(teacher_cost)), floor),
               field_tracking_rmse_tesla=rms(physical_field(model, states - refs)),
               state_tracking_rmse=rms(states - refs), control_effort_rms=rms(actions),
               control_effort_integral=float(model.config.dt * model.h * np.square(actions).sum()),
               peak_abs_control=float(abs(actions).max()), action_trajectory_mse=rms(actions - teacher_u)**2,
               saturation_fraction=None if limit is None else float((abs(actions) >= .99 * limit).mean()))
    return row


def plot_maps(path, model, title, arrays):
    import matplotlib.pyplot as plt

    teacher_z, teacher_u, states, actions, refs = arrays
    field = [physical_field(model, z) for z in (teacher_z, states, refs)]
    t = model.t
    state_edges = np.r_[t[0], (t[:-1] + t[1:]) / 2, t[-1]]
    error = actions - teacher_u
    action_limit = max(abs(actions).max(), abs(teacher_u).max(), 1e-12)
    error_limit = max(abs(error).max(), 1e-12)
    field_limit = max(*(abs(v).max() for v in field), 1e-12)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout='constrained', sharey=True)
    panels = [
        (teacher_u, t, action_limit, 'Controle IPOPT'),
        (actions, t, action_limit, 'Controle MIONet'),
        (error, t, error_limit, 'Controle MIONet − IPOPT'),
        *[(v, state_edges, field_limit, label) for v, label in zip(
            field, ('Campo IPOPT', 'Campo MIONet', 'Campo de referência'))],
    ]
    images = []
    for ax, (values, edges, bound, label) in zip(axes.flat, panels):
        images.append(ax.pcolormesh(edges, model.x, values.T, cmap='RdBu_r', vmin=-bound, vmax=bound))
        ax.set(title=label, xlabel='Tempo (s)')
    for ax in axes[:, 0]:
        ax.set_ylabel('Posição (m)')
    fig.colorbar(images[0], ax=list(axes[0, :2]), label='Controle adimensional')
    fig.colorbar(images[2], ax=axes[0, 2], label='Erro adimensional')
    fig.colorbar(images[3], ax=list(axes[1]), label='Campo magnético (T)')
    fig.suptitle(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history(root):
    import matplotlib.pyplot as plt

    records = json.loads((root / 'training_metrics.json').read_text())
    history, best = records['history'], records['selected']
    epochs = [row['epoch'] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    for key, label in [('train_mse', 'Treino'), ('validation_mse', 'Validação')]:
        axes[0].semilogy(epochs, [row[key] for row in history], label=label)
    for key, label in [('validation_cost', 'MIONet'), ('teacher_cost', 'IPOPT')]:
        axes[1].plot(epochs, [row[key] for row in history], label=label)
    axes[1].set_yscale('symlog', linthresh=1e-2)
    for ax, ylabel in zip(axes, ['MSE supervisionado', 'Custo médio em malha fechada']):
        ax.set(xlabel='Época', ylabel=ylabel)
        ax.axvline(best['epoch'], color='grey', linestyle='--', label='Checkpoint selecionado')
        ax.legend()
    fig.savefig(root / 'training.png', dpi=150)
    plt.close(fig)


def sync(net):
    if net.bias.is_cuda:
        torch.cuda.synchronize(net.bias.device)


def load_controller(path, device=None):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    net, plant, numerical = setup(checkpoint['config'], device)
    net.load_state_dict(checkpoint['state_dict'])
    return net.eval(), plant, numerical, checkpoint


@torch.no_grad()
def evaluate(root, device=None):
    net, plant, model, saved = load_controller(root / 'best.pt', device)
    config = saved['config']
    arrays = generate(config, root)
    if str(arrays['signature']) != saved['dataset_signature']:
        raise ValueError('Checkpoint and dataset do not match')
    legacy, legacy_plant, legacy_model, legacy_saved = load_deeponet(
        config['evaluation']['deeponet_checkpoint'], str(net.bias.device))
    if legacy_model.config != model.config or legacy_model.beta != model.beta:
        raise ValueError('DeepONet comparison requires the original plant and reference configuration')
    floor = config['evaluation']['gap_floor']
    rows, trajectories = [], {}
    replay_model = copy.copy(model)
    for split in ('test', 'frozen', 'legacy'):
        z, refs, u, teacher_cost = split_tensors(net, arrays, split)
        if split != 'legacy':
            cl_z, cl_u = rollout(net, plant, z[:, 0], refs[:, 0])
            snapshot_error = (net.snapshots(z[:, :-1], refs[:, 0], net.times) - u).square().mean((1, 2))
            policies = [('MIONet', cl_z, cl_u, snapshot_error)]
        else:
            policies = []
        if split in ('frozen', 'legacy'):
            cl_z, cl_u = legacy.feedback(legacy_plant, z[:, 0].to(legacy_plant.mass))
            times = net.times[None].expand(z.shape[0], -1).reshape(-1).to(legacy_plant.mass)
            predicted = legacy(z[:, :-1].reshape(-1, model.n).to(legacy_plant.mass), times).reshape_as(u)
            policies.append(('DeepONet', cl_z, cl_u, (predicted - u).square().mean((1, 2))))
        for name, states, controls, mse in policies:
            cost = rollout_cost(plant, states.to(z), controls.to(u), refs)
            for i, case_id in enumerate(arrays[split + '_ids']):
                profiles = [a[i].cpu().numpy() for a in (z, u, states, controls, refs)]
                teacher_z, teacher_u, state, action, ref = profiles
                row = case_metrics(model, state, action, ref, teacher_z, teacher_u,
                                   float(cost[i]), float(teacher_cost[i]), floor)
                row.update(case_id=int(case_id), split=split, policy=name,
                           reference_unseen_for_mionet=True,
                           deeponet_original_reference=split == 'legacy',
                           teacher_state_control_mse=float(mse[i]) if mse[i].isfinite() else None)
                rows.append(row)
                if row['numerical_failure']:
                    continue
                replay_model.reference_states = ref
                replay = replay_model.replay(action, teacher_z[0])
                if not (np.allclose(state, replay['X'], rtol=1e-5, atol=1e-7)
                        and np.isclose(row['cost'], replay['J'], rtol=1e-5, atol=1e-8)):
                    raise AssertionError(f'NumPy/PyTorch feedback mismatch for {split} case {case_id}')
                if name == 'MIONet':
                    trajectories[int(case_id)] = profiles

    tests = sorted([row for row in rows if row['split'] == 'test' and not row['numerical_failure']],
                   key=lambda row: row['relative_cost_gap'])
    chosen, inference = set(), None
    if tests:
        first_case = min(row['case_id'] for row in tests)
        inference = time_action(net, model, arrays['times'][:-1], first_case, trajectories[first_case])
        chosen = {tests[len(tests) // 2]['case_id'], tests[-1]['case_id'],
                  max(tests, key=lambda row: row['absolute_cost_gap'])['case_id']}
    for case_id in sorted(chosen):
        plot_maps(root / f'test_case_{case_id}.png', model,
                  f'Caso {case_id} · Referência estática inédita', trajectories[case_id])
    plot_history(root)
    summaries = {}
    for split in ('test', 'frozen', 'legacy'):
        for name in ('MIONet', 'DeepONet'):
            group = [r for r in rows if r['split'] == split and r['policy'] == name]
            valid = [r for r in group if not r['numerical_failure']]
            if group:
                summary = dict(cases=len(group), numerical_failures=len(group) - len(valid))
                for key in ('teacher_cost', 'cost', 'cost_gap', 'absolute_cost_gap', 'relative_cost_gap', 'teacher_state_control_mse',
                            'field_tracking_rmse_tesla', 'teacher_tracking_rmse_tesla', 'control_effort_rms',
                            'teacher_control_effort_rms', 'control_effort_integral', 'saturation_fraction',
                            'teacher_saturation_fraction'):
                    values = [r[key] for r in valid if r[key] is not None]
                    summary['mean_' + key] = float(np.mean(values)) if values else None
                summaries[f'{split}_{name}'] = summary
    write_json(root / 'test_metrics.json', dict(
        selected_epoch=saved['metrics']['epoch'], cases=rows, summaries=summaries,
        relative_gap_denominator_floor=floor, plotted_case_ids=sorted(chosen),
        inference=inference,
        deeponet_checkpoint=dict(phase=legacy_saved['phase'], epoch=legacy_saved['epoch'])))
    save_npz(root / 'test_rollouts.npz', **{
        f'{case_id}_{key}': value for case_id, values in trajectories.items()
        for key, value in zip(('teacher_states', 'teacher_controls', 'states', 'controls', 'references'), values)})


def time_action(net, model, times, case_id, profiles):
    teacher, _, expected, _, refs = profiles
    states, latencies = [teacher[0]], []
    for t in times[:10]:
        net.action(states[0], refs[0], t)
    sync(net)
    for k, t in enumerate(times):
        started = time.perf_counter()
        action = net.action(states[-1], refs[0], t).cpu().numpy()
        latencies.append(time.perf_counter() - started)
        states.append(model.transition(states[-1], action, k))
    if not np.allclose(states, expected, rtol=1e-5, atol=1e-7):
        raise AssertionError('Public action and batched feedback disagree')
    return dict(device=str(net.bias.device), case_id=case_id, mean_ms=1000 * np.mean(latencies),
                median_ms=1000 * np.median(latencies), p95_ms=1000 * np.percentile(latencies, 95),
                includes='Public action, input transfers and output copied to CPU; excludes plant step')


if __name__ == '__main__':
    main()
