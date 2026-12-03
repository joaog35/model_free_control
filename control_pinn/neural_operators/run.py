"""Train or evaluate a single feedback operator on the archived Brauer plant."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'experimentos_pontryagin')]
from experimentos_pontryagin.plantas import DifferentiablePlant, Plant, ProblemConfig
from mionet_supervised import rollout_cost
from neural_operators.models import FNO, PNO, input_pullback


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def rms(x):
    return float(x.square().mean().sqrt())


def snapshots(states, refs, steps):
    return (states.flatten(0, 1),
            refs[:, None].expand(-1, states.shape[1], -1).flatten(0, 1),
            steps.expand(states.shape[:2]).flatten())


@torch.no_grad()
def rollout(net, plant, z, ref, time):
    states, actions = [z], []
    for k in range(plant.problem.n_steps):
        actions.append(net.action(plant, states[-1], ref, time[k].expand(len(z)), k))
        states.append(plant.step(states[-1], actions[-1], k))
    states, actions = torch.stack(states, 1), torch.stack(actions, 1)
    if not torch.isfinite(states).all() or not torch.isfinite(actions).all():
        raise FloatingPointError('Nonfinite Brauer rollout')
    return states, actions


def backward_targets(plant, states, actions, ref):
    """Fixed-control partial VJPs, including the derivative of Brauer assembly."""
    error = states - ref[:, None]
    stage = plant.weights * ((error[:, :-1] @ plant.Q * error[:, :-1]).sum(-1)
                            + (actions @ plant.R * actions).sum(-1))
    value = plant.terminal_multiplier * (error[:, -1] @ plant.Q * error[:, -1]).sum(-1)
    adjoint = 2 * plant.terminal_multiplier * (error[:, -1] @ plant.Q)
    values, adjoints, residuals = [value], [adjoint], []
    for k in reversed(range(actions.shape[1])):
        z = states[:, k].detach().requires_grad_()
        u = actions[:, k].detach().requires_grad_()
        dz, du = torch.autograd.grad(plant.step(z, u, k), (z, u), adjoints[-1])
        adjoints.append(2 * plant.weights[k] * (error[:, k] @ plant.Q) + dz)
        residuals.append(2 * plant.weights[k] * (actions[:, k] @ plant.R) + du)
        values.append(stage[:, k] + values[-1])
    return tuple(torch.stack(rows[::-1], 1).detach() for rows in (values, adjoints, residuals))


def verify(model, plant, states, actions):
    z = states[0, 0].detach().requires_grad_()
    u = actions[0, 0].detach().requires_grad_()
    following = plant.step(z, u, 0)
    expected = model.transition(z.detach().cpu().numpy(), u.detach().cpu().numpy(), 0)
    np.testing.assert_allclose(following.detach().cpu(), expected, atol=1e-10, rtol=1e-8)
    torch.testing.assert_close(plant.step(states[:, :-1], actions, slice(None)), states[:, 1:],
                               atol=2e-7, rtol=1e-6)
    covector = torch.randn_like(z)
    dz, du = torch.autograd.grad(following, (z, u), covector)
    results = {}
    with torch.no_grad():
        pullback = input_pullback(plant, z, covector)
        torch.testing.assert_close(du, pullback)
        zero = torch.zeros_like(u)
        torch.testing.assert_close(following, plant.step(z, zero, 0)
                                   + torch.linalg.solve(plant.brauer_lhs(z), plant.discrete_load @ u))
        for name, partial, direction_z, direction_u in (
                ('z', dz, torch.randn_like(z), zero),
                ('u', du, torch.zeros_like(z), torch.randn_like(u))):
            eps = 1e-6
            finite_difference = covector @ (
                plant.step(z + eps * direction_z, u + eps * direction_u, 0)
                - plant.step(z - eps * direction_z, u - eps * direction_u, 0)) / (2 * eps)
            exact = partial @ (direction_z if name == 'z' else direction_u)
            torch.testing.assert_close(exact, finite_difference, atol=2e-8, rtol=1e-5)
            results[name + '_vjp_absolute_error'] = float(abs(exact - finite_difference))
    return results


def pno_update(net, optimizer, z, refs, time, settings, targets):
    values, adjoints, stationarity = targets
    features = snapshots(z[:, :-1], refs, time[:-1])
    size = len(features[0])
    history = []
    for _ in range(settings['passes_per_round']):
        for ids in torch.randperm(size, device=z.device).split(settings['batch_size']):
            batch_z, batch_ref, batch_time = (x[ids] for x in features)
            batch_z.requires_grad_()
            pred = net.value(batch_z, batch_ref, batch_time)
            grad, = torch.autograd.grad(pred.sum(), batch_z, create_graph=True)
            eta = net.eta(batch_z, batch_ref, batch_time)
            cases, steps = ids // (z.shape[1] - 1), ids % (z.shape[1] - 1)
            terminal_z = z[:, -1].detach().requires_grad_()
            terminal = net.value(terminal_z, refs, time[-1].expand(len(z)))
            terminal_grad, = torch.autograd.grad(terminal.sum(), terminal_z, create_graph=True)
            terms = {
                'value': ((pred - values[cases, steps]) / net.value_scale).square().mean(),
                'eta': ((eta - adjoints[cases, steps + 1]) / net.adjoint_scale).square().mean(),
                'gradient': ((grad - adjoints[cases, steps]) / net.adjoint_scale).square().mean(),
                'terminal_value': ((terminal - values[:, -1]) / net.value_scale).square().mean(),
                'terminal_gradient': ((terminal_grad - adjoints[:, -1])
                                      / net.adjoint_scale).square().mean(),
            }
            if settings['weights'].get('consistency', 0):
                following = z[cases, steps + 1].detach().requires_grad_()
                next_value = net.value(following, batch_ref, time[steps + 1])
                next_grad, = torch.autograd.grad(next_value.sum(), following, create_graph=True)
                terms['consistency'] = ((eta - next_grad) / net.adjoint_scale).square().mean()
            loss = sum(settings['weights'][key] * term for key, term in terms.items())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            history.append({key: float(term.detach()) for key, term in terms.items()})
    return {key: float(np.mean([row[key] for row in history])) for key in history[0]} | {
        'stationarity_rms': rms(stationarity), 'rollout_J_mean': float(values[:, 0].mean())}


@torch.no_grad()
def accept_policy_update(net, plant, initial, refs, time, previous, baseline, attempts):
    proposed = [parameter.detach().clone() for parameter in net.parameters()]
    for attempt in range(attempts):
        fraction = .5 ** attempt
        for parameter, old, new in zip(net.parameters(), previous, proposed):
            parameter.copy_(torch.lerp(old, new, fraction))
        try:
            states, controls = rollout(net, plant, initial, refs, time)
        except FloatingPointError:
            continue
        cost = float(rollout_cost(plant, states, controls, refs[:, None]).mean())
        if np.isfinite(cost) and cost <= baseline:
            return fraction, cost
    for parameter, old in zip(net.parameters(), previous):
        parameter.copy_(old)
    return 0., baseline


def supervised_loss(net, features, labels, ids):
    prediction = net(*(x[ids] for x in features))
    return (prediction - labels[ids]).square().mean()


def refine_fno(net, plant, optimizer, states, refs, controls, time, settings):
    """One update using a closed-loop training window and an action anchor."""
    ids = torch.randperm(len(states), device=states.device)[:settings['cases_per_batch']]
    length = settings['steps']
    horizon = plant.problem.n_steps
    start = int(torch.randint(horizon - length + 1, ()).item())
    reference = refs[ids]
    state = states[ids, start]
    cost = state.new_zeros(len(ids))
    for k in range(start, start + length):
        action = net.action(plant, state, reference, time[k].expand(len(ids)), k)
        error = state - reference
        cost = cost + plant.weights[k] * ((error @ plant.Q * error).sum(-1)
                                         + (action @ plant.R * action).sum(-1))
        state = plant.step(state, action, k)
    if start + length == horizon:
        error = state - reference
        cost = cost + plant.terminal_multiplier * (error @ plant.Q * error).sum(-1)
    local = slice(start, start + length)
    features = snapshots(states[ids, local], reference, time[local])
    labels = (controls[ids, local].flatten(0, 1) - net.control_mean) / net.control_scale
    anchor = supervised_loss(net, features, labels, slice(None))
    loss = cost.mean() + settings['teacher_mse_weight'] * anchor
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite FNO refinement objective')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), settings['grad_clip'], error_if_nonfinite=True)
    optimizer.step()
    return dict(refinement_objective=float(loss.detach()), window_start=start)


def train(args, config, model, plant, net, data, time, floor, device):
    root, kind = args.output, args.model
    settings = config[kind]
    train_z, train_ref, train_u = data['train']
    val_z, val_ref, val_u = data['validation']
    optimizer = torch.optim.Adam(net.parameters(), lr=settings['learning_rate'])
    history = []
    if args.resume:
        saved = torch.load(root / 'last.pt', map_location='cpu', weights_only=True)
        net.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        history = saved['history']
        torch.set_rng_state(saved['cpu_rng'])
        if device.type == 'cuda' and saved['cuda_rng'] is not None:
            torch.cuda.set_rng_state(saved['cuda_rng'], device)

    if kind == 'fno':
        if not history:
            net.fit(train_z[:, :-1], train_ref, train_u, floor)
        training = snapshots(train_z[:, :-1], train_ref, time[:-1])
        validation = snapshots(val_z[:, :-1], val_ref, time[:-1])
        train_y = (train_u.flatten(0, 1) - net.control_mean) / net.control_scale
        val_y = (val_u.flatten(0, 1) - net.control_mean) / net.control_scale

    start = perf_counter()
    elapsed = history[-1]['training_seconds'] if history else 0.
    refinement = settings.get('refinement', {})
    count = (settings['rounds'] if kind == 'pno'
             else settings['epochs'] + refinement.get('epochs', 0))
    for index in range(len(history), count):
        if kind == 'pno':
            ids = torch.randperm(len(train_z), device=device)[:settings['cases_per_round']]
            refs = train_ref[ids]
            baseline_states, baseline_controls = rollout(net, plant, train_z[:, 0], train_ref, time)
            baseline = float(rollout_cost(plant, baseline_states, baseline_controls,
                                          train_ref[:, None]).mean())
            states = baseline_states[ids]
            targets = backward_targets(plant, states, baseline_controls[ids], refs)
            if index == 0:
                net.fit(states, refs, *targets[:2], floor)
            if not all(torch.isfinite(x).all() for x in targets):
                raise FloatingPointError('Nonfinite PNO targets')
            previous = [parameter.detach().clone() for parameter in net.parameters()]
            row = pno_update(net, optimizer, states, refs, time, settings, targets)
            fraction, cost = accept_policy_update(
                net, plant, train_z[:, 0], train_ref, time, previous, baseline,
                settings['backtracking_attempts'])
            row.update(update_fraction=fraction, accepted_training_J_mean=cost)
        elif index >= settings['epochs']:
            for group in optimizer.param_groups:
                group['lr'] = refinement['learning_rate']
            row = refine_fno(net, plant, optimizer, train_z, train_ref, train_u, time, refinement)
            with torch.no_grad():
                row['validation_loss'] = float(supervised_loss(net, validation, val_y, slice(None)))
        else:
            losses = []
            for ids in torch.randperm(len(train_y), device=device).split(settings['batch_size']):
                loss = supervised_loss(net, training, train_y, ids)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(loss.detach() * len(ids))
            with torch.no_grad():
                val_loss = supervised_loss(net, validation, val_y, slice(None))
            row = dict(loss=float(torch.stack(losses).sum() / len(train_y)),
                       validation_loss=float(val_loss))
        if not all(np.isfinite(x) for x in row.values()):
            raise FloatingPointError('Nonfinite training metrics')
        row.update(iteration=index + 1, training_seconds=elapsed + perf_counter() - start)
        history.append(row)
        checkpoint = dict(config=config, model=net.state_dict(), optimizer=optimizer.state_dict(), history=history,
                          cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(device)
                          if device.type == 'cuda' else None)
        temporary = root / 'last.tmp'
        torch.save(checkpoint, temporary)
        temporary.replace(root / 'last.pt')
        write(root / 'history.json', history)
        if index == 0 or (index + 1) % 5 == 0 or index + 1 == count:
            print(kind, row, flush=True)


def diagnostics(net, plant, z, u, ref, time):
    values, adjoints, residual = backward_targets(plant, z, u, ref)
    state, target, clock = snapshots(z, ref, time)
    state.requires_grad_()
    value = net.value(state, target, clock)
    gradient, = torch.autograd.grad(value.sum(), state)
    gradient = gradient.reshape_as(adjoints)
    with torch.no_grad():
        eta = net.eta(*snapshots(z[:, :-1], ref, time[:-1])).reshape_as(adjoints[:, 1:])
    return dict(eta_error_rms=rms(eta - adjoints[:, 1:]),
                value_gradient_error_rms=rms(gradient[:, :-1] - adjoints[:, :-1]),
                eta_next_gradient_rms=rms(eta - gradient[:, 1:]),
                stationarity_rms=rms(residual), adjoint_target_rms=rms(adjoints),
                terminal_value_absolute_error=rms(value.detach().reshape_as(values)[:, -1] - values[:, -1]),
                terminal_gradient_error_rms=rms(gradient[:, -1] - adjoints[:, -1]))


def evaluate(args, config, model, plant, net, data, time, device):
    saved = torch.load(args.output / 'last.pt', map_location='cpu', weights_only=True)
    net.load_state_dict(saved['model'])
    net.eval()
    z, ref, _ = data['validation']
    rows = []
    for i in range(min(config['evaluation_cases'], len(z))):
        row = dict(validation_case_index=i)
        rows.append(row)
        ref_case = ref[i:i + 1]
        model.reference_states[:] = ref_case.cpu().numpy()
        clock = [entry.reshape(1) for entry in time]
        states, controls, latencies = [z[i, 0].cpu().numpy()], [], []
        try:
            with torch.no_grad():
                for k in range(plant.problem.n_steps):
                    begun = perf_counter()
                    state = torch.as_tensor(states[-1], device=device, dtype=time.dtype)[None]
                    action = net.action(plant, state, ref_case, clock[k], k)[0].cpu().numpy()
                    latencies.append(perf_counter() - begun)
                    if not np.isfinite(action).all():
                        raise FloatingPointError(f'Nonfinite control at step {k}')
                    controls.append(action)
                    states.append(model.transition(states[-1], action, k))
            result = model.result(states, controls)
            if not np.isfinite(states).all() or not np.isfinite(result['J']):
                raise FloatingPointError('Nonfinite cost')
            states_t = torch.as_tensor(np.array(states), device=device, dtype=time.dtype)[None]
            controls_t = torch.as_tensor(np.array(controls), device=device, dtype=time.dtype)[None]
            dt = plant.problem.dt
            error = result['magnetic_field_error']
            field_rms = np.sqrt(dt * model.h * np.square(error[:-1]).sum() /
                                (plant.problem.T * plant.problem.length))
            torch.testing.assert_close(rollout_cost(plant, states_t, controls_t, ref_case[:, None]),
                                       states_t.new_tensor([result['J']]))
            row.update(valid=True, J=result['J'], field_rms_T=float(field_rms),
                       control_peak=float(np.max(np.abs(controls))),
                       control_rms=float(np.sqrt(np.mean(np.square(controls)))),
                       inference_mean_ms=1000 * float(np.mean(latencies[5:])),
                       max_dynamics_residual=result['max_dynamics_residual'])
            if args.model == 'pno':
                row.update(diagnostics(net, plant, states_t, controls_t, ref_case, time))
            np.savez_compressed(args.output / f'case_{i}.npz', X=states, U=controls,
                                reference=ref_case.cpu().numpy()[0], t=model.t)
        except (FloatingPointError, ValueError, np.linalg.LinAlgError) as error:
            row.update(valid=False, steps=len(states) - 1, error=str(error))
    write(args.output / 'evaluation.json', dict(cases=rows, valid=sum(r['valid'] for r in rows),
                                                failed=sum(not r['valid'] for r in rows),
                                                device=str(device)))
    print(json.dumps(rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=('pno', 'fno'))
    parser.add_argument('command', choices=('train', 'evaluate'))
    parser.add_argument('--config', type=Path, default=HERE / 'config.json')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    args.output = args.output or HERE / 'results' / args.model
    archived = args.output / 'config.json'
    config = json.loads((archived if args.resume or args.command == 'evaluate'
                         else args.config).read_text())
    source = HERE.parent / config['source']
    original = json.loads((source / 'config.json').read_text())
    problem = ProblemConfig(**original['problem'])
    model = Plant(problem, original['dynamics']['material'])
    assert model.material == 'brauer' and (model.n, model.m, problem.n_steps) == (23, 24, 100)
    assert (problem.length, problem.T, problem.dt, problem.gamma) == (0.1, 2, .02, 1.)
    assert problem.action_limit is None
    torch.set_num_threads(config['cpu_threads'])
    torch.manual_seed(config['seed'])
    target = args.device or config['device']
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if target == 'auto' else target)
    dtype = getattr(torch, config['dtype'])
    plant = DifferentiablePlant(model).to(device=device, dtype=dtype)
    net = {'pno': PNO, 'fno': FNO}[args.model](model, config[args.model]).to(device=device, dtype=dtype)
    with np.load(source / 'dataset.npz') as arrays:
        np.testing.assert_allclose(arrays['times'], model.t)
        assert not (np.isclose(arrays['train_states'][:, None, 0], arrays['validation_states'][None, :, 0],
                               atol=1e-10, rtol=0).all(-1) &
                    np.isclose(arrays['train_references'][:, None, 0], arrays['validation_references'][None, :, 0],
                               atol=1e-10, rtol=0).all(-1)).any()
        data = {}
        for split in ('train', 'validation'):
            z, ref, u = [torch.as_tensor(arrays[f'{split}_{key}'], device=device, dtype=dtype)
                         for key in ('states', 'references', 'controls')]
            torch.testing.assert_close(ref, ref[:, :1].expand_as(ref))
            data[split] = z, ref[:, 0], u
            cases = len(z)
            if (z.shape != (cases, problem.n_steps + 1, model.n)
                    or ref.shape != z.shape or u.shape != (cases, problem.n_steps, model.m)):
                raise ValueError(f'Unexpected archive dimensions for {split}')
            if not all(torch.isfinite(x).all() for x in (z, ref, u)):
                raise FloatingPointError(f'Nonfinite archive values for {split}')
        signature = str(arrays['signature'])
    if args.resume or args.command == 'evaluate':
        if (config['model'] != args.model or config['dataset_signature'] != signature
                or config['problem'] != original['problem']):
            raise ValueError('Run configuration and source archive disagree')
    time = torch.as_tensor(model.t / problem.T, device=device, dtype=dtype)
    if args.command == 'evaluate':
        evaluate(args, config, model, plant, net, data, time, device)
        return
    if not args.resume and (args.output / 'last.pt').exists():
        parser.error('Use --resume or a new --output directory')
    args.output.mkdir(parents=True, exist_ok=True)
    train_z, train_ref, train_u = data['train']
    if dtype == torch.float64:
        checks = verify(model, plant, train_z[:2], train_u[:2])
    else:
        with np.load(source / 'dataset.npz') as arrays:
            check_z, check_u = [torch.as_tensor(arrays[key][:2], device=device, dtype=torch.float64)
                                for key in ('train_states', 'train_controls')]
        checks = verify(model, DifferentiablePlant(model).to(device), check_z, check_u)
    config.update(problem=original['problem'], dataset_signature=signature,
                  model=args.model, normalization_floor=original['normalization']['floor'])
    write(archived, config)
    info = dict(seed=config['seed'], device=str(device), dtype=str(dtype), checks=checks,
                parameters=sum(p.numel() for p in net.parameters()),
                gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None)
    write(args.output / 'runtime.json', info)
    print(info, flush=True)
    train(args, config, model, plant, net, data, time, config['normalization_floor'], device)


if __name__ == '__main__':
    import sys
    from pathlib import Path

    if "--mode" in sys.argv[1:] or any(
            arg.startswith("--mode" + "=") for arg in sys.argv[1:]):
        import argparse

        here = Path(__file__).resolve().parent
        sys.path[:0] = [str((here / path).resolve()) for path in ['..', '../comparacao_operadores_brauer', '../experimentos_linear_brauer']]
        import operadores as backend
        from execucao import run

        run(argparse.ArgumentParser(description=__doc__), backend, 'diffusion_operators',
                ('mionet', 'pno', 'fno', 'ipopt', 'uncontrolled'), here / '../comparacao_operadores_brauer/operadores.json', here / '../comparacao_operadores_brauer/pesos.json', sys.argv[1:])
    else:
        main()
