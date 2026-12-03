"""Avaliação reproduzível na planta magnética FEM não linear."""
import os

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import casadi as ca
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from magnetic_diffusion_numeric import initial_profile, reference_profile
from mionet_supervised import load_controller
from nonlinear_magnetic_model import solve_nonlinear_ipopt
from operator_config import sample_problem

SOURCE = ROOT.parent / 'results_mionet_supervised_full'
SEED = 20261123
PINN_SEED = 817
FLOOR = 1e-10
PINN_ITERATIONS = 450
PINN_GRAD_TOL = 1e-6

ILLUSTRATIVE = [
    ({1: .8, 2: .3}, {}),
    ({}, {1: .5}),
    ({1: .8, 2: .2}, {1: .35, 2: -.18}),
    ({1: .6, 2: .25, 4: .15, 5: .08}, {1: .35, 2: -.15, 4: .1}),
]


def dump(path, value):
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, encoding='utf-8',
                                     prefix=f'.{path.stem}_', delete=False) as file:
        tmp = Path(file.name)
        try:
            json.dump(value, file, indent=2, ensure_ascii=False, allow_nan=False)
            file.write('\n')
            file.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def profile(model, modes):
    return sum((a * np.sin(j * np.pi * model.x[1:-1] / model.config.length)
                for j, a in modes.items()), np.zeros(model.n))


def cases(config, model):
    rng = np.random.default_rng(SEED)
    settings = {**config, 'sampling': {**config['sampling'], 'seed': SEED}}
    used = {mode for family in ('initial', 'reference')
            for term in settings['sampling'][family + '_terms'] for mode in term['spatial_modes']}
    extra = next(mode for mode in range(1, model.n + 1) if mode not in used)
    rows = []

    def add(group, ident, initial, reference, **metadata):
        rows.append(dict(group=group, case=ident, initial_modes=initial, reference_modes=reference,
                         **metadata))

    for i, (initial, reference) in enumerate(ILLUSTRATIVE, 1):
        add('ilustrativo', f'caso_{i}', initial, reference)

    offset = 0
    for group, count in [('ID', 100), ('amplitude', 30), ('frequencia', 30)]:
        for i in range(count):
            problem = sample_problem(settings, offset + i)
            initial = dict(zip(problem.initial_mode_numbers, problem.initial_modes))
            reference = dict(zip(problem.reference_mode_numbers, problem.reference_modes))
            family = 'initial' if i < count // 2 else 'reference'
            modes = initial if family == 'initial' else reference
            if group == 'amplitude':
                low, high = next(term['amplitude'] for term in settings['sampling'][family + '_terms']
                                 if term['spatial_modes'] == [1])
                side = rng.choice([-1, 1])
                modes[1] = float((low if side < 0 else high) * rng.uniform(1.1, 1.5))
            if group == 'frequencia':
                modes[extra] = .05
            np.testing.assert_allclose(profile(model, initial) if group == 'ID' else
                                       initial_profile(model.x[1:-1], problem),
                                       initial_profile(model.x[1:-1], problem), atol=1e-14)
            if group == 'ID':
                np.testing.assert_allclose(profile(model, reference),
                                           reference_profile(model.x[1:-1], 0., problem), atol=1e-14)
            add(group, f'{group}_{i:03}', initial, reference,
                modified=None if group == 'ID' else family, sampling_index=offset + i)
        offset += count

    for j, c in enumerate(np.linspace(-.9, .9, 15)):
        for i, a in enumerate(np.linspace(-1.5, 1.5, 15)):
            add('grade', f'grade_{j:02}_{i:02}', {1: a, 2: .2}, {1: c, 2: -.15},
                A=a, C=c)
    with np.load(SOURCE / 'dataset.npz') as data:
        archived = np.concatenate([
            np.column_stack((data[f'{split}_states'][:, 0], data[f'{split}_references'][:, 0]))
            for split in ('train', 'validation', 'test', 'frozen', 'legacy')])
    visited = []
    for row in rows:
        row['z0'] = profile(model, row['initial_modes']).tolist()
        row['ref'] = profile(model, row['reference_modes']).tolist()
        pair = np.r_[row['z0'], row['ref']]
        assert not np.any(np.all(np.isclose(archived, pair, rtol=0, atol=1e-10), axis=1)), row['case']
        if visited:
            assert not np.any(np.all(np.isclose(visited, pair, rtol=0, atol=1e-10), axis=1)), row['case']
        visited.append(pair)
    return rows


class Benchmark:
    """NLP parametrizado por perfis, com o mesmo residual e custo do solver do repositório."""

    def __init__(self, model):
        c = model.config
        opti = ca.Opti()
        self.x = x = opti.variable(model.n, c.n_steps + 1)
        self.u = u = opti.variable(model.m, c.n_steps)
        self.initial = opti.parameter(model.n)
        self.ref = opti.parameter(model.n)
        opti.subject_to(x[:, 0] == self.initial)
        d, m, b, q, r = (ca.sparsify(ca.DM(matrix)) for matrix in
                         (model.difference, model.mass, model.control_load, model.Q, model.R))
        previous, following = x[:, :-1], x[:, 1:]
        z = ca.vertcat(ca.DM.zeros(1, c.n_steps), previous, ca.DM.zeros(1, c.n_steps))
        left, right = z[:-1, :], z[1:, :]
        coefficient = 1 + model.beta / 3 * (left**2 + left * right + right**2)
        flux = d.T @ (coefficient * (d @ following)) / model.h
        residual = (m @ (following - previous) + c.dt * model.diffusivity * flux
                    - c.dt * model.input_rate * (b @ u + ca.DM(model.forcing_load))) / model.h
        opti.subject_to(ca.vec(residual) == 0)
        if c.action_limit is not None:
            opti.subject_to(opti.bounded(-c.action_limit, ca.vec(u), c.action_limit))
        error = x - ca.repmat(self.ref, 1, c.n_steps + 1)
        self.cost = c.stage_multiplier * (
            ca.sum2(ca.sum1(error[:, :-1] * (q @ error[:, :-1])))
            + ca.sum2(ca.sum1(u * (r @ u)))
            + c.terminal_weight / c.dt * (error[:, -1].T @ q @ error[:, -1]))
        assert c.gamma == 1
        opti.minimize(self.cost)
        opti.solver('ipopt', {'print_time': False}, dict(
            tol=c.ipopt_tol, constr_viol_tol=c.ipopt_tol, max_iter=c.ipopt_max_iter,
            print_level=c.ipopt_print_level, bound_relax_factor=0., sb='yes'))
        self.opti = opti

    def reference_for_solver(self, model):
        return model.reference_states[0]

    def solve(self, model, initial, guess):
        opti = self.opti
        opti.set_value(self.initial, initial)
        opti.set_value(self.ref, self.reference_for_solver(model))
        opti.set_initial(self.x, guess['X'].T)
        opti.set_initial(self.u, guess['U'].T)
        start = perf_counter()
        solution = opti.solve()
        seconds = perf_counter() - start
        stats = solution.stats()
        controls = solution.value(self.u).T
        start = perf_counter()
        result = model.replay(controls, initial)
        evaluation = perf_counter() - start
        discrepancy = np.max(abs(solution.value(self.x).T - result['X']))
        objective = float(solution.value(self.cost))
        if (not stats['success'] or discrepancy > 1e-7
                or not np.isclose(result['J'], objective, rtol=1e-7, atol=1e-9)):
            raise RuntimeError(f'Replay incompatível: {discrepancy=}, {objective=}, J={result["J"]}')
        return result, dict(status=stats['return_status'], iterations=stats['iter_count'],
                            solve_s=seconds, evaluation_s=evaluation, solver_J=objective,
                            solver_replay_linf=float(discrepancy))


@torch.no_grad()
def feedback(net, model, initial, *, evaluation_clock=False):
    start = perf_counter()
    static = np.array_equal(model.reference_states,
                            np.broadcast_to(model.reference_states[0], model.reference_states.shape))
    reference = net.encode('reference', net.tensor(model.reference_states[0])) if static else None
    t = net.tensor(model.t[:-1]) if evaluation_clock else net.times
    trunk = net.trunk_grid(t)
    states, controls = [initial], []
    inference = perf_counter() - start
    for k in range(model.config.n_steps):
        start_action = perf_counter()
        if not static:
            reference = net.encode('reference', net.tensor(model.reference_states[k]))
        latent = net.encode('state', net.tensor(states[-1])) * reference
        action = net.bound(net.bias + latent @ trunk[k].T).cpu().numpy()
        inference += perf_counter() - start_action
        controls.append(model.bounded_action(action))
        states.append(model.transition(states[-1], controls[-1], k))
    result = model.result(states, controls)
    return result, inference


def pinn_network(model, device, settings):
    t = torch.as_tensor(model.t / model.config.T, device=device)
    start = settings.get('t_exp_start', (2, 8, 32, 128))
    end = settings.get('t_exp_end', (8, 32, 128))
    coordinate = torch.column_stack([t, *[torch.exp(-a*t) for a in start],
                                     *[torch.exp(-a*(1-t)) for a in end]])
    widths = [coordinate.shape[1], *settings.get('hidden', (64, 64)), model.m + model.n]
    layers = []
    for index, (width_in, width_out) in enumerate(zip(widths, widths[1:])):
        layers.append(nn.Linear(width_in, width_out))
        if index < len(widths) - 2:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers).double().to(device), coordinate


def pinn_control(prediction, action_size, limit):
    u = prediction[:-1, :action_size]
    return u if limit is None else limit * torch.tanh(u / limit)


def pinn(plant, model, initial, device, settings=None, initial_checkpoint=None):
    """OCP-PINN discreta com rollout diferenciável e cabeça auxiliar de estado."""
    settings = {} if settings is None else settings
    torch.manual_seed(settings.get('seed', PINN_SEED))
    iterations = settings.get('max_iter', PINN_ITERATIONS)
    grad_tol = settings.get('reporting_gradient_tol', PINN_GRAD_TOL)
    net, coordinate = pinn_network(model, device, settings)
    if initial_checkpoint is not None:
        saved = torch.load(initial_checkpoint, map_location='cpu', weights_only=True)
        net.load_state_dict(saved.get('state_dict', saved), strict=True)
    z0 = torch.as_tensor(initial, device=device)
    parameters = list(net.parameters())
    optim = torch.optim.LBFGS(parameters, max_iter=iterations,
                              lr=settings.get('lr', 1.),
                              history_size=settings.get('history_size', 35),
                              line_search_fn=settings.get('line_search', 'strong_wolfe'),
                              tolerance_grad=settings.get('tolerance_grad', 1e-9),
                              tolerance_change=settings.get('tolerance_change', 1e-13))
    history = []

    def outputs():
        prediction = net(coordinate)
        u = pinn_control(prediction, model.m, model.config.action_limit)
        z = torch.cat((z0[None], prediction[1:, model.m:]))
        return z, u

    def closure():
        optim.zero_grad()
        predicted, u = outputs()
        z = plant.replay(z0[None], u[None])[0]
        objective = plant.cost(z[None], u[None])[0]
        error = predicted - z
        consistency = ((error @ plant.mass * error).sum(-1) / model.config.length).mean()
        loss = objective + settings.get('consistency_weight', 1.) * consistency
        loss.backward()
        gradient = max(float(p.grad.abs().max()) for p in parameters)
        if not np.isfinite(gradient) or not torch.isfinite(loss):
            raise FloatingPointError('Perda ou gradiente OCP-PINN não finito')
        history.append(dict(loss=float(loss.detach()), J=float(objective.detach()),
                            consistency=float(consistency.detach()), grad_linf=gradient))
        return loss

    start = perf_counter()
    optim.step(closure)
    closure()
    training = perf_counter() - start
    state = optim.state[parameters[0]]
    start = perf_counter()
    with torch.no_grad():
        predicted, u = outputs()
        predicted, u = predicted.cpu().numpy(), u.cpu().numpy()
    result = model.replay(u, initial)
    evaluation = perf_counter() - start
    grad = history[-1]['grad_linf']
    status = ('gradiente_atingido' if grad <= grad_tol else
              'limite_iteracoes' if state['n_iter'] >= iterations else 'parada_lbfgs')
    return result, predicted, net, history, dict(
        status=status, iterations=state['n_iter'], training_s=training, evaluation_s=evaluation,
        training_device=str(device),
        grad_linf=grad, prediction_rmse=float(np.sqrt(history[-1]['consistency'])),
        prediction_linf=float(np.max(abs(predicted - result['X']))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--parte', choices=['ipopt', 'pinn', 'tudo'], default='tudo')
    parser.add_argument('--pinn-device', default='cpu', help='cpu, cuda:0, cuda:1 etc.')
    parser.add_argument('--caso-pinn', nargs='+', type=int, choices=range(1, 5),
                        help='Treina apenas os casos indicados com --parte pinn.')
    args = parser.parse_args()
    if args.caso_pinn is not None and args.parte != 'pinn':
        parser.error('--caso-pinn requer --parte pinn')
    device = torch.device(args.pinn_device)
    if args.parte != 'ipopt' and device.type == 'cuda' and (
            not torch.cuda.is_available() or
            (device.index is not None and device.index >= torch.cuda.device_count())):
        parser.error(f'{device} indisponível nesta sessão')
    torch.set_num_threads(1)
    net, plant, model, checkpoint = load_controller(SOURCE / 'best.pt', 'cpu')
    net.requires_grad_(False)
    config = checkpoint['config']
    if args.parte != 'ipopt':
        plant.to(device)
    records = cases(config, model)
    out = ROOT / 'dados'
    out.mkdir(exist_ok=True)
    signature = hashlib.sha256((sha(SOURCE / 'best.pt') + sha(Path(__file__)) +
                                sha(ROOT.parent / 'nonlinear_magnetic_model.py') +
                                sha(ROOT.parent / 'magnetic_diffusion_numeric.py') +
                                sha(ROOT.parent / 'mionet_supervised.py') +
                                sha(ROOT.parent / 'operator_config.py')).encode()).hexdigest()
    dump(ROOT / 'configuracao.json', dict(
        problem=asdict(model.config), beta=model.beta, mionet=config,
        checkpoint='../results_mionet_supervised_full/best.pt',
        checkpoint_sha256=sha(SOURCE / 'best.pt'), checkpoint_epoch=checkpoint['metrics']['epoch'],
        dataset_sha256=sha(SOURCE / 'dataset.npz'), evaluation_seed=SEED, pinn_seed=PINN_SEED,
        pinn_iterations=PINN_ITERATIONS, pinn_gradient_tolerance=PINN_GRAD_TOL,
        cost_floor=FLOOR, cache_signature=signature,
        pinn=dict(architecture=[8, 64, 64, model.n + model.m], activation='tanh',
                  temporal_exp_start=[2, 8, 32, 128], temporal_exp_end=[8, 32, 128],
                  dtype='float64', lbfgs_history=35, lbfgs_tolerance_grad=1e-9,
                  lbfgs_tolerance_change=1e-13, state_consistency_weight=1.,
                  line_search='strong_wolfe'),
        versions=dict(torch=str(torch.__version__), casadi=ca.__version__, numpy=np.__version__)))
    dump(ROOT / 'casos.json', records)
    benchmark = Benchmark(model) if args.parte != 'pinn' else None
    for row in records:
        case = row['case']
        illustrative = row['group'] == 'ilustrativo'
        if args.caso_pinn is not None and (
                not illustrative or int(case.split('_')[-1]) not in args.caso_pinn):
            continue
        initial = np.array(row['z0'])
        model.reference_states[:] = row['ref']
        with torch.no_grad():
            plant.reference.copy_(torch.as_tensor(model.reference_states))
        methods = (['OCP-PINN'] if args.parte == 'pinn' else ['IPOPT', 'MIONet', 'Sem controle'])
        if args.parte == 'tudo' and illustrative:
            methods.append('OCP-PINN')
        for method in methods:
            if method == 'OCP-PINN' and not illustrative:
                continue
            stem = out / f'{case}_{method.replace(" ", "_")}'
            marker = stem.with_suffix('.json')
            if marker.exists() and stem.with_suffix('.npz').exists():
                cached = json.loads(marker.read_text())
                if (cached.get('signature') == signature and cached.get('valid') and
                        (method != 'OCP-PINN' or cached.get('training_device') == str(device))):
                    continue
            arrays = {}
            started = perf_counter()
            try:
                if method == 'IPOPT':
                    zero = model.replay(np.zeros((model.config.n_steps, model.m)), initial)
                    result, status = benchmark.solve(model, initial, zero)
                    if case == 'caso_1':
                        original = solve_nonlinear_ipopt(model, initial)
                        np.testing.assert_allclose(original['J'], result['J'], rtol=1e-8)
                        status['original_repo_J'] = original['J']
                elif method == 'MIONet':
                    result, inference = feedback(net, model, initial)
                    status = dict(status='executado', inference_s=inference,
                                  evaluation_s=perf_counter() - started)
                elif method == 'OCP-PINN':
                    result, prediction, fitted, history, status = pinn(plant, model, initial, device)
                    arrays['pinn_prediction'] = prediction
                    torch.save(fitted.state_dict(), stem.with_suffix('.pt'))
                    dump(stem.with_name(stem.name + '_historico.json'), history)
                else:
                    result = model.replay(np.zeros((model.config.n_steps, model.m)), initial)
                    status = dict(status='executado', evaluation_s=perf_counter() - started)
                arrays.update({key: result[key] for key in (
                    'X', 'U', 'magnetic_field', 'reference_magnetic_field', 'cumulative_cost')})
                for value in arrays.values():
                    if not np.isfinite(value).all():
                        raise FloatingPointError('Trajetória não finita')
                with stem.with_suffix('.tmp').open('wb') as file:
                    np.savez_compressed(file, **arrays)
                stem.with_suffix('.tmp').replace(stem.with_suffix('.npz'))
                status.update(valid=True, J=result['J'])
            except Exception as error:
                status = dict(valid=False, status='falha', error=str(error),
                              elapsed_s=perf_counter() - started)
            dump(marker, dict(case=case, method=method, signature=signature, **status))
            print(case, method, status, flush=True)


if __name__ == '__main__':
    import sys
    from pathlib import Path

    if '--compare' in sys.argv[1:]:
        here = Path(__file__).resolve().parent
        sys.path.insert(0, str(here.parent))
        from experimentos_linear_brauer import avaliacao_fem
        from execucao import compare

        compare(argparse.ArgumentParser(description=__doc__), avaliacao_fem, 'diffusion_ocp_mionet',
                ('mionet', 'ocp-pinn', 'ipopt', 'uncontrolled'), here / 'polynomial.json',
                here / 'pesos.json', sys.argv[1:])
    elif "--mode" in sys.argv[1:] or any(
            arg.startswith("--mode" + "=") for arg in sys.argv[1:]):
        import argparse

        here = Path(__file__).resolve().parent
        sys.path[:0] = [str((here / path).resolve()) for path in ['..', '../experimentos_linear_brauer']]
        import avaliacao_fem as backend
        from execucao import run

        run(argparse.ArgumentParser(description=__doc__), backend, 'diffusion_ocp_mionet',
                ('mionet', 'ocp-pinn', 'ipopt', 'uncontrolled'), here / 'polynomial.json', here / 'pesos.json', sys.argv[1:])
    else:
        main()
