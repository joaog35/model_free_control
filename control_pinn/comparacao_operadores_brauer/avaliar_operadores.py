"""Avaliação congelada dos operadores de realimentação para Brauer T=2."""
import os
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter_ns
import warnings

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
PROTO = PARENT / 'experimentos_pontryagin'
NEURAL = PARENT / 'neural_operators'
SOURCE = PROTO / 'brauer'
TRAIN = SOURCE / 'treino_T2'
REPO = PARENT.parent
sys.path[:0] = [str(PARENT), str(PROTO), str(NEURAL)]
from plantas import Benchmark, DifferentiablePlant, Plant, ProblemConfig, ca
from protocolo import SEEDS, record, check_disjoint, test_profiles
from avaliar import FLOOR
from treino import load_model
from models import FNO, PNO
from executar import save_npz
import scipy

NETWORKS = ('MIONet', 'PNO', 'FNO')
METHODS = ('IPOPT', *NETWORKS)
GROUPS = ('ID', 'amplitude', 'frequencia')
LIMIT_A, LIMIT_C = 1., .6
REPEATS, SAMPLES, TIMING_SEED = 3, 4, 20261125
ERRORS = (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError)


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        columns = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def cases_for(model, config):
    original = SOURCE / 'casos.json'
    cases = read(original) if original.exists() else test_profiles(model)
    illustrative = next((c for c in cases if c['group'] == 'ilustrativo'
                         and len(c['initial_modes']) == len(c['reference_modes']) == 3), None)
    if illustrative is None:
        illustrative = record(model, 'ilustrativo', 'tres_modos',
                              {1: .8, 2: -.3, 3: .15}, {1: .4, 2: .15, 3: -.08})
    cases = [illustrative, *(c for c in cases if c['group'] != 'ilustrativo')]
    with np.load(TRAIN / 'dataset.npz') as archive:
        splits = {}
        for split in ('train', 'validation'):
            splits[split] = [dict(case=f'{split}_{i:03}', z0=z, ref=r)
                             for i, (z, r) in enumerate(zip(archive[f'{split}_states'][:, 0],
                                                           archive[f'{split}_references'][:, 0]))]
    # Compare physical potentials on the shared P1 mesh, where the omitted endpoints are zero.
    def physical(rows):
        return [dict(case=c['case'], z0=np.asarray(c['z0']) * model.config.potential_scale,
                     ref=np.asarray(c['ref']) * model.config.potential_scale) for c in rows]

    check_disjoint(*map(physical, [*splits.values(), cases]))
    expected = { 'ilustrativo': 1, 'ID': 100, 'amplitude': 30, 'frequencia': 30, 'grade': 225 }
    assert all(sum(c['group'] == g for c in cases) == n for g, n in expected.items())
    assert len({c['case'] for c in cases}) == len(cases)
    for c in cases:
        reconstructed = record(model, c['group'], c['case'],
                               {int(k): v for k, v in c['initial_modes'].items()},
                               {int(k): v for k, v in c['reference_modes'].items()})
        for key in ('z0', 'ref'):
            np.testing.assert_allclose(c[key], reconstructed[key], atol=1e-10, rtol=0)
    for group in ('amplitude', 'frequencia'):
        assert all(sum(c['group'] == group and c.get('modified') == slot for c in cases) == 15
                   for slot in ('initial', 'reference'))
    for c in (c for c in cases if c['group'] == 'grade'):
        _, j, i = c['case'].split('_')
        np.testing.assert_allclose([c['A'], c['C']],
                                   [np.linspace(-1.5, 1.5, 15)[int(i)],
                                    np.linspace(-.9, .9, 15)[int(j)]], atol=1e-12)
    return cases


def timing_cases(cases):
    rng = np.random.default_rng(TIMING_SEED)
    result = cases[:1]
    for group in (*GROUPS, 'grade'):
        pool = [c for c in cases if c['group'] == group]
        if group in ('amplitude', 'frequencia'):
            for slot in ('initial', 'reference'):
                subset = [c for c in pool if c['modified'] == slot]
                result += [subset[i] for i in rng.choice(len(subset), SAMPLES // 2, replace=False)]
        else:
            result += [pool[i] for i in rng.choice(len(pool), SAMPLES, replace=False)]
    return result


def load_networks(model, device, names=NETWORKS):
    paths = {'MIONet': TRAIN / 'best.pt',
             **{m: NEURAL / 'results' / m.lower() / 'last.pt' for m in ('PNO', 'FNO')}}
    nets, info = {}, {}
    archive = TRAIN / 'dataset.npz'
    with np.load(archive) as source:
        signature = str(source['signature'])
    for name in names:
        path = paths[name]
        if name == 'MIONet':
            net, _, configured, saved = load_model(path, device)
            config = saved['config']
            assert configured.config == model.config and configured.material == model.material
            assert saved['dataset_signature'] == signature
            log = read(TRAIN / 'training_metrics.json')
            offline = dict(seconds=log['training_seconds'], device=log['device'], gpu=log['gpu'],
                           epochs=log['history'][-1]['epoch'], selected_epoch=saved['metrics']['epoch'],
                           selection_seconds=saved['metrics']['elapsed_seconds'])
        else:
            config = read(path.parent / 'config.json')
            assert config['problem'] == read(TRAIN / 'config.json')['problem']
            assert config['dataset_signature'] == signature
            assert (PARENT / config['source']).resolve() == TRAIN.resolve()
            assert config['dtype'] == 'float64'
            saved = torch.load(path, map_location='cpu', weights_only=True)
            cls = PNO if name == 'PNO' else FNO
            net = cls(model, config[name.lower()]).to(device, dtype=torch.float64)
            net.load_state_dict(saved['model'])
            log = read(path.parent / 'runtime.json')
            offline = dict(seconds=saved['history'][-1]['training_seconds'],
                           device=log['device'], gpu=log['gpu'], iterations=len(saved['history']))
        nets[name] = net.eval().requires_grad_(False)
        assert next(net.parameters()).dtype == torch.float64
        info[name] = dict(path=str(path.relative_to(REPO)), sha256=digest(path),
                          parameters=sum(p.numel() for p in net.parameters()),
                          configuration=str((path.parent / 'config.json').relative_to(REPO)),
                          offline=offline)
    return nets, info, signature


class Policy:
    def __init__(self, name, net, plant, device):
        self.name, self.net, self.plant, self.device = name, net, plant, device
        self.clock = torch.arange(plant.problem.n_steps, device=device, dtype=torch.float64)
        self.clock /= plant.problem.n_steps

    def sync(self):
        if str(self.device).startswith('cuda'):
            torch.cuda.synchronize(self.device)

    def prepare(self, r):
        r = torch.as_tensor(r, dtype=torch.float64, device=self.device)[None]
        if self.name == 'MIONet':
            return self.net.encode('reference', r), self.net.trunk_grid(self.net.times)
        return r

    def action(self, z, prepared, k):
        z = torch.as_tensor(z, dtype=torch.float64, device=self.device)[None]
        if self.name == 'MIONet':
            ref, trunk = prepared
            latent = self.net.encode('state', z) * ref
            action = self.net.bound(self.net.bias + latent @ trunk[k].T)
        else:
            action = self.net.action(self.plant, z, prepared, self.clock[k:k+1], k)
        return action[0].cpu().numpy()


def set_case(model, case):
    model.reference_states[:] = case['ref']
    return np.asarray(case['z0'], dtype=np.float64)


@torch.inference_mode()
def feedback(model, policy, case):
    initial = set_case(model, case)
    states, controls = [initial], []
    action_ns, plant_ns, prep_ns = 0, 0, 0
    attempts = 0
    error = None
    policy.sync()
    beginning = perf_counter_ns()
    try:
        start = perf_counter_ns()
        try:
            prepared = policy.prepare(model.reference_states[0])
            policy.sync()
        finally:
            prep_ns = perf_counter_ns() - start
        for k in range(model.config.n_steps):
            attempts += 1
            start = perf_counter_ns()
            try:
                u = policy.action(states[-1], prepared, k)
                policy.sync()
                if u.shape != (model.m,) or not np.isfinite(u).all():
                    raise FloatingPointError(f'Ação inválida no passo {k}')
            finally:
                action_ns += perf_counter_ns() - start
            start = perf_counter_ns()
            try:
                with np.errstate(over='raise', invalid='raise'):
                    z = model.transition(states[-1], u, k)
                if not np.isfinite(z).all():
                    raise FloatingPointError(f'Estado inválido no passo {k}')
            finally:
                plant_ns += perf_counter_ns() - start
            controls.append(u)
            states.append(z)
    except ERRORS as exc:
        error = str(exc)
    total_ns = perf_counter_ns() - beginning
    timing = dict(valid=error is None, status='executado' if error is None else 'falha',
                  error=error, steps=len(controls), attempts=attempts,
                  action_ms=(action_ns + prep_ns) / (attempts * 1e6) if attempts else None,
                  inference_ms=(action_ns + prep_ns) / 1e6, prep_ms=prep_ns / 1e6,
                  plant_ms=plant_ns / 1e6, total_ms=total_ns / 1e6,
                  overhead_ms=(total_ns - action_ns - prep_ns - plant_ns) / 1e6)
    return (np.array(states), np.array(controls)), timing


def check_benchmark(result, status):
    if (not np.isfinite(result['X']).all() or not np.isfinite(result['U']).all()
            or not np.isfinite(result['J']) or not np.isfinite(status['solver_J'])
            or status['status'] not in ('Solve_Succeeded', 'Solved_To_Acceptable_Level')
            or not 0 <= status['solver_replay_linf'] <= 1e-7
            or not np.isclose(result['J'], status['solver_J'], rtol=1e-7, atol=1e-9)):
        raise ValueError('IPOPT incompatível com replay')


def from_cache(model, case, directory, signature):
    stem = directory / f"{case['case']}_IPOPT"
    status = read(stem.with_suffix('.json'))
    if (not status['valid'] or status['signature'] != signature
            or status['case'] != case['case'] or status['group'] != case['group']
            or status['method'] != 'IPOPT'):
        raise ValueError('Metadados do cache incompatíveis')
    initial = set_case(model, case)
    with np.load(stem.with_suffix('.npz')) as saved:
        np.testing.assert_allclose(saved['reference_states'], model.reference_states, atol=1e-10, rtol=0)
        result = model.replay(saved['U'], initial)
        np.testing.assert_allclose(result['X'], saved['X'], atol=1e-7, rtol=0)
        np.testing.assert_allclose(result['J'], status['J'], atol=1e-9, rtol=1e-7)
    check_benchmark(result, status)
    return result, status


def solve(model, solver, case, alternate=None):
    initial = set_case(model, case)
    start = perf_counter_ns()
    try:
        if alternate is None:
            guess = solver.guess(model, initial)
        else:
            guess = model.replay(alternate, initial)
        guess_ms = (perf_counter_ns() - start) / 1e6
        result, status = solver.solve(model, initial, guess)
        check_benchmark(result, status)
        elapsed = (perf_counter_ns() - start) / 1e6
        return result, dict(valid=True, total_ms=elapsed, guess_ms=guess_ms, **status)
    except ERRORS as exc:
        return None, dict(valid=False, status='falha', error=str(exc),
                          total_ms=(perf_counter_ns() - start) / 1e6)


def benchmark(model, solver, case, local, signature, archive_signature):
    for source, sig in ((local, signature), (SOURCE / 'dados', archive_signature)):
        try:
            result, status = from_cache(model, case, source, sig)
            return result, {**status, 'origin': 'cache local' if source == local else 'cache original'}
        except (OSError, KeyError, AssertionError, *ERRORS):
            continue
    result, status = solve(model, solver, case)
    if result is not None:
        stem = local / f"{case['case']}_IPOPT"
        save_npz(stem.with_suffix('.npz'), **{k: result[k] for k in ('X', 'U', 'reference_states')})
        write(stem.with_suffix('.json'), dict(case=case['case'], group=case['group'],
                                               method='IPOPT', signature=signature, J=result['J'], **status))
    return result, {**status, 'origin': 'resolvido'}


def cost(model, result):
    c = model.config
    e = result['X'] - model.reference_states
    u = result['U']
    track = c.stage_multiplier * (e[:-1] @ model.Q * e[:-1]).sum()
    effort = c.stage_multiplier * (u @ model.R * u).sum()
    terminal = c.stage_multiplier * c.terminal_weight / c.dt * (e[-1] @ model.Q @ e[-1])
    total = float(result['J'])
    np.testing.assert_allclose(total, track + effort + terminal, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(total, result['cumulative_cost'][-1], atol=1e-10, rtol=0)
    if not np.isfinite(total):
        raise FloatingPointError('Custo não finito')
    return dict(J=total, tracking=float(track), control=float(effort), terminal=float(terminal))


def evaluate(output, model, cases, policies, solver, signature, archive_signature):
    cache = output / 'cache_ipopt'
    cache.mkdir(exist_ok=True)
    metrics, audits = [], []
    trajectory = dict(x_nodes=model.x, x_centers=model.x_control, t=model.t)
    for i, case in enumerate(cases):
        ref, status = benchmark(model, solver, case, cache, signature, archive_signature)
        context = {k: case.get(k) for k in ('case', 'group', 'modified', 'A', 'C')}
        if ref is not None:
            ref_cost = cost(model, ref)
            j_ref = ref_cost['J']
        else:
            ref_cost, j_ref = {}, None
        common = dict(**context, benchmark_valid=ref is not None, J_IPOPT=j_ref,
                      denominator_valid=j_ref is not None and j_ref > FLOOR)
        rows = [dict(**common, method='IPOPT', valid=ref is not None, status=status['status'],
                     origin=status['origin'], error=status.get('error'), **ref_cost,
                     solver_J=status.get('solver_J'), solver_replay_linf=status.get('solver_replay_linf'))]
        results = {'IPOPT': ref}
        for name, policy in policies.items():
            (states, controls), online = feedback(model, policy, case)
            row = dict(**common, method=name, valid=online['valid'], status=online['status'],
                       error=online['error'], steps=online['steps'])
            result = None
            if online['valid']:
                try:
                    result = model.replay(controls, np.asarray(case['z0']))
                    np.testing.assert_allclose(states, result['X'], atol=1e-10, rtol=0)
                    row.update(cost(model, result))
                except (AssertionError, *ERRORS) as exc:
                    row.update(valid=False, status='falha no replay', error=str(exc))
                    result = None
            if result is not None and j_ref is not None:
                delta = row['J'] - j_ref
                row.update(delta_J=delta, gap_pct=100 * delta / j_ref if j_ref > FLOOR else None)
                if delta < 0:
                    audit = dict(case=case['case'], method=name, delta_J=delta,
                                 cached_solver_J=status['solver_J'],
                                 cached_solver_replay_linf=status['solver_replay_linf'])
                    if delta < -1e-8 and row['gap_pct'] is not None and row['gap_pct'] < -.01:
                        standard, standard_status = solve(model, solver, case)
                        alternate, alternate_status = solve(model, solver, case, controls)
                        audit.update(standard_J=standard['J'] if standard is not None else None,
                                     standard_status=standard_status['status'],
                                     restart_J=alternate['J'] if alternate is not None else None,
                                     restart_status=alternate_status['status'])
                    audits.append(audit)
            results[name] = result
            rows.append(row)
        metrics.extend(rows)
        if i == 0:
            trajectory.update(z0=np.array(case['z0']), r=np.array(case['ref']),
                              B_ref=model.field(model.reference_states[0]))
            for name, result in results.items():
                if result is not None:
                    for key in ('X', 'U', 'magnetic_field', 'reference_magnetic_field', 'cumulative_cost'):
                        trajectory[f'{name}_{key}'] = result[key]
            save_npz(output / 'figuras' / 'trajetorias_ilustrativo.npz', **trajectory)
        if i % 50 == 0 or i + 1 == len(cases):
            print(f'Casos avaliados: {i+1}/{len(cases)}', flush=True)
    write_csv(output / 'metricas.csv', metrics)
    write(output / 'metricas.json', metrics)
    write(output / 'auditoria_gaps_negativos.json', audits)


def timing(output, model, selected, policies, solver):
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for policy in policies.values():
            feedback(model, policy, selected[0])
        solve(model, solver, selected[0])
        for case in selected:
            for repeat in range(REPEATS):
                for name, policy in policies.items():
                    _, measurements = feedback(model, policy, case)
                    rows.append(dict(case=case['case'], group=case['group'], repeat=repeat+1,
                                     method=name, **measurements))
                _, status = solve(model, solver, case)
                rows.append(dict(case=case['case'], group=case['group'], repeat=repeat+1,
                                 method='IPOPT', valid=status['valid'], status=status['status'],
                                 error=status.get('error'), solve_ms=1000*status['solve_s']
                                 if status['valid'] else None, guess_ms=status.get('guess_ms'),
                                 replay_ms=1000*status['evaluation_s'] if status['valid'] else None,
                                 total_ms=status['total_ms'], iterations=status.get('iterations')))
    write_csv(output / 'timings.csv', rows)
    write(output / 'timings.json', rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    if args.report_only:
        from relatorio_operadores import generate
        generate(output)
        return
    output.mkdir(parents=True, exist_ok=True)
    (output / 'figuras').mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    original = read(TRAIN / 'config.json')
    model = Plant(ProblemConfig(**original['problem']), original['dynamics']['material'])
    assert (model.config.T, model.config.dt, model.config.gamma, model.n, model.m) == (2, .02, 1, 23, 24)
    assert model.config.cost_convention == 'sum' and model.config.action_limit is None
    cases = cases_for(model, original)
    selected = timing_cases(cases)
    plant = DifferentiablePlant(model).to(args.device)
    start = perf_counter_ns()
    nets, info, dataset_signature = load_networks(model, args.device)
    load_ms = (perf_counter_ns() - start) / 1e6
    policies = {n: Policy(n, net, plant, args.device) for n, net in nets.items()}
    solver = Benchmark(model)
    old = SOURCE / 'dados' / 'configuracao.json'
    cache_config = read(old)
    assert cache_config['problem'] == original['problem'] and cache_config['material'] == model.material
    files = [PROTO / 'plantas.py', PROTO / 'executar.py', PARENT / 'experimentos_mionet_ocp_pinns' / 'avaliar.py']
    legacy = hashlib.sha256(json.dumps(cache_config, sort_keys=True).encode()
                            + b''.join(digest(p).encode() for p in files)).hexdigest()
    signature = hashlib.sha256((legacy + digest(PARENT / 'magnetic_diffusion_numeric.py')).encode()).hexdigest()
    cpu = platform.processor()
    if Path('/proc/cpuinfo').exists():
        cpu = next((line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                    if line.startswith('model name')), cpu)
    teachers = read(TRAIN / 'professores.json')
    data_cost = {split: {key: sum(row[key] for row in teachers if row['split'] == split)
                         for key in ('solve_s', 'evaluation_s')} for split in ('train', 'validation')}
    settings = dict(problem=original['problem'], material=model.material, sampling=original['sampling'],
                    source_cases=str((SOURCE/'casos.json').relative_to(REPO)), dataset_signature=dataset_signature,
                    seed=SEEDS['test'], timing_seed=TIMING_SEED, timing_cases=[c['case'] for c in selected],
                    repeats=REPEATS, gap_floor=FLOOR, limit_A=LIMIT_A, limit_C=LIMIT_C,
                    network_checkpoints=info, checkpoint_load_ms=load_ms, device=args.device,
                    gpu=torch.cuda.get_device_name(args.device) if args.device.startswith('cuda') else None,
                    cpu=cpu, threads=1, batch=1, dtype='float64', python=platform.python_version(),
                    torch=str(torch.__version__), numpy=np.__version__, scipy=scipy.__version__,
                    casadi=ca.__version__, data_cost=data_cost, cache_signature=legacy)
    write(output / 'configuracao.json', settings)
    write(output / 'casos.json', cases)
    write(output / 'caso_ilustrativo.json', cases[0])
    # Verify the original MIONet online adapter against its public single-action entry point.
    with torch.inference_mode():
        base = policies['MIONet']
        c = cases[0]
        prep = base.prepare(np.array(c['ref']))
        expected = base.net.action(c['z0'], c['ref'], model.t[12]).cpu().numpy()
        np.testing.assert_allclose(base.action(np.array(c['z0']), prep, 12), expected, atol=1e-12, rtol=0)
    evaluate(output, model, cases, policies, solver, signature, legacy)
    timing(output, model, selected, policies, solver)


if __name__ == '__main__':
    import sys
    from pathlib import Path

    selectors = ('--compare', '--config', '--output-dir', '--case')
    if any(arg.split('=', 1)[0] in selectors or arg.split('=', 1)[0].endswith('-weights')
           for arg in sys.argv[1:]):
        import argparse

        here = Path(__file__).resolve().parent
        sys.path[:0] = [str((here / path).resolve()) for path in ['..', '../experimentos_linear_brauer']]
        import operadores as backend
        from execucao import compare

        compare(argparse.ArgumentParser(description=__doc__), backend, 'diffusion_operators',
                ('mionet', 'pno', 'fno', 'ipopt', 'uncontrolled'), here / 'operadores.json', here / 'pesos.json', sys.argv[1:])
    else:
        main()
