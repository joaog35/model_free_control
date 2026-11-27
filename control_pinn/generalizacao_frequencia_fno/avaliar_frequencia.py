"""Generalização modal em malha fechada da FNO de Brauer."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import platform
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'comparacao_operadores_brauer'))
import avaliar_operadores as brauer
from protocolo import BASE, OLD, sample

np, torch = brauer.np, brauer.torch
M_MIN, N, AMPLITUDE = 6, 100, .05
BASE_SEED, BOOTSTRAP_SEED, RESAMPLES = 20261126, 20261127, 2000


def make_model():
    config = brauer.read(brauer.TRAIN / 'config.json')
    model = brauer.Plant(brauer.ProblemConfig(**config['problem']), config['dynamics']['material'])
    assert (model.material, model.config.T, model.config.dt, model.n, model.m) == ('brauer', 2, .02, 23, 24)
    return model, config['problem']


def make_cases(model, m_max):
    base = [brauer.record(model, 'base', f'base_{i:03}', *sample(BASE_SEED, i))
            for i in range(N)]
    with np.load(brauer.TRAIN / 'dataset.npz') as data:
        splits = [[dict(case=f'{split}_{i}', z0=z, ref=r)
                   for i, (z, r) in enumerate(zip(data[f'{split}_states'][:, 0],
                                                 data[f'{split}_references'][:, 0]))]
                  for split in ('train', 'validation')]
    previous = brauer.read(brauer.HERE / 'casos.json')
    brauer.check_disjoint([*base, *previous], *splits)
    cases = []
    for m in range(M_MIN, m_max + 1):
        for i, row in enumerate(base):
            z, r = row['initial_modes'], row['reference_modes']
            assert m not in z and m not in r
            for group, initial, reference in (
                ('A', {**z, m: AMPLITUDE}, r), ('B', z, {**r, m: AMPLITUDE}),
            ):
                cases.append(brauer.record(model, group, f'fno_m{m:02}_{group}_{i:03}',
                                           initial, reference, m=m, base_id=row['case']))
    return base, cases


def init_worker(cache, signature):
    global worker
    torch.set_num_threads(1)
    model, _ = make_model()
    nets, _, _ = brauer.load_networks(model, 'cpu', ('FNO',))
    policy = brauer.Policy('FNO', nets['FNO'], brauer.DifferentiablePlant(model), 'cpu')
    worker = model, policy, brauer.Benchmark(model), cache, signature


def evaluate(case):
    model, policy, solver, cache, config_signature = worker
    signature = hashlib.sha256((config_signature + json.dumps(
        case, sort_keys=True, allow_nan=False)).encode()).hexdigest()
    ref, status = brauer.benchmark(model, solver, case, cache, signature, signature)
    (states, controls), online = brauer.feedback(model, policy, case)
    row = {key: case[key] for key in ('case', 'm', 'group', 'base_id')}
    row.update(ipopt_valid=ref is not None, ipopt_origin=status['origin'],
               ipopt_status=status['status'], ipopt_error=status.get('error'),
               ipopt_solver_J=status.get('solver_J'),
               ipopt_solver_replay_linf=status.get('solver_replay_linf'),
               fno_valid=online['valid'], fno_status=online['status'],
               fno_error=online['error'], fno_steps=online['steps'])
    costs = {'IPOPT': brauer.cost(model, ref) if ref is not None else {}, 'FNO': {}}
    if online['valid']:
        try:
            result = model.replay(controls, np.asarray(case['z0']))
            np.testing.assert_allclose(states, result['X'], atol=1e-10, rtol=0)
            costs['FNO'] = brauer.cost(model, result)
        except (AssertionError, *brauer.ERRORS) as exc:
            row.update(fno_valid=False, fno_status='falha no replay', fno_error=str(exc))
    for name, cost in costs.items():
        row.update({f'{key}_{name}': cost.get(key) for key in ('J', 'tracking', 'control', 'terminal')})
    j_ref, j_fno = row['J_IPOPT'], row['J_FNO']
    delta = j_fno - j_ref if j_fno is not None and j_ref is not None else None
    gap = 100 * delta / j_ref if delta is not None and j_ref > brauer.FLOOR else None
    row.update(delta_J=delta, gap_pct=gap, gap_valid=gap is not None,
               denominator_below_floor=j_ref is not None and j_ref <= brauer.FLOOR)
    audit = None
    if delta is not None and delta < 0:
        audit = dict(case=case['case'], m=case['m'], group=case['group'],
                     J_FNO=j_fno, J_IPOPT=j_ref, delta_J=delta, gap_pct=gap,
                     ipopt_solver_J=status['solver_J'],
                     ipopt_solver_replay_linf=status['solver_replay_linf'])
        if delta < -1e-8 and (gap is None or gap < -.01):
            for name, start in (('riccati', None), ('fno', controls)):
                candidate, retry = brauer.solve(model, solver, case, start)
                audit[name] = dict(status=retry['status'], error=retry.get('error'),
                                   J=brauer.cost(model, candidate)['J'] if candidate is not None else None,
                                   solver_J=retry.get('solver_J'),
                                   solver_replay_linf=retry.get('solver_replay_linf'))
    return row, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--m-max', type=int, default=12)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, default=HERE)
    args = parser.parse_args()
    model, problem = make_model()
    # Require at least four elements per wavelength (two per half-wave).
    if not M_MIN <= args.m_max <= model.m // 2 or args.workers < 1:
        parser.error(f'Use {M_MIN} <= m-max <= {model.m // 2} e workers >= 1. '
                     'Uma faixa maior requer verificar a convergência espacial.')
    output = args.output.resolve()
    cache = output / 'cache_ipopt'
    cache.mkdir(parents=True, exist_ok=True)
    base, cases = make_cases(model, args.m_max)
    checkpoint = brauer.NEURAL / 'results/fno/last.pt'
    config = checkpoint.with_name('config.json')
    evaluator = brauer.HERE / 'avaliar_operadores.py'
    source_files = [evaluator, brauer.PROTO / 'plantas.py', brauer.PROTO / 'executar.py',
                    brauer.PARENT / 'experimentos_mionet_ocp_pinns/avaliar.py',
                    brauer.PARENT / 'magnetic_diffusion_numeric.py',
                    brauer.PARENT / 'nonlinear_magnetic_model.py']
    versions = dict(python=platform.python_version(), numpy=np.__version__,
                    scipy=brauer.scipy.__version__, casadi=brauer.ca.__version__, torch=str(torch.__version__))
    problem_signature = dict(problem=problem, material=model.material, versions=versions,
                             sources={str(p.relative_to(brauer.REPO)): brauer.digest(p) for p in source_files})
    signature = hashlib.sha256(json.dumps(problem_signature, sort_keys=True).encode()).hexdigest()
    fno_config = brauer.read(config)
    settings = dict(**problem_signature, cache_signature=signature, device='cpu', dtype='float64',
                    workers=args.workers, m_min=M_MIN, m_max=args.m_max, n_base=N, amplitude=AMPLITUDE,
                    base_seed=BASE_SEED, bootstrap_seed=BOOTSTRAP_SEED, resamples=RESAMPLES,
                    sampling={**BASE['sampling'], 'seed': BASE_SEED},
                    sampler_config=str(OLD.relative_to(brauer.REPO)), sampler_config_sha256=brauer.digest(OLD),
                    gap_floor=brauer.FLOOR, fno_spectral_modes=fno_config['fno']['modes'],
                    dataset_signature=fno_config['dataset_signature'],
                    checkpoint=str(checkpoint.relative_to(brauer.REPO)), checkpoint_sha256=brauer.digest(checkpoint),
                    fno_config=str(config.relative_to(brauer.REPO)), fno_config_sha256=brauer.digest(config))
    brauer.write(output / 'configuracao.json', settings)
    brauer.write(output / 'casos.json', dict(base=base, modified=cases))
    rows, audits = [], []
    with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(cache, signature)) as pool:
        for i, (row, audit) in enumerate(pool.map(evaluate, cases, chunksize=5), 1):
            rows.append(row)
            if audit is not None:
                audits.append(audit)
            if i % 100 == 0 or i == len(cases):
                print(f'Casos avaliados: {i}/{len(cases)}', flush=True)
    brauer.write_csv(output / 'casos_individuais.csv', rows)
    brauer.write(output / 'auditoria_gaps_negativos.json', audits)
    from resultados import deliver
    deliver(output, settings, rows, audits)


if __name__ == '__main__':
    main()
