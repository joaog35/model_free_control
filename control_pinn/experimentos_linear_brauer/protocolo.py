"""Perfis compartilhados, piloto independente e metadados."""
if __package__:
    from .plantas import *
else:
    from plantas import *
from experimentos_mionet_ocp_pinns.avaliar import ILLUSTRATIVE, dump, profile, sha
from operator_config import sample_problem
import json
import platform
import scipy

OLD = ROOT.parent / 'results_mionet_supervised_full' / 'config.json'
BASE = json.loads(OLD.read_text())
SEEDS = dict(pilot=86431, train=52731, validation=69433, test=20261123,
             network=10, pinn=817, refinement=51)
OUT = ROOT / 'protocolo.json'


def sample(seed, index, config=None):
    config = BASE if config is None else config
    settings = {**config, 'sampling': {**config['sampling'], 'seed': seed}}
    p = sample_problem(settings, index)
    return dict(zip(p.initial_mode_numbers, p.initial_modes)), dict(zip(p.reference_mode_numbers, p.reference_modes))


def record(model, group, case, initial, ref, **extra):
    return dict(group=group, case=case, initial_modes=initial, reference_modes=ref,
                z0=profile(model, initial).tolist(), ref=profile(model, ref).tolist(), **extra)


def training_profiles(model, protocol, horizon):
    count = {'train': 64, 'validation': 12} if horizon == 2 else {'train': 32, 'validation': 8}
    return {split: [record(model, split, f'{split}_{i:03}', *sample(SEEDS[split], i))
                    for i in range(n)] for split, n in count.items()}


def test_profiles(model):
    rows = [record(model, 'ilustrativo', f'caso_{i}', *pair)
            for i, pair in enumerate(ILLUSTRATIVE, 1)]
    rng = np.random.default_rng(SEEDS['test'])
    offset = 0
    for group, count in [('ID', 100), ('amplitude', 30), ('frequencia', 30)]:
        for i in range(count):
            z, r = sample(SEEDS['test'], offset+i)
            slot = 'initial' if i < count//2 else 'reference'
            modes = z if slot == 'initial' else r
            if group == 'amplitude':
                modes[1] = float(rng.choice([-1, 1])*rng.uniform(1.1, 1.5)
                                 * (1 if slot == 'initial' else .6))
            if group == 'frequencia':
                modes[6] = .05
            rows.append(record(model, group, f'{group}_{i:03}', z, r,
                               modified=None if group == 'ID' else slot))
        offset += count
    for j, c in enumerate(np.linspace(-.9, .9, 15)):
        for i, a in enumerate(np.linspace(-1.5, 1.5, 15)):
            rows.append(record(model, 'grade', f'grade_{j:02}_{i:02}', {1:a, 2:.2},
                               {1:c, 2:-.15}, A=a, C=c))
    return rows


def check_disjoint(*groups):
    seen = []
    for group in groups:
        for row in group:
            pair = np.r_[row['z0'], row['ref']]
            if seen and np.any(np.all(np.isclose(seen, pair, atol=1e-10, rtol=0), axis=1)):
                raise ValueError(f'Par já utilizado: {row["case"]}')
            seen.append(pair)


def pilot():
    if OUT.exists():
        return json.loads(OUT.read_text())
    model = Plant(problem(.001), 'brauer')
    profiles = []
    rng = np.random.default_rng(SEEDS['pilot'])
    for i in range(80):
        z, r = sample(SEEDS['pilot'], i)
        if i % 4 == 1:
            z[1] = float(rng.choice([-1, 1])*rng.uniform(1.1, 1.5))
        if i % 4 == 2:
            r[1] = float(rng.choice([-1, 1])*rng.uniform(.66, .9))
        if i % 4 == 3:
            (z if i % 8 == 3 else r)[6] = .05
        profiles.append(record(model, 'pilot', f'pilot_{i:03}', z, r))
    unit_peaks = [max(abs(model.field(np.array(row['z0']))).max(),
                      abs(model.field(np.array(row['ref']))).max())/.001 for row in profiles]
    candidates = []
    for scale in [.001, .018, .022, .026, .030, .034, .038]:
        peaks = np.array(unit_peaks)*scale
        candidates.append(dict(a_s=scale, max_T=float(peaks.max()), p90_T=float(np.percentile(peaks,90)),
                               peak_nu=float(reluctivity(peaks.max())),
                               p90_peak_nu_ratio=float(reluctivity(np.percentile(peaks,90))/NU0)))
    eligible = [row for row in candidates if row['max_T'] <= 1.85]
    chosen = max(eligible, key=lambda row: row['a_s'])
    if chosen['p90_peak_nu_ratio'] < 1.1:
        raise ValueError('Piloto não alcançou o contraste mínimo')
    trial = Plant(problem(chosen['a_s']), 'brauer')
    solver = Benchmark(trial)
    replay_rows = []
    for i in np.argsort(unit_peaks)[-8:]:
        row = profiles[i]
        initial = np.array(row['z0'])
        trial.reference_states[:] = row['ref']
        zero = trial.replay(np.zeros((trial.config.n_steps, trial.m)), initial)
        optimal, status = solver.solve(trial, initial, solver.guess(trial, initial))
        replay_rows.append(dict(case=row['case'], zero_max_T=float(abs(zero['magnetic_field']).max()),
                               optimal_max_T=float(abs(optimal['magnetic_field']).max()), **status))
    if max(r['optimal_max_T'] for r in replay_rows) > 2:
        raise ValueError('Campo do piloto acima da faixa operacional')
    check_disjoint(profiles, *training_profiles(trial, None, 2).values(), test_profiles(trial))
    data = dict(seeds=SEEDS, selected=chosen, candidates=candidates, pilot_profiles=profiles,
                pilot_replays=replay_rows, B_s=50*chosen['a_s'], sampling=BASE['sampling'],
                versions=dict(python=platform.python_version(), numpy=np.__version__,
                              scipy=scipy.__version__, casadi=ca.__version__, torch=str(torch.__version__),
                              cuda_build=torch.version.cuda, cuda_available=torch.cuda.is_available(),
                              gpu_count=torch.cuda.device_count(), cpu=platform.machine()),
                base_configuration_sha256=sha(OLD))
    dump(OUT, data)
    return data


if __name__ == '__main__':
    p = pilot()
    print(p['selected'], flush=True)
