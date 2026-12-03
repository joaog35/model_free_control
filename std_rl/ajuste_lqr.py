"""Ajuste RLS e avaliação da linearização do Van der Pol."""
import sys

import numpy as np

from execucao import ROOT, digest


def modules():
    source = str(ROOT / 'std_rl')
    if source not in sys.path:
        sys.path.insert(0, source)
    import data_gen
    import pol_algs
    return data_gen, pol_algs


def train(algorithm, config, directory, device):
    from execucao import write
    if device != 'cpu':
        raise ValueError('O ajuste RLS roda em CPU')
    if config['initialization'] == 'resume':
        raise ValueError('Ajuste LQR aceita scratch ou warm_start com ganho inicial')
    if algorithm != 'rls':
        raise ValueError(f'{algorithm} não tem etapa de ajuste')
    from section3_lqr import run_experiment

    settings = dict(config.get('training', {}))
    if config['initialization'] == 'warm_start':
        with np.load(config['initial_checkpoint'], allow_pickle=False) as archive:
            settings['initial_gain'] = archive['K'] if 'K' in archive else archive['gains'][-1]
    for key in ('dt', 'mu', 'Q', 'R', 'initial', 'gamma'):
        if key in config:
            settings.setdefault(key, config[key])
    settings.setdefault('T', config['steps'] * config['dt'])
    info, _, psi, psi_zero = run_experiment(**settings)
    gain = info['gains'][-1]
    write(directory / 'training.json', info)
    np.savez_compressed(directory / 'regressors.npz', explored=psi, unexcited=psi_zero)
    path = directory / 'gain.npz'
    np.savez_compressed(path, K=gain)
    return path


def matrices(config):
    from van_der_pol_lin import linearized_vdp_lqr
    q, r = np.array(config.get('Q', [[2., 0.], [0., 2.]])), np.array(config.get('R', [[1.]]))
    plant = linearized_vdp_lqr(config['dt'], mu=config.get('mu', 1.), Q=q, R=r)
    return plant['Ad'], plant['Bd'], q, r


def evaluate(algorithm, config, weights, device, entry):
    if device != 'cpu':
        raise ValueError('A avaliação de LQR roda em CPU')
    data, _ = modules()
    a, b, q, r = matrices(config)
    metadata = {}
    if algorithm == 'riccati':
        gamma = config.get('gamma', 1.)
        gain = data.find_stabilizing_K(np.sqrt(gamma)*a, np.sqrt(gamma)*b, q, r)
    else:
        with np.load(weights, allow_pickle=False) as archive:
            if 'K' in archive:
                gain = archive['K']
            elif 'gains' in archive and algorithm == 'rls':
                gain = archive['gains'][-1]
            else:
                raise ValueError('Esperado ganho K ou sequência histórica gains para RLS')
        metadata.update(weights=str(weights), weights_sha256=digest(weights))
        if entry and entry['sha256'] != metadata['weights_sha256']:
            raise ValueError('Hash do ganho diverge do catálogo')
    if gain.shape != (b.shape[1], a.shape[0]) or not np.isfinite(gain).all():
        raise ValueError(f'Ganho incompatível com a planta: {gain.shape}')
    dt, steps, gamma = config['dt'], config['steps'], config.get('gamma', 1.)
    if not isinstance(steps, int) or steps < 1 or dt <= 0 or not 0 < gamma <= 1:
        raise ValueError('steps deve ser inteiro positivo, dt positivo e gamma em (0, 1]')
    t = np.arange(steps + 1) * dt
    x = np.asarray(config['initial'], dtype=float)
    if x.shape != (a.shape[0],):
        raise ValueError('Dimensão da condição inicial incompatível com A')
    xref = np.asarray(config.get('reference', np.zeros_like(x)), dtype=float)
    states, controls, stages, next_states = data.generate_exploration_data(
        a, b, q, r, gain, steps, 0., x0=x, rng=np.random.default_rng(0),
        reference=xref if 'reference' in config else None)
    states = np.vstack((states, next_states[-1]))
    costs = np.r_[0., np.cumsum(gamma ** np.arange(steps) * stages)]
    arrays = dict(X=states, U=controls, t=t, cumulative_cost=costs,
                  state_error=states-xref, reference=xref)
    return arrays, dict(J=float(costs[-1]), gamma=gamma, **metadata,
                        spectral_radius=float(max(abs(np.linalg.eigvals(a+b@gain)))))
