"""TD3/DDPG com avaliação determinística e ruído de medição reproduzível."""
import sys

import numpy as np

from execucao import ROOT, digest, read


def modules():
    source = str(ROOT / 'deep_rl')
    if source not in sys.path:
        sys.path.insert(0, source)
    import compare_ddpg_td3
    import pendulum_td3
    return compare_ddpg_td3, pendulum_td3


def evaluate(algorithm, config, weights, device, entry):
    if algorithm == 'ipopt':
        return reference(config)
    import torch
    _, pend = modules()
    from eval_controler import load_actor, controller
    from pendulum_evaluate import evaluation_step
    from reselect_td3 import batch_rollout
    from train_ddpg import VanDerPolControlado

    torch.set_num_threads(config.get('cpu_threads', 1))
    saved = torch.load(weights, map_location='cpu', weights_only=True)
    if saved.get('algorithm', algorithm).lower() != algorithm:
        raise ValueError(f'Checkpoint não pertence ao algoritmo {algorithm}')
    meta = saved.get('metadata', {})
    is_pendulum = config['experiment'] == 'pendulum'
    evaluation = config['plant']
    if is_pendulum:
        plant = pend.Pendulum(**evaluation)
        dt, seconds, limit, gamma = plant.dt, plant.T, plant.u_max, plant.gamma
        training_limit = meta.get('plant', {}).get('u_max', limit)
    else:
        dt, seconds, limit, gamma = (evaluation[key] for key in ('dt', 'T', 'action_limit', 'gamma'))
        training_limit = meta.get('action_limit', limit)
    count = round(seconds/dt)
    if count < 1 or not np.isclose(count*dt, seconds) or not 0 < gamma <= 1:
        raise ValueError('Horizonte, passo ou desconto inválido')
    actor = load_actor(str(weights), training_limit, device).eval().requires_grad_(False)
    if is_pendulum and actor.odd_actor:
        actor.reflection_sign = torch.tensor([-1., 1., -1.], device=device)
    initial = np.asarray(config['initial'], dtype=float).reshape(1, 2)
    noise = config.get('measurement', {})
    noise_seed = noise.get('seed', 0)
    sigma = np.asarray(noise.get('sigma', [0., 0.]), dtype=float)
    if sigma.shape != (2,) or (sigma < 0).any() or not np.isfinite(sigma).all():
        raise ValueError('measurement.sigma deve conter dois desvios padrão finitos')
    measurement = np.zeros((count, 1, 2))
    enabled = noise.get('enabled', bool(sigma.any()))
    if not isinstance(enabled, bool):
        raise ValueError('measurement.enabled deve ser true ou false')
    if enabled and sigma.any():
        cases = noise.get('cases', 1)
        reps = noise.get('replicates', 1)
        index = noise.get('case_index', 0)
        replicate = noise.get('replicate', 0)
        if not 0 <= index < cases or not 0 <= replicate < reps:
            raise ValueError('Índice do caso ou da realização de ruído fora do banco')
        rng = np.random.default_rng(noise_seed)
        for start in range(0, count, 256):
            stop = min(start + 256, count)
            block = rng.normal(size=(stop-start, reps, cases, 2))
            measurement[start:stop, 0] = block[:, replicate, index] * sigma
    if is_pendulum:
        from measurement_noise_study import pend_trace
        x, u = pend_trace(actor, plant, initial, measurement,
                          lambda *args: evaluation_step(plant, *args))
        x, u = x[0], u[0]
        stage = sum(plant.stage(x[:-1, 0], x[:-1, 1], u))
    else:
        timed = actor.fc1.in_features == 3

        def policy(observation):
            with torch.no_grad():
                return actor(observation.to(device)).cpu()

        if timed:
            clock = meta.get('steps_per_episode')
            if clock is None or count > clock:
                raise ValueError('Horizonte excede o relógio do ator temporal')
            remaining = iter(1 - np.arange(count) / clock)
            def policy(observation):
                action = controller(observation.numpy()[0], actor, -limit, limit, next(remaining))
                return torch.tensor([action], dtype=torch.float32)
        x, u = batch_rollout(policy, evaluation, initial, seconds,
                             measurement=measurement.astype(np.float32))
        x, u = x[:, 0].astype(float), u[:, 0].astype(float)
        plant = VanDerPolControlado(dt=dt, mu=evaluation['mu'])
        q = np.asarray(evaluation.get('Q', plant.Q))
        stage = np.einsum('ti,ij,tj->t', x[:-1], q, x[:-1]) + evaluation.get('R', plant.R)*u**2
    if not np.isfinite(x).all() or not np.isfinite(u).all():
        raise FloatingPointError('Rollout não finito')
    cumulative = np.r_[0., np.cumsum(dt*gamma**np.arange(count)*stage)]
    checksum = digest(weights)
    if entry and entry['sha256'] != checksum:
        raise ValueError('Hash do ator diverge do catálogo')
    return dict(t=dt*np.arange(count+1), X=x, U=u, cumulative_cost=cumulative,
                state_error=x.copy(), measurement=measurement[:, 0]), dict(
                    J=float(cumulative[-1]), J_gamma=float(cumulative[-1]), J_1=float(dt*stage.sum()),
                    gamma=gamma, measurement_enabled=enabled, measurement_seed=noise_seed, measurement_replicate=noise.get('replicate', 0), training_seed=meta.get('seed'),
                    training_plant=meta.get('plant', {
                        key: meta[key] for key in ('dt', 'mu', 'gamma', 'action_limit') if key in meta}),
                    evaluation_plant=evaluation, weights=str(weights), weights_sha256=checksum)


def reference(config):
    from types import SimpleNamespace
    _, pend = modules()
    plant_settings = config['plant']
    initial = np.asarray(config['initial'], dtype=float)
    if config['experiment'] == 'pendulum':
        from pendulum_evaluate import Reference, warm_starts
        plant = pend.Pendulum(**plant_settings)
        dt, gamma = plant.dt, plant.gamma
        solver = Reference(plant)
        zeros = np.zeros(plant.steps)
        starts = warm_starts(plant, initial, zeros, zeros, solver.gain)
        starts.pop('LQR')
        starts.pop('TD3')
        selected, diagnostics = solver.solve(initial, starts)
        if selected is None:
            raise RuntimeError('IPOPT não obteve uma referência válida para o pêndulo')
        _, name, x, u, *_ = selected
        stage = sum(plant.stage(x[:-1, 0], x[:-1, 1], u))
    else:
        from solve_cost_tables import VdpReference
        from train_ddpg import VanDerPolControlado
        dt, gamma, seconds = (plant_settings[key] for key in ('dt', 'gamma', 'T'))
        count = round(seconds/dt)
        if count < 2 or not np.isclose(count*dt, seconds) or not 0 < gamma <= 1:
            raise ValueError('IPOPT Van der Pol requer ao menos dois passos e desconto em (0, 1]')
        plant = VanDerPolControlado(dt=dt, mu=plant_settings['mu'])
        if (not np.array_equal(np.asarray(plant_settings.get('Q', plant.Q)), plant.Q) or
                plant_settings.get('R', plant.R) != plant.R):
            raise ValueError('A referência Van der Pol usa Q=2I e R=1')
        solver = VdpReference(SimpleNamespace(dt=dt, gamma=gamma, seconds=seconds, plant=plant_settings))
        u0 = np.zeros(count)
        x0 = np.tile(initial, (count+1, 1))
        selected = solver.solve(initial, {'estado_inicial': (x0, u0)}, return_trace=True)
        if selected is None:
            raise RuntimeError('IPOPT não obteve uma referência válida para Van der Pol')
        _, name, x, u = selected
        stage = np.einsum('ti,ij,tj->t', x[:-1], plant.Q, x[:-1]) + plant.R*u**2
        diagnostics = []
    cumulative = np.r_[0., np.cumsum(dt*gamma**np.arange(len(u))*stage)]
    return dict(t=dt*np.arange(len(x)), X=x, U=u, cumulative_cost=cumulative,
                state_error=x.copy()), dict(J=float(cumulative[-1]), J_gamma=float(cumulative[-1]),
                J_1=float(dt*stage.sum()), gamma=gamma, selected_start=name, solver=diagnostics)


def train(algorithm, config, directory, device):
    comparison, pend = modules()
    from td3_fun import TD3Config
    if config['initialization'] == 'resume':
        raise ValueError('Retomada TD3/DDPG exigiria replay e RNG. Use scratch ou warm_start')
    source = config.get('training_config')
    if not source:
        raise ValueError('Informe training_config para o algoritmo escolhido')
    settings = read(source)
    if config['experiment'] == 'pendulum' and not isinstance(settings.get('source'), dict):
        inherited = read(pend.SOURCE)
        inherited['config'] = settings.get('td3', inherited['config'])
        inherited['validation_interval'] = settings.get('validation_interval', inherited['validation_interval'])
        settings['source'] = inherited
    if config['experiment'] == 'vanderpol':
        meta = settings['metadata']
        budget = meta['episodes'] * meta['steps_per_episode']
        if settings.get('budget', budget) != budget:
            raise ValueError('budget deve coincidir com episodes * steps_per_episode')
        settings['budget'] = budget
    config['resolved_training'] = settings
    if algorithm not in comparison.AGENTS:
        raise ValueError(f'{algorithm} não tem etapa de treinamento')
    factory = comparison.AGENTS[algorithm]
    initial_checkpoint = config.get('initial_checkpoint')
    if initial_checkpoint:
        agent_class = factory

        def factory(*args, **kwargs):
            agent = agent_class(*args, **kwargs)
            agent.load_initial_weights(initial_checkpoint)
            return agent

    dest = directory / algorithm
    system = 'pendulum' if config['experiment'] == 'pendulum' else 'vdp'
    measurement = settings.get('measurement', {})
    if measurement.get('enabled'):
        from measurement_noise_study import fit_condition
        if system == 'pendulum':
            seed, gamma = settings['seed'], settings['plant']['gamma']
        else:
            seed, gamma = settings['metadata']['seed'], settings['metadata']['gamma']
        fit_condition(dest, system, config.get('variant', 'custom'), algorithm, seed, device,
                      np.asarray(measurement['sigma'], dtype=float), settings, gamma, True,
                      inherited=settings.get('source'), noise_settings=measurement, agent_factory=factory)
    elif system == 'pendulum':
        pend.train(dest, device, settings['seed'], pend.Pendulum(**settings['plant']),
                   settings['source'], settings['budget'], settings.get('variant'),
                   agent_factory=factory, validation_initials=settings.get('validation'))
    else:
        comparison.vdp_train(dest, factory, TD3Config(**settings['config']), settings['metadata'],
                             ROOT / 'deep_rl' / 'train_td3.py', device, settings['validation'],
                             settings['validation_seconds'], settings['validation_interval'])
    return dest / 'best.pt'
