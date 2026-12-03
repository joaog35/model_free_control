"""Avaliação FEM com a planta do teste e o pré-processamento do checkpoint."""
from dataclasses import asdict
from functools import cache
import json
from pathlib import Path

import numpy as np

from execucao import digest, read, write


@cache
def modules():
    from experimentos_linear_brauer import plantas, treino
    from experimentos_mionet_ocp_pinns import avaliar
    return plantas, treino, avaliar


def make_case(config):
    plants, _, _ = modules()
    parameters = config['problem']
    problem = plants.ProblemConfig(**parameters)
    if problem.dt <= 0 or problem.n_elements < 2 or problem.T < problem.dt:
        raise ValueError('problem requer dt positivo, ao menos dois elementos e um passo')
    if not np.isclose(problem.n_steps * problem.dt, problem.T):
        raise ValueError('problem.T deve ser múltiplo de problem.dt')
    material = config['material']
    if config.get('boundary', [0., 0.]) != [0., 0.]:
        raise ValueError('O FEM arquivado usa potencial nulo nas duas extremidades')
    if material == 'polynomial':
        model = plants.NonlinearMagneticModel(problem, nonlinear_strength=config['beta'])
    else:
        coefficients = config.get('brauer_coefficients', (plants.K1, plants.K2, plants.K3))
        model = plants.Plant(problem, material, coefficients)

    def profile(name, default):
        value = config.get(name)
        if value is None:
            return default
        if isinstance(value, str):
            value = np.load(value, allow_pickle=False)
        if isinstance(value, dict):
            value = sum((float(amplitude) * np.sin(int(mode) * np.pi * model.x[1:-1] /
                         problem.length) for mode, amplitude in value.items()), np.zeros(model.n))
        value = np.asarray(value, dtype=float)
        if value.shape != (model.n,) or not np.isfinite(value).all():
            raise ValueError(f'{name}: esperado vetor finito com {model.n} nós internos')
        return value

    initial = profile('initial', model.initial_state(None))
    if 'reference' in config:
        value = config['reference']
        if isinstance(value, str):
            value = np.load(value, allow_pickle=False)
        if isinstance(value, (list, np.ndarray)) and np.ndim(value) == 2:
            reference = np.asarray(value, dtype=float)
            if reference.shape != model.reference_states.shape or not np.isfinite(reference).all():
                raise ValueError(f'reference: esperada malha espaço-temporal {model.reference_states.shape}')
            model.reference_states[:] = reference
        else:
            model.reference_states[:] = profile('reference', model.reference_states[0])
    return model, initial


def case_metadata(model, initial, material):
    reference = model.reference_states
    if np.array_equal(reference, np.broadcast_to(reference[0], reference.shape)):
        reference = reference[0]
    case = dict(material=material, problem=json.loads(json.dumps(asdict(model.config))),
                beta=getattr(model, 'beta', None), initial=initial.tolist(),
                reference=reference.tolist())
    coefficients = getattr(model, 'brauer_coefficients', (3.8, 2.17, 396.2))
    if material == 'brauer' and coefficients != (3.8, 2.17, 396.2):
        case['brauer_coefficients'] = list(coefficients)
    return case


def evaluate(algorithm, config, weights, device, entry):
    import torch
    plants, trainer, source = modules()
    model, initial = make_case(config)
    material = config['material']
    metadata = {'evaluation_plant': material, 'cost_convention': model.config.cost_convention,
                'gamma': model.config.gamma}
    if weights is not None:
        metadata.update(weights=str(weights), weights_sha256=digest(weights))
        if entry and entry['sha256'] != metadata['weights_sha256']:
            raise ValueError(f'Hash divergente do catálogo em {weights}')
    if algorithm == 'uncontrolled':
        result = model.replay(np.zeros((model.config.n_steps, model.m)), initial)
    elif algorithm == 'ipopt':
        if material == 'polynomial':
            result = source.solve_nonlinear_ipopt(model, initial)
        else:
            solver = plants.Benchmark(model)
            result, solver_status = solver.solve(model, initial, solver.guess(model, initial))
            metadata['solver'] = solver_status
    elif algorithm == 'mionet':
        from mionet_supervised import load_controller
        saved = torch.load(weights, map_location='cpu', weights_only=True)
        dynamics = saved['config']['dynamics']
        if 'material' in dynamics:
            net, _, trained, _ = trainer.load_model(weights, device)
            metadata['training_plant'] = dynamics['material']
        else:
            net, _, trained, _ = load_controller(weights, device)
            metadata['training_plant'] = 'polynomial'
        metadata['training_seeds'] = saved['config'].get('seeds', {
            'training': saved['config']['training'].get('seed')})
        net.eval().requires_grad_(False)
        if (not np.array_equal(trained.x, model.x) or
                not np.array_equal(trained.x_control, model.x_control) or
                trained.config.potential_scale != model.config.potential_scale or
                trained.config.current_density_scale != model.config.current_density_scale):
            raise ValueError('Malha ou escalas de potencial/controle incompatíveis com a MIONet')
        if model.t[-2] > trained.config.T + 1e-12:
            raise ValueError('Tempo de consulta excede o horizonte de treinamento da MIONet')
        result, _ = source.feedback(net, model, initial, evaluation_clock=True)
    elif algorithm == 'ocp-pinn':
        saved = torch.load(weights, map_location='cpu', weights_only=True)
        if 'state_dict' not in saved:
            sidecar = weights.with_suffix('.caso.json')
            if entry and 'metadata' in entry:
                sidecar = entry['metadata']
            if not sidecar.is_file():
                raise ValueError(f'OCP-PINN de pesos puros requer metadados do caso em {sidecar}')
            saved = dict(state_dict=saved, **read(sidecar))
        training_case = dict(saved['case'])
        reference = np.asarray(training_case['reference'])
        if reference.ndim == 2 and np.array_equal(reference, np.broadcast_to(reference[0], reference.shape)):
            training_case['reference'] = reference[0].tolist()
        trained = plants.ProblemConfig(**training_case['problem'])
        if (trained.length, trained.n_elements, trained.current_density_scale) != (
                model.config.length, model.config.n_elements, model.config.current_density_scale):
            raise ValueError('Malha ou escala do controle incompatível com a OCP-PINN')
        # A rede recebe t/T de treino. O replay mantém o relógio físico.
        from types import SimpleNamespace
        clock = SimpleNamespace(config=trained, t=model.t, n=model.n, m=model.m)
        net, coords = source.pinn_network(clock, device, saved['pinn'])
        net.load_state_dict(saved['state_dict'], strict=True)
        net.eval().requires_grad_(False)
        with torch.no_grad():
            prediction = net(coords)
            u = source.pinn_control(prediction, model.m, trained.action_limit)
        result = model.replay(u.cpu().numpy(), initial)
        # A condição inicial imposta no treino é registrada à parte.
        result['pinn_state_prediction'] = prediction[1:, model.m:].cpu().numpy()
        test_case = case_metadata(model, initial, material)
        metadata.update(training_case=training_case, training_plant=training_case['material'],
                        training_seed=saved['pinn'].get('seed', 817),
                        extrapolated_time=bool(model.t[-2] > trained.T + 1e-12),
                        open_loop='transferencia_replay' if test_case != training_case else 'caso_original')
    else:
        raise ValueError(f'Algoritmo de difusão inválido: {algorithm}')
    arrays = {key: value for key, value in result.items() if isinstance(value, np.ndarray)}
    arrays['U_physical'] = arrays['U'] * model.config.current_density_scale
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise FloatingPointError('A trajetória ou seus diagnósticos contêm valores não finitos')
    metadata.update(J=result['J'], J_discrete=result['J_discrete'], J_integral=result['J_integral'],
                    max_dynamics_residual=result['max_dynamics_residual'])
    return arrays, metadata


def train(algorithm, config, directory, device):
    import torch
    plants, trainer, source = modules()
    if config['initialization'] == 'resume':
        raise ValueError('Este treinamento aceita scratch ou warm_start. Pesos não restauram o otimizador')
    initial_checkpoint = config.get('initial_checkpoint')
    if algorithm == 'mionet':
        if not config.get('training_config'):
            raise ValueError('Informe training_config para o treino da MIONet')
        source_config = Path(config['training_config'])
        training = read(source_config)
        config['resolved_training'] = training
        if training['dynamics'].get('material') is None:
            from mionet_supervised import train as train_original

            evaluation = training['evaluation']
            teacher = Path(evaluation['deeponet_checkpoint']).expanduser()
            if not teacher.is_absolute():
                # The published supervised configuration predates JSON-relative paths.
                archived_config = Path(__file__).resolve().parents[1] / 'results_mionet_supervised_full/config.json'
                origin = archived_config.parents[1] if source_config == archived_config else source_config.parent
                evaluation['deeponet_checkpoint'] = str((origin / teacher).resolve())
            train_original(training, directory, device, initial_checkpoint)
        else:
            protocol = read(config['training_protocol'])
            write(directory / 'training_config.json', training)
            trainer.supervised(directory, training, protocol, device, initial_checkpoint)
        if config.get('refine', False):
            trainer.refine(directory, device)
            return directory / 'refined' / 'best.pt'
        return directory / 'best.pt'
    if algorithm != 'ocp-pinn':
        raise ValueError(f'{algorithm} não tem etapa de treinamento')
    model, initial = make_case(config)
    material = config['material']
    if config.get('boundary', [0., 0.]) != [0., 0.]:
        raise ValueError('O FEM arquivado usa potencial nulo nas duas extremidades')
    if material == 'polynomial':
        plant = plants.DifferentiableNonlinearMagneticModel(model)
    else:
        plant = plants.DifferentiablePlant(model)
    settings = config.get('pinn', {})
    _, _, fitted, history, status = source.pinn(
        plant.to(device), model, initial, device, settings, initial_checkpoint)
    path = directory / 'ocp-pinn.pt'
    torch.save(dict(state_dict={key: value.cpu() for key, value in fitted.state_dict().items()},
                    case=case_metadata(model, initial, material), pinn=settings,
                    history=history, status=status), path)
    write(directory / 'training.json', {'history': history, 'status': status})
    return path
