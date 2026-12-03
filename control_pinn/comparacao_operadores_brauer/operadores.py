"""Operadores da comparação Pontryagin, com buffers originais."""
from functools import cache
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np

from experimentos_linear_brauer import avaliacao_fem as diffusion
from execucao import digest, read, write


@cache
def originals():
    from experimentos_linear_brauer import plantas
    from neural_operators import models, run
    return models, plantas, run


def evaluate(algorithm, config, weights, device, entry):
    if algorithm not in ('pno', 'fno'):
        return diffusion.evaluate(algorithm, config, weights, device, entry)
    import torch
    models, plants, _ = originals()
    saved = torch.load(weights, map_location='cpu', weights_only=True)
    settings = saved.get('config')
    if settings is None:
        settings = read(entry['configuration'] if entry else weights.parent / 'config.json')
    if settings.get('model', algorithm) != algorithm:
        raise ValueError(f'Checkpoint incompatível com {algorithm}')
    if entry and entry['sha256'] != digest(weights):
        raise ValueError('Hash do operador diverge do catálogo')
    torch.set_num_threads(settings['cpu_threads'])
    model, initial = diffusion.make_case(config)
    trained = plants.ProblemConfig(**settings['problem'])
    if config['material'] != 'brauer':
        raise ValueError('O protocolo FNO/PNO usa a planta Brauer')
    geometry = ('length', 'n_elements', 'potential_scale', 'current_density_scale', 'dt', 'T')
    if any(getattr(trained, key) != getattr(model.config, key) for key in geometry):
        raise ValueError('Malha, escala ou relógio incompatível com o operador')
    if not np.all(model.reference_states == model.reference_states[0]):
        raise ValueError('O protocolo FNO/PNO exige referência estática')
    dtype = getattr(torch, settings['dtype'])
    plant = plants.DifferentiablePlant(model).to(device=device, dtype=dtype)
    cls = {'pno': models.PNO, 'fno': models.FNO}[algorithm]
    net = cls(plants.Plant(trained, 'brauer'), settings[algorithm]).to(device=device, dtype=dtype)
    net.load_state_dict(saved['model'], strict=True)
    net.eval().requires_grad_(False)
    ref = torch.as_tensor(model.reference_states[:1], device=device, dtype=dtype)
    clock = torch.as_tensor(model.t / trained.T, device=device, dtype=dtype)
    states, actions = [initial], []
    for k in range(model.config.n_steps):
        z = torch.as_tensor(states[-1][None], device=device, dtype=dtype)
        action = net.action(plant, z, ref, clock[k:k+1], k).detach().cpu().numpy()[0]
        actions.append(model.bounded_action(action))
        states.append(model.transition(states[-1], actions[-1], k))
    result = model.result(states, actions)
    arrays = {key: value for key, value in result.items() if isinstance(value, np.ndarray)}
    arrays['U_physical'] = arrays['U'] * model.config.current_density_scale
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise FloatingPointError('Trajetória do operador não finita')
    return arrays, dict(J=result['J'], J_discrete=result['J_discrete'], J_integral=result['J_integral'],
                        gamma=model.config.gamma, cost_convention=model.config.cost_convention,
                        weights=str(weights), weights_sha256=digest(weights),
                        training_seed=settings['seed'], training_plant='brauer', evaluation_plant='brauer')


def train(algorithm, config, directory, device):
    if algorithm == 'mionet':
        return diffusion.train(algorithm, config, directory, device)
    import torch
    models, plants, trainer = originals()
    if not config.get('training_config'):
        raise ValueError('Informe training_config para treino de FNO ou PNO')
    if config['initialization'] == 'warm_start':
        raise ValueError('O treinador de FNO e PNO aceita scratch ou resume do estado completo')
    settings = read(config['training_config'])
    settings.pop('source', None)
    config['resolved_training'] = settings
    dtype = getattr(torch, settings['dtype'])
    torch.set_num_threads(settings['cpu_threads'])
    torch.manual_seed(settings['seed'])
    model, _ = diffusion.make_case(config)
    if config['material'] != 'brauer':
        raise ValueError('Treinamento FNO/PNO requer a planta Brauer')
    plant = plants.DifferentiablePlant(model).to(device=device, dtype=dtype)
    cls = {'pno': models.PNO, 'fno': models.FNO}[algorithm]
    net = cls(model, settings[algorithm]).to(device=device, dtype=dtype)
    data = {}
    dataset = Path(config['dataset'])
    source_config = read(dataset.with_name('config.json'))
    if (plants.ProblemConfig(**source_config['problem']) != model.config or
            source_config['dynamics']['material'] != model.material or
            tuple(source_config['dynamics'].get('brauer_coefficients', (3.8, 2.17, 396.2)))
            != model.brauer_coefficients):
        raise ValueError('Planta de treino incompatível com a configuração do dataset')
    with np.load(dataset, allow_pickle=False) as source:
        np.testing.assert_allclose(source['times'], model.t, rtol=0, atol=1e-12)
        for split in ('train', 'validation'):
            z, ref, u = [torch.as_tensor(source[f'{split}_{key}'], device=device, dtype=dtype)
                         for key in ('states', 'references', 'controls')]
            torch.testing.assert_close(ref, ref[:, :1].expand_as(ref))
            data[split] = z, ref[:, 0], u
        signature = str(source['signature'])
    if signature != config['dataset_signature']:
        raise ValueError('Assinatura do conjunto de supervisão incompatível')
    for split, (z, ref, u) in data.items():
        cases = len(z)
        if (z.shape != (cases, model.config.n_steps + 1, model.n) or
                ref.shape != (cases, model.n) or
                u.shape != (cases, model.config.n_steps, model.m) or cases < 1):
            raise ValueError(f'Dimensões de estados, referência ou ações incompatíveis em {split}')
        if not all(torch.isfinite(value).all() for value in (z, ref, u)):
            raise ValueError(f'Dados não finitos em {split}')
    clock = torch.as_tensor(model.t / model.config.T, device=device, dtype=dtype)
    settings.update(problem=config['problem'], model=algorithm, dataset_signature=signature)
    write(directory / 'config.json', settings)
    resume_source = config.get('initial_checkpoint')
    if resume_source:
        saved = torch.load(resume_source, map_location='cpu', weights_only=True)
        required = {'config', 'model', 'optimizer', 'history', 'cpu_rng', 'cuda_rng'}
        if not required <= saved.keys():
            raise ValueError('A retomada requer pesos, configuração, otimizador, histórico e RNG')
        old = saved['config']
        if any(old[key] != settings[key] for key in ('problem', 'model', 'dtype', 'dataset_signature')):
            raise ValueError('Checkpoint de retomada incompatível com o problema ou os dados')
        old_options = dict(old[algorithm])
        new_options = dict(settings[algorithm])
        budget = 'rounds' if algorithm == 'pno' else 'epochs'
        old_options.pop(budget)
        if new_options.pop(budget) <= len(saved['history']) or old_options != new_options:
            raise ValueError('Para retomar, amplie rounds/epochs e preserve os demais hiperparâmetros')
        shutil.copyfile(resume_source, directory / 'last.pt')
    args = SimpleNamespace(output=directory, model=algorithm, resume=resume_source is not None)
    trainer.train(args, settings, model, plant, net, data, clock, config['normalization_floor'],
                  torch.device(device))
    return directory / 'last.pt'
