"""Treino supervisionado e refinamento com os professores próprios de cada planta."""
if __package__:
    from .protocolo import BASE, ROOT, SEEDS, Plant, DifferentiablePlant, Benchmark, problem, ProblemConfig, record, sample
    from .protocolo import pilot, check_disjoint, test_profiles, dump, sha
else:
    from protocolo import BASE, ROOT, SEEDS, Plant, DifferentiablePlant, Benchmark, problem, ProblemConfig, record, sample
    from protocolo import pilot, check_disjoint, test_profiles, dump, sha
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import argparse
import copy
import hashlib
import json
import numpy as np
import torch

from mionet_supervised import SupervisedMIONet, split_tensors, validate
from deeponet_model import runtime


def model_config(protocol, material, horizon):
    settings = copy.deepcopy(BASE)
    settings.pop('evaluation', None)
    settings['problem'] = asdict(problem(protocol['selected']['a_s'], horizon))
    settings['dynamics'] = {'material': material}
    settings['sampling']['seed'] = SEEDS['train']
    settings['dataset'] = dict(train_cases=64 if horizon == 2 else 32,
                               validation_cases=12 if horizon == 2 else 8)
    settings['seeds'] = SEEDS
    settings['training']['seed'] = SEEDS['network']
    if horizon == 10:
        settings['training'].update(epochs=300, validate_every=5, pretrain_learning_rate=.0002,
                                    cases_per_batch=8, snapshots_per_case_epoch=128, edge_snapshots=16)
        settings['refinement'] = dict(epochs=240, steps=24, validate_every=5,
                                      learning_rate=6e-5, min_learning_rate=2e-6, grad_clip=1.,
                                      teacher_mse_weight=1., seed=SEEDS['refinement'])
    return settings


def setup(config, device='auto'):
    target, dtype = runtime(config['training'], device)
    dynamics = config['dynamics']
    options = {key: dynamics[key] for key in ('brauer_coefficients',) if key in dynamics}
    model = Plant(ProblemConfig(**config['problem']), dynamics['material'], **options)
    net = SupervisedMIONet(config, model).to(device=target, dtype=dtype)
    plant = DifferentiablePlant(model).to(device=target, dtype=dtype)
    return net, plant, model


def load_model(path, device='cpu'):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    net, dynamics, model = setup(saved['config'], device)
    net.load_state_dict(saved['state_dict'])
    return net.eval().requires_grad_(False), dynamics, model, saved


def dataset(root, config, model, protocol):
    path = root / 'dataset.npz'
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode() +
                               sha(ROOT/'plantas.py').encode() + sha(ROOT/'protocolo.py').encode()).hexdigest()
    if path.exists():
        with np.load(path) as cached:
            if str(cached['signature']) != signature:
                raise ValueError(f'Dataset incompatível em {path}')
            return dict(cached)
    rows = {
        split: [record(model, split, f'{split}_{i:03}', *sample(config.get('seeds', SEEDS)[split], i, config))
                for i in range(config['dataset'][f'{split}_cases'])]
        for split in ('train', 'validation')
    }
    check_disjoint(protocol['pilot_profiles'], *rows.values(), test_profiles(model))
    dump(root/'perfis_treino_validacao.json', rows)
    arrays = {'signature': np.asarray(signature), 'times': model.t}
    solver = Benchmark(model)
    statuses = []
    for split, profiles in rows.items():
        values = []
        for row in profiles:
            initial = np.array(row['z0'])
            model.reference_states[:] = row['ref']
            result, status = solver.solve(model, initial, solver.guess(model, initial))
            values.append((result['X'], result['U'], result['reference_states'].copy(), result['J']))
            statuses.append(dict(case=row['case'], split=split,
                                 max_B_T=float(abs(result['magnetic_field']).max()),
                                 nu_min=float(result['magnetic_field'].size and
                                              model_reluctivity(model, result['magnetic_field']).min()),
                                 nu_max=float(model_reluctivity(model, result['magnetic_field']).max()),
                                 **status))
            print('professor', statuses[-1], flush=True)
        for key, col in zip(('states', 'controls', 'references', 'costs'), zip(*values)):
            arrays[f'{split}_{key}'] = np.array(col)
    dump(root/'professores.json', statuses)
    np.savez_compressed(path, **arrays)
    return arrays


def model_reluctivity(model, field):
    return model.constitutive_reluctivity(field)


def validate_or_record(net, plant, sample, scale):
    try:
        return {'validation_valid': True, **validate(net, plant, sample, scale)}
    except RuntimeError as error:
        if str(error) != 'Nonfinite validation rollout':
            raise
        return dict(validation_valid=False, validation_cost=None, validation_error=str(error))


def record_training(root, net, config, history, best, row, signature, **source):
    info = dict(phase='refinement' if source else 'supervision', history=history,
                selected=best, training_seconds=row['elapsed_seconds'],
                device=str(net.bias.device), dtype=str(net.bias.dtype),
                gpu=torch.cuda.get_device_name(net.bias.device) if net.bias.is_cuda else None,
                parameters=sum(p.numel() for p in net.parameters()), **source)
    checkpoint = dict(config=config, state_dict=net.state_dict(), metrics=row, dataset_signature=signature)
    if best is row:
        torch.save(checkpoint, root/'best.pt')
    torch.save(checkpoint, root/'last.pt')
    dump(root/'training_metrics.json', info)
    print(json.dumps(row), flush=True)


def supervised(root, config, protocol, target, initial_checkpoint=None):
    settings = config['training']
    torch.manual_seed(settings['seed'])
    net, plant, model = setup(config, target)
    arrays = dataset(root, config, model, protocol)
    signature = str(arrays['signature'])
    train_z, train_r, train_u, _ = split_tensors(net, arrays, 'train')
    val = split_tensors(net, arrays, 'validation')
    if initial_checkpoint is None:
        net.fit_normalization(train_z[:, :-1], train_r[:, 0], config['normalization'])
    else:
        old, _, trained, _ = load_model(initial_checkpoint, target)
        if (old.positions.shape != net.positions.shape or
                not torch.equal(old.positions, net.positions) or
                not torch.equal(old.state_sensors, net.state_sensors) or
                not torch.equal(old.reference_sensors, net.reference_sensors) or
                trained.config.potential_scale != model.config.potential_scale or
                trained.config.current_density_scale != model.config.current_density_scale):
            raise ValueError('Malha, sensores ou escalas incompatíveis com o ajuste da MIONet')
        net.load_state_dict(dict(old.state_dict(), times=net.times), strict=True)
    dump(root/'sensores_normalizadores.json', {key: getattr(net, key).detach().cpu().tolist()
         for key in ('state_sensors', 'reference_sensors', 'state_mean', 'state_scale',
                     'reference_mean', 'reference_scale', 'positions', 'times')})
    optimizer = torch.optim.Adam(net.parameters(), lr=settings['pretrain_learning_rate'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, settings['epochs'], eta_min=settings['min_learning_rate'])
    count = len(net.times)
    time_count = min(count, settings.get('snapshots_per_case_epoch', count))
    edge = min(settings.get('edge_snapshots', 0), time_count // 2)
    all_steps = torch.arange(count, device=net.bias.device)
    case_batch = settings['cases_per_batch']
    time_batch = settings['supervised_batch_size']//case_batch
    scale = config['loss']['control_scale']
    if settings['epochs'] < 1 or time_batch < 1 or not np.isfinite(scale) or scale <= 0:
        raise ValueError('Exigidos epochs positivo, lote por caso não vazio e control_scale positivo')
    best, history = None, []
    started = perf_counter()
    for epoch in range(1, settings['epochs']+1):
        net.train()
        squared_error = net.bias.new_zeros(())
        for indices in torch.randperm(len(train_z), device=net.bias.device).split(case_batch):
            time_order = torch.randperm(count, device=net.bias.device)
            if time_count < count:
                interior = time_order[(time_order >= edge) & (time_order < count-edge)]
                time_order = torch.cat((all_steps[:edge], interior[:time_count-2*edge], all_steps[count-edge:]))
                time_order = time_order[torch.randperm(time_count, device=net.bias.device)]
            for times in time_order.split(time_batch):
                z = train_z[indices[:, None], times]
                u = train_u[indices[:, None], times]
                error = net.snapshots(z, train_r[indices, 0], net.times[times]) - u
                loss = (error / scale).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                squared_error += error.detach().square().sum()
        schedule.step()
        if epoch == 1 or epoch % settings['validate_every'] == 0 or epoch == settings['epochs']:
            net.eval()
            row = dict(epoch=epoch, train_mse=float(squared_error/(len(train_z)*time_count*model.m)),
                       **validate_or_record(net, plant, val, scale), elapsed_seconds=perf_counter()-started)
            history.append(row)
            if row['validation_valid'] and (best is None or row['validation_cost'] < best['validation_cost']):
                best = row
            record_training(root, net, config, history, best, row, signature)


def refine(root, target):
    net, plant, _, checkpoint = load_model(root/'best.pt', target)
    net.requires_grad_(True)
    config = checkpoint['config']
    cfg = config['refinement']
    with np.load(root/'dataset.npz') as data:
        states, refs, controls, _ = split_tensors(net, data, 'train')
        validation = split_tensors(net, data, 'validation')
    destination = root/'refined'
    destination.mkdir(exist_ok=True)
    torch.manual_seed(cfg['seed'])
    rng = np.random.default_rng(cfg['seed'])
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg['learning_rate'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, cfg['epochs'], eta_min=cfg['min_learning_rate'])
    length = cfg['steps']
    count = len(net.times)
    middle_count = count - 2*length
    best, history = None, []
    started = perf_counter()

    def segment(start):
        z, r = states[:, start], refs[:, 0]
        encoded = net.encode('reference', r)
        trunk = net.trunk_grid(net.times[start:start+length])
        value = z.new_zeros(len(z))
        for k, matrix in enumerate(trunk, start):
            u = net.bound(net.bias + (net.encode('state', z)*encoded) @ matrix.T)
            e = z-r
            value = value + plant.weights[k]*((e@plant.Q*e).sum(-1) + (u@plant.R*u).sum(-1))
            z = plant.step(z, u, k)
        if start+length == count:
            e = z-r
            value = value + plant.terminal_multiplier*(e@plant.Q*e).sum(-1)
        return value.mean()

    skipped_updates = 0
    for epoch in range(cfg['epochs']+1):
        objective, middle = None, None
        if epoch:
            net.train()
            middle = int(rng.integers(length, count-2*length+1))
            starts = (0, middle, count-length)
            indices = torch.cat([torch.arange(s, s+length, device=net.bias.device) for s in starts])
            mse = (net.snapshots(states[:, indices], refs[:, 0], net.times[indices])
                   - controls[:, indices]).square().mean()
            loss = (segment(0) + (middle_count/length)*segment(middle) + segment(count-length)
                    + cfg['teacher_mse_weight']*mse)
            optimizer.zero_grad(set_to_none=True)
            if torch.isfinite(loss):
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg['grad_clip'])
                if torch.isfinite(norm):
                    optimizer.step()
                    objective = float(loss.detach())
            if objective is None:
                skipped_updates += 1
                print(f'Atualização ignorada: época {epoch}, janela {middle}', flush=True)
            scheduler.step()
        if epoch % cfg['validate_every'] == 0:
            net.eval()
            row = dict(epoch=epoch, objective=objective, middle_start=middle, skipped_updates=skipped_updates,
                       **validate_or_record(net, plant, validation, 1.), elapsed_seconds=perf_counter()-started)
            history.append(row)
            if row['validation_valid'] and (best is None or row['validation_cost'] < best['validation_cost']):
                best = row
            record_training(destination, net, config, history, best, row,
                            checkpoint['dataset_signature'], source_sha256=sha(root/'best.pt'))


def complete(root, expected):
    path = root/'training_metrics.json'
    return (path.exists() and (root/'best.pt').exists() and
            json.loads(path.read_text())['history'][-1]['epoch'] == expected)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('material', choices=('linear', 'brauer'))
    parser.add_argument('horizon', type=int, choices=(2, 10))
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    protocol = pilot()
    root = ROOT/args.material/f'treino_T{args.horizon}'
    root.mkdir(parents=True, exist_ok=True)
    settings = model_config(protocol, args.material, args.horizon)
    dump(root/'config.json', settings)
    if not complete(root, settings['training']['epochs']):
        supervised(root, settings, protocol, args.device)
    if args.horizon == 10 and not complete(root/'refined', settings['refinement']['epochs']):
        refine(root, args.device)


if __name__ == '__main__':
    import sys
    from pathlib import Path

    if "--mode" in sys.argv[1:] or any(
            arg.startswith("--mode" + "=") for arg in sys.argv[1:]):
        import argparse

        here = Path(__file__).resolve().parent
        sys.path[:0] = [str((here / path).resolve()) for path in ['..']]
        import avaliacao_fem as backend
        from execucao import run

        run(argparse.ArgumentParser(description=__doc__), backend, 'diffusion_ocp_mionet',
                ('mionet', 'ocp-pinn', 'ipopt', 'uncontrolled'), here / 'brauer.json', here / 'pesos.json', sys.argv[1:])
    else:
        main()
