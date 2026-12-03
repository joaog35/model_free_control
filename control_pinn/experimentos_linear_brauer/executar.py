"""Avaliação da planta selecionada, cache por método e verificação temporal."""
from treino import load_model, complete
from protocolo import ROOT, SEEDS, dump, sha, pilot, test_profiles
from plantas import Plant, DifferentiablePlant, Benchmark, problem, reluctivity
from avaliar import feedback, pinn, PINN_GRAD_TOL, PINN_ITERATIONS
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import argparse
import hashlib
import json

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def stem_for(root, case, method):
    return root / f'{case}_{method.replace(" ", "_")}'


def save_npz(path, **arrays):
    with path.with_suffix('.tmp').open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    path.with_suffix('.tmp').replace(path)


def evaluate(root, model, cases, methods, signature, device, nets=None):
    root.mkdir(parents=True, exist_ok=True)
    solver = Benchmark(model) if 'IPOPT' in methods else None
    plant = DifferentiablePlant(model).to(device) if 'OCP-PINN' in methods else None
    for case in cases:
        ident = case['case']
        initial = np.array(case['z0'])
        model.reference_states[:] = case['ref']
        if plant is not None:
            with torch.no_grad():
                plant.reference.copy_(torch.as_tensor(model.reference_states))
        for method in methods:
            if method == 'OCP-PINN' and case['group'] != 'ilustrativo':
                continue
            stem = stem_for(root, ident, method)
            key = signature + (nets[method][1] if nets and method in nets else '')
            if method == 'OCP-PINN':
                key += str(device)
            marker = stem.with_suffix('.json')
            if marker.exists() and stem.with_suffix('.npz').exists():
                cached = json.loads(marker.read_text())
                if cached['valid'] and cached['signature'] == key:
                    continue
            started = perf_counter()
            arrays = {}
            try:
                if method == 'IPOPT':
                    guess = solver.guess(model, initial)
                    guess_s = perf_counter()-started
                    result, status = solver.solve(model, initial, guess)
                    status['guess_s'] = guess_s
                elif method == 'OCP-PINN':
                    result, predicted, fitted, history, status = pinn(plant, model, initial, device)
                    arrays['pinn_prediction'] = predicted
                    torch.save({name: value.cpu() for name, value in fitted.state_dict().items()},
                               stem.with_suffix('.pt'))
                    dump(stem.with_name(stem.name + '_historico.json'), history)
                    status['weights_sha256'] = sha(stem.with_suffix('.pt'))
                elif method == 'Sem controle':
                    result = model.replay(np.zeros((model.config.n_steps, model.m)), initial)
                    status = dict(status='executado', evaluation_s=perf_counter()-started)
                else:
                    result, inference = feedback(nets[method][0], model, initial)
                    status = dict(status='executado', inference_s=inference,
                                  evaluation_s=perf_counter()-started)
                arrays.update({key: result[key] for key in ('X', 'U', 'magnetic_field',
                    'reference_magnetic_field', 'cumulative_cost', 'reference_states')})
                if any(not np.isfinite(array).all() for array in arrays.values()):
                    raise FloatingPointError('Trajetória não finita')
                field = arrays['magnetic_field']
                nu = reluctivity(field, model.material)
                status.update(valid=True, J=result['J'], B_min_T=float(field.min()),
                              B_max_T=float(field.max()), abs_B_min_T=float(abs(field).min()),
                              abs_B_max_T=float(abs(field).max()), nu_min=float(nu.min()),
                              nu_max=float(nu.max()))
                save_npz(stem.with_suffix('.npz'), **arrays)
            except (RuntimeError, ValueError, FloatingPointError, AssertionError) as exc:
                status = dict(valid=False, status='falha', error=str(exc),
                              elapsed_s=perf_counter()-started)
            dump(marker, dict(case=ident, group=case['group'], method=method, signature=key, **status))
            print(ident, method, status, flush=True)


def verification(root, model, cases):
    out = root/'verificacao'
    out.mkdir(exist_ok=True)
    finer = Plant(problem(model.config.potential_scale, dt=.01), model.material)
    solver = Benchmark(finer)
    rows = []
    concordance = []
    plant = DifferentiablePlant(model)
    representatives = {'caso_1', 'caso_4', 'frequencia_020', 'amplitude_006', 'amplitude_011'}
    for case in (row for row in cases if row['case'] in representatives):
        z0 = np.array(case['z0'])
        coarse_ref = case['ref']
        model.reference_states[:] = coarse_ref
        finer.reference_states[:] = coarse_ref
        for method in ('IPOPT', 'OCP-PINN', 'MIONet', 'Sem controle'):
            path = stem_for(root/'dados', case['case'], method).with_suffix('.npz')
            marker = path.with_suffix('.json')
            if not path.exists() or not json.loads(marker.read_text())['valid']:
                continue
            with np.load(path) as coarse:
                control = coarse['U']
                with torch.no_grad():
                    z = plant.replay(torch.as_tensor(z0[None]), torch.as_tensor(control[None]))[0].numpy()
                    plant.reference.copy_(torch.as_tensor(model.reference_states))
                    j = float(plant.cost(torch.as_tensor(z[None]), torch.as_tensor(control[None])))
                replay_z_error = float(abs(z-coarse['X']).max())
                replay_j_error = abs(j-float(coarse['cumulative_cost'][-1]))
                if replay_z_error > 1e-10 or replay_j_error > 1e-8:
                    raise AssertionError((case['case'], method, replay_z_error, replay_j_error))
                concordance.append(dict(case=case['case'], method=method,
                                        max_z=replay_z_error, abs_cost=replay_j_error))
                finer_result = finer.replay(np.repeat(control, 2, axis=0), z0)
                dz = finer_result['X'][::2]-coarse['X']
                db = finer_result['magnetic_field'][::2]-coarse['magnetic_field']
                entry = dict(case=case['case'], method=method, dt_coarse_s=.02, dt_fine_s=.01,
                             integrated_cost_coarse=.02*float(coarse['cumulative_cost'][-1]),
                             integrated_cost_fine=.01*finer_result['J'],
                             max_abs_z=float(abs(dz).max()), max_abs_B_T=float(abs(db).max()),
                             peak_coarse_B_T=float(abs(coarse['magnetic_field']).max()),
                             peak_fine_B_T=float(abs(finer_result['magnetic_field']).max()))
                entry['integrated_cost_delta_pct'] = 100*(entry['integrated_cost_fine'] /
                                                           entry['integrated_cost_coarse']-1)
                rows.append(entry)
                save_npz(stem_for(out, case['case'], method).with_suffix('.npz'),
                         X=finer_result['X'], U=finer_result['U'], B=finer_result['magnetic_field'],
                         cumulative_cost=finer_result['cumulative_cost'])
                if method == 'IPOPT':
                    optimized, status = solver.solve(finer, z0, finer_result)
                    entry.update(reoptimized_integrated_cost=.01*optimized['J'],
                                 reoptimized_status=status['status'], reoptimized_s=status['solve_s'])
                    save_npz(stem_for(out, case['case'], 'IPOPT_reotimizado').with_suffix('.npz'),
                             X=optimized['X'], U=optimized['U'], B=optimized['magnetic_field'],
                             cumulative_cost=optimized['cumulative_cost'])
                print(json.dumps(entry), flush=True)
    dump(out/'sensibilidade.json', rows)
    dump(out/'numpy_pytorch.json', concordance)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('material', choices=('linear', 'brauer'))
    parser.add_argument('part', choices=('benchmark', 'pinn', 'mionet', 'ablacao', 'verificacao'))
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    if args.device == 'auto':
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
        if device.type == 'cuda' and not torch.cuda.is_available():
            parser.error('CUDA indisponível')
    torch.set_num_threads(1)
    protocol = pilot()
    horizon = 10 if args.part == 'ablacao' else 2
    model = Plant(problem(protocol['selected']['a_s'], horizon), args.material)
    cases = test_profiles(model)
    root = ROOT/args.material
    root.mkdir(exist_ok=True)
    if args.part == 'verificacao':
        verification(root, model, cases)
        return
    settings = dict(problem=asdict(model.config), material=model.material, seeds=SEEDS,
                    B_s=protocol['B_s'], pinn=dict(seed=SEEDS['pinn'], dtype='float64',
                        architecture=[8,64,64,47], activation='tanh',
                        t_exp_start=[2,8,32,128], t_exp_end=[8,32,128],
                        initialization='torch.nn.Linear reset_parameters, float32 then float64',
                        optimizer='LBFGS', max_iter=PINN_ITERATIONS, history_size=35, lr=1.0,
                        max_eval=PINN_ITERATIONS*5//4, line_search='strong_wolfe',
                        tolerance_grad=1e-9, tolerance_change=1e-13,
                        reporting_gradient_tol=PINN_GRAD_TOL, consistency_weight=1.))
    assert settings['pinn']['seed'] == 817
    target = root/('ablacao_T10' if horizon == 10 else 'dados')
    target.mkdir(exist_ok=True)
    dump(target/'configuracao.json', settings)
    if horizon == 2:
        dump(root/'casos.json', cases)
    else:
        cases = cases[:4]
    signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode() +
        b''.join(sha(path).encode() for path in [HERE/'plantas.py', HERE/'executar.py',
            HERE.parent/'experimentos_mionet_ocp_pinns'/'avaliar.py'])).hexdigest()
    methods = {'benchmark': ['IPOPT', 'Sem controle'], 'pinn': ['OCP-PINN'],
               'mionet': ['MIONet'], 'ablacao': ['IPOPT', 'Supervisionada', 'Refinada']}[args.part]
    nets = {}
    for method in methods:
        if method not in ('MIONet', 'Supervisionada', 'Refinada'):
            continue
        training = root/f'treino_T{horizon}'
        if method == 'Refinada':
            training /= 'refined'
        expected = {'MIONet': 3000, 'Supervisionada': 300, 'Refinada': 240}[method]
        if not complete(training, expected):
            parser.error(f'Treinamento pendente: {training}')
        path = training/'best.pt'
        net, _, configured_model, _ = load_model(path)
        if configured_model.config != model.config or configured_model.material != model.material:
            raise ValueError('Checkpoint incompatível com a comparação')
        nets[method] = (net, sha(path))
    evaluate(target, model, cases, methods, signature, device, nets)


if __name__ == '__main__':
    import sys
    from pathlib import Path

    selectors = ('--compare', '--config', '--output-dir', '--case')
    if any(arg.split('=', 1)[0] in selectors or arg.split('=', 1)[0].endswith('-weights')
           for arg in sys.argv[1:]):
        import argparse

        here = Path(__file__).resolve().parent
        sys.path[:0] = [str((here / path).resolve()) for path in ['..']]
        import avaliacao_fem as backend
        from execucao import compare

        compare(argparse.ArgumentParser(description=__doc__), backend, 'diffusion_ocp_mionet',
                ('mionet', 'ocp-pinn', 'ipopt', 'uncontrolled'), here / 'brauer.json', here / 'pesos.json', sys.argv[1:])
    else:
        main()
