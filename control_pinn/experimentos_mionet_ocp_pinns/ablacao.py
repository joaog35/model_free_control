"""Ablação pareada dos checkpoints de 10 s nos quatro perfis ilustrativos."""
from avaliar import (Benchmark, ILLUSTRATIVE, ROOT, dump, feedback, load_controller,
                     profile, sha)
from dataclasses import asdict
import json
from time import perf_counter

import numpy as np
import torch


def main():
    torch.set_num_threads(1)
    source = ROOT.parent / 'results_mionet_extended_10'
    output = ROOT / 'ablacao_T10'
    output.mkdir(exist_ok=True)
    networks = {}
    metadata = {}
    models = []
    for label, path in [('supervisionada', source / 'best.pt'),
                        ('refinada', source / 'refined/best.pt')]:
        net, _, model, saved = load_controller(path, 'cpu')
        net.requires_grad_(False)
        networks[label] = net
        models.append(model)
        metadata[label] = dict(path=str(path.relative_to(ROOT.parent)), sha256=sha(path),
                               epoch=saved['metrics']['epoch'])
    base, refined = models
    assert base.config == refined.config and base.beta == refined.beta and base.config.T == 10
    with np.load(source / 'dataset.npz') as data:
        archived = np.concatenate([np.column_stack((data[f'{s}_states'][:, 0],
                                                      data[f'{s}_references'][:, 0]))
                                   for s in ('train', 'validation')])
    config = dict(problem=asdict(base.config), beta=base.beta, checkpoints=metadata,
                  dataset_sha256=sha(source / 'dataset.npz'), code_sha256=sha(ROOT / 'avaliar.py'),
                  ablation_code_sha256=sha(ROOT / 'ablacao.py'),
                  plant_sha256=sha(ROOT.parent / 'nonlinear_magnetic_model.py'))
    marker = output / 'resultados.json'
    if marker.exists() and json.loads(marker.read_text())['config'] == config and all(
            (output / f'caso_{i}_{label}.npz').exists()
            for i in range(1, 5) for label in ('IPOPT', *networks)):
        return
    benchmark = Benchmark(base)
    rows = []
    for i, (initial, reference) in enumerate(ILLUSTRATIVE, 1):
        z, ref = profile(base, initial), profile(base, reference)
        assert not np.any(np.all(np.isclose(archived, np.r_[z, ref], atol=1e-10, rtol=0), axis=1))
        base.reference_states[:] = ref
        zero = base.replay(np.zeros((base.config.n_steps, base.m)), z)
        result, status = benchmark.solve(base, z, zero)
        results = {'IPOPT': (result, status)}
        for label, net in networks.items():
            start = perf_counter()
            result, inference = feedback(net, base, z)
            results[label] = (result, dict(evaluation_s=perf_counter() - start, inference_s=inference))
        for label, (result, status) in results.items():
            np.savez_compressed(output / f'caso_{i}_{label}.npz',
                                **{key: result[key] for key in ('X', 'U', 'cumulative_cost',
                                                                 'magnetic_field', 'reference_magnetic_field')})
            row = dict(case=i, method=label, J=result['J'], **status)
            rows.append(row)
            print(row, flush=True)
    dump(marker, dict(config=config, rows=rows))


if __name__ == '__main__':
    main()
