"""Evaluation-only paired action and FEM hybrid diagnostics; never trains."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from magnetic_diffusion_mionet import load_operator
from magnetic_diffusion_numeric import LinearMagneticModel, rollout_controls, solve_magnetic_ipopt, _result
from mionet_data import FeedbackData
from mionet_dagger import DaggerLabels, checkpoint_sha, select_steps
from mionet_model import reference_windows


def write_csv(path, rows):
    with path.open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--before', default='results_sampling/full/adaptive/mionet.pt')
    p.add_argument('--after', default='results_dagger/full/dagger/mionet.pt')
    p.add_argument('--dataset', default='results_mionet/dataset.npz')
    p.add_argument('--labels', default='results_dagger/pilot/collection/labels.npz')
    p.add_argument('--out', type=Path, default=Path('results_dagger/diagnostics'))
    p.add_argument('--cases', type=int, default=4)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    ops = {key: load_operator(path, 'cpu') for key, path in [('before', a.before), ('after', a.after)]}
    before = ops['before']; data = FeedbackData(a.dataset, before.config, before.plant.numerical)
    for op in ops.values():
        assert op.model.control.architecture == 'additive'
        assert op.config['feedback']['replay_adjoint'] == 'reconstructed'
        assert op.checkpoint_info['dataset_signature'] == str(data.data['signature'])
        for key in ('problem', 'sensors', 'model', 'mionet'):
            assert op.config[key] == before.config[key]
        op.model.eval()
    assert 4 <= a.cases <= 6
    labels = DaggerLabels(a.labels, data)
    training = json.loads((Path(a.after).parent/'training_summary.json').read_text())
    assert training['fine_tuning']['initial_checkpoint_sha'] == checkpoint_sha(a.before)
    assert training['fine_tuning']['dagger_labels'] == len(labels.records)
    assert Path(ops['after'].config['dagger']['labels_path']).resolve() == Path(a.labels).resolve()
    records = [dict(r, partition='training', used_in_finetuning=True) for r in labels.records]
    selected = data.data['validation_indices'][:a.cases]
    rollrows, curves = [], []
    rng = np.random.default_rng(917)
    for case in selected:
        case = int(case); problem = data.cases[case]; model = LinearMagneticModel(problem)
        n = problem.n_steps; switch = int(np.ceil(.1*n))
        windows = reference_windows(problem, before.config['sensors'])
        shape = (before.config['sensors']['reference_times'], before.config['sensors']['reference_points'])
        teacher_u = data.data['U'][case].reshape(n, model.m)
        teacher = rollout_controls(problem, teacher_u)
        np.testing.assert_allclose(teacher['X'], data.data['X'][case], atol=2e-7, rtol=2e-7)
        np.testing.assert_allclose(teacher['J'], data.data['J'][case], atol=1e-7, rtol=1e-7)
        results = {}
        for name, op in ops.items():
            for mode in ('network', 'hybrid'):
                states = [model.initial_state()]; actions = []
                with torch.inference_mode():
                    for k in range(n):
                        u = teacher_u[k] if mode == 'hybrid' and k < switch else op.action(states[-1], windows[k].reshape(shape), problem.T-k*problem.dt)
                        u = model.bounded_action(u); actions.append(u)
                        states.append(model.transition(states[-1], u, k))
                result = _result(model, states, actions)
                assert result['max_dynamics_residual'] < 1e-12
                if mode == 'hybrid':
                    np.testing.assert_allclose(result['X'][:switch+1], teacher['X'][:switch+1], atol=1e-12)
                results[name, mode] = result
            for mode, result in [('ipopt', teacher), ('network', results[name, 'network']), ('hybrid', results[name, 'hybrid'])]:
                effort = problem.stage_multiplier * np.sum(problem.gamma**np.arange(n)*np.einsum('ki,ij,kj->k', result['U'], model.R, result['U']))
                gap = result['J']-teacher['J']; original = results[name, 'network']['J']-teacher['J']
                tol = max(1e-7, 100*problem.ipopt_tol*max(1., abs(teacher['J'])))
                recovery = (results[name, 'network']['J']-results[name, 'hybrid']['J'])/original if original > tol else None
                rollrows.append(dict(case=case, checkpoint=name, mode=mode, total=result['J'], field_tracking=result['J']-effort, control_effort=effort, gap=gap, relative_gap=gap/teacher['J'], recovered_fraction=recovery if mode=='hybrid' else None, numerical_tolerance=tol))
                for k, gapk in enumerate(result['cumulative_cost']-teacher['cumulative_cost']):
                    curves.append(dict(case=case, checkpoint=name, mode=mode, step=k, time=k*problem.dt, accumulated_gap=float(gapk)))
                np.savez_compressed(a.out/f'rollout_{case}_{name}_{mode}.npz', X=result['X'], U=result['U'], cumulative_cost=result['cumulative_cost'])
        for k in select_steps(results['before', 'network']['X'], teacher['X'], model.mass, rng, 4):
            cache = a.out/f'label_validation_{case}_{k}.npz'
            state = results['before', 'network']['X'][k]
            if cache.exists():
                with np.load(cache) as z:
                    assert str(z['before_sha']) == checkpoint_sha(a.before)
                    assert str(z['dataset_sha']) == checkpoint_sha(a.dataset)
                    np.testing.assert_array_equal(z['state'], state)
                    action = z['action'].copy()
            else:
                solution = solve_magnetic_ipopt(problem, x0=state, initial_controls=results['before', 'network']['U'][k:], start=k)
                action = solution['U'][0]
                np.savez_compressed(cache, state=state, action=action, before_sha=checkpoint_sha(a.before), dataset_sha=checkpoint_sha(a.dataset))
            records.append(dict(case=case, step=k, state=state, action=action, partition='validation', used_in_finetuning=False))
            print(f'Validation label case={case} step={k}', flush=True)
        print(f'Finished validation case {case}', flush=True)
    # Reconstruct exact label draws through the selected checkpoint epoch.
    cfg = ops['after'].config
    batch_size = cfg['training']['functions_per_batch'] * cfg['costate']['adjoint_steps_per_batch']
    count = round(batch_size * cfg['dagger']['fraction'])
    usage = np.zeros(len(labels.records), dtype=int)
    draw_rng = np.random.default_rng(cfg['training']['seed'] + 2903)
    for _ in range(ops['after'].checkpoint_info['best_epoch'] * cfg['training']['steps_per_epoch']):
        draw_rng.choice(batch_size, batch_size-count, replace=False)
        usage += np.bincount(draw_rng.integers(0, len(labels.records), size=count), minlength=len(labels.records))
    assert np.all(usage > 0)
    actionrows = []
    for i, r in enumerate(records):
        case, k = r['case'], r['step']; problem = data.cases[case]; model = LinearMagneticModel(problem)
        window = data.windows([case], [k])[0].reshape(shape)
        target = model.bounded_action(data.data['U'][case].reshape(problem.n_steps, -1)[k])
        change = model.bounded_action(r['action'])-target
        for name, op in ops.items():
            optimal_action = model.bounded_action(op.action(data.data['X'][case, k], window, problem.T-k*problem.dt))
            visited_action = model.bounded_action(op.action(r['state'], window, problem.T-k*problem.dt))
            predicted = visited_action-optimal_action
            rms = lambda x: float(np.sqrt(np.mean(x*x)))
            actionrows.append(dict(label=i, case=case, step=k, time=k*problem.dt, partition=r['partition'], used_in_finetuning=r['used_in_finetuning'], draws_through_selected_epoch=int(usage[i]) if i < len(usage) else 0, segment='initial' if k < int(np.ceil(.1*problem.n_steps)) else 'remaining', checkpoint=name, optimal_change=rms(change), optimal_state_error=rms(optimal_action-target), predicted_change=rms(predicted), correction_error=rms(predicted-change)))
    aggregate = []
    for partition in ('training', 'validation'):
        for name in ops:
            for segment in ('initial', 'remaining'):
                rows = [r for r in actionrows if (r['partition'],r['checkpoint'],r['segment'])==(partition,name,segment)]
                aggregate.append(dict(partition=partition, checkpoint=name, segment=segment, labels=len(rows), **{key:float(np.sqrt(np.mean([r[key]**2 for r in rows]))) for key in ('optimal_change','optimal_state_error','predicted_change','correction_error')}))
    write_csv(a.out/'actions.csv', actionrows); write_csv(a.out/'action_summary.csv', aggregate)
    write_csv(a.out/'rollouts.csv', rollrows); write_csv(a.out/'gap_over_time.csv', curves)
    manifest = dict(command='python diagnose_mionet_dagger.py', inputs={s:checkpoint_sha(s) for s in (a.before,a.after,a.dataset,a.labels)}, cases=selected.tolist(), problem=before.config['problem'], after_epoch=ops['after'].checkpoint_info['best_epoch'], training=training['fine_tuning'], aggregation='sqrt(mean of squared spatial RMS across labels); cellwise constant control on uniform mesh', validation_collection='four states per case on frozen before-policy FEM trajectory; suffix IPOPT start=k aligns forcing/reference; never fine-tuned', action_summary=aggregate, rollouts=rollrows)
    (a.out/'results.json').write_text(json.dumps(manifest, indent=2)+'\n')
    make_report(a.out, manifest)
    print(json.dumps(aggregate, indent=2))

def make_report(out, result):
    import os
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/mionet_diagnostics_mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = result['rollouts']
    with (out/'gap_over_time.csv').open() as f:
        curves = list(csv.DictReader(f))
    checkpoints = ('before', 'after')
    fig, axes = plt.subplots(len(result['cases']), 2, figsize=(11, 10), squeeze=False)
    temporal = []
    for i, case in enumerate(result['cases']):
        for j, name in enumerate(checkpoints):
            ax = axes[i,j]
            for mode in ('network', 'hybrid'):
                selected = [r for r in curves if int(r['case'])==case and r['checkpoint']==name and r['mode']==mode]
                times = np.array([float(r['time']) for r in selected])
                gaps = np.array([float(r['accumulated_gap']) for r in selected])
                ax.plot(times, gaps, label=mode)
                if mode == 'hybrid':
                    temporal.append(dict(case=case, checkpoint=name, **{f'gap_t_{t:g}':float(gaps[np.argmin(abs(times-t))]) for t in (.2,.4,1.,2.)}))
            ax.axvline(.2, color='grey', linestyle=':'); ax.axhline(0, color='black', linewidth=.5)
            ax.set(title=f'Caso {case} / {name}', xlabel='t (s)', ylabel='Gap acumulado'); ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(out/'gap_over_time.png', dpi=150); plt.close(fig)
    write_csv(out/'hybrid_gap_landmarks.csv', temporal)
    report = """# Diagnósticos de avaliação da MIONet / DAgger

Execução sem treino, `model.eval()` e inferência sem gradientes. Configuração principal:
T=2 s, dt=0.0025 s, 800 passos, 40 elementos. Troca no passo 80 (t=0.2 s).
Coestado reconstruído, ator aditivo. Casos: primeiros quatro índices da partição
original de validação; nenhum caso foi escolhido pelo resultado.

Antes: `results_sampling/full/adaptive/mionet.pt`.
Depois: `results_dagger/full/dagger/mionet.pt`, época selecionada 440.
Os hashes dos checkpoints, dataset e rótulos estão em `results.json`.
O IPOPT completo é a trajetória original existente, reaplicada no FEM e
verificada contra estados e custo armazenados. Não é necessário resolvê-la novamente.
O híbrido aplica as primeiras 80 ações dessa solução e passa o estado FEM
realmente alcançado à rede. Todas as ações são limitadas antes da transição.
A referência futura e o tempo restante usam o índice original em todas as avaliações.

## Teste 1

48 rótulos históricos em treino e 16 novos rótulos em validação. Cada checkpoint
é avaliado no mesmo par de estados por rótulo. Os novos rótulos são obtidos
reotimizando sufixos a partir dos estados do rollout anterior ao DAgger,
com referência, forçamento e T originais. A seleção usa dois passos iniciais,
um de maior desvio e um posterior; o maior desvio também pode cair no início.
Os 16 rótulos de validação não foram usados para treino nem seleção de checkpoint.
`actions.csv` identifica cada caso/passo, uso no fine-tuning e número de sorteios
até a época selecionada, reconstruído com o RNG e a ordem do código de treino.
Todos os 48 rótulos históricos tiveram sorteios antes da época 440.

RMS espacial: raiz da média dos quadrados nas 40 células uniformes, em unidades
normalizadas de ação (multiplicar por 100000 para A/m²). A agregação abaixo é
raiz da média dos RMS espaciais ao quadrado, com peso igual para cada rótulo.

| Partição | Checkpoint | Trecho | n | Δu* | Erro no estado ótimo | Δu previsto | Erro da correção |
|---|---|---|---:|---:|---:|---:|---:|
"""
    for r in result['action_summary']:
        report += f"| {r['partition']} | {r['checkpoint']} | {r['segment']} | {r['labels']} | {r['optimal_change']:.6f} | {r['optimal_state_error']:.6f} | {r['predicted_change']:.6f} | {r['correction_error']:.6f} |\n"
    report += "\n## Teste 2\n\nCustos na convenção principal `sum`, sem multiplicar por dt. Rastreamento é somente campo magnético (q_potential=0); peso terminal=0. Gap=J−J_IPOPT.\n\n| Caso | Checkpoint | Rollout | J | Campo | Esforço | Gap | Recuperação |\n|---|---|---|---:|---:|---:|---:|---:|\n"
    for r in rows:
        recovery = '—' if r['recovered_fraction'] is None else f"{100*r['recovered_fraction']:.2f}%"
        report += f"| {r['case']} | {r['checkpoint']} | {r['mode']} | {r['total']:.6f} | {r['field_tracking']:.6f} | {r['control_effort']:.6f} | {r['gap']:.6f} | {recovery} |\n"
    report += "\nRecuperação calculada apenas se o gap original excede max(1e-7, 100*tol_IPOPT*max(1,abs(J_IPOPT))).\n\n## Evolução após a troca\n\n| Caso | Checkpoint | Gap t=.2 | Gap t=.4 | Gap t=1 | Gap t=2 |\n|---|---|---:|---:|---:|---:|\n"
    for r in temporal:
        report += f"| {r['case']} | {r['checkpoint']} | {r['gap_t_0.2']:.6f} | {r['gap_t_0.4']:.6f} | {r['gap_t_1']:.6f} | {r['gap_t_2']:.6f} |\n"
    report += "\n![Gap acumulado](gap_over_time.png)\n\n## Leitura\n\n"
    for partition in ('training','validation'):
        for segment in ('initial','remaining'):
            pair = {r['checkpoint']:r for r in result['action_summary'] if r['partition']==partition and r['segment']==segment}
            improvement = 100*(1-pair['after']['correction_error']/pair['before']['correction_error'])
            report += f"Erro da correção em {partition}/{segment}: redução de {improvement:.2f}%.\n\n"
    for name in checkpoints:
        selected = [r for r in rows if r['checkpoint']==name]
        costs = {mode:sum(r['total'] for r in selected if r['mode']==mode) for mode in ('ipopt','network','hybrid')}
        recovery = (costs['network']-costs['hybrid'])/(costs['network']-costs['ipopt'])
        report += f"{name}: médias IPOPT={costs['ipopt']/4:.6f}, rede={costs['network']/4:.6f}, híbrido={costs['hybrid']/4:.6f}; recuperação agregada={100*recovery:.2f}% (razão de somas de gaps).\n\n"
    report += """O DAgger melhorou a resposta aos desvios nos pares medidos, inclusive em validação.
A mudança ótima é relevante e a rede anterior reage pouco. Porém o erro no estado
ótimo de validação aumenta após DAgger, principalmente no restante do horizonte.
Melhor sensibilidade ao desvio não implica melhor ação absoluta em todo estado:
o custo piorou no caso 30. A melhora nos rótulos de treino é maior e não deve ser
interpretada como generalização. Quatro casos e uma coleta não estabelecem robustez
estatística nem isolam o efeito dos rótulos das demais atualizações do fine-tuning.

O híbrido reduz o excesso de custo nos quatro casos antes e depois, mas mantém
um gap substancial. As curvas e os marcos temporais mostram quanto se acumula
novamente após a troca; iniciar próximo à trajetória ótima não elimina os erros
de controle subsequentes.

## Reprodução

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python diagnose_mionet_dagger.py --before results_sampling/full/adaptive/mionet.pt --after results_dagger/full/dagger/mionet.pt --dataset results_mionet/dataset.npz --labels results_dagger/pilot/collection/labels.npz --cases 4 --out results_dagger/diagnostics
```

O comando reaproveita os 16 novos rótulos se o cache e hashes corresponderem.
Use outro `--out` para repetir a reotimização sem cache. Nenhum checkpoint é escrito.
Arquivos: `actions.csv`, `action_summary.csv`, `rollouts.csv`, `gap_over_time.csv`,
`hybrid_gap_landmarks.csv`, `gap_over_time.png`, `results.json` e trajetórias NPZ.
"""
    (out/'REPORT.md').write_text(report)


if __name__ == '__main__':
    main()
