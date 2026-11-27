"""Fixed-budget three-arm Hamiltonian ablation, with detached two-GPU launcher."""
import argparse
import copy
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

# Host conda defaults to Intel MKL, while this PyTorch build uses libgomp.
os.environ["MKL_THREADING_LAYER"] = "GNU"

ARMS = {'current': (0., 0.), 'minimize': (1., 0.), 'both': (1., 10.)}


def dump(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n'); temporary.replace(path)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm', choices=[*ARMS, 'all', 'report'], default='all')
    p.add_argument('--config', type=Path, default=Path('config_mionet_hamiltonian_full.json'))
    p.add_argument('--checkpoint', type=Path, default=Path('results_sampling/full/adaptive/mionet.pt'))
    p.add_argument('--dataset', type=Path, default=Path('results_mionet/dataset.npz'))
    p.add_argument('--out', type=Path, default=Path('results_hamiltonian/full'))
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--devices', nargs='+', default=['cuda:0','cuda:1'])
    p.add_argument('--launch', action='store_true', help='Detach a supervisor which trains all arms and writes the final report.')
    return p.parse_args()


def command(a):
    return [sys.executable, str(Path(__file__).resolve()), '--config', str(a.config.resolve()),
            '--checkpoint', str(a.checkpoint.resolve()), '--dataset', str(a.dataset.resolve()), '--out', str(a.out.resolve())]


def main():
    a = arguments(); a.out.mkdir(parents=True, exist_ok=True)
    if a.launch:
        if a.arm != 'all': raise ValueError('--launch requires --arm all')
        if (a.out/'launch.json').exists(): raise FileExistsError('Use a fresh output directory; launcher already recorded.')
        with (a.out/'supervisor.log').open('x') as log:
            child = subprocess.Popen(command(a)+['--arm','all','--devices',*a.devices], stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, cwd=Path(__file__).resolve().parent)
        dump(a.out/'launch.json', dict(supervisor_pid=child.pid, devices=a.devices, started_unix=time.time(), command=command(a)+['--arm','all','--devices',*a.devices]))
        print(json.dumps(dict(supervisor_pid=child.pid, status='launched', output=str(a.out.resolve())),indent=2)); return
    if a.arm == 'report':
        report(a); return
    if a.arm == 'all':
        supervise(a); return
    import torch
    from mionet_config import load_mionet_config
    from magnetic_diffusion_mionet import train_operator
    torch.set_num_threads(1)
    cfg = load_mionet_config(a.config)
    cfg['training']['device'] = a.device
    cfg['hamiltonian'].update(zip(('alpha','beta'),ARMS[a.arm]))
    assert not cfg['dagger']['enabled']
    assert cfg['training']['selection_metric']=='mean_cost' and cfg['training']['patience']==0
    directory = a.out/a.arm
    if directory.exists(): raise FileExistsError(directory)
    train_operator(cfg, a.dataset, directory, initial_checkpoint=a.checkpoint)


def supervise(a):
    from mionet_dagger import checkpoint_sha
    from mionet_config import load_mionet_config
    cfg = load_mionet_config(a.config)
    manifest = dict(status='running', started_unix=time.time(), config=cfg, arms=ARMS,
                    source=str(a.checkpoint.resolve()), dataset=str(a.dataset.resolve()),
                    input_hashes={str(p.resolve()):checkpoint_sha(p) for p in (a.config,a.checkpoint,a.dataset)},
                    code_hashes={p:checkpoint_sha(p) for p in ('run_hamiltonian_full.py','magnetic_diffusion_mionet.py','mionet_hamiltonian.py','mionet_config.py')}, jobs={})
    dump(a.out/'manifest.json',manifest)
    pending = list(ARMS); active = {}; handles = []
    try:
        while pending or active:
            for device in a.devices:
                if device in active or not pending: continue
                arm = pending.pop(0); log = (a.out/(arm+'.log')).open('x'); handles.append(log)
                child = subprocess.Popen(command(a)+['--arm',arm,'--device',device], stdout=log, stderr=subprocess.STDOUT)
                active[device]=(arm,child)
                manifest['jobs'][arm]=dict(pid=child.pid,device=device,status='running',started_unix=time.time())
                print(f'Started {arm} on {device}, PID {child.pid}',flush=True)
                dump(a.out/'manifest.json',manifest)
            for device,(arm,child) in list(active.items()):
                code = child.poll()
                if code is None: continue
                manifest['jobs'][arm].update(status='complete' if code==0 else 'failed',exit_code=code,finished_unix=time.time())
                dump(a.out/'manifest.json',manifest); del active[device]
                print(f'Finished {arm}: exit {code}',flush=True)
            time.sleep(5)
        if any(j['exit_code'] for j in manifest['jobs'].values()):
            manifest['status']='failed';dump(a.out/'manifest.json',manifest);raise RuntimeError('One or more arms failed; see per-arm logs.')
        report(a)
        manifest['status']='complete';manifest['finished_unix']=time.time();dump(a.out/'manifest.json',manifest)
    finally:
        for handle in handles: handle.close()


def report(a):
    import numpy as np
    import torch
    from magnetic_diffusion_mionet import load_operator, assess
    from mionet_data import FeedbackData
    from mionet_dagger import checkpoint_sha
    torch.set_num_threads(1)
    manifest=json.loads((a.out/'manifest.json').read_text())
    assert all(checkpoint_sha(path)==digest for path,digest in manifest['input_hashes'].items())
    cfg=manifest['config']; expected=cfg['training']['epochs']*cfg['training']['steps_per_epoch']
    rows=[]; summaries={}; stats=[]
    for arm in ARMS:
        directory=a.out/arm; summary=json.loads((directory/'training_summary.json').read_text());summaries[arm]=summary
        assert summary['fine_tuning']['actor_updates']==expected
        assert summary['fine_tuning']['initial_checkpoint_sha']==manifest['input_hashes'][str(a.checkpoint.resolve())]
        assert summary['fine_tuning']['dagger_profiles']==0
        for which in ('selected','last'):
            op=load_operator(directory/('mionet.pt' if which=='selected' else 'mionet_last.pt'),'cpu')
            data=FeedbackData(a.dataset,op.config,op.plant.numerical)
            for partition in ('validation','test'):
                metrics=[];assess(op.model,op.plant,data,data.data[partition+'_indices'],metrics)
                rows.extend(dict(variant=arm,checkpoint=which,partition=partition,best_epoch=summary['best_epoch'],**r) for r in metrics)
        for r in summary['hamiltonian']['critic_history']:
            stats.append(dict(variant=arm,**r))
    with (a.out/'comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    dump(a.out/'comparison.json',dict(updates_per_arm=expected,rows=rows,summaries=summaries))
    text=f'''# Comparação completa da loss Hamiltoniana

{cfg['training']['epochs']} épocas × {cfg['training']['steps_per_epoch']} passos = {expected} atualizações por variante, sem parada antecipada.
Mesmo checkpoint inicial, seed, normalizações, loss auxiliar e orçamento do ator.
Política anterior congelada durante a rodada; crítico escalar reavaliado a cada época nos braços ativos.
T={cfg['problem']['T']}, dt={cfg['problem']['dt']}, {cfg['problem']['n_elements']} elementos.
Adam novo, LR={cfg['training']['learning_rate']} até {cfg['training']['final_learning_rate']}.
Sem DAgger; alpha/beta: atual=(0,0), minimização=(1,0), ambos=(1,10).
Seleção pelo custo fechado médio nos 12 casos de validação, incluindo a época zero.
Teste reportado depois da seleção. IPOPT do dataset original compatível.
Custos na convenção sum do simulador. Hashes e dispositivos em manifest.json.

'''
    for partition in ('validation','test'):
        text+=f'## {partition}\n\n| Caso | IPOPT | Atual | Minimização | Ambos |\n|---|---:|---:|---:|---:|\n'
        selected=[r for r in rows if r['partition']==partition and r['checkpoint']=='selected']
        for case in [r['case_index'] for r in selected if r['variant']=='current']:
            by={r['variant']:r for r in selected if r['case_index']==case}
            text+=f"| {case} | {by['current']['teacher_cost']:.6f} | {by['current']['cost']:.6f} | {by['minimize']['cost']:.6f} | {by['both']['cost']:.6f} |\n"
        text+='\n| Variante | Época | J selecionado | IPOPT | Gap | J último | Tempo treino (min) |\n|---|---:|---:|---:|---:|---:|---:|\n'
        for arm in ARMS:
            r=summaries[arm][partition]
            last=np.mean([x['cost'] for x in rows if x['variant']==arm and x['checkpoint']=='last' and x['partition']==partition])
            text+=f"| {arm} | {summaries[arm]['best_epoch']} | {r['mean_cost']:.6f} | {r['mean_teacher_cost']:.6f} | {r['mean_cost_gap']:.6f} | {last:.6f} | {summaries[arm]['training_seconds']/60:.2f} |\n"
        base=summaries['current'][partition]['mean_cost']
        for arm in ('minimize','both'):
            text+=f"\nRedução de J de {arm} contra a loss atual: {100*(1-summaries[arm][partition]['mean_cost']/base):.2f}%.\n"
    text+='\n## Estatísticas Hamiltonianas na época selecionada\n\n| Variante | Época | Média ΔH | Média ReLU | Fração positiva | RMSE crítico reservado |\n|---|---:|---:|---:|---:|---:|\n'
    for arm in ('minimize','both'):
        epoch=summaries[arm]['best_epoch']
        if not epoch: continue
        with (a.out/arm/'loss_history.csv').open() as f: hist=list(csv.DictReader(f))
        row=next(r for r in hist if int(r['epoch'])==epoch)
        critic=next(r for r in summaries[arm]['hamiltonian']['critic_history'] if r['epoch']==epoch)
        text+=f"| {arm} | {epoch} | {float(row['hamiltonian_mean']):.8f} | {float(row['hamiltonian_relu']):.8f} | {100*float(row['hamiltonian_positive_fraction']):.2f}% | {critic['critic_holdout_rmse']:.6f} |\n"
    text+='\nAs estatísticas Hamiltonianas são estimativas de minibatches. O RMSE do crítico mede interpolação de continuações de treino temporalmente correlacionadas. Uma seed e uma rodada não estabelecem robustez estatística nem garantias de estabilidade.\n\n## Reprodução\n\n```bash\nOPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_hamiltonian_full.py --launch --out results_hamiltonian/full_repeat\n```\n\nO supervisor usa duas GPUs, registra PIDs/saídas e gera este relatório automaticamente após todos os braços. Pode-se executar cada braço separadamente com --arm current|minimize|both --device cuda:0 e finalizar com --arm report.\n'
    (a.out/'REPORT.md').write_text(text)
    os.environ.setdefault('MPLCONFIGDIR','/tmp/mionet_hamiltonian_full_mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4))
    for arm in ARMS:
        with (a.out/arm/'validation_history.csv').open() as f: h=list(csv.DictReader(f))
        ax.plot([int(r['epoch']) for r in h],[float(r['mean_cost']) for r in h],label=arm)
    ax.axhline(summaries['current']['validation']['mean_teacher_cost'],color='black',linestyle='--',label='IPOPT')
    ax.set(xlabel='Época',ylabel='J fechado médio de validação');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(a.out/'validation.png',dpi=160);plt.close(fig)
    print('Final report:',a.out/'REPORT.md',flush=True)


if __name__=='__main__': main()
