"""130-epoch paired ablations and simulator interventions in a separate run folder."""
import argparse
import copy
import csv
import json
import os
os.environ['MKL_THREADING_LAYER']='GNU'
os.environ.setdefault('MPLCONFIGDIR','/tmp/testes_mionet_atual_mpl')
from pathlib import Path
import subprocess
import sys
import time

ARMS={'A':(0.,0.),'B':(1.,0.),'C':(1.,10.),'D_no_state':(0.,0.)}


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp');temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['all','worker','smoke','intervene','report'],default='all')
    p.add_argument('--out',type=Path,default=Path('results_mionet_atual/rodada_130'))
    p.add_argument('--reference-config',type=Path,default=Path('results_hamiltonian/full_run/both/config_mionet_resolved.json'))
    p.add_argument('--initial',type=Path,default=Path('results_sampling/full/adaptive/mionet.pt'))
    p.add_argument('--dataset',type=Path,default=Path('results_mionet/dataset.npz'))
    p.add_argument('--seed',type=int,default=10)
    p.add_argument('--variant',choices=list(ARMS),default='A')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--devices',nargs='+',default=['cuda:0','cuda:1'])
    p.add_argument('--smoke-worker',action='store_true')
    p.add_argument('--historical-only',action='store_true')
    p.add_argument('--launch',action='store_true')
    return p.parse_args()


def cmd(a):
    return [sys.executable,str(Path(__file__).resolve()),'--out',str(a.out.resolve()),'--reference-config',str(a.reference_config.resolve()),'--initial',str(a.initial.resolve()),'--dataset',str(a.dataset.resolve())]


def prepare(a):
    from mionet_dagger import checkpoint_sha
    root=a.out;root.mkdir(parents=True,exist_ok=True)
    plan=dict(epochs=130,steps_per_epoch=20,seeds=[10,11],competitive_margin=.02,competitive_rule='mean_J_A_seed10 <= 1.02 * min(mean_J_B_seed10, mean_J_C_seed10)',conditional_arm='D_no_state for both seeds if A is competitive in seed10',arms={key:list(value) for key,value in ARMS.items()},reference_config=str(a.reference_config.resolve()),initial=str(a.initial.resolve()),dataset=str(a.dataset.resolve()),input_sha256={str(p.resolve()):checkpoint_sha(p) for p in (a.reference_config,a.initial,a.dataset)},validation_cases=[29,30,9,85,80,31,72,19,4,40,11,0],smoke_epochs=1,smoke_steps=2)
    path=root/'plan.json'
    if path.exists():assert json.loads(path.read_text())==plan
    else:dump(path,plan)
    return plan


def worker(a):
    import torch
    from mionet_config import load_mionet_config
    from magnetic_diffusion_mionet import train_operator
    torch.set_num_threads(1)
    cfg=load_mionet_config(a.reference_config)
    cfg['training'].update(device=a.device,seed=a.seed,epochs=1 if a.smoke_worker else 130,steps_per_epoch=2 if a.smoke_worker else 20,patience=0,selection_metric='mean_cost')
    if a.smoke_worker:cfg['training'].update(validate_every=1,log_every=1)
    alpha,beta=ARMS[a.variant];cfg['hamiltonian'].update(alpha=alpha,beta=beta)
    cfg['dagger'].update(enabled=False,labels_path=None)
    if a.variant=='D_no_state':cfg['loss']['state_weight']=0.
    directory=a.out/('smoke' if a.smoke_worker else f'seed_{a.seed}')/a.variant
    if directory.exists():raise FileExistsError(directory)
    started=time.perf_counter()
    if a.smoke_worker and a.variant=='A':
        from unittest.mock import patch
        with patch('mionet_hamiltonian.HamiltonianRound',side_effect=AssertionError('A must not create a scalar value critic')):
            _,summary=train_operator(cfg,a.dataset,directory,initial_checkpoint=a.initial)
    else:_,summary=train_operator(cfg,a.dataset,directory,initial_checkpoint=a.initial)
    profile=summary['hamiltonian']['profile']
    if a.variant in ('A','D_no_state'):
        assert not profile['created'] and profile['query_calls']==profile['refresh_calls']==profile['scalar_optimizer_updates']==0
        assert not (directory/'value_critic_selected.pt').exists()
    else:
        from mionet_dagger import checkpoint_sha
        pair=torch.load(directory/'value_critic_selected.pt',map_location='cpu',weights_only=True)
        assert pair['actor_sha']==checkpoint_sha(directory/'mionet.pt')
        assert pair['actor_epoch']==summary['best_epoch']
        assert pair['evaluation_epoch']==(summary['best_epoch'] or 1)
        assert profile['scalar_optimizer_updates']==summary['epochs_run']*cfg['hamiltonian']['critic_steps']
    dump(directory/'worker_checks.json',dict(passed=True,whole_worker_seconds=time.perf_counter()-started,scalar_critic_created=profile['created'],selected_critic_pair_verified=bool(alpha or beta)))


def smoke(a):
    for variant in ('A','B','C'):
        directory=a.out/'smoke'/variant
        if (directory/'worker_checks.json').exists():continue
        with (a.out/f'smoke_{variant}.log').open('w') as f:
            subprocess.run(cmd(a)+['--mode','worker','--smoke-worker','--variant',variant,'--device',a.devices[0]],stdout=f,stderr=subprocess.STDOUT,check=True)
    dump(a.out/'smoke_checks.json',dict(passed=True,variants=['A','B','C'],steps=2,epochs=1,scalar_A_not_created=True,critic_pairs_B_C_verified=True))


def supervise(a):
    from mionet_dagger import checkpoint_sha
    plan=prepare(a)
    state=dict(status='smoke',started_unix=time.time(),jobs={},decision=None,code_sha256={p:checkpoint_sha(p) for p in ('testes_mionet_atual.py','intervencoes_mionet.py','magnetic_diffusion_mionet.py','mionet_hamiltonian.py')})
    dump(a.out/'status.json',state)
    smoke(a)
    state['status']='running';dump(a.out/'status.json',state)
    pending=[(10,'A'),(10,'B'),(10,'C'),(11,'A'),(11,'B'),(11,'C')]
    active={};handles=[];decision_done=False;failed=False
    try:
        while pending or active:
            for device in a.devices:
                if device in active or not pending:continue
                seed,variant=pending.pop(0);key=f'seed_{seed}/{variant}'
                directory=a.out/f'seed_{seed}'/variant
                if (directory/'worker_checks.json').exists():
                    state['jobs'][key]=dict(status='complete',reused=True);continue
                log=(a.out/f'seed_{seed}_{variant}.log').open('x');handles.append(log)
                child=subprocess.Popen(cmd(a)+['--mode','worker','--seed',str(seed),'--variant',variant,'--device',device],stdout=log,stderr=subprocess.STDOUT)
                active[device]=(seed,variant,child)
                state['jobs'][key]=dict(pid=child.pid,status='running',device=device,started_unix=time.time())
                print(f'Started {key} on {device}, PID={child.pid}',flush=True)
            for device,(seed,variant,child) in list(active.items()):
                code=child.poll()
                if code is None:continue
                key=f'seed_{seed}/{variant}';state['jobs'][key].update(status='complete' if code==0 else 'failed',exit_code=code,finished_unix=time.time());del active[device]
                if code:failed=True
                print(f'Finished {key}: exit={code}',flush=True)
            paths=[a.out/'seed_10'/v/'training_summary.json' for v in ('A','B','C')]
            if not decision_done and all(p.exists() for p in paths):
                means=[json.loads(p.read_text())['validation']['mean_cost'] for p in paths]
                competitive=means[0]<=1.02*min(means[1:])
                state['decision']=dict(margin=.02,seed=10,cost_A=means[0],best_B_C=min(means[1:]),A_competitive=competitive,extra_state_ablation=competitive)
                dump(a.out/'competitive_decision.json',state['decision'])
                if competitive:pending.extend([(10,'D_no_state'),(11,'D_no_state')])
                decision_done=True
                print('Competitive decision:',state['decision'],flush=True)
            state['pending']=[f'seed_{s}/{v}' for s,v in pending];dump(a.out/'status.json',state)
            time.sleep(5)
        if failed:raise RuntimeError('One or more training arms failed; inspect per-arm logs.')
        state['status']='interventions';dump(a.out/'status.json',state)
        from intervencoes_mionet import execute
        execute(a,historical_only=False)
        state['status']='report';dump(a.out/'status.json',state)
        from relatorio_testes_mionet import report
        report(a)
        state['status']='complete';state['finished_unix']=time.time();dump(a.out/'status.json',state)
    except Exception as exc:
        state['status']='failed';state['error']=repr(exc);dump(a.out/'status.json',state);raise
    finally:
        for f in handles:f.close()


def main():
    a=arguments();a.out.mkdir(parents=True,exist_ok=True)
    if a.launch:
        if (a.out/'launch.json').exists():
            if (a.out/'status.json').exists():raise FileExistsError('Use a fresh output folder.')
            (a.out/'launch.json').rename(a.out/'launch_failed_prepare.json')
            (a.out/'supervisor.log').rename(a.out/'supervisor_failed_prepare.log')
        prepare(a)
        with (a.out/'supervisor.log').open('x') as f:
            child=subprocess.Popen(cmd(a)+['--mode','all','--devices',*a.devices],stdout=f,stderr=subprocess.STDOUT,start_new_session=True,cwd=Path(__file__).resolve().parent)
        dump(a.out/'launch.json',dict(supervisor_pid=child.pid,command=cmd(a)+['--mode','all','--devices',*a.devices],started_unix=time.time()))
        print('Supervisor PID:',child.pid);return
    if a.mode=='worker':worker(a)
    elif a.mode=='smoke':prepare(a);smoke(a)
    elif a.mode=='all':supervise(a)
    elif a.mode=='intervene':
        from intervencoes_mionet import execute
        execute(a,historical_only=a.historical_only)
    elif a.mode=='report':
        from relatorio_testes_mionet import report
        report(a)

if __name__=='__main__':main()
