"""One shared gain-labelled pool; paired A/uniform/gain runs for seeds 10 and 11."""
import argparse
import csv
import json
import os
os.environ['MKL_THREADING_LAYER']='GNU'
os.environ.setdefault('MPLCONFIGDIR','/tmp/dagger_ganho_mpl')
from pathlib import Path
import subprocess
import sys
import time
from mionet_dagger import checkpoint_sha,write_json_atomic

ARMS=('A','uniform','gain')


def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['all','collect','worker','smoke','report'],default='all')
    p.add_argument('--out',type=Path,default=Path('results_dagger_ganho/rodada_130'))
    p.add_argument('--initial',type=Path,default=Path('results_sampling/full/adaptive/mionet.pt'))
    p.add_argument('--dataset',type=Path,default=Path('results_mionet/dataset.npz'))
    p.add_argument('--config-A',dest='config_A',type=Path,default=Path('results_mionet_atual/rodada_130/seed_10/A/config_mionet_resolved.json'))
    p.add_argument('--arm',choices=ARMS,default='A')
    p.add_argument('--seed',type=int,default=10)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--devices',nargs='+',default=['cuda:0','cuda:1'])
    p.add_argument('--smoke-worker',action='store_true')
    p.add_argument('--launch',action='store_true')
    return p.parse_args()


def cmd(a):
    return [sys.executable,str(Path(__file__).resolve()),'--out',str(a.out.resolve()),'--initial',str(a.initial.resolve()),'--dataset',str(a.dataset.resolve()),'--config-A',str(a.config_A.resolve())]


def prepare(a):
    from dagger_por_ganho import COLLECTION_SEED,SELECTION_SEED,BANDS,QUOTAS,MAX_PER_TRAJECTORY
    plan=dict(input_sha256={str(p.resolve()):checkpoint_sha(p) for p in (a.initial,a.dataset,a.config_A)},initial=str(a.initial.resolve()),dataset=str(a.dataset.resolve()),config_A=str(a.config_A.resolve()),seeds=[10,11],arms=list(ARMS),epochs=130,steps_per_epoch=20,validate_every=10,dagger_fraction=.25,collection_seed=COLLECTION_SEED,selection_seed=SELECTION_SEED,collection_trajectories=16,candidates_per_trajectory=9,label_quotas=dict(zip(BANDS,QUOTAS)),max_selected_per_trajectory=MAX_PER_TRAJECTORY,selection_fixed_across_training_seeds=True,scalar_value_critic=False)
    a.out.mkdir(parents=True,exist_ok=True);path=a.out/'plan.json'
    if path.exists():assert json.loads(path.read_text())==plan
    else:write_json_atomic(path,plan)
    return plan


def worker(a):
    import torch
    from mionet_config import load_mionet_config
    from magnetic_diffusion_mionet import train_operator
    torch.set_num_threads(1)
    cfg=load_mionet_config(a.config_A)
    cfg['training'].update(seed=a.seed,device=a.device)
    if a.smoke_worker:cfg['training'].update(epochs=1,steps_per_epoch=2,validate_every=1,log_every=1)
    assert cfg['training']['selection_metric']=='mean_cost' and cfg['training']['patience']==0
    assert cfg['hamiltonian']['alpha']==cfg['hamiltonian']['beta']==0
    cfg['dagger'].update(enabled=a.arm!='A',fraction=.25,collection_cases=16,steps_per_case=4,labels_path=str((a.out/'collection'/f'{a.arm}_labels.npz').resolve()) if a.arm!='A' else None)
    folder=a.out/('smoke' if a.smoke_worker else f'seed_{a.seed}')/a.arm
    if folder.exists():raise FileExistsError(folder)
    _,summary=train_operator(cfg,a.dataset,folder,initial_checkpoint=a.initial,record_replay_history=True)
    updates=cfg['training']['epochs']*cfg['training']['steps_per_epoch']
    expected=updates*32 if a.arm!='A' else 0
    assert summary['fine_tuning']['dagger_profiles']==expected
    assert not summary['hamiltonian']['profile']['created']
    assert summary['fine_tuning']['dagger_labels']==(48 if a.arm!='A' else 0)
    history=list(csv.DictReader((folder/'replay_history.csv').open()))
    assert set(r['split'] for r in history)=={'train','validation'}
    assert all(int(r['cases'])==(64 if r['split']=='train' else 12) for r in history)
    source=torch.load(a.initial,map_location='cpu',weights_only=True)['state_dict']
    selected=torch.load(folder/'mionet.pt',map_location='cpu',weights_only=True)['state_dict']
    names=['cost_scale','control.state_scale','control.reference_scale','control.output_scale','costate.output_scale','control.state_mean','control.reference_mean']
    assert all(torch.equal(source[name],selected[name]) for name in names)
    write_json_atomic(folder/'worker_checks.json',dict(passed=True,updates=updates,dagger_profiles=expected,normalizations_preserved=True,scalar_value_critic_created=False,full_train_and_validation_replay_history=True))


def smoke(a):
    from dagger_por_ganho import alignment_check
    alignment_check(a)
    for arm in ARMS:
        if (a.out/'smoke'/arm/'worker_checks.json').exists():continue
        with (a.out/f'smoke_{arm}.log').open('w') as f:
            subprocess.run(cmd(a)+['--mode','worker','--arm',arm,'--seed','10','--device',a.devices[0],'--smoke-worker'],stdout=f,stderr=subprocess.STDOUT,check=True)
    write_json_atomic(a.out/'smoke_checks.json',dict(passed=True,arms=list(ARMS),state_time_target_alignment=True,updates_per_arm=2,normalizations_preserved=True))


def supervise(a):
    from dagger_por_ganho import collect
    prepare(a)
    state=dict(status='collecting',started_unix=time.time(),jobs={},code_sha256={p:checkpoint_sha(p) for p in ('executar_dagger_por_ganho.py','dagger_por_ganho.py','mionet_dagger.py','magnetic_diffusion_mionet.py')})
    write_json_atomic(a.out/'status.json',state)
    try:
        collect(a);state['status']='smoke';write_json_atomic(a.out/'status.json',state);smoke(a)
        state['status']='training';pending=[(seed,arm) for seed in (10,11) for arm in ARMS];active={};handles=[];failed=False
        while pending or active:
            for device in a.devices:
                if device in active or not pending:continue
                seed,arm=pending.pop(0);key=f'seed_{seed}/{arm}'
                if (a.out/key/'worker_checks.json').exists():state['jobs'][key]=dict(status='complete',reused=True);continue
                handle=(a.out/f'seed_{seed}_{arm}.log').open('x');handles.append(handle)
                child=subprocess.Popen(cmd(a)+['--mode','worker','--arm',arm,'--seed',str(seed),'--device',device],stdout=handle,stderr=subprocess.STDOUT)
                active[device]=(key,child);state['jobs'][key]=dict(status='running',pid=child.pid,device=device,started_unix=time.time());print(f'Started {key} on {device}',flush=True)
            for device,(key,child) in list(active.items()):
                code=child.poll()
                if code is None:continue
                state['jobs'][key].update(status='complete' if code==0 else 'failed',exit_code=code,finished_unix=time.time());del active[device]
                failed|=bool(code);print(f'Finished {key}: {code}',flush=True)
            state['pending']=[f'seed_{seed}/{arm}' for seed,arm in pending];write_json_atomic(a.out/'status.json',state);time.sleep(5)
        for handle in handles:handle.close()
        if failed:raise RuntimeError('One or more workers failed; inspect logs.')
        state['status']='report';write_json_atomic(a.out/'status.json',state)
        from relatorio_dagger_por_ganho import report
        report(a);state['status']='complete';state['finished_unix']=time.time();write_json_atomic(a.out/'status.json',state)
    except Exception as exc:
        state['status']='failed';state['error']=repr(exc);write_json_atomic(a.out/'status.json',state);raise


def main():
    a=arguments();a.out.mkdir(parents=True,exist_ok=True)
    if a.launch:
        if (a.out/'launch.json').exists():raise FileExistsError('Use a fresh output folder.')
        prepare(a)
        with (a.out/'supervisor.log').open('x') as f:
            child=subprocess.Popen(cmd(a)+['--mode','all','--devices',*a.devices],stdout=f,stderr=subprocess.STDOUT,start_new_session=True,cwd=Path(__file__).resolve().parent)
        write_json_atomic(a.out/'launch.json',dict(supervisor_pid=child.pid,command=cmd(a)+['--mode','all','--devices',*a.devices],started_unix=time.time()));print('Supervisor PID:',child.pid);return
    if a.mode=='all':supervise(a)
    elif a.mode=='worker':worker(a)
    elif a.mode=='collect':
        from dagger_por_ganho import collect,alignment_check
        prepare(a);collect(a);alignment_check(a)
    elif a.mode=='smoke':smoke(a)
    elif a.mode=='report':
        from relatorio_dagger_por_ganho import report
        report(a)

if __name__=='__main__':main()
