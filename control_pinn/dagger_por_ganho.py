"""One frozen-policy training-only DAgger pool, and two matched selections."""
import csv
import json
from pathlib import Path
import time
import numpy as np
import torch
from scipy.optimize import milp,Bounds,LinearConstraint
from magnetic_diffusion_mionet import load_operator
from mionet_model import FeedbackPlant
from mionet_data import FeedbackData
from mionet_dagger import DaggerLabels,checkpoint_sha,write_json_atomic
from mionet_hamiltonian import returns_to_go
from magnetic_diffusion_numeric import rollout_controls,solve_magnetic_ipopt
from operator_data import save_npz

BANDS=('before_5','from_5_to_10','around_25','remaining')
QUOTAS=(8,24,8,8)
COLLECTION_SEED=20261115
SELECTION_SEED=20261116
MAX_PER_TRAJECTORY=4


def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def intervention_cost(z,start,horizon,gamma,transition,stage,terminal,policy,sequence):
    """General F_k, possibly nonlinear in z/u; scalar cost per whole profile.

    Only simulates the intervention; the baseline return is read from its cached
    frozen-policy rollout. First eight open-loop IPOPT actions, then feedback.
    """
    state=z;cost=z.new_zeros(len(z));block=min(8,horizon-start,sequence.shape[1])
    for k in range(start,horizon):
        action=sequence[:,k-start] if k-start<block else policy(state,k)
        cost=cost+gamma**(k-start)*stage(state,action,k)
        state=transition(state,action,k)
    return cost+gamma**(horizon-start)*terminal(state)


def matched_select(cases,bands,gains,quotas=QUOTAS,cap=MAX_PER_TRAJECTORY,seed=SELECTION_SEED):
    """Exact stratified uniform (rejection under cap) versus constrained max gain."""
    cases=np.asarray(cases,int);bands=np.asarray(bands,int);gains=np.asarray(gains,float)
    rng=np.random.default_rng(seed);groups=[np.flatnonzero(bands==b) for b in range(len(quotas))]
    assert all(len(group)>=quota for group,quota in zip(groups,quotas))
    for attempt in range(1000000):
        selected=np.sort(np.concatenate([rng.choice(group,quota,replace=False) for group,quota in zip(groups,quotas)]))
        if np.unique(cases[selected],return_counts=True)[1].max()<=cap:break
    else:raise RuntimeError('Could not obtain a feasible uniform subset.')
    matrix=np.vstack([*(bands==b for b in range(len(quotas))),*(cases==c for c in np.unique(cases))]).astype(float)
    lower=np.r_[quotas,np.zeros(len(np.unique(cases)))];upper=np.r_[quotas,np.full(len(np.unique(cases)),cap)]
    scale=max(float(np.max(np.abs(gains))),1e-12)
    objective=-gains/scale+1e-12*np.arange(len(gains))/max(1,len(gains))
    solution=milp(objective,integrality=np.ones(len(gains),int),bounds=Bounds(0,1),constraints=LinearConstraint(matrix,lower,upper),options={'mip_rel_gap':0.})
    if not solution.success:raise RuntimeError('Gain selection failed: '+str(solution.message))
    gain_selected=np.flatnonzero(solution.x>.5)
    for indices in (selected,gain_selected):
        assert len(indices)==sum(quotas)
        assert [int(np.sum(bands[indices]==b)) for b in range(len(quotas))]==list(quotas)
        assert np.unique(cases[indices],return_counts=True)[1].max()<=cap
    assert gains[gain_selected].sum()>=gains[selected].sum()-1e-8
    return dict(uniform=selected,gain=gain_selected),dict(uniform_attempts=attempt+1,gain_optimizer_status=solution.message)


def collect(a):
    torch.set_num_threads(1);torch.manual_seed(COLLECTION_SEED)
    root=a.out/'collection';root.mkdir(parents=True,exist_ok=True)
    op=load_operator(a.initial,'cpu');op.model.double().eval().requires_grad_(False)
    plant=FeedbackPlant(op.model.problem,op.config['sensors']).double();op.plant=plant
    data=FeedbackData(a.dataset,op.config,plant.numerical);p=op.model.problem
    assert p.n_steps==800 and p.n_elements==40 and p.T==2. and p.dt==.0025
    rng=np.random.default_rng(COLLECTION_SEED);cases=rng.choice(data.data['train_indices'],16,replace=False)
    steps=np.array([8,24,40,56,72,180,220,400,640]);band_ids=np.array([0,0,1,1,1,2,2,3,3])
    plan=dict(initial=str(a.initial.resolve()),checkpoint_sha=checkpoint_sha(a.initial),dataset_sha=checkpoint_sha(a.dataset),dataset_signature=str(data.data['signature']),collection_seed=COLLECTION_SEED,cases=cases.tolist(),steps=steps.tolist(),bands=band_ids.tolist(),band_names=list(BANDS),selection_seed=SELECTION_SEED,quotas=list(QUOTAS),max_per_trajectory=MAX_PER_TRAJECTORY,block_steps=8)
    plan_path=root/'plan.json'
    if plan_path.exists():assert json.loads(plan_path.read_text())==plan
    else:write_json_atomic(plan_path,plan)
    if (root/'complete.json').exists():
        summary=json.loads((root/'complete.json').read_text());assert checkpoint_sha(root/'common_labels.npz')==summary['common_labels_sha'];return
    started=time.perf_counter();cache=root/'frozen_rollouts.npz'
    initial,references,_,_,windows=data.trajectory(cases,op.model.cost_scale)
    for c in cases:
        assert c in data.data['train_indices'];op.check_problem(data.cases[int(c)])
    if cache.exists():
        with np.load(cache) as z:
            assert str(z['checkpoint_sha'])==plan['checkpoint_sha'] and str(z['dataset_sha'])==plan['dataset_sha']
            X=z['X'].copy();U=z['U'].copy();G=z['G'].copy()
    else:
        with torch.no_grad():controls,states=plant.rollout(op.model.control,initial,windows)
        results=[rollout_controls(data.cases[int(c)],controls[j].numpy()) for j,c in enumerate(cases)]
        X=np.array([r['X'] for r in results]);U=np.array([r['U'] for r in results])
        np.testing.assert_allclose(X,states.numpy(),atol=1e-10,rtol=1e-10)
        stage=torch.as_tensor(np.array([r['stage_cost'] for r in results])*p.stage_multiplier)
        terminal=plant.terminal_multiplier*plant.penalties(torch.as_tensor(X[:,-1])-references[:,-1])
        G=returns_to_go(stage,terminal,p.gamma).numpy()
        np.testing.assert_allclose(G[:,0],np.array([r['J'] for r in results]),atol=1e-10)
        save_npz(cache,X=X,U=U,G=G,cases=cases,checkpoint_sha=plan['checkpoint_sha'],dataset_sha=plan['dataset_sha'])
    records=[];failures=[];new_solves=0
    for slot,(k,band) in enumerate(zip(steps,band_ids)):
        valid=[];solutions=[]
        for j,c in enumerate(cases):
            path=root/f'solve_{int(c)}_{int(k)}.npz'
            if path.exists():
                with np.load(path) as z:
                    np.testing.assert_array_equal(z['state'],X[j,k]);assert str(z['checkpoint_sha'])==plan['checkpoint_sha']
                    item={key:z[key].copy() for key in z.files}
            else:
                try:
                    result=solve_magnetic_ipopt(data.cases[int(c)],x0=X[j,k],initial_controls=U[j,k:],start=int(k))
                    item=dict(state=X[j,k],sequence=result['U'][:8],action=result['U'][0],suffix_cost=result['J'],status=result['message'],solve_seconds=result['solve_time_seconds'],residual=result['max_dynamics_residual'],checkpoint_sha=plan['checkpoint_sha'])
                    save_npz(path,**item);new_solves+=1
                except RuntimeError as exc:
                    failures.append(dict(case=int(c),step=int(k),status=str(exc)));continue
            valid.append(j);solutions.append(item)
        if not valid:continue
        index=np.array(valid);z=torch.as_tensor(X[index,k]);sequence=torch.as_tensor(np.array([s['sequence'] for s in solutions])).clamp(-p.action_limit,p.action_limit)
        refs=references[index];future=windows[index]
        def policy(state,t):return plant.field(op.model.control,state,future[:,t],torch.full((len(state),),t,dtype=torch.long))
        transition=lambda state,action,t:plant.transition(state,action,torch.full((len(state),),t,dtype=torch.long))
        stage=lambda state,action,t:p.stage_multiplier*(plant.penalties(state-refs[:,t])+plant.r_cell*action.square().sum(-1))
        terminal=lambda state:plant.terminal_multiplier*plant.penalties(state-refs[:,-1])
        with torch.no_grad():intervened=intervention_cost(z,int(k),p.n_steps,p.gamma,transition,stage,terminal,policy,sequence).numpy()
        for row,(j,item) in enumerate(zip(valid,solutions)):
            action=np.clip(item['action'],-p.action_limit,p.action_limit)
            np.testing.assert_array_equal(action,sequence[row,0].numpy())
            records.append(dict(pool_index=len(records),job_id=slot*len(cases)+j,case=int(cases[j]),step=int(k),time=float(k*p.dt),band=int(band),band_name=BANDS[band],state=X[j,k],action=action,gain=float(G[j,k]-intervened[row]),baseline_suffix=float(G[j,k]),intervention_suffix=float(intervened[row]),suffix_cost=float(item['suffix_cost']),status=str(item['status']),solve_seconds=float(item['solve_seconds']),residual=float(item['residual'])))
        print(f'Collection k={k}, valid labels so far={len(records)}',flush=True)
        write_csv(root/'progress.csv',[{key:value for key,value in r.items() if key not in ('state','action')} for r in records])
    if failures:write_csv(root/'failures.csv',failures)
    path=root/'common_labels.npz'
    save_npz(path,format_version=1,dataset_signature=str(data.data['signature']),case_indices=np.array([r['case'] for r in records]),steps=np.array([r['step'] for r in records]),states=np.array([r['state'] for r in records]),actions=np.array([r['action'] for r in records]),checkpoint_sha=np.array([plan['checkpoint_sha']]*len(records)),checkpoint_path=np.array([plan['initial']]*len(records)),suffix_cost=np.array([r['suffix_cost'] for r in records]),solve_seconds=np.array([r['solve_seconds'] for r in records]),gains=np.array([r['gain'] for r in records]),band_ids=np.array([r['band'] for r in records]),statuses=np.array([r['status'] for r in records]),collection_seed=COLLECTION_SEED,selection_seed=SELECTION_SEED,dataset_sha=plan['dataset_sha'])
    labels=DaggerLabels(path,data);assert len(labels.records)==len(records)
    write_csv(root/'common_metrics.csv',[{key:value for key,value in r.items() if key not in ('state','action')} for r in records])
    indices,selection_info=matched_select([r['case'] for r in records],[r['band'] for r in records],[r['gain'] for r in records])
    rows=[]
    for strategy,selected in indices.items():
        target=DaggerLabels(root/f'{strategy}_labels.npz',data);target.records=[labels.records[int(i)] for i in selected];target.save()
        mapping=[]
        for i in selected:
            r=records[int(i)];mapping.append({key:r[key] for key in ('pool_index','job_id','case','step','band','band_name','gain')});rows.append(dict(strategy=strategy,**mapping[-1]))
        write_json_atomic(root/f'{strategy}_selection.json',dict(seed=SELECTION_SEED,indices=selected.tolist(),labels=mapping,quotas=list(QUOTAS),max_per_trajectory=MAX_PER_TRAJECTORY,common_sha=checkpoint_sha(path)))
    write_csv(root/'selected_metrics.csv',rows)
    write_json_atomic(root/'complete.json',dict(valid_labels=len(records),planned_labels=len(cases)*len(steps),failed_solves=len(failures),new_solves_this_call=new_solves,successful_solves_total=len(records),solve_seconds_total=sum(r['solve_seconds'] for r in records),collection_seconds=time.perf_counter()-started,common_labels_sha=checkpoint_sha(path),selection_info=selection_info,train_cases=cases.tolist(),source_checkpoint_sha=plan['checkpoint_sha'],dataset_sha=plan['dataset_sha']))


def alignment_check(a):
    root=a.out/'collection';op=load_operator(a.initial,'cpu');data=FeedbackData(a.dataset,op.config,op.plant.numerical);ref=op.model.cost_scale
    with np.load(root/'common_labels.npz') as pool, np.load(root/'frozen_rollouts.npz') as replay:
        for strategy in ('uniform','gain'):
            selected=json.loads((root/f'{strategy}_selection.json').read_text());labels=DaggerLabels(root/f'{strategy}_labels.npz',data)
            for record,index in zip(labels.records,selected['indices']):
                assert record['case'] in data.data['train_indices']
                np.testing.assert_array_equal(record['state'],pool['states'][index]);np.testing.assert_array_equal(record['action'],pool['actions'][index])
                row=int(np.flatnonzero(replay['cases']==record['case'])[0]);np.testing.assert_array_equal(record['state'],replay['X'][row,record['step']])
                with np.load(root/f"solve_{record['case']}_{record['step']}.npz") as solve:np.testing.assert_array_equal(record['action'],np.clip(solve['sequence'][0],-1,1))
            rng=np.random.default_rng(188);original=data.snapshots(np.array([int(data.data['train_indices'][0])]),np.array([1]),ref)
            # Replay the exact label indices drawn by the production mixing code.
            audit_rng=np.random.default_rng(188);drawn=audit_rng.integers(0,len(labels.records),size=32)
            mixed=labels.mixed_batch(original,32,rng,ref)
            for j,i in enumerate(drawn):
                r=labels.records[int(i)];at=j+1
                torch.testing.assert_close(mixed['states'][at],data.convert(r['state'],ref));torch.testing.assert_close(mixed['target_u'][at],data.convert(r['action'],ref))
                assert int(mixed['steps'][at])==r['step']
                torch.testing.assert_close(mixed['windows'][at],data.convert(data.windows([r['case']],[r['step']])[0],ref))
                torch.testing.assert_close(mixed['next_windows'][at],data.convert(data.windows([r['case']],[r['step']+1])[0],ref))
    write_json_atomic(root/'alignment_checks.json',dict(passed=True,selected_labels_checked=96,mixed_samples_checked=64,state_before_action=True,only_first_ipopt_action_is_target=True,absolute_reference_windows_checked=True,all_labels_training_split=True))
