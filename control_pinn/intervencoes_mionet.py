"""Independent IPOPT action blocks followed by the same feedback policy.

The comparison kernel only calls F_k(z,u), scalar stage/terminal costs and a
policy. It supports nonlinear dynamics in the state and in the control.
"""
import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from scipy.stats import spearmanr,pearsonr
from diagnostico_mionet import Diagnostic
from magnetic_diffusion_mionet import load_operator
from magnetic_diffusion_numeric import rollout_controls,solve_magnetic_ipopt
from mionet_dagger import checkpoint_sha


def intervention_returns(z,start,horizon,gamma,transition,stage,terminal,policy,sequence):
    """Three branches from identical states; discounts relative to the cut.

    Policy/F/stage callbacks receive arrays flattened in branch-major order:
    [baseline cases, one-step cases, eight-step cases]. Terminal is scalar/case.
    sequence has shape (cases, available_block_steps, controls).
    """
    batch=len(z);states=z.repeat(3,1);cost=z.new_zeros(3*batch)
    block=min(8,horizon-start,sequence.shape[1])
    for k in range(start,horizon):
        u=policy(states,k)
        u=u.clone()
        if k==start:u[batch:2*batch]=sequence[:,0]
        if k-start<block:u[2*batch:]=sequence[:,k-start]
        cost=cost+gamma**(k-start)*stage(states,u,k)
        states=transition(states,u,k)
    return (cost+gamma**(horizon-start)*terminal(states)).reshape(3,batch)


def write(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def execute(a,historical_only=False):
    torch.set_num_threads(1)
    root=a.out/'interventions';root.mkdir(parents=True,exist_ok=True)
    previous=Path('results_sampling/full/adaptive/mionet.pt')
    candidate=Path('results_hamiltonian/full_run/both/mionet.pt')
    critic=Path('results_hamiltonian/full_run/both/value_critic.pt')
    args=SimpleNamespace(previous=previous,candidate=candidate,critic=critic,dataset=Path(os.path.relpath(a.dataset.resolve(),Path.cwd())),out=root/'context',seed=20261114)
    d=Diagnostic(args)
    original=Path('results_hamiltonian/diagnostico');oldspec=json.loads((original/'inputs.json').read_text())
    assert oldspec['cases']==d.cases.tolist()
    assert oldspec['inputs'][str(previous)]==checkpoint_sha(previous)
    assert oldspec['inputs'][str(candidate)]==checkpoint_sha(candidate)
    assert oldspec['inputs'][str(a.dataset) if str(a.dataset) in oldspec['inputs'] else 'results_mionet/dataset.npz']==checkpoint_sha(a.dataset)
    policies={'historical_previous':previous,'historical_candidate':candidate}
    if not historical_only:
        # Evaluate A and the best value-critic arm. Include the state ablation if it ran.
        for seed in (10,11):
            summaries={v:json.loads((a.out/f'seed_{seed}'/v/'training_summary.json').read_text()) for v in ('A','B','C')}
            best=min(('B','C'),key=lambda v:summaries[v]['validation']['mean_cost'])
            for variant in ('A',best):policies[f'seed_{seed}_{variant}']=a.out/f'seed_{seed}'/variant/'mionet.pt'
            state=a.out/f'seed_{seed}'/'D_no_state'/'mionet.pt'
            if state.exists():policies[f'seed_{seed}_D_no_state']=state
    all_rows=[];gap_rows=[]
    for name,path in policies.items():
        digest=checkpoint_sha(path);cache=root/f'{name}_metrics.csv';gapcache=root/f'{name}_gaps.csv';metafile=root/f'{name}_metadata.json'
        if cache.exists() and gapcache.exists() and metafile.exists():
            meta=json.loads(metafile.read_text());assert meta['checkpoint_sha']==digest and meta['dataset_sha']==checkpoint_sha(a.dataset)
            with cache.open() as f:all_rows.extend(list(csv.DictReader(f)))
            with gapcache.open() as f:gap_rows.extend(list(csv.DictReader(f)))
            continue
        op=load_operator(path,'cpu');op.model.double();op.plant=d.plant
        for c in d.cases:op.check_problem(d.data.cases[int(c)])
        old_name={'historical_previous':'previous','historical_candidate':'candidate'}.get(name)
        equivalent_policy=None
        if old_name is None:
            for source_name,source_op in [('previous',d.old),('candidate',d.new)]:
                target_state=op.model.control.state_dict();source_state=source_op.model.control.state_dict()
                same_config=all(op.config[key]==source_op.config[key] for key in ('problem','sensors','model','mionet'))
                if same_config and target_state.keys()==source_state.keys() and all(torch.equal(target_state[key],source_state[key]) for key in target_state):
                    old_name=source_name;equivalent_policy='historical_'+source_name;break
        if old_name:
            with np.load(original/f'{old_name}_rollout.npz') as cached:
                x=cached['X'].copy();u=cached['U'].copy();full=cached['J'].copy();cumulative=cached['cumulative'].copy()
        else:
            with torch.no_grad():u_t,x_t=d.plant.rollout(op.model.control,d.initial,d.windows)
            simulations=[rollout_controls(d.data.cases[int(c)],u_t[j].numpy()) for j,c in enumerate(d.cases)]
            x=np.array([r['X'] for r in simulations]);u=np.array([r['U'] for r in simulations]);full=np.array([r['J'] for r in simulations]);cumulative=np.array([r['cumulative_cost'] for r in simulations])
            np.testing.assert_allclose(x,x_t.numpy(),atol=1e-10)
        np.savez_compressed(root/f'{name}_rollout.npz',X=x,U=u,J=full,cumulative=cumulative)
        rows=[];gaps=[]
        references=d.references.repeat(3,1,1);windows=d.windows.repeat(3,1,1);p=d.p
        def policy(states,k):return d.plant.field(op.model.control,states,windows[:,k],torch.full((len(states),),k,dtype=torch.long))
        transition=lambda states,actions,k:d.plant.transition(states,actions,torch.full((len(states),),k,dtype=torch.long))
        stage=lambda states,actions,k:p.stage_multiplier*(d.plant.penalties(states-references[:,k])+d.plant.r_cell*actions.square().sum(-1))
        terminal=lambda states:d.plant.terminal_multiplier*d.plant.penalties(states-references[:,-1])
        for k in (40,80,200):
            sequences=[];solves=[]
            for j,c in enumerate(d.cases):
                problem=d.data.cases[int(c)];state=x[j,k];seqfile=root/f'sequence_{name}_{int(c)}_{k}.npz'
                existing=original/f'solve_{old_name}_{int(c)}_{k}.npz' if old_name else None
                # Epoch-zero selections can be exactly the historical policy,
                # despite a different whole-checkpoint hash/config metadata.
                alias=root/f'sequence_{equivalent_policy}_{int(c)}_{k}.npz' if equivalent_policy else None
                if not seqfile.exists() and alias is not None and alias.exists():
                    with np.load(alias) as cached:
                        np.testing.assert_allclose(cached['state'],state,atol=1e-10)
                        assert str(cached['dataset_sha'])==checkpoint_sha(a.dataset)
                        np.savez_compressed(seqfile,state=state,sequence=cached['sequence'],suffix=cached['suffix'],status=cached['status'],seconds=0.,residual=cached['residual'],reused_first_label=True,checkpoint_sha=digest,dataset_sha=checkpoint_sha(a.dataset),sequence_reused_from=str(alias))
                if seqfile.exists():
                    with np.load(seqfile) as z:
                        assert str(z['checkpoint_sha'])==digest
                        np.testing.assert_allclose(z['state'],state,atol=1e-10)
                        seq=z['sequence'].copy();suffix=float(z['suffix']);status=str(z['status']);seconds=float(z['seconds']);residual=float(z['residual']);reused=bool(z['reused_first_label'])
                else:
                    reused=False
                    if existing and existing.exists():
                        with np.load(existing) as z:
                            np.testing.assert_allclose(z['state'],state,atol=1e-10)
                            first=z['action'].copy();old_suffix=float(z['cost']);reused=True
                    result=solve_magnetic_ipopt(problem,x0=state,initial_controls=u[j,k:],start=k)
                    seq=np.array([d.models[j].bounded_action(v) for v in result['U'][:8]])
                    suffix=result['J'];status=result['message'];seconds=result['solve_time_seconds'];residual=result['max_dynamics_residual']
                    if reused:
                        np.testing.assert_allclose(seq[0],first,rtol=0,atol=3e-5)
                        np.testing.assert_allclose(suffix,old_suffix,rtol=1e-6,atol=1e-7)
                    np.savez_compressed(seqfile,state=state,sequence=seq,suffix=suffix,status=status,seconds=seconds,residual=residual,reused_first_label=reused,checkpoint_sha=digest,dataset_sha=checkpoint_sha(a.dataset))
                sequences.append(seq);solves.append((suffix,status,seconds,residual,reused))
            with torch.no_grad():returns=intervention_returns(torch.as_tensor(x[:,k]),k,p.n_steps,p.gamma,transition,stage,terminal,policy,torch.as_tensor(np.array(sequences))).numpy()
            for j,c in enumerate(d.cases):
                problem=d.data.cases[int(c)];ipopt=float(d.data.data['J'][c]);prefix=cumulative[j,k];gap=full[j]-ipopt
                tol=max(1e-7,100*problem.ipopt_tol*max(1.,abs(ipopt)))
                # Baseline must match the untouched full rollout from this cut.
                np.testing.assert_allclose(prefix+problem.gamma**k*returns[0,j],full[j],rtol=1e-9,atol=1e-9)
                suffix,status,seconds,residual,reused=solves[j]
                committed=prefix+problem.gamma**k*suffix-ipopt
                gaps.append(dict(policy=name,case=int(c),step=k,time=k*problem.dt,G=committed,final_gap=gap,G_fraction=committed/gap if gap>tol else None,ipopt_status=status,solve_seconds=seconds,max_residual=residual,old_first_label_reused=reused))
                error=float(np.sqrt(np.mean((u[j,k]-sequences[j][0])**2)))
                for branch,block in ((1,1),(2,8)):
                    rel=returns[0,j]-returns[branch,j];recovered=problem.gamma**k*rel
                    rows.append(dict(policy=name,checkpoint=str(path),case=int(c),step=k,time=k*problem.dt,block_steps=min(block,problem.n_steps-k),block_seconds=min(block,problem.n_steps-k)*problem.dt,action_error_rms=error,continuation_network=returns[0,j],continuation_intervention=returns[branch,j],recovered_relative=rel,recovered_full_horizon=recovered,final_gap=gap,recovered_gap_fraction=recovered/gap if gap>tol else None,full_network_cost=full[j],full_intervention_cost=full[j]-recovered,ipopt_cost=ipopt,tolerance=tol,beneficial=bool(recovered>tol)))
            print(f'Interventions {name} k={k}: complete',flush=True)
        for j,c in enumerate(d.cases):
            for k,G in ((0,0.),(p.n_steps,float(full[j]-d.data.data['J'][c]))):
                final=float(full[j]-d.data.data['J'][c]);gaps.append(dict(policy=name,case=int(c),step=k,time=k*p.dt,G=G,final_gap=final,G_fraction=G/final if final>1e-7 else None,ipopt_status='existing_full_ipopt' if k==0 else 'terminal_exact',solve_seconds=0.,max_residual=0.,old_first_label_reused=False))
        write(cache,rows);write(gapcache,gaps)
        meta=dict(checkpoint=str(path),checkpoint_sha=digest,dataset_sha=checkpoint_sha(a.dataset),cases=d.cases.tolist(),precision='float64',cuts=[40,80,200],blocks=[1,8],equivalent_historical_policy=equivalent_policy)
        metafile.write_text(json.dumps(meta,indent=2)+'\n');all_rows.extend(rows);gap_rows.extend(gaps)
    # Cast cached CSV string rows and freshly computed rows alike for aggregation.
    write(root/'metrics.csv',all_rows);write(root/'gap_cuts.csv',gap_rows)
    summary=[]
    for name in policies:
        for k in (40,80,200):
            for block in (1,8):
                rows=[r for r in all_rows if r['policy']==name and int(r['step'])==k and int(r['block_steps'])==block]
                gain=np.array([float(r['recovered_full_horizon']) for r in rows]);error=np.array([float(r['action_error_rms']) for r in rows]);fractions=[float(r['recovered_gap_fraction']) for r in rows if r['recovered_gap_fraction'] not in (None,'')]
                rho=float(spearmanr(error,gain).statistic);pearson=float(pearsonr(error,gain).statistic)
                summary.append(dict(policy=name,step=k,block_steps=block,count=len(rows),mean_recovered=float(gain.mean()),median_recovered=float(np.median(gain)),p10_recovered=float(np.quantile(gain,.1)),p90_recovered=float(np.quantile(gain,.9)),beneficial=sum(float(r['recovered_full_horizon'])>float(r['tolerance']) for r in rows),mean_gap_fraction=float(np.mean(fractions)),median_gap_fraction=float(np.median(fractions)),spearman_error_gain=rho if np.isfinite(rho) else None,pearson_error_gain=pearson if np.isfinite(pearson) else None))
    write(root/'summary.csv',summary)
    strata=[]
    for name in policies:
        for k in (40,80,200):
            selected=sorted([r for r in all_rows if r['policy']==name and int(r['step'])==k and int(r['block_steps'])==8],key=lambda r:float(r['action_error_rms']))
            for group,subset in [('lowest_error_quartile',selected[:3]),('highest_error_quartile',selected[-3:])]:
                strata.append(dict(policy=name,step=k,stratum=group,cases=' '.join(str(r['case']) for r in subset),mean_error=float(np.mean([float(r['action_error_rms']) for r in subset])),mean_recovered=float(np.mean([float(r['recovered_full_horizon']) for r in subset]))))
    write(root/'error_gain_strata.csv',strata)
    (root/'policies.json').write_text(json.dumps({name:dict(path=str(path),sha=checkpoint_sha(path)) for name,path in policies.items()},indent=2)+'\n')
    print('Interventions finished:',len(policies),'policies',flush=True)
