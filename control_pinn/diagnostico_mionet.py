"""Evaluation and isolated short diagnostic fits; never overwrites experiment checkpoints."""
import argparse
import copy
import csv
import json
import os
os.environ.setdefault('MKL_THREADING_LAYER','GNU')
os.environ.setdefault('MPLCONFIGDIR','/tmp/diagnostico_mionet_mpl')
from pathlib import Path
import time
import numpy as np
import torch
from magnetic_diffusion_mionet import load_operator, policy_terms, draw_teacher, actor_loss
from mionet_hamiltonian import ScalarValue, HamiltonianRound
from mionet_data import FeedbackData
from mionet_model import FeedbackPlant
from mionet_dagger import checkpoint_sha
from magnetic_diffusion_numeric import LinearMagneticModel, rollout_controls, solve_magnetic_ipopt


def write_rows(path, rows):
    if not rows: return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def read_rows(path):
    with path.open() as f: return list(csv.DictReader(f))


def json_write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def continuation_comparison(z, start, horizon, gamma, transition, stage, terminal, old_policy, candidate_policy, window=1, first_action=None):
    """General differentiable F, including nonaffine controls. Batch scalar costs.

    Relative discounts originate at start. Candidate runs closed-loop for window
    steps, old thereafter; both branches start from exactly the same state.
    Also returns the window states and discounted immediate costs for V bootstrap.
    """
    states=[z.clone(),z.clone()]; totals=[z.new_zeros(len(z)),z.new_zeros(len(z))]
    prefix=[None,None]; endpoint=[None,None]
    for k in range(start,horizon):
        for branch in (0,1):
            u=(candidate_policy if branch and k<start+window else old_policy)(states[branch],k)
            if branch and k==start and first_action is not None: u=first_action
            totals[branch]=totals[branch]+gamma**(k-start)*stage(states[branch],u,k)
            states[branch]=transition(states[branch],u,k)
            if k+1==min(start+window,horizon):
                prefix[branch]=totals[branch].clone();endpoint[branch]=states[branch].clone()
    for branch in (0,1): totals[branch]=totals[branch]+gamma**(horizon-start)*terminal(states[branch])
    return totals[1]-totals[0],totals,endpoint,prefix


class Diagnostic:
    def __init__(self,a):
        self.a=a;self.out=a.out;self.out.mkdir(parents=True,exist_ok=True)
        torch.set_num_threads(1);torch.manual_seed(a.seed);self.rng=np.random.default_rng(a.seed)
        self.old=load_operator(a.previous,'cpu');self.new=load_operator(a.candidate,'cpu')
        self.cfg=self.new.config
        assert self.cfg['mionet']['control']['architecture']=='additive'
        assert self.old.checkpoint_info['dataset_signature']==self.new.checkpoint_info['dataset_signature']
        for key in ('problem','sensors','model','mionet'):assert self.old.config[key]==self.cfg[key]
        self.old.model.double();self.new.model.double()
        self.old.plant=FeedbackPlant(self.old.model.problem,self.old.config["sensors"]).double()
        self.new.plant=FeedbackPlant(self.new.model.problem,self.new.config["sensors"]).double()
        self.plant=self.old.plant;self.ref=self.old.model.cost_scale;self.p=self.old.model.problem
        self.data=FeedbackData(a.dataset,self.cfg,self.plant.numerical)
        self.cases=np.array(self.data.data['validation_indices'][:12]);assert len(self.cases)==12
        self.initial,self.references,self.teacher,self.teacher_u,self.windows=self.data.trajectory(self.cases,self.ref)
        self.models={name:LinearMagneticModel(self.data.cases[int(c)]) for name,c in enumerate(self.cases)}
        self.inputs={str(path):checkpoint_sha(path) for path in (a.previous,a.candidate,a.critic,a.dataset)}
        old_manifest=self.out/'inputs.json'
        spec=dict(seed=a.seed,inputs=self.inputs,cases=self.cases.tolist(),tolerance_abs=1e-7,tolerance_rel=1e-8)
        if old_manifest.exists():assert json.loads(old_manifest.read_text())==spec,'Inputs changed; use a new output directory.'
        else:json_write(old_manifest,spec)
        self.rollouts={}

    def rollout(self):
        for name,op in [('previous',self.old),('candidate',self.new)]:
            cache=self.out/(name+'_rollout.npz')
            if cache.exists():
                with np.load(cache) as z:self.rollouts[name]={k:z[k].copy() for k in z.files}
            else:
                with torch.no_grad():u,x=self.plant.rollout(op.model.control,self.initial,self.windows)
                # Independently replay in double-precision numerical FEM.
                xs=[];us=[];js=[];cumulative=[]
                for row,c in enumerate(self.cases):
                    r=rollout_controls(self.data.cases[int(c)],u[row].numpy())
                    np.testing.assert_allclose(r['X'],x[row].numpy(),atol=1e-10,rtol=1e-10)
                    xs.append(r['X']);us.append(r['U']);js.append(r['J']);cumulative.append(r['cumulative_cost'])
                self.rollouts[name]=dict(X=np.array(xs),U=np.array(us),J=np.array(js),cumulative=np.array(cumulative))
                np.savez_compressed(cache,**self.rollouts[name])
        rows=[]
        for j,c in enumerate(self.cases):
            jo=float(self.data.data['J'][c]);before=self.rollouts['previous']['J'][j];after=self.rollouts['candidate']['J'][j]
            rows.append(dict(case=int(c),previous=before,candidate=after,ipopt=jo,candidate_minus_previous=after-before,previous_gap=before-jo,candidate_gap=after-jo))
        write_rows(self.out/'costs.csv',rows)
        print('Rollouts completed',flush=True)

    def critic(self, path):
        item=torch.load(path,map_location='cpu',weights_only=True)
        assert item['source_sha']==checkpoint_sha(self.a.previous)
        value=ScalarValue(self.plant.Ad.shape[0],self.windows.shape[-1],self.cfg['hamiltonian']['width']).double()
        value.load_state_dict(item['state_dict']);return value.eval().requires_grad_(False)

    def refit_critic(self):
        cache=self.out/'critic_refit'/'value_critic.pt'
        if not cache.exists():
            (self.out/'critic_refit').mkdir(exist_ok=True)
            model=copy.deepcopy(self.old.model)
            model.config=copy.deepcopy(self.cfg);model.config['hamiltonian']['critic_steps']=2000
            # Identical reference actor; selected candidate only determines coverage.
            round_=HamiltonianRound(model,self.plant,self.data,self.out/'critic_refit',checkpoint_sha(self.a.previous))
            round_.refresh(self.new.model,1)
            json_write(self.out/'critic_refit'/'metadata.json',dict(reference_sha=checkpoint_sha(self.a.previous),coverage_actor_sha=checkpoint_sha(self.a.candidate),critic_steps=2000,logs=round_.logs,training_cases=round_.cases.tolist()))
        return self.critic(cache)

    def ranking(self):
        if not self.rollouts:self.rollout()
        values={'saved_epoch1000':self.critic(self.a.critic),'refit_diagnostic':self.refit_critic()}
        steps=np.array([0,1,4,12,24,40,60,79,80,160,400,720,799])
        rows=[];p=self.p;batch=len(self.cases)
        case_ids=torch.arange(batch).repeat(2)
        windows=self.windows[case_ids];refs=self.references[case_ids]
        def field(op,z,k):
            step=torch.full((len(z),),k,dtype=torch.long)
            return self.plant.field(op.model.control,z,windows[:,k],step)
        transition=lambda z,u,k:self.plant.transition(z,u,torch.full((len(z),),k,dtype=torch.long))
        stage=lambda z,u,k:p.stage_multiplier*(self.plant.penalties(z-refs[:,k])+self.plant.r_cell*u.square().sum(-1))
        terminal=lambda z:self.plant.terminal_multiplier*self.plant.penalties(z-refs[:,-1])
        old_policy=lambda z,k:field(self.old,z,k)
        new_policy=lambda z,k:field(self.new,z,k)
        profile=torch.sin(torch.linspace(0,np.pi,self.plant.Bd.shape[-1],dtype=torch.float64))*.02
        with torch.no_grad():
            for k in steps:
                z=torch.cat([torch.as_tensor(self.rollouts[name]['X'][:,k]) for name in ('previous','candidate')])
                old=old_policy(z,int(k));new=new_policy(z,int(k))
                for variant in ('candidate','perturb_plus','perturb_minus'):
                    action=None if variant=='candidate' else (old+profile*(1 if variant=='perturb_plus' else -1)).clamp(-p.action_limit,p.action_limit)
                    for h in (1,8):
                        if h==8 and p.n_steps-int(k)<8:continue
                        window=min(h,p.n_steps-int(k))
                        # Perturb only the first action; afterwards use old (isolates a nearby action).
                        policy=new_policy if variant=='candidate' else old_policy
                        delta,totals,endpoints,prefix=continuation_comparison(z,int(k),p.n_steps,p.gamma,transition,stage,terminal,old_policy,policy,window,action)
                        end=int(k)+window
                        for critic_name,value in values.items():
                            bootstrap=[terminal(x) if end==p.n_steps else value(x,windows[:,end],torch.full((len(x),),end/p.n_steps,dtype=x.dtype)) for x in endpoints]
                            dh=prefix[1]+p.gamma**window*bootstrap[1]-prefix[0]-p.gamma**window*bootstrap[0]
                            for j in range(len(z)):
                                tol=1e-7+1e-8*max(abs(float(totals[0][j])),abs(float(totals[1][j])),1.)
                                sign=lambda x: 1 if x>tol else (-1 if x < -tol else 0)
                                aactual=new[j] if action is None else action[j]
                                rows.append(dict(case=int(self.cases[j%batch]),origin='previous' if j<batch else 'candidate',step=int(k),time=k*p.dt,segment='initial' if k<.1*p.n_steps else 'remaining',variant=variant,window_steps=window,window_seconds=window*p.dt,critic=critic_name,delta_H=float(dh[j]),delta_J_sim=float(delta[j]),tolerance=tol,sign_H=sign(float(dh[j])),sign_J=sign(float(delta[j])),action_change_rms=float((aactual-old[j]).square().mean().sqrt()),previous_suffix=float(totals[0][j])))
                write_rows(self.out/'ranking.csv',rows)
                print(f'Action ranking k={k} completed',flush=True)
        summary=[]
        for critic in values:
            for segment in ('initial','remaining'):
                for variant in ('candidate','perturb_plus','perturb_minus'):
                    for window in (1,8):
                        r=[x for x in rows if x['critic']==critic and x['segment']==segment and x['variant']==variant and x['window_steps']==window]
                        if not r:continue
                        decisive=[x for x in r if x['sign_H'] and x['sign_J']]
                        summary.append(dict(critic=critic,segment=segment,variant=variant,window_steps=window,count=len(r),decisive=len(decisive),sign_agreement=float(np.mean([x['sign_H']==x['sign_J'] for x in decisive])) if decisive else None,false_penalty=sum(x['sign_H']>0 and x['sign_J']<0 for x in r),missed_worsening=sum(x['sign_H']<=0 and x['sign_J']>0 for x in r),ties_J=sum(x['sign_J']==0 for x in r),ties_H=sum(x['sign_H']==0 for x in r),rmse=float(np.sqrt(np.mean([(x['delta_H']-x['delta_J_sim'])**2 for x in r]))),median_abs_sim=float(np.median([abs(x['delta_J_sim']) for x in r]))))
        write_rows(self.out/'ranking_summary.csv',summary)

    def solve_cuts(self):
        if not self.rollouts:self.rollout()
        rows=[];n=self.p.n_steps
        for name in ('previous','candidate'):
            r=self.rollouts[name]
            for j,c in enumerate(self.cases):
                problem=self.data.cases[int(c)];jo=float(self.data.data['J'][c]);final=float(r['J'][j]-jo);tol=max(1e-7,100*problem.ipopt_tol*max(1.,abs(jo)))
                for k in (0,int(.05*n),int(.1*n),int(.25*n),n):
                    prefix=float(r['cumulative'][j,k]);state=r['X'][j,k]
                    path=self.out/f'solve_{name}_{int(c)}_{k}.npz'
                    if k==n:
                        model=self.models[j];suffix=problem.stage_multiplier/problem.dt*problem.terminal_weight*model.state_cost(state,n)
                        # _result includes Phi in cumulative[N]; remove it from the prefix.
                        prefix-=problem.gamma**n*suffix
                        action=np.full(model.m,np.nan);status='terminal_exact';seconds=0.;residual=0.
                    else:
                        try:
                            if path.exists():
                                with np.load(path) as cache:
                                    np.testing.assert_array_equal(state,cache['state']);suffix=float(cache['cost']);action=cache['action'].copy();status=str(cache['status']);seconds=float(cache['seconds']);residual=float(cache['residual'])
                            else:
                                solution=solve_magnetic_ipopt(problem,x0=state,initial_controls=r['U'][j,k:],start=int(k))
                                suffix=solution['J'];action=solution['U'][0];status=solution['message'];seconds=solution['solve_time_seconds'];residual=solution['max_dynamics_residual']
                                np.savez_compressed(path,state=state,cost=suffix,action=action,status=status,seconds=seconds,residual=residual)
                        except RuntimeError as exc:
                            rows.append(dict(policy=name,case=int(c),step=k,time=k*problem.dt,prefix=prefix,suffix=None,gap=None,final_gap=final,gap_fraction=None,status=str(exc),solve_seconds=None,max_residual=None,action_rmse=None));continue
                    gap=prefix+problem.gamma**k*suffix-jo
                    if k in (0,n):assert abs(gap-(0 if k==0 else final))<max(1e-6,10*tol)
                    err=None if k==n else float(np.sqrt(np.mean((r['U'][j,k]-action)**2)))
                    rows.append(dict(policy=name,case=int(c),step=k,time=k*problem.dt,prefix=prefix,suffix=suffix,gap=gap,final_gap=final,gap_fraction=gap/final if final>tol else None,status=status,solve_seconds=seconds,max_residual=residual,action_rmse=err))
                    write_rows(self.out/'gap_cuts.csv',rows)
                print(f'IPOPT cuts {name} case={c} completed',flush=True)

    def gradient_terms(self,op,value,cases,steps,states=None):
        ref=op.model.cost_scale;plant=op.plant
        b=self.data.snapshots(cases,steps,ref,states=states)
        z=b['states'];oldnet=self.old.model.control
        with torch.no_grad():old=plant.field(oldnet,z,b['windows'],b['steps'])
        new=plant.field(op.model.control,z,b['windows'],b['steps'])
        last=b['steps']+1==self.p.n_steps
        refs=self.data.convert(self.data.references(cases),ref)
        def score(u,only_value=False,detach_successor=False):
            following=plant.transition(z,u,b['steps']);following=following.detach() if detach_successor else following
            cont=z.new_empty(len(z))
            cont[last]=plant.terminal_multiplier*plant.penalties(following[last]-refs[last,-1])
            cont[~last]=value(following[~last],b['next_windows'][~last],(b['steps'][~last]+1).to(z.dtype)/self.p.n_steps)
            stage=self.p.stage_multiplier*(plant.penalties(z-b['references'])+plant.r_cell*u.square().sum(-1))
            return self.p.gamma*cont if only_value else stage+self.p.gamma*cont
        with torch.no_grad():baseline=score(old)
        delta=score(new)-baseline
        signed=self.cfg['hamiltonian']['alpha']*delta.mean();relu=self.cfg['hamiltonian']['beta']*delta.relu().mean()
        continuation=score(new,only_value=True).mean()
        detached=score(new,only_value=True,detach_successor=True).mean()
        base=policy_terms(op.model,plant,b)
        return b,delta,dict(signed=signed,relu=relu,successor_value=continuation,detached_successor=detached,supervision=base['control_loss']*self.cfg['loss']['control_weight']),score,new

    @staticmethod
    def norm(loss,parameters,retain=True):
        if not loss.requires_grad:return 0.
        g=torch.autograd.grad(loss,parameters,retain_graph=retain,allow_unused=True)
        return float(torch.sqrt(sum((x.square().sum() for x in g if x is not None),loss.new_zeros(()))))

    def gradients(self):
        value=self.critic(self.a.critic);rows=[]
        # Fixed training minibatch, 75% samples in first 10%; independent diagnostic RNG.
        rng=np.random.default_rng(self.a.seed+31);count=64
        cases=rng.choice(self.data.data['train_indices'],count)
        steps=np.r_[rng.integers(0,80,48),rng.integers(80,800,16)]
        short=copy.deepcopy(self.old);short.model.config=copy.deepcopy(self.cfg)
        opt=torch.optim.Adam(short.model.control.parameters(),lr=1e-4)
        replay_cases=self.data.data['train_indices'][:2]
        initial,refs,teachers,teacher_u,windows=self.data.trajectory(replay_cases,self.ref)
        for checkpoint,op in [('start',short),('selected',self.new),('short_1',short),('short_8',short)]:
            if checkpoint in ('short_1','short_8'):
                for _ in range(1 if checkpoint=='short_1' else 7):
                    b,delta,terms,_,_=self.gradient_terms(short,value,cases,steps)
                    loss=terms['supervision']+terms['signed']+terms['relu']
                    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(short.model.control.parameters(),1.);opt.step()
            b,delta,terms,score,new=self.gradient_terms(op,value,cases,steps)
            parameters=list(op.model.control.parameters())
            u,x=op.plant.rollout(op.model.control,initial,windows)
            cost=op.plant.costs(u,x,refs)
            terms['replay_cost']=self.cfg['loss']['cost_weight']*cost.mean()/op.model.cost_scale
            terms['replay_state']=self.cfg['loss']['state_weight']*op.plant.state_errors(x,teachers).mean()/op.model.cost_scale
            target=op.plant.costs(teacher_u,teachers,refs)
            terms['replay_gap']=self.cfg['loss']['cost_gap_weight']*((cost-target)/op.model.cost_scale).square().mean()
            for term,loss in terms.items():
                rows.append(dict(checkpoint=checkpoint,term=term,weighted_value=float(loss.detach()),actor_gradient_norm=self.norm(loss,parameters),positive_fraction=float((delta>0).double().mean()),mean_delta=float(delta.detach().mean()),mean_abs_delta=float(delta.detach().abs().mean()),max_abs_delta=float(delta.detach().abs().max()),relu_mean=float(delta.detach().relu().mean())))
            # Explicit identical-action invariant and per-sample active gradient.
            with torch.no_grad():identical=score(new.detach())-score(new.detach())
            assert float(identical.abs().max())==0
            active=(delta.detach()>1e-10).nonzero().flatten()
            if len(active):
                norm=self.norm(10*delta[active[0]].relu(),parameters)
                assert norm>0
                rows.append(dict(checkpoint=checkpoint,term='active_sample_relu',weighted_value=float(10*delta[active[0]].detach()),actor_gradient_norm=norm,positive_fraction=float((delta>0).double().mean()),mean_delta=float(delta.detach().mean()),mean_abs_delta=float(delta.detach().abs().mean()),max_abs_delta=float(delta.detach().abs().max()),relu_mean=float(delta.detach().relu().mean())))
            assert self.norm(terms['detached_successor'],parameters)==0
            assert all(p.grad is None for p in value.parameters())
            write_rows(self.out/'gradients.csv',rows)
            print(f'Gradient diagnostic {checkpoint} completed',flush=True)
        torch.save(short.model.state_dict(),self.out/'short_instrumented_actor_state.pt')
        # Historical activity in original full run, not a surrogate training log.
        hist=read_rows(self.a.candidate.parent/'loss_history.csv')
        write_rows(self.out/'historical_activity.csv',[{k:r[k] for k in ('epoch','hamiltonian_mean','hamiltonian_relu','hamiltonian_positive_fraction')} for r in hist])

    def supervised_fit(self):
        if not self.rollouts:self.rollout()
        fit=copy.deepcopy(self.new);params=list(fit.model.control.parameters())
        rng=np.random.default_rng(self.a.seed+101);train=np.array(self.data.data['train_indices'][:4]);n=self.p.n_steps
        # Exactly four training trajectories; validation cases remain held out.
        cache=self.out/'supervised_actor_state.pt'
        if cache.exists():fit.model.load_state_dict(torch.load(cache,weights_only=True))
        else:
            optimizer=torch.optim.Adam(params,lr=1e-4)
            losses=[]
            for step in range(600):
                cases=rng.choice(train,128);ks=np.r_[rng.integers(0,80,96),rng.integers(80,n,32)]
                b=self.data.snapshots(cases,ks,self.ref)
                pred=self.plant.field(fit.model.control,b['states'],b['windows'],b['steps'])
                loss=(pred-b['target_u']).square().mean()
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,1.);optimizer.step()
                if step%50==0:losses.append(dict(step=step,loss=float(loss.detach())))
            torch.save(fit.model.state_dict(),cache);write_rows(self.out/'supervised_fit_history.csv',losses)
        rows=[];output_rows=[]
        for partition,cases in [('fit_train',train),('validation',self.cases)]:
            for c in cases:
                for start in range(0,n,100):
                    ks=np.arange(start,min(start+100,n));indices=np.full(len(ks),int(c));b=self.data.snapshots(indices,ks,self.ref)
                    target=b['target_u'];near=target.abs()>=.95*self.p.action_limit
                    for name,op in [('before',self.new),('after',fit)]:
                        with torch.no_grad():pred=self.plant.field(op.model.control,b['states'],b['windows'],b['steps'])
                        for j,k in enumerate(ks):
                            error=(pred[j]-target[j]).square()
                            rows.append(dict(partition=partition,case=int(c),step=int(k),segment='initial' if k<80 else 'remaining',actor=name,mse=float(error.mean()),target_near_fraction=float(near[j].double().mean()),pred_near_fraction=float((pred[j].abs()>=.95*self.p.action_limit).double().mean()),near_sse=float(error[near[j]].sum()),near_count=int(near[j].sum()),interior_sse=float(error[~near[j]].sum()),interior_count=int((~near[j]).sum())))
        write_rows(self.out/'supervised_action_errors.csv',rows)
        with torch.no_grad():u,x=self.plant.rollout(fit.model.control,self.initial,self.windows)
        np.savez_compressed(self.out/'supervised_rollout.npz',X=x.numpy(),U=u.numpy())
        cuts=read_rows(self.out/'gap_cuts.csv')
        same_state=[]
        for j,c in enumerate(self.cases):
            problem=self.data.cases[int(c)];r=rollout_controls(problem,u[j].numpy())
            output_rows.append(dict(case=int(c),before=self.rollouts['candidate']['J'][j],after=r['J'],ipopt=float(self.data.data['J'][c]),after_minus_before=r['J']-self.rollouts['candidate']['J'][j]))
            for k in (40,80,200):
                # Existing same-state IPOPT labels for the selected candidate.
                with np.load(self.out/f'solve_candidate_{int(c)}_{k}.npz') as z:
                    state=z['state'];target=z['action']
                for name,op in [('before',self.new),('after',fit)]:
                    with torch.no_grad():pred=self.plant.field(op.model.control,torch.as_tensor(state)[None],self.windows[j:j+1,k],torch.tensor([k]))[0].numpy()
                    same_state.append(dict(origin='selected_candidate_cuts',case=int(c),step=k,actor=name,rmse=float(np.sqrt(np.mean((pred-target)**2)))))
                # Additional on-policy labels for the fitted actor's actual states.
                cache=self.out/f'solve_fitted_{int(c)}_{k}.npz'
                if cache.exists():
                    with np.load(cache) as z:target=z['action'].copy();np.testing.assert_allclose(z['state'],r['X'][k],atol=1e-10)
                else:
                    solution=solve_magnetic_ipopt(problem,x0=r['X'][k],initial_controls=r['U'][k:],start=k)
                    target=solution['U'][0];np.savez_compressed(cache,state=r['X'][k],action=target,status=solution['message'],cost=solution['J'],residual=solution['max_dynamics_residual'])
                same_state.append(dict(origin='fitted_actor_cuts',case=int(c),step=k,actor='after',rmse=float(np.sqrt(np.mean((r['U'][k]-target)**2)))))
            print(f'Supervised fit evaluation case={c}',flush=True)
        write_rows(self.out/'supervised_costs.csv',output_rows);write_rows(self.out/'on_policy_action_errors.csv',same_state)
        json_write(self.out/'fit_config.json',dict(train_cases=train.tolist(),seed=self.a.seed+101,updates=600,batch_size=128,initial_fraction=.75,learning_rate=1e-4,initial_actor=str(self.a.candidate)))

    def report(self):
        from relatorio_diagnostico import make_report
        make_report(self)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous',type=Path,default=Path('results_sampling/full/adaptive/mionet.pt'))
    parser.add_argument('--candidate',type=Path,default=Path('results_hamiltonian/full_run/both/mionet.pt'))
    parser.add_argument('--critic',type=Path,default=Path('results_hamiltonian/full_run/both/value_critic.pt'))
    parser.add_argument('--dataset',type=Path,default=Path('results_mionet/dataset.npz'))
    parser.add_argument('--out',type=Path,default=Path('results_hamiltonian/diagnostico'))
    parser.add_argument('--seed',type=int,default=20261114)
    parser.add_argument('--phase',choices=['all','ranking','gradients','cuts','fit','report'],default='all')
    a=parser.parse_args();d=Diagnostic(a)
    if a.phase=='all':
        for phase in ('rollout','ranking','gradients','solve_cuts','supervised_fit','report'):getattr(d,phase)()
    else:getattr(d,{'cuts':'solve_cuts','fit':'supervised_fit'}.get(a.phase,a.phase))()


if __name__=='__main__':main()
