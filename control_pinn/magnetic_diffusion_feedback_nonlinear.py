"""Nonlinear-branch DeepONet: IPOPT pretraining and full feedback BPTT."""
import argparse
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from deeponet_model import mlp, runtime
from magnetic_diffusion_numeric import ProblemConfig, initial_profile
from nonlinear_magnetic_model import (NonlinearMagneticModel,
    DifferentiableNonlinearMagneticModel, solve_nonlinear_ipopt, stationarity)
from operator_config import sample_problem, write_json


class NonlinearFeedbackDeepONet(nn.Module):
    def __init__(self,problem,settings):
        super().__init__()
        latent = settings['latent_dim']
        self.branch = mlp(problem.n_elements-1,settings['branch_hidden'],latent,'tanh')
        self.trunk = mlp(2,settings['trunk_hidden'],latent,'tanh')
        self.T, self.limit = problem.T,problem.action_limit
        self.register_buffer('positions',torch.tensor(
            (np.arange(problem.n_elements)+.5)/problem.n_elements,dtype=torch.float64))

    def bound(self,u):
        return u if self.limit is None else self.limit*torch.tanh(u/self.limit)

    def forward(self,z,times):
        branch = self.branch(z)  # Exactly one branch call per state/update.
        x = self.positions.expand(len(z),-1)
        coords = torch.stack((x,(times/self.T)[:,None].expand_as(x)),-1)
        return self.bound(torch.einsum('bl,bml->bm',branch,self.trunk(coords)))

    def trunk_grid(self,n_steps):
        t = torch.arange(n_steps,device=self.positions.device,dtype=self.positions.dtype)/n_steps
        x = self.positions.expand(n_steps,-1)
        return self.trunk(torch.stack((x,t[:,None].expand_as(x)),-1))

    def feedback(self,plant,initial):
        tau = self.trunk_grid(plant.problem.n_steps)
        states, controls = [initial],[]
        for k in range(plant.problem.n_steps):
            u = self.bound(self.branch(states[-1])@tau[k].T)
            controls.append(u)
            # No detach: both the plant and feedback belong to the BPTT graph.
            states.append(plant.step(states[-1],u,k))
        return torch.stack(states,1),torch.stack(controls,1)


def make_models(config,device_override=None):
    device,dtype = runtime(config['training'],device_override)
    problem = ProblemConfig(**config['problem'])
    numerical = NonlinearMagneticModel(problem,config['dynamics']['nonlinear_strength'])
    differentiable = DifferentiableNonlinearMagneticModel(numerical).to(device=device,dtype=dtype)
    net = NonlinearFeedbackDeepONet(problem,config['model']).to(device=device,dtype=dtype)
    return net,differentiable,numerical


def signature(config):
    selected = {k:config[k] for k in ('problem','dynamics','sampling','dataset','evaluation')}
    return hashlib.sha256(json.dumps(selected,sort_keys=True).encode()).hexdigest()


def generate(config,directory):
    directory = Path(directory); directory.mkdir(parents=True,exist_ok=True)
    model = NonlinearMagneticModel(ProblemConfig(**config['problem']),config['dynamics']['nonlinear_strength'])
    arrays, summaries, offset = {},[],0
    for split in ('train','validation','test'):
        initials, states, controls, costs, ids = [],[],[],[],[]
        count = config['dataset'][split+'_cases']
        for j in range(count):
            identifier=offset+j
            if split=='test' and j==0:
                values=dict(config['problem'],initial_modes=config['evaluation']['initial_modes'],
                            initial_mode_numbers=config['evaluation']['initial_mode_numbers'])
                case=ProblemConfig(**values)
            else:
                sampling=dict(config['sampling'],reference_terms=[])
                case=sample_problem({'problem':config['problem'],'sampling':sampling},identifier)
            initial=initial_profile(model.x[1:-1],case)
            result=solve_nonlinear_ipopt(model,initial)
            initials.append(initial); states.append(result['X']); controls.append(result['U'])
            costs.append(result['J']); ids.append(identifier)
            summaries.append(dict(split=split,case_id=identifier,cost=result['J'],
                                  residual=result['max_dynamics_residual'],iterations=result['iterations']))
            print(json.dumps(dict(stage='IPOPT data',split=split,case=j+1,total=count,cost=result['J'])),flush=True)
        arrays[split+'_initials']=np.array(initials)
        arrays[split+'_states']=np.array(states)
        arrays[split+'_controls']=np.array(controls)
        arrays[split+'_costs']=np.array(costs)
        arrays[split+'_ids']=np.array(ids)
        offset+=count
    arrays['signature']=np.array(signature(config))
    np.savez_compressed(directory/'dataset.npz',**arrays)
    write_json(directory/'dataset_summary.json',dict(signature=signature(config),cases=summaries,
               fixed_reference={k:v for k,v in asdict(model.config).items() if k.startswith('reference_')}))
    return arrays


def load_data(config,directory):
    path=Path(directory)/'dataset.npz'
    if not path.exists(): return generate(config,directory)
    with np.load(path) as saved: data={key:saved[key] for key in saved.files}
    if str(data['signature'])!=signature(config):
        raise ValueError('Dataset/config mismatch; use another output directory')
    return data


def tensor(value,plant):
    return torch.as_tensor(value,device=plant.mass.device,dtype=plant.mass.dtype)


def assess(net,plant,initials,alpha):
    net.eval()
    with torch.no_grad():
        states,controls=net.feedback(plant,tensor(initials,plant))
        costs=plant.cost(states,controls)
    residual,raw=stationarity(plant,states.detach(),controls.detach(),alpha,False)
    return dict(mean_cost=float(costs.mean()),stationarity_rms=float(residual.square().mean().sqrt()),
                raw_stationarity_rms=float(raw.square().mean().sqrt())),states,controls


def save_checkpoint(net,config,path,phase,epoch,metrics):
    torch.save(dict(state_dict=net.state_dict(),config=config,phase=phase,epoch=epoch,
                    metrics=metrics,reference={k:v for k,v in asdict(ProblemConfig(**config['problem'])).items()
                    if k.startswith('reference_')},T=config['problem']['T']),path)


def load_checkpoint(path,device='auto'):
    saved=torch.load(path,map_location='cpu',weights_only=False)
    net,plant,numerical=make_models(saved['config'],device)
    net.load_state_dict(saved['state_dict']); net.eval()
    return net,plant,numerical,saved


def collect_dagger(net,plant,numerical,initials):
    net.eval()
    with torch.no_grad(): states,controls=net.feedback(plant,tensor(initials,plant))
    states,controls=states.cpu().numpy(),controls.cpu().numpy()
    zs,ts,us=[],[],[]
    for i in range(len(initials)):
        for k in range(plant.problem.n_steps):
            result=solve_nonlinear_ipopt(numerical,states[i,k],start=k,initial_controls=controls[i,k:])
            zs.append(states[i,k]); ts.append(k*plant.problem.dt); us.append(result['U'][0])
            if (k+1)%20==0 or k+1==plant.problem.n_steps:
                print(json.dumps(dict(stage='DAgger IPOPT suffix',case=i+1,
                    cases=len(initials),step=k+1,steps=plant.problem.n_steps)),flush=True)
    return np.array(zs),np.array(ts),np.array(us)


def train(config,directory):
    root=Path(directory); root.mkdir(parents=True,exist_ok=True)
    c=copy.deepcopy(config)
    settings=c['training']; weight=float(settings['stationarity_weight'])
    if (not np.isfinite(weight) or weight<0 or not np.isfinite(settings['projection_alpha'])
            or settings['projection_alpha']<=0):
        raise ValueError('Nonnegative stationarity_weight and positive projection_alpha required')
    torch.manual_seed(settings['seed']); np.random.seed(settings['seed'])
    net,plant,numerical=make_models(c)
    if settings.get('init_checkpoint'):
        source=torch.load(settings['init_checkpoint'],map_location=plant.mass.device,weights_only=False)
        if signature(source['config'])!=signature(c):
            raise ValueError('Initial checkpoint must use the same dynamics, reference and data split')
        net.load_state_dict(source['state_dict'])
    data=load_data(c,root)
    write_json(root/'config.json',c)
    write_json(root/'runtime.json',dict(device=str(plant.mass.device),dtype=str(plant.mass.dtype),
        torch_version=torch.__version__,cuda_version=torch.version.cuda,
        gpu=torch.cuda.get_device_name(plant.mass.device) if plant.mass.is_cuda else None))
    z=data['train_states'][:,:-1].reshape(-1,numerical.n)
    t=np.tile(numerical.t[:-1],len(data['train_initials']))
    u=data['train_controls'].reshape(-1,numerical.m)
    history,aggregation,best=[],[],float('inf')
    checkpoint=root/'best.pt'
    alpha=settings['projection_alpha']
    started=time.perf_counter()

    def validate(phase,epoch,loss,extra=None):
        nonlocal best
        metrics,_,_=assess(net,plant,data['validation_initials'],alpha)
        record=dict(phase=phase,epoch=epoch,loss=float(loss),**metrics,elapsed_seconds=time.perf_counter()-started)
        if extra: record.update(extra)
        history.append(record)
        if metrics['mean_cost']<best:
            best=metrics['mean_cost']; save_checkpoint(net,c,checkpoint,phase,epoch,metrics)
        write_json(root/'progress.json',dict(latest=record,best_validation_cost=best,aggregation=aggregation))
        print(json.dumps(record),flush=True)
        return metrics['mean_cost']

    def supervised(epochs,phase):
        zs,ts,us=[tensor(a,plant) for a in (z,t,u)]
        optimizer=torch.optim.Adam(net.parameters(),lr=settings['pretrain_learning_rate'])
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,max(epochs,1),eta_min=settings['min_learning_rate'])
        for epoch in range(epochs):
            net.train(); losses=[]
            for ids in torch.randperm(len(z),device=zs.device).split(settings['supervised_batch_size']):
                loss=(net(zs[ids],ts[ids])-us[ids]).square().mean()
                optimizer.zero_grad(); loss.backward(); optimizer.step(); losses.append(float(loss.detach()))
            scheduler.step()
            if (epoch+1)%settings['validate_every']==0 or epoch+1==epochs:
                validate(phase,epoch+1,np.mean(losses))

    def finetune(epochs,phase):
        initial=tensor(data['train_initials'],plant)
        optimizer=torch.optim.Adam(net.parameters(),lr=settings['rollout_learning_rate'])
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,max(epochs,1),eta_min=settings['min_learning_rate'])
        for epoch in range(epochs):
            net.train(); losses=[]; costs=[]; residuals=[]
            for ids in torch.randperm(len(initial),device=initial.device).split(settings['rollout_batch_size']):
                states,controls=net.feedback(plant,initial[ids])
                cost=plant.cost(states,controls).mean()
                if weight>0:
                    residual,_=stationarity(plant,states,controls,alpha,True)
                    est=residual.square().mean()
                else:
                    # Still report stationarity with zero regularization weight.
                    residual,_=stationarity(plant,states.detach(),controls.detach(),alpha,False)
                    est=residual.square().mean().detach()
                loss=cost+weight*est
                optimizer.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),settings['gradient_clip'])
                optimizer.step()
                losses.append(float(loss.detach())); costs.append(float(cost.detach())); residuals.append(float(est.detach()))
            scheduler.step()
            if (epoch+1)%settings['validate_every']==0 or epoch+1==epochs:
                validate(phase,epoch+1,np.mean(losses),dict(train_rollout_cost=float(np.mean(costs)),
                    train_stationarity_mse=float(np.mean(residuals)),stationarity_weight=weight))

    supervised(settings['pretrain_epochs'],'pretrain')
    if not checkpoint.exists(): validate('initial',0,0.)
    net.load_state_dict(torch.load(checkpoint,map_location=plant.mass.device,weights_only=False)['state_dict'])
    finetune(settings['rollout_epochs'],'rollout')
    for round_index in range(c['dagger']['rounds']):
        net.load_state_dict(torch.load(checkpoint,map_location=plant.mass.device,weights_only=False)['state_dict'])
        count=c['dagger'].get('collection_cases',len(data['train_initials']))
        if not 1<=count<=len(data['train_initials']):
            raise ValueError('DAgger collection_cases must select training cases')
        extra=collect_dagger(net,plant,numerical,data['train_initials'][:count])
        before=len(z)
        z,t,u=[np.concatenate((a,b)) for a,b in zip((z,t,u),extra)]
        aggregation.append(dict(round=round_index+1,before=before,collected=len(extra[0]),after=len(z)))
        np.savez_compressed(root/f'dagger_round_{round_index+1}.npz',states=extra[0],times=extra[1],actions=extra[2])
        supervised(c['dagger']['pretrain_epochs'],f'dagger_{round_index+1}_supervised')
        finetune(c['dagger']['rollout_epochs'],f'dagger_{round_index+1}_rollout')
    np.savez_compressed(root/'aggregated_training.npz',states=z,times=t,actions=u)
    write_json(root/'training_metrics.json',dict(history=history,aggregation=aggregation,
        best_validation_cost=best,elapsed_seconds=time.perf_counter()-started))
    return evaluate(checkpoint,root/'evaluation',settings['device'],root/'dataset.npz')


def comparison_map(t_edges,x_edges,network,optimal,path,title,value_label,error_label):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    delta=network-optimal
    limit=max(float(np.max(np.abs(network))),float(np.max(np.abs(optimal))),1e-12)
    error_limit=max(float(np.max(np.abs(delta))),1e-12)
    fig,axes=plt.subplots(1,3,figsize=(15,4.6),sharex=True,sharey=True,layout='constrained')
    common=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit)
    for ax,field,name in zip(axes[:2],(network,optimal),('DeepONet em malha fechada','Referência IPOPT')):
        image=ax.pcolormesh(t_edges,x_edges,field.T,shading='flat',cmap='RdBu_r',norm=common,rasterized=True)
        ax.set(title=name,xlabel='Tempo t (s)')
    fig.colorbar(image,ax=list(axes[:2]),label=value_label)
    image=axes[2].pcolormesh(t_edges,x_edges,delta.T,shading='flat',cmap='RdBu_r',
                           norm=TwoSlopeNorm(vmin=-error_limit,vcenter=0,vmax=error_limit),rasterized=True)
    axes[2].set(title='Diferença: DeepONet − IPOPT',xlabel='Tempo t (s)')
    axes[0].set_ylabel('Posição x (m)')
    fig.colorbar(image,ax=axes[2],label=error_label)
    fig.suptitle(title)
    fig.savefig(path,dpi=180); plt.close(fig)


def evaluate(checkpoint,directory,device='auto',dataset_path=None):
    net,plant,numerical,saved=load_checkpoint(checkpoint,device)
    c=saved['config']; root=Path(directory); root.mkdir(parents=True,exist_ok=True)
    source=Path(dataset_path) if dataset_path else Path(checkpoint).parent/'dataset.npz'
    with np.load(source) as stored: data={k:stored[k] for k in stored.files}
    if str(data['signature'])!=signature(c): raise ValueError('Evaluation dataset mismatch')
    metrics,states,controls=assess(net,plant,data['test_initials'],c['training']['projection_alpha'])
    residual,raw=stationarity(plant,states.detach(),controls.detach(),c['training']['projection_alpha'],False)
    teacher_residual,_=stationarity(plant,tensor(data['test_states'],plant),
        tensor(data['test_controls'],plant),c['training']['projection_alpha'],False)
    teacher_residual=teacher_residual.detach().cpu().numpy()
    states,controls=states.detach().cpu().numpy(),controls.detach().cpu().numpy()
    residual,raw=residual.detach().cpu().numpy(),raw.detach().cpu().numpy()
    rows=[]
    for i in range(len(states)):
        replay=numerical.replay(controls[i],data['test_initials'][i])
        if not np.allclose(replay['X'],states[i],rtol=1e-8,atol=1e-9):
            raise AssertionError('Differentiable/numerical closed-loop replay mismatch')
        cost=replay['J']; target=float(data['test_costs'][i]); gap=cost-target
        rows.append(dict(case=i,case_id=int(data['test_ids'][i]),network_cost=cost,ipopt_cost=target,
            cost_gap=gap,relative_cost_gap=gap/max(abs(target),1e-12),
            stationarity_rms=float(np.sqrt(np.mean(residual[i]**2))),
            stationarity_l2=float(np.linalg.norm(residual[i])),
            raw_stationarity_rms=float(np.sqrt(np.mean(raw[i]**2))),
            ipopt_stationarity_rms=float(np.sqrt(np.mean(teacher_residual[i]**2))),
            control_trajectory_rmse=float(np.sqrt(np.mean((controls[i]-data['test_controls'][i])**2)))))
    chosen=0
    row=rows[chosen]
    title=(f'Teste {row["case_id"]}: z₀, modos {c["evaluation"]["initial_mode_numbers"]}; '
           f'referência, modos {list(numerical.config.reference_mode_numbers)} | '
           f'gap={100*row["relative_cost_gap"]:.3f}%')
    comparison_map(numerical.t,numerical.x,controls[chosen],data['test_controls'][chosen],
        root/'test_control_map.png',title,'Controle u (adimensional)','Δu (adimensional)')
    # P1 potential has a constant spatial derivative within each element.
    potentials=numerical.config.potential_scale*np.pad(
        np.stack((states[chosen],data['test_states'][chosen])),((0,0),(0,0),(1,1)))
    network_field,ipopt_field=-np.diff(potentials,axis=-1)/np.diff(numerical.x)
    # Center each saved time sample in its bin, clipped to the simulation horizon.
    t=numerical.t
    t_edges=np.r_[t[0],(t[:-1]+t[1:])/2,t[-1]]
    comparison_map(t_edges,numerical.x,network_field,ipopt_field,
        root/'test_magnetic_field_map.png',title,'Campo magnético Bᵧ (T)','ΔBᵧ (T)')
    np.savez_compressed(root/'test_rollouts.npz',states=states,controls=controls,
        ipopt_states=data['test_states'],ipopt_controls=data['test_controls'],
        stationarity=residual,raw_gradient=raw,t=numerical.t,x=numerical.x,
        reference=numerical.reference_states)
    result=dict(cases=rows,mean_network_cost=float(np.mean([r['network_cost'] for r in rows])),
        mean_relative_cost_gap=float(np.mean([r['relative_cost_gap'] for r in rows])),
        stationarity_weight=c['training']['stationarity_weight'],nonlinear_strength=numerical.beta,
        selected_phase=saved['phase'],selected_epoch=saved['epoch'],
        map_case_id=row['case_id'],test_initial_mode_numbers=c['evaluation']['initial_mode_numbers'],
        reference_mode_numbers=list(numerical.config.reference_mode_numbers))
    write_json(root/'metrics.json',result)
    return result


def refine(checkpoint,directory,steps,device='auto'):
    """Full-batch L-BFGS of the SAME BPTT cost plus stationarity objective."""
    import shutil
    root=Path(directory)
    net,plant,numerical,saved=load_checkpoint(checkpoint,device)
    c=copy.deepcopy(saved['config']); data=load_data(c,root)
    if not (root/'before_refinement.pt').exists():
        shutil.copy2(checkpoint,root/'before_refinement.pt')
    initial=tensor(data['train_initials'],plant)
    weight=c['training']['stationarity_weight']; alpha=c['training']['projection_alpha']
    best=assess(net,plant,data['validation_initials'],alpha)[0]['mean_cost']
    optimizer=torch.optim.LBFGS(net.parameters(),lr=1.,max_iter=10,history_size=30,
        line_search_fn='strong_wolfe',tolerance_grad=1e-10,tolerance_change=1e-12)
    history=[]; started=time.perf_counter()
    for iteration in range(0,steps,10):
        def closure():
            optimizer.zero_grad()
            states,controls=net.feedback(plant,initial)
            cost=plant.cost(states,controls).mean()
            if weight>0:
                residual,_=stationarity(plant,states,controls,alpha,True)
                loss=cost+weight*residual.square().mean()
            else:
                loss=cost
            loss.backward()
            return loss
        net.train(); optimizer.step(closure)
        metrics,_,_=assess(net,plant,data['validation_initials'],alpha)
        record=dict(iteration=iteration+10,**metrics,elapsed_seconds=time.perf_counter()-started)
        history.append(record)
        if metrics['mean_cost']<best:
            best=metrics['mean_cost']
            c['refinement']=dict(method='L-BFGS full closed-loop BPTT',max_iterations=steps)
            save_checkpoint(net,c,root/'best.pt','rollout_lbfgs',iteration+10,metrics)
        write_json(root/'refinement_metrics.json',dict(history=history,best_validation_cost=best))
        print(json.dumps(record),flush=True)
    return evaluate(root/'best.pt',root/'evaluation',device,root/'dataset.npz')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('generate','train','evaluate','refine'))
    parser.add_argument('--config',default='config_deeponet_nonlinear.json')
    parser.add_argument('--output',default='results_deeponet_nonlinear')
    parser.add_argument('--checkpoint')
    parser.add_argument('--device')
    parser.add_argument('--stationarity-weight',type=float)
    parser.add_argument('--dagger-rounds',type=int)
    parser.add_argument('--steps',type=int,default=500)
    args=parser.parse_args()
    if args.command in ('evaluate','refine'):
        if not args.checkpoint: parser.error('--checkpoint is required')
        result=(refine(args.checkpoint,args.output,args.steps,args.device or 'auto')
            if args.command=='refine' else evaluate(args.checkpoint,args.output,args.device or 'auto'))
        print(json.dumps(result,indent=2)); return
    config=json.loads(Path(args.config).read_text())
    if args.device: config['training']['device']=args.device
    if args.stationarity_weight is not None: config['training']['stationarity_weight']=args.stationarity_weight
    if args.dagger_rounds is not None: config['dagger']['rounds']=args.dagger_rounds
    if args.command=='generate': generate(config,args.output)
    else: print(json.dumps(train(config,args.output),indent=2))


if __name__=='__main__': main()
