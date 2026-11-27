"""Discrete policy improvement, independent of affine/quadratic dynamics.

Callbacks in discrete_scores accept batch (states, actions, steps); value and
terminal accept (states, steps). They return one scalar per transition.
"""
import copy
import numpy as np
import torch
from torch import nn


def returns_to_go(stage, terminal, gamma):
    values = [terminal]
    for k in range(stage.shape[1]-1, -1, -1):
        values.append(stage[:, k] + gamma * values[-1])
    return torch.stack(values[::-1], 1)


def discrete_scores(states, actions, steps, transition, stage, value, terminal, horizon, gamma, context=None):
    successor = transition(states, actions, steps)
    last = steps + 1 == horizon
    continuation = successor.new_empty(len(states))
    if last.any():
        continuation[last] = terminal(successor[last], steps[last]+1) if context is None else terminal(successor[last], steps[last]+1, context[last])
    if (~last).any():
        continuation[~last] = value(successor[~last], steps[~last]+1) if context is None else value(successor[~last], steps[~last]+1, context[~last])
    return stage(states, actions, steps) + gamma * continuation


def improvement(states, candidate, previous, steps, transition, stage, value, terminal, horizon, gamma, context=None):
    with torch.no_grad():
        old = discrete_scores(states, previous, steps, transition, stage, value, terminal, horizon, gamma, context)
    new = discrete_scores(states, candidate, steps, transition, stage, value, terminal, horizon, gamma, context)
    delta = new-old
    return delta.mean(), delta.relu().mean(), (delta.detach()>0).to(delta.dtype).mean()


class ScalarValue(nn.Module):
    def __init__(self, n, w, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2*n+w+1, width), nn.Tanh(), nn.Linear(width,width), nn.Tanh(), nn.Linear(width,1))
        self.register_buffer('input_scale', torch.ones(2*n+w+1))
        self.register_buffer('output_scale', torch.ones(()))

    def features(self, state, window, time):
        return torch.cat((state, state.square(), window, time[:,None]), -1)

    def forward(self, state, window, time):
        return self.net(self.features(state,window,time)/self.input_scale).squeeze(-1)*self.output_scale


class HamiltonianRound:
    """One frozen reference policy per train_operator invocation.

    Reevaluate from scratch on every new invocation/reference checkpoint. Candidate
    successors are added every epoch, but ALL continuation labels follow pi_i.
    The existing costate network remains part of the unchanged base objective.
    """
    def __init__(self, model, plant, data, directory, source_sha):
        self.settings = model.config['hamiltonian']; self.plant = plant; self.data = data
        self.reference = copy.deepcopy(model.control).eval().requires_grad_(False)
        ref = model.cost_scale
        self.value = ScalarValue(plant.Ad.shape[0], model.config['sensors']['reference_times']*model.config['sensors']['reference_points'], self.settings['width']).to(ref)
        self.optimizer = torch.optim.Adam(self.value.parameters(), lr=self.settings['learning_rate'])
        self.rng = np.random.default_rng(model.config['training']['seed']+817)
        self.cases = np.asarray(data.data['train_indices'][:self.settings['replay_cases']], int)
        self.initial, self.references, _, _, self.windows = data.trajectory(self.cases, ref)
        self.bank = []; self.directory = directory; self.source_sha = source_sha; self.logs = []

    def stage(self, z, u, reference):
        p = self.plant
        return p.problem.stage_multiplier*(p.penalties(z-reference)+p.r_cell*u.square().sum(-1))

    def terminal(self, z, reference):
        return self.plant.terminal_multiplier*self.plant.penalties(z-reference)

    @torch.no_grad()
    def continuation(self, states, start):
        p = self.plant; n = p.problem.n_steps; z = states
        zs = [z]; stages = []
        # states has several equally sized groups, all at the same absolute k.
        repeats = len(states)//len(self.cases)
        windows = self.windows.repeat(repeats,1,1); references = self.references.repeat(repeats,1,1)
        for k in range(start,n):
            steps = torch.full((len(z),),k,device=z.device,dtype=torch.long)
            u = p.field(self.reference,z,windows[:,k],steps)
            stages.append(self.stage(z,u,references[:,k])); z = p.transition(z,u,steps); zs.append(z)
        terminal = self.terminal(z,references[:,-1])
        if start == n:
            returns = terminal[:,None]
        else:
            returns = returns_to_go(torch.stack(stages,1),terminal,p.problem.gamma)
        steps = torch.arange(start,n+1,device=z.device).expand(len(z),-1)
        self.bank.append((torch.stack(zs,1).reshape(-1,z.shape[-1]),windows[:,start:].reshape(-1,windows.shape[-1]),steps.reshape(-1),returns.reshape(-1),torch.as_tensor(np.tile(self.cases,repeats),device=z.device)[:,None].expand(-1,n-start+1).reshape(-1)))

    def refresh(self, model, epoch):
        p = self.plant; n = p.problem.n_steps
        with torch.no_grad():
            if not self.bank:
                self.continuation(self.initial,0)
            _, candidate_states = p.rollout(model.control,self.initial,self.windows)
            starts = sorted(set([1, max(1,(n+9)//10), n//2, n-1]))
            for start in starts:
                z = candidate_states[:,start]
                noise = torch.as_tensor(self.rng.normal(size=z.shape), device=z.device,dtype=z.dtype)*self.settings['neighborhood_std']
                self.continuation(torch.cat([z,z+noise,z-noise]),start)
        # Keep previous-policy replay plus current candidate neighborhoods.
        self.bank = [self.bank[0]] + self.bank[-len(starts):]
        z,w,k,g = [torch.cat([b[i] for b in self.bank]) for i in range(4)]
        self.value.requires_grad_(True).train()
        with torch.no_grad():
            if epoch == 1:
                features = self.value.features(z,w,k.to(z.dtype)/n)
                self.value.input_scale.copy_(features.square().mean(0).sqrt().clamp_min(.01))
                self.value.output_scale.copy_(g.square().mean().sqrt().clamp_min(1e-4))
        # Disjoint samples monitor interpolation, never select actor weights here.
        hold = torch.arange(len(z),device=z.device)%5 == 0
        train_ids = (~hold).nonzero().flatten()
        for _ in range(self.settings['critic_steps']):
            chosen = torch.as_tensor(self.rng.integers(0,len(train_ids),size=self.settings['batch_size']),device=z.device)
            ix = train_ids[chosen]
            prediction = self.value(z[ix],w[ix],k[ix].to(z.dtype)/n)
            loss = ((prediction-g[ix])/self.value.output_scale).square().mean()
            self.optimizer.zero_grad(); loss.backward(); self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.value.eval().requires_grad_(False)
        with torch.no_grad():
            residual = self.value(z[hold],w[hold],k[hold].to(z.dtype)/n)-g[hold]
            rmse = float(residual.square().mean().sqrt())
        self.logs.append(dict(epoch=epoch, samples=len(z), critic_holdout_rmse=rmse))
        self.replay = (z,w,k)
        self.replay_cases = torch.cat([b[4] for b in self.bank])
        torch.save(dict(source_sha=self.source_sha, state_dict=self.value.state_dict(), logs=self.logs),self.directory/'value_critic.pt')

    def save_selected(self, actor_checkpoint, actor_epoch, evaluation_epoch):
        """Pair a selected actor with the exact frozen value weights used then."""
        from pathlib import Path
        from mionet_dagger import checkpoint_sha
        target = self.directory / 'value_critic_selected.pt'
        temporary = target.with_suffix('.pt.tmp')
        payload = dict(format_version=1, source_sha=self.source_sha,
                       actor_sha=checkpoint_sha(actor_checkpoint), actor_epoch=actor_epoch,
                       evaluation_epoch=evaluation_epoch, config=self.settings,
                       state_dict={k:v.detach().cpu().clone() for k,v in self.value.state_dict().items()},
                       logs=list(self.logs))
        torch.save(payload,temporary)
        temporary.replace(target)

    def terms(self, model, batch):
        # Half teacher samples, half frozen-policy/candidate-neighborhood replay.
        z,w,k = self.replay
        valid = (k < model.problem.n_steps).nonzero().flatten()
        ix = valid[torch.as_tensor(self.rng.integers(0,len(valid),size=len(batch['states'])),device=z.device)]
        states = torch.cat((batch['states'],z[ix])); windows = torch.cat((batch['windows'],w[ix])); steps = torch.cat((batch['steps'],k[ix]))
        # Absolute case/time metadata aligns future windows and forcing.
        cases = torch.cat((torch.as_tensor(batch['case_indices'],device=z.device),self.replay_cases[ix]))
        case_np = cases.cpu().numpy(); step_np = steps.cpu().numpy()
        next_windows = self.data.convert(self.data.windows(case_np,step_np+1),states)
        refs = self.data.convert(self.data.references(case_np),states)
        current_ref = refs[torch.arange(len(states),device=z.device),steps]
        terminal_ref = refs[:,-1]
        with torch.no_grad():
            previous = self.plant.field(self.reference,states,windows,steps)
        action = self.plant.field(model.control,states,windows,steps)
        # The same generic discrete operator is used by the nonlinear tests.
        ids = torch.arange(len(states),device=z.device)
        mean, relu, fraction = improvement(
            states, action, previous, steps, self.plant.transition,
            lambda state,u,k: self.stage(state,u,current_ref),
            lambda state,k,ix: self.value(state,next_windows[ix],k.to(states.dtype)/model.problem.n_steps),
            lambda state,k,ix: self.terminal(state,terminal_ref[ix]),
            model.problem.n_steps,model.problem.gamma,context=ids)
        return dict(hamiltonian_mean=mean,hamiltonian_relu=relu,hamiltonian_positive_fraction=fraction)
