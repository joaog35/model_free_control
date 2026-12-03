"""Shared NumPy/PyTorch/CasADi nonlinear FEM magnetic diffusion.

D(z)=D0*(1+beta*z**2), with the coefficient frozen at the start of
an implicit diffusion step (lagged/semi-implicit Euler). beta=0 exactly
recovers the repository's linear FEM/implicit-Euler simulator.
"""
from dataclasses import asdict
import time

import numpy as np
from scipy.linalg import solve
import torch
from torch import nn

from magnetic_diffusion_numeric import (LinearMagneticModel, ProblemConfig, _result,
                                         solve_magnetic_ipopt)


class NonlinearMagneticModel(LinearMagneticModel):
    def __init__(self, problem, nonlinear_strength=0.):
        super().__init__(problem)
        self.beta = float(nonlinear_strength)
        if not np.isfinite(self.beta) or self.beta < 0:
            raise ValueError('nonlinear_strength must be finite and nonnegative')
        # Elementwise difference of the P1 nodal field, with zero Dirichlet ends.
        self.difference = np.diff(np.eye(self.n + 2), axis=0)[:, 1:-1]

    def transition(self, z, action, step):
        if self.beta == 0:
            return super().transition(z, action, step)
        full = np.pad(z, (1, 1))
        left, right = full[:-1], full[1:]
        coefficient = 1 + self.beta / 3 * (left**2 + left*right + right**2)
        stiffness = self.difference.T @ (coefficient[:, None] * self.difference) / self.h
        lhs = self.mass + self.config.dt*self.diffusivity*stiffness
        rhs = self.mass @ z + self.config.dt*self.input_rate*(
            self.control_load @ action + self.forcing_load[:, step])
        return solve(lhs, rhs, assume_a='pos')

    def result(self, states, controls, start=0, **metadata):
        result = _result(self, states, controls, start=start, **metadata)
        residual = np.asarray(states)[1:] - np.array([
            self.transition(z, u, start+k)
            for k, (z,u) in enumerate(zip(states[:-1], controls))])
        result['max_dynamics_residual'] = float(np.max(np.abs(residual)))
        result['nonlinear_strength'] = self.beta
        result['integration'] = 'FEM P1, Gauss-2 coefficient, lagged-diffusivity implicit Euler'
        return result

    def replay(self, controls, initial, start=0):
        controls = np.array([self.bounded_action(u) for u in controls])
        if controls.shape != (self.config.n_steps-start,self.m):
            raise ValueError('Control sequence must cover the remaining horizon')
        states = [self.initial_state(initial)]
        for k,u in enumerate(controls):
            states.append(self.transition(states[-1], u, start+k))
        return self.result(states, controls, start=start)


def solve_nonlinear_ipopt(model, initial, start=0, initial_controls=None):
    """Original absolute clock/terminal T; suffix discounts relative to start."""
    if model.beta == 0:
        original = LinearMagneticModel(model.config)
        if np.array_equal(model.reference_states, original.reference_states):
            return solve_magnetic_ipopt(model.config, initial, initial_controls, start)
    import casadi as ca
    c = model.config
    if not isinstance(start, (int, np.integer)) or not 0 <= start < c.n_steps:
        raise ValueError('Invalid suffix start step')
    remaining = c.n_steps - start
    controls = np.zeros((remaining, model.m)) if initial_controls is None else initial_controls
    guess = model.replay(controls, initial, start)
    opti = ca.Opti()
    X, U = opti.variable(model.n, remaining+1), opti.variable(model.m, remaining)
    opti.subject_to(X[:, 0] == model.initial_state(initial))
    M, D, B = ca.DM(model.mass), ca.DM(model.difference), ca.DM(model.control_load)
    Q, R = ca.DM(model.Q), ca.DM(model.R)
    objective = 0
    for j in range(remaining):
        k = start+j
        z = ca.vertcat(0., X[:,j], 0.)
        left, right = z[:-1], z[1:]
        coefficient = 1 + model.beta/3*(left**2+left*right+right**2)
        flux = D.T @ (coefficient * (D @ X[:,j+1])) / model.h
        residual = (M@(X[:,j+1]-X[:,j]) + c.dt*model.diffusivity*flux
                    - c.dt*model.input_rate*(B@U[:,j]+ca.DM(model.forcing_load[:,k]))) / model.h
        opti.subject_to(residual == 0)
        error = X[:,j]-ca.DM(model.reference_states[k])
        objective += c.stage_multiplier*c.gamma**j*(ca.mtimes([error.T,Q,error])+
                                                       ca.mtimes([U[:,j].T,R,U[:,j]]))
    error = X[:,-1]-ca.DM(model.reference_states[-1])
    objective += (c.stage_multiplier*c.gamma**remaining*c.terminal_weight/c.dt*
                  ca.mtimes([error.T,Q,error]))
    if c.action_limit is not None:
        opti.subject_to(opti.bounded(-c.action_limit,U,c.action_limit))
    opti.minimize(objective)
    opti.set_initial(X,guess['X'].T); opti.set_initial(U,guess['U'].T)
    opti.solver('ipopt', {'print_time':False}, dict(tol=c.ipopt_tol,
        constr_viol_tol=c.ipopt_tol,max_iter=c.ipopt_max_iter,
        print_level=c.ipopt_print_level,bound_relax_factor=0.,sb='yes'))
    started = time.perf_counter()
    solution = opti.solve()
    if not solution.stats().get('success',False):
        raise RuntimeError('Unconverged IPOPT solution rejected')
    states = np.asarray(solution.value(X)).reshape(model.n,remaining+1).T
    controls = np.asarray(solution.value(U)).reshape(model.m,remaining).T
    result = model.result(states,controls,start=start,method='nonlinear_ipopt',
        solver_objective=float(solution.value(objective)),
        solve_time_seconds=time.perf_counter()-started,
        iterations=int(solution.stats()['iter_count']), start_step=int(start))
    initial_error = np.max(np.abs(states[0]-initial))
    bound_error = 0. if c.action_limit is None else max(0.,np.max(np.abs(controls))-c.action_limit)
    if (not np.isfinite(states).all() or not np.isfinite(controls).all()
            or result['max_dynamics_residual']>1e-7 or initial_error>1e-7 or bound_error>1e-7
            or not np.isclose(result['J'],result['solver_objective'],rtol=1e-7,atol=1e-9)):
        raise RuntimeError('IPOPT trajectory failed feasibility/objective checks')
    return result


class DifferentiableNonlinearMagneticModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.problem, self.beta = model.config, model.beta
        self.h, self.diffusivity, self.input_rate = model.h,model.diffusivity,model.input_rate
        for name,value in dict(mass=model.mass,difference=model.difference,
            control_load=model.control_load,forcing=model.forcing_load.T,
            Q=model.Q,R=model.R,reference=model.reference_states,
            Ad=model.Ad,Bd=model.Bd,offsets=model.offsets).items():
            self.register_buffer(name,torch.tensor(value,dtype=torch.float64))
        self.register_buffer('weights',torch.tensor(
            self.problem.stage_multiplier*self.problem.gamma**np.arange(self.problem.n_steps),
            dtype=torch.float64))
        self.terminal_multiplier = (self.problem.stage_multiplier*self.problem.gamma**self.problem.n_steps*
                                    self.problem.terminal_weight/self.problem.dt)

    def step(self,z,u,k):
        if self.beta == 0:
            return z@self.Ad.T + u@self.Bd.T + self.offsets[k]
        full = torch.nn.functional.pad(z,(1,1))
        left,right = full[...,:-1],full[...,1:]
        coefficient = 1+self.beta/3*(left.square()+left*right+right.square())
        stiffness = torch.einsum('ei,...e,ej->...ij',self.difference,coefficient,self.difference)/self.h
        lhs = self.mass + self.problem.dt*self.diffusivity*stiffness
        rhs = z@self.mass.T + self.problem.dt*self.input_rate*(u@self.control_load.T+self.forcing[k])
        # beta>=0 makes lhs SPD. solve_ex avoids a host/device synchronization
        # at every recurrent step while retaining higher-order derivatives.
        return torch.linalg.solve_ex(lhs,rhs.unsqueeze(-1),check_errors=False)[0].squeeze(-1)

    def stage(self,z,u,k):
        e = z-self.reference[k]
        return self.weights[k]*((e@self.Q*e).sum(-1)+(u@self.R*u).sum(-1))

    def terminal(self,z):
        e = z-self.reference[-1]
        return self.terminal_multiplier*(e@self.Q*e).sum(-1)

    def cost(self,states,controls):
        return sum(self.stage(states[:,k],controls[:,k],k) for k in range(self.problem.n_steps))+self.terminal(states[:,-1])

    def replay(self,initial,controls):
        states = [initial]
        for k in range(self.problem.n_steps):
            states.append(self.step(states[-1],controls[:,k],k))
        return torch.stack(states,1)


def stationarity(model,states,controls,alpha=1.,create_graph=False):
    """Partial (not policy-total) VJPs, retaining outer policy derivatives when enabled.

    Separate cloned arguments have no causal path between each other. Unlike
    detach(), cloning retains their connection to the outer rollout graph.
    """
    if not np.isfinite(alpha) or alpha<=0:
        raise ValueError('Projection alpha must be positive')
    with torch.enable_grad():
        terminal = states[:,-1].clone().requires_grad_(True)
        p = torch.autograd.grad(model.terminal(terminal).sum(),terminal,
                                create_graph=create_graph)[0]
        gradients=[]
        for k in reversed(range(model.problem.n_steps)):
            z = states[:,k].clone().requires_grad_(True)
            u = controls[:,k].clone().requires_grad_(True)
            f = model.step(z,u,k)
            lz,lu = torch.autograd.grad(model.stage(z,u,k).sum(),(z,u),
                                       create_graph=create_graph)
            fz,fu = torch.autograd.grad(f,(z,u),grad_outputs=p,
                                       create_graph=create_graph)
            p = lz+fz
            gradients.append(lu+fu)
        g = torch.stack(gradients[::-1],1)
        limit = model.problem.action_limit
        residual = g if limit is None else (controls-(controls-alpha*g).clamp(-limit,limit))/alpha
    return residual,g
