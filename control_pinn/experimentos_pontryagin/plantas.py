"""Plantas P1 com relutividade por célula e avanço semi-implícito."""
import os
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

from dataclasses import replace
from pathlib import Path
import sys
from time import perf_counter

import casadi as ca
import numpy as np
from scipy.linalg import solve
import torch

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT.parent), str(ROOT.parent / 'experimentos_mionet_ocp_pinns')]
from magnetic_diffusion_numeric import MU_0, ProblemConfig
from nonlinear_magnetic_model import NonlinearMagneticModel, DifferentiableNonlinearMagneticModel
from avaliar import Benchmark as PreviousBenchmark

K1, K2, K3 = 3.8, 2.17, 396.2
NU0 = K1 + K3


def reluctivity(field, material='brauer'):
    if material == 'linear':
        return np.full_like(field, NU0, dtype=float)
    return K1 * np.exp(K2 * np.square(field)) + K3


class Plant(NonlinearMagneticModel):
    def __init__(self, config, material):
        if material not in ('linear', 'brauer'):
            raise ValueError(material)
        if abs(config.relative_permeability * MU_0 * NU0 - 1) > 1e-12:
            raise ValueError('Permeabilidade de baixo campo incompatível')
        super().__init__(config, nonlinear_strength=0.)
        self.material = material

    def field(self, z):
        return (-self.config.potential_scale/self.h) * (z @ self.difference.T)

    def transition(self, z, action, step):
        if self.material == 'linear':
            return super().transition(z, action, step)
        c = self.config
        nu = reluctivity(self.field(z))
        lhs = self.mass + (c.dt/(self.h*c.conductivity)) * (
            self.difference.T @ (nu[:, None] * self.difference))
        rhs = self.mass @ z + c.dt*self.input_rate*(
            self.control_load @ action + self.forcing_load[:, step])
        return solve(lhs, rhs, assume_a='pos')

    def result(self, *args, **kwargs):
        result = super().result(*args, **kwargs)
        result.pop('nonlinear_strength')
        result.update(material=self.material, integration='FEM P1, reluctividade P0 defasada')
        return result


class DifferentiablePlant(DifferentiableNonlinearMagneticModel):
    def __init__(self, model):
        super().__init__(model)
        self.material = model.material
        self.field_factor = -self.problem.potential_scale/self.h
        # Each row assembles the outer product of an element difference vector.
        d = self.difference
        self.register_buffer('element_matrices', (d[:, :, None]*d[:, None, :]).flatten(1))
        self.register_buffer('discrete_load', self.problem.dt*self.input_rate*self.control_load)

    def brauer_lhs(self, z):
        b = (z @ self.difference.T) * self.field_factor
        nu = K1*torch.exp(K2*b.square()) + K3
        stiffness = (nu @ self.element_matrices).unflatten(-1, (z.shape[-1], z.shape[-1]))
        return self.mass + (self.problem.dt/(self.h*self.problem.conductivity))*stiffness

    def step(self, z, u, k):
        if self.material == 'linear':
            return super().step(z, u, k)
        lhs = self.brauer_lhs(z)
        rhs = z@self.mass.T + u@self.discrete_load.T + (
            self.problem.dt*self.input_rate)*self.forcing[k]
        return torch.linalg.solve_ex(lhs, rhs.unsqueeze(-1), check_errors=False)[0].squeeze(-1)


class Benchmark(PreviousBenchmark):
    """Mesmo NLP de múltiplos tiros da avaliação anterior, com nova lei constitutiva."""
    def __init__(self, model):
        c = model.config
        opti = ca.Opti()
        self.x = x = opti.variable(model.n, c.n_steps + 1)
        self.u = u = opti.variable(model.m, c.n_steps)
        self.initial = opti.parameter(model.n)
        self.ref = opti.parameter(model.n)
        opti.subject_to(x[:, 0] == self.initial)
        d, m, b, q, r = (ca.sparsify(ca.DM(matrix)) for matrix in
                         (model.difference, model.mass, model.control_load, model.Q, model.R))
        previous, following = x[:, :-1], x[:, 1:]
        field = (-c.potential_scale/model.h)*(d @ previous)
        nu = NU0 if model.material == 'linear' else K1*ca.exp(K2*field**2) + K3
        flux = d.T @ (nu * (d @ following)) / model.h
        residual = (m @ (following - previous) + (c.dt/c.conductivity)*flux
                    - c.dt*model.input_rate*(b @ u + ca.DM(model.forcing_load))) / model.h
        opti.subject_to(ca.vec(residual) == 0)
        assert c.action_limit is None and c.gamma == 1
        error = x - ca.repmat(self.ref, 1, c.n_steps + 1)
        self.cost = c.stage_multiplier * (ca.sum2(ca.sum1(error[:, :-1] * (q @ error[:, :-1])))
            + ca.sum2(ca.sum1(u * (r @ u)))
            + c.terminal_weight / c.dt * (error[:, -1].T @ q @ error[:, -1]))
        opti.minimize(self.cost)
        opti.solver('ipopt', {'print_time': False}, dict(
            tol=c.ipopt_tol, constr_viol_tol=c.ipopt_tol, max_iter=c.ipopt_max_iter,
            print_level=c.ipopt_print_level, bound_relax_factor=0., sb='yes'))
        self.opti = opti
        if model.material == 'brauer':
            a, b = model.Ad, model.Bd
            p = c.terminal_weight/c.dt*model.Q
            self.riccati = []
            for _ in range(c.n_steps):
                s = model.R + b.T@p@b
                gain = solve(s, b.T@p@a, assume_a='pos')
                self.riccati.append((p, gain, s))
                p = model.Q + a.T@p@(a-b@gain)
            self.riccati.reverse()

    def guess(self, model, initial):
        controls = np.zeros((model.config.n_steps, model.m))
        if model.material == 'brauer':
            a, b = model.Ad, model.Bd
            target = model.reference_states[0]
            p = -(model.config.terminal_weight/model.config.dt)*model.Q@target
            offsets = []
            for (matrix, gain, s), forcing in zip(reversed(self.riccati), reversed(model.offsets)):
                affine = matrix@forcing + p
                feedforward = solve(s, b.T@affine, assume_a='pos')
                offsets.append(feedforward)
                p = -model.Q@target + (a-b@gain).T@affine
            z = initial
            for k, ((_, gain, _), offset) in enumerate(zip(self.riccati, reversed(offsets))):
                controls[k] = -gain@z-offset
                z = model.transition(z, controls[k], k)
        return model.replay(controls, initial)


def problem(scale, horizon=2, dt=.02):
    return ProblemConfig(n_elements=24, T=horizon, dt=dt,
                         relative_permeability=1/(MU_0*NU0), potential_scale=scale,
                         magnetic_field_scale=50*scale, terminal_weight=.03,
                         forcing_amplitude=.02, include_remaining_time=False,
                         action_limit=None)
