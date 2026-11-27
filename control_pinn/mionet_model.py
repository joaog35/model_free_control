"""Current-state MIONets and the exact discrete FEM Pontryagin system.

Two independent networks map (current field, future reference, remaining time)
to control and mass-represented costate. No predicted state network is needed:
the differentiable full-order plant enforces the state equation and its BCs.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from deeponet_model import FourierFeatures, mlp
from magnetic_diffusion_numeric import LinearMagneticModel, ProblemConfig, reference_profile


def reference_windows(problem, sensors, steps=None):
    """[k, relative future sample, space], with no past-reference samples."""
    steps = np.arange(problem.n_steps + 1) if steps is None else np.atleast_1d(steps)
    now = np.asarray(steps) * problem.dt
    times = now[:, None] + (problem.T - now[:, None]) * np.linspace(0, 1, sensors["reference_times"])
    x = np.linspace(0, problem.length, sensors["reference_points"])
    return reference_profile(x[None, None], times[:, :, None], problem).reshape(len(steps), -1)


def reconstruct_costate(states, reference, problem, numerical=None):
    """P_k=M^-1 lambda_k for the RELATIVE-discount cost-to-go J_k.

    lambda_N=2*s/dt*terminal_weight*Q*e_N
    lambda_k=2*s*Q*e_k + gamma*Ad.T*lambda_(k+1).
    Unlike absolute-discount labels, these remain well scaled late in time.
    """
    m = numerical or LinearMagneticModel(problem)
    error = np.asarray(states, dtype=float) - np.asarray(reference, dtype=float)
    if error.shape[-2:] != (problem.n_steps + 1, m.n):
        raise ValueError("Invalid state/reference shape for the discrete adjoint.")
    value = np.empty_like(error)
    s = problem.stage_multiplier
    value[..., -1, :] = 2 * s / problem.dt * problem.terminal_weight * (error[..., -1, :] @ m.Q)
    for k in range(problem.n_steps - 1, -1, -1):
        value[..., k, :] = 2 * s * (error[..., k, :] @ m.Q) + problem.gamma * (value[..., k + 1, :] @ m.Ad)
    return np.linalg.solve(m.mass, value.reshape(-1, m.n).T).T.reshape(value.shape)


class FieldMIONet(nn.Module):
    """Product MIONet, or additive reference minus linear-state feedback actor.

    Product mode has a third branch for remaining time and uses (x, absolute t)
    in its trunk. The additive actor instead uses (x, remaining time), with two
    trunk outputs and no context branch. All weights are independent for u/P.
    """

    def __init__(self, config, kind):
        super().__init__()
        self.config, self.kind = config, kind
        self.problem = ProblemConfig(**config["problem"])
        s, m, own = config["sensors"], config["model"], config["mionet"][kind]
        self.state_dim = s["initial_points"]
        self.reference_dim = s["reference_points"] * s["reference_times"]
        self.latent_dim = own["latent_dim"] or m["latent_dim"]
        self.architecture = own.get("architecture", "product") if kind == "control" else "product"
        make = lambda size, hidden: mlp(size, hidden, self.latent_dim, m["activation"])
        self.state_branch = (nn.Linear(self.state_dim, self.latent_dim, bias=False)
                             if self.architecture == "additive" else
                             make(self.state_dim, own["state_hidden"] or m["branch_hidden"]))
        self.reference_branch = make(self.reference_dim, own["reference_hidden"] or m["branch_hidden"])
        if self.architecture == "product":
            self.context_branch = make(1, own["context_hidden"] or [32, 32])
        self.trunk_features = FourierFeatures(self.problem, m["fourier_features"])
        self.trunk = mlp(self.trunk_features.output_dim, own["trunk_hidden"] or m["trunk_hidden"],
                         self.latent_dim * (2 if self.architecture == "additive" else 1), m["activation"])
        with torch.no_grad():
            self.trunk[-1].weight.mul_(0.1)
        self.bias = nn.Parameter(torch.zeros(()))
        self.register_buffer("state_mean", torch.zeros(self.state_dim))
        self.register_buffer("state_scale", torch.ones(()))
        self.register_buffer("reference_mean", torch.zeros(self.reference_dim))
        self.register_buffer("reference_scale", torch.ones(()))
        self.register_buffer("output_scale", torch.ones(()))

    def forward(self, state_sensors, future_reference, remaining_time, x):
        """Paired functions and Cartesian x queries: (batch, len(x))."""
        if self.architecture == "additive":
            reference, feedback = self.additive_components(state_sensors, future_reference, remaining_time, x)
            return self.transform_output(reference - feedback, x)
        now = self.problem.T - remaining_time.reshape(-1)
        state = self.state_branch((state_sensors - self.state_mean) / self.state_scale)
        target = self.reference_branch((future_reference - self.reference_mean) / self.reference_scale)
        context = self.context_branch((2 * remaining_time.reshape(-1, 1) / self.problem.T - 1))
        code = state * target * context
        coordinates = torch.stack((x[None].expand(len(now), -1), now[:, None].expand(-1, len(x))), dim=-1)
        trunk = self.trunk(self.trunk_features(coordinates.reshape(-1, 2))).reshape(len(now), len(x), -1)
        raw = (code[:, None] * trunk).sum(-1) / math.sqrt(self.latent_dim) + self.bias
        return self.transform_output(raw, x)

    def additive_components(self, state_sensors, future_reference, remaining_time, x):
        """Return raw (u_ref, Kz), before subtraction and the single output map.

        K depends only on x and remaining time. Physical zero maps to zero even
        when the stored state normalization mean is nonzero.
        """
        if self.architecture != "additive":
            raise ValueError("additive_components requires an additive actor.")
        tau = remaining_time.reshape(-1)
        coordinates = torch.stack((x[None].expand(len(tau), -1),
                                   tau[:, None].expand(-1, len(x))), dim=-1)
        trunk = self.trunk(self.trunk_features(coordinates.reshape(-1, 2)))
        reference_trunk, feedback_trunk = trunk.reshape(len(tau), len(x), 2 * self.latent_dim).chunk(2, dim=-1)
        reference_code = self.reference_branch((future_reference - self.reference_mean) / self.reference_scale)
        state_code = self.state_branch(state_sensors / self.state_scale)
        reference = (reference_code[:, None] * reference_trunk).sum(-1) / math.sqrt(self.latent_dim) + self.bias
        feedback = (state_code[:, None] * feedback_trunk).sum(-1) / math.sqrt(self.latent_dim)
        return reference, feedback

    def transform_output(self, raw, x):
        """Apply the policy's original scale/limit exactly once, after composition."""
        if self.kind == "control":
            if self.problem.action_limit is not None:
                return self.problem.action_limit * torch.tanh(raw)
            return self.output_scale * raw
        value = self.output_scale * raw
        if self.config["mionet"]["hard_costate_boundary"]:
            xi = x / self.problem.length
            value = value * (4 * xi * (1 - xi))[None]
        return value


class CoupledMIONet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.problem = ProblemConfig(**config["problem"])
        self.control = FieldMIONet(config, "control")
        self.costate = FieldMIONet(config, "costate")
        self.register_buffer("cost_scale", torch.ones(()))

    @torch.no_grad()
    def fit_normalization(self, state_samples, reference_samples, controls, costates, costs):
        floor = self.config["loss"]["scale_floor"]
        for network in (self.control, self.costate):
            for prefix, values in (("state", state_samples), ("reference", reference_samples)):
                values = torch.as_tensor(values, device=network.bias.device, dtype=network.bias.dtype)
                mean = values.mean(0)
                getattr(network, prefix + "_mean").copy_(mean)
                getattr(network, prefix + "_scale").fill_(max(float((values - mean).square().mean().sqrt()), 1e-3))
        self.control.output_scale.fill_(self.problem.action_limit or max(float(np.sqrt(np.mean(np.square(controls)))), 1e-3))
        self.costate.output_scale.fill_(self.config["costate"]["scale"] or max(float(np.sqrt(np.mean(np.square(costates)))), 1e-3))
        self.cost_scale.fill_(self.config["loss"]["cost_scale"] or max(float(np.mean(costs)), floor))


class FeedbackPlant(nn.Module):
    """Unreduced FEM/Euler dynamics, objective, adjoint and projected KKT."""

    def __init__(self, problem, sensors):
        super().__init__()
        self.problem = problem
        m = LinearMagneticModel(problem)
        self.numerical = m
        initial_x = np.linspace(0, problem.length, sensors["initial_points"])
        interpolation = np.column_stack([
            np.interp(initial_x, m.x, np.r_[0., np.eye(m.n)[:, j], 0.]) for j in range(m.n)])
        arrays = {"Ad": m.Ad, "Bd": m.Bd, "mass": m.mass, "Q": m.Q,
                  "offsets": m.offsets, "state_interpolation": interpolation,
                  "x_state": m.x[1:-1], "x_control": m.x_control,
                  "x_boundary": [0., problem.length],
                  "adjoint_source": 2 * problem.stage_multiplier * np.linalg.solve(m.mass, m.Q),
                  "adjoint_transition": np.linalg.solve(m.mass, m.Ad.T @ m.mass),
                  "mass_input": m.mass @ m.Bd}
        for name, value in arrays.items():
            self.register_buffer(name, torch.as_tensor(np.asarray(value).copy(), dtype=torch.float64))
        self.r_cell = problem.r / problem.n_elements
        self.terminal_multiplier = problem.stage_multiplier / problem.dt * problem.terminal_weight

    def sensors(self, states):
        return states @ self.state_interpolation.T

    def field(self, network, states, windows, steps, x=None):
        remaining = (self.problem.n_steps - steps.to(states.dtype)) * self.problem.dt
        x = self.x_control if x is None else x
        return network(self.sensors(states), windows, remaining, x)

    def transition(self, states, controls, steps):
        return states @ self.Ad.T + controls @ self.Bd.T + self.offsets[steps]

    def penalties(self, errors):
        return ((errors @ self.Q) * errors).sum(-1)

    def costs(self, controls, states, reference, start=0):
        p = self.problem
        discount = p.gamma ** torch.arange(controls.shape[1], device=controls.device, dtype=controls.dtype)
        stage = self.penalties(states[:, :-1] - reference[:, start:-1]) + self.r_cell * controls.square().sum(-1)
        return (p.stage_multiplier * (stage * discount).sum(-1) +
                p.gamma ** controls.shape[1] * self.terminal_multiplier * self.penalties(states[:, -1] - reference[:, -1]))

    def state_errors(self, states, target, start=0):
        p = self.problem
        error = states - target[:, start:]
        discount = p.gamma ** torch.arange(error.shape[1] - 1, device=states.device, dtype=states.dtype)
        return (p.stage_multiplier * (self.penalties(error[:, :-1]) * discount).sum(-1) +
                p.gamma ** (error.shape[1] - 1) * self.terminal_multiplier * self.penalties(error[:, -1]))

    def rollout(self, network, initial, windows, start=0):
        """True feedback, full-horizon backpropagation; no state detach here."""
        state, states, controls = initial, [initial], []
        for k in range(start, self.problem.n_steps):
            step = torch.full((len(state),), k, device=state.device, dtype=torch.long)
            action = self.field(network, state, windows[:, k], step)
            state = self.transition(state, action, step)
            controls.append(action)
            states.append(state)
        return torch.stack(controls, dim=1), torch.stack(states, dim=1)

    def terminal_target(self, states, references):
        return (states - references) @ self.adjoint_source.T * (self.problem.terminal_weight / self.problem.dt)

    @torch.no_grad()
    def reconstruct_replay_costate(self, states, references):
        """Fixed-action adjoint of a replay suffix ending at T; no policy Jacobian."""
        target = torch.empty_like(states)
        target[:, -1] = self.terminal_target(states[:, -1], references[:, -1])
        for k in range(states.shape[1] - 2, -1, -1):
            target[:, k] = self.adjoint_target(states[:, k], references[:, k], target[:, k + 1])
        return target

    def projected_target(self, following_costate):
        target = -self.problem.gamma * (following_costate @ self.mass_input) / (2 * self.problem.stage_multiplier * self.r_cell)
        if self.problem.action_limit is not None:
            target = target.clamp(-self.problem.action_limit, self.problem.action_limit)
        return target

    def adjoint_target(self, states, references, following_costate):
        return ((states - references) @ self.adjoint_source.T +
                self.problem.gamma * (following_costate @ self.adjoint_transition.T))
