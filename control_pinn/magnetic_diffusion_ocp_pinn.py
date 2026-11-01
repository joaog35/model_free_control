"""Space-time OCP-PINN for linear magnetic diffusion, using PyTorch autograd.

One joint MLP takes physical (x,t), normalized internally, and represents three
continuous fields: state z=a/potential_scale, current-value adjoint P, and
distributed current-density control u(x,t). There are no fixed actuator shapes,
modal/FEM field expansions, matrix dynamics, eigenproblems or free-decay
trajectories in training. A separate classical FEM/IPOPT module is used only
for feasible replay and comparison on the same DISTRIBUTED-control problem.

Reference: Alla, Bertaglia & Calzola (2025), doi:10.1007/s10957-025-02686-5.
The magnetic-field H1 cost, discount and terminal terms are documented in
README.md. Pointwise optimality is u=clip(-beta*P/(2*r)).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from magnetic_diffusion_numeric import (
    MU_0, LinearMagneticModel, ProblemConfig, forcing_profile,
    initial_profile, rollout_controls, save_results, solve_magnetic_ipopt,
)

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class TrainingConfig:
    """Training choices. All physical/model/cost choices stay in ProblemConfig."""

    width: int = 64
    hidden_layers: int = 3
    adam_epochs: int = 6000
    learning_rate: float = 1e-3
    final_learning_rate: float = 1e-5
    lbfgs_steps: int = 1500
    lbfgs_history: int = 50
    n_physics: int = 2048
    n_terminal: int = 64
    n_initial: int = 128
    validation_physics: int = 2048
    validation_terminal: int = 128
    time_sampling_power: float = 2.
    resample_every: int = 250
    state_weight: float = 1.
    adjoint_weight: float = 1.
    optimality_weight: float = 1.
    initial_weight: float = 10.
    terminal_weight: float = 10.
    data_weight: float = 1.
    log_every: int = 200
    device: str = "auto"
    dtype: str = "float64"
    cpu_threads: int = 1
    seed: int = 10
    residual_tolerance: float = 1e-3

    def __post_init__(self):
        for name in ("width", "hidden_layers", "lbfgs_history", "resample_every",
                     "log_every", "cpu_threads", "n_physics", "validation_physics"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        for name in ("n_terminal", "n_initial", "validation_terminal"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 2:
                raise ValueError(f"{name} must be an integer >= 2.")
        for name in ("adam_epochs", "lbfgs_steps", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer.")
        for name in ("learning_rate", "final_learning_rate", "state_weight", "adjoint_weight",
                     "optimality_weight", "initial_weight", "terminal_weight",
                     "data_weight", "residual_tolerance", "time_sampling_power"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if self.final_learning_rate > self.learning_rate:
            raise ValueError("final_learning_rate must not exceed learning_rate.")
        if self.time_sampling_power < 1:
            raise ValueError("time_sampling_power must be >= 1.")
        if self.dtype not in ("float32", "float64"):
            raise ValueError("dtype must be float32 or float64.")
        if self.device not in ("auto", "cpu") and not self.device.startswith("cuda"):
            raise ValueError("device must be auto, cpu or a CUDA device.")

    @classmethod
    def from_json(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def to_json(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")


class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, width, hidden_layers):
        super().__init__()
        layers = []
        for index in range(hidden_layers):
            layer = nn.Linear(input_dim if index == 0 else width, width)
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
            layers.extend((layer, nn.Tanh()))
        output = nn.Linear(width, output_dim)
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        layers.append(output)
        self.mlp = nn.Sequential(*layers)

    def forward(self, features):
        return self.mlp(features)


def _runtime(config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if config.device == "auto" else torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but no CUDA device is available.")
    torch.set_num_threads(config.cpu_threads)
    return device, getattr(torch, config.dtype)


@dataclass
class PhysicsPoints:
    coordinates: torch.Tensor
    forcing: torch.Tensor
    terminal_x: torch.Tensor

    def to(self, reference):
        return PhysicsPoints(**{
            name: getattr(self, name).to(device=reference.device, dtype=reference.dtype)
            for name in self.__dataclass_fields__
        })


def load_state_data(path):
    """Optional controlled-state measurements: NPZ arrays x [m], t [s], z=a/a_scale."""
    with np.load(path, allow_pickle=False) as data:
        return {name: np.asarray(data[name], dtype=float).reshape(-1) for name in ("x", "t", "z")}


class OCPPINN(nn.Module):
    """A joint two-input, three-output MLP for continuous z(x,t), P(x,t), u(x,t).

    The adjoint P is for J_continuous/T in normalized coordinates xi=x/L,
    tau=t/T. Thus P_T=2*(terminal_weight/T)*(q*z-kappa*z_xixi).
    This normalization removes harmless overall cost constants consistently.
    """

    def __init__(self, problem, training=None, x0=None, data=None):
        super().__init__()
        self.problem = problem
        self.training_config = TrainingConfig() if training is None else training
        device, dtype = _runtime(self.training_config)
        self.register_buffer("reference", torch.empty(0, device=device, dtype=dtype))
        self.n, self.m = problem.n_elements - 1, 1
        self.diffusivity = 1. / (MU_0 * problem.relative_permeability * problem.conductivity)
        self.input_rate = problem.current_density_scale / (problem.conductivity * problem.potential_scale)
        self.alpha = self.diffusivity * problem.T / problem.length ** 2
        self.beta = self.input_rate * problem.T
        self.discount = -math.log(problem.gamma) * problem.T / problem.dt
        self.kappa = problem.q_field * (problem.potential_scale / (problem.magnetic_field_scale * problem.length)) ** 2
        self.terminal_factor = problem.terminal_weight / problem.T
        nodes = np.linspace(0., problem.length, problem.n_elements + 1)
        self.initial_source = "analytic" if x0 is None else "nodal"
        initial = initial_profile(nodes[1:-1], problem) if x0 is None else np.asarray(x0, dtype=float).reshape(-1)
        if initial.size != self.n or not np.all(np.isfinite(initial)):
            raise ValueError(f"x0 must contain {self.n} finite nodal values.")
        self.register_buffer("initial_state", self._tensor(initial))
        self.state_scale = max(1., float(np.max(np.abs(initial))))
        q_effective = problem.q_potential + self.kappa * np.pi ** 2
        self.adjoint_scale = max(
            2 * q_effective * self.state_scale / (self.alpha * np.pi ** 2 + self.discount + 1.),
            2 * self.terminal_factor * q_effective * self.state_scale, 1e-8,
        )
        self.control_scale = problem.action_limit if problem.action_limit is not None else 1.
        self.state_residual_scale = self.state_scale * max(1., self.alpha * np.pi ** 2)
        self.adjoint_residual_scale = max(1., 2 * q_effective * self.state_scale)
        initial_x = np.linspace(0., problem.length, self.training_config.n_initial)
        initial_values = (initial_profile(initial_x, problem) if x0 is None else
                          np.interp(initial_x, nodes, np.r_[0., initial, 0.]))
        self.register_buffer("initial_coordinates", self._tensor(np.column_stack((initial_x, np.zeros_like(initial_x)))))
        self.register_buffer("initial_values", self._tensor(initial_values[:, None]))
        data = {name: [] for name in ("x", "t", "z")} if data is None else data
        arrays = {name: np.asarray(data[name], dtype=float).reshape(-1) for name in ("x", "t", "z")}
        if len({len(value) for value in arrays.values()}) != 1 or any(not np.all(np.isfinite(value)) for value in arrays.values()):
            raise ValueError("State data x, t, z must be finite arrays of the same length.")
        if np.any((arrays["x"] < 0) | (arrays["x"] > problem.length)) or np.any((arrays["t"] < 0) | (arrays["t"] > problem.T)):
            raise ValueError("State measurements must lie inside [0,L] x [0,T].")
        self.register_buffer("data_coordinates", self._tensor(np.column_stack((arrays["x"], arrays["t"]))))
        self.register_buffer("data_values", self._tensor(arrays["z"][:, None]))
        self.network = MLP(2, 2 + self.m, self.training_config.width,
                           self.training_config.hidden_layers).to(device=device, dtype=dtype)
        self.training_points = self.make_points(self.training_config.seed)
        self.validation_points = self.make_points(self.training_config.seed + 100000, validation=True)

    def _tensor(self, values):
        return torch.as_tensor(values, device=self.reference.device, dtype=self.reference.dtype)

    def _raw(self, coordinates):
        if coordinates.ndim != 2 or coordinates.shape[1] != 2:
            raise ValueError("Coordinates must have shape (batch,2), with physical x and t.")
        x, t = coordinates[:, :1], coordinates[:, 1:2]
        features = torch.cat((2 * x / self.problem.length - 1, 2 * t / self.problem.T - 1), dim=1)
        return self.network(features)

    def fields(self, coordinates):
        """Physical (x,t) input of shape (batch,2); output dimensionless z and P."""
        return self(coordinates)[:2]

    def control(self, coordinates):
        """Pointwise distributed control u(x,t); coordinates have shape (batch,2)."""
        return self(coordinates)[2]

    def forward(self, coordinates):
        xi = coordinates[:, :1] / self.problem.length
        tau = coordinates[:, 1:2] / self.problem.T
        raw = self._raw(coordinates)
        boundary = 4 * xi * (1 - xi)
        state = self.state_scale * boundary * raw[:, :1]
        adjoint = self.adjoint_scale * boundary * raw[:, 1:2]
        if self.problem.terminal_weight == 0:
            adjoint = (1 - tau) * adjoint
        raw_control = raw[:, 2:3]
        if self.problem.action_limit is None:
            control = raw_control
        else:
            control = self.problem.action_limit * torch.tanh(raw_control)
        return state, adjoint, control

    def make_points(self, seed, validation=False):
        c, p = self.training_config, self.problem
        n = c.validation_physics if validation else c.n_physics
        n_terminal = c.validation_terminal if validation else c.n_terminal
        unit = torch.quasirandom.SobolEngine(2, scramble=True, seed=seed).draw(n, dtype=torch.float64).numpy()
        # Half uniform in time; half concentrated near the initial transient.
        if not validation:
            unit[n // 2:, 1] **= c.time_sampling_power
        coordinates = unit * np.array([p.length, p.T])
        terminal = torch.quasirandom.SobolEngine(1, scramble=True, seed=seed + 1).draw(n_terminal, dtype=torch.float64).numpy().ravel()
        return PhysicsPoints(
            coordinates=self._tensor(coordinates),
            forcing=self._tensor(forcing_profile(coordinates[:, 0], coordinates[:, 1], p)[:, None]),
            terminal_x=self._tensor(p.length * terminal),
        )

    def resample(self, seed):
        self.training_points = self.make_points(seed)

    @torch.enable_grad()
    def field_derivatives(self, coordinates):
        xt = coordinates.detach().clone().requires_grad_(True)
        state, adjoint, control = self(xt)
        first_z = torch.autograd.grad(state, xt, torch.ones_like(state), create_graph=True)[0]
        first_p = torch.autograd.grad(adjoint, xt, torch.ones_like(adjoint), create_graph=True)[0]
        second_z = torch.autograd.grad(first_z[:, :1], xt, torch.ones_like(first_z[:, :1]), create_graph=True)[0][:, :1]
        second_p = torch.autograd.grad(first_p[:, :1], xt, torch.ones_like(first_p[:, :1]), create_graph=True)[0][:, :1]
        return dict(state=state, adjoint=adjoint, control=control, state_x=first_z[:, :1],
                    state_t=first_z[:, 1:2], state_xx=second_z,
                    adjoint_t=first_p[:, 1:2], adjoint_xx=second_p)

    def projected_control(self, adjoint):
        desired = -self.beta / (2 * self.problem.r) * adjoint
        if self.problem.action_limit is not None:
            desired = torch.clamp(desired, -self.problem.action_limit, self.problem.action_limit)
        return desired

    def optimality_residual(self, points):
        _, adjoint, control = self(points.coordinates)
        return control - self.projected_control(adjoint)

    @torch.enable_grad()
    def residuals(self, points=None):
        points = (self.training_points if points is None else points).to(self.reference)
        c = self.problem
        f = self.field_derivatives(points.coordinates)
        source = f["control"] + points.forcing
        # Dimensionless time residuals, using physical x/t derivatives.
        state = c.T * (f["state_t"] - self.diffusivity * f["state_xx"] - self.input_rate * source)
        adjoint = (-c.T * f["adjoint_t"] - self.diffusivity * c.T * f["adjoint_xx"] +
                   self.discount * f["adjoint"] - 2 * c.q_potential * f["state"] +
                   2 * self.kappa * c.length ** 2 * f["state_xx"])
        initial = self.fields(self.initial_coordinates)[0] - self.initial_values
        data = self.fields(self.data_coordinates)[0] - self.data_values if self.data_values.numel() else self.reference.new_empty((0, 1))
        terminal = self.reference.new_zeros((points.terminal_x.numel(), 1))
        if c.terminal_weight:
            xt = torch.stack((points.terminal_x, torch.full_like(points.terminal_x, c.T)), dim=1)
            final = self.field_derivatives(xt)
            target = 2 * self.terminal_factor * (c.q_potential * final["state"] - self.kappa * c.length ** 2 * final["state_xx"])
            terminal = final["adjoint"] - target
        return dict(state=state / self.state_residual_scale,
                    adjoint=adjoint / self.adjoint_residual_scale,
                    optimality=(f["control"] - self.projected_control(f["adjoint"])) / self.control_scale,
                    initial=initial / self.state_scale,
                    terminal=terminal / self.adjoint_scale,
                    data=data / self.state_scale)

    def loss(self, points=None):
        residuals = self.residuals(points)
        terms = {name: torch.mean(value ** 2) if value.numel() else self.reference.new_zeros(())
                 for name, value in residuals.items()}
        total = sum(getattr(self.training_config, name + "_weight") * value for name, value in terms.items())
        return total, terms

    def time_grid(self):
        return (torch.arange(self.problem.n_steps + 1, device=self.reference.device,
                             dtype=self.reference.dtype) * self.problem.dt).reshape(-1, 1)


def _cpu_state_dict(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def train_one(problem=None, training=None, x0=None, out=None, verbose=True, data=None):
    problem = ProblemConfig() if problem is None else problem
    training = TrainingConfig() if training is None else training
    torch.manual_seed(training.seed)
    np.random.seed(training.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(training.seed)
    net = OCPPINN(problem, training, x0, data)
    started, history = time.perf_counter(), []
    best_loss, best_state, evaluations = float("inf"), None, 0
    best_evaluation = 0

    def record(phase, step, loss, terms, monitor=False):
        nonlocal best_loss, best_state, best_evaluation, evaluations
        value = float(loss.detach())
        if not math.isfinite(value):
            raise FloatingPointError("Non-finite PINN loss; check scales and learning rate.")
        evaluations += 1
        row = dict(phase=phase, step=step, loss=value, validation_loss=None,
                   **{name + "_loss": float(term.detach()) for name, term in terms.items()})
        if monitor:
            validation_loss, _ = net.loss(net.validation_points)
            score = float(validation_loss.detach())
            if not math.isfinite(score):
                raise FloatingPointError("Non-finite validation loss.")
            row["validation_loss"] = score
            if score < best_loss:
                best_loss, best_state, best_evaluation = score, _cpu_state_dict(net), evaluations
            if verbose:
                print(f"{phase:6s} {step:6d} | loss={value:.3e} validation={score:.3e} | "
                      f"state={row['state_loss']:.3e} adjoint={row['adjoint_loss']:.3e} "
                      f"optimality={row['optimality_loss']:.3e} initial={row['initial_loss']:.3e}", flush=True)
        history.append(row)

    net.train()
    record("initial", 0, *net.loss(), monitor=True)
    optimizer = torch.optim.Adam(net.parameters(), lr=training.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, training.adam_epochs), eta_min=training.final_learning_rate)
    for epoch in range(1, training.adam_epochs + 1):
        if epoch > 1 and (epoch - 1) % training.resample_every == 0:
            net.resample(training.seed + epoch)
        optimizer.zero_grad(set_to_none=True)
        total, terms = net.loss()
        total.backward()
        optimizer.step()
        scheduler.step()
        record("adam", epoch, total, terms, monitor=epoch % training.log_every == 0)
    record("adam", training.adam_epochs, *net.loss(), monitor=True)
    net.load_state_dict(best_state)
    if training.lbfgs_steps:
        # Freeze one training point set throughout every line search.
        net.resample(training.seed + 50000)
        optimizer = torch.optim.LBFGS(
            net.parameters(), lr=1., max_iter=training.lbfgs_steps,
            max_eval=2 * training.lbfgs_steps, history_size=training.lbfgs_history,
            tolerance_grad=1e-10 if training.dtype == "float64" else 1e-7,
            tolerance_change=1e-14 if training.dtype == "float64" else 1e-9,
            line_search_fn="strong_wolfe")
        calls = 0

        def closure():
            nonlocal calls
            optimizer.zero_grad(set_to_none=True)
            total, terms = net.loss()
            total.backward()
            record("lbfgs", calls, total, terms, monitor=calls % training.log_every == 0)
            calls += 1
            return total

        optimizer.step(closure)
        record("lbfgs", calls, *net.loss(), monitor=True)
    net.load_state_dict(best_state)
    net.eval()
    result = evaluate_pinn(net)
    result.update(training_seconds=time.perf_counter() - started,
                  best_validation_loss=best_loss, best_loss_evaluation=best_evaluation,
                  loss_evaluations=evaluations, training_config=asdict(training))
    if out is not None:
        save_pinn_results(net, result, history, out)
    return net, result, history


def solve_magnetic_ocp_pinn(config=None, x0=None, training=None, out=None, verbose=True, data=None):
    return train_one(config, training, x0=x0, out=out, verbose=verbose, data=data)[1]


def _grid_prediction(net, positions, times, chunk_size=2048):
    x, t = np.meshgrid(positions, times)
    coordinates = np.column_stack((x.ravel(), t.ravel()))
    states, adjoints = [], []
    with torch.no_grad():
        for start in range(0, len(coordinates), chunk_size):
            z, p = net.fields(net._tensor(coordinates[start:start + chunk_size]))
            states.append(z.cpu().numpy().ravel())
            adjoints.append(p.cpu().numpy().ravel())
    shape = (len(times), len(positions))
    return np.concatenate(states).reshape(shape), np.concatenate(adjoints).reshape(shape)


def _field_gradient(net, positions, times, chunk_size=1024):
    x, t = np.meshgrid(positions, times)
    coordinates = np.column_stack((x.ravel(), t.ravel()))
    gradients = []
    for start in range(0, len(coordinates), chunk_size):
        with torch.enable_grad():
            xt = net._tensor(coordinates[start:start + chunk_size]).requires_grad_(True)
            z, _ = net.fields(xt)
            zx = torch.autograd.grad(z, xt, torch.ones_like(z), create_graph=False)[0][:, 0]
            gradients.append(zx.detach().cpu().numpy())
    return np.concatenate(gradients).reshape(len(times), len(positions))


def _control_grid(net, positions, times, chunk_size=4096):
    """Sample the neural control field on a tensor-product space/time grid."""
    x, t = np.meshgrid(positions, times)
    coordinates = np.column_stack((x.ravel(), t.ravel()))
    values = []
    with torch.no_grad():
        for start in range(0, len(coordinates), chunk_size):
            values.append(net.control(net._tensor(coordinates[start:start + chunk_size])).cpu().numpy().ravel())
    return np.concatenate(values).reshape(len(times), len(positions))


def evaluate_pinn(net):
    """J always comes from feasible replay in the unchanged numerical plant."""
    net.eval()
    c = net.problem
    model = LinearMagneticModel(c)
    times = np.arange(c.n_steps + 1) * c.dt
    # L2 cell projection with two positive Gauss weights; bounds are preserved.
    samples = _control_grid(net, model.quadrature_x, times[:-1])
    controls = samples.reshape(c.n_steps, c.n_elements, 2).mean(axis=2)
    prediction, adjoint = _grid_prediction(net, model.x, times)
    result = rollout_controls(c, controls, net.initial_state.detach().cpu().numpy())
    residuals = net.residuals(net.validation_points)
    maxima = {name: float(value.detach().abs().max()) if value.numel() else 0.
              for name, value in residuals.items()}
    max_residual = max(maxima.values())
    nodal = prediction[:, 1:-1]
    state_error = result["X"] - nodal
    predicted_stage = np.einsum("ki,ij,kj->k", nodal[:-1], model.Q, nodal[:-1])
    predicted_stage += np.einsum("ki,ij,kj->k", controls, model.R, controls)
    predicted_cost = c.stage_multiplier * float(c.gamma ** np.arange(c.n_steps) @ predicted_stage)
    predicted_cost += c.gamma ** c.n_steps * c.stage_multiplier / c.dt * c.terminal_weight * model.state_cost(nodal[-1])
    success = max_residual <= net.training_config.residual_tolerance
    result.update(
        method="ocp_pinn_spacetime", success=success,
        message=("Sampled residual tolerance reached" if success else
                 "Feasible control replay; continuous PINN residual tolerance not reached"),
        pinn_X=nodal, adjoint=adjoint[:, 1:-1],
        pinn_potential=c.potential_scale * prediction,
        pinn_magnetic_field=-c.potential_scale * _field_gradient(net, model.x_field, times),
        pinn_control=_control_grid(net, model.x_control, times),
        J_predicted_state=float(predicted_cost),
        state_replay_rms_error=float(np.sqrt(np.mean(state_error ** 2))),
        state_replay_max_error=float(np.max(np.abs(state_error))),
        pinn_residual_max_scaled=max_residual, pinn_residual_max=maxima,
        initial_condition_error=float(np.max(np.abs(nodal[0] - result["X"][0]))),
        control_bound_violation=(0. if c.action_limit is None else max(0., float(np.max(np.abs(controls))) - c.action_limit)),
        state_data_points=int(net.data_values.numel()),
        cost_evaluation="Feasible replay in original FEM/implicit-Euler plant",
        training_formulation="Continuous PDE/adjoint and pointwise optimality for distributed control",
        feedback=False, representation="Joint (x,t)->(z,P,u) MLP; no modal basis or actuator profiles",
        control_projection="Positive two-point Gauss cell average followed by original time-grid zero-order hold",
    )
    return result


def compare_with_ipopt(result):
    c = ProblemConfig(**result["config"])
    reference = solve_magnetic_ipopt(c, result["X"][0])
    gap = float(result["J"] - reference["J"])
    return reference, dict(
        pinn_cost=result["J"], ipopt_cost=reference["J"], cost_gap=gap,
        relative_cost_gap=gap / max(abs(reference["J"]), 1e-12),
        control_rms_error=float(np.sqrt(np.mean((result["U"] - reference["U"]) ** 2))),
        state_rms_error=float(np.sqrt(np.mean((result["X"] - reference["X"]) ** 2))),
        comparison="Same distributed-control PDE, averaged state/control cost, discount and bounds; both controls evaluated in the same classical discrete plant",
    )


def save_pinn_results(net, result, history, directory, plots=True):
    directory = Path(directory)
    save_results(result, directory, plots=plots)
    net.training_config.to_json(directory / "training_config.json")
    data = net.data_coordinates.detach().cpu().numpy()
    torch.save(dict(
        format_version=3, architecture="spacetime_distributed", problem_config=asdict(net.problem),
        training_config=asdict(net.training_config), initial_source=net.initial_source,
        initial_state=net.initial_state.detach().cpu().tolist(),
        state_data=dict(x=data[:, 0].tolist(), t=data[:, 1].tolist(), z=net.data_values.detach().cpu().flatten().tolist()),
        model_state_dict=_cpu_state_dict(net),
    ), directory / "ocp_pinn.pt")
    np.savez_compressed(directory / "pinn_prediction.npz", t=result["t"], x_grid=result["x_grid"],
                        x_field=result["x_field"], X=result["pinn_X"], adjoint=result["adjoint"],
                        U=result["U"], control=result["pinn_control"], x_control=result["x_control"],
                        potential=result["pinn_potential"], magnetic_field=result["pinn_magnetic_field"])
    if history:
        with (directory / "training_history.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)


def load_pinn(path, device="auto"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 3 or checkpoint.get("architecture") != "spacetime_distributed":
        raise ValueError("This solver requires a distributed space-time (version 3) checkpoint. Old modal/fixed-actuator weights require their original implementation or retraining.")
    problem = ProblemConfig(**checkpoint["problem_config"])
    training = replace(TrainingConfig(**checkpoint["training_config"]), device=device)
    initial = None if checkpoint["initial_source"] == "analytic" else checkpoint["initial_state"]
    net = OCPPINN(problem, training, initial, checkpoint["state_data"])
    net.load_state_dict(checkpoint["model_state_dict"])
    net.eval()
    return net


def as_open_loop_policy(net):
    c = net.problem
    centers = (np.arange(c.n_elements) + .5) * c.length / c.n_elements
    quadrature = (centers[:, None] + c.length / c.n_elements / (2 * np.sqrt(3)) * np.array([-1., 1.])).ravel()

    @torch.no_grad()
    def policy(observation, time):
        if not math.isfinite(time) or not 0 <= time < net.problem.T:
            raise ValueError("Control time must be in [0,T).")
        xt = net._tensor(np.column_stack((quadrature, np.full_like(quadrature, time))))
        return net.control(xt).reshape(c.n_elements, 2).mean(dim=1).cpu().numpy()
    return policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--train-config", type=Path)
    parser.add_argument("--mode", choices=("train", "evaluate"), default="train")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data", type=Path, help="Optional NPZ controlled-state measurements: x,t,z")
    parser.add_argument("--out", type=Path, default=Path("results_magnetic_ocp_pinn"))
    for name, kind in (("T", float), ("dt", float), ("n-elements", int), ("gamma", float),
                       ("action-limit", float), ("mu-r", float), ("sigma", float)):
        parser.add_argument("--" + name, type=kind)
    parser.add_argument("--unbounded", action="store_true")
    parser.add_argument("--adam-epochs", type=int)
    parser.add_argument("--lbfgs-steps", type=int)
    parser.add_argument("--device")
    parser.add_argument("--compare-ipopt", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--write-default-config", type=Path)
    parser.add_argument("--write-default-train-config", type=Path)
    args = parser.parse_args()
    if args.write_default_config or args.write_default_train_config:
        if args.write_default_config:
            ProblemConfig().to_json(args.write_default_config)
        if args.write_default_train_config:
            TrainingConfig().to_json(args.write_default_train_config)
        return
    if args.mode == "evaluate":
        if args.checkpoint is None:
            parser.error("--mode evaluate requires --checkpoint.")
        overrides = (args.config, args.train_config, args.data, args.T, args.dt, args.n_elements,
                     args.gamma, args.action_limit, args.mu_r, args.sigma, args.adam_epochs, args.lbfgs_steps)
        if any(value is not None for value in overrides) or args.unbounded:
            parser.error("Evaluation uses the saved problem/data; only --device may change.")
        net = load_pinn(args.checkpoint, args.device or "auto")
        result, history = evaluate_pinn(net), []
    else:
        if args.checkpoint is not None:
            parser.error("Use --checkpoint with --mode evaluate. Training starts from scratch.")
        if args.unbounded and args.action_limit is not None:
            parser.error("Choose --unbounded or --action-limit, not both.")
        problem = ProblemConfig() if args.config is None else ProblemConfig.from_json(args.config)
        updates = {name: getattr(args, name) for name in ("T", "dt", "n_elements", "gamma", "action_limit") if getattr(args, name) is not None}
        for arg, name in (("mu_r", "relative_permeability"), ("sigma", "conductivity")):
            if getattr(args, arg) is not None:
                updates[name] = getattr(args, arg)
        if args.unbounded:
            updates["action_limit"] = None
        problem = replace(problem, **updates)
        training = TrainingConfig() if args.train_config is None else TrainingConfig.from_json(args.train_config)
        training = replace(training, **{name: getattr(args, name) for name in ("adam_epochs", "lbfgs_steps", "device") if getattr(args, name) is not None})
        data = None if args.data is None else load_state_data(args.data)
        net, result, history = train_one(problem, training, data=data)
    if args.compare_ipopt:
        reference, comparison = compare_with_ipopt(result)
        result["ipopt_comparison"] = comparison
        save_results(reference, args.out / "ipopt_reference", plots=not args.no_plots)
        print(f"IPOPT J={reference['J']:.10g} | relative replay-cost gap={comparison['relative_cost_gap']:.3%}")
    save_pinn_results(net, result, history, args.out, plots=not args.no_plots)
    print(f"J_sum={result['J_discrete']:.10g} | J_integral={result['J_integral']:.10g}")
    print(f"Validation max residual={result['pinn_residual_max_scaled']:.3e} | "
          f"state/replay RMS={result['state_replay_rms_error']:.3e} | success={result['success']}")
    print(f"Results saved: {args.out.resolve()}")


if __name__ == "__main__":
    main()
