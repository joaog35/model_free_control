"""Distributed magnetic-diffusion tracking: FEM/Euler/IPOPT benchmark.

Physical model on 0 < x < length:
    sigma * a_t - (1 / mu) * a_xx = J_source,  a(0,t) = a(length,t) = 0
    vector potential A = (0, 0, a), magnetic flux density B = (0, -a_x, 0)
    J_source = current_density_scale * (u(x,t) + forcing_profile(x,t))

State coefficients are dimensionless: a = potential_scale * z.
Controls are dimensionless current-density values, constant in each mesh cell
and time interval in this numerical benchmark. There are no actuator profiles.
The control cost is the spatial average r/L * integral u(x,t)^2 dx.
Permeability is CONSTANT. This module does not supply PINN training labels.

Initial data and reference are sine series for z = a / potential_scale:
    z0(x) = sum b_j * sin(m_j * pi * x / length)
    z_ref(x,t) = sum a_j * sin(n_j * pi * x / length)
                         * sin(2 * pi * f_j * t + phase_j)
Integer spatial modes satisfy both homogeneous potential boundaries.
Empty mode-number lists mean consecutive modes 1, 2, ..., number of terms.
Empty reference frequencies mean zero Hz; empty phases mean pi/2 radians,
giving a static reference. reference_modes=() restores the zero target.
The cost tracks e = z - z_ref: e.T @ Q @ e + u.T @ R @ u.
The magnetic-field target is derived from the SAME potential reference:
    By_ref = -potential_scale * d(z_ref)/dx.
In the FEM problem this derivative is taken from the P1 interpolant, exactly
as for the simulated magnetic field. It is generally a sum of cosines.

Edit ProblemConfig below, or write and edit a complete JSON configuration:
    python magnetic_diffusion_ipopt.py --write-default-config config.json
    python magnetic_diffusion_ipopt.py --config config.json --out results_tracking
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable

# Preserve explicit user settings; avoid excessive solver/BLAS thread creation.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
from scipy.linalg import lu_factor, lu_solve, solve
from scipy.sparse import csc_matrix

MU_0 = 4.0e-7 * np.pi  # Reference vacuum permeability, H/m.


@dataclass(frozen=True)
class ProblemConfig:
    """Edit these defaults or use a JSON file. Physical quantities use SI units.

    The spatial cost is averaged over the interval, not summed over mesh nodes.
    terminal_weight multiplies the state penalty in the INTEGRAL convention.
    All costs, including the terminal cost, are divided by dt in SUM mode.
    gamma is the discount per dt, as in the supplied TD3/evaluation scripts.
    """

    length: float = 0.1
    n_elements: int = 40
    relative_permeability: float = 100.0
    conductivity: float = 6.0e6
    potential_scale: float = 1.0e-3
    magnetic_field_scale: float = 0.05
    current_density_scale: float = 1.0e5
    T: float = 2.0
    dt: float = 0.0025
    gamma: float = 1.0
    cost_convention: str = "sum"
    q_potential: float = 0.0
    q_field: float = 1.0
    r: float = 0.01
    terminal_weight: float = 0.0
    action_limit: float | None = 1.0
    # Initial z(x,0): amplitudes and optional positive integer spatial modes.
    initial_modes: tuple[float, ...] = (1.0, 0.25)
    initial_mode_numbers: tuple[int, ...] = (1,2)
    # Reference z_ref(x,t): one amplitude, spatial mode, Hz value and phase
    # per term. Empty optional tuples select the defaults described above.
    reference_modes: tuple[float, ...] = (0.5, 0.15)
    reference_mode_numbers: tuple[int, ...] = (1,2)
    reference_frequencies: tuple[float, ...] = ()
    reference_phases: tuple[float, ...] = ()
    forcing_amplitude: float = 0.0
    forcing_mode: int = 1
    forcing_frequency: float = 0.0
    include_remaining_time: bool = True
    seed: int = 10
    ipopt_tol: float = 1.0e-9
    ipopt_max_iter: int = 1000
    ipopt_print_level: int = 0

    def __post_init__(self):
        for name in ("initial_modes", "initial_mode_numbers", "reference_modes",
                     "reference_mode_numbers", "reference_frequencies", "reference_phases"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        positive = (
            "length", "relative_permeability", "conductivity", "potential_scale",
            "magnetic_field_scale", "current_density_scale", "T", "dt", "r",
            "ipopt_tol",
        )
        for name in positive:
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        for name in ("q_potential", "q_field", "terminal_weight", "forcing_frequency"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        if self.q_potential + self.q_field <= 0:
            raise ValueError("At least one state-cost weight must be positive.")
        if not math.isfinite(self.gamma) or not 0 < self.gamma <= 1:
            raise ValueError("gamma must be in (0, 1].")
        if self.cost_convention not in ("sum", "integral"):
            raise ValueError("cost_convention must be 'sum' or 'integral'.")
        for name, minimum in (("n_elements", 2), ("forcing_mode", 1),
                              ("ipopt_max_iter", 1), ("seed", 0)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        if not isinstance(self.include_remaining_time, bool):
            raise ValueError("include_remaining_time must be a boolean.")
        if not isinstance(self.ipopt_print_level, int) or not 0 <= self.ipopt_print_level <= 12:
            raise ValueError("ipopt_print_level must be an integer in [0, 12].")
        if self.action_limit is not None and (
            not math.isfinite(self.action_limit) or self.action_limit <= 0
        ):
            raise ValueError("action_limit must be positive or null for no bounds.")
        if not self.initial_modes or not np.all(np.isfinite(self.initial_modes)):
            raise ValueError("initial_modes must be a nonempty finite sequence.")
        if not np.all(np.isfinite(self.reference_modes)):
            raise ValueError("reference_modes must contain finite amplitudes.")
        for prefix in ("initial", "reference"):
            amplitudes = getattr(self, f"{prefix}_modes")
            modes = getattr(self, f"{prefix}_mode_numbers")
            if modes and len(modes) != len(amplitudes):
                raise ValueError(f"{prefix}_mode_numbers must have one entry per amplitude.")
            if any(isinstance(mode, bool) or not isinstance(mode, int) or mode < 1
                   for mode in modes):
                raise ValueError(f"{prefix}_mode_numbers must be positive integers.")
        for name in ("reference_frequencies", "reference_phases"):
            values = getattr(self, name)
            if values and len(values) != len(self.reference_modes):
                raise ValueError(f"{name} must have one entry per reference amplitude.")
            if not np.all(np.isfinite(values)):
                raise ValueError(f"{name} must contain finite values.")
        if any(frequency < 0 for frequency in self.reference_frequencies):
            raise ValueError("reference_frequencies must be nonnegative (Hz).")
        if not math.isfinite(self.forcing_amplitude):
            raise ValueError("forcing_amplitude must be finite.")
        if self.n_steps < 1 or not np.isclose(
            self.n_steps * self.dt, self.T, rtol=1e-10, atol=1e-12
        ):
            raise ValueError("T must be a positive integer multiple of dt.")

    @property
    def n_steps(self):
        return int(round(self.T / self.dt))

    @property
    def stage_multiplier(self):
        return self.dt if self.cost_convention == "integral" else 1.0

    @classmethod
    def from_json(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def to_json(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")


# Known initial data, desired trajectory and exogenous forcing are separate.
def initial_profile(x, config):
    """Initial a(x,0) / potential_scale; sine modes satisfy both boundaries."""
    x = np.asarray(x, dtype=float)
    modes = config.initial_mode_numbers or tuple(range(1, len(config.initial_modes) + 1))
    profile = np.zeros_like(x)
    for amplitude, mode in zip(config.initial_modes, modes):
        profile += amplitude * np.sin(mode * np.pi * x / config.length)
    return profile


def reference_profile(x, t, config):
    """Desired normalized potential, with NumPy-broadcastable x and t.

    Frequencies use Hz and phases use radians. For a static spatial sine sum,
    leave reference_frequencies and reference_phases empty. To sample a full
    trajectory, supply x[None, :] and t[:, None].
    """
    x, t = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(t, dtype=float))
    count = len(config.reference_modes)
    modes = config.reference_mode_numbers or tuple(range(1, count + 1))
    frequencies = config.reference_frequencies or (0.0,) * count
    phases = config.reference_phases or (np.pi / 2,) * count
    profile = np.zeros_like(x)
    for amplitude, mode, frequency, phase in zip(
        config.reference_modes, modes, frequencies, phases
    ):
        profile += (amplitude * np.sin(mode * np.pi * x / config.length) *
                    np.sin(2 * np.pi * frequency * t + phase))
    return profile


def forcing_profile(x, t, config):
    """Known imposed current density divided by current_density_scale."""
    return (config.forcing_amplitude *
            np.sin(config.forcing_mode * np.pi * x / config.length) *
            np.cos(2 * np.pi * config.forcing_frequency * t))


class LinearMagneticModel:
    """Assemble the linear FEM model and its implicit-Euler transition."""

    def __init__(self, config):
        self.config = config
        self.x = np.linspace(0, config.length, config.n_elements + 1)
        self.x_field = 0.5 * (self.x[:-1] + self.x[1:])
        self.h = config.length / config.n_elements
        self.n = config.n_elements - 1
        self.m = config.n_elements
        self.x_control = self.x_field.copy()
        self.permeability = MU_0 * config.relative_permeability
        self.diffusivity = 1 / (self.permeability * config.conductivity)
        self.input_rate = config.current_density_scale / (
            config.conductivity * config.potential_scale
        )
        mass = np.zeros((self.n + 2, self.n + 2))
        stiffness = np.zeros_like(mass)
        for element in range(config.n_elements):
            idx = np.s_[element:element + 2, element:element + 2]
            mass[idx] += self.h / 6 * np.array([[2., 1.], [1., 2.]])
            stiffness[idx] += np.array([[1., -1.], [-1., 1.]]) / self.h
        self.mass = mass[1:-1, 1:-1]
        self.stiffness = stiffness[1:-1, 1:-1]

        # Two-point Gauss quadrature for source loads. No nodal point injection.
        xi = np.array([-1., 1.]) / np.sqrt(3)
        self.quadrature_x = (self.x_field[:, None] +
                             self.h / 2 * xi).ravel()
        load_map = np.zeros((self.n + 2, 2 * config.n_elements))
        for element in range(config.n_elements):
            load_map[element:element + 2, 2 * element:2 * element + 2] = (
                self.h / 2 * np.array([(1 - xi) / 2, (1 + xi) / 2])
            )
        self.load_map = load_map[1:-1]
        # Independent cellwise-constant current density: integral phi_i*1_cell dx.
        # This is the benchmark control discretization, not physical actuators.
        self.control_load = self.load_map.reshape(self.n, config.n_elements, 2).sum(axis=2)
        self.forcing_load = np.column_stack([
            self.load_map @ forcing_profile(self.quadrature_x, (k + 1) * config.dt, config)
            for k in range(config.n_steps)
        ])
        self.lhs = self.mass + config.dt * self.diffusivity * self.stiffness
        factor = lu_factor(self.lhs)
        self.Ad = lu_solve(factor, self.mass)
        self.Bd = lu_solve(factor, config.dt * self.input_rate * self.control_load)
        self.offsets = lu_solve(
            factor, config.dt * self.input_rate * self.forcing_load
        ).T
        self.Ac = -self.diffusivity * solve(self.mass, self.stiffness, assume_a="pos")
        self.Bc = self.input_rate * solve(
            self.mass, self.control_load, assume_a="pos"
        )
        self.Q = (config.q_potential * self.mass +
                  config.q_field * (config.potential_scale /
                                     config.magnetic_field_scale) ** 2 *
                  self.stiffness) / config.length
        self.R = config.r / config.n_elements * np.eye(self.m)
        self.t = np.arange(config.n_steps + 1) * config.dt
        self.reference_states = reference_profile(
            self.x[None, 1:-1], self.t[:, None], config
        )
        self.state_dim = self.n + int(config.include_remaining_time)
        self.action_dim = self.m

    def initial_state(self, x0=None):
        z = initial_profile(self.x[1:-1], self.config) if x0 is None else x0
        z = np.asarray(z, dtype=float).reshape(-1)
        if z.size != self.n or not np.all(np.isfinite(z)):
            raise ValueError(f"Initial state must have {self.n} finite nodal coefficients.")
        return z.copy()

    def bounded_action(self, action):
        action = np.asarray(action, dtype=float).reshape(-1)
        if action.size != self.m or not np.all(np.isfinite(action)):
            raise ValueError(f"Action must have {self.m} finite entries.")
        limit = self.config.action_limit
        return action if limit is None else np.clip(action, -limit, limit)

    def observe(self, z, step):
        if self.config.include_remaining_time:
            z = np.r_[z, max(0., 1 - step / self.config.n_steps)]
        return np.asarray(z, dtype=np.float32)

    def transition(self, z, action, step):
        return self.Ad @ z + self.Bd @ action + self.offsets[step]

    def state_cost(self, z, step=0):
        """Spatial tracking penalty at t = step * dt (including t = T)."""
        error = np.asarray(z) - self.reference_states[step]
        return float(error @ self.Q @ error)

    def stage_cost(self, z, action, step=0):
        return self.state_cost(z, step) + float(action @ self.R @ action)


class MagneticDiffusionEnv:
    """Same two-return-value environment contract as the supplied training code.

    resetar(x_0) -> observation; passo(action) -> next_observation, reward.
    Set done=env.done when adding a finite-horizon transition to ReplayBuffer.
    The optional time feature is remaining_time / T, appended to nodal states.
    Observations retain the physical nodal state (not the tracking error).
    For time-dependent targets, keep include_remaining_time=True so a policy
    can distinguish different target times. Each environment has a fixed target.
    """

    def __init__(self, config=None, seed=None):
        self.config = ProblemConfig() if config is None else config
        self.model = LinearMagneticModel(self.config)
        self.state_dim, self.action_dim = self.model.state_dim, self.model.m
        self.dt = self.config.dt
        self.rng = np.random.default_rng(self.config.seed if seed is None else seed)
        self.reset()

    @property
    def done(self):
        return self.step_index >= self.config.n_steps

    def reset(self, x_0=None, *, randomize=False):
        if x_0 is not None and randomize:
            raise ValueError("Supply x_0 or randomize=True, not both.")
        if randomize:
            amplitudes = self.rng.uniform(-1, 1, len(self.config.initial_modes))
            random_config = replace(
                self.config,
                initial_modes=tuple(amplitudes * np.abs(self.config.initial_modes)),
            )
            x_0 = initial_profile(self.model.x[1:-1], random_config)
        self.state = self.model.initial_state(x_0)
        self.step_index = 0
        return self.model.observe(self.state, self.step_index)

    def step(self, action):
        if self.done:
            raise RuntimeError("The finite-horizon episode ended; call reset().")
        c = self.config
        action = self.model.bounded_action(action)
        cost = c.stage_multiplier * self.model.stage_cost(self.state, action, self.step_index)
        self.state = self.model.transition(self.state, action, self.step_index)
        self.step_index += 1
        if self.done:
            # External gamma**k then gives gamma**N times the terminal penalty.
            cost += (c.gamma * c.stage_multiplier / c.dt * c.terminal_weight *
                     self.model.state_cost(self.state, self.step_index))
        return self.model.observe(self.state, self.step_index), -float(cost)

    # Only these compatibility aliases retain the original Portuguese names.
    resetar = reset
    passo = step


def _result(model, states, controls, start=0, **metadata):
    c = model.config
    states, controls = np.asarray(states), np.asarray(controls)
    stage = np.array([model.stage_cost(z, u, start + k)
                      for k, (z, u) in enumerate(zip(states[:-1], controls))])
    discount = c.gamma ** np.arange(len(controls))
    increments = stage * discount
    increments[-1] += (c.gamma ** len(controls) * c.terminal_weight / c.dt *
                       model.state_cost(states[-1], c.n_steps))
    cumulative_sum = np.r_[0., np.cumsum(increments)]
    multiplier = c.stage_multiplier
    potential = c.potential_scale * np.pad(states, ((0, 0), (1, 1)))
    field = -np.diff(potential, axis=1) / model.h
    reference_states = model.reference_states[start:]
    reference_potential = c.potential_scale * np.pad(reference_states, ((0, 0), (1, 1)))
    reference_field = -np.diff(reference_potential, axis=1) / model.h
    state_error = states - reference_states
    field_error = field - reference_field
    residual = states[1:] - (
        states[:-1] @ model.Ad.T + controls @ model.Bd.T + model.offsets[start:]
    )
    result = dict(
        success=True, message="Success", config=asdict(c),
        t=np.arange(start, c.n_steps + 1) * c.dt,
        X=states, U=controls, x=states, u=controls,
        x_grid=model.x, x_field=model.x_field, x_control=model.x_control,
        potential=potential, magnetic_field=field,
        reference_states=reference_states, reference_potential=reference_potential,
        reference_magnetic_field=reference_field,
        tracking_error=state_error, magnetic_field_error=field_error,
        stage_cost=stage, cumulative_cost=multiplier * cumulative_sum,
        J_discrete=float(cumulative_sum[-1]),
        J_integral=float(c.dt * cumulative_sum[-1]),
        J_continuous=float(c.dt * cumulative_sum[-1]),
        J_continuous_approx=float(c.dt * cumulative_sum[-1]),
        J=float(multiplier * cumulative_sum[-1]),
        cost=float(multiplier * cumulative_sum[-1]),
        max_dynamics_residual=float(np.max(np.abs(residual))),
        terminal_field_rms=float(np.sqrt(np.mean(field[-1] ** 2))),
        terminal_field_tracking_rms=float(np.sqrt(np.mean(field_error[-1] ** 2))),
        terminal_potential_tracking_rms=float(np.sqrt(
            state_error[-1] @ model.mass @ state_error[-1] / c.length
        ) * c.potential_scale),
        state_dim=model.state_dim, action_dim=model.m,
        permeability=model.permeability, diffusivity=model.diffusivity,
        control_representation="Independent current-density value per spatial cell/time interval",
    )
    result.update(metadata)
    return result


def rollout_controls(config, controls, x0=None, start=0):
    """Replay piecewise-constant controls using the SAME discrete plant."""
    model = LinearMagneticModel(config)
    controls = np.asarray(controls, dtype=float)
    if isinstance(start, (bool, np.bool_)) or not isinstance(start, (int, np.integer)) or not 0 <= start < config.n_steps:
        raise ValueError("start must be an action step in [0,N-1].")
    start = int(start)
    remaining = config.n_steps - start
    if controls.size != remaining * model.m:
        raise ValueError("Controls must have shape (n_steps, action_dim).")
    controls = controls.reshape(remaining, model.m)
    controls = np.array([model.bounded_action(u) for u in controls])
    states = np.zeros((remaining + 1, model.n))
    states[0] = model.initial_state(x0)
    for k, action in enumerate(controls):
        states[k + 1] = model.transition(states[k], action, start + k)
    return _result(model, states, controls, start=start, method="control_replay")


def rollout_policy(config, policy: Callable, x0=None):
    """Evaluate policy(observation, time) without exploration noise."""
    env = MagneticDiffusionEnv(config)
    observation = env.resetar(x0)
    states = [env.state.copy()]
    controls = []
    for k in range(config.n_steps):
        action = env.model.bounded_action(policy(observation, k * config.dt))
        observation, _ = env.passo(action)
        controls.append(action)
        states.append(env.state.copy())
    return _result(env.model, states, controls, method="feedback_policy")


def solve_magnetic_ipopt(config=None, x0=None, initial_controls=None, start=0):
    """Solve steps start..N-1 with the ORIGINAL reference, forcing and terminal T.

    The returned suffix cost discounts relative to start (gamma**0 initially).
    initial_controls supplies a primal warm start; no dual multipliers reused.

    Return the legacy numerical-benchmark keys t, X, U, J, J_discrete and
    J_continuous, plus physical fields and solver diagnostics.
    """
    import casadi as ca

    c = ProblemConfig() if config is None else config
    model = LinearMagneticModel(c)
    if isinstance(start, (bool, np.bool_)) or not isinstance(start, (int, np.integer)) or not 0 <= start < c.n_steps:
        raise ValueError("start must be an action step in [0,N-1].")
    start = int(start)
    remaining = c.n_steps - start
    initial = model.initial_state(x0)
    if initial_controls is None:
        initial_controls = np.zeros((remaining, model.m))
    guess = rollout_controls(c, initial_controls, initial, start=start)
    opti = ca.Opti()
    X = opti.variable(model.n, remaining + 1)
    U = opti.variable(model.m, remaining)
    dm = lambda matrix: ca.DM(csc_matrix(matrix))
    opti.subject_to(X[:, 0] == initial)
    # Sparse FEM residual, scaled by h to improve numerical conditioning.
    residual = (dm(model.lhs) @ X[:, 1:] - dm(model.mass) @ X[:, :-1] -
                dm(c.dt * model.input_rate * model.control_load) @ U -
                ca.DM(c.dt * model.input_rate * model.forcing_load[:, start:])) / model.h
    opti.subject_to(ca.vec(residual) == 0)
    if c.action_limit is not None:
        opti.subject_to(opti.bounded(-c.action_limit, U, c.action_limit))
    error = X - ca.DM(model.reference_states[start:].T)
    state_costs = ca.sum1(error[:, :-1] * (dm(model.Q) @ error[:, :-1]))
    action_costs = ca.sum1(U * (dm(model.R) @ U))
    discount = ca.DM(c.gamma ** np.arange(remaining))
    objective = c.stage_multiplier * ca.dot((state_costs + action_costs).T, discount)
    objective += (c.gamma ** remaining * c.stage_multiplier / c.dt *
                  c.terminal_weight *
                  ca.mtimes([error[:, -1].T, dm(model.Q), error[:, -1]]))
    opti.minimize(objective)
    opti.set_initial(X, guess["X"].T)
    opti.set_initial(U, guess["U"].T)
    opti.solver(
        "ipopt",
        {"print_time": False},
        {"tol": c.ipopt_tol, "constr_viol_tol": c.ipopt_tol,
         "max_iter": c.ipopt_max_iter, "print_level": c.ipopt_print_level,
         "bound_relax_factor": 0.,
         "sb": "yes"},
    )
    started = time.perf_counter()
    try:
        solution = opti.solve()
    except RuntimeError as exc:
        status = opti.stats().get("return_status", "Unknown")
        raise RuntimeError(f"IPOPT failed ({status}); no benchmark was accepted.") from exc
    stats = solution.stats()
    if not stats.get("success", False):
        raise RuntimeError("IPOPT did not report convergence; label rejected.")
    states = np.asarray(solution.value(X)).reshape(model.n, remaining + 1).T
    controls = np.asarray(solution.value(U)).reshape(model.m, remaining).T
    result = _result(
        model, states, controls, start=start, method="ipopt",
        start_step=start, discount_origin="relative to start; original terminal T retained",
        message=str(stats["return_status"]), iterations=int(stats["iter_count"]),
        solve_time_seconds=time.perf_counter() - started,
        solver_objective=float(solution.value(objective)),
    )
    bound_error = (0. if c.action_limit is None else
                   max(0., float(np.max(np.abs(controls))) - c.action_limit))
    initial_error = float(np.max(np.abs(states[0]-initial)))
    if (not np.isfinite(states).all() or not np.isfinite(controls).all() or not np.isfinite(result["J"])
            or result["max_dynamics_residual"] > 1e-6 or bound_error > 1e-7 or initial_error > 1e-7):
        raise RuntimeError("IPOPT returned a trajectory that failed feasibility checks.")
    result["max_initial_residual"] = initial_error
    result["max_bound_violation"] = bound_error
    return result


def solve_magnetic_riccati(config=None, x0=None):
    """Finite-horizon tracking DP, including discount, target and forcing.

    Requires no action bounds. This is NOT an infinite-horizon CARE.
    V_k(z) = z.T @ P_k @ z + 2 * p_k.T @ z + constant_k.
    """
    c = ProblemConfig(action_limit=None) if config is None else config
    if c.action_limit is not None:
        raise ValueError("The Riccati reference requires action_limit=None.")
    model = LinearMagneticModel(c)
    A, B, gamma = model.Ad, model.Bd, c.gamma
    Q, R = c.stage_multiplier * model.Q, c.stage_multiplier * model.R
    P = c.stage_multiplier / c.dt * c.terminal_weight * model.Q
    terminal_reference = model.reference_states[-1]
    p = -P @ terminal_reference
    constant = float(terminal_reference @ P @ terminal_reference)
    gains = np.zeros((c.n_steps, model.m, model.n))
    feedforward = np.zeros((c.n_steps, model.m))
    for k in range(c.n_steps - 1, -1, -1):
        d = model.offsets[k]
        S = R + gamma * B.T @ P @ B
        G = gamma * B.T @ P @ A
        g = gamma * B.T @ (P @ d + p)
        K = solve(S, G, assume_a="pos")
        v = solve(S, g, assume_a="pos")
        gains[k], feedforward[k] = K, v
        next_P = Q + gamma * A.T @ P @ A - G.T @ K
        target = model.reference_states[k]
        next_p = -Q @ target + gamma * A.T @ (P @ d + p) - G.T @ v
        constant = (target @ Q @ target +
                    gamma * (d @ P @ d + 2 * p @ d + constant) - g @ v)
        P, p = 0.5 * (next_P + next_P.T), next_p
    states = np.zeros((c.n_steps + 1, model.n))
    controls = np.zeros((c.n_steps, model.m))
    states[0] = model.initial_state(x0)
    for k in range(c.n_steps):
        controls[k] = -gains[k] @ states[k] - feedforward[k]
        states[k + 1] = model.transition(states[k], controls[k], k)
    value = float(states[0] @ P @ states[0] + 2 * p @ states[0] + constant)
    return _result(model, states, controls, method="finite_horizon_riccati",
                   K=gains, feedforward=feedforward, P0=P, value_from_riccati=value)


def check_riccati(config, x0=None):
    """Compare IPOPT and DP on precisely the same UNBOUNDED problem."""
    c = replace(config, action_limit=None)
    ipopt = solve_magnetic_ipopt(c, x0)
    riccati = solve_magnetic_riccati(c, x0)
    error = abs(ipopt["J"] - riccati["J"])
    relative = error / max(abs(riccati["J"]), 1e-12)
    if error > 1e-7 * max(1., abs(riccati["J"])):
        raise RuntimeError(f"IPOPT/Riccati verification failed: relative error {relative:g}")
    return dict(problem="same mesh, horizon, discount, forcing and target; no action bounds",
                ipopt_cost=ipopt["J"], riccati_cost=riccati["J"],
                absolute_cost_error=error, relative_cost_error=relative,
                max_action_difference=float(np.max(np.abs(ipopt["U"] - riccati["U"]))))


def check_refined_replay(result, factor=2):
    """Replay the SAME controls on a finer mesh/time step; do not re-optimize.

    Preserve the physical discount rate: refined_gamma = gamma**(1/factor).
    Interpolate the original P1 initial state, rather than changing the initial
    condition to a new interpolation of the analytic initial profile.
    """
    if isinstance(factor, bool) or not isinstance(factor, int) or factor < 2:
        raise ValueError("factor must be an integer >= 2.")
    c = ProblemConfig(**result["config"])
    fine = replace(c, n_elements=c.n_elements * factor, dt=c.dt / factor,
                   gamma=c.gamma ** (1 / factor))
    fine_x = np.linspace(0, c.length, fine.n_elements + 1)
    initial = np.interp(fine_x, result["x_grid"],
                        np.r_[0., result["X"][0], 0.])[1:-1]
    fine_controls = np.repeat(np.repeat(result["U"], factor, axis=0), factor, axis=1)
    replay = rollout_controls(fine, fine_controls, initial)
    coarse_nodes = replay["X"][::factor, factor - 1::factor]
    error = abs(replay["J_integral"] - result["J_integral"])
    return dict(kind="fixed-control replay, not a new optimum", factor=factor,
                coarse_integral_cost=result["J_integral"],
                refined_integral_cost=replay["J_integral"],
                relative_cost_change=error / max(abs(result["J_integral"]), 1e-12),
                max_nodal_state_change=float(np.max(np.abs(coarse_nodes - result["X"]))))


def save_results(result, directory, plots=True):
    """Save legacy-style CSVs, full physical fields, metadata, and optional plots."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    c = ProblemConfig(**result["config"])
    c.to_json(directory / "config.json")
    data = np.column_stack([result["t"], result["X"], result["cumulative_cost"]])
    header = ["time"] + [f"x{i + 1}" for i in range(result["X"].shape[1])] + ["cost"]
    np.savetxt(directory / "trajectory.csv", data, delimiter=",",
               header=",".join(header), comments="", fmt="%.12e")
    np.savetxt(
        directory / "controls.csv", np.column_stack([result["t"][:-1], result["U"]]),
        delimiter=",", header="time," + ",".join(
            f"u{i + 1}" for i in range(result["U"].shape[1])),
        comments="", fmt="%.12e",
    )
    np.savetxt(
        directory / "reference.csv",
        np.column_stack([result["t"], result["reference_states"]]),
        delimiter=",", header="time," + ",".join(
            f"z_ref{i + 1}" for i in range(result["X"].shape[1])),
        comments="", fmt="%.12e",
    )
    np.savez_compressed(
        directory / "solution.npz",
        **{name: result[name] for name in
           ("t", "X", "U", "x_grid", "x_field", "x_control", "potential", "magnetic_field",
            "reference_states", "reference_potential", "reference_magnetic_field",
            "tracking_error", "magnetic_field_error", "stage_cost", "cumulative_cost")},
        config_json=json.dumps(result["config"]),
    )
    summary = {key: value for key, value in result.items()
               if not isinstance(value, np.ndarray) and key not in ("x", "u")}
    (directory / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if plots:
        plot_results(result, directory / "solution.png")
    return data


def plot_results(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    field_limit = max(float(np.max(np.abs(result["magnetic_field"]))),
                      float(np.max(np.abs(result["reference_magnetic_field"]))), 1e-12)
    image = axes[0, 0].pcolormesh(
        result["x_field"], result["t"], result["magnetic_field"],
        shading="auto", cmap="RdBu_r", vmin=-field_limit, vmax=field_limit,
    )
    fig.colorbar(image, ax=axes[0, 0], label="Magnetic flux density By (T)")
    axes[0, 0].set(title="Simulated magnetic field", xlabel="Position (m)", ylabel="Time (s)")
    reference_image = axes[0, 1].pcolormesh(
        result["x_field"], result["t"], result["reference_magnetic_field"],
        shading="auto", cmap="RdBu_r", vmin=-field_limit, vmax=field_limit,
    )
    fig.colorbar(reference_image, ax=axes[0, 1], label="Target By (T)")
    axes[0, 1].set(title="Magnetic-field reference", xlabel="Position (m)", ylabel="Time (s)")
    error_limit = max(float(np.max(np.abs(result["magnetic_field_error"]))), 1e-12)
    error_image = axes[0, 2].pcolormesh(
        result["x_field"], result["t"], result["magnetic_field_error"],
        shading="auto", cmap="RdBu_r", vmin=-error_limit, vmax=error_limit,
    )
    fig.colorbar(error_image, ax=axes[0, 2], label="By - By_ref (T)")
    axes[0, 2].set(title="Magnetic-field tracking error",
                   xlabel="Position (m)", ylabel="Time (s)")
    for index, label in ((0, "Initial"), (-1, "Final")):
        axes[1, 0].plot(result["x_grid"], result["potential"][index], label=label)
        axes[1, 0].plot(result["x_grid"], result["reference_potential"][index],
                         "--", label=f"{label} reference")
    axes[1, 0].set(title="Potential profiles", xlabel="Position (m)",
                   ylabel="Vector potential Az (T m)")
    axes[1, 0].legend()
    control_limit = max(float(np.max(np.abs(result["U"]))), 1e-12)
    control_image = axes[1, 1].pcolormesh(
        result["x_control"], result["t"][:-1], result["U"], shading="auto", cmap="RdBu_r",
        vmin=-control_limit, vmax=control_limit)
    fig.colorbar(control_image, ax=axes[1, 1], label="Normalized current density u(x,t)")
    axes[1, 1].set(title="Distributed control", xlabel="Position (m)", ylabel="Time (s)")
    axes[1, 2].plot(result["t"], result["cumulative_cost"])
    axes[1, 2].set(title="Tracking cost", xlabel="Time (s)",
                   ylabel="Accumulated discounted cost")
    for ax in axes.ravel():
        ax.grid(alpha=0.2)
    fig.suptitle(f"Magnetic diffusion tracking — {result.get('method', 'simulation')}")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--mode", choices=("solve", "riccati"), default="solve")
    parser.add_argument("--out", type=Path, default=Path("results_magnetic_distributed_ipopt"))
    parser.add_argument("--T", type=float)
    parser.add_argument("--dt", type=float)
    parser.add_argument("--n-elements", type=int)
    parser.add_argument("--mu-r", type=float)
    parser.add_argument("--sigma", type=float)
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--initial-modes", type=float, nargs="+", metavar="AMPLITUDE",
                        help="Amplitudes of the normalized-potential initial sine series.")
    parser.add_argument("--initial-mode-numbers", type=int, nargs="+", metavar="MODE",
                        help="Positive integer spatial modes for initial_modes.")
    references = parser.add_mutually_exclusive_group()
    references.add_argument("--reference-modes", type=float, nargs="+", metavar="AMPLITUDE",
                            help="Amplitudes of the normalized-potential target sine series.")
    references.add_argument("--zero-reference", action="store_true",
                            help="Restore the original zero target.")
    parser.add_argument("--reference-mode-numbers", type=int, nargs="+", metavar="MODE")
    parser.add_argument("--reference-frequencies", type=float, nargs="+", metavar="HZ")
    parser.add_argument("--reference-phases", type=float, nargs="+", metavar="RADIANS")
    bounds = parser.add_mutually_exclusive_group()
    bounds.add_argument("--action-limit", type=float)
    bounds.add_argument("--unbounded", action="store_true")
    parser.add_argument("--check-riccati", action="store_true")
    parser.add_argument("--check-refinement", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--write-default-config", type=Path)
    args = parser.parse_args()
    if args.write_default_config is not None:
        ProblemConfig().to_json(args.write_default_config)
        print(f"Default configuration saved: {args.write_default_config}")
        return
    c = ProblemConfig() if args.config is None else ProblemConfig.from_json(args.config)
    updates = {name: getattr(args, name) for name in
               ("T", "dt", "n_elements", "gamma", "action_limit")
               if getattr(args, name) is not None}
    if args.mu_r is not None:
        updates["relative_permeability"] = args.mu_r
    if args.sigma is not None:
        updates["conductivity"] = args.sigma
    if args.unbounded:
        updates["action_limit"] = None
    for name in ("initial_modes", "initial_mode_numbers", "reference_modes",
                 "reference_mode_numbers", "reference_frequencies", "reference_phases"):
        if getattr(args, name) is not None:
            updates[name] = tuple(getattr(args, name))
    if args.zero_reference:
        updates.update(reference_modes=(), reference_mode_numbers=(),
                       reference_frequencies=(), reference_phases=())
    c = replace(c, **updates)
    solver = solve_magnetic_ipopt if args.mode == "solve" else solve_magnetic_riccati
    result = solver(c)
    if args.check_riccati:
        result["riccati_check"] = check_riccati(c)
        print(f"IPOPT/Riccati relative cost error: "
              f"{result['riccati_check']['relative_cost_error']:.3e}")
    if args.check_refinement:
        result["refined_replay"] = check_refined_replay(result)
        print(f"Fixed-control refined replay cost change: "
              f"{result['refined_replay']['relative_cost_change']:.3%}")
    save_results(result, args.out, plots=not args.no_plots)
    print(f"Method: {result['method']} | state_dim={result['state_dim']} "
          f"| action_dim={result['action_dim']}")
    print(f"J_sum={result['J_discrete']:.10g} | J_integral_approx={result['J_integral']:.10g}")
    print(f"Max discrete dynamics residual: {result['max_dynamics_residual']:.3e}")
    print(f"Terminal magnetic-field tracking RMS (T): "
          f"{result['terminal_field_tracking_rms']:.3e}")
    print(f"Results saved: {args.out.resolve()}")


if __name__ == "__main__":
    main()
