"""Differentiable full-order FEM/implicit-Euler replay.

The complete generalized FEM eigenbasis diagonalizes the unchanged transition.
Temporal convolution evaluates that linear recurrence with an FFT; no modes are
discarded. PyTorch differentiates the control-to-state and state-to-cost maps.
This avoids a Python/autograd loop with hundreds of tiny GPU operations.
"""

from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
from scipy.linalg import eigh
import torch
from torch import nn

from magnetic_diffusion_numeric import LinearMagneticModel, ProblemConfig, reference_profile


class DifferentiableMagneticModel(nn.Module):
    def __init__(self, problem):
        super().__init__()
        self.problem = problem
        model = LinearMagneticModel(problem)
        eigenvalues, vectors = eigh(model.stiffness, model.mass)
        to_modes = vectors.T @ model.mass
        decay = 1.0 / (1.0 + problem.dt * model.diffusivity * eigenvalues)
        q = (problem.q_potential + problem.q_field *
             (problem.potential_scale / problem.magnetic_field_scale) ** 2 * eigenvalues) / problem.length
        constants = {
            "vectors": vectors, "to_modes": to_modes,
            "input_modes": to_modes @ model.Bd,
            "offset_modes": model.offsets @ to_modes.T,
            "q_modes": q,
            "kernel": decay[None, :] ** np.arange(problem.n_steps)[:, None],
            "initial_decay": decay[None, :] ** np.arange(1, problem.n_steps + 1)[:, None],
            "stage_weights": problem.stage_multiplier * problem.gamma ** np.arange(problem.n_steps),
        }
        for name, value in constants.items():
            self.register_buffer(name, torch.as_tensor(np.asarray(value).copy(), dtype=torch.float64))
        self.terminal_multiplier = (problem.gamma ** problem.n_steps *
                                    problem.stage_multiplier / problem.dt * problem.terminal_weight)
        self.control_multiplier = problem.r / problem.n_elements
        self.fft_size = 1 << (2 * problem.n_steps - 1).bit_length()
        self._kernel_cache = {}

    def _mode_states(self, controls, initial):
        p = self.problem
        if controls.ndim != 3 or controls.shape[1:] != (p.n_steps, p.n_elements):
            raise ValueError("controls must have shape (batch,n_steps,n_elements).")
        if initial.shape != (controls.shape[0], p.n_elements - 1):
            raise ValueError("initial must have shape (batch,n_elements-1).")
        initial_modes = initial @ self.to_modes.T
        increments = controls @ self.input_modes.T + self.offset_modes
        # Never cast a complex buffer through Module.to(dtype=real): cache the
        # transformed real kernel separately for each device and precision.
        key = (controls.device, controls.dtype)
        if key not in self._kernel_cache:
            self._kernel_cache[key] = torch.fft.rfft(self.kernel, n=self.fft_size, dim=0)
        frequency = torch.fft.rfft(increments, n=self.fft_size, dim=1)
        convolution = torch.fft.irfft(frequency * self._kernel_cache[key][None],
                                      n=self.fft_size, dim=1)[:, :p.n_steps]
        future = convolution + self.initial_decay[None] * initial_modes[:, None]
        return torch.cat((initial_modes[:, None], future), dim=1)

    def rollout(self, controls, initial):
        return self._mode_states(controls, initial) @ self.vectors.T

    def _state_penalties(self, errors):
        stage = (errors[:, :-1].square() * self.q_modes).sum(dim=-1)
        terminal = (errors[:, -1].square() * self.q_modes).sum(dim=-1)
        return (stage * self.stage_weights).sum(dim=1) + self.terminal_multiplier * terminal

    def forward(self, controls, initial, reference, teacher_states=None):
        modes = self._mode_states(controls, initial)
        reference_modes = reference @ self.to_modes.T
        costs = self._state_penalties(modes - reference_modes)
        action_costs = self.control_multiplier * controls.square().sum(dim=-1)
        costs = costs + (action_costs * self.stage_weights).sum(dim=1)
        if teacher_states is None:
            state_error = torch.zeros_like(costs)
        else:
            state_error = self._state_penalties(modes - teacher_states @ self.to_modes.T)
        return costs, state_error


class ReplayData:
    """Analytic targets on the exact numerical grid, with a lazy CPU cache."""

    def __init__(self, dataset, problem):
        self.dataset = dataset
        self.problem = problem
        self.x = np.linspace(0, problem.length, problem.n_elements + 1)[1:-1]
        self.t = np.arange(problem.n_steps + 1) * problem.dt
        self._references = {}

    def tensors(self, indices, reference_tensor):
        references = []
        for index in indices:
            index = int(index)
            if index not in self._references:
                case = ProblemConfig(**json.loads(str(self.dataset["cases_json"][index])))
                # Each cached condition must have the same dynamics and cost.
                source, expected = asdict(case), asdict(self.problem)
                variable = {"initial_modes", "initial_mode_numbers", "reference_modes",
                            "reference_mode_numbers", "reference_frequencies", "reference_phases"}
                if any(source[key] != expected[key] for key in expected if key not in variable):
                    raise ValueError("Replay case differs from the configured physical problem.")
                self._references[index] = reference_profile(self.x[None], self.t[:, None], case)
            references.append(self._references[index])
        convert = lambda array: torch.as_tensor(np.asarray(array), device=reference_tensor.device,
                                                dtype=reference_tensor.dtype)
        states = convert(self.dataset["X"][indices])
        return states[:, 0], convert(references), states
