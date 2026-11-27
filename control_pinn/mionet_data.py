"""Reuse original teacher datasets; add snapshots and future-reference windows."""

from __future__ import annotations

import json
from collections import OrderedDict

import numpy as np
import torch

from differentiable_magnetic_model import ReplayData
from magnetic_diffusion_numeric import ProblemConfig
from operator_data import load_dataset
from mionet_config import base_config
from mionet_model import reconstruct_costate, reference_windows


class FeedbackData:
    def __init__(self, path, config, numerical):
        self.config, self.problem, self.numerical = config, numerical.config, numerical
        self.data = load_dataset(path, base_config(config))
        self.replay = ReplayData(self.data, self.problem)
        self.p_cache, self.window_cache = {}, OrderedDict()
        self.cases = [ProblemConfig(**json.loads(str(x))) for x in self.data["cases_json"]]
        if self.data["X"].shape[1:] != (self.problem.n_steps + 1, numerical.n):
            raise ValueError("Dataset state grid differs from the configured plant.")
        if self.data["U"].shape[1] != self.problem.n_steps * numerical.m:
            raise ValueError("Dataset control grid differs from the configured plant.")

    def convert(self, values, ref):
        return torch.as_tensor(np.asarray(values), device=ref.device, dtype=ref.dtype)

    def references(self, indices):
        # Retain the original replay helper's dynamics/cost validation and cache.
        _, reference, _ = self.replay.tensors(indices, torch.zeros((), dtype=torch.float64))
        return reference.numpy()

    def costates(self, indices):
        missing = [int(i) for i in np.unique(indices) if int(i) not in self.p_cache]
        if missing:
            values = reconstruct_costate(self.data["X"][missing], self.references(missing), self.problem, self.numerical)
            self.p_cache.update(zip(missing, values))
        return np.stack([self.p_cache[int(i)] for i in indices])

    def windows(self, indices, steps=None):
        indices = np.asarray(indices, dtype=int)
        if steps is not None:
            # Snapshots need only a few windows. Do not allocate N+1 windows
            # on each cache miss (particularly during normalization).
            steps = np.asarray(steps, dtype=int)
            output = np.empty((len(indices), self.config["sensors"]["reference_times"] *
                               self.config["sensors"]["reference_points"]))
            for index in np.unique(indices):
                mask = indices == index
                if int(index) in self.window_cache:
                    output[mask] = self.window_cache[int(index)][steps[mask]]
                    self.window_cache.move_to_end(int(index))
                else:
                    output[mask] = reference_windows(self.cases[int(index)], self.config["sensors"], steps[mask])
            return output
        output = []
        # Indices are paired with steps, rather than a Cartesian product.
        for index in indices:
            index = int(index)
            if index not in self.window_cache:
                self.window_cache[index] = reference_windows(self.cases[index], self.config["sensors"])
            self.window_cache.move_to_end(index)
            values = self.window_cache[index]
            output.append(values)
            while len(self.window_cache) > self.config["feedback"]["window_cache_cases"]:
                self.window_cache.popitem(last=False)
        return np.stack(output)

    def trajectory(self, indices, ref):
        initial, reference, states = self.replay.tensors(indices, ref)
        controls = self.convert(self.data["U"][indices], ref).reshape(len(indices), self.problem.n_steps, -1)
        return initial, reference, states, controls, self.convert(self.windows(indices), ref)

    def snapshots(self, indices, steps, ref, states=None):
        indices, steps = np.asarray(indices, int), np.asarray(steps, int)
        if indices.shape != steps.shape or indices.ndim != 1:
            raise ValueError("Snapshot indices and steps must be paired one-dimensional arrays.")
        if np.any(steps < 0) or np.any(steps >= self.problem.n_steps):
            raise ValueError("Training transitions need k in [0,N-1].")
        unique, inverse = np.unique(indices, return_inverse=True)
        reference = self.references(unique)[inverse, steps]
        value = self.data["X"][indices, steps] if states is None else states
        target_p = self.costates(unique)[inverse, steps] if states is None else None
        controls = self.data["U"].reshape(len(self.cases), self.problem.n_steps, -1)[indices, steps]
        return {"states": self.convert(value, ref), "steps": torch.as_tensor(steps, device=ref.device),
                "windows": self.convert(self.windows(indices, steps), ref),
                "next_windows": self.convert(self.windows(indices, steps + 1), ref),
                "references": self.convert(reference, ref),
                "target_p": None if target_p is None else self.convert(target_p, ref),
                "target_u": self.convert(controls, ref)}

    def terminals(self, indices, ref, states=None):
        indices = np.asarray(indices, int)
        steps = np.full(len(indices), self.problem.n_steps, dtype=int)
        return {"states": self.convert(self.data["X"][indices, -1] if states is None else states, ref),
                "steps": torch.as_tensor(steps, device=ref.device),
                "windows": self.convert(self.windows(indices, steps), ref),
                "references": self.convert(self.references(indices)[:, -1], ref)}

    def normalize(self, model, plant):
        rng = np.random.default_rng(self.config["training"]["seed"] + 71)
        train = self.data["train_indices"]
        count = self.config["feedback"]["normalization_samples"]
        indices = rng.choice(train, size=count)
        steps = rng.integers(0, self.problem.n_steps + 1, size=count)
        sampled = self.data["X"][indices, steps]
        states = sampled @ plant.state_interpolation.cpu().numpy().T
        model.fit_normalization(states, self.windows(indices, steps), self.data["U"][train],
                                self.costates(train), self.data["J"][train])
