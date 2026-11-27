"""Per-case time sampling for actor supervision only; no validation/test scores."""

import json
from pathlib import Path

import numpy as np


class ControlTimeSampler:
    COMPONENTS = ("current", "initial", "adaptive", "uniform")

    def __init__(self, config, train_indices, n_cases, n_steps):
        self.settings = config["control_sampling"]
        self.n_steps = n_steps
        self.train_indices = np.asarray(train_indices, int)
        self.allowed = np.zeros(n_cases, bool)
        self.allowed[self.train_indices] = True
        self.edges = np.linspace(0, n_steps, min(self.settings["bins"], n_steps) + 1, dtype=int)
        self.sizes = np.diff(self.edges)
        self.ema = np.full((n_cases, len(self.sizes)), np.nan)
        self.observations = np.zeros_like(self.ema, dtype=np.int64)
        self.case_histogram = np.zeros((n_cases, n_steps), dtype=np.int64)
        self.histograms, self.components = [], []
        # Separate stream: changing actor time sampling must not change teacher
        # case draws, critic times, spatial subsets or replay selections.
        self.rng = np.random.default_rng(config["training"]["seed"] + 1729)

    def begin_epoch(self):
        self.histograms.append(np.zeros(self.n_steps, dtype=np.int64))
        self.components.append(np.zeros(4, dtype=np.int64))

    def active(self, epoch):
        mode = self.settings["mode"]
        return mode != "current" and (mode != "adaptive" or epoch > self.settings["warmup_epochs"])

    def probabilities(self, case):
        observed = self.ema[self.allowed]
        neutral = float(np.nanmean(observed)) if np.any(np.isfinite(observed)) else 1.
        scores = np.where(np.isfinite(self.ema[case]), self.ema[case], neutral)
        weights = self.sizes * np.sqrt(self.settings["epsilon"] + scores)
        return weights / weights.sum()

    def sample(self, indices, current_steps, epoch):
        indices = np.asarray(indices, int)
        if not np.all(self.allowed[indices]):
            raise ValueError("Actor sampler may only use training cases.")
        if not self.active(epoch):
            steps = np.asarray(current_steps, int).copy()
            component = np.zeros(len(indices), dtype=int)
        else:
            initial = self.settings["initial_weight"]
            adaptive = self.settings["adaptive_weight"] if self.settings["mode"] == "adaptive" else 0.
            # In initial-only mode the unused adaptive weight becomes uniform.
            weights = np.array([initial, adaptive, max(0., 1-initial-adaptive)])
            component = self.rng.choice([1, 2, 3], size=len(indices), p=weights/weights.sum())
            steps = np.empty(len(indices), dtype=int)
            first = max(1, int(np.ceil(self.settings["initial_fraction"] * self.n_steps)))
            for case in np.unique(indices):
                for kind in (1, 2, 3):
                    mask = (indices == case) & (component == kind)
                    count = int(mask.sum())
                    if not count:
                        continue
                    if kind == 1:
                        steps[mask] = self.rng.integers(0, first, size=count)
                    elif kind == 3:
                        steps[mask] = self.rng.integers(0, self.n_steps, size=count)
                    else:
                        bins = self.rng.choice(len(self.sizes), size=count, p=self.probabilities(case))
                        steps[mask] = self.rng.integers(self.edges[bins], self.edges[bins + 1])
        np.add.at(self.histograms[-1], steps, 1)
        np.add.at(self.case_histogram, (indices, steps), 1)
        np.add.at(self.components[-1], component, 1)
        return steps

    def update(self, indices, steps, mse):
        """Batch-mean update per observed (case, bin), independent of row order."""
        indices, steps = np.asarray(indices, int), np.asarray(steps, int)
        if not np.all(self.allowed[indices]):
            raise ValueError("Validation/test samples cannot update priorities.")
        mse = mse.detach().cpu().numpy() if hasattr(mse, "detach") else np.asarray(mse)
        if mse.shape != indices.shape or not np.isfinite(mse).all() or np.any(mse < 0):
            raise ValueError("Control priorities require finite per-profile MSEs.")
        bins = np.searchsorted(self.edges[1:], steps, side="right")
        pairs = indices * len(self.sizes) + bins
        for pair in np.unique(pairs):
            mask = pairs == pair
            case, bin_index = divmod(int(pair), len(self.sizes))
            score = float(mse[mask].mean())
            old = self.ema[case, bin_index]
            decay = self.settings["ema_decay"]
            self.ema[case, bin_index] = score if np.isnan(old) else decay * old + (1-decay) * score
            self.observations[case, bin_index] += int(mask.sum())

    def save(self, directory):
        directory = Path(directory)
        histogram = np.stack(self.histograms)
        components = np.stack(self.components)
        np.savez_compressed(directory / "control_sampling.npz", bin_edges=self.edges, ema=self.ema,
                            observations=self.observations, train_indices=self.train_indices,
                            epoch_step_histogram=histogram, case_step_histogram=self.case_histogram,
                            epoch_component_counts=components)
        first = max(1, int(np.ceil(self.settings["initial_fraction"] * self.n_steps)))
        summary = dict(config=self.settings, samples=int(histogram.sum()),
                       initial_fraction_observed=float(histogram[:, :first].sum()/histogram.sum()),
                       first_step_fraction_observed=float(histogram[:, 0].sum()/histogram.sum()),
                       final_fraction_observed=float(histogram[:, -first:].sum()/histogram.sum()),
                       component_counts=dict(zip(self.COMPONENTS, components.sum(0).tolist())),
                       adaptive_first_epoch=next((i+1 for i, counts in enumerate(components) if counts[2]), None),
                       score_definition="MSE over all control cells: u_hat(z_IPOPT)-u_IPOPT, detached training forward",
                       ema_update="Per-batch mean per case/bin; first observation initializes its EMA",
                       unseen_score="Mean of observed training-case/bin EMAs; 1 if none observed")
        (directory / "control_sampling_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
        return summary
