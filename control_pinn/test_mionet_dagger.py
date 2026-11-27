"""Suffix indexing/discount tests and DAgger collection/fine-tuning smoke."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from magnetic_diffusion_numeric import ProblemConfig, solve_magnetic_ipopt, rollout_controls
from mionet_config import load_mionet_config, base_config
from mionet_dagger import collect_labels, select_steps
from magnetic_diffusion_mionet import train_operator
from operator_data import generate_dataset


class DaggerTests(unittest.TestCase):
    def test_suffix_preserves_time_reference_forcing_terminal_discount(self):
        for convention in ("sum", "integral"):
            p = ProblemConfig(n_elements=8, T=.2, dt=.02, gamma=.93, cost_convention=convention,
                              terminal_weight=.2, forcing_amplitude=.08, forcing_frequency=1.3,
                              reference_modes=(.3, .1), reference_frequencies=(.4, .7), reference_phases=(.3, .8))
            full = solve_magnetic_ipopt(p)
            for k in (1, 4, p.n_steps-1):
                suffix = solve_magnetic_ipopt(p, full["X"][k], full["U"][k:], start=np.int64(k))
                expected = rollout_controls(p, full["U"][k:], full["X"][k], start=k)
                np.testing.assert_allclose(suffix["U"][0], full["U"][k], atol=3e-4, rtol=0)
                self.assertAlmostEqual(suffix["J"], expected["J"], places=7)
                np.testing.assert_allclose(suffix["reference_states"], full["reference_states"][k:], atol=1e-13)
                np.testing.assert_allclose(suffix["t"], full["t"][k:])
                self.assertAlmostEqual(suffix["J"], suffix["solver_objective"], places=7)

    def test_selection_distinct_noninitial_and_nonterminal(self):
        states = np.zeros((101, 3)); teacher = states.copy(); states[50] = 10
        chosen = select_steps(states, teacher, np.eye(3), np.random.default_rng(4))
        self.assertEqual(len(chosen), 4)
        self.assertEqual(len(set(chosen)), 4)
        self.assertEqual(sum(1 <= k < 10 for k in chosen), 2)
        self.assertIn(50, chosen)
        self.assertTrue(all(1 <= k < 100 for k in chosen))

    def test_collection_resume_failures_and_mixed_updates(self):
        torch.set_num_threads(1)
        cfg = load_mionet_config("config_mionet_sampling_smoke.json")
        cfg["training"].update(epochs=1, steps_per_epoch=1, patience=0, validate_every=1)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset = generate_dataset(base_config(cfg), root / "data")
            train_operator(cfg, dataset, root / "source")
            checkpoint = root / "source/mionet.pt"
            cfg["dagger"].update(collection_cases=2, steps_per_case=4)
            with patch("mionet_dagger.solve_magnetic_ipopt", side_effect=RuntimeError("test failure")):
                failed = collect_labels(checkpoint, dataset, cfg, root / "collection")
                self.assertGreater(failed["failed_this_call"], 0)
                self.assertEqual(failed["valid_total"], 0)
            collected = collect_labels(checkpoint, dataset, cfg, root / "collection")
            self.assertGreater(collected["valid_total"], 0)
            with patch("mionet_dagger.solve_magnetic_ipopt", side_effect=AssertionError("cache must be reused")):
                resumed = collect_labels(checkpoint, dataset, cfg, root / "collection")
            self.assertEqual(resumed["valid_total"], collected["valid_total"])
            self.assertEqual(resumed["added_this_call"], 0)
            with np.load(root / "collection/labels.npz") as labels:
                with np.load(next((root / "collection").glob("rollouts_*.npz"))) as rollouts:
                    for i, k in enumerate(labels["steps"]):
                        row = int(np.flatnonzero(rollouts["cases"] == labels["case_indices"][i])[0])
                        np.testing.assert_array_equal(labels["states"][i], rollouts["X"][row, k])
            cfg["dagger"].update(enabled=True, labels_path=collected["labels_path"])
            _, summary = train_operator(cfg, dataset, root / "mixed", initial_checkpoint=checkpoint)
            size = cfg["training"]["functions_per_batch"]*cfg["costate"]["adjoint_steps_per_batch"]
            self.assertEqual(summary["fine_tuning"]["dagger_profiles"], round(.25*size))
            self.assertEqual(summary["control_sampling"]["samples"], size-round(.25*size))
            next_round = collect_labels(root / "mixed/mionet.pt", dataset, cfg, root / "collection")
            self.assertEqual(next_round["valid_total"], 2*collected["valid_total"])


if __name__ == "__main__":
    unittest.main()
