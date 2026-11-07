"""Small scientific and end-to-end checks; run python -m unittest -v."""

from __future__ import annotations

import copy
import csv
import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from magnetic_diffusion_numeric import (
    ProblemConfig, initial_profile, reference_profile,
    solve_magnetic_ipopt, solve_magnetic_riccati, rollout_controls,
)
from operator_config import (
    branch_values, dataset_signature, load_config, sample_problem,
    sensor_grids, validate_config, write_json,
)
from operator_data import generate_dataset, load_dataset


def small_config():
    config = load_config(Path(__file__).with_name("config_smoke.json"))
    config["dataset"].update(train_cases=8, validation_cases=3, test_cases=3)
    config["training"].update(epochs=60, steps_per_epoch=10, log_every=60,
                              validate_every=10, patience=0)
    config["evaluation"]["plots"] = False
    return config


class FunctionTests(unittest.TestCase):
    def test_arbitrary_sine_counts_and_empty_profiles(self):
        amplitudes = tuple(np.arange(1, 9) / 20)
        p = ProblemConfig(initial_modes=amplitudes, initial_mode_numbers=tuple(range(1, 9)),
                          reference_modes=amplitudes, reference_mode_numbers=tuple(range(1, 9)))
        x = np.linspace(0, p.length, 101)
        expected = sum(a * np.sin(n * np.pi * x / p.length) for n, a in enumerate(amplitudes, 1))
        np.testing.assert_allclose(initial_profile(x, p), expected, atol=1e-14)
        np.testing.assert_allclose(reference_profile(x, 0.4, p), expected, atol=1e-14)
        zero = replace(p, initial_modes=(), initial_mode_numbers=(), reference_modes=(), reference_mode_numbers=())
        np.testing.assert_array_equal(initial_profile(x, zero), np.zeros_like(x))
        np.testing.assert_array_equal(reference_profile(x, 0.4, zero), np.zeros_like(x))

    def test_case_sampling_is_reproducible_and_sensor_order_matches_sources(self):
        config = small_config()
        p = sample_problem(config, 7)
        self.assertEqual(p, sample_problem(config, 7))
        self.assertNotEqual(p.initial_modes, sample_problem(config, 8).initial_modes)
        x0, xr, tr = sensor_grids(config)
        values = branch_values(p, (x0, xr, tr))
        np.testing.assert_allclose(values[:len(x0)], initial_profile(x0, p))
        np.testing.assert_allclose(values[len(x0):].reshape(len(tr), len(xr)),
                                   reference_profile(xr[None], tr[:, None], p))

    def test_full_reference_history_distinguishes_equal_instantaneous_targets(self):
        config = small_config()
        p = replace(ProblemConfig(**config["problem"]), reference_modes=(0.1,),
                    reference_mode_numbers=(1,), reference_frequencies=(0.5,), reference_phases=(0.0,))
        other = replace(p, reference_frequencies=(1.0,))
        self.assertEqual(float(reference_profile(p.length / 2, 0, p)), 0)
        self.assertEqual(float(reference_profile(p.length / 2, 0, other)), 0)
        self.assertGreater(np.max(np.abs(branch_values(p, sensor_grids(config)) -
                                        branch_values(other, sensor_grids(config)))), 1e-3)

    def test_resolution_checks_and_configuration_typos(self):
        config = small_config()
        config["sampling"]["initial_terms"][0]["spatial_modes"] = [config["problem"]["n_elements"]]
        with self.assertRaisesRegex(ValueError, "unresolved"):
            validate_config(config)
        config = small_config()
        config["sampling"]["reference_terms"][0]["temporal_frequency_hz"] = 1000
        with self.assertRaisesRegex(ValueError, "Nyquist"):
            validate_config(config)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            write_json(path, {"training": {"epochz": 10}})
            with self.assertRaisesRegex(ValueError, "Unknown keys"):
                load_config(path)

    def test_signature_ignores_training_but_preserves_the_teacher_problem(self):
        config = small_config()
        other = copy.deepcopy(config)
        other["training"]["epochs"] += 10
        other["evaluation"]["initial_modes"] = [0.9, 0.3]
        self.assertEqual(dataset_signature(config), dataset_signature(other))
        other["problem"]["conductivity"] *= 2
        self.assertNotEqual(dataset_signature(config), dataset_signature(other))

    def test_ipopt_labels_agree_with_riccati_for_unbounded_tracking(self):
        p = replace(sample_problem(small_config(), 3), action_limit=None, gamma=0.99,
                    forcing_amplitude=0.1, forcing_frequency=0.5)
        ipopt, riccati = solve_magnetic_ipopt(p), solve_magnetic_riccati(p)
        self.assertAlmostEqual(ipopt["J"], riccati["J"], places=8)
        np.testing.assert_allclose(ipopt["U"], riccati["U"], atol=2e-6)


class PipelineTests(unittest.TestCase):
    def test_generation_resume_training_reload_and_physical_replay(self):
        from deeponet_model import train_operator, load_operator, DeepONet
        config = small_config()
        with tempfile.TemporaryDirectory() as directory:
            path = generate_dataset(config, directory)
            data = load_dataset(path, config)
            groups = [set(data[key].tolist()) for key in ("train_indices", "validation_indices", "test_indices")]
            self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
            self.assertEqual(len(set.union(*groups)), len(data["branch"]))
            with patch("operator_data.solve_magnetic_ipopt", side_effect=AssertionError("Resume recomputed a teacher")):
                generate_dataset(config, directory)
            reloaded = load_dataset(path, config)
            np.testing.assert_array_equal(data["U"], reloaded["U"])
            model = DeepONet(config)
            indices = data["train_indices"]
            model.fit_normalization(data["branch"][indices], data["U"][indices])
            np.testing.assert_allclose(model.input_mean.detach().numpy(), data["branch"][indices].mean(axis=0), atol=1e-8)
            operator, summary = train_operator(config, path, directory)
            self.assertLess(summary["validation"]["rmse"], 0.7 * summary["initial_validation_rmse"])
            self.assertLess(summary["validation"]["mean_cost"], summary["initial_validation_mean_cost"])
            with (Path(directory) / "training_history.csv").open() as file:
                history = list(csv.DictReader(file))
            best = min(history, key=lambda row: float(row["validation_mean_cost"]))
            self.assertEqual(summary["best_epoch"], int(best["epoch"]))
            self.assertAlmostEqual(summary["validation"]["mean_cost"], float(best["validation_mean_cost"]), places=7)
            p = sample_problem(config, int(data["test_indices"][0]))
            controls = operator.controls(p)
            self.assertTrue(np.all(np.isfinite(controls)))
            self.assertLessEqual(float(np.max(np.abs(controls))), p.action_limit)
            replay = rollout_controls(p, controls)
            self.assertLess(replay["max_dynamics_residual"], 1e-12)
            restored = load_operator(Path(directory) / "deeponet.pt", "cpu")
            np.testing.assert_array_equal(restored.controls(p), controls)
            grids = operator.grids
            packed = branch_values(p, grids)
            expected = operator.predict(p, data["coordinates"])
            sampled = operator.predict_samples(packed[:len(grids[0])],
                                                packed[len(grids[0]):].reshape(len(grids[2]), len(grids[1])),
                                                data["coordinates"])
            np.testing.assert_array_equal(sampled, expected)
            with self.assertRaisesRegex(ValueError, "different physical"):
                restored.controls(replace(p, r=p.r * 2))
            with self.assertRaisesRegex(ValueError, "Coordinates"):
                restored.predict(p, [[-1, 0]])
            invalid = copy.deepcopy(config)
            invalid["problem"]["r"] *= 2
            with self.assertRaisesRegex(ValueError, "Dataset settings differ"):
                load_dataset(path, invalid)

    def test_ocp_pinn_teacher_quality_gate_and_explicit_approximate_labels(self):
        config = small_config()
        config["dataset"].update(teacher="ocp_pinn", train_cases=1, validation_cases=1, test_cases=1)
        config["dataset"]["ocp_pinn_training"] = {
            "adam_epochs": 0, "lbfgs_steps": 0, "width": 8, "hidden_layers": 1,
            "n_physics": 8, "validation_physics": 8, "n_terminal": 4,
            "validation_terminal": 4, "n_initial": 8, "device": "cpu",
            "dtype": "float64", "residual_tolerance": 1e-12,
        }
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "did not meet its residual tolerance"):
                generate_dataset(config, Path(directory) / "strict")
            config["dataset"]["require_pinn_success"] = False
            data = load_dataset(generate_dataset(config, Path(directory) / "approximate"), config)
            self.assertEqual(data["U"].shape, (3, 96))
            summary = json.loads((Path(directory) / "approximate" / "dataset_summary.json").read_text())
            self.assertTrue(all(not case["success"] for case in summary["cases_diagnostics"]))


if __name__ == "__main__":
    unittest.main()
