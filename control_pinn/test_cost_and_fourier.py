"""Numerical equivalence, gradient checks and new training configuration tests."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from magnetic_diffusion_numeric import ProblemConfig, LinearMagneticModel, rollout_controls
from operator_config import (load_config, sample_problem, branch_values, sensor_grids,
                             validate_config, resolve_config, dataset_signature)
from deeponet_model import (DeepONet, FourierFeatures, physical_weight_factor,
                           weighted_loss, prediction_tensor, load_operator)
from differentiable_magnetic_model import DifferentiableMagneticModel


class DifferentiableReplayTests(unittest.TestCase):
    def test_same_states_cost_and_q_weighted_state_error_as_original_plant(self):
        config = load_config(Path(__file__).with_name("config_smoke.json"))
        for convention in ("sum", "integral"):
            p = replace(sample_problem(config, 4), gamma=0.97, terminal_weight=0.04,
                        cost_convention=convention, forcing_amplitude=0.13,
                        forcing_frequency=0.4, q_potential=0.3)
            numerical = LinearMagneticModel(p)
            plant = DifferentiableMagneticModel(p)
            rng = np.random.default_rng(3)
            u = rng.uniform(-0.4, 0.4, (2, p.n_steps, p.n_elements))
            initial = np.stack((numerical.initial_state(), 0.5 * numerical.initial_state()))
            target = np.repeat(numerical.reference_states[None], 2, axis=0)
            teacher_u = np.zeros_like(u)
            teachers = np.stack([rollout_controls(p, teacher_u[i], initial[i])["X"] for i in range(2)])
            arrays = [torch.tensor(a, dtype=torch.float64) for a in (u, initial, target, teachers)]
            replay = plant.rollout(arrays[0], arrays[1]).detach().numpy()
            costs, state_error = plant(*arrays)
            for i in range(2):
                expected = rollout_controls(p, u[i], initial[i])
                np.testing.assert_allclose(replay[i], expected["X"], atol=2e-13, rtol=2e-12)
                self.assertAlmostEqual(float(costs[i]), expected["J"], places=11)
                e = expected["X"] - teachers[i]
                quadratic = np.einsum("ti,ij,tj->t", e, numerical.Q, e)
                state_target = (p.stage_multiplier * p.gamma ** np.arange(p.n_steps) @ quadratic[:-1] +
                                p.gamma ** p.n_steps * p.stage_multiplier / p.dt * p.terminal_weight * quadratic[-1])
                self.assertAlmostEqual(float(state_error[i]), float(state_target), places=11)

    def test_cost_gradients_pass_finite_difference_check(self):
        p = ProblemConfig(n_elements=4, T=0.06, dt=0.02, gamma=0.96,
                          terminal_weight=0.02, forcing_amplitude=0.1,
                          reference_frequencies=(0.2, 0.4), reference_phases=(0.5, 1.2))
        numerical = LinearMagneticModel(p)
        plant = DifferentiableMagneticModel(p)
        controls = (torch.rand((1, p.n_steps, p.n_elements), dtype=torch.float64) - 0.5).requires_grad_()
        initial = torch.tensor(numerical.initial_state()[None], dtype=torch.float64)
        target = torch.tensor(numerical.reference_states[None], dtype=torch.float64)
        teacher = torch.tensor(rollout_controls(p, np.zeros((p.n_steps, p.n_elements)))["X"][None], dtype=torch.float64)
        def objective(u):
            cost, state_error = plant(u, initial, target, teacher)
            return (0.3 * cost + 0.7 * state_error).sum()
        self.assertTrue(torch.autograd.gradcheck(objective, (controls,), eps=1e-6, atol=1e-6, rtol=1e-4))

    def test_cost_loss_backpropagates_to_both_branch_and_trunk(self):
        config = load_config(Path(__file__).with_name("config_smoke.json"))
        p = sample_problem(config, 2)
        model = DeepONet(config).double()
        plant = DifferentiableMagneticModel(p)
        m = LinearMagneticModel(p)
        xx, tt = np.meshgrid(m.x_control, m.t[:-1])
        coordinates = np.c_[xx.ravel(), tt.ravel()]
        features = branch_values(p, sensor_grids(config))[None]
        controls = prediction_tensor(model, features, coordinates, chunk=17).reshape(1, p.n_steps, p.n_elements)
        initial = torch.tensor(m.initial_state()[None])
        target = torch.tensor(m.reference_states[None])
        costs, _ = plant(controls, initial, target)
        costs.mean().backward()
        for network in (model.branch, model.trunk):
            norm = sum(float(parameter.grad.abs().sum()) for parameter in network.parameters())
            self.assertGreater(norm, 0.0)

    def test_long_original_grid_float32_cost_matches_numerical_replay(self):
        config = load_config()
        p = sample_problem(config, 2)
        m = LinearMagneticModel(p)
        rng = np.random.default_rng(2)
        u = rng.normal(0.0, 0.03, (1, p.n_steps, p.n_elements))
        plant = DifferentiableMagneticModel(p).float()
        inputs = [torch.tensor(a, dtype=torch.float32) for a in
                  (u, m.initial_state()[None], m.reference_states[None])]
        cost, _ = plant(*inputs)
        expected = rollout_controls(p, u[0])["J"]
        self.assertLess(abs(float(cost[0]) - expected) / max(1.0, expected), 2e-5)


class FourierAndWeightTests(unittest.TestCase):
    def test_features_have_expected_physical_frequencies_and_dimension(self):
        p = ProblemConfig(T=2.0)
        settings = dict(enabled=True, include_coordinates=True,
                        spatial_modes=[1.0, 2.0], temporal_frequencies_hz=[0.5])
        features = FourierFeatures(p, settings).double()
        points = torch.tensor([[p.length / 2, 0.5]], dtype=torch.float64, requires_grad=True)
        value = features(points)
        expected = np.array([[0.0, -0.5, 1.0, 0.0, 0.0, -1.0, 1.0, 0.0]])
        np.testing.assert_allclose(value.detach().numpy(), expected, atol=1e-14)
        value.sum().backward()
        self.assertTrue(torch.isfinite(points.grad).all())
        self.assertEqual(features.output_dim, 8)
        disabled = FourierFeatures(p, {**settings, "enabled": False}).double()
        np.testing.assert_allclose(disabled(points).detach().numpy(), expected[:, :2])

    def test_loss_weights_and_warmup_are_explicit_and_independent(self):
        config = load_config()
        config["loss"].update(control_weight=2.0, state_weight=3.0, cost_weight=5.0,
                              warmup_epochs=2, ramp_epochs=4)
        terms = dict(control_loss=7.0, state_loss=11.0, cost_loss=13.0)
        self.assertEqual(physical_weight_factor(config, 2), 0.0)
        self.assertEqual(physical_weight_factor(config, 4), 0.5)
        self.assertEqual(weighted_loss(terms, config["loss"], 0.5), 14.0 + 0.5 * (33.0 + 65.0))
        config["loss"].update(control_weight=0.0, state_weight=0.0)
        self.assertEqual(physical_weight_factor(config, 1), 1.0)
        self.assertEqual(weighted_loss(terms, config["loss"]), 65.0)

    def test_loss_validation_and_existing_dataset_signature(self):
        config = load_config()
        previous = copy.deepcopy(config)
        previous["model"]["fourier_features"]["enabled"] = False
        previous["loss"]["cost_weight"] = 0.0
        self.assertEqual(dataset_signature(config), dataset_signature(previous))
        config["loss"].update(control_weight=0.0, state_weight=0.0, cost_weight=0.0)
        with self.assertRaisesRegex(ValueError, "At least one loss"):
            validate_config(config)
        config = load_config()
        config["loss"]["state_weight"] = -1
        with self.assertRaisesRegex(ValueError, "state_weight"):
            validate_config(config)

    def test_normalization_uses_only_passed_training_costs_and_supports_manual_scale(self):
        config = load_config()
        model = DeepONet(config)
        n = model.input_mean.numel()
        model.fit_normalization(np.ones((2, n)), np.ones((2, 3)), [2.0, 4.0])
        self.assertEqual(float(model.cost_loss_scale), 3.0)
        config["loss"]["cost_scale"] = 7.0
        model = DeepONet(config)
        model.fit_normalization(np.ones((2, n)), np.ones((2, 3)), [2.0, 4.0])
        self.assertEqual(float(model.cost_loss_scale), 7.0)
        config["loss"]["cost_scale"] = 1e-8
        model = DeepONet(config)
        model.fit_normalization(np.ones((2, n)), np.ones((2, 3)), [2.0, 4.0])
        self.assertAlmostEqual(float(model.cost_loss_scale) / 1e-8, 1.0, places=6)

    def test_old_checkpoint_loads_with_original_trunk_and_predictions(self):
        config = load_config(Path(__file__).with_name("config_smoke.json"))
        legacy = copy.deepcopy(config)
        legacy["format_version"] = 1
        legacy["model"].pop("fourier_features")
        legacy.pop("loss")
        legacy["training"].pop("selection_metric")
        upgraded = resolve_config(legacy, legacy_checkpoint=True)
        model = DeepONet(upgraded)
        state = {key: value for key, value in model.state_dict().items()
                 if key not in {"cost_loss_scale", "trunk_features.spatial_modes", "trunk_features.temporal_frequencies_hz"}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old.pt"
            torch.save(dict(format_version=1, architecture="initial_reference_control_deeponet",
                            config=legacy, dataset_signature=dataset_signature(upgraded),
                            best_epoch=5, validation_mse=0.01, state_dict=state), path)
            operator = load_operator(path, "cpu")
            self.assertFalse(operator.config["model"]["fourier_features"]["enabled"])
            p = sample_problem(upgraded, 1)
            features = branch_values(p, sensor_grids(upgraded))[None]
            points = np.array([[0.02, 0.03], [0.04, 0.05]])
            with torch.no_grad():
                expected = model(torch.tensor(features, dtype=torch.float32), torch.tensor(points, dtype=torch.float32))[0].numpy()
            np.testing.assert_array_equal(operator.predict(p, points), expected)


if __name__ == "__main__":
    unittest.main()
