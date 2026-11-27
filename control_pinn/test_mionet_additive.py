"""Structural and integration checks for the additive feedback actor."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from magnetic_diffusion_mionet import load_operator, save_checkpoint, train_operator
from mionet_config import base_config, load_mionet_config, resolve_mionet_config
from mionet_model import CoupledMIONet, FeedbackPlant, reference_windows
from operator_data import generate_dataset


class AdditiveActorTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(19)
        self.config = load_mionet_config("config_mionet_smoke.json")
        self.config["mionet"]["control"]["architecture"] = "additive"
        self.config["training"]["dtype"] = "float64"

    def inputs(self, network):
        return (torch.randn(3, network.state_dim, dtype=torch.float64),
                torch.randn(3, network.reference_dim, dtype=torch.float64),
                torch.tensor([.12, .08, .02], dtype=torch.float64),
                torch.linspace(0, network.problem.length, 7, dtype=torch.float64))

    def test_raw_linearity_zero_and_path_independence(self):
        network = CoupledMIONet(self.config).double().control
        with torch.no_grad():
            network.state_mean.fill_(4.)
            network.state_scale.fill_(2.3)
        z, reference, tau, x = self.inputs(network)
        other = torch.randn_like(z)
        ref, feedback = network.additive_components(z, reference, tau, x)
        ref2, feedback2 = network.additive_components(z, reference + 1., tau, x)
        self.assertGreater(float((ref - ref2).abs().max().detach()), 1e-8)
        torch.testing.assert_close(feedback, feedback2, rtol=0, atol=0)
        ref3, combined = network.additive_components(2.4*z - .7*other, reference, tau, x)
        _, other_feedback = network.additive_components(other, reference, tau, x)
        torch.testing.assert_close(combined, 2.4*feedback - .7*other_feedback, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(ref, ref3, rtol=0, atol=0)
        _, zero = network.additive_components(torch.zeros_like(z), reference, tau, x)
        torch.testing.assert_close(zero, torch.zeros_like(zero), rtol=0, atol=0)
        self.assertIsNone(network.state_branch.bias)

    def test_shape_single_output_map_and_limits(self):
        for limit in (1., None):
            config = resolve_mionet_config(self.config)
            config["problem"]["action_limit"] = limit
            network = CoupledMIONet(config).double().control
            with torch.no_grad():
                network.output_scale.fill_(2.7)
            inputs = self.inputs(network)
            reference, feedback = network.additive_components(*inputs)
            output = network(*inputs)
            self.assertEqual(output.shape, (3, 7))
            expected = torch.tanh(reference-feedback) if limit else 2.7*(reference-feedback)
            torch.testing.assert_close(output, expected)
            if limit:
                self.assertLessEqual(float(output.abs().max().detach()), limit)

    def test_closed_loop_cost_gradients_reach_both_paths(self):
        model = CoupledMIONet(self.config).double()
        plant = FeedbackPlant(model.problem, self.config["sensors"]).double()
        initial = torch.tensor(plant.numerical.initial_state()[None])
        windows = torch.tensor(reference_windows(model.problem, self.config["sensors"])[None])
        reference = torch.tensor(plant.numerical.reference_states[None])
        controls, states = plant.rollout(model.control, initial, windows)
        plant.costs(controls, states, reference).sum().backward()
        for module in (model.control.state_branch, model.control.reference_branch):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters()), 0.)
        head_grad = model.control.trunk[-1].weight.grad
        for grad in head_grad.chunk(2, dim=0):
            self.assertGreater(float(grad.abs().sum()), 0.)
        self.assertTrue(all(p.grad is None for p in model.costate.parameters()))

    def test_legacy_product_and_new_checkpoint_roundtrips(self):
        for mode in ("product", "additive"):
            config = resolve_mionet_config(self.config)
            if mode == "product":
                del config["mionet"]["control"]["architecture"]
            model = CoupledMIONet(config).double()
            with tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "mionet.pt"
                save_checkpoint(model, path, 1, {"mean_cost": 1., "mse": .1})
                operator = load_operator(path, "cpu")
                self.assertEqual(operator.model.control.architecture, mode)
                inputs = self.inputs(model.control)
                torch.testing.assert_close(operator.model.control(*inputs), model.control(*inputs), rtol=0, atol=0)
                for key, value in model.costate.state_dict().items():
                    torch.testing.assert_close(value, operator.model.costate.state_dict()[key], rtol=0, atol=0)
        config["mionet"]["control"]["architecture"] = "unknown"
        with self.assertRaises(ValueError):
            resolve_mionet_config(config)

    def test_train_replay_and_online_inference(self):
        config = resolve_mionet_config(self.config)
        self.assertEqual(config["feedback"]["replay_adjoint"], "reconstructed")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = generate_dataset(base_config(config), root / "data")
            operator, summary = train_operator(config, dataset, root / "train")
            self.assertEqual(operator.model.control.architecture, "additive")
            self.assertTrue(np.isfinite(summary["test"]["mean_cost"]))
            result = operator.rollout(operator.model.problem)
            self.assertEqual(result["U"].shape, (operator.model.problem.n_steps, operator.model.problem.n_elements))
            self.assertLess(result["max_dynamics_residual"], 1e-12)
            with torch.no_grad():
                initial = torch.tensor(operator.plant.numerical.initial_state()[None])
                windows = torch.tensor(reference_windows(operator.model.problem, config["sensors"])[None])
                actions, states = operator.plant.rollout(operator.model.control, initial, windows)
            # The numerical environment exposes float32 observations even for
            # a float64 actor; the differentiable plant keeps full precision.
            np.testing.assert_allclose(result["U"], actions[0].numpy(), atol=1e-7, rtol=1e-7)
            np.testing.assert_allclose(result["X"], states[0].numpy(), atol=1e-7, rtol=1e-7)
            import csv
            with (root / "train/loss_history.csv").open() as handle:
                self.assertGreater(sum(int(row["replay_updates"]) for row in csv.DictReader(handle)), 0)


if __name__ == "__main__":
    unittest.main()
