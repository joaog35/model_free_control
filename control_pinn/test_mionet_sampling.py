"""Tests for actor-only time sampling, EMA priorities and adaptive warmup."""

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from magnetic_diffusion_mionet import policy_terms, train_operator
from mionet_config import base_config, load_mionet_config, resolve_mionet_config
from mionet_model import CoupledMIONet, FeedbackPlant, reference_windows
from mionet_sampling import ControlTimeSampler
from operator_config import dataset_signature
from operator_data import generate_dataset


class ControlSamplerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.config = load_mionet_config("config_mionet_smoke_additive.json")
        self.config["control_sampling"]["mode"] = "adaptive"

    def sampler(self, steps=100):
        return ControlTimeSampler(self.config, [0, 2], 3, steps)

    def test_warmup_mixture_coverage_and_histograms(self):
        sampler = self.sampler()
        cases = np.zeros(50000, dtype=int)
        current = np.zeros_like(cases)
        for epoch in range(1, 6):
            sampler.begin_epoch()
            np.testing.assert_array_equal(sampler.sample(cases[:10], current[:10], epoch), current[:10])
        sampler.begin_epoch()
        steps = sampler.sample(cases, current, 6)
        ratios = sampler.components[-1] / len(cases)
        np.testing.assert_allclose(ratios, [0, .4, .4, .2], atol=.008)
        self.assertAlmostEqual(float(np.mean(steps < 10)), .46, delta=.008)
        self.assertGreater(int(sampler.histograms[-1][-1]), 0)
        self.assertEqual(int(sampler.case_histogram.sum()), len(cases)+50)
        self.assertEqual(int(sum(hist.sum() for hist in sampler.histograms)), len(cases)+50)
        self.assertTrue(np.all((steps >= 0) & (steps < 100)))

    def test_bin_size_correction_neutral_scores_and_case_specificity(self):
        self.config["control_sampling"]["bins"] = 3
        sampler = self.sampler(10)
        np.testing.assert_allclose(sampler.probabilities(0), [.3, .3, .4])
        sampler.update([0], [0], torch.tensor([9.], requires_grad=True))
        # Unobserved bins use the observed score mean, not zero.
        np.testing.assert_allclose(sampler.probabilities(0), [.3, .3, .4])
        sampler.update([2, 2, 2], [0, 4, 9], [1., 100., 1.])
        self.assertGreater(sampler.probabilities(2)[1], sampler.probabilities(0)[1])
        self.assertEqual(len(self.sampler(2).sizes), 2)
        with self.assertRaises(ValueError):
            sampler.update([1], [0], [1.])

    def test_ema_aggregates_duplicate_bins_without_order_bias(self):
        self.config["control_sampling"]["bins"] = 2
        a, b = self.sampler(), self.sampler()
        for sampler in (a, b):
            sampler.update([0], [0], [2.])
        a.update([0, 0, 2], [0, 1, 70], [4., 8., 9.])
        b.update([2, 0, 0], [70, 1, 0], [9., 8., 4.])
        np.testing.assert_array_equal(a.ema, b.ema)
        self.assertAlmostEqual(a.ema[0, 0], .9*2+.1*6)
        self.assertEqual(a.observations[0, 0], 3)

    def test_initial_only_and_current_modes(self):
        self.config["control_sampling"]["mode"] = "initial"
        sampler = self.sampler()
        sampler.begin_epoch()
        steps = sampler.sample(np.zeros(50000, int), np.zeros(50000, int), 1)
        self.assertEqual(sampler.components[-1][2], 0)
        self.assertAlmostEqual(float(np.mean(steps < 10)), .46, delta=.008)
        self.config["control_sampling"]["mode"] = "current"
        sampler = self.sampler()
        sampler.begin_epoch()
        original = np.array([0, 8, 99])
        np.testing.assert_array_equal(sampler.sample([0, 2, 0], original, 100), original)

    def test_priority_uses_supervised_forward_at_teacher_state_and_full_profile(self):
        torch.manual_seed(3)
        model = CoupledMIONet(self.config).double()
        plant = FeedbackPlant(model.problem, self.config["sensors"]).double()
        windows = torch.tensor(reference_windows(model.problem, self.config["sensors"]))
        n = plant.numerical
        batch = dict(states=torch.tensor(n.initial_state()[None]), windows=windows[:1],
                     next_windows=windows[1:2], steps=torch.tensor([0]), target_u=torch.ones(1, n.m, dtype=torch.float64))
        supervision = dict(states=batch["states"] * 2, windows=windows[2:3],
                           steps=torch.tensor([2]), target_u=torch.linspace(-.2, .3, n.m, dtype=torch.float64)[None])
        seen = []
        terms = policy_terms(model, plant, batch, positions=torch.tensor([0]),
                             supervision_batch=supervision, control_observer=seen.append)
        predicted = plant.field(model.control, supervision["states"], supervision["windows"], supervision["steps"])
        torch.testing.assert_close(seen[0], (predicted-supervision["target_u"]).square().mean(-1))
        self.assertFalse(seen[0].requires_grad)
        torch.testing.assert_close(terms["control_loss"], ((predicted[:, :1]-supervision["target_u"][:, :1])/model.control.output_scale).square().mean())
        original = policy_terms(model, plant, batch)
        torch.testing.assert_close(original["optimality_loss"], terms["optimality_loss"])

    def test_configuration_signature_and_invalid_options(self):
        config = resolve_mionet_config(self.config)
        self.assertEqual(dataset_signature(config), dataset_signature(base_config(config)))
        for key, value in (("mode", "bad"), ("bins", 33), ("warmup_epochs", -1),
                           ("epsilon", 0), ("ema_decay", 1), ("initial_weight", .8)):
            invalid = copy.deepcopy(config)
            invalid["control_sampling"][key] = value
            with self.assertRaises(ValueError):
                resolve_mionet_config(invalid)

    def test_smoke_reaches_adaptive_phase_and_selects_closed_loop_cost(self):
        config = resolve_mionet_config(self.config)
        config["training"].update(epochs=7, steps_per_epoch=3, validate_every=1)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = generate_dataset(base_config(config), root / "data")
            operator, summary = train_operator(config, dataset, root / "train")
            self.assertEqual(operator.model.control.architecture, "additive")
            self.assertEqual(summary["selection_metric"], "mean_cost")
            self.assertEqual(summary["control_sampling"]["adaptive_first_epoch"], 6)
            with np.load(root / "train/control_sampling.npz") as values:
                self.assertEqual(values["epoch_step_histogram"].shape, (7, operator.model.problem.n_steps))
                self.assertEqual(int(values["epoch_step_histogram"].sum()), 7*3*config["training"]["functions_per_batch"]*config["costate"]["adjoint_steps_per_batch"])
                self.assertEqual(int(values["epoch_component_counts"][:5, 2].sum()), 0)
                self.assertGreater(int(values["epoch_component_counts"][5:, 2].sum()), 0)
            self.assertIn("supervised_initial_control_rmse", summary["test"])
            self.assertTrue(np.isfinite(summary["test"]["closed_loop_remaining_control_rmse"]))


if __name__ == "__main__":
    unittest.main()
