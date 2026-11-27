"""Numerical checks for the feedback/adjoint coupling. Run: python -m unittest -v test_mionet"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from magnetic_diffusion_numeric import LinearMagneticModel, ProblemConfig, rollout_controls, solve_magnetic_ipopt, reference_profile
from operator_config import dataset_signature
from mionet_config import base_config, load_mionet_config, resolve_mionet_config
from mionet_model import CoupledMIONet, FeedbackPlant, reconstruct_costate, reference_windows
from magnetic_diffusion_mionet import critic_terms, policy_terms, save_checkpoint, load_operator


def small_config():
    config = load_mionet_config(Path(__file__).with_name("config_mionet_smoke.json"))
    config["training"]["dtype"] = "float64"
    config["problem"].update(gamma=0.93, forcing_amplitude=0.05, forcing_frequency=0.8)
    return resolve_mionet_config(config)


class AdjointAndFeedbackTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(19)

    def test_relative_discount_adjoint_matches_full_cost_gradient(self):
        for convention in ("sum", "integral"):
            with self.subTest(convention=convention):
                config = small_config()
                config["problem"]["cost_convention"] = convention
                p = ProblemConfig(**config["problem"])
                numerical = LinearMagneticModel(p)
                plant = FeedbackPlant(p, config["sensors"]).double()
                rng = np.random.default_rng(4)
                controls = rng.normal(0, .1, (p.n_steps, numerical.m))
                replay = rollout_controls(p, controls)
                labels = reconstruct_costate(replay["X"], numerical.reference_states, p, numerical)
                u = torch.tensor(controls[None], requires_grad=True, dtype=torch.float64)
                states = [torch.tensor(replay["X"][None, 0], dtype=torch.float64)]
                for k in range(p.n_steps):
                    states.append(plant.transition(states[-1], u[:, k], torch.tensor([k])))
                states = torch.stack(states, dim=1)
                reference = torch.tensor(numerical.reference_states[None])
                cost = plant.costs(u, states, reference).sum()
                self.assertAlmostEqual(float(cost.detach()), replay["J"], places=11)
                k0 = 4
                suffix_cost = plant.costs(u[:, k0:], states[:, k0:], reference, start=k0)
                relative_tail = (p.stage_multiplier * np.sum(p.gamma ** np.arange(p.n_steps-k0) * replay["stage_cost"][k0:]) +
                    p.gamma ** (p.n_steps-k0) * plant.terminal_multiplier *
                    numerical.state_cost(replay["X"][-1], p.n_steps))
                self.assertAlmostEqual(float(suffix_cost.detach()), relative_tail, places=11)
                cost.backward()
                weights = p.stage_multiplier * p.gamma ** np.arange(p.n_steps)
                expected = (2 * p.r / p.n_elements * weights[:, None] * controls +
                            p.gamma ** np.arange(1, p.n_steps + 1)[:, None] * (labels[1:] @ numerical.mass @ numerical.Bd))
                np.testing.assert_allclose(u.grad[0].numpy(), expected, rtol=2e-10, atol=2e-10)
                k, j, eps = 3, 2, 1e-5
                plus, minus = controls.copy(), controls.copy()
                plus[k, j] += eps
                minus[k, j] -= eps
                finite_difference = (rollout_controls(p, plus)["J"] - rollout_controls(p, minus)["J"]) / (2 * eps)
                self.assertAlmostEqual(expected[k, j], finite_difference, places=8)

    def test_reconstructed_replay_terminal_discount_and_fixed_target(self):
        for convention in ("sum", "integral"):
            config = small_config()
            config["problem"]["cost_convention"] = convention
            p = ProblemConfig(**config["problem"])
            plant = FeedbackPlant(p, config["sensors"]).double()
            model = CoupledMIONet(config).double()
            windows = torch.tensor(reference_windows(p, config["sensors"])[None])
            initial = torch.tensor(plant.numerical.initial_state()[None])
            controls, states = plant.rollout(model.control, initial, windows)
            reference = torch.tensor(plant.numerical.reference_states[None])
            targets = plant.reconstruct_replay_costate(states, reference)
            self.assertFalse(targets.requires_grad)
            expected = reconstruct_costate(states.detach().numpy(), reference.numpy(), p, plant.numerical)
            np.testing.assert_allclose(targets.numpy(), expected, atol=1e-11, rtol=1e-11)
            torch.testing.assert_close(targets[:, -1], plant.terminal_target(states[:, -1], reference[:, -1]))
            suffix = plant.reconstruct_replay_costate(states[:, 2:], reference[:, 2:])
            torch.testing.assert_close(suffix, targets[:, 2:])
            batch = dict(states=states[:, 0].detach(), steps=torch.tensor([0]), windows=windows[:, 0],
                         next_windows=windows[:, 1], references=reference[:, 0], target_p=None,
                         replay_target_p=targets[:, 0].clone().requires_grad_())
            terminal = dict(states=states[:, -1].detach(), steps=torch.tensor([p.n_steps]),
                            windows=windows[:, -1], references=reference[:, -1])
            terms = critic_terms(model, plant, batch, terminal)
            predicted = plant.field(model.costate, batch["states"], batch["windows"], batch["steps"], plant.x_state)
            torch.testing.assert_close(terms["adjoint_loss"], ((predicted-targets[:, 0])/model.costate.output_scale).square().mean())
            terms["adjoint_loss"].backward()
            self.assertIsNone(batch["replay_target_p"].grad)
            self.assertTrue(all(v.grad is None for v in model.control.parameters()))

    def test_bounded_ipopt_satisfies_projected_pontryagin(self):
        config = small_config()
        p = ProblemConfig(**config["problem"])
        numerical = LinearMagneticModel(p)
        solution = solve_magnetic_ipopt(p)
        labels = reconstruct_costate(solution["X"], numerical.reference_states, p, numerical)
        plant = FeedbackPlant(p, config["sensors"]).double()
        target = plant.projected_target(torch.tensor(labels[1:])).numpy()
        np.testing.assert_allclose(target, solution["U"], atol=3e-4, rtol=0)
        self.assertTrue(solution["success"])

    def test_closed_loop_replay_and_gradient_match_independent_simulation(self):
        config = small_config()
        p = ProblemConfig(**config["problem"])
        numerical = LinearMagneticModel(p)
        plant = FeedbackPlant(p, config["sensors"]).double()
        class Gain(nn.Module):
            def __init__(self):
                super().__init__()
                self.gain = nn.Parameter(torch.tensor(.3, dtype=torch.float64))
            def forward(self, state, reference, remaining, x):
                return self.gain * state.mean(-1)[:, None] * torch.sin(torch.pi * x[None] / p.length)
        network = Gain()
        initial = torch.tensor(numerical.initial_state()[None])
        windows = torch.tensor(reference_windows(p, config["sensors"])[None])
        reference = torch.tensor(numerical.reference_states[None])
        u, states = plant.rollout(network, initial, windows)
        cost = plant.costs(u, states, reference).sum()
        cost.backward()
        interpolation = plant.state_interpolation.numpy()
        def independent(gain):
            z, values = numerical.initial_state(), []
            for k in range(p.n_steps):
                action = gain * np.mean(interpolation @ z) * np.sin(np.pi * numerical.x_control / p.length)
                values.append(action)
                z = numerical.transition(z, action, k)
            return rollout_controls(p, np.array(values))
        result = independent(.3)
        np.testing.assert_allclose(states[0].detach().numpy(), result["X"], atol=1e-13)
        self.assertAlmostEqual(float(cost.detach()), result["J"], places=11)
        eps = 1e-5
        difference = (independent(.3 + eps)["J"] - independent(.3 - eps)["J"]) / (2 * eps)
        self.assertAlmostEqual(float(network.gain.grad), difference, places=8)
        self.assertFalse(np.allclose(u[0, 0].detach().numpy(), u[0, -1].detach().numpy()))

    def test_shifted_reference_window_and_terminal_sampling(self):
        config = small_config()
        p = ProblemConfig(**config["problem"])
        s = config["sensors"]
        windows = reference_windows(p, s).reshape(p.n_steps + 1, s["reference_times"], s["reference_points"])
        x = np.linspace(0, p.length, s["reference_points"])
        for k in (0, 3, p.n_steps):
            np.testing.assert_allclose(windows[k, 0], reference_profile(x, k * p.dt, p))
            np.testing.assert_allclose(windows[k, -1], reference_profile(x, p.T, p))
        np.testing.assert_allclose(windows[-1], np.repeat(windows[-1, :1], s["reference_times"], axis=0))

    def test_independent_gradients_and_correct_boundaries(self):
        config = small_config()
        model = CoupledMIONet(config).double()
        plant = FeedbackPlant(model.problem, config["sensors"]).double()
        p, n = model.problem, plant.numerical
        state = torch.tensor(n.initial_state()[None])
        windows = torch.tensor(reference_windows(p, config["sensors"]))
        batch = dict(states=state, steps=torch.tensor([0]), windows=windows[:1], next_windows=windows[1:2],
                     references=torch.tensor(n.reference_states[:1]), target_p=torch.zeros_like(state),
                     target_u=torch.zeros((1, n.m), dtype=torch.float64))
        terminal = dict(states=state, steps=torch.tensor([p.n_steps]), windows=windows[-1:],
                        references=torch.tensor(n.reference_states[-1:]))
        loss = policy_terms(model, plant, batch)["optimality_loss"]
        loss.backward()
        self.assertTrue(any(x.grad is not None for x in model.control.parameters()))
        self.assertTrue(all(x.grad is None for x in model.costate.parameters()))
        model.zero_grad(set_to_none=True)
        terms = critic_terms(model, plant, batch, terminal)
        sum(terms.values()).backward()
        self.assertTrue(all(x.grad is None for x in model.control.parameters()))
        self.assertTrue(any(x.grad is not None for x in model.costate.parameters()))
        self.assertFalse({id(x) for x in model.control.parameters()} & {id(x) for x in model.costate.parameters()})
        boundary = plant.field(model.costate, state, windows[:1], torch.tensor([0]), plant.x_boundary)
        np.testing.assert_array_equal(boundary.detach().numpy(), 0.)
        with torch.no_grad():
            model.control.bias.fill_(.3)
        control_boundary = plant.field(model.control, state, windows[:1], torch.tensor([0]), plant.x_boundary)
        self.assertTrue(bool(torch.all(control_boundary.abs() > .01)))

    def test_existing_dataset_signature_and_checkpoint_roundtrip(self):
        config = small_config()
        self.assertEqual(dataset_signature(config), dataset_signature(base_config(config)))
        config["feedback"]["replay_every_steps"] = 2
        self.assertEqual(dataset_signature(config), dataset_signature(base_config(config)))
        model = CoupledMIONet(config).double()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "mionet.pt"
            save_checkpoint(model, path, 4, {"mean_cost": 1., "mse": .1})
            operator = load_operator(path, "cpu")
            self.assertEqual(operator.checkpoint_info["best_epoch"], 4)
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, operator.model.state_dict()[key], atol=0, rtol=0)
            p = ProblemConfig(**config["problem"])
            result = operator.rollout(p)
            self.assertTrue(result["feedback"])
            self.assertLess(result["max_dynamics_residual"], 1e-12)
            with self.assertRaises(ValueError):
                operator.action(np.zeros(p.n_elements - 1), np.zeros((config["sensors"]["reference_times"],
                                config["sensors"]["reference_points"])), p.dt * 1.5)

    def test_json_accepts_pontryagin_only_actor_and_rejects_invalid_weights(self):
        config = small_config()
        config["loss"].update(control_weight=0., state_weight=0., cost_weight=0., cost_gap_weight=0.)
        config["costate"]["optimality_weight"] = 1.
        result = resolve_mionet_config(config)
        self.assertEqual(result["loss"]["control_weight"], 0.)
        config["loss"]["control_weight"] = False
        with self.assertRaises(ValueError):
            resolve_mionet_config(config)
        config = small_config()
        config["feedback"]["replay_adjoint"] = "invalid"
        with self.assertRaises(ValueError):
            resolve_mionet_config(config)
        config = small_config()
        config["mionet"]["control"]["latent_dim"] = 0
        with self.assertRaises(ValueError):
            resolve_mionet_config(config)


if __name__ == "__main__":
    unittest.main()
