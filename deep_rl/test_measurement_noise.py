"""Regression checks for measurement-only perturbations and replay."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from measurement_noise_study import noise_bank, sampler
from pendulum_td3 import Pendulum, observe, train as train_pendulum
from train_td3 import ControlledVanDerPol, ReplayBuffer, TD3Config, train_van_der_pol


class MeasurementNoiseTest(unittest.TestCase):
    def test_replay_endpoint_is_reused_and_rewards_are_physical(self):
        replay = ReplayBuffer(4, 2, 1, 10)
        seen = []

        def measure(x):
            seen.append(x.copy())
            return x + np.float32(len(seen)/10)

        with patch("train_td3.ReplayBuffer", return_value=replay):
            train_van_der_pol(2, 2, 10, torch.device("cpu"),
                              config=TD3Config(batch_size=2, replay_capacity=4),
                              measure_state=measure)
        self.assertEqual(len(seen), 6)
        np.testing.assert_array_equal(replay.proximos_estados[[0, 2]], replay.estados[[1, 3]])
        np.testing.assert_array_equal(replay.terminais[:, 0], np.zeros(4))
        plant = ControlledVanDerPol(dt=.01, mu=.15)
        for i, true in enumerate([seen[0], seen[1], seen[3], seen[4]]):
            plant.resetar(true)
            next_true, reward = plant.passo(replay.acoes[i])
            next_i = (1, 2, 4, 5)[i]
            np.testing.assert_array_equal(next_true, seen[next_i])
            self.assertAlmostEqual(replay.recompensas[i, 0], reward, places=7)

    def test_pendulum_replay_preserves_measurements_and_true_dynamics(self):
        replay = ReplayBuffer(4, 3, 1, 10)
        plant = Pendulum(T=.04)
        truths = []

        def measure(theta, omega):
            truths.append((theta, omega))
            return observe(theta + .02 * len(truths), omega - .05 * len(truths))

        source = dict(config=dict(batch_size=2, replay_capacity=4),
                      metadata=dict(steps_per_episode=2, ou_sigma=.5, ou_theta=.15,
                                    random_steps=4, learning_starts=1000),
                      validation_interval=4)
        with tempfile.TemporaryDirectory() as tmp:
            with patch("pendulum_td3.PendulumReplay", return_value=replay):
                train_pendulum(Path(tmp)/"run", "cpu", 10, plant, source, 4,
                               observe_state=measure)
        self.assertEqual(len(truths), 6)
        np.testing.assert_array_equal(replay.proximos_estados[[0, 2]], replay.estados[[1, 3]])
        np.testing.assert_array_equal(replay.terminais[:, 0], np.zeros(4))
        for i, (start, end) in enumerate(((0, 1), (1, 2), (3, 4), (4, 5))):
            torque = float(replay.acoes[i, 0])
            np.testing.assert_array_equal(plant.rk4(*truths[start], torque), truths[end])
            self.assertAlmostEqual(replay.recompensas[i, 0],
                                   -plant.dt * sum(plant.stage(*truths[start], torque)), places=6)

    def test_periodic_encoding_occurs_after_angle_perturbation(self):
        measured = sampler("pendulum", 10, [.02, .05])
        again = sampler("pendulum", 10, [.02, .05])
        y = measured(1.4, -.7)
        np.testing.assert_array_equal(y, again(1.4, -.7))
        self.assertAlmostEqual(y[0]**2 + (y[1]+1.)**2, 1., places=6)
        self.assertFalse(np.array_equal(y, observe(1.4, -.7)))

    def test_evaluation_pairs_are_fixed_and_phase_seeds_are_distinct(self):
        args = ("vdp", "test", True, [.02, .02], 15, 4)
        seed, reps, bank = noise_bank(*args)
        np.testing.assert_array_equal(bank, noise_bank(*args)[2])
        other = noise_bank("vdp", "validation", True, [.02, .02], 15, 4)
        self.assertNotEqual(seed, other[0])
        self.assertEqual(bank.shape, (15, 4*reps, 2))
        self.assertFalse(np.array_equal(bank[:, 0], bank[:, 4]))


if __name__ == "__main__":
    unittest.main()
