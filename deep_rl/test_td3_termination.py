"""Regression tests for replay endpoints and TD3 continuation."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from td3_fun import bellman_target
from train_td3 import ControlledVanDerPol, ReplayBuffer, TD3Config, train_van_der_pol


class TerminationTest(unittest.TestCase):
    def test_normal_truncated_and_terminal_targets(self):
        r = torch.full((3, 1), -2.)
        done = torch.tensor([[0], [0], [1]])
        q1 = torch.tensor([[-4.], [-3.], [float("nan")]])
        q2 = torch.tensor([[-3.], [-4.], [-3.]])
        torch.testing.assert_close(bellman_target(r, done, q1, q2, .5),
                                   torch.tensor([[-4.], [-4.], [-2.]]))

    def test_replay_cutoff_keeps_plant_next_state(self):
        for mode, dim, terminal in (("infinite", 2, 0), ("finite", 3, 1),
                                   ("legacy_finite", 2, 1)):
            with self.subTest(mode=mode):
                replay = ReplayBuffer(4, dim, 1, 10)
                with patch("train_td3.ReplayBuffer", return_value=replay):
                    train_van_der_pol(2, 2, 10, torch.device("cpu"), horizon=mode,
                                      config=TD3Config(batch_size=2, replay_capacity=4))
                np.testing.assert_array_equal(replay.terminais[:, 0], [0, terminal, 0, terminal])
                plant = ControlledVanDerPol(dt=.01, mu=.15)
                plant.resetar(replay.estados[1, :2])
                next_state, reward = plant.passo(replay.acoes[1])
                np.testing.assert_array_equal(replay.proximos_estados[1, :2], next_state)
                self.assertAlmostEqual(replay.recompensas[1, 0], reward, places=6)
                self.assertFalse(np.array_equal(next_state, replay.estados[2, :2]))
                if dim == 3:
                    np.testing.assert_array_equal(replay.estados[:, 2], [1, .5, 1, .5])
                    np.testing.assert_array_equal(replay.proximos_estados[:, 2], [.5, 0, .5, 0])


if __name__ == "__main__":
    unittest.main()
