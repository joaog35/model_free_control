"""Regression checks for the periodic pendulum replay transformations."""
import unittest

import numpy as np
import torch

from ddpg_fun import Ator
from pendulum_td3 import Pendulum, PendulumReplay, observe


class SymmetryTest(unittest.TestCase):
    def test_reflected_transition_and_periodicity(self):
        plant = Pendulum()
        rng = np.random.default_rng(241)
        q, v, u = rng.uniform([-10, -8, -2], [10, 8, 2], (4096, 3)).T
        np.testing.assert_allclose(plant.rk4(-q, -v, -u), -np.asarray(plant.rk4(q, v, u)),
                                   rtol=0, atol=1e-14)
        np.testing.assert_allclose(plant.stage(-q, -v, -u), plant.stage(q, v, u), rtol=0, atol=1e-14)
        np.testing.assert_array_equal(observe(-q, -v), observe(q, v)*[-1, 1, -1])
        np.testing.assert_allclose(observe(q+2*np.pi, v), observe(q, v), atol=1e-7)

    def test_replay_preserves_reward_and_bootstrap(self):
        original, reflected = (PendulumReplay(64, 17, p) for p in (0., 1.))
        for k in range(64):
            for replay in (original, reflected):
                replay.adicionar(observe(.1*k, .1), np.array([2.]), -.05,
                                  observe(.1*k+.005, .2), k == 63)
        a = original.amostrar(64, torch.device("cpu"))
        b = reflected.amostrar(64, torch.device("cpu"))
        direction = torch.tensor([-1., 1., -1.])
        for expected, actual in zip((a[0]*direction, -a[1], a[2], a[3]*direction, a[4]), b):
            torch.testing.assert_close(expected, actual, atol=0, rtol=0)

    def test_odd_uses_even_cosine(self):
        actor = Ator(3, [-2.], [2.]).eval()
        actor.odd_actor = True
        actor.reflection_sign = torch.tensor([-1., 1., -1.])
        x = torch.tensor(observe(np.array([.2, 1.7]), np.array([-1.2, .4])))
        torch.testing.assert_close(actor(x), -actor(x*actor.reflection_sign), atol=1e-7, rtol=0)


if __name__ == "__main__":
    unittest.main()
