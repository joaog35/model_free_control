"""Structural and end-to-end checks for the feedback operator."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from magnetic_diffusion_feedback import (FeedbackDeepONet, Teacher, examples,
                                         load_checkpoint, rollout, train, mse_statistics,
                                         statistics_loss, network_action, trunk_coefficients)
from magnetic_diffusion_numeric import ProblemConfig, rollout_controls


class FeedbackTests(unittest.TestCase):
    def test_affine_branch_and_effective_map(self):
        teacher = Teacher(ProblemConfig(n_elements=5, T=.04, dt=.01,
                                       action_limit=None, terminal_weight=.02))
        p = teacher.plant
        net = FeedbackDeepONet(p).double()
        a, b = torch.randn(2, p.n, dtype=torch.float64)
        t = torch.tensor([.02], dtype=torch.float64)
        zero = torch.zeros(1, p.n, dtype=torch.float64)
        residual = net((a+b)[None], t)-net(a[None],t)-net(b[None],t)+net(zero,t)
        self.assertLess(residual.abs().max().item(), 1e-12)
        result = rollout(teacher, p.initial_state())
        replay = rollout_controls(p.config, result['U'])
        np.testing.assert_allclose(result['X'], replay['X'], atol=1e-12)
        np.testing.assert_allclose(result['J'], replay['J'], atol=1e-12)
        data = examples(teacher, [p.initial_state()], np.random.default_rng(3), 1, .03)
        self.assertEqual(len(data[0]), 2*p.config.n_steps)
        for z,t,u in zip(*data):
            np.testing.assert_allclose(u, teacher.action(z, round(t/p.config.dt)))
        stats = mse_statistics(data, p, torch.device('cpu'), torch.float64)
        z, t, u = [torch.tensor(a, dtype=torch.float64) for a in data]
        direct = (net(z, t)-u).square().mean()
        grouped = statistics_loss(net, stats, torch.arange(p.config.n_steps), p)
        torch.testing.assert_close(grouped, direct, atol=1e-12, rtol=1e-12)
        direct_gradient = torch.autograd.grad(direct, tuple(net.parameters()))
        grouped_gradient = torch.autograd.grad(grouped, tuple(net.parameters()))
        for a, b in zip(direct_gradient, grouped_gradient):
            torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)
        cached = trunk_coefficients(net, p)
        np.testing.assert_allclose(cached[2] @ np.r_[1., p.initial_state()],
                                   network_action(net, p.initial_state(), 2, p), atol=1e-12)

    def test_cpu_training_dagger_and_reload(self):
        c = json.loads(Path('config_deeponet_feedback.json').read_text())
        c['training'].update(device='cpu', epochs=2)
        c['dagger'].update(rounds=1, epochs=2)
        c['dataset'].update(train_cases=2, validation_cases=1, test_cases=1)
        with tempfile.TemporaryDirectory() as directory:
            train(c, directory)
            root = Path(directory)
            log = json.loads((root/'training_metrics.json').read_text())
            self.assertEqual(log['aggregation'], [dict(round=1,before=32,collected=16,after=48)])
            net, teacher, restored = load_checkpoint(root/'best.pt', 'cpu')
            self.assertEqual(restored['problem'], c['problem'])
            self.assertEqual(net.T, c['problem']['T'])
            result = rollout(teacher, teacher.plant.initial_state(), net)
            self.assertTrue(np.isfinite(result['J']))
            self.assertTrue((root/'evaluation/disturbance.png').exists())


if __name__ == '__main__':
    unittest.main()
