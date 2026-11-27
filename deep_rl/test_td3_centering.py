"""Check the centered actor through collection, Bellman and actor updates."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from ddpg_fun import ReplayBuffer
from eval_controler import controller, load_actor
from evaluate_td3_full import differentiable_rk4, stability
from td3_fun import TD3Agent, TD3Config
from train_td3 import ControlledVanDerPol, train_van_der_pol


def centered_config():
    return TD3Config(centered_actor=True, fixed_actor_bn=True, policy_noise=0.,
                     batch_size=4, replay_capacity=8)


def make_agent():
    return TD3Agent(2, [-4.], [4.], centered_config(), torch.device("cpu"))


class CenteringTest(unittest.TestCase):
    def test_linear_gain_limits_and_batch_independence(self):
        actor = make_agent().actor.double()
        with torch.no_grad():
            for layer in (actor.fc1, actor.fc2, actor.saida):
                layer.weight.zero_()
                layer.bias.fill_(1.)
                layer.weight[0, 0] = 1.
        actor.train()
        origin = torch.zeros(1, 2, dtype=torch.float64, requires_grad=True)
        u = actor(origin)
        self.assertEqual(u.item(), 0.)
        original_logits = actor.logits

        def rounded_logits(batch):
            logits = original_logits(batch)
            row_error = torch.arange(len(batch), dtype=logits.dtype)[:, None] * 1e-7
            return logits + row_error

        with patch.object(actor, "logits", side_effect=rounded_logits):
            u = actor(origin)
            self.assertEqual(u.item(), 0.)
        jac = torch.autograd.grad(u.sum(), origin)[0]
        expected = 4 / (1 + actor.norm_estado.eps) ** 1.5
        torch.testing.assert_close(jac, torch.tensor([[expected, 0.]], dtype=torch.float64))
        x = torch.tensor([[.01, 0.], [0., 0.], [100., 100.], [-100., 50.]], dtype=torch.float64)
        torch.testing.assert_close(actor(x)[:1], actor(x[:1]))
        self.assertEqual(actor(x)[1].item(), 0.)
        self.assertTrue(torch.all(actor(x).abs() <= 4))
        actor.zero_grad(set_to_none=True)
        actor(x[:1]).sum().backward()
        # The two h evaluations cancel the output bias even away from zero.
        torch.testing.assert_close(actor.saida.bias.grad, torch.zeros_like(actor.saida.bias))
        self.assertGreater(actor.saida.weight.grad.abs().sum().item(), 0.)

    def test_collection_update_and_checkpoint_share_policy(self):
        agent = make_agent()
        x = np.array([.4, -.2], dtype=np.float32)
        replay = ReplayBuffer(8, 2, 1, 42)
        for shift in (-.5, -.2, .2, .3):
            action = agent.act(x, noise=np.array([shift], dtype=np.float32))
            replay.adicionar(x, action, -.2, x * (1 + shift), False)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.pt"
            agent.save(path)
            restored = load_actor(path, 4., "cpu")
            self.assertAlmostEqual(agent.act(x).item(), controller(x, restored, -4., 4.), places=7)
            self.assertEqual(controller(np.zeros(2), restored, -4., 4.), 0.)
        calls = []
        def check_action(actor, args, output):
            states, = args
            with torch.no_grad():
                expected = actor.escala_acao * torch.tanh(actor.logits(states) -
                                                        actor.logits(torch.zeros_like(states)))
            torch.testing.assert_close(output, expected)
            calls.append(actor is agent.actor_target)

        hooks = [a.register_forward_hook(check_action) for a in (agent.actor, agent.actor_target)]
        try:
            agent.act(x)
            agent.update(replay)
            agent.update(replay)
        finally:
            for hook in hooks:
                hook.remove()
        self.assertEqual(calls, [False, True, True, False])
        self.assertEqual(agent.actor.norm_estado.num_batches_tracked.item(), 0)

    def test_rk4_linearization_with_zero_order_hold(self):
        actor = make_agent().actor
        with torch.no_grad():
            for layer in (actor.fc1, actor.fc2, actor.saida):
                layer.weight.zero_()
                layer.bias.fill_(1.)
            actor.fc1.weight[:2, :2].copy_(torch.eye(2))
            actor.fc2.weight[:2, :2].copy_(torch.eye(2))
            actor.saida.weight[0, :2] = -.5
        meta = {"dt": .01, "mu": 1.}
        row, differences = stability(actor.eval(), meta)
        self.assertEqual(row["classification"], "locally_stable")
        dt = meta["dt"]
        d = np.array([[0., 1.], [-1., 1.]])
        input_matrix = np.array([[0.], [1.]])
        gain = np.array([[row["du_dx1"], row["du_dx2"]]])
        # Taylor polynomial of order four for the linearized plant, holding u.
        step = np.eye(2)
        for order, factorial in enumerate((1, 2, 6, 24), start=1):
            step += (dt**order / factorial) * np.linalg.matrix_power(d, order - 1) @ (
                d + input_matrix @ gain)
        np.testing.assert_allclose(np.array(json.loads(row["jacobian"])), step, atol=1e-12)
        self.assertLess(differences[-1]["fd64_max_error"], 1e-8)
        plant = ControlledVanDerPol(dt=.01, mu=1.)
        x = np.array([.5, -.5], dtype=np.float32)
        plant.resetar(x)
        x_next, _ = plant.passo(.7)
        x64 = differentiable_rk4(torch.tensor(x, dtype=torch.float64),
                                 torch.tensor(.7, dtype=torch.float64), .01, 1.)
        np.testing.assert_allclose(x64.numpy(), x_next, rtol=1e-7, atol=1e-8)

    def test_replay_stores_saturated_plant_action(self):
        replay = ReplayBuffer(4, 2, 1, 10)
        actions = []
        original = ControlledVanDerPol.passo
        def step(plant, action):
            actions.append(action.copy())
            return original(plant, action)
        with (patch("train_td3.ReplayBuffer", return_value=replay),
              patch.object(ControlledVanDerPol, "passo", step),
              patch("train_td3.OrnsteinUhlenbeckNoise.amostrar",
                    return_value=np.array([100.], dtype=np.float32))):
            train_van_der_pol(1, 4, 10, torch.device("cpu"), config=centered_config(),
                              random_steps=0, exploration="ou")
        np.testing.assert_array_equal(np.stack(actions), replay.acoes[:4])
        np.testing.assert_array_equal(replay.acoes[:4, 0], [4., 4., 4., 4.])


if __name__ == "__main__":
    unittest.main()
