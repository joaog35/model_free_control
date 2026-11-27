import tempfile
import unittest
from pathlib import Path

import torch

from diagnose_td3_optimality import qnet
from eval_controler import load_actor
from td3_fun import TD3Agent, TD3Config


class OptimalityAblationTest(unittest.TestCase):
    def test_odd_actor_and_gradient_survive_reload(self):
        cfg = TD3Config(fixed_actor_bn=True, odd_actor=True)
        agent = TD3Agent(2, [-4], [4], cfg, torch.device("cpu"))
        x = torch.tensor([[0., 0.], [.2, -.4], [2., 3.]])
        u = agent.actor(x)
        torch.testing.assert_close(u, -agent.actor(-x))
        self.assertEqual(u[0].item(), 0.)
        self.assertTrue(torch.all(u.abs() <= 4))
        u[1].backward()
        self.assertGreater(agent.actor.saida.weight.grad.abs().sum().item(), 0.)
        torch.testing.assert_close(agent.actor.saida.bias.grad, torch.zeros(1))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "actor.pt"
            agent.save(path)
            torch.testing.assert_close(load_actor(path, 4, "cpu")(x), u)

    def test_fixed_inputs_are_unclipped_in_all_four_critics(self):
        cfg = TD3Config(fixed_critic_scales=True)
        agent = TD3Agent(2, [-4], [4], cfg, torch.device("cpu"))
        x, u = torch.tensor([[8., 5.]]), torch.tensor([[3.]])
        for critic in (agent.critic1, agent.critic2, agent.critic1_target, agent.critic2_target):
            self.assertFalse(any(isinstance(m, torch.nn.BatchNorm1d) for m in critic.modules()))
            all_inputs = []
            h = critic.fc_estado.register_forward_pre_hook(lambda _, args: all_inputs.append(args[0]))
            j = critic.fc_conjunta.register_forward_pre_hook(lambda _, args: all_inputs.append(args[0]))
            try:
                critic(x, u)
                torch.testing.assert_close(all_inputs[0], x / 2)
                torch.testing.assert_close(all_inputs[1][:, -1:], u / 4)
            finally:
                h.remove()
                j.remove()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "critic.pt"
            agent.save(path)
            c = torch.load(path, weights_only=True)
            torch.testing.assert_close(qnet(c, "critico")(x,u), agent.critic1(x,u))


if __name__ == "__main__":
    unittest.main()
