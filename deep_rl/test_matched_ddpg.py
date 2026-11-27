"""Regression tests for transferring TD3 infrastructure to single-critic DDPG."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from ddpg_fun import ReplayBuffer
from td3_fun import MatchedDDPGAgent, TD3Agent, TD3Config


class MatchedDDPGTest(unittest.TestCase):
    def test_shared_initialization_and_update_schedule(self):
        config = TD3Config(gamma=1., batch_size=4, policy_delay=2, policy_noise=.2,
                           fixed_critic_scales=True, fixed_actor_bn=True, centered_actor=True)
        cpu = torch.device("cpu")
        torch.manual_seed(12)
        td3 = TD3Agent(3, [-2.], [2.], config, cpu)
        torch.manual_seed(12)
        ddpg = MatchedDDPGAgent(3, [-2.], [2.], config, cpu)
        for parent, child in ((td3.actor, ddpg.actor), (td3.critic1, ddpg.critic1)):
            for key, value in parent.state_dict().items():
                torch.testing.assert_close(value, child.state_dict()[key], rtol=0., atol=0.)
        self.assertFalse(hasattr(ddpg, "critic2"))
        self.assertEqual(float(ddpg.actor(torch.zeros(1, 3)).detach()), 0.)
        replay = ReplayBuffer(8, 3, 1, seed=12)
        for i in range(8):
            state = np.full(3, i / 8, dtype=np.float32)
            replay.adicionar(state, np.array([.5], dtype=np.float32), -.2, state + .01, i % 2)
        self.assertFalse(td3.update(replay)["actor_updated"])
        self.assertTrue(ddpg.update(replay)["actor_updated"])
        self.assertTrue(td3.update(replay)["actor_updated"])
        self.assertTrue(ddpg.update(replay)["actor_updated"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ddpg.pt"
            ddpg.save(path)
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.assertEqual(checkpoint["algorithm"], "DDPG")
        self.assertEqual(checkpoint["total_updates"], 2)
        self.assertNotIn("critic2", checkpoint)

    def test_bellman_target_bootstraps_only_the_nonterminal_samples(self):
        config = TD3Config(gamma=.5, batch_size=2, policy_noise=.5)
        agent = MatchedDDPGAgent(2, [-4.], [4.], config, torch.device("cpu"))
        observations = torch.zeros(2, 2)
        action = torch.zeros(2, 1)
        reward = torch.tensor([[-1.], [-2.]])
        done = torch.tensor([[0.], [1.]])

        class Batch:
            def amostrar(self, size, device):
                return observations, action, reward, observations, done

        class Target(torch.nn.Module):
            def forward(self, state, control):
                torch.testing.assert_close(control, agent.actor_target(state))
                return torch.full_like(control, 6.)

        # Check Bellman values before Polyak, whose target topology in real
        # training is exercised by the shared-initialization test.
        agent.critic1_target = Target()
        value = agent.update(Batch())["target_q_mean"]
        self.assertEqual(value, 0.)  # (-1 + .5*6 - 2) / 2


if __name__ == "__main__":
    unittest.main()
