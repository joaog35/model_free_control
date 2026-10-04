"""TD3 built on the existing DDPG classes in ddpg_fun.py.

The actor, first critic, action selection, optimizers, and Polyak updates are
reused from AgenteDDPG. A second independent Critico supplies the clipped
double-Q target. Actor state_dicts and checkpoint keys remain compatible with
eval_controler.load_actor(), including its use_target_actor option.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ddpg_fun import AgenteDDPG, ConfiguracaoDDPG, Critico, ReplayBuffer


@dataclass(frozen=True)
class TD3Config:
    """DDPG hyperparameters plus the three TD3-specific settings.

    policy_noise and noise_clip are fractions of each action's half-range.
    For actions in [-4, 4], the defaults give a target noise standard deviation
    of 0.8 and clip that noise to [-2, 2]. This noise is used only in Bellman
    targets, independently of the exploration noise used to collect data.
    """

    gamma: float = 0.99
    tau: float = 1e-3
    actor_lr: float = 1e-4
    critic_lr: float = 1e-3
    critic_weight_decay: float = 1e-2
    batch_size: int = 64
    replay_capacity: int = 1_000_000
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    policy_delay: int = 2

    def __post_init__(self) -> None:
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        if not 0.0 < self.tau <= 1.0:
            raise ValueError("tau must be in (0, 1]")
        for name in ("actor_lr", "critic_lr"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("critic_weight_decay", "policy_noise", "noise_clip"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("batch_size", "replay_capacity", "policy_delay"):
            value = getattr(self, name)
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.batch_size < 2:
            raise ValueError("batch_size must be at least 2 for BatchNorm")
        if self.replay_capacity < self.batch_size:
            raise ValueError("replay_capacity must be at least batch_size")


class TD3Agent(AgenteDDPG):
    """Twin Delayed DDPG with the original DDPG actor architecture.

    Use act(), update(), and save() from the new training script. The original
    Portuguese attributes remain available because they belong to AgenteDDPG.
    """

    def __init__(
        self,
        state_dim: int,
        action_low: Sequence[float],
        action_high: Sequence[float],
        config: TD3Config,
        device: torch.device,
    ) -> None:
        low = np.atleast_1d(np.asarray(action_low, dtype=np.float32))
        high = np.atleast_1d(np.asarray(action_high, dtype=np.float32))
        if (
            low.ndim != 1
            or high.shape != low.shape
            or low.size == 0
            or not np.all(np.isfinite(low))
            or not np.all(np.isfinite(high))
            or not np.all(high > low)
        ):
            raise ValueError("Action bounds must be finite, ordered 1D arrays")
        if state_dim <= 0:
            raise ValueError("state_dim must be positive")

        # Map the English configuration onto the existing DDPG constructor.
        ddpg_config = ConfiguracaoDDPG(
            gamma=config.gamma,
            tau=config.tau,
            taxa_ator=config.actor_lr,
            taxa_critico=config.critic_lr,
            regularizacao_critico=config.critic_weight_decay,
            tamanho_lote=config.batch_size,
            capacidade_replay=config.replay_capacity,
        )
        super().__init__(state_dim, low, high, ddpg_config, device)

        self.config = config
        self.device = device
        self.action_low = self.acao_minima
        self.action_high = self.acao_maxima
        self.actor = self.ator
        self.actor_target = self.ator_alvo
        self.critic1 = self.critico
        self.critic1_target = self.critico_alvo
        self.actor_optimizer = self.otimizador_ator
        self.critic1_optimizer = self.otimizador_critico

        # Initialize Q2 independently; copying Q1 would give identical critics.
        self.critic2 = Critico(state_dim, low.size).to(device)
        self.critic2_target = copy.deepcopy(self.critic2).to(device)
        self.critic2_target.requires_grad_(False)
        self.critic2_target.eval()
        self.critic2_optimizer = torch.optim.Adam(
            self.critic2.parameters(),
            lr=config.critic_lr,
            weight_decay=config.critic_weight_decay,
        )

        self._action_low = torch.as_tensor(low, device=device)
        self._action_high = torch.as_tensor(high, device=device)
        self._action_scale = 0.5 * (self._action_high - self._action_low)
        self.total_updates = 0
        self.last_actor_loss: Optional[float] = None

    def act(
        self, state: np.ndarray, noise: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Reuse DDPG action selection, including BatchNorm eval mode and clipping."""
        return self.agir(state, ruido=noise)

    def update(self, replay: ReplayBuffer) -> Dict[str, float | bool | None]:
        """Update both critics; update the actor and targets every policy_delay calls."""
        states, actions, rewards, next_states, dones = replay.amostrar(
            self.config.batch_size, self.device
        )
        self.total_updates += 1

        # 1. Smooth the target policy and use the smaller target Q estimate.
        with torch.no_grad():
            next_actions = self.actor_target(next_states)
            noise = (
                torch.randn_like(next_actions)
                * self.config.policy_noise
                * self._action_scale
            )
            noise_limit = self.config.noise_clip * self._action_scale
            noise = torch.clamp(noise, min=-noise_limit, max=noise_limit)
            next_actions = torch.clamp(
                next_actions + noise, min=self._action_low, max=self._action_high
            )
            target_q1 = self.critic1_target(next_states, next_actions)
            target_q2 = self.critic2_target(next_states, next_actions)
            target_q = rewards + self.config.gamma * (1.0 - dones) * torch.minimum(
                target_q1, target_q2
            )

        # 2. Fit both independent critics to the same Bellman target.
        self.critic1.train()
        self.critic2.train()
        self.critic1_optimizer.zero_grad(set_to_none=True)
        self.critic2_optimizer.zero_grad(set_to_none=True)
        q1 = self.critic1(states, actions)
        q2 = self.critic2(states, actions)
        critic1_loss = F.mse_loss(q1, target_q)
        critic2_loss = F.mse_loss(q2, target_q)
        critic_loss = critic1_loss + critic2_loss
        critic_loss.backward()
        self.critic1_optimizer.step()
        self.critic2_optimizer.step()

        # 3. Delay the actor AND all target updates, counting critic updates.
        actor_updated = self.total_updates % self.config.policy_delay == 0
        actor_loss_value: Optional[float] = None
        if actor_updated:
            self.actor.train()
            self.critic1.requires_grad_(False)
            self.critic1.eval()
            try:
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss = -self.critic1(states, self.actor(states)).mean()
                actor_loss.backward()
                self.actor_optimizer.step()
            finally:
                self.critic1.requires_grad_(True)
                self.critic1.train()

            actor_loss_value = float(actor_loss.item())
            self.last_actor_loss = actor_loss_value
            # Reuse DDPG Polyak averaging, including its BatchNorm buffers.
            self._atualizar_suavemente(self.actor_target, self.actor)
            self._atualizar_suavemente(self.critic1_target, self.critic1)
            self._atualizar_suavemente(self.critic2_target, self.critic2)

        return {
            "critic_loss": float(critic_loss.item()),
            "critic1_loss": float(critic1_loss.item()),
            "critic2_loss": float(critic2_loss.item()),
            "actor_loss": actor_loss_value,
            "actor_updated": actor_updated,
            "q1_mean": float(q1.detach().mean().item()),
            "q2_mean": float(q2.detach().mean().item()),
            "target_q_mean": float(target_q.mean().item()),
        }

    def save(
        self, path: str | Path, metadata: Optional[dict] = None
    ) -> None:
        """Save both critics while keeping the evaluator's actor keys unchanged."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "algorithm": "TD3",
            "ator": self.actor.state_dict(),
            "ator_alvo": self.actor_target.state_dict(),
            "critico": self.critic1.state_dict(),
            "critico_alvo": self.critic1_target.state_dict(),
            "critic2": self.critic2.state_dict(),
            "critic2_target": self.critic2_target.state_dict(),
            "otimizador_ator": self.actor_optimizer.state_dict(),
            "otimizador_critico": self.critic1_optimizer.state_dict(),
            "critic2_optimizer": self.critic2_optimizer.state_dict(),
            "configuracao": asdict(self.cfg),
            "config": asdict(self.config),
            "total_updates": self.total_updates,
            "last_actor_loss": self.last_actor_loss,
            "metadata": {} if metadata is None else metadata,
        }
        torch.save(checkpoint, path)

    # Override inherited entry points so legacy code cannot accidentally use
    # the DDPG update or omit the second critic when saving a TD3 agent.
    def atualizar(self, replay: ReplayBuffer) -> Dict[str, float | bool | None]:
        metrics = self.update(replay)
        return {
            **metrics,
            "perda_critico": metrics["critic_loss"],
            "perda_ator": (
                float("nan") if self.last_actor_loss is None else self.last_actor_loss
            ),
            "q_medio": metrics["q1_mean"],
            "alvo_q_medio": metrics["target_q_mean"],
        }

    salvar = save
