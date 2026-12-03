"""TD3 built on the existing DDPG classes in ddpg_fun.py.

The actor, first critic, action selection, optimizers, and Polyak updates are
reused from AgenteDDPG. A second independent Critico supplies the clipped
double-Q target. Actor state_dicts and checkpoint keys remain compatible with
eval_controler.load_actor(), including its use_target_actor option.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ddpg_fun import AgenteDDPG, ConfiguracaoDDPG, Critico, ReplayBuffer


def bellman_target(rewards, terminated, q1, q2, gamma):
    continuation = torch.where(terminated.bool(), 0.0, torch.minimum(q1, q2))
    return rewards + gamma * continuation


def gradient_norm(parameters):
    norms = [p.grad.detach().norm() for p in parameters if p.grad is not None]
    return float(torch.stack(norms).norm())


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
    origin_radius: float = 0.0
    noise_radius: float = 0.0
    fixed_actor_bn: bool = False
    centered_actor: bool = False
    odd_actor: bool = False
    fixed_critic_scales: bool = False

    def __post_init__(self) -> None:
        if self.centered_actor and self.odd_actor:
            raise ValueError("Centered and odd policies are mutually exclusive")
        if (self.centered_actor or self.odd_actor) and (not self.fixed_actor_bn or self.origin_radius):
            raise ValueError("Centering requires fixed actor BatchNorm and zero origin_radius")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        if not 0.0 < self.tau <= 1.0:
            raise ValueError("tau must be in (0, 1]")
        for name in ("actor_lr", "critic_lr"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("critic_weight_decay", "policy_noise", "noise_clip", "origin_radius", "noise_radius"):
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


class DeterministicAgent(AgenteDDPG):
    """Deterministic actor-critic training with shared network infrastructure.

    Use act(), update(), and save() from the new training script. The original
    Portuguese attributes remain available because they belong to AgenteDDPG.
    """

    twin_critics = True
    algorithm = "TD3"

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
        if (config.centered_actor or config.odd_actor) and not np.array_equal(low, -high):
            raise ValueError("Centering requires symmetric action limits and zero observation at equilibrium")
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
        for actor in (self.actor, self.actor_target):
            actor.origin_radius = config.origin_radius
            actor.centered_actor = config.centered_actor
            actor.odd_actor = config.odd_actor
            actor.fixed_actor_bn = config.fixed_actor_bn
            actor.train(actor.training)
        self.critic1 = self.critico
        self.critic1_target = self.critico_alvo
        self.actor_optimizer = self.otimizador_ator
        self.critic1_optimizer = self.otimizador_critico

        if self.twin_critics:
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

        if config.fixed_critic_scales:
            # Retain the linear layers and their initialization in both critics.
            critics = [self.critic1, self.critic1_target]
            if self.twin_critics:
                critics.extend((self.critic2, self.critic2_target))
            for critic in critics:
                critic.use_fixed_input_scales()
            self.critic1_optimizer = self.otimizador_critico = torch.optim.Adam(
                self.critic1.parameters(), lr=config.critic_lr, weight_decay=config.critic_weight_decay)
            if self.twin_critics:
                self.critic2_optimizer = torch.optim.Adam(
                    self.critic2.parameters(), lr=config.critic_lr, weight_decay=config.critic_weight_decay)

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

    def update(self, replay: ReplayBuffer, *, diagnostics: bool = False) -> Dict[str, float | bool | None]:
        """Update the critics, then the actor and targets on the configured schedule."""
        states, actions, rewards, next_states, dones = replay.amostrar(
            self.config.batch_size, self.device
        )
        self.total_updates += 1

        # 1. Compute the algorithm-specific Bellman target.
        with torch.no_grad():
            next_actions = self.actor_target(next_states)
            if self.twin_critics:
                noise = (
                    torch.randn_like(next_actions)
                    * self.config.policy_noise
                    * self._action_scale
                )
                noise_limit = self.config.noise_clip * self._action_scale
                noise = torch.clamp(noise, min=-noise_limit, max=noise_limit)
                if self.config.noise_radius:
                    noise *= (next_states[:, :2].norm(dim=1, keepdim=True)
                              / self.config.noise_radius).clamp(max=1.0)
                next_actions = torch.clamp(
                    next_actions + noise, min=self._action_low, max=self._action_high
                )
                target_q1 = self.critic1_target(next_states, next_actions)
                target_q2 = self.critic2_target(next_states, next_actions)
                target_q = bellman_target(rewards, dones, target_q1, target_q2, self.config.gamma)
            else:
                target = self.critic1_target(next_states, next_actions)
                target_q = rewards + self.config.gamma * torch.where(dones.bool(), 0.0, target)

        # 2. Fit the online critics to the Bellman target.
        self.critic1.train()
        self.critic1_optimizer.zero_grad(set_to_none=True)
        q1 = self.critic1(states, actions)
        critic1_loss = F.mse_loss(q1, target_q)
        critic_loss = critic1_loss
        critic2_loss = None
        q2 = None
        if self.twin_critics:
            self.critic2.train()
            self.critic2_optimizer.zero_grad(set_to_none=True)
            q2 = self.critic2(states, actions)
            critic2_loss = F.mse_loss(q2, target_q)
            critic_loss = critic1_loss + critic2_loss
        critic_loss.backward()
        details = {}
        if diagnostics:
            norm = states.detach().norm(dim=1).cpu().numpy()
            counts = np.histogram(norm, bins=[0, .001, .01, .1, .15, .5, 1., 2., 3., np.inf])[0]
            details = {**{f"replay_bin_{i}": int(n) for i, n in enumerate(counts)},
                "q1_abs_max": float(q1.detach().abs().max()),
                "target_abs_max": float(target_q.abs().max()),
                "td1_abs_mean": float((q1.detach() - target_q).abs().mean()),
                "critic1_grad_norm": gradient_norm(self.critic1.parameters()),
            }
            if q2 is not None:
                details.update(
                    q2_abs_max=float(q2.detach().abs().max()),
                    td2_abs_mean=float((q2.detach() - target_q).abs().mean()),
                    q_disagreement=float((q1.detach() - q2.detach()).abs().mean()),
                    critic2_grad_norm=gradient_norm(self.critic2.parameters()),
                )
        self.critic1_optimizer.step()
        if self.twin_critics:
            self.critic2_optimizer.step()

        # 3. Use the same cadence for the actor and target updates.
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
                if diagnostics:
                    details["actor_grad_norm"] = gradient_norm(self.actor.parameters())
                self.actor_optimizer.step()
            finally:
                self.critic1.requires_grad_(True)
                self.critic1.train()

            actor_loss_value = float(actor_loss.item())
            self.last_actor_loss = actor_loss_value
            # Reuse DDPG Polyak averaging, including its BatchNorm buffers.
            self._atualizar_suavemente(self.actor_target, self.actor)
            self._atualizar_suavemente(self.critic1_target, self.critic1)
            if self.twin_critics:
                self._atualizar_suavemente(self.critic2_target, self.critic2)

        return {
            **details,
            "critic_loss": float(critic_loss.item()),
            "critic1_loss": float(critic1_loss.item()),
            "critic2_loss": None if critic2_loss is None else float(critic2_loss.item()),
            "actor_loss": actor_loss_value,
            "actor_updated": actor_updated,
            "q1_mean": float(q1.detach().mean().item()),
            "q2_mean": None if q2 is None else float(q2.detach().mean().item()),
            "target_q_mean": float(target_q.mean().item()),
        }

    def load_initial_weights(self, path: str | Path) -> None:
        """Initialize online and target networks with fresh training state."""
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if saved.get('algorithm', '').upper() != self.algorithm:
            raise ValueError(f'O checkpoint de ajuste deve pertencer a {self.algorithm}')
        for name in ('centered_actor', 'odd_actor', 'origin_radius'):
            if saved['config'].get(name, False) != getattr(self.config, name):
                raise ValueError(f'Checkpoint incompatível com a configuração do ator: {name}')
        networks = {
            'ator': self.actor, 'ator_alvo': self.actor_target,
            'critico': self.critic1, 'critico_alvo': self.critic1_target,
        }
        if self.twin_critics:
            networks.update(critic2=self.critic2, critic2_target=self.critic2_target)
        if not networks.keys() <= saved.keys():
            raise ValueError('O ajuste requer os atores e críticos, online e alvo')
        for key in ('centro_acao', 'escala_acao'):
            if not torch.equal(saved['ator'][key], self.actor.state_dict()[key].cpu()):
                raise ValueError('Limites de ação incompatíveis com o checkpoint de ajuste')
        for key, model in networks.items():
            model.load_state_dict(saved[key], strict=True)

    def save(
        self, path: str | Path, metadata: Optional[dict] = None
    ) -> None:
        """Save the agent while keeping the evaluator's actor keys unchanged."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "algorithm": self.algorithm,
            "ator": self.actor.state_dict(),
            "ator_alvo": self.actor_target.state_dict(),
            "critico": self.critic1.state_dict(),
            "critico_alvo": self.critic1_target.state_dict(),
            "otimizador_ator": self.actor_optimizer.state_dict(),
            "otimizador_critico": self.critic1_optimizer.state_dict(),
            "configuracao": asdict(self.cfg),
            "config": asdict(self.config),
            "total_updates": self.total_updates,
            "last_actor_loss": self.last_actor_loss,
            "metadata": {} if metadata is None else metadata,
        }
        if self.twin_critics:
            checkpoint.update(critic2=self.critic2.state_dict(),
                              critic2_target=self.critic2_target.state_dict(),
                              critic2_optimizer=self.critic2_optimizer.state_dict())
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


class TD3Agent(DeterministicAgent):
    """Twin critics, target smoothing, and delayed policy updates."""


class MatchedDDPGAgent(DeterministicAgent):
    """Single critic and policy/target updates on every critic update."""

    twin_critics = False
    algorithm = "DDPG"

    def __init__(self, state_dim, action_low, action_high, config, device):
        config = replace(config, policy_delay=1, policy_noise=0., noise_clip=0., noise_radius=0.)
        super().__init__(state_dim, action_low, action_high, config, device)
