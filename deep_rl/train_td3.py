"""Train TD3 using the original DDPG Van der Pol environment.

Place this file and td3_fun.py beside ddpg_fun.py and train_ddpg.py.
Example:
    python train_td3.py --episodes 500 --steps 500 --save td3_vdp.pt

eval_controler.py can load the resulting checkpoint unchanged: select
td3_vdp.pt as checkpoint_path and keep the same dt, mu, gamma, and action limit.
Finite-horizon checkpoints observe normalized remaining time and have zero
terminal cost. Infinite mode uses a stationary policy and collection truncation.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Callable, Dict, Literal, Optional

import numpy as np
import torch

from ddpg_fun import (
    ReplayBuffer,
    RuidoOrnsteinUhlenbeck as OrnsteinUhlenbeckNoise,
    escolher_dispositivo as select_device,
)
from td3_fun import DeterministicAgent, TD3Agent, TD3Config
from train_ddpg import VanDerPolControlado as ControlledVanDerPol


HorizonMode = Literal["finite", "infinite", "legacy_finite"]
ExplorationMode = Literal["ou", "gaussian"]


def train_van_der_pol(
    episodes: int,
    steps_per_episode: int,
    seed: int,
    device: torch.device,
    horizon: HorizonMode = "infinite",
    gamma: float = 0.99,
    dt: float = 0.01,
    mu: float = 0.15,
    config: Optional[TD3Config] = None,
    action_limit: float = 4.0,
    random_steps: int = 1_000,
    learning_starts: int = 1_000,
    exploration: ExplorationMode = "gaussian",
    exploration_noise: float = 0.1,
    ou_sigma: float = 0.5,
    ou_theta: float = 0.15,
    near_fraction: float = 0.0,
    exploration_end: float = 1.0,
    reward_scale: float = 1.0,
    radial_near: bool = False,
    on_visit=None,
    on_progress: Optional[Callable[[DeterministicAgent, int, Dict[str, float | bool | None]], None]] = None,
    agent_factory=TD3Agent,
    measure_state=None,
) -> DeterministicAgent:
    """Train with collection truncation or a time-aware finite horizon.

    The legacy finite mode is available for historical reproduction.
    """
    if episodes <= 0 or steps_per_episode <= 0:
        raise ValueError("episodes and steps_per_episode must be positive")
    if horizon not in ("finite", "infinite", "legacy_finite"):
        raise ValueError("unknown horizon mode")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    if not math.isfinite(dt) or dt <= 0.0 or not math.isfinite(mu):
        raise ValueError("dt must be finite and positive; mu must be finite")
    if not math.isfinite(action_limit) or action_limit <= 0.0:
        raise ValueError("action_limit must be finite and positive")
    if random_steps < 0 or learning_starts < 0:
        raise ValueError("random_steps and learning_starts must be nonnegative")
    if exploration not in ("ou", "gaussian"):
        raise ValueError("exploration must be 'ou' or 'gaussian'")
    if not math.isfinite(exploration_noise) or exploration_noise < 0.0:
        raise ValueError("exploration_noise must be finite and nonnegative")
    if not math.isfinite(ou_sigma) or ou_sigma < 0.0:
        raise ValueError("ou_sigma must be finite and nonnegative")
    if not math.isfinite(ou_theta) or ou_theta <= 0.0:
        raise ValueError("ou_theta must be finite and positive")

    if not 0 <= near_fraction <= 1 or not 0 <= exploration_end <= 1:
        raise ValueError("near_fraction and exploration_end must lie in [0, 1]")

    if not math.isfinite(reward_scale) or reward_scale <= 0:
        raise ValueError("reward_scale must be finite and positive")

    config = TD3Config(gamma=gamma) if config is None else config
    if config.gamma != gamma:
        raise ValueError("config.gamma must match gamma")

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    environment = ControlledVanDerPol(dt=dt, mu=mu, seed=seed)
    state_dim = 3 if horizon == "finite" else 2

    def observe(state, elapsed_steps):
        if measure_state is not None:
            state = measure_state(state)
        if horizon == "finite":
            return np.append(state, np.float32(1 - elapsed_steps / steps_per_episode))
        return state

    agent = agent_factory(
        state_dim=state_dim,
        action_low=[-action_limit],
        action_high=[action_limit],
        config=config,
        device=device,
    )
    config = agent.config
    replay = ReplayBuffer(
        capacidade=config.replay_capacity,
        dimensao_estado=state_dim,
        dimensao_acao=1,
        seed=seed,
    )
    ou_noise = OrnsteinUhlenbeckNoise(
        dimensao=1,
        seed=seed + 1,
        theta=ou_theta,
        sigma=ou_sigma,
        dt=1.0,
    )
    rng = np.random.default_rng(seed + 2)

    reset_rng = np.random.default_rng(seed + 3)
    radial_episodes = (set(reset_rng.choice(episodes, round(near_fraction * episodes), replace=False) + 1)
                       if radial_near and near_fraction else set())
    budget = episodes * steps_per_episode
    total_steps = 0
    latest_metrics: Dict[str, float | bool | None] = {}
    print(
        f"Horizon: {horizon} | gamma={config.gamma:g} | "
        f"episode/block duration={steps_per_episode * dt:g} s | "
        f"exploration={exploration} | policy_delay={config.policy_delay}"
    )

    for episode in range(1, episodes + 1):
        initial = None
        sample_near = episode in radial_episodes if radial_near else (
            near_fraction and reset_rng.random() < near_fraction)
        if sample_near:
            if radial_near:
                angle = reset_rng.uniform(0, 2 * np.pi)
                radius = np.exp(reset_rng.uniform(np.log(.001), np.log(.15)))
                initial = radius * np.array([np.cos(angle), np.sin(angle)])
            else:
                initial = reset_rng.uniform(-0.15, 0.15, size=2)
        state = observe(environment.resetar(initial), 0)
        ou_noise.resetar()
        episode_return = 0.0

        for step in range(steps_per_episode):
            if total_steps < random_steps:
                action = rng.uniform(agent.action_low, agent.action_high).astype(
                    np.float32
                )
            else:
                noise = (
                    ou_noise.amostrar()
                    if exploration == "ou"
                    else rng.normal(
                        0.0, exploration_noise * action_limit, size=1
                    ).astype(np.float32)
                )
                if exploration_end != 1.0:
                    progress = (total_steps - random_steps) / max(1, budget - random_steps - 1)
                    noise *= 1.0 + progress * (exploration_end - 1.0)
                action = agent.act(state, noise=noise)

            if on_visit is not None:
                on_visit(state, step == 0, initial is not None)
            next_state, reward = environment.passo(action)
            if not np.all(np.isfinite(next_state)) or not math.isfinite(reward):
                raise FloatingPointError(
                    f"Non-finite transition at episode {episode}, step {step + 1}"
                )
            terminated = step + 1 == steps_per_episode and horizon != "infinite"
            # At the collection cutoff, keep the plant state before reset.
            next_state = observe(next_state, step + 1)
            replay.adicionar(state, action, reward_scale * reward, next_state, terminated)
            state = next_state
            episode_return += reward
            total_steps += 1

            if total_steps >= learning_starts and len(replay) >= config.batch_size:
                detailed = on_progress is not None and total_steps % 1000 == (max(learning_starts, config.batch_size) - 1 + config.policy_delay) % 1000
                latest_metrics = agent.update(replay, diagnostics=detailed)

            if on_progress is not None:
                on_progress(agent, total_steps, latest_metrics)

        if episode == 1 or episode % 10 == 0 or episode == episodes:
            losses = ""
            if latest_metrics:
                losses = f" | critic1_loss={latest_metrics['critic1_loss']:.4g}"
                if latest_metrics["critic2_loss"] is not None:
                    losses += f" | critic2_loss={latest_metrics['critic2_loss']:.4g}"
                if agent.last_actor_loss is not None:
                    losses += f" | actor_loss(last)={agent.last_actor_loss:.4g}"
            print(
                f"Episode {episode:4d} | return={episode_return:9.3f}"
                f" | steps={total_steps} | updates={agent.total_updates}{losses}"
            )

    return agent


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train TD3 on the existing finite/infinite-horizon Van der Pol setup."
    )
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--horizon", choices=("finite", "infinite", "legacy_finite"), default="infinite")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--mu", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--save", type=Path, default=Path("td3_vdp.pt"))
    parser.add_argument("--action-limit", type=float, default=4.0)

    defaults = TD3Config()
    parser.add_argument("--tau", type=float, default=defaults.tau)
    parser.add_argument("--actor-lr", type=float, default=defaults.actor_lr)
    parser.add_argument("--critic-lr", type=float, default=defaults.critic_lr)
    parser.add_argument(
        "--critic-weight-decay", type=float, default=defaults.critic_weight_decay
    )
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--replay-capacity", type=int, default=defaults.replay_capacity)
    parser.add_argument("--policy-delay", type=int, default=defaults.policy_delay)
    parser.add_argument(
        "--policy-noise",
        type=float,
        default=defaults.policy_noise,
        help="Target smoothing noise standard deviation as a fraction of action_limit.",
    )
    parser.add_argument(
        "--noise-clip",
        type=float,
        default=defaults.noise_clip,
        help="Target noise clipping threshold as a fraction of action_limit.",
    )
    parser.add_argument("--random-steps", type=int, default=1_000)
    parser.add_argument("--learning-starts", type=int, default=1_000)
    parser.add_argument(
        "--exploration", choices=("ou", "gaussian"), default="ou"
    )
    parser.add_argument(
        "--exploration-noise",
        type=float,
        default=0.1,
        help="Gaussian exploration standard deviation as a fraction of action_limit.",
    )
    parser.add_argument("--ou-sigma", type=float, default=0.5)
    parser.add_argument("--ou-theta", type=float, default=0.15)
    parser.add_argument("--near-fraction", type=float, default=0.0)
    parser.add_argument("--exploration-end", type=float, default=1.0)
    parser.add_argument("--origin-radius", type=float, default=0.0)
    parser.add_argument("--noise-radius", type=float, default=0.0)
    parser.add_argument("--reward-scale", type=float, default=1.0)
    args = parser.parse_args()

    config = TD3Config(
        gamma=args.gamma,
        tau=args.tau,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        critic_weight_decay=args.critic_weight_decay,
        batch_size=args.batch_size,
        replay_capacity=args.replay_capacity,
        policy_noise=args.policy_noise,
        noise_clip=args.noise_clip,
        policy_delay=args.policy_delay,
        origin_radius=args.origin_radius,
        noise_radius=args.noise_radius,
    )
    device = select_device(args.device)
    print(f"Device: {device}")
    agent = train_van_der_pol(
        episodes=args.episodes,
        steps_per_episode=args.steps,
        seed=args.seed,
        device=device,
        horizon=args.horizon,
        gamma=args.gamma,
        dt=args.dt,
        mu=args.mu,
        config=config,
        action_limit=args.action_limit,
        random_steps=args.random_steps,
        learning_starts=args.learning_starts,
        exploration=args.exploration,
        exploration_noise=args.exploration_noise,
        ou_sigma=args.ou_sigma,
        ou_theta=args.ou_theta,
        near_fraction=args.near_fraction,
        exploration_end=args.exploration_end,
        reward_scale=args.reward_scale,
    )
    agent.save(
        args.save,
        metadata={
            "dt": args.dt,
            "mu": args.mu,
            "gamma": args.gamma,
            "horizon": args.horizon,
            "action_limit": args.action_limit,
            "episodes": args.episodes,
            "steps_per_episode": args.steps,
            "seed": args.seed,
            "random_steps": args.random_steps,
            "learning_starts": args.learning_starts,
            "exploration": args.exploration,
            "exploration_noise": args.exploration_noise,
            "ou_sigma": args.ou_sigma,
            "ou_theta": args.ou_theta,
            "near_fraction": args.near_fraction,
            "exploration_end": args.exploration_end,
            "reward_scale": args.reward_scale,
        },
    )
    print(f"Checkpoint saved: {args.save}")


if __name__ == "__main__":
    main()
