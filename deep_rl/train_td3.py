"""Train TD3 using the original DDPG Van der Pol environment.

Place this file and td3_fun.py beside ddpg_fun.py and train_ddpg.py.
Example:
    python train_td3.py --episodes 500 --steps 500 --save td3_vdp.pt

eval_controler.py can load the resulting checkpoint unchanged: select
td3_vdp.pt as checkpoint_path and keep the same dt, mu, gamma, and action limit.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, Literal, Optional

import numpy as np
import torch

from ddpg_fun import (
    ReplayBuffer,
    RuidoOrnsteinUhlenbeck as OrnsteinUhlenbeckNoise,
    escolher_dispositivo as select_device,
)
from td3_fun import TD3Agent, TD3Config
from train_ddpg import VanDerPolControlado as ControlledVanDerPol


HorizonMode = Literal["finite", "infinite"]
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
) -> TD3Agent:
    """Preserve the DDPG data collection loop, reward, and terminal handling.

    A finite episode ends with done=True. An infinite-horizon collection block
    ends with done=False, preserving bootstrap across the numerical cutoff.
    As in the original DDPG script, the finite-horizon policy observes only
    (x1, x2), without a remaining-time input.

    OU exploration uses the original physical action units. Gaussian
    exploration_noise is a fraction of action_limit. If config is supplied,
    its gamma must agree with the gamma argument.
    """
    if episodes <= 0 or steps_per_episode <= 0:
        raise ValueError("episodes and steps_per_episode must be positive")
    if horizon not in ("finite", "infinite"):
        raise ValueError("horizon must be 'finite' or 'infinite'")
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

    config = TD3Config(gamma=gamma) if config is None else config
    if config.gamma != gamma:
        raise ValueError("config.gamma must match gamma")

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    environment = ControlledVanDerPol(dt=dt, mu=mu, seed=seed)
    agent = TD3Agent(
        state_dim=2,
        action_low=[-action_limit],
        action_high=[action_limit],
        config=config,
        device=device,
    )
    replay = ReplayBuffer(
        capacidade=config.replay_capacity,
        dimensao_estado=2,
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

    total_steps = 0
    latest_metrics: Dict[str, float | bool | None] = {}
    finite_horizon = horizon == "finite"
    print(
        f"Horizon: {horizon} | gamma={config.gamma:g} | "
        f"episode/block duration={steps_per_episode * dt:g} s | "
        f"exploration={exploration} | policy_delay={config.policy_delay}"
    )

    for episode in range(1, episodes + 1):
        state = environment.resetar()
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
                action = agent.act(state, noise=noise)

            next_state, reward = environment.passo(action)
            if not np.all(np.isfinite(next_state)) or not math.isfinite(reward):
                raise FloatingPointError(
                    f"Non-finite transition at episode {episode}, step {step + 1}"
                )
            done = finite_horizon and step + 1 == steps_per_episode
            replay.adicionar(state, action, reward, next_state, done)
            state = next_state
            episode_return += reward
            total_steps += 1

            if total_steps >= learning_starts and len(replay) >= config.batch_size:
                latest_metrics = agent.update(replay)

        if episode == 1 or episode % 10 == 0 or episode == episodes:
            losses = ""
            if latest_metrics:
                losses = (
                    f" | critic1_loss={latest_metrics['critic1_loss']:.4g}"
                    f" | critic2_loss={latest_metrics['critic2_loss']:.4g}"
                )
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
    parser.add_argument("--horizon", choices=("finite", "infinite"), default="infinite")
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
        },
    )
    print(f"Checkpoint saved: {args.save}")


if __name__ == "__main__":
    main()
