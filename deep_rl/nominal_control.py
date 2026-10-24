"""LQR nominal + correcao TD3 para o Van der Pol controlado.

Reutiliza Ator/ReplayBuffer de ddpg_fun.py, TD3Agent/TD3Config de td3_fun.py
e a planta RK4 de train_ddpg.py. Nao modifica esses arquivos.

    python nominal_td3_vdp.py --episodes 500 --steps 500
    python nominal_td3_vdp.py --mode evaluate --out results_nominal_td3

O ator e os criticos do TD3 trabalham em coordenadas de CORRECAO, nao de
controle total. O checkpoint deve ser composto com o LQR por
load_nominal_actor() antes de ser usado em eval_controler.run_vdp().
"""

from __future__ import annotations

import argparse
import copy
import csv
import inspect
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from scipy.linalg import expm, solve_continuous_are
from torch import nn

from ddpg_fun import Ator, ReplayBuffer, escolher_dispositivo
from td3_fun import TD3Agent, TD3Config
from train_ddpg import VanDerPolControlado


POLICY_TYPE = "lqr_plus_origin_preserving_td3_residual_v1"


@dataclass(frozen=True)
class ExperimentConfig:
    gamma: float = .99  # Padrao do experimento; pode ser sobrescrito por --gamma.
    dt: float = 0.01
    mu: float = 0.15
    q1: float = 2.0
    q2: float = 2.0
    r: float = 1.0
    action_limit: float = 4.0
    residual_limit: float = 2.0
    origin_radius: float = 0.5
    initial_bound: float = 2.0
    seed: int = 10
    episodes: int = 500
    steps: int = 500
    warmup_steps: int = 1000
    learning_starts: int = 1000
    exploration_noise: float = 0.1
    eval_every: int = 20
    eval_time: float = 10.0
    validation_states: int = 8
    test_states: int = 16

    def __post_init__(self) -> None:
        if not math.isfinite(self.gamma) or not 0.0 < self.gamma <= 1.0:
            raise ValueError("gamma deve estar em (0, 1]")
        for name in (
            "dt", "q1", "q2", "r", "action_limit", "residual_limit",
            "origin_radius", "initial_bound", "eval_time",
        ):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} deve ser finito e positivo")
        if not math.isfinite(self.mu):
            raise ValueError("mu deve ser finito")
        for name in ("episodes", "steps", "eval_every", "validation_states", "test_states"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) <= 0:
                raise ValueError(f"{name} deve ser um inteiro positivo")
        for name in ("warmup_steps", "learning_starts", "seed"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 0:
                raise ValueError(f"{name} deve ser um inteiro nao negativo")
        if not math.isfinite(self.exploration_noise) or self.exploration_noise < 0:
            raise ValueError("exploration_noise deve ser finito e nao negativo")
        steps = round(self.eval_time / self.dt)
        if steps < 1 or not np.isclose(steps * self.dt, self.eval_time):
            raise ValueError("eval_time deve ser um multiplo positivo de dt")


def solve_nominal_lqr(
    mu: float = 0.15, q: Sequence[float] = (2.0, 2.0), r: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """CARE nao descontada: A'P + PA - PBR^-1B'P + Q = 0.

    O termo desconhecido -mu*x1**2*x2 nao participa da sintese do LQR.
    Retorna A, B, P e K, com u_nominal = -K @ x.
    """
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (2,) or not np.all(np.isfinite(q)) or np.any(q <= 0):
        raise ValueError("q deve conter dois pesos positivos")
    if not math.isfinite(mu) or not math.isfinite(r) or r <= 0:
        raise ValueError("mu deve ser finito e r deve ser positivo")
    A = np.array([[0.0, 1.0], [-1.0, mu]], dtype=np.float64)
    B = np.array([[0.0], [1.0]], dtype=np.float64)
    P = solve_continuous_are(A, B, np.diag(q), np.array([[r]]))
    K = (B.T @ P) / r
    if np.max(np.real(np.linalg.eigvals(A - B @ K))) >= 0:
        raise RuntimeError("A solucao da CARE nao estabiliza o modelo linear")
    return A, B, P, K


class InfiniteHorizonReplay(ReplayBuffer):
    """Compatibilidade com replay antigo (4 tensores) e novo (5 tensores).

    Fim de bloco e apenas truncagem: nenhuma transicao e terminal.
    O estado do reset nunca e usado como proximo estado da ultima transicao.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        try:
            inspect.signature(super().adicionar).bind(None, None, None, None, False)
            self._accepts_done = True
        except TypeError:
            self._accepts_done = False

    def adicionar(self, estado, acao, recompensa, proximo_estado, done=False) -> None:
        if done:
            raise ValueError("Este teste usa horizonte infinito, com done=False")
        if self._accepts_done:
            super().adicionar(estado, acao, recompensa, proximo_estado, False)
        else:
            super().adicionar(estado, acao, recompensa, proximo_estado)

    def amostrar(self, tamanho_lote, dispositivo):
        batch = super().amostrar(tamanho_lote, dispositivo)
        if len(batch) == 4:
            return (*batch, torch.zeros_like(batch[2]))
        if len(batch) != 5:
            raise ValueError("ReplayBuffer.amostrar deve retornar 4 ou 5 tensores")
        return batch


class OriginResidualActor(Ator):
    """Mesma arquitetura/mesmas chaves do Ator original, com uma porta fixa.

    Delta u(x) = (1 - exp(-||x||^2 / radius^2)) * Ator(x).

    A correcao e O(||x||^2) perto da origem: preserva o equilibrio e a
    linearizacao da politica nominal. radius nao e um parametro treinavel;
    e salvo nos metadados. O TD3 ve esta politica na coleta E nas updates.
    """

    def __init__(self, residual_limit: float, origin_radius: float) -> None:
        if residual_limit <= 0 or origin_radius <= 0:
            raise ValueError("Os limites da correcao e o raio devem ser positivos")
        super().__init__(
            dimensao_estado=2,
            acao_minima=[-residual_limit],
            acao_maxima=[residual_limit],
        )
        self.origin_radius = float(origin_radius)

    def forward(self, estado: torch.Tensor) -> torch.Tensor:
        squared_norm = estado.square().sum(dim=-1, keepdim=True)
        gate = -torch.expm1(-squared_norm / self.origin_radius**2)
        return gate * super().forward(estado)


class NominalResidualActor(nn.Module):
    """Politica TOTAL, diretamente utilizavel por eval_controler.run_vdp()."""

    def __init__(self, K, action_limit: float, residual_actor: nn.Module | None = None):
        super().__init__()
        self.register_buffer("K", torch.as_tensor(K, dtype=torch.float32).reshape(1, 2))
        self.action_limit = float(action_limit)
        self.residual_actor = residual_actor

    def components(self, estado: torch.Tensor):
        nominal = -(estado @ self.K.T)
        residual = (
            torch.zeros_like(nominal)
            if self.residual_actor is None else self.residual_actor(estado)
        )
        total = torch.clamp(nominal + residual, -self.action_limit, self.action_limit)
        return nominal, residual, total

    def forward(self, estado: torch.Tensor) -> torch.Tensor:
        return self.components(estado)[2]


def make_agent(cfg: ExperimentConfig, td3: TD3Config, device: torch.device) -> TD3Agent:
    """Reutiliza integralmente TD3Agent.update(), com o ator de correcao."""
    if td3.gamma != cfg.gamma:
        raise ValueError("TD3Config.gamma deve ser igual a ExperimentConfig.gamma")
    agent = TD3Agent(2, [-cfg.residual_limit], [cfg.residual_limit], td3, device)
    actor = OriginResidualActor(cfg.residual_limit, cfg.origin_radius).to(device)
    output_layer = [layer for layer in actor.modules() if isinstance(layer, nn.Linear)][-1]
    if output_layer.out_features != 1:
        raise ValueError("Este experimento requer uma unica acao")
    nn.init.zeros_(output_layer.weight)
    if output_layer.bias is not None:
        nn.init.zeros_(output_layer.bias)
    target = copy.deepcopy(actor).requires_grad_(False).eval()
    # Os aliases portugueses sao usados por AgenteDDPG.agir(). O otimizador
    # precisa apontar para os parametros do novo ator, nao para o descartado.
    agent.actor = agent.ator = actor
    agent.actor_target = agent.ator_alvo = target
    agent.actor_optimizer = agent.otimizador_ator = torch.optim.Adam(
        actor.parameters(), lr=td3.actor_lr
    )
    return agent


def make_environment(cfg: ExperimentConfig, seed: int) -> VanDerPolControlado:
    env = VanDerPolControlado(dt=cfg.dt, mu=cfg.mu, seed=seed)
    # Mesmos pesos na CARE, recompensa da planta e avaliacao.
    env.Q = np.diag([cfg.q1, cfg.q2]).astype(np.float32)
    env.R = cfg.r
    return env


def residual_transition(env, state, residual, K, cfg: ExperimentConfig):
    """Executa u_total, mas retorna a correcao efetivamente COMANDADA ao MDP.

    O replay deve armazenar delta, mesmo se houver saturacao de u_total.
    A diferenca entre u_total e o LQR ja saturado e apenas um diagnostico.
    """
    delta = float(np.clip(np.asarray(residual).item(), -cfg.residual_limit, cfg.residual_limit))
    nominal = -float((K @ np.asarray(state, dtype=np.float64)).item())
    u = float(np.clip(nominal + delta, -cfg.action_limit, cfg.action_limit))
    next_state, reward = env.passo(np.array([u], dtype=np.float32))
    if not np.all(np.isfinite(next_state)) or not math.isfinite(float(reward)):
        raise FloatingPointError("Transicao nao finita; verifique dt e limites do controle")
    return next_state, float(reward), np.array([delta], dtype=np.float32), u


@torch.no_grad()
def simulate(actor: NominalResidualActor, x0, cfg: ExperimentConfig) -> dict:
    """As quatro primeiras colunas seguem o formato de eval_controler.py."""
    env = make_environment(cfg, seed=0)
    state = env.resetar(np.asarray(x0, dtype=np.float32).reshape(2))
    steps = int(round(cfg.eval_time / cfg.dt))
    # time,x1,x2,cost,u_nominal_raw,delta_requested,u_total,delta_effective
    data = np.full((steps + 1, 8), np.nan, dtype=np.float64)
    cost, discount, saturated = 0.0, 1.0, 0
    data[0, :4] = [0.0, *state, 0.0]
    previous_mode = actor.training
    actor.eval()
    try:
        for k in range(steps):
            tensor = torch.as_tensor(state, dtype=torch.float32, device=actor.K.device).reshape(1, 2)
            nominal_t, residual_t, total_t = actor.components(tensor)
            nominal, residual, u = nominal_t.item(), residual_t.item(), total_t.item()
            nominal_applied = float(np.clip(nominal, -cfg.action_limit, cfg.action_limit))
            data[k, 4:] = [nominal, residual, u, u - nominal_applied]
            saturated += abs(nominal + residual) > cfg.action_limit
            state, reward = env.passo(np.array([u], dtype=np.float32))
            if not np.all(np.isfinite(state)) or not math.isfinite(float(reward)):
                raise FloatingPointError("A politica gerou uma simulacao nao finita")
            cost -= discount * float(reward)
            discount *= cfg.gamma
            data[k + 1, :4] = [(k + 1) * cfg.dt, *state, cost]
    finally:
        actor.train(previous_mode)
    return {
        "data": data,
        "cost": float(cost),
        "final_norm": float(np.linalg.norm(state)),
        "max_abs_u": float(np.max(np.abs(data[:-1, 6]))),
        "saturation_fraction": float(saturated / steps),
    }


def evaluate_states(actor, states, cfg) -> list[dict]:
    return [simulate(actor, x0, cfg) for x0 in states]


def mean_cost(results: list[dict]) -> float:
    return float(np.mean([item["cost"] for item in results]))


def checkpoint_metadata(cfg, K, P, episode, validation_cost):
    return {
        "policy_type": POLICY_TYPE,
        "experiment": asdict(cfg),
        "K": K.tolist(),
        "P": P.tolist(),
        "gamma": cfg.gamma,
        "nominal_discounted": False,
        "horizon": "infinite",
        "replay_action": "residual_command",
        "reward_action": "total_applied_control",
        "checkpoint_episode": int(episode),
        "validation_mean_cost": float(validation_cost),
    }


def config_from_metadata(meta: dict) -> ExperimentConfig:
    """Restaura gamma salvo, inclusive em checkpoints anteriores a --gamma."""
    values = dict(meta["experiment"])
    values.setdefault("gamma", meta.get("gamma", 1.0))
    return ExperimentConfig(**values)


def load_nominal_actor(checkpoint_path, device=None, use_target_actor=False):
    """Carrega a correcao E recompoe o LQR usando apenas o checkpoint.

    Nao use eval_controler.load_actor() isoladamente: ele carregaria apenas
    a rede base, sem a porta da origem e sem somar o controle nominal.
    """
    device = torch.device("cpu") if device is None else torch.device(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    meta = checkpoint["metadata"]
    if meta.get("policy_type") != POLICY_TYPE:
        raise ValueError("O checkpoint nao contem uma politica nominal + residual deste teste")
    cfg = config_from_metadata(meta)
    residual = OriginResidualActor(cfg.residual_limit, cfg.origin_radius).to(device)
    residual.load_state_dict(checkpoint["ator_alvo" if use_target_actor else "ator"])
    return NominalResidualActor(meta["K"], cfg.action_limit, residual).to(device).eval()


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train_nominal_td3(cfg, td3, device, out: Path, validation_states):
    """Treino exclusivamente por transicoes da planta, sem derivadas/modelo nao linear."""
    out.mkdir(parents=True, exist_ok=True)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    A, B, P, K = solve_nominal_lqr(cfg.mu, (cfg.q1, cfg.q2), cfg.r)
    # Verifica a estabilidade LOCAL tambem com o controle mantido entre amostras.
    augmented = np.zeros((3, 3))
    augmented[:2, :2], augmented[:2, 2:] = A, B
    discrete = expm(augmented * cfg.dt)
    if np.max(np.abs(np.linalg.eigvals(discrete[:2, :2] - discrete[:2, 2:] @ K))) >= 1:
        raise ValueError("dt muito grande: o LQR continuo nao estabiliza o sistema amostrado")
    agent = make_agent(cfg, td3, device)
    env = make_environment(cfg, cfg.seed)
    replay = InfiniteHorizonReplay(
        capacidade=td3.replay_capacity, dimensao_estado=2, dimensao_acao=1, seed=cfg.seed
    )
    policy = NominalResidualActor(K, cfg.action_limit, agent.actor).to(device)
    best_cost = mean_cost(evaluate_states(policy, validation_states, cfg))
    best_episode = 0
    agent.save(out / "best.pt", checkpoint_metadata(cfg, K, P, 0, best_cost))
    rng = np.random.default_rng(cfg.seed + 1)
    total_steps, history, validation_history = 0, [], []
    validation_history.append({"episode": 0, "cost": best_cost, "best_cost": best_cost})
    print(f"K = {K.tolist()} | gamma={cfg.gamma:g} | custo nominal de validacao = {best_cost:.6f}")
    print("Replay: delta_u; planta/custo: clip(-Kx + delta_u).")

    for episode in range(1, cfg.episodes + 1):
        state = env.resetar(rng.uniform(-cfg.initial_bound, cfg.initial_bound, size=2))
        episode_cost, discount, latest = 0.0, 1.0, {}
        for _ in range(cfg.steps):
            if total_steps < cfg.warmup_steps:
                # Exploracao em torno do nominal, e nao controle total aleatorio.
                residual = rng.uniform(-cfg.residual_limit, cfg.residual_limit, size=1).astype(np.float32)
            else:
                noise = rng.normal(0.0, cfg.exploration_noise * cfg.residual_limit, size=1).astype(np.float32)
                residual = agent.act(state, noise=noise)
            next_state, reward, residual, _ = residual_transition(env, state, residual, K, cfg)
            replay.adicionar(state, residual, reward, next_state, False)
            state = next_state
            episode_cost -= discount * reward
            discount *= cfg.gamma
            total_steps += 1
            if total_steps >= cfg.learning_starts and len(replay) >= td3.batch_size:
                latest = agent.update(replay)
                for key, value in latest.items():
                    if value is not None and not math.isfinite(float(value)):
                        raise FloatingPointError(f"TD3 gerou {key} nao finito")
        history.append({
            "episode": episode, "steps": total_steps, "updates": agent.total_updates,
            "collection_cost_with_exploration": episode_cost,
            "critic1_loss": latest.get("critic1_loss"),
            "critic2_loss": latest.get("critic2_loss"),
            "actor_loss_last": agent.last_actor_loss,
        })
        if episode % cfg.eval_every == 0 or episode == cfg.episodes:
            validation_cost = mean_cost(evaluate_states(policy, validation_states, cfg))
            if validation_cost < best_cost:
                best_cost, best_episode = validation_cost, episode
                agent.save(out / "best.pt", checkpoint_metadata(cfg, K, P, episode, best_cost))
            validation_history.append({"episode": episode, "cost": validation_cost, "best_cost": best_cost})
            print(f"Ep {episode:4d} | coleta={episode_cost:.5f} | validacao={validation_cost:.5f} | melhor={best_cost:.5f} (ep {best_episode})")
        elif episode == 1 or episode % 10 == 0:
            print(f"Ep {episode:4d} | coleta={episode_cost:.5f} | updates={agent.total_updates}")

    agent.save(out / "last.pt", checkpoint_metadata(cfg, K, P, cfg.episodes, validation_cost))
    write_csv(out / "training.csv", history)
    write_csv(out / "validation.csv", validation_history)
    np.savetxt(out / "validation_initial_states.csv", validation_states, delimiter=",", header="x1,x2", comments="")
    return agent


def plot_comparison(out, cfg, policies, representative):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 1, figsize=(9, 10), sharex=True)
    for name in policies:
        data = representative[name]["data"]
        axes[0].plot(data[:, 0], data[:, 1], label=name)
        axes[1].plot(data[:, 0], data[:, 2], label=name)
        axes[2].plot(data[:-1, 0], data[:-1, 6], label=name)
        axes[3].plot(data[:, 0], data[:, 3], label=name)
    for ax, label in zip(axes, ("x1", "x2", "u total", "Custo acumulado")):
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
        ax.legend()
    axes[3].set_xlabel("Tempo (s)")
    fig.suptitle(f"Van der Pol | mu={cfg.mu:g} | gamma={cfg.gamma:g} | x0=(0.5, -0.5)")
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=180)
    plt.close(fig)


def compare_checkpoints(out: Path, device, plots=True):
    checkpoint = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    cfg = config_from_metadata(checkpoint["metadata"])
    policies = {
        "nominal": NominalResidualActor(checkpoint["metadata"]["K"], cfg.action_limit).to(device).eval(),
        "best": load_nominal_actor(out / "best.pt", device),
        "last": load_nominal_actor(out / "last.pt", device),
    }
    # Conjunto de teste separado da validacao que selecionou best.pt.
    states = np.random.default_rng(cfg.seed + 2000).uniform(
        -cfg.initial_bound, cfg.initial_bound, size=(cfg.test_states, 2)
    )
    states[0] = [0.5, -0.5]
    np.savetxt(out / "test_initial_states.csv", states, delimiter=",", header="x1,x2", comments="")
    results = {name: evaluate_states(actor, states, cfg) for name, actor in policies.items()}
    rows, summary, representative = [], {}, {}
    nominal_mean = mean_cost(results["nominal"])
    for name in policies:
        representative[name] = results[name][0]
        for index, (x0, result, nominal_result) in enumerate(zip(states, results[name], results["nominal"])):
            rows.append({
                "controller": name, "test_index": index, "x1_0": float(x0[0]), "x2_0": float(x0[1]),
                "cost": result["cost"], "nominal_cost": nominal_result["cost"],
                "improvement_percent": 100.0 * (nominal_result["cost"] - result["cost"]) / max(nominal_result["cost"], 1e-12),
                "final_norm": result["final_norm"], "max_abs_u": result["max_abs_u"],
                "saturation_fraction": result["saturation_fraction"],
            })
        average = mean_cost(results[name])
        summary[name] = {
            "mean_cost": average,
            "improvement_percent": 100.0 * (nominal_mean - average) / max(nominal_mean, 1e-12),
            "mean_final_norm": float(np.mean([item["final_norm"] for item in results[name]])),
            "wins_over_nominal": sum(item["cost"] < baseline["cost"] - 1e-8 for item, baseline in zip(results[name], results["nominal"])),
        }
        np.savetxt(
            out / f"trajectory_{name}.csv", representative[name]["data"], delimiter=",",
            header="time,x1,x2,cost,u_nominal_raw,delta_requested,u_total,delta_effective", comments="",
        )
        print(f"{name:7s} | J medio={average:.6f} | melhoria={summary[name]['improvement_percent']:+.2f}% | norma final media={summary[name]['mean_final_norm']:.3g}")
    summary["selection"] = {
        "gamma": cfg.gamma,
        "best_episode": checkpoint["metadata"]["checkpoint_episode"],
        "best_is_initial_nominal": checkpoint["metadata"]["checkpoint_episode"] == 0,
        "validation_mean_cost": checkpoint["metadata"]["validation_mean_cost"],
        "evaluation_time": cfg.eval_time,
        "note": "Custos em janela finita; nao sao certificados de otimalidade ou estabilidade global.",
    }
    write_csv(out / "comparison.csv", rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if plots:
        plot_comparison(out, cfg, policies, representative)
    if summary["selection"]["best_is_initial_nominal"]:
        print("best.pt manteve a correcao zero: nenhuma politica treinada reduziu o custo medio de validacao.")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("train", "evaluate"), default="train")
    parser.add_argument("--out", type=Path, default=Path("results_nominal_td3"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--no-plots", action="store_true")
    defaults = ExperimentConfig()
    for name in defaults.__dataclass_fields__:
        value = getattr(defaults, name)
        parser.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    td3_defaults = TD3Config(gamma=defaults.gamma, tau=0.005, critic_weight_decay=0.0)
    for name in td3_defaults.__dataclass_fields__:
        if name == "gamma":
            # --gamma ja foi criado a partir de ExperimentConfig.
            continue
        value = getattr(td3_defaults, name)
        parser.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error("--threads deve ser positivo")
    torch.set_num_threads(args.threads)
    device = escolher_dispositivo(args.device)
    print(f"Dispositivo: {device}")
    if args.mode == "train":
        cfg = ExperimentConfig(**{name: getattr(args, name) for name in defaults.__dataclass_fields__})
        td3 = TD3Config(gamma=cfg.gamma, **{name: getattr(args, name) for name in td3_defaults.__dataclass_fields__ if name != "gamma"})
        validation_states = np.random.default_rng(cfg.seed + 1000).uniform(
            -cfg.initial_bound, cfg.initial_bound, size=(cfg.validation_states, 2)
        )
        train_nominal_td3(cfg, td3, device, args.out, validation_states)
    compare_checkpoints(args.out, device, plots=not args.no_plots)
    print(f"Resultados: {args.out.resolve()}")


if __name__ == "__main__":
    main()
