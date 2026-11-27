from ddpg_fun import Ator
import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from train_ddpg import VanDerPolControlado

def load_actor(checkpoint_path:str,action_limit: float, device,  use_target_actor = False):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    weights = checkpoint["ator_alvo" if use_target_actor else "ator"]
    ator = Ator(weights["fc1.weight"].shape[1], -action_limit, action_limit).to(device)
    ator.load_state_dict(weights)
    config = checkpoint.get("config", {})
    ator.origin_radius = config.get("origin_radius", 0.0)
    ator.centered_actor = config.get("centered_actor", False)
    ator.odd_actor = config.get("odd_actor", False)
    ator.fixed_actor_bn = config.get("fixed_actor_bn", False)
    ator.collection_steps = checkpoint.get("metadata", {}).get("steps_per_episode")

    ator.eval()

    return ator

@torch.no_grad()
def controller(x, actor, u_min, u_max, remaining=None):
    """
    x = [x1, x2]
    Returns u = mu(x | theta_mu)
    """

    device = next(actor.parameters()).device

    if getattr(getattr(actor, "fc1", None), "in_features", 2) == 3:
        if remaining is None or not 0 <= remaining <= 1:
            raise ValueError("A time-aware actor requires a normalized remaining time")
        x = np.append(x, remaining)
    x_tensor = torch.as_tensor(
        x,
        dtype=torch.float32,
        device=device
    ).reshape(1, -1)

    u_tensor = actor(x_tensor)

    u = u_tensor.squeeze().item()

    u = np.clip(
        u,
        u_min,
        u_max
    )

    return float(u)

def run_vdp(
    actor: torch.nn.Module,
    x_0,
    T: float,
    dt: float = 0.01,
    mu: float = .15,
    lim_act: float = 4.0,
    gamma: float = .99,
    seed: int = 0,
    path_csv: str | Path | None = "simul_vdp.csv"
) -> np.ndarray:
    """
    Simulate Van der Pol Oscilator.

    Returns state data [time, x1, x2, cost].
    Pass path_csv=None to skip exporting the CSV and control plot.
    """
    if not 0.0 < gamma <= 1.0:
        raise ValueError("gamma must be in (0, 1].")

    sys = VanDerPolControlado(
        dt=dt,
        mu=mu,
        seed=seed
    )
    
    x_0 = np.asarray(
        x_0,
        dtype=np.float32
    ).reshape(2)

    x = sys.resetar(x_0)

    num_step = int(round(T / dt))

    u_hist = np.zeros(num_step)
    if not np.isclose(num_step * dt, T):
        raise ValueError(
            "dt must divide T."
        )

    # Colunas: tempo, x1 e x2
    data = np.zeros(
        (num_step + 1, 4),
        dtype=np.float64
    )

    cost = 0

    timed = getattr(getattr(actor, "fc1", None), "in_features", 2) == 3
    collection_steps = getattr(actor, "collection_steps", None)
    if timed and (not collection_steps or num_step > collection_steps):
        raise ValueError("Evaluation exceeds the time-aware policy's horizon")

    data[0] = [
        0.0,
        x[0],
        x[1],
        cost
    ]

    for k in range(num_step):
        remaining = 1 - k / collection_steps if timed else None
        u = controller(x, actor, -lim_act, lim_act, remaining)

        # A classe espera a ação como array de dimensão 1
        u_array = np.array(
            [u],
            dtype=np.float32
        )

        x, reward = sys.passo(u_array)

        cost -= reward*gamma**k
        u_hist[k] = u
        data[k + 1] = [
            (k + 1) * sys.dt,
            x[0],
            x[1],
            cost
        ]
    if path_csv is None:
        return data

    path_csv = Path(path_csv)

    path_csv.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savetxt(
        path_csv,
        data,
        delimiter=",",
        header="time,x1,x2, cost",
        comments="",
        fmt="%.10f"
    )

    print("u mínimo:", np.min(u_hist))
    print("u máximo:", np.max(u_hist))
    print("|u| médio:", np.mean(np.abs(u_hist)))
    
    plt.figure()
    plt.plot(u_hist)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.xlabel("Tempo")
    plt.ylabel("u(t)")
    plt.grid()

    caminho = Path("controle_u.png")
    plt.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close()

    print("Figura salva em:", caminho.resolve())

    print(f"Simulation saved: {path_csv}")

    return data

def plot_simul_vdp(
    data: np.ndarray,
    path_graph: str | Path | None = None
):
    """
    Plot graph for:
        [time, x1, x2]
    """

    data = np.asarray(data)

    if data.ndim != 2 or data.shape[1] < 4:
        raise ValueError(
            "O array deve possuir três colunas: "
            "[tempo, x1, x2, cost]."
        )

    time = data[:, 0]
    x1 = data[:, 1]
    x2 = data[:, 2]
    custo = data[:, 3]
    fig, ax = plt.subplots(
        2,
        1,
        figsize=(9, 6),
        sharex=True
    )

    ax[0].plot(
        time,
        x1,
        color="tab:blue",
        label=r"$x_1(t)$"
    )

    ax[0].set_ylabel(r"$x_1$")
    ax[0].grid(True, alpha=0.3)
    ax[0].legend()

    ax[1].plot(
        time,
        x2,
        color="tab:orange",
        label=r"$x_2(t)$"
    )

    ax[1].set_xlabel("Time")
    ax[1].set_ylabel(r"$x_2$")
    ax[1].grid(True, alpha=0.3)
    ax[1].legend()

    fig.suptitle("DDPG controled Van der Pol")
    fig.tight_layout()

    if path_graph is not None:
        path_graph = Path(path_graph)

        path_graph.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        fig.savefig(
            path_graph,
            dpi=300,
            bbox_inches="tight"
        )

    plt.show()

    return fig, ax
    
def main() -> None:
    # Configuration
    checkpoint_path = Path("/home/joaog35/model_free_control/deep_rl/td3_vdp.pt")
    results_directory = Path("results")

    csv_path = results_directory / "vdp_simulation.csv"
    image_path = results_directory / "vdp_simulation.png"

    initial_state = np.array(
        [.5, -.5],
        dtype=np.float32
    )

    final_time = 5
    dt = 0.01
    mu = .15
    action_limit = 4.0

    # Use the same gamma used during training if you want
    # the discounted cost optimized by DDPG.
    gamma = .99

    use_target_actor = False

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    # Load the trained actor
    actor = load_actor(
        checkpoint_path=checkpoint_path,
        action_limit=action_limit,
        device=device,
        use_target_actor=use_target_actor
    )

    print("Actor loaded successfully.")

    # Run the closed-loop simulation and export the CSV
    simulation_data = run_vdp(
        actor=actor,
        x_0=initial_state,
        T=final_time,
        dt=dt,
        mu=mu,
        lim_act=action_limit,
        gamma=gamma,
        seed=0,
        path_csv=csv_path
    )

    # Last value in the accumulated-cost column
    total_cost = float(simulation_data[-1, 3])

    print(f"Number of samples: {simulation_data.shape[0]}")
    print(f"Initial state: {simulation_data[0, 1:3]}")
    print(f"Final state: {simulation_data[-1, 1:3]}")
    print(f"Total cost: {total_cost:.6f}")

    # Plot and save the results
    plot_simul_vdp(
        data=simulation_data,
        path_graph=image_path
    )

if __name__ == "__main__":
    main()
