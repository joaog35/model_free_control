"""Chebyshev warm starts and constrained discrete shooting for common TD3 cases."""
import argparse
import ctypes
import subprocess
import sys
import tempfile

import numpy as np
from scipy.optimize import minimize

from nominal_control import solve_nominal_lqr
from td3_optimality import OUT, test_set
from td3_study import ROOT, ControlledVanDerPol, load, write_csv

sys.path.append(str(ROOT.parent / "std_rl"))
from van_der_pol_aux import solve_vdp_chebyshev

DT = .01
MU = 1.
CASES = ((0, "domain"), (6, "domain"), (12, "domain"), (14, "near_0.1"),
         (22, "near_0.01"), (30, "near_0.001"))


def shooting():
    with tempfile.TemporaryDirectory() as d:
        lib = f"{d}/vdp.so"
        subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(ROOT / "vdp_reference_rk4.c"),
                        "-lm", "-o", lib], check=True)
        func = ctypes.CDLL(lib).reference_cost
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    func.argtypes = [ctypes.c_int, arr, arr, ctypes.c_double, ctypes.c_double, arr, arr, arr, arr]
    func.restype = ctypes.c_double
    return func


def replay(x0, v, gain):
    plant = ControlledVanDerPol(dt=DT, mu=MU)
    x = plant.resetar(x0)
    states = [x]
    actions, costs = [], []
    for value in v:
        u = np.float32(4 * np.tanh(value - (gain @ x) / 4))
        x, reward = plant.passo(u)
        states.append(x)
        actions.append(u)
        costs.append(-reward)
    return np.stack(states), np.asarray(actions), np.asarray(costs)


def solve_reference(out, cases, horizons):
    out.mkdir(parents=True, exist_ok=True)
    fn = shooting()
    gain = solve_nominal_lqr(mu=MU)[-1].ravel()
    rows, starts = [], []
    data = test_set()["points"]
    rng = np.random.default_rng(2610)
    sparse = rng.choice(2000, 25, replace=False)
    for case, group in cases:
        x0 = np.asarray(data[case]["x"])
        cheb = solve_vdp_chebyshev(N=26, T=20, mu=MU, gamma=1., x0=x0[0], v0=x0[1],
                                  Q=2*np.eye(2), R=np.eye(1), dt_for_discrete_cost=DT,
                                  maxiter=600)
        print(case, "Chebyshev", cheb["success"], cheb["message"], flush=True)
        if not cheb["success"]:
            raise RuntimeError(f"IPOPT falhou no caso {case}: {cheb['message']}")
        for horizon in horizons:
            n = round(horizon/DT)
            t = DT*np.arange(n)
            u = np.interp(t, cheb["t"], cheb["U"].ravel(), right=0)
            residual = np.arctanh(np.clip(u/4, -.98, .98)) + np.interp(
                t, cheb["t"], cheb["X"] @ gain / 4, right=0)
            x = np.empty((n+1, 2))
            a = np.empty(n)

            def cost(v):
                g = np.empty(n)
                return fn(n, v, x0, DT, MU, gain, g, x, a), g

            perturbation = np.zeros(n)
            perturbation[sparse] = rng.normal(size=len(sparse))
            value, grad = cost(residual)
            eps = 1e-5
            fd = (cost(residual+eps*perturbation)[0] - cost(residual-eps*perturbation)[0])/(2*eps)
            error = abs(fd - grad @ perturbation)
            solutions = []
            for name, init in (("lqr", np.zeros(n)), ("chebyshev", residual)):
                result = minimize(cost, np.clip(init, -5., 5.), method="L-BFGS-B", jac=True,
                                  bounds=[(-8., 8.)]*n,
                                  options=dict(maxiter=600, ftol=2e-14, gtol=2e-9, maxls=30, maxcor=15))
                xx, uu, cc = replay(x0, result.x, gain)
                starts.append(dict(case=case, horizon=horizon, warm_start=name, success=int(result.success),
                                   message=result.message, iterations=result.nit, objective=result.fun,
                                   float32_cost=cc.sum(), grad_inf=np.max(np.abs(result.jac))))
                solutions.append((cc.sum(), xx, uu, cc, result, name))
            value, xx, uu, cc, result, name = min(solutions, key=lambda entry:entry[0])
            np.savez_compressed(out / f"case{case}_{horizon}s.npz", states=xx, actions=uu,
                                costs=cc, residual=result.x)
            rows.append(dict(case=case, group=group, x1=x0[0], x2=x0[1], horizon=horizon,
                             cost=value, transient_cost=cc[:4*n//5].sum(), tail_cost=cc[4*n//5:].sum(),
                             max_action=np.abs(uu).max(), double_objective=result.fun,
                             solver_success=int(result.success), chosen_start=name,
                             gradient_check_error=error, grad_inf=np.max(np.abs(result.jac)),
                             start_cost_spread=abs(solutions[0][0]-solutions[1][0]),
                             chebyshev_success=int(cheb["success"]), chebyshev_cost=cheb["cost"],
                             chebyshev_max_action=np.abs(cheb["U"]).max()))
            write_csv(out / "reference.csv", rows)
            write_csv(out / "solver_starts.csv", starts)
            print(case, horizon, value, result.success, name, flush=True)


def plot_best(out, cases):
    import matplotlib.pyplot as plt
    import torch

    from analyze_td3_optimality import read
    from reselect_td3 import batch_rollout

    torch.set_num_threads(1)
    ranked = read(OUT / "run_summary.csv")
    best = min(ranked, key=lambda row: float(row["best"]))
    variant, seed = best["variant"], best["seed"]
    actor, metadata, _ = load(OUT / variant / seed / "best.pt")
    initials = [test_set()["points"][case]["x"] for case, _ in cases]
    states, actions = batch_rollout(actor, metadata, initials, 80.)
    time = DT * np.arange(len(states))
    fig, axes = plt.subplots(len(cases), 2, figsize=(14, 10), layout="constrained")
    fig.suptitle(
        f"Van der Pol · Melhor TD3 ({variant}, seed {seed}) e referência numérica\n"
        "Chebyshev com IPOPT e refinamento L-BFGS-B · Δt = 0,01 s · |u| ≤ 4"
    )
    for k, ((case, _), (control, cost)) in enumerate(zip(cases, axes)):
        u = actions[:, k]
        x = states[:-1, k].astype(float)
        td3_cost = DT * (2 * np.sum(x**2, axis=1) + u.astype(float)**2)
        with np.load(out / f"case{case}_80s.npz") as reference:
            for label, action, stage_cost, style, color in (
                ("TD3", u, td3_cost, "-", "#1c5083"),
                ("Referência", reference["actions"], reference["costs"], "--", "#bb4c16"),
            ):
                control.plot(time[:-1], action, style, color=color, label=label)
                cumulative = np.r_[0, np.cumsum(stage_cost, dtype=float)]
                total = f"{cumulative[-1]:.3f}".replace(".", ",")
                cost.plot(time, cumulative, style, color=color, label=f"{label} · J = {total}")
        x1, x2 = initials[k]
        control.set(title=f"Caso {case} · x(0) = ({x1:.3f}, {x2:.3f})",
                    xlim=(0, 12), ylabel="Controle u")
        cost.set(xlim=(0, 80), ylabel="Custo acumulado")
        if k == 0:
            control.legend(loc="upper right")
        cost.legend(loc="lower right")
        for axis in (control, cost):
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(alpha=.25)
    for axis in axes[-1]:
        axis.set_xlabel("Tempo (s)")
    destination = OUT / "plots" / "td3_melhor_vs_otimo_numerico.png"
    fig.savefig(destination, dpi=160)
    plt.close(fig)
    print(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-best", action="store_true",
                        help="Recalcula os casos do domínio a 80 s e atualiza a figura do melhor TD3.")
    args = parser.parse_args()
    if args.plot_best:
        out = OUT / "numerical_ipopt"
        cases = tuple((case, group) for case, group in CASES if group == "domain")
        solve_reference(out, cases, (80,))
        plot_best(out, cases)
    else:
        solve_reference(OUT / "numerical", CASES, (20, 80))


if __name__ == "__main__":
    main()
