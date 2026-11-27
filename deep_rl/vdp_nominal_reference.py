"""Nominal, discounted IPOPT references for the illustrated Van der Pol case."""
import argparse
from pathlib import Path

import casadi as ca
import numpy as np

from compare_ddpg_td3 import ROOT, read_json, write_json
from train_ddpg import VanDerPolControlado


def specification(root, condition):
    folder = root / "vdp" / condition
    meta = read_json(folder / "td3/10/run.json")["metadata"]
    protocol = read_json(folder / "evaluation/protocol.json")
    plant = VanDerPolControlado(dt=meta["dt"], mu=meta["mu"])
    return dict(mu=plant.mu, dt=plant.dt, horizon=protocol["seconds"],
                u_max=meta["action_limit"], gamma=protocol["gamma"],
                Q=plant.Q.tolist(), R=plant.R, initial=protocol["initials"][0],
                terminal_cost=0.)


def solve(root, condition):
    spec = specification(root, condition)
    initial = np.asarray(spec["initial"])
    dt, mu, limit = (spec[k] for k in ("dt", "mu", "u_max"))
    n = round(spec["horizon"] / dt)
    weights = dt * spec["gamma"]**np.arange(n)
    q = np.diag(spec["Q"])
    r = spec["R"]

    def field(x, u):
        return ca.vertcat(x[1], mu * (1. - x[0]**2) * x[1] - x[0] + u)

    x = ca.SX.sym("x", 2)
    u = ca.SX.sym("u")
    a = field(x, u)
    b = field(x + dt/2*a, u)
    c = field(x + dt/2*b, u)
    d = field(x + dt*c, u)
    step = ca.Function("rk4", [x, u], [x + dt/6*(a + 2*b + 2*c + d)]).map(n)

    opt = ca.Opti()
    stages = opt.variable(3, n)
    final = opt.variable(2)
    states = stages[:2, :]
    actions = stages[2, :]
    next_states = ca.horzcat(states[:, 1:], final)
    opt.subject_to(states[:, 0] == initial)
    opt.subject_to(next_states == step(states, actions))
    opt.subject_to(opt.bounded(-limit, actions, limit))
    opt.minimize(ca.dot(ca.DM(weights), (q[0]*states[0, :]**2 +
                                        q[1]*states[1, :]**2 + r*actions**2).T))
    opt.solver("ipopt", {"print_time": False, "expand": True}, {
        "print_level": 0, "sb": "yes", "tol": 1e-9, "constr_viol_tol": 1e-10,
        "bound_relax_factor": 0., "max_iter": 300,
    })

    prior = ROOT / "results_td3_optimality/numerical_ipopt"
    with np.load(prior / "case0_80s.npz") as trace:
        previous = trace["states"], trace["actions"]
    if len(previous[1]) != n or not np.allclose(previous[0][0], initial, rtol=0., atol=1e-7):
        raise ValueError("A trajetória inicial histórica precisa corresponder ao caso ilustrado.")
    folder = root / "vdp" / condition
    with np.load(folder / "evaluation/ddpg_10_best.npz") as trace:
        learned = trace["states"][0, 0], trace["actions"][0, 0]
    best = None
    attempts = []
    for name, (xs, us) in (("referência histórica γ=1", previous), ("política DDPG", learned)):
        opt.set_initial(stages, np.vstack((xs[:-1].T, us)))
        opt.set_initial(final, xs[-1])
        opt.set_initial(opt.lam_g, 0.)
        solution = opt.solve_limited()
        stat = solution.stats()
        ys = np.column_stack((solution.value(states), solution.value(final))).T
        controls = solution.value(actions)
        dynamic_error = float(np.max(abs(ys[1:].T - np.asarray(step(ys[:-1].T, controls.T)))))
        max_action = float(np.max(abs(controls)))
        initial_error = float(np.max(abs(ys[0] - initial)))
        cost = float(weights @ (ys[:-1]**2 @ q + r*controls**2))
        accepted = bool(stat["success"] and initial_error < 1e-9 and dynamic_error < 1e-8
                        and max_action <= limit + 1e-9 and np.isfinite(cost))
        attempts.append(dict(start=name, status=stat["return_status"], iterations=stat["iter_count"],
                             cost=cost, initial_error=initial_error, dynamic_error=dynamic_error,
                             max_action=max_action, accepted=accepted))
        print(condition, attempts[-1], flush=True)
        if accepted and (best is None or cost < best[0]):
            best = cost, name, ys, controls
    write_json(folder / "nominal_ipopt.json",
               dict(specification=spec, attempts=attempts, selected=best[1] if best else None))
    if best is None:
        raise RuntimeError("IPOPT não retornou uma trajetória nominal validada")
    cost, _, ys, controls = best
    np.savez_compressed(folder / "nominal_ipopt.npz", states=ys, controls=controls, cost=cost)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("condition", choices=("A_g1", "A_g099", "B_g098"))
    args = parser.parse_args()
    solve(args.root, args.condition)
