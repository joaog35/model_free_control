"""Complete the deterministic IPOPT benchmark without evaluating or training actors."""
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed

import casadi as ca
import numpy as np

from cost_tables import METHODS, ROOT, read_json, rows
from pendulum_evaluate import Reference, open_loop, warm_starts
from pendulum_td3 import Pendulum
from train_ddpg import VanDerPolControlado

PENDULUM_ARCHIVE = ROOT / "results_pendulum_ablation/evaluation"


class VdpReference:
    def __init__(self, ev):
        plant = VanDerPolControlado(dt=ev.dt, mu=ev.plant["mu"])
        self.q, self.r = np.diag(plant.Q).astype(float), float(plant.R)
        self.limit = ev.plant["action_limit"]
        n = round(ev.seconds / ev.dt)
        self.weights = ev.dt * ev.gamma**np.arange(n)

        def field(x, u):
            return ca.vertcat(x[1], plant.mu * (1 - x[0]**2) * x[1] - x[0] + u)

        dt = ev.dt
        x, u = ca.SX.sym("x", 2), ca.SX.sym("u")
        a = field(x, u)
        b = field(x + dt/2*a, u)
        c = field(x + dt/2*b, u)
        d = field(x + dt*c, u)
        self.step = ca.Function("rk4", [x, u], [x + dt/6*(a + 2*b + 2*c + d)]).map(n)

        opt = self.opt = ca.Opti()
        self.x, self.u = opt.variable(2, n+1), opt.variable(1, n)
        self.initial, self.scale = opt.parameter(2), opt.parameter()
        opt.subject_to(self.x[:, 0] == self.initial)
        opt.subject_to(self.x[:, 1:] == self.step(self.x[:, :-1], self.u))
        opt.subject_to(opt.bounded(-self.limit, self.u, self.limit))
        self.objective = ca.dot(ca.DM(self.weights), (
            self.q[0]*self.x[0, :-1]**2 + self.q[1]*self.x[1, :-1]**2 + self.r*self.u**2).T)
        opt.minimize(self.scale * self.objective)
        opt.solver("ipopt", {"print_time": False, "expand": True}, {
            "print_level": 0, "sb": "yes", "tol": 1e-10, "constr_viol_tol": 1e-10,
            "bound_relax_factor": 0., "max_iter": 400,
        })

    def solve(self, initial, guesses, *, return_trace=False):
        self.opt.set_value(self.initial, initial)
        self.opt.set_value(self.scale, 1 / max(1e-12, min(1., np.dot(self.q, np.square(initial)))))
        candidates = []
        for name, (xs, us) in guesses.items():
            if not (np.isfinite(xs).all() and np.isfinite(us).all()):
                continue
            self.opt.set_initial(self.x, xs.T)
            self.opt.set_initial(self.u, us)
            self.opt.set_initial(self.opt.lam_g, 0.)
            sol = self.opt.solve_limited()
            if not sol.stats()["success"]:
                continue
            x = sol.value(self.x)
            u = sol.value(self.u)
            defect = np.max(np.abs(x[:, 1:] - np.asarray(self.step(x[:, :-1], u[None, :]))))
            cost = float(self.weights @ (x[:, :-1].T**2 @ self.q + self.r*u**2))
            if (np.isfinite(cost) and defect < 1e-8 and
                    np.max(np.abs(x[:, 0] - initial)) < 1e-9 and
                    np.max(np.abs(u)) <= self.limit + 1e-9):
                trace = (x.T, u) if return_trace else ()
                candidates.append((cost, name, *trace))
        return min(candidates, key=lambda row: (row[0], row[1])) if candidates else None


def checked_archive(ev, case, noise_root):
    initial = ev.initials[case]
    if ev.system == "vdp" and case == 0 and ev.seconds == 80 and ev.gamma in (1., .99, .98):
        condition = {1.: "A_g1", .99: "A_g099", .98: "B_g098"}[ev.gamma]
        stem = noise_root / "vdp" / condition / "nominal_ipopt.json"
        info = read_json(stem)
        plant = VanDerPolControlado(dt=ev.dt, mu=ev.plant["mu"])
        spec = dict(mu=plant.mu, dt=ev.dt, horizon=ev.seconds, u_max=ev.plant["action_limit"],
                    gamma=ev.gamma, Q=plant.Q.tolist(), R=plant.R, initial=initial, terminal_cost=0.)
        if info["specification"] != spec:
            raise ValueError(f"Configuração incompatível em {stem}")
        chosen = next(r for r in info["attempts"] if r["accepted"] and r["start"] == info["selected"])
        return chosen["cost"], chosen["start"], str(stem.relative_to(ROOT)) if stem.is_relative_to(ROOT) else str(stem)
    if ev.system == "pendulum" and ev.gamma == 1.:
        archived = read_json(PENDULUM_ARCHIVE / "comparacao_pendulo_gamma.json")
        if archived["terminal_cost"] != 0 or archived["runs"][0]["plant"] != ev.plant:
            raise ValueError("Configuração incompatível no arquivo do pêndulo")
        metrics = PENDULUM_ARCHIVE / "metrics.csv"
        for r in rows(metrics):
            if r["method"] == "IPOPT" and [float(r["theta0"]), float(r["omega0"])] == initial:
                with np.load(PENDULUM_ARCHIVE / f"case_{int(r['case']):02}.npz") as trace:
                    x, u = trace["ipopt_x"], trace["ipopt_u"]
                plant = Pendulum(**ev.plant)
                replay, _ = open_loop(plant, initial, u)
                np.testing.assert_allclose(replay, x, atol=1e-9, rtol=0)
                np.testing.assert_allclose(sum(plant.costs(replay, u)), float(r["cost"]), rtol=1e-12)
                if len(u) != plant.steps or np.max(np.abs(u)) > plant.u_max + 1e-9:
                    raise ValueError(f"Trajetória IPOPT inválida em {metrics}")
                return float(r["cost"]), "", str(metrics.relative_to(ROOT))
    return None


def policy_traces(ev):
    dest = ev.folder / "evaluation"
    for method in METHODS:
        if len(ev.kinds) == 2:
            with np.load(dest / f"{method}_10_best.npz") as trace:
                yield trace["states"][0], trace["actions"][0]
        else:
            with np.load(dest / "traces.npz") as trace:
                yield trace[f"{method}_10_states"], trace[f"{method}_10_actions"]


def solve_group(ev, cases, noise_root):
    solver = None
    result = []
    for case in cases:
        verified = checked_archive(ev, case, noise_root)
        if verified is None:
            if solver is None:
                traces = list(policy_traces(ev))
                solver = VdpReference(ev) if ev.system == "vdp" else Reference(Pendulum(**ev.plant))
            initial = np.asarray(ev.initials[case])
            guesses = {m.upper(): (x[case], u[case]) for m, (x, u) in zip(METHODS, traces)}
            if ev.system == "vdp":
                if ev.gamma < .95:
                    n = len(solver.weights)
                    guesses = {"equilíbrio": (np.tile(initial, (n+1, 1)), np.zeros(n)), **guesses}
                solution = solver.solve(initial, guesses)
            else:
                with np.load(PENDULUM_ARCHIVE / f"case_{case+1:02}.npz") as trace:
                    archived = trace["ipopt_u"]
                starts = warm_starts(solver.plant, initial, archived, guesses["TD3"][1], solver.gain)
                starts["IPOPT gamma 1"] = starts.pop("LQR")
                starts["DDPG"] = guesses["DDPG"][1]
                best, _ = solver.solve(initial, starts)
                solution = best[:2] if best else None
            if solution is None:
                raise RuntimeError(f"Sem solução IPOPT validada em {ev.folder}, caso {case}")
            cost, start = solution
            verified = cost, start, "solve_cost_tables.py"
        cost, start, source = verified
        result.append(dict(problem=ev.reference_key(case), discounted_cost=cost,
                           source=source, selected_start=start))
    print(ev.folder.name, ev.system, len(result), flush=True)
    return result


def complete(evaluations, target, noise_root):
    cache = {r["problem"]: r for r in rows(target)} if target.exists() else {}
    scheduled = set(cache)
    with ProcessPoolExecutor(max_workers=4) as executor:
        jobs = []
        for ev in evaluations:
            cases = []
            for case in range(len(ev.initials)):
                key = ev.reference_key(case)
                if key not in scheduled:
                    scheduled.add(key)
                    cases.append(case)
            if cases:
                jobs.append(executor.submit(solve_group, ev, cases, noise_root))
        failures = []
        for job in as_completed(jobs):
            if job.exception() is not None:
                failures.append(job.exception())
                continue
            for row in job.result():
                cache[row["problem"]] = row
    with target.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("problem", "discounted_cost", "source", "selected_start"))
        writer.writeheader()
        writer.writerows(cache[key] for key in sorted(cache))
    if failures:
        raise ExceptionGroup("Referências IPOPT incompletas", failures)
