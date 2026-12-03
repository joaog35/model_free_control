"""Compare saturated LQR, learned TD3 and a multi-start IPOPT reference."""
import argparse
import json
import pickle
from pathlib import Path

import casadi as ca
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.integrate import DOP853, solve_ivp

from ddpg_fun import Ator
from pendulum_td3 import Pendulum, actor_policy, rollout, wrap
from td3_study import write_csv


def evaluation_step(plant, theta, omega, torque, sin=np.sin):
    """Fixed-step eighth-order Runge–Kutta with SciPy's DOP853 tableau."""
    h = plant.dt
    angles, speeds = [omega], [plant.acceleration(sin(theta), omega, torque)]
    for i in range(1, DOP853.n_stages):
        coefficients = DOP853.A[i, :i]
        v = omega + h*sum(a*k for a, k in zip(coefficients, speeds) if a)
        q = theta + h*sum(a*k for a, k in zip(coefficients, angles) if a)
        angles.append(v)
        speeds.append(plant.acceleration(sin(q), v, torque))
    return (theta + h*sum(b*k for b, k in zip(DOP853.B, angles) if b),
            omega + h*sum(b*k for b, k in zip(DOP853.B, speeds) if b))


def open_loop(plant, initial, controls, precise=False, nominal=None, gain=None):
    states = np.empty((plant.steps+1, 2))
    states[0] = initial

    def field(t, state, torque):
        theta, omega = state
        return omega, plant.acceleration(np.sin(theta), omega, torque)

    controls = controls.copy()
    for k, torque in enumerate(controls):
        if precise:
            result = solve_ivp(field, (0., plant.dt), states[k], args=(torque,),
                               method="DOP853", rtol=3e-14, atol=1e-15, max_step=plant.dt/4)
            if not result.success:
                raise RuntimeError(result.message)
            states[k+1] = result.y[:, -1]
        else:
            if nominal is not None:
                torque = np.clip(torque-gain@(states[k]-nominal[k]), -plant.u_max, plant.u_max)
                controls[k] = torque
            states[k+1] = evaluation_step(plant, *states[k], torque)
    return states, controls


class Reference:
    def __init__(self, plant):
        self.plant = plant
        self.gain = plant.lqr_gain()
        n = plant.steps
        opt = self.opt = ca.Opti()
        self.x = x = opt.variable(2, n+1)
        self.u = u = opt.variable(1, n)
        self.initial = opt.parameter(2)
        node = ca.SX.sym("node", 2)
        torque = ca.SX.sym("torque")
        one_step = ca.Function("step", [node, torque], [
            ca.vertcat(*evaluation_step(plant, node[0], node[1], torque, sin=ca.sin))])
        next_x = one_step.map(n)(x[:, :-1], u)
        opt.subject_to(x[:, 0] == self.initial)
        opt.subject_to(x[:, 1:] == next_x)
        opt.subject_to(opt.bounded(-plant.u_max, u, plant.u_max))
        stages = sum(plant.stage(x[0, :-1], x[1, :-1], u, cos=ca.cos))
        self.objective = ca.dot(ca.DM(plant.dt * plant.gamma**np.arange(n)), stages.T)
        opt.minimize(self.objective)
        opt.solver("ipopt", {"print_time": False}, {
            "print_level": 0, "sb": "yes", "max_iter": 900, "tol": 1e-9,
            "constr_viol_tol": 1e-10, "bound_relax_factor": 0.,
        })

    def solve(self, initial, guesses):
        plant = self.plant
        self.opt.set_value(self.initial, initial)
        candidates, diagnostics = [], []
        for name, controls in guesses.items():
            self.opt.set_initial(self.x, open_loop(plant, initial, controls)[0].T)
            self.opt.set_initial(self.u, controls[None, :])
            self.opt.set_initial(self.opt.lam_g, 0.)
            try:
                solution = self.opt.solve_limited()
            except RuntimeError as error:
                status = self.opt.stats()
                diagnostics.append(dict(start=name, status=status.get("return_status", "error"),
                                        iterations=status.get("iter_count"), accepted=False,
                                        solver_error=str(error).splitlines()[-1]))
                continue
            status = solution.stats()
            x = np.asarray(solution.value(self.x)).T
            raw_u = np.asarray(solution.value(self.u)).reshape(-1)
            u = np.clip(raw_u, -plant.u_max, plant.u_max)
            prediction = np.column_stack(evaluation_step(plant, *x[:-1].T, raw_u))
            # Project numerical shooting defects out of the control before
            # replay. The exported torques are then held fixed in both replays.
            _, u = open_loop(plant, initial, u, nominal=x, gain=self.gain)
            simulation, _ = open_loop(plant, initial, u)
            objective = float(solution.value(self.objective))
            row = dict(start=name, status=status["return_status"], iterations=status["iter_count"],
                       objective=objective, dynamic_error=float(np.max(np.abs(x[1:]-prediction))),
                       initial_error=float(np.max(np.abs(x[0]-initial))),
                       torque_violation=max(0., float(np.max(np.abs(raw_u))-plant.u_max)),
                       torque_correction=float(np.max(np.abs(u-raw_u))),
                       replay_error=float(np.max(np.abs(x-simulation))),
                       replay_cost=float(sum(plant.costs(simulation, u))))
            row["accepted"] = bool(status["success"] and
                                   np.isfinite([objective, row["replay_cost"], row["replay_error"]]).all()
                                   and row["initial_error"] < 1e-8 and row["dynamic_error"] < 1e-8
                                   and row["torque_violation"] < 1e-8 and row["replay_error"] < 1e-4
                                   and row["torque_correction"] < 1e-5
                                   and abs(row["replay_cost"]-objective) < 1e-5)
            row["precise_cost"] = row["precise_error"] = None
            if row["accepted"]:
                accurate, _ = open_loop(plant, initial, u, precise=True)
                row["precise_cost"] = float(sum(plant.costs(accurate, u)))
                row["precise_error"] = float(np.max(np.abs(accurate-simulation)))
                # The independent solver checks the same sample-and-hold trajectory.
                row["accepted"] = bool(row["precise_error"] < .02 and
                                       abs(row["precise_cost"]-row["replay_cost"]) < .02)
                if row["accepted"]:
                    candidates.append((row["replay_cost"], name, simulation, u, x, accurate, raw_u))
            diagnostics.append(row)
        if not candidates:
            return None, diagnostics
        return min(candidates, key=lambda candidate: candidate[0]), diagnostics


def warm_starts(plant, initial, lqr, td3, gain):
    guesses = {"zero": np.zeros(plant.steps), "LQR": lqr, "TD3": td3}
    # Energy pumping supplies starts that can reach a different basin from zero torque.
    for direction in (-1, 1):
        def pump(states):
            theta, omega = states.T
            energy = (plant.inertia/2 * omega**2 +
                      plant.m*plant.g*plant.l*(np.cos(theta)-1))
            angular_error = wrap(theta)
            pumping = 4 * (-.045-energy) * omega + plant.b*omega
            pumping = np.where(np.abs(omega) < .05, direction*plant.u_max, pumping)
            balance = -(gain[0]*angular_error + gain[1]*omega)
            return np.where((abs(angular_error) < .14) & (abs(balance) < plant.u_max),
                            balance, pumping)

        _, controls = rollout(plant, initial[None, :], pump)
        guesses[f"energia_{direction:+}"] = controls[0]
    return guesses


def load_policy(path):
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError:
        # Some diagnostic checkpoints stored NumPy float64 metadata.
        from numpy._core.multiarray import scalar
        with torch.serialization.safe_globals([scalar, np.dtype, type(np.dtype("float64"))]):
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    meta = checkpoint["metadata"]
    limit = meta["plant"]["u_max"]
    actor = Ator(3, [-limit], [limit])
    actor.load_state_dict(checkpoint["ator"])
    actor.centered_actor = checkpoint["config"]["centered_actor"]
    actor.fixed_actor_bn = checkpoint["config"]["fixed_actor_bn"]
    actor.odd_actor = checkpoint["config"].get("odd_actor", False)
    if actor.odd_actor:
        actor.reflection_sign = torch.tensor([-1., 1., -1.])
    return meta, actor_policy(actor.eval())


def metrics(plant, states, control):
    state_cost, control_cost = plant.costs(states, control)
    error = wrap(states[:, 0])
    final_window = np.arange(plant.steps+1)*plant.dt >= plant.T - 1. - 1e-12
    settled = np.all((np.abs(error[final_window]) < .1) & (np.abs(states[final_window, 1]) < .2))
    return dict(cost=float(state_cost+control_cost), state_cost=float(state_cost),
                control_cost=float(control_cost), final_angle=float(error[-1]),
                final_omega=float(states[-1, 1]),
                saturation=float(np.mean(np.abs(control) >= plant.u_max - 1e-6)),
                stabilized=int(settled))


def draw_time_panels(panels, time, states, actions, color, label, linestyle="-"):
    """Plot both true states and the zero-order-held applied input."""
    panels[0].plot(time, states[:, 0], color=color, label=label, linestyle=linestyle)
    panels[1].plot(time, states[:, 1], color=color, linestyle=linestyle)
    panels[2].step(time, np.r_[actions, actions[-1]], color=color, linestyle=linestyle, where="post")


def plots(folder, plant, initials, trajectories, runs, selected):
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for run in runs:
        data = np.genfromtxt(run/"validation.csv", names=True, delimiter=",")
        ax.plot(data["transitions"], data["cost"], ".-", label=run.name)
    ax.scatter(selected["transitions"], selected["cost"], marker="*", s=125,
               color="black", label="Checkpoint selecionado", zorder=5)
    ax.set(xlabel="Interações de treino", ylabel="Custo médio de validação")
    ax.legend()
    fig.savefig(folder/"validation.png", dpi=160)
    plt.close(fig)
    time = plant.dt*np.arange(plant.steps+1)
    colors = {"LQR": "tab:orange", "TD3": "tab:blue", "IPOPT": "tab:green"}
    for pair in range(0, len(initials), 2):
        fig, axes = plt.subplots(3, 2, figsize=(10, 7), sharex=True, sharey="row",
                                 layout="constrained")
        for j, grid in enumerate(axes.T, pair):
            theta, omega = initials[j]
            grid[0].set_title(f"θ₀={theta:.3f} rad, ω₀={omega:.3f} rad/s")
            for method, (xs, us) in trajectories[j].items():
                c = colors[method]
                draw_time_panels(grid, time, xs, us, c, method)
            grid[2].set_xlabel("Tempo (s)")
        for axis, label in zip(axes[:, 0], ("θ contínuo (rad)", "ω (rad/s)", "Torque (N m)")):
            axis.set_ylabel(label)
        axes[0, 0].legend()
        fig.savefig(folder/f"time_{pair//2+1}.png", dpi=160)
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True,
                             layout="constrained")
    for j, axis in zip((0, 2, 6, 14), axes.flat):
        theta, omega = initials[j]
        axis.set_title(f"θ₀={theta:.3f}, ω₀={omega:.3f}")
        for method, (xs, _) in trajectories[j].items():
            axis.plot(xs[:, 0], xs[:, 1], color=colors[method], label=method)
            axis.scatter(*xs[-1], color=colors[method], s=12)
        axis.set(xlabel="θ contínuo (rad)", ylabel="ω (rad/s)")
    axes[0, 0].legend()
    fig.savefig(folder/"phase.png", dpi=160)
    plt.close(fig)


def evaluate(folder, runs):
    models = [load_policy(run/"best.pt") for run in runs]
    meta, td3 = min(models, key=lambda model: model[0]["cost"])
    for other, _ in models:
        for key in ("plant", "validation", "test", "horizon"):
            if other[key] != meta[key]:
                raise ValueError(f"Os treinos diferem em {key}")
    folder.mkdir(parents=True)
    plant = Pendulum(**meta["plant"])
    initials = np.asarray(meta["test"])
    gain = plant.lqr_gain()

    def lqr(states):
        return -(gain[0]*wrap(states[:, 0]) + gain[1]*states[:, 1])

    (folder/"comparison.json").write_text(json.dumps(dict(best=meta, lqr_gain=gain.tolist(),
                                                           runs=[str(r) for r in runs]), indent=2))
    def step(theta, omega, torque):
        return evaluation_step(plant, theta, omega, torque)

    lqr_x, lqr_u = rollout(plant, initials, lqr, step)
    td3_x, td3_u = rollout(plant, initials, td3, step)
    reference = Reference(plant)
    all_rows, attempts, trajectories = [], [], []
    for i, initial in enumerate(initials):
        guesses = warm_starts(plant, initial, lqr_u[i], td3_u[i], gain)
        candidate, results = reference.solve(initial, guesses)
        chosen_start = candidate[1] if candidate is not None else None
        attempts.extend(dict(case=i+1, selected=row["start"] == chosen_start, **row)
                        for row in results)
        traces = {"LQR": (lqr_x[i], lqr_u[i]), "TD3": (td3_x[i], td3_u[i])}
        archive = dict(time=plant.dt*np.arange(plant.steps+1))
        if candidate is not None:
            ref_cost, start, ref_x, ref_u, optimized, accurate, raw_u = candidate
            traces["IPOPT"] = ref_x, ref_u
            archive.update(ipopt_start=start, ipopt_optimized=optimized, ipopt_raw_u=raw_u,
                           ipopt_dop853=accurate)
        else:
            ref_cost = None
        for method, (xs, us) in traces.items():
            row = metrics(plant, xs, us)
            gap = None if ref_cost is None or ref_cost <= 1e-12 else 100*(row["cost"]/ref_cost-1)
            all_rows.append(dict(case=i+1, theta0=initial[0], omega0=initial[1],
                                 method=method, relative_gap_percent=gap, **row))
            archive.update({f"{method.lower()}_x": xs, f"{method.lower()}_u": us})
        np.savez_compressed(folder/f"case_{i+1:02}.npz", **archive)
        trajectories.append(traces)
        write_csv(folder/"metrics.csv", all_rows)
        write_csv(folder/"ipopt_attempts.csv", attempts)
        print(f"Caso {i+1:02} | J IPOPT={ref_cost} | aceitos={sum(r['accepted'] for r in results)}",
              flush=True)
    plots(folder, plant, initials, trajectories, runs, meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    evaluate(args.output, args.runs)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    selectors = ('--compare', '--config', '--output-dir', '--case')
    if any(arg.split('=', 1)[0] in selectors or arg.split('=', 1)[0].endswith('-weights')
           for arg in sys.argv[1:]):
        import argparse

        here = Path(__file__).resolve().parent
        sys.path[:0] = [str((here / path).resolve()) for path in ['../control_pinn']]
        import politicas as backend
        from execucao import compare

        compare(argparse.ArgumentParser(description=__doc__), backend, 'pendulum',
                ('td3', 'ddpg', 'ipopt'), here / 'pendulo.json', here / 'pesos.json', sys.argv[1:])
    else:
        main()
