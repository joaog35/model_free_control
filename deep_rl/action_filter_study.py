"""Frozen-policy closed-loop action EMA study with paired sensor streams."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
import torch

from compare_ddpg_td3 import ROOT, SEEDS, read_json, write_json
from eval_controler import load_actor
from evaluate_ddpg_td3 import pendulum_cases
from evaluate_measurement_noise import (A, B, FIELDS, nominal_reference, sd,
                                        test_data, trajectory_title, vdp_nominal_reference)
from measurement_noise_study import CONDITIONS, SYSTEMS, noise_bank, pend_trace
from pendulum_evaluate import draw_time_panels, evaluation_step
from pendulum_td3 import Pendulum
from reselect_td3 import batch_rollout, evaluate
from reuse_td3_comparison import rows
from td3_study import write_csv

ALPHAS = (1., .8, .5, .2)
METHODS = ("td3", "ddpg")
METRICS = (*FIELDS, "smoothness")
SOURCE = ROOT / "results_ddpg_td3_measurement_noise"
JOBS = [(s, c, a) for s in SYSTEMS for c in CONDITIONS for a in METHODS]


class ActionEMA:
    def __init__(self, alpha, limit):
        self.alpha = alpha
        self.limit = limit
        self.previous = None
        self.proposals = []

    def __call__(self, proposed):
        self.proposals.append(proposed.copy())
        command = proposed
        if self.previous is not None and self.alpha != 1.:
            command = (1.-self.alpha)*self.previous + self.alpha*proposed
        self.previous = np.clip(command, -self.limit, self.limit)
        return self.previous


class Cohort:
    def __init__(self, source, output, job):
        self.system, self.condition, self.algorithm = job
        self.source = source / self.system / self.condition
        self.folder = output / self.system / self.condition / self.algorithm
        self.runs = {s: read_json(self.source / self.algorithm / str(s) / "run.json") for s in SEEDS}
        self.run = self.runs[SEEDS[0]]
        self.vdp = self.system == "vdp"
        self.meta = self.run["metadata"] if self.vdp else self.run["plant"]
        self.dt = self.meta["dt"]
        self.seconds = self.run["validation_seconds"] if self.vdp else self.meta["T"]
        self.limit = self.meta["action_limit"] if self.vdp else self.meta["u_max"]

    def setup(self, stage):
        if stage == "test":
            points = test_data(self.system)["points"]
        elif self.vdp:
            points = self.run["validation"]["points"]
        else:
            points = [dict(x=x, group="validation") for x in self.run["validation"]]
        initial = np.asarray([p["x"] for p in points])
        sensor = self.run["measurement"]
        seed, reps, noise = noise_bank(self.system, stage, sensor["enabled"], np.asarray(sensor["sigma"]),
                                       round(self.seconds/self.dt), len(initial))
        protocol = dict(initials=initial.tolist(), dt=self.dt, seconds=self.seconds,
                        measurement_seed=seed, replicates=reps, gamma=self.meta["gamma"],
                        measurement_enabled=sensor["enabled"], sigma=sensor["sigma"],
                        measurement_sha256=hashlib.sha256(noise.tobytes()).hexdigest() if noise is not None else None)
        if stage == "validation" and noise is not None:
            assert seed == sensor["validation_seed"] and reps == sensor["validation_replicates"]
        if stage == "test":
            expected = read_json(self.source / "evaluation/protocol.json")
            assert all(protocol[k] == expected.get(k) for k in
                       ("initials", "dt", "seconds", "replicates", "gamma", "measurement_sha256"))
            assert seed == expected["test_seed"]
        self.reps, self.points, self.noise = reps, points, noise
        self.initials = np.tile(initial, (reps, 1))
        self.stage = stage
        write_json(self.folder / f"{stage}_protocol.json", protocol)

    def simulate(self, actor, alpha):
        filter_ = ActionEMA(alpha, self.limit)
        if self.vdp:
            trace = batch_rollout(actor, self.meta, self.initials, self.seconds,
                                  measurement=self.noise, action_filter=filter_)
            states, applied = trace[0].transpose(1, 0, 2), trace[1].T
        else:
            plant = Pendulum(**self.meta)
            step = plant.rk4 if self.stage == "validation" else partial(evaluation_step, plant)
            states, applied = pend_trace(actor, plant, self.initials, self.noise, step, filter_)
        proposed = np.stack(filter_.proposals).T
        np.testing.assert_array_equal(applied[:, 0], np.clip(proposed[:, 0], -self.limit, self.limit))
        return states, applied, proposed

    def cases(self, states, applied):
        if self.vdp:
            results = evaluate((states.transpose(1, 0, 2), applied.T), self.meta,
                               dict(points=self.points*self.reps), self.seconds)
            for r in results:
                r.update(success=r["settled"], effort=r["control_cost"],
                         score=r["cost"] + 4*r["tail_cost_rate"])
        else:
            results = list(pendulum_cases(Pendulum(**self.meta), self.initials, states, applied))
        smoothness = np.mean(np.diff(applied.astype(np.float64), axis=1)**2, axis=1)
        for i, r in enumerate(results):
            rep, case = divmod(i, len(self.points))
            r.update(replicate=rep, case=case, group=self.points[case]["group"],
                     smoothness=float("inf") if r["failed"] else smoothness[i])
        return results

    def validate_alpha_one(self, actor):
        states, actions, _ = self.simulate(actor, 1.)
        if self.vdp:
            x, u = batch_rollout(actor, self.meta, self.initials, self.seconds, measurement=self.noise)
            x, u = x.transpose(1, 0, 2), u.T
        else:
            plant = Pendulum(**self.meta)
            x, u = pend_trace(actor, plant, self.initials, self.noise, plant.rk4)
        return assert_trace((states, actions), (x, u))


def assert_trace(actual, expected):
    errors = []
    for a, b in zip(actual, expected):
        np.testing.assert_allclose(a, b, atol=2e-6, rtol=2e-6, equal_nan=True)
        finite = np.isfinite(b)
        errors.append(float(np.max(abs(a[finite]-b[finite]), initial=0.)))
    return dict(max_state_error=errors[0], max_action_error=errors[1])


def cost_average(sample, field):
    return float(np.mean([r[field] for r in sample]))


def summary(details, by, vdp_validation=False):
    all_rows, seed_rows = [], []
    for key in dict.fromkeys(r[by] for r in details):
        cases = [r for r in details if r[by] == key]
        local = []
        for seed in SEEDS:
            pool = [r for r in cases if r["seed"] == seed]
            row = {by: key, "seed": seed, "alpha": pool[0]["alpha"],
                   **{m: cost_average(pool, m) for m in METRICS}}
            if vdp_validation:
                row["score"] = float(np.mean([cost_average([r for r in pool if r["group"] == g], "score")
                                              for g in ("domain", "near")]))
            seed_rows.append(row)
            local.append(row)
        grouped = {}
        for r in cases:
            grouped.setdefault((r["seed"], r["case"]), []).append(r)
        row = {by: key, "alpha": cases[0]["alpha"], "rollouts": len(cases),
               "failures": sum(r["failed"] for r in cases)}
        for m in (*METRICS, *(("score",) if vdp_validation else ())):
            values = [r[m] for r in local]
            row[m] = float(np.mean(values))
            row[m+"_seed_sd"] = sd(values)
            row[m+"_noise_sd"] = float(np.mean([sd([r[m] for r in g]) for g in grouped.values()]))
        all_rows.append(row)
    return all_rows, seed_rows


def worker(job, source, output, stage):
    torch.set_num_threads(1)
    cohort = Cohort(source, output, job)
    folder = cohort.folder
    if stage == "validation":
        folder.mkdir(parents=True)
        models = folder / "model_configs"
        models.mkdir()
        sources = []
        for seed in SEEDS:
            path = cohort.source / cohort.algorithm / str(seed) / "best.pt"
            shutil.copyfile(path.with_name("run.json"), models / f"{seed}.json")
            sources.append(dict(seed=seed, checkpoint=str(path.relative_to(source)),
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        write_json(folder / "models.json", sources)
        variants = [(a, a) for a in ALPHAS]
    else:
        alpha = read_json(output / "selection.json")["/".join(job)]
        variants = [("original", 1.), ("selected", alpha)]
    cohort.setup(stage)
    details, checks = [], []
    field = "alpha" if stage == "validation" else "variant"
    for seed in SEEDS:
        model_path = cohort.source / cohort.algorithm / str(seed) / "best.pt"
        actor = load_actor(str(model_path), cohort.limit, "cpu").requires_grad_(False).eval()
        if stage == "validation" and seed == SEEDS[0]:
            checks.append(dict(seed=seed, **cohort.validate_alpha_one(actor)))
        for key, alpha in variants:
            states, applied, proposed = cohort.simulate(actor, alpha)
            cases = cohort.cases(states, applied)
            if stage in ("validation", "test"):
                shape = cohort.reps, len(cohort.points), applied.shape[1]
                xs, us, vs = (states.reshape(*shape[:2], shape[2]+1, 2),
                              applied.reshape(shape), proposed.reshape(shape))
                if key == "original":
                    path = cohort.source / "evaluation" / f"{cohort.algorithm}_{seed}_best.npz"
                    with np.load(path) as previous:
                        check = assert_trace((xs, us), (previous["states"], previous["actions"]))
                    previous_rows = [r for r in rows(cohort.source / "evaluation/cases.csv")
                                     if (r["algorithm"], r["seed"], r["checkpoint"]) ==
                                     (cohort.algorithm, str(seed), "best")]
                    for m in FIELDS:
                        np.testing.assert_allclose([r[m] for r in cases], [float(r[m]) for r in previous_rows],
                                                   atol=2e-6, rtol=2e-6, equal_nan=True)
                    checks.append(dict(seed=seed, **check))
                name = f"validation_alpha_{alpha:g}_{seed}" if stage == "validation" else f"{key}_{seed}"
                np.savez_compressed(folder / f"{name}.npz", states=xs, actions=us, proposals=vs)
            details.extend(dict(seed=seed, alpha=alpha, variant=key, **r) for r in cases)
    table, by_seed = summary(details, field, cohort.vdp and stage == "validation")
    write_csv(folder / f"{stage}_cases.csv", details)
    write_csv(folder / f"{stage}_summary.csv", table)
    write_csv(folder / f"{stage}_seeds.csv", by_seed)
    write_json(folder / f"{stage}_alpha1_check.json", checks)
    if stage == "validation":
        rank = (lambda r: (r["failures"], r["score"])) if cohort.vdp else (lambda r: (r["discounted_cost"],))
        return "/".join(job), min(table, key=rank)["alpha"]
    return "/".join(job), "testado"


def comparison_curves(output, system, condition, algorithm):
    path = output / system / condition / algorithm
    test = rows(path / "test_cases.csv")
    for variant, style, opacity in (("original", ":", .78), ("selected", "-", 1.)):
        with np.load(path / f"{variant}_10.npz") as data:
            x, u = data["states"][0, 0], data["actions"][0, 0]
        row = next(r for r in test if (r["seed"], r["replicate"], r["case"], r["variant"]) ==
                   ("10", "0", "0", variant))
        label = f"{algorithm.upper()} {'original' if variant == 'original' else 'selecionado'} · α={float(row['alpha']):g}"
        yield x, u, label, style, opacity


def plot(output, source, system, conditions, curves=comparison_curves):
    fig, axes = plt.subplots(3, 2, figsize=(11, 7.4), sharex=True, sharey="row", layout="constrained")
    colors = {"td3": "tab:green", "ddpg": "tab:blue"}
    for column, condition in zip(axes.T, conditions):
        base = source / system / condition
        protocol = read_json(base / "evaluation/protocol.json")
        run = read_json(base / "td3/10/run.json")
        gamma = protocol["gamma"]
        initial = protocol["initials"][0]
        time = np.arange(round(protocol["seconds"]/protocol["dt"])+1)*protocol["dt"]
        for algorithm in ("ddpg", "td3"):
            for x, u, label, style, opacity in curves(output, system, condition, algorithm):
                draw_time_panels(column, time, x, u, colors[algorithm], label, style)
                for ax in column:
                    ax.lines[-1].set_alpha(opacity)
        if system == "vdp":
            ref = vdp_nominal_reference(source, condition)
            if ref is not None:
                draw_time_panels(column, time, *ref[:2], "tab:orange", "IPOPT nominal")
        else:
            ref = nominal_reference(gamma, run["plant"], initial, local_folder=base)
            if ref is not None:
                draw_time_panels(column, time, *ref, "tab:orange", "IPOPT nominal")
        column[0].set_title(rf"$\gamma = {gamma:g}$")
        column[0].legend(fontsize=7, loc="best")
        column[2].set(xlabel="Tempo (s)", xlim=(0, protocol["seconds"]))
    labels = (r"$\theta$ (rad)", r"$\omega$ (rad/s)", r"$u$ (N$\cdot$m)") if system == "pendulum" else ("$x_1$", "$x_2$", "$u$")
    for ax, label in zip(axes[:, 0], labels):
        ax.set_ylabel(label)
    for ax in axes.flat:
        ax.grid(alpha=.22)
    fig.suptitle(trajectory_title(system, run, protocol, initial), fontsize=11)
    fig.savefig(output / f"{system}_{conditions[0][0]}.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--resume-test", action="store_true",
                        help="Complete missing test cohorts using the frozen selection")
    a = parser.parse_args()
    if a.resume_test:
        settings = read_json(a.output / "study.json")
        if settings["source"] != str(a.source.resolve()):
            parser.error("Use a mesma origem da validação")
        selection = read_json(a.output / "selection.json")
        if set(selection) != {"/".join(job) for job in JOBS} or any(v not in ALPHAS for v in selection.values()):
            parser.error("A seleção validada está incompleta")
    else:
        a.output.mkdir(parents=True)
        write_json(a.output / "study.json", dict(source=str(a.source.resolve()), alphas=ALPHAS, seeds=SEEDS,
                                                 initialization="primeira proposta", workers=a.workers,
                                                 architectures_frozen=True, exploration_noise=False))
    shutil.copyfile(__file__, a.output / "action_filter_study.py")
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        if not a.resume_test:
            selection = dict(pool.map(partial(worker, source=a.source, output=a.output, stage="validation"), JOBS))
            write_json(a.output / "selection.json", selection)
            print("Seleção congelada", selection, flush=True)
        pending = [job for job in JOBS
                   if not (a.output.joinpath(*job) / "test_alpha1_check.json").exists()]
        for result in pool.map(partial(worker, source=a.source, output=a.output, stage="test"), pending):
            print(result, flush=True)
    for system in SYSTEMS:
        for group in (A, B):
            plot(a.output, a.source, system, group)


if __name__ == "__main__":
    main()
