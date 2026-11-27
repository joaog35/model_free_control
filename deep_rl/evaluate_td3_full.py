"""Long deterministic evaluations and sampled-data linearization for the full TD3 study."""
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from td3_study import ROOT, TEST, ControlledVanDerPol, load, metrics, rollout, write_csv

HORIZONS = (20., 40., 80.)
DIRECTIONS = np.stack((np.cos(np.arange(8) * np.pi / 4), np.sin(np.arange(8) * np.pi / 4)), axis=1)
INITIALS = TEST + [(radius * direction).tolist()
                   for radius in (.1, .01, .001) for direction in DIRECTIONS]
FIELDS = ("cost", "state_cost", "control_cost", "tail_norm", "tail_norm_max",
          "tail_cost_rate", "tail_state_std", "saturation", "end_norm", "peak_norm",
          "peak_growth", "end_growth", "origin_action")


def full_metrics(trace, meta, horizon):
    states, _ = trace
    steps = round(horizon / meta["dt"])
    rows = metrics(trace, meta, INITIALS, horizon)
    for i, row in enumerate(rows):
        norm = np.linalg.norm(states[:steps + 1, i].astype(np.float64), axis=1)
        radius = float(np.hypot(*INITIALS[i]))
        group = ("origin" if radius == 0 else "near"
                 if i >= len(TEST) or radius < .1 else "domain")
        peak = float("inf") if row["failed"] else norm.max()
        row.update(
            group=group, initial_radius=radius,
            grid_radius=("", .1, .01, .001)[0 if i < len(TEST) else 1 + (i - len(TEST)) // 8],
            peak_norm=peak,
            peak_growth=peak / radius if radius else None,
            end_growth=(float("inf") if row["failed"] else norm[-1]) / radius if radius else None,
            tail_norm_max=(float("inf") if row["failed"] else norm[steps - steps // 5:steps].max()),
            first_failed_sample=int(np.flatnonzero(~np.isfinite(norm))[0]) if row["failed"] else None,
        )
    return rows


def differentiable_rk4(x, u, dt, mu):
    """Same constant action and RK4 stages as VanDerPolControlado.passo, in float64."""
    def dynamics(state):
        x1, x2 = state.unbind()
        return torch.stack((x2, mu * (1 - x1.square()) * x2 - x1 + u))
    k1 = dynamics(x)
    k2 = dynamics(x + .5 * dt * k1)
    k3 = dynamics(x + .5 * dt * k2)
    k4 = dynamics(x + dt * k3)
    return x + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)


def spectral_radius(jac):
    return float(np.abs(np.linalg.eigvals(jac)).max())


def stability(actor, meta):
    actor64 = copy.deepcopy(actor).double().eval()
    origin = torch.zeros(2, dtype=torch.float64)
    dt, mu = meta["dt"], meta["mu"]

    def act64(x):
        return actor64(x.unsqueeze(0)).reshape(())

    def map64(x):
        return differentiable_rk4(x, act64(x), dt, mu)

    plant = ControlledVanDerPol(dt=dt, mu=mu)

    @torch.no_grad()
    def map32(x):
        obs = plant.resetar(x)
        u = actor(torch.from_numpy(obs).unsqueeze(0)).reshape(()).item()
        return plant.passo(np.float32(u))[0].astype(np.float64)

    with torch.no_grad():
        origin_action = float(actor(origin.float()[None]).item())
        residual = float(np.linalg.norm(map32(origin.numpy())))
        row = dict(u_origin=origin_action, map_origin_norm=residual,
                   equilibrium=int(origin_action == 0. and residual == 0.))
    if not row["equilibrium"]:
        return {**row, "classification": "origin_not_equilibrium"}, []

    jac = torch.autograd.functional.jacobian(map64, origin).detach().numpy()
    gain = torch.autograd.functional.jacobian(act64, origin).detach().numpy()
    eig = sorted(np.linalg.eigvals(jac), key=lambda z: (z.real, z.imag))
    rho = spectral_radius(jac)
    fd_rows = []
    for step in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
        offsets = torch.eye(2, dtype=torch.float64) * step
        with torch.no_grad():
            plus = np.stack([map64(x).numpy() for x in offsets], axis=1)
            minus = np.stack([map64(-x).numpy() for x in offsets], axis=1)
            zero = map64(origin).numpy()[:, None]
            d32 = np.column_stack([(map32(x.numpy()) - map32(-x.numpy())) / (2 * step)
                                   for x in offsets])
        fd = (plus - minus) / (2 * step)
        sided_error = max(np.max(np.abs((plus - zero) / step - jac)),
                          np.max(np.abs((zero - minus) / step - jac)))
        fd_rows.append(dict(step=step, jacobian_fd64=json.dumps(fd.tolist()),
                            jacobian_fd32=json.dumps(d32.tolist()), rho_fd64=spectral_radius(fd),
                            rho_fd32=spectral_radius(d32), fd64_max_error=np.max(np.abs(fd - jac)),
                            fd32_max_error=np.max(np.abs(d32 - jac)), sided64_max_error=sided_error))
    # Reject a kink or a discrepancy in the linearization near the equilibrium.
    error = max(r["sided64_max_error"] for r in fd_rows[-2:])
    # Very small float32 offsets lose the logit difference to cancellation.
    # Among the larger offsets that are already local in float64, use the
    # one that best agrees with the full autodiff Jacobian in float32.
    eligible = [r for r in fd_rows[:3] if r["fd64_max_error"] <= 1e-5]
    check = min(eligible, key=lambda r: r["fd32_max_error"], default=None)
    tolerance = max(1e-6, 2 * abs(check["rho_fd32"] - rho)) if check else None
    if tolerance is None or error > 1e-5 or abs(rho - 1) <= tolerance:
        classification = "inconclusive"
    else:
        classification = "locally_stable" if rho < 1 else "locally_unstable"
    row.update(du_dx1=gain[0], du_dx2=gain[1], jacobian=json.dumps(jac.tolist()),
               eig1_real=eig[0].real, eig1_imag=eig[0].imag,
               eig2_real=eig[1].real, eig2_imag=eig[1].imag, spectral_radius=rho,
               rho_margin=tolerance, fd32_reference_step=check["step"] if check else None,
               sided64_error=error, classification=classification)
    return row, fd_rows


def evaluate_checkpoint(path, directory, variant, seed, checkpoint_kind="best"):
    actor, meta, config = load(path)
    trace = rollout(actor, meta, INITIALS, HORIZONS[-1])
    info = dict(variant=variant, seed=seed, checkpoint_kind=checkpoint_kind)
    rows = [{**info, **r} for horizon in HORIZONS for r in full_metrics(trace, meta, horizon)]
    local, fd_rows = stability(actor, meta)
    directory.mkdir(parents=True, exist_ok=True)
    write_csv(directory / "trajectories.csv", rows)
    write_csv(directory / "stability.csv", [{**info, **local}])
    write_csv(directory / "finite_differences.csv", [{**info, **r} for r in fd_rows])
    np.savez_compressed(directory / "trace.npz", states=trace[0], actions=trace[1])
    (directory / "evaluation.json").write_text(json.dumps(
        dict(**info, checkpoint=str(path), metadata=meta, config=config,
             initials=INITIALS, horizons=HORIZONS), indent=2))


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def build_tables(output):
    evaluations = sorted(output.glob("*/*/*/trajectories.csv"))
    trajectories = [r for p in evaluations for r in read_csv(p)]
    local = [r for p in evaluations for r in read_csv(p.with_name("stability.csv"))]
    fd = [r for p in evaluations for r in read_csv(p.with_name("finite_differences.csv"))]
    write_csv(output / "trajectories.csv", trajectories)
    write_csv(output / "stability.csv", local)
    write_csv(output / "finite_differences.csv", fd)
    individual = []
    for variant, seed, kind, horizon in sorted({(r["variant"], r["seed"], r["checkpoint_kind"],
                                                 float(r["seconds"])) for r in trajectories}):
        subset = [r for r in trajectories if (r["variant"], r["seed"], r["checkpoint_kind"],
                                               float(r["seconds"])) == (variant, seed, kind, horizon)]
        for group in ("domain", "near", "origin", "non_origin", "r_0.1", "r_0.01", "r_0.001"):
            if group == "non_origin":
                rows = [r for r in subset if r["group"] != "origin"]
            elif group.startswith("r_"):
                rows = [r for r in subset if r["grid_radius"] == group[2:]]
            else:
                rows = [r for r in subset if r["group"] == group]
            fields = {k: mean(float(r[k]) for r in rows if r[k] != "")
                      for k in FIELDS if any(r[k] != "" for r in rows)}
            individual.append(dict(variant=variant, seed=int(seed), checkpoint_kind=kind,
                                   seconds=horizon, group=group, count=len(rows),
                                   failures=sum(int(r["failed"]) for r in rows), **fields))
    write_csv(output / "per_seed.csv", individual)
    summary = []
    keys = ("variant", "checkpoint_kind", "seconds", "group")
    for values in sorted({tuple(r[k] for k in keys) for r in individual}):
        group = [r for r in individual if tuple(r[k] for k in keys) == values]
        fields = {}
        for k in FIELDS:
            a = [r[k] for r in group if k in r]
            if a:
                fields[k + "_mean"] = mean(a)
                fields[k + "_sd"] = stdev(a) if len(a) > 1 and np.isfinite(a).all() else None
        summary.append(dict(zip(keys, values), seeds=len(group),
                            failed_seeds=sum(r["failures"] > 0 for r in group),
                            failures=sum(r["failures"] for r in group), **fields))
    write_csv(output / "summary.csv", summary)


def write_run_summary(root, output):
    rows = []
    resolved = {}
    for variant in ("full_A", "full_B", "full_C"):
        for seed in (10, 11, 12):
            run = root / variant / str(seed)
            info_path = run / "run.json"
            if not (run / "last.pt").exists():
                continue
            info = json.loads(info_path.read_text())
            metadata = {k: v for k, v in info["metadata"].items() if k != "seed"}
            effective = {**metadata, **info["config"]}
            if effective != resolved.setdefault(variant, effective):
                raise ValueError(f"Resolved settings vary between seeds in {variant}")
            validation = read_csv(run / "validation.csv")
            best = min(validation, key=lambda r: (int(r["failures"]), validation_score(r)))
            last = validation[-1]
            checkpoint = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
            selected = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
            if (checkpoint["metadata"]["transitions"] != 250000
                    or checkpoint["total_updates"] != 249001
                    or selected["metadata"]["transitions"] != int(best["transitions"])
                    or len(validation) != 50):
                raise ValueError(f"Unexpected update or checkpoint counts in {run}")
            rows.append(dict(variant=variant, seed=seed, budget=info["budget"],
                             gpu=info["gpu"], device=info["device"], hardware=info["hardware"],
                             **info["config"],
                             collection=info["metadata"]["horizon"],
                             transitions=int(best["transitions"]),
                             validation_score=validation_score(best),
                             best_cost=best["cost"], best_rate=best["tail_cost_rate"],
                             last_cost=last["cost"], last_rate=last["tail_cost_rate"],
                             updates=checkpoint["total_updates"]))
    if len(resolved) == 3:
        def differences(a, b):
            return {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
        if differences(resolved["full_B"], resolved["full_C"]) != {"centered_actor"}:
            raise ValueError("B and C must differ only in actor centering")
        allowed = {"horizon", "critic_weight_decay", "policy_noise", "fixed_actor_bn"}
        if differences(resolved["full_A"], resolved["full_B"]) != allowed:
            raise ValueError("A and B have unexpected differences")
    write_csv(output / "runs.csv", rows)


def validation_score(row):
    return float(row["cost"]) + 4 * float(row["tail_cost_rate"])


def evaluate_batch(root, output, include_full, include_historical, completed_only):
    jobs = []
    if include_full:
        for variant in ("full_A", "full_B", "full_C"):
            for seed in (10, 11, 12):
                if completed_only and not (root / variant / str(seed) / "last.pt").is_file():
                    continue
                for kind in ("best", "last"):
                    jobs.append((root / variant / str(seed) / f"{kind}.pt", variant, seed, kind))
    if include_historical:
        jobs.append((ROOT / "td3_vdp.pt", "historical_mu015_gamma099", 10, "last"))
        for seed in (10, 11):
            for code in ("09", "1"):
                jobs.append((ROOT / f"td3_vdp_mu1_gamma{code}_seed{seed}.pt",
                             f"historical_gamma{code}", seed, "last"))
        for seed in (10, 11, 12):
            jobs.append((ROOT / "results_td3_study" / "no_wd_origin" / str(seed) / "best.pt",
                         "prior_20k_origin", seed, "best"))
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures = {}
        for path, variant, seed, kind in jobs:
            dest = output / variant / str(seed) / kind
            if (dest / "evaluation.json").exists():
                continue
            if not path.is_file():
                raise FileNotFoundError(path)
            futures[executor.submit(evaluate_checkpoint, path, dest, variant, seed, kind)] = path
        for future, path in futures.items():
            future.result()
            print(f"Evaluated {path}", flush=True)


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "results_td3_full")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--variant")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--kind", default="best")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--historical", action="store_true")
    parser.add_argument("--completed-only", action="store_true")
    args = parser.parse_args()
    out = args.root / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    if args.checkpoint:
        if args.variant is None or args.seed is None:
            parser.error("--checkpoint requires --variant and --seed")
        dest = out / args.variant / str(args.seed) / args.kind
        evaluate_checkpoint(args.checkpoint, dest, args.variant, args.seed, args.kind)
    if args.full or args.historical:
        evaluate_batch(args.root, out, args.full, args.historical, args.completed_only)
    if args.summarize:
        build_tables(out)
        write_run_summary(args.root, out)


if __name__ == "__main__":
    main()
