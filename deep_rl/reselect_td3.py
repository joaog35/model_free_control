"""Reselect saved TD3 policies using independent long validation and local stability."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluate_td3_full import FIELDS, stability
from td3_study import ROOT, ControlledVanDerPol, load, metrics, rollout, write_csv


def points(seed, domain, per_radius):
    rng = np.random.default_rng(seed)
    rows = []
    while len(rows) < domain:
        x = rng.uniform(-2, 2, 2)
        if np.linalg.norm(x) >= .5:
            rows.append(dict(group="domain", x=x.tolist()))
    for radius in (.1, .01, .001):
        for angle in rng.uniform(0, 2 * np.pi, per_radius):
            rows.append(dict(group="near", radius=radius,
                             x=(radius * np.array([np.cos(angle), np.sin(angle)])).tolist()))
    return dict(seed=seed, points=rows + [dict(group="origin", x=[0., 0.])])


@torch.inference_mode()
def batch_rollout(actor, meta, initials, seconds, check=False, measurement=None, action_filter=None):
    dt, mu, limit = (meta[k] for k in ("dt", "mu", "action_limit"))
    n = round(seconds / dt)
    x = np.asarray(initials, dtype=np.float32)
    states = np.empty((n + 1, len(x), 2), dtype=np.float32)
    actions = np.empty((n, len(x)), dtype=np.float32)
    states[0] = x

    def f(y, u):
        a, b = y.T
        return np.column_stack((b, mu * (1. - a**2) * b - a + u)).astype(np.float32)

    for k in range(n):
        valid = np.isfinite(x).all(axis=1)
        observed = x if measurement is None else x + measurement[k]
        u = actor(torch.from_numpy(np.where(valid[:, None], observed, 0.))).numpy().ravel()
        u[~valid | ~np.isfinite(u)] = np.nan
        if action_filter is not None:
            u = action_filter(u)
        u = np.clip(u, -limit, limit)
        actions[k] = u
        a = f(x, u)
        b = f(x + .5 * dt * a, u)
        c = f(x + .5 * dt * b, u)
        d = f(x + dt * c, u)
        x = x + (dt / 6.) * (a + 2 * b + 2 * c + d)
        x[~np.isfinite(x).all(axis=1) | (np.linalg.norm(x, axis=1) > 100)] = np.nan
        states[k + 1] = x
    if check:
        reference = rollout(actor, meta, initials, seconds)
        for got, expected in zip((states, actions), reference):
            np.testing.assert_allclose(got, expected, atol=2e-6, rtol=2e-6, equal_nan=True)
        return dict(state_error=float(np.max(np.abs(states-reference[0]))),
                    action_error=float(np.max(np.abs(actions-reference[1]))))
    return states, actions


def inventory(source):
    unique, rows = {}, []
    for variant in ("full_A", "full_B", "full_C"):
        for seed in (10, 11, 12):
            for path in sorted((source / variant / str(seed)).rglob("*.pt")):
                c = torch.load(path, map_location="cpu", weights_only=True)
                m, config = c["metadata"], c["config"]
                assert (m["seed"], m["dt"], m["mu"], m["action_limit"]) == (seed, .01, 1., 4.)
                fingerprint = hashlib.sha256()
                for k, tensor in sorted(c["ator"].items()):
                    fingerprint.update(str((k, tensor.dtype, tuple(tensor.shape))).encode())
                    fingerprint.update(tensor.numpy().tobytes())
                runtime = [config.get(k, default) for k, default in (
                    ("centered_actor", False), ("fixed_actor_bn", False), ("origin_radius", 0.))]
                fingerprint.update(json.dumps(runtime).encode())
                key = fingerprint.hexdigest()
                unique.setdefault(key, path)
                rows.append(dict(variant=variant, seed=seed, kind=path.stem,
                                 transitions=m["transitions"], path=str(path), policy_id=key,
                                 duplicate_of=str(unique[key]) if unique[key] != path else "",
                                 config=json.dumps(config), metadata=json.dumps(m)))
    return rows, unique


def archived_inventory(source):
    for path in sorted((source / "roundoff_audit" / "training").glob("*/*.pt")):
        archive = torch.load(path, map_location="cpu", weights_only=True)
        meta = archive["metadata"]
        official = source / "full_C" / str(meta["seed"]) / path.name
        current = torch.load(official, map_location="cpu", weights_only=True)
        identical = all(torch.equal(tensor, current["ator"][key])
                        for key, tensor in archive["ator"].items())
        yield dict(path=str(path), seed=meta["seed"], transitions=meta["transitions"],
                   actor_tensors_equal_to_primary=int(identical),
                   role="pre-correction audit, excluded")


def check_selected(selected, test):
    initials = [test["points"][i]["x"] for i in (0, 1, 30, 46, 62, 78)]
    for seed, candidate in selected.items():
        actor, meta, _ = load(candidate["path"])
        x, u = batch_rollout(actor, meta, initials, 200)
        xx, uu = rollout(actor, meta, initials, 200)
        np.testing.assert_allclose(x, xx, atol=1e-3, rtol=0, equal_nan=True)
        np.testing.assert_allclose(u, uu, atol=1e-3, rtol=0, equal_nan=True)
        yield dict(seed=seed, seconds=200, max_state_error=np.nanmax(np.abs(x - xx)),
                   max_action_error=np.nanmax(np.abs(u - uu)))


def evaluate(trace, meta, data, h):
    initials = [p["x"] for p in data["points"]]
    rows = metrics(trace, meta, initials, h)
    n = round(h / meta["dt"])
    x, _ = trace
    for i, (r, p) in enumerate(zip(rows, data["points"])):
        norm = np.linalg.norm(x[:n + 1, i].astype(float), axis=1)
        radius = np.linalg.norm(p["x"])
        r.update(group=p["group"], radius=p.get("radius"),
                 tail_norm_max=float("inf") if r["failed"] else norm[n - n//5:n].max(),
                 peak_norm=float("inf") if r["failed"] else norm.max(),
                 peak_growth=(float("inf") if r["failed"] else norm.max()) / radius if radius else None,
                 end_growth=(float("inf") if r["failed"] else norm[-1]) / radius if radius else None,
                 settled=int(not r["failed"] and norm[n-n//5:].max() <= .001))
    return rows


def groups(rows):
    for group in ("domain", "near", "origin", "r_0.1", "r_0.01", "r_0.001"):
        subset = [r for r in rows if (r["radius"] == float(group[2:])
                  if group.startswith("r_") else r["group"] == group)]
        values = {k: np.mean(v) for k in FIELDS
                  if (v := [r[k] for r in subset if r.get(k) is not None])}
        yield dict(group=group, count=len(subset), failures=sum(r["failed"] for r in subset),
                   settled=sum(r["settled"] for r in subset), **values)


def plots(out, trajectories, data):
    colors = dict(A_best="#80522b", B_best="#1865a4", C_best="#c64b29",
                  C_last="#16835a", C_selected="#7756a3")
    for seed in (10, 11, 12):
        fig, axes = plt.subplots(3, 2, figsize=(11, 8), layout="constrained")
        zoom, axz = plt.subplots(3, 1, figsize=(9, 8), sharex=True, layout="constrained")
        for (label, s), (x, u) in trajectories.items():
            if s != seed or label == "C_selected" and (("C_last", seed) in trajectories
                     and trajectories["C_last", seed][0] is x):
                continue
            t = .01 * np.arange(len(x))
            xx, uu = x[:, 0], u[:, 0]
            norm = np.linalg.norm(xx, axis=1)
            J = np.r_[0, np.cumsum(.01 * (2 * norm[:-1].astype(float)**2 + uu.astype(float)**2))]
            for ax, y in zip(axes.flat, (xx[:, 0], xx[:, 1], uu, norm, J)):
                ax.plot(t[:len(y)], y, label=label, color=colors[label], lw=1)
            axes.flat[-1].plot(*xx.T, color=colors[label], lw=1)
            for ax, radius in zip(axz, (.1, .01, .001)):
                idx = [i for i, p in enumerate(data["points"]) if p.get("radius") == radius]
                a = np.linalg.norm(x[:, idx], axis=2) / radius
                ax.semilogy(t, np.maximum(np.median(a, axis=1), 1e-10), label=label,
                            color=colors[label])
                ax.fill_between(t, np.maximum(a.min(axis=1), 1e-10),
                                np.maximum(a.max(axis=1), 1e-10), color=colors[label], alpha=.10)
                ax.set(ylabel=f"‖x‖ / {radius:g}", xlim=(0, 80))
        for ax, name in zip(axes.flat, ("Posição", "Velocidade", "Controle",
                                            "Norma do estado", "Custo acumulado", "Retrato de fase")):
            ax.set_title(name)
            ax.grid(alpha=.2)
        for ax in list(axes.flat)[:5]:
            ax.set_xlabel("Tempo (s)")
        axes.flat[-1].set(xlabel="x₁", ylabel="x₂")
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f"Seed {seed} · estado de domínio {np.round(data['points'][0]['x'], 3)}")
        fig.savefig(out / f"trajetorias_seed{seed}.png", dpi=150)
        axz[0].legend(fontsize=8)
        axz[-1].set_xlabel("Tempo (s)")
        zoom.suptitle(f"Seed {seed} · perturbações, mediana e faixa")
        zoom.savefig(out / f"perturbacoes_seed{seed}.png", dpi=150)
        plt.close(fig)
        plt.close(zoom)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT / "results_td3_full")
    p.add_argument("--output", type=Path, default=ROOT / "results_td3_reselection")
    args = p.parse_args()
    torch.set_num_threads(1)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    inv, unique = inventory(args.source.resolve())
    write_csv(out / "inventory.csv", inv)
    write_csv(out / "archived_checkpoints.csv", list(archived_inventory(args.source.resolve())))
    local, fd, checks = {}, [], []
    for key, path in unique.items():
        actor, meta, _ = load(path)
        row, diff = stability(actor, meta)
        plant = ControlledVanDerPol(dt=meta["dt"], mu=meta["mu"])
        end, _ = plant.passo(row["u_origin"])
        row.update(F_cl_0_x1=end[0], F_cl_0_x2=end[1])
        if "spectral_radius" in row:
            row["log_rho_per_second"] = np.log(row["spectral_radius"]) / meta["dt"]
        local[key] = row
        fd.extend(dict(policy_id=key, **r) for r in diff)
        checks.append(dict(policy_id=key, **batch_rollout(actor, meta, [[1, .5], [.007, -.003], [0, 0]], 2, check=True)))
    write_csv(out / "stability.csv", [{**{k:v for k,v in r.items() if k not in ("config","metadata")},
                                       **local[r["policy_id"]]} for r in inv])
    write_csv(out / "finite_differences.csv", fd)
    write_csv(out / "simulator_check.csv", checks)
    validation = points(93017, 12, 8)
    (out / "validation.json").write_text(json.dumps(validation, indent=2))
    scores, val_rows, selected = [], [], {}
    validation_cache = {}
    for r in (r for r in inv if r["variant"] == "full_C"):
        key = r["policy_id"]
        if key not in validation_cache:
            actor, meta, _ = load(unique[key])
            trace = batch_rollout(actor, meta, [p["x"] for p in validation["points"]], 80)
            validation_cache[key] = evaluate(trace, meta, validation, 80)
        rows = validation_cache[key]
        grouped = {g["group"]: g for g in groups(rows)}
        score = .5 * sum(grouped[g]["cost"] + 4 * grouped[g]["tail_cost_rate"] for g in ("domain","near"))
        failures = sum(x["failed"] for x in rows)
        eligible = not failures and local[key]["classification"] == "locally_stable"
        info = {k:r[k] for k in ("seed","kind","transitions","path","policy_id")}
        val_rows.extend(dict(**info, **x) for x in rows)
        scores.append(dict(**info, eligible=int(eligible), failures=failures, score=score,
                           classification=local[key]["classification"],
                           domain_cost=grouped["domain"]["cost"], near_cost=grouped["near"]["cost"],
                           domain_rate=grouped["domain"]["tail_cost_rate"], near_rate=grouped["near"]["tail_cost_rate"]))
        if eligible and (r["seed"] not in selected or score < selected[r["seed"]]["score"]):
            selected[r["seed"]] = scores[-1]
    write_csv(out / "validation_trajectories.csv", val_rows)
    write_csv(out / "validation_scores.csv", scores)
    (out / "selection.json").write_text(json.dumps({s:selected.get(s) for s in (10,11,12)}, indent=2))
    print("Seleção concluída", list(selected), flush=True)
    test = points(74183, 30, 16)
    (out / "test.json").write_text(json.dumps(test, indent=2))
    refs = [(f'{r["variant"][-1]}_{r["kind"]}', r) for r in inv
            if r["kind"] == "best" or r["variant"] == "full_C" and r["kind"] == "last"]
    refs.extend(("C_selected", r) for r in selected.values())
    extended = {r["policy_id"] for r in selected.values()}
    cache, trajectories, final, group_rows = {}, {}, [], []
    for label, r in refs:
        key = r["policy_id"]
        if key not in cache:
            actor, meta, _ = load(unique[key])
            trace = batch_rollout(actor, meta, [p["x"] for p in test["points"]], 200 if key in extended else 80)
            cache[key] = (trace, meta)
            np.savez_compressed(out / f"trace_{key[:12]}.npz", states=trace[0], actions=trace[1])
        trace, meta = cache[key]
        trajectories[label, r["seed"]] = trace
        for h in (20, 80, 200) if label == "C_selected" else (20, 80):
            base = dict(reference=label, seed=r["seed"], horizon=h, policy_id=key)
            rows = evaluate(trace, meta, test, h)
            final.extend(dict(**base, **x) for x in rows)
            group_rows.extend(dict(**base, **g) for g in groups(rows))
        print("Teste concluído", label, r["seed"], flush=True)
    write_csv(out / "test_trajectories.csv", final)
    write_csv(out / "test_groups.csv", group_rows)
    summary = []
    for label, h, group in sorted({(r["reference"],r["horizon"],r["group"]) for r in group_rows}):
        rr = [r for r in group_rows if (r["reference"],r["horizon"],r["group"]) == (label,h,group)]
        results = dict(reference=label, horizon=h, group=group, seeds=len(rr),
                       failed_seeds=sum(bool(r["failures"]) for r in rr), failures=sum(r["failures"] for r in rr),
                       settled=sum(r["settled"] for r in rr), count=sum(r["count"] for r in rr))
        for field in FIELDS:
            v = [r[field] for r in rr if field in r]
            if v:
                results[field+"_mean"] = np.mean(v)
                results[field+"_sd"] = np.std(v, ddof=1) if len(v)>1 and np.isfinite(v).all() else None
        summary.append(results)
    write_csv(out / "test_summary.csv", summary)
    plots(out, trajectories, test)
    write_csv(out / "simulator_check_200s.csv", list(check_selected(selected, test)))


if __name__ == "__main__":
    main()
