"""Plot the lowest validation J1 among the nontrivial action filters."""
import argparse
from pathlib import Path

import numpy as np
import torch

from action_filter_study import A, B, JOBS, SYSTEMS, Cohort, load_actor, plot, read_json, rows, write_csv


def filtered_curve(output, system, condition, algorithm):
    with np.load(output / "traces" / system / condition / algorithm / "illustration.npz") as data:
        alpha = float(data["alpha"])
        label = f"{algorithm.upper()} · α={alpha:g} · $J_1$={float(data['cost']):.3f}"
        yield data["states"], data["actions"], label, "--" if algorithm == "td3" else "-", 1.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    study = args.study
    output = study / "figuras_custo_fisico"
    output.mkdir()
    source = Path(read_json(study / "study.json")["source"])
    selections = []
    for job in JOBS:
        original = study.joinpath(*job)
        candidates = rows(original / "validation_summary.csv")
        baseline = next(r for r in candidates if float(r["alpha"]) == 1.)
        best = min((r for r in candidates if float(r["alpha"]) < 1.),
                   key=lambda r: (float(r["cost"]), -float(r["alpha"])))
        selections.append(dict(system=job[0], condition=job[1], algorithm=job[2],
                               alpha=float(best["alpha"]), validation_cost=float(best["cost"]),
                               unfiltered_validation_cost=float(baseline["cost"])))
    write_csv(output / "selection.csv", selections)
    original_selection = read_json(study / "selection.json")
    for job, selection in zip(JOBS, selections):
        alpha = selection["alpha"]
        original = study.joinpath(*job)
        dest = output.joinpath("traces", *job)
        dest.mkdir(parents=True)
        if alpha == original_selection["/".join(job)]:
            with np.load(original / "selected_10.npz") as trace:
                x, u, proposal = (trace[k][0, 0] for k in ("states", "actions", "proposals"))
            case = next(r for r in rows(original / "test_cases.csv")
                        if (r["seed"], r["replicate"], r["case"], r["variant"]) ==
                        ("10", "0", "0", "selected"))
        else:
            cohort = Cohort(source, output / "traces", job)
            cohort.setup("test")
            actor = load_actor(str(cohort.source / job[2] / "10/best.pt"), cohort.limit, "cpu")
            actor.requires_grad_(False).eval()
            xs, us, proposals = cohort.simulate(actor, alpha)
            case = cohort.cases(xs, us)[0]
            x, u, proposal = xs[0], us[0], proposals[0]
        np.savez_compressed(dest / "illustration.npz", states=x, actions=u, proposals=proposal,
                            cost=float(case["cost"]), alpha=alpha)
    for system in SYSTEMS:
        for group in (A, B):
            plot(output, source, system, group, curves=filtered_curve)


if __name__ == "__main__":
    main()
