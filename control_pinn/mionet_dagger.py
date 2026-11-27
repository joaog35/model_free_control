"""Resumable DAgger labels on frozen-policy FEM rollouts and actor-only mixing."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from magnetic_diffusion_numeric import solve_magnetic_ipopt
from operator_data import save_npz


def checkpoint_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json_atomic(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, indent=2)+"\n")
    temporary.replace(path)


def select_steps(states, teacher, mass, rng, limit=4):
    n = len(states)-1
    eligible = np.arange(1, n)
    first = max(1, int(np.ceil(.1*n)))
    early = eligible[eligible < first]
    selected = rng.choice(early, min(2, len(early), limit), replace=False).tolist()
    remaining = np.setdiff1d(eligible, selected)
    if len(remaining) and len(selected) < limit:
        error = states[remaining]-teacher[remaining]
        deviation = ((error @ mass)*error).sum(-1)
        selected.append(int(remaining[np.argmax(deviation)]))
    late = np.setdiff1d(eligible[eligible >= first], selected)
    if len(late) and len(selected) < limit:
        selected.append(int(rng.choice(late)))
    return selected


class DaggerLabels:
    def __init__(self, path, data):
        self.path, self.data = Path(path), data
        self.records = []
        if self.path.exists():
            with np.load(self.path, allow_pickle=False) as z:
                if int(z["format_version"]) != 1 or str(z["dataset_signature"]) != str(data.data["signature"]):
                    raise ValueError("DAgger labels belong to another dataset/format.")
                for i in range(len(z["steps"])):
                    self.records.append(dict(case=int(z["case_indices"][i]), step=int(z["steps"][i]),
                                             state=z["states"][i].copy(), action=z["actions"][i].copy(),
                                             sha=str(z["checkpoint_sha"][i]), checkpoint=str(z["checkpoint_path"][i]),
                                             suffix_cost=float(z["suffix_cost"][i]), solve_seconds=float(z["solve_seconds"][i])))
        for record in self.records:
            if record["case"] not in data.data["train_indices"] or not 1 <= record["step"] < data.problem.n_steps:
                raise ValueError("DAgger contains a nontraining case or invalid action step.")
            if (record["state"].shape != (data.numerical.n,) or record["action"].shape != (data.numerical.m,)
                    or not np.isfinite(record["state"]).all() or not np.isfinite(record["action"]).all()):
                raise ValueError("Invalid DAgger state/action.")
            if data.problem.action_limit is not None and np.max(np.abs(record["action"])) > data.problem.action_limit+1e-7:
                raise ValueError("DAgger action violates the configured bounds.")

    def save(self):
        r = self.records
        save_npz(self.path, format_version=1, dataset_signature=str(self.data.data["signature"]),
                 case_indices=np.array([x["case"] for x in r], int), steps=np.array([x["step"] for x in r], int),
                 states=np.array([x["state"] for x in r]).reshape(-1, self.data.numerical.n),
                 actions=np.array([x["action"] for x in r]).reshape(-1, self.data.numerical.m),
                 checkpoint_sha=np.array([x["sha"] for x in r], str),
                 checkpoint_path=np.array([x["checkpoint"] for x in r], str),
                 suffix_cost=np.array([x["suffix_cost"] for x in r]),
                 solve_seconds=np.array([x["solve_seconds"] for x in r]))

    def mixed_batch(self, original, count, rng, ref):
        chosen = rng.integers(0, len(self.records), size=count)
        records = [self.records[int(i)] for i in chosen]
        cases = np.array([r["case"] for r in records])
        steps = np.array([r["step"] for r in records])
        extra = self.data.snapshots(cases, steps, ref, states=np.stack([r["state"] for r in records]))
        extra["target_u"] = self.data.convert(np.stack([r["action"] for r in records]), ref)
        return {key: torch.cat((original[key], extra[key]), dim=0)
                for key in ("states", "steps", "windows", "next_windows", "target_u")}


def collect_labels(checkpoint, dataset, config, directory, device="cpu"):
    from magnetic_diffusion_mionet import load_operator
    from mionet_data import FeedbackData
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    sha = checkpoint_sha(checkpoint)
    operator = load_operator(checkpoint, device)
    if sha != checkpoint_sha(checkpoint):
        raise ValueError("Checkpoint changed while loading.")
    if operator.model.control.architecture != "additive" or operator.config["feedback"]["replay_adjoint"] != "reconstructed":
        raise ValueError("Collection requires additive actor and reconstructed costate.")
    for key in ("problem", "sensors", "model", "mionet"):
        if config[key] != operator.config[key]:
            raise ValueError(f"Collection configuration differs from its checkpoint in {key}.")
    data = FeedbackData(dataset, operator.config, operator.plant.numerical)
    if str(data.data["signature"]) != operator.checkpoint_info["dataset_signature"]:
        raise ValueError("Collection dataset does not match checkpoint.")
    settings = config["dagger"]
    labels = DaggerLabels(directory / "labels.npz", data)
    cache = directory / ("rollouts_"+sha+".npz")
    plan_file = directory / ("plan_"+sha+".json")
    summary_file = directory / "collection_summary.json"
    previous = json.loads(summary_file.read_text()) if summary_file.exists() else {}
    prior_seconds = previous.get("cumulative_seconds", 0.)
    started = time.perf_counter()
    rng = np.random.default_rng(settings["seed"])
    spec = {key: settings[key] for key in ("collection_cases", "steps_per_case", "seed")}
    if plan_file.exists():
        plan = json.loads(plan_file.read_text())
        if plan["settings"] != spec or plan["dataset_signature"] != str(data.data["signature"]):
            raise ValueError("Resume plan differs; use another directory/checkpoint for new settings.")
    else:
        cases = rng.choice(data.data["train_indices"], min(settings["collection_cases"], len(data.data["train_indices"])), replace=False)
        trajectories, actions, jobs = [], [], []
        for index in cases:
            result = operator.rollout(data.cases[int(index)])
            trajectories.append(result["X"])
            actions.append(result["U"])
            for k in select_steps(result["X"], data.data["X"][index], data.numerical.mass, rng, settings["steps_per_case"]):
                jobs.append(dict(case=int(index), step=int(k)))
        save_npz(cache, cases=cases, X=np.stack(trajectories), U=np.stack(actions), checkpoint_sha=sha)
        plan = dict(checkpoint=str(Path(checkpoint).resolve()), checkpoint_sha=sha,
                    dataset_signature=str(data.data["signature"]), settings=spec, jobs=jobs)
        write_json_atomic(plan_file, plan)
    valid_keys = {(r["sha"], r["case"], r["step"]) for r in labels.records}
    failures, reused, added = 0, 0, 0
    with np.load(cache, allow_pickle=False) as rollouts:
        if str(rollouts["checkpoint_sha"]) != sha:
            raise ValueError("Rollout cache/checkpoint mismatch.")
        for job in plan["jobs"]:
            case, k = job["case"], job["step"]
            key = (sha, case, k)
            if key in valid_keys:
                reused += 1
                continue
            row = int(np.flatnonzero(rollouts["cases"] == case)[0])
            state = rollouts["X"][row, k].copy()  # BEFORE action k.
            try:
                solution = solve_magnetic_ipopt(data.cases[case], x0=state,
                                                initial_controls=rollouts["U"][row, k:], start=k)
                labels.records.append(dict(case=case, step=k, state=state, action=solution["U"][0].copy(),
                                           sha=sha, checkpoint=plan["checkpoint"], suffix_cost=solution["J"],
                                           solve_seconds=solution["solve_time_seconds"]))
                labels.save()  # atomic after every accepted label; survives interruption.
                valid_keys.add(key)
                added += 1
                print(f"DAgger case={case} k={k}: accepted, suffix J={solution['J']:.6g}", flush=True)
            except RuntimeError as exc:
                failures += 1
                with (directory / "failures.jsonl").open("a") as handle:
                    handle.write(json.dumps(dict(**job, checkpoint_sha=sha, error=str(exc)))+"\n")
            summary = dict(checkpoint_sha=sha, planned=len(plan["jobs"]), valid_total=len(labels.records),
                           added_this_call=added, reused_this_call=reused, failed_this_call=failures,
                           cumulative_seconds=prior_seconds+time.perf_counter()-started,
                           labels_path=str(labels.path.resolve()))
            write_json_atomic(summary_file, summary)
    if not labels.path.exists():
        labels.save()
    summary = dict(checkpoint_sha=sha, planned=len(plan["jobs"]), valid_total=len(labels.records),
                   valid_this_checkpoint=sum(r["sha"] == sha for r in labels.records),
                   added_this_call=added, reused_this_call=reused, failed_this_call=failures,
                   cumulative_seconds=prior_seconds+time.perf_counter()-started,
                   labels_path=str(labels.path.resolve()))
    if checkpoint_sha(checkpoint) != sha:
        raise ValueError("Collection checkpoint was overwritten; loaded policy was fixed but source changed.")
    write_json_atomic(summary_file, summary)
    return summary
