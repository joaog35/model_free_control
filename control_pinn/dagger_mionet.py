"""Collect resumable DAgger labels or compare fixed-budget fine-tuning arms."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from magnetic_diffusion_mionet import load_operator, train_operator
from magnetic_diffusion_numeric import rollout_controls, solve_magnetic_ipopt, LinearMagneticModel
from mionet_config import load_mionet_config
from mionet_data import FeedbackData
from mionet_dagger import checkpoint_sha, collect_labels
from summarize_mionet_additive import cost_parts


def verify_suffix(operator, data):
    case = next(int(i) for i in data.data["train_indices"] if any(abs(f) > 0 for f in data.cases[int(i)].reference_frequencies))
    problem = data.cases[case]
    k = max(1, problem.n_steps//3)
    u = data.data["U"][case].reshape(problem.n_steps, -1)[k:]
    state = data.data["X"][case, k]
    expected = rollout_controls(problem, u, state, start=k)
    result = solve_magnetic_ipopt(problem, state, u, start=k)
    action_error = float(np.max(np.abs(result["U"][0]-u[0])))
    cost_error = abs(result["J"]-expected["J"])
    np.testing.assert_allclose(result["reference_states"], LinearMagneticModel(problem).reference_states[k:], atol=1e-13)
    if action_error > 3e-4 or cost_error > 1e-5*max(1., abs(expected["J"])):
        raise AssertionError("Original IPOPT trajectory failed the suffix reoptimization check.")
    return dict(case=case, step=k, first_action_max_error=action_error, suffix_cost=result["J"],
                original_tail_cost=expected["J"], cost_error=cost_error,
                start_time=k*problem.dt, terminal_time=float(result["t"][-1]),
                reference_frequencies=list(problem.reference_frequencies))


@torch.no_grad()
def validation_parts(operator, dataset, expert=False, partition="validation"):
    data = FeedbackData(dataset, operator.config, operator.plant.numerical)
    sums, count = {}, 0
    indices = data.data[partition+"_indices"]
    for start in range(0, len(indices), operator.config["loss"]["rollout_batch_size"]):
        selected = indices[start:start+operator.config["loss"]["rollout_batch_size"]]
        initial, ref, teacher_states, teacher_u, windows = data.trajectory(selected, operator.model.cost_scale)
        u, states = ((teacher_u, teacher_states) if expert else
                     operator.plant.rollout(operator.model.control, initial, windows))
        for key, value in cost_parts(operator.plant, u, states, ref).items():
            sums[key] = sums.get(key, 0.)+value*len(selected)
        count += len(selected)
    return {key: value/count for key, value in sums.items()}


def compare(checkpoint, dataset, config, directory, collection_dir=None, device="cpu"):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if config["training"]["patience"] != 0 or config["training"]["selection_metric"] != "mean_cost":
        raise ValueError("Use patience=0 and selection_metric=mean_cost for equal-budget fine-tuning.")
    source_sha = checkpoint_sha(checkpoint)
    source = load_operator(checkpoint, device)
    data = FeedbackData(dataset, source.config, source.plant.numerical)
    verification = verify_suffix(source, data)
    (directory / "suffix_verification.json").write_text(json.dumps(verification, indent=2)+"\n")
    collection = collect_labels(checkpoint, dataset, config, collection_dir or directory / "collection", device)
    if source_sha != collection["checkpoint_sha"]:
        raise ValueError("The checkpoint changed before collection.")
    if not collection["valid_this_checkpoint"]:
        raise ValueError("No valid labels for this policy; inspect failures and resume collection first.")
    results = [dict(arm="initial_checkpoint", mean_cost=None,
                    cost_parts=validation_parts(source, dataset))]
    from magnetic_diffusion_mionet import assess
    initial = assess(source.model, source.plant, data, data.data["validation_indices"])
    results[0].update(mean_cost=initial["mean_cost"], ipopt_cost=initial["mean_teacher_cost"],
                      absolute_gap=initial["mean_cost_gap"], relative_gap=initial["relative_mean_cost_gap"])
    summaries = []
    for arm, enabled in (("original_only", False), ("dagger", True)):
        cfg = copy.deepcopy(config)
        cfg["training"]["device"] = device
        cfg["dagger"].update(enabled=enabled, labels_path=collection["labels_path"] if enabled else None)
        out = directory / arm
        if (out / "mionet.pt").exists():
            raise FileExistsError(f"Preserve completed fine-tuning results; use another --out: {out}")
        operator, summary = train_operator(cfg, dataset, out, initial_checkpoint=checkpoint)
        summaries.append(summary)
        metric = summary["validation"]
        results.append(dict(arm=arm, mean_cost=metric["mean_cost"], ipopt_cost=metric["mean_teacher_cost"],
                            absolute_gap=metric["mean_cost_gap"], relative_gap=metric["relative_mean_cost_gap"],
                            cost_parts=validation_parts(operator, dataset),
                            updates=summary["fine_tuning"]["actor_updates"], best_epoch=summary["best_epoch"],
                            dagger_profiles=summary["fine_tuning"]["dagger_profiles"]))
    assert summaries[0]["fine_tuning"]["actor_updates"] == summaries[1]["fine_tuning"]["actor_updates"]
    totals = [s["control_sampling"]["samples"]+s["fine_tuning"]["dagger_profiles"] for s in summaries]
    assert totals[0] == totals[1]
    if checkpoint_sha(checkpoint) != source_sha:
        raise ValueError("Collection/fine-tuning source checkpoint changed.")
    np.testing.assert_allclose(summaries[0]["initial_validation"]["mean_cost"], summaries[1]["initial_validation"]["mean_cost"], rtol=1e-7)
    result = dict(checkpoint=str(checkpoint), checkpoint_sha=checkpoint_sha(checkpoint), collection=collection,
                  suffix_verification=verification, validation=results,
                  comparison_reduction=1-results[2]["mean_cost"]/results[1]["mean_cost"],
                  sampler="40/40/20 adaptive on original profiles; uniform aggregated DAgger profiles",
                  optimizer="Both arms restart Adam and scheduler; checkpoint weights and normalizations retained")
    result["ipopt_validation_parts"] = validation_parts(source, dataset, expert=True)
    (directory / "comparison.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["collect", "train", "compare"], default="compare")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--collection-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    cfg = load_mionet_config(args.config)
    if args.mode == "collect":
        print(json.dumps(collect_labels(args.checkpoint, args.dataset, cfg, args.collection_dir or args.out, args.device), indent=2))
    elif args.mode == "train":
        if (args.out / "mionet.pt").exists():
            raise FileExistsError("Use another --out to preserve the existing checkpoint.")
        cfg["training"]["device"] = args.device
        cfg["dagger"]["enabled"] = True
        if args.collection_dir:
            cfg["dagger"]["labels_path"] = str((args.collection_dir / "labels.npz").resolve())
        train_operator(cfg, args.dataset, args.out, initial_checkpoint=args.checkpoint)
    else:
        compare(args.checkpoint, args.dataset, cfg, args.out, args.collection_dir, args.device)


if __name__ == "__main__":
    main()
