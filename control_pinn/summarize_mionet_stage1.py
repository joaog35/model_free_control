"""Summarize the paired stage-1 runs, including an independent KKT diagnostic."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from magnetic_diffusion_mionet import load_operator
from mionet_data import FeedbackData
from mionet_model import reconstruct_costate


def main():
    root = Path("results_stage1")
    dataset = root / "small_baseline/dataset.npz"
    rows = []
    for name in ("baseline", "reconstructed"):
        directory = root / ("paired_" + name)
        summary = json.loads((directory / "training_summary.json").read_text())
        operator = load_operator(directory / "mionet.pt", "cpu")
        model, plant = operator.model, operator.plant
        data = FeedbackData(dataset, operator.config, plant.numerical)
        residual2, elements = 0., 0
        with torch.no_grad():
            for index in data.data["test_indices"]:
                initial, reference, _, _, windows = data.trajectory([int(index)], model.cost_scale)
                controls, states = plant.rollout(model.control, initial, windows)
                # Independent NumPy reconstruction using the stored policy states.
                target_p = reconstruct_costate(states.cpu().numpy(), reference.cpu().numpy(),
                                              model.problem, plant.numerical)
                target_u = plant.projected_target(data.convert(target_p[:, 1:], model.cost_scale))
                residual2 += float((controls - target_u).square().sum())
                elements += controls.numel()
        metrics = summary["test"]
        rows.append(dict(variant=name, best_epoch=summary["best_epoch"],
                         mean_cost=metrics["mean_cost"], ipopt_cost=metrics["mean_teacher_cost"],
                         absolute_gap=metrics["mean_cost_gap"], relative_gap=metrics["relative_mean_cost_gap"],
                         predicted_costate_projected_rms=np.sqrt(metrics["optimality_loss"]),
                         reconstructed_costate_projected_rms=np.sqrt(residual2 / elements),
                         training_seconds=summary["training_seconds"]))
    result = dict(dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
                  residual_definition="RMS(u_k - projection(-gamma Bd.T M P_(k+1)/(2 stage_multiplier r_cell)))",
                  relative_gap_definition="(mean J_policy - mean J_IPOPT) / abs(mean J_IPOPT)",
                  rows=rows,
                  cost_reduction_fraction=1-rows[1]["mean_cost"]/rows[0]["mean_cost"])
    (root / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
