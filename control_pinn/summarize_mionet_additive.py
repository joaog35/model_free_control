"""Compare selected product/additive checkpoints on the same full test cases.

Run after the small additive experiment: python summarize_mionet_additive.py
The existing product experiment uses the reconstructed replay adjoint too.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from magnetic_diffusion_mionet import assess, load_operator
from mionet_config import resolve_mionet_config
from mionet_data import FeedbackData


def cost_parts(plant, controls, states, references):
    """Discounted physical tracking and effort, including terminal tracking."""
    p, m = plant.problem, plant.numerical
    field_q = (p.q_field * (p.potential_scale / p.magnetic_field_scale)**2
               * m.stiffness / p.length)
    potential_q = p.q_potential * m.mass / p.length
    error = states - references
    discount = p.gamma ** torch.arange(controls.shape[1], dtype=states.dtype, device=states.device)
    output = {}
    for name, matrix in (("field_tracking", field_q), ("potential_tracking", potential_q)):
        q = torch.as_tensor(matrix, dtype=states.dtype, device=states.device)
        quadratic = ((error @ q) * error).sum(-1)
        output[name] = (p.stage_multiplier * (quadratic[:, :-1] * discount).sum(-1)
                        + p.gamma**controls.shape[1] * plant.terminal_multiplier * quadratic[:, -1])
    output["control_effort"] = p.stage_multiplier * plant.r_cell * (controls.square().sum(-1) * discount).sum(-1)
    total = sum(output.values())
    torch.testing.assert_close(total, plant.costs(controls, states, references), rtol=2e-6, atol=2e-6)
    return {name: float(values.mean()) for name, values in output.items()}


def main():
    torch.set_num_threads(1)
    root = Path("results_additive")
    dataset = Path("results_stage1/small_baseline/dataset.npz")
    directories = {"product": Path("results_stage1/paired_reconstructed"), "additive": root / "small"}
    configs = [resolve_mionet_config(json.loads((d / "config_mionet_resolved.json").read_text()))
               for d in directories.values()]
    configs[1]["mionet"]["control"]["architecture"] = "product"
    assert configs[0] == configs[1], "Trial configurations differ beyond the actor architecture"
    rows = []
    cases = {}
    for mode, directory in directories.items():
        summary = json.loads((directory / "training_summary.json").read_text())
        operator = load_operator(directory / "mionet.pt", "cpu")
        data = FeedbackData(dataset, operator.config, operator.plant.numerical)
        indices = data.data["test_indices"]
        cases[mode] = []
        metrics = assess(operator.model, operator.plant, data, indices, cases[mode])
        # Re-evaluate the reused product checkpoint to verify legacy loading.
        np.testing.assert_allclose(metrics["mean_cost"], summary["test"]["mean_cost"], rtol=1e-7)
        with torch.no_grad():
            initial, reference, teacher_states, teacher_u, windows = data.trajectory(indices, operator.model.cost_scale)
            controls, states = operator.plant.rollout(operator.model.control, initial, windows)
            parts = cost_parts(operator.plant, controls, states, reference)
            ipopt_parts = cost_parts(operator.plant, teacher_u, teacher_states, reference)
        rows.append(dict(architecture=mode, checkpoint=str(directory / "mionet.pt"),
                         reused=(mode == "product"), best_epoch=summary["best_epoch"],
                         mean_cost=metrics["mean_cost"], ipopt_cost=metrics["mean_teacher_cost"],
                         absolute_gap=metrics["mean_cost_gap"], relative_gap=metrics["relative_mean_cost_gap"],
                         control_rmse=metrics["control_rmse"],
                         actor_parameters=summary["control_parameter_count"],
                         training_seconds=summary["training_seconds"],
                         mean_cost_parts=parts, ipopt_mean_cost_parts=ipopt_parts))
    result = dict(dataset=str(dataset), dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
                  test_indices=indices.tolist(), rows=rows,
                  cost_reduction_fraction=1-rows[1]["mean_cost"]/rows[0]["mean_cost"])
    (root / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    (root / "per_case_comparison.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
