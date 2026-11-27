"""Summarize all three sampling modes; histogram and supervised/closed-loop RMSE.

Examples: python compare_mionet_sampling.py --size small
          python compare_mionet_sampling.py --size full
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mionet_sampling_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mionet_config import resolve_mionet_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=["small", "full"], default="small")
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    root = args.root or Path("results_sampling") / args.size
    dataset = Path("results_mionet/dataset.npz" if args.size == "full" else "results_stage1/small_baseline/dataset.npz")
    modes = ["current", "initial", "adaptive"]
    rows, histories, histogram_rows = [], {}, []
    common, signature, initial_fraction = None, None, None
    sampling_configs = {}
    case_counts = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for mode in modes:
        directory = root / mode
        summary = json.loads((directory / "training_summary.json").read_text())
        config = resolve_mionet_config(json.loads((directory / "config_mionet_resolved.json").read_text()))
        sampling = config.pop("control_sampling")
        sampling_configs[mode] = sampling
        config["training"]["device"] = "auto"
        if common is None:
            common, signature, initial_fraction = config, summary["dataset_signature"], sampling["initial_fraction"]
        assert config == common and summary["dataset_signature"] == signature
        assert sampling["initial_fraction"] == initial_fraction, "RMSE time partitions must match"
        assert summary["selection_metric"] == "mean_cost"
        assert config["mionet"]["control"]["architecture"] == "additive"
        assert config["feedback"]["replay_adjoint"] == "reconstructed"
        with (directory / "validation_history.csv").open() as handle:
            history = list(csv.DictReader(handle))
        best = min(history, key=lambda row: float(row["mean_cost"]))
        assert int(best["epoch"]) == summary["best_epoch"]
        histories[mode] = history
        with np.load(directory / "control_sampling.npz") as data:
            steps = data["epoch_step_histogram"].sum(0)
            expected = summary["epochs_run"] * config["training"]["steps_per_epoch"] * config["training"]["functions_per_batch"] * config["costate"]["adjoint_steps_per_batch"]
            assert int(steps.sum()) == expected
            assert int(data["case_step_histogram"].sum()) == expected
            case_counts.append(data["case_step_histogram"].sum(1))
            assert int(data["epoch_component_counts"].sum()) == expected
            assert int(data["observations"].sum()) == expected
            allowed = np.zeros(data["observations"].shape[0], bool)
            allowed[data["train_indices"]] = True
            assert data["observations"][~allowed].sum() == 0
            assert data["case_step_histogram"][~allowed].sum() == 0
            n_steps = len(steps)
            first = max(1, int(np.ceil(sampling["initial_fraction"] * n_steps)))
            if mode == "adaptive":
                warmup = sampling["warmup_epochs"]
                assert data["epoch_component_counts"][:warmup, 2].sum() == 0
                assert data["epoch_component_counts"][warmup:, 2].sum() > 0
            for k, count in enumerate(steps):
                histogram_rows.append(dict(mode=mode, step=k, time=k*config["problem"]["dt"],
                                           count=int(count), probability=float(count/expected)))
            edges = data["bin_edges"]
            bins = np.array([steps[lo:hi].sum() for lo, hi in zip(edges[:-1], edges[1:])])
            axes[0].stairs(bins/expected, edges/n_steps, label=mode)
            row = dict(mode=mode, mean_cost=summary["test"]["mean_cost"],
                       ipopt_cost=summary["test"]["mean_teacher_cost"],
                       absolute_gap=summary["test"]["mean_cost_gap"],
                       relative_gap=summary["test"]["relative_mean_cost_gap"],
                       supervised_initial_rmse=summary["test"]["supervised_initial_control_rmse"],
                       supervised_remaining_rmse=summary["test"]["supervised_remaining_control_rmse"],
                       closed_loop_initial_rmse=summary["test"]["closed_loop_initial_control_rmse"],
                       closed_loop_remaining_rmse=summary["test"]["closed_loop_remaining_control_rmse"],
                       first_10_percent_samples=float(steps[:first].sum()/expected),
                       first_step_samples=float(steps[0]/expected),
                       final_10_percent_samples=float(steps[-first:].sum()/expected),
                       samples=expected, best_epoch=summary["best_epoch"], epochs_run=summary["epochs_run"],
                       training_seconds=summary["training_seconds"],
                       validation_cost=summary["validation"]["mean_cost"])
        rows.append(row)
        axes[1].plot([int(item["epoch"]) for item in history], [float(item["mean_cost"]) for item in history], label=mode)
    axes[0].set(xlabel="Time / T", ylabel="Fraction of supervision samples per bin")
    axes[1].axhline(summary["validation"]["mean_teacher_cost"], color="black", linestyle="--", label="IPOPT")
    axes[1].set(xlabel="Epoch", ylabel="Validation closed-loop mean cost", yscale="log")
    for axis in axes:
        axis.legend()
        axis.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(root / "sampling_comparison.png", dpi=160)
    plt.close(fig)
    for filename, values in (("comparison.csv", rows), ("sampling_histogram.csv", histogram_rows)):
        with (root / filename).open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    result = dict(size=args.size, dataset=str(dataset), dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
                  rows=rows, sampling_configs=sampling_configs,
                  control_profiles_per_step=common["training"]["functions_per_batch"] * common["costate"]["adjoint_steps_per_batch"],
                  cases_per_step=common["training"]["functions_per_batch"],
                  rmse_definition="Supervised: u_hat(z_IPOPT)-u_IPOPT; closed_loop: u_policy(z_policy)-u_IPOPT; all control cells",
                  cost_definition="Closed-loop rollout from t=0 to T on all test cases; checkpoint selected by mean validation cost")
    common_epoch_budget = min(row["epochs_run"] for row in rows)
    result["common_epoch_budget"] = common_epoch_budget
    result["best_validation_cost_with_common_epoch_budget"] = {
        mode: min(float(item["mean_cost"]) for item in histories[mode] if int(item["epoch"]) <= common_epoch_budget)
        for mode in modes}
    if len({row["epochs_run"] for row in rows}) == 1:
        assert all(np.array_equal(case_counts[0], counts) for counts in case_counts)
        result["identical_case_sample_counts"] = True
    (root / "comparison.json").write_text(json.dumps(result, indent=2)+"\n")
    table = "\n".join(
        f"| {r['mode']} | {r['mean_cost']:.6f} | {r['ipopt_cost']:.6f} | {r['absolute_gap']:.6f} | "
        f"{100*r['relative_gap']:.2f}% | {r['supervised_initial_rmse']:.6f} | "
        f"{r['supervised_remaining_rmse']:.6f} | {r['best_epoch']} | {r['epochs_run']} |"
        for r in rows)
    histogram_table = "\n".join(
        f"| {r['mode']} | {100*r['first_10_percent_samples']:.2f}% | {100*r['first_step_samples']:.2f}% | "
        f"{100*r['final_10_percent_samples']:.2f}% | {r['samples']} | {r['closed_loop_initial_rmse']:.6f} | "
        f"{r['closed_loop_remaining_rmse']:.6f} |" for r in rows)
    report = f"""# Comparação dos amostradores: {args.size}

Arquitetura aditiva e coestado reconstruído em todos os modos. Mesmos dados,
semente, malha, horizonte, normalização, pesos de loss e número de perfis
supervisionados por passo ({result['control_profiles_per_step']}). Seleção de
casos preservada; gerador dos novos tempos separado do gerador do treino.
Somente os instantes da supervisão de controle mudam. As configurações
resolvidas foram conferidas automaticamente, permitindo apenas diferenças no
bloco control_sampling e índice da GPU. Não houve ajuste de loss por modo.

O orçamento máximo e o critério de parada são os mesmos. Havendo parada
antecipada, o número efetivo de épocas e amostras pode diferir, como mostrado
na tabela. A comparação pequena usa exatamente 120 épocas em cada modo.
Até o orçamento comum de {common_epoch_budget} épocas, os melhores custos de
validação são: {result['best_validation_cost_with_common_epoch_budget']}.

Checkpoint escolhido pelo custo médio fechado de validação, nunca pelo RMSE.
Avaliação em todos os casos de teste desde t=0 até T. O gap é calculado entre
médias: (J médio da política - J médio IPOPT)/abs(J médio IPOPT).

| Modo | J teste | J IPOPT | Gap absoluto | Gap relativo | RMSE supervisão: primeiros 10% | RMSE supervisão: restante | Melhor época | Épocas executadas |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{table}

RMSE de supervisão: previsão e ação IPOPT no mesmo estado IPOPT. A tabela
seguinte inclui também o RMSE da sequência em malha fechada contra a sequência
IPOPT, para a qual os estados das duas trajetórias podem ser diferentes.
Todos os RMSEs usam o perfil completo de controle.

| Modo | Amostras nos primeiros 10% | Amostras em k=0 | Amostras nos últimos 10% | Total de perfis | RMSE fechado: primeiros 10% | RMSE fechado: restante |
|---|---:|---:|---:|---:|---:|---:|
{histogram_table}

A mistura não significa que exatamente 40% das amostras totais cairão no
transitório: os componentes adaptativo e uniforme também podem selecioná-lo.
Os histogramas incluem todo o treino. O NPZ por época permite restringir a
análise até a época do checkpoint. Mistura inicial começa na primeira época;
mistura adaptativa usa cinco épocas do amostrador anterior para estimar EMAs.

Mudança de custo em relação a current: initial
**{100*(1-rows[1]['mean_cost']/rows[0]['mean_cost']):.2f}%**, adaptive
**{100*(1-rows[2]['mean_cost']/rows[0]['mean_cost']):.2f}%** (positivo = redução).
Resultados de uma única semente; não representam significância estatística.

Dataset: `{dataset}`. SHA256: `{result['dataset_sha256']}`.
Histogramas completos: `sampling_histogram.csv`; gráficos:
`sampling_comparison.png`; métricas: `comparison.csv` e `comparison.json`.
As EMAs por caso/faixa e contagens estão em `control_sampling.npz` dentro
de cada modo, junto com os checkpoints e históricos originais do pipeline.

Para reproduzir os ensaios e o smoke, consulte `MIONET_CONTROL_SAMPLING.md`
na raiz do repositório. Nenhum checkpoint de ensaios anteriores foi sobrescrito.
"""
    (root / "REPORT.md").write_text(report)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
