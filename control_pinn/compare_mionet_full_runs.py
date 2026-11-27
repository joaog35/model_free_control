"""Audit full product/additive runs and compare them with the user's runs.

Run after both training commands complete: python compare_mionet_full_runs.py
"""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from magnetic_diffusion_mionet import load_operator
from mionet_config import resolve_mionet_config
from mionet_data import FeedbackData
from summarize_mionet_additive import cost_parts


def main():
    torch.set_num_threads(1)
    root = Path("results_full_comparison")
    dataset = Path("results_mionet/dataset.npz")
    runs = {
        "product_previous": Path("results_stage1/full_reconstructed"),
        "additive_user": Path("results_additive/full"),
        "product_new": root / "product_cuda",
        "additive_new": root / "additive_cuda",
    }
    rows, per_case, histories = [], {}, {}
    common_config = None
    for label, directory in runs.items():
        summary = json.loads((directory / "training_summary.json").read_text())
        config = resolve_mionet_config(json.loads((directory / "config_mionet_resolved.json").read_text()))
        architecture = config["mionet"]["control"]["architecture"]
        config["mionet"]["control"]["architecture"] = "product"
        config["training"]["device"] = "auto"  # cuda:1 is an identical second GPU.
        if common_config is None:
            common_config = config
        assert config == common_config, f"Unexpected configuration difference: {label}"
        assert summary["selection_metric"] == "mean_cost"
        with (directory / "validation_history.csv").open() as handle:
            history = list(csv.DictReader(handle))
        best = min(history, key=lambda item: float(item["mean_cost"]))
        assert int(best["epoch"]) == summary["best_epoch"]
        np.testing.assert_allclose(float(best["mean_cost"]), summary["validation"]["mean_cost"], rtol=1e-6)
        histories[label] = history
        operator = load_operator(directory / "mionet.pt", "cpu")
        assert operator.checkpoint_info["best_epoch"] == summary["best_epoch"]
        data = FeedbackData(dataset, operator.config, operator.plant.numerical)
        assert str(data.data["signature"]) == summary["dataset_signature"]
        indices = data.data["test_indices"]
        parts, exact_residual, cost_sum, n = {}, 0., 0., 0
        # Keep the exact rollout batch size of training/evaluation.
        with torch.no_grad():
            for start in range(0, len(indices), common_config["loss"]["rollout_batch_size"]):
                selection = indices[start:start + common_config["loss"]["rollout_batch_size"]]
                initial, references, _, _, windows = data.trajectory(selection, operator.model.cost_scale)
                controls, states = operator.plant.rollout(operator.model.control, initial, windows)
                cost_sum += float(operator.plant.costs(controls, states, references).sum())
                for key, value in cost_parts(operator.plant, controls, states, references).items():
                    parts[key] = parts.get(key, 0.) + value * len(selection)
                adjoint = operator.plant.reconstruct_replay_costate(states, references)
                exact_residual += float((controls - operator.plant.projected_target(adjoint[:, 1:])).square().mean()) * len(selection)
                n += len(selection)
        metrics = summary["test"]
        # CPU and CUDA GEMMs need not produce bit-identical float32 rollouts.
        np.testing.assert_allclose(cost_sum / n, metrics["mean_cost"], rtol=5e-5, atol=5e-5)
        per_case[label] = json.loads((directory / "per_case_metrics.json").read_text())["test"]
        assert [item["case_index"] for item in per_case[label]] == indices.tolist()
        np.testing.assert_allclose(np.mean([item["cost"] for item in per_case[label]]), metrics["mean_cost"], rtol=1e-6)
        rows.append(dict(label=label, architecture=architecture, directory=str(directory),
                         best_epoch=summary["best_epoch"], epochs_run=summary["epochs_run"],
                         training_seconds=summary["training_seconds"], device=summary["device"],
                         mean_cost=metrics["mean_cost"], ipopt_cost=metrics["mean_teacher_cost"],
                         absolute_gap=metrics["mean_cost_gap"], relative_gap=metrics["relative_mean_cost_gap"],
                         control_rmse=metrics["control_rmse"],
                         actor_parameters=summary["control_parameter_count"],
                         predicted_costate_projected_rms=float(np.sqrt(metrics["optimality_loss"])),
                         reconstructed_costate_projected_rms=float(np.sqrt(exact_residual / n)),
                         validation_cost=summary["validation"]["mean_cost"],
                         cpu_rechecked_test_cost=cost_sum / n,
                         mean_cost_parts={key: value / n for key, value in parts.items()}))
        print(label, rows[-1], flush=True)
    result = dict(dataset=str(dataset), dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
                  test_indices=indices.tolist(), config_differences_allowed=["actor architecture", "device index"],
                  runs=rows, new_cost_reduction_fraction=1-rows[3]["mean_cost"]/rows[2]["mean_cost"],
                  previous_cost_reduction_fraction=1-rows[1]["mean_cost"]/rows[0]["mean_cost"])
    product_cases, additive_cases = per_case["product_new"], per_case["additive_new"]
    result["additive_better_test_cases"] = sum(a["cost"] < p["cost"] for p, a in zip(product_cases, additive_cases))
    result["selected_checkpoint_reproduction"] = {}
    for old, new in (("product_previous", "product_new"), ("additive_user", "additive_new")):
        old_state = torch.load(runs[old] / "mionet.pt", map_location="cpu", weights_only=True)["state_dict"]
        new_state = torch.load(runs[new] / "mionet.pt", map_location="cpu", weights_only=True)["state_dict"]
        assert old_state.keys() == new_state.keys()
        result["selected_checkpoint_reproduction"][new] = dict(
            exact_tensor_equality=all(torch.equal(old_state[key], new_state[key]) for key in old_state),
            max_absolute_difference=max(float((old_state[key]-new_state[key]).abs().max()) for key in old_state))
    manifest = json.loads((root / "input_sha256.json").read_text())
    assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest for path, digest in manifest.items())
    result["original_inputs_and_checkpoints_unchanged"] = True
    (root / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    (root / "per_case_comparison.json").write_text(json.dumps(per_case, indent=2) + "\n")
    with (root / "comparison.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=[key for key in rows[0] if key != "mean_cost_parts"])
        writer.writeheader()
        writer.writerows({key: value for key, value in row.items() if key != "mean_cost_parts"} for row in rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for label in ("product_new", "additive_new"):
        history = histories[label]
        axes[0].plot([int(item["epoch"]) for item in history],
                     [float(item["mean_cost"]) for item in history], label=label)
        cases = per_case[label]
        axes[1].scatter([item["teacher_cost"] for item in cases], [item["cost"] for item in cases], label=label)
    axes[0].axhline(summary["validation"]["mean_teacher_cost"], color="black", linestyle="--", label="IPOPT")
    axes[0].set(xlabel="Epoch", ylabel="Validation closed-loop mean cost", yscale="log")
    limit = max(item["teacher_cost"] for values in per_case.values() for item in values)
    axes[1].plot([0, limit], [0, limit], color="black", linestyle="--")
    axes[1].set(xlabel="IPOPT test case cost", ylabel="Policy test case cost")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(root / "comparison.png", dpi=160)
    plt.close(fig)
    table = "\n".join(
        f"| {r['label']} | {r['mean_cost']:.6f} | {r['ipopt_cost']:.6f} | {r['absolute_gap']:.6f} | "
        f"{100*r['relative_gap']:.2f}% | {r['control_rmse']:.6f} | {r['best_epoch']} | "
        f"{r['epochs_run']} | {r['training_seconds']/60:.2f} |" for r in rows)
    parts_table = "\n".join(
        f"| {r['label']} | {r['mean_cost_parts']['field_tracking']:.6f} | "
        f"{r['mean_cost_parts']['control_effort']:.6f} |" for r in rows)
    report = f"""# Repetição dos treinos completos de MIONet

Foram treinados do zero os atores product e additive, com adjunta reconstruída
e os JSONs completos existentes. Os resultados do usuário foram preservados.

## Protocolo

40 elementos FEM, T=2, dt=0.0025, 800 passos; splits 64/12/12, sementes 42
(amostragem) e 10 (treino); mesmo NPZ IPOPT, referência, pesos de perdas e
arquitetura de coestado. A comparação de configurações resolvidas permite
apenas diferenças de arquitetura do ator e índice do dispositivo CUDA.
Checkpoint selecionado pelo custo médio fechado de validação a cada 10 épocas.
Orçamento: até 1000 épocas x 20 passos, com paciência 150. Os dois treinos
usaram GPUs RTX 5090 distintas simultaneamente (aditivo GPU 0; produto GPU 1).
Os tempos são de parede, medidos pelo treino; as GPUs eram do mesmo modelo.

O primeiro lançamento em CPU foi interrompido ao confirmar que o sandbox
ocultava a GPU. Ele está em `additive/`, não é um ensaio concluído e não entra
na comparação. Os treinos completos foram executados fora do sandbox para
acessar CUDA. Não foram alterados arquitetura, hiperparâmetros ou perdas nesta
rodada. Os 13 testes de MIONet passaram (`logs/tests.log`).

Dataset: `{dataset}`; SHA256 `{result['dataset_sha256']}`.
Todos os 12 casos de teste foram avaliados desde t=0 até T. Checkpoints
selecionados foram carregados e seus custos conferidos novamente em CPU;
pequenas diferenças float32 entre dispositivos são registradas no JSON.
Os arquivos de entrada e checkpoints anteriores mantiveram seus hashes.

## Resultados

| Execução | J teste | J IPOPT | Gap absoluto | Gap relativo | RMSE controle | Melhor época | Épocas executadas | Treino (min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{table}

Redução de custo no novo par: **{100*result['new_cost_reduction_fraction']:.2f}%**.
Reprodução tensor a tensor dos dois checkpoints anteriores:
**{'sim' if all(item['exact_tensor_equality'] for item in result['selected_checkpoint_reproduction'].values()) else 'não'}**.
No par anterior: **{100*result['previous_cost_reduction_fraction']:.2f}%**.
O aditivo melhorou {result['additive_better_test_cases']} dos 12 casos de teste.
O gap relativo é (média J - média J_IPOPT)/abs(média J_IPOPT), e o RMSE cobre
todas as ações, células e passos dos casos de teste.

| Execução | Parcela de rastreamento do campo | Parcela de esforço |
|---|---:|---:|
{parts_table}

As parcelas foram reconstruídas nos rollouts dos checkpoints, com os pesos e
a convenção de custo do FEM. A parcela de potencial é zero neste problema.
O JSON também registra os resíduos projetados com coestado previsto e com a
adjunta reconstruída da trajetória de teste. As métricas por caso estão em
`per_case_comparison.json`, a tabela em `comparison.csv` e o gráfico em
`comparison.png`.

## Interpretação

O ganho de 78.87% reportado antes pertencia ao ensaio pequeno, com 12 elementos,
100 passos, redes menores e 12/4/4 casos. Ele não era uma previsão para a
configuração principal. O treino principal usa 40 elementos, 800 passos,
redes maiores e 64/12/12 casos. Custos de ensaios com malhas temporais diferentes
também não devem ser comparados diretamente, pois a convenção é soma.

A configuração completa permite até 1000 épocas, mas a parada antecipada
pode encerrá-la antes. Isso é diferente de executar exatamente 1000 épocas:
nesse caso seria necessário definir `training.patience=0` nos dois modos.
Essa alteração de orçamento não foi feita nesta reprodução. Os resultados
ainda usam uma única semente; o custo do aditivo permanece acima do IPOPT.

## Comandos

```bash
python magnetic_diffusion_mionet.py --config config_mionet_full_additive.json --mode all --dataset results_mionet/dataset.npz --out results_full_comparison/additive_cuda
python magnetic_diffusion_mionet.py --config config_mionet_full_reconstructed.json --mode all --dataset results_mionet/dataset.npz --out results_full_comparison/product_cuda --device cuda:1
python -m unittest -v test_mionet test_mionet_additive
python compare_mionet_full_runs.py
```

Os comandos de treino precisam de acesso à GPU. Logs completos em `logs/`.
Para reproduzir sem sobrescrever estes novos resultados, use outros diretórios.
Foi adicionado apenas o script `compare_mionet_full_runs.py` e os artefatos
desta comparação; o código de treino não foi modificado.
"""
    (root / "REPORT.md").write_text(report)


if __name__ == "__main__":
    main()
