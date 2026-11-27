"""Run either full-budget arm on a selected GPU, then audit/report the pair."""

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from dagger_mionet import validation_parts
from magnetic_diffusion_mionet import train_operator, load_operator, assess
from mionet_config import load_mionet_config
from mionet_data import FeedbackData
from mionet_dagger import checkpoint_sha, DaggerLabels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["original_only", "dagger", "report"], required=True)
    parser.add_argument("--config", type=Path, default=Path("config_mionet_dagger_full.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path("results_sampling/full/adaptive/mionet.pt"))
    parser.add_argument("--dataset", type=Path, default=Path("results_mionet/dataset.npz"))
    parser.add_argument("--labels", type=Path, default=Path("results_dagger/pilot/collection/labels.npz"))
    parser.add_argument("--out", type=Path, default=Path("results_dagger/full"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    cfg = load_mionet_config(args.config)
    if cfg["training"]["patience"] != 0 or cfg["training"]["selection_metric"] != "mean_cost":
        raise ValueError("The comparison requires a fixed update budget and validation mean_cost selection.")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.arm != "report":
        directory = args.out / args.arm
        if (directory / "mionet.pt").exists():
            raise FileExistsError("Use another output directory to preserve existing checkpoints.")
        cfg["training"]["device"] = args.device
        cfg["dagger"].update(enabled=args.arm == "dagger", labels_path=str(args.labels.resolve()) if args.arm == "dagger" else None)
        train_operator(cfg, args.dataset, directory, initial_checkpoint=args.checkpoint)
        return
    torch.set_num_threads(1)
    source = load_operator(args.checkpoint, "cpu")
    data = FeedbackData(args.dataset, source.config, source.plant.numerical)
    labels = DaggerLabels(args.labels, data)
    source_sha = checkpoint_sha(args.checkpoint)
    assert source_sha in {r["sha"] for r in labels.records}
    rows, summaries, histories = [], [], {}
    expected = cfg["training"]["epochs"]*cfg["training"]["steps_per_epoch"]
    total_profiles = expected*cfg["training"]["functions_per_batch"]*cfg["costate"]["adjoint_steps_per_batch"]
    for arm in ("original_only", "dagger"):
        directory = args.out / arm
        summary = json.loads((directory / "training_summary.json").read_text())
        assert summary["fine_tuning"]["actor_updates"] == expected
        assert summary["fine_tuning"]["initial_checkpoint_sha"] == source_sha
        assert summary["control_sampling"]["samples"]+summary["fine_tuning"]["dagger_profiles"] == total_profiles
        stored_cfg = load_mionet_config(directory / "config_mionet_resolved.json")
        if summaries:
            previous = copy.deepcopy(summaries[0][1]); current = copy.deepcopy(stored_cfg)
            for item in (previous, current):
                item.pop("dagger"); item["training"]["device"] = "auto"
            assert previous == current
        summaries.append((summary, stored_cfg))
        with (directory / "validation_history.csv").open() as handle:
            history = list(csv.DictReader(handle))
        assert int(min(history, key=lambda item: float(item["mean_cost"]))["epoch"]) == summary["best_epoch"]
        histories[arm] = history
        operator = load_operator(directory / "mionet.pt", "cpu")
        for partition in ("validation", "test"):
            metric = summary[partition]
            parts = validation_parts(operator, args.dataset, partition=partition)
            np.testing.assert_allclose(sum(parts.values()), metric["mean_cost"], rtol=1e-4, atol=1e-5)
            rows.append(dict(arm=arm, partition=partition, mean_cost=metric["mean_cost"],
                             ipopt_cost=metric["mean_teacher_cost"], absolute_gap=metric["mean_cost_gap"],
                             relative_gap=metric["relative_mean_cost_gap"], field_tracking=parts["field_tracking"],
                             control_effort=parts["control_effort"], control_rmse=metric["control_rmse"],
                             best_epoch=summary["best_epoch"], epochs=summary["epochs_run"], updates=expected,
                             training_seconds=summary["training_seconds"],
                             dagger_profiles=summary["fine_tuning"]["dagger_profiles"],
                             last_validation_cost=float(history[-1]["mean_cost"])))
    np.testing.assert_allclose(summaries[0][0]["initial_validation"]["mean_cost"], summaries[1][0]["initial_validation"]["mean_cost"], rtol=1e-7)
    initial = {partition: assess(source.model, source.plant, data, data.data[partition+"_indices"])
               for partition in ("validation", "test")}
    result = dict(checkpoint=str(args.checkpoint), checkpoint_sha=source_sha,
                  dataset_sha=hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
                  labels_sha=hashlib.sha256(args.labels.read_bytes()).hexdigest(), valid_labels=len(labels.records),
                  updates_per_arm=expected, profiles_per_arm=total_profiles, rows=rows,
                  source=initial, sampler=cfg["control_sampling"], dagger_fraction=cfg["dagger"]["fraction"])
    collection_summary = args.labels.parent / "collection_summary.json"
    collection = json.loads(collection_summary.read_text()) if collection_summary.exists() else {}
    result["collection"] = dict(reused_labels=len(labels.records), additional_collection_seconds=0.,
                                original_collection_seconds=collection.get("cumulative_seconds"))
    manifest_file = args.out / "manifest.json"
    if manifest_file.exists():
        manifest = json.loads(manifest_file.read_text())
        assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest for path, digest in manifest["inputs_sha256"].items())
        result["inputs_unchanged"] = True
    (args.out / "comparison.json").write_text(json.dumps(result, indent=2)+"\n")
    with (args.out / "comparison.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/dagger_full_mpl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    for arm, history in histories.items():
        ax.plot([int(r["epoch"]) for r in history], [float(r["mean_cost"]) for r in history], label=arm)
    ax.axhline(initial["validation"]["mean_cost"], color="grey", linestyle=":", label="Initial checkpoint")
    ax.axhline(initial["validation"]["mean_teacher_cost"], color="black", linestyle="--", label="IPOPT")
    ax.set(xlabel="Fine-tuning epoch", ylabel="Closed-loop validation mean cost", yscale="log")
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(args.out / "validation.png", dpi=160)
    plt.close(fig)
    batch_profiles = cfg["training"]["functions_per_batch"]*cfg["costate"]["adjoint_steps_per_batch"]
    new_profiles = round(batch_profiles*cfg["dagger"]["fraction"])
    report = f"""# Comparação completa DAgger: uma rodada de coleta, treino de orçamento fixo

Checkpoint inicial: `{args.checkpoint}`; SHA256 `{source_sha}`.
Malha: {cfg['problem']['n_elements']} elementos, T={cfg['problem']['T']}, dt={cfg['problem']['dt']},
{cfg['dataset']['train_cases']}/{cfg['dataset']['validation_cases']}/{cfg['dataset']['test_cases']} casos;
ator aditivo e coestado reconstruído. Ambos os braços usam o mesmo checkpoint,
normalizadores, seed {cfg['training']['seed']}, pesos de loss, Adam reiniciado
e LR {cfg['training']['learning_rate']} até {cfg['training']['final_learning_rate']}.
Amostragem adaptativa 40/40/20 nos dados originais, EMA 0.9 e warmup 5.

**{cfg['training']['epochs']} épocas x {cfg['training']['steps_per_epoch']} passos = {expected} atualizações por braço**, sem parada
antecipada. Lote total de {batch_profiles} perfis. O DAgger usa {batch_profiles-new_profiles} originais e {new_profiles} rótulos
novos por lote; o controle usa {batch_profiles} originais. Total de {total_profiles} perfis
em cada braço. Somente a supervisão de controle recebe os rótulos DAgger.
Coestado, otimalidade e replay seguem o pipeline existente.

Foram reutilizados os {len(labels.records)} rótulos convergidos do piloto,
coletados com esse mesmo checkpoint e sem consultar validação/teste. Não houve
nova coleta nem atualização do conjunto durante esta execução: é uma rodada
com orçamento de treino ampliado. Tempo histórico da coleta (incluindo a
verificação de retomada): {collection.get('cumulative_seconds')} s.

O checkpoint inicial (época zero) permanece candidato. A seleção usa somente
o custo fechado médio de validação. Todos os casos são simulados desde t=0
até T. O teste é reportado após a seleção, sem escolher pesos pelo teste.

"""
    for partition in ("validation", "test"):
        selected = [row for row in rows if row["partition"] == partition]
        report += f"## {partition}\n\n"
        report += f"Fonte: J={initial[partition]['mean_cost']:.6f}; IPOPT={initial[partition]['mean_teacher_cost']:.6f}.\n\n"
        report += "| Braço | J fechado | Gap absoluto | Gap relativo | Campo | Esforço | Época selecionada | Treino (min) |\n|---|---:|---:|---:|---:|---:|---:|---:|\n"
        for row in selected:
            report += f"| {row['arm']} | {row['mean_cost']:.6f} | {row['absolute_gap']:.6f} | {100*row['relative_gap']:.2f}% | {row['field_tracking']:.6f} | {row['control_effort']:.6f} | {row['best_epoch']} | {row['training_seconds']/60:.2f} |\n"
        report += f"\nRedução DAgger contra fine-tuning original: **{100*(1-selected[1]['mean_cost']/selected[0]['mean_cost']):.2f}%**.\n\n"
    report += """## Reprodução

```bash
python run_dagger_full.py --arm original_only --device cuda:0
python run_dagger_full.py --arm dagger --device cuda:1
python run_dagger_full.py --arm report
```

Os braços foram executados simultaneamente em duas RTX 5090; os tempos são
de parede por processo. Para reproduzir sem sobrescrever estes checkpoints,
use `--out results_dagger/full_repeat` nos três comandos. Com uma GPU, execute
os dois braços em sequência com `--device cuda:0`.

Configuração: `config_mionet_dagger_full.json`. Os rótulos foram reutilizados
de `results_dagger/pilot/collection/labels.npz`. Comandos de coleta, retomada
e novas rodadas estão em `MIONET_DAGGER.md`. Mais rodadas de coleta não foram
executadas nesta comparação. Checkpoints anteriores foram preservados.

Resultados completos: `comparison.json`, `comparison.csv`, `validation.png`.
Cada braço tem `mionet.pt`, `mionet_last.pt`, métricas por partição/caso e
histórico de validação. Os hashes de entrada são conferidos pelo relatório.
O ensaio usa uma única semente e o conjunto de 48 rótulos; os resultados não
estabelecem robustez estatística ou superioridade para outras coletas.
"""
    (args.out / "REPORT.md").write_text(report)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
