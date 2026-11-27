"""Render a progress-aware report from complete measurement-noise assessments."""
import argparse
from pathlib import Path

import numpy as np

from evaluate_measurement_noise import KINDS
from measurement_noise_study import CONDITIONS, SEEDS, SYSTEMS
from report_ddpg_td3 import number
from reuse_td3_comparison import rows

LABELS = dict(vdp="Van der Pol", pendulum="Pêndulo invertido")
KINDS_PT = dict(best="Melhor por validação", last="Final")


def display(r, field, factor=1, digits=3, noisy=False):
    text = f"{number(r[field], digits, factor)} ± {number(r[field + '_seed_sd'], digits, factor)}"
    if noisy:
        text += f" / {number(r[field + '_noise_sd'], digits, factor)}"
    return text


def delta(value, reference, field, factor=1):
    return number(round((float(value[field]) - float(reference[field])) * factor, 3), 3)


def validation_drift(root, system, condition, algo):
    drift = []
    for seed in SEEDS:
        curve = rows(root / system / condition / algo / str(seed) / "validation.csv")
        best = min(curve, key=lambda r: (int(r.get("failures", 0)), float(r.get("score", r["cost"]))))
        field = "score" if "score" in best else "cost"
        drift.append(float(curve[-1][field])-float(best[field]))
    return f"{number(np.mean(drift))} ± {number(np.std(drift, ddof=1))}"


def report(root):
    metrics = {}
    missing = []
    for system in SYSTEMS:
        for condition in CONDITIONS:
            path = root / system / condition / "evaluation" / "summary.csv"
            if path.exists():
                metrics[system, condition] = {(r["algorithm"], r["checkpoint"]): r for r in rows(path)}
            else:
                missing.append(f"{LABELS[system]} {condition}")
    lines = ["# TD3 × DDPG com ruído de medição", ""]
    if missing:
        lines.extend([f"**Relatório em andamento.** Aguardando avaliações de {', '.join(missing)}.", ""])
    else:
        lines.extend(["Comparação de quatro condições por sistema, com três sementes por algoritmo.", ""])
    lines.extend(["As células mostram média ± DP entre sementes. Em medições ruidosas, o valor após a "
                  "barra é a média dos DPs entre realizações do sensor, calculados por par "
                  "(semente de treinamento, condição inicial).", ""])
    for system in SYSTEMS:
        lines.extend([f"## {LABELS[system]}", ""])
        for condition, (gamma, noisy) in CONDITIONS.items():
            key = system, condition
            if key not in metrics:
                continue
            lines.extend([f"### γ = {gamma:g} · {'medições ruidosas' if noisy else 'sem ruído de medição'}", "",
                          "| Checkpoint | Método | Jγ | J₁ | Estabilização (%) | ∫u² dt | Saturação (%) | Falhas |",
                          "|---|---|---:|---:|---:|---:|---:|---:|"])
            group = metrics[key]
            for kind in KINDS:
                for alg in ("td3", "ddpg"):
                    r = group[alg, kind]
                    columns = [display(r, f, factor, digits, noisy) for f, factor, digits in
                               (("discounted_cost", 1, 3), ("cost", 1, 3), ("success", 100, 1),
                                ("effort", 1, 3), ("saturation", 100, 2))]
                    lines.append(f"| {KINDS_PT[kind]} | {alg.upper()} | " + " | ".join(columns) +
                                 f" | {r['failures']}/{r['rollouts']} |")
            lines.append("")
            for kind in KINDS:
                d, t = group["ddpg", kind], group["td3", kind]
                lines.append(f"{KINDS_PT[kind]}. A diferença DDPG − TD3 foi {delta(d,t,'discounted_cost')} "
                             f"em Jγ, {delta(d,t,'cost')} em J₁ e "
                             f"{delta(d,t,'success',100)} p.p. na estabilização.")
            lines.extend(["", f"[Por condição e realização]({system}/{condition}/evaluation/cases.csv) · "
                          f"[Por semente]({system}/{condition}/evaluation/by_seed.csv) · "
                          f"[Agregados]({system}/{condition}/evaluation/summary.csv)", ""])
        clean, noisy = (metrics.get((system, condition)) for condition in ("A_g099", "B_g099"))
        if clean and noisy:
            lines.extend(["### Efeito do ruído com γ = 0,99", "",
                          "| Método | Checkpoint | Δ Jγ | Δ J₁ | Δ estabilização (p.p.) |",
                          "|---|---|---:|---:|---:|"])
            for alg in ("td3", "ddpg"):
                for kind in KINDS:
                    a, b = clean[alg, kind], noisy[alg, kind]
                    lines.append(f"| {alg.upper()} | {KINDS_PT[kind]} | {delta(b,a,'discounted_cost')} | "
                                 f"{delta(b,a,'cost')} | {delta(b,a,'success',100)} |")
            lines.extend(["", "Variação calculada como ruidoso menos limpo. A comparação inclui a exposição "
                          "ao ruído durante o treino e durante o teste.", "",
                          "| Método | Final − melhor em Jγ sem ruído | Final − melhor em Jγ com ruído |",
                          "|---|---:|---:|"])
            for alg in ("td3", "ddpg"):
                lines.append(f"| {alg.upper()} | {delta(clean[alg,'last'],clean[alg,'best'],'discounted_cost')} | "
                             f"{delta(noisy[alg,'last'],noisy[alg,'best'],'discounted_cost')} |")
            lines.append("")
            for kind in KINDS:
                increases = {a: float(noisy[a, kind]["discounted_cost"]) -
                                float(clean[a, kind]["discounted_cost"]) for a in ("td3", "ddpg")}
                if all(np.isfinite(list(increases.values()))) and increases["td3"] != increases["ddpg"]:
                    more = max(increases, key=increases.get)
                    phrase = "o maior aumento" if increases[more] > 0 else "a menor redução"
                    lines.append(f"{KINDS_PT[kind]}. {more.upper()} apresentou {phrase} de Jγ "
                                 f"na transição para medições ruidosas ({number(increases[more])}).")
            lines.extend(["", "| Método | Validação final − melhor sem ruído | Validação final − melhor com ruído |",
                          "|---|---:|---:|"])
            for alg in ("td3", "ddpg"):
                a = validation_drift(root, system, "A_g099", alg)
                b = validation_drift(root, system, "B_g099", alg)
                lines.append(f"| {alg.upper()} | {a} | {b} |")
            lines.extend(["", "A diferença de validação usa o critério de seleção de cada sistema. "
                          "As curvas mostram a evolução entre os checkpoints.", ""])
            for alg in ("td3", "ddpg"):
                b, a = noisy[alg,"last"], noisy[alg,"best"]
                lines.append(f"Com ruído, o checkpoint final do {alg.upper()} variou "
                             f"{delta(b,a,'cost')} em J₁ e {delta(b,a,'success',100)} p.p. em estabilização "
                             "frente ao selecionado.")
            lines.append("")
        plots = [(label, root / system / name) for label, name in (
            ("Sem ruído, melhores", "trajectories_A_best.png"), ("Sem ruído, finais", "trajectories_A_last.png"),
            ("Ruído de medição, melhores", "trajectories_B_best.png"), ("Ruído de medição, finais", "trajectories_B_last.png"),
            ("Validação", "validation.png"))]
        links = [f"[{label}]({path.relative_to(root)})" for label, path in plots if path.exists()]
        lines.extend([" · ".join(links), ""])
    lines.extend((Path(__file__).parent / "metodo_measurement_noise.md").read_text().splitlines())
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
