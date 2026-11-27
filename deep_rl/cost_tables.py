"""Generate the TD3/DDPG LaTeX cost tables from archived rollouts."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parent
METHODS = ("td3", "ddpg")
SEEDS = (10, 11, 12)
HISTORICAL = ("vdp_g09_legacy", "vdp_g1_legacy", "vdp_g09_5s", "vdp_g09_10s",
              "vdp_g09_20s", "vdp_g0995", "vdp_g0999")
CONDITIONS = ("A_g1", "A_g099", "B_g099", "B_g098")
GAP = r"\shortstack{Gap médio vs. IPOPT (\%)\\TD3 / DDPG}"
NOTE = (r"O gap usa $J_\gamma$ com o $\gamma$ da própria condição. Valores positivos "
        r"indicam custo superior ao IPOPT. A média dá o mesmo peso às sementes "
        r"e, dentro de cada semente, aos casos. Cada percentual é calculado antes da média.")


def read_json(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


class Evaluation:
    def __init__(self, folder):
        self.folder = folder
        dest = folder / "evaluation"
        protocol = read_json(dest / "protocol.json")
        self.system = "pendulum" if "pendulum" in folder.parts else "vdp"
        self.noise = protocol.get("measurement_enabled", False)
        self.reps = protocol.get("replicates", 1)
        self.kinds = ("best", "last") if "initials" in protocol else ("best",)
        self.initials = protocol.get("initials", protocol.get("test"))
        self.seconds = protocol.get("seconds", protocol.get("window_s"))
        self.dt = protocol["dt"]
        self.plant = None
        for method in METHODS:
            for seed in SEEDS:
                run = read_json(folder / method / str(seed) / "run.json")
                if self.system == "pendulum":
                    plant = run["plant"]
                    if plant["T"] != self.seconds:
                        raise ValueError(f"Horizonte incompatível em {folder}")
                else:
                    meta = run["metadata"]
                    plant = {k: meta[k] for k in ("mu", "dt", "action_limit", "gamma")}
                if self.plant is None:
                    self.plant = plant
                if plant != self.plant or plant["dt"] != self.dt or (
                    plant["gamma"] != protocol.get("gamma", plant["gamma"])
                    or plant.get("action_limit", plant.get("u_max")) !=
                    protocol.get("action_limit", plant.get("action_limit", plant.get("u_max")))
                    or run.get("measurement", {}).get("enabled", False) != self.noise
                ):
                    raise ValueError(f"Protocolos incompatíveis em {folder}")
                if self.noise:
                    sensor = run["measurement"]
                    if (sensor["sigma"], sensor["test_seed"], sensor["test_replicates"]) != (
                            protocol["sigma"], protocol["test_seed"], self.reps):
                        raise ValueError(f"Banco de ruído incompatível em {folder}")
        self.gamma = self.plant["gamma"]
        self.cases = {}
        for r in rows(dest / "cases.csv"):
            case = int(r["case"])
            key = (r["algorithm"], r.get("checkpoint", "best"), int(r["seed"]),
                   case, int(r.get("replicate", 0)))
            if key in self.cases or [float(r["x1"]), float(r["x2"])] != self.initials[case]:
                raise ValueError(f"Pareamento incompatível em {folder}: {key}")
            if float(r.get("seconds", self.seconds)) != self.seconds:
                raise ValueError(f"Horizonte incompatível em {folder}: {key}")
            self.cases[key] = r
        expected = {(method, kind, seed, case, rep)
                    for method in METHODS for kind in self.kinds for seed in SEEDS
                    for case in range(len(self.initials)) for rep in range(self.reps)}
        if self.cases.keys() != expected:
            raise ValueError(f"Banco de avaliações incompleto em {folder}")
        self.summary = {(r["algorithm"], r.get("checkpoint", "best")): r
                        for r in rows(dest / "summary.csv") if r.get("group", "todos") == "todos"}
        if self.summary.keys() != {(m, k) for m in METHODS for k in self.kinds}:
            raise ValueError(f"Resumo incompleto em {folder}")
        for (method, kind), row in self.summary.items():
            for field in ("discounted_cost", "cost"):
                values = self.seed_means(method, kind, lambda r, _: float(r[field]))
                suffix = "_seed_sd" if len(self.kinds) == 2 else "_sd"
                np.testing.assert_allclose(mean(values), float(row[field]), rtol=1e-12)
                np.testing.assert_allclose(np.std(values, ddof=1), float(row[field + suffix]), rtol=1e-12)
                if self.noise:
                    noise_sd = mean(np.std([
                        float(self.cases[method, kind, seed, case, rep][field])
                        for rep in range(self.reps)], ddof=1)
                        for seed in SEEDS for case in range(len(self.initials)))
                    np.testing.assert_allclose(noise_sd, float(row[field + "_noise_sd"]), rtol=1e-12)

    def seed_means(self, method, kind, metric):
        return [mean(metric(self.cases[method, kind, seed, case, rep], case)
                     for case in range(len(self.initials)) for rep in range(self.reps)) for seed in SEEDS]

    def reference_key(self, case):
        return json.dumps([self.system, self.seconds, self.plant, self.initials[case]], sort_keys=True)

    def gaps(self, kind, references):
        costs = [float(references[self.reference_key(case)]["discounted_cost"])
                 for case in range(len(self.initials))]
        if not all(np.isfinite(c) and c > 0 for c in costs):
            raise ValueError(f"Denominador inválido em {self.folder}")
        return " / ".join(number(mean(self.seed_means(
            method, kind, lambda r, case:
            100 * (float(r["discounted_cost"]) - costs[case]) / costs[case])), 2)
            for method in METHODS)


def number(value, digits=3):
    value = float(value)
    if not np.isfinite(value):
        return r"\(\infty\)" if np.isposinf(value) else "N/D"
    return f"{value:.{digits}f}".replace(".", ",")


def spread(row, field, suffix, digits=3, scale=1, noisy=False):
    result = (number(float(row[field]) * scale, digits) + r" \(\pm\) " +
              number(float(row[field + suffix]) * scale, digits))
    if noisy:
        result += " / " + number(float(row[field + "_noise_sd"]) * scale, digits)
    return result


def latex_table(caption, label, columns, body, note):
    return "\n".join([
        r"\begin{table}[htbp]", r"\centering", rf"\caption{{{caption}}}",
        rf"\label{{tab:{label}}}", r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{" + "ll" + "r" * (len(columns) - 2) + "}",
        r"\toprule", " & ".join(columns) + r" \\", r"\midrule",
        *body, r"\bottomrule", r"\end{tabular}%", r"}", r"\par\smallskip",
        r"\begin{minipage}{\linewidth}\footnotesize", note, r"\end{minipage}",
        r"\end{table}", "",
    ])


def historical_table(evaluations, references):
    body = []
    for ev in evaluations:
        cells = [ev.folder.name.replace("_", r"\_"), number(ev.gamma, 3)]
        for field in ("discounted_cost", "cost"):
            cells.extend(spread(ev.summary[m, "best"], field, "_sd") for m in METHODS)
        cells.append(" / ".join(number(float(ev.summary[m, "best"]["success"]) * 100, 1)
                                + r"\%" for m in METHODS))
        body.append(" & ".join(cells + [ev.gaps("best", references)]) + r" \\")
    return latex_table("Custos nas condições históricas de Van der Pol.", "custos-vdp-historicos",
                       ["Condição", r"$\gamma$", r"$J_\gamma$ TD3", r"$J_\gamma$ DDPG",
                        r"$J_1$ TD3", r"$J_1$ DDPG", "Sucesso TD3 / DDPG", GAP], body,
                       r"Custos em média \(\pm\) DP amostral das médias por semente. " + NOTE +
                       r" O horizonte é o da avaliação arquivada em cada condição.")


def noise_table(title, system, evaluations, references):
    body = []
    for ev in evaluations:
        condition = "com ruído de medição" if ev.noise else "sem ruído de medição"
        body.append(r"\multicolumn{9}{l}{$\gamma = " + number(ev.gamma, 2) + "$, " +
                    condition + r"} \\")
        for kind, name in (("best", "Melhor por validação"), ("last", "Final")):
            gap = ev.gaps(kind, references)
            for method in METHODS:
                r = ev.summary[method, kind]
                cells = [name, method.upper()]
                for field, digits, scale in (("discounted_cost", 3, 1), ("cost", 3, 1),
                                             ("success", 1, 100), ("effort", 3, 1),
                                             ("saturation", 2, 100)):
                    cells.append(spread(r, field, "_seed_sd", digits, scale, ev.noise))
                cells.extend([f"{r['failures']}/{r['rollouts']}", gap if method == "td3" else ""])
                body.append(" & ".join(cells) + r" \\")
        if ev is not evaluations[-1]:
            body.append(r"\midrule")
    return latex_table(f"Custos de TD3 e DDPG em {title}.", f"custos-{system}-medicao",
                       ["Checkpoint", "Método", r"$J_\gamma$", r"$J_1$",
                        r"Estabilização (\%)", r"$\int u^2\,dt$", r"Saturação (\%)", "Falhas", GAP],
                       body, r"Média \(\pm\) DP amostral entre sementes. Após a barra nas condições "
                       r"ruidosas, média dos DPs entre realizações do sensor por semente e caso. " +
                       NOTE + " Cada par de gaps aparece uma vez por checkpoint. Com ruído, o gap é nominal. "
                       "O custo de cada realização do sensor é comparado ao IPOPT determinístico "
                       "em malha aberta, com estado inicial verdadeiro e sem ruído, usando o mesmo "
                       "caso, horizonte e desconto. As realizações têm peso igual.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", type=Path, default=ROOT / "results_ddpg_td3")
    parser.add_argument("--noise", type=Path, default=ROOT / "results_ddpg_td3_measurement_noise")
    parser.add_argument("--output", type=Path, default=ROOT / "tabelas_custos_td3_ddpg.tex")
    parser.add_argument("--references", type=Path, default=ROOT / "ipopt_custos_td3_ddpg.csv")
    parser.add_argument("--solve", action="store_true", help="Completar as referências determinísticas")
    parser.add_argument("--include-historical", action="store_true",
                        help="Incluir a tabela adicional dos experimentos históricos de Van der Pol")
    args = parser.parse_args()
    historical = [Evaluation(args.clean / name) for name in HISTORICAL] if args.include_historical else []
    measurement = {system: [Evaluation(args.noise / system / name) for name in CONDITIONS]
                   for system in ("vdp", "pendulum")}
    if args.solve:
        from solve_cost_tables import complete
        complete(historical + [ev for group in measurement.values() for ev in group],
                 args.references, args.noise)
    references = {r["problem"]: r for r in rows(args.references)}
    lines = [
        r"% Requer \usepackage{booktabs,graphicx}.",
        "% Custos das políticas: evaluation/cases.csv e evaluation/summary.csv em:",
        "%   deep_rl/results_ddpg_td3_measurement_noise/<sistema>/<condição>/",
        f"% Custos e procedência do IPOPT: {args.references.name}.",
        "% O IPOPT usa o mesmo custo de estágio sem termo terminal e os mesmos limites.",
        "% Integração de Van der Pol em RK4, float32 nas políticas e float64 no IPOPT.",
        "% Integração do pêndulo em DOP853 com passo fixo.",
    ]
    if historical:
        lines.insert(3, "%   deep_rl/results_ddpg_td3/<condição histórica>/")
        lines.append(historical_table(historical, references))
    lines.extend([
        noise_table("Van der Pol", "vdp", measurement["vdp"], references),
        noise_table("pêndulo invertido", "pendulum", measurement["pendulum"], references),
    ])
    args.output.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
