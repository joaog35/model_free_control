"""Render a Markdown report from the evaluated paired experiments."""
import argparse
from pathlib import Path

import numpy as np

from compare_ddpg_td3 import ROOT, SECONDARY, read_json
from reuse_td3_comparison import rows


LABELS = {"vdp": "Van der Pol", "pendulum": "Pêndulo invertido"}


def number(value, places=3, scale=1):
    value = float(value) * scale
    if np.isnan(value):
        return "—"
    if np.isinf(value):
        return "∞" if value > 0 else "−∞"
    return f"{value:,.{places}f}".replace(",", " ").replace(".", ",")


def spread(row, key, places=3, scale=1):
    return f"{number(row[key], places, scale)} ± {number(row[key + '_sd'], places, scale)}"


def table(output):
    lines = ["# TD3 × DDPG com técnicas de treinamento compartilhadas", "",
             "As políticas foram avaliadas sem ruído em teste separado, com as seeds 10, 11 e 12 "
             "para cada algoritmo e condição. Cada valor após ± é o DP amostral das médias por seed.", ""]
    for system in ("vdp", "pendulum"):
        dest = output / system / "evaluation"
        by_seed = rows(dest / "seeds.csv")
        aggregate = rows(dest / "summary.csv")
        paired = rows(dest / "paired.csv")
        td3, ddpg = [r for r in aggregate if r["group"] == "todos"]
        lines += [f"## {LABELS[system]}", "",
                  "| Métrica | TD3 | DDPG |", "|---|---:|---:|"]
        for label, key, places, scale in (
            ("Custo descontado", "discounted_cost", 3, 1),
            ("Custo sem desconto", "cost", 3, 1),
            ("Estabilização (%)", "success", 1, 100),
            ("Esforço ∫u² dt", "effort", 3, 1),
            ("Saturação (%)", "saturation", 2, 100),
        ):
            lines.append(f"| {label} | {spread(td3, key, places, scale)} | {spread(ddpg, key, places, scale)} |")
        lines.append(f"| Falhas / rollouts | {td3['failures']}/{td3['rollouts']} | {ddpg['failures']}/{ddpg['rollouts']} |")
        for label, key in (
            ("Interações por seed", "interactions"),
            ("Rodadas de crítico por seed", "critic_rounds"),
            ("Passos de otimizadores dos críticos por seed", "critic_updates"),
            ("Passos de otimizador do ator por seed", "actor_updates"),
            ("Parâmetros do ator", "actor_parameters"),
            ("Parâmetros de cada crítico", "critic_parameters"),
            ("Parâmetros online", "online_parameters"),
            ("Parâmetros incluindo alvos", "parameters_with_targets"),
        ):
            cells = [number(next(r[key] for r in by_seed if r["algorithm"] == method), 0)
                     for method in ("td3", "ddpg")]
            lines.append(f"| {label} | {' | '.join(cells)} |")
        time = [[float(r["seconds"]) for r in by_seed if r["algorithm"] == method]
                for method in ("td3", "ddpg")]
        lines += ["| Tempo por treino (s) | " + " | ".join(
            f"{number(np.mean(ts), 1)} ± {number(np.std(ts, ddof=1), 1)}" for ts in time) + " |", ""]
        diffs = [float(r["ddpg_minus_td3"]) for r in paired]
        best_count = sum(d < 0 for d in diffs)
        a_cost, b_cost = float(td3["discounted_cost"]), float(ddpg["discounted_cost"])
        relative = (100 * (b_cost/a_cost - 1) if np.isfinite([a_cost, b_cost]).all() and a_cost > 0 else np.nan)
        if np.isfinite(relative) and relative != 0:
            change = "menor" if relative < 0 else "maior"
            lines += [f"O custo médio do DDPG foi {number(abs(relative), 1)}% {change}. "
                      f"Os custos médios por seed do DDPG tiveram DP de {number(ddpg['discounted_cost_sd'])}, "
                      f"frente a {number(td3['discounted_cost_sd'])} no TD3."]
        lines += [
            f"As diferenças pareadas de custo descontado (DDPG − TD3) nas seeds 10, 11 e 12 foram "
            f"{', '.join(number(d) for d in diffs)}. O DDPG teve custo menor em {best_count}/3 sementes.", "",
            "| Grupo do teste | Custo TD3 | Custo DDPG | Estabilização TD3 | Estabilização DDPG |",
            "|---|---:|---:|---:|---:|"]
        for group in dict.fromkeys(r["group"] for r in aggregate if r["group"] != "todos"):
            a, b = [r for r in aggregate if r["group"] == group]
            lines.append(f"| {group} | {spread(a, 'cost')} | {spread(b, 'cost')} | "
                         f"{spread(a, 'success', 1, 100)}% | {spread(b, 'success', 1, 100)}% |")
        lines += ["", "| Seed | Passo selecionado TD3 | Passo selecionado DDPG | Validação TD3 | Validação DDPG |",
                  "|---|---:|---:|---:|---:|"]
        for seed in (10, 11, 12):
            a, b = [r for r in by_seed if int(r["seed"]) == seed]
            lines.append(f"| {seed} | {number(a['best_step'], 0)} | {number(b['best_step'], 0)} | "
                         f"{number(a['best_validation'])} | {number(b['best_validation'])} |")
        if system == "vdp":
            selected = next(r for r in by_seed if r["algorithm"] == "ddpg" and r["seed"] == "12")
            last = rows(output / "vdp/ddpg/12/validation.csv")[-1]
            lines += ["", f"Na seed 12 do DDPG, o custo de validação foi {number(selected['best_validation'])} "
                      f"no checkpoint selecionado e {number(last['cost'])} ao final do orçamento. "
                      "O custo do teste descreve as políticas selecionadas por validação. "
                      "A curva mostra a variabilidade ao longo do treino."]
        if td3.get("reference_cases"):
            per_case = rows(dest / "cases.csv")
            percentages = {
                method: np.mean([
                    100 * (float(r["discounted_cost"]) - float(r["reference_cost"])) /
                    float(r["reference_cost"])
                    for r in per_case if r["algorithm"] == method and r.get("reference_cost")
                ]) for method in ("td3", "ddpg")
            }
            lines += ["", f"Nos {td3['reference_cases']} casos coincidentes com a referência numérica, "
                      f"o custo de referência médio foi {number(td3['reference_cost'])}. "
                      f"Os gaps médios foram {number(td3['reference_gap'])} "
                      f"({number(percentages['td3'], 2)}%) no TD3 e "
                      f"{number(ddpg['reference_gap'])} ({number(percentages['ddpg'], 2)}%) no DDPG."]
        if system == "pendulum":
            effect = 100 * (float(ddpg["success"]) - float(td3["success"]))
            effort_reduction = 100 * (1 - float(ddpg["effort"]) / float(td3["effort"]))
            lines += ["", f"A diferença DDPG − TD3 na estabilização foi de {number(effect, 1)} "
                      f"pontos percentuais. A redução relativa no esforço foi de {number(effort_reduction, 1)}%."]
        lines += ["", figures(system), ""]
    lines += ["## Condições históricas de Van der Pol", "",
              "Cada linha usa três sementes por método e 20 mil interações por semente. "
              "Consulte o custo sem desconto e a estabilização ao interpretar os descontos fortes.", "",
              "| Condição | γ | Jγ TD3 | Jγ DDPG | J₁ TD3 | J₁ DDPG | Sucesso TD3 / DDPG |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    ddpg_wins = 0
    stabilized = False
    for name, original in SECONDARY.items():
        source = ROOT / "results_td3_study" / original / "10" / "run.json"
        discount = read_json(source)["config"]["gamma"]
        td3, ddpg = [r for r in rows(output / name / "evaluation/summary.csv") if r["group"] == "todos"]
        ddpg_wins += float(ddpg["discounted_cost"]) < float(td3["discounted_cost"])
        stabilized |= any(float(r["success"]) > 0 for r in (td3, ddpg))
        lines.append(f"| [{name}]({name}/evaluation/summary.csv) | {number(discount, 3)} | "
                     f"{spread(td3, 'discounted_cost')} | {spread(ddpg, 'discounted_cost')} | "
                     f"{spread(td3, 'cost')} | {spread(ddpg, 'cost')} | "
                     f"{number(td3['success'], 1, 100)}% / {number(ddpg['success'], 1, 100)}% |")
    lines += ["", f"O DDPG teve custo descontado menor em {ddpg_wins}/{len(SECONDARY)} estratos curtos."]
    if not stabilized:
        lines += ["Nenhum método atingiu o critério de estabilização nesses estratos."]
    lines += ["", "Nos estratos curtos, o desconto e a janela alteram a interpretação do custo. "
              "Cada diferença é calculada dentro da própria condição. Os CSVs por estrato contêm "
              "esforço, saturação, falhas, tempo, parâmetros e contagem de atualizações.", "",
              "As diferenças medem a transferência da configuração inteira sob as respectivas regras de "
              "atualização. Com três sementes, a dispersão entre execuções e os pares individuais são "
              "centrais para a leitura dos resultados.", ""]
    for name in SECONDARY:
        lines += [f"- `{name}`. {figures(name)}"]
    lines += ["", (ROOT / "metodo_ddpg_td3.md").read_text().replace("# Protocolo TD3 × DDPG\n\n", "", 1)]
    (output / "REPORT.md").write_text("\n".join(lines))


def figures(system):
    base = f"{system}/evaluation"
    labels = (("Validação", "validation"), ("Estados", "states"), ("Controle", "control"),
              ("Fase", "phase"), ("Distribuição", "distribution"))
    return " · ".join(f"[{label}]({base}/{file}.png)" for label, file in labels) + f" · [Por caso]({base}/cases.csv) · [Por semente]({base}/seeds.csv)"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    table(args.output)
