"""Append the measured results of the completed full-budget study to REPORT.md."""
import argparse
from pathlib import Path
from statistics import median

from evaluate_td3_full import ROOT, read_csv

VARIANTS = ("full_A", "full_B", "full_C")


def number(x, digits=2):
    if x in (None, ""):
        return "—"
    return f"{float(x):.{digits}f}".replace(".", ",")


def cell(row, key, digits):
    return f"{number(row[key + '_mean'], digits)} ± {number(row[key + '_sd'], digits)}"


def percent(new, old):
    return 100 * (float(new) / float(old) - 1)


def make_report(root):
    output = root / "evaluation"
    summary = {(r["variant"], r["checkpoint_kind"], r["group"], float(r["seconds"])): r
               for r in read_csv(output / "summary.csv")}
    individual = read_csv(output / "per_seed.csv")
    trajectories = read_csv(output / "trajectories.csv")
    local = read_csv(output / "stability.csv")
    runs = read_csv(output / "runs.csv")
    if len(runs) != 9 or len({(r["variant"], r["seed"]) for r in runs}) != 9:
        raise ValueError("The complete nine-run study is required")

    def best(variant, group, horizon):
        return summary[variant, "best", group, horizon]

    def compare(trial, reference, group, horizon):
        return percent(best(trial, group, horizon)["cost_mean"],
                       best(reference, group, horizon)["cost_mean"])

    lines = [
        "## Resultados por horizonte",
        "",
        "Média ± desvio padrão entre as três seeds dos melhores checkpoints. "
        "A coluna de falhas conta trajetórias e seeds com falha. A norma é o RMS do último quinto.",
        "",
        "| Inicial | Janela (s) | Config. | Custo sem desconto | Norma RMS final | Taxa de custo final | Falhas / seeds |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for group, label in (("domain", "Domínio"), ("near", "Perturbações"), ("origin", "Origem exata")):
        for horizon in (20, 40, 80):
            for variant in VARIANTS:
                r = best(variant, group, horizon)
                lines.append(f"| {label} | {horizon} | {variant[-1]} | {cell(r, 'cost', 2)} | "
                             f"{cell(r, 'tail_norm', 4)} | {cell(r, 'tail_cost_rate', 4)} | "
                             f"{r['failures']} / {r['failed_seeds']} |")

    lines += [
        "", "Na tabela seguinte, o custo exclui a origem. A última coluna mostra o custo do "
        "checkpoint de 250 mil passos, avaliado nos mesmos estados. O melhor checkpoint é escolhido "
        "pela validação de 20 s.", "",
        "| Config. | Seed | Transições em best.pt | Custo 80 s best | Estado + esforço | "
        "Norma RMS final | Taxa final | Custo 80 s last |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in runs:
        variant, seed = run["variant"], run["seed"]
        pair = {r["checkpoint_kind"]: r for r in individual if r["variant"] == variant
                and r["seed"] == seed and r["group"] == "non_origin" and float(r["seconds"]) == 80}
        r, last = pair["best"], pair["last"]
        lines.append(f"| {variant[-1]} | {seed} | {run['transitions']} | {number(r['cost'])} | "
                     f"{number(r['state_cost'])} + {number(r['control_cost'])} | "
                     f"{number(r['tail_norm'], 4)} | {number(r['tail_cost_rate'], 4)} | "
                     f"{number(last['cost'])} |")

    lines += [
        "", "## Equilíbrio e estabilidade local", "",
        "| Config. | Seed | u(0) | ‖F_cl(0)‖ | ∂u/∂x na origem | Autovalores | ρ | Diagnóstico |",
        "|---|---:|---:|---:|---|---|---:|---|",
    ]
    classification = {"origin_not_equilibrium": "Origem fora do equilíbrio",
                      "locally_stable": "Localmente estável",
                      "locally_unstable": "Localmente instável",
                      "inconclusive": "Inconclusivo"}
    for r in local:
        if r["checkpoint_kind"] != "best" or r["variant"] not in VARIANTS:
            continue
        signs = [f"{float(r[f'eig{k}_real']):.9f}{float(r[f'eig{k}_imag']):+.9f}i"
                 for k in (1, 2)] if r["equilibrium"] == "1" else []
        gain = "/".join(number(r.get(k), 5) for k in ("du_dx1", "du_dx2"))
        lines.append(f"| {r['variant'][-1]} | {r['seed']} | {number(r['u_origin'], 7)} | "
                     f"{number(r['map_origin_norm'], 8)} | {gain} | "
                     f"{', '.join(signs) or '—'} | {number(r.get('spectral_radius'), 9)} | "
                     f"{classification[r['classification']]} |")

    lines += ["", "## Interpretação dos resultados", ""]
    comparisons = {v: compare(v, "full_A", "non_origin", 80) for v in VARIANTS[1:]}
    lines.append(f"- **Mesmo orçamento.** Em 80 s e excluindo a origem, a diferença de custo "
                 f"em relação a A foi {number(comparisons['full_B'], 1)}% para B e "
                 f"{number(comparisons['full_C'], 1)}% para C. Nas condições do domínio, a diferença "
                 f"para C foi {number(compare('full_C', 'full_A', 'domain', 80), 1)}%. "
                 "Sinal negativo indica redução de custo.")
    r = {v: best(v, "near", 80) for v in VARIANTS}
    small = {v: best(v, "r_0.001", 80) for v in VARIANTS}
    direction = "reduziu" if compare("full_C", "full_B", "near", 80) < 0 else "elevou"
    lines.append(f"- **Efeito da centragem.** C {direction} o custo nas perturbações em relação a B "
                 f"em {number(abs(compare('full_C', 'full_B', 'near', 80)), 1)}%. "
                 f"O RMS final médio passou de {number(r['full_B']['tail_norm_mean'], 5)} para "
                 f"{number(r['full_C']['tail_norm_mean'], 5)}. Para raio 0,001, a norma final "
                 f"média relativa ao raio inicial foi {number(small['full_B']['end_growth_mean'], 4)} "
                 f"em B e {number(small['full_C']['end_growth_mean'], 4)} em C. "
                 "Essas comparações excluem a origem exata.")
    for v in VARIANTS:
        rows = [r for r in trajectories if r["variant"] == v and r["checkpoint_kind"] == "best"
                and float(r["seconds"]) == 80 and r["group"] != "origin"]
        count = sum(float(r["tail_state_std"]) > .05 for r in rows)
        plateau = sum(float(r["tail_cost_rate"]) <= .001 for r in rows)
        shifted = sum(float(r["tail_state_std"]) <= .001 and float(r["tail_norm"]) > .01
                      for r in rows)
        j40, j80 = [float(best(v, "non_origin", t)["cost_mean"]) for t in (40, 80)]
        tail = best(v, "non_origin", 80)["tail_cost_rate_mean"]
        lines.append(f"- **Oscilações e custo em {v[-1]}.** {count}/{len(rows)} trajetórias "
                     f"tiveram dispersão temporal do estado acima de 0,05 nos últimos 16 s. "
                     f"Em {plateau}/{len(rows)}, a taxa de custo nesse trecho ficou em 10⁻³ ou menos. "
                     f"Em {shifted}/{len(rows)}, o estado permaneceu praticamente estacionário "
                     "fora da origem (dispersão ≤0,001 e RMS >0,01). "
                     f"Em média, J(80)−J(40) foi {number(j80 - j40)} e a taxa final foi "
                     f"{number(tail, 5)}. Esses valores medem persistência na janela observada.")
    stable = [r for r in local if r["variant"] == "full_C" and r["classification"] == "locally_stable"
              and r["checkpoint_kind"] == "best"]
    last = [r for r in local if r["variant"] == "full_C" and r["classification"] == "locally_stable"
            and r["checkpoint_kind"] == "last"]
    unstable = sum(r["variant"] == "full_C" and r["classification"] == "locally_unstable"
                   and r["checkpoint_kind"] == "best" for r in local)
    lines.append(f"- **Estabilidade local.** Entre os três melhores checkpoints de C, "
                 f"{len(stable)} foram classificados como localmente estáveis e {unstable} como "
                 "localmente instáveis. Nos checkpoints finais "
                 f"a contagem foi {len(last)}/3. A classificação exige equilíbrio e margem em torno de ρ=1. "
                 "O raio espectral descreve comportamento local. As trajetórias de domínio avaliam "
                 "outras regiões da malha fechada.")
    scores = {v: float(best(v, "non_origin", 80)["cost_mean"])
              + float(best(v, "non_origin", 80)["cost_sd"]) for v in VARIANTS}
    winner = min(scores, key=scores.get)
    lines.append(f"- **Custo e variabilidade.** Usando a soma descritiva da média e de um desvio padrão "
                 f"do custo a 80 s fora da origem, {winner[-1]} teve o menor valor. "
                 f"A, B e C obtiveram {number(scores['full_A'])}, {number(scores['full_B'])} e "
                 f"{number(scores['full_C'])}, respectivamente. Os três valores individuais "
                 "constam na tabela por seed.")
    domain_scores = {v: float(best(v, "domain", 80)["cost_mean"])
                     + float(best(v, "domain", 80)["cost_sd"]) for v in VARIANTS}
    domain_winner = min(domain_scores, key=domain_scores.get)
    lines.append(f"- **Condições do domínio.** Usando somente os seis estados de domínio, "
                 f"{domain_winner[-1]} teve o melhor compromisso pelo mesmo critério. "
                 f"B apresentou custo {cell(best('full_B', 'domain', 80), 'cost', 2)} "
                 f"e C apresentou {cell(best('full_C', 'domain', 80), 'cost', 2)}. "
                 "A média conjunta fora da origem dá peso maior às perturbações, "
                 "que são 28 dos 34 estados dessa comparação.")

    lines += ["", "## Diagnósticos dos críticos", "",
              "Resumo das amostras após 200 mil transições, agregando as três seeds "
              "por configuração. As taxas de atualização e a escala da recompensa são iguais.",
              "", "| Config. | Mediana de Q₁ médio | Máximo absoluto do alvo | "
              "Mediana do erro TD₁ absoluto médio | Mediana da norma do gradiente de Q₁ |",
              "|---|---:|---:|---:|---:|"]
    for v in VARIANTS:
        rows = [r for seed in (10, 11, 12) for r in read_csv(root / v / str(seed) / "critics.csv")
                if int(r["transitions"]) > 200000]
        q = median(float(r["q1_mean"]) for r in rows)
        target = max(float(r["target_abs_max"]) for r in rows)
        td = median(float(r["td1_abs_mean"]) for r in rows)
        grad = median(float(r["critic1_grad_norm"]) for r in rows)
        lines.append(f"| {v[-1]} | {number(q, 3)} | {number(target, 3)} | "
                     f"{number(td, 4)} | {number(grad, 4)} |")
    lines += ["", "Os diagnósticos do crítico registram a escala e o erro da atualização "
              "de valor. A escolha dos checkpoints usa as trajetórias de validação."]

    lines += [
        "", "## Comparação com os artefatos históricos", "",
        "Todos os números abaixo excluem a origem e usam os mesmos estados de teste. Os artefatos "
        "de μ=1 têm o mesmo orçamento desta rodada, exceto a variante da triagem de 20 mil. "
        "Os históricos originais usam o último checkpoint. A triagem usa seleção por validação longa. "
        "O checkpoint com μ=0,15 pertence a outra planta.", "",
        "| Artefato | Seeds | Checkpoint | Custo a 20 s | Custo a 40 s | Custo a 80 s | Taxa final a 80 s |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for v, kind, label in (("historical_gamma09", "last", "μ=1, γ=0,9"),
                           ("historical_gamma1", "last", "μ=1, γ=1"),
                           ("historical_mu015_gamma099", "last", "μ=0,15, γ=0,99"),
                           ("prior_20k_origin", "best", "Triagem de 20 mil com fator por norma"),
                           ("full_A", "last", "A, reprodução atual"),
                           ("full_B", "best", "B, contínuo"),
                           ("full_C", "best", "C, centrado")):
        a, b, c = [summary[v, kind, "non_origin", t] for t in (20, 40, 80)]
        lines.append(f"| {label} | {c['seeds']} | {kind} | {number(a['cost_mean'])} | "
                     f"{number(b['cost_mean'])} | {number(c['cost_mean'])} | "
                     f"{number(c['tail_cost_rate_mean'], 4)} |")

    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "results_td3_full")
    args = parser.parse_args()
    report = args.root / "REPORT.md"
    template = report if report.is_file() else ROOT / "results_td3_full" / "REPORT.md"
    content = template.read_text().split("\n## Resultados por horizonte", maxsplit=1)[0]
    report.write_text(content.rstrip() + "\n\n" + make_report(args.root))


if __name__ == "__main__":
    main()
