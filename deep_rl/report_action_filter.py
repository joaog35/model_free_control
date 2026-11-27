"""Write the EMA study report from the frozen selections and paired metrics."""
import argparse
from pathlib import Path
import shutil

from action_filter_study import JOBS, METRICS
from compare_ddpg_td3 import read_json
from measurement_noise_study import CONDITIONS, SYSTEMS
from reuse_td3_comparison import rows

SYSTEM_LABELS = {"vdp": "Van der Pol", "pendulum": "Pêndulo invertido"}
METRIC_LABELS = dict(discounted_cost="Jγ", cost="J₁", success="Estabilização (%)",
                     effort="Esforço ∫u² dt", saturation="Saturação (%)",
                     failed="Falhas (%)", smoothness="Sᵤ")
PERCENT = {"success", "saturation", "failed"}


def fmt(value, metric=None, delta=False):
    x = float(value) * (100 if metric in PERCENT else 1)
    return f"{x:+.5g}" if delta else f"{x:.5g}"


def render(root):
    selections = read_json(root / "selection.json")
    lines = ["# Filtragem causal da ação de TD3 e DDPG", "",
             "Foram usados exclusivamente os 48 checkpoints `best.pt` do estudo de ruído de "
             "medição, com pesos congelados e seeds 10, 11 e 12. Cada filtro foi simulado em malha "
             "fechada. Cada linha de seleção corresponde a uma combinação de sistema, condição e algoritmo.",
             "", "A_g1 e A_g099 são as condições limpas com γ = 1 e 0.99. B_g099 e B_g098 "
             "usam medições ruidosas com γ = 0.99 e 0.98, respectivamente.",
             "", "## Validação", "",
             "A tabela mostra o custo, a suavidade e a escolha **α selecionado**. Sᵤ é a média de "
             "Δu² entre passos consecutivos do controle aplicado. No Van der Pol, o escore dá "
             "peso igual aos grupos de domínio e perturbações e soma J₁ à taxa média de custo no "
             "quinto final multiplicada por 4 s. A ordenação usa primeiro as falhas. No pêndulo, "
             "usa-se Jγ médio. Cada seed tem o mesmo peso, e empates mantêm o maior α. A escolha "
             "foi gravada antes da etapa de teste. [Escolhas congeladas](selection.json)", "",
             "| Sistema | Condição | Método | α | Falhas | Jγ | J₁ | Escore VdP | Sᵤ |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for system, cond, alg in JOBS:
        ref = f"{system}/{cond}/{alg}"
        for r in rows(root / ref / "validation_summary.csv"):
            alpha = float(r["alpha"])
            marker = f"**{alpha:g}**" if alpha == selections[ref] else f"{alpha:g}"
            score = fmt(r["score"]) if "score" in r else "—"
            lines.append(f"| {SYSTEM_LABELS[system]} | [{cond}]({ref}/validation_summary.csv) | "
                         f"{alg.upper()} | {marker} | {r['failures']} | {fmt(r['discounted_cost'])} | "
                         f"{fmt(r['cost'])} | {score} | {fmt(r['smoothness'])} |")
    wins = ["/".join(j) for j in JOBS if selections["/".join(j)] < 1.]
    lines += ["", f"O filtro melhorou o critério da validação em **{len(wins)}/{len(JOBS)}** "
              "combinações. Onde α = 1 venceu, a filtragem avaliada ficou sem ganho no critério "
              "de seleção.", "", "## Teste separado", "",
              "Cada célula apresenta média ± DP entre sementes / DP médio entre realizações "
              "do sensor. Esse último DP é calculado por par de semente e condição inicial, e "
              "vale zero por convenção no caso determinístico. As métricas por rollout, os "
              "agregados por seed e os contadores de falhas estão nos CSVs de cada combinação.", ""]
    comparisons = []
    for system in SYSTEMS:
        lines.extend([f"### {SYSTEM_LABELS[system]}", "",
                      "| Condição | Método | Variante | α | Jγ | J₁ | Estab. (%) | Esforço | Saturação (%) | Falhas | Sᵤ |",
                      "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for s, cond, alg in JOBS:
            if s != system:
                continue
            ref = f"{system}/{cond}/{alg}"
            base, selected = rows(root / ref / "test_summary.csv")
            for r in (base, selected):
                values = []
                for m in METRICS:
                    if m == "failed":
                        values.append(f"{r['failures']}/{r['rollouts']}")
                    else:
                        values.append(f"{fmt(r[m],m)} ± {fmt(r[m+'_seed_sd'],m)} / {fmt(r[m+'_noise_sd'],m)}")
                lines.append(f"| [{cond}]({ref}/test_summary.csv) | {alg.upper()} | "
                             f"{'Original' if r['variant']=='original' else 'Selecionado'} | "
                             f"{float(r['alpha']):g} | "+" | ".join(values)+" |")
            change = {m: float(selected[m])-float(base[m]) for m in METRICS}
            comparisons.append(dict(system=system, condition=cond, algorithm=alg,
                                    alpha=selected["alpha"], **change))
        lines += ["", f"[Gráfico sem ruído]({system}_A.png) · [Gráfico com ruído de medição]({system}_B.png)", ""]
    lines += ["### Variação selecionado − original", "",
              "As variações são calculadas dentro de cada combinação. A estabilização e a "
              "saturação estão em pontos percentuais.", "",
              "| Sistema | Condição | Método | α | ΔJγ | ΔJ₁ | ΔEstab. | ΔEsforço | ΔSaturação | ΔSᵤ |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    from td3_study import write_csv
    write_csv(root/"test_deltas.csv", comparisons)
    for r in comparisons:
        values = [fmt(r[m], m, True) for m in METRICS if m != "failed"]
        lines.append(f"| {SYSTEM_LABELS[r['system']]} | {r['condition']} | {r['algorithm'].upper()} | "
                     f"{float(r['alpha']):g} | "+" | ".join(values)+" |")
    effective = [r for r in comparisons if float(r["alpha"]) < 1.]
    if effective:
        def count(field):
            return sum(r[field] < 0. for r in effective)
        lines += ["", f"Entre as {len(effective)} escolhas com α < 1, Sᵤ caiu em "
                  f"{count('smoothness')}, o esforço caiu em {count('effort')}, Jγ caiu em "
                  f"{count('discounted_cost')} e J₁ caiu em {count('cost')}. "
                  "A variação de Sᵤ mede oscilações de passo a passo. O esforço mede a "
                  "energia quadrática acumulada do comando. A média móvel também atrasa a "
                  "resposta, o que pode elevar o custo ou diminuir a estabilização mesmo "
                  "quando Sᵤ cai."]
        lines += ["", "#### Efeito no custo físico", ""]
        for r in (min(effective, key=lambda r: r["cost"]), max(effective, key=lambda r: r["cost"])):
            key = f"{r['system']}/{r['condition']}/{r['algorithm']}"
            base, chosen = rows(root / key / "test_summary.csv")
            lines.append(
                f"- **{SYSTEM_LABELS[r['system']]} · {r['condition']} · {r['algorithm'].upper()}**. "
                f"Com α = {float(r['alpha']):g}, J₁ foi de {fmt(base['cost'])} para {fmt(chosen['cost'])}, "
                f"Sᵤ de {fmt(base['smoothness'])} para {fmt(chosen['smoothness'])} e o esforço de "
                f"{fmt(base['effort'])} para {fmt(chosen['effort'])}. A estabilização variou "
                f"{fmt(r['success'], 'success', True)} p.p. [Detalhes]({key}/test_summary.csv)")
        drops = sum(r["success"] < 0 for r in effective)
        gains = sum(r["success"] > 0 for r in effective)
        lines += ["", f"A estabilização aumentou em {gains} combinações filtradas e caiu em {drops}."]
    lines += ["", "## Protocolo e reprodução", "",
              "- Primeira ação aplicada igual à primeira proposta da rede, limitada ao intervalo físico. "
              "A seguir, aplica-se (1 − α)·u anterior + α·v atual. O estado do filtro reinicia "
              "a cada rollout. O teste gera uma trajetória independente para α = 1 e outra para o α selecionado.",
              "- Plantas, custos, passos de tempo, ângulos, integradores e limites foram mantidos. "
              "No pêndulo, RK4 na validação e DOP853 de passo fixo no teste. Medições são geradas "
              "sobre o estado que resulta da ação filtrada. O OU de exploração ficou desligado.",
              "- Condições iniciais e sementes de sensor vieram do estudo anterior. Foram usadas três "
              "realizações por caso ruidoso na validação e doze no teste. Os hashes dos bancos de teste "
              "foram conferidos com o estudo anterior. A validação sem filtro foi conferida contra o "
              "simulador anterior com seed 10. No teste, as trajetórias e métricas de α = 1 das três "
              "seeds foram comparadas com os arquivos salvos, com tolerâncias de 2×10⁻⁶ absoluta e relativa.",
              "- Cada combinação registra os hashes dos checkpoints, os `run.json` de origem, "
              "os protocolos de validação e teste, CSVs de métricas e NPZs. Os NPZs guardam `states`, "
              "`proposals` e `actions`, organizados por realização, condição inicial e passo. "
              "Arquivos `original_*.npz` guardam a referência independente do teste.",
              "- As figuras usam seed 10, primeiro caso e primeira realização, com θ₀ = 2.65 rad "
              "e ω₀ = −3.50 rad/s no pêndulo. DDPG em azul, TD3 em verde, original pontilhado e "
              "selecionado em linha contínua. IPOPT nominal em laranja nos casos compatíveis. Quando α = 1 é "
              "selecionado, as duas curvas coincidem.",
              "", "```bash",
              "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg",
              "export MPLCONFIGDIR=/tmp/ddpg_td3_mpl",
              "OUT=deep_rl/results_action_filter_repro",
              'python deep_rl/action_filter_study.py "$OUT"',
              'python deep_rl/report_action_filter.py "$OUT"',
              "```"]
    (root / "REPORT.md").write_text("\n".join(lines)+"\n")
    shutil.copyfile(__file__, root / "report_action_filter.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    render(parser.parse_args().root)
