"""Render the measured TD3 ablations and numerical-reference results."""
import argparse
import json
from statistics import mean, median, stdev

import numpy as np

from analyze_td3_optimality import read, run_paths
from td3_optimality import OUT


def fmt(x, n=3):
    if x is None or x == "":
        return "—"
    return f"{float(x):.{n}f}".replace(".", ",")


def avg(values, n=2):
    return fmt(mean(values), n) + (f" ± {fmt(stdev(values),n)}" if len(values)>1 else "")


def diag(root, variants):
    result=[]
    for variant in variants:
        seed_paths=sorted((root/"diagnostics").glob(f"{variant}_*"))
        for ck in ("best","last"):
            paths=[p for p in seed_paths if p.name.endswith(f"_{ck}") and (p/"ranking.csv").exists()]
            if not paths:
                continue
            for h in (20,80):
                ranks=[r for p in paths for r in read(p/"ranking.csv")
                       if int(r["seconds"])==h and r["critic"]=="critico"]
                signs=[r for p in paths for r in read(p/"gradient_sign.csv")
                       if int(r["seconds"])==h and r["critic"]=="critico"
                       and float(r["tolerance"])==1e-4 and float(r["step"])==.01 and r["sign_agrees"]!=""]
                ctx=[r for p in paths for r in read(p/"batch_sensitivity.csv")
                     if r["critic"]=="critico" and r["mode"]=="train"]
                result.append(dict(variant=variant, checkpoint=ck, horizon=h, seeds=len(paths),
                    rho=np.nanmedian([float(r["rho"]) for r in ranks if r["rho"]]),
                    q_regret=median(float(r["q_regret"]) for r in ranks if r["q_regret"]),
                    actor_regret=median(float(r["actor_regret"]) for r in ranks if r["actor_regret"]),
                    grad_agrees=sum(int(r["sign_agrees"]) for r in signs), grad_total=len(signs),
                    q_span=median(float(r["q_span"]) for r in ctx),
                    grad_span=median(float(r["grad_span"]) for r in ctx),
                    context_reversals=sum(int(r["negative_grad"])>0 and int(r["positive_grad"])>0 for r in ctx),
                    context_total=len(ctx)))
    return result


def make_report(root):
    from td3_study import write_csv
    base=json.loads((root/"base_selection.json").read_text())["chosen"]
    confirm=json.loads((root/"confirmation_selection.json").read_text())["chosen"]
    runs=run_paths(root)
    candidates=tuple(v for v in ("reference","fixed","slow","delay","near","odd") if (v,10) in runs)
    group=[r for r in read(root/"evaluation/groups.csv") if r["horizon"]=="80"]
    gap=[r for r in read(root/"evaluation/optimality_by_seed.csv") if r["horizon"]=="80"]
    diagnostic=diag(root,("historical",*candidates))
    write_csv(root/"diagnostics"/"summary.csv",diagnostic)
    full=[]
    lines=["## Execuções e seleção","",
           f"A base da etapa 2 foi **{base}**, com o menor escore médio de validação entre as três seeds. "
           f"As ablações **{' e '.join(confirm)}** foram escolhidas para confirmação pelo escore da seed 10.",
           "",
           "| Conf. | Seed | Escore best | Escore last | Variação last−best | Estáveis / 25 | ρ best | ρ last |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for v in candidates:
        for (variant,s),path in runs.items():
            if variant!=v:
                continue
            h=read(path/"validation.csv")
            b=min(h,key=lambda r:(int(r["failures"]),float(r["score"])))
            l=h[-1]
            n=sum(r["classification"]=="locally_stable" and r["failures"]=="0" for r in h)
            full.append(dict(variant=v,seed=s,best=float(b["score"]),last=float(l["score"]),
                             degradation=float(l["score"])-float(b["score"]),n_stable=n))
            lines.append(f"| {v} | {s} | {fmt(b['score'],2)} | {fmt(l['score'],2)} | {fmt(full[-1]['degradation'],2)} | {n} | {fmt(b['rho'],7)} | {fmt(l['rho'],7)} |")
    write_csv(root/"run_summary.csv",full)
    lines+=["","## Críticos e decisão de uma ação","",
            "As medianas de Spearman, excesso de custo e sensibilidades agregam os seis estados por seed disponível. "
            "A coluna de concordância usa passo 0,01 e tolerância 10⁻⁴. Os arquivos detalham os outros passos, Q₂ e o menor crítico alvo.","",
            "| Conf. | Checkpoint | Janela (s) | Seeds | Spearman | Excesso da ação de Q₁ | Excesso da ação do ator | Sinal concordante | Amplitude Q₁ em treino | Inversões de sinal / casos |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in diagnostic:
        lines.append(f"| {r['variant']} | {r['checkpoint']} | {r['horizon']} | {r['seeds']} | {fmt(r['rho'])} | "
                     f"{fmt(r['q_regret'],5)} | {fmt(r['actor_regret'],5)} | {r['grad_agrees']}/{r['grad_total']} | "
                     f"{fmt(r['q_span'],5)} | {r['context_reversals']}/{r['context_total']} |")
    lines+=["","## Teste a 80 s e diferença para a referência numérica","",
            "Nas colunas de teste geral, as médias e desvios padrão são entre seeds. O gap usa os três casos numéricos do domínio e os três casos de perturbação separadamente. "
            "A parcela de cauda usa os últimos 16 s, nos mesmos três casos do domínio. A coluna de seeds inclui apenas o checkpoint indicado.","",
            "| Conf. | Checkpoint | Seeds | Custo domínio | Custo perturbações | Gap domínio | Gap perturbações | Cauda do TD3 no domínio | Falhas |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for v in candidates:
        for ck in ("best","stable","last"):
            g=[r for r in group if r["variant"]==v and r["checkpoint"]==ck]
            if not g:
                continue
            sub=lambda k:[float(r["cost"]) for r in g if r["group"]==k]
            gg=lambda k,f:[float(r[f]) for r in gap if r["variant"]==v and r["checkpoint"]==ck and r["group"]==k]
            failed=sum(int(r["failures"]) for r in g if r["group"] in ("domain","near","origin"))
            lines.append(f"| {v} | {ck} | {len(sub('domain'))} | {avg(sub('domain'))} | {avg(sub('near'),4)} | "
                         f"{avg(gg('domain','gap'))} | {avg(gg('near','gap'),4)} | {avg(gg('domain','tail_cost'))} | {failed} |")
    lines+=["","## Cobertura das transições","",
            "As bins abaixo usam raio 0,15 para separar a vizinhança. As frações são médias entre as seeds disponíveis em cada execução.","",
            "| Conf. | Seeds | Resets da mistura | Visitados com ‖x‖<0,15 | Amostrados com ‖x‖<0,15 | Visitados com ‖x‖≥0,5 |",
            "|---|---:|---:|---:|---:|---:|"]
    for v in candidates:
        vals=[]
        for (variant,_),path in runs.items():
            if variant != v:
                continue
            cov=read(path/"coverage.csv")
            resets=read(path/"resets.csv")
            vals.append((mean(int(r["near"]) for r in resets),
                         sum(int(r["visited"]) for r in cov[:4])/sum(int(r["visited"]) for r in cov),
                         sum(int(r["sampled"]) for r in cov[:4])/sum(int(r["sampled"]) for r in cov),
                         sum(int(r["visited"]) for r in cov[5:])/sum(int(r["visited"]) for r in cov)))
        lines.append(f"| {v} | {len(vals)} | "+" | ".join(fmt(100*mean(col),2)+"%" for col in zip(*vals))+" |")
    lines+=["","## Arquivos","",
            "- [Resumo de treino por seed](run_summary.csv), [seleção da base](base_selection.json) e [seleção de confirmações](confirmation_selection.json).",
            "- [Rankings e gradientes dos críticos](diagnostics/summary.csv), com CSVs detalhados por checkpoint.",
            "- [Estabilidade](evaluation/stability.csv), [métricas por trajetória](evaluation/trajectories.csv), [métricas por seed e grupo](evaluation/groups.csv) e [resumo](evaluation/summary.csv).",
            "- [Diferenças para a referência](evaluation/optimality_gaps.csv), [diferença por seed](evaluation/optimality_by_seed.csv), [soluções numéricas](numerical/reference.csv) e [convergência por inicialização](numerical/solver_starts.csv).",
            "- [Curvas de validação](plots/validacao.png), [críticos](plots/criticos.png), [cobertura](plots/cobertura.png) e trajetórias dos casos [0](plots/referencia_caso_0.png), [6](plots/referencia_caso_6.png), [12](plots/referencia_caso_12.png), [14](plots/referencia_caso_14.png), [22](plots/referencia_caso_22.png) e [30](plots/referencia_caso_30.png)."]
    return "\n".join(lines)+"\n"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=type(OUT),default=OUT)
    args=p.parse_args()
    method=(args.root/"METHOD.md").read_text()
    conclusions = args.root/"CONCLUSIONS.md"
    text = method + "\n" + make_report(args.root)
    if conclusions.is_file():
        text += "\n" + conclusions.read_text()
    (args.root/"REPORT.md").write_text(text)


if __name__=="__main__":
    main()
