"""Select ablations from validation and evaluate frozen TD3 policies on common cases."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
import numpy as np
import torch

from diagnose_td3_optimality import diagnose
from evaluate_td3_full import FIELDS, stability
from reselect_td3 import batch_rollout, evaluate, groups
from td3_optimality import OUT, SOURCE, test_set, validation_set
from td3_study import load, write_csv


def read(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def run_paths(root):
    return { (p.parent.parent.name, int(p.parent.name)): p.parent
             for p in sorted(root.glob("*/*/last.pt")) }


def ranks(root, stage):
    candidates = ("reference", "fixed") if stage == "base" else ("slow","delay","near","odd")
    runs = run_paths(root)
    rows = []
    for variant in candidates:
        seeds = (10,11,12) if stage == "base" else (10,)
        for seed in seeds:
            path = runs[variant,seed]
            val = read(path / "validation.csv")
            best = min(val, key=lambda r: (int(r["failures"]),float(r["score"])))
            rows.append(dict(variant=variant, seed=seed, failures=int(best["failures"]),
                             score=float(best["score"]), transitions=int(best["transitions"]),
                             stable_checkpoints=sum(r["classification"]=="locally_stable" and
                                                    int(r["failures"])==0 for r in val)))
    ranked = sorted(candidates, key=lambda variant: (
        sum(r["failures"] for r in rows if r["variant"]==variant),
        mean(r["score"] for r in rows if r["variant"]==variant)))
    result = dict(ranked=ranked, runs=rows, chosen=ranked[0] if stage=="base" else ranked[:2])
    (root / f"{stage}_selection.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


def policy_key(path):
    c = torch.load(path, map_location="cpu", weights_only=True)
    h = hashlib.sha256()
    for param in c["ator"].values():
        h.update(param.numpy().tobytes())
    cfg = c["config"]
    h.update(repr([cfg.get(k,0) for k in ("origin_radius","fixed_actor_bn","odd_actor","centered_actor")]).encode())
    return h.hexdigest()[:18]


def evaluation(root):
    data, validation = test_set(), validation_set()
    for name, payload in (("test_set", data),("validation_set",validation)):
        (root/f"{name}.json").write_text(json.dumps(payload,indent=2))
    initials = [p["x"] for p in data["points"]]
    oracle = {(int(r["case"]),int(r["horizon"])):r for r in read(root / "numerical" / "reference.csv")}
    out = root / "evaluation"
    (out/"traces").mkdir(parents=True,exist_ok=True)
    runs = run_paths(root)
    cache, individuals, group_rows, gaps, local_rows, links = {}, [], [], [], [], []
    for (variant, seed), path in runs.items():
        for kind in ("best","stable","last"):
            checkpoint = path / f"{kind}.pt"
            if not checkpoint.exists():
                continue
            key = policy_key(checkpoint)
            if key not in cache:
                actor, m, _ = load(checkpoint)
                trace = batch_rollout(actor,m,initials,80.)
                local, _ = stability(actor,m)
                cache[key] = trace, local, [evaluate(trace,m,data,n) for n in (20,80)]
                np.savez_compressed(out/"traces"/f"{key}.npz",states=trace[0],actions=trace[1])
            _, local, results = cache[key]
            checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True)
            idx = dict(variant=variant, seed=seed, checkpoint=kind, policy_id=key,
                       transitions=checkpoint_data["metadata"]["transitions"])
            links.append(dict(**idx,path=str(checkpoint)))
            local_rows.append(dict(**idx,**local))
            for h, rows in zip((20,80),results):
                base = dict(**idx,horizon=h)
                individuals.extend(dict(**base,**r) for r in rows)
                group_rows.extend(dict(**base,**r) for r in groups(rows))
                for row in rows:
                    case = row["initial"]
                    if (case,h) not in oracle:
                        continue
                    ref = oracle[case,h]
                    cost = float(ref["cost"])
                    tail = .2*h*row["tail_cost_rate"]
                    gaps.append(dict(**base,case=case,x1=row["x1"],x2=row["x2"],group=ref["group"],
                                     reference_cost=cost,cost=row["cost"],gap=row["cost"]-cost,
                                     relative_gap=(row["cost"]/cost-1) if cost>=1e-4 else None,
                                     tail_cost=tail,transient_cost=row["cost"]-tail if not row["failed"] else float("inf"),
                                     reference_tail_cost=float(ref["tail_cost"]),
                                     reference_transient_cost=float(ref["transient_cost"]),
                                     failed=row["failed"]))
    for name, rows in (("checkpoints",links),("stability",local_rows),("trajectories",individuals),
                       ("groups",group_rows),("optimality_gaps",gaps)):
        write_csv(out/f"{name}.csv",rows)
    pool = []
    for variant,kind,h,group in sorted({(r["variant"],r["checkpoint"],r["horizon"],r["group"]) for r in group_rows}):
        rows=[r for r in group_rows if (r["variant"],r["checkpoint"],r["horizon"],r["group"])==(variant,kind,h,group)]
        summary=dict(variant=variant,checkpoint=kind,horizon=h,group=group,seeds=len(rows),
                     failed_seeds=sum(r["failures"]>0 for r in rows),failures=sum(r["failures"] for r in rows),
                     settled=sum(r["settled"] for r in rows),trajectories=sum(r["count"] for r in rows))
        for field in FIELDS:
            vals=[r[field] for r in rows if field in r]
            if vals:
                summary[field+"_mean"]=mean(vals)
                summary[field+"_sd"]=stdev(vals) if len(vals)>1 and np.isfinite(vals).all() else None
        pool.append(summary)
    write_csv(out/"summary.csv",pool)

    summaries = []
    for variant,kind,seed,h,group in sorted({(r["variant"],r["checkpoint"],r["seed"],r["horizon"],
                                            "domain" if r["group"]=="domain" else "near") for r in gaps}):
        rows = [r for r in gaps if (r["variant"],r["checkpoint"],r["seed"],r["horizon"],
                                    "domain" if r["group"]=="domain" else "near")==(variant,kind,seed,h,group)]
        summaries.append(dict(variant=variant,checkpoint=kind,seed=seed,horizon=h,group=group,
                              cases=len(rows),**{k:mean(r[k] for r in rows) for k in (
                                  "cost","reference_cost","gap","tail_cost","transient_cost","reference_tail_cost")}))
    write_csv(out/"optimality_by_seed.csv",summaries)
    plots(root, runs, links, cache, data)


def plots(root, runs, links, cache, data):
    out=root/"plots"
    out.mkdir(exist_ok=True)
    colors=dict(reference="#8e5741",fixed="#20558a",slow="#16835a",delay="#84448e",near="#ab7209",odd="#db4934")
    fig, ax = plt.subplots(2,1,figsize=(10,7),sharex=True,layout="constrained")
    for (v,s),p in runs.items():
        val=read(p/"validation.csv")
        n=[int(r["transitions"]) for r in val]
        ax[0].plot(n,[float(r["score"]) for r in val],label=f"{v}/{s}",color=colors[v],
                   alpha=1 if s==10 else .38)
        ax[1].plot(n,[float(r["rho"] or "nan") for r in val],color=colors[v],alpha=1 if s==10 else .38)
    ax[0].set(ylabel="Escore de validação (80 s)")
    ax[1].set(ylabel="Raio espectral local",xlabel="Transições")
    ax[1].axhline(1,color="grey",ls="--")
    ax[0].legend(ncols=3,fontsize=8)
    fig.savefig(out/"validacao.png",dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, layout="constrained")
    fields = ("target_abs_max", "td1_abs_mean", "actor_grad_norm")
    for (variant, seed), path in runs.items():
        if seed != 10:
            continue
        rows = read(path / "critics.csv")
        steps = [int(r["transitions"]) for r in rows]
        for ax, field in zip(axes, fields):
            ax.plot(steps, [float(r.get(field) or "nan") for r in rows],
                    color=colors[variant], label=variant, alpha=.75)
    for ax, title in zip(axes, ("Alvo de Bellman, máximo absoluto", "Erro TD absoluto médio", "Norma do gradiente do ator")):
        ax.set_ylabel(title)
        ax.grid(alpha=.2)
    axes[0].legend(ncols=3)
    axes[-1].set_xlabel("Transições")
    fig.savefig(out / "criticos.png", dpi=160)
    plt.close(fig)

    if ("near", 10) in runs:
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, layout="constrained")
        base = json.loads((root/"base_selection.json").read_text())["chosen"]
        for variant, displacement in ((base, -.18), ("near", .18)):
            coverage = read(runs[variant, 10]/"coverage.csv")
            bins = np.arange(len(coverage))
            for ax, field in zip(axes, ("visited","sampled")):
                num = np.array([int(r[field]) for r in coverage])
                ax.bar(bins+displacement, num/num.sum(), width=.36, color=colors[variant], label=variant)
        axes[0].set_ylabel("Fração coletada")
        axes[1].set_ylabel("Fração amostrada")
        axes[1].set_xticks(bins, [r["lower"] for r in coverage])
        axes[1].set_xlabel("Limite inferior de cada faixa de ‖x‖")
        axes[0].legend()
        fig.savefig(out/"cobertura.png",dpi=160)
        plt.close(fig)
    for case in (0,6,12,14,22,30):
        fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained")
        oracle=np.load(root/"numerical"/f"case{case}_80s.npz")
        t=.01*np.arange(len(oracle["states"]))
        axes[0,0].plot(t,oracle["states"][:,0],ls="--",color="black")
        axes[0,1].plot(t,oracle["states"][:,1],ls="--",color="black")
        axes[1,0].plot(t[:-1],oracle["actions"],ls="--",color="black")
        axes[1,1].plot(t,np.r_[0,np.cumsum(oracle["costs"])],ls="--",color="black",label=f"Referência · J={oracle['costs'].sum():.4g}")
        for r in links:
            if r["checkpoint"]!="best" or r["seed"]!=10:
                continue
            v=r["variant"]
            data_x,data_u=cache[r["policy_id"]][0]
            x,u=data_x[:,case],data_u[:,case]
            cost=.01*(2*np.sum(x[:-1].astype(float)**2,axis=1)+u.astype(float)**2)
            name = f"{v} · J={cost.sum():.4g}" if np.isfinite(cost).all() else f"{v} · falha"
            for ax,y in zip(axes.flat,(x[:,0],x[:,1],u,np.r_[0,np.cumsum(cost)])):
                ax.plot(t[:len(y)],y,color=colors[v],label=name,lw=.95)
        for ax,label in zip(axes.flat,("x₁","x₂","u","Custo acumulado")):
            ax.set(ylabel=label,xlabel="Tempo (s)")
            ax.grid(alpha=.2)
        axes[1,1].legend(fontsize=8,ncol=2)
        fig.suptitle(f"Caso {case} · x(0) = {np.round(data['points'][case]['x'],4)} · seed 10")
        fig.savefig(out/f"referencia_caso_{case}.png",dpi=150)
        plt.close(fig)


def train_diagnostics(root):
    for (v,s),path in run_paths(root).items():
        done = {}
        for ck in ("best","last","stable"):
            checkpoint = path / f"{ck}.pt"
            if not checkpoint.is_file():
                continue
            c = torch.load(checkpoint, map_location="cpu", weights_only=True)
            transitions = c["metadata"]["transitions"]
            p = root/"diagnostics"/f"{v}_{s}_{ck}"
            if (p/"gradient_sign.csv").exists():
                done[transitions] = p
                continue
            if transitions in done:
                shutil.copytree(done[transitions], p, dirs_exist_ok=True)
                continue
            if v=="reference" and ck=="last":
                old = torch.load(SOURCE/"full_C"/str(s)/"last.pt", map_location="cpu", weights_only=True)
                if all(torch.equal(c[k][name],tensor) for k in (
                        "ator","ator_alvo","critico","critico_alvo","critic2","critic2_target")
                        for name,tensor in old[k].items()):
                    shutil.copytree(root/"diagnostics"/f"historical_{s}_last", p, dirs_exist_ok=True)
                    done[transitions] = p
                    continue
            diagnose(checkpoint, p)
            done[transitions] = p


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("base","confirmation","evaluate","diagnose"))
    parser.add_argument("--root",type=Path,default=OUT)
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.mode=="evaluate":
        evaluation(args.root)
    elif args.mode=="diagnose":
        train_diagnostics(args.root)
    else:
        ranks(args.root,args.mode)


if __name__=="__main__":
    main()
