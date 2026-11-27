"""Short paired ablation, full principal mesh/horizon, no dataset regeneration."""
import argparse
import copy
import csv
import json
from pathlib import Path
import torch
from magnetic_diffusion_mionet import load_operator, train_operator, assess
from mionet_data import FeedbackData
from mionet_dagger import checkpoint_sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',default='results_sampling/full/adaptive/mionet.pt')
    p.add_argument('--dataset',default='results_mionet/dataset.npz')
    p.add_argument('--out',type=Path,default=Path('results_hamiltonian/full_loss_short'))
    p.add_argument('--epochs',type=int,default=2)
    p.add_argument('--steps',type=int,default=4)
    p.add_argument('--critic-steps',type=int,default=400)
    p.add_argument("--report-only", action="store_true")
    a=p.parse_args()
    if a.report_only:
        report(a.out); return
    torch.set_num_threads(1)
    source=load_operator(a.checkpoint,'cpu'); cfg=copy.deepcopy(source.config)
    cfg['training'].update(device='cpu',epochs=a.epochs,steps_per_epoch=a.steps,validate_every=1,log_every=1,patience=0,selection_metric='mean_cost',learning_rate=1e-5,final_learning_rate=1e-5)
    cfg['loss'].update(warmup_epochs=0,ramp_epochs=0)
    cfg['dagger'].update(enabled=False,labels_path=None)
    cfg['hamiltonian'].update(critic_steps=a.critic_steps,replay_cases=4)
    rows=[]; a.out.mkdir(parents=True,exist_ok=True)
    for name,alpha,beta in [('current',0.,0.),('minimize',1.,0.),('both',1.,10.)]:
        directory=a.out/name
        if directory.exists(): raise FileExistsError(directory)
        run=copy.deepcopy(cfg);run['hamiltonian'].update(alpha=alpha,beta=beta)
        op,summary=train_operator(run,a.dataset,directory,initial_checkpoint=a.checkpoint)
        data=FeedbackData(a.dataset,op.config,op.plant.numerical)
        for which,operator in [('selected',op),('last',load_operator(directory/'mionet_last.pt','cpu'))]:
            metrics=[];assess(operator.model,operator.plant,data,data.data['validation_indices'],metrics)
            for r in metrics: rows.append(dict(variant=name,checkpoint=which,best_epoch=summary['best_epoch'],**r))
        with (a.out/'comparison.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (a.out/'manifest.json').write_text(json.dumps(dict(source=a.checkpoint,source_sha=checkpoint_sha(a.checkpoint),dataset_sha=checkpoint_sha(a.dataset),epochs=a.epochs,steps=a.steps,rows=rows),indent=2)+'\n')
    for name in ('current','minimize','both'):
        for which in ('selected','last'):
            r=[x for x in rows if x['variant']==name and x['checkpoint']==which]
            print(name,which,'mean J',sum(x['cost'] for x in r)/len(r),'IPOPT',sum(x['teacher_cost'] for x in r)/len(r),flush=True)
    report(a.out)


def report(out):
    result=json.loads((out/'manifest.json').read_text()); rows=result['rows']
    variants=('current','minimize','both')
    text = """# Ablação curta: comparação discreta do Hamiltoniano

Checkpoint inicial: `results_sampling/full/adaptive/mionet.pt`.
Mesma seed, Adam novo e LR=1e-5 em todas as variantes. Duas épocas,
quatro passos por época. Warmup e ramp desativados igualmente para ativar
a loss atual completa, incluindo replay/custo, desde a primeira atualização.
T=2 s, dt=.0025 s, 40 elementos, 800 passos, todos os 12 casos de validação.
A época zero permanece candidata. Seleção por custo médio fechado de validação.
IPOPT reutilizado do dataset compatível. Hashes estão em `manifest.json`.

| Caso | IPOPT | Atual | Minimização | Ambos |
|---|---:|---:|---:|---:|
"""
    cases=[r['case_index'] for r in rows if r['variant']=='current' and r['checkpoint']=='selected']
    for case in cases:
        selected={r['variant']:r for r in rows if r['case_index']==case and r['checkpoint']=='selected'}
        text+=f"| {case} | {selected['current']['teacher_cost']:.6f} | {selected['current']['cost']:.6f} | {selected['minimize']['cost']:.6f} | {selected['both']['cost']:.6f} |\n"
    text+="\n| Variante | alpha | beta | Época selecionada | J inicial | J selecionado | J último | IPOPT |\n|---|---:|---:|---:|---:|---:|---:|---:|\n"
    summaries={v:json.loads((out/v/'training_summary.json').read_text()) for v in variants}
    for v in variants:
        summary=summaries[v]; h=summary['hamiltonian']['config']
        last=[r['cost'] for r in rows if r['variant']==v and r['checkpoint']=='last']
        text+=f"| {v} | {h['alpha']} | {h['beta']} | {summary['best_epoch']} | {summary['initial_validation']['mean_cost']:.6f} | {summary['validation']['mean_cost']:.6f} | {sum(last)/len(last):.6f} | {summary['validation']['mean_teacher_cost']:.6f} |\n"
    text+="\n## Estatísticas dos minibatches de melhoria\n\n| Variante | Época | Média ΔH | Média ReLU | Fração ΔH>0 | RMSE crítico reservado |\n|---|---:|---:|---:|---:|---:|\n"
    for v in variants[1:]:
        with (out/v/'loss_history.csv').open() as f: history=list(csv.DictReader(f))
        critic=summaries[v]['hamiltonian']['critic_history']
        for r,c in zip(history,critic):
            text+=f"| {v} | {r['epoch']} | {float(r['hamiltonian_mean']):.8f} | {float(r['hamiltonian_relu']):.8f} | {100*float(r['hamiltonian_positive_fraction']):.2f}% | {c['critic_holdout_rmse']:.6f} |\n"
    means={v:summaries[v]['validation']['mean_cost'] for v in variants}
    text+=f"\nNeste ensaio, a loss atual teve o menor custo médio: {means['current']:.6f}. Minimização e ambos ficaram respectivamente {100*(means['minimize']/means['current']-1):.4f}% e {100*(means['both']/means['current']-1):.4f}% acima. A nova loss não trouxe ganho médio neste orçamento curto, embora melhore alguns casos.\n"
    text+="""
As estatísticas Hamiltonianas usam o crítico aproximado nos minibatches de treino,
não o valor exato. São observadas ao longo da atualização de cada época.
O RMSE reservado mede interpolação de retornos de continuações da política anterior,
com correlação temporal; não é teste independente de generalização do crítico.
Este ensaio tem oito atualizações e uma seed: verifica implementação e comportamento
local, sem demonstrar convergência, estabilidade ou superioridade da nova loss.
O custo de validação é o critério final; redução estimada de Delta H não basta.

## Reprodução

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest test_mionet_hamiltonian test_mionet test_mionet_additive test_mionet_sampling -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python compare_mionet_hamiltonian.py --checkpoint results_sampling/full/adaptive/mionet.pt --dataset results_mionet/dataset.npz --epochs 2 --steps 4 --critic-steps 400 --out results_hamiltonian/repeat
```

Documentação: `MIONET_HAMILTONIAN.md`. Configuração JSON para rodada isolada:
`config_mionet_hamiltonian_short.json`. Cada variante preserva checkpoints,
configuração resolvida, histórico, métricas por caso e resumo. `comparison.csv`
inclui selecionado e último nos mesmos 12 casos.
"""
    (out/'REPORT.md').write_text(text)


if __name__=='__main__': main()
