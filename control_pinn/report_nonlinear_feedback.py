"""Summarize a nonlinear feedback run without generating extra test maps."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from operator_config import write_json


def report(directory):
    root=Path(directory)
    training=json.loads((root/'training_metrics.json').read_text())
    evaluation=json.loads((root/'evaluation/metrics.json').read_text())
    with np.load(root/'dataset.npz') as data:
        teacher_cost=float(data['validation_costs'].mean())
    records=training['history']
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
    for phase in dict.fromkeys(row['phase'] for row in records):
        rows=[r for r in records if r['phase']==phase]
        times=[r['elapsed_seconds'] for r in rows]
        axes[0].semilogy(times,[r['mean_cost'] for r in rows],label=phase)
        axes[1].semilogy(times,[r['stationarity_rms'] for r in rows],label=phase)
    refinement_path=root/'refinement_metrics.json'
    best=training['best_validation_cost']
    if refinement_path.exists():
        refinement=json.loads(refinement_path.read_text())
        rows=refinement['history']; offset=training['elapsed_seconds']
        axes[0].semilogy([offset+r['elapsed_seconds'] for r in rows],
                        [r['mean_cost'] for r in rows],label='rollout L-BFGS')
        axes[1].semilogy([offset+r['elapsed_seconds'] for r in rows],
                        [r['stationarity_rms'] for r in rows],label='rollout L-BFGS')
        best=refinement['best_validation_cost']
    axes[0].axhline(teacher_cost,color='black',linestyle='--',label='IPOPT validação')
    axes[0].set_ylabel('Custo médio de validação')
    axes[1].set_ylabel('RMS do resíduo de estacionariedade (validação)')
    for ax in axes:
        ax.set_xlabel('Tempo de treino (s)'); ax.grid(alpha=.2); ax.legend()
    fig.savefig(root/'training_diagnostics.png',dpi=180); plt.close(fig)
    summary=dict(evaluation,validation_ipopt_cost=teacher_cost,best_validation_cost=best,
                 validation_relative_gap=(best-teacher_cost)/teacher_cost,
                 train_seconds_adam=training['elapsed_seconds'],aggregation=training['aggregation'])
    write_json(root/'report_summary.json',summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory')
    report(parser.parse_args().directory)
