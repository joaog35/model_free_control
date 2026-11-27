"""Generate summary figures and a JSON report for a completed feedback training."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from operator_config import write_json


def report(directory):
    root = Path(directory)
    training = json.loads((root/'training_metrics.json').read_text())
    metrics = json.loads((root/'evaluation/metrics.json').read_text())
    refinement_path = root/'refinement_metrics.json'
    refinement = json.loads(refinement_path.read_text()) if refinement_path.exists() else None
    history = training['history']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    steps, offset = [], 0
    previous_round = 0
    previous_epoch = 0
    transitions = []
    for row in history:
        if row['round'] != previous_round:
            offset += previous_epoch
            transitions.append(offset)
        steps.append(offset + row['epoch'])
        previous_round, previous_epoch = row['round'], row['epoch']
    axes[0].semilogy(steps, [r['mse'] for r in history], label='MSE supervisionada (Adam)')
    axes[1].semilogy(steps, [100*r['validation_mean_relative_gap'] for r in history], label='Validação (Adam)')
    for ax in axes:
        for i, transition in enumerate(transitions):
            ax.axvline(transition, color='grey', linestyle='--', alpha=.7,
                       label='Início de DAgger' if i == 0 else None)
    if refinement:
        x = [steps[-1] + r['iteration'] for r in refinement['history']]
        axes[0].semilogy(x, [r['mse'] for r in refinement['history']], label='MSE (L-BFGS)')
        axes[1].semilogy(x, [100*r['validation_mean_relative_gap'] for r in refinement['history']], label='Validação (L-BFGS)')
    axes[0].set(ylabel='MSE do campo de controle')
    axes[1].set(ylabel='Gap relativo médio de custo (%)')
    for ax in axes:
        ax.set_xlabel('Épocas Adam + iterações L-BFGS'); ax.grid(alpha=.2); ax.legend()
    fig.savefig(root/'learning_curves.png', dpi=180)
    fig.savefig(root/'learning_curves.pdf'); plt.close(fig)

    rows = metrics['test']
    x = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(12,4.5), layout='constrained')
    axes[0].plot(x, [r['teacher_cost'] for r in rows], 'o-', label='Ótimo')
    axes[0].plot(x, [r['network_cost'] for r in rows], 'x--', label='Rede')
    axes[0].set(ylabel='Custo J'); axes[0].legend()
    axes[1].bar(x, [100*r['relative_gap'] for r in rows])
    axes[1].set(ylabel='Gap de custo (%)')
    for ax in axes:
        ax.set_xlabel('Condição inicial de teste'); ax.grid(axis='y', alpha=.2)
    fig.savefig(root/'test_cost_comparison.png', dpi=180)
    fig.savefig(root/'test_cost_comparison.pdf'); plt.close(fig)
    summary = dict(test_cases=len(rows),
        mean_network_cost=float(np.mean([r['network_cost'] for r in rows])),
        mean_teacher_cost=float(np.mean([r['teacher_cost'] for r in rows])),
        mean_gap=metrics['mean_gap'],
        mean_relative_gap_percent=100*float(np.mean([r['relative_gap'] for r in rows])),
        median_relative_gap_percent=100*float(np.median([r['relative_gap'] for r in rows])),
        max_relative_gap_percent=100*max(r['relative_gap'] for r in rows),
        mean_action_rmse=float(np.mean([r['action_rmse'] for r in rows])),
        representative=rows[0], disturbance=metrics['disturbance'][0],
        aggregation=training['aggregation'],
        adam_best_validation_gap=training['best_validation_gap'],
        final_best_validation_gap=refinement['best_validation_gap'] if refinement else training['best_validation_gap'])
    write_json(root/'report_summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', default='results_deeponet_feedback_full')
    report(parser.parse_args().directory)
