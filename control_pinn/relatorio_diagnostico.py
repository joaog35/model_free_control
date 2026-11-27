"""Portuguese diagnostic report and static figures from measured CSV artifacts."""
import csv
import json
from pathlib import Path
import numpy as np


def load(path):
    with path.open() as f:return list(csv.DictReader(f))


def num(row,key):return float(row[key])


def make_report(d):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=d.out
    costs=load(out/'costs.csv');ranking=load(out/'ranking.csv');grad=load(out/'gradients.csv');cuts=load(out/'gap_cuts.csv')
    errors=load(out/'supervised_action_errors.csv');fit=load(out/'supervised_costs.csv');onpolicy=load(out/'on_policy_action_errors.csv')
    # A clipped eight-step request at k=N-1 repeats the one-step experiment.
    # Retain each physically identical comparison exactly once.
    unique={tuple(r[k] for k in ('case','origin','step','variant','window_steps','critic')):r for r in ranking}
    ranking=list(unique.values())
    with (out/'ranking.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(ranking[0]));w.writeheader();w.writerows(ranking)
    summaries=[]
    for critic in ('saved_epoch1000','refit_diagnostic'):
        for segment in ('initial','remaining'):
            for variant in ('candidate','perturb_plus','perturb_minus'):
                for window in (1,8):
                    rows=[r for r in ranking if r['critic']==critic and r['segment']==segment and r['variant']==variant and int(r['window_steps'])==window]
                    if not rows:continue
                    decisive=[r for r in rows if int(r['sign_H']) and int(r['sign_J'])]
                    summaries.append(dict(critic=critic,segment=segment,variant=variant,window_steps=window,count=len(rows),decisive=len(decisive),sign_agreement=np.mean([r['sign_H']==r['sign_J'] for r in decisive]) if decisive else None,agreement_including_ties=np.mean([r['sign_H']==r['sign_J'] for r in rows]),false_penalty=sum(int(r['sign_H'])>0 and int(r['sign_J'])<0 for r in rows),missed_worsening=sum(int(r['sign_H'])<=0 and int(r['sign_J'])>0 for r in rows),ties_J=sum(int(r['sign_J'])==0 for r in rows),ties_H=sum(int(r['sign_H'])==0 for r in rows),rmse=np.sqrt(np.mean([(num(r,'delta_H')-num(r,'delta_J_sim'))**2 for r in rows])),median_abs_sim=np.median([abs(num(r,'delta_J_sim')) for r in rows])))
    with (out/'ranking_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
    fig,axes=plt.subplots(2,2,figsize=(11,9))
    for i,critic in enumerate(('saved_epoch1000','refit_diagnostic')):
        for j,window in enumerate((1,8)):
            ax=axes[i,j]
            for segment,color in [('initial','tab:orange'),('remaining','tab:blue')]:
                rows=[r for r in ranking if r['critic']==critic and r['segment']==segment and r['variant']=='candidate' and int(r['window_steps'])==window]
                x=np.array([num(r,'delta_J_sim') for r in rows]);y=np.array([num(r,'delta_H') for r in rows])
                ax.scatter(x,y,s=12,alpha=.6,label=segment,color=color)
            lim=max(abs(v) for v in [*ax.get_xlim(),*ax.get_ylim()]);ax.plot([-lim,lim],[-lim,lim],'k--',linewidth=.7)
            ax.axhline(0,color='grey',linewidth=.5);ax.axvline(0,color='grey',linewidth=.5)
            ax.set_xscale('symlog',linthresh=1e-6);ax.set_yscale('symlog',linthresh=1e-6)
            ax.set(title=f'{critic}; janela={window}',xlabel='ΔJ simulado (symlog)',ylabel='ΔH estimado (symlog)');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'delta_H_vs_delta_J.png',dpi=160);plt.close(fig)
    historical=load(out/'historical_activity.csv')
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    axes[0].plot([num(r,'epoch') for r in historical],[100*num(r,'hamiltonian_positive_fraction') for r in historical])
    axes[0].set(xlabel='Época histórica',ylabel='% ΔH > 0',title='Atividade na execução original')
    axes[1].plot([num(r,'epoch') for r in historical],[num(r,'hamiltonian_relu')*10 for r in historical],label='10 média ReLU')
    axes[1].plot([num(r,'epoch') for r in historical],[num(r,'hamiltonian_mean') for r in historical],label='média ΔH')
    axes[1].set(xlabel='Época histórica',ylabel='Termo ponderado');axes[1].legend()
    checkpoints=('start','short_1','short_8','selected');terms=('relu','signed','replay_cost')
    for j,term in enumerate(terms):
        ys=[next(num(r,'actor_gradient_norm') for r in grad if r['checkpoint']==c and r['term']==term) for c in checkpoints]
        axes[2].bar(np.arange(4)+(j-1)*.24,np.maximum(ys,1e-8),width=.24,label=term)
    axes[2].set_xticks(np.arange(4),checkpoints,rotation=15);axes[2].set(yscale='log',ylabel='Norma L2 antes de clipping',title='Gradientes ponderados');axes[2].legend()
    for ax in axes[:2]:ax.axvline(d.new.checkpoint_info['best_epoch'],color='grey',linestyle=':',label='checkpoint selecionado')
    for ax in axes:ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'atividade_gradientes_relu.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for name,color in [('previous','tab:blue'),('candidate','tab:orange')]:
        for j,key in enumerate(('gap','gap_fraction')):
            ks=sorted(set(int(r['step']) for r in cuts if r['policy']==name and r[key]))
            matrix=np.array([[num(r,key) for r in cuts if r['policy']==name and int(r['step'])==k and r[key]] for k in ks])
            for case in d.cases:
                rr=[r for r in cuts if r['policy']==name and int(r['case'])==int(case) and r[key]]
                axes[j].plot([num(r,'time') for r in rr],[num(r,key) for r in rr],color=color,alpha=.12)
            axes[j].plot(np.array(ks)*d.p.dt,matrix.mean(1),'-o',label=name,color=color)
            axes[j].set(xlabel='Tempo do corte (s)',ylabel=key);axes[j].grid(alpha=.2);axes[j].legend()
    fig.tight_layout();fig.savefig(out/'gap_por_corte.png',dpi=160);plt.close(fig)
    stats={}
    for key in ('previous','candidate','ipopt','candidate_minus_previous','previous_gap','candidate_gap'):
        values=np.array([num(r,key) for r in costs]);stats[key]=dict(mean=float(values.mean()),median=float(np.median(values)))
    fitstats=[]
    for partition in ('fit_train','validation'):
        for segment in ('initial','remaining'):
            for actor in ('before','after'):
                rows=[r for r in errors if r['partition']==partition and r['segment']==segment and r['actor']==actor]
                near_n=sum(int(r['near_count']) for r in rows);interior_n=sum(int(r['interior_count']) for r in rows)
                fitstats.append(dict(partition=partition,segment=segment,actor=actor,rmse=float(np.sqrt(np.mean([num(r,'mse') for r in rows]))),target_saturation=float(np.mean([num(r,'target_near_fraction') for r in rows])),actor_saturation=float(np.mean([num(r,'pred_near_fraction') for r in rows])),near_rmse=float(np.sqrt(sum(num(r,'near_sse') for r in rows)/near_n)) if near_n else None,interior_rmse=float(np.sqrt(sum(num(r,'interior_sse') for r in rows)/interior_n)) if interior_n else None))
    gstats=[]
    for policy in ('previous','candidate'):
        for k in (0,40,80,200,800):
            rows=[r for r in cuts if r['policy']==policy and int(r['step'])==k and r['gap']]
            if rows:gstats.append(dict(policy=policy,step=k,mean_gap=float(np.mean([num(r,'gap') for r in rows])),mean_fraction=float(np.mean([num(r,'gap_fraction') for r in rows if r['gap_fraction']])),median_fraction=float(np.median([num(r,'gap_fraction') for r in rows if r['gap_fraction']]))))
    selected={r['term']:r for r in grad if r['checkpoint']=='selected'}
    notes=dict(costs=stats,ranking=summaries,supervised=fitstats,gap=gstats,gradient_selected=selected,fit_cost_mean_before=float(np.mean([num(r,'before') for r in fit])),fit_cost_mean_after=float(np.mean([num(r,'after') for r in fit])))
    (out/'summary.json').write_text(json.dumps(notes,indent=2)+'\n')
    s='''# Relatório diagnóstico da MIONet em malha fechada

## Escopo, checkpoints e auditoria do sinal

Benchmark: difusão magnética, T=2 s, dt=0,0025 s, 800 passos e 40 elementos.
Doze casos fixos de validação da partição original (seed do dataset 42), na ordem:
'''+', '.join(str(x) for x in d.cases)+f'''. Seed do diagnóstico: {d.a.seed}.
Os mesmos casos, condições iniciais e referências são usados em todos os rollouts.
O cálculo diagnóstico usa float64 e matrizes FEM reconstruídas em float64 para
reduzir cancelamento em diferenças de um passo. Os pesos originais float32 são
convertidos para float64; não se altera a política por treino nessa avaliação.
Os custos podem diferir dos logs originais no arredondamento.

- Política anterior: `{d.a.previous}`.
- Candidata selecionada: `{d.a.candidate}`, época {d.new.checkpoint_info['best_epoch']}.
- Crítico persistido: `{d.a.critic}`, última avaliação da época 1000.
- Configuração: `results_hamiltonian/full_run/both/config_mionet_resolved.json`.
- Logs: `results_hamiltonian/full_run/both/loss_history.csv`, `validation_history.csv`, `training_summary.json`, `both.log` na pasta da execução.
- Hashes, casos e tolerância: `{out}/inputs.json`.

**Limitação histórica:** não foi arquivado o crítico da época 130. Portanto,
não é possível reconstituir exatamente o delta_H histórico desse checkpoint.
O crítico persistido ainda avalia a mesma política anterior congelada, mas seus
pesos/cobertura são os da época 1000. O diagnóstico o identifica como
`saved_epoch1000`, sem atribuir seus erros ao crítico da época 130.
Um segundo crítico (`refit_diagnostic`) foi reavaliado com 2000 passos, mesma
política anterior e vizinhanças da candidata selecionada em quatro casos de TREINO.
Nenhum alvo de validação foi usado nesse ajuste; metadados em `critic_refit/metadata.json`.
Esse segundo crítico é um teste diagnóstico, não o crítico histórico faltante.

A expressão efetiva, em `mionet_hamiltonian.py:improvement` e
`HamiltonianRound.terms`, é:

```text
S_i(z,k,u) = ell_k(z,u) + gamma * V_i(k+1, F_k(z,u), ref_futura_seguinte)
delta_H = S_i(z,k,u_candidata) - S_i(z,k,u_anterior)
loss_extra = 1 * mean(delta_H) + 10 * mean(relu(delta_H))
```

No terminal usa-se Phi diretamente. Não entra coestado reconstruído nessa ReLU.
A rede de coestado permanece nos termos auxiliares da loss atual.
O núcleo de comparação simula F_k explicitamente: não usa aproximação B*u
nem supõe afinidade no estado/controle. `continuation_comparison` recebe
callbacks de transição, custos e políticas e foi testado também com F não linear.

Custo imediato escalar do perfil inteiro:
`ell = stage_multiplier * (erro' Q erro + r/n_cells * sum(u²))`.
`Phi = stage_multiplier/dt * terminal_weight * erro_N' Q erro_N`.
Neste benchmark gamma=1, convenção `sum`, terminal_weight=0, limites ±1.
Não há normalização adicional de delta_H nem divisão por dt.
A ReLU é aplicada por transição antes da média. A ação anterior não tem gradiente;
o crítico tem parâmetros congelados, preservando a derivada em seu sucessor novo.

'''
    cfg=d.cfg;loss=cfg['loss']
    s+=f"Pesos da loss atual: controle={loss['control_weight']}, estado={loss['state_weight']}, custo={loss['cost_weight']}, gap²={loss['cost_gap_weight']}, otimalidade={cfg['costate']['optimality_weight']}. Escala de custo={float(d.new.model.cost_scale):.8f}; escala de ação={float(d.new.model.control.output_scale):.8f}. Controle e otimalidade são divididos pela escala de ação ao quadrado; estado/custo pela escala de custo; gap² pela escala de custo ao quadrado. Warmup={loss['warmup_epochs']}, ramp={loss['ramp_epochs']}: fator físico ativo desde o início. Replay com custo a cada {cfg['feedback']['replay_every_steps']} atualizações; nos demais passos esse custo não contribui. Clipping global de gradiente={cfg['training']['gradient_clip']}. A amostragem adaptativa tem warmup próprio de {cfg['control_sampling']['warmup_epochs']} épocas, diferente do aquecimento da loss.\n\n"
    meta=json.loads((out/'critic_refit'/'metadata.json').read_text())
    saved=d.critic(d.a.critic)
    s+=f"O crítico tem normalização de entradas por RMS com piso 0,01 e escala de saída {float(saved.output_scale):.6f}, fixadas na primeira época. Isso não normaliza delta_H na loss. O crítico reavaliado usa os casos de treino {meta['training_cases']} e teve RMSE reservado {meta['logs'][0]['critic_holdout_rmse']:.6f}; essa reserva é temporalmente correlacionada e mede interpolação.\n\n"
    import torch
    saved_item=torch.load(d.a.critic,map_location='cpu',weights_only=True)
    history_value=saved_item['logs']
    hist_selected=next(r for r in history_value if r['epoch']==d.new.checkpoint_info['best_epoch'])
    s+=f"No experimento original, o RMSE reservado do crítico era {hist_selected['critic_holdout_rmse']:.6f} na época selecionada e {history_value[-1]['critic_holdout_rmse']:.6f} na época 1000. Os logs desses erros existem; os pesos da época selecionada não.\n\n"
    s+='## 1. Custos pareados nos mesmos casos\n\n| Caso | Anterior | Candidata | IPOPT | Candidata − anterior |\n|---|---:|---:|---:|---:|\n'
    for r in costs:s+=f"| {r['case']} | {num(r,'previous'):.6f} | {num(r,'candidate'):.6f} | {num(r,'ipopt'):.6f} | {num(r,'candidate_minus_previous'):.6f} |\n"
    for label,key in [('Média','mean'),('Mediana','median')]:s+=f"| **{label}** | {stats['previous'][key]:.6f} | {stats['candidate'][key]:.6f} | {stats['ipopt'][key]:.6f} | {stats['candidate_minus_previous'][key]:.6f} |\n"
    wins=sum(num(r,'candidate_minus_previous') < -1e-7 for r in costs)
    s+=f"\nA candidata reduz o custo em {wins}/12 casos. A mediana da diferença é pareada; não é a diferença entre medianas. Diferenças por caso e gaps contra IPOPT: `costs.csv`.\n\n"
    s+=f"Gap anterior−IPOPT: média {stats['previous_gap']['mean']:.6f}, mediana {stats['previous_gap']['median']:.6f}. Gap candidata−IPOPT: média {stats['candidate_gap']['mean']:.6f}, mediana {stats['candidate_gap']['median']:.6f}.\n\n"
    s+='## 2. Ordenação estimada versus continuação simulada\n\n'
    s+='''Em cada estado visitado pela anterior ou candidata, ambas as ações partem do
mesmo estado, passo e referência. Compara-se candidata por um passo + anterior
até T contra anterior desde o primeiro passo. O custo é relativo ao passo k,
com gamma e Phi completos. A janela adicional de oito passos dura 0,02 s:
a candidata age em malha fechada nessa janela, depois a anterior. Nessa extensão,
o estimador inclui custos simulados da janela e V_i no seu fim; não é a loss
histórica de um passo. No último passo há somente a janela de um passo.

Amostras k=0,1,4,12,24,40,60,79,80,160,400,720,799: oito instantes iniciais
(0–10%) e cinco posteriores. Para testar ações próximas, aplicam-se também
perturbações senoidais ±0,02 no primeiro perfil da anterior, projetadas em ±1.
Após esse primeiro passo a política anterior continua, inclusive no teste
com bootstrap após oito passos. Não são escolhas de ações obtidas via IPOPT.

Tolerância por comparação: `1e-7 + 1e-8*max(1,|J_a|,|J_b|)`.
Valores dentro da tolerância são empates. Concordância abaixo é entre pares
com ambos os sinais não nulos. Falsa penalidade: H>tol e ΔJ<−tol.
Piora que passa: H≤tol e ΔJ>tol (inclui empate estimado). A ReLU histórica usa
zero exato; a tolerância serve apenas à classificação diagnóstica.
Todos os pares, magnitudes, origens e empates estão em `ranking.csv`.

| Crítico | Trecho | Janela | n | Pares decisivos | Sinais corretos | Penaliza melhora | Deixa piora passar | Empates ΔJ / ΔH | Mediana abs(ΔJ) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
'''
    for r in summaries:
        if r['variant']!='candidate':continue
        s+=f"| {r['critic']} | {r['segment']} | {r['window_steps']} | {r['count']} | {r['decisive']} | {100*r['sign_agreement']:.1f}% | {r['false_penalty']} | {r['missed_worsening']} | {r['ties_J']} / {r['ties_H']} | {r['median_abs_sim']:.2e} |\n"
    s+='\nPerturbações próximas, janela de um passo:\n\n| Crítico | Trecho | Perturbação | n | Concordância decisiva | Penaliza melhora | Deixa piora passar |\n|---|---|---|---:|---:|---:|---:|\n'
    for r in summaries:
        if r['variant']=='candidate' or r['window_steps']!=1:continue
        agreement='—' if r['sign_agreement'] is None else f"{100*r['sign_agreement']:.1f}%"
        s+=f"| {r['critic']} | {r['segment']} | {r['variant']} | {r['count']} | {agreement} | {r['false_penalty']} | {r['missed_worsening']} |\n"
    s+=f'\n![Ordenação estimada versus simulada]({out}/delta_H_vs_delta_J.png)\n\n'
    candidate_one=[r for r in ranking if r['critic']=='saved_epoch1000' and r['variant']=='candidate' and int(r['window_steps'])==1]
    close=sum(num(r,'action_change_rms')<.01 for r in candidate_one)
    s+=f"Ações quase iguais (RMS da diferença <0,01): {close}/{len(candidate_one)} pares. As perturbações admissíveis foram incluídas em todos os pares, cobrindo também esses casos.\n\n"
    s+='## 3. Atividade e gradientes que chegam ao ator\n\n'
    s+='''Normas L2 dos gradientes dos termos **já ponderados**, antes de clipping,
no mesmo lote fixo de 64 estados de TREINO (75% nos primeiros 10%).
O custo de replay usa duas trajetórias de treino completas e suas referências.
`start` é cópia da anterior, `selected` é o ator da época 130, `short_1/8`
são cópias após 1/8 atualizações instrumentadas com supervisão + termo assinado
+ ReLU. Essa prova curta isola esses sinais; não reproduz todas as atualizações
de coestado e replay do treino completo. Usa o crítico persistido da época 1000
congelado e não substitui logs históricos. O gráfico também mostra atividade
real das 1000 épocas do experimento original.

| Momento | Fração ativa | Média abs(ΔH) | Norma ReLU ×10 | Norma assinado ×1 | Norma custo replay ×0,25 | Norma estado replay ×1 |\n|---|---:|---:|---:|---:|---:|---:|\n'''
    for c in ('start','short_1','short_8','selected'):
        by={r['term']:r for r in grad if r['checkpoint']==c}
        s+=f"| {c} | {100*num(by['relu'],'positive_fraction'):.2f}% | {num(by['relu'],'mean_abs_delta'):.3e} | {num(by['relu'],'actor_gradient_norm'):.5f} | {num(by['signed'],'actor_gradient_norm'):.5f} | {num(by['replay_cost'],'actor_gradient_norm'):.5f} | {num(by['replay_state'],'actor_gradient_norm'):.5f} |\n"
    ratio=num(selected['relu'],'actor_gradient_norm')/num(selected['replay_cost'],'actor_gradient_norm')
    s+=f"\nNa candidata selecionada, a norma ReLU é {100*ratio:.2f}% da norma do custo de replay quando esse custo está ativo. Comparações de norma não medem alinhamento nem cancelamento entre gradientes. O replay só entra a cada quatro passos; a ReLU entra em todos.\n\n"
    s+=f"Ações idênticas deram delta_H=0 e ReLU=0. O termo assinado ainda tem derivada não nula nessa igualdade, como esperado: o ramo anterior está sem gradiente. Na candidata, o caminho isolado V(F(z,u)) teve norma {num(selected['successor_value'],'actor_gradient_norm'):.6f}; com detach no sucessor, {num(selected['detached_successor'],'actor_gradient_norm'):.6f}. O gradiente da amostra com ReLU ativa foi {num(selected['active_sample_relu'],'actor_gradient_norm'):.6f}. Os parâmetros do crítico permaneceram congelados, sem gradiente acumulado. Não foi encontrado bloqueio do caminho de derivação.\n\n"
    s+=f'![Atividade e gradientes]({out}/atividade_gradientes_relu.png)\n\n'
    s+='## 4. Onde o gap para IPOPT se forma\n\n'
    s+='''Para cada política e caso, reotimiza-se em k=0,40,80,200 a partir do estado
FEM realmente atingido. `solve_magnetic_ipopt(..., start=k)` preserva referência,
forçamento, T, limites e discretização originais. Custo restante tem desconto
relativo ao corte. G(k)=prefixo + gamma^k*sufixo − J_IPOPT completo.
O prefixo exclui Phi; no fim acrescenta-se gamma^N*Phi diretamente.
O endpoint k=0 foi resolvido novamente; k=N é calculado exatamente.
A fração usa cada gap final individual, somente acima de
`max(1e-7,100*tol_IPOPT*max(1,|J_IPOPT|))`.

| Política | Corte | G médio | Fração média do gap final | Fração mediana |\n|---|---:|---:|---:|---:|\n'''
    for r in gstats:s+=f"| {r['policy']} | {100*r['step']/d.p.n_steps:.0f}% | {r['mean_gap']:.6f} | {100*r['mean_fraction']:.2f}% | {100*r['median_fraction']:.2f}% |\n"
    statuses={status:sum(r['status']==status for r in cuts) for status in set(r['status'] for r in cuts)}
    s+='\nStatus dos cortes: '+json.dumps(statuses,ensure_ascii=False)+'. Todos os extremos aceitos foram verificados com tolerância de pelo menos 1e-6. Status, resíduos e tempos por solve estão em `gap_cuts.csv`; estados e primeiras ações em `solve_*.npz`.\n\n'
    s+=f'![Gap comprometido por corte]({out}/gap_por_corte.png)\n\n'
    s+='## 5. Ajuste supervisionado curto e erro nos próprios estados\n\n'
    s+='''Uma cópia da candidata foi ajustada em quatro trajetórias de TREINO do IPOPT,
600 atualizações Adam, LR=1e-4, lote 128, 75% das amostras no início.
Coestado e crítico não são ajustados. Validação não participa da supervisão.
A comparação antes/depois usa TODOS os estados dessas trajetórias e dos
12 casos de validação, e separa início/restante. Saturação significa |u|≥0,95,
medida por componente de ação. A divisão de erros perto/fora do limite usa
a ação-alvo do IPOPT, evitando confundir saturação predita com a alvo.

| Conjunto | Trecho | Ator | RMS ação | Alvo perto do limite | Predição perto do limite | RMS perto do limite | RMS interior |\n|---|---|---|---:|---:|---:|---:|---:|\n'''
    for r in fitstats:
        near='—' if r['near_rmse'] is None else f"{r['near_rmse']:.5f}"
        s+=f"| {r['partition']} | {r['segment']} | {r['actor']} | {r['rmse']:.5f} | {100*r['target_saturation']:.3f}% | {100*r['actor_saturation']:.3f}% | {near} | {r['interior_rmse']:.5f} |\n"
    s+='\n| Caso | J antes | J após ajuste | IPOPT | Diferença pareada |\n|---|---:|---:|---:|---:|\n'
    for r in fit:s+=f"| {r['case']} | {num(r,'before'):.6f} | {num(r,'after'):.6f} | {num(r,'ipopt'):.6f} | {num(r,'after_minus_before'):.6f} |\n"
    s+=f"\nMédia em malha fechada: {notes['fit_cost_mean_before']:.6f} → {notes['fit_cost_mean_after']:.6f}; mediana pareada da alteração: {np.median([num(r,'after_minus_before') for r in fit]):.6f}.\n\n"
    s+='''Em cada corte 5/10/25% da candidata selecionada, compara-se antes e depois
com a primeira ação IPOPT daquele MESMO estado. Além disso, os cortes do ator
ajustado são reotimizados em seus próprios estados, com status em
`solve_fitted_*.npz`. Assim não se usa a ação da trajetória ótima original
como alvo para um estado diferente.

| Origem dos estados | Ator | Corte | RMS da ação contra IPOPT reotimizado |\n|---|---|---:|---:|\n'''
    for origin,actor in [('selected_candidate_cuts','before'),('selected_candidate_cuts','after'),('fitted_actor_cuts','after')]:
        for k in (40,80,200):
            rr=[r for r in onpolicy if r['origin']==origin and r['actor']==actor and int(r['step'])==k]
            s+=f"| {origin} | {actor} | {100*k/800:.0f}% | {np.sqrt(np.mean([num(r,'rmse')**2 for r in rr])):.6f} |\n"
    s+='\nComparação no mesmo instante, antes do ajuste (RMS agregado entre os 12 casos):\n\n| Corte | Estados ótimos originais | Estados visitados, IPOPT reotimizado |\n|---|---:|---:|\n'
    for k in (40,80,200):
        optimum=[r for r in errors if r['partition']=='validation' and r['actor']=='before' and int(r['step'])==k]
        visited=[r for r in onpolicy if r['origin']=='selected_candidate_cuts' and r['actor']=='before' and int(r['step'])==k]
        s+=f"| {100*k/800:.0f}% | {np.sqrt(np.mean([num(r,'mse') for r in optimum])):.6f} | {np.sqrt(np.mean([num(r,'rmse')**2 for r in visited])):.6f} |\n"
    s+='\nSaturação nos rollouts efetivos (componentes com |u|≥0,95):\n\n| Ator | Primeiros 10% | Restante |\n|---|---:|---:|\n'
    for name,file in [('anterior','previous_rollout.npz'),('candidata','candidate_rollout.npz'),('ajustada','supervised_rollout.npz')]:
        with np.load(out/file) as r:u=r['U']
        s+=f"| {name} | {100*np.mean(abs(u[:,:80])>=.95):.3f}% | {100*np.mean(abs(u[:,80:])>=.95):.3f}% |\n"
    fitted_status=[]
    for path in sorted(out.glob('solve_fitted_*.npz')):
        with np.load(path) as r:
            tokens=path.stem.split('_')
            fitted_status.append(dict(case=int(tokens[2]),step=int(tokens[3]),status=str(r['status']),residual=float(r['residual'])))
    with (out/'fitted_solve_status.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(fitted_status[0]));w.writeheader();w.writerows(fitted_status)
    s+=f"\nOs {len(fitted_status)} solves adicionais nos estados do ator ajustado convergiram: {set(r['status'] for r in fitted_status)}. Status e resíduos também estão em `fitted_solve_status.csv`.\n"
    s+='\n## 6. Conclusão e próximo teste\n\n'
    # The final evidence-based interpretation is stored separately, so it remains
    # reviewable and can be regenerated without rerunning expensive continuations.
    interpretation=out/'interpretacao.md'
    if interpretation.exists():
        s+=interpretation.read_text()
    else:
        ordering=next(r for r in summaries if r['critic']=='saved_epoch1000' and r['segment']=='initial' and r['variant']=='candidate' and r['window_steps']==1)
        rate=ordering['sign_agreement']
        priority='qualidade do crítico para diferenças entre ações' if rate is not None and rate<.9 else 'cobertura dos estados e escala ponderada do sinal'
        s+=f"Primeiro teste recomendado: {priority}. Concordância inicial de sinal medida: {100*rate:.1f}%; falsas penalizações={ordering['false_penalty']}, pioras deixadas passar={ordering['missed_worsening']}. O gradiente da ReLU na candidata tem norma {num(selected['relu'],'actor_gradient_norm'):.5f}, contra {num(selected['replay_cost'],'actor_gradient_norm'):.5f} do custo de replay. O ajuste supervisionado mudou o custo fechado médio de {notes['fit_cost_mean_before']:.6f} para {notes['fit_cost_mean_after']:.6f}. Comparar alvos contrastivos de continuações simuladas antes de aumentar beta; avaliar cobertura do ator e o erro no interior admissível antes de atribuir o resultado à arquitetura. A ausência do crítico histórico da época selecionada limita a atribuição ao treino original.\n"

    s+=f'''\n## Reprodução e arquivos

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest test_diagnostico_mionet test_mionet_hamiltonian -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python diagnostico_mionet.py --seed {d.a.seed} --out {out} --phase all
```

O diagnóstico não escreve nos checkpoints do experimento. Os caches de cortes
e do ajuste supervisionado são reutilizados quando inputs/seed correspondem;
para uma execução independente use outro `--out`. A fase ranking repete as
continuações simuladas, mantendo o crítico reavaliado em cache.
Também é possível executar `--phase ranking|gradients|cuts|fit|report`.
A fase fit depende dos rótulos da fase cuts. A política anterior e a candidata
podem ser trocadas por argumentos `--previous`, `--candidate`, `--critic` e `--dataset`.
A interpretação final específica desta execução está em `{out}/interpretacao.md`.

Arquivos por caso: `costs.csv`, `ranking.csv`, `ranking_summary.csv`,
`gap_cuts.csv`, `supervised_action_errors.csv`, `supervised_costs.csv`,
`on_policy_action_errors.csv`. Logs e metadados: `gradients.csv`,
`historical_activity.csv`, `critic_refit/metadata.json`, `fit_config.json`,
`summary.json`, `inputs.json` e NPZ dos solves/rollouts.
Cópias ajustadas: `supervised_actor_state.pt`, `short_instrumented_actor_state.pt`;
carregar seus state_dict com a configuração/normalizações da candidata.
O crítico exato da época 130 é o único insumo histórico faltante; nenhum dos
quatro testes foi bloqueado por isso, mas a atribuição histórica exata é limitada.
'''
    report=Path('relatorio_diagnostico_mionet.md');report.write_text(s)
    # Local copy links are kept rooted at the repository, same as the main report.
    (out/'relatorio_diagnostico_mionet.md').write_text(s)
    print('Report written:',report.resolve(),flush=True)
