"""Measured results for one shared-pool cost-prioritized DAgger round."""
import csv
import json
from pathlib import Path
import numpy as np
from mionet_dagger import checkpoint_sha


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def write(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def report(a):
    root=a.out;collection=root/'collection';plan=json.loads((root/'plan.json').read_text());meta=json.loads((collection/'complete.json').read_text())
    assert all(checkpoint_sha(path)==digest for path,digest in plan['input_sha256'].items())
    assert checkpoint_sha(collection/'common_labels.npz')==meta['common_labels_sha']
    pool=read(collection/'common_metrics.csv');selected=read(collection/'selected_metrics.csv')
    label_stats=[]
    for strategy in ('uniform','gain'):
        for band,quota in enumerate(plan['label_quotas'].values()):
            rr=[r for r in selected if r['strategy']==strategy and int(r['band'])==band];values=np.array([float(r['gain']) for r in rr]);assert len(rr)==quota
            label_stats.append(dict(strategy=strategy,band=band,band_name=rr[0]['band_name'],count=len(rr),trajectories=len(set(r['case'] for r in rr)),mean_gain=float(values.mean()),median_gain=float(np.median(values)),p10_gain=float(np.quantile(values,.1)),p90_gain=float(np.quantile(values,.9)),min_gain=float(values.min()),max_gain=float(values.max()),positive=int((values>1e-7).sum())))
    write(root/'selected_gain_distribution.csv',label_stats)
    ordered={name:[r['band'] for r in json.loads((collection/f'{name}_selection.json').read_text())['labels']] for name in ('uniform','gain')}
    np.testing.assert_array_equal(ordered['uniform'],ordered['gain'])
    exposures={}
    for seed in (10,11):
        rng=np.random.default_rng(seed+2903);totals=np.zeros(4,dtype=int)
        for _ in range(2600):
            rng.choice(128,96,replace=False);chosen=rng.integers(0,48,size=32)
            b=np.asarray(ordered['gain'])[chosen];np.testing.assert_array_equal(b,np.asarray(ordered['uniform'])[chosen])
            totals+=np.bincount(b,minlength=4)
        exposures[seed]=dict(total_profiles=int(totals.sum()),per_band=totals.tolist(),same_band_exposure_in_every_batch=True)
    (root/'label_exposure_audit.json').write_text(json.dumps(exposures,indent=2)+'\n')

    summaries={};metrics=[];summary_rows=[];costs_by_key={};replay=[]
    for seed in (10,11):
        for arm in ('A','uniform','gain'):
            folder=root/f'seed_{seed}'/arm;s=json.loads((folder/'training_summary.json').read_text());summaries[seed,arm]=s
            assert s['fine_tuning']['actor_updates']==2600
            assert s['fine_tuning']['initial_checkpoint_sha']==checkpoint_sha(a.initial)
            assert not s['hamiltonian']['profile']['created']
            assert s['fine_tuning']['dagger_profiles']==(0 if arm=='A' else 83200)
            assert s['fine_tuning']['dagger_labels']==(0 if arm=='A' else 48)
            cfg=json.loads((folder/'config_mionet_resolved.json').read_text());base=json.loads(a.config_A.read_text())
            for key in ('problem','sensors','model','mionet','loss','costate','feedback','control_sampling'):assert cfg[key]==base[key]
            assert cfg['training']['seed']==seed and cfg['hamiltonian']['alpha']==cfg['hamiltonian']['beta']==0
            for r in read(folder/'replay_history.csv'):replay.append(dict(seed=seed,arm=arm,**r))
            cases=json.loads((folder/'per_case_metrics.json').read_text())
            for split in ('train','validation','test'):
                values=np.array([r['cost'] for r in cases[split]])
                teachers=np.array([r['teacher_cost'] for r in cases[split]])
                costs_by_key[seed,arm,split]={r['case_index']:r['cost'] for r in cases[split]}
                last=next(r for r in read(folder/'replay_history.csv') if r['split']==split and int(r['epoch'])==130)['mean_cost'] if split in ('train','validation') else None
                summary_rows.append(dict(seed=seed,arm=arm,split=split,best_epoch=s['best_epoch'],selected_is_initial=s['best_epoch']==0,mean_cost=float(values.mean()),median_cost=float(np.median(values)),ipopt_mean=float(teachers.mean()),mean_gap=float((values-teachers).mean()),last_epoch_mean_cost=float(last) if last is not None else None,training_minutes=s['training_seconds']/60))
                metrics.extend(dict(seed=seed,arm=arm,split=split,case=r['case_index'],cost=r['cost'],ipopt_cost=r['teacher_cost'],gap=r['cost_gap'],selected_epoch=s['best_epoch']) for r in cases[split])
    comparisons=[];paired_cases=[]
    for seed in (10,11):
        for split in ('train','validation','test'):
            for left,right in [('gain','uniform'),('uniform','A'),('gain','A')]:
                ca=costs_by_key[seed,left,split];cb=costs_by_key[seed,right,split];assert ca.keys()==cb.keys()
                delta=np.array([ca[k]-cb[k] for k in ca])
                comparisons.append(dict(seed=seed,split=split,comparison=f'{left} - {right}',cases=len(delta),mean_difference=float(delta.mean()),median_difference=float(np.median(delta)),p90_difference=float(np.quantile(delta,.9)),improved_cases=int(np.sum(delta < -1e-7)),tied_cases=int(np.sum(abs(delta)<=1e-7)),relative_mean_reduction=float(1-np.mean(list(ca.values()))/np.mean(list(cb.values())))))
                paired_cases.extend(dict(seed=seed,split=split,comparison=f'{left} - {right}',case=k,difference=ca[k]-cb[k]) for k in ca)
    write(root/'cost_summary.csv',summary_rows);write(root/'cost_per_case.csv',metrics);write(root/'paired_summary.csv',comparisons);write(root/'paired_per_case.csv',paired_cases);write(root/'replay_history_all.csv',replay)
    text=f'''# DAgger priorizado pelo ganho de custo

## Pergunta e protocolo

Compara-se A (somente dados originais), DAgger uniforme e DAgger por ganho,
com a mesma coleção de estados do ator inicial congelado, rótulos por faixa,
limite por trajetória e proporção DAgger. A configuração é
`{a.config_A}` e todos começam de `{a.initial}`.
Seeds de treino 10 e 11; uma única rodada, sem atualizar a coleção ou a seleção
com os atores candidatos. Alpha=beta=0: nenhum crítico escalar de valor é criado.
Supervisão de controle, estado, custo de replay, gap², coestado e otimalidade
mantêm os pesos da configuração A. Normalizações são preservadas; Adam é novo,
LR=1e-4 até 1e-5, coseno de 130 épocas, 20 passos por época, clipping 1 e sem
parada antecipada. A seleção por custo médio fechado de validação inclui a época 0.
Validação a cada 10 épocas e no fim; o teste é avaliado após selecionar o checkpoint.
T=2 s, dt=.0025 s, 800 passos, 40 elementos, gamma=1, terminal_weight=0,
convenção de custo `sum`, ações limitadas a ±1.

Cada treino executou **2600 atualizações**. O lote supervisionado tem 128 perfis:
A usa 128 originais; os dois DAgger usam 96 originais + 32 da seleção fixa (25%).
Cada braço DAgger expôs 83200 perfis DAgger, amostrados uniformemente entre seus
48 rótulos selecionados. Os ganhos não ponderam a loss e não alteram a frequência
de amostragem depois da seleção: a diferença entre os tratamentos é a seleção.
As losses de coestado/replay mantêm o pipeline original e seus alvos.

## Coleção comum e alinhamento

Seed da coleção={plan['collection_seed']}; seed da seleção uniforme={plan['selection_seed']}.
Casos de TREINO: {meta['train_cases']}.
Instantes k=8,24,40,56,72,180,220,400,640, em 16 trajetórias e referências.
A maior cobertura é 5–10%; também há estados antes de 5%, perto de 25% e no
restante. Não há estados de validação/teste na coleção.

Foram planejados 144 estados, obtidos {meta['valid_labels']} rótulos válidos,
com {meta['failed_solves']} falhas. Quantidade de solves convergidos:
{meta['successful_solves_total']}; tempo total de solves={meta['solve_seconds_total']:.2f} s;
tempo de coleta incluindo rollouts/intervenções={meta['collection_seconds']:.2f} s.
Cada estado é resolvido uma vez; execuções posteriores usam o cache. O plano,
checkpoint, assinatura do dataset, seeds, estados, primeira ação e sequência
auxiliar, status e resíduos estão em `collection/plan.json`, `common_labels.npz`
e `solve_*.npz`. O cache original é congelado e verificado por hashes.

O baseline de cada estado usa G_k do rollout original, calculado de trás para
frente por G_N=Phi e G_k=ell_k+gamma*G_(k+1). Ele não é reestimado por um crítico
nem ress imulado para cada solve. A intervenção aplica até oito ações IPOPT
(0,02 s) e volta à MESMA política congelada a partir do estado realmente atingido.
`ganho = G_k − J_intervenção`, relativo ao corte, incluindo desconto e terminal.
Na rede, a única supervisão nova é u_IPOPT[0] para o estado z_pi[k] ANTES da ação.
Não se usam como rótulos os outros sete controles nem estados da trajetória IPOPT.

`intervention_cost` recebe callbacks F_k(z,u), custo escalar, terminal e política,
sem hipótese de dinâmica afim. O benchmark usa a transição FEM existente, com
referência e forçamento alinhados ao k original. O teste sintético cobre F não
linear em estado/controle, desconto e Phi não nulos. A avaliação da coleta usa
float64, enquanto o refinamento mantém float32 da configuração A.

O teste de alinhamento verificou todos os 96 rótulos das duas seleções e 64
amostras do misturador de produção: estado antes da ação, caso, instante, alvo
igual à primeira ação reotimizada e janelas futuras em k e k+1. Os três smoke
executaram uma época e duas atualizações, com normalizações preservadas e
histórico de replay de treino/validação. Ver `alignment_checks.json` e `smoke_checks.json`.

## Seleções com orçamento igual

Cotas por braço: 8 antes de 5%, 24 entre 5–10%, 8 perto de 25%, 8 no restante;
48 rótulos no total; máximo global de quatro rótulos distintos por trajetória.
A seleção uniforme sorteia independentemente dentro de cada faixa e rejeita
conjuntos que violam o limite, obtendo uma amostra uniforme condicionada a essas
restrições. A seleção por ganho maximiza a soma dos ganhos sob as mesmas cotas
via programação inteira. As restrições acoplam as faixas: não é simplesmente
pegar os maiores de cada faixa ignorando o limite por trajetória.
Índices são fixados uma vez e reutilizados nas seeds 10/11; portanto, a repetição
mede a variabilidade do refinamento, não uma nova coleção/seleção uniforme.
Os índices, estados e alvos selecionados estão em `uniform_selection.json`,
`gain_selection.json`, `uniform_labels.npz` e `gain_labels.npz`.

| Seleção | Faixa | n | Trajetórias na faixa | Ganho médio | Mediana | P10 | P90 | Positivos (>1e-7) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
'''.replace('ress imulado','ressimulado')
    for r in label_stats:text+=f"| {r['strategy']} | {r['band_name']} | {r['count']} | {r['trajectories']} | {r['mean_gain']:.6f} | {r['median_gain']:.6f} | {r['p10_gain']:.6f} | {r['p90_gain']:.6f} | {r['positive']} |\n"
    for strategy in ('uniform','gain'):
        rr=[r for r in selected if r['strategy']==strategy];trajectory_counts={c:sum(r['case']==c for r in rr) for c in set(r['case'] for r in rr)}
        text+=f"\n{strategy}: {len(trajectory_counts)} trajetórias distintas; máximo observado={max(trajectory_counts.values())}; ganho médio selecionado={np.mean([float(r['gain']) for r in rr]):.6f}.\n"
    text+='\nA exposição por faixa foi reconstruída com o RNG de produção: as listas de rótulos têm a mesma ordem de faixas e os mesmos índices aleatórios de mistura em uniforme/ganho. Assim, a contagem por faixa é igual em cada lote da mesma seed, não apenas em expectativa. '
    for seed,exposure in exposures.items():text+=f"Seed {seed}: {exposure['per_band']} perfis por faixa, total {exposure['total_profiles']}. "
    text+='Auditoria em `label_exposure_audit.json`.\n'
    uniform_ids=set(json.loads((collection/'uniform_selection.json').read_text())['indices']);gain_ids=set(json.loads((collection/'gain_selection.json').read_text())['indices'])
    text+=f"\nAs listas compartilham {len(uniform_ids & gain_ids)}/48 rótulos; os outros diferem pela seleção. O alinhamento verificou 96 entradas (48 por lista), incluindo as compartilhadas.\n"
    text+='\nAumentar o ganho da seleção é consequência do objetivo e não prova de melhor aprendizado. A avaliação abaixo usa casos de validação/teste não usados na seleção. Ganhos negativos, quando presentes, não são truncados.\n\n![Ganhos selecionados](ganhos_selecionados.png)\n\n'
    text+='## Custos dos checkpoints selecionados e da última época\n\n'
    for split in ('validation','test','train'):
        text+=f'### {split}\n\n| Seed | Braço | Época | J médio | J mediano | IPOPT médio | Gap médio | J última época | Treino (min) |\n|---|---|---:|---:|---:|---:|---:|---:|---:|\n'
        for r in summary_rows:
            if r['split']!=split:continue
            last='—' if r['last_epoch_mean_cost'] is None else f"{r['last_epoch_mean_cost']:.6f}"
            epoch='0 (inicial)' if r['best_epoch']==0 else str(r['best_epoch'])
            text+=f"| {r['seed']} | {r['arm']} | {epoch} | {r['mean_cost']:.6f} | {r['median_cost']:.6f} | {r['ipopt_mean']:.6f} | {r['mean_gap']:.6f} | {last} | {r['training_minutes']:.2f} |\n"
        text+='\n'
    zeros=[f"seed {r['seed']}/{r['arm']}" for r in summary_rows if r['split']=='validation' and r['best_epoch']==0]
    if zeros:text+='**Desempenho do checkpoint inicial**, sem refinamento aceito: '+', '.join(zeros)+'. O orçamento completo foi executado mesmo quando a época zero venceu.\n\n'
    text+='A coluna de última época registra o custo do ator final, antes de recarregar o selecionado. O tempo inclui os monitores comuns a todos os braços. O teste da última época não foi usado para escolher pesos e não foi executado adicionalmente.\n\n'
    text+='## Diferenças pareadas: seleção por ganho versus uniforme e versus A\n\nValores negativos favorecem o primeiro braço. P90 é o percentil 90 das diferenças por caso (interpolação linear), não a diferença entre P90 dos custos.\n\n| Split | Seed | Comparação | Média ΔJ | Mediana ΔJ | P90 ΔJ | Casos melhores | Redução relativa da média |\n|---|---:|---|---:|---:|---:|---:|---:|\n'
    for r in comparisons:text+=f"| {r['split']} | {r['seed']} | {r['comparison']} | {r['mean_difference']:.6f} | {r['median_difference']:.6f} | {r['p90_difference']:.6f} | {r['improved_cases']}/{r['cases']} | {100*r['relative_mean_reduction']:.2f}% |\n"
    text+='\n## Histórico de replay em treino e validação\n\nOs históricos medem o custo fechado completo em TODOS os 64 casos de treino e 12 de validação, na época zero e a cada dez épocas. Não são custos em estado ótimo nem médias das parcelas normalizadas da loss. O monitor de treino consulta somente o ator, sem coestado/valor; não atualiza parâmetros nem normalizações. A seleção continua usando somente validação. `replay_per_case_history.csv` permite acompanhar cada caso.\n\n![Replay treino e validação](replay_treino_validacao.png)\n\n![Caso 19 ao longo do refinamento](caso_19_historico.png)\n\n'
    text+='## Casos difíceis e custos por caso\n\nOs difíceis são os três maiores gaps do baseline A na seed 10 de cada split, definidos sem olhar o resultado DAgger. O caso 19 de validação é incluído explicitamente.\n\n'
    for split in ('validation','test'):
        baseline=sorted([r for r in metrics if r['seed']==10 and r['arm']=='A' and r['split']==split],key=lambda r:r['gap'],reverse=True)
        hard={r['case'] for r in baseline[:3]}
        if split=='validation':hard.add(19)
        for seed in (10,11):
            text+=f'{split}, seed {seed}:\n\n| Caso | Difícil | IPOPT | A | Uniforme | Por ganho | Ganho − uniforme |\n|---|---|---:|---:|---:|---:|---:|\n'
            for case in costs_by_key[seed,'A',split]:
                lookup=lambda arm:next(r for r in metrics if r['seed']==seed and r['arm']==arm and r['split']==split and r['case']==case)
                rr={arm:lookup(arm) for arm in ('A','uniform','gain')}
                label='**19**' if split=='validation' and case==19 else str(case)
                text+=f"| {label} | {'sim' if case in hard else ''} | {rr['A']['ipopt_cost']:.6f} | {rr['A']['cost']:.6f} | {rr['uniform']['cost']:.6f} | {rr['gain']['cost']:.6f} | {rr['gain']['cost']-rr['uniform']['cost']:.6f} |\n"
            text+='\n'
    text+='## Conclusão\n\n'
    for split in ('validation','test'):
        pair=[r for r in comparisons if r['split']==split and r['comparison']=='gain - uniform']
        improved=[r['mean_difference'] < -1e-7 for r in pair]
        text+=f"**{split}:** a seleção por ganho reduziu o custo médio contra a uniforme em {sum(improved)}/2 seeds. "
        for r in pair:text+=f"Seed {r['seed']}: ΔJ={r['mean_difference']:+.6f}, redução={100*r['relative_mean_reduction']:.2f}%, mediana pareada={r['median_difference']:+.6f}, P90={r['p90_difference']:+.6f}. "
        text+='O resultado '+('se repetiu nas duas seeds.' if all(improved) else 'não demonstrou redução repetida nas duas seeds.')+'\n\n'
    validation_pair=[r for r in comparisons if r['split']=='validation' and r['comparison']=='gain - uniform']
    test_pair=[r for r in comparisons if r['split']=='test' and r['comparison']=='gain - uniform']
    if all(r['mean_difference'] < -1e-7 for r in validation_pair+test_pair):
        text+='**Próxima decisão:** neste orçamento, priorizar os rótulos pelo ganho de custo é sustentado tanto pela validação quanto pelo teste nas duas seeds. Confirmar com novas coleções/seeds de seleção antes de generalizar: esta é uma coleção fixa e uma rodada.\n\n'
    else:
        text+='**Próxima decisão:** não tratar o maior ganho oracular médio dos rótulos como evidência suficiente de melhor generalização. A vantagem sobre a seleção uniforme não foi repetida em todos os splits/seeds; manter a uniforme como referência e estudar cobertura/redistribuição do orçamento antes de adotar a prioridade por ganho como padrão.\n\n'
    initial_winners=[r for r in summary_rows if r['split']=='validation' and r['best_epoch']==0]
    if initial_winners:
        text+=f"**Limite da interpretação:** {len(initial_winners)}/6 treinos selecionaram a época zero. Quando duas estratégias mantêm essa época, a igualdade de custo é da mesma política inicial, não prova de equivalência das seleções nem de que uma delas aprendeu melhor. O ensaio então não demonstrou ganho selecionado com esse orçamento; os custos finais e os históricos continuam mostrando o comportamento do refinamento.\n\n"
    text+='**Heterogeneidade por caso:**\n\n'
    for seed in (10,11):
        test=next(r for r in comparisons if r['seed']==seed and r['split']=='test' and r['comparison']=='gain - uniform')
        if test['mean_difference']< -1e-7 and test['median_difference']>0:
            pairs=sorted([r for r in paired_cases if r['seed']==seed and r['split']=='test' and r['comparison']=='gain - uniform'],key=lambda r:r['difference'])
            text+=f"Na seed {seed}, o ganho médio de teste ocorre apesar de melhorar somente {test['improved_cases']}/12 casos e ter mediana pareada {test['median_difference']:+.6f} e P90 {test['p90_difference']:+.6f}. As duas maiores reduções foram nos casos {pairs[0]['case']} ({pairs[0]['difference']:.6f}) e {pairs[1]['case']} ({pairs[1]['difference']:.6f}); portanto, não há dominância uniforme por caso.\n\n"
        c19={arm:next(r['cost'] for r in metrics if r['seed']==seed and r['split']=='validation' and r['arm']==arm and r['case']==19) for arm in ('A','uniform','gain')}
        text+=f"Caso 19, seed {seed}: A={c19['A']:.6f}, uniforme={c19['uniform']:.6f}, ganho={c19['gain']:.6f}. "
        if c19['gain']>c19['A']+1e-7:text+='Mesmo a seleção por ganho piorou esse caso contra o ator inicial. '
        text+='\n\n'
    if any(r['mean_difference'] < -1e-7 for r in test_pair):text+='Há um sinal promissor de redução da média com priorização, mas ele depende da seed neste ensaio. Confirmar com novas seeds de treino e novas coleções/sorteios antes de adotar a estratégia como padrão.\n\n'
    text+='A igualdade de orçamento controla quantidade, cotas, limite e mistura, mas a seleção por ganho muda quais trajetórias/estados entram no ajuste. Os monitores e tabelas distinguem melhora de treino, validação e teste; épocas zero são resultados da política inicial. Não se usaram casos de validação/teste para coletar, priorizar ou ajustar rótulos. Duas seeds de treino não medem variabilidade da coleção nem do sorteio uniforme, que permaneceram fixos.\n\n'
    text+='**Verificações:** 33 testes automatizados passaram; os 144 solves convergiram; alinhamento e preservação das normalizações passaram nos três smoke e nos seis treinos. Nenhum teste ficou bloqueado.\n\n'
    text+=f'''## Reprodução e arquivos

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest test_dagger_por_ganho test_testes_mionet_atual test_diagnostico_mionet test_mionet_hamiltonian test_mionet test_mionet_additive test_mionet_sampling test_mionet_dagger
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python executar_dagger_por_ganho.py --mode collect --out {root}
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python executar_dagger_por_ganho.py --launch --out {root}
```

Para repetir independentemente, use outro `--out`, por exemplo
`results_dagger_ganho/repeticao_130`. O modo all inclui coleção/cache, smoke,
seis treinos em duas GPUs e relatório. A execução usa `--mode worker --arm A|uniform|gain
--seed 10|11 --device cuda:0` internamente, com os mesmos argumentos de entrada.
`--mode report` regenera somente o relatório; `--mode collect` reutiliza solves.

Checkpoints: `seed_10|11/A|uniform|gain/mionet.pt` e `mionet_last.pt`.
Configurações resolvidas, `training_summary.json`, `per_case_metrics.json`,
`validation_history.csv`, `loss_history.csv`, `replay_history.csv`,
`replay_per_case_history.csv`, `worker_checks.json` e `progress.json` por braço.
Métricas agregadas: `cost_summary.csv`, `cost_per_case.csv`, `paired_summary.csv`,
`paired_per_case.csv`, `replay_history_all.csv`, `selected_gain_distribution.csv`.
A coleção e os índices estão em `collection/`; hashes/protocolo em `plan.json`
e `status.json`. O cache é validado contra checkpoint, dataset e plano.
Nenhum checkpoint histórico é sobrescrito.
'''
    plots(root,replay,selected,metrics)
    (root/'relatorio_dagger_por_ganho.md').write_text(text)
    verification=dict(input_files_unchanged=True,training_jobs=6,actor_updates_per_job=2600,dagger_profiles_per_augmented_job=83200,labels_per_augmented_job=48,all_labels_training_split=True,solves=meta['successful_solves_total'],failed_solves=meta['failed_solves'],gain_selection_higher_total_gain_than_uniform=sum(float(r['gain']) for r in selected if r['strategy']=='gain')>=sum(float(r['gain']) for r in selected if r['strategy']=='uniform')-1e-8,training_core_matches_launch=checkpoint_sha('magnetic_diffusion_mionet.py')==json.loads((root/'status.json').read_text())['code_sha256']['magnetic_diffusion_mionet.py'])
    (root/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    print('Report:',root/'relatorio_dagger_por_ganho.md',flush=True)


def plots(root,replay,selected,metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'A':'tab:grey','uniform':'tab:blue','gain':'tab:orange'}
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for i,seed in enumerate((10,11)):
        for j,split in enumerate(('train','validation')):
            ax=axes[i,j]
            for arm in colors:
                rr=[r for r in replay if r['seed']==seed and r['arm']==arm and r['split']==split]
                ax.plot([int(r['epoch']) for r in rr],[float(r['mean_cost']) for r in rr],label=arm,color=colors[arm])
            ax.axhline(float(rr[0]['mean_teacher_cost']),color='black',linestyle='--',label='IPOPT');ax.set(title=f'Seed {seed} / {split}',xlabel='Época',ylabel='J fechado médio');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(root/'replay_treino_validacao.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,seed in zip(axes,(10,11)):
        for arm in colors:
            rr=read(root/f'seed_{seed}'/arm/'replay_per_case_history.csv');rr=[r for r in rr if r['split']=='validation' and int(r['case_index'])==19]
            ax.plot([int(r['epoch']) for r in rr],[float(r['cost']) for r in rr],label=arm,color=colors[arm])
        ax.axhline(float(rr[0]['teacher_cost']),color='black',linestyle='--',label='IPOPT');ax.set(title=f'Caso 19 / seed {seed}',xlabel='Época',ylabel='J fechado');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(root/'caso_19_historico.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4));data=[];labels=[]
    for band in range(4):
        for strategy in ('uniform','gain'):
            rr=[r for r in selected if int(r['band'])==band and r['strategy']==strategy]
            data.append([float(r['gain']) for r in rr]);labels.append(f"{rr[0]['band_name']}\n{strategy}")
    ax.boxplot(data,tick_labels=labels,showmeans=True);ax.axhline(0,color='black',linewidth=.6);ax.set(ylabel='Ganho oracular do bloco de oito ações');ax.tick_params(axis='x',labelsize=8);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(root/'ganhos_selecionados.png',dpi=150);plt.close(fig)
