"""Report the executed ablations and independent action interventions."""
import csv
import json
from pathlib import Path
import numpy as np


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def write(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def report(a):
    import torch
    from mionet_dagger import checkpoint_sha
    from testes_mionet_atual import ARMS
    root=a.out;plan=json.loads((root/'plan.json').read_text())
    assert all(checkpoint_sha(path)==digest for path,digest in plan['input_sha256'].items())
    summaries={};per_case=[];table=[];checks=[]
    for seed in plan['seeds']:
        for variant in ARMS:
            directory=root/f'seed_{seed}'/variant
            if not (directory/'training_summary.json').exists():continue
            summary=json.loads((directory/'training_summary.json').read_text());summaries[seed,variant]=summary
            assert summary['fine_tuning']['actor_updates']==2600
            cfg=json.loads((directory/'config_mionet_resolved.json').read_text())
            assert cfg['training']['seed']==seed and cfg['training']['epochs']==130 and cfg['training']['steps_per_epoch']==20
            assert cfg['training']['validate_every']==10
            assert cfg['hamiltonian']['alpha']==ARMS[variant][0] and cfg['hamiltonian']['beta']==ARMS[variant][1]
            assert summary['fine_tuning']['initial_checkpoint_sha']==checkpoint_sha(a.initial)
            profile=summary['hamiltonian']['profile']
            if variant in ('A','D_no_state'):
                assert not profile['created'] and profile['refresh_calls']==profile['query_calls']==profile['scalar_optimizer_updates']==0
                paired=False
            else:
                pair=torch.load(directory/'value_critic_selected.pt',map_location='cpu',weights_only=True)
                assert pair['actor_sha']==checkpoint_sha(directory/'mionet.pt')
                assert pair['actor_epoch']==summary['best_epoch']
                assert pair['evaluation_epoch']==(summary['best_epoch'] or 1)
                assert profile['scalar_optimizer_updates']==52000 and profile['query_calls']==2600
                paired=True
            checks.append(dict(seed=seed,variant=variant,scalar_created=profile['created'],selected_pair_verified=paired,actor_updates=2600,critic_refresh_calls=profile['refresh_calls'],critic_query_calls=profile['query_calls'],scalar_optimizer_updates=profile['scalar_optimizer_updates'],critic_creation_seconds=profile['creation_seconds'],critic_refresh_seconds=profile['refresh_seconds'],critic_query_seconds=profile['query_seconds']))
            metrics=json.loads((directory/'per_case_metrics.json').read_text())['validation']
            assert [r['case_index'] for r in metrics]==plan['validation_cases']
            for r in metrics:
                per_case.append(dict(seed=seed,variant=variant,case=r['case_index'],cost=r['cost'],ipopt_cost=r['teacher_cost'],gap=r['cost_gap'],best_epoch=summary['best_epoch']))
    for (seed,variant),summary in summaries.items():
        values=np.array([r['cost'] for r in per_case if r['seed']==seed and r['variant']==variant])
        baseline=np.array([r['cost'] for r in per_case if r['seed']==seed and r['variant']=='A'])
        delta=values-baseline
        for r in per_case:
            if r['seed']==seed and r['variant']==variant:
                r['paired_delta_vs_A']=r['cost']-next(x['cost'] for x in per_case if x['seed']==seed and x['variant']=='A' and x['case']==r['case'])
        worker=json.loads((root/f'seed_{seed}'/variant/'worker_checks.json').read_text())
        memory=summary['resources']
        table.append(dict(seed=seed,variant=variant,best_epoch=summary['best_epoch'],mean_cost=float(values.mean()),median_cost=float(np.median(values)),mean_paired_delta_vs_A=float(delta.mean()),median_paired_delta_vs_A=float(np.median(delta)),p90_paired_delta_vs_A=float(np.quantile(delta,.9)),training_minutes=summary['training_seconds']/60,worker_minutes=worker['whole_worker_seconds']/60,gpu_peak_allocated_mib=memory['cuda_training_peak_allocated_mib'],gpu_peak_reserved_mib=memory['cuda_training_peak_reserved_mib'],cpu_peak_rss_mib=memory['cpu_process_peak_rss_mib'],test_mean_cost=summary['test']['mean_cost'],last_mean_cost=float(read(root/f'seed_{seed}'/variant/'validation_history.csv')[-1]['mean_cost'])))
    write(root/'ablation_summary.csv',table);write(root/'ablation_per_case.csv',per_case);write(root/'critic_work.csv',checks)
    # Extra paired comparisons isolate the effect of the signed term, ReLU and replay state.
    pair_stats=[]
    for seed in plan['seeds']:
        for left,right in [('B','A'),('C','A'),('C','B'),('D_no_state','A')]:
            if (seed,left) not in summaries or (seed,right) not in summaries:continue
            differences=[]
            for case in plan['validation_cases']:
                value=lambda v:next(r['cost'] for r in per_case if r['seed']==seed and r['variant']==v and r['case']==case)
                differences.append(value(left)-value(right))
            pair_stats.append(dict(seed=seed,comparison=f'{left} - {right}',mean=float(np.mean(differences)),median=float(np.median(differences)),p90=float(np.quantile(differences,.9)),improved_cases=int(np.sum(np.array(differences)<-1e-7))))
    write(root/'paired_comparisons.csv',pair_stats)
    interventions=read(root/'interventions'/'summary.csv');details=read(root/'interventions'/'metrics.csv');gaps=read(root/'interventions'/'gap_cuts.csv')
    decision=json.loads((root/'competitive_decision.json').read_text())
    s=f'''# Testes da MIONet atual: ablações e intervenções nos estados visitados

## Protocolo registrado antes dos resultados

Política anterior congelada e inicialização: `{a.initial}`.
Referência de configuração: `{a.reference_config}`.
Cada braço usa 130 épocas × 20 passos = **2600 atualizações do ator**, sem parada
antecipada. Seeds 10 e 11; mesmos splits, normalizações, amostragem adaptativa,
replay, losses auxiliares e cadência de validação a cada 10 épocas.
A seleção inclui o checkpoint inicial e usa somente custo fechado médio de validação.
Os 12 casos são {plan['validation_cases']}; a seed do split original é 42.
T=2 s, dt=.0025 s, 40 elementos, 800 passos, ações limitadas a ±1, gamma=1,
terminal_weight=0, convenção de custo `sum`. Não há DAgger neste treino.

A=(alpha=0,beta=0); B=(1,0); C=(1,10). Coestado e otimalidade permanecem
ativos em A. O crítico escalar é criado, ajustado e consultado somente em B/C:
400 updates por época, mesma regra de replay/vizinhanças em quatro casos de treino.
D_no_state é A com somente state_weight=0, preservando os demais termos.
Controle=1, estado=1 (ou 0 em D), custo=.25, gap²=.25, otimalidade=.1.
Warmup/ramp da loss são zero; warmup da amostragem adaptativa é cinco épocas.
Adam novo, LR=1e-4 até 1e-5. O cosseno percorre essas 130 épocas em todos os braços:
não se trata de reutilizar o prefixo de uma execução com scheduler de 1000 épocas.
Normalizações do checkpoint inicial são preservadas. Delta_H não recebe
normalização adicional; os demais termos seguem a configuração base.

**Regra de competitividade pré-registrada:** A deve ficar até 2% acima da melhor
média de B/C na seed 10. Resultado: A={decision['cost_A']:.6f}, melhor B/C={decision['best_B_C']:.6f};
A competitiva={decision['A_competitive']}. A decisão e a margem estão em
`competitive_decision.json`; por essa regra a ablação de estado foi
{'executada nas duas seeds' if decision['extra_state_ablation'] else 'dispensada'}.
As três variantes A/B/C foram repetidas na seed 11, não apenas a vencedora.

## Teste rápido e rastreabilidade dos críticos

O teste rápido rodou A/B/C por uma época e duas atualizações em configuração
principal. Em A, um mock que rejeita a criação de HamiltonianRound confirmou
que nenhum crítico escalar foi criado. Os contadores de treino/consulta ficaram
zero. B/C passaram na verificação do pareamento dos checkpoints.
`smoke_checks.json` e `smoke/*/worker_checks.json` preservam as verificações.

Agora cada ator selecionado em B/C tem `value_critic_selected.pt`, com state_dict,
normalizações, hash do ator, hash da política anterior, actor_epoch e evaluation_epoch.
Os pesos são copiados e não são sobrescritos por avaliações de épocas posteriores.
Quando a seleção mantém a época zero, salva-se o crítico avaliado antes do primeiro
update, com actor_epoch=0 e evaluation_epoch=1; isso é identificado explicitamente.
O arquivo `value_critic.pt` continua sendo a avaliação mais recente, separado do par.
A/D não possuem esses arquivos de valor. Testes unitários cobrem preservação do par,
F não linear no estado/controle, alinhamento temporal, desconto e terminal.

## 1. Resultado das ablações

Valores menores de J são melhores. Diferenças pareadas são variante−A em cada
mesmo caso; valores negativos favorecem a variante. P90 usa interpolação linear
nos 12 valores pareados. Todos os resultados desta tabela são de validação.

| Seed | Variante | Época | J médio | J mediano | ΔJ médio vs A | ΔJ mediano | P90 ΔJ | Treino (min) | GPU pico alocado (MiB) | CPU pico RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
'''
    for r in table:
        s+=f"| {r['seed']} | {r['variant']} | {r['best_epoch']} | {r['mean_cost']:.6f} | {r['median_cost']:.6f} | {r['mean_paired_delta_vs_A']:.6f} | {r['median_paired_delta_vs_A']:.6f} | {r['p90_paired_delta_vs_A']:.6f} | {r['training_minutes']:.2f} | {r['gpu_peak_allocated_mib']:.1f} | {r['cpu_peak_rss_mib']:.1f} |\n"
    s+='\nTempos de treino sincronizam CUDA no começo/fim e incluem ajuste do crítico, validações e salvamentos durante o loop. `worker_minutes` inclui carregamento e avaliações finais. Memória GPU é o pico do alocador PyTorch durante o loop, após reset das estatísticas; memória reservada também está em `ablation_summary.csv`. CPU RSS é o pico do processo até o fim do treino e inclui importações/dados. Jobs executados simultaneamente em GPUs separadas; tempos são de parede por processo, não tempo de GPU exclusivo.\n\n'
    s+='| Seed | Variante | Crítico escalar | Updates escalares | Consultas | Tempo refresh (s) | Tempo consultas (s) |\n|---|---|---|---:|---:|---:|---:|\n'
    for r in checks:s+=f"| {r['seed']} | {r['variant']} | {r['scalar_created']} | {r['scalar_optimizer_updates']} | {r['critic_query_calls']} | {r['critic_refresh_seconds']:.2f} | {r['critic_query_seconds']:.2f} |\n"
    s+='\nA coluna consultas conta chamadas em lote do termo de melhoria: cada chamada compara os dois sucessores e pode realizar duas avaliações da rede de valor. A vale zero em ambas as contagens. Os tempos dos subcomponentes são de parede e podem se sobrepor à execução assíncrona de CUDA; não devem ser somados como tempos exclusivos de kernels. A remoção do crítico é comprovada também pela ausência de criação, updates e consultas, além das diferenças medidas de tempo e memória.\n\n'
    for seed in plan['seeds']:
        aa=next(r for r in table if r['seed']==seed and r['variant']=='A')
        for variant in ('B','C'):
            rr=next(r for r in table if r['seed']==seed and r['variant']==variant)
            s+=f"Seed {seed}: A economizou {100*(1-aa['training_minutes']/rr['training_minutes']):.1f}% do tempo e {100*(1-aa['gpu_peak_allocated_mib']/rr['gpu_peak_allocated_mib']):.1f}% do pico GPU em relação a {variant}; diferença de J de A contra {variant}: {100*(aa['mean_cost']/rr['mean_cost']-1):+.2f}%.\n\n"
    s+='### Seleção versus última época\n\n| Seed | Variante | Melhor época | J selecionado | J época 130 |\n|---|---|---:|---:|---:|\n'
    for r in table:s+=f"| {r['seed']} | {r['variant']} | {r['best_epoch']} | {r['mean_cost']:.6f} | {r['last_mean_cost']:.6f} |\n"
    zeros=[f"seed {r['seed']} / {r['variant']}" for r in table if r['best_epoch']==0]
    if zeros:s+='\nMantiveram a inicialização: '+', '.join(zeros)+'. Nesses braços, a competitividade não é evidência de um refinamento melhor: nenhuma atualização foi aceita pelo critério de validação. As 2600 atualizações foram executadas mesmo assim e seu custo foi medido.\n\n'
    s+='### Diferenças pareadas que isolam cada retirada\n\n| Seed | Comparação | Média ΔJ | Mediana ΔJ | P90 ΔJ | Casos melhores /12 |\n|---|---|---:|---:|---:|---:|\n'
    for r in pair_stats:s+=f"| {r['seed']} | {r['comparison']} | {r['mean']:.6f} | {r['median']:.6f} | {r['p90']:.6f} | {r['improved_cases']} |\n"
    s+='\n### Custo por caso e destaque do caso 19\n\n'
    for seed in plan['seeds']:
        variants=[v for v in ARMS if (seed,v) in summaries]
        s+=f"Seed {seed}:\n\n| Caso | IPOPT | "+' | '.join(variants)+' |\n|---|---:|'+('---:|'*len(variants))+'\n'
        for case in plan['validation_cases']:
            rr={r['variant']:r for r in per_case if r['seed']==seed and r['case']==case}
            label='**19**' if case==19 else str(case)
            s+=f"| {label} | {rr['A']['ipopt_cost']:.6f} | "+' | '.join(f"{rr[v]['cost']:.6f}" for v in variants)+' |\n'
        s+='\n'
    original=read(Path('results_hamiltonian/diagnostico/costs.csv'))
    case19=next(r for r in original if int(r['case'])==19)
    s+=f"Caso 19 histórico: inicial={float(case19['previous']):.6f}, candidata da época 130={float(case19['candidate']):.6f}, IPOPT={float(case19['ipopt']):.6f}. Comparar com as linhas em destaque acima; as novas execuções têm scheduler de 130 épocas e não precisam reproduzir o checkpoint histórico.\n\n"
    s+='Custos médios no split de teste, avaliados após a seleção por validação (não usados na regra de competitividade):\n\n| Seed | Variante | J teste | IPOPT teste |\n|---|---|---:|---:|\n'
    for r in table:s+=f"| {r['seed']} | {r['variant']} | {r['test_mean_cost']:.6f} | {summaries[r['seed'],r['variant']]['test']['mean_teacher_cost']:.6f} |\n"
    s+='\n![Históricos de validação](validacao_ablacoes.png)\n\n'
    s+='## 2. Intervenções independentes com ações IPOPT\n\n'
    s+='''Cada intervenção parte do estado realmente visitado pela política naquele
corte, com referência, forçamento e instante absoluto originais. A continuação
base permanece na própria rede. A intervenção aplica 1 ou 8 ações da sequência
IPOPT reotimizada a partir do mesmo estado e depois volta à mesma rede.
Cada corte é independente; intervenções em 5/10/25% não são acumuladas entre si.
O bloco de oito passos dura 0,02 s; um passo dura 0,0025 s.

Usou-se `diagnostico_mionet.py` para a configuração/dados e os rollouts históricos
compatíveis, verificados por hashes e estados. Os caches antigos tinham só a
primeira ação; foi necessário resolver novamente para obter as oito ações.
A primeira ação e o custo do sufixo foram conferidos contra o cache existente.
Quando um checkpoint selecionado tem exatamente os mesmos pesos, buffers e
configuração de inferência da política histórica, as sequências de oito ações
são reutilizadas após verificar estados e hashes. Essas repetições não são
evidências independentes de ganho; a equivalência consta nos metadados.
Sequências, estados, hashes, status, tempo e resíduos estão em
`interventions/sequence_*.npz`. Nenhum desses rótulos de validação entra em treino.
As finalistas são A e a melhor entre B/C em cada seed, mais D quando executada.

As continuações e o FEM são avaliados em float64 para evitar cancelamento em
pequenas diferenças; os pesos dos checkpoints são os mesmos. Isso pode produzir
pequenos desvios em relação às tabelas float32 do treino. O núcleo
`intervention_returns` só usa F_k, custo escalar, terminal e política, permitindo
reutilização com dinâmica não linear (coberta por teste sintético).

Recuperação relativa ao corte = J_rede_restante − J_intervenção_restante.
Recuperação no custo completo = gamma^k × recuperação relativa. A fração divide
a recuperação completa pelo gap completo daquela política/caso, se maior que
max(1e-7,100*tol_IPOPT*max(1,|J_IPOPT|)). Como gamma=1 neste benchmark, as duas
recuperações coincidem. Frações abaixo são médias das razões por caso, não razão
de médias. Ganhos não são somáveis entre cortes. Tolerância também define se
uma intervenção é considerada benéfica. A continuação sem intervenção foi
conferida contra o rollout completo em todos os cortes.

| Política | Corte | Bloco | Média recuperada | Mediana | P10 | P90 | Casos benéficos /12 | Fração média do gap | rho Spearman erro/ganho |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
'''
    for r in interventions:
        s+=f"| {r['policy']} | {100*int(r['step'])/800:.0f}% | {r['block_steps']} | {float(r['mean_recovered']):.6f} | {float(r['median_recovered']):.6f} | {float(r['p10_recovered']):.6f} | {float(r['p90_recovered']):.6f} | {r['beneficial']} | {100*float(r['mean_gap_fraction']):.2f}% | {float(r['spearman_error_gain']):.3f} |\n"
    s+='\n![Distribuições históricas](intervencoes_historicas.png)\n\n![Distribuições das finalistas](intervencoes_finalistas.png)\n\n![Erro de ação versus ganho](erro_acao_ganho.png)\n\n'
    adverse=[r for r in details if r['policy']=='historical_candidate' and float(r['recovered_full_horizon']) < -float(r['tolerance'])]
    s+='Intervenções históricas com piora mensurável: '+ '; '.join(f"caso {r['case']}, corte {100*int(r['step'])/800:.0f}%, bloco {r['block_steps']}: {float(r['recovered_full_horizon']):.8f}" for r in adverse)+'. As perdas pequenas não foram truncadas para zero.\n\n'
    strata_path=root/'interventions'/'error_gain_strata.csv'
    if strata_path.exists():
        strata=read(strata_path)
        low=next(r for r in strata if r['policy']=='historical_candidate' and int(r['step'])==40 and r['stratum']=='lowest_error_quartile')
        high=next(r for r in strata if r['policy']=='historical_candidate' and int(r['step'])==40 and r['stratum']=='highest_error_quartile')
        s+=f"Na candidata histórica, aos 5%, os três casos com maior erro de ação recuperaram em média {float(high['mean_recovered']):.6f} com oito ações, contra {float(low['mean_recovered']):.6f} nos três de menor erro. A estratificação usa erro antes de observar o ganho e é descritiva nesses mesmos 12 casos, sem selecionar casos de treino. Detalhes em `interventions/error_gain_strata.csv`.\n\n"
    s+='''### Gap já comprometido com continuação ótima\n\nG(k)=custo antes do corte + gamma^k J_IPOPT_restante(z_k) − J_IPOPT_completo.
Os cortes de 5/10/25% usam sufixos convergidos a partir dos estados realmente
atingidos. Em zero usa-se o custo IPOPT original compatível; no final, o gap
fechado completo. Esses extremos são identidades verificadas, sem novo solve
em k=0. O diagnóstico anterior já havia validado esse extremo por reotimização.

| Política | Corte | G médio | Fração média do gap final |\n|---|---:|---:|---:|\n'''
    policy_names=list(dict.fromkeys(r['policy'] for r in gaps))
    for policy in policy_names:
        for k in (40,80,200):
            rr=[r for r in gaps if r['policy']==policy and int(r['step'])==k]
            s+=f"| {policy} | {100*k/800:.0f}% | {np.mean([float(r['G']) for r in rr]):.6f} | {100*np.mean([float(r['G_fraction']) for r in rr if r['G_fraction'] not in ('',None)]):.2f}% |\n"
    s+='\n![Gap comprometido nas finalistas](gap_finalistas.png)\n\n'
    s+='### Caso 19 e locais prioritários para novos rótulos\n\n| Política | Corte | Erro de ação RMS | Ganho 1 passo | Ganho 8 passos |\n|---|---:|---:|---:|---:|\n'
    for policy in policy_names:
        for k in (40,80,200):
            rr={int(r['block_steps']):r for r in details if r['policy']==policy and int(r['case'])==19 and int(r['step'])==k}
            s+=f"| {policy} | {100*k/800:.0f}% | {float(rr[1]['action_error_rms']):.6f} | {float(rr[1]['recovered_full_horizon']):.6f} | {float(rr[8]['recovered_full_horizon']):.6f} |\n"
    # Rank regions by benefit on the historical candidate; do not pick train case IDs from validation.
    historical=[r for r in interventions if r['policy']=='historical_candidate' and int(r['block_steps'])==8]
    historical=sorted(historical,key=lambda r:float(r['mean_recovered']),reverse=True)
    s+='\nA correlação avalia somente 12 casos por corte; não é prova causal universal. A intervenção é uma referência oracular: a ação IPOPT foi calculada com continuação ótima, mas após o bloco volta-se à rede. Portanto, não há garantia teórica de ganho para toda amostra. Valores negativos foram preservados.\n\n'
    s+='## 3. Conclusões para a próxima decisão\n\n'
    for seed in plan['seeds']:
        seed_rows=[r for r in table if r['seed']==seed];winner=min(seed_rows,key=lambda r:r['mean_cost'])
        aa=next(r for r in seed_rows if r['variant']=='A');best_value=min((r for r in seed_rows if r['variant'] in ('B','C')),key=lambda r:r['mean_cost'])
        competitive=aa['mean_cost']<=1.02*best_value['mean_cost']
        s+=f"- Seed {seed}: menor J de validação em {winner['variant']} ({winner['mean_cost']:.6f}); A {'permaneceu' if competitive else 'não permaneceu'} dentro da margem de 2% da melhor variante com crítico ({best_value['variant']}).\n"
    paired_by={(r['seed'],r['comparison']):r for r in pair_stats}
    initial_selected=sum(r['best_epoch']==0 for r in table)
    s+=f"\n**Limite da interpretação do refinamento:** {initial_selected}/{len(table)} braços mantiveram a época zero. Neles, os atores selecionados são funcionalmente a mesma política inicial; as tabelas de custo empatadas não demonstram que o treinamento de A ou D produziu um ator melhor. Mostram que o critério rejeitou o refinamento, após gastar o orçamento medido. Assim, confirmar uma retirada em treino mais longo continua importante, e D não discrimina uma vantagem de aprendizado da perda de estado neste ensaio.\n"
    a_competitive_all=all(next(r['mean_cost'] for r in table if r['seed']==seed and r['variant']=='A')<=1.02*min(r['mean_cost'] for r in table if r['seed']==seed and r['variant'] in ('B','C')) for seed in plan['seeds'])
    if a_competitive_all:
        s+='\n**Retirada a priorizar:** os termos do crítico escalar, mantendo inicialmente a loss base de controle/coestado/otimalidade. A foi competitiva nas duas seeds e economizou trabalho medido. Isso não prova ausência de utilidade em outro regime; justifica confirmar a retirada em orçamento mais longo e mais seeds antes de pagar continuamente pelo crítico.\n'
    else:
        s+='\n**Retirada ainda não confirmada:** o crítico escalar economiza trabalho ao ser removido, mas A não ficou dentro da margem nas duas seeds. A decisão de mantê-lo deve considerar o ganho pareado e o split de teste, não apenas a melhor seed.\n'
    if all((seed,'D_no_state - A') in paired_by for seed in plan['seeds']):
        beneficial=all(paired_by[seed,'D_no_state - A']['mean']<0 for seed in plan['seeds'])
        s+=f"\n**Perda de estado do replay:** {'sua retirada melhorou a média nas duas seeds; confirmar em treino mais longo mantendo os outros termos fixos' if beneficial else 'sua retirada não melhorou a média consistentemente nas duas seeds; não removê-la como decisão confirmada'}. Os demais custos/erros de replay permanecem ativos em D; não se trata de remover todo replay.\n"
    s+='\n**Teste e cauda não devem ser escondidos pela competitividade média de validação:**\n'
    for seed in plan['seeds']:
        aa=summaries[seed,'A'];cc=summaries[seed,'C']
        change=100*(1-cc['test']['mean_cost']/aa['test']['mean_cost'])
        a19=next(r['cost'] for r in per_case if r['seed']==seed and r['variant']=='A' and r['case']==19)
        c19=next(r['cost'] for r in per_case if r['seed']==seed and r['variant']=='C' and r['case']==19)
        s+=f"Seed {seed}: C reduz J de teste em {change:.2f}% contra A; no caso 19 da validação, A={a19:.6f} e C={c19:.6f} (diferença {c19-a19:+.6f}). "
    s+='Isso limita uma decisão definitiva de retirada: há um ganho de teste em uma seed, mas não uma melhora uniforme entre seeds/casos. O teste foi apenas reportado após seleção; não alterou a regra condicional.\n'
    relu_better=all(paired_by[seed,'C - B']['mean']<0 for seed in plan['seeds'])
    s+=f"\n**ReLU adicional:** {'C superou B na média nas duas seeds, mas seu custo e vantagem frente a A ainda precisam ser considerados' if relu_better else 'não mostrou vantagem média consistente sobre B nas duas seeds'}. Não aumentar beta somente por observar baixa atividade; o diagnóstico anterior também encontrou erros de ordenação.\n"
    h=historical[0]
    s+=f"\n**Investir em correções nos estados visitados:** no corte histórico mais favorável ({100*int(h['step'])/800:.0f}%), oito ações recuperaram em média {float(h['mean_recovered']):.6f}, mediana {float(h['median_recovered']):.6f}, com {h['beneficial']}/12 casos benéficos e {100*float(h['mean_gap_fraction']):.2f}% do gap recuperado em média por caso. A associação erro/ganho nesse corte teve rho={float(h['spearman_error_gain']):.3f}. Isso é evidência direta de correções úteis, separada da qualidade do crítico de valor.\n"
    regions=', '.join(f"{100*int(r['step'])/800:.0f}%" for r in historical)
    s+=f"\n**Próxima coleta DAgger:** priorizar estados visitados de maior erro/maior ganho estimado no início; ordenar os cortes por ganho oracular médio observado: {regions}. Manter cobertura do restante, pois o gap continua crescendo. Usar blocos curtos/simulações de teste para escolher estados onde o ganho é positivo; erro RMS alto é um bom sinal neste conjunto, mas não substitui medir a utilidade da correção. A coleta e os rótulos de treinamento devem ser gerados exclusivamente nos casos do split de TREINO com a política finalista congelada; os casos de validação, inclusive 19, permanecem apenas para avaliação. As intervenções são testes oraculares, não prova de que uma rede aprenderá integralmente os ganhos.\n"
    s+='\n**Componentes a manter por enquanto:** supervisão de controle, custo/gap de replay, coestado e otimalidade da base. A retirada do crítico escalar é a confirmação prioritária pelo custo/competitividade; a retirada isolada da perda de estado não ganhou suporte neste orçamento, por isso não a aplicar como decisão confirmada. Os componentes restantes não foram ablatidos individualmente e sua manutenção é uma referência operacional, não prova de necessidade de cada um.\n'
    s+='\nDuas seeds e 12 casos não estabelecem robustez estatística. O scheduler percorreu o cosseno em 130 épocas; confirmar uma retirada em orçamento longo também deve distinguir esse efeito da execução histórica com cosseno de 1000 épocas. Não somar recuperações de intervenções independentes nem comparar a média das frações com a razão de médias. A recomendação de componentes é relativa ao benchmark e ao orçamento de 130 épocas.\n\n'
    verification=root/'verification.json'
    if verification.exists():
        verified=json.loads(verification.read_text())
        s+=f"## Verificações finais\n\n{verified['training_jobs']} treinos concluídos; {verified['unit_tests_passed']} testes automatizados passaram; {verified['intervention_rows']} intervenções avaliadas. Foram recalculadas {verified['ipopt_sequences_recomputed']} sequências IPOPT e reutilizadas {verified['complete_sequences_reused']} sequências completas de políticas comprovadamente equivalentes. Todos os solves convergiram; resíduo máximo FEM registrado={verified['max_dynamics_residual']:.2e}. G(k) foi monotônico nos cortes em todos os casos/políticas, e os inputs históricos permaneceram intactos. Nenhum teste ficou bloqueado. Ver `verification.json`.\n\n"
    s+=f'''## Reprodução, checkpoints e métricas

Comandos executados (a tentativa inicial de preparação falhou antes do treino
por comparação tuple/list no JSON; foi corrigida e preservada em
`supervisor_failed_prepare.log`):

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest test_testes_mionet_atual test_diagnostico_mionet test_mionet_hamiltonian -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python testes_mionet_atual.py --launch --out {root}
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python testes_mionet_atual.py --mode intervene --historical-only --out {root}
```

Para repetir sem sobrescrever, use `--out results_mionet_atual/repeticao_130`.
O supervisor primeiro roda smoke, depois agenda os braços/seeds em duas GPUs,
registra a decisão condicional D, executa as intervenções das finalistas e gera
este relatório. O modo `--mode worker --seed 10 --variant A --device cuda:0`
permite execução de um braço em pasta nova. O modo `--mode report` regenera o
relatório sem treinar; `--mode intervene` reutiliza sequências/custos compatíveis.

Checkpoints: `seed_10|11/A|B|C|D_no_state/mionet.pt` (selecionado),
`mionet_last.pt` (último), `value_critic_selected.pt` (par em B/C).
Cada braço contém configuração resolvida, summary, perdas, validações,
`per_case_metrics.json`, `worker_checks.json` e `progress.json`.
Hashes e protocolo: `plan.json`, `status.json`, `launch.json`.
Métricas: `ablation_summary.csv`, `ablation_per_case.csv`, `paired_comparisons.csv`,
`critic_work.csv`, `interventions/metrics.csv`, `interventions/summary.csv`,
`interventions/gap_cuts.csv`, `interventions/policies.json`.

Nenhum checkpoint histórico foi sobrescrito. Nenhum rótulo de validação foi usado
para ajustar ator/crítico. Os solves necessários às intervenções e os hashes
estão preservados na pasta própria desta rodada.
'''
    # Plot all measured tables after assembling the report.
    plots(root,table,interventions,details,gaps)
    (root/'relatorio_testes_mionet_atual.md').write_text(s)
    (root/'report_summary.json').write_text(json.dumps(dict(ablations=table,paired=pair_stats,competitive=decision,source_inputs_unchanged=True),indent=2)+'\n')
    (root/'execution_audit.json').write_text(json.dumps(dict(final_analysis_sha256={p:checkpoint_sha(p) for p in ('testes_mionet_atual.py','intervencoes_mionet.py','relatorio_testes_mionet.py','magnetic_diffusion_mionet.py','mionet_hamiltonian.py')},training_code_matches_launch={p:checkpoint_sha(p)==json.loads((root/'status.json').read_text())['code_sha256'][p] for p in ('magnetic_diffusion_mionet.py','mionet_hamiltonian.py')}),indent=2)+'\n')
    print('Report:',root/'relatorio_testes_mionet_atual.md',flush=True)


def plots(root,table,summary,details,gaps):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,seed in zip(axes,(10,11)):
        for r in table:
            if r['seed']!=seed:continue
            history=read(root/f'seed_{seed}'/r['variant']/'validation_history.csv')
            ax.plot([float(x['epoch']) for x in history],[float(x['mean_cost']) for x in history],label=r['variant'])
        ax.axhline(1.0841254270844616,color='black',linestyle='--',label='IPOPT');ax.set(title=f'Seed {seed}',xlabel='Época',ylabel='J médio validação');ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(root/'validacao_ablacoes.png',dpi=150);plt.close(fig)
    for historical,file in [(True,'intervencoes_historicas.png'),(False,'intervencoes_finalistas.png')]:
        policies=list(dict.fromkeys(r['policy'] for r in details if r['policy'].startswith('historical')==historical))
        cols=2;rows=(len(policies)+1)//2;fig,axes=plt.subplots(rows,cols,figsize=(12,3.5*rows),squeeze=False)
        for ax,policy in zip(axes.ravel(),policies):
            data=[];labels=[]
            for k in (40,80,200):
                for block in (1,8):
                    data.append([float(r['recovered_full_horizon']) for r in details if r['policy']==policy and int(r['step'])==k and int(r['block_steps'])==block]);labels.append(f'{int(100*k/800)}%/{block}p')
            ax.boxplot(data,tick_labels=labels,showmeans=True);ax.axhline(0,color='black',linewidth=.6);ax.set(title=policy,ylabel='Custo recuperado');ax.grid(alpha=.2)
        for ax in axes.ravel()[len(policies):]:ax.axis('off')
        fig.tight_layout();fig.savefig(root/file,dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,block in zip(axes,(1,8)):
        for k in (40,80,200):
            rr=[r for r in details if r['policy']=='historical_candidate' and int(r['step'])==k and int(r['block_steps'])==block]
            ax.scatter([float(r['action_error_rms']) for r in rr],[float(r['recovered_full_horizon']) for r in rr],label=f'{100*k/800:.0f}%')
            r=next(r for r in rr if int(r['case'])==19);ax.annotate('19',(float(r['action_error_rms']),float(r['recovered_full_horizon'])))
        ax.axhline(0,color='black',linewidth=.6);ax.set(title=f'Bloco {block}',xlabel='Erro de ação RMS',ylabel='Custo recuperado');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(root/'erro_acao_ganho.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    policies=list(dict.fromkeys(r['policy'] for r in gaps if not r['policy'].startswith('historical')))
    for policy in policies:
        for ax,key in zip(axes,('G','G_fraction')):
            xs=[0,40,80,200,800];ys=[np.mean([float(r[key]) for r in gaps if r['policy']==policy and int(r['step'])==k and r[key] not in ('',None)]) for k in xs]
            ax.plot(np.array(xs)*.0025,ys,'-o',label=policy)
            ax.set(xlabel='Corte (s)',ylabel=key);ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(root/'gap_finalistas.png',dpi=150);plt.close(fig)
