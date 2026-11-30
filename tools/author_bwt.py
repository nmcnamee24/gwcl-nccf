"""Recompute final-row BWT from checked-in stage records and render tables."""
from collections import defaultdict
from pathlib import Path
import csv,hashlib,json,statistics
D=Path(__file__).resolve().parents[1]/'paper/sections'
E=Path(__file__).resolve().parents[1]/'results'
INPUTS=[E/'baseline_stage_cells.csv',E/'legacy_nccf_stage_cells.csv']
SCENARIOS=['within_O4a','within_O4b','O4a_to_O4b']
METHODS=[('naive','Naive'),('frozen_base','Frozen base'),('cumulative','Cumulative'),('replay_only','Replay'),('replay_enhanced','Enhanced replay'),('ewc','EWC'),('rpc','RPC'),('moe_adapters','MoE adapters'),('pnn','PNN'),('Legacy NCCF','NCCF (unaligned)')]
def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def main():
    aligned=E/'nccf_aligned_stage_cells.csv'
    if aligned.exists():
        audit=json.loads((E/'NCCF_BWT_AUDIT.json').read_text())
        if audit.get('status')!='passed' or audit.get('complete_seed_matrices')!=9 or audit.get('aligned_matrix_entries')!=168:raise ValueError('complete verified aligned trajectory audit required')
        for name,digest in audit['outputs_sha256'].items():
            if hashlib.sha256((E/name).read_bytes()).hexdigest()!=digest:raise ValueError('audited aligned data changed: '+name)
    single=E/'nccf_single_run_audit/nccf_aligned_stage_cells.csv'
    if not aligned.exists() and single.exists():
        audit=json.loads((single.parent/'verification.json').read_text())
        if audit.get('status')!='passed' or audit.get('complete_seed_matrices')!=6 or audit.get('aligned_matrix_entries')!=60 or set(audit.get('scenarios',[]))!={'within_O4a','within_O4b'}:raise ValueError('complete single-run audit required')
        for name,digest in audit['outputs_sha256'].items():
            if hashlib.sha256((single.parent/name).read_bytes()).hexdigest()!=digest:raise ValueError('audited single-run data changed')
    nccf_path=aligned if aligned.exists() else single if single.exists() else None
    inputs=INPUTS+([nccf_path] if nccf_path else [])
    methods=METHODS+([('NCCF (aligned)','NCCF (full)')] if nccf_path else [])
    groups=defaultdict(dict)
    for index,path in enumerate(inputs):
        for row in csv.DictReader(path.open()):
            key=(row['scenario'],row['strategy'] if index==0 else 'Legacy NCCF' if index==1 else 'NCCF (aligned)',int(row['seed']))
            pair=(int(row['stage'] if index==0 else row['train_stage']),int(row['domain'] if index==0 else row['eval_concept']))
            if pair in groups[key]:raise ValueError('duplicate matrix entry')
            groups[key][pair]=row
    expected={(scenario,method,seed) for scenario in SCENARIOS for method,label in methods for seed in [1,2,3]}
    if single.exists() and not aligned.exists():expected-={('O4a_to_O4b','NCCF (aligned)',seed) for seed in [1,2,3]}
    if set(groups)!=expected:raise ValueError('complete three-seed coverage required for every method/scenario')
    per_seed=[]
    for (scenario,method,seed),matrix in sorted(groups.items()):
        n=max(t for t,j in matrix)+1
        if set(matrix)!={(t,j) for t in range(n) for j in range(t+1)}:raise ValueError('incomplete lower triangle')
        r=dict(scenario=scenario,method=method,seed=seed,concepts=n)
        for metric in ['auroc','average_precision','f1']:
            r['bwt_'+metric]=statistics.mean(float(matrix[n-1,j][metric])-float(matrix[j,j][metric]) for j in range(n-1))
        per_seed.append(r)
    prior=list(csv.DictReader((E/'baseline_continual_per_seed.csv').open()))
    for r in per_seed:
        if r['method'] in ['Legacy NCCF','NCCF (aligned)']:continue
        old=next(x for x in prior if x['scenario']==r['scenario'] and x['method']==r['method'] and int(x['seed'])==r['seed'])
        if abs(r['bwt_auroc']-float(old['final_row_bwt_auroc']))>1e-12:raise ValueError('prior baseline BWT mismatch')
    summaries=[]
    for scenario in SCENARIOS:
        for method,label in methods:
            chosen=[r for r in per_seed if r['scenario']==scenario and r['method']==method]
            if not chosen:continue
            if {r['seed'] for r in chosen}!={1,2,3}:raise ValueError('missing seed')
            r=dict(scenario=scenario,method=method)
            for metric in ['auroc','average_precision','f1']:
                values=[x['bwt_'+metric] for x in chosen]
                r[metric+'_mean']=statistics.mean(values);r[metric+'_sample_sd']=statistics.stdev(values)
            summaries.append(r)
    write_csv(E/'bwt_per_seed.csv',per_seed);write_csv(E/'bwt_summary.csv',summaries)
    def number(method,scenario,metric):
        r=next((x for x in summaries if x['method']==method and x['scenario']==scenario),None)
        if r is None:return r'\textit{pending}'
        mean=r[metric+'_mean'];prefix='+' if round(mean,3)>0 else '-' if round(mean,3)<0 else ''
        best=max(round(x[metric+'_mean'],3) for x in summaries if x['scenario']==scenario and x['method']!='moe_adapters')
        body=prefix+f"{abs(mean):.3f}"
        if round(mean,3)==best:body='\\mathbf{'+body+'}'
        return '$'+body+f"{{\\scriptstyle\\pm{r[metric+'_sample_sd']:.3f}}}"+'$'
    lines=[r'\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{2.5pt}',r'\caption{Backward transfer (BWT) of ROC-AUC, mean $\pm$ sample standard deviation over three seeds. Positive values indicate that performance on earlier concepts improved after later updates. The best mean in each column is in bold. The stage-wise evaluation of NCCF is pending.}',r'\label{tab:bwt-main}',r'\begin{tabular}{lccc}\toprule',r'Method & O4a & O4b & O4a$\rightarrow$O4b \\\midrule']
    for method,label in methods:
        if method=='Legacy NCCF':lines.append(r'\midrule')
        lines.append(('% ' if method=='moe_adapters' else '')+label+' & '+' & '.join(number(method,s,'auroc') for s in SCENARIOS)+r' \\')
    if not nccf_path:lines.append(r'NCCF (ours) & pending & pending & pending \\')
    lines.append(r'\bottomrule\end{tabular}\end{table}')
    if aligned.exists():lines=[line.replace(' The stage-wise evaluation of NCCF is pending.',' NCCF uses its verified aligned checkpoint trajectory.') for line in lines]
    if single.exists() and not aligned.exists():lines=[line.replace(' The stage-wise evaluation of NCCF is pending.',' NCCF uses independently audited single-run trajectories; its combined-run result is pending.') for line in lines]
    (D/'bwt_main_table.tex').write_text('\n'.join(lines)+'\n')
    lines=[r'\begin{table*}[t]\centering\small\setlength{\tabcolsep}{3pt}',r'\caption{Backward transfer (BWT) of AP and F1, mean $\pm$ sample standard deviation over three seeds. F1 uses the validation threshold selected at each stage. The concepts and test sets are the same as in Table \ref{tab:bwt-main}. The best mean in each column is in bold. The stage-wise evaluation of NCCF is pending.}',r'\label{tab:bwt-ap-f1}',r'\begin{tabular}{lcccccc}\toprule',r'& \multicolumn{2}{c}{O4a} & \multicolumn{2}{c}{O4b} & \multicolumn{2}{c}{O4a$\rightarrow$O4b} \\',r'Method & AP BWT & F1 BWT & AP BWT & F1 BWT & AP BWT & F1 BWT \\\midrule']
    for method,label in methods:
        if method=='Legacy NCCF':lines.append(r'\midrule')
        lines.append(('% ' if method=='moe_adapters' else '')+label+' & '+' & '.join(number(method,s,m) for s in SCENARIOS for m in ['average_precision','f1'])+r' \\')
    if not nccf_path:lines.append(r'NCCF (ours) & pending & pending & pending & pending & pending & pending \\')
    lines.append(r'\bottomrule\end{tabular}\end{table*}')
    if aligned.exists():lines=[line.replace(' The stage-wise evaluation of NCCF is pending.',' NCCF uses its verified aligned checkpoint trajectory.') for line in lines]
    if single.exists() and not aligned.exists():lines=[line.replace(' The stage-wise evaluation of NCCF is pending.',' NCCF uses independently audited single-run trajectories; its combined-run result is pending.') for line in lines]
    (D/'bwt_appendix_tables.tex').write_text('\n'.join(lines)+'\n')
    if aligned.exists():
        verified=list(csv.DictReader((E/'nccf_continual_summary.csv').open()))
        lines=[r'\begin{table*}[t]\centering\small\setlength{\tabcolsep}{7pt}',r'\caption{Complete NCCF continual metrics, mean $\pm$ sample standard deviation over three seeds. Incoming performance averages the diagonal, previous-concept performance averages the strict lower triangle, and lifelong performance averages the lower triangle including its diagonal. We compute each aggregate within a seed before summarizing the seeds. F1 uses the threshold selected on labeled validation data at each stage.}',r'\label{tab:nccf-complete-continual}',r'\begin{tabular}{llccc}\toprule',r'Scenario & Evaluation & ROC-AUC & AP & F1 \\\midrule']
        for scenario,label in zip(SCENARIOS,['O4a','O4b',r'O4a$\rightarrow$O4b']):
            if scenario!=SCENARIOS[0]:lines.append(r'\midrule')
            row=next(r for r in verified if r['scenario']==scenario)
            for kind,name in [('incoming','Incoming'),('retention','Previous'),('lifelong','Lifelong')]:
                values=[]
                for metric in ['auroc','average_precision','f1']:
                    seeds=[]
                    for seed in [1,2,3]:
                        m=groups[scenario,'NCCF (aligned)',seed]
                        entries=[float(r[metric]) for (i,j),r in m.items() if (i==j if kind=='incoming' else i>j if kind=='retention' else True)]
                        seeds.append(statistics.mean(entries))
                    mean,sd=statistics.mean(seeds),statistics.stdev(seeds);key=kind+'_'+metric
                    if abs(mean-float(row[key+'_mean']))>1e-12 or abs(sd-float(row[key+'_sample_sd']))>1e-12:raise ValueError('independent continual aggregate mismatch')
                    values.append('$'+f'{mean:.3f}\\pm{sd:.3f}'+'$')
                lines.append((label if kind=='incoming' else '')+' & '+name+' & '+' & '.join(values)+r' \\')
        lines.append(r'\bottomrule\end{tabular}\end{table*}')
        (D/'nccf_continual_table.tex').write_text('\n'.join(lines)+'\n')
    receipt=dict(status='passed',definition='Per-seed mean over j=0,...,T-2 of M[T-1,j]-M[j,j], followed by mean and sample SD across seeds',matrix_groups=len(groups),per_seed_rows=len(per_seed),summary_rows=len(summaries),baseline_auroc_matches_prior=True,current_aligned_nccf_status='verified complete' if aligned.exists() else 'single-run scenarios independently audited; combined pending' if single.exists() else 'pending',inputs_sha256={str(p.relative_to(D.parents[1])):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},scope='Recomputed saved scalar records only; no model inference or training.')
    (D/'BWT_VERIFICATION.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('Verified',len(groups),'complete seed matrices;',len(summaries),'scenario/method summaries; current NCCF '+('verified complete.' if aligned.exists() else 'single-run scenarios verified; combined pending.' if single.exists() else 'pending.'))
if __name__=='__main__':main()
