"""Recount published forgetting definitions and forward diagnostics from saved scalars.

No model training, inference, score fitting, or new threshold selection. Raw
archival MoE rows remain in CSVs; manuscript rows are commented out.
"""
from pathlib import Path
from collections import defaultdict
import csv,hashlib,json,math,statistics
D=Path(__file__).resolve().parents[1]/'paper/sections'
E=Path(__file__).resolve().parents[1]/'results'
SC=['within_O4a','within_O4b','O4a_to_O4b']
LABELS=['O4a','O4b',r'O4a$\rightarrow$O4b']
METHODS=[('naive','Naive'),('frozen_base','Frozen base'),('cumulative','Cumulative'),('replay_only','Replay'),('replay_enhanced','Enhanced replay'),('ewc','EWC'),('rpc','RPC'),('moe_adapters','MoE adapters'),('pnn','PNN'),('energy','NCCF (energy only)'),('legacy','NCCF (unaligned)'),('nccf','NCCF (full)')]
METRICS=['auroc','average_precision','f1']

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return list(csv.DictReader(p.open()))
def save(p,rows):
 with p.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)

def summarize_matrix(x,n,q):
 lower={(t,j) for t in range(n) for j in range(t+1)}
 if not lower<=set(x):raise ValueError('incomplete learned-task matrix')
 if any(not math.isfinite(float(r[q])) or not 0<=float(r[q])<=1 for r in x.values()):raise ValueError('invalid performance value')
 v=lambda t,j:float(x[t,j][q])
 signed=[max(v(k,j) for k in range(j,n-1))-v(n-1,j) for j in range(n-1)]
 clipped=[max(0,z) for z in signed]
 # Including the final state in a post-learning peak is equivalent to clipping per task.
 assert all(abs(a-(max(v(k,j) for k in range(j,n))-v(n-1,j)))<1e-12 for j,a in enumerate(clipped))
 bwt=statistics.mean(v(n-1,j)-v(j,j) for j in range(n-1))
 adjacent=statistics.mean(v(t,j)-v(t-1,j) for j in range(n-1) for t in range(j+1,n))
 assert abs(adjacent-2*bwt/n)<1e-12
 r=dict(bwt=bwt,forgetting_post_signed=statistics.mean(signed),forgetting_nonnegative=statistics.mean(clipped),final_old=statistics.mean(v(n-1,j) for j in range(n-1)),rwalk_full_history=None,pre_exposure=None,forward_from_first=None,raw_upper=None,gem_fwt=None)
 if set(x)=={(t,j) for t in range(n) for j in range(n)}:
  r.update(rwalk_full_history=statistics.mean(max(v(k,j) for k in range(n-1))-v(n-1,j) for j in range(n-1)),pre_exposure=statistics.mean(v(j-1,j) for j in range(1,n)),forward_from_first=statistics.mean(v(j-1,j)-v(0,j) for j in range(1,n)),raw_upper=statistics.mean(v(t,j) for t in range(n) for j in range(t+1,n)))
 return r

def main():
 full=E/'baseline_full_stage_cells.csv';legacy=E/'legacy_nccf_stage_cells.csv'
 inputs=[full,legacy,E/'baseline_stage_cells.csv'];groups=defaultdict(dict)
 for r in read(full):
  key=(r['scenario'],r['strategy'],int(r['seed'] or 1));pair=(int(r['stage']),int(r['domain']))
  if pair in groups[key]:raise ValueError('duplicate baseline matrix entry')
  groups[key][pair]=r
 for r in read(inputs[2]):
  old=groups[r['scenario'],r['strategy'],int(r['seed'])][int(r['stage']),int(r['domain'])]
  if any(abs(float(r[q])-float(old[q]))>1e-12 for q in METRICS):raise ValueError('baseline scalar mismatch')
 for r in read(legacy):groups[r['scenario'],'legacy',int(r['seed'])][int(r['train_stage']),int(r['eval_concept'])]=r
 aligned=E/'nccf_aligned_stage_cells.csv'
 if aligned.exists():
  audit=json.loads((E/'NCCF_BWT_AUDIT.json').read_text())
  if audit.get('status')!='passed' or audit.get('complete_seed_matrices')!=9:raise ValueError('complete NCCF audit required')
  for name,digest in audit['outputs_sha256'].items():
   if sha(E/name)!=digest:raise ValueError('changed audited output')
  inputs += [aligned,E/'NCCF_BWT_AUDIT.json']
  for r in read(aligned):groups[r['scenario'],'nccf',int(r['seed'])][int(r['train_stage']),int(r['eval_concept'])]=r
 single=E/'nccf_single_run_audit/nccf_aligned_stage_cells.csv'
 if not aligned.exists() and single.exists():
  auditpath=single.parent/'verification.json';audit=json.loads(auditpath.read_text())
  if audit.get('status')!='passed' or audit.get('complete_seed_matrices')!=6 or audit.get('aligned_matrix_entries')!=60 or set(audit.get('scenarios',[]))!={'within_O4a','within_O4b'}:raise ValueError('complete single-run audit required')
  for name,digest in audit['outputs_sha256'].items():
   if sha(single.parent/name)!=digest:raise ValueError('changed single-run audited output')
  inputs += [single,auditpath]
  for r in read(single):groups[r['scenario'],'nccf',int(r['seed'])][int(r['train_stage']),int(r['eval_concept'])]=r
 per=[]
 for (s,m,seed),x in groups.items():
  n=8 if s=='O4a_to_O4b' else 4
  for q in METRICS:per.append(dict(scenario=s,method=m,seed=seed,metric=q,concepts=n,**summarize_matrix(x,n,q)))
 keys=[k for k in per[0] if k not in ['scenario','method','seed','metric','concepts']];summ=[]
 for s in SC:
  for m,label in METHODS:
   for q in METRICS:
    rr=[r for r in per if (r['scenario'],r['method'],r['metric'])==(s,m,q)]
    if not rr:continue
    if sorted(r['seed'] for r in rr)!=([1] if m=='energy' else [1,2,3]):raise ValueError('incomplete seed set')
    record=dict(scenario=s,method=m,metric=q,seeds=len(rr))
    for k in keys:
     vv=[r[k] for r in rr]
     record[k+'_mean']=statistics.mean(vv) if all(v is not None for v in vv) else None
     record[k+'_sample_sd']=statistics.stdev(vv) if len(vv)>1 and all(v is not None for v in vv) else 0. if all(v is not None for v in vv) else None
    summ.append(record)
 save(E/'forgetting_forward_per_seed.csv',per);save(E/'forgetting_forward_summary.csv',summ)
 look={(r['scenario'],r['method'],r['metric']):r for r in summ}
 def number(s,m,q,k):
  r=look.get((s,m,q));v=r[k+'_mean'] if r else None
  if v is None:return r'\textit{pending}' if not r else r'\textit{n/a}'
  return '$'+f'{v:.3f}'+(r'{\scriptstyle\pm'+f"{r[k+'_sample_sd']:.3f}"+'}' if r['seeds']>1 else '')+'$'
 def table(metric,title,lab,fields,labels,caption):
  out=[r'\begin{table*}[t]\centering\footnotesize\setlength{\tabcolsep}{3pt}',r'\caption{'+title+caption+'}',r'\label{'+lab+'}',r'\begin{tabular}{l'+'c'*(3*len(fields))+r'}\toprule',' & '+' & '.join(r'\multicolumn{'+str(len(fields))+'}{c}{'+l+'}' for l in LABELS)+r' \\', 'Method & '+' & '.join(labels*3)+r' \\\midrule']
  for m,name in METHODS:
   out.append(('% ' if m=='moe_adapters' else '')+name+' & '+' & '.join(number(s,m,metric,k) for s in SC for k in fields)+r' \\')
  out.append(r'\bottomrule\end{tabular}\end{table*}');return '\n'.join(out)+'\n'
 coverage = 'NCCF uses independently audited complete trajectories in all three scenarios.' if aligned.exists() else 'NCCF single-run entries use independently audited trajectories; the combined scenario is pending.'
 text=''
 for q,name in [('auroc','ROC-AUC'),('average_precision','AP'),('f1','F1')]:
  text+=table(q,name+' forgetting. ',f'tab:forgetting-{q}',['rwalk_full_history','forgetting_nonnegative'],[r'$F_{\rm RW}$',r'$F_+$'],r'Lower values indicate less loss. $F_{\rm RW}$ uses all preceding stages in Equation \ref{eq:rwalk-forgetting}; $F_+$ restricts the peak to stages after learning the concept and clips each loss at zero. Entries are means $\pm$ sample SD across three seeds; energy is deterministic. Unavailable full-history entries are marked n/a. '+coverage)
 (D/'forgetting_tables.tex').write_text(text)
 # Main paper: 100 times the nonnegative AUROC loss, in AUROC points.
 lines=[r'\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{2.5pt}',r'\caption{Forgetting in ROC-AUC points ($100F_+$), mean $\pm$ sample standard deviation over three seeds (lower is better). For each earlier concept, we subtract its ROC-AUC after the last concept from the best ROC-AUC it reached after it was learned. The frozen model and the energy-only variant never change their scores. The evaluation of NCCF on O4a$\rightarrow$O4b is in progress.}',r'\label{tab:forgetting-main}',r'\begin{tabular}{lccc}\toprule',r'Method & O4a & O4b & O4a$\rightarrow$O4b \\\midrule']
 for method,label in METHODS:
  values=[]
  for scenario in SC:
   row=look.get((scenario,method,'auroc'))
   if row is None:values.append(r'\textit{pending}');continue
   mean=100*row['forgetting_nonnegative_mean'];sd=100*row['forgetting_nonnegative_sample_sd']
   values.append('$'+f'{mean:.2f}'+(r'{\scriptstyle\pm'+f'{sd:.2f}'+'}' if row['seeds']>1 else '')+'$')
  if method=='energy':lines.append(r'\midrule')
  lines.append(('% ' if method=='moe_adapters' else '')+label+' & '+' & '.join(values)+r' \\')
 lines.append(r'\bottomrule\end{tabular}\end{table}')
 if aligned.exists():lines=[line.replace('The evaluation of NCCF on O4a$\\rightarrow$O4b is in progress.',coverage) for line in lines]
 (D/'forgetting_main_table.tex').write_text('\n'.join(lines)+'\n')
 text=''
 for q,name in [('auroc','ROC-AUC'),('average_precision','AP'),('f1','F1')]:
  text+=table(q,name+' on future concepts. ',f'tab:forward-{q}',['pre_exposure','forward_from_first'],[r'$G_{\rm pre}$',r'$\Delta_1$'],r'$G_{\rm pre}$ is raw performance immediately before training on each concept; $\Delta_1$ subtracts the corresponding first-stage model performance. Higher values indicate better performance or larger improvement relative to that reference. These quantities use Equations \ref{eq:pre-exposure} and \ref{eq:forward-first}; they have a different reference from GEM FWT. Entries are means $\pm$ sample SD across three seeds; energy is deterministic. n/a indicates missing future-concept exports.')
 (D/'forward_tables.tex').write_text(text)
 checks=0  # Historical cross-checks are not re-executed against external workspaces.
 # Hand-check the reference choices: gains can yield negative signed forgetting.
 toy={(t,j):{'auroc':.6+.05*t} for t in range(4) for j in range(4)}
 z=summarize_matrix(toy,4,'auroc');assert abs(z['rwalk_full_history']+.05)<1e-12 and z['forgetting_nonnegative']==0 and abs(z['forward_from_first']-.05)<1e-12
 receipt=dict(status='passed',matrices=len(groups),per_seed_rows=len(per),summary_rows=len(summ),independent_existing_writer_scalar_checks=checks,full_matrix_baselines_verified=True,toy_reference_choices_checked=True,pyclad_bwt_scaling_checked=True,raw_data_preserved=True,hidden_method='moe_adapters',gem_fwt='unavailable: no matched random-initialization performance vector',nccf='complete independently audited trajectories included' if aligned.exists() else 'single-run trajectories independently audited; combined pending' if single.exists() else 'pending complete independent trajectory audit',inputs_sha256={str(p.relative_to(D.parents[1])):sha(p) for p in inputs},script_sha256=sha(Path(__file__)),scope='Saved scalar calculations only; no model training or inference')
 (D/'FORGETTING_FORWARD_VERIFICATION.json').write_text(json.dumps(receipt,indent=2)+'\n')
 print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
