"""Main-paper tables with best/second-best marking, generated from the checked-in CSVs.

    python3 author_main_tables.py

Bold marks the best mean in each column and underline the second best, compared at
the three printed decimals (ties share the mark). No value is recomputed here.
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/'paper/sections'
E = Path(__file__).resolve().parents[1]/'results'
SCEN = ['within_O4a', 'within_O4b', 'O4a_to_O4b']
NAMES = [('naive', 'Naive'), ('frozen_base', 'Frozen base'), ('cumulative', 'Cumulative'),
         ('replay_only', 'Replay'), ('replay_enhanced', 'Enhanced replay'), ('ewc', 'EWC'),
         ('rpc', 'RPC'), ('pnn', 'PNN'), None,
         ('energy', r'\quad energy only'), ('legacy', r'\quad unaligned'),
         ('nccf', r'\quad full (ours)')]
METRICS = [('f1', 'F1'), ('auroc', 'ROC-AUC'), ('average_precision', 'AP')]

rows = {(r['scenario'], r['method']): r
        for r in csv.DictReader(open(E / 'strategy_endpoints_summary.csv'))}

# "Energy only" is NCCF restricted to its calibrated energy score (ablation job 63940).
for r in csv.DictReader(open(E / 'ablation_summary.csv', encoding='utf-8-sig')):
    if r['arm'] == 'components_energy' and r['policy'] == 'validation_f1':
        rows[r['scenario'], 'energy'] = dict(r, seeds='1')

def rank(values):
    """Map printed value -> 'b' (best) or 'u' (second best)."""
    order = sorted(set(values), reverse=True)
    return {order[0]: 'b', **({order[1]: 'u'} if len(order) > 1 else {})}

def cell(mean, sd, mark, seeds):
    m = f'{mean:.3f}'
    m = {'b': r'\mathbf{%s}', 'u': r'\underline{%s}'}.get(mark, '%s') % m
    return f'${m}$' if seeds == 1 else f'${m}{{\\scriptstyle\\pm{sd:.3f}}}$'

methods = [n for n in NAMES if n]
lines = []
marks = {}
for key, _ in METRICS:
    for s in SCEN:
        printed = [f"{float(rows[s, m][key + '_mean']):.3f}" for m, _ in methods]
        marks[key, s] = rank(printed)
for item in NAMES:
    if item is None:
        lines.append(r'\midrule' + '\n' + r'\multicolumn{10}{l}{\textit{NCCF variants}} \\'); continue
    m, label = item
    cells = []
    for key, _ in METRICS:
        for s in SCEN:
            r = rows[s, m]
            mean, sd = float(r[key + '_mean']), float(r[key + '_sample_sd'])
            cells.append(cell(mean, sd, marks[key, s].get(f'{mean:.3f}'), int(r['seeds'])))
    lines.append(f'{label} & ' + ' & '.join(cells) + r' \\')

head = r'''\begin{table*}[t]\centering\footnotesize\setlength{\tabcolsep}{2pt}
\caption{Comparison with continual learning strategies after the last concept of each scenario. Entries are the mean $\pm$ sample standard deviation over three seeds (the energy-only variant is deterministic). F1 uses the threshold selected on validation data. The best mean in each column is in bold and the second best is underlined. The last rows are NCCF and two of its ablated variants (Section \ref{subsec:rq2}).}
\label{tab:strategy-endpoints}
\begin{tabular}{l@{\hspace{4pt}}ccc@{\hspace{5pt}}ccc@{\hspace{5pt}}ccc}\toprule
& \multicolumn{3}{c}{F1} & \multicolumn{3}{c}{ROC-AUC} & \multicolumn{3}{c}{AP} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}
Method & O4a & O4b & O4a$\rightarrow$O4b & O4a & O4b & O4a$\rightarrow$O4b & O4a & O4b & O4a$\rightarrow$O4b \\\midrule
'''
(ROOT / 'main_comparison_table.tex').write_text(
    head + '\n'.join(lines) + '\n' + r'\bottomrule\end{tabular}\end{table*}' + '\n')
print('\n'.join(lines))
