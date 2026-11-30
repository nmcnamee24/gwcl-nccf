"""Results figures for the NCCF manuscript.

1. figures/nccf_pr_curves.pdf: precision-recall curves of the fusion variants.
   The curves and operating points are read from the previously published vector
   figure (paper/figures/nccf_precision_recall.svg), since the
   original score arrays are not part of this repository. Only labels, colors and
   layout change.
2. figures/strategy_f1.pdf: F1 of all methods, from results/strategy_endpoints_per_seed.csv.

    uv run --with matplotlib --with numpy python render_results_figures.py
"""
from pathlib import Path
import csv, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE / 'paper/sections'
DATA = PACKAGE / 'results'
OUT = ROOT.parent / 'figures'
INK, MUTED, RULE, GRID = '#17263a', '#5d6b7a', '#aab4c0', '#e6eaef'
ENERGY, UNAL, BASE = '#eb6834', '#8d9aab', '#8d9aab'
plt.rcParams.update({
    'font.family': ['Arial', 'Helvetica', 'DejaVu Sans'], 'mathtext.fontset': 'stixsans',
    'font.size': 7, 'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': RULE,
    'axes.linewidth': .6, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'xtick.labelsize': 6, 'ytick.labelsize': 6, 'axes.spines.top': False,
    'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42})

# ------------------------------------------------------------------ PR curves
svg = (ROOT.parent / 'figures/nccf_precision_recall.svg').read_text()
starts = [m.start() for m in re.finditer(r'<g id="axes_\d+">', svg)] + [svg.index('<g id="legend_1">')]
PTS = re.compile(r'[ML]\s*(-?[\d.]+)\s+(-?[\d.]+)')

def ticks(chunk, axis):
    """Linear map from SVG coordinates to data, from the tick marks and their labels."""
    pos, val = [], []
    for g in re.finditer(r'<g id="%stick_\d+">' % axis, chunk):
        nxt = re.search(r'<g id="[xy]tick_\d+">', chunk[g.end():])
        body = chunk[g.end():g.end() + min(nxt.start() if nxt else 900, 900)]
        use = re.search(r'<use [^>]*?x="([-\d.]+)" y="([-\d.]+)"', body)
        lab = re.search(r'<text [^>]*>([-\u2212\d.]+)</text>', body)
        if use and lab:
            pos.append(float(use.group(1 if axis == 'x' else 2)))
            val.append(float(lab.group(1).replace('\u2212', '-')))
    if len(pos) < 2:                        # shared axis without labels
        return None
    a, b = np.polyfit(pos, val, 1)
    return lambda p: a * np.asarray(p, float) + b

panels = []
for i in range(3):
    ch = svg[starts[i]:starts[i + 1]]
    fx, fy = ticks(ch, 'x'), ticks(ch, 'y') or fy   # panels share the y axis
    lines, marks, prev = [], [], None
    for g in re.finditer(r'<g id="line2d_\d+">\s*<path d="([^"]+)"[^>]*?style="([^"]+)"', ch, re.S):
        p = np.array(PTS.findall(g.group(1)), float); st = g.group(2)
        col = re.search(r'stroke: (#\w+)', st).group(1)
        faint = 'stroke-opacity' in st
        if len(p) > 2:
            lines.append((col, faint, fx(p[:, 0]), fy(p[:, 1])))
        elif len(p) == 2 and col != '#b0b0b0' and 'dasharray' in st:
            prev = float(fy(p[0, 1]))
    for g in re.finditer(r'<g id="PathCollection_\d+">', ch):
        nxt = ch.find('<g id="', g.end())
        body = ch[g.end():nxt if nxt > 0 else len(ch)]
        # filled markers are validation thresholds (circles); white-filled ones are
        # noise-only thresholds (squares); reduced opacity marks seeds 2 and 3
        for ux, uy, st in re.findall(r'<use [^>]*?x="([-\d.]+)" y="([-\d.]+)" style="([^"]+)"', body):
            shape = 's' if 'fill: #ffffff' in st else 'o'
            marks.append((shape, 'fill-opacity' in st, float(fx(float(ux))), float(fy(float(uy)))))
    panels.append((lines, marks, prev))

STYLE = {'#a5a9b0': ('NCCF (energy only)', ENERGY, '-', 1.0, 2),
         '#ac73ac': ('NCCF (unaligned)', UNAL, (0, (3.5, 1.6)), 1.0, 3),
         '#16869a': ('NCCF (full)', INK, '-', 1.35, 4)}
TITLES = [('O4a', '77 mergers, 2000 noise clips'), ('O4b', '89 mergers, 2000 noise clips'),
          (r'O4a$\rightarrow$O4b', '166 mergers, 4000 noise clips')]
fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.12), sharey=True)
fig.subplots_adjust(left=.058, right=.992, top=.9, bottom=.265, wspace=.07)
for ax, (lines, marks, prev), (name, sub) in zip(axes, panels, TITLES):
    for col, faint, x, y in lines:
        _, c, ls, lw, z = STYLE[col]
        ax.plot(x, y, color=c, ls=ls, lw=.6 if faint else lw, alpha=.32 if faint else 1, zorder=z)
    for shape, faint, x, y in marks:
        ax.scatter([x], [y], s=20 if shape == 'o' else 17, marker=shape,
                   facecolor=INK if shape == 'o' else 'white', edgecolor='white' if shape == 'o' else INK,
                   linewidth=.8, alpha=.45 if faint else 1, zorder=6)
    if prev is not None:
        ax.axhline(prev, color=MUTED, lw=.6, ls=(0, (1, 2)), zorder=1)
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, .5, 1], yticks=[0, .5, 1])
    ax.set_xticklabels(['0', '0.5', '1']); ax.set_yticklabels(['0', '0.5', '1'])
    ax.grid(color=GRID, lw=.5); ax.set_axisbelow(True)
    ax.tick_params(length=2, pad=2)
    ax.set_xlabel('Recall', fontsize=6.6, labelpad=1.5)
    ax.set_title(name, fontsize=7.6, weight='bold', loc='left', pad=4)
    ax.set_title(sub, fontsize=5.8, color=MUTED, loc='right', pad=4)
axes[0].set_ylabel('Precision', fontsize=6.6, labelpad=2)
axes[0].text(.03, panels[0][2] + .025, 'fraction of mergers', fontsize=5.3, color=MUTED, ha='left')
from matplotlib.lines import Line2D
handles = [Line2D([], [], color=c, ls=ls, lw=lw, label=l) for l, c, ls, lw, _ in STYLE.values()]
handles += [Line2D([], [], marker='o', ls='', mfc=INK, mec='white', ms=5, label='validation threshold'),
            Line2D([], [], marker='s', ls='', mfc='white', mec=INK, ms=4.3, label='noise-only threshold')]
fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False, fontsize=6.2,
           handlelength=2.2, columnspacing=1.4, bbox_to_anchor=(.525, -.015))
for ext in ('pdf', 'png'):
    fig.savefig(OUT / f'nccf_pr_curves.{ext}', dpi=400, facecolor='white')
plt.close(fig)

# ------------------------------------------------------------------ strategy F1
ORDER = [('naive', 'Naive'), ('frozen_base', 'Frozen base'), ('cumulative', 'Cumulative'),
         ('replay_only', 'Replay'), ('replay_enhanced', 'Enhanced replay'), ('ewc', 'EWC'),
         ('rpc', 'RPC'),
         # ('moe_adapters', 'MoE adapters'),  # Historical method, excluded by author request.
         ('pnn', 'PNN'),
         ('energy', 'NCCF (energy only)'), ('legacy', 'NCCF (unaligned)'), ('nccf', 'NCCF (full)')]
rows = list(csv.DictReader(open(DATA / 'strategy_endpoints_per_seed.csv')))
ABL = [r for r in csv.DictReader(open(DATA / 'ablation_summary.csv', encoding='utf-8-sig'))
       if r['arm'] == 'components_energy' and r['policy'] == 'validation_f1']
fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.5), sharey=True)
fig.subplots_adjust(left=.17, right=.99, top=.915, bottom=.14, wspace=.07)
for ax, scen, (name, _) in zip(axes, ['within_O4a', 'within_O4b', 'O4a_to_O4b'], TITLES):
    for k, (m, label) in enumerate(ORDER):
        v = np.array([float(r['f1']) for r in rows if r['scenario'] == scen and r['method'] == m])
        if m == 'energy':                   # calibrated energy-only variant (ablation job 63940)
            v = np.array([float(r['f1_mean']) for r in ABL if r['scenario'] == scen])
        y = len(ORDER) - 1 - k
        c = {'energy': ENERGY, 'legacy': MUTED, 'nccf': INK}.get(m, BASE)
        if m == 'nccf':
            ax.axhspan(y - .5, y + .5, color='#f2c94c', alpha=.25, lw=0, zorder=0)
        ax.scatter(v, np.full(len(v), y), s=9, color=c, alpha=.35, lw=0, zorder=2)
        if len(v) > 1:
            ax.errorbar(v.mean(), y, xerr=v.std(ddof=1), color=c, lw=1, capsize=1.8, zorder=3)
        ax.scatter([v.mean()], [y], s=24, color=c, edgecolor='white', lw=.7, zorder=4)
    ax.axhline(2.5, color=RULE, lw=.5, ls=(0, (2, 2)))
    ax.set(xlim=(0, .8), ylim=(-.6, len(ORDER) - .4), xticks=[0, .2, .4, .6, .8])
    ax.set_yticks(range(len(ORDER)), labels=[l for _, l in ORDER][::-1])
    ax.grid(axis='x', color=GRID, lw=.5); ax.set_axisbelow(True)
    ax.tick_params(length=2, pad=2); ax.tick_params(axis='y', length=0, labelsize=6.4, labelcolor=INK)
    ax.set_xlabel('F1 after the last concept', fontsize=6.6, labelpad=1.5)
    ax.set_title(name, fontsize=7.6, weight='bold', loc='left', pad=4)
for ext in ('pdf', 'png'):
    fig.savefig(OUT / f'strategy_f1.{ext}', dpi=400, facecolor='white')
