"""Method overview figure (Figure 1) for the NCCF manuscript.

The spectrogram raster and the four evidence traces are the measured example
(GW230601_224134, O4a, seed 1) recovered from the previously published vector
figure by extract_method_example.py. Nothing is simulated or redrawn by hand.
To render from the original arrays instead, pass the path to examples.npz:

    uv run --with matplotlib --with numpy --with pillow \
        python render_method_figure.py [path/to/examples.npz]
"""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Ellipse
from matplotlib.lines import Line2D
from PIL import Image

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE / 'paper/sections'
DATA = PACKAGE / 'results'
OUT = ROOT.parent / 'figures'

INK, MUTED, RULE = '#17263a', '#5d6b7a', '#aab4c0'
PANEL, CARD = '#f3f5f8', '#ffffff'
C = {'energy': '#eb6834', 'replay': '#2a78d6', 'rpc': '#1baf7a'}   # validated, CVD-safe
TINT = {'energy': '#fdece4', 'replay': '#e6f0fb', 'rpc': '#e2f5ee'}
GOLD = '#f2c94c'
SCORE, CUTOFF = 5.22, 3.82          # fused score and validation threshold of the example
FS, WIN = 4096, 205

plt.rcParams.update({
    'font.family': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'mathtext.fontset': 'stixsans', 'font.size': 7, 'text.color': INK,
    'axes.edgecolor': RULE, 'axes.linewidth': .6, 'xtick.color': MUTED,
    'ytick.color': MUTED, 'pdf.fonttype': 42, 'ps.fonttype': 42})

# ---------------------------------------------------------------- data
if len(sys.argv) > 1:                       # original arrays
    with np.load(sys.argv[1], allow_pickle=False) as z:
        spec, ev = z['spectrogram_0'], z['evidence_0']
    tt = (1024 + np.arange(len(ev)) + WIN / 2) / FS - .5
    tr = {k: (tt, ev[:, i]) for i, k in enumerate(C)}
    tr['fused'] = (tt, ev.mean(1))
    lo, hi = np.quantile(spec, [.02, .98])
    rgb = plt.get_cmap('magma')(np.clip((spec[::-1] - lo) / (hi - lo), 0, 1))
else:                                       # arrays recovered from the vector figure
    z = np.load(DATA / 'method_example_traces.npz')
    tr = {k: (z[f't_{k}'], z[f'e_{k}']) for k in ('energy', 'replay', 'rpc', 'fused')}
    rgb = np.asarray(Image.open(DATA / 'method_example_spectrogram.png'))[::-1]
tf, ef = tr['fused']
t_peak = tf[ef.argmax()]
w0, w1 = t_peak - WIN / FS / 2, t_peak + WIN / FS / 2
emax = max(tr[k][1].max() for k in C)

FW, FH = 7.15, 3.42
fig = plt.figure(figsize=(FW, FH))

def card(x, y, w, h, fc=CARD, ec=RULE, lw=.6, r=.012, z=2):
    fig.add_artist(FancyBboxPatch((x, y), w, h, transform=fig.transFigure,
        boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, zorder=z))

def arrow(p, q, color=MUTED, lw=.9, style='-|>', z=3, cs='arc3'):
    fig.add_artist(FancyArrowPatch(p, q, transform=fig.transFigure, arrowstyle=style,
        mutation_scale=7, lw=lw, color=color, zorder=z, connectionstyle=cs,
        shrinkA=0, shrinkB=0))

def line(xs, ys, color=MUTED, lw=.9, z=3, **kw):
    fig.add_artist(Line2D(xs, ys, transform=fig.transFigure, color=color, lw=lw, zorder=z, **kw))

def txt(x, y, s, size=7, color=INK, ha='center', va='center', **kw):
    fig.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, zorder=5, **kw)

def step(x, y, n, label):
    fig.add_artist(Ellipse((x + .011, y), .042 * FH / FW, .042, transform=fig.transFigure,
        fc=INK, ec='none', zorder=5))
    txt(x + .011, y - .001, str(n), 6.3, 'white', weight='bold')
    txt(x + .03, y, label, 7.4, ha='left', weight='bold')

# ---------------------------------------------------------------- geometry
AX0, AXW = .525, .462                # time-aligned stack
SPEC = (.652, .298)                  # bottom, height
ROWS = {'energy': .464, 'replay': .361, 'rpc': .258}
RH = .1
FUSE = (.092, .128)

# background panels
card(.004, .654, .47, .338, fc=PANEL, ec='none', r=.018, z=0)
card(.004, .236, .47, .378, fc=PANEL, ec='none', r=.018, z=0)
card(.004, .022, .47, .188, fc=PANEL, ec='none', r=.018, z=0)

# ---------------------------------------------------------------- 1 detectors -> one image
step(.014, .957, 1, 'Two detectors, one spectrogram')
yH, yL = .868, .758
for y, name in ((yH, 'H1 strain'), (yL, 'L1 strain')):
    card(.016, y - .042, .092, .084, fc=INK, ec='none')
    txt(.062, y, name, 7, 'white', weight='bold')
    arrow((.111, y), (.136, y))
    card(.138, y - .042, .108, .084)
    txt(.192, y + .017, 'Whiten', 6.6)
    txt(.192, y - .019, '+ wavelet transform', 5.6, MUTED)
arrow((.249, yL), (.272, yL))
card(.274, yL - .042, .118, .084, ec=INK, lw=.9)
txt(.333, yL + .017, 'Align to H1', 6.6, weight='bold')
txt(.333, yL - .019, r'delay $\hat d$, sign $\hat\sigma$', 5.8, MUTED)
xs, ys = .432, (yH + yL) / 2
line([.249, xs], [yH, yH]); arrow((xs, yH), (xs, ys + .03))
line([.395, xs], [yL, yL]); arrow((xs, yL), (xs, ys - .03))
card(xs - .018, ys - .03, .036, .06, ec=INK, lw=.9, r=.018)
txt(xs, ys, '+', 9.5, weight='bold')
arrow((xs + .021, ys), (AX0 - .043, ys))
txt(.333, ys + .004, 'complex sum', 5.8, MUTED)
txt(.24, .681, r'log power, then per-frequency scaling  $\rightarrow$  one input $x$ of $64\times4096$',
    5.8, MUTED)
arrow((.116, .652), (.116, .618), color=INK, lw=1.2)
txt(.128, .636, r'$x$', 7, ha='left')

ax = fig.add_axes([AX0, SPEC[0], AXW, SPEC[1]])
ax.imshow(rgb, extent=(-.5, .5, 0, 1), aspect='auto', interpolation='bicubic', origin='lower')
ratio = (400 / 20) ** (1 / 63)
f0, f1 = 20 / np.sqrt(ratio), 400 * np.sqrt(ratio)
pos = lambda f: (np.log(f) - np.log(f0)) / (np.log(f1) - np.log(f0))
ax.set_yticks([pos(f) for f in (20, 50, 100, 200, 400)], labels=['20', '50', '100', '200', '400'])
ax.set_xticks([])
ax.tick_params(labelsize=5.3, length=2, pad=1.5)
for s in ax.spines.values():
    s.set_visible(False)
for x in (-.25, .25):
    ax.axvline(x, color='white', lw=.6, ls=(0, (3, 3)), alpha=.75)
ax.add_patch(Rectangle((w0, .012), w1 - w0, .976, fc='none', ec=GOLD, lw=1.2))
ax.text(-.488, .93, 'GW230601_224134', color='white', fontsize=5.8, va='top', weight='bold')
ax.text(.488, .93, 'measured O4a clip', color='white', fontsize=5.4, va='top', ha='right')
txt(AX0 - .03, SPEC[0] + SPEC[1] + .02, 'Hz', 5.3, MUTED)
txt(AX0 + AXW * (t_peak + .5), SPEC[0] + SPEC[1] + .02, 'strongest 50 ms window', 5.6,
    '#8a6d0b', weight='bold')

# ---------------------------------------------------------------- 2-3 scores and calibration
step(.014, .584, 2, 'Three local scores')
step(.247, .584, 3, 'Noise calibration')
names = {'energy': ('Energy', r'$x^2$'),
         'replay': ('Replay autoencoder', r'$(x-g_{\rm R}(x))^2$'),
         'rpc': ('RPC autoencoder', r'$(x-g_{\rm A}(x))^2$')}
for k, y in ROWS.items():
    yc = y + RH / 2
    card(.016, yc - .04, .2, .08, fc=TINT[k], ec='none')
    fig.add_artist(Rectangle((.016, yc - .04), .0065, .08, transform=fig.transFigure,
        fc=C[k], ec='none', zorder=3))
    txt(.031, yc + .016, names[k][0], 6.6, ha='left', weight='bold')
    txt(.031, yc - .019, names[k][1] + '  per 50 ms window', 5.7, MUTED, ha='left')
    arrow((.219, yc), (.244, yc), color=C[k])
    arrow((.452, yc), (AX0 - .006, yc), color=C[k])
card(.247, .262, .203, .29)
txt(.3485, .517, 'How rare is this score', 6.2)
txt(.3485, .487, 'among noise-only clips?', 6.2)
bx, bw, by, bh = .262, .173, .404, .042
fig.add_artist(Rectangle((bx, by), bw / 2 - .002, bh, transform=fig.transFigure, fc=INK, ec='none', zorder=4))
fig.add_artist(Rectangle((bx + bw / 2 + .002, by), bw / 2 - .002, bh, transform=fig.transFigure,
    fc='#8d9aab', ec='none', zorder=4))
txt(bx + bw / 4, by + bh / 2, 'current noise', 5.4, 'white', weight='bold')
txt(bx + 3 * bw / 4, by + bh / 2, 'past noise', 5.4, 'white', weight='bold')
txt(.3485, .373, 'equal weights', 5.3, MUTED)
txt(.3485, .308, r'evidence  $e_k(\ell)=-\log\,\tilde p_k(\ell)$', 6.6)

# evidence rows share the spectrogram time axis
band = dict(fc=GOLD, ec='none', alpha=.3, zorder=0)
for k, y in ROWS.items():
    a = fig.add_axes([AX0, y, AXW, RH])
    t, e = tr[k]
    a.fill_between(t, 0, e, color=C[k], alpha=.22, lw=0)
    a.plot(t, e, color=C[k], lw=1.1, solid_joinstyle='round')
    a.axvspan(w0, w1, **band)
    for x0, x1 in ((-.5, -.25), (.25, .5)):
        a.axvspan(x0, x1, fc='#eef1f4', ec='none', zorder=0)
    a.set(xlim=(-.5, .5), ylim=(0, emax * 1.14))
    a.set_xticks([]); a.set_yticks([])
    for s in ('top', 'right', 'left'):
        a.spines[s].set_visible(False)
    a.text(-.488, emax * 1.0, r'$e_{\rm %s}(\ell)$' % {'energy': 'E', 'replay': 'R', 'rpc': 'A'}[k],
           fontsize=6.6, va='top', color=INK)
    if k == 'energy':
        a.text(.375, emax * .5, 'not scored', fontsize=5.2, color='#8d9aab', ha='center', va='center')

# ---------------------------------------------------------------- 4 fusion and decision
step(.014, .178, 4, 'Temporally aligned fusion')
txt(.031, .124, 'Average the three evidences in each window,', 6.2, ha='left')
txt(.031, .092, 'then keep the strongest window.', 6.2, ha='left')
card(.3, .04, .15, .152)
txt(.375, .116, r'$S=\max_\ell\ \frac{1}{3}\,\sum_k e_k(\ell)$', 7.2)
txt(.031, .05, r'Flag the clip if $S>\tau$.', 6.2, ha='left')
arrow((.452, FUSE[0] + FUSE[1] / 2), (AX0 - .006, FUSE[0] + FUSE[1] / 2), color=INK)

a = fig.add_axes([AX0, FUSE[0], AXW, FUSE[1]])
a.fill_between(tf, 0, ef, color=INK, alpha=.12, lw=0)
a.plot(tf, ef, color=INK, lw=1.3)
a.axvspan(w0, w1, **band)
for x0, x1 in ((-.5, -.25), (.25, .5)):
    a.axvspan(x0, x1, fc='#eef1f4', ec='none', zorder=0)
a.axhline(CUTOFF, color=INK, lw=.7, ls=(0, (4, 2.5)))
a.text(-.488, CUTOFF - .3, r'threshold $\tau=%.2f$' % CUTOFF, fontsize=5.6, ha='left', va='top', color=INK)
a.scatter([t_peak], [ef.max()], s=17, color=INK, zorder=5, edgecolor='white', lw=.7)
a.text(t_peak + .022, 6.15, r'$S=%.2f$' % SCORE, fontsize=6.6, va='center', weight='bold')
a.text(-.488, 6.75, 'fused evidence', fontsize=6, va='top', color=INK)
a.text(.375, 4.9, r'$S>\tau$', fontsize=7.4, ha='center', va='center')
a.add_patch(FancyBboxPatch((.264, 1.2), .222, 1.8, boxstyle='round,pad=0,rounding_size=.02',
    fc=INK, ec='none', zorder=4, mutation_aspect=18))
a.text(.375, 2.1, 'candidate flagged', fontsize=5.3, color='white', weight='bold', ha='center',
       va='center', zorder=5)
a.set(xlim=(-.5, .5), ylim=(0, 7.1))
a.set_yticks([])
a.set_xticks([-.5, -.25, 0, .25, .5], labels=['−0.5', '−0.25', '0', '0.25', '0.5'])
a.tick_params(labelsize=5.3, length=2, pad=1.5)
a.set_xlabel('Time from clip center (s)', fontsize=5.8, labelpad=1.5, color=MUTED)
for s in ('top', 'right', 'left'):
    a.spines[s].set_visible(False)

OUT.mkdir(exist_ok=True)
for ext in ('pdf', 'png'):
    fig.savefig(OUT / f'nccf_method_overview.{ext}', dpi=400, facecolor='white')
