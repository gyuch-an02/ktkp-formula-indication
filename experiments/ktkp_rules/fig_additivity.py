"""Figure for the simplified README 13 design: core comparison over the pair weight, power, and replication.
Reads results/additivity/{core_cv_curve_*, core_test_curve_*, power, replication_terms, replication_summary}.tsv.
Writes results/additivity/fig_additivity.pdf and .png (183 mm wide)."""
import glob
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

OUT = 'results/additivity'; ORANGE, BLUE, GREY, DARK = '#E69F00', '#0072B2', '#999999', '#555555'
mpl.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 6.5, 'axes.titlesize': 6.5, 'axes.labelsize': 6.5,
                     'xtick.labelsize': 6, 'ytick.labelsize': 6, 'legend.fontsize': 6, 'legend.frameon': False,
                     'axes.linewidth': 0.5, 'lines.linewidth': 0.8, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42})
fig, axs = plt.subplots(2, 3, figsize=(183 / 25.4, 110 / 25.4), constrained_layout=True)
letter = lambda ax, s: ax.text(-0.2, 1.04, s, transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom')
N_TRAIN = 14790

# a: change in held-out log-loss when the pair columns get weight s (0 = additive model)
ax = axs[0, 0]; letter(ax, 'a')
cv = pd.concat([pd.read_csv(f, sep='\t') for f in sorted(glob.glob(f'{OUT}/core_cv_curve_m5_l5_s[0-9].tsv'))])
scales = sorted(cv.pair_scale.unique()); xpos = {s: i for i, s in enumerate(scales)}
for sd, g in cv.groupby('seed'):
    ax.plot([xpos[s] for s in g.pair_scale], g.cv_logloss_change / N_TRAIN, color=ORANGE, lw=0.8, marker='o', ms=2,
            label='train CV' if sd == cv.seed.min() else None)
tc = glob.glob(f'{OUT}/core_test_curve_m5_l5_s0.tsv')
if tc:
    t = pd.read_csv(tc[0], sep='\t'); t = t[t.metric == 'log-likelihood per formula']
    x = [0] + [xpos[s] for s in t.pair_scale]; y = [0] + list(-t['diff']); lo = [0] + list(-t.hi); hi = [0] + list(-t.lo)
    ax.errorbar(x, y, yerr=[np.array(y) - lo, np.array(hi) - y], color=BLUE, lw=0.8, marker='o', ms=2, capsize=1.2, elinewidth=0.5, label='test')
ax.axhline(0, color=GREY, lw=0.5, zorder=0)
ax.set_xticks(range(len(scales))); ax.set_xticklabels(['0', '1/16', '1/8', '1/4', '1/2', '1', '2', '4'][:len(scales)])
ax.set_xlabel('pair-term weight'); ax.set_ylabel('Δ log-loss per formula (B − A)'); ax.legend(loc='upper left')

# b, c: power over planted odds ratios
P = pd.read_csv(f'{OUT}/power.tsv', sep='\t')
mk = {0.03: 'o', 0.1: 's', 0.3: '^'}
for ax, l, col, (metric, ylab) in ((axs[0, 1], 'b', ORANGE, ('log-likelihood per formula', 'CV gives pair terms weight')),
                                   (axs[0, 2], 'c', BLUE, ('log-likelihood per formula', 'detected on test (log-lik.)'))):
    letter(ax, l)
    g0 = P[P.metric == metric]
    for sh, g in g0.groupby('share_of_terms'):
        g = g.sort_values('OR')
        if l == 'b':
            y, lo, hi = g.cv_gives_pairs_weight, g.cv_weight_lo, g.cv_weight_hi
        else:
            y, lo, hi = g.detection_rate, g.detection_lo, g.detection_hi
        ax.errorbar(g.OR, y, yerr=[y - lo, hi - y], color=col, marker=mk[sh], ms=2.5, lw=0.8, capsize=1.2, elinewidth=0.5,
                    label=f'{sh * 100:.0f} % of terms')
    ax.set_xscale('log'); ax.set_xticks([1.5, 2, 3, 5]); ax.set_xticklabels(['1.5', '2', '3', '5']); ax.minorticks_off()
    ax.set_ylim(-0.03, 1.03); ax.set_xlabel('planted odds ratio'); ax.set_ylabel(ylab); ax.legend(loc='lower right')

# d: relationships estimable in test lineages
ax = axs[1, 0]; letter(ax, 'd')
S = pd.read_csv(f'{OUT}/replication_summary.tsv', sep='\t')
est = S[S.stat == 'terms estimable in test lineages'].sort_values('m_test')
lab = ['train'] + [f'≥ {int(m)}' for m in est.m_test]; val = [6578] + list(est.value.astype(int))
ax.bar(range(len(val)), val, color=[ORANGE] + [BLUE] * len(est), width=0.6)
for i, v in enumerate(val):
    ax.text(i, v * 1.15, f'{v:,}', ha='center', va='bottom', fontsize=5.5)
ax.set_yscale('log'); ax.set_ylim(10, 30000); ax.set_xticks(range(len(val))); ax.set_xticklabels(lab)
ax.set_xlabel('lineages and expected positives per group (test)'); ax.set_ylabel('pair–indication terms')

# e: train vs test interaction estimates
ax = axs[1, 1]; letter(ax, 'e')
T = pd.read_csv(f'{OUT}/replication_terms.tsv', sep='\t'); e3 = T[T.estimable_test_m3]; e5 = e3[e3.estimable_test_m5]
ax.scatter(e3.beta_train, e3.beta_test, s=3, color=GREY, lw=0, label=f'≥ 3 (n = {len(e3)})')
ax.scatter(e5.beta_train, e5.beta_test, s=6, color=BLUE, lw=0, label=f'≥ 5 (n = {len(e5)})')
lim = [min(e3.beta_train.min(), e3.beta_test.min()) - 0.3, max(e3.beta_train.max(), e3.beta_test.max()) + 0.3]
ax.plot(lim, lim, color=DARK, lw=0.5, ls='--', zorder=0); ax.axhline(0, color=GREY, lw=0.5, zorder=0); ax.axvline(0, color=GREY, lw=0.5, zorder=0)
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect('equal', adjustable='box')
ax.set_xlabel('interaction, train lineages'); ax.set_ylabel('interaction, test lineages'); ax.legend(loc='upper left', handletextpad=0.2)

# f: pooled relative pair excess, claimed by train fits vs observed in test
ax = axs[1, 2]; letter(ax, 'f')
pool = S[S.stat.str.contains('relative pair excess')].reset_index(drop=True)
for i, r in pool.iterrows():
    ax.plot(i - 0.12, r.claimed, 'D', color=ORANGE, ms=3, label='train fit' if i == 0 else None)
    ax.errorbar(i + 0.12, r.value, yerr=[[r.value - r.lo], [r.hi - r.value]], fmt='o', color=BLUE, ms=3, capsize=1.5, elinewidth=0.6,
                label='test observed' if i == 0 else None)
ax.axhline(1, color=GREY, lw=0.5, zorder=0); ax.set_xlim(-0.6, len(pool) - 0.4); ax.set_xticks(range(len(pool)))
ax.set_xticklabels(['all terms', 'top quarter'][:len(pool)]); ax.set_ylabel('relative pair excess'); ax.set_yscale('log')
ax.set_yticks([0.8, 1, 1.5, 2, 3]); ax.set_yticklabels(['0.8', '1', '1.5', '2', '3']); ax.minorticks_off(); ax.legend(loc='upper left')
fig.savefig(f'{OUT}/fig_additivity.pdf'); fig.savefig(f'{OUT}/fig_additivity.png', dpi=300)
print('written')
