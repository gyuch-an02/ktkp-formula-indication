#!/usr/bin/env python3
"""Neutral plots for the answers to the presentation feedback of 2026-11-30 (results/feedback_answers.md), drawn from the report tables
of the run (no refit). Task 1, cross-validation, the disease-code level (results/simple_t1) and the IPC level (results/simple_t1_ipc).

    python feedback_plots.py [RESULTS_ROOT] [OUT_DIR]      (defaults: results, results/feedback_plots)

Writes, each as .png and .pdf, 183 mm wide:
  order_effects  Label-AUC increment (the primary measure, DESIGN 7) of each group I, K, H, R, C by the position it is added at (1st ... 5th),
                 the mean over the subsets of the other groups at that position (order_effects.tsv), with the Shapley value (dashed)
  scale          Label-AUC (levels.tsv), nDCG@10 and Recall@10 (cutoff_levels.tsv) of the ten models, with the random and ceiling
                 references (Label-AUC: 0.5, the value of B1, which scores every formula alike, and 1; nDCG and Recall: the rows
                 'random' and 'ceiling' of cutoff_levels.tsv); tick labels +H ... +HRC stand for B3+H ... B3+H+R+C
  cutoffs        nDCG@k increments (B2 - B1, B3 - B2, B3+g - B3, B3+H+R+C - B3) by cutoff k (cutoff_contrasts.tsv)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

LEVELS = (('simple_t1', 'disease code'), ('simple_t1_ipc', 'IPC A61P class'))
GROUPS = 'IKHRC'
OI = dict(I='#009E73', K='#E69F00', H='#56B4E9', R='#CC79A7', C='#0072B2')       # Okabe-Ito, one colour per group
PARTS = ['size 0', 'size 1', 'size 2', 'size 3', 'size 4']                         # the position the group is added at, first to last
MODELS = ['B1', 'B2', 'B3', 'B3+H', 'B3+R', 'B3+C', 'B3+H+R', 'B3+H+C', 'B3+R+C', 'B3+H+R+C']
CON = [('B2 - B1', 'I', 'I (B2 - B1)'), ('B3 - B2', 'K', 'K (B3 - B2)'), ('B3+H - B3', 'H', 'H (B3+H - B3)'),
       ('B3+R - B3', 'R', 'R (B3+R - B3)'), ('B3+C - B3', 'C', 'C (B3+C - B3)'), ('B3+H+R+C - B3', None, 'H+R+C (B3+H+R+C - B3)')]
STYLE = {'font.family': 'Liberation Sans', 'font.size': 6.5, 'axes.titlesize': 7, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
         'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'axes.spines.top': False, 'axes.spines.right': False,
         'pdf.fonttype': 42, 'savefig.dpi': 300}
MM = 1 / 25.4


def save(fig, out, name):
    fig.savefig(out / f'{name}.png')
    fig.savefig(out / f'{name}.pdf')
    plt.close(fig)


def bars(ax, x, r, **kw):
    ax.errorbar(x, r.value, yerr=[r.value - r.lo, r.hi - r.value], ms=2.5, lw=0.7, **kw)


def order_effects(rd, out):
    fig, axes = plt.subplots(2, 5, figsize=(183 * MM, 80 * MM), sharex=True, sharey='row', constrained_layout=True)
    for j, (d, name) in enumerate(LEVELS):
        o = rd(d, 'order_effects.tsv')
        o = o[(o.run == 'cv') & (o.measure == 'label_auc')].set_index(['group', 'part'])
        for gi, g in enumerate(GROUPS):
            ax, r, shap = axes[j, gi], o.loc[g].loc[PARTS], o.loc[(g, 'Shapley'), 'value']
            ax.axhline(0, color='0.6', lw=0.5)
            ax.axhline(shap, color='0.3', lw=0.6, ls='--')
            ax.plot(range(1, 6), r.value, color=OI[g], lw=0.7)
            bars(ax, range(1, 6), r, fmt='o', color=OI[g])
            ax.set_xticks(range(1, 6), ['1st', '2nd', '3rd', '4th', '5th'])
            if j == 0:
                ax.set_title(g)
            if j == 0 and gi == 0:
                ax.text(3, shap, 'Shapley', ha='center', va='bottom', fontsize=6)
        axes[j, 0].set_ylabel(f'{name}\nLabel-AUC increment')
        axes[j, 0].text(-0.45, 1.02, 'ab'[j], transform=axes[j, 0].transAxes, fontsize=8, fontweight='bold', va='bottom')
    fig.supxlabel('position the group is added at', fontsize=6.5)
    save(fig, out, 'order_effects')


def scale(rd, out):
    fig, axes = plt.subplots(3, 2, figsize=(183 * MM, 130 * MM), sharex=True, constrained_layout=True)
    rows = (('label_auc', 'Label-AUC', 'levels.tsv', {'random': 0.5, 'ceiling': 1.0}, (0.45, 1.03)),
            ('ndcg', 'nDCG@10', 'cutoff_levels.tsv', None, (0, 1.03)),
            ('recall', 'Recall@10', 'cutoff_levels.tsv', None, (0, 1.03)))
    for j, (d, name) in enumerate(LEVELS):
        for i, (meas, label, table, refs, ylim) in enumerate(rows):
            ax, t = axes[i, j], rd(d, table)
            r = t[(t.run == 'cv') & (t.measure == meas)].set_index('model')
            bars(ax, range(len(MODELS)), r.loc[MODELS], fmt='o', color='#D55E00')
            for ref, ls in (('random', ':'), ('ceiling', '--')):
                y = refs[ref] if refs else r.loc[ref, 'value']
                ax.axhline(y, color='0.4', lw=0.6, ls=ls)
                ax.text(len(MODELS) - 0.45, y, ref, va='center', ha='left', color='0.3', fontsize=6,
                        bbox=dict(facecolor='white', edgecolor='none', pad=0.5))
            ax.set_ylim(*ylim)
            ax.set_xlim(-0.6, len(MODELS) + 0.9)
            ax.set_xticks(range(len(MODELS)), [m if m in ('B1', 'B2', 'B3') else '+' + m[3:].replace('+', '') for m in MODELS])
            if j == 0:
                ax.set_ylabel(label)
            if i == 0:
                ax.set_title(name)
        axes[0, j].text(-0.16 if j == 0 else -0.08, 1.04, 'ab'[j], transform=axes[0, j].transAxes, fontsize=8, fontweight='bold', va='bottom')
    save(fig, out, 'scale')


def cutoffs(rd, out):
    fig, axes = plt.subplots(1, 2, figsize=(183 * MM, 62 * MM), constrained_layout=True)
    for j, (d, name) in enumerate(LEVELS):
        c = rd(d, 'cutoff_contrasts.tsv')
        c = c[(c.run == 'cv') & c.measure.str.startswith('ndcg')]
        c = c.assign(k=c.measure.str.replace('ndcg', '').replace('', '10').astype(int))
        ks, ax = sorted(c.k.unique()), axes[j]
        for ci, (con, g, lab) in enumerate(CON):
            r = c[c.contrast == con].set_index('k').loc[ks]
            bars(ax, [p + (ci - 2.5) * 0.1 for p in range(len(ks))], r, fmt='o' if g else 's', color=OI[g] if g else '0.3', label=lab)
        ax.axhline(0, color='0.6', lw=0.5)
        ax.set_xticks(range(len(ks)), [f'@{x}' for x in ks])
        ax.set_xlabel('cutoff k')
        ax.set_ylabel('nDCG@k increment')
        ax.set_title(name)
        ax.text(-0.14, 1.03, 'ab'[j], transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom')
    axes[1].legend(frameon=False, fontsize=6, loc='center left', bbox_to_anchor=(1.0, 0.5))
    save(fig, out, 'cutoffs')


def main():
    here = Path(__file__).resolve().parent
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else here / 'results'
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else root / 'feedback_plots'
    out.mkdir(parents=True, exist_ok=True)
    rd = lambda d, f: pd.read_csv(root / d / f, sep='\t')
    with plt.rc_context(STYLE):
        for draw in (order_effects, scale, cutoffs):
            draw(rd, out)
    print('\n'.join(str(out / f'{n}.png') for n in ('order_effects', 'scale', 'cutoffs')))


if __name__ == '__main__':
    main()
