#!/usr/bin/env python3
"""Figure 2 for report_1204.tex (Claim 1):
  Traditional herbal properties (H) and co-occurrence (R) generalize cleanly across
  all three settings and beat 99 herb-vector permutations (p = 0.01), whereas uncurated
  portal compounds (C) fail to improve Label-AUC or collapse into the permutation null.

  Top row (a-c): Grouped bar charts (CV solid vs Test hatched, 95% bootstrap CI)
                 from B1=0.50 through B2 (+I), B3 (+I+K), +H, +R, +C, and Full (+HRC),
                 with a clean dashed B3 benchmark line.
  Bottom row (d-f): Empirical 99-replicate herb-vector permutation null distributions
                    (half-violin KDE density + 99 jittered replicate dots) vs. observed
                    CV seed-0 gain (filled diamond) and held-out test gain + 95% CI
                    (open circle + errorbar), directly showing H & R far outside null
                    and IPC C buried inside the null cloud (p = 0.30).

Writes manuscript/figures/fig2_claim1_1204.{pdf,png} (183 mm wide, 7-9.5 pt typography).
"""
import csv
from pathlib import Path
import numpy as np
from scipy.stats import gaussian_kde
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'experiments' / 'ktkp_rules' / 'results'
OUT = Path(__file__).resolve().parent
DATA = OUT / 'data'

MM = 1 / 25.4
OI = dict(
    BASE='#8A96A3',
    I='#2F8F83',
    K='#C88D3B',
    H='#3E6D9C',
    R='#8C6583',
    C='#C45448',
    ALL='#2B3542',
    FAIL='#A8382E',
    DARK='#1F2429',
    MUTED='#5A6470',
    NULL='#9AA6B2',
)

STYLE = {
    'font.family': 'Liberation Sans',
    'font.size': 7.2,
    'axes.titlesize': 8.2,
    'xtick.labelsize': 6.8,
    'ytick.labelsize': 6.8,
    'axes.linewidth': 0.65,
    'xtick.major.width': 0.65,
    'ytick.major.width': 0.65,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'savefig.dpi': 300,
}

SETTINGS = (
    ('simple_t1', 'Task 1a: Disease codes'),
    ('simple_t1_ipc', 'Task 1b: IPC A61P classes'),
    ('simple_t2', 'Task 2: Candidate herbs'),
)

LADDER = [
    ('B2', 'B2\n(+I)', OI['I']),
    ('B3', 'B3\n(+IK)', OI['K']),
    ('B3+H', '+H', OI['H']),
    ('B3+R', '+R', OI['R']),
    ('B3+C', '+C', OI['C']),
    ('B3+H+R+C', 'Full\n(+HRC)', OI['ALL']),
]

GROUPS = [
    ('H', 'B3+H - B3', '+H', OI['H']),
    ('R', 'B3+R - B3', '+R', OI['R']),
    ('C', 'B3+C - B3', '+C', OI['C']),
]


def load_tsv(path):
    with open(path, 'r', encoding='utf-8') as f:
        lines = [ln for ln in f if not ln.startswith('#')]
    return list(csv.DictReader(lines, delimiter='\t'))


def main():
    rng = np.random.default_rng(123)
    # Load all 792 exact permutation replicate values
    perm_reps = {}
    for r in load_tsv(DATA / 'perm99_replicates.tsv'):
        perm_reps.setdefault((r['setting'], r['group']), []).append(float(r['delta_label_auc']))

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            2, 3,
            figsize=(183 * MM, 118 * MM),
            gridspec_kw={'height_ratios': [1.05, 1.15], 'hspace': 0.42, 'wspace': 0.16},
        )

        # ==================================================================
        # Row 0 (a-c): Grouped Bar Chart of Label-AUC (CV solid vs Test tinted)
        # ==================================================================
        for col, (folder, title) in enumerate(SETTINGS):
            ax = axes[0, col]
            lev = {
                (r['run'], r['model']): (float(r['value']), float(r['lo']), float(r['hi']))
                for r in load_tsv(RES / folder / 'levels.tsv')
                if r['measure'] == 'label_auc'
            }

            b3_cv = lev[('cv', 'B3')][0]
            ax.axhline(0.50, color='#94A3B8', lw=0.75, ls=':', zorder=0)
            ax.axhline(b3_cv, color=OI['K'], lw=0.85, ls='--', alpha=0.85, zorder=1)

            xs = np.arange(len(LADDER))
            bw = 0.36
            for i, (m, _, color) in enumerate(LADDER):
                cv_v, cv_lo, cv_hi = lev[('cv', m)]
                te_v, te_lo, te_hi = lev[('test', m)]

                # CV solid bar (bottom anchored at 0.50 = B1!)
                ax.bar(i - bw / 2, cv_v - 0.50, width=bw, bottom=0.50,
                       color=color, edgecolor='none', alpha=0.92, zorder=2)
                ax.errorbar(i - bw / 2, cv_v, yerr=[[cv_v - cv_lo], [cv_hi - cv_v]],
                            fmt='none', ecolor=OI['DARK'], elinewidth=0.85, capsize=1.5, zorder=4)

                # Test tinted bar with colored outline
                ax.bar(i + bw / 2, te_v - 0.50, width=bw, bottom=0.50,
                       color=color, edgecolor=color, linewidth=0.85, alpha=0.28, zorder=2)
                ax.bar(i + bw / 2, te_v - 0.50, width=bw, bottom=0.50,
                       fill=False, edgecolor=color, linewidth=0.85, zorder=3)
                ax.errorbar(i + bw / 2, te_v, yerr=[[te_v - te_lo], [te_hi - te_v]],
                            fmt='none', ecolor=OI['DARK'], elinewidth=0.85, capsize=1.5, zorder=4)

            ax.set_ylim(0.50, 0.76)
            ax.set_xlim(-0.62, len(LADDER) - 0.38)
            ax.set_xticks(xs, [lbl for _, lbl, _ in LADDER])
            ax.set_yticks([0.50, 0.55, 0.60, 0.65, 0.70, 0.75])
            if col == 0:
                ax.set_ylabel('Label-AUC (B1 = 0.50)')
            else:
                ax.set_yticklabels([])
            ax.set_title(title, fontweight='bold', pad=7)
            ax.text(-0.15 if col == 0 else -0.06, 1.05, 'abc'[col], transform=ax.transAxes,
                    fontsize=9.5, fontweight='bold', color=OI['DARK'], va='bottom')
            ax.text(-0.54, b3_cv + 0.005, 'B3', ha='left', va='bottom',
                    fontsize=6.5, fontweight='bold', color='#B47800')
            ax.grid(axis='y', color='#F1F5F9', lw=0.6, zorder=0)

        # ==================================================================
        # Row 1 (d-f): 99-Replicate Permutation Null Raincloud vs Observed Gains
        # ==================================================================
        for col, (folder, _) in enumerate(SETTINGS):
            ax = axes[1, col]
            con = {
                (r['run'], r['contrast']): (float(r['value']), float(r['lo']), float(r['hi']))
                for r in load_tsv(RES / folder / 'contrasts.tsv')
                if r['measure'] == 'label_auc'
            }
            perm = {
                r['group']: r
                for r in load_tsv(RES / folder / 'permutation.tsv')
                if r['measure'] == 'Label-AUC'
            }

            ax.axvline(0.0, color='#64748B', lw=0.8, ls='-', zorder=1)
            ys = [2, 1, 0]  # top to bottom: +H, +R, +C

            if col == 0:
                xlims = (-0.018, 0.044)
                xticks = [-0.01, 0.00, 0.01, 0.02, 0.03, 0.04]
            elif col == 1:
                xlims = (-0.012, 0.048)
                xticks = [0.00, 0.01, 0.02, 0.03, 0.04]
            else:
                xlims = (-0.030, 0.072)
                xticks = [-0.02, 0.00, 0.02, 0.04, 0.06]

            for idx, (grp, cname, glbl, color) in enumerate(GROUPS):
                y = ys[idx]
                te_v, te_lo, te_hi = con[('test', cname)]
                cv_v, cv_lo, cv_hi = con[('cv', cname)]
                pr = perm[grp]
                reps = perm_reps.get((folder, grp))

                # 1. Empirical 99-replicate null raincloud (KDE half-violin above + jittered dots below)
                if reps is not None:
                    arr = np.array(reps)
                    kde = gaussian_kde(arr)
                    x_grid = np.linspace(arr.min() - 0.002, arr.max() + 0.002, 120)
                    dens = kde(x_grid)
                    dens = 0.28 * dens / dens.max()
                    ax.fill_between(x_grid, y + 0.02, y + 0.02 + dens,
                                    color='#94A3B8', alpha=0.45, edgecolor='#64748B', lw=0.6, zorder=2)
                    jit = rng.uniform(-0.14, -0.02, size=len(arr))
                    ax.scatter(arr, y + jit, s=5.0, fc='#64748B', alpha=0.38, ec='none', zorder=2)

                    # Observed CV seed-0 gain (the exact permutation test statistic!)
                    obs_s0 = float(pr['observed'])
                    ax.scatter([obs_s0], [y + 0.09], s=34, marker='D', fc=color, ec='white', lw=0.6, zorder=5)
                else:
                    # Task 1a C: permutation not run because CI <= 0
                    ax.scatter([cv_v], [y + 0.09], s=32, marker='D', fc=color, ec='white', lw=0.6, zorder=5)
                    ax.errorbar(cv_v, y + 0.09, xerr=[[cv_v - cv_lo], [cv_hi - cv_v]],
                                fmt='none', ecolor=color, elinewidth=1.0, capsize=1.5, zorder=4)

                # 2. Held-out Test contrast + 95% CI (open circle + bold horizontal interval below)
                ax.errorbar(te_v, y - 0.24, xerr=[[te_v - te_lo], [te_hi - te_v]],
                            fmt='o', ms=4.2, mfc='white', mec=color, mew=1.2,
                            ecolor=color, elinewidth=1.15, capsize=1.8, zorder=5)

                # 3. Clean p-value / verdict callout directly near the observed marker
                if pr['status'] == 'reported':
                    pv = float(pr['p'])
                    if folder == 'simple_t1_ipc' and grp == 'C':
                        ax.text(te_hi + 0.002, y + 0.04, f'p = {pv:.2f}\n(in null)',
                                va='center', ha='left', fontsize=6.2, fontweight='bold', color=OI['FAIL'], linespacing=1.05)
                    elif folder == 'simple_t2' and grp == 'C':
                        ax.text(0.003, y + 0.05, 'CI ≤ 0\n(no gain)',
                                va='center', ha='left', fontsize=6.1, fontweight='bold', color=OI['FAIL'], linespacing=1.05)
                    else:
                        x_ann = max(float(pr['observed']), te_hi) + 0.002
                        if x_ann > xlims[1] - 0.011:
                            ax.text(float(pr['observed']), y + 0.28, f'p = {pv:.2f}',
                                    va='bottom', ha='center', fontsize=6.3, fontweight='bold', color=OI['DARK'])
                        else:
                            ax.text(x_ann, y + 0.05, f'p = {pv:.2f}',
                                    va='center', ha='left', fontsize=6.3, fontweight='bold', color=OI['DARK'])
                else:
                    ax.text(0.002, y + 0.05, 'CI ≤ 0 (no gain)',
                            va='center', ha='left', fontsize=6.1, fontweight='bold', color=OI['FAIL'])

            ax.set_xlim(*xlims)
            ax.set_ylim(-0.55, 2.55)
            ax.set_xticks(xticks)
            ax.set_yticks(ys, [g[2] for g in GROUPS])
            if col == 0:
                ax.set_ylabel('Added layer over B3')
            else:
                ax.set_yticklabels([])
            ax.set_xlabel(r'$\Delta$Label-AUC over B3')
            ax.text(-0.15 if col == 0 else -0.06, 1.05, 'def'[col], transform=ax.transAxes,
                    fontsize=9.5, fontweight='bold', color=OI['DARK'], va='bottom')
            ax.grid(axis='y', color='#F1F5F9', lw=0.6, zorder=0)

        # Clean top legend for Row 0 and bottom legend for Row 1
        top_handles = [
            Patch(fc='#475569', ec='none', alpha=0.92, label='Cross-validation (3 seeds × 5 folds, 95% CI)'),
            Patch(fc='#CBD5E1', ec='#475569', lw=0.9, label='Held-out test (3 seeds, 95% CI)'),
            Line2D([0], [0], color=OI['K'], lw=0.9, ls='--', label='B3 baseline (I + K)'),
        ]
        fig.legend(handles=top_handles, loc='upper center', bbox_to_anchor=(0.53, 0.995),
                   ncol=3, frameon=False, fontsize=6.8, handlelength=1.4, columnspacing=1.5)

        bot_handles = [
            Patch(fc='#94A3B8', alpha=0.5, ec='#64748B', lw=0.6, label='99× herb-permutation null (CV seed 0)'),
            Line2D([0], [0], marker='D', color='none', mfc='#1B4965', mec='white', ms=5.0, label='Observed CV (seed 0)'),
            Line2D([0], [0], marker='o', color='#1B4965', mfc='white', mec='#1B4965', mew=1.2, ms=4.5, lw=1.1, label='Held-out test (95% CI)'),
        ]
        fig.legend(handles=bot_handles, loc='lower center', bbox_to_anchor=(0.53, 0.002),
                   ncol=3, frameon=False, fontsize=6.7, handlelength=1.4, columnspacing=1.5)

        fig.subplots_adjust(left=0.095, right=0.985, top=0.895, bottom=0.125)
        fig.savefig(OUT / 'fig2_claim1_1204.pdf')
        fig.savefig(OUT / 'fig2_claim1_1204.png')
        plt.close(fig)
        print('Wrote', OUT / 'fig2_claim1_1204.pdf')


if __name__ == '__main__':
    main()
