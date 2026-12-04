#!/usr/bin/env python3
"""Main results figure for report_1204.tex: Label-AUC ladder (CV & test) and Q2 paired contrasts over B3
with herb-vector permutation p-values across all three settings (2026-12-02 IPW binary run).

Writes manuscript/figures/fig_main_1204.{pdf,png} (183 mm wide, matching feedback_plots.py style).
"""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'experiments' / 'ktkp_rules' / 'results'
OUT = Path(__file__).resolve().parent

MM = 1 / 25.4
OI = dict(I='#009E73', K='#E69F00', H='#56B4E9', R='#CC79A7', C='#0072B2', ALL='#222222', BASE='#666666')
STYLE = {
    'font.family': 'Liberation Sans',
    'font.size': 6.5,
    'axes.titlesize': 7.2,
    'xtick.labelsize': 6.0,
    'ytick.labelsize': 6.0,
    'axes.linewidth': 0.5,
    'xtick.major.width': 0.5,
    'ytick.major.width': 0.5,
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
    ('B1', 'B1', OI['BASE']),
    ('B2', 'B2', OI['I']),
    ('B3', 'B3', OI['K']),
    ('B3+H', '+H', OI['H']),
    ('B3+R', '+R', OI['R']),
    ('B3+C', '+C', OI['C']),
    ('B3+H+R+C', '+HRC', OI['ALL']),
]

CONTRASTS = [
    ('B3+H - B3', 'H', '+H vs B3', OI['H']),
    ('B3+R - B3', 'R', '+R vs B3', OI['R']),
    ('B3+C - B3', 'C', '+C vs B3', OI['C']),
    ('B3+H+R+C - B3', None, '+HRC vs B3', OI['ALL']),
]


def load_tsv(folder, name):
    with open(RES / folder / name, 'r', encoding='utf-8') as f:
        lines = [ln for ln in f if not ln.startswith('#')]
    return list(csv.DictReader(lines, delimiter='\t'))


def main():
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            2, 3,
            figsize=(183 * MM, 102 * MM),
            gridspec_kw={'height_ratios': [1.12, 1.0], 'hspace': 0.34, 'wspace': 0.16},
        )

        # Row 0: Model ladder levels (Label-AUC, CV filled vs Test open)
        for col, (folder, title) in enumerate(SETTINGS):
            ax = axes[0, col]
            lev = {
                (r['run'], r['model']): {k: float(r[k]) for k in ('value', 'lo', 'hi')}
                for r in load_tsv(folder, 'levels.tsv')
                if r['measure'] == 'label_auc'
            }

            ax.axhline(0.5, color='0.65', lw=0.6, ls=':', zorder=0)
            ax.axvline(2.5, color='0.85', lw=0.5, ls='--', zorder=0)

            xs = list(range(len(LADDER)))
            for i, (m, _, color) in enumerate(LADDER):
                # CV (filled)
                r_cv = lev[('cv', m)]
                ax.errorbar(
                    i - 0.14, r_cv['value'],
                    yerr=[[r_cv['value'] - r_cv['lo']], [r_cv['hi'] - r_cv['value']]],
                    fmt='o', ms=3.2, lw=0.85, color=color, mfc=color, mec=color,
                    capsize=1.3, elinewidth=0.85, zorder=3,
                )
                # Test (open)
                r_te = lev[('test', m)]
                ax.errorbar(
                    i + 0.14, r_te['value'],
                    yerr=[[r_te['value'] - r_te['lo']], [r_te['hi'] - r_te['value']]],
                    fmt='o', ms=3.2, lw=0.85, color=color, mfc='white', mec=color, mew=0.9,
                    capsize=1.3, elinewidth=0.85, zorder=4,
                )

            ax.set_ylim(0.475, 0.755)
            ax.set_xlim(-0.55, len(LADDER) - 0.45)
            ax.set_xticks(xs, [lbl for _, lbl, _ in LADDER])
            ax.set_yticks([0.50, 0.55, 0.60, 0.65, 0.70, 0.75])
            if col > 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel('Label-AUC (primary)')
            ax.set_title(title, pad=6, fontweight='bold')
            ax.text(-0.14 if col == 0 else -0.06, 1.04, 'abc'[col], transform=ax.transAxes,
                    fontsize=8, fontweight='bold', va='bottom')
            ax.text(-0.42, 0.491, 'B1 = 0.50', fontsize=5.2, color='0.45', va='top', ha='left')

        # Row 1: Q2 paired contrasts over B3 (ΔLabel-AUC) + permutation p-value annotations
        for col, (folder, _) in enumerate(SETTINGS):
            ax = axes[1, col]
            con = {
                (r['run'], r['contrast']): {k: float(r[k]) for k in ('value', 'lo', 'hi')}
                for r in load_tsv(folder, 'contrasts.tsv')
                if r['measure'] == 'label_auc'
            }
            perm = {
                r['group']: r
                for r in load_tsv(folder, 'permutation.tsv')
                if r['measure'] == 'Label-AUC'
            }

            ax.axvline(0.0, color='0.55', lw=0.65, ls='-', zorder=0)

            ys = list(range(len(CONTRASTS)))[::-1]  # top to bottom: +H, +R, +C, +HRC
            max_hi = 0.0
            min_lo = 0.0
            for idx, (cname, grp, _, color) in enumerate(CONTRASTS):
                y = ys[idx]
                r_cv = con[('cv', cname)]
                r_te = con[('test', cname)]
                max_hi = max(max_hi, r_cv['hi'], r_te['hi'])
                min_lo = min(min_lo, r_cv['lo'], r_te['lo'])

                ax.errorbar(
                    r_cv['value'], y + 0.14,
                    xerr=[[r_cv['value'] - r_cv['lo']], [r_cv['hi'] - r_cv['value']]],
                    fmt='o', ms=3.2, lw=0.85, color=color, mfc=color, mec=color,
                    capsize=1.3, elinewidth=0.85, zorder=3,
                )
                ax.errorbar(
                    r_te['value'], y - 0.14,
                    xerr=[[r_te['value'] - r_te['lo']], [r_te['hi'] - r_te['value']]],
                    fmt='o', ms=3.2, lw=0.85, color=color, mfc='white', mec=color, mew=0.9,
                    capsize=1.3, elinewidth=0.85, zorder=4,
                )

            # Set clean per-column x limits with right room for aligned permutation p-value column
            if col < 2:
                x_left, x_data_right = -0.018, 0.062
                ticks = [0.00, 0.02, 0.04, 0.06]
            else:
                x_left, x_data_right = -0.020, 0.084
                ticks = [0.00, 0.02, 0.04, 0.06, 0.08]
            span = x_data_right - x_left
            x_right = x_data_right + 0.56 * span
            ax.set_xlim(x_left, x_right)
            ax.set_xticks(ticks, [f'{t:.2f}' for t in ticks])
            ax.set_ylim(-0.55, len(CONTRASTS) - 0.15)

            p_x = x_data_right + 0.04 * span
            ax.text(p_x, len(CONTRASTS) - 0.32, 'Perm. p', va='bottom', ha='left',
                    fontsize=5.4, fontweight='bold', color='0.35')

            for idx, (cname, grp, _, color) in enumerate(CONTRASTS):
                y = ys[idx]
                if grp is None:
                    continue
                pr = perm[grp]
                if pr['status'] == 'reported':
                    pv = float(pr['p'])
                    if folder == 'simple_t1_ipc' and grp == 'C':
                        txt = f'p = {pv:.2f} (null)'
                        tcol = '#8B2635'
                    elif folder == 'simple_t2' and grp == 'C':
                        txt = f'p = {pv:.2f} (CI ≤ 0)'
                        tcol = '0.45'
                    else:
                        txt = f'p = {pv:.2f}'
                        tcol = '0.2'
                else:
                    txt = 'not run'
                    tcol = '0.45'
                ax.text(p_x, y, txt, va='center', ha='left', fontsize=5.5, color=tcol)

            ax.set_yticks(ys, [lbl for _, _, lbl, _ in CONTRASTS])
            if col > 0:
                ax.set_yticklabels([])
            ax.set_xlabel(r'$\Delta$Label-AUC over B3')
            ax.text(-0.14 if col == 0 else -0.06, 1.04, 'def'[col], transform=ax.transAxes,
                    fontsize=8, fontweight='bold', va='bottom')
            ax.grid(axis='y', color='0.93', lw=0.4, zorder=0)

        # Shared legend at top center
        handles = [
            Line2D([0], [0], marker='o', color='#222222', mfc='#222222', mec='#222222', ms=3.5, lw=0.9, label='Cross-validation (3 seeds × 5 folds, 95% CI)'),
            Line2D([0], [0], marker='o', color='#222222', mfc='white', mec='#222222', mew=0.9, ms=3.5, lw=0.9, label='Held-out test (3 seeds, 95% CI)'),
        ]
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.52, 0.995),
                   ncol=2, frameon=False, fontsize=6.3, handletextpad=0.5, columnspacing=1.8)
        fig.subplots_adjust(left=0.095, right=0.985, top=0.885, bottom=0.105)

        fig.savefig(OUT / 'fig_main_1204.pdf')
        fig.savefig(OUT / 'fig_main_1204.png')
        plt.close(fig)
        print('Wrote', OUT / 'fig_main_1204.pdf')


if __name__ == '__main__':
    main()
