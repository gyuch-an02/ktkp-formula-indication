#!/usr/bin/env python3
"""Figure 3 for report_1204.tex (Claim 2):
  Insertion-order redundancy of portal compounds (C) and resolution reversal of monograph
  listed indications (I) across all 2^5 = 32 subsets of {I, K, H, R, C} (Task 1 CV).

  (a) Atomic disease codes: ΔLabel-AUC by insertion position (1st -> 5th) with 95% CI ribbons.
      Label-free H tracks composition K identically; C drops from +0.096 (1st) to 0.000 (5th).
  (b) WIPO IPC A61P therapeutic classes: I jumps to the top across every position while C
      still collapses to zero by position 3-5.
  (c) Shapley value slopegraph (Disease codes -> IPC A61P): I quadruples (+0.012 -> +0.050,
      #5 -> #1) when synonymous disease codes are aggregated into therapeutic classes.

Writes manuscript/figures/fig3_claim2_1204.{pdf,png} (183 mm wide, 7-9.5 pt typography).
"""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'experiments' / 'ktkp_rules' / 'results'
OUT = Path(__file__).resolve().parent

MM = 1 / 25.4
OI = dict(
    I='#2F8F83',
    K='#C88D3B',
    H='#3E6D9C',
    R='#8C6583',
    C='#C45448',
    DARK='#1F2429',
    MUTED='#5A6470',
)

STYLE = {
    'font.family': 'Liberation Sans',
    'font.size': 7.2,
    'axes.titlesize': 8.1,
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

GROUPS = [
    ('I', 'I (Listed)', OI['I'], 'o'),
    ('K', 'K (Comp.)', OI['K'], 's'),
    ('H', 'H (Herbal)', OI['H'], '^'),
    ('R', 'R (Co-use)', OI['R'], 'D'),
    ('C', 'C (Chem.)', OI['C'], 'v'),
]


def load_order(folder):
    with open(RES / folder / 'order_effects.tsv', 'r', encoding='utf-8') as f:
        lines = [ln for ln in f if not ln.startswith('#')]
    out = {}
    for r in csv.DictReader(lines, delimiter='\t'):
        if r['run'] == 'cv' and r['measure'] == 'label_auc':
            out[(r['group'], r['part'])] = (float(r['value']), float(r['lo']), float(r['hi']))
    return out


def main():
    oe_t1 = load_order('simple_t1')
    oe_ipc = load_order('simple_t1_ipc')

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            1, 3,
            figsize=(183 * MM, 76 * MM),
            gridspec_kw={'width_ratios': [1.18, 1.18, 1.00], 'wspace': 0.22},
        )

        pos_x = np.arange(1, 6)
        parts = [f'size {k}' for k in range(5)]

        # ==================================================================
        # Panels a & b: Insertion-Order Decay Ribbons (1st -> 5th)
        # ==================================================================
        for col, (oe, title) in enumerate([
            (oe_t1, 'Task 1a: Disease codes'),
            (oe_ipc, 'Task 1b: IPC A61P classes'),
        ]):
            ax = axes[col]
            ax.axhline(0.0, color='#94A3B8', lw=0.75, ls=':', zorder=0)

            for grp, lbl, color, mk in GROUPS:
                vals = np.array([oe[(grp, p)][0] for p in parts])
                los = np.array([oe[(grp, p)][1] for p in parts])
                his = np.array([oe[(grp, p)][2] for p in parts])
                ax.fill_between(pos_x, los, his, color=color, alpha=0.16, linewidth=0, zorder=2)
                ax.plot(pos_x, vals, color=color, lw=1.6, marker=mk, ms=4.2,
                        mfc=color, mec='white', mew=0.45, label=lbl, zorder=4)

            # Crisp direct callouts highlighting the Claim 2 takeaways
            if col == 0:
                ax.annotate('H ≈ K\n(+0.165 / +0.163)', xy=(1.05, 0.164), xytext=(1.95, 0.150),
                            fontsize=6.5, fontweight='bold', color=OI['H'], ha='left', va='center',
                            arrowprops=dict(arrowstyle='->', color='#64748B', lw=0.75))
                ax.annotate('C: +0.096 first\n→ 0.000 last (redundant)', xy=(4.95, 0.001), xytext=(2.45, 0.072),
                            fontsize=6.3, fontweight='bold', color=OI['C'], ha='left', va='center',
                            arrowprops=dict(arrowstyle='->', color=OI['C'], lw=0.8, connectionstyle='arc3,rad=0.18'))
            else:
                ax.annotate('I jumps to #1\n(+0.117 → +0.018)', xy=(1.05, 0.117), xytext=(1.95, 0.145),
                            fontsize=6.5, fontweight='bold', color=OI['I'], ha='left', va='center',
                            arrowprops=dict(arrowstyle='->', color=OI['I'], lw=0.8))
                ax.annotate('C → 0.000\n(redundant)', xy=(4.95, 0.001), xytext=(3.05, 0.056),
                            fontsize=6.3, fontweight='bold', color=OI['C'], ha='left', va='center',
                            arrowprops=dict(arrowstyle='->', color=OI['C'], lw=0.8, connectionstyle='arc3,rad=0.18'))

            ax.set_xlim(0.75, 5.25)
            ax.set_ylim(-0.012, 0.182)
            ax.set_xticks(pos_x, ['1st', '2nd', '3rd', '4th', '5th'])
            ax.set_yticks([0.00, 0.05, 0.10, 0.15])
            ax.set_xlabel('Insertion position (among 5 layers)')
            if col == 0:
                ax.set_ylabel(r'Mean marginal $\Delta$Label-AUC (CV)')
            else:
                ax.set_yticklabels([])
            ax.set_title(title, fontweight='bold', pad=7)
            ax.text(-0.16 if col == 0 else -0.06, 1.05, 'ab'[col], transform=ax.transAxes,
                    fontsize=9.5, fontweight='bold', color=OI['DARK'], va='bottom')
            ax.grid(axis='y', color='#F1F5F9', lw=0.6, zorder=0)

        # ==================================================================
        # Panel c: Shapley Value Resolution-Reversal Slopegraph
        # ==================================================================
        ax = axes[2]
        ax.axvline(0, color='#E2E8F0', lw=1.0, zorder=0)
        ax.axvline(1, color='#E2E8F0', lw=1.0, zorder=0)

        # Avoid overlapping text labels with tiny vertical nudges where values are close
        left_nudge = {'H': +0.0022, 'K': -0.0022, 'R': 0.0, 'C': 0.0, 'I': 0.0}
        right_nudge = {'I': +0.001, 'H': +0.0030, 'R': +0.0000, 'K': -0.0032, 'C': 0.0}

        for grp, _, color, mk in GROUPS:
            v1 = oe_t1[(grp, 'Shapley')][0]
            v2 = oe_ipc[(grp, 'Shapley')][0]
            lw_s = 2.4 if grp == 'I' else 1.45
            alpha_s = 1.0 if grp in ('I', 'H', 'C') else 0.85
            ax.plot([0, 1], [v1, v2], color=color, lw=lw_s, alpha=alpha_s, zorder=3)
            ax.scatter([0, 1], [v1, v2], s=32 if grp == 'I' else 24, fc=color, ec='white', lw=0.6, zorder=4)

            ax.text(-0.07, v1 + left_nudge[grp], f'{grp} {v1:.3f}', ha='right', va='center',
                    fontsize=6.4, fontweight='bold' if grp in ('I', 'H', 'K') else 'normal', color=color)
            ax.text(1.07, v2 + right_nudge[grp], f'{v2:.3f} {grp}', ha='left', va='center',
                    fontsize=6.4, fontweight='bold' if grp in ('I', 'H') else 'normal', color=color)

        # Bold callout directly on I's steep upward trajectory
        ax.text(0.50, 0.029, 'I: 4.1×\n(#5 → #1)', ha='center', va='center',
                fontsize=6.6, fontweight='bold', color=OI['I'],
                bbox=dict(boxstyle='round,pad=0.20', fc='#ECFDF5', ec=OI['I'], lw=0.7), zorder=5)

        ax.set_xlim(-0.52, 1.52)
        ax.set_ylim(0.005, 0.070)
        ax.set_xticks([0, 1], ['Disease\ncodes', 'IPC\nA61P'])
        ax.set_yticks([0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
        ax.set_ylabel('Shapley value (ΔLabel-AUC)', labelpad=2)
        ax.set_title('Resolution reversal', fontweight='bold', pad=7)
        ax.text(-0.18, 1.05, 'c', transform=ax.transAxes,
                fontsize=9.5, fontweight='bold', color=OI['DARK'], va='bottom')
        ax.spines['bottom'].set_visible(False)

        # Shared clean legend across top
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.51, 0.995),
                   ncol=5, frameon=False, fontsize=6.9, handlelength=1.6, columnspacing=1.2)

        fig.subplots_adjust(left=0.075, right=0.980, top=0.845, bottom=0.175)
        fig.savefig(OUT / 'fig3_claim2_1204.pdf')
        fig.savefig(OUT / 'fig3_claim2_1204.png')
        plt.close(fig)
        print('Wrote', OUT / 'fig3_claim2_1204.pdf')


if __name__ == '__main__':
    main()
