#!/usr/bin/env python3
"""Figure 4 for report_1204.tex (Claim 3 — Mechanistic Diagnostics):
  (a) Inside the model (TreeSHAP): Group attribution shares (Task 1 vs Task 2) plus
      detailed breakdown of H's 4 matching blocks showing classical pharmacodynamic
      properties (H1 nature/taste/meridian, H2 efficacy) dominate part (H3) & taxonomy (H4).
  (b) Why compounds (C) diverged between log-loss and Label-AUC: Base (candidate mean) vs
      Within (cross-formula discrimination) log-loss decomposition (B3+C - B3, bits/formula).
  (c) Where predictions fail: 100% stacked breakdown of documented indications in the
      five hardest lineages vs all CV formulas (42.0% out-of-vocab & unrelated vs 23.1%).

Writes manuscript/figures/fig4_claim3_1204.{pdf,png} (183 mm wide, 7-9.5 pt typography).
"""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'experiments' / 'ktkp_rules' / 'results'
OUT = Path(__file__).resolve().parent

MM = 1 / 25.4
OI = dict(
    BASE='#8A96A3',
    I='#2F8F83',
    K='#C88D3B',
    H='#3E6D9C',
    R='#8C6583',
    C='#C45448',
    ALL='#2B3542',
    NEG='#C88D3B',
    RED='#A8382E',
    DARK='#1F2429',
    MUTED='#5A6470',
)

STYLE = {
    'font.family': 'Liberation Sans',
    'font.size': 7.1,
    'axes.titlesize': 8.0,
    'xtick.labelsize': 6.6,
    'ytick.labelsize': 6.6,
    'axes.linewidth': 0.65,
    'xtick.major.width': 0.65,
    'ytick.major.width': 0.65,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'savefig.dpi': 300,
}


def load_tsv(path):
    with open(path, 'r', encoding='utf-8') as f:
        lines = [ln for ln in f if not ln.startswith('#')]
    return list(csv.DictReader(lines, delimiter='\t'))


def main():
    # 1. Load TreeSHAP H sub-blocks (Task 1 & Task 2)
    wh = {(r['task'], r['key']): float(r['mean_abs']) for r in load_tsv(RES / 'simple_shap' / 'withinH_top15.tsv')}
    # Also load group net means for Task 1 & Task 2
    grp_net = {}
    for r in load_tsv(RES / 'simple_shap' / 'groups.tsv'):
        if r['rows_set'] == 'sample' and r['level'] == 'group':
            grp_net[(r['task'], r['set'])] = float(r['net_mean'])

    # 2. Load Base vs Within log-loss contrasts for B3+C - B3
    llp = {}
    for r in load_tsv(RES / 'logloss_parts' / 'parts.tsv'):
        if r['kind'] == 'contrast' and r['name'] == 'B3+C - B3':
            llp[(r['folder'], r['run'], r['subset'], r['measure'])] = (
                float(r['value']), float(r['lo']), float(r['hi'])
            )

    # 3. Load Hard-lineage vs All CV error breakdown
    cs = {}
    for r in load_tsv(RES / 'case_study' / 'relations.tsv'):
        cs[(r['group'], r['in_vocab'], r['relation'])] = float(r['share']) * 100.0

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(183 * MM, 98 * MM), facecolor='white')

        # 3-column layout with clean margins for left labels & bottom legend
        gs = fig.add_gridspec(1, 3, width_ratios=[1.20, 1.25, 1.05], wspace=0.40,
                              left=0.115, right=0.985, top=0.87, bottom=0.24)

        # ==================================================================
        # PANEL a: TreeSHAP Inside H (4 matching blocks, Task 1 vs Task 2)
        #          + compact inset bar of overall group shares (Task 1)
        # ==================================================================
        sub_a = gs[0].subgridspec(2, 1, height_ratios=[1.05, 0.95], hspace=0.52)

        # a-top: Overall non-B1 group shares in Task 1 & Task 2 (% of net SHAP)
        ax_a1 = fig.add_subplot(sub_a[0])
        g_order = [('K', 'K', OI['K']), ('H', 'H', OI['H']), ('R', 'R', OI['R']),
                   ('C', 'C', OI['C']), ('Listed', 'I', OI['I'])]
        tot_t1 = sum(grp_net[('1', g)] for g in ['B1', 'K', 'H', 'R', 'C', 'Listed'])
        tot_t2 = sum(grp_net[('2', g)] for g in ['B1', 'K', 'H', 'R', 'C', 'Listed'])
        xs_g = np.arange(len(g_order))
        w_g = 0.36
        for i, (gkey, glbl, col) in enumerate(g_order):
            s1 = 100 * grp_net[('1', gkey)] / tot_t1
            s2 = 100 * grp_net[('2', gkey)] / tot_t2
            ax_a1.bar(i - w_g / 2, s1, width=w_g, color=col, alpha=0.92, label='Task 1' if i == 0 else None)
            ax_a1.bar(i + w_g / 2, s2, width=w_g, color=col, alpha=0.32, edgecolor=col, lw=0.8,
                      label='Task 2' if i == 0 else None)
        ax_a1.set_xticks(xs_g, [g[1] for g in g_order])
        ax_a1.set_ylim(0, 27)
        ax_a1.set_yticks([0, 10, 20])
        ax_a1.set_ylabel('SHAP share (%)')
        ax_a1.set_title('TreeSHAP group shares\n(excl. B1: 38% T1, 68% T2)', fontweight='bold', pad=4, fontsize=7.5)
        ax_a1.text(-0.28, 1.18, 'a', transform=ax_a1.transAxes, fontsize=9.5, fontweight='bold', color=OI['DARK'])
        ax_a1.grid(axis='y', color='#F1F5F9', lw=0.6, zorder=0)
        ax_a1.legend(handles=[
            Patch(fc='#475569', alpha=0.92, label='Task 1'),
            Patch(fc='#CBD5E1', ec='#475569', lw=0.8, label='Task 2'),
        ], loc='upper right', fontsize=5.8, frameon=False, handlelength=1.1)

        # a-bottom: Inside H's 4 blocks (H1 nature/taste/meridian, H2 efficacy, H3 part, H4 taxonomy)
        ax_a2 = fig.add_subplot(sub_a[1])
        h_blocks = [
            ('match:H1', 'H1 Nature/taste'),
            ('match:H2', 'H2 Efficacy'),
            ('match:H3', 'H3 Used part'),
            ('match:H4', 'H4 Taxonomy'),
        ]
        ys_h = np.arange(len(h_blocks))[::-1]
        bh = 0.36
        for idx, (bkey, blbl) in enumerate(h_blocks):
            y = ys_h[idx]
            v1 = wh[('1', bkey)]
            v2 = wh[('2', bkey)]
            ax_a2.barh(y + bh / 2, v1, height=bh, color=OI['H'], alpha=0.92)
            ax_a2.barh(y - bh / 2, v2, height=bh, color=OI['H'], alpha=0.30, edgecolor=OI['H'], lw=0.8)
            ax_a2.text(max(v1, v2) + 0.006, y, f'{v1:.2f} / {v2:.2f}', va='center', ha='left',
                       fontsize=6.0, color=OI['DARK'])
        ax_a2.set_yticks(ys_h, [b[1] for b in h_blocks], fontsize=6.3)
        ax_a2.set_xlim(0, 0.255)
        ax_a2.set_xticks([0.0, 0.1, 0.2])
        ax_a2.set_xlabel('Mean |SHAP| (log-odds)')
        ax_a2.set_title('Inside H: classical > taxonomy', fontweight='bold', pad=4, fontsize=7.3)
        ax_a2.grid(axis='x', color='#F1F5F9', lw=0.6, zorder=0)

        # ==================================================================
        # PANEL b: Base vs Within Log-Loss Decomposition for C (B3+C - B3)
        # ==================================================================
        ax_b = fig.add_subplot(gs[1])
        rows_b = [
            ('simple_t1', 'cv', 'all', 'T1 Codes\n(CV, all)'),
            ('simple_t1', 'test', 'all', 'T1 Codes\n(Test, all)'),
            ('simple_t2', 'cv', 'common', 'T2 Herbs\n(CV, common)'),
            ('simple_t2', 'cv', 'rare', 'T2 Herbs\n(CV, rare)'),
            ('simple_t2', 'test', 'all', 'T2 Herbs\n(Test, all)'),
        ]
        ys_b = np.arange(len(rows_b))[::-1]
        bh_b = 0.34
        ax_b.axvline(0.0, color='#475569', lw=0.85, zorder=1)

        for idx, (task, run, third, lbl) in enumerate(rows_b):
            y = ys_b[idx]
            bv, blo, bhi = llp[(task, run, third, 'logloss_base')]
            wv, wlo, whi = llp[(task, run, third, 'logloss_within')]

            ax_b.barh(y + bh_b / 2, bv, height=bh_b, color='#64748B', alpha=0.88, zorder=3)
            ax_b.errorbar(bv, y + bh_b / 2, xerr=[[bv - blo], [bhi - bv]],
                          fmt='none', ecolor=OI['DARK'], elinewidth=0.8, capsize=1.3, zorder=4)

            ax_b.barh(y - bh_b / 2, wv, height=bh_b, color=OI['C'], alpha=0.88, zorder=3)
            ax_b.errorbar(wv, y - bh_b / 2, xerr=[[wv - wlo], [whi - wv]],
                          fmt='none', ecolor=OI['DARK'], elinewidth=0.8, capsize=1.3, zorder=4)

        ax_b.set_yticks(ys_b, [r[3] for r in rows_b], fontsize=6.2)
        ax_b.set_xlim(-0.27, 0.085)
        ax_b.set_xticks([-0.20, -0.10, 0.00, 0.05])
        ax_b.set_xlabel(r'$\Delta$Log-loss (B3+C − B3, bits/formula)')
        ax_b.set_title('Why C diverged: Base vs. Within', fontweight='bold', pad=10)
        ax_b.text(-0.24, 1.07, 'b', transform=ax_b.transAxes, fontsize=9.5, fontweight='bold', color=OI['DARK'])
        ax_b.text(-0.25, 4.58, '← Better log-loss', fontsize=5.8, color=OI['I'], fontweight='bold', ha='left')
        ax_b.text(0.08, 4.58, 'Worse →', fontsize=5.8, color=OI['RED'], fontweight='bold', ha='right')
        ax_b.set_ylim(-0.6, 4.95)
        ax_b.grid(axis='x', color='#F1F5F9', lw=0.6, zorder=0)
        ax_b.legend(handles=[
            Patch(fc='#64748B', alpha=0.88, label='Base (cand. mean)'),
            Patch(fc=OI['C'], alpha=0.88, label='Within (discrim.)'),
        ], loc='upper left', bbox_to_anchor=(0.01, 0.89), fontsize=6.0,
           frameon=True, facecolor='white', edgecolor='#E2E8F0')

        # ==================================================================
        # PANEL c: Hardest 5 Lineages vs All CV Formulas Error Breakdown (100% stacked)
        # ==================================================================
        ax_c = fig.add_subplot(gs[2])
        groups_c = [
            ('every CV formula', 'All CV\n(n=8,777)'),
            ('five hardest lineages', 'Hardest 5\n(n=68)'),
        ]
        # 5 ordered buckets using a dignified diverging teal-slate-terracotta editorial ramp (no traffic-light rainbow!)
        buckets = [
            ('In-vocab: Top-10 hit', '#2F8F83', lambda g: cs[(g, 'True', 'hit')]),
            ('In-vocab: Name/IPC rel.', '#7BA4C7', lambda g: cs[(g, 'True', 'name-related')] + cs[(g, 'True', 'same IPC class')] + cs.get((g, 'True', 'catch-all class only'), 0.0)),
            ('In-vocab: Unrelated', '#D6DFE8', lambda g: cs[(g, 'True', 'none')]),
            ('Out-vocab: Name/IPC rel.', '#E6C3B8', lambda g: cs.get((g, 'False', 'name-related'), 0.0) + cs[(g, 'False', 'same IPC class')] + cs.get((g, 'False', 'catch-all class only'), 0.0)),
            ('Out-vocab: Unrelated', '#C45448', lambda g: cs[(g, 'False', 'none')]),
        ]

        xs_c = np.arange(len(groups_c))
        bottoms = np.zeros(len(groups_c))
        for blbl, bcol, fn in buckets:
            vals = np.array([fn(g[0]) for g in groups_c])
            ax_c.bar(xs_c, vals, width=0.52, bottom=bottoms, color=bcol, edgecolor='white', lw=0.65, label=blbl, zorder=3)
            for i_x, (v, bot) in enumerate(zip(vals, bottoms)):
                if v >= 8.0:
                    tcol = 'white' if bcol in ('#2F8F83', '#C45448', '#7BA4C7') else OI['DARK']
                    ax_c.text(i_x, bot + v / 2, f'{v:.0f}%', ha='center', va='center',
                              fontsize=6.5, fontweight='bold', color=tcol, zorder=4)
            bottoms += vals

        ax_c.set_xticks(xs_c, [g[1] for g in groups_c])
        ax_c.set_ylim(0, 102)
        ax_c.set_yticks([0, 25, 50, 75, 100])
        ax_c.set_ylabel('Documented indications (%)')
        ax_c.set_title('Where models fail\n(hardest lineages)', fontweight='bold', pad=6)
        ax_c.text(-0.24, 1.07, 'c', transform=ax_c.transAxes, fontsize=9.5, fontweight='bold', color=OI['DARK'])

        # Clean 2-column horizontal legend tucked cleanly along the bottom below Panel c (zero clipping)
        handles_c, labels_c = ax_c.get_legend_handles_labels()
        fig.legend(handles_c, labels_c, loc='lower right', bbox_to_anchor=(0.99, 0.008),
                   ncol=2, fontsize=6.0, frameon=False, handlelength=1.15,
                   columnspacing=1.0, labelspacing=0.35)

        fig.savefig(OUT / 'fig4_claim3_1204.pdf')
        fig.savefig(OUT / 'fig4_claim3_1204.png')
        plt.close(fig)
        print('Wrote', OUT / 'fig4_claim3_1204.pdf')


if __name__ == '__main__':
    main()
