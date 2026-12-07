#!/usr/bin/env python3
"""Figure 5 for report_1204.tex (Robustness, Conditional Dose Shares, & Beyond-Monograph Cases):
  (a) Task 2 conditional dose-share regression (Spearman rho, CV solid vs Test tinted, 95% CI):
      herb identity alone (B1) explains most dose ordering; query indications add modestly
      in CV; uncurated compounds (+C) degrade dose ranking in both CV and test.
  (b) Representation & matching sensitivities (ΔnDCG@10, CV filled vs Test open, 95% CI):
      name-containment vs exact code matching, gram-weighted vs equal herb weights (B2 vs B2-equal),
      and raw formula profiles vs matching cosines (Full-raw - Full) across codes & IPC.
  (c) Beyond monograph unions (Feedback #4): log-scale rank trajectories (B2 -> B3 -> Full across
      3 seeds, median & min-max) for the 5 worked outside-union cases recovered in the top 10
      across all 3 seeds (238 / 9,086 pairs overall, 2.6%).

Writes manuscript/figures/fig5_dose_cases_1204.{pdf,png} (183 mm wide, unified NPG editorial palette).
"""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'experiments' / 'ktkp_rules' / 'results'
OUT = Path(__file__).resolve().parent

MM = 1 / 25.4
PAL = dict(
    BASE='#8A96A3',
    I='#2F8F83',
    K='#C88D3B',
    H='#3E6D9C',
    R='#8C6583',
    C='#C45448',
    FULL='#2B3542',
    DARK='#1F2429',
    MUTED='#5A6470',
    RULE='#D6DCE2',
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

CASE_LABELS = {
    'P0001065': 'Baekbae-hwan B\n→ lumbago',
    'P0006528': 'Jaseol B\n→ rash',
    'P0012141': 'Sihoyukhap-tang\n→ preg. fever',
    'P0016653': 'Wonji-tang\n→ heart defic.',
    'P0017918': 'Gami-jihwang 2A\n→ diabetes',
}


def load_tsv(path):
    with open(path, 'r', encoding='utf-8') as f:
        lines = [ln for ln in f if not ln.startswith('#')]
    return list(csv.DictReader(lines, delimiter='\t'))


def main():
    # 1. Load Task 2 conditional dose-share Spearman rho levels
    dose_lev = {
        (r['run'], r['model']): (float(r['value']), float(r['lo']), float(r['hi']))
        for r in load_tsv(RES / 'simple_t2' / 'dose_levels.tsv')
        if r['measure'] == 'spearman'
    }

    # 2. Load auxiliary sensitivities (nDCG@10, CV & Test)
    def get_sens(folder, match_val):
        return {
            r['run']: (float(r['value']), float(r['lo']), float(r['hi']))
            for r in load_tsv(RES / folder / 'sensitivity.tsv')
            if r['measure'] == 'ndcg' and r['contrast'] == 'B2 - B1' and r['match'] == match_val
        }

    def get_eq(folder):
        return {
            r['run']: (float(r['value']), float(r['lo']), float(r['hi']))
            for r in load_tsv(RES / folder / 'equal_weights.tsv')
            if r['measure'] == 'ndcg' and r['row'] == 'B2 - B2-equal'
        }

    def get_raw(folder):
        return {
            r['run']: (float(r['value']), float(r['lo']), float(r['hi']))
            for r in load_tsv(RES / folder / 'raw_contrasts.tsv')
            if r['measure'] == 'ndcg' and r['contrast'] == 'B3+H+R+C-raw - B3+H+R+C'
        }

    sens_items = [
        ('T1 B2−B1\n(exact code)', get_sens('simple_t1', 'code'), PAL['I']),
        ('T1 B2−B1\n(name match)', get_sens('simple_t1', 'name'), PAL['I']),
        ('T2 B2−B1\n(name match)', get_sens('simple_t2', 'name'), PAL['I']),
        ('T1 dose wt.\n(B2−B2-eq)', get_eq('simple_t1'), PAL['K']),
        ('IPC dose wt.\n(B2−B2-eq)', get_eq('simple_t1_ipc'), PAL['K']),
        ('T1 raw cols\n(raw − match)', get_raw('simple_t1'), PAL['H']),
        ('IPC raw cols\n(raw − match)', get_raw('simple_t1_ipc'), PAL['H']),
    ]

    # 3. Load 5 outside-union worked examples + overall counts
    examples = load_tsv(RES / 'case_study' / 'examples.tsv')
    out_all = load_tsv(RES / 'case_study' / 'outside_union.tsv')
    n_total = len(out_all)
    n_sel = sum(1 for r in out_all if r['selected'] == 'True')

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(183 * MM, 88 * MM), facecolor='white')
        gs = fig.add_gridspec(1, 3, width_ratios=[1.20, 1.05, 1.25], wspace=0.50,
                              left=0.075, right=0.975, top=0.84, bottom=0.19)

        # ==================================================================
        # PANEL a: Task 2 Conditional Dose-Share Regression (Spearman rho)
        # ==================================================================
        ax = fig.add_subplot(gs[0])
        d_models = [
            ('B1', 'B1', PAL['BASE']),
            ('B2', 'B2', PAL['I']),
            ('B3', 'B3', PAL['K']),
            ('B3+H', '+H', PAL['H']),
            ('B3+R', '+R', PAL['R']),
            ('B3+C', '+C', PAL['C']),
            ('B3+H+R+C', 'Full', PAL['FULL']),
        ]
        xs = np.arange(len(d_models))
        bw = 0.37

        b3_te = dose_lev[('test', 'B3')][0]
        ax.axhline(b3_te, color=PAL['K'], lw=0.85, ls='--', alpha=0.8, zorder=1)

        for i, (m, _, col) in enumerate(d_models):
            cv_v, cv_lo, cv_hi = dose_lev[('cv', m)]
            te_v, te_lo, te_hi = dose_lev[('test', m)]

            ax.bar(i - bw / 2, cv_v, width=bw, color=col, alpha=0.90, edgecolor='none', zorder=2)
            ax.errorbar(i - bw / 2, cv_v, yerr=[[cv_v - cv_lo], [cv_hi - cv_v]],
                        fmt='none', ecolor=PAL['DARK'], elinewidth=0.75, capsize=1.2, zorder=4)

            ax.bar(i + bw / 2, te_v, width=bw, color=col, alpha=0.26, edgecolor=col, lw=0.8, zorder=2)
            ax.bar(i + bw / 2, te_v, width=bw, fill=False, edgecolor=col, lw=0.8, zorder=3)
            ax.errorbar(i + bw / 2, te_v, yerr=[[te_v - te_lo], [te_hi - te_v]],
                        fmt='none', ecolor=PAL['DARK'], elinewidth=0.75, capsize=1.2, zorder=4)

        ax.annotate('C hurts dose\n(−0.020)', xy=(5.0, dose_lev[('test', 'B3+C')][2] + 0.002),
                    xytext=(5.0, 0.405), ha='center', va='bottom', fontsize=5.8, fontweight='bold', color=PAL['C'],
                    arrowprops=dict(arrowstyle='->', color=PAL['C'], lw=0.8))

        ax.set_ylim(0.24, 0.43)
        ax.set_yticks([0.25, 0.30, 0.35, 0.40])
        ax.set_xticks(xs, [m[1] for m in d_models], fontsize=6.2)
        ax.set_ylabel(r'Dose-share Spearman $\rho$')
        ax.set_title('Task 2 conditional dose shares', fontweight='bold', pad=7)
        ax.text(-0.20, 1.07, 'a', transform=ax.transAxes, fontsize=9.5, fontweight='bold', color=PAL['DARK'])
        ax.grid(axis='y', color='#F1F5F9', lw=0.6, zorder=0)
        ax.legend(handles=[
            Patch(fc='#4B5563', alpha=0.90, label='CV'),
            Patch(fc='#CBD5E1', ec='#4B5563', lw=0.8, label='Test'),
        ], loc='upper left', fontsize=5.9, frameon=False, ncol=2, handlelength=1.1, columnspacing=0.9)

        # ==================================================================
        # PANEL b: Matching, Dose-Weight, & Raw-Profile Sensitivities (ΔnDCG@10)
        # ==================================================================
        ax = fig.add_subplot(gs[1])
        ax.axvline(0.0, color='#64748B', lw=0.8, zorder=1)
        ys_s = np.arange(len(sens_items))[::-1]

        for idx, (lbl, d, col) in enumerate(sens_items):
            y = ys_s[idx]
            cv_v, cv_lo, cv_hi = d['cv']
            te_v, te_lo, te_hi = d['test']
            ax.errorbar(cv_v, y + 0.14, xerr=[[cv_v - cv_lo], [cv_hi - cv_v]],
                        fmt='o', ms=3.4, mfc=col, mec=col, ecolor=col, lw=0.95, capsize=1.3, zorder=3)
            ax.errorbar(te_v, y - 0.14, xerr=[[te_v - te_lo], [te_hi - te_v]],
                        fmt='o', ms=3.4, mfc='white', mec=col, mew=1.0, ecolor=col, lw=0.95, capsize=1.3, zorder=4)

        # Clean horizontal dividers between the 3 sensitivity blocks
        ax.axhline(3.5, color=PAL['RULE'], lw=0.6, ls=':', zorder=0)
        ax.axhline(1.5, color=PAL['RULE'], lw=0.6, ls=':', zorder=0)

        ax.set_yticks(ys_s, [it[0] for it in sens_items], fontsize=5.8)
        ax.set_xlim(-0.024, 0.048)
        ax.set_xticks([-0.02, 0.00, 0.02, 0.04])
        ax.set_xlabel(r'$\Delta$nDCG@10 (95% CI)')
        ax.set_title('Design sensitivities', fontweight='bold', pad=7)
        ax.text(-0.34, 1.07, 'b', transform=ax.transAxes, fontsize=9.5, fontweight='bold', color=PAL['DARK'])
        ax.grid(axis='x', color='#F1F5F9', lw=0.6, zorder=0)
        ax.legend(handles=[
            Line2D([0], [0], marker='o', color='#4B5563', mfc='#4B5563', ms=3.5, lw=0.9, label='CV'),
            Line2D([0], [0], marker='o', color='#4B5563', mfc='white', mec='#4B5563', mew=1.0, ms=3.5, lw=0.9, label='Test'),
        ], loc='upper left', fontsize=5.8, frameon=True, facecolor='white', edgecolor='#E2E8F0', handlelength=1.1)

        # ==================================================================
        # PANEL c: Beyond Monograph Unions — Log-Scale Rank Jumps (B2 -> B3 -> Full)
        # ==================================================================
        ax = fig.add_subplot(gs[2])
        # Subtle shaded Top-10 recovery zone (ranks 1..10)
        ax.axvspan(0.75, 10.5, color='#E4F0EE', alpha=0.65, zorder=0)
        ax.axvline(10.5, color=PAL['I'], lw=0.85, ls='--', zorder=1)
        ax.text(3.1, 4.78, 'Top-10 zone', ha='center', va='top', fontsize=5.8, fontweight='bold', color=PAL['I'])

        ys_e = np.arange(len(examples))[::-1]
        for idx, row in enumerate(examples):
            y = ys_e[idx]
            r_b2 = [float(row[f'rank_B2_s{s}']) for s in range(3)]
            r_b3 = [float(row[f'rank_B3_s{s}']) for s in range(3)]
            r_fu = [float(row[f'rank_B3+H+R+C_s{s}']) for s in range(3)]
            m_b2, m_b3, m_fu = np.median(r_b2), np.median(r_b3), np.median(r_fu)

            # Connecting trajectory B2 -> B3 -> Full
            ax.plot([m_fu, m_b3, m_b2], [y, y, y], color='#9AA6B2', lw=1.25, zorder=2)
            # Individual seed ranges (subtle thin horizontal bar)
            ax.plot([min(r_b2), max(r_b2)], [y, y], color=PAL['I'], lw=2.2, alpha=0.25, zorder=2)
            ax.plot([min(r_b3), max(r_b3)], [y, y], color=PAL['K'], lw=2.2, alpha=0.25, zorder=2)
            ax.plot([min(r_fu), max(r_fu)], [y, y], color=PAL['FULL'], lw=2.2, alpha=0.25, zorder=2)

            ax.scatter([m_b2], [y], s=30, fc='white', ec=PAL['I'], lw=1.2, zorder=4)
            ax.scatter([m_b3], [y], s=28, fc=PAL['K'], ec='white', lw=0.5, zorder=4)
            ax.scatter([m_fu], [y], s=36, fc=PAL['FULL'], ec='white', lw=0.5, zorder=5)

            # Direct rank callout beside Full & B2 median (zero overlap)
            if m_fu <= 2:
                ax.text(1.5, y - 0.28, f'#{int(round(m_fu))}', ha='left', va='top',
                        fontsize=5.8, fontweight='bold', color=PAL['FULL'])
            else:
                ax.text(m_fu * 0.76, y, f'#{int(round(m_fu))}', ha='right', va='center',
                        fontsize=5.8, fontweight='bold', color=PAL['FULL'])
            ax.text(max(r_b2) * 1.09, y, f'#{int(round(m_b2))}', ha='left', va='center',
                    fontsize=5.6, color=PAL['MUTED'])

        ax.set_xscale('log')
        ax.set_xlim(0.75, 1900)
        ax.set_ylim(-0.55, 4.95)
        ax.set_xticks([1, 10, 100, 1000])
        ax.set_xticklabels(['1', '10', '100', '1000'])
        ax.set_yticks(ys_e, [CASE_LABELS[r['formula']] for r in examples], fontsize=5.8)
        ax.set_xlabel('Indication rank (3 seeds, log)')
        ax.set_title(f'Outside monograph union ({n_sel}/{n_total:,})',
                     fontweight='bold', pad=7)
        ax.text(-0.34, 1.07, 'c', transform=ax.transAxes, fontsize=9.5, fontweight='bold', color=PAL['DARK'])
        ax.grid(axis='x', color='#F1F5F9', lw=0.6, zorder=0)

        leg_c = [
            Line2D([0], [0], marker='o', color='none', mfc='white', mec=PAL['I'], mew=1.2, ms=4.5, label='B2 (+I)'),
            Line2D([0], [0], marker='o', color='none', mfc=PAL['K'], mec='white', ms=4.8, label='B3 (+IK)'),
            Line2D([0], [0], marker='o', color='none', mfc=PAL['FULL'], mec='white', ms=5.0, label='Full (+HRC)'),
        ]
        fig.legend(handles=leg_c, loc='lower right', bbox_to_anchor=(0.985, 0.012),
                   ncol=3, frameon=False, fontsize=6.1, handletextpad=0.3, columnspacing=0.9)

        fig.savefig(OUT / 'fig5_dose_cases_1204.pdf')
        fig.savefig(OUT / 'fig5_dose_cases_1204.png')
        plt.close(fig)
        print('Wrote', OUT / 'fig5_dose_cases_1204.pdf')


if __name__ == '__main__':
    main()
