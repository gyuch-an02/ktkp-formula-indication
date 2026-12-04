#!/usr/bin/env python3
"""Figure 2 for report_1204.tex: 4-panel reframing diagnostics across all three settings:
  (a) Metric scale distortion (nDCG@10 vs Label-AUC: random, B1 popularity, Full, ceiling)
  (b) Median positive rank improvement (B1 -> Full) explaining why k=10 misses Task 1a gains
  (c) Early-stopping convergence (median & min-max chosen rounds vs 10,000-round cap)
  (d) Held-out Platt calibration reliability curves (d1-d10 predicted vs observed probability)

Writes manuscript/figures/fig2_reframing_1204.{pdf,png} (183 mm wide).
"""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'experiments' / 'ktkp_rules' / 'results'
OUT = Path(__file__).resolve().parent

MM = 1 / 25.4
COL = {
    'simple_t1': '#0072B2',
    'simple_t1_ipc': '#009E73',
    'simple_t2': '#D55E00',
}
STYLE = {
    'font.family': 'Liberation Sans',
    'font.size': 6.4,
    'axes.titlesize': 7.1,
    'xtick.labelsize': 5.9,
    'ytick.labelsize': 5.9,
    'axes.linewidth': 0.55,
    'xtick.major.width': 0.55,
    'ytick.major.width': 0.55,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'savefig.dpi': 300,
}

SETTINGS = [
    ('simple_t1', 'Task 1a:\nDisease codes', 'Task 1a (Disease codes)'),
    ('simple_t1_ipc', 'Task 1b:\nIPC A61P', 'Task 1b (IPC A61P)'),
    ('simple_t2', 'Task 2:\nCandidate herbs', 'Task 2 (Candidate herbs)'),
]


def load_tsv(folder, name):
    with open(RES / folder / name, 'r', encoding='utf-8') as f:
        lines = [ln for ln in f if not ln.startswith('#')]
    return list(csv.DictReader(lines, delimiter='\t'))


def main():
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            2, 2,
            figsize=(183 * MM, 108 * MM),
            gridspec_kw={'hspace': 0.38, 'wspace': 0.25},
        )

        # ------------------------------------------------------------------
        # Panel a: Metric Scale Distortion (nDCG@10 vs Label-AUC across 3 settings)
        # ------------------------------------------------------------------
        ax = axes[0, 0]
        # Horizontal layout: 3 settings × 2 metrics (nDCG@10 top of pair, Label-AUC bottom)
        y_positions = []
        y_labels = []
        for idx, (folder, short_lbl, _) in enumerate(SETTINGS):
            base_y = (2 - idx) * 2.5
            cuts = {r['model']: float(r['value']) for r in load_tsv(folder, 'cutoff_levels.tsv')
                    if r['run'] == 'cv' and r['measure'] == 'ndcg'}
            levs = {r['model']: float(r['value']) for r in load_tsv(folder, 'levels.tsv')
                    if r['run'] == 'cv' and r['measure'] == 'label_auc'}

            # nDCG@10 row
            y_nd = base_y + 0.42
            rand_v, b1_v, full_v, ceil_v = cuts['random'], cuts['B1'], cuts['B3+H+R+C'], cuts['ceiling']
            ax.plot([rand_v, ceil_v], [y_nd, y_nd], color='#CBD5E1', lw=3.2, solid_capstyle='round', zorder=1)
            ax.plot([b1_v, full_v], [y_nd, y_nd], color='#D55E00', lw=2.2, zorder=2)
            ax.scatter([rand_v], [y_nd], s=14, marker='|', color='#64748B', linewidths=1.0, zorder=3)
            ax.scatter([ceil_v], [y_nd], s=14, marker='|', color='#334155', linewidths=1.0, zorder=3)
            ax.scatter([b1_v], [y_nd], s=22, fc='white', ec='#D55E00', lw=1.0, zorder=4)
            ax.scatter([full_v], [y_nd], s=24, fc='#D55E00', ec='#D55E00', lw=0.7, zorder=5)

            if folder == 'simple_t1':
                ax.text(full_v + 0.025, y_nd, f'0.060 (ceil {ceil_v:.2f})', va='center', ha='left', fontsize=5.2, color='#9A3412')
            elif folder == 'simple_t1_ipc':
                share = 100 * b1_v / full_v
                ax.text(full_v + 0.025, y_nd, f'B1={share:.0f}% of Full', va='center', ha='left', fontsize=5.2, color='#9A3412')
            else:
                share = 100 * b1_v / full_v
                ax.text(full_v + 0.025, y_nd, f'B1={share:.0f}% of Full', va='center', ha='left', fontsize=5.2, color='#9A3412')

            # Label-AUC row
            y_la = base_y - 0.42
            la_b1, la_full = levs['B1'], levs['B3+H+R+C']
            ax.plot([0.5, 1.0], [y_la, y_la], color='#DBEAFE', lw=3.2, solid_capstyle='round', zorder=1)
            ax.plot([la_b1, la_full], [y_la, y_la], color='#0072B2', lw=2.2, zorder=2)
            ax.scatter([la_b1], [y_la], s=22, fc='white', ec='#0072B2', lw=1.0, zorder=4)
            ax.scatter([la_full], [y_la], s=24, fc='#0072B2', ec='#0072B2', lw=0.7, zorder=5)
            ax.text(la_full + 0.025, y_la, f'{la_full:.3f}', va='center', ha='left', fontsize=5.3, fontweight='bold', color='#0072B2')

            y_positions.append(base_y)
            y_labels.append(short_lbl)

        ax.axvline(0.5, color='#94A3B8', lw=0.6, ls=':', zorder=0)
        ax.set_xlim(-0.02, 1.04)
        ax.set_ylim(-2.15, 6.15)
        ax.set_yticks(y_positions, y_labels)
        ax.set_xlabel('Metric value on [0, 1] scale (CV)')
        ax.set_title('Scale distortion: nDCG@10 vs. Label-AUC', fontweight='bold', pad=6)
        ax.text(-0.19, 1.05, 'a', transform=ax.transAxes, fontsize=8.5, fontweight='bold', va='bottom')

        leg_a = [
            Line2D([0], [0], color='#D55E00', lw=1.8, marker='o', ms=3.5, mfc='#D55E00', label='nDCG@10 (Full)'),
            Line2D([0], [0], color='#0072B2', lw=1.8, marker='o', ms=3.5, mfc='#0072B2', label='Label-AUC (Full)'),
            Line2D([0], [0], color='#475569', lw=0, marker='o', ms=3.5, mfc='white', mec='#475569', mew=0.9, label='B1 (popularity)'),
            Line2D([0], [0], color='#CBD5E1', lw=3.0, label='[random, ceiling]'),
        ]
        ax.legend(handles=leg_a, loc='lower center', bbox_to_anchor=(0.50, 0.01),
                  fontsize=4.95, frameon=True, facecolor='white', edgecolor='#E2E8F0', ncol=2,
                  handlelength=1.4, columnspacing=1.0, handletextpad=0.4)

        # ------------------------------------------------------------------
        # Panel b: Median Positive Rank Improvement (B1 -> Full) vs k=10 cutoff
        # ------------------------------------------------------------------
        ax = axes[0, 1]
        ys = [2, 1, 0]
        for idx, (folder, short_lbl, _) in enumerate(SETTINGS):
            y = ys[idx]
            rows = {r['model']: r for r in load_tsv(folder, 'ranks.tsv') if r['run'] == 'cv'}
            b1_r, full_r = float(rows['B1']['median']), float(rows['B3+H+R+C']['median'])
            b1_p, full_p = float(rows['B1']['median_percentile']), float(rows['B3+H+R+C']['median_percentile'])
            cands = int(round(float(rows['B1']['candidates'])))
            c = COL[folder]

            ax.plot([full_r, b1_r], [y, y], color=c, lw=2.0, zorder=2)
            ax.scatter([b1_r], [y], s=28, fc='white', ec=c, lw=1.1, zorder=4)
            ax.scatter([full_r], [y], s=30, fc=c, ec=c, lw=0.7, zorder=5)

            # Arrowhead pointing left (improvement toward rank 1)
            ax.annotate('', xy=(full_r * 1.06, y), xytext=(b1_r * 0.94, y),
                        arrowprops=dict(arrowstyle='->', color=c, lw=1.2), zorder=3)

            ax.text(b1_r * 1.14, y, f'{int(round(b1_r))} ({b1_p:.1f}%)', va='center', ha='left', fontsize=5.3, color='#475569')
            if folder == 'simple_t1_ipc':
                ax.text(full_r * 0.96, y + 0.23, f'{int(round(full_r))}/{cands} ({full_p:.1f}%)',
                        va='bottom', ha='left', fontsize=5.4, fontweight='bold', color=c)
            else:
                ax.text(full_r * 0.90, y + 0.23, f'{int(round(full_r))}/{cands} ({full_p:.1f}%)',
                        va='bottom', ha='center', fontsize=5.4, fontweight='bold', color=c)

        ax.axvline(10, color='#B91C1C', lw=0.9, ls='--', zorder=1)
        ax.text(10.6, 2.42, 'top-10 cutoff\n(invisible past k=10)', fontsize=5.1, color='#B91C1C', va='top', ha='left')
        ax.set_xscale('log')
        ax.set_xlim(5, 650)
        ax.set_ylim(-0.55, 2.60)
        ax.set_xticks([10, 20, 50, 100, 200, 500])
        ax.set_xticklabels(['10', '20', '50', '100', '200', '500'])
        ax.set_yticks(ys, [s[1] for s in SETTINGS])
        ax.set_xlabel('Median rank of documented positives (log scale; lower is better)')
        ax.set_title('Full-rank improvement beyond top-10 (B1 → Full)', fontweight='bold', pad=6)
        ax.text(-0.19, 1.05, 'b', transform=ax.transAxes, fontsize=8.5, fontweight='bold', va='bottom')
        ax.grid(axis='x', color='0.92', lw=0.45, zorder=0)

        # ------------------------------------------------------------------
        # Panel c: IPW Binary Convergence (Chosen Rounds vs 10,000 Cap)
        # ------------------------------------------------------------------
        ax = axes[1, 0]
        models_show = ['B2', 'B3', 'B3+H', 'B3+R', 'B3+C', 'B3+H+R+C']
        mlbls = ['B2', 'B3', '+H', '+R', '+C', '+HRC']
        xs = np.arange(len(models_show))
        offsets = [-0.22, 0.0, 0.22]

        for s_idx, (folder, _, full_lbl) in enumerate(SETTINGS):
            rows = {r['model']: r for r in load_tsv(folder, 'chosen_rounds.tsv')
                    if r['run'] == 'cv' and r['part'] == 'ranking'}
            c = COL[folder]
            meds = [float(rows[m]['median']) for m in models_show]
            los = [float(rows[m]['median']) - float(rows[m]['min']) for m in models_show]
            his = [float(rows[m]['max']) - float(rows[m]['median']) for m in models_show]
            ax.errorbar(
                xs + offsets[s_idx], meds, yerr=[los, his],
                fmt='o', ms=3.1, lw=0.85, color=c, mfc=c, mec=c, capsize=1.3,
                label=full_lbl, zorder=3,
            )

        ax.axhline(10000, color='#B91C1C', lw=0.85, ls='--', zorder=1)
        ax.text(0.02, 11800, '10,000-round cap (0 fits at cap across all settings)',
                fontsize=5.25, color='#B91C1C', va='bottom', ha='left')
        ax.set_yscale('log')
        ax.set_ylim(10, 26000)
        ax.set_yticks([10, 50, 100, 500, 1000, 10000])
        ax.set_yticklabels(['10', '50', '100', '500', '1k', '10k'])
        ax.set_xticks(xs, mlbls)
        ax.set_ylabel('Chosen boosting rounds (CV med, min–max)')
        ax.set_title('IPW binary early-stopping convergence', fontweight='bold', pad=6)
        ax.text(-0.19, 1.05, 'c', transform=ax.transAxes, fontsize=8.5, fontweight='bold', va='bottom')
        ax.grid(axis='y', color='0.92', lw=0.45, zorder=0)
        ax.legend(loc='upper right', bbox_to_anchor=(0.99, 0.84), fontsize=4.9,
                  frameon=True, facecolor='white', edgecolor='#E2E8F0')

        # ------------------------------------------------------------------
        # Panel d: Held-Out Platt Calibration Reliability (Deciles d1-d10)
        # ------------------------------------------------------------------
        ax = axes[1, 1]
        ax.plot([1e-4, 0.3], [1e-4, 0.3], color='#64748B', lw=0.85, ls='--', label='Ideal (y = x)', zorder=1)

        for folder, _, full_lbl in SETTINGS:
            rows = {r['model']: r for r in load_tsv(folder, 'calibration.tsv') if r['run'] == 'cv'}
            r = rows['B3+H+R+C']
            preds = [float(r[f'd{k}_pred']) for k in range(1, 11)]
            obss = [float(r[f'd{k}_obs']) for k in range(1, 11)]
            slp, icp = float(r['slope']), float(r['intercept'])
            c = COL[folder]
            ax.plot(preds, obss, '-o', ms=2.8, lw=1.0, color=c,
                    label=f'{full_lbl} (slope {slp:.3f}, int {icp:+.3f})', zorder=3)

        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(1.8e-4, 0.22)
        ax.set_ylim(1.8e-4, 0.22)
        ax.set_xlabel('Mean predicted probability (Platt-calibrated deciles)')
        ax.set_ylabel('Observed positive rate (held-out CV)')
        ax.set_title('Held-out probability calibration (Full models)', fontweight='bold', pad=6)
        ax.text(-0.19, 1.05, 'd', transform=ax.transAxes, fontsize=8.5, fontweight='bold', va='bottom')
        ax.grid(which='major', color='0.92', lw=0.45, zorder=0)
        ax.legend(loc='upper left', fontsize=4.9, frameon=True, facecolor='white', edgecolor='#E2E8F0')

        fig.subplots_adjust(left=0.115, right=0.985, top=0.92, bottom=0.10)
        fig.savefig(OUT / 'fig2_reframing_1204.pdf')
        fig.savefig(OUT / 'fig2_reframing_1204.png')
        plt.close(fig)
        print('Wrote', OUT / 'fig2_reframing_1204.pdf')


if __name__ == '__main__':
    main()
