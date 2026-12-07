#!/usr/bin/env python3
"""Supplementary figure of report_1204.tex: boosting rounds chosen by early stopping (median and range over the 15 CV fits) and decile
reliability of the Platt-calibrated full model (held-out CV), for the three settings and the seven models of Figure 3. Read from chosen_rounds.tsv and calibration.tsv.
Writes manuscript/figures/figS_convergence_1204.{pdf,png}, 183 mm wide.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter, NullFormatter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments' / 'ktkp_rules'))
from feedback_plots import STYLE  # noqa: E402

RES = ROOT / 'experiments' / 'ktkp_rules' / 'results'
OUT = Path(__file__).resolve().parent
MM = 1 / 25.4
LEVELS = (('simple_t1', 'disease code'), ('simple_t1_ipc', 'IPC A61P class'), ('simple_t2', 'herb'))
CAP = 10000                                  # the round cap of the training rule
MODELS = ['B1', 'B2', 'B3', 'B3+H', 'B3+R', 'B3+C', 'B3+H+R+C']      # the ladder of Figure 3
COLOR = '#D55E00'
PLAIN = FuncFormatter(lambda v, _: f'{v:,g}')        # plain numbers on log axes (superscript exponents print below 5 pt)


def main():
    rd = lambda d, f: pd.read_csv(RES / d / f, sep='\t', comment='#')
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(183 * MM, 95 * MM), constrained_layout=True)
        for j, (d, title) in enumerate(LEVELS):
            r = rd(d, 'chosen_rounds.tsv').query("run == 'cv' and part == 'ranking'").set_index('model')
            models = [m for m in MODELS if m in r.index]
            r = r.loc[models]
            ax = axes[0, j]
            ax.errorbar(range(len(models)), r['median'], yerr=[r['median'] - r['min'], r['max'] - r['median']], fmt='o', ms=2.5, lw=0.7, color=COLOR)
            ax.axhline(CAP, color='0.4', lw=0.6, ls='--')
            ax.text(len(models) - 0.5, CAP, 'cap', va='bottom', ha='right', color='0.3', fontsize=6)
            ax.set_yscale('log')
            ax.set_ylim(5, 2.5 * CAP)
            ax.set_yticks([10, 100, 1000, CAP])
            ax.yaxis.set_major_formatter(PLAIN)
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_xticks(range(len(models)), [m if m in ('B1', 'B2', 'B3') else '+' + m[3:].replace('+', '') for m in models])
            ax.set_title(title)
            c = rd(d, 'calibration.tsv').query("run == 'cv' and model == 'B3+H+R+C'").iloc[0]
            pred = [c[f'd{k}_pred'] for k in range(1, 11)]
            obs = [c[f'd{k}_obs'] for k in range(1, 11)]
            ax = axes[1, j]
            lo, hi = min(pred + obs) / 1.5, max(pred + obs) * 1.5
            ax.plot([lo, hi], [lo, hi], color='0.6', lw=0.5, ls=':')
            ax.plot(pred, obs, '-o', ms=2.5, lw=0.7, color=COLOR)
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_formatter(PLAIN)
                axis.set_minor_formatter(NullFormatter())
            ax.set_xlabel('mean predicted probability')
            for i, a in enumerate(axes[:, j]):
                a.text(-0.16 if j == 0 else -0.08, 1.03, 'abcdef'[3 * i + j], transform=a.transAxes, fontsize=8, fontweight='bold', va='bottom')
        axes[0, 0].set_ylabel('chosen rounds')
        axes[1, 0].set_ylabel('observed positive rate')
        fig.savefig(OUT / 'figS_convergence_1204.pdf')
        fig.savefig(OUT / 'figS_convergence_1204.png')
        plt.close(fig)


if __name__ == '__main__':
    main()
