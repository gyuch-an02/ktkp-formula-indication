#!/usr/bin/env python3
"""Figure 2 of report_1204.tex: Label-AUC, nDCG@10 and Recall@10 of the ten models against their random and ceiling references, for the
three settings (cross-validation), for the seven models of Figure 3. The approved scale figure of experiments/ktkp_rules/feedback_plots.py, with Task 2 added as a third column.
Writes manuscript/figures/fig2_reframing_1204.{pdf,png}, 183 mm wide.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments' / 'ktkp_rules'))
import feedback_plots as fp  # noqa: E402

RES = ROOT / 'experiments' / 'ktkp_rules' / 'results'
LEVELS = (('simple_t1', 'disease code'), ('simple_t1_ipc', 'IPC A61P class'), ('simple_t2', 'herb'))
MODELS = ['B1', 'B2', 'B3', 'B3+H', 'B3+R', 'B3+C', 'B3+H+R+C']      # the ladder of Figure 3

if __name__ == '__main__':
    with plt.rc_context(fp.STYLE):
        fp.scale(lambda d, f: pd.read_csv(RES / d / f, sep='\t'), Path(__file__).resolve().parent, LEVELS, 'fig2_reframing_1204', MODELS)
