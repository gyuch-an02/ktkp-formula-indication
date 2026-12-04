#!/usr/bin/env python3
"""Feature exploration on one development split (seed 0, fold 0 of the training lineages): every feature used by the Task 1 and
Task 2 models ranked on its own, with its source and missing share.

Task 1: every fold-vocabulary candidate of every fully dosed held-out formula (statistics from the fitting lineages, as in
outer_cv.py); per-formula ROC AUC of the raw feature value (missing = lowest), lineage-weighted as in outer_cv.py, and the
larger of AUC and 1 - AUC with its sign. Task 2: every candidate herb of every held-out formula (task2_formula.py), the same.
Also the Spearman correlations between the main record-based (E) and compound-based (C) statistics on the Task 1 rows.
Output: results/explore/feature_auc.tsv, results/explore/feature_corr.tsv.   Run: python explore_features.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import outer_cv as oc

OUT = Path(__file__).resolve().parent / 'results' / 'explore'
SOURCE = {g: 'B' for g in oc.B} | {g: 'T' for g in oc.T} | {g: 'E' for g in oc.E} | {g: 'C' for g in oc.C} | {'chem_disjoint': 'C (herb-disjoint)'}


def lineage_mean(values, lineage):
    v = pd.Series(values).groupby(lineage).mean()
    return float(v.dropna().mean())


def task1():
    s, train, valid, vocab, stats, params = oc.setup(0, 0, 'explore/_work/t1')
    formulas = np.flatnonzero(valid & s.fd)
    order = vocab[np.random.default_rng(s.SEED).permutation(len(vocab))]
    lineage = s.G['fam_codes'][s.fam_id[formulas]]
    pos = s.Y[np.ix_(formulas, order)]
    ii, vv = np.repeat(formulas, len(order)), np.tile(order, len(formulas))
    X, names, groups = s.assemble(ii, vv, stats, slots=True)
    rows = []
    for k, (name, group) in enumerate(zip(names, groups)):
        if group == 'meta':      # in no Task 1 arm
            continue
        x = X[:, k].reshape(len(formulas), len(order))
        miss = np.isnan(x)
        auc = oc.auc_rows(np.where(miss, -np.inf, x), pos, np.ones_like(pos))
        rows.append(dict(task=1, feature=name, group=group, source=SOURCE[group], missing=float(miss.mean()),
                         auc=lineage_mean(auc, lineage)))
    key = ['herb_rate_max', 'herb_rate_mean', 'ctx_knn20', 'pair_rate_max', 'chem_rate_max', 'chem_rate_mean', 'chem_knn20',
           'chem_knn20_herb_disjoint', 'agg_n_herbs_with_e_L3', 'eft_path_max']
    col = [names.index(k) for k in key]
    sample = np.random.default_rng(1).choice(len(X), min(len(X), 400000), replace=False)
    rho = spearmanr(X[np.ix_(sample, col)], nan_policy='omit').statistic
    corr = pd.DataFrame(rho, index=key, columns=key)
    return rows, corr


def task2():
    import task2_formula as t2
    c = t2.Ctx(0, 0, 'explore/_work/t2')
    st, _ = t2.label_stats(c, c.fit, c.held)
    H, nh = c.held, len(c.hv)
    truth = c.XH[H].toarray() > 0
    lineage = c.s.G['fam_codes'][c.s.fam_id[H]]
    r, j = np.repeat(np.arange(len(H)), nh), np.tile(np.arange(nh), len(H))
    X, names, groups = t2.assemble(c, H, st, r, j)
    rows = []
    for k, (name, group) in enumerate(zip(names, groups)):
        x = X[:, k].reshape(len(H), nh)
        miss = np.isnan(x)
        auc = oc.auc_rows(np.where(miss, -np.inf, x), truth, np.ones_like(truth))
        rows.append(dict(task=2, feature=name, group=group, source=group, missing=float(miss.mean()), auc=lineage_mean(auc, lineage)))
    return rows


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    rows1, corr = task1()
    rows = pd.DataFrame(rows1 + task2())
    rows['separation'] = (rows.auc - 0.5).abs() + 0.5
    rows['direction'] = np.where(rows.auc >= 0.5, '+', '-')
    rows.to_csv(OUT / 'feature_auc.tsv', sep='\t', index=False, float_format='%.6f')
    corr.to_csv(OUT / 'feature_corr.tsv', sep='\t', float_format='%.4f')
    print(rows.sort_values(['task', 'source', 'separation'], ascending=[True, True, False]).groupby(['task', 'source']).head(4).to_string(index=False))
