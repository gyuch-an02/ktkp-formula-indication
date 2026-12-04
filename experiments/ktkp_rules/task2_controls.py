#!/usr/bin/env python3
"""Task 2 controls: reports of the permuted-monograph negative control and of the one-at-a-time sensitivity runs.

Runs (task2_formula.py with its controls; the run commands are in task2_controls.sh):
  permuted   KTKP_TABLES = the tables of t1_controls.py tables (the herb -> monograph assignment permuted with Task 1's fixed seed,
             so both tasks use one assignment), TASK2_OUT=task2_permuted, TASK2_ARMS=M0,M1,M1k,M2,M4,M4k; 3 seeds x 5 folds.
             Only T describes the wrong herbs; M0 and M2 must reproduce the real runs exactly.
  sensitivity  seed 0 x 5 folds, TASK2_OUT=task2_sens/<variant>, TASK2_ARMS=M2,M4,M4k,M7: candidate-herb minimum support
             TASK2_MINSUP 3 and 10 (default 5), neighbours of the vote TASK2_KNN 10 and 50 (default 20), sampled negatives per
             formula TASK2_NNEG 50 and 300 (default 100).

  task2_controls.py          results/task2_permuted/summary.tsv: real and permuted arms paired on the same held-out formulas
                             (task2_formula.summarize, the same lineage bootstrap); results/task2_sens/summary.tsv: contrasts per
                             variant, the default row from the seed-0 splits of results/task2.
"""
import json

import numpy as np
import pandas as pd

import task2_formula as t2

RES = t2.HERE / 'results'
CV = [str(k) for k in range(5)]
PERM_ARMS = ['M1', 'M1k', 'M4', 'M4k']
PERM_CONTRASTS = [('M4k', 'M2'), ('M4kperm', 'M2'), ('M4k', 'M4kperm'), ('M4', 'M2'), ('M4perm', 'M2'), ('M4', 'M4perm'),
                  ('M1k', 'M0'), ('M1kperm', 'M0'), ('M1', 'M0'), ('M1perm', 'M0')]
SENS = ['minsup3', 'minsup10', 'knn10', 'knn50', 'nneg50', 'nneg300']
SENS_CONTRASTS = [('M4k', 'M2'), ('M4', 'M2'), ('M7', 'M4')]


def permuted():
    real, _ = t2.load(RES / 'task2', CV)
    perm, _ = t2.load(RES / 'task2_permuted', CV)
    key = ['seed', 'formula']
    assert real[key].equals(perm[key]), 'same held-out formulas in the same order'
    shared = [col for col in perm if not any(col.endswith(f'_{m}') for m in PERM_ARMS)]
    num = [col for col in shared if pd.api.types.is_numeric_dtype(perm[col])]
    same = float(np.nanmax(np.abs(real[num].to_numpy(float) - perm[num].to_numpy(float))))
    assert same == 0 and real[shared].drop(columns=num).equals(perm[shared].drop(columns=num)), \
        f'arms without T and comparators must not change: max |real - permuted| {same}'
    cols = [col for col in perm if col not in shared]
    data = real.join(perm[cols].rename(columns=lambda col: col + 'perm'))
    res = t2.summarize(data, PERM_CONTRASTS)
    res['note'] = '*perm: T features from the permuted herb -> monograph assignment (t1_controls.py, seed 20261122)'
    res.to_csv(RES / 'task2_permuted' / 'summary.tsv', sep='\t', index=False, float_format='%.8f')
    print(f'{len(num)} columns of M0, M2 and the comparators identical (max |difference| {same})')
    show = res[res.method.isin([f'{a}-{b}' for a, b in PERM_CONTRASTS]) & res.metric.isin(['auc', 'f1true', 'f1kmed', 'full_wjac'])]
    print(show[['metric', 'method', 'value', 'lo', 'hi']].to_string(index=False))


def sensitivity():
    rows = []
    for variant, out in [('default', RES / 'task2'), *((v, RES / 'task2_sens' / v) for v in SENS)]:
        t, paths = t2.load(out, CV, (0,))
        res = t2.summarize(t, SENS_CONTRASTS).set_index(['metric', 'method'])
        meta = [json.loads((p / 'done.json').read_text()) for p in paths]
        cand = np.array([m['candidates'] for m in meta])
        for a, b in SENS_CONTRASTS:
            row = dict(variant=variant, contrast=f'{a}-{b}')
            for metric in ('auc', 'f1true'):
                r = res.loc[(metric, f'{a}-{b}')]
                row.update({metric: r.value, f'{metric}_lo': r.lo, f'{metric}_hi': r.hi})
            row.update(n_lineages=int(r.n_lineages), n_formulas=len(t), candidates_mean=cand.mean(), candidates_min=int(cand.min()),
                       candidates_max=int(cand.max()), coverage=t.candidates_documented.sum() / t.documented.sum())
            rows.append(row)
    sens = pd.DataFrame(rows)
    sens['note'] = 'seed 0 x 5 folds; coverage = documented herbs of the evaluated held-out formulas that are candidates'
    sens.to_csv(RES / 'task2_sens' / 'summary.tsv', sep='\t', index=False, float_format='%.8f')
    print(sens.drop(columns='note').to_string(index=False))


if __name__ == '__main__':
    permuted()
    sensitivity()
