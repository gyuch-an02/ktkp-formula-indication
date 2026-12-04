#!/usr/bin/env python3
"""Cross-fitting test of the label statistics of fitting rows (outer_cv.py, seed 0, fold 0, set a).

step3_models.label_stats_oof gives the training formulas of inner lineage group j statistics computed from the other four groups only.
The labels of every training formula of group 0 are replaced by random indications (same number per formula) and the statistics are
recomputed. The statistics (every formula x indication cell) and the assembled features of group 0's own fitting rows must not change;
those of the other groups' fitting rows and of the held-out rows must change, because group 0 is part of their references.
(test_outer_cv_fold_local.py perturbs held-out labels only.)

    python test_outer_cv_crossfit.py     (about 10 min on 3 CPU threads; writes results/outer_cv_crossfit/; exit code 1 on any failure)
"""
import os
import sys

os.environ.update(STEP3_DEVICE='cpu', STEP3_THREADS='3', OMP_NUM_THREADS='3', OPENBLAS_NUM_THREADS='3', MKL_NUM_THREADS='3',
                  OMP_WAIT_POLICY='PASSIVE')   # the settings of the outer CV run
import numpy as np
import pandas as pd

import outer_cv

SEED, FOLD, GROUP = 0, 0, 0


def main():
    s, train, valid, vocab, st0, _ = outer_cv.setup(SEED, FOLD, 'outer_cv_crossfit')
    fams = np.unique(s.fam_id[train])     # inner groups, written out independently of label_stats_oof
    fo = {f: j % 5 for j, f in enumerate(np.random.default_rng(s.SEED + 31 * SEED + 3).permutation(fams))}
    inner = np.full(s.nF, -1)
    inner[train] = [fo[f] for f in s.fam_id[train]]
    ti, tv = outer_cv.fit_rows(s, np.flatnonzero(train & s.fd), vocab, 'a')     # fitting rows from the real labels
    own_rows, other_rows = inner[ti] == GROUP, inner[ti] == (GROUP + 1) % 5
    X0 = {k: s.assemble(ti[m], tv[m], st0, slots=True)[0] for k, m in (('own', own_rows), ('other', other_rows))}

    g = np.flatnonzero(train & (inner == GROUP))
    assert s.Yf is s.G['Yf'] and s.Y is s.G['Y'], 'one label array for step3_models and the analysis.py prefix'
    rng = np.random.default_rng(20261122)
    before = s.Y[g].copy()
    for i in g:
        k = max(int(s.Y[i].sum()), 1)
        s.Y[i] = False
        s.Y[i, rng.choice(s.nV, k, replace=False)] = True
    s.Yf[g] = s.Y[g]
    st1 = s.label_stats_oof(train, valid, SEED)

    rows = []
    add = lambda check, ok, note: rows.append(dict(check=check, passed=bool(ok), note=note))
    groups = dict(own=train & s.fd & (inner == GROUP), other=train & s.fd & (inner >= 0) & (inner != GROUP), heldout=valid & s.fd)
    for key in st0:
        if key == 'pop':      # herb popularity: no labels, the same everywhere
            add('herb popularity unchanged', np.array_equal(st0[key], st1[key], equal_nan=True), '')
            continue
        frac = {k: float(((st0[key][m] != st1[key][m]) & ~(np.isnan(st0[key][m]) & np.isnan(st1[key][m]))).mean()) for k, m in groups.items()}
        add(f'{key}: fitting rows of group {GROUP} unchanged', frac['own'] == 0, f"{int(groups['own'].sum())} formulas x {s.nV} terms")
        add(f'{key}: fitting rows of the other groups change', frac['other'] > 0, f"{frac['other']:.4f} of cells differ")
        add(f'{key}: held-out rows change', frac['heldout'] > 0, f"{frac['heldout']:.4f} of cells differ")
    X1 = {k: s.assemble(ti[m], tv[m], st1, slots=True)[0] for k, m in (('own', own_rows), ('other', other_rows))}
    add(f'assembled features of the fitting rows of group {GROUP} unchanged', np.array_equal(X0['own'], X1['own'], equal_nan=True),
        f"{int(own_rows.sum())} rows x {X0['own'].shape[1]} columns")
    differ = int((~((X0['other'] == X1['other']) | (np.isnan(X0['other']) & np.isnan(X1['other'])))).any(0).sum())
    add(f'assembled features of the fitting rows of group {(GROUP + 1) % 5} change', differ > 0, f'{differ} columns differ')
    changed = (before != s.Y[g]).any(1)
    add('perturbation changed the labels of the group', changed.mean() > 0.9, f'{int(changed.sum())} of {len(g)} training formulas relabelled')

    df = pd.DataFrame(rows)
    df.to_csv(outer_cv.HERE / 'results' / 'outer_cv_crossfit' / 'crossfit_test.tsv', sep='\t', index=False)
    for r in rows:
        print('PASS' if r['passed'] else 'FAIL', r['check'], r['note'], sep='  ')
    sys.exit(0 if df.passed.all() else 1)


if __name__ == '__main__':
    main()
