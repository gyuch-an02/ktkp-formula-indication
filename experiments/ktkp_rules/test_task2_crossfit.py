#!/usr/bin/env python3
"""Cross-fitting test of the label statistics of Task 2 fitting rows (task2_formula.py, seed 0, fold 0).

task2_formula.oof_stats gives the fitting formulas of inner lineage group j statistics computed from the other four groups only.
Task 2's labels are the herbs: the documented herbs of every fitting formula of group 0 are replaced by random candidate herbs
(same number per formula, dose shares carried along; the formula's efficacy-term and compound profiles are rebuilt from the new
herbs) and the statistics are recomputed. The statistics (every formula x candidate cell) and the assembled features of group 0's
own fitting rows must not change; those of the other groups' fitting rows and of the held-out rows must change, because group 0 is
part of their references. Indication prevalence (b_prev_*) uses no herb and must not change anywhere.
(test_task2_fold_local.py perturbs held-out herbs only.)

    python test_task2_crossfit.py     (a few minutes on 3 CPU threads; writes results/task2_crossfit/; exit code 1 on any failure)
"""
import os
import sys

os.environ.update(STEP3_DEVICE='cpu', STEP3_THREADS='3', OMP_NUM_THREADS='3', OPENBLAS_NUM_THREADS='3', MKL_NUM_THREADS='3',
                  OMP_WAIT_POLICY='PASSIVE')   # the settings of the Task 2 runs
import numpy as np
import pandas as pd
import scipy.sparse as sp

import task2_formula as t2

SEED, FOLD, GROUP = 0, 0, 0
OUT = t2.HERE / 'results' / 'task2_crossfit'


def remap(M, rows, maps):
    """Copy of csr M with the column indices of each row in rows mapped by the matching dict in maps (values carried along)."""
    M = M.tocsr(copy=True)
    for i, mp in zip(rows, maps):
        sl = slice(M.indptr[i], M.indptr[i + 1])
        M.indices[sl] = [mp.get(x, x) for x in M.indices[sl]]
    M.has_sorted_indices = False
    M.sort_indices()
    return M


def main():
    c = t2.Ctx(SEED, FOLD, 'task2_crossfit/_work')
    s = c.s
    fams = np.unique(s.fam_id[c.fit])     # inner groups, written out independently of oof_stats
    fo = {f: j % 5 for j, f in enumerate(np.random.default_rng(s.SEED + 31 * SEED + 5).permutation(fams))}
    g = np.array([fo[f] for f in s.fam_id[c.fit]])
    st0, held0, _ = t2.oof_stats(c, SEED)
    r, j = t2.fit_pairs(c, SEED)                                      # fitting rows from the real herbs
    own_rows, other_rows = g[r] == GROUP, g[r] == (GROUP + 1) % 5
    X0 = {k: t2.assemble(c, c.fit, st0, r[m], j[m])[0] for k, m in (('own', own_rows), ('other', other_rows))}

    tg = c.fit[g == GROUP]
    rng = np.random.default_rng(20261122)
    nh = len(c.hv)
    maps = []
    for i in tg:                                                      # candidate herb x -> random candidate y, injective per formula
        old = c.XH[i].indices
        maps.append(dict(zip(old, rng.choice(nh, len(old), replace=False))))
    before = c.XH[tg].copy()
    c.XH, c.W = remap(c.XH, tg, maps), remap(c.W, tg, maps)
    full = [{c.hv[a]: c.hv[b] for a, b in mp.items()} for mp in maps]   # the same map on herb indices of the full incidence
    Xn = remap(s.X, tg, full)
    assert np.array_equal(np.asarray(Xn.sum(1)).ravel(), np.asarray(s.X.sum(1)).ravel())
    zef, zc = s.ZEF, s.ZC
    s.ZEF = ((Xn @ s.EFT) > 0).astype(np.float32).tocsr()
    s.ZEF.sort_indices()
    s.ZC = s.chem_features.profiles(Xn, s.CH)
    s.ZC.sort_indices()
    ok_rebuild = (abs(((s.X @ s.EFT) > 0).astype(np.float32) - zef).sum() == 0 and abs(s.chem_features.profiles(s.X, s.CH) - zc).sum() == 0)
    st1, held1, _ = t2.oof_stats(c, SEED)

    rows = []
    add = lambda check, ok, note: rows.append(dict(check=check, passed=bool(ok), note=note))
    add('efficacy-term and compound profiles rebuilt from the herbs as in step3_models', ok_rebuild, '')
    differ = lambda a, b: (a != b) & ~(np.isnan(a) & np.isnan(b))
    groups = dict(own=g == GROUP, other=g != GROUP)
    for key in st0:
        a, b = np.broadcast_to(st0[key], st0[key].shape), np.broadcast_to(st1[key], st1[key].shape)
        frac = {k: float(differ(a[m], b[m]).mean()) for k, m in groups.items()}
        fh = float(differ(np.asarray(held0[key]), np.asarray(held1[key])).mean())
        if key.startswith('b_prev'):
            add(f'{key} (no herb): unchanged everywhere', frac['own'] == 0 and frac['other'] == 0 and fh == 0, '')
            continue
        add(f'{key}: fitting rows of group {GROUP} unchanged', frac['own'] == 0, f"{int(groups['own'].sum())} formulas x {nh} candidates")
        add(f'{key}: fitting rows of the other groups change', frac['other'] > 0, f"{frac['other']:.4f} of cells differ")
        add(f'{key}: held-out rows change', fh > 0, f'{fh:.4f} of cells differ')
    X1 = {k: t2.assemble(c, c.fit, st1, r[m], j[m])[0] for k, m in (('own', own_rows), ('other', other_rows))}
    add(f'assembled features of the fitting rows of group {GROUP} unchanged', np.array_equal(X0['own'], X1['own'], equal_nan=True),
        f"{int(own_rows.sum())} rows x {X0['own'].shape[1]} columns")
    n = int((~((X0['other'] == X1['other']) | (np.isnan(X0['other']) & np.isnan(X1['other'])))).any(0).sum())
    add(f'assembled features of the fitting rows of group {(GROUP + 1) % 5} change', n > 0, f'{n} columns differ')
    changed = np.asarray((abs(before - c.XH[tg]) > 0).sum(1)).ravel() > 0
    add('perturbation changed the herbs of the group', changed.mean() > 0.9, f'{int(changed.sum())} of {len(tg)} fitting formulas')

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / 'crossfit_test.tsv', sep='\t', index=False)
    for x in rows:
        print('PASS' if x['passed'] else 'FAIL', x['check'], x['note'], sep='  ')
    sys.exit(0 if df.passed.all() else 1)


if __name__ == '__main__':
    main()
