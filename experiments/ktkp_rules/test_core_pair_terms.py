#!/usr/bin/env python3
"""Related test of the pair-term leak fix in core.py (seed 0, M = 5, L = 5).

The earlier comparison counted the pair terms of model B on all train formulas, so the labels of each validation fold
helped choose the terms that were then scored on that fold. core.py now counts the terms of CV fold k on the training
folds only. This test checks, on the real data:
1. For every fold k: permuting the labels among the held-out formulas (validation fold k and the test formulas) leaves
   the terms counted on the training folds unchanged, while the terms counted on all train change (the old counting
   would have seen the permutation); the saved run (results/additivity/_work/core_m5_l5_s0.pkl) used the
   training-fold terms in its CV.
2. Pair scale 0: model B's design is model A's, its summed CV log-loss equals model A's for each checked indication, its test
   predictions equal model A's and every pair coefficient is exactly +0; scale 0.25 changes the CV log-loss (the pair
   columns are used). The saved runs with scale 0 have identical A and B test predictions.

    python test_core_pair_terms.py    (exit code 1 on any failure) -> results/additivity/core_pair_terms_test.tsv
"""
import glob
import os
import pickle
import sys

import numpy as np
import pandas as pd

for v in ('CORE_PLANT', 'CORE_DENSE', 'CORE_LIMIT', 'CORE_FIXC', 'CORE_M', 'CORE_L'):
    os.environ.pop(v, None)
sys.argv = sys.argv[:1]   # core.py takes the seed from argv: seed 0
import core as c          # noqa: E402  data, shared columns, folds and functions; the comparison itself runs only as a script

OUT = 'results/additivity'
rows = []


def add(check, ok, note=''):
    rows.append(dict(check=check, passed=bool(ok), note=note))
    print('PASS' if ok else 'FAIL', check, f'({note})' if note else '', flush=True)


n_terms = lambda t: sum(map(len, t.values()))
saved = pickle.load(open(f'{OUT}/_work/core_m5_l5_s0.pkl', 'rb'))
Y, rng = c.Y, np.random.default_rng(20261121)
all_real = c.terms_dict(c.tr)
for k in range(5):
    held = np.concatenate([c.tr[c.folds == k], c.te])
    Y2 = Y.copy(); Y2[held] = Y[rng.permutation(held)]
    real = c.terms_dict(c.tr[c.folds != k])
    c.Y = Y2
    try:
        pert, pert_all = c.terms_dict(c.tr[c.folds != k]), c.terms_dict(c.tr)
    finally:
        c.Y = Y
    changed = int((Y2[held] != Y[held]).any(1).sum())
    add(f'fold {k}: training-fold terms unchanged by the held-out labels', real == pert,
        f'{n_terms(real)} terms; labels changed in {changed} of {len(held)} held-out formulas')
    add(f'fold {k}: all-train terms change (old counting)', pert_all != all_real, f'{n_terms(all_real)} -> {n_terms(pert_all)} terms')
    add(f'fold {k}: saved run used the training-fold terms in CV', saved['terms_fold'][k] == real)

E, EB, CA = saved['E'], saved['EB'], saved['CA']
es = np.array([e for e in E[EB] if all(int(e) in t for t in saved['terms_fold'])][:4])   # terms in every fold
c.terms_fold = saved['terms_fold']
Xb, Ys, Cs, Ps = c.chunk_args(es)
Pn = c.chunk_args(es, nested=True)[3]
same = True
for i in range(len(es)):
    XB0, XA = c.design(Xb, Cs[:, i], Ps[i], 0), c.design(Xb, Cs[:, i], None, 0)
    same &= XB0.shape == XA.shape and (XB0 != XA).nnz == 0
add('scale 0: model B design equals model A design', same, f'{len(es)} indications')
lossA = c.cv_chunk(Xb, Ys, Cs, Pn, [CA], 'A', None, c.tr, c.folds)[0]
lossB = c.cv_chunk(Xb, Ys, Cs, Pn, [0.0, 0.25], 'B', CA, c.tr, c.folds)[0]
add('scale 0: CV log-loss of B equals A, per indication', np.array_equal(lossB[:, 0], lossA[:, 0]))
add('scale 0.25: CV log-loss of B differs from A', bool((lossB[:, 1] != lossA[:, 0]).all()),
    'B - A: ' + ', '.join(f'{x:+.2f}' for x in lossB[:, 1] - lossA[:, 0]))
PA, PB, _, coefs = c.final_chunk(Xb, Ys, Cs, Ps, CA, 0.0, c.tr, c.te)
add('scale 0: test predictions of B equal A', np.array_equal(PA, PB))
add('scale 0: every pair coefficient is exactly +0',
    len(coefs) == len(es) and all(len(cf) == P.shape[1] and not cf.any() and not np.signbit(cf).any() for cf, P in zip(coefs, Ps)))
for f in sorted(glob.glob(f'{OUT}/_work/core_*.pkl')):
    s = pickle.load(open(f, 'rb'))
    if s['sB'] == 0:
        add(f'saved {os.path.basename(f)}: scale 0 and B test predictions equal A', np.array_equal(s['PA'], s['PB']))

df = pd.DataFrame(rows)
df.to_csv(f'{OUT}/core_pair_terms_test.tsv', sep='\t', index=False)
sys.exit(0 if df.passed.all() else 1)
