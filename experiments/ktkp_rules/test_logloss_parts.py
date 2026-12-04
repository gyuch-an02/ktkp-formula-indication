#!/usr/bin/env python3
"""Hand-example tests of logloss_parts.py (DESIGN 7 (c)): the split of the log loss into the base and within parts, the frequency thirds, and the
case the split is for (a model that knows only each candidate's rate lowers the log loss with no Label-AUC). No KTKP data; seconds.

    python test_logloss_parts.py     (exit code 1 on any failure)
"""
import sys

import numpy as np

import logloss_parts as lp
import simple_features as sf

checks = []


def check(name, ok):
    checks.append((name, bool(ok)))


rng = np.random.default_rng(0)
S = rng.normal(size=(40, 6)).astype(np.float32)
P = rng.random((40, 6)) < 0.3
ab = (1.2, -0.4)
total, base = lp.parts(S, P, ab)
check('total is simple_features.log_loss_bits entry by entry', np.allclose(total, sf.log_loss_bits(S, P, ab)))
p = 1 / (1 + np.exp(-(ab[0] * S.astype(np.float64) + ab[1])))
q = p.mean(0)
check('base is the log loss of the column mean of the calibrated probabilities', np.allclose(base, np.where(P, -np.log2(q), -np.log2(1 - q))))

# a score constant within each candidate (column): no formula-to-formula difference, so within = 0 and Label-AUC = 0.5 for every candidate
rate = P.mean(0)
Sc = np.broadcast_to(np.log(rate / (1 - rate)), P.shape).astype(np.float64)
tc, bc = lp.parts(Sc, P, (1.0, 0.0))
lin, M = np.arange(len(P)), np.ones((1, len(P)))
check('a per-candidate constant score: within part 0', np.allclose(tc - bc, 0))
check('a per-candidate constant score: Label-AUC 0.5', np.isclose(sf.label_auc(Sc, P, lin, M)[0][0], 0.5))
S1 = np.zeros_like(Sc) + np.log(P.mean() / (1 - P.mean()))                # one rate for every candidate (as B1)
check('...yet its log loss is below that of one rate for every candidate (the log-loss gain Label-AUC cannot see)',
      lp.parts(Sc, P, (1.0, 0.0))[0].sum() < lp.parts(S1, P, (1.0, 0.0))[0].sum())

# a score that separates the formulas within a candidate lowers the within part and raises Label-AUC
Ss = np.where(P, 1.0, -1.0) + Sc
ts, bs = lp.parts(Ss, P, (1.0, 0.0))
check('separating scores: within part below 0 and Label-AUC 1', (ts - bs).sum() < 0 and np.isclose(sf.label_auc(Ss, P, lin, M)[0][0], 1.0))

# thirds: equal counts in the order of (share, key), least frequent first; ties broken by the key
share = np.array([0.5, 0.1, 0.1, 0.3, 0.2, 0.1, 0.4])
key = np.array(['g', 'c', 'a', 'f', 'd', 'b', 'e'])
th = lp.thirds(share, key)
check('thirds: thirds by (share, key) whose sizes differ by at most one',
      th.tolist() == [2, 0, 0, 1, 1, 0, 2] and np.bincount(th).tolist() == [3, 2, 2])

# by_seed: per seed the mean over the folds of the split differences A - B (all candidates only)
import pandas as pd
rows = [dict(folder='f', run='cv', seed=sd, fold=k, model=m, subset=sub, label_auc=v + (0.1 if sub != 'all' else 0), logloss=-v)
        for sd, base_ in ((0, 0.5), (1, 0.6)) for k in (0, 1) for m, v in ((m_, base_ + (0.01 * (k + 1) * (sd + 1) if m_ == 'B3+C' else 0)) for m_ in lp.MODELS)
        for sub in ('all', 'rare')]
bs = pd.DataFrame(lp.by_seed(pd.DataFrame(rows))).set_index(['seed', 'contrast'])
check('by_seed: the fold mean of the split differences per seed, the all-candidate rows only',
      np.isclose(bs.loc[(0, 'B3+C - B3'), 'label_auc'], 0.015) and np.isclose(bs.loc[(1, 'B3+C - B3'), 'label_auc'], 0.03)
      and np.isclose(bs.loc[(1, 'B3+C - B3'), 'logloss'], -0.03) and np.isclose(bs.loc[(0, 'B3+H - B3'), 'label_auc'], 0) and len(bs) == 2 * len(lp.CONTRASTS))

for name, ok in checks:
    print(('PASS ' if ok else 'FAIL ') + name)
print(f'{sum(ok for _, ok in checks)} / {len(checks)} passed')
sys.exit(0 if all(ok for _, ok in checks) else 1)
