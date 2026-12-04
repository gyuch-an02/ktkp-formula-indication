#!/usr/bin/env python3
"""Checks of pair_followup.py on seed 0, fold 0 (exit code 1 on any failure):
  (1) no evaluation pair co-occurs in a training-fold formula, every unseen candidate pair is an evaluation pair, and the
      positives are exactly the evaluation pairs that co-occur in a held-out formula (brute force over the formula herb lists);
  (2) label locality: the herbs of the formulas of inner group g are replaced by random candidate herbs (same number per
      formula); group g's fitting pairs and features do not change (every g), its labels do, and the fitting pairs or
      features of the next group change (g is part of its reference, so the perturbation has an effect);
  (3) brute-force recomputation of e_aa and c_jac for 50 random evaluation pairs from the raw formula herb lists and the KTKP
      herb_chem.tsv / chem.tsv tables;
  (4) test split (seed 0): no evaluation pair co-occurs in a formula of the training lineages (brute force over their herb lists);
  (5) the bootstrap metric wauc_ap equals sklearn's roc_auc_score / average_precision_score with sample weights on random
      scores with ties.
    python test_pair_followup.py
"""
import itertools
import os
import sys

for k, v in dict(STEP3_DEVICE='cpu', STEP3_THREADS='3', OMP_NUM_THREADS='3', OPENBLAS_NUM_THREADS='3', MKL_NUM_THREADS='3',
                 CUDA_VISIBLE_DEVICES='').items():
    os.environ.setdefault(k, v)
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import pair_followup as pf

rows = []


def check(name, ok, note=''):
    rows.append((bool(ok), name, note))
    print('PASS' if ok else 'FAIL', name, note, sep='  ', flush=True)


def pairs_of(c, formulas):
    """Candidate pairs (positions in c.hv) co-occurring in the given formulas, from the raw formula herb lists."""
    pos_of = {h: j for j, h in enumerate(c.hv)}
    out = set()
    for i in formulas:
        hs = sorted({pos_of[h] for h in c.s.herbs_of[c.s.AF.preCd.iloc[i]] if h in pos_of})
        out.update(itertools.combinations(hs, 2))
    return out


def main():
    c = pf.context(0, 0)
    s = c.s
    nh = len(c.hv)
    static = pf.static_features(c)
    a, b, Xe, ye = pf.pair_rows(c, c.fit_all, c.held_all, static)

    # (1) brute force over the formula herb lists
    train, held = pairs_of(c, c.fit_all), pairs_of(c, c.held_all)
    ev = list(zip(a.tolist(), b.tolist()))
    check('(1) no evaluation pair co-occurs in a training-fold formula', not (set(ev) & train), f'{len(ev)} evaluation pairs')
    check('(1) every unseen candidate pair is an evaluation pair', len(ev) + len(train) == nh * (nh - 1) // 2)
    check('(1) positives = evaluation pairs co-occurring in a held-out formula',
          np.array_equal(ye, np.array([p in held for p in ev])), f'{int(ye.sum())} positives')

    # (2) label locality of the fitting pairs
    real = pf.fitting_rows(c, static)
    XH0 = c.XH
    rng = np.random.default_rng(20261122)
    for g in range(pf.NGROUP):
        T = c.fit_all[c.inner == g]
        X = XH0.copy()
        for i in T:
            sl = slice(X.indptr[i], X.indptr[i + 1])
            X.indices[sl] = np.sort(rng.choice(nh, sl.stop - sl.start, replace=False))
        c.XH = X
        R = c.fit_all[c.inner != g]
        a1, b1, X1, y1 = pf.pair_rows(c, R, T, static)
        a0, b0, X0, y0 = real[g]
        h = (g + 1) % pf.NGROUP
        an, bn, Xn, _ = pf.pair_rows(c, c.fit_all[c.inner != h], c.fit_all[c.inner == h], static)
        c.XH = XH0
        same = np.array_equal(a0, a1) and np.array_equal(b0, b1) and np.array_equal(X0, X1, equal_nan=True)
        check(f'(2) group {g}: fitting pairs and features unchanged when its herbs are replaced', same,
              f'{len(a0)} pairs, {len(T)} formulas')
        check(f'(2) group {g}: labels change', not np.array_equal(y0, y1), f'{int(y0.sum())} -> {int(y1.sum())} positives')
        ar, br, Xr, _ = real[h]
        moved = not (np.array_equal(ar, an) and np.array_equal(br, bn) and np.array_equal(Xr, Xn, equal_nan=True))
        check(f'(2) group {g}: fitting pairs or features of group {h} change', moved, f'{len(ar)} -> {len(an)} pairs')

    # (3) brute-force e_aa and c_jac
    nbr = {j: set() for j in range(nh)}
    for x, z in train:
        nbr[x].add(z)
        nbr[z].add(x)
    tab = s.G['T']
    chem = set(pd.read_csv(f'{tab}/chem.tsv', sep='\t', dtype=str, keep_default_na=False).chemCd)
    links = pd.read_csv(f'{tab}/herb_chem.tsv', sep='\t', dtype=str, keep_default_na=False)
    comp = links[links.chemCd.isin(chem)].groupby('medCd').chemCd.agg(set).to_dict()
    med = s.herb.medCd.values[c.hv]
    ia, ic = pf.NAMES.index('e_aa'), pf.NAMES.index('c_jac')
    bad_aa = bad_c = 0
    for k in np.random.default_rng(7).choice(len(ev), 50, replace=False):
        x, z = ev[k]
        aa = sum(1 / np.log(len(nbr[w])) for w in nbr[x] & nbr[z])
        bad_aa += not np.isclose(Xe[k, ia], aa, rtol=1e-5, atol=1e-6)
        A, B = comp.get(med[x], set()), comp.get(med[z], set())
        cj = len(A & B) / len(A | B) if A and B else np.nan
        bad_c += not (np.isnan(cj) and np.isnan(Xe[k, ic]) or np.isclose(Xe[k, ic], cj, rtol=1e-5, atol=1e-6))
    check('(3) e_aa (Adamic-Adar) matches a brute-force recomputation on 50 random evaluation pairs', bad_aa == 0, f'{bad_aa} differ')
    check('(3) c_jac (compound Jaccard) matches a brute-force recomputation on 50 random evaluation pairs', bad_c == 0, f'{bad_c} differ')

    # (4) test split: evaluation pairs unseen in every formula of the training lineages
    ct = pf.context(0, 'test')
    at, bt, _, yt = pf.pair_rows(ct, ct.fit_all, ct.held_all, pf.static_features(ct))
    seen = pairs_of(ct, np.flatnonzero(s.spl == 'train'))
    check('(4) test split: no evaluation pair co-occurs in a training-lineage formula',
          not (set(zip(at.tolist(), bt.tolist())) & seen), f'{len(at)} evaluation pairs, {int(yt.sum())} positive')

    # (5) weighted AUC / AP of the bootstrap against sklearn
    dev = 0.0
    for _ in range(20):
        y = rng.random(2000) < 0.05
        sc, w = np.round(rng.random(2000) + 0.3 * y, 2), rng.integers(0, 4, 2000).astype(float)
        u, pl = np.unique(sc[y], return_inverse=True)
        lo = np.searchsorted(u, sc[~y])
        got = pf.wauc_ap(pl, 2 * lo + (u[np.minimum(lo, len(u) - 1)] == sc[~y]), w[y], w[~y], len(u))
        dev = max(dev, abs(got[0] - roc_auc_score(y, sc, sample_weight=w)), abs(got[1] - average_precision_score(y, sc, sample_weight=w)))
    check('(5) wauc_ap equals sklearn AUC / AP with sample weights and ties (20 random cases)', dev < 1e-12, f'max diff {dev:.1e}')
    sys.exit(0 if all(r[0] for r in rows) else 1)


if __name__ == '__main__':
    main()
