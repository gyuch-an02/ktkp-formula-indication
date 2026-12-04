#!/usr/bin/env python3
"""Compare dose ranks 1 and >=4 among monographed herbs in fully dosed formulas.

The outcome is whether a herb's monograph matches any documented formula indication.
Estimate the probability difference within the same herb across formulas, separately
by split, using a fixed-effects linear probability model and a lineage bootstrap.
"""

import os
from pathlib import Path
import sys

os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
N_BOOT = 2000


def observations():
    os.environ.update(KTKP_SPLIT='lineage', KTKP_MONO_SOURCE='all')
    os.environ.pop('KTKP_SPLIT_SALT', None)
    sys.path.insert(0, str(HERE))
    import analysis_static
    data = vars(analysis_static)

    matches = data['A3d']
    has_monograph = data['Hd'].any(axis=1)
    rows = []
    for formula in data['AF'].itertuples():
        if not formula.fully_dosed:
            continue
        herbs, doses = map(np.asarray, zip(*sorted(data['dose_of'][formula.preCd].items())))
        herb_ids = herbs.astype(int)
        if len(herb_ids) < 4 or not (np.isfinite(doses) & (doses > 0)).all():
            continue
        # Use the dose-share precision and tie tolerance from rules_tests.py.
        shares = (doses / doses.sum()).astype(np.float32).astype(float)
        ranks = 1 + (shares[None, :] > shares[:, None] + 1e-6).sum(axis=1)
        if ranks.max() < 4:
            continue
        indications = {data['ind_pos'][ind] for ind in data['ind_of'][formula.preCd]}
        l1, _, l3 = matches[np.ix_(sorted(indications), herb_ids)].any(axis=0).T
        assert not (l1 & ~l3).any()
        unique_rank1 = (ranks == 1).sum() == 1
        for i in np.flatnonzero(has_monograph[herb_ids] & ((ranks == 1) | (ranks >= 4))):
            rows.append((formula.preCd, formula.grp, formula.split, herb_ids[i], formula.primary_book,
                         len(herb_ids), min(len(indications), 3), unique_rank1, ranks[i] == 1, l1[i], l3[i]))
    return pd.DataFrame(rows, columns=['formula', 'lineage', 'split', 'herb', 'book', 'n_herbs',
                                       'n_ind_capped', 'unique_rank1', 'top', 'L1', 'L3'])


def rates(cell, weights, outcomes, n_strata):
    """Return low- and top-rank rates standardized by within-stratum rank overlap."""
    counts = np.bincount(cell, weights, minlength=2 * n_strata).reshape(-1, 2)
    total = counts.sum(axis=1)
    overlap = counts.prod(axis=1) / np.maximum(total, 1)
    if overlap.sum() == 0:
        return np.full((outcomes.shape[1], 2), np.nan)
    results = []
    for outcome in outcomes.T:
        matches = np.bincount(cell, weights * outcome, minlength=2 * n_strata).reshape(-1, 2)
        group_rates = matches / np.maximum(counts, 1)
        results.append(np.average(group_rates, weights=overlap, axis=0))
    return np.array(results)


def analyze(frame, split, variant, strata_columns):
    group = frame.groupby(strata_columns).top.transform('nunique')
    frame = frame[group == 2]
    stratum = frame.groupby(strata_columns).ngroup().to_numpy()
    lineage, clusters = pd.factorize(frame.lineage)
    top = frame.top.to_numpy()
    outcomes = frame[['L1', 'L3']].to_numpy()
    n_strata = len(np.unique(stratum))
    cells = 2 * stratum + top
    point = rates(cells, np.ones(len(frame)), outcomes, n_strata)
    verify_weights = top.astype(float) - frame.groupby(strata_columns).top.transform('mean').to_numpy()
    np.testing.assert_allclose(point[:, 1] - point[:, 0], verify_weights @ outcomes / (verify_weights @ top))

    rng = np.random.default_rng(20261120)
    probs = np.full(len(clusters), 1 / len(clusters))
    draws = np.array([rates(cells, rng.multinomial(len(clusters), probs)[lineage], outcomes, n_strata)
                      for _ in range(N_BOOT)])
    assert np.isfinite(draws).all()
    lo, hi = np.percentile(draws[:, :, 1] - draws[:, :, 0], [2.5, 97.5], axis=0)
    return [dict(split=split, variant=variant, match=match, value=point[i, 1] - point[i, 0],
                 lo=lo[i], hi=hi[i], rate_rank1=point[i, 1], rate_rank4plus=point[i, 0],
                 n_herbs=frame.herb.nunique(), n_strata=n_strata, n_formulas=frame.formula.nunique(),
                 n_lineages=len(clusters), n_rank1=top.sum(), n_rank4plus=(~top).sum())
            for i, match in enumerate(('L1', 'L3'))]


def main():
    frame = observations()
    rows = []
    for split, part in frame.groupby('split'):
        rows += analyze(part, split, 'herb', ['herb'])
        rows += analyze(part[part.unique_rank1], split, 'unique_rank1', ['herb'])
        rows += analyze(part, split, 'herb_book_size', ['herb', 'book', 'n_herbs', 'n_ind_capped'])
    out = pd.DataFrame(rows)
    out.to_csv(HERE / 'results/rules/dose_within_herb.tsv', sep='\t', index=False, float_format='%.8g')
    print(out.to_string(index=False))


if __name__ == '__main__':
    main()
