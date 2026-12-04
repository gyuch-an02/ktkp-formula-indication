#!/usr/bin/env python3
"""Test of perm99.py: the permutation generator (t1_controls.permute) is deterministic, differs across seeds, keeps the pool of the
single permuted control (results/outer_cv_permuted/permutation.tsv), moves whole monograph records (herb.tsv monograph columns,
herb_ind.tsv and herb_eft.tsv rows) from donor[k] to pool[k] and so preserves their multisets, leaves every other herb and column
unchanged; and the one-sided p is (1 + #{null >= observed}) / (1 + K).

    python test_perm99.py     (exit code 1 on any failure)
"""
from collections import Counter

import numpy as np
import pandas as pd

import perm99
import t1_controls as t1c

rd = lambda n: pd.read_csv(t1c.TABLES / f'{n}.tsv', sep='\t', dtype=str, keep_default_na=False)
herb, hi, he = rd('herb'), rd('herb_ind'), rd('herb_eft')
rows = lambda t: Counter(map(tuple, t.drop(columns='medCd').to_numpy()))       # multiset of records without the herb code
by_herb = lambda t: {c: Counter(map(tuple, g.drop(columns='medCd').to_numpy())) for c, g in t.groupby('medCd')}

a, pool, donor = t1c.permute(perm99.seed(1))
b, pool_b, donor_b = t1c.permute(perm99.seed(1))
c, pool_c, donor_c = t1c.permute(perm99.seed(2))
assert all(a[n].equals(b[n]) for n in a) and (donor == donor_b).all(), 'deterministic'
assert (pool == pool_c).all() and not (donor == donor_c).all() and not a['herb'].equals(c['herb']), 'same pool, other assignment'
ref = pd.read_csv(t1c.RES / 'outer_cv_permuted' / 'permutation.tsv', sep='\t').set_index('quantity').value
assert len(pool) == ref['herbs_permuted'] == 1872, 'the pool of the single permuted control'
_, pool0, donor0 = t1c.permute(t1c.PERM_SEED)
assert int((pool0 == donor0).sum()) == ref['herbs_keeping_own_monograph'], 'PERM_SEED reproduces the single control'
assert sorted(donor) == sorted(pool), 'a permutation of the pool'

for tabs, pl, dn in ((a, pool, donor), (c, pool_c, donor_c)):
    h = tabs['herb']
    assert h.drop(columns=t1c.MONO_COLS).equals(herb.drop(columns=t1c.MONO_COLS)), 'codes and non-monograph columns unchanged'
    assert (h.loc[pl, t1c.MONO_COLS].to_numpy() == herb.loc[dn, t1c.MONO_COLS].to_numpy()).all(), 'pool[k] gets donor[k] columns'
    rest = np.setdiff1d(np.arange(len(herb)), pl)
    assert h.loc[rest].equals(herb.loc[rest]), 'herbs outside the pool unchanged'
    assert Counter(map(tuple, h[t1c.MONO_COLS].to_numpy())) == Counter(map(tuple, herb[t1c.MONO_COLS].to_numpy()))
    for new, old in ((tabs['herb_ind'], hi), (tabs['herb_eft'], he)):
        assert rows(new) == rows(old), 'multiset of monograph records preserved'
        bn, bo = by_herb(new), by_herb(old)
        code = herb.medCd.to_numpy()
        moved = {code[p]: code[d] for p, d in zip(pl, dn)}
        assert all(bn.get(x, Counter()) == bo.get(moved.get(x, x), Counter()) for x in set(bn) | set(bo) | set(moved)), \
            'each herb carries exactly its donor\'s records'

assert perm99.p_value([0.1, 0.2, 0.3], 0.2) == 3 / 4
assert perm99.p_value([0.1, 0.2, 0.3], 0.5) == 1 / 4
assert perm99.p_value(np.zeros(99), 0.01) == 0.01 and perm99.p_value(np.ones(99), 0.5) == 1.0
assert perm99.contrast(['x', 'x', 'y'], [1.0, 3.0, np.nan]) == 2.0 and perm99.contrast(['x', 'x', 'y'], [1.0, 3.0, 5.0]) == 3.5
print('test_perm99: all checks passed')
