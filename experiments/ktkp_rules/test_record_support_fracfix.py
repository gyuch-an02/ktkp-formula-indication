#!/usr/bin/env python3
"""Test of the fixed-candidate learning curve (record_support_fracfix_run.sh outputs) on one split: seed 1, fold 2.

From the raw tables (formula.tsv, formula_herb.tsv, herb.tsv, formula_ind.tsv), with the folds and the nested lineage subsample
rederived from the lineage codes (no step3_models): (1) the 10% candidate sets (indications of >= 5 analysis formulas and herbs
of >= 5 analysis formulas of the 10% fitting lineages) equal the lists written by the 10% run and by the 100% run (and by the 25%
and 50% runs), both tasks; (2) at every fraction no held-out formula's lineage is a fitting lineage, every held-out formula is in
the held-out fold, and the fitting-lineage counts of the runs equal the rederived subsample.

    python test_record_support_fracfix.py     (exit code 1 on any failure)
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TABLES = HERE.parents[1] / 'data' / 'ktkp_api' / 'tables'
RES = HERE / 'results'
SEED, FOLD, FRACS = 1, 2, ('0.1', '0.25', '0.5', '1.0')

rd = lambda name, cols: pd.read_csv(TABLES / f'{name}.tsv', sep='\t', dtype=str, keep_default_na=False, usecols=cols)
f = rd('formula', ['preCd', 'ind_known', 'n_ind', 'n_herbs_in_mat', 'lineage', 'split_lineage'])
f = f[(f.ind_known == '1') & (f.n_ind.astype(int) > 0) & (f.n_herbs_in_mat.astype(int) > 0)]   # analysis set (analysis.py)
known = set(rd('herb', ['medCd']).medCd)
fh = rd('formula_herb', ['preCd', 'medCd'])
H = fh[fh.medCd.isin(known)].groupby('preCd').medCd.agg(frozenset).to_dict()
I = rd('formula_ind', ['preCd', 'disCd']).groupby('preCd').disCd.agg(frozenset).to_dict()
lin = dict(zip(f.preCd, f.lineage))
codes = np.unique(f.lineage)                                                         # lineage ids (analysis.py fam_codes)
key = dict(zip(codes, np.random.default_rng(20261122).permutation(len(codes))))       # subsample order (outer_cv.setup)
train = np.unique(f.lineage[f.split_lineage == 'train'])
fold = dict(zip(train[np.random.default_rng(20261119 + 1000 * SEED + 7).permutation(len(train))], np.arange(len(train)) % 5))
fitting = sorted((c for c in train if fold[c] != FOLD), key=key.get)
sub = {fr: set(fitting[:int(round(float(fr) * len(fitting)))]) for fr in FRACS}
ref = [p for p in f.preCd if lin[p] in sub['0.1']]
n_d = collections.Counter(e for p in ref for e in I.get(p, ()))
n_h = collections.Counter(h for p in ref for h in H.get(p, ()))
want = dict(candidate_indications=sorted(e for e, k in n_d.items() if k >= 5), query_vocabulary=sorted(e for e, k in n_d.items() if k >= 5),
            candidate_herbs=sorted(h for h, k in n_h.items() if k >= 5))

ok = True
for task, folder, table, meta in (('task1', 'outer_cv_fracfix', 'a.tsv.gz', 'a.json'), ('task2', 'task2_fracfix', 'formulas.tsv.gz', 'done.json')):
    for fr in FRACS:
        d = RES / folder / fr / '_work' / f's{SEED}_f{FOLD}'
        m = json.loads((d / meta).read_text())
        for name in [k for k in want if k in m]:
            same = sorted(m[name]) == want[name]
            ok &= same
            print(('PASS ' if same else 'FAIL ') + f'{task} {fr}: {name} ({len(m[name])}) = brute-force 10% set ({len(want[name])})')
        t = pd.read_csv(d / table, sep='\t', dtype={'formula': str, 'lineage': str})
        held = t.formula.map(lin)
        good = (held == t.lineage).all() and not set(held) & sub[fr] and all(fold.get(c) == FOLD for c in held) \
            and m['fitting_lineages'] == len(sub[fr]) and m['cand_lineages'] == len(sub['0.1'])
        ok &= good
        print(('PASS ' if good else 'FAIL ') + f'{task} {fr}: {len(t)} held-out formulas of {held.nunique()} lineages, none among the '
              f'{len(sub[fr])} fitting lineages (run: {m["fitting_lineages"]}); all in fold {FOLD}')
sys.exit(0 if ok else 1)
