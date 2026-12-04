#!/usr/bin/env python3
"""Data description of the KTKP analysis set for the manuscript: results/data/summary.tsv (quantity, value).

Counts of the KTKP download, the analysis set and its lineage split, doses, vocabulary, monograph and compound coverage,
and the candidate herbs of Task 2, all from the tables and from step3_models' analysis set (primary lineage split).
Run: python data_summary.py   (about 1 min)
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault('STEP3_OUT', 'data/_prefix')
os.environ['KTKP_SPLIT'] = 'lineage'
import step3_models as s  # noqa: E402

OUT = Path(__file__).resolve().parent / 'results' / 'data'
OUT.mkdir(parents=True, exist_ok=True)
T = s.G['T']
cov = json.load(open(f'{T}/coverage_summary.json', encoding='utf-8'))
rows = []
add = lambda k, v: rows.append((k, v))
add('ktkp_formulas', cov['formulas_listed'] if 'formulas_listed' in cov else cov['formulas_with_detail'])
add('ktkp_formulas_with_detail', cov['formulas_with_detail'])
add('ktkp_herbs', cov['herbs_fetched'])
add('ktkp_diseases', cov['diseases_listed'])
add('herbs_with_monograph_ind', cov['herbs_with_monograph_ind'])
add('herbs_with_compounds', cov['herbs_with_compounds'])
add('herb_compound_links', cov['herb_compound_links'])
add('compound_records', cov['compound_records'])
add('compounds_linked_without_record', len(cov['compounds_linked_without_record']))
chem = pd.read_csv(f'{T}/chem.tsv', sep='\t', dtype=str, keep_default_na=False)
add('compound_classes', chem.clss.nunique())

train, test = s.spl == 'train', s.spl == 'test'
add('analysis_formulas', s.nF)
add('train_formulas', int(train.sum()))
add('test_formulas', int(test.sum()))
add('train_lineages', len(np.unique(s.fam_id[train])))
add('test_lineages', len(np.unique(s.fam_id[test])))
add('fully_dosed', int(s.fd.sum()))
add('fully_dosed_train', int((s.fd & train).sum()))
add('fully_dosed_test', int((s.fd & test).sum()))
add('vocabulary_train5', s.nV)
herbs_per = np.asarray(s.X.sum(1)).ravel()
ind_per = np.array([len(set(s.G['ind_of'][p])) for p in s.AF.preCd])
add('herbs_per_formula_mean', round(float(herbs_per.mean()), 2))
add('herbs_per_formula_median', float(np.median(herbs_per)))
add('indications_per_formula_mean', round(float(ind_per.mean()), 2))
add('indications_per_formula_median', float(np.median(ind_per)))
add('documented_pairs', int(ind_per.sum()))
add('books', s.AF.primary_book_name.nunique())
add('year_min', int(np.nanmin(s.AF.earliest_year)))
add('year_max', int(np.nanmax(s.AF.earliest_year)))
used = np.asarray(s.X[np.flatnonzero(train)].sum(0)).ravel()
for k in (5, 20):
    hs = used >= k
    add(f'herbs_in_{k}_train', int(hs.sum()))
    add(f'herbs_in_{k}_train_with_compounds', round(float(s.CH['has'][hs].mean()), 4))
    add(f'herbs_in_{k}_train_with_compounds_usage', round(float((used * s.CH['has'])[hs].sum() / used[hs].sum()), 4))
    add(f'herbs_in_{k}_train_with_monograph', round(float((s.NMONO[hs] > 0).mean()), 4))
# how far compound sets stand in for herb identity: herbs (>= 5 train formulas, with compounds) whose compound set equals another's,
# and compounds of those herbs that are linked to exactly one of them
hs = np.flatnonzero((used >= 5) & (s.CH['has'] > 0))
HCu = (s.CH['HC'][hs] > 0).astype(np.int8).tocsr(); HCu.sort_indices()
sets = pd.Series([HCu[i].indices.tobytes() for i in range(len(hs))])
add('herbs_in_5_train_compound_herbs', len(hs))
add('herbs_in_5_train_compound_set_shared', int(sets.duplicated(keep=False).sum()))
per = np.asarray(HCu.sum(0)).ravel()
add('compounds_of_herbs_in_5_train', int((per > 0).sum()))
add('compounds_of_herbs_in_5_train_single_herb', int((per == 1).sum()))
col = {n: j for j, n in enumerate(s.CHEM_SUM_NAMES)}
covf = s.CHEM_SUM[:, col['chem_herb_coverage']]
add('formulas_with_compound', int((np.diff(s.ZC.indptr) > 0).sum()))
add('formula_compound_coverage_mean', round(float(covf.mean()), 4))
add('formula_compound_coverage_median', round(float(np.median(covf)), 4))
add('formula_compounds_median', float(np.median(s.CHEM_SUM[:, col['chem_n_compounds']])))
add('formula_compound_coverage_ge08', round(float((covf >= 0.8).mean()), 4))
# documented pairs listed by a constituent monograph (L3), over all documented indications of the analysis set
listed = 0
for i, p in enumerate(s.AF.preCd):
    v = [s.G['ind_pos'].get(d) for d in set(s.G['ind_of'][p])]
    hs = s.X[i].indices
    listed += sum(1 for x in v if x is not None and (s.A3d[x, hs, 2] > 0).any())
add('documented_pairs_listed_by_constituent_monograph', listed)
pd.DataFrame(rows, columns=['quantity', 'value']).to_csv(OUT / 'summary.tsv', sep='\t', index=False)
print(pd.DataFrame(rows, columns=['quantity', 'value']).to_string(index=False))
