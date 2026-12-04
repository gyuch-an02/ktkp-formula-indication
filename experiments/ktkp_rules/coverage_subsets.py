#!/usr/bin/env python3
"""Task 1 source contrasts by compound coverage: formulas whose herbs all or mostly have KTKP compound links (share of herbs with
compounds >= 0.8) and the rest, for the lineage CV (set a) and the test lineages. Same per-formula tables, lineage weighting and
bootstrap as outer_cv.report(). Output: results/outer_cv/coverage_subsets.tsv.   Run: python coverage_subsets.py
"""
import os

import numpy as np
import pandas as pd

os.environ.setdefault('STEP3_OUT', 'outer_cv/_coverage_prefix')
os.environ['KTKP_SPLIT'] = 'lineage'
import outer_cv as oc  # noqa: E402
import step3_models as s  # noqa: E402

CONTRASTS = [('M3', 'M0'), ('M5', 'M1'), ('M6', 'M2'), ('M7', 'M4')]
cov = pd.Series(s.CHEM_SUM[:, s.CHEM_SUM_NAMES.index('chem_herb_coverage')], index=s.AF.preCd.to_numpy(str))
rows = []
for run, folds in (('cv', range(5)), ('test', ['test'])):
    parts = [pd.read_csv(p, sep='\t', dtype={'lineage': str, 'formula': str}).assign(seed=sd)
             for sd in oc.SEEDS for k in folds for p in [oc.OUT / '_work' / f's{sd}_f{k}' / 'a.tsv.gz'] if p.exists()]
    if not parts:
        continue
    data = pd.concat(parts, ignore_index=True)
    data['coverage'] = cov.reindex(data.formula).to_numpy()
    for name, mask in (('all', np.ones(len(data), bool)), ('coverage>=0.8', data.coverage >= 0.8), ('coverage<0.8', data.coverage < 0.8)):
        sub = data[mask]
        methods = list(oc.ARMS)
        summary, _ = oc.lineage_summary(sub, methods, CONTRASTS, {}, sorted(sub.seed.unique()))
        summary.insert(0, 'stratum', name)
        summary.insert(0, 'run', run)
        summary['formulas'] = sub.formula.nunique()
        rows.append(summary)
out = pd.concat(rows, ignore_index=True)
out.to_csv(oc.OUT / 'coverage_subsets.tsv', sep='\t', index=False, float_format='%.8f')
print(out[out.kind == 'contrast'][['run', 'stratum', 'method', 'formulas', 'auc', 'auc_lo', 'auc_hi', 'recall10', 'recall10_lo', 'recall10_hi']].round(4).to_string(index=False))
