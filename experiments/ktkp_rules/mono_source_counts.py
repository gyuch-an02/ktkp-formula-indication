#!/usr/bin/env python3
"""Formula counts of the monograph-source restriction (step3_round1_run.sh batch2): test formulas with candidate rows
and test formulas with a defined per-formula AUC, per source and candidate set. Writes results/step3/h1_monograph_source_counts.tsv."""
import pickle
from pathlib import Path

import pandas as pd

S3 = Path(__file__).resolve().parent / 'results' / 'step3'
rows = []
for setname in 'bc':
    for source in ('dongui', 'textbook'):
        x = pickle.load(open(S3 / '_work' / f'xs_A_{setname}_h1_mono_{source}.pkl', 'rb'))
        meta = x['meta']['indic_formula']
        valid = {v['res']['n_valid_formulas'] for v in x['ablation'].values()}
        assert len(valid) == 1      # every arm, learner and seed scores the same rows
        rows.append(dict(set=setname, monograph_source=source, n_test_formulas_with_candidates=meta['n_eval_formulas'],
                         n_test_lineages=meta['n_eval_lineages'], n_test_formulas_with_auc=valid.pop()))
pd.DataFrame(rows).to_csv(S3 / 'h1_monograph_source_counts.tsv', sep='\t', index=False)
