#!/usr/bin/env python3
"""Task 1 evaluated populations per seed, from the saved per-formula tables (set a): formulas scored, and formulas with AUC and AP
defined (at least one documented indication among the candidates). Output: results/outer_cv/populations.tsv.
Run: python t1_populations.py
"""
import csv
import gzip
from pathlib import Path

OUT = Path(__file__).resolve().parent / 'results' / 'outer_cv'
rows = []
for run, folds in (('cv', range(5)), ('test', ['test'])):
    for seed in (0, 1, 2):
        n = auc = 0
        for k in folds:
            with gzip.open(OUT / '_work' / f's{seed}_f{k}' / 'a.tsv.gz', 'rt', encoding='utf-8') as fh:
                for r in csv.DictReader(fh, delimiter='\t'):
                    n += 1
                    auc += r['auc_M0'] not in ('', 'nan', 'NaN')
        rows += [(run, seed, 'formulas scored', n), (run, seed, 'formulas with AUC and AP defined', auc)]
with open(OUT / 'populations.tsv', 'w', encoding='utf-8', newline='') as fh:
    w = csv.writer(fh, delimiter='\t'); w.writerow(['run', 'seed', 'quantity', 'value']); w.writerows(rows)
print(*rows, sep='\n')
