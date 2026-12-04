#!/usr/bin/env python3
"""Record support, Part C (added 2026-11-22; exploratory, not in the manuscript; rules in results/record_support/README.md):
the learning curve of Part B with the candidate sets fixed at those of the 10% sample of each split.

Reads the refits of record_support_fracfix_run.sh (results/outer_cv_fracfix/<f>/_work, results/task2_fracfix/<f>/_work; seeds
0-2, folds 0-4, f = 0.1, 0.25, 0.5, 1.0; arms M0, M1k, M2, M4k). Per fraction: levels and contrasts M4k - M2, M1k - M0, M2 - M0
with the main report functions over the 15 splits (outer_cv.lineage_summary, task2_formula.summarize: lineage weighting, 2000
lineage-bootstrap draws), Task 1 AUC and Recall@10 over all documented indications (recall10_all) and over the documented
indications among the fixed candidates (recall10_cand), Task 2 AUC and f1true; the paired 10% - 100% difference of each contrast
on the common held-out formulas (record_support.paired_diff, shared draws); counts per fraction. Identity check: per split, the
candidate lists, the evaluated formulas, the AUC-defined formulas and the documented-candidate counts are equal at the four
fractions, Task 1 candidates = Task 2 query vocabulary, and the seed-0 10% tables equal Part B's (results/*_frac/0.1).

Usage: record_support_fracfix.py                            -> <dir>/summary.tsv, <dir>/identity_check.tsv for both tasks
       record_support_fracfix.py --default-check DIR1 DIR2  saved seed 0 fold 0 vs the default refits (knobs unset)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import record_support as rs     # asserts the knobs are unset; imports outer_cv and task2_formula

oc, t2, RES = rs.oc, rs.t2, rs.RES
FRACS = ('0.1', '0.25', '0.5', '1.0')
ARMS, CONTRASTS = rs.CURVE_ARMS, rs.CURVE_CONTRASTS
SPLITS = [(sd, k) for sd in rs.SEEDS for k in range(5)]
DIRS = {'task1': RES / 'outer_cv_fracfix', 'task2': RES / 'task2_fracfix'}
PARTB = {'task1': RES / 'outer_cv_frac' / '0.1', 'task2': RES / 'task2_frac' / '0.1'}
TABLE = {'task1': 'a.tsv.gz', 'task2': 'formulas.tsv.gz'}
META = {'task1': 'a.json', 'task2': 'done.json'}
CAND = {'task1': ('candidate_indications',), 'task2': ('query_vocabulary', 'candidate_herbs')}
DOCCAND = {'task1': 'reachable', 'task2': 'candidates_documented'}      # documented targets among the candidates


def load(task, frac):
    tabs, metas = [], []
    for sd, k in SPLITS:
        d = DIRS[task] / frac / '_work' / f's{sd}_f{k}'
        tabs.append(pd.read_csv(d / TABLE[task], sep='\t', dtype={'lineage': str, 'formula': str, 'copy_formula': str})
                    .assign(seed=sd, fold=k))
        metas.append(json.loads((d / META[task]).read_text()))
    return pd.concat(tabs, ignore_index=True), metas


def levels(task, t):
    """Levels and contrasts of the main report functions: (metric, method, value, lo, hi, n_lineages, seed0..2)."""
    seeds = sorted(t.seed.unique())
    if task == 'task2':
        res = t2.summarize(t, CONTRASTS)
        labels = [*ARMS, *(f'{a}-{b}' for a, b in CONTRASTS)]
        return res[res.metric.isin(['auc', 'f1true']) & res.method.isin(labels)][
            ['metric', 'method', 'value', 'lo', 'hi', 'n_lineages', *(f'seed{sd}' for sd in seeds)]]
    rows = []
    for den, data, keys in (('all', t, ('auc', 'recall10')), ('cand', t.assign(documented=t.reachable), ('recall10',))):
        res, _ = oc.lineage_summary(data, ARMS, CONTRASTS, {}, seeds)
        for r in res.to_dict('records'):
            for k in keys:
                rows.append(dict(metric=k if k == 'auc' else f'recall10_{den}', method=r['method'], value=r[k], lo=r[f'{k}_lo'],
                                 hi=r[f'{k}_hi'], n_lineages=r['n_lineages'], **{f'seed{sd}': r[f'{k}_seed{sd}'] for sd in seeds}))
    return pd.DataFrame(rows)


def counts(task, t, metas):
    m = pd.DataFrame(metas)
    n_cand = m.vocabulary if task == 'task1' else m.candidates
    out = dict(fit_lineages_per_split=m.fitting_lineages.mean(), fit_formulas_per_split=m.fit_formulas.mean(),
               candidates_per_split=n_cand.mean(), candidates_min=n_cand.min(), candidates_max=n_cand.max(),
               evaluated_per_seed=len(t) / t.seed.nunique(), auc_defined_per_seed=t.auc_M0.notna().sum() / t.seed.nunique(),
               coverage=t[DOCCAND[task]].sum() / t.documented.sum())
    if task == 'task2':
        out.update(query_vocabulary_per_split=m.vocabulary.mean(), kmed_per_split=m.kmed.mean())
    return out


def identity(task, tabs, metas, other):
    """Per split: equal candidates, evaluated formulas, AUC-defined formulas and documented-candidate counts at every fraction."""
    rows = []
    for i, (sd, k) in enumerate(SPLITS):
        ref = metas['0.1'][i]
        sel = {f: tabs[f][(tabs[f].seed == sd) & (tabs[f].fold == k)] for f in FRACS}
        n_split = ref['fit_lineages_split']
        row = dict(seed=sd, fold=k, candidates=len(ref[CAND[task][-1]]), evaluated=len(sel['0.1']),
                   candidates_equal=all(metas[f][i][c] == ref[c] for f in FRACS for c in CAND[task]),
                   task1_candidates_equal_task2_vocabulary=all(metas[f][i]['candidate_indications' if task == 'task1' else 'query_vocabulary']
                                                               == other[f][i]['query_vocabulary' if task == 'task1' else 'candidate_indications'] for f in FRACS),
                   formulas_equal=all(sel[f].formula.tolist() == sel['0.1'].formula.tolist() for f in FRACS),
                   auc_defined_equal=all((sel[f].auc_M0.notna().to_numpy() == sel['0.1'].auc_M0.notna().to_numpy()).all() for f in FRACS),
                   documented_candidates_equal=all((sel[f][DOCCAND[task]].to_numpy() == sel['0.1'][DOCCAND[task]].to_numpy()).all() for f in FRACS),
                   lineage_counts_ok=all(metas[f][i]['fitting_lineages'] == round(float(f) * n_split) and metas[f][i]['cand_lineages']
                                         == round(0.1 * n_split) and metas[f][i]['candfrac'] == 0.1 for f in FRACS))
        if sd == 0:   # Part B's 10% run of the same split (no candidate knob) must give the same table
            row['equals_part_b_10pct'] = ((PARTB[task] / '_work' / f's0_f{k}' / TABLE[task]).read_bytes()
                                         == (DIRS[task] / '0.1' / '_work' / f's0_f{k}' / TABLE[task]).read_bytes())
        rows.append(row)
    return pd.DataFrame(rows)


def report():
    data = {task: {f: load(task, f) for f in FRACS} for task in DIRS}
    ok = True
    for task, other in (('task1', 'task2'), ('task2', 'task1')):
        tabs = {f: v[0] for f, v in data[task].items()}
        metas = {f: v[1] for f, v in data[task].items()}
        ident = identity(task, tabs, metas, {f: v[1] for f, v in data[other].items()})
        ident.to_csv(DIRS[task] / 'identity_check.tsv', sep='\t', index=False)
        for c in [c for c in ident if c not in ('seed', 'fold', 'candidates', 'evaluated')]:
            v = ident[c].dropna().astype(bool)
            ok &= bool(v.all())
            print(('PASS ' if v.all() else 'FAIL ') + f'{task} identity {c}: {int(v.sum())}/{len(v)} splits', flush=True)
        rows = [levels(task, tabs[f]).assign(fraction=f, **counts(task, tabs[f], metas[f])) for f in FRACS]
        key = ['seed', 'formula']
        common = tabs['0.1'][key].merge(tabs['1.0'][key])
        assert len(common) == len(tabs['0.1']) == len(tabs['1.0']), 'the evaluated formulas must be the same at 10% and 100%'
        both = pd.concat([tabs[f].assign(frac=f) for f in ('0.1', '1.0')], ignore_index=True)
        diffs = {}
        for den, rows_ in (('all', both), ('cand', both.assign(documented=both.reachable) if task == 'task1' else None)):
            if rows_ is None:
                continue
            per, mean_cols, ratio_cols = rs.per_formula(task, rows_, CONTRASTS)
            for col, v in rs.paired_diff(per, 'frac', '0.1', '1.0', mean_cols, ratio_cols).items():
                metric, method = rs.col_label(col)
                if metric == 'recall10':
                    metric = f'recall10_{den}'
                elif den == 'cand':
                    continue
                diffs[metric, method] = v
        rows.append(pd.DataFrame([dict(fraction='0.1-1.0', metric=k[0], method=k[1], value=dv, lo=lo, hi=hi, value_0_1=va, value_1_0=vb,
                                       n_lineages=both.lineage.nunique(), evaluated_per_seed=len(common) / common.seed.nunique())
                                  for k, (va, vb, dv, lo, hi) in diffs.items()]))
        res = pd.concat(rows, ignore_index=True)
        front = ['fraction', 'metric', 'method', 'value', 'lo', 'hi']
        res[front + [c for c in res if c not in front]].to_csv(DIRS[task] / 'summary.tsv', sep='\t', index=False, float_format='%.8f')
        print(f'{task}: {DIRS[task] / "summary.tsv"}', flush=True)
    return ok


def default_check(dir1, dir2):
    rows = []
    for task, d, saved, files in (('task1', Path(dir1), RES / 'outer_cv', ('a.tsv.gz', 'a.json')),
                                  ('task2', Path(dir2), RES / 'task2', ('formulas.tsv.gz', 'done.json'))):
        for name in files:
            new, old = d / '_work' / 's0_f0' / name, saved / '_work' / 's0_f0' / name
            rows.append(dict(task=task, saved=str(old.relative_to(RES)), bytes=old.stat().st_size,
                             bytes_identical=new.read_bytes() == old.read_bytes()))
            print(('PASS ' if rows[-1]['bytes_identical'] else 'FAIL ') + f'default {task} {rows[-1]["saved"]}: byte-identical '
                  f'{rows[-1]["bytes_identical"]} ({rows[-1]["bytes"]} bytes)', flush=True)
    pd.DataFrame(rows).to_csv(DIRS['task1'] / 'default_check.tsv', sep='\t', index=False)
    return all(r['bytes_identical'] for r in rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--default-check', nargs=2, metavar=('TASK1_DIR', 'TASK2_DIR'))
    args = parser.parse_args()
    sys.exit(0 if (default_check(*args.default_check) if args.default_check else report()) else 1)
