#!/usr/bin/env python3
"""Report of the structure source S (PROTOCOL.md, 2026-11-22 night), after struct_run.sh and the outer_cv.py / task2_formula.py
reports of results/outer_cv_struct and results/task2_struct. Per task, into that task's folder:

  struct_contrasts.tsv  per-formula AUC (Task 1: set a) of the primary contrast M4+S - M4 (records + monographs + structure
                        minus records + monographs), the secondary contrasts M0+S - M0 and M7+S - M7, the levels of the six
                        arms, and the existing compound contrast M7 - M4 from the saved main run (results/outer_cv, results/task2)
                        and from the refit; CV (15 splits) and test lineages (3 seeds); 95% lineage-bootstrap intervals.
  struct_subsets.tsv    the primary contrast on the formulas all of whose compound-bearing herbs have >= 80 % (and >= 50 %) of
                        their compounds mapped to a structure (Task 2: the evaluated held-out formulas, by their documented
                        herbs). Herb coverage = mapped distinct compounds / distinct compounds with a record, as in
                        map_pubchem.py; mapped = status matched_formula_ok in results/structure_mapping/chem_structure.tsv.
                        Herbs without compound links are ignored, so a formula without a compound-bearing herb is in every
                        subset (counted in formulas_without_compound_herb); the rows '..., >= 1 compound-bearing herb' leave
                        those formulas out.
  identity_check.tsv    per split: every column of the refitted per-formula table that the saved main-run table also has
                        (base columns and the arms M0, M4, M7 and comparators) compared as text with the saved one.

Same per-formula tables, lineage weighting and bootstrap (2000 draws, seed 20261126) as outer_cv.report() and
task2_formula.report().   Run: python struct_report.py   (about 5 min)
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

import outer_cv as oc
import task2_formula as t2

HERE = Path(__file__).resolve().parent
RES = HERE / 'results'
TAB = HERE.parents[1] / 'data' / 'ktkp_api' / 'tables'
ARMS = ['M0', 'M4', 'M7', 'M0+S', 'M4+S', 'M7+S']
CONTRASTS = ['M4+S-M4', 'M0+S-M0', 'M7+S-M7', 'M7-M4']
RUNS = (('cv', [str(k) for k in range(5)]), ('test', ['test']))
THRESHOLDS = (0.8, 0.5)


def coverage_subsets():
    """Formula code -> (compound-bearing herbs, min coverage over them)."""
    read = lambda name: pd.read_csv(TAB / name, sep='\t', dtype=str, keep_default_na=False)
    herbs = set(read('herb.tsv').medCd)
    links = read('herb_chem.tsv')
    links = links[links.chemCd.isin(set(read('chem.tsv').chemCd)) & links.medCd.isin(herbs)].drop_duplicates(['medCd', 'chemCd'])
    st = pd.read_csv(RES / 'structure_mapping' / 'chem_structure.tsv', sep='\t', dtype=str, keep_default_na=False)
    mapped = set(st.chemCd[st.status == 'matched_formula_ok'])
    cov = links.assign(m=links.chemCd.isin(mapped)).groupby('medCd').m.mean()
    fh = read('formula_herb.tsv')
    fh = fh[fh.medCd.isin(cov.index)].drop_duplicates(['preCd', 'medCd'])
    g = fh.assign(c=cov.reindex(fh.medCd).to_numpy()).groupby('preCd').c
    return g.size(), g.min()


def subset_rows(task, run, data, summarize, n_herbs, min_cov):
    rows = []
    n = n_herbs.reindex(data.formula).fillna(0).to_numpy()
    m = min_cov.reindex(data.formula).fillna(np.inf).to_numpy()      # no compound-bearing herb: in every subset
    for name, th, one in [('all', None, False)] + [(f'herb coverage >= {th}{x}', th, bool(x)) for th in THRESHOLDS
                                                   for x in ('', ', >= 1 compound-bearing herb')]:
        keep = (np.ones(len(data), bool) if th is None else m >= th) & ((n > 0) if one else True)
        sub = data[keep]
        r = summarize(sub)
        rows.append(dict(task=task, run=run, subset=name, contrast='M4+S-M4', formulas=sub.formula.nunique(),
                         formulas_without_compound_herb=sub.formula[n[keep] == 0].nunique(), **r))
    return rows


def identity(task, out, saved, name):
    rows = []
    for sd in oc.SEEDS:
        for _, folds in RUNS:
            for k in folds:
                a, b = (d / '_work' / f's{sd}_f{k}' / name for d in (out, saved))
                if not a.exists():
                    continue
                new, old = (pd.read_csv(p, sep='\t', dtype=str, keep_default_na=False) for p in (a, b))
                common = [c for c in new.columns if c in old.columns]
                extra = [c for c in new.columns if c not in old.columns]
                differ = [c for c in common if not (len(new) == len(old) and new[c].equals(old[c]))]
                rows.append(dict(task=task, seed=sd, fold=k, formulas=len(new), columns_compared=len(common),
                                 columns_differ=len(differ), identical=not differ and all(c.split('_')[-1].endswith('+S') for c in extra),
                                 s_arm_columns=len(extra), arms_compared=','.join(m for m in ('M0', 'M4', 'M7') if f'auc_{m}' in common)))
    return pd.DataFrame(rows)


def task1(n_herbs, min_cov):
    out = RES / 'outer_cv_struct'
    rows, subs = [], []
    for run, folds in RUNS:
        prefix = 'test_' if run == 'test' else ''
        new = pd.read_csv(out / f'{prefix}summary.tsv', sep='\t')
        old = pd.read_csv(RES / 'outer_cv' / f'{prefix}summary.tsv', sep='\t')
        for src, tab, methods in (('refit', new, ARMS + CONTRASTS), ('saved main run (results/outer_cv)', old, ['M7-M4'])):
            for _, r in tab[(tab.set == 'a') & tab.method.isin(methods)].iterrows():
                rows.append(dict(task=1, run=run, method=r.method, kind=r.kind, source=src, auc=r.auc, auc_lo=r.auc_lo,
                                 auc_hi=r.auc_hi, n_lineages=r.n_lineages, n_formulas=r.n_formulas,
                                 **{f'seed{sd}': r[f'auc_seed{sd}'] for sd in oc.SEEDS}))
        data = pd.concat([pd.read_csv(p, sep='\t', dtype={'lineage': str, 'formula': str}).assign(seed=sd)
                          for sd in oc.SEEDS for k in folds for p in [out / '_work' / f's{sd}_f{k}' / 'a.tsv.gz']], ignore_index=True)

        def summarize(sub):
            s, _ = oc.lineage_summary(sub, ['M4', 'M4+S'], [('M4+S', 'M4')], {}, sorted(sub.seed.unique()))
            r = s[s.method == 'M4+S-M4'].iloc[0]
            return dict(auc=r.auc, auc_lo=r.auc_lo, auc_hi=r.auc_hi, n_lineages=r.n_lineages)
        subs += subset_rows(1, run, data, summarize, n_herbs, min_cov)
    pd.DataFrame(rows).to_csv(out / 'struct_contrasts.tsv', sep='\t', index=False, float_format='%.8f')
    pd.DataFrame(subs).to_csv(out / 'struct_subsets.tsv', sep='\t', index=False, float_format='%.8f')
    identity(1, out, RES / 'outer_cv', 'a.tsv.gz').to_csv(out / 'identity_check.tsv', sep='\t', index=False)


def task2(n_herbs, min_cov):
    out = RES / 'task2_struct'
    rows, subs = [], []
    for run, folds in RUNS:
        prefix = 'test_' if run == 'test' else ''
        new = pd.read_csv(out / f'{prefix}summary.tsv', sep='\t')
        old = pd.read_csv(RES / 'task2' / f'{prefix}summary.tsv', sep='\t')
        for src, tab, methods in (('refit', new, ARMS + CONTRASTS), ('saved main run (results/task2)', old, ['M7-M4'])):
            for _, r in tab[(tab.metric == 'auc') & tab.method.isin(methods)].iterrows():
                rows.append(dict(task=2, run=run, method=r.method, kind='contrast' if '-' in r.method else 'level', source=src,
                                 auc=r.value, auc_lo=r.lo, auc_hi=r.hi, n_lineages=r.n_lineages,
                                 **{f'seed{sd}': r[f'seed{sd}'] for sd in oc.SEEDS}))
        t, _ = t2.load(out, folds)

        def summarize(sub):
            s = t2.summarize(sub, [('M4+S', 'M4')])
            r = s[(s.metric == 'auc') & (s.method == 'M4+S-M4')].iloc[0]
            return dict(auc=r.value, auc_lo=r.lo, auc_hi=r.hi, n_lineages=r.n_lineages)
        subs += subset_rows(2, run, t, summarize, n_herbs, min_cov)
    pd.DataFrame(rows).to_csv(out / 'struct_contrasts.tsv', sep='\t', index=False, float_format='%.8f')
    pd.DataFrame(subs).to_csv(out / 'struct_subsets.tsv', sep='\t', index=False, float_format='%.8f')
    identity(2, out, RES / 'task2', 'formulas.tsv.gz').to_csv(out / 'identity_check.tsv', sep='\t', index=False)


if __name__ == '__main__':
    n_herbs, min_cov = coverage_subsets()
    task1(n_herbs, min_cov)
    task2(n_herbs, min_cov)
    for d in ('outer_cv_struct', 'task2_struct'):
        for f in ('struct_contrasts.tsv', 'struct_subsets.tsv', 'identity_check.tsv'):
            print(f'== {d}/{f}')
            print(pd.read_csv(RES / d / f, sep='\t').round(5).to_string(index=False))
