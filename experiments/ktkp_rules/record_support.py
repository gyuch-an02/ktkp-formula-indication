#!/usr/bin/env python3
"""Record support (added 2026-11-22 after the main results; exploratory, not in the manuscript): does the increment of
label-free monograph knowledge over prescription records (M4k - M2) depend on how much record evidence a formula has?

Hypothesis, stated before any stratified number was computed: the increment is larger where records are sparse (no similar
fitting formula, rare herbs, rare indications, less fitting data) and smaller where records are rich.

Rules (written 2026-11-22 08:20, before computing; results/record_support/README.md repeats them):
Part A, strata of the saved per-formula results (no refit): Task 1 set a (results/outer_cv/_work) and Task 2
  (results/task2/_work), cross-validation (seeds 0-2, folds 0-4) and test lineages (seeds 0-2). For each held-out formula F,
  from the fitting side of its split only (fitting lineages = training lineages outside the held-out fold; test: all training
  lineages):
    a1 = max over fitting formulas G of the herb-set Jaccard |H(F) & H(G)| / |H(F) | H(G)| (H = herbs with a herb record;
         fitting formulas = all analysis formulas of the fitting lineages, the reference of the Task 1 statistics);
    a2 = median over h in H(F) of the number of fitting formulas containing h;
    b1 = max over the Task 2 reference G (fitting formulas with a non-empty query and >= 1 candidate herb) of the Jaccard of
         Q(F) (F's documented indications in the split vocabulary that occur in the reference) and Q(G);
    b2 = median over e in Q(F) of the number of reference formulas with e.
  Task 1 rows are stratified by a1 and a2, Task 2 rows by b1 and b2. Tertiles: q1, q2 = np.quantile at 1/3, 2/3 over the
  seed-0 cross-validation rows (each formula once); low v <= q1 < mid <= q2 < high. Seeds 1, 2 and the test lineages: v from
  their own fitting side, the same cut points. Per stratum: outer_cv.lineage_summary / task2_formula.summarize on the
  stratum's rows (levels M0, M1k, M2, M4k, M7, M4; contrasts M4k-M2, M1k-M0, M2-M0, M7-M4; Task 1 AUC and Recall@10, Task 2
  AUC and f1true), as in the main reports. Low minus high of each contrast: difference of the stratum values, interval from
  2000 multinomial lineage draws (seed 20261126) over all lineages of the population, the same draw for both strata.
  Ten equal-count bins (np.quantile edges at 0.1..0.9 of the seed-0 cross-validation values, duplicates merged), point values.
  Revision (08:40, before any Task 2 stratified number): a quantity whose stated bins leave a tertile or the top decile empty
  in the seed-0 rows (upper cut = maximum) gets left-closed bins (low v < q1 <= mid < q2 <= high); this is b1 only (b1 = 1
  for 52% of the seed-0 queries).
Part B, learning curves (record_support_run.sh refits; --curves reports): seed 0 folds 0-4, arms M0, M1k, M2, M4k; fitting
  lineages subsampled by OUTER_CV_FITFRAC / TASK2_FITFRAC to 10, 25, 50% (nested fixed-seed sample; 100% = saved runs);
  contrasts M4k-M2, M1k-M0, M2-M0 with lineage-bootstrap intervals, as run and on the formulas evaluated at every fraction
  (with the 10% - 100% difference, shared draws), and coverage of the documented targets by the candidates.

Usage: record_support.py                   Part A -> results/record_support/{quantities.tsv.gz, cutpoints.tsv, strata.tsv, bins.tsv}
       record_support.py --test            brute-force check of a1, a2, b1, b2 on 30 random rows; lineage exclusion of all splits
       record_support.py --curves          Part B report -> results/outer_cv_frac/summary.tsv, results/task2_frac/summary.tsv
       record_support.py --default-check DIR1 DIR2   saved seed 0 fold 0 splits vs the default refits of record_support_run.sh
"""

import argparse
import collections
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
RES = HERE / 'results'
OUT = RES / 'record_support'
TABLES = HERE.parents[1] / 'data' / 'ktkp_api' / 'tables'
SEEDS = (0, 1, 2)
LEVELS = ['M0', 'M1k', 'M2', 'M4k', 'M7', 'M4']                 # M4 only for M7 - M4
CONTRASTS = [('M4k', 'M2'), ('M1k', 'M0'), ('M2', 'M0'), ('M7', 'M4')]
QUANT = {'task1': ('a1', 'a2'), 'task2': ('b1', 'b2')}
METRIC = {'task1': ('auc', 'recall10'), 'task2': ('auc', 'f1true')}
STRATA = ('low', 'mid', 'high')
INCLUSIVE = {'left': 'upper', 'right': 'lower'}            # bin bound that includes ties: searchsorted side -> label
FRACS = ('0.1', '0.25', '0.5', '1.0')
CURVE_ARMS = ['M0', 'M1k', 'M2', 'M4k']
CURVE_CONTRASTS = [('M4k', 'M2'), ('M1k', 'M0'), ('M2', 'M0')]
NBOOT, BOOT_SEED = 2000, 20261126
for key in ('OUTER_CV_FITFRAC', 'TASK2_FITFRAC', 'KTKP_TABLES', 'OUTER_CV_OUT', 'TASK2_OUT', 'TASK2_ARMS', 'OUTER_CV_ARMS'):
    assert not os.environ.get(key), f'{key} must be unset (the saved main runs are read)'
assert os.environ.get('KTKP_SPLIT', 'lineage') == 'lineage'
sys.path.insert(0, str(HERE))
import outer_cv as oc          # noqa: E402
import task2_formula as t2     # noqa: E402


# ---------------------------------------------------------------- quantities (fitting side of each split)
def quantities():
    step3 = os.path.relpath(tempfile.mkdtemp(prefix='record_support_'), RES)   # diagnostics of the module import, outside results/
    out = []
    for seed, fold in [(sd, k) for sd in SEEDS for k in range(5)] + [(0, 'test')]:
        c = t2.Ctx(seed, fold, step3)
        s = c.s
        held = np.flatnonzero(s.spl == 'test') if fold == 'test' else np.flatnonzero(s.cv_masks(seed) == fold)
        fit = c.fit_all                                                         # all analysis formulas of the fitting lineages
        assert not np.intersect1d(s.fam_id[fit], s.fam_id[held]).size           # no held-out lineage on the fitting side
        assert not np.setdiff1d(c.fit, fit).size and not np.setdiff1d(c.held, held).size
        a1 = np.asarray(s.G['J'][np.ix_(held, fit)]).max(1)
        n_h = np.asarray(s.X[fit].sum(0)).ravel()
        a2 = np.array([np.median(n_h[s.X[i].indices]) for i in held])
        QP = c.Q[c.fit]                                                         # Task 2 reference (label_stats: P = c.fit)
        n_e = np.asarray(QP.sum(0)).ravel()
        QT = (c.Q[held] @ sp.diags((n_e > 0).astype(np.float32))).tocsr()
        QT.eliminate_zeros()
        nq = np.diff(QT.indptr)
        inter = (QT @ QP.T).toarray()
        b1 = (inter / np.maximum(nq[:, None] + np.diff(QP.indptr)[None, :] - inter, 1)).max(1)
        b2 = np.array([np.median(n_e[QT.indices[QT.indptr[r]:QT.indptr[r + 1]]]) if nq[r] else np.nan for r in range(len(held))])
        has_query = np.isin(held, c.held)                                       # rows of the Task 2 tables
        b1[~has_query], b2[~has_query] = np.nan, np.nan
        out.append(pd.DataFrame(dict(population='test' if fold == 'test' else 'cv', seed=-1 if fold == 'test' else seed,
                                     fold=str(fold), formula=s.AF.preCd.to_numpy(str)[held],
                                     lineage=s.G['fam_codes'][s.fam_id[held]].astype(str), a1=a1, a2=a2, b1=b1, b2=b2,
                                     fit_lineages=np.unique(s.fam_id[fit]).size, fit_formulas=len(fit), t2_reference=len(c.fit))))
        s.log(f'record support {seed} {fold}: held {len(held)} fit {len(fit)} task2 reference {len(c.fit)}')
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- per-formula tables with quantities attached
def tables(task, population, q):
    folds = ['test'] if population == 'test' else [str(k) for k in range(5)]
    if task == 'task1':
        t = pd.concat([pd.read_csv(RES / 'outer_cv' / '_work' / f's{sd}_f{k}' / 'a.tsv.gz', sep='\t',
                                   dtype={'lineage': str, 'formula': str}).assign(seed=sd) for sd in SEEDS for k in folds],
                      ignore_index=True)
    else:
        t, _ = t2.load(RES / 'task2', folds)
    q = q[q.population == population].drop(columns=['population', 'fold'])
    key = ['seed', 'formula'] if population == 'cv' else ['formula']
    if population == 'test':
        q = q.drop(columns='seed')
    m = t.merge(q.rename(columns={'lineage': 'lineage_q'}), on=key, how='left', validate='many_to_one')
    assert len(m) == len(t) and (m.lineage == m.lineage_q).all(), 'every row needs its quantities'
    return m.drop(columns='lineage_q')


def cut(v, edges, side='left'):
    """Bin index: 0 for v <= edges[0], i for edges[i-1] < v <= edges[i] (side 'right': edges[i-1] <= v < edges[i]); -1 for NaN."""
    return np.where(np.isnan(v), -1, np.searchsorted(edges, v, side=side))


def summary(task, rows, contrasts=CONTRASTS, levels=LEVELS):
    """Levels and contrasts of the main report functions on rows: (metric, method, value, lo, hi)."""
    labels = [*levels, *(f'{a}-{b}' for a, b in contrasts)]
    if task == 'task1':
        res, _ = oc.lineage_summary(rows, levels, contrasts, {}, sorted(rows.seed.unique()))
        return pd.DataFrame([dict(metric=k, method=r['method'], value=r[k], lo=r[f'{k}_lo'], hi=r[f'{k}_hi'])
                             for k in METRIC[task] for _, r in res.iterrows()])
    res = t2.summarize(rows, contrasts)
    return res[res.metric.isin(METRIC[task]) & res.method.isin(labels)][['metric', 'method', 'value', 'lo', 'hi']]


def per_formula(task, rows, contrasts):
    """Per-formula frame with contrast columns (Task 1: auc_, hits_; Task 2: auc_, f1true_) and the columns to aggregate."""
    per = rows.copy() if task == 'task1' else t2.per_formula(rows).assign(**{k: rows[k].to_numpy() for k in ('stratum', 'frac') if k in rows})
    first, second = ('auc', 'hits') if task == 'task1' else ('auc', 'f1true')
    for a, b in contrasts:
        for k in (first, second):
            per[f'{k}_{a}-{b}'] = per[f'{k}_{a}'] - per[f'{k}_{b}']
    labels = [f'{a}-{b}' for a, b in contrasts]
    if task == 'task1':
        return per, [f'auc_{x}' for x in labels], [(f'hits_{x}', 'documented') for x in labels]
    return per, [f'{k}_{x}' for x in labels for k in (first, second)], []


def paired_diff(per, key, a, b, mean_cols, ratio_cols):
    """(value on rows key == a) - (value on rows key == b): lineage-weighted means (mean_cols) and ratios of lineage sums
    (ratio_cols: numerator, denominator), as in the main reports; one set of 2000 multinomial draws over all lineages of per,
    shared by both sides. Returns {column: (value a, value b, difference, lo, hi)}."""
    lineages = np.sort(per.lineage.unique())
    n = len(lineages)
    W = np.random.default_rng(BOOT_SEED).multinomial(n, np.full(n, 1 / n), size=NBOOT).astype(float)
    sums = sorted({x for pair in ratio_cols for x in pair})
    side = {}
    for lab in (a, b):
        g = per[per[key] == lab].groupby(['lineage', 'seed'])
        lin = pd.concat([g[mean_cols].mean(), g[sums].sum()], axis=1).groupby('lineage').mean().reindex(lineages)
        est = {}
        for col in mean_cols:
            v = lin[col].to_numpy()
            ok = ~np.isnan(v)
            est[col] = v[ok].mean(), W[:, ok] @ v[ok] / W[:, ok].sum(1)
        for num, den in ratio_cols:
            v, d = lin[num].fillna(0).to_numpy(), lin[den].fillna(0).to_numpy()
            est[num] = v.sum() / d.sum(), (W @ v) / (W @ d)
        side[lab] = est
    return {col: (side[a][col][0], side[b][col][0], side[a][col][0] - side[b][col][0],
                  *np.percentile(side[a][col][1] - side[b][col][1], [2.5, 97.5])) for col in side[a]}


def col_label(col):
    """'auc_M4k-M2' -> ('auc', 'M4k-M2'); 'hits_M4k-M2' -> ('recall10', 'M4k-M2')."""
    k, m = col.split('_', 1)
    return ('recall10' if k == 'hits' else k), m


def part_a():
    OUT.mkdir(parents=True, exist_ok=True)
    qpath = OUT / 'quantities.tsv.gz'
    if not qpath.exists():
        quantities().to_csv(qpath, sep='\t', index=False, float_format='%.8g', compression={'method': 'gzip', 'mtime': 0})
    q = pd.read_csv(qpath, sep='\t', dtype={'formula': str, 'lineage': str, 'fold': str})
    cuts, strata, bins = [], [], []
    for task, names in QUANT.items():
        data = {pop: tables(task, pop, q) for pop in ('cv', 'test')}
        base = data['cv'][data['cv'].seed == 0]
        assert not base.formula.duplicated().any()
        for name in names:
            v0 = base[name].to_numpy(float)
            v0 = v0[~np.isnan(v0)]
            schemes = {'tertile': np.quantile(v0, [1 / 3, 2 / 3]), 'decile': np.unique(np.quantile(v0, np.arange(1, 10) / 10))}
            empty = any(np.bincount(cut(v0, e), minlength=len(e) + 1).min() == 0 for e in schemes.values())
            side = 'right' if empty else 'left'                       # revision 08:40: left-closed bins if a bin is empty (b1)
            for scheme, edges in schemes.items():
                lower = np.r_[-np.inf, edges]
                upper = np.r_[edges, np.inf]
                labels = STRATA if scheme == 'tertile' else [str(i) for i in range(len(edges) + 1)]
                for pop, d in data.items():
                    d[f'{name}_{scheme}'] = cut(d[name].to_numpy(float), edges, side)
                    for sd, g in d.groupby('seed'):
                        idx = g[f'{name}_{scheme}'].to_numpy()
                        cuts += [dict(task=task, quantity=name, scheme=scheme, population=pop, seed=sd, stratum=lab, closed=INCLUSIVE[side],
                                      lower=lower[i], upper=upper[i], n=int((idx == i).sum())) for i, lab in enumerate(labels)]
                        cuts.append(dict(task=task, quantity=name, scheme=scheme, population=pop, seed=sd, stratum='undefined',
                                         n=int((idx == -1).sum())))
            for pop, d in data.items():
                count = lambda r: dict(n_rows=len(r), n_formulas=r.formula.nunique(), n_lineages=r.lineage.nunique())
                sres = {}
                for i, lab in enumerate(STRATA):
                    rows = d[d[f'{name}_tertile'] == i]
                    sres[lab] = summary(task, rows).assign(task=task, population=pop, quantity=name, stratum=lab, **count(rows))
                    strata.append(sres[lab])
                # low minus high, shared lineage draws over the population
                d['stratum'] = np.array(['none', *STRATA])[d[f'{name}_tertile'].to_numpy() + 1]
                per, mean_cols, ratio_cols = per_formula(task, d, CONTRASTS)
                diff = paired_diff(per, 'stratum', 'low', 'high', mean_cols, ratio_cols)
                for col, (va, vb, dv, lo, hi) in diff.items():
                    metric, method = col_label(col)
                    for lab, val in (('low', va), ('high', vb)):         # same point values as the stratum summaries
                        ref = [r for r in sres[lab].itertuples() if r.metric == metric and r.method == method]
                        assert len(ref) == 1 and np.isclose(ref[0].value, val, rtol=0, atol=1e-12), (col, lab, ref, val)
                    strata.append(pd.DataFrame([dict(metric=metric, method=method, value=dv, lo=lo, hi=hi, task=task,
                                                     population=pop, quantity=name, stratum='low-high',
                                                     n_rows=int(d.stratum.isin(['low', 'high']).sum()),
                                                     n_formulas=d[d.stratum.isin(['low', 'high'])].formula.nunique(),
                                                     n_lineages=per.lineage.nunique())]))
                for i in range(len(schemes['decile']) + 1):
                    rows = d[d[f'{name}_decile'] == i]
                    if rows.empty:
                        continue
                    res = summary(task, rows).drop(columns=['lo', 'hi'])
                    bins.append(res.assign(task=task, population=pop, quantity=name, bin=i, closed=INCLUSIVE[side],
                                           lower=np.r_[-np.inf, schemes['decile']][i], upper=np.r_[schemes['decile'], np.inf][i],
                                           value_median=rows[name].median(), **count(rows)))
            print(f'{task} {name} done', flush=True)
    front = ['task', 'population', 'quantity']
    pd.DataFrame(cuts).to_csv(OUT / 'cutpoints.tsv', sep='\t', index=False, float_format='%.6g')
    st = pd.concat(strata, ignore_index=True)
    st[front + ['stratum', 'metric', 'method', 'value', 'lo', 'hi', 'n_rows', 'n_formulas', 'n_lineages']].to_csv(
        OUT / 'strata.tsv', sep='\t', index=False, float_format='%.8f')
    bn = pd.concat(bins, ignore_index=True)
    bn[front + ['bin', 'closed', 'lower', 'upper', 'value_median', 'metric', 'method', 'value', 'n_rows', 'n_formulas', 'n_lineages']].to_csv(
        OUT / 'bins.tsv', sep='\t', index=False, float_format='%.8f')


# ---------------------------------------------------------------- brute-force test
def selftest(n=30):
    """Recompute a1, a2, b1, b2 of n random rows with Python sets from the raw tables; fold assignment rederived from the
    lineage codes (step3_models.cv_masks); every split: no lineage of a held-out formula among the fitting lineages."""
    rd = lambda name, cols: pd.read_csv(TABLES / f'{name}.tsv', sep='\t', dtype=str, keep_default_na=False, usecols=cols)
    f = rd('formula', ['preCd', 'ind_known', 'n_ind', 'n_herbs_in_mat', 'lineage', 'split_lineage'])
    f = f[(f.ind_known == '1') & (f.n_ind.astype(int) > 0) & (f.n_herbs_in_mat.astype(int) > 0)]   # analysis set (analysis.py)
    known = set(rd('herb', ['medCd']).medCd)
    fh = rd('formula_herb', ['preCd', 'medCd'])
    H = fh[fh.medCd.isin(known)].groupby('preCd').medCd.agg(frozenset).to_dict()
    I = rd('formula_ind', ['preCd', 'disCd']).groupby('preCd').disCd.agg(frozenset).to_dict()
    lin = dict(zip(f.preCd, f.lineage))
    codes = np.unique(f.lineage[f.split_lineage == 'train'].to_numpy())
    fold_of = {sd: dict(zip(codes[np.random.default_rng(20261119 + 1000 * sd + 7).permutation(len(codes))], np.arange(len(codes)) % 5))
               for sd in SEEDS}
    q = pd.read_csv(OUT / 'quantities.tsv.gz', sep='\t', dtype={'formula': str, 'lineage': str, 'fold': str})
    checks = []
    add = lambda name, ok, detail: (checks.append(dict(check=name, passed=bool(ok), detail=detail)),
                                    print(('PASS ' if ok else 'FAIL ') + name + ': ' + detail, flush=True))

    def fitting(population, seed, fold):
        if population == 'test':
            return set(codes)
        return {c for c, k in fold_of[seed].items() if str(k) != fold}

    bad = 0
    for (pop, sd, fold), g in q.groupby(['population', 'seed', 'fold']):
        fl = fitting(pop, sd, fold)
        bad += len(set(g.lineage) & fl) + int((g.lineage != g.formula.map(lin)).sum())
        ref = sum(lin[p] in fl for p in f.preCd)
        bad += int((g.fit_formulas != ref).any() or (g.fit_lineages != len(fl)).any())
    add('lineage exclusion, all 16 splits', bad == 0, f'{len(q)} held-out rows: own lineage never a fitting lineage; fitting formula '
        f'and lineage counts equal to the rederived fold assignment ({bad} violations)')

    pick = q.iloc[np.random.default_rng(0).choice(len(q), n, replace=False)]
    worst = collections.defaultdict(float)
    for (pop, sd, fold), g in pick.groupby(['population', 'seed', 'fold']):
        fl = fitting(pop, sd, fold)
        ref = [p for p in f.preCd if lin[p] in fl]
        n_h = collections.Counter(h for p in ref for h in H[p])
        n_d = collections.Counter(e for p in ref for e in I.get(p, ()))
        vocab = {e for e, k in n_d.items() if k >= 5}
        cand = {h for h, k in n_h.items() if k >= 5}
        elig = [p for p in ref if I.get(p, frozenset()) & vocab and H[p] & cand]
        n_e = collections.Counter(e for p in elig for e in I[p] & vocab)
        for r in g.itertuples():
            assert lin[r.formula] not in fl and all(lin[p] != lin[r.formula] for p in ref)
            h = H[r.formula]
            a1 = max(len(h & H[p]) / len(h | H[p]) for p in ref)
            a2 = float(np.median([n_h[x] for x in h]))
            worst['a1'] = max(worst['a1'], abs(a1 - r.a1))
            worst['a2'] = max(worst['a2'], abs(a2 - r.a2))
            query = I.get(r.formula, frozenset()) & vocab
            if not query:                                             # not a Task 2 row
                worst['b_nan'] += int(not (np.isnan(r.b1) and np.isnan(r.b2)))
                continue
            qs = {e for e in query if n_e[e] > 0}
            b1 = max(len(qs & (I[p] & vocab)) / max(len(qs | (I[p] & vocab)), 1) for p in elig)
            b2 = float(np.median([n_e[e] for e in qs])) if qs else np.nan
            worst['b1'] = max(worst['b1'], abs(b1 - r.b1))
            worst['b2'] = max(worst['b2'], 0 if np.isnan(b2) and np.isnan(r.b2) else abs(b2 - r.b2))
            worst['b_rows'] += 1
    for k, tol in (('a1', 1e-6), ('a2', 0), ('b1', 1e-6), ('b2', 0)):
        add(f'{k} brute force, {n} random rows', worst[k] <= tol, f'max abs difference {worst[k]:.3g} (tolerance {tol}; '
            f'{int(worst["b_rows"])} of the rows are Task 2 rows)')
    add('b undefined outside Task 2 rows', worst['b_nan'] == 0, f'{int(worst["b_nan"])} rows with a value')
    pd.DataFrame(checks).to_csv(OUT / 'selftest.tsv', sep='\t', index=False)
    return all(c['passed'] for c in checks)


# ---------------------------------------------------------------- Part B report
def curves():
    for task, folder, saved in (('task1', 'outer_cv_frac', 'outer_cv'), ('task2', 'task2_frac', 'task2')):
        tabs, meta = {}, {}
        for frac in FRACS:
            d = RES / (saved if frac == '1.0' else f'{folder}/{frac}') / '_work'
            if task == 'task1':
                tabs[frac] = pd.concat([pd.read_csv(d / f's0_f{k}' / 'a.tsv.gz', sep='\t', dtype={'lineage': str, 'formula': str})
                                        .assign(seed=0) for k in range(5)], ignore_index=True)
                meta[frac] = pd.DataFrame([json.loads((d / f's0_f{k}' / 'a.json').read_text()) for k in range(5)])
            else:
                tabs[frac], _ = t2.load(d.parent, [str(k) for k in range(5)], (0,))
                meta[frac] = pd.DataFrame([json.loads((d / f's0_f{k}' / 'done.json').read_text()) for k in range(5)])
        split_lineages = meta['0.5'].fit_lineages_split.to_numpy()
        for frac in FRACS[:-1]:
            assert (meta[frac].fit_lineages_split.to_numpy() == split_lineages).all()
            assert (meta[frac].fit_lineages.to_numpy() == np.round(float(frac) * split_lineages)).all()
        defined = lambda t: set(t.formula[t.auc_M0.notna()]) if task == 'task1' else set(t.formula)
        common = set.intersection(*(defined(t) for t in tabs.values()))
        rows = []
        for pop in ('as_run', 'common'):
            for frac, t in tabs.items():
                t = t if pop == 'as_run' else t[t.formula.isin(common)]
                m = meta[frac]
                info = dict(population=pop, fraction=frac, n_formulas=t.formula.nunique(), n_lineages=t.lineage.nunique(),
                            fit_lineages=m.fit_lineages.mean() if frac != '1.0' else split_lineages.mean(),   # per fold
                            fit_formulas=m.fit_formulas.mean(), vocabulary=m.vocabulary.mean())
                if task == 'task1':
                    info.update(coverage=t.reachable.sum() / t.documented.sum(), auc_defined=int(t.auc_M0.notna().sum()))
                else:
                    info.update(coverage=t.candidates_documented.sum() / t.documented.sum(), candidates=m.candidates.mean(),
                                kmed=m.kmed.mean(), evaluated_share=m.held_formulas.sum() / m.held_split_formulas.sum(),
                                query_size=t['query'].mean())
                rows.append(summary(task, t, CURVE_CONTRASTS, CURVE_ARMS).assign(**info))
            if pop == 'common':                                       # 10% - 100% on the same formulas, shared lineage draws
                both = pd.concat([tabs[x][tabs[x].formula.isin(common)].assign(frac=x) for x in ('0.1', '1.0')], ignore_index=True)
                per, mean_cols, ratio_cols = per_formula(task, both, CURVE_CONTRASTS)
                for col, (va, vb, dv, lo, hi) in paired_diff(per, 'frac', '0.1', '1.0', mean_cols, ratio_cols).items():
                    metric, method = col_label(col)
                    rows.append(pd.DataFrame([dict(metric=metric, method=method, value=dv, lo=lo, hi=hi, population=pop,
                                                   fraction='0.1-1.0', n_formulas=len(common), n_lineages=per.lineage.nunique())]))
        res = pd.concat(rows, ignore_index=True)
        front = ['population', 'fraction', 'metric', 'method', 'value', 'lo', 'hi']
        res[front + [c for c in res if c not in front]].to_csv(RES / folder / 'summary.tsv', sep='\t', index=False, float_format='%.8f')
        print(f'{task}: {RES / folder / "summary.tsv"}', flush=True)


# ---------------------------------------------------------------- default reproduction
def default_check(dir1, dir2):
    rows = []
    for task, d, saved, files in (('task1', Path(dir1), RES / 'outer_cv', ('a.tsv.gz', 'b.tsv.gz', 'a.json', 'b.json')),
                                  ('task2', Path(dir2), RES / 'task2', ('formulas.tsv.gz', 'done.json'))):
        for name in files:
            new, old = d / '_work' / 's0_f0' / name, saved / '_work' / 's0_f0' / name
            row = dict(task=task, file=name, bytes_identical=new.read_bytes() == old.read_bytes())
            if name.endswith('.json'):
                row.update(equal=json.loads(new.read_text()) == json.loads(old.read_text()))
            else:
                a, b = (pd.read_csv(p, sep='\t', dtype={'lineage': str, 'formula': str, 'copy_formula': str}) for p in (new, old))
                num = [c for c in b if pd.api.types.is_numeric_dtype(b[c])]
                same_nan = all((a[c].isna() == b[c].isna()).all() for c in num)
                diff = max(float(np.nanmax(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float)), initial=0)) for c in num)
                other = all((a[c].fillna('') == b[c].fillna('')).all() for c in b if c not in num)
                row.update(rows=len(b), columns=b.shape[1], max_abs_diff=diff,
                           equal=list(a.columns) == list(b.columns) and a.shape == b.shape and same_nan and diff == 0 and other)
            rows.append(row)
            print(('PASS ' if row['equal'] else 'FAIL ') + f'{task} {name}: ' + ', '.join(f'{k} {v}' for k, v in row.items() if k not in ('task', 'file')), flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'default_check.tsv', sep='\t', index=False)
    return all(r['equal'] for r in rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--curves', action='store_true')
    parser.add_argument('--default-check', nargs=2, metavar=('TASK1_DIR', 'TASK2_DIR'))
    args = parser.parse_args()
    if args.test:
        sys.exit(0 if selftest() else 1)
    elif args.curves:
        curves()
    elif args.default_check:
        sys.exit(0 if default_check(*args.default_check) else 1)
    else:
        part_a()
