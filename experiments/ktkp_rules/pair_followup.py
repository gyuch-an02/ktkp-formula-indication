#!/usr/bin/env python3
"""Exploratory follow-up (reported in the manuscript as an exploratory paragraph since 2026-11-22): can pair-level features rank herb pairs that are documented together for the
first time above pairs that never are, and which source carries that signal?

Rules (written before any result was seen; the test split, the intervals and the herb-cluster check were added after the CV
results were known and before any test-lineage score or interval was computed):
  Splits: (CV) the study's lineage cross-validation on the training lineages, seeds 0-2 x folds 0-4 (step3_models.cv_masks
    through task2_formula.Ctx). Training folds = every formula of the fitting lineages (Ctx.fit_all); held-out fold = every
    formula of the held-out lineages, with or without a query. (Test) as task2_formula --fold test: training folds = every
    formula of all training lineages (Ctx(seed, 'test')), held-out fold = every formula of the test lineages, with or without
    a query; seeds 0-2 (the seed changes the inner groups and the learner seed; candidate herbs, evaluation pairs and labels
    do not depend on it).
  Candidate herbs: herbs of >= 5 formulas of the training folds (Ctx.hv, as in Task 2).
  Evaluation pairs: unordered pairs of candidate herbs that co-occur in no formula of the training folds. Positive: the pair
    co-occurs in >= 1 held-out formula; negative: it does not. All negatives are kept (no sampling).
  Fitting pairs: the study's five inner lineage groups of the training folds (task2_formula.oof_stats: lineages of Ctx.fit
    permuted with seed SEED + 31 * seed + 5, group = position mod 5). Lineages of the training folds with no Ctx.fit formula
    (no query or no candidate herb) belong to no group and are always reference. For group g: reference = training-fold
    formulas outside g, targets = formulas of g's lineages; pairs of candidate herbs unseen in the reference, positive if they
    co-occur in a target formula, all negatives kept; features from the reference only. The five groups are pooled.
    Evaluation features use all training folds as the reference.
  Features of a pair (a, b), symmetric:
    B  b_freq_min, b_freq_max, b_freq_prod: share of reference formulas containing a and b (min, max, product).
    T  (no formula labels) t_mono_jac: Jaccard of the herbs' monograph indication sets at the study's L3 match (all rules) over
       the split vocabulary (Ctx.B3: indications of >= 5 training-fold formulas); t_eff_jac: Jaccard of efficacy-term sets;
       t_temp_jac, t_taste_jac, t_mer_jac: Jaccard of nature, taste and meridian sets (step3_models.HF). Jaccard of two empty
       sets is missing.
    E  (reference formulas) partner set N(h) = candidate herbs co-occurring with h in >= 1 reference formula. e_cn = |N(a) & N(b)|,
       e_jac = Jaccard and e_cos = cosine (|N(a) & N(b)| / sqrt(|N(a)| |N(b)|)) of the partner sets, e_aa = Adamic-Adar
       sum over common partners z of 1 / log |N(z)|, e_ind_cos = cosine of the indication profiles P(e | h) over the split
       vocabulary. Missing when a denominator is 0.
    C  (KTKP herb-compound links, step3_models.CH) c_jac, c_cos: Jaccard and cosine of the compound sets; c_cls_cos: cosine of
       the compound-class share vectors; these three are missing when either herb has no compound. c_both: both herbs have
       compounds (0/1).
  Models: LightGBM, step3_models.LGB_PARAMS, seed SEED + seed, 100 rounds, STEP3_THREADS threads (deterministic, row-wise), as in
    task2_formula; arms M0 = B, M1 = B+T, M2 = B+E, M3 = B+C, M4 = B+T+E, M5 = B+T+C, M6 = B+E+C, M7 = B+T+E+C on the same rows.
  Metrics per split on the evaluation pairs: ROC AUC, average precision (sklearn), recall of the positives inside the top
    ceil(1% of the evaluation pairs) by score (ties in a fixed random order of the pairs, seed [SEED, seed, fold], fold = 5
    for the test split).
  Single-feature reference: each feature alone as the score, its direction fixed by its AUC on the fitting pairs (>= 0.5:
    higher = positive), missing values ranked last; AUC on the evaluation pairs.
  Summary over the splits (15 CV, 3 test): mean, min and max of each level; contrasts M1-M0, M2-M0, M3-M0, M4-M2, M7-M4,
    M3-M1: mean paired difference, min and max over splits and the number of splits with a positive difference. No test.
  Intervals (AUC and AP; levels and the six contrasts): bootstrap over the evaluation pairs of a split, stratified by label
    (positives and negatives resampled separately with replacement, their counts kept), 2000 draws, the same draws for every
    arm (paired contrasts); weighted ROC AUC (ties 1/2) and AP (sklearn's definition) per draw. CV: draws per split (seed
    [BOOT, seed, fold]), the 15 split statistics averaged per draw. Test: one set of draws (seed [BOOT, 5]) shared by the
    three seeds, whose evaluation pairs are identical; the three seed statistics averaged per draw. 95% percentile intervals,
    BOOT = 20261126. Pairs are treated as exchangeable within label: the dependence between pairs that share a herb is
    ignored (and the models are held fixed), so the interval is narrower than a herb- or lineage-level interval would be.
  Herb-cluster check (CV split s0_f0 and the test split of seed 0): candidate herbs resampled with replacement, 2000 draws
    (seed [BOOT, seed, fold, 1], fold = 5 for test), a pair weighted by the product of its two herbs' draw counts (so kept
    only when both are drawn); intervals of M4-M2 and M7-M4 (AUC, AP) and their width relative to the pair bootstrap of the same split.

Usage: pair_followup.py --seed S --fold K   one split (K = 0-4 or test) -> results/pair_followup/_work/sS_fK.tsv and
                                            sS_fK_pairs.npz (evaluation pairs, labels, scores of every arm)
       pair_followup.py                     report -> results/pair_followup/split_metrics.tsv, summary.tsv,
                                            test_split_metrics.tsv, test_summary.tsv, herb_cluster_check.tsv, README.md
Env: PAIRFU_SCRATCH = directory for step3_models' own logs (default: results/pair_followup/_work/_s3).
"""
import argparse
import math
import os
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results' / 'pair_followup'
NROUND, NGROUP, SEEDS, FOLDS, TOP = 100, 5, (0, 1, 2), range(5), 0.01
FEATURES = dict(B=['b_freq_min', 'b_freq_max', 'b_freq_prod'],
                T=['t_mono_jac', 't_eff_jac', 't_temp_jac', 't_taste_jac', 't_mer_jac'],
                E=['e_cn', 'e_jac', 'e_cos', 'e_aa', 'e_ind_cos'],
                C=['c_jac', 'c_cos', 'c_cls_cos', 'c_both'])
NAMES = [n for g in FEATURES.values() for n in g]
GROUP = np.array([g for g, ns in FEATURES.items() for _ in ns])
ARMS = dict(M0='B', M1='BT', M2='BE', M3='BC', M4='BTE', M5='BTC', M6='BEC', M7='BTEC')
CONTRASTS = [('M1', 'M0'), ('M2', 'M0'), ('M3', 'M0'), ('M4', 'M2'), ('M7', 'M4'), ('M3', 'M1')]
METRICS = ('auc', 'ap', 'recall_top1pct')
BOOT, NBOOT, IV = 20261126, 2000, ('auc', 'ap')                     # interval metrics
fid = lambda fold: 5 if fold == 'test' else int(fold)                # integer id of a split's fold for the seeds


def context(seed, fold):
    """task2_formula.Ctx plus the held-out fold (all formulas) and the inner group of every training-fold formula (-1: none)."""
    import task2_formula as t2
    scratch = Path(os.environ.get('PAIRFU_SCRATCH', OUT / '_work' / '_s3')) / f's{seed}_f{fold}'
    c = t2.Ctx(seed, fold, os.path.relpath(scratch, HERE / 'results'))
    s = c.s
    c.held_all = np.flatnonzero(s.spl == 'test' if fold == 'test' else s.cv_masks(seed) == fold)
    fams = np.unique(s.fam_id[c.fit])                                   # as task2_formula.oof_stats
    perm = np.random.default_rng(s.SEED + 31 * seed + 5).permutation(fams)
    grp = dict(zip(perm, np.arange(len(perm)) % NGROUP))
    c.inner = np.array([grp.get(f, -1) for f in s.fam_id[c.fit_all]])
    return c


def _jac(M):
    """Jaccard matrix of the rows of a 0/1 matrix; NaN where both rows are empty."""
    M = sp.csr_matrix(M, dtype=np.float64)
    M.eliminate_zeros()
    M.data[:] = 1
    inter = (M @ M.T).toarray()
    d = np.diag(inter).copy()
    union = d[:, None] + d[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), np.nan)


def _cos(M):
    """Cosine matrix of the rows of a non-negative matrix; NaN where either row is zero."""
    M = np.asarray(M.toarray() if sp.issparse(M) else M, np.float64)
    nrm = np.linalg.norm(M, axis=1)
    den = np.outer(nrm, nrm)
    return np.where(den > 0, (M @ M.T) / np.where(den > 0, den, 1), np.nan)


def static_features(c):
    """Label-free candidate x candidate matrices (T, C)."""
    s, hv = c.s, c.hv
    HC = sp.csr_matrix(s.CH['HC'][hv], dtype=np.float64)
    HC.data[:] = 1
    has = s.CH['has'][hv]
    both = has[:, None] & has[None, :]
    nc = np.asarray(HC.sum(1)).ravel()
    den = np.sqrt(np.outer(nc, nc))
    ccos = np.where(den > 0, (HC @ HC.T).toarray() / np.where(den > 0, den, 1), np.nan)
    HF = s.HF[hv]
    f = dict(t_mono_jac=_jac(c.B3), t_eff_jac=_jac(c.EF), t_temp_jac=_jac(HF[:, :5]), t_taste_jac=_jac(HF[:, 5:12]),
             t_mer_jac=_jac(HF[:, 12:]), c_jac=_jac(HC), c_cos=ccos, c_cls_cos=_cos(s.CH['cls'][hv]),
             c_both=both.astype(np.float64))
    for k in ('c_jac', 'c_cos', 'c_cls_cos'):
        f[k] = np.where(both, f[k], np.nan)
    return f


def reference_features(c, R):
    """Co-occurrence counts and the B and E candidate x candidate matrices from reference formulas R."""
    XR = sp.csr_matrix(c.XH[R], dtype=np.float64)
    A = (XR.T @ XR).toarray()
    fr = np.diag(A) / len(R)
    N = A > 0
    np.fill_diagonal(N, False)
    Nf = N.astype(np.float64)
    deg = Nf.sum(1)
    cn = Nf @ Nf.T
    union = deg[:, None] + deg[None, :] - cn
    den = np.sqrt(np.outer(deg, deg))
    w = np.where(deg >= 2, 1 / np.log(np.maximum(deg, 2)), 0)          # a common partner has >= 2 partners
    f = dict(b_freq_min=np.minimum.outer(fr, fr), b_freq_max=np.maximum.outer(fr, fr), b_freq_prod=np.outer(fr, fr),
             e_cn=cn, e_jac=np.where(union > 0, cn / np.where(union > 0, union, 1), np.nan),
             e_cos=np.where(den > 0, cn / np.where(den > 0, den, 1), np.nan), e_aa=(Nf * w) @ Nf.T,
             e_ind_cos=_cos(XR.T @ sp.csr_matrix(c.Q[R], dtype=np.float64)))
    return A, f


def pair_rows(c, R, T, static):
    """Pairs (a < b) of candidates unseen in reference R, their features (from R and static) and labels (co-occur in T)."""
    A, ref = reference_features(c, R)
    a, b = np.triu_indices(len(c.hv), 1)
    keep = A[a, b] == 0
    a, b = a[keep], b[keep]
    XT = sp.csr_matrix(c.XH[T], dtype=np.float64)
    y = (XT.T @ XT).toarray()[a, b] > 0
    feats = {**ref, **static}
    return a, b, np.column_stack([feats[n][a, b] for n in NAMES]).astype(np.float32), y


def fitting_rows(c, static):
    return [pair_rows(c, c.fit_all[c.inner != g], c.fit_all[c.inner == g], static) for g in range(NGROUP)]


def md(df):
    """Markdown table (no tabulate in the environment)."""
    f = lambda v: ('' if v != v else f'{v:.4f}') if isinstance(v, float) else str(v)   # NaN: blank
    lines = ['| ' + ' | '.join(map(str, df.columns)) + ' |', '|' + '---|' * df.shape[1]]
    return '\n'.join(lines + ['| ' + ' | '.join(f(v) for v in r) + ' |' for r in df.itertuples(index=False)])


def recall_top(score, y, order):
    k = math.ceil(TOP * len(y))
    top = np.lexsort((order, -score))[:k]
    return y[top].sum() / y.sum(), k


def oriented(x, sign):
    v = sign * x.astype(np.float64)
    bad = np.isnan(v)
    if bad.all():
        return np.zeros_like(v)
    v[bad] = np.nanmin(v) - 1                                           # missing ranked last
    return v


def run(seed, fold):
    tag = f's{seed}_f{fold}'
    c = context(seed, fold)
    s = c.s
    static = static_features(c)
    fit = fitting_rows(c, static)
    Xf, yf = np.vstack([x[2] for x in fit]), np.concatenate([x[3] for x in fit])
    a, b, Xe, ye = pair_rows(c, c.fit_all, c.held_all, static)
    s.log(f'pair {tag}: fitting {len(yf)} pairs ({int(yf.sum())} positive), evaluation {len(ye)} ({int(ye.sum())} positive)')
    params = dict(s.LGB_PARAMS, seed=s.SEED + seed, num_threads=s.THREADS)
    order = np.random.default_rng([s.SEED, seed, fid(fold)]).permutation(len(ye))
    base = dict(seed=seed, fold=fold, n_eval=len(ye), n_pos=int(ye.sum()), n_neg=int((~ye).sum()), n_fit=len(yf),
                n_fit_pos=int(yf.sum()), n_reference_only=int((c.inner < 0).sum()), n_candidates=len(c.hv))
    rows, scores = [], []
    for arm, gs in ARMS.items():
        cols = np.flatnonzero(np.isin(GROUP, list(gs)))
        m = s.lgb.train(params, s.lgb.Dataset(np.ascontiguousarray(Xf[:, cols]), yf, feature_name=[NAMES[k] for k in cols]),
                        num_boost_round=NROUND)
        sc = s.predict('lgb', m, np.ascontiguousarray(Xe[:, cols]))
        scores.append(sc)
        rec, k = recall_top(sc, ye, order)
        rows.append(dict(base, kind='model', name=arm, auc=roc_auc_score(ye, sc), ap=average_precision_score(ye, sc),
                         recall_top1pct=rec, top_n=k))
        s.log(f'pair {tag}: {arm} AUC {rows[-1]["auc"]:.4f}')
    for j, n in enumerate(NAMES):
        sign = 1.0 if roc_auc_score(yf, oriented(Xf[:, j], 1.0)) >= 0.5 else -1.0
        sc = oriented(Xe[:, j], sign)
        rec, k = recall_top(sc, ye, order)
        rows.append(dict(base, kind='feature', name=n, group=GROUP[j], direction=int(sign), auc=roc_auc_score(ye, sc),
                         ap=average_precision_score(ye, sc), recall_top1pct=rec, top_n=k,
                         missing_eval=float(np.isnan(Xe[:, j]).mean())))
    (OUT / '_work').mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / '_work' / f'{tag}_pairs.npz', hv=c.hv, a=a, b=b, y=ye, score=np.vstack(scores), arms=list(ARMS))
    pd.DataFrame(rows).to_csv(OUT / '_work' / f'{tag}.tsv', sep='\t', index=False)


def wauc_ap(pl, nb, wp, wn, U):
    """Weighted ROC AUC (ties count 1/2) and average precision (sklearn's definition). pl: level of each positive among the U
    distinct positive scores (ascending); nb: bin of each negative, 2 j + 1 = equal to level j, 2 j = between levels j - 1 and
    j, 2 U = above all; wp, wn: weights."""
    hp, hn = np.bincount(pl, wp, U), np.bincount(nb, wn, 2 * U + 1)
    P, N = hp.sum(), hn.sum()
    below = np.cumsum(hn)[0:2 * U:2]                                    # negative weight strictly below level j
    tp = np.cumsum(hp[::-1])[::-1]                                      # positive weight at or above level j
    m = hp > 0
    return (hp * (below + hn[1::2] / 2)).sum() / (P * N), (hp[m] * tp[m] / (tp[m] + N - below[m])).sum() / P


def load_pairs(tag):
    """Saved evaluation pairs of a split and, per arm, the positive levels and negative bins of wauc_ap."""
    z = dict(np.load(OUT / '_work' / f'{tag}_pairs.npz'))
    y, rk = z['y'], []
    for sc in z['score']:
        u, pl = np.unique(sc[y], return_inverse=True)
        lo = np.searchsorted(u, sc[~y])
        rk.append((pl.ravel(), 2 * lo + (u[np.minimum(lo, len(u) - 1)] == sc[~y]), len(u)))
    return z, rk


def boot(tags, seed_seq):
    """Label-stratified pair bootstrap, one set of draws for every arm and every split in tags (their pairs must be identical).
    Returns (len(tags), NBOOT, arms, [AUC, AP]) and the unit-weight values (len(tags), arms, 2)."""
    L = [load_pairs(t) for t in tags]
    z0 = L[0][0]
    assert all(np.array_equal(z['y'], z0['y']) and np.array_equal(z['a'], z0['a']) and np.array_equal(z['b'], z0['b'])
               for z, _ in L)
    npos, nneg = int(z0['y'].sum()), int((~z0['y']).sum())
    point = np.array([[wauc_ap(rp, rn, np.ones(npos), np.ones(nneg), R) for rp, rn, R in rk] for _, rk in L])
    rng = np.random.default_rng(seed_seq)
    out = np.empty((len(L), NBOOT, len(ARMS), 2))
    for d in range(NBOOT):
        wp = np.bincount(rng.integers(0, npos, npos), minlength=npos).astype(np.float64)
        wn = np.bincount(rng.integers(0, nneg, nneg), minlength=nneg).astype(np.float64)
        for i, (_, rk) in enumerate(L):
            out[i, d] = [wauc_ap(rp, rn, wp, wn, R) for rp, rn, R in rk]
    return out, point


def herb_boot(tag, seed_seq, arms=('M2', 'M4', 'M7')):
    """Herb-cluster bootstrap: candidate herbs resampled, pair weight = product of its herbs' draw counts. (NBOOT, arms, 2)."""
    z, rk = load_pairs(tag)
    y, a, b, H = z['y'], z['a'], z['b'], len(z['hv'])
    ks = [list(ARMS).index(m) for m in arms]
    rng = np.random.default_rng(seed_seq)
    out = np.empty((NBOOT, len(arms), 2))
    for d in range(NBOOT):
        m = np.bincount(rng.integers(0, H, H), minlength=H).astype(np.float64)
        w = m[a] * m[b]
        out[d] = [wauc_ap(*rk[k][:2], w[y], w[~y], rk[k][2]) for k in ks]
    return out


def summarize(D, B):
    """Levels, contrasts and single features over the splits of D; lo / hi: 95% percentile intervals from the split-averaged
    bootstrap draws B (NBOOT, arms, [AUC, AP])."""
    M = D[D.kind == 'model']
    arms = list(ARMS)
    ci = lambda v: dict(zip(('lo', 'hi'), np.percentile(v, [2.5, 97.5])))
    rows = []
    for name, g in M.groupby('name'):
        for met in METRICS:
            rows.append(dict(kind='level', name=name, metric=met, mean=g[met].mean(), min=g[met].min(), max=g[met].max(),
                             n_splits=len(g), **(ci(B[:, arms.index(name), IV.index(met)]) if met in IV else {})))
    for a, b in CONTRASTS:
        A, Bm = (M[M.name == x].set_index(['seed', 'fold']) for x in (a, b))
        for met in METRICS:
            d = (A[met] - Bm.loc[A.index, met])
            j = IV.index(met) if met in IV else None
            rows.append(dict(kind='contrast', name=f'{a}-{b}', metric=met, mean=d.mean(), min=d.min(), max=d.max(),
                             n_splits=len(d), n_positive=int((d > 0).sum()),
                             **(ci(B[:, arms.index(a), j] - B[:, arms.index(b), j]) if j is not None else {})))
    F = D[D.kind == 'feature']
    for name, g in F.groupby('name', sort=False):
        for met in METRICS:
            rows.append(dict(kind='feature', name=name, group=g.group.iloc[0], metric=met, mean=g[met].mean(), min=g[met].min(),
                             max=g[met].max(), n_splits=len(g), direction=','.join(sorted({str(int(x)) for x in g.direction}))))
    return pd.DataFrame(rows)[['kind', 'name', 'metric', 'mean', 'min', 'max', 'n_splits', 'n_positive', 'group', 'direction',
                               'lo', 'hi']]


def report():
    runs = dict(cv=[(sd, k) for sd in SEEDS for k in FOLDS], test=[(sd, 'test') for sd in SEEDS])
    D = {r: pd.concat([pd.read_csv(OUT / '_work' / f's{sd}_f{k}.tsv', sep='\t') for sd, k in sp], ignore_index=True)
         for r, sp in runs.items()}
    with get_context('fork').Pool(4) as pool:                          # ponytail: 4 processes = the job cap of this host
        jobs = {'test': pool.apply_async(boot, ([f's{sd}_ftest' for sd in SEEDS], [BOOT, fid('test')]))}
        for sd, k in [(0, 'test'), (0, 0)]:
            jobs['herb', sd, k] = pool.apply_async(herb_boot, (f's{sd}_f{k}', [BOOT, sd, fid(k), 1]))
        for sd, k in runs['cv']:
            jobs['cv', sd, k] = pool.apply_async(boot, ([f's{sd}_f{k}'], [BOOT, sd, k]))
        R = {key: j.get() for key, j in jobs.items()}
    draws = dict(cv={(sd, k): R['cv', sd, k][0][0] for sd, k in runs['cv']},
                 test={(sd, 'test'): R['test'][0][i] for i, sd in enumerate(SEEDS)})
    point = dict(cv={(sd, k): R['cv', sd, k][1][0] for sd, k in runs['cv']},
                 test={(sd, 'test'): R['test'][1][i] for i, sd in enumerate(SEEDS)})
    S = {}
    for r, prefix in (('cv', ''), ('test', 'test_')):
        M = D[r][D[r].kind == 'model'].set_index(['seed', 'fold', 'name'])
        dev = max(abs(M.loc[(sd, k if r == 'cv' else 'test', arm), met] - point[r][sd, k][i, j])
                  for sd, k in runs[r] for i, arm in enumerate(ARMS) for j, met in enumerate(IV))
        assert dev < 1e-9, f'{r}: bootstrap metric at unit weights differs from sklearn by {dev}'
        S[r] = summarize(D[r], np.mean(list(draws[r].values()), axis=0))
        D[r].to_csv(OUT / f'{prefix}split_metrics.tsv', sep='\t', index=False, float_format='%.6g')
        S[r].to_csv(OUT / f'{prefix}summary.tsv', sep='\t', index=False, float_format='%.6g')

    hrows, harms = [], ['M2', 'M4', 'M7']
    for sd, k in [(0, 0), (0, 'test')]:
        r = 'test' if k == 'test' else 'cv'
        Bp, Bh = draws[r][sd, k], R['herb', sd, k]
        for a, b in (('M4', 'M2'), ('M7', 'M4')):
            for j, met in enumerate(IV):
                plo, phi = np.percentile(Bp[:, list(ARMS).index(a), j] - Bp[:, list(ARMS).index(b), j], [2.5, 97.5])
                hlo, hhi = np.percentile(Bh[:, harms.index(a), j] - Bh[:, harms.index(b), j], [2.5, 97.5])
                v = point[r][sd, k][list(ARMS).index(a), j] - point[r][sd, k][list(ARMS).index(b), j]
                hrows.append(dict(split=f's{sd}_f{k}', contrast=f'{a}-{b}', metric=met, value=v, pair_lo=plo, pair_hi=phi,
                                  herb_lo=hlo, herb_hi=hhi, width_ratio=(hhi - hlo) / (phi - plo)))
    HC = pd.DataFrame(hrows)
    HC.to_csv(OUT / 'herb_cluster_check.tsv', sep='\t', index=False, float_format='%.6g')

    def counts(M):
        cnt = M.drop_duplicates(['seed', 'fold'])[['seed', 'fold', 'n_candidates', 'n_eval', 'n_pos', 'n_neg', 'n_fit',
                                                   'n_fit_pos', 'n_reference_only', 'top_n']]
        return cnt.assign(base_rate=cnt.n_pos / cnt.n_eval)

    def levels(S):
        L = S[S.kind == 'level']
        g = lambda met, col: L[L.metric == met].set_index('name')[col]
        return pd.DataFrame({'auc': g('auc', 'mean'), 'auc_lo': g('auc', 'lo'), 'auc_hi': g('auc', 'hi'), 'ap': g('ap', 'mean'),
                             'ap_lo': g('ap', 'lo'), 'ap_hi': g('ap', 'hi'),
                             'recall_top1pct': g('recall_top1pct', 'mean')}).rename_axis('name').reset_index()

    def contrasts(S):
        return S[S.kind == 'contrast'].astype({'n_positive': int})[['name', 'metric', 'mean', 'lo', 'hi', 'min', 'max',
                                                                    'n_positive', 'n_splits']]
    ft = S['cv'][(S['cv'].kind == 'feature') & (S['cv'].metric == 'auc')].sort_values('mean', ascending=False)
    tf = S['test'][(S['test'].kind == 'feature') & (S['test'].metric == 'auc')].set_index('name')['mean']
    ft = ft.assign(test_mean=ft.name.map(tf))
    wr = HC.width_ratio
    rules = __doc__.split('Usage:')[0]
    note = ('Intervals: label-stratified bootstrap over the evaluation pairs (2000 draws shared by all arms; CV: draws within each '
            'split, the 15 split statistics averaged per draw; test: one set of draws shared by the three seeds, whose '
            'evaluation pairs are identical). The interval treats evaluation pairs as exchangeable within label and therefore '
            'ignores the dependence between pairs that share a herb (and holds the models fixed); it is narrower than a herb- '
            'or lineage-level interval would be. min / max / n_positive are over splits (CV: 15 lineage splits; test: 3 seeds '
            'on the same pairs, so they show only the variation from inner groups and learner seed).')
    txt = ['# Pair follow-up (exploratory, not in the manuscript)', '', '```', rules.strip(), '```', '',
           '## Counts per split (CV)', '', md(counts(D['cv'][D['cv'].kind == 'model'])), '',
           '## Counts (test lineages; fitting on all training lineages)', '', md(counts(D['test'][D['test'].kind == 'model'])), '',
           note, '',
           '## CV levels (mean over 15 splits; 95% pair-bootstrap interval)', '', md(levels(S['cv'])), '',
           '## CV contrasts (paired; interval; min, max, splits with a positive difference)', '', md(contrasts(S['cv'])), '',
           '## Test levels (mean over 3 seeds; 95% pair-bootstrap interval)', '', md(levels(S['test'])), '',
           '## Test contrasts (paired; interval; min, max, seeds with a positive difference)', '', md(contrasts(S['test'])), '',
           '## Herb-cluster check (candidate herbs resampled; one CV split and the test split of seed 0)', '', md(HC), '',
           f'The herb-cluster intervals are {wr.min():.1f} to {wr.max():.1f} times as wide as the pair-bootstrap intervals of the '
           'same split (width_ratio): the pair-level intervals above are too narrow by about that factor once herb-level '
           'dependence is allowed for, and neither interval includes the variation between lineages.', '',
           '## Single features (AUC, direction fixed on the fitting pairs, missing ranked last; CV over 15 splits, test mean)', '',
           md(ft[['name', 'group', 'mean', 'min', 'max', 'direction', 'test_mean']]), '',
           'Positives are herb pairs documented together in held-out (CV) or test lineages but in no formula of the training '
           'folds; this ranks pairs, it does not generate formulas, and a documented pair is not evidence of an effective '
           'combination.', '']
    (OUT / 'README.md').write_text('\n'.join(txt))
    for r in ('cv', 'test'):
        print(r)
        print(levels(S[r]).round(4).to_string(index=False))
        print(contrasts(S[r]).round(4).to_string(index=False))
    print(HC.round(4).to_string(index=False))

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int)
    ap.add_argument('--fold', choices=['0', '1', '2', '3', '4', 'test'])
    a = ap.parse_args()
    if a.seed is None:
        report()
    else:
        run(a.seed, a.fold if a.fold == 'test' else int(a.fold))
