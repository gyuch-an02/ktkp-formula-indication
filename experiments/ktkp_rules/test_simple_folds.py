#!/usr/bin/env python3
"""Fold-locality, cross-fitting, calibration and layout tests of simple_run.Split on the real data (seed 0, fold 0, both tasks).

Labels are replaced in memory (Task 1: indications; Task 2: herbs and doses) and the split is rebuilt; every column part of the
rows (candidate frequency, listed indications, block profiles or herb vectors and their coverage, query, dose columns) is
compared exactly. Group 0 (simple_run.CAL) is the calibration group, group 1 (simple_run.ES) the early-stopping group,
groups 2-4 (simple_run.FIT, "fitting groups") fit the model; G1 and G2 below are the first two fitting groups (2 and 3).
  split first     labels, herbs and doses of group 0 and of the held-out formulas replaced together: the candidate
                  vocabularies, the frequency, the fitting rows and labels, every part of every fitting row, the herb blocks of
                  every reference, the early-stopping rows and the fitted full model B3+H+R+C (100 fixed rounds, to bound
                  the test time; Task 2: also the dose rows and the dose model B3 with early stopping) are identical; every
                  candidate has >= 5 formulas in the fitting groups (Task 1: no missing frequency).
  early stopping  labels, herbs and doses of the early-stopping group replaced: the vocabularies, the frequency, the fitting
                  rows and labels and every part of the fitting, calibration and held-out rows and every herb block of those
                  references are identical, the early-stopping labels change, and the model B3 refitted on both has identical
                  trees up to the smaller of the two chosen round counts (only the number of rounds may change; Task 2 also
                  the dose model). The validation rows are every candidate of every early-stopping query (queries with a
                  candidate positive), each query's candidates in the fixed tie order, with the herb blocks of the held-out
                  rows; the chosen round is the first maximum of the recorded stopping measure (mean nDCG@10 over all of them),
                  which equals nDCG@10 recomputed from the model's scores of those rows, training stopped patience rounds after the chosen
                  round (or at the cap), and the model's booster predicts and saves the trees up to the chosen round.
  fold-locality   held-out labels replaced: no part of any row changes (Task 2: fitting dose rows and targets and every median
                  dose share too); Task 1 B1 gives the same Platt slope and intercept and the same held-out scores (the
                  calibrator never sees held-out rows).
  calibration     labels and herb records of group 0 replaced: no part of the fitting or held-out rows changes; Task 1 B1
                  gives the same held-out scores but another Platt slope and intercept (group 0 never enters the model fit).
  cross-fitting   herbs of G1 exchanged between pairs of its formulas (every herb count kept, so the vocabularies stay):
                  the R blocks (co-occurrence R and usage U) of the G1 reference do not change; Task 1: G1's R and U
                  profiles are its own doses applied to those unchanged vectors; Task 2: G1's R, U and median dose share
                  do not change; the R blocks of G2, the early-stopping group, group 0 and the held-out rows do. Task 2 also
                  with new doses only.
  usage           the U block of the fitting-group reference equals a direct count (log share, median dose share, share of
                  formulas where the herb has the largest dose share, ties included) for sampled herbs.
  equal weights   Task 1: the B2-equal listed column is the share of the formula's herbs whose entry lists the candidate.
  composition     Task 1 (B3): the composition columns of a formula are its own dose shares over the candidate-herb vocabulary
                  and their complement; herbs of G1 exchanged: only G1's composition columns change; identical
                  across the candidate rows of a formula (layout, model B3+H+R+C).
  layout          the formula-profile, coverage and composition columns (Task 1) and the query columns (Task 2, B3's K) are
                  identical across the candidate rows of a formula; the herb-vector columns (Task 2) are identical across the
                  rows of a candidate.
  B1              B1 depends on the candidate only: identical scores for every held-out and every group-0 formula.
  Platt           Task 1 B1: the Platt fit on group 0's scores and the held-out calibration check equal an independent
                  optimiser's maximum-likelihood fit (Nelder-Mead), with a gradient of ~0.
  matching        the matching columns (match:<b>, DESIGN 5) equal a loop computation of the centroids and cosines on the real split (G1 rows: the other
                  fitting groups only; held-out rows: all fitting groups); exchanging G1's herbs leaves G1's centroids unchanged and changes those of the
                  other keys; the permuted splits' columns come from the permuted vectors (see permutation).
  permutation     permutation 1 of each group (I, H, R, C), both tasks: the pool is the herbs of >= 1 formula of the fitting
                  groups that have a block of the group; the multiset of vectors (and has-block masks) among those herbs is
                  preserved, every other herb keeps its own; the non-zeros of the fitting rows of the permuted model (B2 for I,
                  B3 + the group otherwise) are recorded next to the observed ones.

Tuning (DESIGN 6-1): the tune stage's jobs run on B1 with the smoke grid (configurations 0 and 7) and choose; the fits that follow read their
model's chosen configuration (a forced table gives B1 and B2 other configurations than the default), also the permutation, fixed-round and match-rule
fits, and a changed table makes them stale.

The training rule stops a model after simple_run.PATIENCE = 100 rounds without improvement, at most simple_run.CAP = 10,000 rounds; the checks here are not
about the round count, so the module's cap is lowered to 60 rounds (200 for the early-stopping group's own checks), the rule's patience to 10 (20 there)
and the sensitivity's patience (simple_run.STOP, 50) to 5: the same code path, a test stage of about the length it had. The real cap and patience are
exercised on synthetic data in test_simple_units.py.

    python test_simple_folds.py [T]   (T = 1 or 2, default both; about 30 min per task on 3 threads; writes
                                       results/simple_t<T>/folds_test.tsv; exit code 1 on failure)
"""
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.update(STEP3_DEVICE='cpu', STEP3_THREADS='3', OMP_NUM_THREADS='3', OPENBLAS_NUM_THREADS='3', MKL_NUM_THREADS='3',
                  OMP_WAIT_POLICY='PASSIVE')
import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp

import provenance as pv
import simple_features as sf
import simple_run as sr
from scipy.optimize import minimize

sr.CAP = 60            # the monkeypatch of the docstring: train() reads simple_run.CAP and PATIENCE when training starts
sr.PATIENCE = 10       # the training rule's patience (the sensitivity's must stay below it: patience50 asserts that its round is not later)
sr.STOP = 5            # the patience of the patience-50 sensitivity, 5 here so that it can end before the lowered cap (patience50 reads it when called)
rows = []
KEYS = [*range(sr.NGROUP), 'held']
G1, G2 = sr.FIT[:2]


def add(task, check, ok, note=''):
    rows.append(dict(task=task, check=check, passed=bool(ok), note=note))


def same(a, b):
    if sp.issparse(a):
        return (a.shape == b.shape and np.array_equal(a.indptr, b.indptr) and np.array_equal(a.indices, b.indices)
                and np.array_equal(a.data, b.data, equal_nan=True))
    if isinstance(a, tuple):
        return all(same(u, v) for u, v in zip(a, b))
    return np.array_equal(a, b, equal_nan=True)


def match_rows(x, key, n=20, m=60):
    """A fixed sample of rows of reference key for the matching columns: the first n targets against the first m candidates."""
    n, m = min(n, len(x.targets[key])), min(m, x.ncand)
    return np.repeat(np.arange(n), m), np.tile(np.arange(m), n)


def parts(x, key):
    """Every column part of the rows of reference key (the frequency is one vector for all keys); the matching columns of a sample of rows."""
    f, e = match_rows(x, key)
    out = dict(I=x.I[key], comp=x.comp[key], **x.part[key], **{f'cov_{b}': v for b, v in x.cov[key].items()},
               **{f'match_{b}': x.match(key, b, f, e) for b in (*sf.MATCHED, *(('K',) if x.task == 1 else ()))})
    if x.task == 1:
        out['Ieq'] = x.Ieq[key]
    if x.task == 2:
        out.update(dose_med=x.dose_med[key], dose_n=x.dose_n[key])
    return out


def unchanged(x, y, key, skip=()):
    px, py = parts(x, key), parts(y, key)
    return all(same(a, py[k]) for k, a in px.items() if k not in skip)


def changed(x, y, key, name):
    return not same(parts(x, key)[name], parts(y, key)[name])


def loop_centroid(x, key, b, ind):
    """The centroid of the indication ind (a column of the fold vocabulary) for the rows of reference key by loops over the key's references (the fully dosed
    formulas of the fitting groups, without the key's own group for a fitting key) that document it and have coverage > 0; None without one."""
    ref = x.refs[key]
    ref = ref[x.s.fd[ref]]
    rows = []
    if b == 'K':                                                         # the composition (Task 1, 11-25): the dose shares over the candidate herbs, every such reference counts
        rows = [x.D.W[F].toarray().ravel()[x.c.hv] for F in ref[x.c.Q[ref][:, ind].toarray().ravel() > 0]]
        return np.mean(rows, 0) if rows else None
    V, has = x.blocks[key][b]
    for F in ref[x.c.Q[ref][:, ind].toarray().ravel() > 0]:
        w = x.D.W[F].toarray().ravel() * has
        nz = np.flatnonzero(w)
        if w[nz].sum() > 0:
            rows.append(w[nz] @ V[nz] / w[nz].sum())
    return np.mean(rows, 0) if rows else None


def loop_match(x, key, b, f, e):
    """match_b of the row (target f, candidate e) of reference key by loops: Task 1 cos(p_b(F), mu_b(e)), Task 2 cos(v_b(h), mean of the centroids of the
    query's vocabulary indications that have one); NaN as the rules say."""
    cos = lambda p, m: np.nan if not (np.isfinite(p).all() and np.isfinite(m).all()) or not np.linalg.norm(p) or not np.linalg.norm(m) else float(p @ m / (np.linalg.norm(p) * np.linalg.norm(m)))
    F = x.targets[key][f]
    if b == 'K':
        m = loop_centroid(x, key, b, e)
        return np.nan if m is None else cos(x.D.W[F].toarray().ravel()[x.c.hv], m)
    V, has = x.blocks[key][b]
    if x.task == 1:
        w = x.D.W[F].toarray().ravel() * has
        m = loop_centroid(x, key, b, e)
        return np.nan if m is None or not w.sum() else cos(w @ V / w.sum(), m)
    cents = [m for m in (loop_centroid(x, key, b, i) for i in x.c.Q[F].indices) if m is not None]
    h = x.c.hv[e]
    return np.nan if not cents or not has[h] else cos(V[h], np.mean(cents, 0))


def matching(task, x, what='unchanged data'):
    """Matching columns on the real split (what: the data of the split) against an independent loop computation (the same references, profiles and centroids written out formula by
    formula): a fitting key (G1: the other two fitting groups only) and the held-out key (all fitting groups), blocks H1, H4, R and C1."""
    ok, n = True, 0
    for key in (G1, 'held'):
        f, e = (a[::37][:40] for a in match_rows(x, key, 30, 120))
        for b in ('H1', 'H4', 'R', 'C1', *(('K',) if task == 1 else ())):
            got = x.match(key, b, f, e)
            want = np.array([loop_match(x, key, b, i, j) for i, j in zip(f, e)])
            ok &= np.allclose(got, want, atol=2e-5, equal_nan=True) and np.isfinite(got).any()
            n += len(f)
    add(task, f'matching ({what}): the columns of the fitting rows of G1 (references: the other fitting groups, fully dosed) and of the held-out rows (all fitting groups) equal a loop '
        'computation of the centroids and cosines (blocks H1, H4, R, C1; Task 1 also the composition K)', ok, f'{n} rows compared')


def new_labels(Y, F, rng):
    Y = Y.copy()
    for i in F:
        k = max(int(Y[i].sum()), 1)
        Y[i] = False
        Y[i, rng.choice(Y.shape[1], k, replace=False)] = True
    return Y


def new_herbs(X, W, F, rng, keep_herbs=False):
    """Random herbs (same number) with random dose shares for the formulas F; keep_herbs: new doses only."""
    X, W = X.tolil(copy=True), W.tolil(copy=True)
    for i in F:
        h = X.rows[i] if keep_herbs else sorted(rng.choice(X.shape[1], len(X.rows[i]), replace=False).tolist())
        d = rng.random(len(h)) + 0.1
        X.rows[i], X.data[i] = list(h), [1.0] * len(h)
        W.rows[i], W.data[i] = list(h), (d / d.sum()).astype(np.float32).tolist()
    return X.tocsr(), W.tocsr()


def swap_herbs(X, W, F, rng):
    """Perturb the formulas F without changing any herb's count over F or any formula's herb count (so the herb vocabulary
    stays): consecutive pairs of a random order exchange one herb that only one of them has; the dose share stays with its
    slot."""
    X, W = X.tolil(copy=True), W.tolil(copy=True)
    F = rng.permutation(F)
    for i, j in zip(F[0::2], F[1::2]):
        a_only, b_only = sorted(set(X.rows[i]) - set(X.rows[j])), sorted(set(X.rows[j]) - set(X.rows[i]))
        if not a_only or not b_only:
            continue
        a, b = rng.choice(a_only), rng.choice(b_only)
        for r, old, new in ((i, a, b), (j, b, a)):
            w = W[r, old]
            X[r, old], W[r, old] = 0, 0
            X[r, new], W[r, new] = 1, w
    X, W = X.tocsr(), W.tocsr()
    X.eliminate_zeros(), W.eliminate_zeros()
    return X, W


def data(x, **kw):
    """The split's input arrays with some replaced. Replacing Y (labels over the vocabulary) replaces the documented
    indications (Doc) of the changed formulas by the same vocabulary indications."""
    s = x.s
    X = sp.csr_matrix(s.X, dtype=np.float32)
    X.data[:] = 1
    d = dict(dict(Y=s.Y, X=X, W=sp.csr_matrix(s.Wd, dtype=np.float32), Doc=x.D.Doc), **kw)
    if 'Y' in kw and 'Doc' not in kw:
        cols = np.array([s.ind_pos[v] for v in s.V])                       # vocabulary index -> column of Doc
        Doc = x.D.Doc.tolil(copy=True)
        for i in np.flatnonzero((kw['Y'] != s.Y).any(1)):
            Doc.rows[i], Doc.data[i] = sorted(cols[np.flatnonzero(kw['Y'][i])].tolist()), [1.0] * int(kw['Y'][i].sum())
        d['Doc'] = Doc.tocsr()
    return d


def check_platt(score, y, name):
    """The Newton fit equals Nelder-Mead's maximum-likelihood fit; gradient ~0."""
    score, y = np.asarray(score, np.float64), np.asarray(y, np.float64)
    nll = lambda w: np.sum(np.logaddexp(0, w[0] * score + w[1]) - y * (w[0] * score + w[1]))
    ab = np.array(sf.platt(score, y))
    nm = minimize(nll, ab + [0.1, -0.1], method='Nelder-Mead', options=dict(xatol=1e-9, fatol=1e-9, maxiter=20_000)).x
    p = 1 / (1 + np.exp(-(ab[0] * score + ab[1])))
    grad = np.abs([np.sum((p - y) * score), np.sum(p - y)]).max() / len(y)
    add(1, f'Platt equals Nelder-Mead: {name}', np.abs(ab - nm).max() < 1e-4 and nll(ab) <= nll(nm) + 1e-6 and grad < 1e-9,
        f'Newton {ab.round(6).tolist()}, Nelder-Mead {nm.round(6).tolist()}, gradient per row {grad:.1e}')


def calibration_stats(task, x, S, ab):
    """The calibration check of a split (D20) against independent optimisers: slope = the joint logistic fit of the outcome on the
    calibrated logit, intercept = calibration-in-the-large (offset fit), rows and decile sums consistent."""
    _, _, _, check = x.evaluate(S, ab)
    z, y = (ab[0] * S.astype(np.float64) + ab[1]).ravel(), x.labels(x.held).ravel().astype(np.float64)
    nll2 = lambda w: np.sum(np.logaddexp(0, w[0] * z + w[1]) - y * (w[0] * z + w[1]))
    nll1 = lambda a: np.sum(np.logaddexp(0, z + a[0]) - y * (z + a[0]))
    joint = minimize(nll2, [1.0, 0.0], method='Nelder-Mead', options=dict(xatol=1e-9, fatol=1e-9, maxiter=20_000)).x
    offset = minimize(nll1, [0.0], method='Nelder-Mead', options=dict(xatol=1e-10, fatol=1e-10)).x[0]
    dec = np.array(check['deciles'])
    add(task, 'calibration check (B1): slope = joint fit on the calibrated logit, intercept = offset fit, rows and deciles consistent',
        abs(check['slope'] - joint[0]) < 1e-4 and abs(check['intercept'] - offset) < 1e-5 and check['rows'] == len(y)
        and dec[:, 2].sum() == len(y) and np.isclose(dec[:, 1].sum(), y.sum()) and np.isclose(dec[:, 0].sum(), (1 / (1 + np.exp(-z))).sum()),
        f"slope {check['slope']:.4f} (Nelder-Mead {joint[0]:.4f}), intercept {check['intercept']:.4f} ({offset:.4f}), joint fit's intercept {joint[1]:.4f}")


def top10_check(task, x, S, ab):
    """Saved top-10 lists reproduce the ranks of the documented candidates (D25): a positive is in its formula's list exactly when
    rank <= 10 (= hit); the lists have ten distinct candidates in descending score order."""
    m, (fi, ci), p, _ = x.evaluate(S, ab)
    top = m['top10']
    inlist = (top[fi] == ci[:, None]).any(1)
    sc = np.take_along_axis(S, top.astype(int), 1)
    add(task, 'top-10 lists: shape, distinct candidates, descending scores, and a positive is listed exactly when rank <= 10',
        top.shape == (len(x.held), sr.sf.TOP) and top.dtype == np.int16 and all(len(set(r)) == sr.sf.TOP for r in top[:500])
        and (np.diff(sc, axis=1) <= 0).all() and np.array_equal(inlist, p['rank'] <= 10) and np.array_equal(inlist, p['hit']),
        f'{len(x.held)} formulas, {int(inlist.sum())} of {len(ci)} positives in a list')


def fit_nnz(x, parts):
    """Non-zeros of the block columns of the fitting rows (listed share, block profiles or vectors, coverage). A Task 1 model has no profile
    column of a matched block (11-25: only U's), so it counts the coverage there."""
    n = 0
    for j in sr.FIT:
        f, e = x.rows[j]
        r = f if x.task == 1 else e
        for b in (b for b in parts if b not in ('K', sr.RAW)):             # K (composition) is never permuted
            profile = not (x.task == 1 and sr.RAW not in parts and b in sf.MATCHED)
            n += (np.count_nonzero(x.I[j][f, e]) if b == 'I' else
                  (np.diff(x.part[j][b].indptr)[r].sum() if profile else 0) + np.count_nonzero(x.cov[j][b][r]))
    return int(n)


def permutations(task, x):
    used = np.asarray(x.s.X[x.fit_groups].sum(0)).ravel() > 0      # herbs of >= 1 formula of the fitting groups
    for src in 'IHRC':
        y = sr.Split(task, 0, 0, perm=(src, 1))
        names = ('I',) if src == 'I' else sr.SOURCES[src]
        pool = used & np.any([x.blocks['held'][b][1] for b in names], 0)
        ok_ms = ok_rest = True
        for key in x.blocks:
            for b in names:
                (V, h), (W, g) = x.blocks[key][b], y.blocks[key][b]
                rows = lambda M, m: sorted(r.tobytes() for r in M[m])
                ok_ms &= rows(V, used & h) == rows(W, used & g) and h[used].sum() == g[used].sum()
                ok_rest &= np.array_equal(V[~pool], W[~pool], equal_nan=True) and np.array_equal(h[~pool], g[~pool])
        add(task, f'permutation {src}: multiset of vectors and masks among formula herbs preserved', ok_ms and y.perm_herbs == pool.sum(),
            f'{y.perm_herbs} herbs permuted')
        add(task, f'permutation {src}: herbs outside the pool keep their own vectors', ok_rest)
        model = sr.ALL[sr.perm_model(src)[0]]
        a, b = fit_nnz(x, model), fit_nnz(y, model)
        add(task, f'permutation {src}: non-zeros of the fitting rows (recorded)', True, f'observed {a:,}, permuted {b:,}, ratio {b / a:.3f}')
        f, e = match_rows(x, 'held', 30, 80)
        mx, my = ({b: z.match('held', b, f, e) for b in (*sf.MATCHED, *(('K',) if task == 1 else ()))} for z in (x, y))
        moved = [b for b in sf.MATCHED if not same(mx[b], my[b])]
        add(task, f'permutation {src}: the matching columns see the permuted vectors (profiles and centroids are computed after the permutation): exactly the blocks of the permuted '
            f'group change{"" if src != "I" else " (none for I)"} (Task 1: the composition matching column K is not permuted) and the permuted split\'s columns equal a loop computation from its permuted blocks',
            moved == [b for b in sf.MATCHED if b in names] and (task == 2 or same(mx['K'], my['K'])) and all(np.allclose(my[b][::53], [loop_match(y, 'held', b, i, j) for i, j in zip(f[::53], e[::53])], atol=2e-5, equal_nan=True)
                                                                    for b in sf.MATCHED if b in ('H1', 'R', 'C1')), f'changed: {moved}')


def group(x, j):
    """Formulas of lineage group j (all formulas of the group's lineages, dosed or not)."""
    return x.c.fit_all[x.g_all == j]


MODEL_KEYS = [*sr.FIT, sr.ES, 'held']


def split_first(task, x, rng):
    """Labels, herbs and doses of group 0 and the held-out formulas replaced together."""
    s, D0 = x.s, data(x)
    F = np.union1d(group(x, sr.CAL), np.flatnonzero(s.cv_masks(0) == 0))       # group 0 and every held-out formula
    X1, W1 = new_herbs(D0['X'], D0['W'], F, rng)
    y = sr.Split(task, 0, 0, data=data(x, Y=new_labels(s.Y, F, rng), X=X1, W=W1))
    add(task, 'split first: perturbation changed labels and herbs of group 0 and the held-out formulas',
        (y.c.Q[F] != x.c.Q[F]).nnz > 0 and (X1[F] != D0['X'][F]).nnz > 0, f'{len(F)} formulas')
    add(task, 'split first: candidate vocabularies unchanged', same(x.c.vocab, y.c.vocab) and same(x.c.hv, y.c.hv),
        f'{len(x.c.vocab)} indications, {len(x.c.hv)} herbs')
    add(task, 'split first: frequency, fitting rows and labels unchanged', same(x.freq, y.freq) and same(x.y, y.y)
        and same(x.sizes, y.sizes) and all(same(x.rows[j], y.rows[j]) and same(x.targets[j], y.targets[j]) for j in sr.FIT))
    add(task, 'split first: every part of every fitting and early-stopping row unchanged',
        all(unchanged(x, y, j) for j in (*sr.FIT, sr.ES)) and same(x.labels(x.targets[sr.ES]), y.labels(y.targets[sr.ES])))
    add(task, 'split first: herb blocks of every reference unchanged', all(same(x.blocks[k][b], y.blocks[k][b])
                                                                        for k in x.blocks for b in x.blocks[k]))
    name = sr.FULL
    full = sr.ALL[name]
    x.fit(full, rounds=100), y.fit(full, rounds=100)          # fixed rounds bound the test time; inputs are what is tested
    add(task, f'split first: fitted full model {name} identical (100 fixed rounds)',
        x.model.model_to_string() == y.model.model_to_string())
    if task == 2:
        add(task, 'split first: fitting and early-stopping dose rows and targets unchanged',
            all(same(x.dose_rows[j], y.dose_rows[j]) and same(x.dose_y[j], y.dose_y[j]) for j in (*sr.FIT, sr.ES)))
        x.fit_dose(sr.MODELS['B3']), y.fit_dose(sr.MODELS['B3'])
        add(task, 'split first: dose model B3 (training rule) identical', x.dose_model.model_to_string() == y.dose_model.model_to_string())
    G = x.fit_groups
    n_ind = np.asarray(s.Y[G][:, x.c.vocab].sum(0)).ravel()
    n_herb = np.asarray(D0['X'][G][:, x.c.hv].sum(0)).ravel()
    add(task, 'split first: every candidate has >= 5 formulas in the fitting groups', n_ind.min() >= s.MINSUP and n_herb.min() >= s.MINSUP
        and (task == 2 or not np.isnan(x.freq).any()),
        f'min indication {n_ind.min()}, min herb {n_herb.min()}; candidates with a missing frequency {int(np.isnan(x.freq).sum())}')


def early_stopping(task, x, rng):
    """The early-stopping group (D12): every candidate of each of its queries (every evaluable formula of the group, with or without a
    candidate positive; 2026-12-02) with the herb blocks of the held-out rows, candidates in the fixed tie order; the stopping measure is
    LightGBM's unweighted binary log loss over all of them; the group changes only the number of rounds."""
    s, D0, ES = x.s, data(x), sr.ES
    T = x.targets[ES]
    P = x.labels(T)
    m = x.ncand
    seq = sr.EsRows(x, sr.MODELS['B3'])
    first = seq[0:3 * m]
    q = np.repeat(np.arange(3), m)
    add(task, 'early stopping: the validation rows are every candidate of every early-stopping query, each query in the fixed tie '
        'order, built from the same parts as every other row (batches of the Sequence)',
        len(seq) == len(T) * m and (np.diff(x.tie[x.cand_order]) > 0).all()
        and np.array_equal(first, x.matrix(ES, q, x.cand_order[np.tile(np.arange(m), 3)], sr.MODELS['B3']).toarray(), equal_nan=True)       # match:K is NaN where undefined
        and np.array_equal(seq[m + 5], first[m + 5], equal_nan=True), f'{len(T)} queries x {m} candidates = {len(seq)} rows')
    add(task, 'early stopping: the rows carry the herb blocks of the held-out rows (fitting-group reference)',
        same(x.refs[ES], x.refs['held']) and all(same(x.blocks[ES][b], x.blocks['held'][b]) for b in x.blocks['held']))
    parts = sr.MODELS['B3']
    cap0, pat0 = sr.CAP, sr.PATIENCE
    sr.CAP, sr.PATIENCE = 200, 20
    x.fit(parts)
    hist, best = np.array(x.es_history), x.model.best_iteration
    z_ = x.scores(x.model, ES, parts).astype(np.float64)
    mine = float(np.mean(np.where(P, np.logaddexp(0, -z_), np.logaddexp(0, z_))))
    add(task, 'training rule (B3): chosen round = first minimum of the recorded stopping measure; the training stopped patience rounds after it (or at the cap); '
        'the booster predicts and saves the best rounds', best == int(np.argmin(hist)) + 1 == sr.best_round(hist) == sr.best_round(hist, stop=sr.PATIENCE)
        and len(hist) == min(best + sr.PATIENCE, sr.CAP) == x.model.rounds_run and x.model.num_trees() == best
        and lgb.Booster(model_str=x.model.model_to_string()).num_trees() == best, f'best {best}, run {len(hist)}')
    add(task, 'early stopping (B3): the recorded stopping measure at the chosen round = the unweighted binary log loss (nats per row) over all candidates of '
        'the early-stopping queries, those without a candidate positive included, recomputed from the model\'s raw scores (float32: to 1e-6)',
        abs(mine - hist[best - 1]) < 1e-6 * hist[best - 1] and not P.any(1).all(), f'recorded {hist[best - 1]:.8f}, recomputed {mine:.8f}; {int((~P.any(1)).sum())} of {len(P)} queries without a candidate positive')
    F = group(x, ES)
    X1, W1 = new_herbs(D0['X'], D0['W'], F, rng)
    y = sr.Split(task, 0, 0, data=data(x, Y=new_labels(s.Y, F, rng), X=X1, W=W1))
    add(task, 'early stopping: perturbation changed labels and herbs of the early-stopping group and its candidate labels',
        (X1[F] != D0['X'][F]).nnz > 0 and (y.c.Q[F] != x.c.Q[F]).nnz > 0 and not same(x.labels(x.targets[ES]), y.labels(y.targets[ES])), f'{len(F)} formulas')
    add(task, 'early stopping: vocabularies, frequency, fitting rows and labels unchanged', same(x.c.vocab, y.c.vocab)
        and same(x.c.hv, y.c.hv) and same(x.freq, y.freq) and same(x.y, y.y) and same(x.sizes, y.sizes)
        and all(same(x.rows[j], y.rows[j]) for j in sr.FIT))
    add(task, 'early stopping: every part of the fitting, calibration and held-out rows and their herb blocks unchanged',
        all(unchanged(x, y, k) for k in (*sr.FIT, sr.CAL, 'held'))
        and all(same(x.blocks[k][b], y.blocks[k][b]) for k in (*sr.FIT, sr.CAL, 'held') for b in x.blocks[k]))
    y.fit(parts)
    sr.CAP, sr.PATIENCE = cap0, pat0
    k = min(best, y.model.best_iteration)
    trees = lambda m: m.dump_model(num_iteration=k)['tree_info']
    add(task, 'early stopping: B3 refitted has identical trees up to the smaller chosen round count (only the rounds change)',
        trees(x.model) == trees(y.model), f'rounds {best} -> {y.model.best_iteration}')
    if task == 2:
        add(task, 'early stopping: fitting dose rows and targets unchanged',
            all(same(x.dose_rows[j], y.dose_rows[j]) and same(x.dose_y[j], y.dose_y[j]) for j in sr.FIT))
        x.fit_dose(parts), y.fit_dose(parts)
        k = min(x.dose_rounds, y.dose_rounds)
        hd = np.array(x.dose_history)
        add(task, 'training rule (dose B3): stopped patience rounds after the chosen round (or at the cap), chosen round = first minimum of the validation L2; identical trees up to the '
            'smaller chosen round count after the perturbation', x.dose_rounds == int(np.argmin(hd)) + 1
            and len(hd) == min(x.dose_rounds + sr.PATIENCE, sr.CAP) == x.dose_rounds_run and trees(x.dose_model) == trees(y.dose_model),
            f'rounds {x.dose_rounds} -> {y.dose_rounds}')


def row_order(task, x):
    """Fitting rows: each query's candidates in the fixed tie order of the evaluation, no row order that favours positives (B02)."""
    ok, pos = True, []
    for j in sr.FIT:
        f, e = x.rows[j]
        df, dt = np.diff(f), np.diff(x.tie[e])
        ok &= bool(((df > 0) | ((df == 0) & (dt > 0))).all())
        y = x.labels(x.targets[j])[f, e]
        rel = (np.arange(len(f)) - np.searchsorted(f, f)) / np.maximum(np.bincount(f)[f] - 1, 1)   # position inside the query
        pos.append(rel[y].mean())
    add(task, 'row order: the rows of every fitting query are in the fixed tie order', ok,
        f'mean relative position of positives per fitting group {np.round(pos, 3).tolist()}')


def references(task, x, rng):
    """Reference formulas are every formula of the fitting groups with herbs, whatever its indications or doses (D10, B03):
    the references, the candidate frequency (Task 2) and the herb blocks do not depend on any indication label."""
    s, D0 = x.s, data(x)
    herbs = np.asarray(D0['X'].sum(1)).ravel() > 0
    fg = x.fit_groups[herbs[x.fit_groups]]
    add(task, 'references: every formula of the fitting groups with herbs (indications and doses not required)',
        same(x.refs['held'], fg) and all(set(x.refs[j]) == set(fg[x.g_all[np.searchsorted(x.c.fit_all, fg)] != j]) for j in sr.FIT)
        and x.n_ref == len(fg), f'{len(fg)} of {len(x.fit_groups)} fitting-group formulas')
    y = sr.Split(task, 0, 0, data=data(x, Y=new_labels(s.Y, np.arange(s.Y.shape[0]), rng)))
    keep = [b for b in x.blocks['held'] if b != 'I']
    add(task, 'references: the indications of every formula replaced: references, herb blocks (H, R, C) of every reference and '
        'the herb vocabulary unchanged' + ('; the candidate frequency too' if task == 2 else ''),
        all(same(x.refs[k], y.refs[k]) for k in x.refs) and same(x.c.hv, y.c.hv)
        and all(same(x.blocks[k][b], y.blocks[k][b]) for k in x.blocks for b in keep) and (task == 1 or same(x.freq, y.freq)))


def populations(task, x):
    """Calibration formulas are selected like the held-out ones (B05): the formulas of group 0 that satisfy the held-out rule
    (Task 1: fully dosed; Task 2: with herbs), whether or not they have a candidate positive."""
    s = x.s
    ok = s.fd if task == 1 else np.asarray(x.D.X.sum(1)).ravel() > 0
    cal = x.c.fit_all[(x.g_all == sr.CAL) & ok[x.c.fit_all]]
    rowless = (~x.labels(x.targets[sr.CAL]).any(1)).sum()
    add(task, 'calibration group: its formulas selected like the held-out ones (group 0 with the held-out rule)',
        same(x.targets[sr.CAL], cal), f'{len(cal)} formulas, {int(rowless)} without a candidate positive')
    ev = lambda j: x.c.fit_all[(x.g_all == j) & (s.fd[x.c.fit_all] if task == 1 else (np.asarray(x.D.X.sum(1)).ravel() > 0)[x.c.fit_all])]
    add(task, 'fitting and early-stopping queries (2026-12-02): every evaluable formula of the group (selected like the held-out ones), with or without a candidate positive, '
        'every query with rows',
        all(same(np.sort(x.targets[j]), np.sort(ev(j))) for j in (*sr.FIT, sr.ES)) and all(len(np.unique(x.rows[j][0])) == len(x.targets[j]) for j in sr.FIT)
        and any(not x.labels(x.targets[j]).any(1).all() for j in sr.FIT),
        f'queries per group {[len(x.targets[j]) for j in (*sr.FIT, sr.ES)]}, without a candidate positive {[int((~x.labels(x.targets[j]).any(1)).sum()) for j in (*sr.FIT, sr.ES)]}')
    starts = np.r_[0, np.cumsum(x.sizes)[:-1]]
    npos = np.add.reduceat(x.y.astype(float), starts)
    ds, _ = x.train_set(sr.MODELS['B1'], x.params(sr.OBJECTIVE))
    add(task, 'fitting rows (2026-12-02): binary objective, no query groups, the rows weighted by ipw_weights: positives 1, the sampled negatives of a formula '
        '(candidates - positives) / sampled negatives, so every formula\'s weights add up to the candidates',
        sr.OBJECTIVE == 'binary' and x.params(sr.OBJECTIVE)['objective'] == 'binary' and ds.get_group() is None and np.allclose(ds.get_weight(), x.w, rtol=1e-6)
        and np.allclose(x.w[x.y.astype(bool)], 1) and np.allclose(np.add.reduceat(x.w, starts), x.ncand)
        and np.allclose(x.w[~x.y.astype(bool)], np.repeat((x.ncand - npos) / (x.sizes - npos), x.sizes)[~x.y.astype(bool)]),
        f'{len(x.sizes)} formulas, weights of the negatives {x.w[~x.y.astype(bool)].min():.2f}-{x.w[~x.y.astype(bool)].max():.2f}')


def query(x):
    """Task 2: the query is every documented indication of the formula (B04): the listed share of a herb is the share of those
    indications its entry lists (full listed matrix); K has the vocabulary columns only; every held-out formula with herbs is
    evaluated, whether or not it has an indication in the vocabulary."""
    s, c = x.s, x.c
    herbs = np.asarray(x.D.X.sum(1)).ravel() > 0
    held = np.flatnonzero((s.cv_masks(0) == 0) & herbs)
    add(2, 'query: held-out formulas = every held-out formula with herbs', same(x.held, held),
        f'{len(held)} formulas, {int((np.asarray(c.Q[held].sum(1)).ravel() == 0).sum())} without an indication in the vocabulary')
    n_all = np.array([len(set(s.G['ind_of'][p])) for p in s.AF.preCd.to_numpy()[x.held]])
    n_voc = np.asarray(c.Q[x.held].sum(1)).ravel()
    own = np.flatnonzero((n_voc > 0) & (n_all > n_voc))
    ok = len(own) > 0
    for i in own[:30]:                                      # formulas with in- and out-of-vocabulary indications
        docs = {s.ind_pos[d] for d in s.G['ind_of'][s.AF.preCd.to_numpy()[x.held[i]]]}
        for j in np.random.default_rng(i).choice(len(c.hv), 20, replace=False):
            ok &= np.isclose(x.I['held'][i, j], np.mean([s.A3d[d, c.hv[j], 0] > 0 for d in docs]), atol=1e-6)
    add(2, 'query: listed share = documented indications listed by the herb entry / all documented indications (out-of-vocabulary '
        'ones in the denominator and the numerator)', ok, f'{len(own)} held-out formulas with out-of-vocabulary indications')
    add(2, 'query: K is the multi-hot over the vocabulary indications only', x.comp['held'].shape[1] == len(c.vocab)
        and same(x.comp['held'], c.Q[x.held]))


def dose_inputs(x, rng):
    """Task 2 dose part (B09): B1's herb count is every herb of the formula and the median dose share is U's (all-herb shares of
    the reference formulas); the target and the softmax stay within the formula's candidate herbs (shares sum to 1 there)."""
    s, c, D0 = x.s, x.c, data(x)
    n_herbs = np.asarray(D0['X'].sum(1)).ravel()
    ok_n = all(same(x.dose_n[k], n_herbs[x.targets[k]].astype(np.float32)) for k in KEYS)
    n_cand = np.asarray(D0['X'][:, c.hv].sum(1)).ravel()
    outside = int((n_herbs[x.held] > n_cand[x.held]).sum())
    r = x.refs['held']
    rf = r[s.fd[r]]
    Wr = D0['W'][rf].tocsc()
    ok_med = True
    for j in rng.choice(len(c.hv), 100, replace=False):
        sh = Wr.data[Wr.indptr[c.hv[j]]:Wr.indptr[c.hv[j] + 1]]
        ok_med &= np.isclose(x.dose_med['held'][j], np.median(sh) if len(sh) else np.nan, rtol=1e-6, equal_nan=True)
    f, _ = x.dose_rows['held']
    sums = np.bincount(f, weights=x.dose_y['held'])[np.unique(f)]
    add(2, 'dose: B1 herb count = every herb of the formula; median dose share = all-herb shares of the reference (100 herbs); '
        'targets sum to 1 over the formula\'s candidate herbs', ok_n and ok_med and np.allclose(sums, 1, atol=1e-5) and outside > 0
        and (x.dosed_candidates <= n_herbs[x.held]).all(),
        f'{outside} of {len(x.held)} held-out formulas have a herb outside the candidates')


def check_usage(task, x, rng):
    """U of the fitting-group reference against a direct count for 200 sampled herbs that have it."""
    s, r, D0 = x.s, x.refs['held'], data(x)
    U, has = x.blocks['held']['U']
    rf = r[s.fd[r]]
    Wr = D0['W'][rf].toarray()                       # fully dosed reference formulas x herbs (float32, as the model input)
    top = Wr.max(1)
    ok = True
    for h in rng.choice(np.flatnonzero(has), 200, replace=False):
        d = Wr[:, h] > 0
        share, lead = Wr[d, h], Wr[d, h] >= top[d]
        n = (D0['X'][r][:, h].toarray() > 0).sum()
        direct = [np.log(n / len(r)), np.median(share) if d.any() else np.nan, lead.mean() if d.any() else np.nan]
        ok &= np.allclose(U[h], direct, rtol=1e-6, equal_nan=True)
    ref_herbs = np.asarray(s.X[r].sum(0)).ravel() > 0
    undosed = has & ~(Wr > 0).any(0)
    add(task, 'usage: U equals a direct count (200 herbs; log share over all reference formulas); the herbs without a fully dosed '
        'reference formula have the log share and NaN dose columns', ok and not U[~has].any() and (has == ref_herbs).all()
        and np.isfinite(U[has, 0]).all() and np.isnan(U[undosed, 1:]).all() and np.isfinite(U[has & ~undosed]).all(),
        f'{int(has.sum())} herbs with U; {int(undosed.sum())} without a fully dosed reference formula')


def b1_constant(task, x, S):
    """B1 depends on the candidate only: every held-out formula (query) gets the same scores, and so do group 0's."""
    add(task, 'B1: identical scores for every held-out formula and every group-0 formula (candidate only)',
        (S == S[0]).all() and (x.cal_scores.reshape(-1, x.ncand) == S[0]).all(), f'{len(S)} held-out, {x.ncand} candidates')


def columns_t1(x):
    """Task 1 columns on the real split (user decision 11-25): a main model has no formula-level raw column; B3+H+R+C is identity, frequency, I, 8 coverage, match:K, 7 matching and U's
    3 columns (22); the raw-structure models are the columns of before 11-25, part by part from the split's own pieces."""
    f, e = (a[:3000] for a in x.rows[G1])
    raw_blocks = {'K', 'H1', 'H2', 'H3', 'H4', 'R', 'C1', 'C2'}
    main = {n: p for n, p in sr.ALL.items() if sr.RAW not in p}                         # the ten, the seven B2-based models, the fifteen B1-based ones (DESIGN 6-3) and B2-equal
    lists = {n: sr.columns(x, p) for n, p in main.items()}
    full = list(lists['B3+H+R+C'].block)
    add(1, 'Task 1 columns: no main model has a formula-level raw column (no K herb or outside column, no profile of H1-H4, R, C1, C2); only U\'s three raw columns; B3+H+R+C has 22 columns, B3 four',
        all(not raw_blocks & set(c.block) for c in lists.values()) and len(full) == 22 and len(lists['B3']) == 4 and full.count('U') == 3
        and all(len(c) == x.matrix(G1, f[:5], e[:5], main[n]).shape[1] for n, c in lists.items()) and len(main) == 33, f'B3+H+R+C: {full}')
    P_, B_ = x.part[G1], ['H1', 'H2', 'H3', 'H4', 'R', 'U', 'C1', 'C2']
    for name, parts in sr.RAW_MODELS.items():
        blocks = [b for b in B_ if b in parts]
        want = np.column_stack([e, x.freq[e], x.I[G1][f, e]] + [x.cov[G1][b][f] for b in blocks] + [x.match(G1, b, f, e) for b in blocks if b in sf.MATCHED]
                               + [x.comp[G1][f].toarray()] + [P_[b][f].toarray() for b in blocks])
        got = x.matrix(G1, f, e, parts).toarray()
        add(1, f'raw-structure model {name}: the columns of before 11-25 (the herb dose shares and the outside share of K, the profile of every block, no match:K), part by part from the split',
            got.shape == want.shape and np.allclose(got, want, equal_nan=True, atol=1e-6) and len(sr.columns(x, parts)) == got.shape[1] and 'match:K' not in set(sr.columns(x, parts).block),
            f'{got.shape[1]} columns')


def task1():
    x = sr.Split(1, 0, 0)
    rng = np.random.default_rng(20261123)
    D0 = data(x)
    S0, ab0, _ = x.fit(sr.MODELS['B1'])
    b1_constant(1, x, S0)
    calibration_stats(1, x, S0, ab0)
    top10_check(1, x, S0, ab0)
    check_platt(x.cal_scores, x.labels(x.targets[sr.CAL]).ravel(), 'B1 Platt on group 0 (all candidates)')
    check_platt(ab0[0] * S0.astype(np.float64).ravel() + ab0[1], x.labels(x.held).ravel(), 'B1 held-out calibration check')

    y = sr.Split(1, 0, 0, data=data(x, Y=new_labels(x.s.Y, x.held, rng)))
    add(1, 'perturbation changed held-out labels', (y.labels(x.held) != x.labels(x.held)).any(1).mean() > 0.5)
    add(1, 'fold-locality: fitting rows and labels unchanged', same(x.y, y.y) and same(x.sizes, y.sizes)
        and all(same(x.rows[j], y.rows[j]) for j in sr.FIT))
    add(1, 'fold-locality: every part of every row unchanged', same(x.freq, y.freq) and all(unchanged(x, y, k) for k in KEYS))
    S1, ab1, _ = y.fit(sr.MODELS['B1'])
    add(1, 'calibrator never sees held-out rows: same Platt slope and intercept', ab0 == ab1, f'{ab0}')
    add(1, 'fold-locality: same held-out scores (B1)', same(S0, S1))

    g0 = group(x, sr.CAL)
    X1, _ = new_herbs(D0['X'], D0['W'], g0, rng)
    y = sr.Split(1, 0, 0, data=data(x, Y=new_labels(x.s.Y, g0, rng), X=X1))
    add(1, 'perturbation changed group-0 labels', (y.labels(x.targets[sr.CAL]) != x.labels(x.targets[sr.CAL])).any(1).mean() > 0.5)
    add(1, 'calibration group: no part of fitting or held-out rows changes', same(x.freq, y.freq)
        and all(unchanged(x, y, k) for k in MODEL_KEYS) and same(x.y, y.y))
    S2, ab2, _ = y.fit(sr.MODELS['B1'])
    add(1, 'calibration group never enters the model fit: same held-out scores (B1)', same(S0, S2))
    add(1, 'calibration group: Platt slope and intercept follow its labels', ab2 != ab0, f'{ab2}')

    X1, W1 = swap_herbs(D0['X'], D0['W'], group(x, G1), rng)
    y = sr.Split(1, 0, 0, data=data(x, X=X1, W=W1))
    T1 = x.targets[G1]
    add(1, 'own record: perturbation kept the vocabularies and changed G1', same(x.c.hv, y.c.hv) and same(x.c.vocab, y.c.vocab)
        and (X1[T1] != D0['X'][T1]).nnz > 0, f'{(X1 != D0["X"]).nnz // 2} herb entries moved')
    add(1, 'own record: R and U vectors of the G1 reference unchanged',
        all(same(x.blocks[G1][b], y.blocks[G1][b]) for b in ('R', 'U')))
    add(1, "own record: G1's R and U profiles = its own doses applied to the unchanged G1 vectors",
        all(np.allclose(y.part[G1][b].toarray(), sf.pool(W1[T1], *x.blocks[G1][b]), equal_nan=True, rtol=1e-6) and
            np.allclose(y.cov[G1][b], sf.coverage(W1[T1], x.blocks[G1][b][1])) for b in ('R', 'U')))
    add(1, 'own record: R and U vectors of G2, the early-stopping group, group 0 and held-out rows change',
        all(not same(x.blocks[k][b], y.blocks[k][b]) for k in (G2, sr.ES, sr.CAL, 'held') for b in ('R', 'U')))
    side = lambda z, k, b: z.match_side(k, b)[0][0]                       # the unit centroids the key's rows are matched against
    add(1, "matching (cross-fitting): the centroids of G1's rows (built from the other fitting groups) do not change when G1's herbs are exchanged, in every block; those of G2, "
        "the early-stopping, calibration and held-out rows (all fitting groups, G1 included) change in the static block H1 and in R",
        all(same(side(x, G1, b), side(y, G1, b)) for b in sf.MATCHED)
        and all(not same(side(x, k, b), side(y, k, b)) for k in (G2, sr.ES, sr.CAL, 'held') for b in ('H1', 'R'))
        and side(x, sr.ES, 'H1') is side(x, 'held', 'H1') is side(x, sr.CAL, 'H1'))
    add(1, "matching (cross-fitting, composition K): the centroids of G1's rows do not change when G1's herbs are exchanged; those of G2, the early-stopping, calibration and held-out rows change",
        same(side(x, G1, 'K'), side(y, G1, 'K')) and all(not same(side(x, k, 'K'), side(y, k, 'K')) for k in (G2, sr.ES, sr.CAL, 'held')))
    matching(1, y, "herbs of G1 exchanged: G1's own profiles with the unchanged centroids, the held-out rows with the centroids of the changed references")
    add(1, "composition: only G1's composition columns change when its herbs are exchanged",
        not same(x.comp[G1], y.comp[G1]) and all(same(x.comp[k], y.comp[k]) for k in (*sr.FIT[1:], sr.ES, sr.CAL, 'held')))

    T = x.targets[G1][:50]
    Xb, L = data(x)['X'], x.blocks[G1]['I'][0]
    add(1, 'equal weights: B2-equal column = share of the formula herbs whose entry lists the candidate',
        all(np.allclose(x.Ieq[G1][i], L[Xb[T[i]].indices].mean(0)) for i in range(len(T))) and not same(x.Ieq[G1], x.I[G1]))
    W0 = data(x)['W']
    out = np.setdiff1d(np.arange(x.s.nH), x.c.hv)
    add(1, "composition: the formula's own dose shares over the herb vocabulary and their complement",
        all(np.allclose(x.comp[k][:200].toarray(), np.column_stack([W0[x.targets[k][:200]][:, x.c.hv].toarray(),
                                                                   W0[x.targets[k][:200]][:, out].sum(1)]), atol=1e-6)
            for k in KEYS) and all(np.allclose(x.comp[k].sum(1), 1, atol=1e-5) for k in KEYS),
        f'{x.comp["held"].shape[1]} columns ({len(x.c.hv)} herbs + outside)')
    check_usage(1, x, rng)
    row_order(1, x)
    references(1, x, rng)
    matching(1, x)
    populations(1, x)
    split_first(1, x, rng)
    early_stopping(1, x, rng)

    f, e = (a[:3000] for a in x.rows[G1])
    for name, prts in (('B2+H+R+C', sr.ALL['B2+H+R+C']), ('B3+H+R+C', sr.ALL['B3+H+R+C']), ('B3+H+R+C-raw', sr.RAW_MODELS['B3+H+R+C-raw'])):
        keep = ~sr.columns(x, prts).block.str.startswith('match:').to_numpy()                 # the matching columns depend on the candidate
        keep[:3] = False
        M = x.matrix(G1, f, e, prts).toarray()[:, keep]
        add(1, f'layout ({name}): profile, coverage and composition columns identical across the candidate rows of a formula',
            all(np.array_equal(M[f == i], np.broadcast_to(M[f == i][0], M[f == i].shape), equal_nan=True) for i in np.unique(f)),
            f'{len(np.unique(f))} formulas, {M.shape[1]} columns')
    columns_t1(x)
    permutations(1, x)
    outputs(1)
    test_stage(1)


def task2():
    x = sr.Split(2, 0, 0)
    rng = np.random.default_rng(20261124)
    D0 = data(x)
    S0, ab0, _ = x.fit(sr.MODELS['B1'])
    b1_constant(2, x, S0)
    calibration_stats(2, x, S0, ab0)
    top10_check(2, x, S0, ab0)

    X1, W1 = new_herbs(D0['X'], D0['W'], x.held, rng)
    y = sr.Split(2, 0, 0, data=data(x, X=X1, W=W1))
    add(2, 'perturbation changed held-out herbs', (X1[x.held] != D0['X'][x.held]).sum() > 0)
    add(2, 'fold-locality: fitting rows and labels unchanged', same(x.y, y.y) and same(x.sizes, y.sizes))
    add(2, 'fold-locality: every part of every row unchanged', same(x.freq, y.freq)
        and all(unchanged(x, y, k, skip=('dose_n',) if k == 'held' else ()) for k in KEYS))
    add(2, 'fold-locality: fitting dose rows and targets unchanged',
        all(same(x.dose_rows[j], y.dose_rows[j]) and same(x.dose_y[j], y.dose_y[j]) for j in sr.FIT))

    X2, W2 = new_herbs(D0['X'], D0['W'], group(x, sr.CAL), rng)
    y = sr.Split(2, 0, 0, data=data(x, X=X2, W=W2))
    add(2, 'calibration group: no part of fitting or held-out rows changes (dose part included)', same(x.freq, y.freq)
        and all(unchanged(x, y, k) for k in MODEL_KEYS) and same(x.y, y.y)
        and all(same(x.dose_rows[j], y.dose_rows[j]) and same(x.dose_y[j], y.dose_y[j]) for j in sr.FIT))

    X3, W3 = swap_herbs(D0['X'], D0['W'], group(x, G1), rng)
    y = sr.Split(2, 0, 0, data=data(x, X=X3, W=W3))
    add(2, 'own record: R and U vectors of the G1 reference unchanged',
        all(same(x.blocks[G1][b], y.blocks[G1][b]) for b in ('R', 'U')))
    add(2, 'cross-fitting: R, U and median dose share of G1 rows unchanged',
        same(x.part[G1]['R'], y.part[G1]['R']) and same(x.part[G1]['U'], y.part[G1]['U'])
        and same(x.dose_med[G1], y.dose_med[G1]))
    mu_of = lambda z, k, b: z.match_side(k, b)[1]                         # the centroids of the key (Task 2: the query centroids are their means)
    add(2, "matching (cross-fitting): the centroids of G1's queries (other fitting groups) and the herb vectors they are matched with do not change when G1's herbs are exchanged; "
        "those of G2, the early-stopping, calibration and held-out queries (G1 included) change in H1 and R",
        all(same(mu_of(x, G1, b), mu_of(y, G1, b)) and same(x.match_side(G1, b)[0][0], y.match_side(G1, b)[0][0]) for b in sf.MATCHED)
        and all(not same(mu_of(x, k, b), mu_of(y, k, b)) for k in (G2, sr.ES, sr.CAL, 'held') for b in ('H1', 'R'))
        and mu_of(x, sr.ES, 'H1') is mu_of(x, 'held', 'H1'))
    add(2, 'cross-fitting: G2, early-stopping and held-out R, U and median dose share change',
        all(changed(x, y, k, 'R') and changed(x, y, k, 'U') and changed(x, y, k, 'dose_med') for k in (G2, sr.ES, 'held')))
    X4, W4 = new_herbs(D0['X'], D0['W'], group(x, G1), rng, keep_herbs=True)
    y = sr.Split(2, 0, 0, data=data(x, X=X4, W=W4))
    add(2, 'cross-fitting (doses only): G1 median dose share unchanged, G2 and held-out change',
        same(x.dose_med[G1], y.dose_med[G1]) and changed(x, y, G2, 'dose_med') and changed(x, y, 'held', 'dose_med'))

    check_usage(2, x, rng)
    row_order(2, x)
    references(2, x, rng)
    matching(2, x)
    populations(2, x)
    query(x)
    dose_inputs(x, rng)
    split_first(2, x, rng)
    early_stopping(2, x, rng)

    parts_full = sr.MODELS[sr.FULL]
    f, e = (a[:5000] for a in x.rows[G1])
    M = x.matrix(G1, f, e, parts_full).toarray()
    nq, nd = x.comp[G1].shape[1], 3 + len(parts_full) - 2   # identity, frequency, listed share, one coverage per block
    nm = len(sf.MATCHED)                                     # then one matching column per block (they depend on the query and the herb)
    Q, Hv = M[:, nd + nm:nd + nm + nq], M[:, nd + nm + nq:]
    add(2, 'layout: query columns identical across the candidate rows of a query',
        all((Q[f == i] == Q[f == i][0]).all() for i in np.unique(f)), f'{len(np.unique(f))} queries')
    add(2, 'layout: herb-vector and has-block columns identical across the rows of a candidate',
        all(np.array_equal(M[e == j][:, nd + nm + nq:], np.broadcast_to(M[e == j][0, nd + nm + nq:], (int((e == j).sum()), Hv.shape[1])),
                           equal_nan=True) and (M[e == j][:, 3:nd] == M[e == j][0, 3:nd]).all() for j in np.unique(e)))
    permutations(2, x)
    outputs(2)
    test_stage(2)


def per_positive(task, x, F, Pz):
    """C25: the per-positive outputs (positives.tsv.gz: hit, aucpos, rank) reproduce the per-formula measures (formulas.tsv.gz:
    nDCG and Recall at 5, 10, 20 over `documented`, AUC), and `documented` counts every documented item, the non-candidates included
    (Task 1: every indication of the formula, Task 2: every herb), so it exceeds `relevant` (the documented candidates)."""
    s, forms = x.s, F.formula.to_numpy()
    npos = Pz.groupby('formula').size().reindex(F.formula).fillna(0).to_numpy()
    add(task, 'per positive: a formula has one positives row per documented candidate (relevant)', (npos == F.relevant.to_numpy()).all() and (npos > 0).any())
    worst, ok = 0.0, True
    for m in ('B1', 'B2'):
        rank = Pz[f'rank_{m}']
        for k in (5, 10, 20):
            sfx = '' if k == 10 else str(k)
            hit = rank <= k
            dcg = (1 / np.log2(rank + 1)).where(hit, 0).groupby(Pz.formula).sum().reindex(F.formula).fillna(0).to_numpy()
            ideal = np.array([(1 / np.log2(np.arange(2, min(k, d) + 2))).sum() if d > 0 else np.nan for d in F.documented])
            hits = hit.groupby(Pz.formula).sum().reindex(F.formula).fillna(0).to_numpy()
            nd, rc = dcg / ideal, hits / F.documented.to_numpy()
            worst = max(worst, np.nanmax(np.abs(nd - F[f'ndcg{sfx}_{m}'])), np.nanmax(np.abs(rc - F[f'recall{sfx}_{m}'])))
            ok &= bool((np.isnan(nd) == F[f'ndcg{sfx}_{m}'].isna().to_numpy()).all())
        auc = Pz.groupby('formula')[f'aucpos_{m}'].mean().reindex(F.formula).to_numpy()
        worst = max(worst, np.nanmax(np.abs(auc - F[f'auc_{m}'])))
        ok &= bool((Pz[f'hit_{m}'] == (rank <= 10)).all() and (np.isnan(auc) == F[f'auc_{m}'].isna().to_numpy()).all())
    add(task, 'per positive: nDCG and Recall at 5, 10, 20 (over every documented item) and AUC recomputed from the ranks, hit = rank <= 10',
        ok and worst < 1e-6, f'max |diff| {worst:.1e}')
    if task == 1:
        cand = set(map(int, s.V[x.c.vocab]))                             # ind_of holds disease numbers, V maps the candidate columns to them
        ind = [set(map(int, s.G['ind_of'][p])) for p in forms]
        doc, inside = np.array([len(i) for i in ind]), np.array([len(i & cand) for i in ind])
    else:
        X = (s.X.tocsr()[x.held] > 0).tocsr()
        doc = np.diff(X.indptr)
        inside = np.diff(X[:, x.c.hv].tocsr().indptr)
    add(task, 'documented counts every documented item, the non-candidates included (' + ('every indication of the formula' if task == 1 else 'every herb of the formula')
        + '): documented = candidates + others, others exist', (F.documented.to_numpy() == doc).all() and (F.relevant.to_numpy() == inside).all()
        and (doc > inside).any() and (F.documented >= F.relevant).all(), f'{int((doc > inside).sum())} of {len(doc)} formulas have non-candidate items; '
        f'{int(doc.sum() - inside.sum())} of {int(doc.sum())} documented items are not candidates')


CHOICE = ({'B1': 7, 'B2': 3}, {'B1': 5, 'B2': 1})        # forced tuning: (ranking, dose) configuration of B1 and B2; none is the default


def force_tuning(task, stamp, rank=CHOICE[0], dose=CHOICE[1]):
    """tuning.tsv (and its json) of the temporary task folder with the configurations of the arguments chosen for B1 and B2: histories in which the
    wanted configuration has the best value (the rule of tuning_rows chooses it)."""
    rows = []
    for m in ('B1', 'B2'):
        rows += sr.tuning_rows(task, m, 'ranking', {k: [1.0, 0.1 if k == rank[m] else 0.5] for k in range(len(sr.TUNE_GRID))})
        if task == 2:
            rows += sr.tuning_rows(task, m, 'dose', {k: [1.0, 0.1 if k == dose[m] else 0.5] for k in range(len(sr.TUNE_GRID))})
    sr.write_tuning(task, rows, stamp)


def tuning_stage(task, x, a, b):
    """The tune stage on B1 with the smoke grid (B1 only, to bound the test time): the jobs, the choice, then the forced table of B1 and B2 the fits read."""
    work, grid0, scores0, eval0, models0 = sr.out_dir(task) / '_work' / 'tune', sr.grid_indices, sr.Split.scores, sr.Split.evaluate, sr.models_of
    sr.models_of = lambda t, match='code': {'B1': sr.MODELS['B1']}

    def no_scoring(*args, **kw):
        raise AssertionError('the tune job scored rows')
    sr.grid_indices = lambda smoke=None: sr.TUNE_SMOKE
    sr.Split.scores = sr.Split.evaluate = no_scoring                  # a tune job trains and reads the early-stopping group; it scores no calibration or held-out row
    try:
        for k in sr.TUNE_SMOKE:
            sr.run_tune(task, 'B1', k, a)
        trained = True
    except AssertionError:
        trained = False
    finally:
        sr.Split.scores, sr.Split.evaluate = scores0, eval0
    m0 = (work / 'B1_c7.json').stat().st_mtime_ns
    sr.run_tune(task, 'B1', 7, a)
    kept = (work / 'B1_c7.json').stat().st_mtime_ns == m0                  # the stamp rule: a current history is not fitted again
    try:
        sr.run_tune_select(task, b)
        stopped = False
    except RuntimeError as e:
        stopped = 'tune' in str(e)                                          # histories of another stamp are not chosen from
    sr.run_tune_select(task, a)
    t = pd.read_csv(sr.tuning_path(task), sep='\t')
    J = json.loads((work / 'B1_c7.json').read_text())
    h = {('B1', k): np.load(work / f'B1_c{k}.npz') for k in sr.TUNE_SMOKE}
    info = x.train_model(sr.MODELS['B1'], sr.config_of(7))                   # the model trained with that configuration is the tuning job's model
    same_model = (np.allclose(x.es_history, h['B1', 7]['rank'], atol=1e-12, rtol=0) and info['rounds'] == J['rounds'] == sr.best_round(h['B1', 7]['rank']))   # LightGBM sums binary_logloss over threads: equal to rounding
    if task == 2:
        x.train_dose(sr.MODELS['B1'], sr.config_of(7))
        same_model &= np.allclose(x.dose_history, h['B1', 7]['dose'], atol=1e-12, rtol=0) and x.dose_rounds == J['dose_rounds']      # LightGBM's L2 metric is summed in parallel: equal to rounding
    want = []
    want += sr.tuning_rows(task, 'B1', 'ranking', {k: h['B1', k]['rank'] for k in sr.TUNE_SMOKE})
    if task == 2:
        want += sr.tuning_rows(task, 'B1', 'dose', {k: h['B1', k]['dose'] for k in sr.TUNE_SMOKE})
    w = pd.DataFrame(want)
    ok = (list(t.columns) == list(w.columns) and all(t[c].tolist() == w[c].tolist() for c in w.columns if c != 'stopping_value')
          and np.array_equal(t.stopping_value, w.stopping_value) and len(t) == len(sr.TUNE_SMOKE) * (2 if task == 2 else 1)
          and t.groupby(['model', 'part']).chosen.sum().eq(1).all() and set(t.config) == set(sr.TUNE_SMOKE)
          and all(len(h['B1', k]['rank']) == min(sr.best_round(h['B1', k]['rank']) + sr.PATIENCE, sr.CAP) for k in sr.TUNE_SMOKE)
          and J['patience'] == sr.PATIENCE and J['cap'] == sr.CAP and J['rounds_run'] == len(h['B1', 7]['rank'])
          and pv.same(pv.read(sr.tuning_path(task).with_name('tuning.json')), a) and J['config'] == sr.config_of(7) and J['config_index'] == 7)
    add(task, 'tune stage: run_tune trains B1 on every configuration of the smoke grid (the default and the one that changes all three) with the training rule and records the stopping '
        'history up to the stop (float64, Task 2 also the dose L2); it scores no calibration or held-out row; a current history is not fitted again; the choice reads them and stops '
        'on a history of another stamp',
        trained and kept and stopped and all(h['B1', k]['rank'].dtype == np.float64 for k in sr.TUNE_SMOKE)
        and (task == 1 or all(h['B1', k]['dose'].dtype == np.float64 and len(h['B1', k]['dose']) == min(sr.best_round(h['B1', k]['dose'], False) + sr.PATIENCE, sr.CAP)
                                   for k in sr.TUNE_SMOKE)),
        f"{len(t)} rows")
    add(task, 'tune stage: tuning.tsv equals the choice recomputed from the histories (the best stopping value at the best round, the earlier configuration on a tie, one chosen row '
        'per model and part), carries the stamp, and the fit with the chosen configuration of a job is that job\'s model (same history, same round)',
        ok and same_model, f"chosen {dict(zip(t[t.chosen].model + '/' + t[t.chosen].part, t[t.chosen].config))}")
    sr.grid_indices, sr.models_of = grid0, models0
    force_tuning(task, a)


def outputs(task):
    """A split run end to end on B1 and B2 only (the other models take hours), outputs in a temporary folder (B20, C01, D25):
    the files and columns INTERFACE.md lists, the saved scores and top-10 lists reproduce the per-formula measures and the
    calibration check, the permutation and fixed-round outputs, the learning curve, and the stamp rule (an output is reused only when its
    stamp equals the current one; another stamp refits)."""
    seed, fold = 0, 0
    with tempfile.TemporaryDirectory() as tmp:
        out0, models0, save0 = sr.out_dir, sr.models_of, (sr.SAVE, sr.SAVE_TEST)
        add(task, 'saving: the models kept for SHAP are the CV seed 0 ones and, for Task 1, B3+H+R+C and B3+H+R+C-raw of the test split', sr.SAVE_TEST == {1: (sr.FULL, sr.FULL_RAW)}
            and sr.SAVE == {1: (sr.FULL, sr.FULL2, sr.FULL_RAW), 2: (sr.FULL,)})
        sr.SAVE, sr.SAVE_TEST = {task: ('B1',)}, {task: ('B1',)}            # B1 stands in for the full model (the test runs fit B1, B2 only)
        sr.out_dir = lambda t, match='code': Path(tmp) / (f'simple_t{t}' + ('' if match == 'code' else f'_{match}'))
        sr.models_of = lambda t, match='code': {k: sr.MODELS[k] for k in ('B1', 'B2')}
        try:
            a = pv.current(sr.THREADS, smoke=True)
            b = dict(a, threads=a['threads'] + 1)                     # another stamp (the commit and the design text are not compared)
            work = sr.out_dir(task) / '_work' / f's{seed}_f{fold}'
            mt = lambda f: f.stat().st_mtime_ns
            x = sr.Split(task, seed, fold)
            tuning_stage(task, x, a, b)
            sr.run(task, seed, fold, 'code', 'B1', a)
            j = work / 'fits' / 'B1.json'
            m0 = mt(j)
            sr.run(task, seed, fold, 'code', 'B1', a)
            same_stamp = mt(j) == m0
            rec = json.loads(j.read_text())
            first = next(iter(rec['stamp']['code']))
            j.write_text(json.dumps(dict(rec, stamp=dict(rec['stamp'], code=dict(rec['stamp']['code'], **{first: '0' * 64})))))
            m1 = mt(j)
            sr.run(task, seed, fold, 'code', 'B1', a)                  # a code file the fit recorded has another sha256 now: refitted
            m0 = mt(j)
            add(task, 'stamp: the fit records the sha256 of every repository file the process loaded (also those imported after the stamp was '
                'made); a recorded file that changed since makes it stale and it is refitted',
                {f'experiments/ktkp_rules/{m}.py' for m in ('simple_run', 'simple_features', 'step3_models', 'provenance')} <= set(rec['stamp']['code'])
                and m0 > m1 and pv.read(j)['code'][first] == rec['stamp']['code'][first])
            sr.run(task, seed, fold, 'code', 'B1', b)
            add(task, 'stamp: a fit with the current stamp is reused, a fit with another stamp is refitted',
                same_stamp and mt(j) > m0 and pv.same(pv.read(j), b))
            sr.run(task, seed, fold, 'code', None, b)
            done = json.loads((work / 'done.json').read_text())
            add(task, 'stamp: done.json and every fit carry the stamp', pv.same(done['stamp'], b)
                and all(pv.same(pv.read(work / 'fits' / f'{k}.json'), b) for k in ('B1', 'B2')))
            d0 = mt(work / 'done.json')
            sr.run(task, seed, fold, 'code', None, b)
            add(task, 'stamp: a done.json with the current stamp is not rewritten', mt(work / 'done.json') == d0)
            boost = (sr.out_dir(task) / 'models' / f't{task}_s0_f{fold}_B1.txt').read_text()
            add(task, 'tuned fits: every fit runs with the configuration tuning.tsv chose for its model and records it (B1 and B2 differ from each other and from the default; Task 2 also '
                'the dose regression\'s own configuration); the parameters of the saved booster are those values',
                done['models']['B1']['config'] == sr.config_of(CHOICE[0]['B1']) != sr.DEFAULT and done['models']['B2']['config'] == sr.config_of(CHOICE[0]['B2']) != sr.DEFAULT
                and all(json.loads((work / 'fits' / f'{m}.json').read_text())['config'] == done['models'][m]['config'] for m in ('B1', 'B2'))
                and '[feature_fraction: 0.3]' in boost and '[min_data_in_leaf: 2000]' in boost and '[lambda_l2: 10]' in boost
                and (task == 1 or (done['models']['B1']['dose_config'] == sr.config_of(CHOICE[1]['B1']) and done['models']['B2']['dose_config'] == sr.config_of(CHOICE[1]['B2'])))
                and (task == 2 or all('dose_config' not in done['models'][m] for m in ('B1', 'B2'))))
            fj = work / 'fits' / 'B1.json'                              # V06: the jsons list the sha256 of the data files they describe
            ffiles = json.loads(fj.read_text())['files']
            npz = work / 'fits' / 'B1.npz'
            npz.write_bytes(npz.read_bytes() + b'x')
            replaced = pv.files_changed(fj) == ['B1.npz'] and not sr.fresh(fj, b)
            f0 = mt(fj)
            (work / 'done.json').rename(work / 'done.json.keep')        # a finished split makes a model job exit at once (the report finds a changed fit file)
            sr.run(task, seed, fold, 'code', 'B1', b)                   # the replaced fit file is not reused: refitted
            (work / 'done.json.keep').rename(work / 'done.json')
            add(task, 'V06: done.json lists its tables, scores and top-10 lists and the fit json its npz and the saved booster with their sha256; '
                'a fit file replaced after its json is detected and the fit is redone',
                {'formulas.tsv.gz', 'positives.tsv.gz', 'candidates.tsv.gz', 'stopping.tsv.gz', 'top10.npz', 'scores.npz'} <= set(done['files'])
                and not pv.files_changed(work / 'done.json') and 'B1.npz' in ffiles and any(f.endswith(f't{task}_s0_f0_B1.txt') for f in ffiles)
                and any(f.endswith(f't{task}_s0_f0_B1_columns.tsv') for f in ffiles) and replaced and mt(fj) > f0 and pv.files_changed(fj) == [])
            sr.run(task, 1, fold, 'code', 'B1', b)                      # seed 1 of the same fold, while the seed-0 booster of B1 exists
            s1 = json.loads((sr.out_dir(task) / '_work' / f's1_f{fold}' / 'fits' / 'B1.json').read_text())['files']
            add(task, 'saving: a seed 1 fit lists only its own npz, not the seed-0 booster of its fold (it did when that file existed '
                'when its job finished: the fit json depended on job order; reproduction check part 2)',
                (sr.out_dir(task) / 'models' / f't{task}_s0_f{fold}_B1.txt').exists() and list(s1) == ['B1.npz'], str(list(s1)))
            sr.run(task, 0, 'test', 'code', 'B1', b)                    # the test split, seed 0: the booster is saved with the fit, no second fit
            mdir = sr.out_dir(task) / 'models'
            tj = json.loads((sr.out_dir(task) / '_work' / 's0_ftest' / 'fits' / 'B1.json').read_text())
            booster = lgb.Booster(model_file=str(mdir / f't{task}_s0_ftest_B1.txt'))
            tcols = pd.read_csv(mdir / f't{task}_s0_ftest_B1_columns.tsv', sep='\t')
            add(task, 'saving: the test split of seed 0 keeps the fitted booster and its column file (as the CV splits do); it is the model at the best round',
                (mdir / f't{task}_s0_f0_B1.txt').exists() and booster.num_feature() == len(tcols) and booster.num_trees() == tj['rounds']
                and list(tcols.columns) == ['column', 'block', 'name'], f"{booster.num_trees()} trees, {len(tcols)} columns")
            F = pd.read_csv(work / 'formulas.tsv.gz', sep='\t')
            Pz = pd.read_csv(work / 'positives.tsv.gz', sep='\t')
            C = pd.read_csv(work / 'candidates.tsv.gz', sep='\t')
            top, sc = np.load(work / 'top10.npz'), np.load(work / 'scores.npz')
            cols = ['formula', 'lineage', 'documented', 'relevant', 'auc_defined'] + [f'{k}_{m}' for m in ('B1', 'B2') for k in sr.MEASURES + sr.CUTS]
            ok = (list(F.columns) == cols and len(F) == len(x.held) and len(C) == x.ncand
                  and list(Pz.columns) == ['formula', 'lineage', 'candidate', 'freq_share'] + [f'{k}_{m}' for m in ('B1', 'B2') for k in ('hit', 'aucpos', 'rank')]
                  and sorted(top.files) == ['B1', 'B2'] == sorted(sc.files) and sc['B2'].shape == (len(x.held), x.ncand)
                  and top['B2'].shape == (len(x.held), 10) and (F.documented >= F.relevant).all()
                  and (F.auc_defined.astype(bool) == F.auc_B2.notna()).all())
            add(task, 'outputs: formulas, positives, candidates, top10, scores have the files and columns of INTERFACE.md', ok,
                f'{len(F)} formulas, {len(Pz)} positives, {len(C)} candidates')
            per_positive(task, x, F, Pz)
            S, P = sc['B2'], x.labels(x.held)
            ab = done['models']['B2']['platt']
            z = ab[0] * S.astype(np.float64) + ab[1]
            ll = np.where(P, np.logaddexp(0, -z), np.logaddexp(0, z)).sum(1) / np.log(2)              # bits per formula (2026-12-02)
            order = np.lexsort((np.broadcast_to(x.tie, S.shape), -S), axis=1)
            disc = 1 / np.log2(np.arange(2, 12))
            ideal = np.cumsum(disc)[np.minimum(F.documented.to_numpy(), 10) - 1]
            ndcg = np.take_along_axis(P, order[:, :10], 1) @ disc / ideal
            chk = x.evaluate(S, ab)[3]
            dec, saved = np.array(chk['deciles']), done['models']['B2']['calibration_check']
            ok = (np.allclose(ll, F.logloss_B2, rtol=1e-6, atol=1e-6) and np.array_equal(order[:, :10], top['B2']) and np.allclose(ndcg, F.ndcg_B2, atol=1e-6)
                  and np.allclose([chk['slope'], chk['intercept'], chk['rows']], [saved[k] for k in ('slope', 'intercept', 'rows')])
                  and np.allclose(dec, saved['deciles']) and dec[:, 2].sum() == P.size)
            add(task, 'outputs: log loss, top-10 lists, nDCG@10 and the calibration check are recomputable from scores.npz and the Platt parameters',
                ok, f"B2 slope {chk['slope']:.4f}, intercept {chk['intercept']:.4f}, rounds {done['models']['B2']['rounds']}")
            St = pd.read_csv(work / 'stopping.tsv.gz', sep='\t', float_precision='round_trip')
            ok = list(St.columns) == ['model', 'part', 'round', 'value']
            for mname in ('B1', 'B2'):
                info = done['models'][mname]
                v = St[(St.model == mname) & (St.part == 'rank')].sort_values('round')
                ok &= (v['round'].to_numpy() == np.arange(1, info['rounds_run'] + 1)).all() and int(np.argmin(v.value.to_numpy())) + 1 == info['rounds']
                ok &= info['rounds_run'] == len(v) == min(info['rounds'] + sr.PATIENCE, sr.CAP) and sr.best_round(v.value.to_numpy()) == info['rounds'] and info['patience'] == sr.PATIENCE and info['cap'] == sr.CAP
                if task == 2:
                    d = St[(St.model == mname) & (St.part == 'dose')].sort_values('round')
                    ok &= len(d) == info['dose_rounds_run'] == min(info['dose_rounds'] + sr.PATIENCE, sr.CAP) and int(np.argmin(d.value.to_numpy())) + 1 == info['dose_rounds']
            add(task, 'outputs: stopping.tsv.gz holds the stopping measure of every round the rule trained (the chosen round + patience, or the cap; float64, read back exactly); its first minimum (binary log loss; dose: L2) is the chosen round',
                ok and set(St.part) == ({'rank'} if task == 1 else {'rank', 'dose'}), f'{len(St)} rows')
            # the patience-50 sensitivity (DESIGN 6-1) of the main match rule's fits, from the same booster and stopping history
            F50, z50 = pd.read_csv(work / 'formulas_patience50.tsv.gz', sep='\t'), np.load(work / 'fits' / 'B2.npz')
            ids = ['formula', 'lineage', 'documented', 'relevant', 'auc_defined']
            ok = list(F50.columns) == list(F.columns) and F50[ids].equals(F[ids]) and 'formulas_patience50.tsv.gz' in done['files']
            for mname in ('B1', 'B2'):
                info = done['models'][mname]
                v = St[(St.model == mname) & (St.part == 'rank')].sort_values('round').value.to_numpy()
                ok &= info['rounds_patience50'] == sr.best_round(v, stop=sr.STOP) <= info['rounds'] and 'p50_top10' in np.load(work / 'fits' / f'{mname}.npz').files
            k50 = done['models']['B2']['rounds_patience50']
            Sd, abd, _ = x.fit(sr.MODELS['B2'], rounds=k50, cfg=sr.tuned(task, 'B2'))      # a booster trained for exactly k50 rounds: the first k50 trees of the cap-long run
            md, _, pd_, ckd = x.evaluate(Sd, abd)
            ok &= all(np.allclose(F50[f'{q}_B2'], md[q], atol=1e-9, equal_nan=True) and np.allclose(z50[f'p50_m_{q}'], md[q], atol=1e-9, equal_nan=True)
                      for q in sr.MEASURES + sr.CUTS)
            ok &= np.allclose(done['models']['B2']['platt_patience50'], abd, atol=1e-6) and abs(done['models']['B2']['calibration_check_patience50']['slope'] - ckd['slope']) < 1e-6
            ok &= np.array_equal(z50['p50_p_rank'], pd_['rank']) and np.array_equal(z50['p50_top10'], md['top10'])
            add(task, 'patience-50 sensitivity: rounds_patience50 = the patience rule on the recorded history (<= the chosen round); formulas_patience50.tsv.gz has the columns '
                'of formulas.tsv.gz; its measures, Platt fit, calibration check, ranks and top-10 lists equal a booster trained for that many rounds',
                ok, f"B2: patience round {k50}, chosen round {done['models']['B2']['rounds']}")
            if task == 2:
                D = pd.read_csv(work / 'dose.tsv.gz', sep='\t')
                add(2, 'outputs: dose.tsv.gz has the herb count of the formula and the dosed candidate herbs of its scored rows',
                    list(D.columns[:4]) == ['formula', 'lineage', 'herbs', 'dosed_candidates'] and len(D) > 0
                    and (D.dosed_candidates <= D.herbs).all() and (D.spearman_B2.isna() | (D.dosed_candidates >= 3)).all(), f'{len(D)} formulas')
            # permutation, fixed rounds: written with the stamp in the sidecar, reused only when it matches
            pdir = work / 'perm'
            sr.run_perm(task, 0, 'I', 1, a)
            pm = mt(pdir / 'I_001.tsv.gz')
            sr.run_perm(task, 0, 'I', 1, a)
            kept = mt(pdir / 'I_001.tsv.gz') == pm
            sr.run_perm(task, 0, 'I', 1, b)
            pj = json.loads((pdir / 'I_001.json').read_text())
            Pm = pd.read_csv(pdir / 'I_001.tsv.gz', sep='\t')
            add(task, 'permutation output: formula + four measures, nnz, permuted herbs and the split\'s Label-AUC (macro and weighted, 2026-12-02) in the sidecar, stamp rule, no patience-50 sensitivity',
                kept and mt(pdir / 'I_001.tsv.gz') > pm and pv.same(pj['stamp'], b) and list(Pm.columns) == ['formula', *sr.MEASURES]
                and 0 <= pj['label_auc'] <= 1 and 0 <= pj['label_auc_weighted'] <= 1
                and len(Pm) == len(x.held) and pj['herbs_permuted'] > 0 and pj['nnz'] > 0 and pj['columns'] > 0
                and pj['rounds_run'] == min(pj['rounds'] + sr.PATIENCE, sr.CAP) and pj['patience'] == sr.PATIENCE and pj['cap'] == sr.CAP and 'rounds_patience50' not in pj,
                f"{pj['herbs_permuted']} herbs permuted")
            add(task, 'permutation refit: the statistic I refits B2 and uses the configuration tuning.tsv chose for B2 (not B1\'s, not the default); a refit with another choice is stale',
                pj['config'] == sr.config_of(CHOICE[0]['B2']) != sr.DEFAULT and sr.perm_model('I')[0] == 'B2'
                and not sr.fresh(pdir / 'I_001.json', b, dict(config=sr.config_of(CHOICE[0]['B1']))) and sr.fresh(pdir / 'I_001.json', b, dict(sr.rule(), config=sr.tuned(task, 'B2')))
                and not sr.fresh(pdir / 'I_001.json', b, dict(sr.rule(), patience=sr.STOP, config=sr.tuned(task, 'B2'))))
            rdir = work / 'rounds'
            sr.run_rounds(task, 0, 'B2', 100, a)
            rj = json.loads((rdir / 'B2_100.json').read_text())
            R = pd.read_csv(rdir / 'B2_100.tsv.gz', sep='\t')
            add(task, 'rounds output: B2 with 100 fixed rounds (rounds = rounds_run = 100), measures, calibration check, stamp, the configuration tuning.tsv chose for B2',
                rj['rounds'] == rj['rounds_run'] == 100 and list(R.columns) == ['formula', *sr.MEASURES] and pv.same(rj['stamp'], a)
                and 'slope' in rj['calibration_check'] and rj['config'] == sr.config_of(CHOICE[0]['B2']))
            try:
                sr.run_rounds(task, 0, 'B2', 7, a)
                refused = False
            except AssertionError:
                refused = True
            add(task, 'rounds: 100, 300 and 1000 are accepted, other round counts are refused', refused and sr.ROUNDS == (100, 300, 1000))
            # the learning curve (DESIGN 6-1) is recorded inside the CV seed 0 fold 0 fit of the main match rule: curves/B1.tsv, listed in the fit json
            cv = pd.read_csv(work / 'curves' / 'B1.tsv', sep='\t')
            ffiles = json.loads((work / 'fits' / 'B1.json').read_text())['files']
            rb, p50 = done['models']['B1']['rounds'], done['models']['B1']['rounds_patience50']
            cr = cv[cv.part == 'rank'].set_index('round')
            es = St[(St.model == 'B1') & (St.part == 'rank')].sort_values('round').value.to_numpy()
            want = sorted({k for k in sr.CURVE_AT if k <= sr.CAP} | {rb, p50})                 # rb: the model's round (the patience rule's)
            info_c = x.train_model(sr.MODELS['B1'], sr.tuned(task, 'B1'))               # the same training without the curve: the curve changes nothing
            x.train_model(sr.MODELS['B1'], sr.tuned(task, 'B1'), rounds=20)               # a booster trained for 20 rounds = the first 20 trees of the cap-long run
            bll = lambda S_, P_: float(np.mean(np.where(P_, np.logaddexp(0, -S_.astype(np.float64)), np.logaddexp(0, S_.astype(np.float64)))))     # nats per row
            h20 = bll(x.scores(x.model, 'held', sr.MODELS['B1']), x.labels(x.held))
            parts_ok = dict(
                columns=list(cv.columns) == ['part', 'round', 'fit', 'es', 'heldout'], rounds=cr.index.tolist() == list(range(1, sr.CAP + 1)),
                stopping=bool(np.allclose(cr.es.to_numpy()[:len(es)], es, atol=1e-12, rtol=0) and len(es) == done['models']['B1']['rounds_run'] == min(rb + sr.PATIENCE, sr.CAP)), fit_levels=bool(np.isfinite(cr.fit).all() and (cr.fit > 0).all()),
                held_rounds=cr.heldout.dropna().index.tolist() == want, listed='../curves/B1.tsv' in ffiles and pv.files_changed(work / 'fits' / 'B1.json') == [],
                heldout_20=bool(abs(cr.heldout[20] - h20) < 1e-6 * h20), heldout_model=bool(abs(cr.heldout[rb] - bll(sc['B1'], x.labels(x.held))) < 1e-6 * cr.heldout[rb]),
                same_training=bool(info_c['rounds'] == rb and info_c['rounds_run'] == len(es) and np.allclose(x.es_history, es, atol=1e-12, rtol=0)), seconds='curve_seconds' in done['models']['B1'])
            if task == 2:
                cd = cv[cv.part == 'dose'].set_index('round')
                dh = St[(St.model == 'B1') & (St.part == 'dose')].sort_values('round').value.to_numpy()
                x.train_dose(sr.MODELS['B1'], sr.tuned(task, 'B1', 'dose'))
                rows_f, rows_e = x.dose_rows['held']
                z = x.dose_model.predict(x.matrix('held', rows_f, rows_e, sr.MODELS['B1'], dose=True), num_iteration=20)
                db = done['models']['B1']['dose_rounds']
                parts_ok.update(dose_rounds=cd.index.tolist() == list(range(1, sr.CAP + 1)), dose_stopping=bool(np.allclose(cd.es.to_numpy()[:len(dh)], dh, atol=1e-12, rtol=0) and len(dh) == done['models']['B1']['dose_rounds_run']),      # the L2 of two fits of one model differs at 1e-16 (LightGBM sums it over threads)
                                dose_fit=bool(cd.fit.notna().all()), dose_held_rounds=cd.heldout.dropna().index.tolist() == sorted({k for k in sr.CURVE_AT if k <= sr.CAP} | {db}),
                                dose_heldout_20=bool(abs(cd.heldout[20] - np.mean((z - np.log(x.dose_y['held'])) ** 2)) < 1e-9),
                                dose_same_training=bool(np.allclose(x.dose_history, dh, atol=1e-12, rtol=0)))
            else:
                parts_ok['rank_only'] = set(cv.part) == {'rank'}
            others = sorted(p.relative_to(sr.out_dir(task)).as_posix() for p in sr.out_dir(task).rglob('curves/*.tsv'))
            parts_ok['only_cv_seed0_fold0'] = others == ['_work/s0_f0/curves/B1.tsv', '_work/s0_f0/curves/B2.tsv']
            ok = all(parts_ok.values())
            add(task, 'learning curve: the CV seed 0 fold 0 fit of the main match rule records, inside the fit, the fitting-row, stopping and held-out values by round, up to the cap '
                '(curves/B1.tsv, in the fit json\'s file list; Task 2 also the dose regression); the stopping column starts with the stopping history (which ends at the stop round), '
                'the held-out values are those of a booster trained for that many rounds, the model and its rounds are those of the fit made without the curve; no other fit has a curve file (not seed 1, not the test '
                'split, not the match-rule run)', ok,
                f"patience-100 round {rb}, patience-50 round {p50}, {len(cr)} rounds recorded, {len(want)} held-out rounds" + ('' if ok else f'; failed: {[k for k, v in parts_ok.items() if not v]} {others}'))
            sr.run(task, seed, fold, 'name', None, a)                   # the match-rule run: B1 and B2, no patience-50 sensitivity, no dose model
            nd = sr.out_dir(task, 'name') / '_work' / f's{seed}_f{fold}'
            nj = json.loads((nd / 'done.json').read_text())
            add(task, 'match-rule run: B1 and B2 fitted with the training rule, no patience-50 table, round or array, no dose model',
                not (nd / 'formulas_patience50.tsv.gz').exists() and 'formulas_patience50.tsv.gz' not in nj['files']
                and all('rounds_patience50' not in nj['models'][q] and nj['models'][q]['rounds_run'] == min(nj['models'][q]['rounds'] + sr.PATIENCE, sr.CAP) for q in ('B1', 'B2'))
                and not any(f.startswith('p50_') or f.startswith('d_') or f == 'scores' for q in ('B1', 'B2') for f in np.load(nd / 'fits' / f'{q}.npz').files)
                and not (nd / 'scores.npz').exists())
            add(task, 'match-rule run: B1 and B2 use the configuration tuning.tsv of the main rule chose for them (no tuning of their own, no dose configuration)',
                all(nj['models'][q]['config'] == sr.config_of(CHOICE[0][q]) for q in ('B1', 'B2')) and all('dose_config' not in nj['models'][q] for q in ('B1', 'B2'))
                and not (sr.out_dir(task, 'name') / 'tuning.tsv').exists() and not list(sr.out_dir(task, 'name').rglob('curves/*')))
            sr.run(task, seed, fold, 'code', None, a)
            add(task, 'stamp: another stamp refits the split (done.json and the fits take it)', pv.same(pv.read(work / 'done.json'), a)
                and all(pv.same(pv.read(work / 'fits' / f'{k}.json'), a) for k in ('B1', 'B2')))
            # a changed tuning.tsv makes the fits stale: B1's choices move (ranking and dose), B2's stay
            fb1, fb2, dj = work / 'fits' / 'B1.json', work / 'fits' / 'B2.json', work / 'done.json'
            t1, t2, td = mt(fb1), mt(fb2), mt(dj)
            force_tuning(task, a, rank={'B1': 5, 'B2': CHOICE[0]['B2']}, dose={'B1': 2, 'B2': CHOICE[1]['B2']})
            stale_split = not sr.fresh_split(work, a, task, 'code') and not sr.fresh(fb1, a, sr.wanted(task, 'B1')) and sr.fresh(fb2, a, sr.wanted(task, 'B2'))
            sr.run(task, seed, fold, 'code', 'B2', a)                     # B2's choice is unchanged: reused (and the split is not finished, so the job looks at B2's fit only)
            kept2 = mt(fb2) == t2
            sr.run(task, seed, fold, 'code', 'B1', a)                     # B1's choice changed: refitted with the new configuration
            sr.run(task, seed, fold, 'code', None, a)                     # the split is assembled again from the fits
            nd1 = json.loads((work / 'done.json').read_text())['models']
            add(task, 'a changed tuning.tsv makes the fits stale: the split and the fit of the model whose choice moved are refitted with the new configuration (Task 2 also its dose '
                'configuration), a model whose choice did not move is reused',
                stale_split and kept2 and mt(fb1) > t1 and mt(fb2) == t2 and mt(dj) > td and nd1['B1']['config'] == sr.config_of(5)
                and nd1['B2']['config'] == sr.config_of(CHOICE[0]['B2']) and sr.fresh_split(work, a, task, 'code')
                and (task == 1 or (nd1['B1']['dose_config'] == sr.config_of(2) and nd1['B2']['dose_config'] == sr.config_of(CHOICE[1]['B2']))))
            j2 = json.loads(fb2.read_text())
            w2 = sr.wanted(task, 'B2')
            pat0 = sr.PATIENCE
            sr.PATIENCE = pat0 + 1                                       # the same fit under another training rule
            stale_pat = not sr.fresh(fb2, a, sr.wanted(task, 'B2')) and not sr.fresh_split(work, a, task, 'code')
            sr.PATIENCE = pat0
            add(task, 'training rule: a fit records patience and cap, and is stale when the code\'s rule is another (patience, cap) or the fit was made with another (patience 50, no patience): '
                'the split and the fit are refitted',
                j2['patience'] == sr.PATIENCE and j2['cap'] == sr.CAP and j2['objective'] == sr.OBJECTIVE == 'binary' and not sr.fresh(fb2, a, dict(w2, objective='lambdarank'))
                and sr.fresh(fb2, a, w2) and sr.fresh_split(work, a, task, 'code') and stale_pat
                and not sr.fresh(fb2, a, dict(w2, patience=sr.STOP)) and not sr.fresh(fb2, a, dict(w2, cap=sr.CAP + 1)) and not sr.fresh(fb2, a, dict(w2, patience=None)))
        finally:
            sr.out_dir, sr.models_of, (sr.SAVE, sr.SAVE_TEST) = out0, models0, save0


def test_stage(task):
    """The test stage (fold 'test'): fitting formulas = every train formula, held-out = test lineages only, five disjoint
    lineage groups over the train lineages as in CV (B20)."""
    x = sr.Split(task, 1, 'test')
    s = x.s
    fit = x.c.fit_all
    held = np.flatnonzero(s.spl == 'test')
    add(task, 'test stage: fitting formulas = every train formula, held-out lineages = test lineages only, no shared lineage',
        same(fit, np.flatnonzero(s.spl == 'train')) and set(s.fam_id[x.held]) <= set(s.fam_id[held]) and not set(s.fam_id[fit]) & set(s.fam_id[held]),
        f'{len(fit)} train, {len(x.held)} evaluated test formulas')
    lin = [set(s.fam_id[fit[x.g_all == j]]) for j in range(sr.NGROUP)]
    add(task, 'test stage: five disjoint lineage groups cover the train lineages',
        all(not lin[i] & lin[j] for i in range(sr.NGROUP) for j in range(i)) and set().union(*lin) == set(s.fam_id[fit]),
        f'formulas per group {[int((x.g_all == j).sum()) for j in range(sr.NGROUP)]}')


def main():
    tasks = [int(a) for a in sys.argv[1:]] or [1, 2]
    for task in tasks:
        (task1 if task == 1 else task2)()
    df = pd.DataFrame(rows)
    for task in tasks:
        out = sr.out_dir(task) / 'folds_test.tsv'
        out.parent.mkdir(parents=True, exist_ok=True)
        df[df.task == task].to_csv(out, sep='\t', index=False)
    for r in rows:
        print('PASS' if r['passed'] else 'FAIL', f"task {r['task']}", r['check'], r['note'], sep='  ')
    sys.exit(0 if df.passed.all() else 1)


if __name__ == '__main__':
    main()
