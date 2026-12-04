"""Step 2 of the simplified README 13 design: the core comparison (step 1 is adequacy.py).

Model A (additive): one L2 logistic regression per indication on herb presence, the highest-dose herb, the source
book, the dosage form, the formula size and the number of constituent herbs whose monograph lists the indication.
Model B (interaction): model A plus one column per identifiable (herb pair, indication) term of that indication
(adequacy.pair_terms: every cell of the pair-by-indication table is seen in >= M distinct train lineages). The terms are
counted on the training rows of each fit: on all train formulas for the final fit and, inside CV, on the training folds
only, so that the validation fold never helps choose its own terms.
Analysable indications: >= L distinct positive train lineages.
Penalty: lineage-grouped 5-fold CV on train, log-loss. The strength of the shared columns is chosen on model A and
used by both models; model B adds one scale for its pair columns, also chosen by CV (the grid includes 0, which is
model A: CV may decide that the pair terms should get no weight).
Test: lineage-held-out formulas. Per-formula AUC and AP (documented indications ranked above undocumented ones),
per-indication AUC, per-formula log-loss; 95% CIs from a bootstrap over test lineages (per-indication AUC: over
indications).
usage: python core.py SEED   (env CORE_M, CORE_L; CORE_LIMIT=k runs k analysable indications, for testing only)
test: python test_core_pair_terms.py (fold-local pair terms; pair scale 0 gives model A)
"""
import os
import sys
import time
import pickle
import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.exceptions import ConvergenceWarning
from adequacy import pair_terms

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
M = int(os.environ.get('CORE_M', 5)); L = int(os.environ.get('CORE_L', 5)); LIMIT = int(os.environ.get('CORE_LIMIT', 0))
NJ = int(os.environ.get('CORE_JOBS', 48)); OUT = 'results/additivity'
DENSE = int(os.environ.get('CORE_DENSE', 0))   # >0: every indication gets ALL pairs seen in >= DENSE train lineages (the earlier design's pair block)
PLANT = os.environ.get('CORE_PLANT')           # 'OR,FRAC,REP': power analysis, planted pair effects (see below)
FIXC = float(os.environ.get('CORE_FIXC', 0))   # >0: skip the shared-strength CV and use this C (power runs: the real-data choice)
TAG = f'm{M}_l{L}_s{SEED}' + (f'_dense{DENSE}' if DENSE else '') + (f'_lim{LIMIT}' if LIMIT else '') + \
    (('_plant' + PLANT.replace(',', '_')) if PLANT else '')
C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
S_GRID = [float(x) for x in os.environ.get('CORE_SGRID', '0,0.0625,0.125,0.25,0.5,1,2,4').split(',')]   # pair scale; 0 = model A
t0 = time.time()


def log(*a):
    print(f'[{time.time() - t0:6.0f}s]', *a, flush=True)


d = pickle.load(open(f'{OUT}/_work/inputs.pkl', 'rb')); ad = pickle.load(open(f'{OUT}/_work/adequacy.pkl', 'rb'))
n = d['nF_ktkp']; split = d['split'][:n]; fam = d['fam'][:n]
tr = np.flatnonzero(split == 'train'); te = np.flatnonzero(split == 'test')
Y = d['Y'][:n]; Mh = d['Mh'][:n].tocsc().astype(np.float64); H = Mh.shape[1]
herb, dis = d['herb_name'], d['dis_name']
terms_of = {}
for a, b, e in zip(*ad['terms'][M]):
    terms_of.setdefault(int(e), []).append((int(a), int(b)))
E = np.flatnonzero(ad['pos_lineages'] >= L)
if DENSE:
    pa, pb, pl = ad['pairs']; s_ = pl >= DENSE; dpairs = list(zip(pa[s_].tolist(), pb[s_].tolist()))
    terms_of = {int(e): dpairs for e in E}
if LIMIT:  # testing: half with pair terms, half without
    wt = [e for e in E if e in terms_of][:LIMIT // 2]; E = np.array(sorted(wt + [e for e in E if e not in terms_of][:LIMIT - len(wt)]))
PLANT_INFO = {}
if PLANT:
    # Power analysis. A share FRAC of the identifiable (pair, indication) terms gets a pair effect with odds ratio OR on top
    # of the real labels: for every formula (train and test alike) that contains the pair, an unrecorded indication is
    # switched to recorded with probability q = (p1 - p0) / (1 - p0), where p0 is model A's probability from the real-data
    # run (out-of-fold for train formulas, the train fit for test formulas) and logit p1 = logit p0 + log OR (summed when a
    # formula holds several planted pairs for the same indication). Real pairs, real formulas and the real split are kept.
    # The analysis keeps the term sets of the real data (all train for the final fit, the training folds for CV): the
    # question is whether pair effects on the relationships this corpus can identify would be detected.
    OR, FRAC, REP = float(PLANT.split(',')[0]), float(PLANT.split(',')[1]), int(PLANT.split(',')[2])
    base = pickle.load(open(f'{OUT}/_work/core_m{M}_l{L}_s0.pkl', 'rb'))
    col_te = {int(e): j for j, e in enumerate(base['E'])}; col_tr = {int(base['E'][j]): i for i, j in enumerate(base['EB'])}
    rng = np.random.default_rng(int(1e6 * OR) + int(1e4 * FRAC) + REP)
    allt = [(a, b, int(e)) for e in E for (a, b) in terms_of.get(int(e), [])]
    pick = rng.choice(len(allt), max(1, int(round(FRAC * len(allt)))), replace=False)
    lor = {}
    for t in pick:
        a, b, e = allt[t]; f = np.flatnonzero((Mh[:, a].toarray().ravel() > 0) & (Mh[:, b].toarray().ravel() > 0))
        lor.setdefault(e, np.zeros(n))[f] += np.log(OR)
    Y = Y.copy(); flips = flips_te = 0
    for e, z in lor.items():
        p0 = np.zeros(n); p0[tr] = base['OA_tr'][:, col_tr[e]]; p0[te] = base['PA'][:, col_te[e]]
        p0 = np.clip(p0, 1e-6, 1 - 1e-6); f = np.flatnonzero((z > 0) & ~Y[:, e])
        p1 = 1 / (1 + np.exp(-(np.log(p0[f] / (1 - p0[f])) + z[f])))
        hit = f[rng.random(len(f)) < (p1 - p0[f]) / (1 - p0[f])]; Y[hit, e] = True; flips += len(hit); flips_te += int(np.isin(hit, te).sum())
    PLANT_INFO = dict(OR=OR, frac=FRAC, rep=REP, planted_terms=len(pick), planted_indications=len(lor), flips=flips, flips_test=flips_te)

# shared columns: herb presence, highest-dose herb (+ dose known), book, dosage form, formula size
top = d['top'][:n]; hasd = top >= 0
assert all(Mh[f, top[f]] == 1 for f in np.flatnonzero(hasd)[:300]), 'top is not a herb column index'
keep_h = np.flatnonzero(np.asarray(Mh[tr].sum(0)).ravel() > 0)
T = sp.csr_matrix((np.ones(hasd.sum()), (np.flatnonzero(hasd), top[hasd])), shape=(n, H)).tocsc()


def onehot(v):
    u, inv = np.unique(v, return_inverse=True)
    return sp.csr_matrix((np.ones(len(v)), (np.arange(len(v)), inv)), shape=(len(v), len(u)))


Xbase = sp.hstack([Mh[:, keep_h], T[:, keep_h], sp.csr_matrix(hasd.astype(float)[:, None]),
                   onehot(d['book'][:n]), onehot(d['form'][:n]), onehot(d['nh'][:n])]).tocsr()


def lineage_folds(seed, k=5):
    u, inv = np.unique(fam[tr], return_inverse=True); sz = np.bincount(inv)
    rng = np.random.default_rng(seed); load = np.zeros(k); fo = np.zeros(len(u), int)
    for j in rng.permutation(len(u)):
        f = int(np.argmin(load)); fo[j] = f; load[f] += sz[j]
    return fo[inv]


folds = lineage_folds(SEED)
assert all(len(set(fam[tr][folds == k]) & set(fam[tr][folds != k])) == 0 for k in range(5))
assert len(set(fam[tr]) & set(fam[te])) == 0
Eset = set(E.tolist())


def terms_dict(rows):
    a_, b_, e_ = pair_terms(rows, Y, Mh, fam, ms=(M,))['terms'][M]
    out = {}
    for a, b, e in zip(a_.tolist(), b_.tolist(), e_.tolist()):
        if e in Eset:
            out.setdefault(e, []).append((a, b))
    return out


def fit(X, y, C):
    if y.min() == y.max():
        return ('const', (y.sum() + 0.5) / (len(y) + 1.0)), False
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always', ConvergenceWarning)
        m = LogisticRegression(C=C, solver='lbfgs', max_iter=5000).fit(X, y)
    return m, any(issubclass(x.category, ConvergenceWarning) for x in w)


def proba(m, X):
    return np.full(X.shape[0], m[1]) if isinstance(m, tuple) else m.predict_proba(X)[:, 1]


def nll(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12); return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).sum())


def design(Xb, c, P, s):
    X = sp.hstack([Xb, sp.csr_matrix(c[:, None])])
    return (X if P is None or s == 0 else sp.hstack([X, P * s])).tocsr()


def cv_chunk(Xb, Ys, Cs, Ps, grid, mode, Cfix, tr, folds):
    # mode 'A': grid over C; mode 'B': grid over the pair scale at C = Cfix, with the pair columns of fold k (Ps[i][k])
    out = np.zeros((Ys.shape[1], len(grid))); bad = 0
    for i in range(Ys.shape[1]):
        XA = design(Xb, Cs[:, i], None, 0)
        for g, v in enumerate(grid):
            for k in range(5):
                a, b = tr[folds != k], tr[folds == k]
                X = XA if mode == 'A' else design(Xb, Cs[:, i], Ps[i][k], v)
                m, nc = fit(X[a], Ys[a, i], v if mode == 'A' else Cfix); bad += nc
                out[i, g] += nll(proba(m, X[b]), Ys[b, i])
    return out, bad


def final_chunk(Xb, Ys, Cs, Ps, CA, sB, tr, te):
    PA = np.zeros((len(te), Ys.shape[1])); PB = PA.copy(); bad = 0; coefs = []
    for i in range(Ys.shape[1]):
        X = design(Xb, Cs[:, i], None, 0); m, nc = fit(X[tr], Ys[tr, i], CA); bad += nc; PA[:, i] = proba(m, X[te])
        if Ps[i] is None:
            PB[:, i] = PA[:, i]; continue
        if sB == 0:  # pair scale 0: model B has no pair columns, so it is model A and every pair coefficient is 0
            PB[:, i] = PA[:, i]; coefs.append(np.zeros(Ps[i].shape[1])); continue
        X = design(Xb, Cs[:, i], Ps[i], sB); m, nc = fit(X[tr], Ys[tr, i], CA); bad += nc; PB[:, i] = proba(m, X[te])
        coefs.append(None if isinstance(m, tuple) else m.coef_[0, -Ps[i].shape[1]:] * sB)
    return PA, PB, bad, coefs


PD = None
if DENSE:
    ia_, ib_ = zip(*dpairs); PD = Mh[:, list(ia_)].multiply(Mh[:, list(ib_)]).tocsr()


def pmat(pairs):
    return sp.hstack([Mh[:, a].multiply(Mh[:, b]) for a, b in pairs]).tocsr() if pairs else None


def chunk_args(es, nested=False):
    # nested=True: per indication, the pair columns of each CV fold (terms counted on that fold's training rows)
    Cs = d['C'][:n][:, es].astype(np.float64); sd = Cs[tr].std(0); sd[sd == 0] = 1.0
    if DENSE:
        Ps = [[PD] * 5 if nested else PD for _ in es]
    elif nested:
        Ps = [[pmat(terms_fold[k].get(int(e))) for k in range(5)] for e in es]
    else:
        Ps = [pmat(terms_of.get(int(e))) for e in es]
    return Xbase, Y[:, es].astype(np.float64), Cs / sd, Ps


def best(loss, grid, name):
    j = int(np.argmin(loss))
    if (j == 0 and grid[0] > 0) or j == len(grid) - 1:   # 0 (no pair terms) is a natural boundary, not a grid limit
        log(f'WARNING {name}: CV optimum {grid[j]} is on the edge of the grid {grid}')
    return grid[j]


if __name__ == '__main__':  # imported (test_core_pair_terms.py): data, shared columns, folds and functions only
    if DENSE:  # label-free pair choice: nothing to nest
        terms_fold = [terms_of] * 5
    elif PLANT:  # power runs keep the term sets of the real-data run (see PLANT above)
        terms_of = {e: v for e, v in terms_of.items() if e in Eset}; terms_fold = base['terms_fold']
    else:  # recount on the real labels: all train for the final fit, the training folds for CV
        tf = Parallel(n_jobs=6)(delayed(terms_dict)(r) for r in [tr] + [tr[folds != k] for k in range(5)])
        assert tf[0] == {e: v for e, v in terms_of.items() if e in Eset}, 'recount differs from adequacy.pkl'
        terms_of, terms_fold = tf[0], tf[1:]
    par = Parallel(n_jobs=NJ, backend='loky')
    log(f'seed {SEED}, M {M}, L {L}: analysable indications {len(E)}, with pair terms {sum(int(e) in terms_of for e in E)}, '
        f'terms {sum(len(terms_of.get(int(e), [])) for e in E)}; shared columns {Xbase.shape[1] + 1}')
    idx = [c for c in np.array_split(np.arange(len(E)), NJ) if len(c)]
    if FIXC:
        CA, badA = FIXC, 0; log(f'model A: C fixed at {CA} (real-data choice)')
    else:
        res = par(delayed(cv_chunk)(*chunk_args(E[c]), C_GRID, 'A', None, tr, folds) for c in idx)
        lossA = sum(r[0].sum(0) for r in res); badA = sum(r[1] for r in res); CA = best(lossA, C_GRID, 'model A C')
        log(f'model A CV log-loss by C {dict(zip(C_GRID, lossA.round(1)))}; chosen C {CA}; non-converged fits {badA}')
    EB = np.array([i for i, e in enumerate(E) if int(e) in terms_of])      # final fit: terms from all train
    EBcv = np.array([i for i, e in enumerate(E) if int(e) in terms_of or any(int(e) in t for t in terms_fold)])
    idxB = [c for c in np.array_split(EB, NJ) if len(c)]; idxBcv = [c for c in np.array_split(EBcv, NJ) if len(c)]
    log(f'terms per CV fold {[sum(map(len, t.values())) for t in terms_fold]}; final {sum(map(len, terms_of.values()))}')
    res = par(delayed(cv_chunk)(*chunk_args(E[c], nested=True), S_GRID, 'B', CA, tr, folds) for c in idxBcv)
    lossB = sum(r[0].sum(0) for r in res); badB = sum(r[1] for r in res); sB = best(lossB, S_GRID, 'model B pair scale')
    log(f'model B CV log-loss by pair scale {dict(zip(S_GRID, lossB.round(1)))}; chosen scale {sB}; non-converged fits {badB}')
    res = par(delayed(cv_chunk)(*chunk_args(E[c]), [CA], 'A', None, tr, folds) for c in idxBcv)
    cv_gain = float(sum(r[0].sum() for r in res) - lossB.min())
    cv_curve = pd.DataFrame(dict(seed=SEED, M=M, L=L, pair_scale=S_GRID, cv_logloss_B=lossB,
                                 cv_logloss_A=float(sum(r[0].sum() for r in res))))   # same indications, model A at C_A
    log(f'train CV log-loss gain of model B over model A on the indications with pair terms: {cv_gain:.1f}')
    res = par(delayed(final_chunk)(*chunk_args(E[c]), CA, sB, tr, te) for c in idx)
    PA = np.hstack([r[0] for r in res]); PB = np.hstack([r[1] for r in res]); badF = sum(r[2] for r in res)
    coefs = [x for r in res for x in r[3]]
    log(f'final fits done; non-converged fits {badF}')
    OA_tr = None
    if not PLANT and not DENSE:  # model A out-of-fold probabilities on train formulas, indications with pair terms (power p0, rule replication)
        def oof_chunk(Xb, Ys, Cs, Ps, CA, tr, folds):
            O = np.zeros((len(tr), Ys.shape[1]))
            for i in range(Ys.shape[1]):
                X = design(Xb, Cs[:, i], None, 0)
                for k in range(5):
                    m, _ = fit(X[tr[folds != k]], Ys[tr[folds != k], i], CA); O[folds == k, i] = proba(m, X[tr[folds == k]])
            return O
        OA_tr = np.hstack(par(delayed(oof_chunk)(*chunk_args(E[c]), CA, tr, folds) for c in idxB))
        log('model A out-of-fold train probabilities done')

    # ---- evaluation on test
    Yt = Y[te][:, E].astype(int); lt = fam[te]
    has_term = np.zeros_like(Yt, dtype=bool)
    if DENSE:
        has_term[:] = (np.asarray(PD[te].sum(1)).ravel() > 0)[:, None]
    else:
        for j, e in enumerate(E):
            if int(e) in terms_of:
                has_term[:, j] = np.asarray(pmat(terms_of[int(e)])[te].sum(1)).ravel() > 0


    def per_formula(P, fn):
        v = np.full(len(te), np.nan)
        for i in range(len(te)):
            if 0 < Yt[i].sum() < Yt.shape[1]:
                v[i] = fn(Yt[i], P[i])
        return v


    def ll_formula(P):
        p = np.clip(P, 1e-12, 1 - 1e-12); return (Yt * np.log(p) + (1 - Yt) * np.log(1 - p)).sum(1)


    ul, inv = np.unique(lt, return_inverse=True)
    W = np.random.default_rng(1000 + SEED).multinomial(len(ul), np.full(len(ul), 1 / len(ul)), size=2000)


    def boot(v):
        ok = ~np.isnan(v); s = np.bincount(inv[ok], weights=v[ok], minlength=len(ul)); c = np.bincount(inv[ok], minlength=len(ul))
        b = (W @ s) / np.maximum(W @ c, 1); return np.percentile(b, [2.5, 97.5])


    rows = []
    def add(metric, scope, a, b, units):
        dv = b - a; lo, hi = boot(dv)
        rows.append(dict(seed=SEED, M=M, L=L, metric=metric, scope=scope, A=np.nanmean(a), B=np.nanmean(b), diff=np.nanmean(dv), lo=lo, hi=hi,
                         units=int((~np.isnan(dv)).sum()), C_A=CA, pair_scale=sB, nonconverged=badA + badB + badF))


    aucA, aucB = per_formula(PA, roc_auc_score), per_formula(PB, roc_auc_score)
    apA, apB = per_formula(PA, average_precision_score), per_formula(PB, average_precision_score)
    llA, llB = ll_formula(PA), ll_formula(PB)
    tf = has_term.any(1)
    add('AUC per formula', 'all test formulas', aucA, aucB, 'formulas')
    add('AP per formula', 'all test formulas', apA, apB, 'formulas')
    add('log-likelihood per formula', 'all test formulas', llA, llB, 'formulas')
    add('AUC per formula', 'test formulas with an applicable pair term', np.where(tf, aucA, np.nan), np.where(tf, aucB, np.nan), 'formulas')
    add('AP per formula', 'test formulas with an applicable pair term', np.where(tf, apA, np.nan), np.where(tf, apB, np.nan), 'formulas')
    # per-indication AUC (rank test formulas for one indication), indications with pair terms; bootstrap over indications
    ia, ib = [], []
    for j in EB:
        y = Yt[:, j]
        if 0 < y.sum() < len(y):
            ia.append(roc_auc_score(y, PA[:, j])); ib.append(roc_auc_score(y, PB[:, j]))
    ia, ib = np.array(ia), np.array(ib); dv = ib - ia
    bb = np.random.default_rng(2000 + SEED).choice(len(dv), (2000, len(dv))); bm = dv[bb].mean(1)
    rows.append(dict(seed=SEED, M=M, L=L, metric='AUC per indication', scope='indications with pair terms', A=ia.mean(), B=ib.mean(), diff=dv.mean(),
                     lo=np.percentile(bm, 2.5), hi=np.percentile(bm, 97.5), units=len(dv), C_A=CA, pair_scale=sB, nonconverged=badA + badB + badF))
    if PLANT:  # oracle diagnostics: only the planted indications (unknown in real data; not a detection criterion)
        pe_ = np.array([j for j, e in enumerate(E) if int(e) in lor])
        ia, ib = [], []
        for j in pe_:
            y = Yt[:, j]
            if 0 < y.sum() < len(y):
                ia.append(roc_auc_score(y, PA[:, j])); ib.append(roc_auc_score(y, PB[:, j]))
        dv = np.array(ib) - np.array(ia); bm = dv[np.random.default_rng(3000 + SEED).choice(len(dv), (2000, len(dv)))].mean(1)
        rows.append(dict(seed=SEED, M=M, L=L, metric='AUC per indication', scope='planted indications (oracle)', A=np.mean(ia), B=np.mean(ib),
                         diff=dv.mean(), lo=np.percentile(bm, 2.5), hi=np.percentile(bm, 97.5), units=len(dv), C_A=CA, pair_scale=sB,
                         nonconverged=badA + badB + badF))
        q = lambda P: np.clip(P[:, pe_], 1e-12, 1 - 1e-12)
        la = (Yt[:, pe_] * np.log(q(PA)) + (1 - Yt[:, pe_]) * np.log(1 - q(PA))).sum(1); lb = (Yt[:, pe_] * np.log(q(PB)) + (1 - Yt[:, pe_]) * np.log(1 - q(PB))).sum(1)
        add('log-likelihood per formula', 'planted indications (oracle)', la, lb, 'formulas')
    for r_ in rows:
        r_['cv_gain_train'] = cv_gain
    R = pd.DataFrame(rows)
    for k_, v_ in PLANT_INFO.items():
        R[k_] = v_
    if PLANT:
        os.makedirs(f'{OUT}/_work/power', exist_ok=True); R.to_csv(f'{OUT}/_work/power/core_{TAG}.tsv', sep='\t', index=False, float_format='%.5f')
    else:
        R.to_csv(f'{OUT}/core_{TAG}.tsv', sep='\t', index=False, float_format='%.5f')
        cv_curve.to_csv(f'{OUT}/core_cv_{TAG}.tsv', sep='\t', index=False, float_format='%.4f')
        pickle.dump(dict(E=E, EB=EB, PA=PA, PB=PB, OA_tr=OA_tr, CA=CA, sB=sB, terms_fold=terms_fold), open(f'{OUT}/_work/core_{TAG}.pkl', 'wb'))
    if not DENSE and not PLANT:
        tt = [(herb[a], herb[b], dis[e], c) for e, cf in zip([e for e in E if int(e) in terms_of], coefs) if cf is not None
              for (a, b), c in zip(terms_of[int(e)], cf)]
        pd.DataFrame(tt, columns=['herb_a', 'herb_b', 'indication', 'coef']).to_csv(f'{OUT}/core_terms_{TAG}.tsv', sep='\t', index=False, float_format='%.4f')
    log('results\n' + R[['metric', 'scope', 'A', 'B', 'diff', 'lo', 'hi', 'units']].to_string(index=False, float_format='%.4f'))
