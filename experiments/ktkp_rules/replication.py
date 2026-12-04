"""Step 4 of the simplified README 13 design (exploratory): do individual (herb pair, indication) relationships replicate?

Separate from the core comparison (core.py), which asks whether pair terms improve prediction on average. Each
identifiable term (adequacy.py, m = 5 on train) gets its own interaction estimate, twice, on disjoint lineages:
    logit P(indication) = additive offset + g_A * [A] + g_B * [B] + beta * [A and B],
fitted on the formulas that hold herb A or herb B (no intercept: A-only, B-only and pair formulas are the three groups).
The offset is model A of core.py (seed 0): out-of-fold probabilities for train formulas, the train fit for test
formulas. g_A and g_B re-estimate the single-herb levels inside each split, so beta is the pair's excess over the sum of
the two single-herb excesses (the interaction contrast on the logit scale, adjusted for all other columns through the
offset). Re-estimating g_A and g_B also cancels the part of a train pair effect that the additive model absorbed into
the main effects of A and B; without it the test estimate is biased against the train direction.
Fits use Firth's penalty (Jeffreys prior), which keeps estimates finite when a group has no positives (separation);
replication_logistf_check.py compares the fits with R logistf. Uncertainty of a test estimate comes from 2,000 bootstrap
resamples of test lineages. Draws missing one of the three herb groups cannot estimate the interaction. Summary CIs
use draws where every included interaction is estimable. Exploratory: only the summaries below are reported.
1. Which terms can be estimated in the test lineages, decided without test labels (choosing on test positives would
   select terms whose test estimate is high by chance): >= m distinct test lineages in each group (pair, A only, B only)
   and >= m expected test positives in each group under the train fit; m = 5 as in train, m = 3 as sensitivity.
2. Direction and size over the estimable terms: sign agreement (all; train beta > 0; train beta < 0), Spearman
   correlation, and the slope of the test estimate on the train estimate (weights 1 / bootstrap variance); 95% CIs from
   the same lineage bootstrap.
3. Pooled check over terms that cannot be estimated one by one: relative pair excess in test = (observed / model-A
   expected positives in pair formulas) / (the same ratio in single-herb formulas), 1 = no pair-specific excess, against
   the excess the train fits claim; all identifiable terms, and the quarter with the largest train estimate.
Train estimates carry selection bias (the terms were chosen on train positives in the pair group); they only set the
direction that the test estimates are compared with.
Output: results/additivity/replication_terms.tsv, replication_summary.tsv.
"""
import os
import pickle
import numpy as np
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed

OUT = 'results/additivity'; M = 5; NB = 2000
d = pickle.load(open(f'{OUT}/_work/inputs.pkl', 'rb')); ad = pickle.load(open(f'{OUT}/_work/adequacy.pkl', 'rb'))
base = pickle.load(open(f'{OUT}/_work/core_m{M}_l5_s0.pkl', 'rb'))
n = d['nF_ktkp']; split = d['split'][:n]; fam = d['fam'][:n]
tr = np.flatnonzero(split == 'train'); te = np.flatnonzero(split == 'test')
Y = d['Y'][:n]; Mh = d['Mh'][:n].tocsc(); herb, dis = d['herb_name'], d['dis_name']
E = base['E']; col_te = {int(e): j for j, e in enumerate(E)}; col_tr = {int(E[j]): i for i, j in enumerate(base['EB'])}
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
expit = lambda z: 1 / (1 + np.exp(-z))
off = np.zeros((n, len(E)))          # additive offset per formula and analysable indication (train: out-of-fold)
for e, j in col_te.items():
    off[te, j] = logit(base['PA'][:, j])
    if e in col_tr:
        off[tr, j] = logit(base['OA_tr'][:, col_tr[e]])
lin_id = np.unique(fam, return_inverse=True)[1]
te_lins = np.unique(lin_id[te]); te_lpos = np.full(lin_id.max() + 1, -1); te_lpos[te_lins] = np.arange(len(te_lins))
ta, tb, tee = (x.astype(int) for x in ad['terms'][M])
assert all(int(e) in col_tr for e in tee), 'every term indication must have out-of-fold offsets'
is_tr = np.zeros(n, bool); is_tr[tr] = True; is_te = ~is_tr


def herb_rows(h):
    return Mh.indices[Mh.indptr[h]:Mh.indptr[h + 1]]


def firth(eta, X, y, w):
    """Firth-penalised logistic fit of y on X (n, k) with offset eta, no intercept, frequency weights w (B, n).
    Modified score sum_i w_i [y_i - p_i + h_i (1/2 - p_i)] x_i, h_i = p_i (1 - p_i) x_i' I^-1 x_i. Returns theta (B, k)."""
    B = w.shape[0]; k = X.shape[1]; th = np.zeros((B, k))
    for _ in range(100):
        p = expit(eta + th @ X.T)
        I = np.einsum('bi,ij,ik->bjk', w * p * (1 - p), X, X) + 1e-9 * np.eye(k); Ii = np.linalg.inv(I)
        h = p * (1 - p) * np.einsum('ij,bjk,ik->bi', X, Ii, X)
        U = (w * (y - p + h * (0.5 - p))) @ X
        step = np.clip(np.linalg.solve(I, U[:, :, None])[:, :, 0], -2, 2); th += step
        if np.abs(step).max() < 1e-7:
            break
    return th


def groups(fa, fb):
    f = np.union1d(fa, fb)
    X = np.stack([np.isin(f, fa), np.isin(f, fb)], 1).astype(float)
    return f, np.column_stack([X, X[:, 0] * X[:, 1]])


def fit_term(fa, fb, e, boot=None):
    """Interaction fit on the formulas holding A (rows fa) or B (rows fb), within one split; optional lineage bootstrap."""
    f, X = groups(fa, fb); y = Y[f, e].astype(float); eta = off[f, col_te[e]]
    out = dict(theta=firth(eta, X, y, np.ones((1, len(f))))[0])
    if boot is not None:
        w = boot[:, te_lpos[lin_id[f]]]
        group = np.column_stack((X[:, 0] - X[:, 2], X[:, 1] - X[:, 2], X[:, 2]))
        valid = (w @ group > 0).all(axis=1)
        out['boot'] = np.full(len(boot), np.nan)
        if valid.any():
            out['boot'][valid] = firth(eta, X, y, w[valid])[:, 2]
    return out


def test_side(fa, fb, e, th):
    """Label-free test information under the train fit th = (g_A, g_B, beta): distinct lineages and expected positives
    per group (pair, A only, B only). Per test lineage, for the pooled check: observed positives and model-A expected
    positives in pair and in single-herb formulas, and the train fit's expectation in both."""
    fa = fa[is_te[fa]]; fb = fb[is_te[fb]]
    fab = np.intersect1d(fa, fb, assume_unique=True); f_a = np.setdiff1d(fa, fb, assume_unique=True); f_b = np.setdiff1d(fb, fa, assume_unique=True)
    nl = lambda ff: len(np.unique(lin_id[ff]))
    ep = lambda ff, z: float(expit(off[ff, col_te[e]] + z).sum())
    ye = Y[fab, e]
    info = dict(te_pair_lin=nl(fab), te_a_only_lin=nl(f_a), te_b_only_lin=nl(f_b),
                te_expected_pos_pair=ep(fab, th.sum()), te_expected_pos_a_only=ep(f_a, th[0]), te_expected_pos_b_only=ep(f_b, th[1]),
                te_observed_pos_pair=float(ye.sum()), te_pos_lin=nl(fab[ye]))
    f, X = groups(fa, fb)
    if len(f) == 0:
        return info, None
    y = Y[f, e].astype(float); eta = off[f, col_te[e]]; pr = X[:, 2] > 0; pa = expit(eta); pt = expit(eta + X @ th)
    u, inv = np.unique(te_lpos[lin_id[f]], return_inverse=True)
    vals = [y * pr, pa * pr, pt * pr, y * ~pr, pa * ~pr, pt * ~pr]     # PER_LIN rows
    return info, (u, np.stack([np.bincount(inv, weights=v, minlength=len(u)) for v in vals]))


INFO = ['te_pair_lin', 'te_a_only_lin', 'te_b_only_lin', 'te_expected_pos_pair', 'te_expected_pos_a_only', 'te_expected_pos_b_only']
Wb = np.random.default_rng(4).multinomial(len(te_lins), np.full(len(te_lins), 1 / len(te_lins)), size=NB).astype(float)


def run_chunk(idx):
    res = []
    for t in idx:
        a, b, e = ta[t], tb[t], tee[t]; fa, fb = herb_rows(a), herb_rows(b)
        th = fit_term(fa[is_tr[fa]], fb[is_tr[fb]], e)['theta']
        r = dict(t=t, gA_train=th[0], gB_train=th[1], beta_train=th[2])
        info, r['per_lin'] = test_side(fa, fb, e, th); r.update(info)
        r['mean_offset_pair_train'] = off[np.intersect1d(fa[is_tr[fa]], fb[is_tr[fb]]), col_te[e]].mean()
        if min(r[k] for k in INFO) >= 3:
            fte = fit_term(fa[is_te[fa]], fb[is_te[fb]], e, boot=Wb)
            r.update(beta_test=fte['theta'][2], se_test_boot=np.nanstd(fte['boot']), boot=fte['boot'])
        res.append(r)
    return res


if __name__ == '__main__':
    chunks = np.array_split(np.arange(len(ta)), 48)
    R = [r for c in Parallel(n_jobs=int(os.environ.get('REP_JOBS', 48)))(delayed(run_chunk)(c) for c in chunks) for r in c]
    T = pd.DataFrame([{k: v for k, v in r.items() if k not in ('boot', 'per_lin')} for r in R])
    T.insert(1, 'herb_a', herb[ta]); T.insert(2, 'herb_b', herb[tb]); T.insert(3, 'indication', dis[tee])
    for m in (5, 3):
        T[f'estimable_test_m{m}'] = T[INFO].min(axis=1) >= m
    boot = {r['t']: r['boot'] for r in R if 'boot' in r}
    rows = [dict(m_test=m2, stat='terms estimable in test lineages', value=int((T[INFO].min(axis=1) >= m2).sum()), lo=np.nan, hi=np.nan,
                 note=f'of {len(T)} identifiable on train') for m2 in (1, 2)]
    for m in (5, 3):
        est = T[T[f'estimable_test_m{m}']]
        rows.append(dict(m_test=m, stat='terms estimable in test lineages', value=len(est), lo=np.nan, hi=np.nan,
                         note=f'of {len(T)} identifiable on train'))
        bt, bs = est.beta_train.values, np.stack([boot[t] for t in est.t])  # (terms, NB)
        bs = bs[:, np.isfinite(bs).all(axis=0)]
        w = 1 / est.se_test_boot.values ** 2

        def summ(bte):
            agree = np.mean(np.sign(bte) == np.sign(bt))
            ag_pos = np.mean(np.sign(bte[bt > 0]) == 1) if (bt > 0).any() else np.nan
            ag_neg = np.mean(np.sign(bte[bt < 0]) == -1) if (bt < 0).any() else np.nan
            xc = bt - np.average(bt, weights=w)
            return agree, ag_pos, ag_neg, stats.spearmanr(bt, bte)[0], np.sum(w * xc * bte) / np.sum(w * xc ** 2)
        pt = summ(est.beta_test.values); bb = np.array([summ(draw) for draw in bs.T])
        names = ['sign agreement, all estimable terms', 'sign agreement, train beta > 0 (super-additive)',
                 'sign agreement, train beta < 0 (sub-additive)', 'Spearman rho, train vs test beta', 'slope of test beta on train beta']
        for i, nm in enumerate(names):
            lo, hi = np.nanpercentile(bb[:, i], [2.5, 97.5])
            rows.append(dict(m_test=m, stat=nm, value=pt[i], lo=lo, hi=hi,
                             bootstrap_draws=bs.shape[1],
                             note=f'n = {int((bt > 0).sum()) if i == 1 else int((bt < 0).sum()) if i == 2 else len(bt)}'))
    # pooled check; PER_LIN rows: observed, model A, train fit in pair formulas, then the same in single-herb formulas
    PL = {r['t']: r['per_lin'] for r in R if r['per_lin'] is not None}
    Wp = np.random.default_rng(5).multinomial(len(te_lins), np.full(len(te_lins), 1 / len(te_lins)), size=NB).astype(float)
    q75 = T.beta_train.quantile(0.75)
    for nm, sel in (('all identifiable terms', T.beta_train.notna()), (f'quarter with the largest train beta (> {q75:.2f})', T.beta_train > q75)):
        s_ = T[sel & T.t.isin(list(PL))]; P_ = np.zeros((6, len(te_lins)))
        for t in s_.t:
            u, v = PL[t]; P_[:, u] += v
        rel = lambda x: (x[0] / x[1]) / (x[3] / x[4]); Bt = P_ @ Wp.T; obs = P_.sum(1)
        lo, hi = np.percentile(rel(Bt), [2.5, 97.5])
        rows.append(dict(m_test=np.nan, stat=f'{nm}: relative pair excess in test, (observed/model A in pair formulas) / (same in single-herb formulas)',
                         value=rel(obs), lo=lo, hi=hi, claimed=(obs[2] / obs[1]) / (obs[5] / obs[4]),
                         note=f'n = {len(s_)}; claimed by the train fits {(obs[2] / obs[1]) / (obs[5] / obs[4]):.3f}; pair {obs[0]:.0f} observed / '
                              f'{obs[1]:.1f} model A / {obs[2]:.1f} train fit; single {obs[3]:.0f} / {obs[4]:.1f} / {obs[5]:.1f}'))
    rows.append(dict(m_test=np.nan, stat='Spearman rho, train beta vs mean additive logit of pair formulas (saturation check)',
                     value=stats.spearmanr(T.beta_train, T.mean_offset_pair_train)[0], lo=np.nan, hi=np.nan, note=f'n = {len(T)}'))
    S = pd.DataFrame(rows, columns=['m_test', 'stat', 'value', 'lo', 'hi', 'bootstrap_draws', 'claimed', 'note'])
    T.drop(columns='t').to_csv(f'{OUT}/replication_terms.tsv', sep='\t', index=False, float_format='%.5g')
    S.to_csv(f'{OUT}/replication_summary.tsv', sep='\t', index=False, float_format='%.4f')
    print(S.to_string(index=False, float_format='%.4f'))
