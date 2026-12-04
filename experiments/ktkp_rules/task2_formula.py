#!/usr/bin/env python3
"""Legacy module of the earlier eight-source design. The DESIGN.md pipeline (simple_run.py) imports only `fit_pairs` and `SPLIT` from it; the
query below (documented indications inside the split vocabulary) and the evaluation population (every held-out formula with a non-empty query)
belong to the earlier design: the DESIGN pipeline uses every documented indication and every held-out formula with herbs (DESIGN 5, 7).

Task 2 (formula prediction): documented indications Q -> herb set and dose shares, eight source models and two label-free T arms.

Query Q(F): the documented indications of formula F inside the split vocabulary (indications of >= 5 fitting formulas).
Candidates: herbs of >= 5 fitting formulas. Per source combination (M0 = B, M1 = B+T, ..., M7 = B+T+E+C as in outer_cv.py) one
LightGBM model scores (Q, herb) pairs (binary: herb in F) and a second one predicts the share of each herb in the dose of a
fully dosed formula (regression, shares renormalised over the formula's candidate herbs). Features of a pair (Q, h):
  B: candidate prior (share of reference formulas with h), |Q|, mean and max prevalence of Q's indications; for doses also the
     number of herbs to be dosed.
  T: Q's indications listed by h's monograph (count and share; L3 and L1 match), monograph size, nature, taste and meridian of
     h (no formula labels); h's efficacy terms: mean over Q of P(formula has a herb with term k | e), max and mean over the
     terms (group Tr: rates from the documented indications and herbs of reference formulas).
  M1k = B + T without Tr and M4k = B + (T without Tr) + E (as in outer_cv.py): monograph knowledge without label-derived rates.
  E: P(h | e) over Q (max, mean, min) and lift of the max over the prior; P(h | e1, e2) for indication pairs of Q with >= 5
     reference formulas (max); neighbour vote (share of the 20 reference formulas with the most similar indication sets that
     contain h); h's median dose share and its mean dose share in reference formulas with e (max and mean over Q).
  C: h's compounds: mean over Q of P(formula contains compound c | e), max and mean over the compounds; cosine of h's
     compound set with the mean compound profile of reference formulas with e (mean over Q); h's compound count, class
     shares, molecular-formula descriptors and embedding (chem_features.herb_level, no labels).
  S (structure source, added 2026-11-22 night, PROTOCOL.md "구조 기반 화합물 정보원 설계"; only with KTKP_STRUCT=1): the C
     features computed by the same code with h's Morgan fingerprint bits (struct_bits.py) as items in place of its compound
     records (no class shares or molecular-formula descriptors: they are attributes of compound records). Arms M0+S = B+S,
     M4+S = B+T+Tr+E+S (primary contrast M4+S - M4, the frame of M7 - M4), M7+S = B+T+Tr+E+C+S. Runs: TASK2_OUT=task2_struct.
Reference formulas: the fitting lineages; fitting rows use statistics cross-fitted over five lineage groups, held-out rows
statistics of all fitting formulas. Fitting rows: all candidate herbs of a formula + up to 100 sampled other candidates.

Evaluation on every held-out formula with a non-empty query, whether or not it has a candidate herb (herbs ranked; ties in a
fixed random order):
  herb selection: top-K sets, K = median herb count of the fitting formulas (size unknown, primary), K = the formula's
    documented herb count (size known, tag 'true'), 10 and 20, and K = size of the copied formula; precision, recall over all
    documented herbs, F1 and Jaccard; ROC AUC over the candidates.
  doses (fully dosed formulas with >= 1 documented candidate herb): predicted shares for the documented candidate herbs,
    renormalised: mean absolute error and Spearman correlation with the documented shares.
  full formula (fully dosed): top-K_med herbs with predicted shares versus the documented herbs and shares: weighted Jaccard
    sum(min) / sum(max); the same herbs with equal shares 1/K (full_wjac_equal) and the paired difference
    (full_wjac_pred-equal: what the predicted doses add to the herb set).
  new combinations: documented herb pairs (both candidates) that no formula of the fitting lineages contains (with or without
    a query); share inside the top-K_med set (novel_pair_recall). Proposed pairs = all pairs inside the top-K_med set (copy:
    pairs of its candidate herbs); proposed unseen pairs = those no formula of the fitting lineages contains. Pooled ratios:
    proposed_unseen_share = proposed unseen / proposed, novel_pair_precision = documented novel pairs recovered / proposed
    unseen, queries_with_unseen = held-out queries with >= 1 proposed unseen pair / queries; per-seed counts in pair_counts.tsv.
  comparators: copy of the nearest reference formula with all its herbs, candidates or not (most similar indication set, first
    in formula order on ties; dose comparisons copy the nearest fully dosed one), neighbour vote ranking, uniform dose shares.
Denominators (held-out formulas, evaluated, AUC defined, fully dosed, dose metrics, full formula with a copy) per seed in
populations.tsv.

Controls (unset = the settings above): TASK2_OUT output directory (relative to results/ or absolute), TASK2_ARMS comma-separated
subset of the arms, TASK2_MINSUP candidate-herb minimum support, TASK2_KNN neighbours of the vote, TASK2_NNEG sampled negatives
per formula; KTKP_TABLES (analysis.py) reads other input tables (the permuted monographs of t1_controls.py). task2_controls.py
runs and reports the controls. Learning curve (record_support.py, added 2026-11-22; unset = off): TASK2_FITFRAC = f keeps
round(f x n) of the n fitting lineages of the split (the nested fixed-seed sample of OUTER_CV_FITFRAC); everything is then
computed from the kept lineages. Fixed-candidate curve (record_support_fracfix.py, added 2026-11-22; unset = off):
TASK2_CANDFRAC = c (c <= f) takes the query vocabulary and the candidate herbs from the first round(c x n) lineages of the same
order instead of the kept lineages.

Usage: task2_formula.py --seed S --fold K     one split (K = test: fit on all training lineages, score the test lineages)
       task2_formula.py [--test]              report
"""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
SPLIT = os.environ.get('KTKP_SPLIT', 'lineage')
OUT = HERE / 'results' / os.environ.get('TASK2_OUT', 'task2' if SPLIT == 'lineage' else f'task2_{SPLIT}')
NROUND, NNEG, KNN, SEEDS = 100, int(os.environ.get('TASK2_NNEG', 100)), int(os.environ.get('TASK2_KNN', 20)), (0, 1, 2)
FITFRAC = float(os.environ.get('TASK2_FITFRAC', 1))
CANDFRAC = float(os.environ.get('TASK2_CANDFRAC', 0))   # 0 = off: vocabulary and candidate herbs from the fitting lineages
SMOKE = bool(os.environ.get('TASK2_SMOKE'))       # code check only: 10% of the lineages, 5 rounds, output results/_smoke_task2
if SMOKE:
    OUT, NROUND = HERE / 'results' / '_smoke_task2', 5
# feature groups: T = label-free monograph features, Tr = efficacy-term rates P(term | e) from documented formula labels (part of T)
ARMS = dict(M0=('B',), M1=('B', 'T', 'Tr'), M2=('B', 'E'), M3=('B', 'C'), M4=('B', 'T', 'Tr', 'E'), M5=('B', 'T', 'Tr', 'C'),
            M6=('B', 'E', 'C'), M7=('B', 'T', 'Tr', 'E', 'C'), M1k=('B', 'T'), M4k=('B', 'T', 'E'))
STRUCT = os.environ.get('KTKP_STRUCT') == '1'      # structure source S (step3_models.STRUCT); unset = off
if STRUCT:
    ARMS.update({'M0+S': ('B', 'S'), 'M4+S': ('B', 'T', 'Tr', 'E', 'S'), 'M7+S': ('B', 'T', 'Tr', 'E', 'C', 'S')})
if os.environ.get('TASK2_ARMS'):
    ARMS = {k: ARMS[k] for k in os.environ['TASK2_ARMS'].split(',')}
CONTRASTS = [('M1', 'M0'), ('M2', 'M0'), ('M3', 'M0'), ('M4', 'M0'), ('M7', 'M0'), ('M4', 'M1'), ('M4', 'M2'), ('M5', 'M1'),
             ('M5', 'M3'), ('M6', 'M2'), ('M6', 'M3'), ('M7', 'M4'), ('M7', 'M5'), ('M7', 'M6'), ('M2', 'M1'), ('M3', 'M1'),
             ('M3', 'M2'), ('M7', 'neighbour'), ('M7', 'copy'), ('M4', 'copy'), ('M2', 'copy'),
             ('M1k', 'M0'), ('M4k', 'M2'), ('M4', 'M4k'), ('M1', 'M1k'), ('M4+S', 'M4'), ('M0+S', 'M0'), ('M7+S', 'M7')]
OVERLAPS = {'T&E': ('M4', 'M2', 'M1', 'M0'), 'T&C': ('M5', 'M3', 'M1', 'M0'), 'E&C': ('M6', 'M3', 'M2', 'M0')}


class Ctx:
    """Split-level data: module, masks, vocabulary, candidates, incidence and dose matrices restricted to the candidates."""

    def __init__(self, seed, fold, out):
        os.environ['STEP3_OUT'] = out
        os.environ['KTKP_SPLIT'] = SPLIT
        os.environ['STEP3_SLOT_ORDER'] = 'dose'
        for key in ('KTKP_SPLIT_SALT', 'KTKP_MONO_SOURCE'):
            os.environ.pop(key, None)
        import step3_models as s
        self.s = s
        if fold == 'test':
            fit, held = s.spl == 'train', s.spl == 'test'
        else:
            fold_of = s.cv_masks(seed)
            fit, held = (fold_of >= 0) & (fold_of != fold), fold_of == fold
        if SMOKE:
            keep = np.isin(s.fam_id, np.random.default_rng(0).choice(s.nFam, s.nFam // 10, replace=False))
            fit, held = fit & keep, held & keep
        if CANDFRAC:      # fixed candidates: the nested sample of round(c x n) lineages (as in outer_cv.py)
            lin = np.unique(s.fam_id[fit])
            cand_lin = lin[np.argsort(np.random.default_rng(20261122).permutation(s.nFam)[lin])][:int(round(CANDFRAC * len(lin)))]
            cand_fit = fit & np.isin(s.fam_id, cand_lin)
        if FITFRAC < 1:   # learning curve: the first round(f x n) fitting lineages in a fixed random order (as in outer_cv.py)
            lin = np.unique(s.fam_id[fit])
            keep = lin[np.argsort(np.random.default_rng(20261122).permutation(s.nFam)[lin])][:int(round(FITFRAC * len(lin)))]
            fit = fit & np.isin(s.fam_id, keep)
            self.fit_lineages = dict(fit_lineages_split=len(lin), fit_lineages=len(keep))
        assert fit.any() and held.any() and not np.intersect1d(s.fam_id[fit], s.fam_id[held]).size
        self.vocab = np.flatnonzero(s.Y[fit].sum(0) >= s.MINSUP)
        self.Q = sp.csr_matrix(s.Y[:, self.vocab], dtype=np.float32)                   # formula x vocabulary (documented)
        XB = sp.csr_matrix(s.X, dtype=np.float32)
        XB.data[:] = 1
        self.fit_all = np.flatnonzero(fit)                                              # every formula of the fitting lineages
        self.minsup = int(os.environ.get('TASK2_MINSUP', s.MINSUP))
        self.hv = np.flatnonzero(np.asarray(XB[self.fit_all].sum(0)).ravel() >= self.minsup)   # candidate herbs
        if CANDFRAC:
            vocab = np.flatnonzero(s.Y[cand_fit].sum(0) >= s.MINSUP)
            hv = np.flatnonzero(np.asarray(XB[np.flatnonzero(cand_fit)].sum(0)).ravel() >= self.minsup)
            assert CANDFRAC <= FITFRAC and np.isin(vocab, self.vocab).all() and np.isin(hv, self.hv).all() and not (cand_fit & ~fit).any()
            self.vocab, self.hv = vocab, hv
            self.Q = sp.csr_matrix(s.Y[:, self.vocab], dtype=np.float32)
            self.cand_info = dict(candfrac=CANDFRAC, cand_lineages=len(cand_lin), fitting_lineages=int(np.unique(s.fam_id[fit]).size),
                                  query_vocabulary=s.dis.disCd.to_numpy(str)[s.V[vocab]].tolist(),
                                  candidate_herbs=s.herb.medCd.to_numpy(str)[hv].tolist())
        self.n_held_split = int(held.sum())                                              # held-out formulas, query or not
        self.XH = XB[:, self.hv].tocsr()                                                 # formula x candidate
        W = sp.csr_matrix(s.Wd, dtype=np.float32)[:, self.hv].tocsr()
        tot = np.asarray(W.sum(1)).ravel()
        self.W = (sp.diags(1 / np.where(tot > 0, tot, 1)) @ W).tocsr()                   # shares renormalised over the candidates
        self.fd = s.fd.astype(bool)
        hasq = np.asarray(self.Q.sum(1)).ravel() > 0
        self.fit = np.flatnonzero(fit & hasq & (np.asarray(self.XH.sum(1)).ravel() > 0))
        self.held = np.flatnonzero(held & hasq)       # chosen from the input Q only: the held-out herbs never select formulas
        self.n_herbs = np.asarray(XB.sum(1)).ravel()                                     # all documented herbs
        self.kmed = int(np.median(self.n_herbs[self.fit]))
        self.order = np.random.default_rng(s.SEED + 7).permutation(len(self.hv))         # tie-break order of the candidates
        self.EF = sp.csr_matrix(s.EFT[self.hv], dtype=np.float32)                        # candidate x efficacy term
        self.HC = s.CH['HC'][self.hv].tocsr()                                            # candidate x compound
        self.B3 = (s.B3[self.hv][:, self.vocab] > 0).astype(np.float32)
        self.B1 = (s.A3d[[s.ind_pos[d] for d in s.V[self.vocab]], :, 0].T[self.hv] > 0).astype(np.float32)
        ch = s.CH
        self.cand = dict(t_nmono=s.NMONO[self.hv], **{f't_{n}': s.HF[self.hv, j] for j, n in enumerate(s.HF_NAMES)},
                         c_n=ch['n'][self.hv].astype(np.float32),
                         **{f'c_{n}': ch['desc'][self.hv, j] for j, n in enumerate(ch['desc_names'])},
                         **{f'c_{n}': ch['cls'][self.hv, j] for j, n in enumerate(ch['cls_names'])},
                         **{f'c_emb{j}': ch['emb'][self.hv, j] for j in range(ch['emb'].shape[1])})
        if s.STRUCT:      # source S: the same herb-level fields with fingerprint bits as items (no class or descriptor fields)
            sh = s.SH
            self.HS = sh['HC'][self.hv].tocsr()                                          # candidate x bit
            self.cand.update(s_n=sh['n'][self.hv].astype(np.float32), **{f's_emb{j}': sh['emb'][self.hv, j] for j in range(sh['emb'].shape[1])})
        for k, v in self.cand.items():
            self.cand[k] = np.asarray(v, np.float32)
        self.cand['c_n'][ch['n'][self.hv] == 0] = np.nan
        if s.STRUCT:
            self.cand['s_n'][s.SH['n'][self.hv] == 0] = np.nan


def group_max(M, A):
    """Per row of the dense M (targets x items), the max over each candidate's items (A: candidate x item csr); NaN if none."""
    out = np.full((M.shape[0], A.shape[0]), np.nan, np.float32)
    has = np.diff(A.indptr) > 0
    starts = A.indptr[:-1][has]
    for r in range(M.shape[0]):
        out[r, has] = np.maximum.reduceat(M[r, A.indices], starts)
    return out


def label_stats(c, P, T):
    """Label-dependent features of targets T (formula indices) x candidates from reference formulas P (other lineages)."""
    s = c.s
    assert not np.intersect1d(s.fam_id[P], s.fam_id[T]).size
    QP, XP = c.Q[P], c.XH[P]
    n_e = np.asarray(QP.sum(0)).ravel()
    QT = (c.Q[T] @ sp.diags((n_e > 0).astype(np.float32))).tocsr()     # query indications seen in the reference
    QT.eliminate_zeros()
    nq = np.asarray(QT.sum(1)).ravel()
    inv_e, inv_q = 1 / np.maximum(n_e, 1), 1 / np.maximum(nq, 1)
    mean_q = lambda M: np.asarray(sp.diags(inv_q) @ (QT @ M), np.float32)        # mean over the query's indications
    nT, nh = len(T), len(c.hv)
    f = {}
    prior = np.asarray(XP.mean(0)).ravel().astype(np.float32)
    f['b_prior'] = np.broadcast_to(prior, (nT, nh))
    prev = (n_e / len(P)).astype(np.float32)
    f['b_prev_mean'] = np.asarray(QT @ prev).ravel() * inv_q
    f['b_prev_max'] = np.array([prev[QT.indices[QT.indptr[r]:QT.indptr[r + 1]]].max(initial=0) for r in range(nT)], np.float32)

    # E: herb-indication rates, pair rates, neighbour vote, dose distributions
    R = np.asarray((QP.T @ XP).todense(), np.float32) * inv_e[:, None].astype(np.float32)       # P(h | e)
    f['e_rate_mean'] = mean_q(R)
    emax, emin = np.full((nT, nh), np.nan, np.float32), np.full((nT, nh), np.nan, np.float32)
    pmax = np.full((nT, nh), np.nan, np.float32)
    co = np.asarray((QP.T @ QP).todense())
    QPc = QP.tocsc()
    rows_of = lambda e: QPc.indices[QPc.indptr[e]:QPc.indptr[e + 1]]
    for r in range(nT):
        qs = QT.indices[QT.indptr[r]:QT.indptr[r + 1]]
        if len(qs):
            emax[r], emin[r] = R[qs].max(0), R[qs].min(0)
        for a, b in itertools.combinations(qs, 2):
            if co[a, b] >= s.MINSUP:
                v = np.asarray(XP[np.intersect1d(rows_of(a), rows_of(b), assume_unique=True)].mean(0)).ravel()
                pmax[r] = v if np.isnan(pmax[r, 0]) else np.maximum(pmax[r], v)
    f['e_rate_max'], f['e_rate_min'] = emax, emin
    f['e_lift'] = emax / np.maximum(prior, 1e-6)
    f['e_pair_max'] = pmax
    knn, nn, nn_fd = np.zeros((nT, nh), np.float32), np.full(nT, -1), np.full(nT, -1)
    sz = np.asarray(QP.sum(1)).ravel()
    QPT, XPd, fdP = QP.T.tocsr(), XP.toarray(), c.fd[P]
    for a in range(0, nT, 512):
        inter = np.asarray((QT[a:a + 512] @ QPT).todense())
        jac = inter / np.maximum(nq[a:a + 512, None] + sz[None, :] - inter, 1)
        jac[jac <= 0] = -1
        idx = np.argpartition(-jac, KNN - 1, axis=1)[:, :KNN]
        ok = np.take_along_axis(jac, idx, 1) > 0
        knn[a:a + 512] = (ok[:, :, None] * XPd[idx]).sum(1) / np.maximum(ok.sum(1), 1)[:, None]
        best = jac.argmax(1)
        nn[a:a + 512] = np.where(jac[np.arange(len(best)), best] > 0, P[best], -1)
        jf = np.where(fdP[None, :], jac, -1)
        best = jf.argmax(1)
        nn_fd[a:a + 512] = np.where(jf[np.arange(len(best)), best] > 0, P[best], -1)
    f['e_knn'] = knn
    Pf = P[fdP]
    WPf, XPf = c.W[Pf], c.XH[Pf]
    med = np.full(nh, np.nan, np.float32)
    Wc = WPf.tocsc()
    for j in range(nh):
        v = Wc.data[Wc.indptr[j]:Wc.indptr[j + 1]]
        if len(v):
            med[j] = np.median(v)
    f['e_dose_med'] = np.broadcast_to(med, (nT, nh))
    num, den = np.asarray((c.Q[Pf].T @ WPf).todense()), np.asarray((c.Q[Pf].T @ XPf).todense())
    D = np.where(den > 0, num / np.maximum(den, 1), np.nan).astype(np.float32)               # mean share of h given e and h
    dmax, dmean = np.full((nT, nh), np.nan, np.float32), np.full((nT, nh), np.nan, np.float32)
    for r in range(nT):
        qs = QT.indices[QT.indptr[r]:QT.indptr[r + 1]]
        if len(qs):
            blk = D[qs]
            dmax[r] = np.fmax.reduce(blk, 0)
            cnt = (~np.isnan(blk)).sum(0)
            dmean[r] = np.where(cnt > 0, np.nansum(blk, 0) / np.maximum(cnt, 1), np.nan)
    f['e_dose_q_max'], f['e_dose_q_mean'] = dmax, dmean

    # T: efficacy terms of the candidate
    Sk = np.asarray((QP.T @ s.ZEF[P]).todense(), np.float32) * inv_e[:, None].astype(np.float32)   # P(term | e)
    Mk = mean_q(Sk)
    nk = np.asarray(c.EF.sum(1)).ravel()
    f['t_eff_mean'] = np.where(nk > 0, np.asarray(Mk @ c.EF.T) / np.maximum(nk, 1), np.nan).astype(np.float32)
    f['t_eff_max'] = group_max(Mk, c.EF)

    # C: compounds of the candidate; S: its fingerprint bits, by the same code
    def items(ZP, HC):
        Sc = np.asarray((QP.T @ ZP).todense(), np.float32) * inv_e[:, None].astype(np.float32)    # P(compound | e)
        ncomp = np.asarray(HC.sum(1)).ravel()
        cmean, cmax = np.full((nT, nh), np.nan, np.float32), np.full((nT, nh), np.nan, np.float32)
        for a in range(0, nT, 1000):
            Mc = np.asarray(sp.diags(inv_q[a:a + 1000]) @ (QT[a:a + 1000] @ Sc), np.float32)
            cmean[a:a + 1000] = np.where(ncomp > 0, np.asarray(Mc @ HC.T) / np.maximum(ncomp, 1), np.nan)
            cmax[a:a + 1000] = group_max(Mc, HC)
        cos = np.asarray(HC @ Sc.T).T / (np.linalg.norm(Sc, axis=1)[:, None] * np.sqrt(np.maximum(ncomp, 1))[None, :] + 1e-12)
        return cmean, cmax, np.where(ncomp > 0, mean_q(cos.astype(np.float32)), np.nan).astype(np.float32)
    f['c_rate_mean'], f['c_rate_max'], f['c_cos_mean'] = items(s.ZC[P], c.HC)
    if s.STRUCT:
        f['s_rate_mean'], f['s_rate_max'], f['s_cos_mean'] = items(s.ZS[P], c.HS)
    return f, dict(nn=nn, nn_fd=nn_fd)


def oof_stats(c, seed, k=5):
    """Held-out statistics from all fitting formulas; fitting statistics cross-fitted over k lineage groups of the fitting set."""
    s = c.s
    held, aux = label_stats(c, c.fit, c.held)
    fams = np.unique(s.fam_id[c.fit])
    perm = np.random.default_rng(s.SEED + 31 * seed + 5).permutation(fams)
    group = dict(zip(perm, np.arange(len(perm)) % k))
    g = np.array([group[x] for x in s.fam_id[c.fit]])
    fit = None
    for j in range(k):
        sj, _ = label_stats(c, c.fit[g != j], c.fit[g == j])
        if fit is None:
            fit = {key: np.full((len(c.fit),) + v.shape[1:], np.nan, np.float32) for key, v in sj.items()}
        for key, v in sj.items():
            fit[key][g == j] = v
        s.log(f'  task2 statistics, inner group {j}: reference {int((g != j).sum())} targets {int((g == j).sum())}')
    return fit, held, aux


def query_features(c, F):
    """Label-free features of targets F x candidates: query size and the monograph match of each candidate to the query."""
    QF = c.Q[F]
    nq = np.asarray(QF.sum(1)).ravel().astype(np.float32)
    m3, m1 = np.asarray(QF @ c.B3.T, np.float32), np.asarray(QF @ c.B1.T, np.float32)
    return dict(b_nq=nq, t_mono3_cnt=m3, t_mono3_share=m3 / np.maximum(nq, 1)[:, None], t_mono1_cnt=m1,
                t_mono1_share=m1 / np.maximum(nq, 1)[:, None])


def assemble(c, F, st, r, j, set_size=None):
    """Feature columns of the pairs (F[r], candidate j); st: label statistics with rows aligned to F."""
    q = query_features(c, F)
    cols = []
    add = lambda name, group, a: cols.append((name, group, np.asarray(a, np.float32)))
    pick = lambda a: a[r, j] if a.ndim == 2 else a[r]
    for name in ('b_prior', 'b_prev_mean', 'b_prev_max'):
        add(name, 'B', pick(st[name]))
    add('b_nq', 'B', q['b_nq'][r])
    if set_size is not None:
        add('b_set_size', 'B', set_size)
    for name in ('t_mono3_cnt', 't_mono3_share', 't_mono1_cnt', 't_mono1_share'):
        add(name, 'T', q[name][r, j])
    for name in ('t_eff_mean', 't_eff_max'):
        add(name, 'Tr', st[name][r, j])
    for name, v in c.cand.items():
        add(name, name[0].upper(), v[j])
    for name in ('e_rate_mean', 'e_rate_max', 'e_rate_min', 'e_lift', 'e_pair_max', 'e_knn', 'e_dose_med', 'e_dose_q_max',
                 'e_dose_q_mean'):
        add(name, 'E', st[name][r, j])
    for name in ('c_rate_mean', 'c_rate_max', 'c_cos_mean'):
        add(name, 'C', st[name][r, j])
    if 's_rate_mean' in st:
        for name in ('s_rate_mean', 's_rate_max', 's_cos_mean'):
            add(name, 'S', st[name][r, j])
    return np.column_stack([x[2] for x in cols]), [x[0] for x in cols], np.array([x[1] for x in cols])


def fit_pairs(c, seed=None):
    """Herb-selection rows: every candidate herb of a fitting formula + up to NNEG other candidates (the sample fixed per
    (seed, formula); seed None = the earlier key of the formula alone)."""
    rr, jj = [], []
    for r, i in enumerate(c.fit):
        pos = c.XH[i].indices
        neg = np.setdiff1d(np.arange(len(c.hv)), pos, assume_unique=True)
        neg = np.random.default_rng([c.s.SEED + 202, *([] if seed is None else [seed]), int(i)]).choice(neg, min(NNEG, len(neg)), replace=False)
        rr.append(np.full(len(pos) + len(neg), r))
        jj.append(np.concatenate((pos, neg)))
    return np.concatenate(rr), np.concatenate(jj)


def run(seed, fold, dump=None):
    tag = f's{seed}_f{fold}'
    c = Ctx(seed, fold, f'{os.path.relpath(OUT, HERE / "results")}/_work/{tag}' if dump is None else f'task2/_selftest/{Path(dump).name}')
    s = c.s
    section = OUT / '_work' / tag
    if dump is None and (section / 'done.json').exists():
        return
    st_fit, st_held, aux = oof_stats(c, seed)
    params = dict(s.LGB_PARAMS, seed=s.SEED + seed, num_threads=s.THREADS)
    reg = dict(params, objective='regression')

    # herb selection
    r, j = fit_pairs(c)                                  # the earlier negative sample (seed-free), as the stored task 2 results
    y = np.asarray(c.XH[c.fit[r], j]).ravel() > 0
    Xf, names, groups = assemble(c, c.fit, st_fit, r, j)
    sel = {}
    for arm, gs in ARMS.items():
        cols = np.flatnonzero(np.isin(groups, gs))
        sel[arm] = cols, s.lgb.train(params, s.lgb.Dataset(np.ascontiguousarray(Xf[:, cols]), y, feature_name=[names[k] for k in cols]),
                                     num_boost_round=NROUND)
    fit_sha = [hashlib.sha256(np.ascontiguousarray(Xf[:, k]).tobytes()).hexdigest() for k in range(Xf.shape[1])]
    del Xf
    # doses: documented candidate herbs of fully dosed fitting formulas
    fr = np.flatnonzero(c.fd[c.fit])
    rd = np.concatenate([np.full(c.XH[c.fit[k]].nnz, k) for k in fr])
    jd = np.concatenate([c.XH[c.fit[k]].indices for k in fr])
    yd = np.asarray(c.W[c.fit[rd], jd]).ravel()
    size = np.asarray(c.XH[c.fit[rd]].sum(1)).ravel()
    Xd, dnames, dgroups = assemble(c, c.fit, st_fit, rd, jd, set_size=size)
    dose = {}
    for arm, gs in ARMS.items():
        cols = np.flatnonzero(np.isin(dgroups, gs))
        dose[arm] = cols, s.lgb.train(reg, s.lgb.Dataset(np.ascontiguousarray(Xd[:, cols]), yd, feature_name=[dnames[k] for k in cols]),
                                      num_boost_round=NROUND)
    del Xd
    s.log(f'task2 {tag}: fitted {len(sel)} selection and {len(dose)} dose models on {len(y)} / {len(yd)} rows')

    # evaluation
    H = c.held
    nh, kmed = len(c.hv), c.kmed
    co = np.asarray((c.XH[c.fit_all].T @ c.XH[c.fit_all]).todense()) > 0  # candidate pairs seen in any formula of the fitting lineages
    methods = [*ARMS, 'neighbour']
    rows, held_sha, dumped = [], [], {m: [] for m in methods}
    for chunk in np.array_split(np.arange(len(H)), max(1, -(-len(H) // 200))):
        jj = np.tile(np.arange(nh), len(chunk))
        st = {k: v[chunk] for k, v in st_held.items()}
        Xe, _, _ = assemble(c, H[chunk], st, np.repeat(np.arange(len(chunk)), nh), jj)
        if dump is not None:
            held_sha += [hashlib.blake2b(x.tobytes(), digest_size=16).digest() for x in Xe]
        scores = {arm: s.predict('lgb', m, Xe[:, cols]).reshape(len(chunk), nh) for arm, (cols, m) in sel.items()}
        scores['neighbour'] = st_held['e_knn'][chunk]
        del Xe
        for m, v in scores.items():
            if dump is not None:
                dumped[m].append(v)
        for a, r_ in enumerate(chunk):
            i = H[r_]
            truth = np.zeros(nh, bool)
            truth[c.XH[i].indices] = True
            ndoc = c.n_herbs[i]
            pairs = [(x, z) for x, z in itertools.combinations(np.flatnonzero(truth), 2)]
            novel = [(x, z) for x, z in pairs if not co[x, z]]
            nn = aux['nn'][r_]
            copy = s.X[nn].indices if nn >= 0 else np.array([], int)    # all herbs of the copied formula
            in_copy = np.zeros(nh, bool)
            if nn >= 0:
                in_copy[c.XH[nn].indices] = True
            row = dict(formula=s.AF.preCd.iloc[i], lineage=str(s.G['fam_codes'][s.fam_id[i]]), documented=int(ndoc), kmed=kmed,
                       candidates_documented=int(truth.sum()), query=int(c.Q[i].nnz), novel_pairs=len(novel), pairs=len(pairs),
                       copy_formula=s.AF.preCd.iloc[nn] if nn >= 0 else '', copy_size=len(copy),
                       hits_copy_copy=len(np.intersect1d(s.X[i].indices, copy)), fully_dosed=bool(c.fd[i]),
                       pairhits_copy=sum(in_copy[x] and in_copy[z] for x, z in pairs), novelhits_copy=sum(in_copy[x] and in_copy[z] for x, z in novel))
            proposed = lambda m, hs: row.update({f'proposed_{m}': len(hs) * (len(hs) - 1) // 2,     # pairs inside the proposed set
                                                 f'propunseen_{m}': int((~co[np.ix_(hs, hs)])[np.triu_indices(len(hs), 1)].sum())})
            proposed('copy', np.flatnonzero(in_copy))
            for m in methods:
                sc = scores[m][a]
                rank = np.lexsort((c.order, -sc))                       # descending score, fixed order on ties
                inset = np.zeros(nh, bool)
                for ktag, K in (('kmed', kmed), ('true', int(ndoc)), ('10', 10), ('20', 20), ('copy', len(copy))):
                    row[f'hits_{ktag}_{m}'] = int(truth[rank[:K]].sum())
                R = rankdata(sc)
                npos = truth.sum()
                row[f'auc_{m}'] = (R[truth].sum() - npos * (npos + 1) / 2) / (npos * (nh - npos)) if 0 < npos < nh else np.nan
                inset[rank[:kmed]] = True
                row[f'novelhits_{m}'] = sum(inset[x] and inset[z] for x, z in novel)
                row[f'pairhits_{m}'] = sum(inset[x] and inset[z] for x, z in pairs)
                row[f'_top_{m}'] = rank[:kmed]
                proposed(m, rank[:kmed])
            for m in ['copy', *methods]:
                row[f'anyunseen_{m}'] = int(row[f'propunseen_{m}'] > 0)
            rows.append(row)
    table = pd.DataFrame(rows)

    # doses and full formula on fully dosed held-out formulas
    fdh = np.flatnonzero(c.fd[H])
    fdo = fdh[np.diff(c.XH[H[fdh]].indptr) > 0]           # dose metrics need a documented candidate herb; full formula uses all of fdh
    if len(fdo):
        # (a) documented candidate herbs
        ro = np.concatenate([np.full(c.XH[H[k]].nnz, k) for k in fdo])
        jo = np.concatenate([c.XH[H[k]].indices for k in fdo])
        size = np.asarray(c.XH[H[ro]].sum(1)).ravel()
        Xo, _, _ = assemble(c, H, st_held, ro, jo, set_size=size)
        truth_w = np.asarray(c.W[H[ro], jo]).ravel()
        # (b) top-K_med sets of each selection model, dosed by the same combination
        dose_pred = {}
        for arm, (cols, m) in dose.items():
            dose_pred[arm] = np.clip(s.predict('lgb', m, Xo[:, cols]), 1e-6, None)
        del Xo
        mae, rho = {m: {} for m in [*ARMS, 'uniform', 'copy']}, {m: {} for m in [*ARMS, 'copy']}
        for k in fdo:
            sl = ro == k
            w = truth_w[sl] / truth_w[sl].sum()
            for arm in ARMS:
                p = dose_pred[arm][sl] / dose_pred[arm][sl].sum()
                mae[arm][k] = np.abs(p - w).mean()
                rho[arm][k] = spearmanr(p, w).statistic if sl.sum() >= 3 and np.ptp(w) > 0 else np.nan
            mae['uniform'][k] = np.abs(1 / sl.sum() - w).mean()
            nf = aux['nn_fd'][k]
            if nf >= 0:
                cw = np.asarray(c.W[nf, jo[sl]].todense()).ravel()          # the copied formula's shares; 0 for herbs it lacks
                p = cw / cw.sum() if cw.sum() > 0 else np.full(sl.sum(), 1 / sl.sum())
                mae['copy'][k] = np.abs(p - w).mean()
                rho['copy'][k] = spearmanr(p, w).statistic if sl.sum() >= 3 and np.ptp(w) > 0 and np.ptp(p) > 0 else np.nan
        for m in mae:
            table[f'dose_mae_{m}'] = table.index.map(mae[m])
        for m in rho:
            table[f'dose_rho_{m}'] = table.index.map(rho[m])
    if len(fdh):
        wj = {m: {} for m in [*ARMS, 'copy']}
        wje = {m: {} for m in ARMS}                         # same herbs, equal shares 1/K
        tops = {arm: np.stack(table.loc[fdh, f'_top_{arm}'].to_numpy()) for arm in ARMS}
        rt = np.repeat(fdh, kmed)
        for arm, (cols, m) in dose.items():
            Xt, _, _ = assemble(c, H, st_held, rt, tops[arm].ravel(), set_size=np.full(len(rt), kmed))
            pw = np.clip(s.predict('lgb', m, Xt[:, cols]), 1e-6, None).reshape(len(fdh), kmed)
            for a, k in enumerate(fdh):
                truth = np.asarray(s.Wd[H[k]].todense()).ravel()
                pred = np.zeros_like(truth)
                pred[c.hv[tops[arm][a]]] = pw[a] / pw[a].sum()
                wj[arm][k] = np.minimum(pred, truth).sum() / np.maximum(pred, truth).sum()
                pred[c.hv[tops[arm][a]]] = 1 / tops[arm].shape[1]
                wje[arm][k] = np.minimum(pred, truth).sum() / np.maximum(pred, truth).sum()
        for k in fdh:
            nf = aux['nn_fd'][k]
            if nf >= 0:
                truth = np.asarray(s.Wd[H[k]].todense()).ravel()
                pred = np.asarray(s.Wd[nf].todense()).ravel()
                wj['copy'][k] = np.minimum(pred, truth).sum() / np.maximum(pred, truth).sum()
        for m in wj:
            table[f'full_wjac_{m}'] = table.index.map(wj[m])
        for m in wje:
            table[f'full_wjac_equal_{m}'] = table.index.map(wje[m])
    top_sets = {f'top_{m}': np.stack(table[f'_top_{m}'].to_numpy()) for m in methods}
    table = table.drop(columns=[x for x in table if x.startswith('_top_')])
    if dump is not None:
        np.savez(f'{dump}.npz', fit_formulas=s.AF.preCd.to_numpy(str)[c.fit], held_formulas=s.AF.preCd.to_numpy(str)[H],
                 vocab=s.V[c.vocab], candidates=c.hv, fit_rows=np.stack((r, j)), y_fit=y, x_fit=np.array(fit_sha),
                 x_held=np.array(held_sha, 'S16'), **{f'score_{m}': np.concatenate(v) for m, v in dumped.items()}, **top_sets)
        table.to_csv(f'{dump}.tsv.gz', sep='\t', index=False, compression={'method': 'gzip', 'mtime': 0})
        return
    section.mkdir(parents=True, exist_ok=True)
    table.to_csv(section / 'formulas.tsv.gz', sep='\t', index=False, compression={'method': 'gzip', 'mtime': 0})
    meta = dict(seed=seed, fold=str(fold), split=SPLIT, vocabulary=len(c.vocab), candidates=len(c.hv), kmed=kmed,
                fit_formulas=len(c.fit), held_formulas=len(H), fit_rows=len(y), dose_rows=len(yd),
                features={arm: int(len(cols)) for arm, (cols, _) in sel.items()}, held_split_formulas=c.n_held_split,
                candidate_minsup=c.minsup, knn=KNN, nneg=NNEG, tables=os.environ.get('KTKP_TABLES', ''),
                **(dict(fitfrac=FITFRAC, **c.fit_lineages) if FITFRAC < 1 else {}), **(c.cand_info if CANDFRAC else {}))
    (section / 'done.json').write_text(json.dumps(meta))
    s.log(f'task2 {tag}: AUC ' + ', '.join(f'{m} {table[f"auc_{m}"].mean():.4f}' for m in methods))


MEAN = ('auc', 'pkmed', 'rkmed', 'f1kmed', 'jackmed', 'ptrue', 'rtrue', 'f1true', 'jactrue', 'p10', 'r10', 'f110', 'jac10', 'p20',
        'r20', 'f120', 'jac20', 'pcopy', 'rcopy', 'f1copy', 'jaccopy', 'dose_mae', 'dose_rho', 'full_wjac', 'full_wjac_equal',
        'full_wjac_pred-equal')
RATIO = dict(novelhits='novel_pairs', pairhits='pairs')
# pooled ratios whose denominator depends on the method: name -> (numerator, denominator) per method ('queries': one per formula)
RATIO_M = {'proposed_unseen_share': ('propunseen', 'proposed'), 'novel_pair_precision': ('novelhits', 'propunseen'),
           'queries_with_unseen': ('anyunseen', 'queries')}
COUNTS = ('proposed', 'propunseen', 'anyunseen')


def per_formula(t):
    """Precision / recall / F1 / Jaccard per formula and method from the hit counts; other per-formula metrics as stored."""
    out = t[['formula', 'lineage', 'seed', 'documented', 'novel_pairs', 'pairs']].copy()
    out['queries'] = 1
    doc = t.documented.to_numpy()
    for col in t:
        if not col.startswith('hits_'):
            continue
        _, tag, m = col.split('_', 2)
        k = (t.kmed if tag == 'kmed' else t.documented if tag == 'true' else t.copy_size if tag == 'copy' else int(tag)) * np.ones(len(t))
        hits = t[col].to_numpy()
        prec, rec = np.where(k > 0, hits / np.maximum(k, 1), np.nan), hits / doc
        out[f'p{tag}_{m}'], out[f'r{tag}_{m}'] = prec, rec
        out[f'f1{tag}_{m}'] = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
        out[f'jac{tag}_{m}'] = hits / (k + doc - hits)
    for col in t:
        if col.startswith(('auc_', 'novelhits_', 'pairhits_', 'dose_mae_', 'dose_rho_', 'full_wjac_', *(f'{k}_' for k in COUNTS))):
            out[col] = t[col]
        if col.startswith('full_wjac_equal_'):           # what the predicted shares add to the same herbs at equal shares
            m = col[len('full_wjac_equal_'):]
            out[f'full_wjac_pred-equal_{m}'] = t[f'full_wjac_{m}'] - t[col]
    return out


def load(out, folds, seeds=SEEDS):
    """Per-formula tables of the complete seeds of out/_work (seed column added) and the split directories read."""
    paths = [p for sd in seeds for k in folds for p in [out / '_work' / f's{sd}_f{k}'] if (p / 'done.json').exists()]
    done = pd.Series([p.name.split('_')[0] for p in paths]).value_counts()
    assert len(paths) and (done == len(folds)).all(), f'incomplete seeds (splits done per seed): {done.to_dict()}'
    t = pd.concat([pd.read_csv(p / 'formulas.tsv.gz', sep='\t', dtype={'lineage': str, 'formula': str, 'copy_formula': str}).assign(seed=int(p.name[1]))
                   for p in paths], ignore_index=True)
    assert not t.duplicated(['seed', 'formula']).any()
    return t, paths


def summarize(t, contrasts=CONTRASTS):
    """Lineage-weighted levels and paired contrasts (lineage bootstrap, 2000 draws, the same weights for every row)."""
    d = per_formula(t)
    seeds = sorted(d.seed.unique())
    split = lambda col: col.rsplit('_', 1)
    base = [col for col in d if '_' in col and split(col)[0] in (*MEAN, *RATIO)]
    for a, b in contrasts:
        for col in base:
            metric, m = split(col)
            if m == a and f'{metric}_{b}' in d:
                d[f'{metric}_{a}-{b}'] = d[col] - d[f'{metric}_{b}']
    for name, (a, b, c_, e) in OVERLAPS.items():
        for col in base:
            metric, m = split(col)
            if m == a and metric in MEAN and all(f'{metric}_{x}' in d for x in (b, c_, e)):
                d[f'{metric}_{name}'] = d[col] - d[f'{metric}_{b}'] - d[f'{metric}_{c_}'] + d[f'{metric}_{e}']
    mean_cols = [col for col in d if '_' in col and split(col)[0] in MEAN]
    sum_cols = [col for col in d if '_' in col and split(col)[0] in RATIO] + list(RATIO.values())
    cnt_cols = [col for col in d if '_' in col and split(col)[0] in COUNTS] + ['queries']
    by = d.groupby(['lineage', 'seed'])
    lin = pd.concat([by[mean_cols].mean(), by[sum_cols + cnt_cols].sum()], axis=1).groupby('lineage').mean()
    n = len(lin)
    Wb = np.random.default_rng(20261126).multinomial(n, np.full(n, 1 / n), size=2000).astype(float)
    rows = []
    for col in mean_cols:
        metric, m = split(col)
        v = lin[col]
        ok = v.notna().to_numpy()
        if not ok.any():
            continue
        vv, Wk = (v.to_numpy(), Wb) if ok.all() else (v.to_numpy()[ok], Wb[:, ok])
        lo, hi = np.percentile(Wk @ vv / np.maximum(Wk.sum(1), 1), [2.5, 97.5])
        rows.append(dict(metric=metric, method=m, value=vv.mean(), lo=lo, hi=hi, n_lineages=int(ok.sum()),
                         **{f'seed{sd}': d[d.seed == sd].groupby('lineage')[col].mean().mean() for sd in seeds}))
    for col in [x for x in sum_cols if x not in RATIO.values()]:
        metric, m = split(col)
        den = lin[RATIO[metric]].to_numpy()
        v = lin[col].to_numpy()
        lo, hi = np.percentile((Wb @ v) / np.maximum(Wb @ den, 1e-12), [2.5, 97.5])
        rows.append(dict(metric='novel_pair_recall' if metric == 'novelhits' else 'pair_recall', method=m, value=v.sum() / den.sum(),
                         lo=lo, hi=hi, n_lineages=n))
        if '-' not in m and '&' not in m:              # counts per seed (mean over seeds): pairs recovered and their denominator
            rows.append(dict(metric=f'{metric}_n', method=m, value=v.sum(), n_lineages=n))
            rows.append(dict(metric=f'{RATIO[metric]}_n', method=m, value=den.sum(), n_lineages=n))
    methods = [col[len('proposed_'):] for col in d if col.startswith('proposed_')]
    one = np.ones((1, n))
    for name, (num, den) in RATIO_M.items():
        def ratio(m, W):
            a, b = W @ lin[f'{num}_{m}'].to_numpy(), W @ lin[den if den == 'queries' else f'{den}_{m}'].to_numpy()
            return np.divide(a, b, out=np.full(len(a), np.nan), where=b > 0)
        for a, b in [(m, None) for m in methods] + [(a, b) for a, b in contrasts if a in methods and b in methods]:
            f = lambda W: ratio(a, W) - (ratio(b, W) if b else 0)
            value = f(one)[0]
            if np.isnan(value):                        # denominator 0: no proposed unseen pair (copy, M0)
                continue
            lo, hi = np.percentile(f(Wb), [2.5, 97.5])
            rows.append(dict(metric=name, method=a if b is None else f'{a}-{b}', value=value, lo=lo, hi=hi, n_lineages=n))
    return pd.DataFrame(rows)


def pair_counts(t):
    """Per seed (raw sums over the held-out formulas, not averaged): documented unseen pairs, recovered, proposed and proposed unseen."""
    rows = []
    for sd, g in t.groupby('seed'):
        for m in [col[len('proposed_'):] for col in t if col.startswith('proposed_')]:
            rows.append(dict(seed=sd, method=m, queries=len(g), documented_unseen_pairs=int(g.novel_pairs.sum()),
                             recovered_unseen_pairs=int(g[f'novelhits_{m}'].sum()), proposed_pairs=int(g[f'proposed_{m}'].sum()),
                             proposed_unseen_pairs=int(g[f'propunseen_{m}'].sum()), queries_with_proposed_unseen=int(g[f'anyunseen_{m}'].sum())))
    return pd.DataFrame(rows)


def populations(out):
    """Denominators per seed: CV (five folds) and test lineages, whichever are complete in out/_work."""
    rows = []
    for run_, folds in (('cv', [str(k) for k in range(5)]), ('test', ['test'])):
        for sd in SEEDS:
            if not all((out / '_work' / f's{sd}_f{k}' / 'done.json').exists() for k in folds):
                continue
            t, paths = load(out, folds, (sd,))
            meta = [json.loads((p / 'done.json').read_text()) for p in paths]
            q = {'held-out formulas (formulas of the held-out lineages)': sum(m['held_split_formulas'] for m in meta),
                 'evaluated (non-empty in-vocabulary query)': len(t),
                 'AUC defined (>= 1 documented candidate herb)': int(t.auc_neighbour.notna().sum()),
                 'fully dosed evaluated (full_wjac)': int(t.fully_dosed.sum()),
                 'dose metrics (fully dosed, >= 1 documented candidate herb)': int(t.dose_mae_uniform.notna().sum()),
                 'full_wjac of M7 and copy both defined (fully dosed copy exists)':
                     int((t.full_wjac_copy.notna() & t.full_wjac_M7.notna()).sum()) if 'full_wjac_M7' in t else np.nan}
            rows += [dict(run=run_, seed=sd, quantity=k, value=v) for k, v in q.items()]
    return pd.DataFrame(rows)


def report(test=False):
    t, paths = load(OUT, ['test'] if test else [str(k) for k in range(5)])
    res = summarize(t)
    res['split'] = SPLIT
    prefix = 'test_' if test else ''
    res.to_csv(OUT / f'{prefix}summary.tsv', sep='\t', index=False, float_format='%.8f')
    pd.DataFrame([json.loads((p / 'done.json').read_text()) for p in paths]).to_csv(OUT / f'{prefix}fold_metrics.tsv', sep='\t', index=False)
    pair_counts(t).to_csv(OUT / f'{prefix}pair_counts.tsv', sep='\t', index=False)
    populations(OUT).to_csv(OUT / 'populations.tsv', sep='\t', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--fold', choices=['0', '1', '2', '3', '4', 'test'])
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()
    if args.seed is None:
        report(args.test)
    elif args.fold is None:
        parser.error('--seed requires --fold')
    else:
        run(args.seed, 'test' if args.fold == 'test' else int(args.fold))
