#!/usr/bin/env python3
"""KTKP rule study, step 3: binary classification of (formula F, indication e) pairs with naive raw-level features,
then post hoc interpretation (group drops by retraining, SHAP, LR coefficients, surrogate tree, stability, dose threshold).

Imports analysis_static.py: the load/match prefix (data tables, L1-L3 matching, analysis universe), the step-2 block (labels Y,
vocabulary, union counts C, dose shares Wd, Jaccard J, scores_for = (i) frequency and (iv) neighbour context),
and its bootstrap / histogram-metric helpers. One definition, shared with analysis.py; G below is that module's namespace.
Deliberate difference to step 2: the vocabulary is the indications with >= 5 TRAIN formulas (no test counts).

Stages (each writes to results/step3/_work, `report` turns them into TSV/PNG/README numbers):
  python step3_models.py final --model B --set b          # train on all train families, score test once
  python step3_models.py cv --model B --set b --seed 0    # 5-fold group CV inside train for one seed
  python step3_models.py report
No network, no LLM. Device: STEP3_DEVICE=gpu runs LightGBM (OpenCL learner) and CatBoost on the card in CUDA_VISIBLE_DEVICES; host threads STEP3_THREADS. Results can depend on both.
"""
import os, sys, io, re, json, time, itertools, collections, argparse, pickle, warnings
ENV_READ = {k: os.environ.get(k) for k in ('STEP3_THREADS', 'STEP3_DEVICE', 'STEP3_OUT', 'STEP3_SLOT_ORDER', 'KTKP_STRUCT', 'CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER')}
THREADS = int(os.environ.get('STEP3_THREADS', 4))            # host threads (data prep, logistic regression, prediction, SHAP)
DEVICE = os.environ.get('STEP3_DEVICE', 'cpu')               # 'gpu': LightGBM OpenCL GPU learner + CatBoost GPU on the card visible as CUDA device 0
os.environ.setdefault('KTKP_SPLIT', 'lineage')              # lineage split (lineage_split.py); KTKP_SPLIT=lineage09 / family / size3rule select the sensitivity splits
os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')    # CUDA indices = nvidia-smi indices (step3_run.sh sets CUDA_VISIBLE_DEVICES to an A100)
CONFIG = dict(device=DEVICE, host_threads=THREADS, cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES', ''),
              cuda_device_order=os.environ['CUDA_DEVICE_ORDER'], logistic_regression='CPU',
              lightgbm='OpenCL gpu learner (device_type=gpu)' if DEVICE == 'gpu' else 'CPU', catboost='GPU' if DEVICE == 'gpu' else 'CPU')
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = str(THREADS)
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata, spearmanr
import lightgbm as lgb
from catboost import CatBoostClassifier, Pool
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
S3 = f'{HERE}/results/' + os.environ.get('STEP3_OUT', 'step3')
WORK = f'{S3}/_work'
os.makedirs(WORK, exist_ok=True)
SEED = 20261119
NSLOT, MINSUP, NNEG_A = 10, 5, 100
GROUPS = ['slot', 'agg', 'indic', 'formula', 'meta', 'context', 'pair', 'efficacy', 'herb', 'dose', 'shape', 'chem_rate', 'chem_knn', 'chem_sum', 'chem_disjoint']
t00 = time.time()


def log(*a):
    print(f'[{time.time()-t00:6.0f}s]', *a, flush=True)


# ====================================================================== static data (analysis_static.py)
import analysis_static
G = vars(analysis_static)                        # the static data of the study; s3.G['name'] is read by other scripts
ENV_READ.update(analysis_static.ENV_READ)        # every environment variable read at import; a provenance stamp records it
AF, nF, nV, nH, V = G['AF'], G['nF'], G['nV'], G['nH'], G['V']
Y, Yf, X, Wd, fd, C, Cd, herb, dis = G['Y'], G['Yf'], G['X'], G['Wd'], G['fd'], G['C'], G['Cd'], G['herb'], G['dis']
fam_id, nFam, scores_for, boot_w, bin_values, hist_metrics = G['fam_id'], G['nFam'], G['scores_for'], G['boot_w'], G['bin_values'], G['hist_metrics']
herbs_of, ind_pos, A3d, B3 = G['herbs_of'], G['ind_pos'], G['A3d'], G['B3']
KNN = G['KNN']                                   # neighbours of the herb-set vote (analysis.py); the compound-set vote uses the same K
spl = AF.split.values
assert (herb.medCd.values[:-1] < herb.medCd.values[1:]).all(), 'herb index must follow herb code order (slot tie-break)'
log(f'config {CONFIG}')
log(f'static: formulas {nF} families {nFam} vocab {nV} (train>=5) fully dosed {int(fd.sum())} train {(spl=="train").sum()} test {(spl=="test").sum()}')

# ---------------------------------------------------------------- formula / indication / herb raw fields
NMONO = herb.n_mono_ind.values.astype(np.float32)
FORMS = ['tang', 'hwan', 'san', 'go', 'eum', 'dan', 'other']
_fm = {'탕': 0, '환': 1, '산': 2, '고': 3, '음': 4, '단': 5}
FORM = np.array([_fm.get(b[-1:], 6) for b in AF.base_name.values])
NH = np.array([len(set(herbs_of[p])) for p in AF.preCd], np.float32)
YEAR = AF.earliest_year.values.astype(np.float32)
KOREAN = (AF.book_class.values == 'Korean').astype(np.float32)
FD = fd.astype(np.float32)
IS_COMP = G['is_comp'][V].astype(np.float32)
NAMELEN = np.array([len(G['dcore'][d]) for d in V], np.float32)
WEST = (dis.west.values != '')[V].astype(np.float32)
TEMP_N, TASTE_N, MER_N = ['cold', 'cool', 'neutral', 'warm', 'hot'], ['xin', 'gan', 'suan', 'ku', 'xian', 'dan', 'se'], \
    ['gan', 'fei', 'pi', 'wei', 'shen', 'xin', 'dachang', 'pangguang', 'dan', 'xiaochang', 'xinbao', 'sanjiao']
import ktkp_parse


def herb_props():
    return np.array([ktkp_parse.props_row(t, a) for t, a in zip(herb.tmprmnt.values, herb.actPart.values)], np.float32)


HF = herb_props()
_bk = AF.primary_book_name.values
_trb = pd.Series(_bk[spl == 'train']).value_counts()
TOP_BOOKS = list(_trb.index[:10])                       # primary books with the most train formulas; the rest = 'other'
BOOK = np.array([TOP_BOOKS.index(b) if b in TOP_BOOKS else len(TOP_BOOKS) for b in _bk])
BIG3 = list(pd.Series(_bk).value_counts().index[:3])    # three biggest books of the analysis set (strata for reporting)
HF_NAMES = [f'temp_{n}' for n in TEMP_N] + [f'taste_{n}' for n in TASTE_N] + [f'mer_{n}' for n in MER_N]

# ---------------------------------------------------------------- reference-independent pair tables (no labels, no train stats)
# slot order (added after review, round 1): STEP3_SLOT_ORDER=freq orders the herb slots by herb frequency (number of formulas containing the herb) instead of dose share
SLOT_ORDER = os.environ.get('STEP3_SLOT_ORDER', 'dose')
POPH = np.asarray(X.sum(0)).ravel()


def build_pair_tables():
    B1 = A3d[[ind_pos[d] for d in V], :, 0].T          # herb x vocab, L1
    B3b = B3 > 0
    CNT1 = np.asarray(X @ B1.astype(np.float32), np.float32)
    CNT3 = C.astype(np.float32)
    DSUM = Cd.astype(np.float32)
    NMIN = np.full((nF, nV), np.nan, np.float32); NMAX = NMIN.copy(); DMAX = NMIN.copy(); DMIN = NMIN.copy()
    HAS1 = np.zeros((nF, NSLOT, nV), np.uint8); HAS3 = HAS1.copy()
    SLOT_H = np.full((nF, NSLOT), -1, np.int32); SLOT_SH = np.full((nF, NSLOT), np.nan, np.float32)
    keys = []
    for i in range(nF):
        hs = X[i].indices                                    # sorted herb indices
        k = len(hs)
        s3, s1 = B3b[hs], B1[hs]
        any3 = s3.any(0)
        nm = NMONO[hs][:, None]
        NMAX[i] = np.where(any3, np.where(s3, nm, -1).max(0), np.nan)
        NMIN[i] = np.where(any3, np.where(s3, nm, 1e9).min(0), np.nan)
        if fd[i]:
            sh = Wd[i].toarray().ravel()[hs].astype(np.float32)
            DMAX[i] = np.where(any3, (s3 * sh[:, None]).max(0), np.nan)
            DMIN[i] = np.where(any3, np.where(s3, sh[:, None], 9).min(0), np.nan)
            o = (np.lexsort((hs, -POPH[hs])) if SLOT_ORDER == 'freq' else np.lexsort((hs, -sh)))[:NSLOT]      # dose share descending (default) or herb frequency descending (dose-blind ordering, added after review, round 1); ties by herb code
            SLOT_H[i, :len(o)] = hs[o]; SLOT_SH[i, :len(o)] = sh[o]
            HAS1[i, :len(o)] = s1[o]; HAS3[i, :len(o)] = s3[o]
        a, b = np.triu_indices(k, 1)
        keys.append(hs[a].astype(np.int64) * nH + hs[b])
    return dict(CNT1=CNT1, CNT3=CNT3, DSUM=DSUM, NMIN=NMIN, NMAX=NMAX, DMAX=DMAX, DMIN=DMIN, HAS1=HAS1, HAS3=HAS3,
                SLOT_H=SLOT_H, SLOT_SH=SLOT_SH, KEYS=keys)


PT = build_pair_tables()
log('pair tables built')

# herb efficacy terms
_he = pd.read_csv(f'{G["T"]}/herb_eft.tsv', sep='\t', dtype=str, keep_default_na=False)
_he = _he[_he.medCd.isin(G['herb_idx'])]
_ec = {c: i for i, c in enumerate(sorted(set(_he.eftCd)))}
EFT = sp.csr_matrix((np.ones(len(_he), np.float32), (_he.medCd.map(G['herb_idx']).values, _he.eftCd.map(_ec).values)), shape=(nH, len(_ec)))
EFT.data[:] = 1
ZEF = ((X @ EFT) > 0).astype(np.float32).tocsr()          # formula x efficacy term
ZEF.sort_indices()
log(f'efficacy terms {len(_ec)}; formulas with >=1 term {(np.diff(ZEF.indptr)>0).sum()}')

# chemical composition (source C): KTKP herb-compound links (chem_features.py); profiles and summaries carry no labels
import chem_features
CH = chem_features.herb_level(herb.medCd.values, G['T'])
ZC = chem_features.profiles(X, CH); ZC.sort_indices()        # formula x compound incidence (union of the herbs' compounds)
ZCW = chem_features.profiles(X, CH, Wd); ZCW.sort_indices()  # formula x compound: summed dose shares of the herbs listing it
CHEM_SUM, CHEM_SUM_NAMES = chem_features.formula_level(X, CH, Wd)
_zn = np.sqrt(np.asarray(ZC.sum(1)).ravel())
ZCN = (sp.diags(1 / np.where(_zn > 0, _zn, 1)) @ ZC).tocsr()   # unit rows: ZCN @ ZCN.T = cosine (Ochiai) similarity of compound sets
log(f'compounds {ZC.shape[1]}; herbs with compounds {int(CH["has"].sum())}; formulas with >=1 compound {int((np.diff(ZC.indptr) > 0).sum())}')
# structure source S (KTKP_STRUCT=1, added 2026-11-22 night; unset = off, nothing below is computed): the same objects with the
# herbs' Morgan fingerprint bits as items (struct_bits.py, chem_features.herb_level(items=...)); label statistics in label_stats
STRUCT = os.environ.get('KTKP_STRUCT') == '1'
if STRUCT:
    SH = chem_features.herb_level(herb.medCd.values, G['T'], items=f'{HERE}/results/structure_bits/herb_bits.tsv.gz')
    ZS = chem_features.profiles(X, SH); ZS.sort_indices()
    ZSW = chem_features.profiles(X, SH, Wd); ZSW.sort_indices()
    STRUCT_SUM, STRUCT_SUM_NAMES = chem_features.formula_level(X, SH, Wd, prefix='struct_')
    _zn = np.sqrt(np.asarray(ZS.sum(1)).ravel())
    ZSN = (sp.diags(1 / np.where(_zn > 0, _zn, 1)) @ ZS).tocsr()
    log(f'structure bits {ZS.shape[1]}; herbs with bits {int(SH["has"].sum())}; formulas with >=1 bit {int((np.diff(ZS.indptr) > 0).sum())}')


# ====================================================================== label statistics from a reference set (LFO = leave own family out)
def pair_stats(Pm, Ti):
    """Rate of e among reference formulas (other families) containing both herbs of a pair, min support 5; max / mean over F's pairs."""
    P = np.where(Pm)[0]
    kp = np.concatenate([PT['KEYS'][i] for i in P]); rp = np.repeat(np.arange(len(P)), [len(PT['KEYS'][i]) for i in P])
    uq, inv, cnt = np.unique(kp, return_inverse=True, return_counts=True)
    keep = cnt >= MINSUP
    newid = np.cumsum(keep) - 1
    m = keep[inv]
    uq = uq[keep]
    Q = sp.csr_matrix((np.ones(m.sum(), np.float32), (rp[m], newid[inv[m]])), shape=(len(P), len(uq)))
    Q.sort_indices()
    sup = np.asarray(Q.sum(0)).ravel()
    TS = np.asarray(Q.T.tocsr() @ Yf[P], np.float32)                 # pair x vocab
    fam_mem = collections.defaultdict(list)
    for loc, i in enumerate(P):
        fam_mem[fam_id[i]].append(loc)
    pmax = np.full((len(Ti), nV), np.nan, np.float32); pmean = pmax.copy()
    for r, t in enumerate(Ti):
        kt = PT['KEYS'][t]
        if len(kt) == 0:
            continue
        pos = np.searchsorted(uq, kt); pos[pos >= len(uq)] = 0
        pids = pos[uq[pos] == kt]
        if len(pids) == 0:
            continue
        s = sup[pids].copy(); S = TS[pids].copy()
        for g in fam_mem.get(fam_id[t], ()):
            gp = Q.indices[Q.indptr[g]:Q.indptr[g + 1]]
            _, ia, _ib = np.intersect1d(pids, gp, assume_unique=True, return_indices=True)
            if len(ia):
                S[ia] -= Yf[P[g]]; s[ia] -= 1
        ok = s >= MINSUP
        if ok.any():
            rate = S[ok] / s[ok][:, None]
            pmax[r] = rate.max(0); pmean[r] = rate.mean(0)
    return pmax, pmean


def rate_stats(Pm, Ti, Z, laplace, minsup=0, W=None):
    """P(e | formula has item k) on the reference set, leave-own-family-out, max / mean over F's items.
    laplace: (joint+1)/(n+2) (efficacy terms); else plain joint/n over items with n >= minsup (herb profile, compounds).
    W (formula x item weights, e.g. dose shares): also returns the W-weighted mean over the same items (NaN if the weights sum to 0)."""
    P = np.where(Pm)[0]
    Zp = Z[P]
    nk = np.asarray(Zp.sum(0)).ravel()
    joint = np.asarray(Zp.T.tocsr() @ Yf[P], np.float32)             # item x vocab
    fam_mem = collections.defaultdict(list)
    for i in P:
        fam_mem[fam_id[i]].append(i)
    emax = np.full((len(Ti), nV), np.nan, np.float32); emean = emax.copy(); ewmean = emax.copy()
    for r, t in enumerate(Ti):
        ks = Z.indices[Z.indptr[t]:Z.indptr[t + 1]]
        if len(ks) == 0:
            continue
        n = nk[ks].copy(); J = joint[ks].copy()
        for g in fam_mem.get(fam_id[t], ()):
            kg = Z.indices[Z.indptr[g]:Z.indptr[g + 1]]
            _, ia, _ib = np.intersect1d(ks, kg, assume_unique=True, return_indices=True)
            if len(ia):
                J[ia] -= Yf[g]; n[ia] -= 1
        if laplace:
            rate = (J + 1.0) / (n + 2.0)[:, None]
        else:
            ok = n >= minsup
            if not ok.any():
                continue
            rate = J[ok] / n[ok][:, None]
        emax[r] = rate.max(0); emean[r] = rate.mean(0)
        if W is not None:
            w = np.asarray(W[t, ks].todense()).ravel()
            w = w if laplace else w[ok]
            if w.sum() > 0:
                ewmean[r] = (w[:, None] * rate).sum(0) / w.sum()     # column-wise sum: does not depend on the number of columns (BLAS would)
    return (emax, emean) if W is None else (emax, emean, ewmean)


XH = X.copy().tocsr(); XH.sort_indices(); XH.data[:] = 1               # formula x herb incidence for the herb profile


def chem_knn(Ti, Pm, disjoint=False, Z=None, ZN=None):
    """Compound-set neighbour vote: fraction of the KNN reference formulas with the most similar compound sets (cosine) that have
    each indication, with the exclusions of the herb-set neighbour vote (analysis.scores_for: own family, herb-set Jaccard >= 0.9,
    similarity <= 0; ties at the K-th place broken by argpartition). NaN for targets without compounds; 0 without a neighbour.
    disjoint: only reference formulas sharing no herb with the target (added after the first CV results, development only: does
    compound similarity carry indication information through different herbs?). Z, ZN: other formula x item incidence and its
    unit rows (source S: fingerprint bits); default the compounds."""
    Z, ZN = (ZC, ZCN) if Z is None else (Z, ZN)
    P = np.flatnonzero(Pm & (np.diff(Z.indptr) > 0))
    RT, YP, J = ZN[P].T.tocsr(), Yf[P].astype(np.float32), G['J']
    out = np.full((len(Ti), nV), np.nan, np.float32)
    for a in range(0, len(Ti), 256):
        tc = Ti[a:a + 256]
        S = np.asarray((ZN[tc] @ RT).todense())
        S[(fam_id[P][None, :] == fam_id[tc][:, None]) | ((J[np.ix_(tc, P)] > 0) if disjoint else (J[np.ix_(tc, P)] >= 0.9)) | (S <= 0)] = -1
        idx = np.argpartition(-S, KNN - 1, axis=1)[:, :KNN]
        ok = np.take_along_axis(S, idx, 1) > 0
        vote = (ok[:, :, None] * YP[idx]).sum(1) / np.maximum(ok.sum(1), 1)[:, None]
        vote[np.diff(Z.indptr)[tc] == 0] = np.nan
        out[a:a + 256] = vote
    return out


def label_stats(Pm, Tm):
    """All corpus statistics from reference formulas Pm only; targets Tm (members of Pm are scored leave-own-family-out)."""
    t = time.time()
    Ti, nnb, S = scores_for(Tm, Pm)
    pmax, pmean = pair_stats(Pm, Ti)
    emax, emean = rate_stats(Pm, Ti, ZEF, True)
    hmax, hmean, hwmean = rate_stats(Pm, Ti, XH, False, MINSUP, Wd)
    cmax, cmean, cwmean = rate_stats(Pm, Ti, ZC, False, MINSUP, ZCW)
    cknn = chem_knn(Ti, Pm)
    cknn_dj = chem_knn(Ti, Pm, disjoint=True)
    struct = ()
    if STRUCT:
        smax, smean, swmean = rate_stats(Pm, Ti, ZS, False, MINSUP, ZSW)
        struct = (('smax', smax), ('smean', smean), ('swmean', swmean), ('sknn', chem_knn(Ti, Pm, Z=ZS, ZN=ZSN)))
    st = {}
    for k, a in (('freq', S['i_freq']), ('freqr', S['i_freq'] / max(int(Pm.sum()), 1)), ('ctx', S['iv_context']), ('pmax', pmax), ('pmean', pmean),
                 ('emax', emax), ('emean', emean), ('hmax', hmax), ('hmean', hmean), ('hwmean', hwmean),
                 ('cmax', cmax), ('cmean', cmean), ('cwmean', cwmean), ('cknn', cknn), ('cknn_dj', cknn_dj), *struct):
        full = np.full((nF, nV), np.nan, np.float32); full[Ti] = a; st[k] = full
    st['pop'] = np.asarray(X[np.where(Pm)[0]].sum(0)).ravel().astype(np.float32)
    log(f'  label stats: reference {int(Pm.sum())} targets {len(Ti)} ({time.time()-t:.0f}s)')
    return st


def label_stats_oof(Pm, Em, seed, k=5):
    """Statistics for evaluation rows come from all reference formulas Pm. Statistics for the TRAINING rows (members of Pm) come from
    out-of-fold references: Pm is split into k family groups and the rows of group j use the other k-1 groups. (A leave-one-out
    statistic leaks the label: within one indication, rows whose own family has it show a frequency lowered by exactly that count,
    which a GBM learns; found in the first development run, the indication-field group then hurt on held-out folds.)"""
    st = label_stats(Pm, Em)
    fams = np.unique(fam_id[np.where(Pm)[0]])
    perm = np.random.default_rng(SEED + 31 * seed + 3).permutation(fams)
    inner = np.full(nF, -1)
    fo = {f: j % k for j, f in enumerate(perm)}
    inner[Pm] = np.array([fo[f] for f in fam_id[Pm]])
    for j in range(k):
        tj = Pm & (inner == j)
        sj = label_stats(Pm & (inner != j), tj)
        for key in ('freq', 'freqr', 'ctx', 'pmax', 'pmean', 'emax', 'emean', 'hmax', 'hmean', 'hwmean', 'cmax', 'cmean', 'cwmean', 'cknn', 'cknn_dj',
                    *(('smax', 'smean', 'swmean', 'sknn') if STRUCT else ())):
            st[key][tj] = sj[key][tj]
    return st


from scipy.stats import hypergeom


def hyper_scores(Pm, ii, vv):
    """Enrichment baseline (HEPM-style): k = F's herbs with e (L3), n = F's herbs, K = herbs used in reference formulas whose monograph has e,
    N = herbs used in reference formulas. Score = -log10 P(X >= k), X hypergeometric."""
    used = np.asarray(X[np.where(Pm)[0]].sum(0)).ravel() > 0
    N = int(used.sum())
    K = (B3[used] > 0).sum(0)
    k = PT['CNT3'][ii, vv].astype(int); n = NH[ii].astype(int)
    return np.clip(np.nan_to_num(-hypergeom.logsf(k - 1, N, K[vv], np.minimum(n, N)) / np.log(10), posinf=300.0), 0, 300).astype(np.float32)   # clipped at 300 (p underflow)


BASES = ('freq', 'ctx', 'hepm_like')   # hepm_like = HEPM-inspired hypergeometric enrichment baseline (no knowledge graph, no monarch/minister selection)


# ====================================================================== rows and feature matrix
MVOC = (B3 > 0).any(0)           # indication matched (L3) by some herb's monograph = monograph vocabulary


def sampled(vmask, tag):
    """all positives + up to 100 uniformly drawn negatives per formula from the vocabulary subset vmask;
    negative weight = (#negatives) / (#sampled) so weighted pooled metrics are on the full-candidate scale."""
    rng = np.random.default_rng(SEED + 101)
    ia, va, wa = [], [], []
    for i in range(nF):
        pos = np.where(Y[i] & vmask)[0]; neg = np.where(~Y[i] & vmask)[0]
        sm = rng.choice(neg, min(NNEG_A, len(neg)), replace=False)
        ia += [np.full(len(pos), i), np.full(len(sm), i)]; va += [pos, sm]
        wa += [np.ones(len(pos)), np.full(len(sm), len(neg) / max(len(sm), 1))]
    ia, va, wa = np.concatenate(ia).astype(np.int32), np.concatenate(va).astype(np.int32), np.concatenate(wa).astype(np.float32)
    return dict(ii=ia, vv=va, y=Y[ia, va], w=wa)


def candidate_rows():
    """(b): e in U(F) (L3 union count >= 1) - all pairs. (c): e in the monograph vocabulary (matched by ANY herb), sampled negatives.
    (a): the full train vocabulary, sampled negatives."""
    ib, vb = np.nonzero(C >= 1)
    rb = dict(ii=ib.astype(np.int32), vv=vb.astype(np.int32), y=Y[ib, vb], w=np.ones(len(ib), np.float32))
    return dict(b=rb, c=sampled(MVOC, 'c'), a=sampled(np.ones(nV, bool), 'a'))


ROWS = candidate_rows()
log('rows ' + '; '.join(f'({k}) {len(r["ii"])} pos {int(r["y"].sum())}' for k, r in ROWS.items()) + f'; monograph vocabulary {int(MVOC.sum())} of {nV}')
COUNT_LIKE = ('ind_freq', 'f_n_herbs', 'agg_n_herbs', 'agg_nmono', '_pop', '_n_mono')


def assemble(ii, vv, st, slots):
    """Columns (name, group, array). Sources of outer_cv.py: baseline = indic, formula, shape (dose shares of the dose-ordered
    slots); T = slot, agg, dose, efficacy; E = context, pair, herb (incl. slot herb popularity); C = chem_rate, chem_knn, chem_sum;
    S = struct_rate, struct_knn, struct_sum (only with KTKP_STRUCT=1).
    meta (source book, earliest year, dosage form from the name; split from 'formula' on 2026-11-22) is used by no outer_cv.py arm."""
    cols = []
    add = lambda n, g, a: cols.append((n, g, np.asarray(a, np.float32)))
    add('ind_freq', 'indic', st['freqr'][ii, vv] * 1000); add('ind_is_compound', 'indic', IS_COMP[vv])  # ind_freq: per 1000 reference formulas
    add('ind_name_len', 'indic', NAMELEN[vv]); add('ind_has_west', 'indic', WEST[vv])
    add('f_n_herbs', 'formula', NH[ii]); add('f_earliest_year', 'meta', YEAR[ii]); add('f_korean_book', 'meta', KOREAN[ii])
    for k, nm in enumerate(FORMS):
        add(f'f_form_{nm}', 'meta', FORM[ii] == k)
    add('f_fully_dosed', 'formula', FD[ii])
    for k in range(len(TOP_BOOKS) + 1):
        add(f'f_book_{k}', 'meta', BOOK[ii] == k)       # source control: primary book one-hot (0..9 = top-10 books by train count, 10 = other)
    add('agg_n_herbs_with_e_L1', 'agg', PT['CNT1'][ii, vv]); add('agg_n_herbs_with_e_L3', 'agg', PT['CNT3'][ii, vv])
    add('agg_nmono_min_with_e', 'agg', PT['NMIN'][ii, vv]); add('agg_nmono_max_with_e', 'agg', PT['NMAX'][ii, vv])
    add('dose_sum_with_e', 'dose', PT['DSUM'][ii, vv]); add('dose_max_with_e', 'dose', PT['DMAX'][ii, vv])
    add('dose_min_with_e', 'dose', PT['DMIN'][ii, vv])
    add('ctx_knn20', 'context', st['ctx'][ii, vv])
    add('pair_rate_max', 'pair', st['pmax'][ii, vv]); add('pair_rate_mean', 'pair', st['pmean'][ii, vv])
    add('eft_path_max', 'efficacy', st['emax'][ii, vv]); add('eft_path_mean', 'efficacy', st['emean'][ii, vv])
    add('herb_rate_dose', 'herb', st['hwmean'][ii, vv])                 # dose-weighted mean of the same herb rates
    add('chem_rate_max', 'chem_rate', st['cmax'][ii, vv]); add('chem_rate_mean', 'chem_rate', st['cmean'][ii, vv])   # P(e | compound), compounds in >= 5 references
    add('chem_rate_dose', 'chem_rate', st['cwmean'][ii, vv])            # weighted by the summed dose shares of the herbs listing each compound
    add('chem_knn20', 'chem_knn', st['cknn'][ii, vv])
    add('chem_knn20_herb_disjoint', 'chem_disjoint', st['cknn_dj'][ii, vv])   # development-only representation
    for j, nm in enumerate(CHEM_SUM_NAMES):
        add(nm, 'chem_sum', CHEM_SUM[ii, j])
    if STRUCT:            # source S: the C columns with fingerprint bits as items (KTKP_STRUCT=1)
        add('struct_rate_max', 'struct_rate', st['smax'][ii, vv]); add('struct_rate_mean', 'struct_rate', st['smean'][ii, vv])
        add('struct_rate_dose', 'struct_rate', st['swmean'][ii, vv])
        add('struct_knn20', 'struct_knn', st['sknn'][ii, vv])
        for j, nm in enumerate(STRUCT_SUM_NAMES):
            add(nm, 'struct_sum', STRUCT_SUM[ii, j])
    add('herb_rate_max', 'herb', st['hmax'][ii, vv]); add('herb_rate_mean', 'herb', st['hmean'][ii, vv])    # P(e | formula contains herb h), counted over train formulas outside the row's own lineage group (OOF; evaluation rows use all train formulas), min support 5
    if slots:
        H, SH = PT['SLOT_H'][ii], PT['SLOT_SH'][ii]
        for k in range(NSLOT):
            p = f's{k+1}_'
            hk = H[:, k]; ok = hk >= 0; hc = np.where(ok, hk, 0)
            add(p + 'has_e_L1', 'slot', PT['HAS1'][ii, k, vv]); add(p + 'has_e_L3', 'slot', PT['HAS3'][ii, k, vv])
            add(p + 'dose_share', 'shape', SH[:, k])
            add(p + 'n_mono_ind', 'slot', np.where(ok, NMONO[hc], np.nan))
            add(p + 'herb_pop', 'herb', np.where(ok, st['pop'][hc], np.nan))
            hf = np.where(ok[:, None], HF[hc], np.nan)
            for j, nm in enumerate(HF_NAMES):
                add(p + nm, 'slot', hf[:, j])
    names = [c[0] for c in cols]
    return np.column_stack([c[2] for c in cols]), names, [c[1] for c in cols]


# ====================================================================== evaluation (pooled ROC/PR, per-formula AUC, family bootstrap)
def formula_auc(score, y, f):
    df = pd.DataFrame({'f': f, 's': score, 'y': y})
    df['r'] = df.groupby('f').s.rank(method='average')
    g = df.groupby('f')
    npos, n = g.y.sum(), g.y.size()
    sr = df[df.y].groupby('f').r.sum().reindex(npos.index).fillna(0)
    nneg = n - npos
    auc = (sr - npos * (npos + 1) / 2) / (npos * nneg)
    return auc.where((npos > 0) & (nneg > 0))


def exact_boot(score, y, w, famloc, nfl, W, chunk=250):
    """Exact bootstrap draws (no score binning; ties handled as in sklearn: threshold groups for AP, half credit for ROC) of the weighted pooled
    ROC-AUC and average precision under family resampling (W: B x nfl multinomial counts). For each positive i and family f the weighted number of
    negatives / positives of f with score >= (and > ) the score of i is tabulated once (nfl x n_pos); a draw is then a matrix product, so a draw costs
    O(nfl x n_pos) instead of O(n_rows). AP = sum_i w_i P(t_i) / sum_i w_i with P(t) the precision of the weighted draw at the threshold t = score of i.
    (audit: a 4096-bin histogram approximation, used by the earlier analysis, was pessimistic in the top bins and its CIs could exclude the point estimate.)"""
    y = np.asarray(y, bool); w = np.asarray(w, np.float64)
    pos, neg = np.where(y)[0], np.where(~y)[0]
    xs, wp, fpos = score[pos], w[pos], famloc[pos]

    def counts(idx, gt):
        order = idx[np.lexsort((score[idx], famloc[idx]))]
        fo, so, wo = famloc[order], score[order], w[order]
        cut = np.searchsorted(fo, np.arange(nfl + 1))
        ge = np.zeros((nfl, len(xs))); gtm = np.zeros((nfl, len(xs))) if gt else None
        for f in range(nfl):
            a, b = cut[f], cut[f + 1]
            if a == b:
                continue
            cum = np.concatenate([[0.0], np.cumsum(wo[a:b])])
            ge[f] = cum[-1] - cum[np.searchsorted(so[a:b], xs, 'left')]
            if gt:
                gtm[f] = cum[-1] - cum[np.searchsorted(so[a:b], xs, 'right')]
        return ge, gtm

    nge, ngt = counts(neg, True)
    pge, _ = counts(pos, False)
    negtot = np.bincount(famloc[neg], weights=w[neg], minlength=nfl)
    roc, ap = np.empty(len(W)), np.empty(len(W))
    for a in range(0, len(W), chunk):
        Wc = W[a:a + chunk].astype(np.float64)
        rw = Wc[:, fpos] * wp
        cn, cg, cp = Wc @ nge, Wc @ ngt, Wc @ pge
        nt, sw = Wc @ negtot, rw.sum(1)
        roc[a:a + chunk] = (rw * (nt[:, None] - cn + 0.5 * (cn - cg))).sum(1) / (sw * nt)
        den = cp + cn
        ap[a:a + chunk] = (rw * np.divide(cp, den, out=np.zeros_like(cp), where=den > 0)).sum(1) / sw
    return roc, ap


def evaluate(score, ii, y, w, W=None):
    """Point estimates (exact; weighted for set (a)) and, with W (B x n_families multinomial weights), family-bootstrap draws (exact, see exact_boot).
    mf = mean over families of the mean per-formula AUC (as step 2)."""
    fu, famloc = np.unique(fam_id[ii], return_inverse=True)
    nfl = len(fu)
    fa = formula_auc(score, y, ii)
    fam_of_f = pd.Series(fam_id[fa.index.values], index=fa.index)
    fam_loc_of_f = np.searchsorted(fu, fam_of_f.values)
    ok = fa.notna().values
    fs = np.bincount(fam_loc_of_f[ok], weights=fa.values[ok], minlength=nfl); fc = np.bincount(fam_loc_of_f[ok], minlength=nfl).astype(float)
    fv = fc > 0
    fmean = np.where(fv, fs / np.maximum(fc, 1), 0.0)
    out = dict(roc=roc_auc_score(y, score, sample_weight=w), ap=average_precision_score(y, score, sample_weight=w),
               mf=float(fmean[fv].mean()), n_valid_formulas=int(ok.sum()), n_rows=len(y), n_pos=int(y.sum()))
    if W is not None:
        out['rocB'], out['apB'] = exact_boot(score, y, w, famloc, nfl, W)
        out['mfB'] = (W @ fmean.astype(np.float32)) / (W @ fv.astype(np.float32))
    return out


def ci(a):
    return [float(x) for x in np.percentile(a, [2.5, 97.5])]


def diff(a, b):
    """paired family-bootstrap difference a - b for roc, ap, mf"""
    return {m: dict(d=a[m] - b[m], lo=ci(a[m + 'B'] - b[m + 'B'])[0], hi=ci(a[m + 'B'] - b[m + 'B'])[1]) for m in ('roc', 'ap', 'mf')}


# ====================================================================== learners
LGB_PARAMS = dict(objective='binary', learning_rate=0.1, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8,
                  bagging_freq=1, lambda_l2=5.0, max_bin=255, verbosity=-1, deterministic=True, force_row_wise=True)
NROUND, ES_ROUNDS = 1000, 50


class LRModel:
    """Standardised features (count-like columns log1p first), NaN -> train mean plus a missing-indicator column, L2 logistic regression."""
    def fit(self, Xf, yf, names):
        self.cl = np.array([any(k in n for k in COUNT_LIKE) for n in names])
        Z = self._log(Xf)
        self.mu = np.nanmean(Z, 0); self.sd = np.nanstd(Z, 0); self.sd[~(self.sd > 0)] = 1.0
        self.mu = np.nan_to_num(self.mu)
        self.nanc = np.where(np.isnan(Xf).any(0))[0]
        self.names = list(names) + [names[j] + '__isnan' for j in self.nanc]
        self.clf = LogisticRegression(C=1.0, penalty='l2', solver='lbfgs', max_iter=200, tol=1e-4)
        self.clf.fit(self._tf(Xf), yf)
        self.coef = self.clf.coef_.ravel()
        return self

    def _log(self, Xm):
        Z = Xm.astype(np.float32).copy()
        Z[:, self.cl] = np.log1p(np.clip(Z[:, self.cl], 0, None))
        return Z

    def _tf(self, Xm):
        Z = self._log(Xm)
        M = np.isnan(Z[:, self.nanc])
        Z = (Z - self.mu) / self.sd
        Z[np.isnan(Z)] = 0.0
        return np.hstack([Z, M.astype(np.float32)])

    def predict(self, Xm):
        return self.clf.decision_function(self._tf(Xm))


def fit_model(kind, Xf, yf, Xe, ye, names, seed, extra=None):
    if kind == 'lr':
        return LRModel().fit(Xf, yf, names)
    if kind == 'lgb':
        p = dict(LGB_PARAMS, seed=seed, num_threads=THREADS, **(extra or {}))
        if DEVICE == 'gpu':      # OpenCL learner; one visible card, so platform 0 / device 0
            p.update(device_type='gpu', gpu_platform_id=0, gpu_device_id=0)
            p.pop('force_row_wise', None); p.pop('deterministic', None)
        dtr = lgb.Dataset(Xf, yf, feature_name=names, free_raw_data=False)
        dva = lgb.Dataset(Xe, ye, reference=dtr)
        return lgb.train(p, dtr, NROUND, valid_sets=[dva], callbacks=[lgb.early_stopping(ES_ROUNDS, verbose=False)])
    if kind == 'cb':
        dev = dict(task_type='GPU', devices='0') if DEVICE == 'gpu' else dict(thread_count=THREADS)
        m = CatBoostClassifier(iterations=1000, learning_rate=0.12, depth=6, l2_leaf_reg=3, border_count=128, loss_function='Logloss',
                               random_seed=seed, verbose=0, allow_writing_files=False, early_stopping_rounds=ES_ROUNDS, use_best_model=True, **dev)
        m.fit(Pool(Xf, yf, feature_names=names), eval_set=Pool(Xe, ye, feature_names=names))
        return m
    raise ValueError(kind)


def predict(kind, m, Xm):
    if kind == 'lr':
        return m.predict(Xm)
    if kind == 'lgb':
        return m.predict(Xm, raw_score=True, num_threads=THREADS)
    return m.predict(Xm, prediction_type='RawFormulaVal', thread_count=THREADS)


def shap_values(kind, m, Xm, names):
    if kind == 'lgb':
        s = m.predict(Xm, pred_contrib=True, num_threads=THREADS)
    else:
        s = m.get_feature_importance(Pool(Xm, feature_names=names), type='ShapValues', thread_count=THREADS)
    return s[:, :-1], s[:, -1]


def best_iter(kind, m):
    return int(m.best_iteration) if kind == 'lgb' else int(m.get_best_iteration())


def sign_corr(Xm, S):
    out = np.zeros(Xm.shape[1])
    for j in range(Xm.shape[1]):
        ok = ~np.isnan(Xm[:, j])
        if ok.sum() > 10 and np.nanstd(Xm[ok, j]) > 0 and S[ok, j].std() > 0:
            out[j] = spearmanr(Xm[ok, j], S[ok, j])[0]
    return out


# ====================================================================== one partition: reference P (train side), evaluation E
def inner_es_mask(ii, P_mask, seed, frac=0.15):
    """Early-stopping rows = 15% of the reference FAMILIES (inner group split, train side only)."""
    fams = np.unique(fam_id[np.where(P_mask)[0]])
    rng = np.random.default_rng(SEED + 17 * seed + 5)
    es_f = rng.choice(fams, int(round(frac * len(fams))), replace=False)
    return np.isin(fam_id[ii], es_f)


def constraint_sets(names, variant='M2'):
    """Interaction-constraint sets over the columns `names`; EVERY feature is listed explicitly.
    M2 (strict): one set per herb slot (that slot's features only) and one singleton set per global feature, so the model is a sum of
    per-slot functions plus per-feature functions (nonlinear per herb, additive over herbs, no global feature in two sets). It forbids every
    interaction that is not within one slot, including global x global and global x slot ones (audit F2).
    M2b (variant): each slot set additionally contains the indication-level fields (ind_freq, ind_is_compound).
    M2p (M2 prime, the contrast partner of M3): each slot's set = that slot's features + ALL global features (sets overlap; LightGBM allows a branch
    to use features that lie together in at least one set). A tree path may combine globals with one slot, never two slots, so M3 - M2p is the effect
    of interactions BETWEEN slots (herbs); global x global and global x slot interactions are inside M2p."""
    slots, glob = collections.defaultdict(list), []
    for j, n in enumerate(names):
        if n[0] == 's' and n[1:].split('_', 1)[0].isdigit():
            slots[int(n[1:].split('_', 1)[0])].append(j)
        else:
            glob.append(j)
    ind = [j for j in glob if names[j] in ('ind_freq', 'ind_is_compound')] if variant == 'M2b' else []
    if variant == 'M2p':
        sets = [sorted(v) + glob for _, v in sorted(slots.items())]
    elif variant == 'M2g':                                  # added after review (round 1): each slot alone + ONE set of all globals -> global x global allowed, slot x global forbidden
        sets = [sorted(v) for _, v in sorted(slots.items())] + [glob]
    elif variant == 'M2s':              # added after review (round 1): one set per (slot i, global j) -> slot x ONE global allowed, global x global forbidden
        sets = [sorted(v) + [j] for _, v in sorted(slots.items()) for j in glob]
    elif variant == 'M2nd':                                 # added after review (round 1): M2 that forbids has_e x dose_share inside a slot (two overlapping sets per slot)
        sets = []
        for k_, v in sorted(slots.items()):
            has = [j for j in v if re.match(r's\d+_has_e_L[13]$', names[j])]
            dose = [j for j in v if re.match(r's\d+_dose_share$', names[j])]
            sets += [[j for j in v if j not in dose], [j for j in v if j not in has]]
        sets += [[j] for j in glob]
    else:
        sets = [sorted(v) + ind for _, v in sorted(slots.items())] + [[j] for j in glob if j not in ind]
    assert set().union(*map(set, sets)) == set(range(len(names)))        # every feature is in some set
    if variant == 'M2':
        assert len([j for st_ in sets for j in st_]) == len(names)       # no feature in two sets
    return sets


def check_paths(booster, sets):
    """Count root-to-leaf paths of the trained trees whose split features are not all inside one constraint set (must be 0), and classify the paths:
    mixed_slots (features of two or more herb slots on one path; 0 for M2, M2b and M2p), global_x_global (two or more global features, no slot),
    global_x_slot (a slot feature and a global feature), within_slot (two or more features of one slot, no global), single_feature."""
    sets = [set(x) for x in sets]
    dm = booster.dump_model()
    fn = dm['feature_names']
    slot_of = [int(n[1:].split('_', 1)[0]) if (n[0] == 's' and n[1:].split('_', 1)[0].isdigit()) else 0 for n in fn]
    c = collections.Counter()
    stack = [(t['tree_structure'], frozenset()) for t in dm['tree_info']]
    while stack:
        nd, used = stack.pop()
        if 'leaf_value' in nd:
            c['n_paths'] += 1
            c['n_violating_paths'] += int(not any(used <= st_ for st_ in sets))
            sl = {slot_of[f] for f in used if slot_of[f] > 0}
            ng = sum(slot_of[f] == 0 for f in used)
            if len(used) == 1:
                c['single_feature'] += 1
            elif len(sl) >= 2:
                c['mixed_slots'] += 1
            elif len(sl) == 1 and ng >= 1:
                c['global_x_slot'] += 1
            elif len(sl) == 1:
                c['within_slot'] += 1
            elif ng >= 2:
                c['global_x_global'] += 1
        else:
            u = used | {nd['split_feature']}
            stack += [(nd['left_child'], u), (nd['right_child'], u)]
    return dict(n_trees=len(dm['tree_info']), n_paths=c['n_paths'], n_violating_paths=c['n_violating_paths'], n_paths_mixed_slots=c['mixed_slots'],
                n_paths_global_x_global=c['global_x_global'], n_paths_global_x_slot=c['global_x_slot'], n_paths_within_slot=c['within_slot'],
                n_paths_single_feature=c['single_feature'])


# Ablation variants (column drops). 'no_nbhd_stats' (called 'nostats' earlier, which was misleading) drops the neighbour, pair, efficacy-path and herb-profile label
# statistics but KEEPS the indication-field group including ind_freq (the train label frequency, itself a corpus label statistic) and the formula fields.
VARIANTS = {'full': [], 'noctx': ['context', 'pair'], 'no_nbhd_stats': ['context', 'pair', 'efficacy', 'herb']}
# Comparator for H1 (audit F3): train frequency + indication fields + formula fields ONLY: no herb-indication feature, no herb-profile feature, no slot, aggregate or dose column and no
# label statistic computed from herbs. The formula fields include f_n_herbs and f_fully_dosed, which come from the herb list (audit H3: they are constants within a formula, so they cannot
# change the per-formula AUC of the logistic regression; LightGBM can use them only through interactions). Contains no slot features, so there is no M2; M1 (logistic regression) and M3
# (LightGBM) only. What the herb-indication / slot / aggregate / dose features add is no_nbhd_stats - indic_formula.
KEEP_ONLY = {'indic_formula': ['indic', 'formula', 'meta']}   # meta: split from 'formula' on 2026-11-22, kept here
CONSTRAINED = ('M2', 'M2b', 'M2p')


def run_partition(P_mask, E_mask, model, setname, seeds, learners=('lgb', 'cb', 'lr'), drops=True, shap_n=40000, boot=True,
                  keep=False, tag='', ablate=False, drop_block=None, dose=False):
    t = time.time()
    st = label_stats_oof(P_mask, E_mask, seeds[0])
    r = ROWS[setname]
    sel = (P_mask | E_mask)[r['ii']]
    if model == 'A':
        sel &= FD[r['ii']] > 0
    ii, vv, y, w = r['ii'][sel], r['vv'][sel], r['y'][sel], r['w'][sel]
    Xa, names, groups = assemble(ii, vv, st, model == 'A')
    groups = np.array(groups)
    if drop_block:                                  # drop several groups at once (the correlated label-statistic groups are redundant one by one)
        keepc = np.where(~np.isin(groups, drop_block))[0]
        Xa, names, groups = Xa[:, keepc], [names[j] for j in keepc], groups[keepc]
    tr, ev = P_mask[ii], E_mask[ii]
    Xev, yev, wev, iiev, vvev = Xa[ev], y[ev], w[ev], ii[ev], vv[ev]
    nfl = len(np.unique(fam_id[iiev]))
    W = boot_w(nfl, 2000, SEED + 7) if boot else None
    bsc = {k: np.nan_to_num(st[k][iiev, vvev], nan=-1.0) for k in ('freq', 'ctx')}
    bsc['hepm_like'] = hyper_scores(P_mask, iiev, vvev)
    base = {k: evaluate(bsc[k], iiev, yev, wev, W) for k in BASES}
    out = dict(tag=tag, model=model, set=setname, names=names, ablation={}, config=dict(CONFIG), groups=groups.tolist(), n_rows_ev=int(ev.sum()), n_rows_tr=int(tr.sum()),
               n_pos_tr=int(y[tr].sum()), n_pos_ev=int(y[ev].sum()), base=base, runs={}, ev=dict(ii=iiev, vv=vvev, y=yev, w=wev))
    if keep:
        out['Xev'] = Xev
        out['base_score'] = bsc
    log(f'{tag} {model}/{setname}: train rows {int(tr.sum())} (pos {int(y[tr].sum())}) eval rows {int(ev.sum())} (pos {int(yev.sum())}) feats {len(names)}  ({time.time()-t:.0f}s)')
    gl = [g for g in GROUPS if (groups == g).any()]
    rng = np.random.default_rng(SEED + 99)
    shp = rng.choice(len(yev), min(shap_n, len(yev)), replace=False) if shap_n else None
    for seed in seeds:
        es = inner_es_mask(ii, P_mask, seed) & tr
        fit = tr & ~es
        Xf, yf, Xe, ye = Xa[fit], y[fit], Xa[es], y[es]
        for ln in learners:
            tt = time.time()
            m = fit_model(ln, Xf, yf, Xe, ye, names, SEED + seed)
            sc = predict(ln, m, Xev)
            res = evaluate(sc, iiev, yev, wev, W)
            rec = dict(res=res, score=sc.astype(np.float32) if keep else None, best_iter=best_iter(ln, m) if ln != 'lr' else None)
            if ln == 'lr':
                rec['coef'] = dict(zip(m.names, m.coef.tolist()))
            if shp is not None and ln in ('lgb', 'cb'):
                S, _ = shap_values(ln, m, Xev[shp], names)
                rec['shap_abs'] = np.abs(S).mean(0); rec['shap_sign'] = sign_corr(Xev[shp], S)
                if keep:
                    rec['shap'] = S.astype(np.float32); rec['shap_idx'] = shp
                if dose and ln == 'lgb' and model == 'A':       # slot-level rows of the SHAP sample for the dose-threshold analysis (train side: out-of-fold SHAP of CV runs)
                    rec['dose_rows'], rec['dose_sum'] = dose_rows(Xev[shp], S, iiev[shp], names)
            if keep:
                rec['model'] = m if ln != 'lr' else None
            log(f'  {tag} seed {seed} {ln}: roc {res["roc"]:.4f} ap {res["ap"]:.4f} mf {res["mf"]:.4f} it {rec["best_iter"]} ({time.time()-tt:.0f}s)')
            if drops and ln in ('lgb', 'lr'):
                rec['drops'] = {}
                for g_ in gl:
                    cols = np.where(groups != g_)[0]
                    nm = [names[j] for j in cols]
                    m2 = fit_model(ln, Xf[:, cols], yf, Xe[:, cols], ye, nm, SEED + seed)
                    rec['drops'][g_] = evaluate(predict(ln, m2, Xev[:, cols]), iiev, yev, wev, W)
                    d = res['mf'] - rec['drops'][g_]['mf']
                    log(f'    drop {g_}: mf {rec["drops"][g_]["mf"]:.4f} (drop {d:+.4f}) ap {rec["drops"][g_]["ap"]:.4f}')
            out['runs'][(ln, seed)] = rec
        if ablate and model == 'A':
            # M1 additive linear (LR), M2 strict per-slot-constrained LightGBM, M2b = M2 with indication fields inside every slot set, M2p = M2 prime (slot sets + all
            # global features), M3 unconstrained LightGBM. Variants: full features; noctx = without context and pair groups; no_nbhd_stats = also without the efficacy-path and
            # herb-profile groups (ind_freq kept). ablate == 'cv' (CV runs): variant 'full' only, M1/M2/M2p/M3. Plus the H1 comparator (indic_formula): M1 and M3.
            for variant, dropg in VARIANTS.items():
                if ablate == 'cv' and variant not in ('full', 'no_nbhd_stats'):
                    continue
                m13 = ablate == 'cv' and variant == 'no_nbhd_stats'      # CV: no_nbhd_stats only as M1 / M3 (for the H1 gap against the indic_formula comparator)
                cols = np.where(~np.isin(groups, dropg))[0]
                nm = [names[j] for j in cols]
                tt = time.time()
                for mk in (() if m13 else CONSTRAINED):
                    if ablate == 'cv' and mk == 'M2b':
                        continue
                    cs = constraint_sets(nm, mk)
                    m2 = fit_model('lgb', Xf[:, cols], yf, Xe[:, cols], ye, nm, SEED + seed, extra=dict(interaction_constraints=cs))
                    sc2 = predict('lgb', m2, Xev[:, cols])
                    out['ablation'][(variant, mk, seed)] = dict(res=evaluate(sc2, iiev, yev, wev, W), score=sc2.astype(np.float32),
                                                                best_iter=best_iter('lgb', m2), check=check_paths(m2, cs))
                if variant == 'full':
                    out['ablation'][(variant, 'M1', seed)] = dict(res=out['runs'][('lr', seed)]['res'], score=out['runs'][('lr', seed)]['score'])
                    out['ablation'][(variant, 'M3', seed)] = dict(res=out['runs'][('lgb', seed)]['res'], score=out['runs'][('lgb', seed)]['score'])
                else:
                    for mk, ln in (('M1', 'lr'), ('M3', 'lgb')):
                        m3 = fit_model(ln, Xf[:, cols], yf, Xe[:, cols], ye, nm, SEED + seed)
                        s3 = predict(ln, m3, Xev[:, cols])
                        out['ablation'][(variant, mk, seed)] = dict(res=evaluate(s3, iiev, yev, wev, W), score=s3.astype(np.float32))
                if m13:
                    log(f'  {tag} seed {seed} ablation {variant} (M1/M3 only): ' + ' '.join(f'{k} mf {out["ablation"][(variant, k, seed)]["res"]["mf"]:.4f}' for k in ('M1', 'M3')))
                    continue
                r_ = {k: out['ablation'][(variant, k, seed)] for k in ('M1', 'M2', 'M2p', 'M3')}
                log(f'  {tag} seed {seed} ablation {variant}: ' + ' '.join(f'{k} mf {v["res"]["mf"]:.4f} ap {v["res"]["ap"]:.4f}' for k, v in r_.items()) +
                    ' | violating / mixed-slot paths ' + ' '.join(f'{k} {r_[k]["check"]["n_violating_paths"]}/{r_[k]["check"]["n_paths_mixed_slots"]}' for k in ('M2', 'M2p')) +
                    f' | M2p paths global x global {r_["M2p"]["check"]["n_paths_global_x_global"]} global x slot {r_["M2p"]["check"]["n_paths_global_x_slot"]} of {r_["M2p"]["check"]["n_paths"]} ({time.time()-tt:.0f}s)')
            for variant, keepg in KEEP_ONLY.items():
                cols = np.where(np.isin(groups, keepg))[0]
                nm = [names[j] for j in cols]
                for mk, ln in (('M1', 'lr'), ('M3', 'lgb')):
                    m3 = fit_model(ln, Xf[:, cols], yf, Xe[:, cols], ye, nm, SEED + seed)
                    s3 = predict(ln, m3, Xev[:, cols])
                    out['ablation'][(variant, mk, seed)] = dict(res=evaluate(s3, iiev, yev, wev, W), score=s3.astype(np.float32))
                log(f'  {tag} seed {seed} comparator {variant} ({len(cols)} features): ' + ' '.join(f'{k} mf {out["ablation"][(variant, k, seed)]["res"]["mf"]:.4f} ap {out["ablation"][(variant, k, seed)]["res"]["ap"]:.4f}' for k in ('M1', 'M3')))
    out['seconds'] = time.time() - t
    return out


# ====================================================================== additions after review (round 1)
# Every analysis in this block is marked "added after review (round 1)" in its TSV (column `added`) and in README section 7.
ADDED = 'added after review (round 1)'
HERB_ONLY_RE = re.compile(r'^(agg_|dose_sum|dose_max|dose_min|herb_rate_|pair_rate_|ctx_|eft_)')
drop_herb_only = lambda n, g: bool(HERB_ONLY_RE.match(n))             # herb_only variant: slot features + indication + formula fields (no aggregate / statistic globals)
drop_nocompound = lambda n, g: n in ('ind_is_compound', 'ind_name_len')
H1_SPECS = [dict(variant='indic_formula', drop=lambda n, g: g not in ('indic', 'formula', 'meta'), models=('M1', 'M3')),
            dict(variant='no_nbhd_stats', drop=lambda n, g: g in ('context', 'pair', 'efficacy', 'herb'), models=('M1', 'M3'))]
# Cross-slot positive control (added after review (round 1); second design). Herb properties are formula-level, so a rule made only of them cannot move the ranking inside a formula; the rule is therefore anchored on the
# row-level has_e flag of one slot: positives are injected where the herb in slot i matches the indication (has_e_L3 = 1) AND the herb in slot j (j != i) has property p. Slot i, slot j and p are chosen by
# xslot_design() with the declared criteria XSLOT_CRIT (no global feature tracks the rule, the modifier is neither rare nor constant, no natural association with the label); the selftest re-derives the choice.
XSLOT = (4, 3, 'temp_cold')                      # (slot i, slot j, property of slot j)
XSLOT_TARGETS = (0.005, 0.01, 0.02)             # expected per-formula AUC effect of the injected cross-slot term (definition in xslot_design)
XSLOT_CRIT = dict(max_corr=0.1, min_rows_share=0.03, frac=(0.2, 0.8), nat_ratio=0.25)
XSLOT_GRID = (0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08, 0.12, 0.16)


def xslot_rule(Xa, names, rule=None):
    i, j, p = rule or XSLOT
    return (np.nan_to_num(Xa[:, names.index(f's{i}_has_e_L3')]) > 0) & (np.nan_to_num(Xa[:, names.index(f's{j}_{p}')]) > 0)


def xslot_flips(R, y, pi):
    return R & ~y & (np.random.default_rng(SEED + 5252).random(len(y)) < pi)


def xslot_pi(target):
    r = _row(_t('positive_control_design'), row_type='chosen', target_effect=target)
    return float(r.pi)


EXTRA = {
    'constraints': [dict(variant='full', drop=None, models=('M2', 'M2g', 'M2s', 'M2nd'), interactions=True)],
    'nocompound': [dict(variant='no_compound_len', drop=drop_nocompound, models=('M1', 'M2', 'M2g', 'M2s', 'M2p', 'M2nd', 'M3'))],
    'herbonly': [dict(variant='herb_only', drop=drop_herb_only, models=('M1', 'M2', 'M2p', 'M3'))],
    'herbonly_small': [dict(variant='herb_only_small', drop=drop_herb_only, models=('M1', 'M2', 'M2p', 'M3'), small=True)],
    'h1': H1_SPECS,
    'ladder': [dict(variant='full', drop=None, models=('M1', 'M2', 'M2p', 'M3'))],
    'set_a': [dict(variant='full', drop=None, models=('M1', 'M2', 'M2p', 'M3')), *H1_SPECS, dict(variant='herb_only', drop=drop_herb_only, models=('M1', 'M2', 'M2p', 'M3'))],
    **{f'inject_{pi}': [dict(variant=f'inject_{pi}', drop=None, models=('M2', 'M2p', 'M3'), inject=pi)] for pi in (0.005, 0.01, 0.02, 0.04, 0.08)},
    **{f'inject_xslot_t{tg:g}': [dict(variant=f'xslot_t{tg:g}', drop=None, models=('M2', 'M2p', 'M3'), xslot_target=tg)] for tg in XSLOT_TARGETS},
    'split_sens': [dict(variant='full', drop=None, models=('M1', 'M2', 'M2g', 'M2s', 'M2p', 'M3'))],
    'h1_ladder_s4': [dict(variant='full', drop=None, models=('M1', 'M2', 'M2s', 'M2p', 'M3')), *H1_SPECS],
}


def fit_variant_model(mk, Xf, yf, Xe, ye, nm, seed):
    """Fit one ladder model: M1 = logistic regression, M3 = unconstrained LightGBM, M2* = LightGBM with interaction constraints. Returns (model, kind, check)."""
    if mk == 'M1':
        return fit_model('lr', Xf, yf, Xe, ye, nm, seed), 'lr', None
    if mk == 'M3':
        return fit_model('lgb', Xf, yf, Xe, ye, nm, seed), 'lgb', None
    cs = constraint_sets(nm, mk)
    m = fit_model('lgb', Xf, yf, Xe, ye, nm, seed, extra=dict(interaction_constraints=cs))
    return m, 'lgb', check_paths(m, cs)


SLOT_TYPES = {'has_e': r'has_e_L[13]$', 'dose_share': r'dose_share$', 'n_mono_ind': r'n_mono_ind$', 'herb_pop': r'herb_pop$', 'temp': r'temp_', 'taste': r'taste_', 'mer': r'mer_'}


def pair_interactions(bst, Xs, names, ref, kor, seed, nmax=20000):
    """Slot-property x single-global interaction of a LightGBM model by an exact four-point contrast (SHAP interaction values need the shap package, which is not installed):
    I(t, g) = F(x) - F(x with property t reset in all slots) - F(x with global g reset) + F(x with both reset), F = raw margin, reset = train median (0 for flags).
    In a model whose trees combine one slot with at most one global (M2s) this contrast isolates exactly the t x g interaction (additive parts cancel; the slots are additive).
    Returns one row per (t, g): mean |I|, mean I, Spearman(g, I) among rows where t is present, and the same means within Korean / Chinese book rows."""
    idx = np.random.default_rng(SEED + 700 + seed).choice(len(Xs), min(nmax, len(Xs)), replace=False)
    X0, kk = Xs[idx], kor[idx]
    cols_t = {t: [j for j, n in enumerate(names) if re.match(r's\d+_' + pat, n)] for t, pat in SLOT_TYPES.items()}
    globs = [j for j, n in enumerate(names) if not re.match(r's\d+_', n)]
    pr = lambda X: bst.predict(X, raw_score=True, num_threads=THREADS)
    F0 = pr(X0)
    Ft = {}
    for t, cj in cols_t.items():
        X1 = X0.copy(); X1[:, cj] = ref[cj]; Ft[t] = pr(X1)
    act = {t: (~np.isnan(X0[:, cj])).any(1) if t != 'has_e' else (np.nan_to_num(X0[:, [j for j in cj if names[j].endswith('L3')]]) > 0).any(1) for t, cj in cols_t.items()}
    rows = []
    for gj in globs:
        X1 = X0.copy(); X1[:, gj] = ref[gj]; Fg = pr(X1)
        for t, cj in cols_t.items():
            X2 = X0.copy(); X2[:, cj] = ref[cj]; X2[:, gj] = ref[gj]
            I = F0 - Ft[t] - Fg + pr(X2)
            a_ = act[t]
            gv = X0[:, gj]
            ok = a_ & ~np.isnan(gv)
            sp = float(spearmanr(gv[ok], I[ok])[0]) if ok.sum() > 50 and np.nanstd(gv[ok]) > 0 and I[ok].std() > 0 else np.nan
            lo_t = hi_t = cross = np.nan; dec = ''
            if ok.sum() > 200 and np.nanstd(gv[ok]) > 0:                      # interaction by decile of the global (rows where the slot property is present): terciles and the first sign change
                edges = np.unique(np.quantile(gv[ok], np.linspace(0, 1, 11)))
                if len(edges) > 3:
                    b_ = np.clip(np.searchsorted(edges, gv[ok], side='right') - 1, 0, len(edges) - 2)
                    dm = np.array([I[ok][b_ == k].mean() for k in range(len(edges) - 1)])
                    dec = ';'.join(f'{x:+.4f}' for x in dm)
                    t3 = np.quantile(gv[ok], [1 / 3, 2 / 3])
                    lo_t, hi_t = float(I[ok][gv[ok] <= t3[0]].mean()), float(I[ok][gv[ok] > t3[1]].mean())
                    sgn = np.sign(dm); fl = np.where(sgn[1:] != sgn[0])[0]
                    cross = float(edges[fl[0] + 1]) if len(fl) and sgn[0] != 0 else np.nan
            rows.append(dict(seed=seed, slot_property=t, global_feature=names[gj], n_rows=len(I), n_active=int(a_.sum()), mean_abs=float(np.abs(I).mean()), mean_signed=float(I.mean()),
                             mean_abs_active=float(np.abs(I[a_]).mean()) if a_.any() else np.nan, mean_signed_active=float(I[a_].mean()) if a_.any() else np.nan, spearman_g_vs_I=sp,
                             mean_abs_korean=float(np.abs(I[kk]).mean()) if kk.any() else np.nan, mean_signed_korean=float(I[kk].mean()) if kk.any() else np.nan,
                             mean_abs_chinese=float(np.abs(I[~kk]).mean()) if (~kk).any() else np.nan, mean_signed_chinese=float(I[~kk].mean()) if (~kk).any() else np.nan,
                             mean_I_lowest_tercile_of_g=lo_t, mean_I_highest_tercile_of_g=hi_t, sign_change_at_g=cross, decile_means_of_I=dec))
    return pd.DataFrame(rows)


def run_extra(P_mask, E_mask, model, setname, seeds, specs, tag='', boot=True):
    """Fit extra ladder models (EXTRA specs) on one partition and score the evaluation rows; the partition, features, early-stopping split and model seeds are those of run_partition,
    so contrasts with the models of the final / CV runs are paired. Result: out['ablation'][(variant, model, seed)] = dict(res, score, check) as in run_partition."""
    t = time.time()
    st = label_stats_oof(P_mask, E_mask, seeds[0])
    r = ROWS[setname]
    sel = (P_mask | E_mask)[r['ii']]
    if model == 'A':
        sel &= FD[r['ii']] > 0
    ii, vv, y, w = r['ii'][sel], r['vv'][sel], r['y'][sel], r['w'][sel]
    Xa, names, groups = assemble(ii, vv, st, model == 'A')
    groups = np.array(groups)
    tr, ev = P_mask[ii], E_mask[ii]
    small = NH[ii] <= 10
    out = dict(tag=tag, model=model, set=setname, added=ADDED, config=dict(CONFIG), ablation={}, interactions={}, specs=[sp['variant'] for sp in specs])
    for sp in specs:
        rowsel = small if sp.get('small') else np.ones(len(ii), bool)
        trs, evs = tr & rowsel, ev & rowsel
        yy = y
        injmeta = None
        if sp.get('xslot_target') is not None:  # cross-slot positive control (second design): flip a fraction pi of the negatives among rows where slot i has_e_L3 = 1 AND slot j has property p, train and test alike
            pi_ = xslot_pi(sp['xslot_target']); Rx = xslot_rule(Xa, names); flip = xslot_flips(Rx, y, pi_); yy = y | flip
            injmeta = dict(target_effect=sp['xslot_target'], pi=pi_, n_rule_rows=int(Rx.sum()), n_rule_rows_eval=int((Rx & ev).sum()), n_flips=int(flip.sum()), n_flips_eval=int((flip & ev).sum()))
            log(f'  xslot inject target {sp["xslot_target"]} pi={pi_}: {int(Rx.sum())} rule rows, {int(flip.sum())} negatives flipped, positives {int(y.sum())} -> {int(yy.sum())}')
        if sp.get('inject') is not None:        # positive control (added after review, round 1): flip a fraction of the negatives among rows where >= 2 slots have has_e = 1 to positive, in train and test alike
            h3 = np.column_stack([np.nan_to_num(Xa[:, names.index(f's{k}_has_e_L3')]) for k in range(1, NSLOT + 1)]) if model == 'A' else np.zeros((len(y), NSLOT))
            multi = (h3 > 0).sum(1) >= 2
            flip = multi & ~y & (np.random.default_rng(SEED + 5151).random(len(y)) < sp['inject'])
            yy = y | flip
            log(f'  inject pi={sp["inject"]}: {int(multi.sum())} multi-has_e rows, {int(flip.sum())} negatives flipped, positives {int(y.sum())} -> {int(yy.sum())}')
        iiev, yev, wev = ii[evs], yy[evs], w[evs]
        nfl = len(np.unique(fam_id[iiev]))
        W = boot_w(nfl, 2000, SEED + 7) if boot else None
        drop = sp.get('drop')
        cols = np.where([not (drop and drop(n, g)) for n, g in zip(names, groups)])[0] if drop else np.arange(len(names))
        nm = [names[j] for j in cols]
        Xv = Xa[:, cols]
        ref = np.nanmedian(Xv[trs][::25], axis=0); ref = np.nan_to_num(ref)
        kor = (AF.book_class.values[iiev] == 'Korean')
        out.setdefault('meta', {})[sp['variant']] = dict(n_cols=len(cols), n_train_rows=int(trs.sum()), n_eval_rows=int(evs.sum()), n_eval_formulas=int(len(np.unique(iiev))), n_eval_lineages=nfl,
                                                          n_eval_pos=int(yev.sum()), small=bool(sp.get('small')), inject=injmeta)
        for seed in seeds:
            es = inner_es_mask(ii, P_mask, seed) & trs
            fit = trs & ~es
            Xf, yf, Xe, ye = Xv[fit], yy[fit], Xv[es], yy[es]
            for mk in sp['models']:
                tt = time.time()
                m, kind, chk = fit_variant_model(mk, Xf, yf, Xe, ye, nm, SEED + seed)
                sc = predict(kind, m, Xv[evs])
                out['ablation'][(sp['variant'], mk, seed)] = dict(res=evaluate(sc, iiev, yev, wev, W), score=sc.astype(np.float32), check=chk,
                                                                  best_iter=best_iter(kind, m) if kind != 'lr' else None)
                rr = out['ablation'][(sp['variant'], mk, seed)]['res']
                log(f'  {tag} {sp["variant"]} seed {seed} {mk}: roc {rr["roc"]:.4f} ap {rr["ap"]:.4f} mf {rr["mf"]:.4f}' + (f' | violating {chk["n_violating_paths"]}/{chk["n_paths"]}' if chk else '') + f' ({time.time()-tt:.0f}s)')
                if sp.get('interactions') and mk == 'M2s':
                    out['interactions'][seed] = pair_interactions(m, Xv[evs], nm, ref, kor, seed)
                    out.setdefault('m2s_model', {})[seed] = (m.model_to_string(), nm)
    out['ev'] = dict(ii=ii[ev], vv=vv[ev], y=y[ev], w=w[ev])
    out['seconds'] = time.time() - t
    return out


def cv_masks(seed, nfold=5):
    tr_f = np.unique(fam_id[spl == 'train'])
    perm = np.random.default_rng(SEED + 1000 * seed + 7).permutation(tr_f)
    fold = {f: k % nfold for k, f in enumerate(perm)}
    fo = np.array([fold.get(f, -1) for f in fam_id])
    return fo


def dump(obj, name):
    with open(f'{WORK}/{name}.pkl', 'wb') as f:
        pickle.dump(obj, f, protocol=4)
    log('wrote', name)


# ====================================================================== report stage: tables, figures, interpretation
import glob
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor, export_text

LN = {'lgb': 'LightGBM', 'cb': 'CatBoost', 'lr': 'LogReg'}
MS = [('B', 'b'), ('A', 'b'), ('B', 'c'), ('A', 'c'), ('B', 'a'), ('A', 'a')]


def load_final(m, s):
    f = f'{WORK}/final_{m}_{s}.pkl'
    return pickle.load(open(f, 'rb')) if os.path.exists(f) else None


def load_cv(m, s):
    return [pickle.load(open(f, 'rb')) for f in sorted(glob.glob(f'{WORK}/cv_{m}_{s}_s*_f*.pkl'))]


def cfgstr(fin):
    c = (fin or {}).get('config') or {}
    return (f"device={c.get('device', '?')};lightgbm={c.get('lightgbm', '?')};catboost={c.get('catboost', '?')};lr=CPU;"
            f"host_threads={c.get('host_threads', '?')};CUDA_VISIBLE_DEVICES={c.get('cuda_visible_devices', '')}")


def tsv(df, name, fmt='%.4g'):
    df.to_csv(f'{S3}/{name}.tsv', sep='\t', index=False, float_format=fmt)


def met_rows(tag, method, res):
    return [dict(model_set=tag, method=method, metric=m, value=res[m], lo=ci(res[m + 'B'])[0], hi=ci(res[m + 'B'])[1],
                 n_valid_formulas=res['n_valid_formulas'], n_rows=res['n_rows'], n_pos=res['n_pos']) for m in ('roc', 'ap', 'mf')]


def _drop_cols(RF, RD):
    """Seed-mean group-drop effect (full minus dropped) for the three metrics: seed-mean value, 95% lineage-bootstrap CI of the seed mean (paired draws), per-seed values, SD and the claim rule (audit H5)."""
    row = {}
    for met in ('mf', 'ap', 'roc'):
        c = seed_contrast(RF, RD, met)
        row.update({f'drop_{met}': c['value'], f'drop_{met}_lo': c['lo'], f'drop_{met}_hi': c['hi'], f'drop_{met}_seed_values': c['seed_values'],
                    f'drop_{met}_seedsd': c['seed_sd'], f'drop_{met}_n_seeds_same_sign': c['n_seeds_same_sign'], f'drop_{met}_n_seeds': c['n_seeds'], f'drop_{met}_claim': c['claim']})
    return row


def report_drops(fins):
    rows = []
    for (m, s), fin in fins.items():
        for ln in ('lgb', 'lr'):
            sds = [sd for sd in (0, 1, 2) if (ln, sd) in fin['runs'] and 'drops' in fin['runs'][(ln, sd)]]
            if not sds:
                continue
            for g_ in fin['runs'][(ln, sds[0])]['drops']:
                row = dict(model_set=f'{m}/{s}', learner=ln, group=g_,
                           **_drop_cols([fin['runs'][(ln, sd)]['res'] for sd in sds], [fin['runs'][(ln, sd)]['drops'][g_] for sd in sds]))
                row['config'] = cfgstr(fin)
                rows.append(row)
    for (m, s), fin in fins.items():
        f = f'{WORK}/blockdrop_{m}_{s}.pkl'
        if not os.path.exists(f):
            continue
        bl = pickle.load(open(f, 'rb'))
        for ln in ('lgb', 'lr'):
            sds = [sd for sd in (0, 1, 2) if (ln, sd) in fin['runs'] and (ln, sd) in bl['runs']]
            if not sds:
                continue
            rows.append(dict(model_set=f'{m}/{s}', learner=ln, group='BLOCK:context+pair+efficacy+herb', config=cfgstr(fin),
                             **_drop_cols([fin['runs'][(ln, sd)]['res'] for sd in sds], [bl['runs'][(ln, sd)]['res'] for sd in sds])))
    df = pd.DataFrame(rows)
    tsv(df, 'group_drops_test')
    return df


def report_sets():
    """Candidate sets as different prediction problems: size, positive rate and coverage of the formulas' true indications;
    plus the C1/C2/C3 decomposition of the true indications (L3 matching)."""
    vpos = {int(d): i for i, d in enumerate(V)}
    recs = []
    for i, p in enumerate(AF.preCd):
        hs = np.array(sorted(set(herbs_of[p])))
        for d in G['ind_of'][p]:
            a = A3d[ind_pos[d], :, 2]
            recs.append((i, bool(a[hs].any()), bool(a.any()), int(d) in vpos))
    R_ = pd.DataFrame(recs, columns=['f', 'own', 'anyh', 'inV'])
    sc_ = spl[R_.f.values]
    n_mv = int(MVOC.sum())
    rows, dec = [], []
    for scope in ('test', 'train', 'all'):
        fm = np.ones(nF, bool) if scope == 'all' else (spl == scope)
        rr = R_[fm[R_.f.values]]
        nf = int(fm.sum()); nt = len(rr); nv = int(rr.inV.sum())
        dec.append(dict(scope=scope, n_formulas=nf, n_true_indications=nt, C1_own_herbs=rr.own.mean(), C2_other_herbs_only=(~rr.own & rr.anyh).mean(),
                        C3_no_monograph_L3=(~rr.anyh).mean(), in_train_vocabulary=nv / nt))
        for sn, pos, npairs in (('b', int((rr.own & rr.inV).sum()), int((C[fm] >= 1).sum())), ('c', int((rr.anyh & rr.inV).sum()), nf * n_mv),
                                ('a', nv, nf * nV)):
            rows.append(dict(scope=scope, set=sn, n_formulas=nf, n_pairs=npairs, n_pos=pos, pos_rate=pos / npairs, coverage_of_all_true_indications=pos / nt,
                             coverage_of_in_vocabulary_true_indications=pos / max(nv, 1)))
    tsv(pd.DataFrame(rows), 'candidate_sets'); tsv(pd.DataFrame(dec), 'indication_decomposition')


def c2_diag(fins):
    """C2 positives = true indications in the monograph vocabulary that none of F's own herbs cover. Share of them that a score puts above the
    median of the same formula's sampled negatives (ties 0.5), test rows of set (c)."""
    rows = []
    for (m, s), fin in fins.items():
        if s != 'c':
            continue
        ix = {n: j for j, n in enumerate(fin['names'])}
        e, X_ = fin['ev'], fin['Xev']
        y, ii = e['y'], e['ii']
        c2 = y & (X_[:, ix['agg_n_herbs_with_e_L3']] == 0)
        sc = dict(fin['base_score'])
        for nm_ in ('herb_rate_max', 'herb_rate_mean', 'pair_rate_max', 'pair_rate_mean', 'eft_path_max', 'eft_path_mean', 'ctx_knn20'):
            sc[nm_] = np.nan_to_num(X_[:, ix[nm_]], nan=-1.0)
        for k in ('lr', 'lgb', 'cb'):
            if (k, 0) in fin['runs']:
                sc[k] = fin['runs'][(k, 0)]['score']
        fu = np.unique(fam_id[ii[c2]]); W = boot_w(len(fu), 2000, SEED + 9)
        for nm_, v in sc.items():
            df = pd.DataFrame({'f': ii, 'v': v, 'y': y})
            med = df[~df.y].groupby('f').v.median()
            sub = df[c2]
            mm = med.reindex(sub.f.values).values
            ok = ~np.isnan(mm)
            hit = ((sub.v.values > mm) + 0.5 * (sub.v.values == mm))[ok]
            fl = np.searchsorted(fu, fam_id[sub.f.values[ok]])
            hs, ns = np.bincount(fl, weights=hit, minlength=len(fu)), np.bincount(fl, minlength=len(fu)).astype(float)
            b = (W @ hs) / (W @ ns)
            rows.append(dict(model_set=f'{m}/{s}', score=nm_, share_C2_positives_above_median_negative=float(hit.mean()),
                             lo=ci(b)[0], hi=ci(b)[1], n_C2_positives=int(ok.sum())))
    if rows:
        tsv(pd.DataFrame(rows), 'c2_positives_vs_median_negative')


def strata_of(fin):
    ii = fin['ev']['ii']
    kor = AF.book_class.values[ii] == 'Korean'
    ms = {'all': np.ones(len(ii), bool), 'Korean': kor, 'Chinese': ~kor}
    for b in BIG3:
        ms[b] = AF.primary_book_name.values[ii] == b
    return ms


def rules_by_stratum(fin, m, s):
    """top SHAP feature types per stratum (LightGBM, test sample) and per-stratum depth-3 surrogate; a rule 'generalizes' when it is
    in the top 10 of both Korean and Chinese books with the same sign."""
    run = fin['runs'][('lgb', 0)]
    if 'shap' not in run:
        return None, ''
    names = np.array(fin['names']); idx = run['shap_idx']
    ii = fin['ev']['ii'][idx]; Xs = fin['Xev'][idx]; S = run['shap']
    kor = AF.book_class.values[ii] == 'Korean'
    rows, txt = [], ''
    for sn, mk in (('all', np.ones(len(ii), bool)), ('Korean', kor), ('Chinese', ~kor)) + tuple((b, AF.primary_book_name.values[ii] == b) for b in BIG3):
        if mk.sum() < 500:
            continue
        a = pd.Series(np.abs(S[mk]).mean(0), index=names).groupby(stype).sum().sort_values(ascending=False)
        for r, (t, v) in enumerate(a.head(15).items()):
            js = [j for j, n in enumerate(names) if stype(n) == t]
            sg = np.mean([sign_corr(Xs[mk][:, [j]], S[mk][:, [j]])[0] for j in js])
            rows.append(dict(model_set=f'{m}/{s}', stratum=sn, rank=r + 1, feature_type=t, mean_abs_shap=v, mean_sign_corr=sg, n_sample_rows=int(mk.sum())))
    df = pd.DataFrame(rows)
    if len(df):
        top = {sn: set(d[d['rank'] <= 10].feature_type) for sn, d in df.groupby('stratum')}
        sg = df.pivot(index='feature_type', columns='stratum', values='mean_sign_corr')
        both = (top.get('Korean', set()) & top.get('Chinese', set()))
        df['top10_in_both_Korean_and_Chinese'] = df.feature_type.isin(both)
        df['same_sign_Korean_Chinese'] = df.feature_type.map(lambda t: bool(t in sg.index and 'Korean' in sg and 'Chinese' in sg and np.sign(sg.loc[t, 'Korean']) == np.sign(sg.loc[t, 'Chinese']) and sg.loc[t, 'Korean'] != 0))
    # surrogate per stratum on the full test rows
    Xev = fin['Xev']; sc = run['score']; ii_all = fin['ev']['ii']
    for sn, mk in (('Korean', AF.book_class.values[ii_all] == 'Korean'), ('Chinese', AF.book_class.values[ii_all] != 'Korean')):
        t = DecisionTreeRegressor(max_depth=3, min_samples_leaf=200, random_state=SEED).fit(Xev[mk], sc[mk])
        pr = t.predict(Xev[mk])
        fid = dict(r2_vs_gbm_logit=float(1 - ((sc[mk] - pr) ** 2).sum() / ((sc[mk] - sc[mk].mean()) ** 2).sum()), n_rows=int(mk.sum()))
        txt += f'=== {m}/{s} {sn} books: depth-3 tree on the LightGBM test logit within the stratum; fidelity {json.dumps(fid)}\n{export_text(t, feature_names=fin["names"], decimals=3)}\n'
    return df, txt


def report_transfer():
    rows = []
    for f in sorted(glob.glob(f'{WORK}/transfer_*.pkl')):
        t = pickle.load(open(f, 'rb'))
        nm = os.path.basename(f)[9:-4]
        for k, r in [(b, t['base'][b]) for b in BASES] + [(k[0], v['res']) for k, v in t['runs'].items()]:
            rows += [dict(r_, run=nm, n_train_rows=t['n_rows_tr'], n_train_pos=t['n_pos_tr']) for r_ in met_rows('', k, r)]
        for a_, b_ in (('lgb', 'freq'), ('lr', 'freq'), ('lgb', 'lr'), ('lgb', 'hepm_like')):
            ra = t['runs'][(a_, 0)]['res'] if a_ in ('lgb', 'lr') else t['base'][a_]
            rb = t['runs'][(b_, 0)]['res'] if b_ in ('lgb', 'lr') else t['base'][b_]
            for mm, v in diff(ra, rb).items():
                rows.append(dict(run=nm, method=f'{a_} - {b_}', metric=mm, value=v['d'], lo=v['lo'], hi=v['hi']))
    if rows:
        tsv(pd.DataFrame(rows).drop(columns=['model_set'], errors='ignore'), 'transfer_across_book_class')


def spearman_pairs(M):
    c = [spearmanr(M[i], M[j])[0] for i in range(len(M)) for j in range(i + 1, len(M))]
    return float(np.mean(c)), float(np.min(c))


def stype(n):
    return 's*_' + n.split('_', 1)[1] if (n[0] == 's' and n[1:].split('_', 1)[0].isdigit()) else n


def report_cv(model, s):
    cvs = load_cv(model, s)
    if not cvs:
        return None
    names, groups = cvs[0]['names'], np.array(cvs[0]['groups'])
    gl = [g for g in GROUPS if (groups == g).any()]
    out = dict(n_runs=len(cvs))
    # CV metrics
    rows = []
    for ln in ('lgb', 'cb', 'lr'):
        for m_ in ('roc', 'ap', 'mf'):
            v = [c['runs'][k]['res'][m_] for c in cvs for k in c['runs'] if k[0] == ln]
            if v:
                rows.append(dict(model_set=f'{model}/{s}', method=ln, metric=m_, mean=np.mean(v), sd=np.std(v), n_runs=len(v)))
    for bn in BASES:
        for m_ in ('roc', 'ap', 'mf'):
            v = [c['base'][bn][m_] for c in cvs]
            rows.append(dict(model_set=f'{model}/{s}', method=bn, metric=m_, mean=np.mean(v), sd=np.std(v), n_runs=len(v)))
    out['cv_metrics'] = pd.DataFrame(rows)
    # group importance by retraining
    grows = []
    for ln in ('lgb', 'lr'):
        D = {g_: [] for g_ in gl}; DA = {g_: [] for g_ in gl}
        for c in cvs:
            for k, rec in c['runs'].items():
                if k[0] == ln and 'drops' in rec:
                    for g_ in gl:
                        D[g_].append(rec['res']['mf'] - rec['drops'][g_]['mf']); DA[g_].append(rec['res']['ap'] - rec['drops'][g_]['ap'])
        if not D[gl[0]]:
            continue
        M = np.array([D[g_] for g_ in gl]).T                     # runs x groups
        rk = rankdata(-M, axis=1)
        mc, mn = spearman_pairs(M)
        for j, g_ in enumerate(gl):
            grows.append(dict(model_set=f'{model}/{s}', learner=ln, group=g_, drop_mf_mean=M[:, j].mean(), drop_mf_sd=M[:, j].std(),
                              drop_ap_mean=np.mean(DA[g_]), share_runs_drop_positive=float((M[:, j] > 0).mean()),
                              mean_rank=rk[:, j].mean(), share_runs_top3=float((rk[:, j] <= 3).mean()), n_runs=len(M),
                              mean_pairwise_spearman_over_runs=mc, min_pairwise_spearman=mn))
    out['group_cv'] = pd.DataFrame(grows)
    # SHAP stability (lgb, cb)
    shp = {}
    for ln in ('lgb', 'cb'):
        A_ = [rec['shap_abs'] for c in cvs for k, rec in c['runs'].items() if k[0] == ln and 'shap_abs' in rec]
        S_ = [rec['shap_sign'] for c in cvs for k, rec in c['runs'].items() if k[0] == ln and 'shap_sign' in rec]
        if A_:
            shp[ln] = (np.array(A_), np.array(S_))
    frows, summ = [], {}
    if shp:
        for ln, (A_, S_) in shp.items():
            rk = rankdata(-A_, axis=1)
            top = rk <= 15
            mc, mn = spearman_pairs(A_)
            summ[ln] = dict(top15_pairwise_jaccard=float(np.mean([(top[i] & top[j]).sum() / (top[i] | top[j]).sum() for i in range(len(top)) for j in range(i + 1, len(top))])),
                            rank_corr_mean=mc, rank_corr_min=mn, n_runs=len(A_))
            for j, n in enumerate(names):
                sg = np.sign(S_[:, j]) * (np.abs(S_[:, j]) > 0.02)
                maj = np.sign(sg.sum()) if sg.sum() != 0 else 0
                frows.append(dict(model_set=f'{model}/{s}', learner=ln, feature=n, group=groups[j], mean_abs_shap_cv=A_[:, j].mean(), mean_rank=rk[:, j].mean(),
                                  top15_share=float(top[:, j].mean()), sign_majority=int(maj), sign_agree=float((sg == maj).mean()) if maj != 0 else 0.0,
                                  mean_spearman_feature_vs_shap=S_[:, j].mean()))
        if len(shp) == 2:
            a, b = shp['lgb'][0], shp['cb'][0]
            n_ = min(len(a), len(b))
            summ['lgb_vs_cb_feature_rank_corr'] = float(np.mean([spearmanr(a[i], b[i])[0] for i in range(n_)]))
            tl = rankdata(-a, axis=1) <= 15; tc = rankdata(-b, axis=1) <= 15
            summ['lgb_vs_cb_top15_jaccard'] = float(np.mean([(tl[i] & tc[i]).sum() / (tl[i] | tc[i]).sum() for i in range(n_)]))
            gm = lambda M: np.array([[M[i, groups == g_].sum() for g_ in gl] for i in range(len(M))])
            ga, gb = gm(a), gm(b)
            summ['lgb_vs_cb_shap_group_rank_corr'] = float(np.mean([spearmanr(ga[i], gb[i])[0] for i in range(n_)]))
            summ['shap_group_mass_cv'] = {g_: dict(lgb=float(ga[:, k].mean()), cb=float(gb[:, k].mean())) for k, g_ in enumerate(gl)}
    fdf = pd.DataFrame(frows)
    if len(fdf):
        piv = fdf.pivot(index='feature', columns='learner')
        ok = ((piv['top15_share'] >= 0.8).all(axis=1) & (piv['sign_agree'] >= 0.8).all(axis=1) &
              (piv['sign_majority']['lgb'] == piv['sign_majority']['cb']) & (piv['sign_majority']['lgb'] != 0))
        fdf['stable_top15_sign'] = fdf.feature.map(ok.to_dict())
    out['shap_cv'] = fdf; out['summ'] = summ
    # LR coefficients over CV runs
    co = [rec['coef'] for c in cvs for k, rec in c['runs'].items() if k[0] == 'lr']
    if co:
        keys = sorted(set().union(*[set(c) for c in co]))
        M = np.array([[c.get(k, np.nan) for k in keys] for c in co])
        crow = [dict(model_set=f'{model}/{s}', feature=k, group=(groups[names.index(k)] if k in names else groups[names.index(k.replace('__isnan', ''))]),
                     coef_mean=np.nanmean(M[:, j]), coef_sd=np.nanstd(M[:, j]), lo=np.nanpercentile(M[:, j], 2.5), hi=np.nanpercentile(M[:, j], 97.5),
                     same_sign_share=float(max((M[:, j] > 0).mean(), (M[:, j] < 0).mean())), n_runs=len(M)) for j, k in enumerate(keys)]
        out['lr_coef'] = pd.DataFrame(crow)
    return out


def top_pairs(fin, k=3, n=50000):
    """CatBoost SHAP interaction values on a uniform subsample (<= n rows; fewer for the 300-feature model A)."""
    cbm = fin['runs'][('cb', 0)].get('model')
    if cbm is None:
        return None
    names = fin['names']
    nn = n if len(names) < 60 else 1500
    idx = np.random.default_rng(SEED + 5).choice(len(fin['Xev']), min(nn, len(fin['Xev'])), replace=False)
    Xs = fin['Xev'][idx]
    I = cbm.get_feature_importance(Pool(Xs, feature_names=names), type='ShapInteractionValues', thread_count=THREADS)
    F = len(names)
    M = np.abs(I[:, :F, :F]).mean(0)
    M2 = M.copy(); np.fill_diagonal(M2, 0)
    iu = np.triu_indices(F, 1)
    sc = (M2 + M2.T)[iu] / 1.0
    order = np.argsort(-sc)[:15]
    res = [dict(feature_1=names[iu[0][o]], feature_2=names[iu[1][o]], mean_abs_interaction=float(sc[o]), n_rows=len(idx)) for o in order]
    main = np.diag(M)
    return pd.DataFrame(res), dict(idx=idx, I_top=[(iu[0][o], iu[1][o], I[:, iu[0][o], iu[1][o]].copy()) for o in order[:k]], main=main)


def surrogate(fin, depth=3):
    Xev, names = fin['Xev'], fin['names']
    sc = fin['runs'][('lgb', 0)]['score']
    t = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=200, random_state=SEED).fit(Xev, sc)
    pr = t.predict(Xev)
    txt = export_text(t, feature_names=names, decimals=3)
    fid = dict(r2_vs_gbm_logit=float(1 - ((sc - pr) ** 2).sum() / ((sc - sc.mean()) ** 2).sum()), spearman_vs_gbm=float(spearmanr(sc, pr)[0]),
               auc_surrogate_vs_label=float(roc_auc_score(fin['ev']['y'], pr, sample_weight=fin['ev']['w'])),
               auc_gbm_vs_label=float(roc_auc_score(fin['ev']['y'], sc, sample_weight=fin['ev']['w'])), n_leaves=int(t.get_n_leaves()))
    return txt, fid


def keum_z(i, a):
    sh = Wd[i].toarray().ravel(); sh = sh[sh > 0]
    B_, C_ = sh.max(), sh.std(); Nm = int(np.sum(np.isclose(sh, B_)))
    return (0.0 if C_ == 0 else (a - B_) / (C_ / Nm)), B_, C_, Nm


def grade_of(z):
    return np.where(z > -1, 1, np.where(z > -2, 2, np.where(z > -3, 3, 4)))


def dose_rows(Xs, S, ii, names):
    """Slot rows with has_e_L3 = 1 of a SHAP sample: slot, dose share, Keum z, grade and the SHAP of the slot's flags / of all slot features (the unit of the dose analysis),
    plus the sample's (dose_sum_with_e, its SHAP) pairs. Used on out-of-fold SHAP of CV runs (train side) and on the test SHAP of the final model."""
    ix = {n: j for j, n in enumerate(names)}
    slot_cols = {k: [j for j, n in enumerate(names) if n.startswith(f's{k}_')] for k in range(1, NSLOT + 1)}
    recs = []
    for k in range(1, NSLOT + 1):
        has = Xs[:, ix[f's{k}_has_e_L3']] > 0
        for r in np.where(has & ~np.isnan(Xs[:, ix[f's{k}_dose_share']]))[0]:
            a = Xs[r, ix[f's{k}_dose_share']]
            z, B_, C_, Nm = keum_z(ii[r], a)
            recs.append((k, a, z, B_, C_, Nm, S[r, ix[f's{k}_has_e_L1']] + S[r, ix[f's{k}_has_e_L3']], S[r, ix[f's{k}_dose_share']],
                         Xs[r, ix[f's{k}_n_mono_ind']], Xs[r, ix['agg_n_herbs_with_e_L3']], S[r, slot_cols[k]].sum(), ii[r]))
    D = pd.DataFrame(recs, columns=['slot', 'share', 'z', 'B', 'C', 'Nmax', 'shap_has_e', 'shap_dose', 'n_mono', 'n_share_e', 'shap_slot', 'f'])
    D['grade'] = np.where(D.C == 0, 1, grade_of(D.z.values))
    D['E2'] = D.shap_has_e + D.shap_dose
    jd = ix['dose_sum_with_e']
    return D, pd.DataFrame({'x': Xs[:, jd], 'shap': S[:, jd], 'f': ii})


def best_steps(x, e, nstep, ngrid=40):
    """data-driven piecewise-constant fit of e on x with nstep thresholds (exhaustive over a percentile grid); returns thresholds and R^2."""
    qs = np.unique(np.quantile(x, np.linspace(0.03, 0.97, ngrid)))
    tot = ((e - e.mean()) ** 2).sum()
    best = (-1, None)
    for ths in itertools.combinations(qs, nstep):
        g = np.searchsorted(np.array(ths), x, side='right')
        r2 = sum(((g == k).sum() * (e[g == k].mean() - e.mean()) ** 2) for k in np.unique(g)) / tot
        if r2 > best[0]:
            best = (r2, ths)
    return best[1], float(best[0])


def fast_steps(x, e, nstep, ngrid=40):
    """Same search as best_steps (exhaustive over the same percentile grid, same group convention) from cumulative sums of the sorted values: a combination costs O(nstep).
    selftest checks it against best_steps; it makes the nested train CV of the dose rules affordable."""
    qs = np.unique(np.quantile(x, np.linspace(0.03, 0.97, ngrid)))
    o = np.argsort(x, kind='stable')
    xs, cs = x[o], np.concatenate([[0.0], np.cumsum(np.asarray(e, np.float64)[o])])
    pos = np.searchsorted(xs, qs, side='left')                       # number of values below each grid point = start of the group above it
    cmb = np.array(list(itertools.combinations(range(len(qs)), nstep)))
    B = np.concatenate([np.zeros((len(cmb), 1), int), pos[cmb], np.full((len(cmb), 1), len(x))], 1)
    cnt, sm = np.diff(B, axis=1), cs[B[:, 1:]] - cs[B[:, :-1]]
    ssb = np.where(cnt > 0, sm ** 2 / np.maximum(cnt, 1), 0.0).sum(1) - cs[-1] ** 2 / len(x)
    i = int(np.argmax(ssb))
    return tuple(qs[cmb[i]]), float(ssb[i] / ((e - e.mean()) ** 2).sum())


def plot_all(fins, gd, cv, dthr):
    # test metrics: dots with 95% lineage-bootstrap CIs (seed mean for the learners), read from test_metrics.tsv so the figure carries the committed numbers
    tm_ = pd.read_csv(f'{S3}/test_metrics.tsv', sep='\t')
    tm_ = tm_[tm_.model_set == 'B/b']
    if len(tm_):
        meths = [mm_ for mm_ in ('freq', 'ctx', 'hepm_like', 'lr', 'lgb', 'cb') if mm_ in set(tm_.method)]
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
        for a_, (m_, lab) in zip(ax, (('roc', 'pooled ROC-AUC'), ('ap', 'pooled PR-AUC'), ('mf', 'mean per-formula AUC'))):
            r_ = [tm_[(tm_.method == mm_) & (tm_.metric == m_)].iloc[0] for mm_ in meths]
            v = np.array([x.value for x in r_]); lo = np.array([x.lo for x in r_]); hi = np.array([x.hi for x in r_])
            a_.errorbar(range(len(v)), v, yerr=[np.clip(v - lo, 0, None), np.clip(hi - v, 0, None)], fmt='o', color='#4c78a8', capsize=3, ms=4)
            a_.set_xticks(range(len(v))); a_.set_xticklabels(meths); a_.set_title(f'Model B, set (b), test: {lab} (seed mean, 95% CI)', fontsize=9)
            pad_ = 0.05 * (hi.max() - lo.min()); a_.set_ylim(lo.min() - pad_, hi.max() + pad_)
        plt.tight_layout(); plt.savefig(f'{S3}/fig_test_metrics.png', dpi=110); plt.close()
    # group drops
    if gd is not None and len(gd):
        keys = sorted(set(gd.model_set))
        fig, ax = plt.subplots(len(keys), 2, figsize=(11, 3.2 * len(keys)), squeeze=False)
        for r, k in enumerate(keys):
            for c, met in enumerate(('mf', 'ap')):
                d = gd[gd.model_set == k]
                for off, ln in ((-0.2, 'lgb'), (0.2, 'lr')):
                    dd = d[d.learner == ln].set_index('group').reindex(GROUPS).dropna(subset=[f'drop_{met}'])
                    xs = [GROUPS.index(g_) + off for g_ in dd.index]
                    ax[r, c].errorbar(xs, dd[f'drop_{met}'], yerr=[np.clip(dd[f'drop_{met}'] - dd[f'drop_{met}_lo'], 0, None), np.clip(dd[f'drop_{met}_hi'] - dd[f'drop_{met}'], 0, None)], fmt='o', label=LN[ln], capsize=2)
                ax[r, c].axhline(0, color='k', lw=.5); ax[r, c].set_xticks(range(len(GROUPS))); ax[r, c].set_xticklabels(GROUPS, rotation=30, fontsize=8)
                ax[r, c].set_title(f'{k}: test drop in {"per-formula AUC" if met=="mf" else "PR-AUC"} when group removed', fontsize=8); ax[r, c].legend(fontsize=7)
        plt.tight_layout(); plt.savefig(f'{S3}/fig_group_drops.png', dpi=110); plt.close()
    # SHAP global bars + dependence
    for (m, s), fin in fins.items():
        names = fin['names']
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        for a, ln in zip(ax, ('lgb', 'cb')):
            rec = fin['runs'].get((ln, 0))
            if rec is None or 'shap_abs' not in rec:
                continue
            tdf = pd.Series(rec['shap_abs'], index=names).groupby(stype).sum().sort_values(ascending=False).head(20)[::-1]
            a.barh(range(len(tdf)), tdf.values, color='#4c78a8'); a.set_yticks(range(len(tdf))); a.set_yticklabels(tdf.index, fontsize=7)
            a.set_title(f'{m}/{s} {LN[ln]}: mean |SHAP| on test (slot features summed over slots)', fontsize=8)
        plt.tight_layout(); plt.savefig(f'{S3}/fig_shap_global_{m}_{s}.png', dpi=110); plt.close()
        rec = fin['runs'].get(('lgb', 0))
        if rec is not None and 'shap' in rec:
            top = np.argsort(-rec['shap_abs'])[:6]
            fig, ax = plt.subplots(2, 3, figsize=(13, 7))
            Xs = fin['Xev'][rec['shap_idx']]
            sub = np.random.default_rng(1).choice(len(Xs), min(15000, len(Xs)), replace=False)
            for a, j in zip(ax.ravel(), top):
                a.scatter(Xs[sub, j], rec['shap'][sub, j], s=2, alpha=.3, color='#4c78a8')
                a.set_xlabel(names[j], fontsize=8); a.set_ylabel('SHAP (log-odds)', fontsize=8)
            plt.tight_layout(); plt.savefig(f'{S3}/fig_shap_dependence_{m}_{s}.png', dpi=110); plt.close()
    # stability
    for (m, s), c in cv.items():
        if c is None or not len(c['shap_cv']):
            continue
        fdf = c['shap_cv']
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        for ln, col in (('lgb', '#4c78a8'), ('cb', '#f58518')):
            d = fdf[fdf.learner == ln].assign(t=lambda x: x.feature.map(stype)).groupby('t').agg(sh=('mean_abs_shap_cv', 'sum')).sort_values('sh', ascending=False).head(15)[::-1]
            ax[0].barh(np.arange(len(d)) + (0.2 if ln == 'cb' else -0.2), d.sh, height=.4, color=col, label=LN[ln]); ax[0].set_yticks(range(len(d))); ax[0].set_yticklabels(d.index, fontsize=7)
        ax[0].legend(fontsize=7); ax[0].set_title(f'{m}/{s}: mean |SHAP| over CV runs (top 15 by LightGBM or CatBoost order shown per series)', fontsize=7)
        d = fdf[fdf.learner == 'lgb'].sort_values('top15_share', ascending=False).head(20)[::-1]
        ax[1].barh(range(len(d)), d.top15_share, color='#4c78a8'); ax[1].set_yticks(range(len(d))); ax[1].set_yticklabels(d.feature, fontsize=7)
        ax[1].axvline(.8, color='k', lw=.6); ax[1].set_title('share of CV runs with feature in top 15 (LightGBM)', fontsize=8)
        plt.tight_layout(); plt.savefig(f'{S3}/fig_stability_{m}_{s}.png', dpi=110); plt.close()
    # dose threshold
    if dthr is not None:
        D, TB, res = dthr
        fig, ax = plt.subplots(1, 3, figsize=(14, 4))
        d = TB[TB.by == 'dose_share_decile']; ax[0].errorbar(d.x_mean, d.mean_shap_has_e, yerr=1.96 * d.se, fmt='o-', capsize=2); ax[0].set_xlabel('slot dose share (decile means)')
        d = TB[TB.by == 'keum_z']; ax[1].errorbar(range(len(d)), d.mean_shap_has_e, yerr=1.96 * d.se, fmt='o-', capsize=2); ax[1].set_xticks(range(len(d))); ax[1].set_xticklabels(d.bin, rotation=30, fontsize=6)
        ax[1].set_xlabel('Keum z = (A-B)/(C/Nmax)')
        sl_ = pd.read_csv(f'{S3}/dose_slot_by_seed.tsv', sep='\t')
        for sd_, off_ in zip(sorted(set(sl_.seed)), (-0.18, 0, 0.18)):
            q_ = sl_[sl_.seed == sd_]; ax[2].errorbar(q_.slot + off_, q_.mean_shap_has_e, yerr=1.96 * q_.se, fmt='o-', ms=3, lw=0.8, capsize=2, label=f'seed {sd_}')
        ax[2].set_xticks(range(1, NSLOT + 1)); ax[2].legend(fontsize=6)
        ax[2].set_xlabel('slot (1 = largest dose share)'); ax[2].set_title("which slot's has_e a model uses varies by seed (correlated features)", fontsize=7)
        for a in ax:
            a.set_ylabel('mean SHAP of has_e flags (log-odds), rows with has_e_L3=1', fontsize=7)
        # the rule chosen on train (largest held-out train R^2) for the has_e-flag measure, drawn on the panel of its variable; Keum grade-1 boundary (median share) for reference
        dtt = pd.read_csv(f'{S3}/dose_threshold_train_test.tsv', sep='\t')
        ch = dtt[(dtt.measure == 'shap_has_e') & dtt.chosen_on_train]
        if len(ch):
            ch = ch.iloc[0]
            if ch.rule.endswith('on share'):
                for k_, t_ in enumerate(float(x) for x in str(ch.thresholds).split(';')):
                    ax[0].axvline(t_, color='#d62728', ls='--', lw=1, label='train-chosen rule thresholds' if k_ == 0 else None)
            ax[0].axvline(res['median_keum_grade1_boundary_share_test'], color='0.4', ls=':', lw=1, label='Keum grade-1 boundary (median)')
            ax[0].legend(fontsize=6)
            ax[0].set_title(f'train-chosen rule (has_e measure): {ch.rule}, thresholds {ch.thresholds}', fontsize=7)
        plt.tight_layout(); plt.savefig(f'{S3}/fig_dose_threshold.png', dpi=110); plt.close()



# ====================================================================== report helpers: seed-aware contrasts and claims
def claim_of(c):
    """An effect is described only when the CI of the seed-mean contrast excludes 0 AND the sign holds in every seed."""
    ex = c['lo'] > 0 or c['hi'] < 0
    if c['n_seeds'] == 1:               # one seed: the sign condition is empty, so the verdict is weaker and gets its own words (audit H4)
        return 'CI excludes 0 (1 seed)' if ex else 'not distinguishable from 0 (1 seed)'
    if ex:
        return 'supported' if c['n_seeds_same_sign'] == c['n_seeds'] else 'CI excludes 0, sign differs across seeds'
    return 'not distinguishable from 0'


def seed_contrast(RA, RB, mm):
    """RA, RB: per-seed lists of evaluate() results of the two methods (paired draws: the same lineage-resampling weights W in every one).
    Returns the seed-mean difference, the 95% lineage-bootstrap CI of the seed mean (draw-wise mean over seeds of the paired differences), the per-seed points and the claim."""
    pts = np.array([a[mm] - b[mm] for a, b in zip(RA, RB)])
    dr = np.mean([a[mm + 'B'] - b[mm + 'B'] for a, b in zip(RA, RB)], axis=0)
    lo, hi = ci(dr)
    per = [ci(a[mm + 'B'] - b[mm + 'B']) for a, b in zip(RA, RB)]
    c = dict(value=float(pts.mean()), lo=lo, hi=hi, seed_values=';'.join(f'{x:+.4f}' for x in pts), seed_sd=float(pts.std()), n_seeds=len(pts),
             n_seeds_same_sign=int((np.sign(pts) == np.sign(pts.mean())).sum()), n_seeds_ci_excl0=int(sum(l_ > 0 or h_ < 0 for l_, h_ in per)))
    c['claim'] = claim_of(c)
    return c


def seed_level(RS, mm):
    pts = np.array([r[mm] for r in RS])
    lo, hi = ci(np.mean([r[mm + 'B'] for r in RS], axis=0))
    return dict(value=float(pts.mean()), lo=lo, hi=hi, seed_values=';'.join(f'{x:.4f}' for x in pts), seed_sd=float(pts.std()), n_seeds=len(pts))


def runs_of(fin, k):
    """evaluate() results of learner k over the available seeds (0, 1, 2)."""
    return [fin['runs'][(k, sd)]['res'] for sd in (0, 1, 2) if (k, sd) in fin['runs']]


def report_test(fins):
    rows, drows, srows = [], [], []
    for (m, s), fin in fins.items():
        tag = f'{m}/{s}'
        R = {k: runs_of(fin, k) for k in ('lgb', 'cb', 'lr')}
        R = {k: v for k, v in R.items() if v}
        base = {bn: [fin['base'][bn]] for bn in BASES}
        for k, RS in list(R.items()) + list(base.items()):
            for mm in ('roc', 'ap', 'mf'):
                c = seed_level(RS, mm)
                rows.append(dict(model_set=tag, method=k, metric=mm, **c, n_valid_formulas=RS[0]['n_valid_formulas'], n_rows=RS[0]['n_rows'], n_pos=RS[0]['n_pos']))
        comps = [(k, bn) for bn in BASES for k in R] + [('lgb', 'lr'), ('cb', 'lr'), ('lgb', 'cb'), ('ctx', 'freq'), ('hepm_like', 'freq')]
        for a, b in comps:
            RA, RB = R.get(a) or base.get(a), R.get(b) or base.get(b)
            if RA is None or RB is None:
                continue
            n = max(len(RA), len(RB)); RA = RA if len(RA) == n else RA * n; RB = RB if len(RB) == n else RB * n
            for mm in ('roc', 'ap', 'mf'):
                c = seed_contrast(RA, RB, mm)
                drows.append(dict(model_set=tag, comparison=f'{a} - {b}', metric=mm, diff=c.pop('value'), **c, excludes_0=bool(c['lo'] > 0 or c['hi'] < 0)))
    cmap = {f'{m}/{s}': cfgstr(fin) for (m, s), fin in fins.items()}
    dm, dd = pd.DataFrame(rows), pd.DataFrame(drows)
    dm['config'] = dm.model_set.map(cmap); dd['config'] = dd.model_set.map(cmap)
    tsv(dm, 'test_metrics'); tsv(dd, 'test_diffs')
    tsv(pd.DataFrame([dict(model_set=k, config=v, **{kk: vv for kk, vv in (fins[tuple(k.split('/'))].get('config') or {}).items()}) for k, v in cmap.items()]), 'run_configs')
    # Model A vs Model B on the same (fully dosed) test rows (seed 0 scores)
    ab = []
    for s in ('b', 'a'):
        fa, fb = fins.get(('A', s)), fins.get(('B', s))
        if fa is None or fb is None:
            continue
        sub = FD[fb['ev']['ii']] > 0
        assert np.array_equal(fb['ev']['ii'][sub], fa['ev']['ii']) and np.array_equal(fb['ev']['vv'][sub], fa['ev']['vv'])
        e = fa['ev']; W = boot_w(len(np.unique(fam_id[e['ii']])), 2000, SEED + 7)
        for k in ('lgb', 'cb', 'lr'):
            if (k, 0) not in fa['runs'] or (k, 0) not in fb['runs']:
                continue
            ra = evaluate(fa['runs'][(k, 0)]['score'], e['ii'], e['y'], e['w'], W)
            rb = evaluate(fb['runs'][(k, 0)]['score'][sub], e['ii'], e['y'], e['w'], W)
            for lab, r in (('A', ra), ('B_on_A_rows', rb)):
                ab += [dict(r_, set=s, learner=k, model=lab) for r_ in met_rows('', k, r)]
            for mm, v in diff(ra, rb).items():
                ab.append(dict(set=s, learner=k, model='A - B_on_A_rows', metric=mm, value=v['d'], lo=v['lo'], hi=v['hi']))
        for bn in BASES:
            rr = evaluate(fb['base_score'][bn][sub], e['ii'], e['y'], e['w'], W)
            ab += [dict(r_, set=s, learner=bn, model='baseline_on_A_rows') for r_ in met_rows('', bn, rr)]
    if ab:
        tsv(pd.DataFrame(ab).drop(columns=['model_set', 'method'], errors='ignore'), 'test_A_vs_B_same_rows')


H3_CONTRASTS = (('M2', 'M1'), ('M2p', 'M2'), ('M3', 'M2p'), ('M3', 'M2'), ('M3', 'M1'), ('M2b', 'M2'))


def ablation_rows(fin, s, label=None, only_seeds=None):
    """M1 / M2 / M2b / M2p / M3 levels and the contrasts M2-M1, M2p-M2, M3-M2p (cross-slot term), M3-M2 (every interaction; the contrast the earlier analysis called the combination effect), M3-M1, M2b-M2, per variant,
    as seed means with CIs, seed values and claims; plus the constraint (tree path) checks."""
    rows, checks = [], []
    ab = fin.get('ablation') or {}
    seeds = sorted({k[2] for k in ab if only_seeds is None or k[2] in only_seeds})
    if not ab or 0 not in seeds:
        return rows, checks
    for variant in list(VARIANTS) + list(KEEP_ONLY):
        for k in ('M1', 'M2', 'M2b', 'M2p', 'M3'):
            RS = [ab[(variant, k, sd)]['res'] for sd in seeds if ab.get((variant, k, sd))]
            for mm in (('roc', 'ap', 'mf') if RS else ()):
                rows.append(dict(split=label, set=s, variant=variant, quantity=k, metric=mm, **seed_level(RS, mm)))
        for a_, b_ in H3_CONTRASTS:
            sds = [sd for sd in seeds if ab.get((variant, a_, sd)) and ab.get((variant, b_, sd))]
            if not sds:
                continue
            RA, RB = [ab[(variant, a_, sd)]['res'] for sd in sds], [ab[(variant, b_, sd)]['res'] for sd in sds]
            for mm in ('roc', 'ap', 'mf'):
                rows.append(dict(split=label, set=s, variant=variant, quantity=f'{a_} - {b_}', metric=mm, **seed_contrast(RA, RB, mm)))
        for sd in seeds:
            for k in CONSTRAINED:
                if ab.get((variant, k, sd)):
                    checks.append(dict(split=label, set=s, variant=variant, model=k, seed=sd, **ab[(variant, k, sd)]['check']))
    return rows, checks


def report_ablation(fins):
    rows, checks = [], []
    for (m, s), fin in fins.items():
        r_, c_ = ablation_rows(fin, s, 'lineage')
        rows += [dict(x, config=cfgstr(fin)) for x in r_]; checks += [dict(x, config=cfgstr(fin)) for x in c_]
    if rows:
        tsv(pd.DataFrame(rows), 'ablation_M1_M2_M2p_M3')
        tsv(pd.DataFrame(checks), 'ablation_constraint_check')


def report_h1(fins):
    """H1 (herb indications carry information beyond frequency) with the correct comparator (audit F3): frequency + indication fields + formula fields only (indic_formula, no
    herb-indication feature; f_n_herbs and f_fully_dosed stay in the formula fields). The earlier 'no corpus statistics' contrast kept ind_freq and the indication fields; it is the row (no_nbhd_stats vs freq) here, renamed."""
    rows = []
    comps = [('indic_formula over frequency alone', ('indic_formula',), 'freq'), ('no_nbhd_stats over frequency alone (earlier "nostats" contrast)', ('no_nbhd_stats',), 'freq'),
             ('full over frequency alone', ('full',), 'freq'),
             ('monograph-derived features (slot, aggregate, dose; no_nbhd_stats) over the indic_formula comparator', ('no_nbhd_stats',), ('indic_formula',)),
             ('all features (monograph-derived + co-occurrence-derived) over the indic_formula comparator', ('full',), ('indic_formula',)),
             ('co-occurrence-derived statistics (neighbourhood/pair/efficacy/herb-profile) over no_nbhd_stats', ('full',), ('no_nbhd_stats',))]
    for (m, s), fin in fins.items():
        ab = fin.get('ablation') or {}
        if m != 'A' or not ab:
            continue
        seeds = sorted({k[2] for k in ab})
        for lab, (va,), vb in comps:
            for mk in ('M1', 'M3'):
                RA = [ab[(va, mk, sd)]['res'] for sd in seeds if ab.get((va, mk, sd))]
                RB = [fin['base']['freq']] * len(RA) if vb == 'freq' else [ab[(vb[0], mk, sd)]['res'] for sd in seeds if ab.get((vb[0], mk, sd))]
                if not RA or len(RA) != len(RB):
                    continue
                for mm in ('roc', 'ap', 'mf'):
                    rows.append(dict(set=s, contrast=lab, learner={'M1': 'LogReg', 'M3': 'LightGBM'}[mk], metric=mm, **seed_contrast(RA, RB, mm), config=cfgstr(fin)))
    if rows:
        tsv(pd.DataFrame(rows), 'h1_comparators')


LSZ = np.bincount(fam_id)[fam_id]                      # analysis-set lineage size of every formula = number of analysis formulas in its lineage
SIZE_STRATA = (('1', 1, 1), ('2-5', 2, 5), ('6-20', 6, 20), ('>20', 21, 10 ** 9))


def report_size_strata(fins):
    """Evaluation only, declared before the test scoring (nothing is selected on it): test AUC (and the M3 - M2p cross-slot contrast, M2p - M2, M2 - M1 for Model A) within
    strata of the test lineage's size (number of analysis formulas in the lineage: 1, 2-5, 6-20, > 20). Lineage bootstrap inside each stratum (CI only with >= 10 lineages)."""
    rows = []
    for (m, s), fin in fins.items():
        e = fin['ev']; sz = LSZ[e['ii']]; ab = fin.get('ablation') or {}
        for lab, lo, hi in SIZE_STRATA:
            mk = (sz >= lo) & (sz <= hi)
            ii_, y_, w_ = e['ii'][mk], e['y'][mk], e['w'][mk]
            fu = len(np.unique(fam_id[ii_]))
            info = dict(model_set=f'{m}/{s}', size_stratum=lab, n_test_lineages=fu, n_test_formulas=int(len(np.unique(ii_))), n_rows=int(mk.sum()), n_pos=int(y_.sum()))
            if fu < 10 or y_.sum() < 10:
                rows.append(dict(info, quantity='level', method='(too few lineages or positives)')); continue
            W = boot_w(fu, 2000, SEED + 7)
            res = {bn: [evaluate(fin['base_score'][bn][mk], ii_, y_, w_, W)] for bn in BASES}
            for k in ('lr', 'lgb', 'cb'):
                sds = [sd for sd in (0, 1, 2) if (k, sd) in fin['runs']]
                if sds:
                    res[k] = [evaluate(fin['runs'][(k, sd)]['score'][mk], ii_, y_, w_, W) for sd in sds]
            for k, RS in res.items():
                for mm in ('roc', 'ap', 'mf'):
                    rows.append(dict(info, quantity='level', method=k, metric=mm, **seed_level(RS, mm), few_lineages=bool(fu < 30)))
            cmp_ = [('lgb', 'lr'), ('lgb', 'freq'), ('lgb', 'ctx'), ('lr', 'freq')]
            for a_, b_ in cmp_:
                if a_ in res and b_ in res:
                    RA, RB = res[a_], res[b_]; n = max(len(RA), len(RB)); RA = RA if len(RA) == n else RA * n; RB = RB if len(RB) == n else RB * n
                    for mm in ('roc', 'ap', 'mf'):
                        rows.append(dict(info, quantity='contrast', method=f'{a_} - {b_}', metric=mm, **seed_contrast(RA, RB, mm), few_lineages=bool(fu < 30)))
            if m == 'A' and ab:
                ar = {k: [evaluate(ab[('full', k, sd)]['score'][mk], ii_, y_, w_, W) for sd in (0, 1, 2) if ab.get(('full', k, sd))] for k in ('M1', 'M2', 'M2p', 'M3')}
                for a_, b_ in (('M2', 'M1'), ('M2p', 'M2'), ('M3', 'M2p'), ('M3', 'M2')):
                    if ar[a_] and len(ar[a_]) == len(ar[b_]):
                        for mm in ('roc', 'ap', 'mf'):
                            rows.append(dict(info, quantity='contrast', method=f'{a_} - {b_} (full features)', metric=mm, **seed_contrast(ar[a_], ar[b_], mm), few_lineages=bool(fu < 30)))
    if rows:
        tsv(pd.DataFrame(rows), 'lineage_size_strata')


def report_ablation_strata(fins):
    """M2 - M1, M2p - M2 and M3 - M2p within Korean / Chinese books and the three biggest books (seed means): is the single-herb / cross-herb split the same in both book classes?
    The Korean / Chinese replication is the acceptance criterion of a rule."""
    rows = []
    for (m, s), fin in fins.items():
        ab = fin.get('ablation') or {}
        if m != 'A' or not ab:
            continue
        e = fin['ev']
        for sn, mk in strata_of(fin).items():
            fu = len(np.unique(fam_id[e['ii'][mk]]))
            if fu < 30 or e['y'][mk].sum() < 20:
                continue
            W = boot_w(fu, 2000, SEED + 7)
            for variant in ('full', 'noctx'):
                ar = {k: [evaluate(ab[(variant, k, sd)]['score'][mk], e['ii'][mk], e['y'][mk], e['w'][mk], W) for sd in (0, 1, 2) if ab.get((variant, k, sd))] for k in ('M1', 'M2', 'M2p', 'M3')}
                for a_, b_ in (('M2', 'M1'), ('M2p', 'M2'), ('M3', 'M2p'), ('M3', 'M2')):
                    if ar[a_] and len(ar[a_]) == len(ar[b_]):
                        for mm in ('roc', 'ap', 'mf'):
                            rows.append(dict(set=s, stratum=sn, variant=variant, contrast=f'{a_} - {b_}', metric=mm, **seed_contrast(ar[a_], ar[b_], mm),
                                             n_test_pos=int(e['y'][mk].sum()), n_families=fu, config=cfgstr(fin)))
    if rows:
        tsv(pd.DataFrame(rows), 'ablation_by_stratum')


def report_sensitivity():
    """Main test metrics and the contrasts under four splits (sets (b), seed 0, LightGBM and LR): the primary lineage split (Jaccard >= 0.8), Jaccard >= 0.9, the name-family split, and the
    size3rule split (pairs of formulas with >= 3 herbs only, as in the earlier analysis: shows what linking 1-2-herb formulas changed)."""
    mrows, arows = [], []
    for label, suf in (('lineage_0.8 (primary)', ''), ('lineage_0.9', '_lin09'), ('family', '_fam'), ('size3rule_0.8', '_size3rule')):
        for m in ('B', 'A'):
            f = f'{WORK}/final_{m}_b{suf}.pkl'
            if not os.path.exists(f):
                continue
            fin = pickle.load(open(f, 'rb'))
            meth = [(b, [fin['base'][b]]) for b in BASES] + [(k, [fin['runs'][(k, 0)]['res']]) for k in ('lr', 'lgb') if (k, 0) in fin['runs']]
            for k, RS in meth:
                for mm in ('roc', 'ap', 'mf'):
                    r = RS[0]
                    mrows.append(dict(split=label, model=m, method=k, metric=mm, value=r[mm], lo=ci(r[mm + 'B'])[0], hi=ci(r[mm + 'B'])[1], n_test_rows=r['n_rows'],
                                      n_test_pos=r['n_pos'], n_valid_formulas=r['n_valid_formulas'], config=cfgstr(fin)))
            R_ = dict(meth)
            for a_, b_ in (('lgb', 'lr'), ('lgb', 'freq'), ('lgb', 'ctx'), ('lgb', 'hepm_like')):
                if a_ in R_ and b_ in R_:
                    for mm, v in diff(R_[a_][0], R_[b_][0]).items():
                        mrows.append(dict(split=label, model=m, method=f'{a_} - {b_}', metric=mm, value=v['d'], lo=v['lo'], hi=v['hi']))
            if m == 'A':
                r_, _ = ablation_rows(fin, 'b', label, only_seeds=(0,))        # every split row uses seed 0 only (the sensitivity runs have one seed)
                arows += [dict(x, config=cfgstr(fin)) for x in r_]
    if mrows:
        tsv(pd.DataFrame(mrows), 'sensitivity_split_test_metrics')
    if arows:
        tsv(pd.DataFrame(arows), 'sensitivity_split_ablation')



def report_strata(fins):
    """Test metrics and contrasts within Korean / Chinese books and the three biggest books (seed means, lineage bootstrap within the stratum)."""
    rows = []
    for (m, s), fin in fins.items():
        e = fin['ev']
        for sn, mk in strata_of(fin).items():
            fu = len(np.unique(fam_id[e['ii'][mk]]))
            if fu < 30 or e['y'][mk].sum() < 20:
                continue
            W = boot_w(fu, 2000, SEED + 7)
            res = {bn: [evaluate(fin['base_score'][bn][mk], e['ii'][mk], e['y'][mk], e['w'][mk], W)] for bn in BASES}
            for k in ('lr', 'lgb', 'cb'):
                sds = [sd for sd in (0, 1, 2) if (k, sd) in fin['runs']]
                if sds:
                    res[k] = [evaluate(fin['runs'][(k, sd)]['score'][mk], e['ii'][mk], e['y'][mk], e['w'][mk], W) for sd in sds]
            for k, RS in res.items():
                for mm in ('roc', 'ap', 'mf'):
                    rows.append(dict(model_set=f'{m}/{s}', stratum=sn, method=k, quantity='level', metric=mm, **seed_level(RS, mm)))
            for a, b in (('lgb', 'lr'), ('lgb', 'freq'), ('lgb', 'hepm_like'), ('lgb', 'ctx'), ('lr', 'freq')):
                if a in res and b in res:
                    RA, RB = res[a], res[b]; n = max(len(RA), len(RB)); RA = RA if len(RA) == n else RA * n; RB = RB if len(RB) == n else RB * n
                    for mm in ('roc', 'ap', 'mf'):
                        rows.append(dict(model_set=f'{m}/{s}', stratum=sn, method=f'{a} - {b}', quantity='diff', metric=mm, **seed_contrast(RA, RB, mm)))
    if rows:
        tsv(pd.DataFrame(rows), 'test_by_stratum')

def report_cv_contrasts():
    """H3 / H1 contrasts in the 5-fold x 3-seed CV on train lineages (Model A, sets (b) and (c); point values per run, no bootstrap): mean, sd over the 15 runs, sd of the 3 seed means,
    share of runs with the sign of the mean. Replication evidence on train only; the test CIs are in ablation_M1_M2_M2p_M3.tsv. Set (c) and the contrasts of the models added after review
    (round 1: M2g, M2s, M2nd, from the cvextra runs, paired with the M2' of the same fold) carry the column `added`."""
    allrows = []
    for setname in ('b', 'c'):
        cvs = load_cv('A', setname)
        if not cvs or not any(c.get('ablation') for c in cvs):
            continue
        pairs = [(('full', 'M2'), ('full', 'M1')), (('full', 'M2p'), ('full', 'M2')), (('full', 'M3'), ('full', 'M2p')), (('full', 'M3'), ('full', 'M2')), (('full', 'M3'), ('full', 'M1')),
                 (('no_nbhd_stats', 'M3'), ('indic_formula', 'M3')), (('no_nbhd_stats', 'M1'), ('indic_formula', 'M1')), (('no_nbhd_stats', 'M3'), 'freq'), (('no_nbhd_stats', 'M1'), 'freq'),
                 (('full', 'M3'), ('indic_formula', 'M3')), (('full', 'M1'), ('indic_formula', 'M1')), (('indic_formula', 'M3'), 'freq'), (('indic_formula', 'M1'), 'freq'), (('full', 'M3'), 'freq')]
        recs = []
        for c in cvs:
            ab = c['ablation']
            sd = sorted({k[2] for k in ab})[0]
            for (a_, b_) in pairs:
                if (a_[0], a_[1], sd) not in ab or (b_ != 'freq' and (b_[0], b_[1], sd) not in ab):
                    continue
                ra = ab[(a_[0], a_[1], sd)]['res']
                rb = c['base']['freq'] if b_ == 'freq' else ab[(b_[0], b_[1], sd)]['res']
                for mm in ('roc', 'ap', 'mf'):
                    recs.append(dict(contrast=f'{a_[1]}[{a_[0]}] - ' + ('freq' if b_ == 'freq' else f'{b_[1]}[{b_[0]}]'), metric=mm, seed=sd, tag=c['tag'], diff=ra[mm] - rb[mm]))
        # models added after review: cvextra pickles (same seed, same fold)
        by_tag = {c['tag'].replace('cv ', ''): c for c in cvs}
        for f in sorted(glob.glob(f'{WORK}/cvextra_A_{setname}_constraints_s*_f*.pkl')):
            x = pickle.load(open(f, 'rb')); ab = x['ablation']
            sd = sorted({k[2] for k in ab})[0]
            tg = x['tag'].replace('cvx ', '')
            m2p = by_tag.get(tg, {}).get('ablation', {}).get(('full', 'M2p', sd))
            defs = [(('full', 'M2g'), ('full', 'M2')), (('full', 'M2s'), ('full', 'M2')), (('full', 'M2'), ('full', 'M2nd'))]
            for a_, b_ in defs:
                if (a_[0], a_[1], sd) in ab and (b_[0], b_[1], sd) in ab:
                    for mm in ('roc', 'ap', 'mf'):
                        recs.append(dict(contrast=f'{a_[1]}[{a_[0]}] - {b_[1]}[{b_[0]}]', metric=mm, seed=sd, tag=x['tag'], diff=ab[(a_[0], a_[1], sd)]['res'][mm] - ab[(b_[0], b_[1], sd)]['res'][mm], _x=1))
            if m2p is not None and ('full', 'M2s', sd) in ab:
                for mm in ('roc', 'ap', 'mf'):
                    recs.append(dict(contrast="M2p[full] - M2s[full]", metric=mm, seed=sd, tag=x['tag'], diff=m2p['res'][mm] - ab[('full', 'M2s', sd)]['res'][mm], _x=1))
        R = pd.DataFrame(recs)
        for (cn, mm), g in R.groupby(['contrast', 'metric'], sort=False):
            d = g['diff'].values; sm = g.groupby('seed')['diff'].mean().values
            sg = np.sign(d.mean())
            allrows.append(dict(set=setname, contrast=cn, metric=mm, mean=d.mean(), sd_runs=d.std(), sd_seed_means=sm.std(), seed_means=';'.join(f'{x:+.4f}' for x in sm), n_runs=len(d),
                                share_runs_same_sign=float((np.sign(d) == sg).mean()), min=d.min(), max=d.max(), seeds_same_sign=int((np.sign(sm) == sg).sum()), n_seeds=len(sm),
                                added=ADDED if (setname == 'c' or '_x' in g.columns and g['_x'].notna().any()) else ''))
    if allrows:
        tsv(pd.DataFrame(allrows), 'h3_cv_contrasts')


def r2_oos(e, p):
    return 1 - ((e - p) ** 2).sum() / ((e - e.mean()) ** 2).sum()


def step_group(D, xn, ths):
    return np.searchsorted(np.array(ths), D[xn].values, side='right')


def dose_threshold(fins):
    """Dose-threshold analysis (audit F7): thresholds are chosen on TRAIN (out-of-fold SHAP of the CV runs of Model A / set (b) LightGBM) and evaluated on TEST (SHAP of the final
    models) against the FIXED Keum 2021 rules (grade 1 = z > -1; four grades by z), for two effect measures: SHAP of the slot's has_e flags and SHAP summed over the slot's
    features. Every rule's bin effects (bin mean minus train mean) are estimated on train and added to the test mean; the test score is the out-of-sample R^2 of that step function on test slot rows. Lineage bootstrap over test lineages.
    Descriptive bins (dose_effect_bins.tsv) are test-side summaries; nothing is chosen on test."""
    fin = fins[('A', 'b')]
    parts = []
    for f in sorted(glob.glob(f'{WORK}/cv_A_b_s*_f*.pkl')):
        c = pickle.load(open(f, 'rb'))
        for k, rec in c['runs'].items():
            if k[0] == 'lgb' and 'dose_rows' in rec:
                parts.append((rec['dose_rows'].assign(run=os.path.basename(f)), rec['dose_sum'].assign(run=os.path.basename(f))))
    if not parts:
        log('dose threshold: no CV runs with dose rows (train side) yet; skipped')
        return None
    Dtr = pd.concat([p[0] for p in parts], ignore_index=True); Str = pd.concat([p[1] for p in parts], ignore_index=True)
    tests = {sd: (fin['runs'][('lgb', sd)]['dose_rows'], fin['runs'][('lgb', sd)]['dose_sum']) for sd in (0, 1, 2) if ('lgb', sd) in fin['runs'] and 'dose_rows' in fin['runs'][('lgb', sd)]}
    D, Ssum = tests[0]
    rows, res = [], dict(n_train_slot_rows=len(Dtr), n_train_cv_runs=len(parts), n_test_slot_rows=len(D), n_test_formulas=int(len(np.unique(D.f))), n_train_formulas=int(len(np.unique(Dtr.f))),
                         keum_grade_share_test=D.grade.value_counts(normalize=True).sort_index().round(4).to_dict(),
                         median_keum_grade1_boundary_share_test=float(np.median(D.B - D.C / D.Nmax)))
    fl_u, fl = np.unique(fam_id[D.f.values], return_inverse=True); nfl = len(fl_u)
    W = boot_w(nfl, 2000, SEED + 11).astype(np.float64)
    for sd, (Dt, _) in tests.items():                                   # every seed's SHAP sample is the same rows (same features), only the model differs
        assert np.array_equal(Dt.f.values, D.f.values) and np.array_equal(Dt.share.values, D.share.values) and np.array_equal(Dt.slot.values, D.slot.values)
    seeds = sorted(tests)
    # has_e SHAP by slot (1 = largest dose share) for each seed's model, with how often that model splits on the slot's has_e flags (tree dump) and the slot's raw positive rate on all test rows:
    # which slot's has_e a LightGBM uses is its own choice among correlated features, so the by-slot pattern differs between seeds (written to dose_slot_by_seed.tsv)
    ixn = {n: j for j, n in enumerate(fin['names'])}
    ytest = fin['ev']['y']
    agg_ = np.nan_to_num(fin['Xev'][:, ixn['agg_n_herbs_with_e_L3']])
    h1_ = (np.nan_to_num(fin['Xev'][:, ixn['s1_has_e_L3']]) > 0).astype(float)
    sl = []
    for sd in seeds:
        Dt = tests[sd][0]; bst = fin['runs'][('lgb', sd)]['model']
        imp_s, imp_g = bst.feature_importance('split'), bst.feature_importance('gain')
        for k in range(1, NSLOT + 1):
            g = Dt[Dt.slot == k]; a, b = ixn[f's{k}_has_e_L1'], ixn[f's{k}_has_e_L3']
            has = fin['Xev'][:, b] > 0
            sl.append(dict(seed=sd, slot=k, n_shap_rows=len(g), mean_shap_has_e=g.shap_has_e.mean(), se=g.shap_has_e.std() / np.sqrt(max(len(g), 1)), splits_has_e_L1=int(imp_s[a]), splits_has_e_L3=int(imp_s[b]),
                           gain_has_e_L1=float(imp_g[a]), gain_has_e_L3=float(imp_g[b]), n_test_rows_slot_has_e=int(has.sum()), test_pos_rate_slot_has_e=float(ytest[has].mean()),
                           corr_has_e_L3_vs_agg_count=float(np.corrcoef(has.astype(float), agg_)[0, 1]), corr_has_e_L3_vs_slot1_has_e_L3=float(np.corrcoef(has.astype(float), h1_)[0, 1])))
    tsv(pd.DataFrame(sl), 'dose_slot_by_seed')

    def effect_pred(g_tr, g_te, e_tr, e_te_mean):
        """Bin effects (bin mean minus the train mean) learned on train, added to the mean of the scored rows: removes the level difference between the out-of-fold SHAP of the CV models and
        the SHAP of the final models, so the score is about the SHAPE of the effect (which bins differ), not its level."""
        k = int(max(g_tr.max(), g_te.max())) + 1
        n = np.bincount(g_tr, minlength=k); mu = np.where(n > 0, np.bincount(g_tr, weights=e_tr, minlength=k) / np.maximum(n, 1) - e_tr.mean(), 0.0)
        return e_te_mean + mu[g_te]

    # train-side selection (audit H1): nested lineage-grouped 5-fold CV on the train dose rows; thresholds are refitted inside every fold; the rule with the largest held-out R^2 per effect
    # measure is the one that is reported as the headline. Nothing about the choice looks at test.
    lin_tr = fam_id[Dtr.f.values]; ul = np.unique(lin_tr)
    perm = np.random.default_rng(SEED + 23).permutation(ul)
    f_of_ul = np.empty(len(ul), int); f_of_ul[np.searchsorted(ul, perm)] = np.arange(len(perm)) % 5
    fo = f_of_ul[np.searchsorted(ul, lin_tr)]
    SPEC = [(f'train-fitted {ns}-step on {xn}', 'train-fitted', xn, ns) for xn in ('share', 'z') for ns in (1, 3)]
    KEUM1, KEUM4 = 'Keum grade 1 vs rest (z > -1; fixed)', 'Keum four grades (fixed)'
    SPEC += [(KEUM1, 'fixed Keum', 'grade1', 0), (KEUM4, 'fixed Keum', 'grade4', 0)]

    def codes(Dx, xn, th):
        return (Dx.grade.values == 1).astype(int) if xn == 'grade1' else (Dx.grade.values if xn == 'grade4' else np.searchsorted(np.array(th), Dx[xn].values, side='right'))

    rows = []
    for meas in ('shap_has_e', 'shap_slot'):
        etr = Dtr[meas].values.astype(np.float64)
        rules = {}
        for rn, kind, xn, ns in SPEC:
            if kind == 'train-fitted':
                th, r2tr = fast_steps(Dtr[xn].values, etr, ns, 40 if ns == 1 else 30)
                thr_s = ';'.join(f'{t:.3f}' for t in th)
            else:
                th, r2tr, thr_s = None, np.nan, 'z>-1' if xn == 'grade1' else 'z>-1,-2,-3'
            sse = sst = 0.0
            for k in range(5):
                tr_, te_ = fo != k, fo == k
                thk = fast_steps(Dtr[xn].values[tr_], etr[tr_], ns, 40 if ns == 1 else 30)[0] if kind == 'train-fitted' else None
                p = effect_pred(codes(Dtr[tr_], xn, thk), codes(Dtr[te_], xn, thk), etr[tr_], etr[te_].mean())
                sse += ((etr[te_] - p) ** 2).sum(); sst += ((etr[te_] - etr[te_].mean()) ** 2).sum()
            rules[rn] = dict(kind=kind, xn=xn, th=th, thresholds=thr_s, r2_train_insample=r2tr, r2_train_cv=1 - sse / sst)
        tf = [rn for rn in rules if rules[rn]['kind'] == 'train-fitted']
        chosen = max(tf, key=lambda rn: rules[rn]['r2_train_cv'])
        res.setdefault('chosen_on_train', {})[meas] = chosen
        pts, drw = {rn: [] for rn in rules}, {rn: [] for rn in rules}
        for sd in seeds:
            ete = tests[sd][0][meas].values.astype(np.float64)
            n_f = np.bincount(fl, minlength=nfl).astype(float); s1 = np.bincount(fl, weights=ete, minlength=nfl); s2 = np.bincount(fl, weights=ete ** 2, minlength=nfl)
            sst_b = W @ s2 - (W @ s1) ** 2 / (W @ n_f)
            for rn, r in rules.items():
                p = effect_pred(codes(Dtr, r['xn'], r['th']), codes(D, r['xn'], r['th']), etr, ete.mean())
                sse_f = np.bincount(fl, weights=(ete - p) ** 2, minlength=nfl)
                pts[rn].append(dict(r2=1 - ((ete - p) ** 2).sum() / ((ete - ete.mean()) ** 2).sum(), r2B=1 - (W @ sse_f) / sst_b))
        for rn, r in rules.items():
            lv = seed_level(pts[rn], 'r2')
            row = dict(measure=meas, rule=rn, kind=r['kind'], thresholds=r['thresholds'], r2_train_insample=r['r2_train_insample'], r2_train_cv=r['r2_train_cv'], chosen_on_train=bool(rn == chosen),
                       r2_test=lv['value'], lo=lv['lo'], hi=lv['hi'], r2_test_seed_values=lv['seed_values'], r2_test_seedsd=lv['seed_sd'], n_seeds=lv['n_seeds'])
            for kn, tag in ((KEUM1, 'keum_grade1'), (KEUM4, 'keum_4grade')):
                if rn == kn:
                    row.update({f'minus_{tag}': 0.0, f'minus_{tag}_lo': 0.0, f'minus_{tag}_hi': 0.0, f'minus_{tag}_seed_values': '', f'minus_{tag}_n_seeds_same_sign': np.nan, f'minus_{tag}_claim': ''})
                    continue
                c = seed_contrast(pts[rn], pts[kn], 'r2')
                row.update({f'minus_{tag}': c['value'], f'minus_{tag}_lo': c['lo'], f'minus_{tag}_hi': c['hi'], f'minus_{tag}_seed_values': c['seed_values'],
                            f'minus_{tag}_n_seeds_same_sign': c['n_seeds_same_sign'], f'minus_{tag}_claim': c['claim']})
            rows.append(row)
    tsv(pd.DataFrame(rows), 'dose_threshold_train_test')
    # aggregated dose feature: threshold chosen on train out-of-fold SHAP of dose_sum_with_e, test R^2 with train bin means
    ok_tr = Str.x.values > 0
    th, r2tr = fast_steps(Str.x.values[ok_tr], Str['shap'].values[ok_tr].astype(np.float64), 1)
    r2s = []
    for sd in seeds:
        Ss = tests[sd][1]; ok_te = Ss.x.values > 0
        e_ = Ss['shap'].values[ok_te].astype(np.float64)
        p = effect_pred(np.zeros(ok_tr.sum(), int) + (Str.x.values[ok_tr] >= th[0]), (Ss.x.values[ok_te] >= th[0]).astype(int), Str['shap'].values[ok_tr].astype(np.float64), e_.mean())
        r2s.append(float(1 - ((e_ - p) ** 2).sum() / ((e_ - e_.mean()) ** 2).sum()))
    ok_te = Ssum.x.values > 0
    res['dose_sum_with_e'] = dict(train_threshold=float(th[0]), r2_train_insample=r2tr, r2_test_oos=float(np.mean(r2s)), r2_test_oos_seed_values=r2s, n_train=int(ok_tr.sum()), n_test=int(ok_te.sum()),
                                  spearman_test_seed0=float(spearmanr(Ssum.x.values[ok_te], Ssum['shap'].values[ok_te])[0]))
    # descriptive test-side bins
    def binned(col, bins, lab):
        b = pd.cut(D[col], bins, include_lowest=True) if not isinstance(bins, str) else pd.qcut(D[col], 10, duplicates='drop')
        g = D.groupby(b, observed=True).agg(n=('shap_has_e', 'size'), mean_shap_has_e=('shap_has_e', 'mean'), se=('shap_has_e', lambda v: v.std() / np.sqrt(len(v))),
                                            mean_shap_dose=('shap_dose', 'mean'), mean_total=('E2', 'mean'), mean_shap_slot=('shap_slot', 'mean'),
                                            se_slot=('shap_slot', lambda v: v.std() / np.sqrt(len(v))), x_mean=(col, 'mean')).reset_index().rename(columns={col: 'bin'})
        g['bin'] = g['bin'].astype(str); g.insert(0, 'by', lab)
        return g
    tabs = [binned('share', 'q', 'dose_share_decile'), binned('z', [-99, -4, -3, -2, -1, -0.5, 0.01], 'keum_z'), binned('slot', [0, 1, 2, 3, 5, 10], 'slot_rank'),
            binned('n_mono', [-1, 2, 4, 6, 9, 15, 99], 'n_mono_ind_of_slot_herb'), binned('n_share_e', [0, 1, 2, 3, 5, 99], 'n_herbs_with_e_L3')]
    g = D.groupby('grade').agg(n=('shap_has_e', 'size'), mean_shap_has_e=('shap_has_e', 'mean'), mean_total=('E2', 'mean')).reset_index()
    g['bin'] = 'grade ' + g.grade.astype(str); g['by'] = 'keum_grade'
    TB = pd.concat(tabs + [g.drop(columns='grade')], ignore_index=True)
    tsv(TB, 'dose_effect_bins')
    q = pd.qcut(Ssum.x.values[ok_te], 10, duplicates='drop')
    tsv(pd.DataFrame({'x': Ssum.x.values[ok_te], 'shap': Ssum['shap'].values[ok_te]}).groupby(q, observed=True).agg(n=('x', 'size'), x_mean=('x', 'mean'), mean_shap=('shap', 'mean')).reset_index(drop=True), 'dose_sum_effect_bins')
    json.dump(res, open(f'{S3}/dose_threshold.json', 'w'), indent=1, default=float)
    return D, TB, res


def report_selftest():
    """Consistency checks on the code and on the written TSVs (selftest.tsv). Raises if any check fails, after writing the table."""
    rows = []

    def add(name, ok, detail=''):
        rows.append(dict(check=name, passed=bool(ok), detail=detail))
    rng = np.random.default_rng(1)
    x = np.round(rng.normal(size=3000), 1); e = 0.3 * x + rng.normal(size=3000)
    for ns in (1, 3):
        a, b = best_steps(x, e, ns, 12), fast_steps(x, e, ns, 12)
        add(f'fast_steps equals best_steps ({ns}-step, tied values)', np.allclose(a[0], b[0]) and abs(a[1] - b[1]) < 1e-9, f'{a} vs {b}')
    n, nfl = 4000, 30
    fam = rng.integers(0, nfl, n); y = rng.random(n) < 0.06; sc = np.round(rng.normal(size=n) + 1.2 * y, 1); w = np.where(y, 1.0, rng.uniform(1, 20, n))
    Wb = boot_w(nfl, 4, 3)
    rb, ab = exact_boot(sc, y, w, fam, nfl, Wb)
    err = max(max(abs(rb[i] - roc_auc_score(y, sc, sample_weight=w * Wb[i].astype(int)[fam])), abs(ab[i] - average_precision_score(y, sc, sample_weight=w * Wb[i].astype(int)[fam]))) for i in range(4))
    add('exact_boot equals sklearn on replicated resamples (weighted, ties)', err < 1e-9, f'max abs error {err:.2e}')
    # claim rule re-derived from lo / hi / seed values in every TSV that has a claim column
    bad, nchk = [], 0
    for f in sorted(glob.glob(f'{S3}/*.tsv')):
        d = pd.read_csv(f, sep='\t')
        vc = 'value' if 'value' in d.columns else ('diff' if 'diff' in d.columns else None)
        if vc is None or not {'claim', 'lo', 'hi', 'seed_values', 'n_seeds'} <= set(d.columns):
            continue
        for r in d.dropna(subset=['claim']).itertuples():
            v = np.array([float(t) for t in str(r.seed_values).split(';')])
            if len(v) != r.n_seeds or (len(v) > 1 and np.abs(v).min() < 5e-5):
                continue
            ex = r.lo > 0 or r.hi < 0
            if r.n_seeds == 1:
                exp = 'CI excludes 0 (1 seed)' if ex else 'not distinguishable from 0 (1 seed)'
            else:
                exp = ('supported' if (np.sign(v) == np.sign(v.mean())).all() else 'CI excludes 0, sign differs across seeds') if ex else 'not distinguishable from 0'
            nchk += 1
            if exp != r.claim:
                bad.append(f'{os.path.basename(f)}:{r.claim}!={exp}')
    add('claim column re-derived from lo/hi/seed values', not bad, f'{nchk} rows checked; ' + '; '.join(bad[:3]))
    sa = _t('sensitivity_split_ablation')
    add('no single-seed row carries the multi-seed verdict "supported"', sa is None or not ((sa.n_seeds == 1) & (sa.claim == 'supported')).any())
    dt = _t('dose_threshold_train_test')
    if dt is not None:
        ok = True; det = []
        for m_, g in dt.groupby('measure'):
            tf = g[g.kind == 'train-fitted']
            ch = tf[tf.chosen_on_train]
            ok &= len(ch) == 1 and bool((ch.r2_train_cv.iloc[0] >= tf.r2_train_cv.max() - 1e-12))
            det.append(f'{m_}: {ch.rule.iloc[0] if len(ch) else None}')
        add('dose headline rule is the single train-fitted rule with the largest train CV R^2 (no test information)', ok, '; '.join(det))
        add('dose test R^2 lies inside its CI', bool(((dt.r2_test >= dt.lo - 1e-9) & (dt.r2_test <= dt.hi + 1e-9)).all()))
    h1 = _t('h1_comparators')
    add('h1 comparator table: one row per (set, contrast, learner, metric)', h1 is not None and not h1.duplicated(['set', 'contrast', 'learner', 'metric']).any() and set(h1.set) >= {'b', 'c'})
    ck = _t('ablation_constraint_check')
    add('constraint check: no violating path and no mixed-slot path in any M2 / M2prime model', ck is not None and int(ck.n_violating_paths.sum()) == 0 and int(ck.n_paths_mixed_slots.sum()) == 0,
        f'{len(ck)} models' if ck is not None else '')
    add('M2prime models contain global x global and global x slot paths', ck is not None and int(ck[ck.model == 'M2p'].n_paths_global_x_global.min()) > 0 and int(ck[ck.model == 'M2p'].n_paths_global_x_slot.min()) > 0)
    sc_ = _t('split_checks')
    if sc_ is not None:
        cur_ = sc_[(sc_.rule == 'lineage') & (sc_.jaccard == 0.8)]
        add('split: no cross-split pair with Jaccard >= 0.8 and no identical-set twin', int(cur_.cross_pairs_j08.sum()) == 0 and int(cur_.twin_test_formulas_with_train_twin.sum()) == 0)
    for nm in ('equivalence_m3_m2p', 'equivalence_dose_modulation'):
        e_ = _t(nm)
        if e_ is not None:
            add(f'{nm}: within_margin re-derived from the 90% interval and the margin', bool((((e_.lo90 > -e_.margin) & (e_.hi90 < e_.margin)) == e_.within_margin.astype(bool)).all()), f'{len(e_)} rows')
    ho_ = _t('holm_headline_family')
    if ho_ is not None:
        hs_ = ho_.sort_values('p')
        add('Holm adjusted p-values are non-decreasing in p and at least the raw p', bool((np.diff(hs_.holm_p.values) >= -1e-12).all() and (hs_.holm_p.values >= hs_.p.values - 1e-12).all()), f'{len(ho_)} tests')
    rk, pdz, pcv = _t('positive_control_rule_checks'), _t('positive_control_design'), _t('positive_control')
    if rk is not None and pdz is not None:
        top = rk[rk.check == 'candidate search'].iloc[0]
        add('cross-slot positive control: the declared rule is the search winner', top['item'].startswith(f'rank 1: slot {XSLOT[0]} has_e_L3 AND slot {XSLOT[1]} {XSLOT[2]}'), top['item'])
        mx = rk[rk.check.str.startswith('largest |correlation|')].value.iloc[0]
        add('cross-slot positive control: no global feature has |correlation| >= 0.1 with the rule', mx < XSLOT_CRIT['max_corr'], f'max {mx:.4f}')
        ch = pdz[pdz.row_type == 'chosen']
        add('cross-slot positive control: the expected effect at each chosen pi is within 5% of its target', bool((abs(ch.effect - ch.target_effect) <= 0.05 * ch.target_effect + 1e-9).all()), ', '.join(f'{t:g}: {e:.4f}' for t, e in zip(ch.target_effect, ch.effect)))
        add('cross-slot positive control: every target level was refit and tabulated', pcv is not None and set(pcv[pcv.design.str.startswith('cross-slot')].target_effect) == set(XSLOT_TARGETS))
    marks = ['positive_control_design', 'positive_control_rule_checks', 'h1_strata', 'h1_monograph_source', 'h1_transfer', 'repeated_splits', 'holm_headline_family', 'interactions_m2s', 'ladder_contrasts', 'equivalence_m3_m2p', 'oof_covariate_shift', 'dose_variants', 'positive_control', 'split_sensitivity_3seeds']
    miss = [m_ for m_ in marks if _t(m_) is None or 'added' not in _t(m_).columns or not _t(m_).added.astype(str).str.contains('round 1').any()]
    add('tables added after review (round 1) carry the mark in the `added` column', not miss, ', '.join(miss))
    df = pd.DataFrame(rows)
    tsv(df, 'selftest')
    log(f'selftest: {int(df.passed.sum())}/{len(df)} passed' + ('' if df.passed.all() else ' FAILED: ' + '; '.join(df[~df.passed].check)))
    assert df.passed.all(), 'selftest failed'


def report_ci_check():
    """Audit F4 recheck: every point estimate must lie inside its own CI. Scans every result TSV that has a value (or diff) and lo / hi."""
    rows = []
    for f in sorted(glob.glob(f'{S3}/*.tsv')):
        d = pd.read_csv(f, sep='\t')
        vc = 'value' if 'value' in d.columns else ('diff' if 'diff' in d.columns else None)
        if vc is None or 'lo' not in d.columns:
            continue
        x = d.dropna(subset=[vc, 'lo', 'hi'])
        out = x[(x[vc] < x.lo - 1e-9) | (x[vc] > x.hi + 1e-9)]
        rows.append(dict(file=os.path.basename(f), n_rows_with_ci=len(x), n_point_outside_ci=len(out), first_outside=';'.join(f'{r[vc]:.4g}[{r.lo:.4g},{r.hi:.4g}]' for _, r in out.head(3).iterrows())))
    tsv(pd.DataFrame(rows), 'ci_containment_check')
    bad = '; '.join(f'{r["file"]} {r["n_point_outside_ci"]}/{r["n_rows_with_ci"]}' for r in rows if r['n_point_outside_ci'])
    log('CI containment: ' + (bad or 'all point estimates inside their CIs'))




# ====================================================================== summary.md and README section 10, written from the result TSVs (audit F6: no hand-typed numbers)
CLAIM_KO = {'supported': '있음', 'not distinguishable from 0': '0과 구분 안 됨', 'CI excludes 0, sign differs across seeds': '시드 간 부호 다름',
            'CI excludes 0 (1 seed)': '시드 1개: CI가 0 제외', 'not distinguishable from 0 (1 seed)': '시드 1개: 0과 구분 안 됨'}
MET_KO = {'roc': '풀링 ROC-AUC', 'ap': '풀링 PR-AUC', 'mf': '처방별 AUC'}


def _t(name, ext='tsv'):
    f = f'{S3}/{name}.{ext}'
    if not os.path.exists(f):
        return None
    return pd.read_csv(f, sep='\t') if ext == 'tsv' else json.load(open(f))


def _c(v, lo, hi, d=4, sign=True):
    sg = '+' if sign else ''
    return f'{v:{sg}.{d}f} ({lo:{sg}.{d}f}, {hi:{sg}.{d}f})'


def _row(df, **kw):
    if df is None:
        return None
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).values
    r = df[m]
    return r.iloc[0] if len(r) else None


def _md(rows, heads):
    if not len(rows):
        return '(해당 결과 없음)'
    return '\n'.join(['| ' + ' | '.join(heads) + ' |', '|' + '---|' * len(heads)] + ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows])


def _lines_split():
    chk, var, sz, giant, cur = _t('split_checks'), _t('split_variants'), _t('split_size_stats'), _t('giant_lineage', 'json'), _t('lineage_threshold_curve')
    if chk is None or var is None or sz is None or giant is None:
        return ['(분할 점검 파일이 없다)']
    g = lambda rule, scope, jac=0.8: chk[(chk.rule == rule) & (chk.scope == scope) & (chk.jaccard == jac)].iloc[0]
    oa, na, ol, nl = g('size3rule', 'analysis'), g('lineage', 'analysis'), g('size3rule', 'all'), g('lineage', 'all')
    bf = chk[chk.rule == 'bruteforce_sample'].iloc[0]
    L = ['**용어.** 이 문서의 "계통"(herb-set lineage)은 약재 집합의 Jaccard ≥ 0.8로 이어진 처방 묶음이며 학습·검정 사이 누수를 막는 단위이다. 임상에서 말하는 가감 계보와 같지 않다: 이름이 가감X/가미X인 파생이 약재를 많이 바꾸면 다른 계통에 들어갈 수 있고, '
         '서로 무관한 처방도 작은 약재 집합을 공유하면 한 계통에 묶인다.']
    L.append(f'**점검 (Jaccard ≥ 0.8, 분석 처방 {int(na.formulas_train + na.formulas_test):,}개 / 전체 처방 {int(nl.formulas_train + nl.formulas_test):,}개).** '
             f'이전 분석(커밋 4c61c732)의 분할(크기 3 규칙: 약재 3개 이상인 처방끼리만 잇는다)에서는 train–test를 가로지르는 Jaccard ≥ 0.8 쌍이 분석 처방 사이에서 {int(oa.cross_pairs_j08):,}쌍(전체 {int(ol.cross_pairs_j08):,}쌍)이었고, '
             f'약재 집합이 같은 쌍둥이가 가로지르는 집합이 {int(oa.twin_groups_crossing)}개였으며 test 처방 {int(oa.twin_test_formulas_with_train_twin)}개가 train 쌍둥이를 가졌다. '
             f'현재 분할은 가로지르는 쌍 {int(na.cross_pairs_j08)}쌍, 쌍둥이 test 처방 {int(na.twin_test_formulas_with_train_twin)}개이다. '
             f'독립 점검(처방 1,000개를 무작위로 뽑아 순수 파이썬 집합으로 Jaccard ≥ 0.8 짝을 다시 센 것): {bf.note}.')
    L.append(_md([[f'크기 3 규칙 (약재 3개 이상인 처방끼리만 연결; 민감도)', f'{int(oa.formulas_train):,}', f'{int(oa.formulas_test):,}', f'{int(oa.lineages_train):,} / {int(oa.lineages_test):,}', int(oa.cross_pairs_j08), int(oa.twin_test_formulas_with_train_twin), '-'],
                  [f'현재 (모든 쌍, 선언한 규칙)', f'{int(na.formulas_train):,}', f'{int(na.formulas_test):,}', f'{int(na.lineages_train):,} / {int(na.lineages_test):,}', int(na.cross_pairs_j08),
                   int(na.twin_test_formulas_with_train_twin), f'{int(na.changed_side_vs_size3rule):,}']],
                 ['분할 (분석 처방)', 'train 처방', 'test 처방', '계통 train / test', '가로지르는 J≥0.8 쌍', 'train 쌍둥이를 가진 test 처방', '크기 3 규칙에서 쪽을 바꾼 처방']))
    ident = var[var.rule.str.startswith('size >= 3 rule with the candidate prefilter')].iloc[0]
    L.append(f'**이전 분할이 왜 그랬나.** 후보 사전 거름(약재가 3,000처방 이하인 약재를 공유)은 아무것도 바꾸지 않았다: 사전 거름을 더한 크기 3 규칙의 계통은 거름 없는 크기 3 규칙의 계통과 처방 전체에서 '
             f'{"완전히 같다" if str(ident.identical_to_size3rule_lineages) == "True" else "같지 않다"}(`split_variants.tsv`). 이전 분할이 놓친 것은 약재 1~2개 처방의 쌍이다. 이 조건을 없앤 것이 현재 규칙의 유일한 차이이다.')
    L.append(f'**가장 큰 계통이 커지는 까닭.** 현재 규칙의 가장 큰 계통은 {giant["members"]}처방({giant["members"] / (nl.formulas_train + nl.formulas_test):.1%}, 분석 처방 {giant["members_analysis"]}개, 기본 이름 가족 {giant["n_base_name_families"]}개; '
             f'크기 3 규칙은 {int(var.iloc[0].largest_all)}처방, {var.iloc[0].largest_share_all:.1%})이다. 약재 1~2개인 작은 처방의 같은 약재 집합이 서로 다른 이름 가족을 이어 붙인다: 이 계통의 처방 {giant["members_fewer_than_3_herbs"]}개가 약재 3개 미만'
             f'(1개 {giant["members_one_herb"]}, 2개 {giant["members_two_herbs"]}; 같은 약재 하나뿐인 처방 최대 {giant["largest_identical_one_herb_group"]}개), 계통 안 Jaccard ≥ 0.8 쌍 {giant["internal_pairs_j08"]:,}쌍 중 '
             f'{giant["internal_pairs_with_a_formula_under_3_herbs"]}쌍이 이런 처방을 낀다. "가장 큰 계통 2% 이하"라는 점검 기준은 방법의 일부가 아니라 임의의 안전장치였고, 이 값은 그 기준을 넘지만 선언한 규칙(전체 집합 Jaccard ≥ 0.8)을 유지한다. '
             f'이유: 선언한 규칙이고, 가로지르는 쌍과 쌍둥이를 0으로 만들며, 임계값 곡선의 무릎이 그대로 0.75와 0.80 사이에 있고(가장 큰 계통 '
             + (f'{float(cur[cur.jaccard == 0.75].share_largest.iloc[0]):.1%} → {float(cur[cur.jaccard == 0.8].share_largest.iloc[0]):.1%}' if cur is not None else '') + f'), 그만한 큰 계통이 80/20 분할을 깨지 않는다(test는 분석 처방의 {na.formulas_test / (na.formulas_train + na.formulas_test):.1%}).')
    rows = [[r.rule, f'{int(r.n_lineages):,}', f'{int(r.largest_analysis)} ({r.largest_share_analysis:.1%})', f'{int(r.test_formulas_analysis):,}', f'{int(r.cross_pairs_j08_analysis):,}',
             f'{int(r.twin_test_formulas_with_train_twin_analysis):,}', f'{int(r.changed_side_vs_size3rule_analysis):,}'] for r in var.itertuples()]
    L.append('**변형 표** (분석 처방; "가로지르는 쌍" = 각 규칙이 만든 분할에서 train–test를 가로지르는 Jaccard ≥ 0.8 쌍):\n\n' +
             _md(rows, ['규칙', '계통 수(전체)', '가장 큰 계통 (분석)', 'test 처방', '가로지르는 J≥0.8 쌍', 'train 쌍둥이를 가진 test 처방', '크기 3 규칙에서 쪽 바꾼 처방']))
    if cur is not None:
        c_ = cur[cur.jaccard.isin([0.7, 0.75, 0.8, 0.85, 0.9])]
        L.append('**임계값 곡선**(`lineage_threshold_curve.tsv`, 약재가 있는 처방 ' + f'{int(cur.n_formulas.iloc[0]):,}개; 그림은 승인 전이라 커밋하지 않았다):\n\n' +
                 _md([[f'{r.jaccard:.2f}', f'{int(r.n_lineages):,}', f'{int(r.largest):,} ({r.share_largest:.1%})'] for r in c_.itertuples()],
                      ['Jaccard 임계값', '계통 수', '가장 큰 계통']))
    a, b = sz[(sz.scope == 'all') & (sz.split == 'train')].iloc[0], sz[(sz.scope == 'all') & (sz.split == 'test')].iloc[0]
    aa, bb = sz[(sz.scope == 'analysis') & (sz.split == 'train')].iloc[0], sz[(sz.scope == 'analysis') & (sz.split == 'test')].iloc[0]
    L.append(f'**계통 크기 분포(무작위 해시의 결과; 아래 크기는 분석 처방 기준이다).** 가장 큰 test 계통은 {int(aa.largest_test_lineage)}처방(적응증이 없는 처방까지 세면 {int(a.largest_test_lineage)}처방)이고 그보다 큰 계통 {int(aa.n_lineages_larger_than_largest_test)}개가 모두 train에 있다'
             f'({"예" if str(aa.all_of_them_in_train) == "True" else "아니오"}): train 처방 {int(aa.formulas_in_them):,}개, 곧 train 처방의 {aa.share_of_train_formulas_in_them:.1%}. train 가장 큰 계통들은 {aa.top8.replace(";", ", ")}처방, '
             f'test는 {bb.top8.replace(";", ", ")}처방이다. 크기 편향 평균 계통 크기(처방이 앉은 계통의 평균 크기)는 train {aa.size_biased_mean:.1f}, test {bb.size_biased_mean:.1f}이다. 평균은 train {aa.mean_size:.2f}, test {bb.mean_size:.2f}이다.\n\n' +
             _md([[sp, f'{int(r.n_lineages):,}', f'{int(r.n_formulas):,}', f'{r.lineage_p50:.0f} / {r.lineage_p75:.0f} / {r.lineage_p90:.0f} / {r.lineage_p95:.0f} / {r.lineage_p99:.0f}',
                   f'{r.formula_p50:.0f} / {r.formula_p75:.0f} / {r.formula_p90:.0f} / {r.formula_p95:.0f} / {r.formula_p99:.0f}', f'{int(r.largest)}', f'{r.size_biased_mean:.1f}']
                  for sp, r in (('train', aa), ('test', bb))], ['분할(분석 처방)', '계통 수', '처방 수', '계통 크기 백분위 50/75/90/95/99 (계통 단위)', '처방이 앉은 계통의 크기 백분위 (처방 단위)', '최대', '크기 편향 평균']) +
             f'\n\n**일반화의 범위.** 가장 큰 test 계통이 {int(aa.largest_test_lineage)}처방이므로 그보다 큰 계통({int(aa.n_lineages_larger_than_largest_test)}개, train 처방의 {aa.share_of_train_formulas_in_them:.1%})은 전부 train에 있다. "계통을 넘어 일반화한다"는 진술은 주로 작은 계통(test 계통의 {int(bb["test_size_1_lineages"]) + int(bb["test_size_2-5_lineages"]):,}개가 5처방 이하)에서 검정된 것이고, 큰 계통의 처방에 대한 일반화는 검정하지 못했다. '
             f'\n\ntest 계통의 크기 층(분석 처방): 1처방 계통 {int(bb["test_size_1_lineages"]):,}개({int(bb["test_size_1_formulas"]):,}처방), 2–5처방 {int(bb["test_size_2-5_lineages"]):,}개({int(bb["test_size_2-5_formulas"]):,}), '
             f'6–20처방 {int(bb["test_size_6-20_lineages"]):,}개({int(bb["test_size_6-20_formulas"]):,}), 20처방 초과 {int(bb["test_size_>20_lineages"]):,}개({int(bb["test_size_>20_formulas"]):,}).')
    return L


def _sets_text():
    cs, dec = _t('candidate_sets'), _t('indication_decomposition')
    L = []
    if cs is not None:
        d = cs[cs.scope == 'test']
        L.append('**후보 집합(test 처방; 서로 다른 예측 문제이므로 집합 사이에서 PR-AUC를 비교하지 않는다).** 쌍 수, 양성 수, 양성 비율, 처방의 모든 적응증 가운데 집합이 포함하는 비율(coverage), 어휘 안 적응증 가운데 포함하는 비율:\n\n' +
                 _md([[r.set, f'{int(r.n_pairs):,}', f'{int(r.n_pos):,}', f'{r.pos_rate:.4f}', f'{r.coverage_of_all_true_indications:.3f}', f'{r.coverage_of_in_vocabulary_true_indications:.3f}'] for r in d.itertuples()],
                      ['집합', '쌍 수', '양성 수', '양성 비율', 'coverage (모든 적응증)', 'coverage (어휘 안 적응증)']))
    if dec is not None:
        L.append('**처방 적응증의 분해**(L3 일치; C1 = 처방 자기 약재의 단일 적응증이 덮음, C2 = 다른 약재의 단일 적응증에는 있으나 처방 자기 약재에는 없음, C3 = 어느 약재의 단일 적응증에도 없음: 현재 단일 약재 사전에 직접 표현되지 않는다는 뜻이며 원리상 대응 불가라는 뜻이 아니다; C1/(C1+C2)는 어휘 안에서 대응 가능한 처방 적응증 중 자기 약재가 설명하는 몫이고 선택 확률이 아니다):\n\n' +
                 _md([[r.scope, f'{int(r.n_formulas):,}', f'{int(r.n_true_indications):,}', f'{r.C1_own_herbs:.3f}', f'{r.C2_other_herbs_only:.3f}', f'{r.C3_no_monograph_L3:.3f}', f'{r.C1_own_herbs / (r.C1_own_herbs + r.C2_other_herbs_only):.3f}', f'{r.in_train_vocabulary:.3f}']
                      for r in dec.itertuples()], ['범위', '처방 수', '적응증 수', 'C1', 'C2', 'C3', 'C1/(C1+C2)', 'train 어휘 안 비율']))
    return L


def _metric_table(model_set):
    tm = _t('test_metrics')
    if tm is None:
        return None
    d = tm[tm.model_set == model_set]
    order = [m for m in ('freq', 'ctx', 'hepm_like', 'lr', 'lgb', 'cb') if m in set(d.method)]
    names = {'freq': '빈도', 'ctx': '이웃 맥락', 'hepm_like': 'HEPM 영감 농축', 'lr': '로지스틱 회귀', 'lgb': 'LightGBM', 'cb': 'CatBoost'}
    rows = []
    for m in order:
        cells = []
        for mm in ('roc', 'ap', 'mf'):
            r = _row(d, method=m, metric=mm)
            cells.append(f'{r.value:.4f} ({r.lo:.4f}, {r.hi:.4f})' + (f' [시드 {r.seed_values}]' if r.n_seeds > 1 else ''))
        rows.append([names[m]] + cells)
    return _md(rows, ['방법', MET_KO['roc'], MET_KO['ap'], MET_KO['mf']])


def _h3_text():
    ab, chk = _t('ablation_M1_M2_M2p_M3'), _t('ablation_constraint_check')
    if ab is None:
        return ['(결과 없음)']
    L = []
    prim = ab[(ab.split == 'lineage')]
    for s in ('b', 'c'):
        d = prim[(prim.set == s)]
        if not len(d):
            continue
        lv = d[(d.variant == 'full') & (d.metric == 'mf') & d.quantity.isin(['M1', 'M2', 'M2p', 'M3'])]
        L.append(f'**집합 ({s}), 모델 A, 처방별 AUC 수준** (시드 평균, 계통 부트스트랩 95% CI; 시드별 값): ' + '; '.join(f'{r.quantity} {_c(r.value, r.lo, r.hi, sign=False)} [{r.seed_values}]' for r in lv.itertuples()))
        rows = []
        for var in ('full', 'noctx', 'no_nbhd_stats'):
            for q in ('M2 - M1', "M2p - M2", "M3 - M2p", "M3 - M2"):
                for mm in (('mf', 'ap', 'roc') if var == 'full' else ('mf',)):
                    r = _row(d, variant=var, quantity=q, metric=mm)
                    if r is None:
                        continue
                    rows.append([var, q.replace('M2p', "M2′"), MET_KO[mm], _c(r.value, r.lo, r.hi), r.seed_values, f'{int(r.n_seeds_same_sign)}/{int(r.n_seeds)}', f'{int(r.n_seeds_ci_excl0)}/{int(r.n_seeds)}', CLAIM_KO[r.claim]])
        L.append(f'**집합 ({s}) 대비** (M2 − M1 = 슬롯 안 비선형성, M2′ − M2 = 전역 × 전역·전역 × 슬롯 상호작용, **M3 − M2′ = 슬롯 사이(약재 간) 상호작용**, M3 − M2 = 이전 분석이 쓴 대비, 모든 상호작용의 합):\n\n' +
                 _md(rows, ['특징 변형', '대비', '지표', '시드 평균 차이 (95% CI)', '시드별 차이', '시드 부호 일치', '시드별 CI가 0 제외', '판정']))
    if chk is not None:
        g = chk[chk.model.isin(['M2', 'M2p']) & (chk.split == 'lineage')].groupby(['set', 'model']).agg(
            trees=('n_trees', 'sum'), paths=('n_paths', 'sum'), viol=('n_violating_paths', 'sum'), mixed=('n_paths_mixed_slots', 'sum'), gxg=('n_paths_global_x_global', 'sum'),
            gxs=('n_paths_global_x_slot', 'sum'), within=('n_paths_within_slot', 'sum'), n_models=('seed', 'size')).reset_index()
        L.append('**제약 점검(트리 덤프)**: 학습한 모든 트리의 뿌리-잎 경로를 세었다. M2·M2′ 모두 슬롯 둘을 섞는 경로와 제약 집합을 벗어나는 경로가 0이어야 하고, M2′에서는 전역 × 전역·전역 × 슬롯 경로가 0이 아니어야 한다.\n\n' +
                 _md([[r.set, {'M2': 'M2', 'M2p': "M2′"}[r.model], int(r.n_models), f'{int(r.paths):,}', int(r.viol), int(r.mixed), f'{int(r.gxg):,}', f'{int(r.gxs):,}', f'{int(r.within):,}'] for r in g.itertuples()],
                      ['집합', '모델', '학습 모델 수(변형 × 시드)', '경로 수', '제약 위반', '슬롯 둘 섞임', '전역 × 전역', '전역 × 슬롯', '슬롯 안']))
    cv = _t('h3_cv_contrasts')
    if cv is not None:
        d = cv[(cv.metric == 'mf')]
        L.append('**CV 재현**(train 계통의 5-fold × 시드 3개 = 15회, 모델 A, 집합 (b), 처방별 AUC; 평균 ± 회 사이 SD, 시드 평균, 같은 부호 비율):\n\n' +
                 _md([[r.contrast.replace('M2p', "M2′"), f'{r["mean"]:+.4f} ± {r.sd_runs:.4f}', r.seed_means, f'{r.share_runs_same_sign:.2f}', f'{int(r.seeds_same_sign)}/{int(r.n_seeds)}'] for _, r in d.iterrows()],
                      ['대비', '평균 ± SD (15회)', '시드 평균 3개', '같은 부호 회 비율', '시드 부호 일치']))
    return L


def _h3_strata_text():
    abs_, ls = _t('ablation_by_stratum'), _t('lineage_size_strata')
    L = []
    if abs_ is not None:
        d = abs_[(abs_.variant == 'full') & (abs_.metric == 'mf') & abs_.contrast.isin(['M2 - M1', 'M2p - M2', 'M3 - M2p', 'M3 - M2']) & abs_.stratum.isin(['Korean', 'Chinese', 'all'])]
        acc = []
        for (s_, c_), g in d[d.stratum.isin(['Korean', 'Chinese'])].groupby(['set', 'contrast']):
            k_, h_ = _row(g, stratum='Korean'), _row(g, stratum='Chinese')
            if k_ is not None and h_ is not None:
                acc.append((s_, c_.replace('M2p', "M2′"), k_.claim == 'supported' and h_.claim == 'supported' and np.sign(k_.value) == np.sign(h_.value)))
        L.append('**한국서·중국서 층별 대비**(모델 A, 전체 특징, 처방별 AUC, 시드 평균). 규칙 인정 기준: 두 층 모두에서 CI가 0을 제외하고 부호가 같으며 시드 간 부호가 같을 것. 두 층 모두에서 인정되는 대비: ' +
                 (', '.join(f'({s_}) {c_}' for s_, c_, ok in acc if ok) or '없음') + '. 인정되지 않는 대비: ' + (', '.join(f'({s_}) {c_}' for s_, c_, ok in acc if not ok) or '없음') + '.\n\n' +
                 _md([[r.set, r.stratum, r.contrast.replace('M2p', "M2′"), _c(r.value, r.lo, r.hi), r.seed_values, CLAIM_KO[r.claim], int(r.n_test_pos), int(r.n_families)] for _, r in d.iterrows()],
                      ['집합', '층', '대비', '시드 평균 차이 (95% CI)', '시드별', '판정', 'test 양성', 'test 계통']))
    if ls is not None:
        d = ls[(ls.model_set == 'A/b') & (ls.metric == 'mf')]
        lv = d[(d.quantity == 'level') & (d.method == 'lgb')]
        ct = d[(d.quantity == 'contrast') & d.method.isin(['M3 - M2p (full features)', 'M2p - M2 (full features)', 'M2 - M1 (full features)'])]
        rows = [[r.size_stratum, int(r.n_test_lineages), int(r.n_test_formulas), int(r.n_pos), _c(r.value, r.lo, r.hi, sign=False), r.seed_values] for r in lv.itertuples()]
        L.append('**계통 크기별 층화(평가 전용, test 채점 전에 선언)**: 모델 A·집합 (b) LightGBM의 test 처방별 AUC. 크기 = 분석 처방 중 그 계통의 처방 수. 계통 30개 미만의 층은 CI가 넓다.\n\n' +
                 _md(rows, ['test 계통 크기', 'test 계통 수', 'test 처방 수', 'test 양성', '처방별 AUC (95% CI)', '시드별']) +
                 (lambda lv_: (f'\n\n콜드스타트 관찰: 1처방 계통(train에 약재 집합이 비슷한 처방이 없는 처방)의 처방별 AUC는 {lv_[0]:.4f}로 2처방 이상 계통의 {min(lv_[1:]):.4f}~{max(lv_[1:]):.4f}보다 ' + ('낮지 않다' if lv_[0] >= min(lv_[1:]) else '낮다') + '(층마다 CI가 넓고 원인은 검증하지 않았다).') if len(lv_) == 4 else '')(
                     [float(lv[lv.size_stratum == k_].value.iloc[0]) for k_ in ('1', '2-5', '6-20', '>20') if (lv.size_stratum == k_).any()]) +
                 '\n\n층 안의 대비(처방별 AUC, 시드 평균):\n\n' +
                 _md([[r.size_stratum, r.method.replace('M2p', "M2′").replace(' (full features)', ''), _c(r.value, r.lo, r.hi), r.seed_values, CLAIM_KO[r.claim]] for r in ct.itertuples()],
                      ['test 계통 크기', '대비', '시드 평균 차이 (95% CI)', '시드별', '판정']))
        for mn in ('B/b', 'A/b'):
            d2 = ls[(ls.model_set == mn) & (ls.metric == 'mf') & (ls.quantity == 'level') & ls.method.isin(['freq', 'lr', 'lgb'])]
            if len(d2):
                piv = {(r.size_stratum, r.method): r for r in d2.itertuples()}
                rows = [[sz_, f'{int(piv[(sz_, "lgb")].n_test_lineages)}', *[f'{piv[(sz_, m)].value:.4f} ({piv[(sz_, m)].lo:.4f}, {piv[(sz_, m)].hi:.4f})' if (sz_, m) in piv else '-' for m in ('freq', 'lr', 'lgb')]]
                        for sz_ in ('1', '2-5', '6-20', '>20') if (sz_, 'lgb') in piv]
                L.append(f'{mn}의 크기 층별 처방별 AUC:\n\n' + _md(rows, ['test 계통 크기', 'test 계통 수', '빈도', '로지스틱 회귀', 'LightGBM']))
    return L


def _h1_text():
    h1 = _t('h1_comparators')
    if h1 is None:
        return ['(결과 없음)']
    L = ['모델 A, 처방별 AUC 차이(시드 평균, 95% CI), 집합마다 표를 따로 둔다. 비교 대조 `indic_formula` = 빈도 + 적응증 필드 + 처방 필드만이다: 약재 적응증·약재 프로필·슬롯·집계·용량 특징이 없다. '
         '처방 필드의 `f_n_herbs`와 `f_fully_dosed`는 약재 목록에서 나온 값이라 들어 있다(처방 안에서 상수이므로 로지스틱 회귀의 처방별 AUC를 바꾸지 못하고, LightGBM은 상호작용으로만 쓸 수 있다).']
    for s_ in sorted(set(h1.set)):
        d = h1[(h1.set == s_) & (h1.metric == 'mf')]
        L.append(f'집합 ({s_}):\n\n' + _md([[r.contrast, r.learner, _c(r.value, r.lo, r.hi), r.seed_values, CLAIM_KO[r.claim]] for r in d.itertuples()], ['대비', '학습기', '처방별 AUC 차이 (95% CI)', '시드별', '판정']))
        a = d[d.contrast.str.startswith('monograph-derived features (slot') & (d.learner == 'LightGBM')]
        b = d[d.contrast.str.startswith('indic_formula over frequency') & (d.learner == 'LightGBM')]
        c = d[d.contrast.str.startswith('no_nbhd_stats over frequency') & (d.learner == 'LightGBM')]
        if len(a) and len(b) and len(c):
            a, b, c = a.iloc[0], b.iloc[0], c.iloc[0]
            L.append(f'집합 ({s_}) 읽는 법: 이전 분석(커밋 4c61c732)이 "코퍼스 통계 없는 모델이 빈도를 넘는다"고 쓴 대비(`no_nbhd_stats` − 빈도)는 LightGBM에서 {_c(c.value, c.lo, c.hi)}이다. 그 가운데 적응증·처방 필드만의 몫(`indic_formula` − 빈도)은 {_c(b.value, b.lo, b.hi)}({CLAIM_KO[b.claim]})이고, '
                     f'단일 약재 적응증(monograph)에서 나온 슬롯·집계·용량 특징이 비교 대조 위에 더하는 몫은 {_c(a.value, a.lo, a.hi)}({CLAIM_KO[a.claim]})이다. 이 몫이 연구 질문에 대한 증거이다(층별·출처별·전이·반복 분할: 7.15절).')
    return L


def _pair_text(gd, gcv):
    out = []
    for ms in ('B/b', 'A/b'):
        parts = []
        for ln, nm in (('lgb', 'LightGBM'), ('lr', '로지스틱 회귀')):
            r = _row(gd, model_set=ms, learner=ln, group='pair')
            if r is None:
                continue
            c = _row(gcv, model_set=ms, learner=ln, group='pair') if gcv is not None else None
            cv = f'; train CV {c.drop_mf_mean:+.4f} ± {c.drop_mf_sd:.4f}, 감소가 양인 회 비율 {c.share_runs_drop_positive:.2f}' if c is not None else '; CV는 제거 재학습을 돌리지 않았다'
            parts.append(f'{nm}: test {_c(r.drop_mf, r.drop_mf_lo, r.drop_mf_hi)} [{r.drop_mf_seed_values}] {CLAIM_KO[r.drop_mf_claim]}{cv}')
        if parts:
            out.append(f'{ms} 약재 쌍 맥락(`pair`) 그룹 제거, 처방별 AUC 감소(시드 평균) — ' + '; '.join(parts) + '.')
    return out


def _drops_text():
    gd, gcv, ss = _t('group_drops_test'), _t('group_cv'), _t('stability_summary', 'json')
    L = []
    if gd is not None:
        d = gd[gd.model_set.isin(['B/b', 'A/b'])]
        rows = [[r.model_set, {'lgb': 'LightGBM', 'lr': '로지스틱 회귀'}[r.learner], r.group, f'{_c(r.drop_mf, r.drop_mf_lo, r.drop_mf_hi)} [{r.drop_mf_seed_values}]', CLAIM_KO[r.drop_mf_claim],
                 _c(r.drop_ap, r.drop_ap_lo, r.drop_ap_hi)] for r in d.itertuples()]
        L.append('**그룹 제거(test; 감소량 = 전체 − 제거; 시드 3개의 평균과 시드 평균의 계통 부트스트랩 95% CI, 대괄호는 시드별 값, 판정은 CI가 0을 제외하고 부호가 세 시드에서 같을 때 "있음")**\n\n' +
                 _md(rows, ['모델·집합', '학습기', '제거한 그룹', '처방별 AUC 감소 (시드 평균 CI) [시드별]', '판정', 'PR-AUC 감소 (시드 평균 CI)']))
        L += _pair_text(gd, gcv)
        L.append('약재 쌍 맥락 그룹을 빼면 정보 자체가 사라지므로, 이 감소는 LightGBM에서도 슬롯 사이 상호작용의 증거가 아니다(H3의 근거는 M3 − M2′이다). 위 LightGBM 값의 판정과 CV 일관성은 숫자로 적었다. 로지스틱 회귀는 상호작용을 배울 수 없으므로 그 감소는 조합 정보(`pair_rate_*`)가 주효과로 들어오는 경로의 크기이며, 학습한 슬롯 간 상호작용과는 다른 채널이다.')
    if gcv is not None:
        d = gcv[(gcv.learner == 'lgb')]
        L.append('**그룹 제거의 CV 안정성**(train 계통 15회: 5-fold × 시드 3개; LightGBM):\n\n' +
                 _md([[r.model_set, r.group, f'{r.drop_mf_mean:+.4f} ± {r.drop_mf_sd:.4f}', f'{r.share_runs_drop_positive:.2f}', f'{r.mean_rank:.1f}'] for r in d.itertuples()], ['모델·집합', '그룹', '처방별 AUC 감소 평균 ± SD', '감소가 양인 회 비율', '평균 순위']))
    if ss is not None:
        L.append('**SHAP 안정성 요약**(15회 CV): ' + '; '.join(f'{k}: ' + ', '.join(f'{kk} 상위15 쌍별 Jaccard {vv["top15_pairwise_jaccard"]:.2f}, 순위 상관 평균 {vv["rank_corr_mean"]:.2f}' for kk, vv in v.items() if isinstance(vv, dict) and 'top15_pairwise_jaccard' in vv) for k, v in ss.items()))
    sc = _t('shap_cv')
    if sc is not None and 'stable_top15_sign' in sc.columns:
        for ms, g in sc.groupby('model_set'):
            st = g[(g.stable_top15_sign == True) & (g.learner == 'lgb')]
            L.append(f'{ms}에서 안정한 특징(상위 15위에 15회 중 80% 이상 들고 부호가 80% 이상 같으며 LightGBM과 CatBoost의 다수 부호가 같음): ' + (', '.join(f'`{r.feature}`({"+" if r.sign_majority > 0 else "−"})' for r in st.itertuples()) or '없음'))
    return L


def _bookclass_text():
    tr, st = _t('transfer_across_book_class'), _t('test_by_stratum')
    L = ['책 분류는 편찬자 기준이다(동의보감과 방약합편은 한국서, 가장 이른 판본이 1900년 이후인 현대 한국어 편저도 한국서, 나머지는 중국서). 동의보감과 방약합편은 중국 문헌을 편찬한 책이라 한국서·중국서는 서로 독립인 두 전통이 아니다. '
         '그러므로 두 분류에서 같은 결과가 나온다는 것은 편찬자 구분을 넘어 견고하다는 뜻이지 독립 전통에서 복제되었다는 뜻이 아니다.']
    if st is not None:
        d = st[(st.model_set.isin(['B/b'])) & (st.metric == 'mf') & (st.quantity == 'diff') & st.stratum.isin(['all', 'Korean', 'Chinese'])]
        L.append('**한국서·중국서 층별**(모델 B·집합 (b), 처방별 AUC 차이, 시드 평균):\n\n' + _md([[r.stratum, r.method, _c(r.value, r.lo, r.hi), r.seed_values, CLAIM_KO[r.claim]] for r in d.itertuples()], ['층', '대비', '차이 (95% CI)', '시드별', '판정']))
    if tr is not None:
        d = tr[(tr.metric == 'mf') & tr.method.str.contains(' - ')]
        L.append('**책 계열 전이, 전체 모델 대 빈도(시드 1개)**(한쪽 계열의 train 처방으로만 학습·통계, 다른 계열의 test 처방에서 채점; 시드 0. 단일 약재 증분의 전이는 시드 3개·중복 제거 행과 함께 7.15절):\n\n' + _md([[r.run, r.method, _c(r.value, r.lo, r.hi)] for r in d.itertuples()], ['전이', '대비(처방별 AUC)', '차이 (95% CI)']))
    return L


def _dose_claim_values():
    """The wording check of the dose claim: the largest test R^2 of any dose partition (raw dose share and Keum z; relative dose; frequency-ordered slots), with the Keum grade-1 and train-chosen R^2."""
    dt, dv = _t('dose_threshold_train_test'), _t('dose_variants')
    if dt is None:
        return None
    d1 = dt[dt.measure == 'shap_has_e']
    allr = [('raw dose share and Keum z, dose-ordered slots', r.rule, r.r2_test, r.hi) for r in d1.itertuples()]
    if dv is not None:
        allr += [(r.variant, r.rule, r.r2_test, r.hi) for r in dv[dv.rule != '-'].itertuples()]
    return max(allr, key=lambda t: t[2]), _row(d1, rule='Keum grade 1 vs rest (z > -1; fixed)'), _row(d1, chosen_on_train=True), len(allr)


def _dose_claim_text():
    v = _dose_claim_values()
    if v is None:
        return '(결과 없음)'
    mx, k1, ch, n = v
    return (f'어떤 용량 분할(train에서 맞춘 것이든 Keum 등급이든; 원 용량 몫, 상대 용량, 빈도 순서 슬롯에서 검사한 {n}개 규칙)도 슬롯 has_e 플래그 SHAP 분산의 약 {mx[2]:.1%}(test 표본 밖 R² 최대 {mx[2]:.4f})보다 더 설명하지 못한다. '
            f'Keum 1등급 경계의 R² {k1.r2_test:.4f}는 train이 고른 규칙의 {ch.r2_test:.4f}와 거의 같은 수준이다. 분석은 처방 안의 원 용량 몫을 쓴다. Keum(2021)의 규칙은 군신좌사의 한 가지 조작적 정의이며, 군신좌사는 용량만이 아니라 기능으로 정해진다(7.10절, 7.17절).')


def _dose_text():
    dt, dj = _t('dose_threshold_train_test'), _t('dose_threshold', 'json')
    if dt is None or dj is None:
        return ['(결과 없음)']
    L = [f'train: 모델 A·집합 (b) LightGBM의 CV 보류 fold SHAP에서 has_e 슬롯 행 {dj["n_train_slot_rows"]:,}개(처방 {dj["n_train_formulas"]:,}개, CV {dj["n_train_cv_runs"]}회). test: 최종 모델 SHAP 표본의 슬롯 행 {dj["n_test_slot_rows"]:,}개(처방 {dj["n_test_formulas"]:,}개), 시드 0·1·2의 모델. '
         '문턱은 train에서만 골랐다. **헤드라인 규칙은 train 안에서 정한다**: train 슬롯 행을 계통 단위 5-fold로 나눠(fold마다 문턱을 다시 맞춤) 보류 fold의 R²가 가장 큰 train 적합 규칙 하나를 효과 측도마다 고르고(표의 "train이 고름"), '
         '그 규칙의 test 결과만 헤드라인으로 쓴다. test 점수는 구간 효과(구간 평균 − train 평균)를 train에서 추정해 test 평균에 더한 계단 함수의 표본 밖 R²이고, 시드 3개의 평균이며 CI는 시드 평균의 계통 부트스트랩이다. '
         '"Keum 대비"는 같은 test 행에서 R²의 차이이고, 판정은 CI가 0을 제외하고 부호가 세 시드에서 모두 같을 때만 "있음"이다. 모든 규칙을 표에 두되 test R²로 규칙을 고르지 않는다. '
         '점수 함수의 모양(구간 효과를 test 평균에 더함)은 smoke 실행에서 test 출력을 본 뒤에 정했다(7.12절). 문턱 선택에는 영향이 없다. ' +
         'Keum(2021)의 등급 규칙은 군신좌사의 한 가지 조작적 정의이다. 군신좌사는 용량만이 아니라 기능으로 정해지므로, 이 절의 결과는 "용량 분할이 학습된 has_e 신호를 설명하는 정도"이며 군신좌사 개념 자체의 검정이 아니다.',
         '**진술.** ' + _dose_claim_text()]
    meas, lab = 'shap_has_e', '슬롯의 has_e 플래그 SHAP'
    d = dt[dt.measure == meas]
    rows = [[r.rule + (' **(train이 고름)**' if r.chosen_on_train else ''), r.thresholds, f'{r.r2_train_insample:.4f}' if pd.notna(r.r2_train_insample) else '-', f'{r.r2_train_cv:.4f}',
             f'{_c(r.r2_test, r.lo, r.hi, sign=False)} [{r.r2_test_seed_values}]',
             ('-' if r.rule.startswith('Keum grade 1') else f'{_c(r.minus_keum_grade1, r.minus_keum_grade1_lo, r.minus_keum_grade1_hi)} [{r.minus_keum_grade1_seed_values}] {CLAIM_KO[r.minus_keum_grade1_claim]}'),
             ('-' if r.rule.startswith('Keum four') else f'{_c(r.minus_keum_4grade, r.minus_keum_4grade_lo, r.minus_keum_4grade_hi)} [{r.minus_keum_4grade_seed_values}] {CLAIM_KO[r.minus_keum_4grade_claim]}')]
            for _, r in d.iterrows()]
    L.append(f'효과 측도 = {lab}. {_dose_caveat(meas, d)}\n\n' + _md(rows, ['규칙', '문턱 (train에서 선택)', 'train 표본 안 R²', 'train 보류 fold R²', 'test 표본 밖 R² (시드 평균, 95% CI) [시드별]',
                                                   'Keum 1등급 대비 (시드 평균 CI) [시드별] 판정', 'Keum 4등급 대비 (시드 평균 CI) [시드별] 판정']))
    sl = _t('dose_slot_by_seed')
    if sl is not None:
        g = lambda k, sd, c: sl[(sl.slot == k) & (sl.seed == sd)][c].iloc[0]
        sds = sorted(set(sl.seed))
        mean_ = lambda k: ', '.join(f"{g(k, sd, 'mean_shap_has_e'):+.4f}" for sd in sds)
        nspl = lambda k: ', '.join(str(int(g(k, sd, 'splits_has_e_L1') + g(k, sd, 'splits_has_e_L3'))) for sd in sds)
        L.append('**슬롯 순위별 has_e SHAP이 시드마다 다르다(실제 모델 행동이며 버그가 아니다).** 슬롯 번호는 1~10(용량 몫 순위, 이름 `s{k}_has_e_*`가 모든 슬롯에서 일관)이고 구간 경계도 확인했다. '
                 f'슬롯 2의 has_e SHAP 평균은 시드별 {mean_(2)}, 슬롯 1은 {mean_(1)}이고, LightGBM이 슬롯 2의 has_e 특징으로 분기한 횟수는 시드별 {nspl(2)}회(슬롯 1은 {nspl(1)}회)이다. '
                 f'원자료에서 슬롯 2가 has_e일 때의 양성률은 {g(2, sds[0], "test_pos_rate_slot_has_e"):.4f}로 슬롯 1({g(1, sds[0], "test_pos_rate_slot_has_e"):.4f})과 비슷하다. '
                 f'슬롯 has_e 특징끼리의 상관은 약하다(슬롯 2와 슬롯 1: {g(2, sds[0], "corr_has_e_L3_vs_slot1_has_e_L3"):+.2f}). 슬롯 2의 has_e와 e를 가진 약재 수(`agg_n_herbs_with_e_L3`)의 상관은 {g(2, sds[0], "corr_has_e_L3_vs_agg_count"):.2f}이다. '
                 '시드마다 슬롯 has_e를 쓰는 정도가 달라지는 까닭은 따로 검증하지 않았다(가능한 설명: 같은 정보를 집계 개수와 `herb_rate_*`·`pair_rate_*` 같은 통계 특징이 따로 담고 있어 모델이 슬롯 has_e를 쓸지를 시드마다 다르게 정한다). '
                 '그러므로 슬롯 순위별 평균 SHAP의 모양(예: 시드 0에서 슬롯 2가 0 근처)은 용량 규칙의 근거가 아니다(`dose_slot_by_seed.tsv`, 그림 셋째 패널은 세 시드를 따로 그렸다).')
    d2 = dt[dt.measure == 'shap_slot']
    k2, c2 = _row(d2, rule='Keum grade 1 vs rest (z > -1; fixed)'), _row(d2, chosen_on_train=True)
    L.append(f'각주: 슬롯 안 모든 특징의 SHAP 합을 효과 측도로 쓴 같은 분석(`dose_threshold_train_test.tsv`의 `shap_slot` 행)은 용량 몫 특징 자신의 SHAP과 약재 인기도·적응증 수 등 슬롯의 다른 특징을 함께 합한 값이라 '
             f'용량 분할이 설명하는 몫이 일부 자기 설명이다. 본문 진술에서는 뺐다. train이 고른 규칙의 test R²는 {c2.r2_test:.4f}, Keum 1등급은 {k2.r2_test:.4f}이다. '
             f'합계 용량 몫 `dose_sum_with_e`의 SHAP 분석은 `dose_threshold.json`에 있다(Keum 1등급 경계의 용량 몫 중앙값 {dj["median_keum_grade1_boundary_share_test"]:.3f}).')
    return L


def _sens_text():
    sa, sm = _t('sensitivity_split_ablation'), _t('sensitivity_split_test_metrics')
    L = []
    if sm is not None:
        d = sm[(sm.model == 'B') & (sm.metric == 'mf') & sm.method.isin(['lgb - freq', 'lgb - lr'])]
        L.append('**분할 민감도: 시험 대비**(모델 B·집합 (b), 처방별 AUC 차이, 시드 0):\n\n' + _md([[r.split, r.method, _c(r.value, r.lo, r.hi)] for r in d.itertuples()], ['분할', '대비', '차이 (95% CI)']))
    if sa is not None:
        d = sa[(sa.variant == 'full') & (sa.metric == 'mf') & sa.quantity.isin(['M2 - M1', 'M2p - M2', 'M3 - M2p', 'M3 - M2'])]
        L.append('**분할 민감도: H3 대비**(모델 A·집합 (b), 처방별 AUC, 시드 0; size3rule 행은 약재 1~2개 처방을 잇는 것이 결과를 얼마나 바꿨는지 보인다):\n\n' +
                 _md([[r.split, r.quantity.replace('M2p', "M2′"), _c(r.value, r.lo, r.hi), CLAIM_KO[r.claim]] for r in d.itertuples()], ['분할', '대비', '차이 (95% CI)', '판정(시드 1개)']))
    return L


def _limits_text():
    ci_ = _t('ci_containment_check')
    L = []
    if ci_ is not None:
        n, bad = int(ci_.n_rows_with_ci.sum()), int(ci_.n_point_outside_ci.sum())
        old_s = ''
        try:                                                           # the earlier analysis (commit 4c61c732) used a binned approximation for the pooled PR-AUC bootstrap
            import subprocess
            x = pd.read_csv(io.StringIO(subprocess.run(['git', '-C', HERE, 'show', '4c61c732:experiments/ktkp_rules/results/step3/test_diffs.tsv'], capture_output=True, text=True, check=True).stdout), sep='\t')
            x = x[x.metric == 'ap']
            old_s = f'; 이전 분석(커밋 4c61c732)의 PR-AUC 행은 {int(((x["diff"] < x.lo) | (x["diff"] > x.hi)).sum())} / {len(x)}행'
        except Exception:
            pass
        L.append(f'점추정이 자기 CI 밖인 행(모든 결과 TSV): {bad} / {n}행(`ci_containment_check.tsv`){old_s}.')
    st = _t('selftest')
    if st is not None:
        L.append(f'점검(`selftest.tsv`): {int(st.passed.sum())} / {len(st)}개 통과(항목: 용량 문턱 탐색 함수와 정확한 부트스트랩의 독립 계산 일치, 판정 열의 재도출, 용량 헤드라인 규칙이 train 정보만으로 정해졌는지, H1 표의 집합 구분, 제약 트리 점검, 분할 점검).')
    fails = [os.path.basename(f) for f in sorted(glob.glob(f'{WORK}/log_*.txt')) if 'Traceback' in open(f, errors='ignore').read()]
    L.append('실패한 실행 로그: ' + (', '.join(fails) if fails else '없음') + '.')
    runs = pd.read_csv(f'{S3}/run_configs.tsv', sep='\t') if os.path.exists(f'{S3}/run_configs.tsv') else None
    if runs is not None:
        L.append('장치·스레드(`run_configs.tsv`): ' + '; '.join(sorted(set(f'{r.device}, LightGBM {r.lightgbm}, CatBoost {r.catboost}, 호스트 스레드 {r.host_threads}, CUDA_VISIBLE_DEVICES={r.cuda_visible_devices}' for r in runs.itertuples()))))
    return L


def _fixed_limits():
    cs = _t('candidate_sets')
    r = _row(cs, scope='test', set='b')
    pr = f'양성 비율 {r.pos_rate:.2%}' if r is not None else '양성 비율이 낮음'
    return (f'한계: 절대 수준은 낮다(집합 (b) test 풀링 PR-AUC는 {pr} 안에 있다). 시드는 모델 시드와 내부 조기종료 분할만 바꾸고 train/test 분할은 하나이다. 그래서 분할 자체의 변동성은 이 CI에 들어 있지 않다(계통 부트스트랩만 들어 있다). '
            '책 계열 전이는 편찬자 구분 사이의 확인이고 독립 전통의 확인이 아니며(동의보감과 방약합편은 중국 문헌을 편찬한 책이다), 계열 안 분포가 달라 크기를 직접 비교하지 않는다. 계통 크기 층화는 탐색이 아니라 평가이며, 층이 작을수록 CI가 넓다.')



def _side_text():
    """Headline contrasts: the test result next to the train-side 5-fold x 3-seed CV result (data never used as test)."""
    ab, h1, cv, gd, gcv = _t('ablation_M1_M2_M2p_M3'), _t('h1_comparators'), _t('h3_cv_contrasts'), _t('group_drops_test'), _t('group_cv')
    if ab is None or cv is None:
        return ['(결과 없음)']
    L = ['시험 열은 최종 모델(시드 3개 평균, 계통 부트스트랩 CI, 모델 A·집합 (b) 처방별 AUC), CV 열은 train 계통만의 5-fold × 시드 3개 = 15회(평균 ± 회 사이 SD, 시드별 평균, 같은 부호 비율)이다. '
         'CV 열의 "일관"은 15회 중 90% 이상이 평균과 같은 부호이고 시드 평균 3개의 부호가 같을 때이다. 효과의 "있음"은 시험의 판정이다.']
    rows = []
    pr = ab[(ab.split == 'lineage') & (ab.set == 'b') & (ab.variant == 'full') & (ab.metric == 'mf')]
    d = cv[cv.metric == 'mf']

    def cvcell(r):
        ok = r.share_runs_same_sign >= 0.9 and r.seeds_same_sign == r.n_seeds
        return f'{r["mean"]:+.4f} ± {r.sd_runs:.4f} (시드 {r.seed_means}; 같은 부호 {r.share_runs_same_sign:.2f}) {"일관" if ok else "불일관"}'
    for q, cvn in (('M2 - M1', 'M2[full] - M1[full]'), ('M2p - M2', 'M2p[full] - M2[full]'), ('M3 - M2p', 'M3[full] - M2p[full]'), ('M3 - M2', 'M3[full] - M2[full]')):
        t_, c_ = _row(pr, quantity=q), _row(d, contrast=cvn)
        if t_ is not None and c_ is not None:
            rows.append([q.replace('M2p', "M2′"), f'{_c(t_.value, t_.lo, t_.hi)} [{t_.seed_values}] {CLAIM_KO[t_.claim]}', cvcell(c_)])
    if h1 is not None:
        for lrn, mk in (('LightGBM', 'M3'), ('LogReg', 'M1')):
            t_ = _row(h1[(h1.set == 'b') & (h1.metric == 'mf') & h1.contrast.str.startswith('monograph-derived features (slot')], learner=lrn)
            c_ = _row(d, contrast=f'{mk}[no_nbhd_stats] - {mk}[indic_formula]')
            if t_ is not None and c_ is not None:
                rows.append([f'H1 간격: 약재 적응증·슬롯·집계·용량 특징 − 비교 대조 ({lrn})', f'{_c(t_.value, t_.lo, t_.hi)} [{t_.seed_values}] {CLAIM_KO[t_.claim]}', cvcell(c_)])
            t_ = _row(h1[(h1.set == 'b') & (h1.metric == 'mf') & h1.contrast.str.startswith('all features (monograph-derived')], learner=lrn)
            c_ = _row(d, contrast=f'{mk}[full] - {mk}[indic_formula]')
            if t_ is not None and c_ is not None:
                rows.append([f'H1 간격: 전체 특징(이웃·쌍·효능·프로필 통계 포함) − 비교 대조 ({lrn})', f'{_c(t_.value, t_.lo, t_.hi)} [{t_.seed_values}] {CLAIM_KO[t_.claim]}', cvcell(c_)])
    L.append(_md(rows, ['헤드라인 대비 (처방별 AUC)', '시험 (최종 모델, 시드 평균 (95% CI) [시드별] 판정)', 'train 5-fold × 시드 3개 CV']))
    if gd is not None and gcv is not None:
        rows = []
        for ms in ('B/b',):
            for ln in ('lgb', 'lr'):
                dt, dc = gd[(gd.model_set == ms) & (gd.learner == ln)], gcv[(gcv.model_set == ms) & (gcv.learner == ln)]
                for r in dt.itertuples():
                    c_ = _row(dc, group=r.group)
                    if c_ is None:
                        continue
                    ok = c_.share_runs_drop_positive >= 0.9 or c_.share_runs_drop_positive <= 0.1
                    rows.append([ms, {'lgb': 'LightGBM', 'lr': '로지스틱 회귀'}[ln], r.group, f'{_c(r.drop_mf, r.drop_mf_lo, r.drop_mf_hi)} [{r.drop_mf_seed_values}] {CLAIM_KO[r.drop_mf_claim]}',
                                 f'{c_.drop_mf_mean:+.4f} ± {c_.drop_mf_sd:.4f}; 감소가 양인 회 {c_.share_runs_drop_positive:.2f} {"일관" if ok else "불일관"}'])
        L.append('**그룹 제거(감소량 = 전체 − 제거, 처방별 AUC)**: 모델 B·집합 (b). 시험 열은 시드 3개 평균과 그 계통 부트스트랩 CI. 모델 A의 CV는 제거 재학습을 돌리지 않았다(비용), A의 그룹 제거는 시험 결과만 7.8절에 있다.\n\n' +
                 _md(rows, ['모델·집합', '학습기', '제거한 그룹', '시험 (시드 평균 (95% CI) [시드별] 판정)', 'train CV 15회 (평균 ± SD)']))
    return L


def _reuse_text():
    """Test reuse disclosure, post-audit changes and the seed design (what the seeds vary)."""
    fl = pd.read_csv(f'{HERE}/results/formula_lineage.tsv', sep='\t', dtype=str, keep_default_na=False)
    a = fl[fl.preCd.isin(set(AF.preCd))]
    t_new, t_old = a[a.split_lineage == 'test'], a[a.split_size3rule == 'test']
    keep = float((t_new.split_size3rule == 'test').mean()); keep_old = float((t_old.split_lineage == 'test').mean())
    import subprocess
    try:
        h = subprocess.run(['git', '-C', HERE, 'log', '--diff-filter=A', '--format=%h', '--', 'lineage_split.py'], capture_output=True, text=True).stdout.split()[-1]
    except Exception:
        h = '(커밋 없음)'
    return [f'**시험 자료 재사용.** 이전 분석(커밋 4c61c732)은 약재 1~2개 처방을 잇지 못하는 분할(크기 3 규칙)로 test를 채점했다. 현재 test 처방(분석 처방 {len(t_new):,}개) 가운데 그 분할에서도 test였던 처방이 {int((t_new.split_size3rule == "test").sum()):,}개, {keep:.1%}이다'
            f'(이전 test 처방 {len(t_old):,}개 가운데 현재도 test인 것은 {keep_old:.1%}). '
            '이전 분석의 test 결과와 독립 감사를 본 뒤에 현재 분석의 변경(분할 수정, M2′, 비교 대조 `indic_formula`, 정확한 부트스트랩, 용량 문턱을 train에서 정함, 계통 크기 층화)을 정했다. 그러므로 현재 test는 이전 test와 거의 겹치며, 변경은 이전 test에서 나온 정보에 반응한 것이다. '
            f'현재 분석 안에서는 설계(README 7.1)와 코드를 본 실행의 test 채점 전에 선언하고 커밋했다(코드 커밋 `{h}`, 본 실행은 그 뒤에 시작). '
            '예외 하나를 공개한다: 코드를 시험하려고 모델 A·집합 (b)의 최종 단계를 시드 0, LightGBM·로지스틱 회귀, SHAP 표본 3,000으로 현재 test 분할에서 한 번 돌렸다(커밋 전; 결과 파일은 지웠고 모델·문턱·특징 선택에는 쓰지 않았다. 아래 점수 함수 수정에는 쓰였다). '
            '그 출력에서 용량 문턱의 표본 밖 R²가 크게 음수로 나오는 것을 보았는데, 원인은 CV 보류 fold의 SHAP과 최종 모델 SHAP의 수준 차이였다. 그래서 계단 함수를 "구간 평균 − train 평균"(구간 효과)을 test 평균에 더하는 형태로 바꿨다. '
            '이것은 점수 함수의 모양에 대한 수정이고 문턱 선택(train에서만)에는 영향이 없다. 이 smoke 실행 말고 test를 보고 바꾼 것은 없다. 본 실행 뒤에 더한 것은 CV 쪽(`no_nbhd_stats`의 M1·M3를 CV에도 계산: 비교 대조 간격의 CV 짝을 만들기 위함, CV 실행을 한 번 중단하고 다시 돌렸다)과 보고 표의 형식이다. '
            '이 때문에 train 쪽 5-fold CV × 시드 3개(test에 한 번도 쓰이지 않은 자료) 결과를 헤드라인 대비마다 시험 결과 옆에 놓는다(7.6절).',
            '**감사 뒤 사후 수정(보고 단계만, 모델은 다시 돌리지 않았다).** 독립 감사의 지적을 test 결과를 본 뒤에 반영했다: 용량 헤드라인이 test R²로 규칙을 골랐던 것을 train 보류 fold R²로 규칙을 정하게 바꾸고 시드 평균·판정 규칙을 적용했다. '
            '비교 대조 표가 집합 (b)와 (c)를 섞던 것을 집합별로 나눴다. 비교 대조 `indic_formula`의 설명을 정확히 했다(약재 적응증·프로필 특징은 없지만 처방 필드 `f_n_herbs`, `f_fully_dosed`는 약재 목록에서 나온 값). '
            '시드 1개 행의 판정 문구를 3개 시드 규칙과 분리했다. 그룹 제거에 시드 평균 CI를 쓰고, 쌍 맥락 그룹 제거를 슬롯 간 상호작용의 근거로 부르던 문장을 지웠다. 이 가운데 용량 규칙의 선택만 헤드라인의 내용을 바꾼다.',
            '**시드가 바꾸는 것.** 최종 모델의 시드 0·1·2는 (i) 모델 시드(부스팅의 행·특징 추출 무작위성)와 (ii) 내부 조기종료 분할(train 계통의 15%를 시드마다 다르게 뗌)을 함께 바꾼다. '
            'train 행의 OOF 통계가 쓰는 5개 계통 그룹 배정(시드 0 기준)과 집합 (c)·(a)의 음성 추출, train/test 분할은 시드와 무관하게 고정이다. 그래서 시드 산포에는 분할·OOF 그룹 배정의 변동이 들어 있지 않다. '
            'CV에서는 fold 배정, OOF 그룹 배정, 조기종료 분할, 모델 시드가 모두 시드와 함께 바뀐다.',
            _round1_reuse_text()]


def _round1_reuse_text():
    """Disclosure for the analyses added after the panel review (round 1): decisions made after seeing test numbers, what was declared before the new models were scored, and the overlap of the salted test sets with the main test set."""
    import lineage_split
    ov = []
    for n in range(1, 6):
        ts = lineage_split.split_of(AF.grp.values, n) == 'test'
        ov.append(f'{(ts & (spl == "test")).sum() / ts.sum():.1%}')
    return ('**리뷰 라운드 1 뒤의 추가 분석(added after review (round 1)).** 추가 분석은 패널 심사 보고서와 이 문서의 test 수치를 본 뒤에 정했다. 판정 규칙(D6), 동등 한계, P2의 지표, Holm 가족, 파생 처방 층의 정의는 새 모델을 test로 채점하기 전에 선언했고 바꾸지 않았다(7.1절 D8). '
            '그래도 새 분석의 test 값은 이미 재사용한 test 위에서 나온 것이므로 확인이 아니라 보강이다. train 교차검증 짝을 인용하는 행은 단일 약재 증분 표(집합 (b), (c)), P2 분해 표(집합 (b); 집합 (c)의 M2g·M2s·M2nd는 CV를 돌리지 않았다)와 용량 조절 검정(집합 (b))이다. 층별·출처별·책 계열 전이·분할 민감도·반복 분할·후보 집합 (a) 행은 평가 전용 또는 test 전용이라 CV 짝이 없고(CV를 돌리지 않았다), 그 행의 "있음"은 test 쪽 판정일 뿐이다. '
            f'반복 분할(7.15절)은 같은 계통을 다시 해시해 test 집합을 바꾼다. 분할별 test 처방 가운데 주 분할의 test에도 들어 있던 처방의 비율은 {", ".join(ov)}(salt 1~5)이며, 이만큼의 test 재사용이 남는다. '
            '반복 분할에서는 시드 1개로 모델 학습 잡음이 분할 사이 산포에 섞여 있다.')


def _dose_caveat(meas, d):
    """One-sentence caveat per dose effect measure (which measure is the clean test of 'dose modulates the herb's indication effect')."""
    if meas == 'shap_slot':
        return ('주의: 이 측도(슬롯의 모든 특징 SHAP 합)는 슬롯 자신의 용량 특징(`s*_dose_share`)의 SHAP을 포함하므로, 용량 몫의 계단 함수가 그 특징 자신의 기여를 일부 그대로 설명한다. '
                '슬롯 순서와 약재 정체성에서 자유로운 측도는 아니지만 두 측도 가운데 has_e 플래그 측도가 이 질문에 더 가깝다.')
    b = _row(d, chosen_on_train=True)
    return (f'이 측도(has_e 플래그 SHAP)는 용량 분할이 학습된 has_e 신호를 설명하는 정도를 재는 하나의 측도이다. 슬롯은 용량 순위로 배정되고 슬롯 번호가 용량 순위를 담으므로 이 측도는 슬롯 순서와 분리되지 않으며(7.17절의 빈도 순서 슬롯), 모델 수준의 조절 검정도 7.17절에 있다. train이 고른 규칙의 Keum 1등급 대비는 {b.minus_keum_grade1:+.4f}이고 판정은 "{CLAIM_KO[b.minus_keum_grade1_claim]}"'
            f'(시드별 {b.minus_keum_grade1_seed_values})이다.' if b is not None else '')


def _lead_p1():
    """The headline sentence: the increment of monograph-derived features over the indic_formula comparator, both learners, train CV first and test as concordant evidence, with coverage (numbers from h1_comparators / h3_cv_contrasts / candidate_sets)."""
    h1 = _t('h1_comparators')
    if h1 is None:
        return ''
    parts = []
    for s_ in ('b', 'c'):
        d = h1[(h1.set == s_) & (h1.metric == 'mf')]
        g, l = _row(d[d.learner == 'LightGBM'], contrast=MONO), _row(d[d.learner == 'LogReg'], contrast=MONO)
        if g is None or l is None:
            continue
        cg, cl = _cv_cell(s_, "M3[no_nbhd_stats] - M3[indic_formula]").split(' (')[0], _cv_cell(s_, "M1[no_nbhd_stats] - M1[indic_formula]").split(' (')[0]
        parts.append(f'집합 ({s_}): LightGBM은 train CV {cg}, test {_ci_txt(g.value, g.lo, g.hi)}({CLAIM_KO[g.claim]}); 로지스틱 회귀는 train CV {cl}, test {_ci_txt(l.value, l.lo, l.hi)}({CLAIM_KO[l.claim]})')
    if not parts:
        return ''
    return ('구성 약재의 단일 약재 적응증(monograph)에서 나온 특징이 빈도 + 적응증 필드 + 처방 필드로 만든 비교 대조 위에 더하는 처방별 ROC-AUC는 다음과 같다. 1차 근거는 train 안의 계통 교차검증(5-fold × 시드 3개, 15회)이고 test(계통 단위 분할, 시험 자료는 재사용했다: 7.12절)는 일치하는 증거이다. '
            + '; '.join(parts) + '. 시드 평균 CI는 하나의 고정된 test 분할 위에서 모델 학습 잡음만 평균한 것이다. ' + ' '.join(_coverage_text(s_) for s_ in ('b', 'c')))


def _glance():
    """The headline results as sentences filled from the TSVs (every number comes from a file)."""
    ab, h1, dt, chk, cv, ls = _t('ablation_M1_M2_M2p_M3'), _t('h1_comparators'), _t('dose_threshold_train_test'), _t('split_checks'), _t('h3_cv_contrasts'), _t('split_size_stats')
    L = []
    if _lead_p1():
        L.append('- **연구 질문의 복원 부분(P1).** ' + _lead_p1())
    if h1 is not None:
        for s_ in ('b', 'c'):
            d = h1[(h1.set == s_) & (h1.metric == 'mf') & (h1.learner == 'LightGBM')]
            a, b, c = _row(d, contrast='indic_formula over frequency alone'), _row(d, contrast=MONO), _row(d, contrast=COOC)
            if a is not None and b is not None and c is not None:
                L.append(f'- **단일 약재 적응증(monograph)이 더하는 몫, 집합 ({s_}), 모델 A, LightGBM, 처방별 AUC.** 비교 대조(빈도 + 적응증·처방 필드)는 빈도 단독 대비 {_c(a.value, a.lo, a.hi)}({CLAIM_KO[a.claim]}). '
                         f'monograph에서 나온 슬롯·집계·용량 특징이 비교 대조 위에 더하는 몫은 **{_c(b.value, b.lo, b.hi)}**({CLAIM_KO[b.claim]}; train CV 짝: {_cv_cell(s_, "M3[no_nbhd_stats] - M3[indic_formula]")}). '
                         f'따로 보고하는 별개의 발견: 같은 코퍼스의 다른 처방에서 배운 동시출현 통계가 더하는 몫은 {_c(c.value, c.lo, c.hi)}이며 이것은 약재 적응증에서의 복원이 아니다. ' + _coverage_text(s_))
    if chk is not None:
        g = lambda rule: chk[(chk.rule == rule) & (chk.scope == 'analysis') & (chk.jaccard == 0.8)].iloc[0]
        a, b = g('size3rule'), g('lineage')
        L.append(f'- **분할.** 이전 분석(커밋 4c61c732)의 분할(크기 3 규칙)에서 train–test를 가로지르는 Jaccard ≥ 0.8 쌍 {int(a.cross_pairs_j08):,}쌍과 train 쌍둥이를 가진 test 처방 {int(a.twin_test_formulas_with_train_twin)}개가 현재 분할에서 {int(b.cross_pairs_j08)}쌍, {int(b.twin_test_formulas_with_train_twin)}개가 되었다. '
                 f'test는 {int(b.formulas_test):,}처방(이전 {int(a.formulas_test):,}), {int(b.changed_side_vs_size3rule):,}처방이 쪽을 바꿨다. 가장 큰 계통은 {int(b.largest_lineage)}처방(분석 처방 중 {b.largest_share:.1%}).')
    if ab is not None:
        pr = ab[(ab.split == 'lineage') & (ab.variant == 'full') & (ab.metric == 'mf')]
        for s_ in ('b', 'c'):
            d = pr[pr.set == s_]
            rs = [(q, _row(d, quantity=q)) for q in ('M2 - M1', 'M2p - M2', 'M3 - M2p', 'M3 - M2')]
            if all(r is not None for _, r in rs):
                L.append(f'- **H3, 집합 ({s_}) 모델 A, 처방별 AUC(시드 평균, 95% CI; 시드별 부호 일치).** ' + '; '.join(
                    f'{q.replace("M2p", "M2′")} {_c(r.value, r.lo, r.hi)} [{int(r.n_seeds_same_sign)}/{int(r.n_seeds)}] {CLAIM_KO[r.claim]}' for q, r in rs) +
                    '. 슬롯 사이에서 학습된 상호작용은 M3 − M2′이고, M3 − M2는 전역 상호작용을 포함한 모든 상호작용이다(범위·동등성·양성 대조: 7.16절). ' + _coverage_text(s_))
    if cv is not None:
        d = cv[(cv.metric == 'mf') & cv.contrast.isin(['M3[full] - M2p[full]', 'M2p[full] - M2[full]', 'M2[full] - M1[full]'])]
        if len(d):
            L.append('- **train CV(5-fold × 시드 3개, 15회).** ' + '; '.join(f'({r.set}) {r.contrast.replace("M2p", "M2′")} {r["mean"]:+.4f} ± {r.sd_runs:.4f}(같은 부호 {r.share_runs_same_sign:.2f})' for _, r in d.iterrows()))
    L.append('- **용량.** ' + _dose_claim_text())
    L.append('- **판정 표기와 시드 평균 CI.** `있음` = 시드 평균 계통 부트스트랩 CI가 0을 제외하고 세 시드의 부호가 모두 같음(시드 1개 행은 그렇게 표시). 시드 평균 CI는 하나의 고정된 test 집합 위에서 모델 학습 잡음을 평균한 것이며 어떤 계통이 test에 들어갔는가에 따른 분할 사이 변동은 담지 않는다(분할 사이 산포: 7.11절, 7.15절의 반복 분할). 연구 질문별 결론은 7.14절.')
    L.append('- **시험 자료 재사용·시드.** 7.12절.')
    return L


def write_summary():
    """summary.md and the README results block (between the step3 markers), assembled from the TSVs. Sentences with numbers are templates filled from the files."""
    sec = []
    def A(h, ls):
        try:
            ls = ls() if callable(ls) else ls
        except Exception as e:
            log(f'summary section {h} failed: {type(e).__name__}: {e}')
            ls = [f'(이 절을 만들지 못했다: {type(e).__name__}: {e})']
        sec.append(f'### {h}\n\n' + '\n\n'.join(ls))
    A('7.2 한눈에', _glance)
    A('7.3 분할', _lines_split)
    tm = [None] * 4
    try:
        tm = _metric_table('B/b'), _metric_table('A/b'), _metric_table('B/c'), _metric_table('A/c')
    except Exception as e:
        log(f'metric tables failed: {e}')
    A('7.4 test 지표', _sets_text() + ['모델 B(전 처방)·집합 (b), 시드 3개의 평균과 계통 부트스트랩 95% CI(괄호; 시드 평균의 부트스트랩), 대괄호는 시드별 값:\n\n' + (tm[0] or '(없음)'),
                      '모델 A(완전 용량 처방)·집합 (b):\n\n' + (tm[1] or '(없음)'),
                      '집합 (c) 모델 B / 모델 A:\n\n' + (tm[2] or '(없음)') + '\n\n' + (tm[3] or '(없음)'),
                      '지표 차이(`test_diffs.tsv`)·집합 (a)·A 대 B 같은 행 비교(`test_A_vs_B_same_rows.tsv`)는 TSV에 있다.'])
    A('7.5 H3: 단일 약재 비선형성 대 약재 간 조합 효과 (M3 − M2′)', lambda: _h3_text() + _h3_strata_text())
    A('7.6 헤드라인 대비: 시험과 train 5-fold × 시드 3개 CV 나란히', _side_text)
    A('7.7 H1: 약재 특징이 더하는 정보(비교 대조 `indic_formula`)', _h1_text)
    A('7.8 그룹 제거, SHAP 안정성', _drops_text)
    A('7.9 한국서·중국서(규칙 인정 기준)와 책 계열 전이', _bookclass_text)
    A('7.10 용량 문턱 대 Keum 등급 경계(train에서 정한 문턱)', _dose_text)
    A('7.11 분할 민감도', _sens_text)
    A('7.12 시험 자료 재사용과 시드 설계(공개)', _reuse_text)
    A('7.13 점검, 실패, 한계', lambda: _limits_text() + [_fixed_limits()])
    A('7.14 결론: 연구 질문별 주장', _concl_text)
    A('7.15 단일 약재 적응증(monograph)의 증분: 층별, 출처별, 책 분류 전이, 반복 분할 (리뷰 후 추가)', _p1_text)
    A('7.16 슬롯 사이 상호작용의 범위와 비가법 이득의 분해 (리뷰 후 추가)', lambda: _p2_text() + _n1_text())
    A('7.17 용량: 표현 세 가지와 모델 수준 조절 검정 (리뷰 후 추가)', _dose2_text)
    A('7.18 헤드라인 가족의 다중성 보정 (리뷰 후 추가)', _holm_text)
    A('7.19 train과 test 사이 특징 분포 이동 (리뷰 후 추가)', _shift_text)
    body = '\n\n'.join(sec)
    head = '(이 블록은 `python step3_models.py report`가 `results/step3/*.tsv`에서 쓴 것이다. 손으로 쓴 수치는 없다.)\n\n'
    os.makedirs(S3, exist_ok=True)
    open(f'{S3}/summary.md', 'w').write('# 3단계 결과 요약\n\n' + head + body + '\n')
    p = os.environ.get('STEP3_README', f'{HERE}/results/README.md')
    s = open(p).read()
    a, b = s.index('<!-- step3-begin -->'), s.index('<!-- step3-end -->')
    s = s[:a] + '<!-- step3-begin -->\n' + head + body + '\n' + s[b:]
    if '<!-- head-begin -->' in s:                                  # README head: question, framing, conclusion table, significance, related work, references (numbers from the TSVs)
        try:
            hb = _head_block()
        except Exception as e:
            log(f'head block failed: {type(e).__name__}: {e}')
            hb = f'(머리 블록을 만들지 못했다: {type(e).__name__}: {e})'
        a2, b2 = s.index('<!-- head-begin -->'), s.index('<!-- head-end -->')
        s = s[:a2] + '<!-- head-begin -->\n' + hb + '\n' + s[b2:]
    if '<!-- rq-begin -->' in s:                                    # README line 3: the research question, the same string as 7.14
        a4, b4 = s.index('<!-- rq-begin -->'), s.index('<!-- rq-end -->')
        s = s[:a4] + '<!-- rq-begin -->연구 질문(PI 개정): ' + RQ_KO + s[b4:]
    if '<!-- main-begin -->' in s:                                  # README header block: current main results (numbers from the TSVs)
        try:
            mb = '\n'.join(_main_block())
        except Exception as e:
            log(f'main block failed: {type(e).__name__}: {e}')
            mb = f'(주요 결과 블록을 만들지 못했다: {type(e).__name__}: {e})'
        a3, b3 = s.index('<!-- main-begin -->'), s.index('<!-- main-end -->')
        s = s[:a3] + '<!-- main-begin -->\n' + mb + '\n' + s[b3:]
    tmp = p + '.step3.tmp'
    open(tmp, 'w').write(s)
    os.replace(tmp, p)
    log('summary.md and README section 7 written')




# ---------------------------------------------------------------------- saved-prediction analyses added after review (round 1)
_TEST_STRATA = {}


def test_strata():
    """Per test formula (AF index): nearest-train herb-set Jaccard (on the mat-herb incidence the model sees), source book, formula year against the monograph source years, and whether a
    train formula of another lineage is a derivative (herb set contains / is contained in the test set, size difference <= 2, smaller set >= 4 herbs). Evaluation strata only; no refit."""
    if _TEST_STRATA:
        return _TEST_STRATA
    te, tr = np.where(spl == 'test')[0], np.where(spl == 'train')[0]
    nj = G['J'][np.ix_(te, tr)].max(1)
    sz = np.asarray(X.sum(1)).ravel()
    inter = (X[te] @ X[tr].T).tocsr()
    der = np.zeros(len(te), bool)
    for a in range(len(te)):
        row = inter.getrow(a)
        if len(row.indices) == 0:
            continue
        s_i, s_t = sz[te[a]], sz[tr[row.indices]]
        der[a] = ((row.data == np.minimum(s_i, s_t)) & (np.abs(s_t - s_i) <= 2) & (np.minimum(s_i, s_t) >= 4)).any()
    yr = AF.earliest_year.values.astype(float)[te]
    lab = {}
    lab['jaccard_band'] = np.array(['J<0.5', '0.5<=J<0.6', '0.6<=J<0.7', 'J>=0.7'])[np.digitize(nj, [0.5, 0.6, 0.7])]
    lab['source_book'] = np.where(AF.primary_book_name.values[te] == '동의보감', '동의보감', 'other books')
    lab['monograph_year'] = np.where(np.isnan(yr), 'year unknown', np.where(yr < 1613, 'formula earlier than the 동의보감 monograph (1613)', 'formula 1613 or later'))
    lab['derivative'] = np.where(der, 'has cross-split derivative', 'no cross-split derivative')
    for k, v in lab.items():
        _TEST_STRATA[k] = dict(zip(te.tolist(), v))
    _TEST_STRATA['_nearest_j'] = dict(zip(te.tolist(), nj.tolist()))
    return _TEST_STRATA


def report_h1_strata(fins):
    """The monograph increment (no_nbhd_stats - indic_formula) and the other H1 gaps within test strata (nearest-train Jaccard band, source book, monograph year, derivative), model A, every set
    with a ladder run; LightGBM (M3) and logistic regression (M1), seed mean with the claim rule. Evaluation only (added after review (round 1))."""
    ts = test_strata()
    rows = []
    for (m, s_), fin in fins.items():
        ab = fin.get('ablation') or {}
        if m != 'A' or not ab or ('indic_formula', 'M3', 0) not in ab:
            continue
        e = fin['ev']; fi = e['ii']
        seeds = sorted({k[2] for k in ab})
        for stype in ('jaccard_band', 'source_book', 'monograph_year', 'derivative'):
            lab_all = np.array([ts[stype][int(i)] for i in fi])
            for sname in sorted(set(lab_all)):
                mk = lab_all == sname
                ii_, y_, w_ = fi[mk], e['y'][mk], e['w'][mk]
                fu = len(np.unique(fam_id[ii_]))
                info = dict(model_set=f'{m}/{s_}', stratum_type=stype, stratum=sname, n_test_formulas=int(len(np.unique(ii_))), n_test_lineages=fu, n_pos=int(y_.sum()), added=ADDED)
                if fu < 10 or y_.sum() < 10:
                    rows.append(dict(info, learner='', contrast='(too few lineages or positives)')); continue
                W = boot_w(fu, 2000, SEED + 7)
                ev_ = {}
                for var in ('indic_formula', 'no_nbhd_stats', 'full'):
                    for mk_ in ('M1', 'M3'):
                        ev_[(var, mk_)] = [evaluate(ab[(var, mk_, sd)]['score'][mk], ii_, y_, w_, W) for sd in seeds]
                for mk_, ln in (('M3', 'LightGBM'), ('M1', 'LogReg')):
                    for va, vb, lab in (('no_nbhd_stats', 'indic_formula', 'monograph increment: no_nbhd_stats - indic_formula'), ('full', 'no_nbhd_stats', 'co-occurrence increment: full - no_nbhd_stats'),
                                        ('full', 'indic_formula', 'full - indic_formula')):
                        for mm in ('mf', 'roc', 'ap'):
                            rows.append(dict(info, learner=ln, contrast=lab, metric=mm, **seed_contrast(ev_[(va, mk_)], ev_[(vb, mk_)], mm)))
    if rows:
        tsv(pd.DataFrame(rows), 'h1_strata')


def seed_draws(RA, RB, mm):
    """Draw-wise seed mean of the paired differences (for p-values and equivalence intervals)."""
    return np.mean([a[mm + 'B'] - b[mm + 'B'] for a, b in zip(RA, RB)], axis=0)


EQ_MARGIN = 0.005      # declared before the new runs (round 1): equivalence margin for M3 - M2' on all three metrics


def report_shift():
    """Out-of-fold covariate shift: train rows (out-of-fold statistics) against test rows (full-reference statistics) for the label-statistic columns, per candidate set (model B rows).
    Mean, sd, quantiles, NaN rate, standardised mean difference and KS statistic. Added after review (round 1)."""
    from scipy.stats import ks_2samp
    trm, tem = spl == 'train', spl == 'test'
    st = label_stats_oof(trm, tem, 0)
    cols = ['ctx_knn20', 'herb_rate_max', 'herb_rate_mean', 'pair_rate_max', 'pair_rate_mean', 'eft_path_max', 'eft_path_mean', 'ind_freq']
    rows = []
    for sname in ('b', 'c', 'a'):
        r = ROWS[sname]
        for side, mask in (('train', trm), ('test', tem)):
            sel = mask[r['ii']]
            Xa, names, _ = assemble(r['ii'][sel][::3] if side == 'train' else r['ii'][sel], r['vv'][sel][::3] if side == 'train' else r['vv'][sel], st, False)
            for c in cols:
                v = Xa[:, names.index(c)]
                rows.append(dict(set=sname, side=side, feature=c, n_rows=len(v), nan_rate=float(np.isnan(v).mean()), mean=float(np.nanmean(v)), sd=float(np.nanstd(v)),
                                 q05=float(np.nanpercentile(v, 5)), q50=float(np.nanpercentile(v, 50)), q95=float(np.nanpercentile(v, 95)), _v=v))
    df = pd.DataFrame(rows)
    out = []
    for (sname, c), g in df.groupby(['set', 'feature']):
        a, b = g[g.side == 'train'].iloc[0], g[g.side == 'test'].iloc[0]
        va, vb = a._v[~np.isnan(a._v)], b._v[~np.isnan(b._v)]
        sd_p = np.sqrt((a.sd ** 2 + b.sd ** 2) / 2)
        out.append(dict(set=sname, feature=c, train_mean=a['mean'], test_mean=b['mean'], std_mean_diff=(b['mean'] - a['mean']) / sd_p if sd_p > 0 else np.nan, ks=float(ks_2samp(va, vb)[0]),
                        train_nan_rate=a.nan_rate, test_nan_rate=b.nan_rate, train_q05=a.q05, test_q05=b.q05, train_q50=a.q50, test_q50=b.q50, train_q95=a.q95, test_q95=b.q95, n_train=a.n_rows, n_test=b.n_rows, added=ADDED))
    tsv(pd.DataFrame(out), 'oof_covariate_shift')


def load_extras(model, setname):
    """Merge the ablation records of the final run and of every extra job for (model, set): {(variant, model, seed): record}; extras do not overwrite the final run's records
    (the M2 refit inside the 'constraints' job is kept under the key (variant, 'M2_refit', seed) as a reproducibility check)."""
    ab = {}
    fin = load_final(model, setname)
    if fin is not None:
        ab.update(fin.get('ablation') or {})
    for f in sorted(glob.glob(f'{WORK}/extra_{model}_{setname}_*.pkl')):
        if '_inject_' in os.path.basename(f):
            continue
        x = pickle.load(open(f, 'rb'))
        for k, v in x['ablation'].items():
            if k in ab:
                ab[(k[0], k[1] + '_refit', k[2])] = v
            else:
                ab[k] = v
    return ab, fin


LADDER_CONTRASTS = (('M2', 'M1'), ('M2p', 'M2'), ('M3', 'M2p'), ('M2g', 'M2'), ('M2s', 'M2'), ('M2p', 'M2s'), ('M2p', 'M2g'), ('M3', 'M2s'), ('M2', 'M2nd'))


def _eval_rows_of(setname, variant, ab, fin):
    """Evaluation rows of a variant: the final run's rows, restricted to formulas with <= 10 herbs for the small-formula variants."""
    xs = [pickle.load(open(f, 'rb')) for f in sorted(glob.glob(f'{WORK}/extra_A_{setname}_*.pkl')) if '_inject_' not in os.path.basename(f)]
    evr = fin['ev'] if fin is not None else xs[0]['ev']
    n_ = {len(v['score']) for k, v in ab.items() if k[0] == variant}
    if len(n_) != 1:
        return None
    n_ = n_.pop()
    rowsel = np.ones(len(evr['ii']), bool)
    if n_ != len(evr['ii']):
        rowsel = NH[evr['ii']] <= 10
        assert rowsel.sum() == n_, (variant, rowsel.sum(), n_)
    return evr['ii'][rowsel], evr['y'][rowsel], evr['w'][rowsel]


def report_ladder_extra():
    """Ladder contrasts of the models added after review (round 1) beside the existing ones, per variant, for model A: M2g - M2 (global x global), M2s - M2 (slot x one global), M2' - M2s,
    M2' - M2g, M3 - M2s, and M2 - M2nd (has_e x dose_share inside a slot, the model-level dose-modulation test); seed means with the claim rule. Also the paired book-class split of
    M2s - M2 and the equivalence verdict of M3 - M2' per variant."""
    rows, eq, eq2 = [], [], []
    for setname in ('b', 'c', 'a'):
        ab, fin = load_extras('A', setname)
        if not ab:
            continue
        for variant in sorted({k[0] for k in ab}):
            er = _eval_rows_of(setname, variant, ab, fin)
            if er is None:
                continue
            fi, y_, w_ = er
            fu = len(np.unique(fam_id[fi]))
            W = boot_w(fu, 2000, SEED + 7)
            seeds = sorted({k[2] for k in ab if k[0] == variant})
            cache = {}
            def res(mk, sd, mask=None):
                key = (mk, sd, None if mask is None else id(mask))
                if key not in cache:
                    sc = ab[(variant, mk, sd)]['score']
                    if mask is None:
                        cache[key] = evaluate(sc, fi, y_, w_, W)
                    else:
                        fu2 = len(np.unique(fam_id[fi[mask]]))
                        cache[key] = evaluate(sc[mask], fi[mask], y_[mask], w_[mask], boot_w(fu2, 2000, SEED + 7))
                return cache[key]
            meta = dict(model_set=f'A/{setname}', variant=variant, n_test_formulas=int(len(np.unique(fi))), n_test_lineages=fu, added=ADDED)
            have = lambda mk: all((variant, mk, sd) in ab for sd in seeds)
            for a_, b_ in LADDER_CONTRASTS:
                if have(a_) and have(b_):
                    for mm in ('mf', 'roc', 'ap'):
                        rows.append(dict(meta, population='all test rows', contrast=f'{a_} - {b_}', metric=mm, **seed_contrast([res(a_, sd) for sd in seeds], [res(b_, sd) for sd in seeds], mm)))
            kor = (AF.book_class.values[fi] == 'Korean')
            for cls, mask in ((('Korean books', kor), ('Chinese books', ~kor)) if variant == 'full' else ()):
                for a_, b_ in (('M2s', 'M2'), ('M2g', 'M2'), ('M2p', 'M2'), ('M3', 'M2p')):
                    if have(a_) and have(b_) and mask.sum() > 0:
                        rows.append(dict(meta, population=cls, contrast=f'{a_} - {b_}', metric='mf', **seed_contrast([res(a_, sd, mask) for sd in seeds], [res(b_, sd, mask) for sd in seeds], 'mf')))
            if have('M3') and have('M2p'):
                RA, RB = [res('M3', sd) for sd in seeds], [res('M2p', sd) for sd in seeds]
                for mm in ('mf', 'roc', 'ap'):
                    c = seed_contrast(RA, RB, mm); dr = seed_draws(RA, RB, mm); lo90, hi90 = [float(x) for x in np.percentile(dr, [5, 95])]
                    within = bool(lo90 > -EQ_MARGIN and hi90 < EQ_MARGIN)
                    eq.append(dict(model_set=f'A/{setname}', variant=variant, contrast="M3 - M2'", metric=mm, value=c['value'], lo95=c['lo'], hi95=c['hi'], lo90=lo90, hi90=hi90, margin=EQ_MARGIN, within_margin=within,
                                   verdict='equivalent within the margin (90% interval inside)' if within else ('CI excludes 0' if (c['lo'] > 0 or c['hi'] < 0) else 'not shown equivalent (interval wider than the margin)'),
                                   seed_values=c['seed_values'], share_test_formulas_gt10_herbs=float((NH[np.unique(fi)] > 10).mean()), n_test_formulas=int(len(np.unique(fi))), added=ADDED))
            if have('M2') and have('M2nd'):               # model-level dose-modulation test: M2 minus M2nd (has_e x dose_share inside a slot forbidden); same margin as M3 - M2' (applied after the first values were seen)
                RA, RB = [res('M2', sd) for sd in seeds], [res('M2nd', sd) for sd in seeds]
                for mm in ('mf', 'roc', 'ap'):
                    c = seed_contrast(RA, RB, mm); dr = seed_draws(RA, RB, mm); lo90, hi90 = [float(x) for x in np.percentile(dr, [5, 95])]
                    within = bool(lo90 > -EQ_MARGIN and hi90 < EQ_MARGIN)
                    eq2.append(dict(model_set=f'A/{setname}', variant=variant, contrast='M2 - M2nd', metric=mm, value=c['value'], lo95=c['lo'], hi95=c['hi'], lo90=lo90, hi90=hi90, margin=EQ_MARGIN, within_margin=within,
                                    verdict='equivalent within the margin (90% interval inside)' if within else ('CI excludes 0' if (c['lo'] > 0 or c['hi'] < 0) else 'not shown equivalent (interval wider than the margin)'),
                                    seed_values=c['seed_values'], n_seeds=c['n_seeds'], claim=c['claim'], n_test_formulas=int(len(np.unique(fi))), added=ADDED))
    if rows:
        tsv(pd.DataFrame(rows), 'ladder_contrasts')
    if eq:
        tsv(pd.DataFrame(eq), 'equivalence_m3_m2p')
    if eq2:
        tsv(pd.DataFrame(eq2), 'equivalence_dose_modulation')


def report_interactions():
    """Slot property x single global interactions of the M2s models (exact four-point contrast; see pair_interactions): all pairs, seed means, rank per seed, seed stability (in the top 15 of
    every seed), direction (sign of the mean interaction and Spearman with the global), terciles of the global, sign change point, and Korean / Chinese replication. Failed candidates are
    kept in the table with the reason. Added after review (round 1)."""
    out = []
    for setname in ('b', 'c'):
        f = f'{WORK}/extra_A_{setname}_constraints.pkl'
        if not os.path.exists(f):
            continue
        x = pickle.load(open(f, 'rb'))
        d = pd.concat(x['interactions'].values(), ignore_index=True)
        d['rank_in_seed'] = d.groupby('seed').mean_abs.rank(ascending=False)
        g = d.groupby(['slot_property', 'global_feature'])
        agg = g.agg(mean_abs=('mean_abs', 'mean'), mean_signed=('mean_signed', 'mean'), mean_abs_active=('mean_abs_active', 'mean'), mean_signed_active=('mean_signed_active', 'mean'),
                    spearman_g_vs_I=('spearman_g_vs_I', 'mean'), n_seeds=('seed', 'nunique'), best_rank=('rank_in_seed', 'min'), worst_rank=('rank_in_seed', 'max'),
                    seeds_in_top15=('rank_in_seed', lambda r: int((r <= 15).sum())), mean_abs_korean=('mean_abs_korean', 'mean'), mean_signed_korean=('mean_signed_korean', 'mean'),
                    mean_abs_chinese=('mean_abs_chinese', 'mean'), mean_signed_chinese=('mean_signed_chinese', 'mean'), signed_seed_sign_agree=('mean_signed', lambda v: float(max((v > 0).mean(), (v < 0).mean()))))
        for c in ('mean_I_lowest_tercile_of_g', 'mean_I_highest_tercile_of_g', 'sign_change_at_g'):
            if c in d.columns:
                agg[c] = g[c].mean()
        agg = agg.reset_index().sort_values('mean_abs', ascending=False).reset_index(drop=True)
        agg.insert(0, 'rank', np.arange(1, len(agg) + 1))
        agg.insert(0, 'model_set', f'A/{setname}')
        nseed = agg.n_seeds.max()
        agg['stable_top15_all_seeds'] = agg.seeds_in_top15 == nseed
        agg['same_sign_korean_chinese'] = np.sign(agg.mean_signed_korean) == np.sign(agg.mean_signed_chinese)
        agg['sign_stable_over_seeds'] = agg.signed_seed_sign_agree == 1.0
        def verdict(r):
            bad = []
            if not r.stable_top15_all_seeds:
                bad.append('not in the top 15 of every seed')
            if not r.same_sign_korean_chinese:
                bad.append('opposite sign in Korean and Chinese books')
            if not r.sign_stable_over_seeds:
                bad.append('sign differs between seeds')
            return 'replicated' if not bad else 'failed: ' + '; '.join(bad)
        agg['verdict'] = agg.apply(verdict, axis=1)
        agg['added'] = ADDED
        out.append(agg)
    if out:
        tsv(pd.concat(out, ignore_index=True), 'interactions_m2s')


# ---------------------------------------------------------------------- special runs added after review (round 1)
def _pk(pattern):
    return sorted(glob.glob(f'{WORK}/{pattern}'))


def _gap_rows(ab_res, seeds, learner_models, label, meta, pairs=(('no_nbhd_stats', 'indic_formula'),), metrics=('mf', 'roc', 'ap')):
    """seed-mean H1 gaps from stored evaluate() results: ab_res[(variant, model, seed)] -> res."""
    rows = []
    for mk, ln in learner_models:
        for va, vb in pairs:
            if all((va, mk, sd) in ab_res and (vb, mk, sd) in ab_res for sd in seeds):
                for mm in metrics:
                    rows.append(dict(meta, learner=ln, contrast=f'{va} - {vb}', metric=mm, **seed_contrast([ab_res[(va, mk, sd)] for sd in seeds], [ab_res[(vb, mk, sd)] for sd in seeds], mm)))
    return rows


def report_mono_source():
    """Monograph increment (no_nbhd_stats - indic_formula) refit with the single-herb indications of one source book only: 東醫寶鑑 (1613) or the 耘谷本草學 textbook (2004); the herbs of the other
    source (and the 477 herbs without a source) have none. The comparator indic_formula is refit on the same candidate rows. Added after review (round 1)."""
    rows = []
    for setname in ('b', 'c'):
        for src, lab in (('dongui', '동의보감 only (herbs whose monograph source is 동의보감)'), ('textbook', '운곡본초학 only (herbs whose monograph source is the 2004 textbook)')):
            f = f'{WORK}/xs_A_{setname}_h1_mono_{src}.pkl'
            if not os.path.exists(f):
                continue
            x = pickle.load(open(f, 'rb'))
            ab = {k: v['res'] for k, v in x['ablation'].items()}
            seeds = sorted({k[2] for k in ab})
            meta = dict(model_set=f'A/{setname}', monograph_source=lab, n_test_formulas=x['meta']['indic_formula']['n_eval_formulas'], n_test_lineages=x['meta']['indic_formula']['n_eval_lineages'], added=ADDED)
            rows += _gap_rows(ab, seeds, (('M3', 'LightGBM'), ('M1', 'LogReg')), lab, meta)
        ab_all, fin = load_extras('A', setname)
        if fin is not None:
            resall = {k: v['res'] for k, v in ab_all.items()}
            seeds = sorted({k[2] for k in resall})
            meta = dict(model_set=f'A/{setname}', monograph_source='all sources (the main analysis)', n_test_formulas=int(len(np.unique(fin['ev']['ii']))), n_test_lineages=int(len(np.unique(fam_id[fin['ev']['ii']]))), added=ADDED)
            rows += _gap_rows(resall, seeds, (('M3', 'LightGBM'), ('M1', 'LogReg')), 'all', meta)
    if rows:
        tsv(pd.DataFrame(rows), 'h1_monograph_source')


def transfer_flags(direction):
    """Near-duplicate flags for the book-class transfer: a test formula of the evaluated class is flagged when a train formula of the other (reference) class has the same base name and
    overlapping indications, or herb-set Jaccard >= 0.6 and overlapping indications (indications = the vocabulary labels Y)."""
    kor = AF.book_class.values == 'Korean'
    ev_cls, ref_cls = (kor, ~kor) if direction == 'C2K' else (~kor, kor)       # C2K: train Chinese, test Korean
    te = np.where((spl == 'test') & ev_cls)[0]
    trn = np.where((spl == 'train') & ref_cls)[0]
    Jm = G['J'][np.ix_(te, trn)]
    ov = (Y[te].astype(np.float32) @ Y[trn].astype(np.float32).T) > 0
    bnv = AF.base_name.fillna('').astype(str).to_numpy(dtype=object)
    bn, uq = pd.factorize(bnv)                                                  # integer codes: a 2-d comparison of pandas string arrays is not supported
    nonempty = bnv != ''
    same = (bn[te][:, None] == bn[trn][None, :]) & nonempty[te][:, None]
    flag = ((same | (Jm >= 0.6)) & ov).any(1)
    return dict(zip(te.tolist(), flag.tolist()))


def report_h1_transfer():
    """The monograph increment under book-class transfer (train and reference statistics from one class only, scored on the other class's test formulas), 3 seeds, with a deduplicated row that
    drops the flagged test formulas (near-duplicates of the reference class's train formulas; see transfer_flags). Added after review (round 1)."""
    rows = []
    for setname in ('b', 'c'):
        for tr_ in ('C2K', 'K2C'):
            f = f'{WORK}/xs_A_{setname}_h1_{tr_}.pkl'
            if not os.path.exists(f):
                continue
            x = pickle.load(open(f, 'rb'))
            ab = x['ablation']; seeds = sorted({k[2] for k in ab}); ev = x['ev']; fi = ev['ii']
            flags = transfer_flags(tr_)
            fl = np.array([flags[int(i)] for i in fi])
            for pop, mask in (('all test formulas of the class', np.ones(len(fi), bool)), ('deduplicated (flagged formulas removed)', ~fl)):
                fu = len(np.unique(fam_id[fi[mask]]))
                W = boot_w(fu, 2000, SEED + 7)
                res = {}
                for (var, mk, sd), rec in ab.items():
                    res[(var, mk, sd)] = evaluate(rec['score'][mask], fi[mask], ev['y'][mask], ev['w'][mask], W)
                meta = dict(model_set=f'A/{setname}', direction={'C2K': 'train Chinese books -> test Korean books', 'K2C': 'train Korean books -> test Chinese books'}[tr_], population=pop,
                            n_test_formulas=int(len(np.unique(fi[mask]))), n_flagged_formulas=int(len(np.unique(fi[fl]))), n_test_lineages=fu, added=ADDED)
                rows += _gap_rows(res, seeds, (('M3', 'LightGBM'), ('M1', 'LogReg')), '', meta)
    if rows:
        tsv(pd.DataFrame(rows), 'h1_transfer')


def report_repeated_splits():
    """Repeated lineage splits (added after review (round 1)): the same lineages re-hashed with salt 1..5 plus the main split (seed 0 everywhere, one seed per split): the monograph increment
    (no_nbhd_stats - indic_formula, LightGBM), M2s - M2 and M3 - M2' on per-formula AUC, per split and mean / sd over the splits."""
    per = []
    ab_main, fin = load_extras('A', 'b')
    srcs = [('main split', {k: v['res'] for k, v in ab_main.items() if k[2] == 0})]
    for n in range(1, 6):
        f = f'{WORK}/xs_A_b_h1_ladder_s4_salt{n}.pkl'
        if os.path.exists(f):
            x = pickle.load(open(f, 'rb'))
            srcs.append((f'salt {n}', {k: v['res'] for k, v in x['ablation'].items() if k[2] == 0}))
    defs = [('monograph increment (LightGBM): no_nbhd_stats - indic_formula', ('no_nbhd_stats', 'M3'), ('indic_formula', 'M3')),
            ('co-occurrence increment (LightGBM): full - no_nbhd_stats', ('full', 'M3'), ('no_nbhd_stats', 'M3')),
            ("M2s - M2 (slot x one global)", ('full', 'M2s'), ('full', 'M2')), ("M2' - M2", ('full', 'M2p'), ('full', 'M2')), ("M3 - M2'", ('full', 'M3'), ('full', 'M2p'))]
    for name, res in srcs:
        for lab, a_, b_ in defs:
            if (a_[0], a_[1], 0) in res and (b_[0], b_[1], 0) in res:
                ra, rb = res[(a_[0], a_[1], 0)], res[(b_[0], b_[1], 0)]
                d = ra['mf'] - rb['mf']; lo, hi = ci(ra['mfB'] - rb['mfB'])
                per.append(dict(split=name, quantity=lab, metric='mf', value=d, lo=lo, hi=hi, ci_excludes_0=bool(lo > 0 or hi < 0)))
    if not per:
        return
    df = pd.DataFrame(per)
    summ = df.groupby('quantity').agg(n_splits=('value', 'size'), mean=('value', 'mean'), sd=('value', 'std'), min=('value', 'min'), max=('value', 'max'), n_ci_excl0=('ci_excludes_0', 'sum'),
                                      n_same_sign=('value', lambda v: int((np.sign(v) == np.sign(v.mean())).sum()))).reset_index()
    df['row_type'] = 'per split (seed 0)'; summ['row_type'] = 'summary over splits'
    out = pd.concat([df, summ], ignore_index=True)
    out['added'] = ADDED
    tsv(out, 'repeated_splits')


def _mf(score, yy, iiev):
    """mean over families of the mean per-formula AUC (the `mf` of evaluate, without the bootstrap)"""
    fa = formula_auc(score, yy, iiev)
    v = pd.DataFrame({'fam': fam_id[fa.index.values], 'a': fa.values}).dropna()
    return float(v.groupby('fam').a.mean().mean())


def _pcorr(Gm, x):
    x = x.astype(np.float64); xc = x - x.mean(); Gc = Gm.astype(np.float64) - Gm.astype(np.float64).mean(0)
    den = np.sqrt((Gc ** 2).sum(0) * (xc ** 2).sum())
    return np.where(den > 0, (Gc.T @ xc) / np.where(den > 0, den, 1), 0.0)


def xslot_design():
    """Design of the cross-slot positive control (added after review (round 1)). Writes positive_control_rule_checks.tsv (candidate search, correlation of the rule with every global feature, accessible-feature AUC of
    the modifier) and positive_control_design.tsv (expected effect against the flip fraction pi, and the pi chosen for each target effect).
    Search: every (slot i, slot j != i, property p of slot j) with >= XSLOT_CRIT['min_rows_share'] of the train rows in the rule region, the modifier present in a share of the has_e rows of slot i inside
    XSLOT_CRIT['frac'] (neither rare nor constant), and a positive rate inside the rule region within XSLOT_CRIT['nat_ratio'] of the rate in the other has_e rows of slot i (no natural association to confound the control);
    among those the rule whose largest absolute Pearson correlation with any global feature (train rows) is smallest. It must be < XSLOT_CRIT['max_corr'].
    Expected effect of an injected rule at flip fraction pi (per-formula AUC, mean over families, test rows): the best oracle score that adds a log-odds shift d to the un-injected M2' score on the rule rows, minus the
    best score that adds a shift d_a to the has_e rows of slot i alone (what a slot-additive model can learn from the injection); both maximised over a grid of shifts, on the injected test labels. M2' sees slot i and every
    global but never slot i and slot j together, so the difference is the part only a cross-slot term can add."""
    t0 = time.time()
    P, E = spl == 'train', spl == 'test'
    st = label_stats_oof(P, E, 0)
    r = ROWS['b']
    sel = (P | E)[r['ii']] & (FD[r['ii']] > 0)
    ii, vv, y = r['ii'][sel], r['vv'][sel], r['y'][sel]
    Xa, names, groups = assemble(ii, vv, st, True)
    tr, ev = P[ii], E[ii]
    gj = [j for j, n in enumerate(names) if not re.match(r's\d+_', n)]
    gn = [names[j] for j in gj]
    G = Xa[:, gj].astype(np.float32)
    mu = np.nanmean(G[tr], 0); G = np.where(np.isnan(G), mu, G).astype(np.float32)
    sd = G[tr].std(0); okc = sd > 0
    Gz = np.where(okc, (G[tr] - mu) / np.where(okc, sd, 1), 0).astype(np.float32)
    H3 = np.column_stack([np.nan_to_num(Xa[:, names.index(f's{k}_has_e_L3')]) > 0 for k in range(1, NSLOT + 1)])
    PRP = {(k, p): np.nan_to_num(Xa[:, names.index(f's{k}_{p}')]) > 0 for k in range(1, NSLOT + 1) for p in HF_NAMES}
    log(f'design: rows {len(y)} (train {int(tr.sum())}, test {int(ev.sum())}), {len(gn)} globals ({time.time()-t0:.0f}s)')
    ntr, cr = int(tr.sum()), XSLOT_CRIT
    cands = []
    for i in range(1, NSLOT + 1):
        hi_ = H3[:, i - 1] & tr
        for j in range(1, NSLOT + 1):
            if i == j:
                continue
            for p in HF_NAMES:
                Rr = H3[:, i - 1] & PRP[(j, p)]
                n = int((Rr & tr).sum())
                if n < cr['min_rows_share'] * ntr:
                    continue
                frac = float(PRP[(j, p)][hi_].mean())
                if not (cr['frac'][0] <= frac <= cr['frac'][1]):
                    continue
                rr, ro = float(y[Rr & tr].mean()), float(y[hi_ & ~Rr].mean())
                ratio = rr / ro if ro > 0 else np.inf
                if abs(ratio - 1) > cr['nat_ratio']:
                    continue
                x = Rr[tr].astype(np.float64); xc = (x - x.mean()) / x.std()
                c = np.where(okc, (Gz.T @ xc.astype(np.float32)) / ntr, 0.0); k = int(np.argmax(np.abs(c)))
                cands.append(dict(slot_i=i, slot_j=j, prop=p, n_rule_rows_train=n, share_of_train_rows=n / ntr, frac_of_has_e_rows_of_slot_i=frac, pos_rate_ratio=ratio, max_abs_corr=float(abs(c[k])), argmax_global=gn[k]))
    cd = pd.DataFrame(cands).sort_values('max_abs_corr').reset_index(drop=True)
    log(f'design: {len(cd)} candidate rules pass the structural criteria ({time.time()-t0:.0f}s)')
    ch = cd.iloc[0]
    chosen = (int(ch.slot_i), int(ch.slot_j), ch['prop'])
    assert chosen == XSLOT and ch.max_abs_corr < cr['max_corr'], f'search chose {chosen} (max |corr| {ch.max_abs_corr:.3f}), XSLOT is {XSLOT}'
    i, j, p = XSLOT
    R = xslot_rule(Xa, names)
    chk = [dict(check='candidate search', item=f'rank {k+1}: slot {c.slot_i} has_e_L3 AND slot {c.slot_j} {c.prop}', value=c.max_abs_corr, value2=c.n_rule_rows_train,
                detail=f'max |corr| with a global ({c.argmax_global}); rows in the rule region (train); share of has_e rows of slot i with the modifier {c.frac_of_has_e_rows_of_slot_i:.3f}; positive-rate ratio {c.pos_rate_ratio:.3f}')
           for k, c in cd.head(10).iterrows()]
    chk.append(dict(check='candidate search', item='number of candidates passing the structural criteria', value=len(cd), value2=np.nan, detail=f'of {NSLOT * (NSLOT - 1) * len(HF_NAMES)} (i, j, p); criteria {cr}'))
    for nm, m in (('train', tr), ('test', ev), ('train+test', np.ones(len(y), bool))):
        c = _pcorr(G[m], R[m])
        for g_, cv in zip(gn, c):
            chk.append(dict(check=f'Pearson correlation of the rule with a global feature ({nm} rows)', item=g_, value=float(cv), value2=np.nan, detail=''))
    cm = [x for x in chk if x['check'].startswith('Pearson')]
    chk.append(dict(check='largest |correlation| over globals and row sets', item=max(cm, key=lambda x: abs(x['value']))['item'], value=max(abs(x['value']) for x in cm), value2=np.nan, detail='must be < ' + str(cr['max_corr'])))
    for nm, m in (('train', tr), ('test', ev)):
        chk.append(dict(check=f'rule region ({nm} rows)', item='rows', value=int((R & m).sum()), value2=float((R & m).sum() / m.sum()),
                        detail=f'positive rate in the rule region {float(y[R & m].mean()):.4f}; positive rate in the other has_e rows of slot {i} {float(y[H3[:, i - 1] & ~R & m].mean()):.4f}; rows with the modifier among has_e rows of slot {i} {float(PRP[(j, p)][H3[:, i - 1] & m].mean()):.3f}'))
    # accessible-feature check: can the modifier be predicted, among the has_e rows of slot i, from what a M2' path may combine (slot i features + all globals)?
    acc = gj + [k for k, n in enumerate(names) if n.startswith(f's{i}_')]
    accj = acc + [k for k, n in enumerate(names) if n.startswith(f's{j}_')]
    mt, me = tr & H3[:, i - 1], ev & H3[:, i - 1]
    tg = PRP[(j, p)]
    prm = dict(objective='binary', learning_rate=0.1, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8, verbosity=-1, num_threads=THREADS, seed=SEED)
    for lab, cols in (('slot i features + all globals (what a M2\' path can combine)', acc), ('the same + the features of slot j (sanity: the modifier is readable there)', accj)):
        bst = lgb.train(prm, lgb.Dataset(Xa[mt][:, cols], tg[mt]), 150)
        auc = float(roc_auc_score(tg[me], bst.predict(Xa[me][:, cols], num_threads=THREADS)))
        chk.append(dict(check='AUC of predicting the modifier of slot j among the has_e rows of slot i (train fit, test rows)', item=lab, value=auc, value2=int(me.sum()), detail='0.5 = not predictable'))
    tsv(pd.DataFrame(chk).assign(added=ADDED), 'positive_control_rule_checks')
    log(f'design: rule checks written ({time.time()-t0:.0f}s)')
    # calibration of the flip fraction
    fin = load_final('A', 'b'); e_ = fin['ev']
    assert np.array_equal(e_['ii'], ii[ev]) and np.array_equal(e_['vv'], vv[ev]) and np.array_equal(e_['y'], y[ev])
    s0 = fin['ablation'][('full', 'M2p', 0)]['score'].astype(np.float64); mf0 = fin['ablation'][('full', 'M2p', 0)]['res']['mf']; del fin
    iiev, Rev, hev = ii[ev], R[ev], H3[ev, i - 1]
    assert abs(_mf(s0, y[ev], iiev) - mf0) < 1e-9
    u = np.random.default_rng(SEED + 5252).random(len(y))

    def effect(pi):
        fl = R & ~y & (u < pi); ye = (y | fl)[ev]
        o = max(_mf(s0 + d * Rev, ye, iiev) for d in (0.5, 1, 1.5, 2, 3, 4, 6, 8))
        a = max(_mf(s0 + d * hev, ye, iiev) for d in (0, 0.25, 0.5, 1, 1.5, 2, 3, 4))
        return dict(pi=pi, n_flips_train=int(fl[tr].sum()), n_flips_test=int(fl[ev].sum()), mf_unaware=_mf(s0, ye, iiev), mf_slot_additive=a, mf_oracle=o, effect=o - a)
    rows = [dict(row_type='grid', target_effect=np.nan, **effect(pi)) for pi in XSLOT_GRID]
    g = pd.DataFrame(rows)
    lp = np.log(g.pi.values); ef = np.maximum.accumulate(g.effect.values)
    for tg_ in XSLOT_TARGETS:
        assert ef[0] <= tg_ <= ef[-1], f'target {tg_} outside the grid effects {ef[0]:.4f}..{ef[-1]:.4f}'
        pi_ = float(f'{np.exp(np.interp(tg_, ef, lp)):.3g}')
        best = effect(pi_); lo_, hi_ = np.exp(lp[max(np.searchsorted(ef, tg_) - 1, 0)]), np.exp(lp[min(np.searchsorted(ef, tg_), len(lp) - 1)])
        for _ in range(10):                          # refine inside the bracketing grid interval until the effect is within 5% of the target (flip draws are fixed, so the effect is a function of pi)
            if abs(best['effect'] - tg_) <= 0.05 * tg_:
                break
            if best['effect'] < tg_: lo_ = pi_
            else: hi_ = pi_
            pi_ = float(f'{np.sqrt(lo_ * hi_):.3g}'); best = effect(pi_)
        rows.append(dict(row_type='chosen', target_effect=tg_, **best))
    out = pd.DataFrame(rows); out['rule'] = f'slot {i} has_e_L3 AND slot {j} {p}'; out['added'] = ADDED
    tsv(out, 'positive_control_design', fmt='%.6g')
    log(f'design done ({time.time()-t0:.0f}s)')


def report_positive_control():
    """Positive controls (added after review (round 1)), one seed each (labelled as such): negatives are flipped to positive in train and test and M2, M2', M3 are refit; M3 - M2' is the effect the ladder detects.
    Design 1 (aggregate rule): a fraction pi of the negatives among rows with >= 2 slots having has_e = 1 (an aggregate feature, the number of matching herbs, also encodes the rule).
    Design 2 (cross-slot rule): a fraction pi of the negatives among rows where the herb in slot i matches the indication and the herb in slot j has property p (no global feature encodes it; xslot_design);
    pi is set so that the expected per-formula AUC effect of the cross-slot term is the target (positive_control_design.tsv)."""
    rows = []
    dsg = _t('positive_control_design')
    specs = [('aggregate rule: >= 2 slots have has_e', [(f'{WORK}/extra_A_b_inject_{pi}.pkl', f'inject_{pi}', pi, np.nan) for pi in (0.005, 0.01, 0.02, 0.04, 0.08)])]
    if dsg is not None:
        specs.append(('cross-slot rule: slot i has_e AND slot j property', [(f'{WORK}/extra_A_b_inject_xslot_t{tg:g}.pkl', f'xslot_t{tg:g}', float(_row(dsg, row_type='chosen', target_effect=tg).pi), tg) for tg in XSLOT_TARGETS]))
    for lab, lst in specs:
        for f, v, pi, tg in lst:
            if not os.path.exists(f):
                continue
            x = pickle.load(open(f, 'rb')); ab = x['ablation']
            im = (x.get('meta') or {}).get(v, {}).get('inject') or {}
            ex = np.nan
            if dsg is not None and not np.isnan(tg):
                ex = float(_row(dsg, row_type='chosen', target_effect=tg).effect)
            for a_, b_ in (('M3', 'M2p'), ('M2p', 'M2'), ('M3', 'M2')):
                for mm in ('mf', 'roc', 'ap'):
                    c = seed_contrast([ab[(v, a_, 0)]['res']], [ab[(v, b_, 0)]['res']], mm)
                    rows.append(dict(design=lab, pi=pi, target_effect=tg, expected_effect=ex, n_rule_rows_eval=im.get('n_rule_rows_eval', np.nan), n_flips_eval=im.get('n_flips_eval', np.nan),
                                     contrast=f'{a_} - {b_}', metric=mm, **c, added=ADDED))
    if rows:
        tsv(pd.DataFrame(rows), 'positive_control')


def _pvals(d):
    """two-sided bootstrap p-value of a mean contrast from its draws"""
    d = np.asarray(d)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return float(max(p, 1.0 / (len(d) + 1)))


def report_holm():
    """Holm adjustment over the headline family (added after review (round 1)): monograph increment (sets b and c, LightGBM), M2s - M2, M3 - M2', the dose-modulation test M2 - M2nd;
    per-formula AUC, two-sided p-values from the lineage-bootstrap draws of the seed-mean contrast."""
    fam = []
    for setname in ('b', 'c'):
        ab, fin = load_extras('A', setname)
        if not ab:
            continue
        seeds = sorted({k[2] for k in ab if k[0] == 'full'})
        def mk(va, a_, vb, b_, lab):
            if all((va, a_, sd) in ab and (vb, b_, sd) in ab for sd in seeds):
                RA, RB = [ab[(va, a_, sd)]['res'] for sd in seeds], [ab[(vb, b_, sd)]['res'] for sd in seeds]
                c = seed_contrast(RA, RB, 'mf'); fam.append(dict(claim=lab, model_set=f'A/{setname}', value=c['value'], lo=c['lo'], hi=c['hi'], p=_pvals(seed_draws(RA, RB, 'mf')), seed_values=c['seed_values'], claim_rule=c['claim']))
        mk('no_nbhd_stats', 'M3', 'indic_formula', 'M3', 'monograph increment (LightGBM)')
        mk('full', 'M2s', 'full', 'M2', 'M2s - M2 (slot x one global)')
        mk('full', 'M3', 'full', 'M2p', "M3 - M2' (cross-slot)")
        mk('full', 'M2', 'full', 'M2nd', 'M2 - M2nd (has_e x dose_share inside a slot)')
    if not fam:
        return
    df = pd.DataFrame(fam).sort_values('p').reset_index(drop=True)
    m = len(df)
    holm = np.maximum.accumulate((m - np.arange(m)) * df.p.values)
    df['holm_p'] = np.minimum(holm, 1.0)
    df['survives_holm_0.05'] = df.holm_p < 0.05
    df['family_size'] = m; df['metric'] = 'mf'; df['added'] = ADDED
    tsv(df, 'holm_headline_family')


def _herb_median_dose():
    """Median dose (g) of every herb over the train fully dosed formulas (label-free; used for the relative dose)."""
    d = collections.defaultdict(list)
    for i in np.where((spl == 'train') & (FD > 0))[0]:
        for h, g in G['dose_of'][AF.preCd.values[i]].items():
            if np.isfinite(g) and g > 0:
                d[h].append(g)
    return {h: float(np.median(v)) for h, v in d.items()}


def _add_rel_dose(D, hmed):
    """relative dose of every slot row: the dose of the slot's herb in that formula divided by the herb's median dose over train formulas (NaN when unknown)."""
    rel = np.full(len(D), np.nan)
    for r, (f, k) in enumerate(zip(D.f.values, D.slot.values)):
        h = PT['SLOT_H'][int(f), int(k) - 1]
        g = G['dose_of'][AF.preCd.values[int(f)]].get(int(h), np.nan) if h >= 0 else np.nan
        if h in hmed and np.isfinite(g):
            rel[r] = g / hmed[h]
    return D.assign(rel=rel)


def dose_protocol(Dtr, tests, xname, label, meas='shap_has_e'):
    """The train-side rule protocol of dose_threshold, applied to the has_e-flag SHAP measure with x = `xname` (raw dose share or relative dose): 1- and 3-step rules fitted on train, chosen by
    nested lineage-grouped 5-fold R^2 on train, scored on test as the seed-mean out-of-sample R^2 (bin effects from train added to the test mean) against the fixed Keum grade-1 rule."""
    Dtr = Dtr[np.isfinite(Dtr[xname].values)].reset_index(drop=True)
    seeds = sorted(tests)
    D0 = tests[seeds[0]]
    D0 = D0[np.isfinite(D0[xname].values)].reset_index(drop=True)
    fl_u, fl = np.unique(fam_id[D0.f.values], return_inverse=True); nfl = len(fl_u)
    W = boot_w(nfl, 2000, SEED + 11).astype(np.float64)

    def effect_pred(g_tr, g_te, e_tr, e_te_mean):
        k = int(max(g_tr.max(), g_te.max())) + 1
        n = np.bincount(g_tr, minlength=k); mu = np.where(n > 0, np.bincount(g_tr, weights=e_tr, minlength=k) / np.maximum(n, 1) - e_tr.mean(), 0.0)
        return e_te_mean + mu[g_te]
    lin_tr = fam_id[Dtr.f.values]; ul = np.unique(lin_tr)
    perm = np.random.default_rng(SEED + 23).permutation(ul)
    f_of_ul = np.empty(len(ul), int); f_of_ul[np.searchsorted(ul, perm)] = np.arange(len(perm)) % 5
    fo = f_of_ul[np.searchsorted(ul, lin_tr)]
    SPEC = [(f'train-fitted {ns}-step on {xname}', 'train-fitted', xname, ns) for ns in (1, 3)] + [('Keum grade 1 vs rest (z > -1; fixed)', 'fixed Keum', 'grade1', 0), ('Keum four grades (fixed)', 'fixed Keum', 'grade4', 0)]

    def codes(Dx, xn, th):
        return (Dx.grade.values == 1).astype(int) if xn == 'grade1' else (Dx.grade.values if xn == 'grade4' else np.searchsorted(np.array(th), Dx[xn].values, side='right'))
    etr = Dtr[meas].values.astype(np.float64)
    rules = {}
    for rn, kind, xn, ns in SPEC:
        if kind == 'train-fitted':
            th, r2tr = fast_steps(Dtr[xn].values, etr, ns, 40 if ns == 1 else 30); thr_s = ';'.join(f'{t:.3f}' for t in th)
        else:
            th, r2tr, thr_s = None, np.nan, 'z>-1' if xn == 'grade1' else 'z>-1,-2,-3'
        sse = sst = 0.0
        for k in range(5):
            tr_, te_ = fo != k, fo == k
            thk = fast_steps(Dtr[xn].values[tr_], etr[tr_], ns, 40 if ns == 1 else 30)[0] if kind == 'train-fitted' else None
            p = effect_pred(codes(Dtr[tr_], xn, thk), codes(Dtr[te_], xn, thk), etr[tr_], etr[te_].mean())
            sse += ((etr[te_] - p) ** 2).sum(); sst += ((etr[te_] - etr[te_].mean()) ** 2).sum()
        rules[rn] = dict(kind=kind, xn=xn, th=th, thresholds=thr_s, r2_train_insample=r2tr, r2_train_cv=1 - sse / sst)
    tf = [rn for rn in rules if rules[rn]['kind'] == 'train-fitted']
    chosen = max(tf, key=lambda rn: rules[rn]['r2_train_cv'])
    pts = {rn: [] for rn in rules}
    for sd in seeds:
        Dt = tests[sd]; Dt = Dt[np.isfinite(Dt[xname].values)].reset_index(drop=True)
        assert np.array_equal(Dt.f.values, D0.f.values)
        ete = Dt[meas].values.astype(np.float64)
        n_f = np.bincount(fl, minlength=nfl).astype(float); s1 = np.bincount(fl, weights=ete, minlength=nfl); s2 = np.bincount(fl, weights=ete ** 2, minlength=nfl)
        sst_b = W @ s2 - (W @ s1) ** 2 / (W @ n_f)
        for rn, r in rules.items():
            p = effect_pred(codes(Dtr, r['xn'], r['th']), codes(Dt, r['xn'], r['th']), etr, ete.mean())
            sse_f = np.bincount(fl, weights=(ete - p) ** 2, minlength=nfl)
            pts[rn].append(dict(r2=1 - ((ete - p) ** 2).sum() / ((ete - ete.mean()) ** 2).sum(), r2B=1 - (W @ sse_f) / sst_b))
    rows = []
    K1 = 'Keum grade 1 vs rest (z > -1; fixed)'
    for rn, r in rules.items():
        lv = seed_level(pts[rn], 'r2')
        row = dict(variant=label, measure=meas, rule=rn, kind=r['kind'], thresholds=r['thresholds'], r2_train_cv=r['r2_train_cv'], chosen_on_train=bool(rn == chosen), r2_test=lv['value'], lo=lv['lo'], hi=lv['hi'],
                   r2_test_seed_values=lv['seed_values'], n_slot_rows_train=len(Dtr), n_slot_rows_test=len(D0), added=ADDED)
        if rn != K1:
            c = seed_contrast(pts[rn], pts[K1], 'r2')
            row.update(minus_keum_grade1=c['value'], minus_keum_grade1_lo=c['lo'], minus_keum_grade1_hi=c['hi'], minus_keum_grade1_seed_values=c['seed_values'], minus_keum_grade1_claim=c['claim'])
        rows.append(row)
    return rows


def report_dose_variants():
    """Dose analyses added after review (round 1): the has_e-flag measure under (1) raw dose share with dose-ordered slots (the main analysis, recomputed with the same protocol), (2) relative dose
    (slot dose / the herb's median dose over train formulas), (3) raw dose share with slots ordered by herb frequency (dose-blind ordering; separate CV and final runs). The wording check
    'no dose partition explains more than x of the has_e variance' is the maximum test R^2 over all rules in all variants."""
    parts = []
    for f in sorted(glob.glob(f'{WORK}/cv_A_b_s*_f*.pkl')):
        c = pickle.load(open(f, 'rb'))
        for k, rec in c['runs'].items():
            if k[0] == 'lgb' and 'dose_rows' in rec:
                parts.append(rec['dose_rows'])
    fin = load_final('A', 'b')
    if not parts or fin is None:
        return
    tests = {sd: fin['runs'][('lgb', sd)]['dose_rows'] for sd in (0, 1, 2) if ('lgb', sd) in fin['runs'] and 'dose_rows' in fin['runs'][('lgb', sd)]}
    Dtr = pd.concat(parts, ignore_index=True)
    rows = dose_protocol(Dtr, tests, 'share', 'raw dose share, dose-ordered slots (main analysis)')
    hmed = _herb_median_dose()
    rows += dose_protocol(_add_rel_dose(Dtr, hmed), {sd: _add_rel_dose(D, hmed) for sd, D in tests.items()}, 'rel', 'relative dose (slot dose / herb median dose), dose-ordered slots')
    pf = []
    for f in sorted(glob.glob(f'{WORK}/xcv_A_b_s*_f*_freqorder.pkl')):
        c = pickle.load(open(f, 'rb'))
        for k, rec in c['runs'].items():
            if k[0] == 'lgb' and 'dose_rows' in rec:
                pf.append(rec['dose_rows'])
    ff = f'{WORK}/final_A_b_freqorder.pkl'
    if pf and os.path.exists(ff):
        fo = pickle.load(open(ff, 'rb'))
        tf = {sd: fo['runs'][('lgb', sd)]['dose_rows'] for sd in (0, 1, 2) if ('lgb', sd) in fo['runs'] and 'dose_rows' in fo['runs'][('lgb', sd)]}
        rows += dose_protocol(pd.concat(pf, ignore_index=True), tf, 'share', f'raw dose share, slots ordered by herb frequency (dose-blind ordering; train CV on {len(pf)} of 15 fold runs)')
        lv = {}
        for sd in (0, 1, 2):
            if ('lgb', sd) in fo['runs']:
                lv[sd] = fo['runs'][('lgb', sd)]['res']['mf']
        rows.append(dict(variant='model fit: per-formula AUC of the frequency-ordered final LightGBM (seeds 0,1,2)', rule='-', r2_test_seed_values=';'.join(f'{lv[s]:.4f}' for s in sorted(lv)), added=ADDED))
        ld_ = {sd: fin['runs'][('lgb', sd)]['res']['mf'] for sd in (0, 1, 2) if ('lgb', sd) in fin['runs']}
        rows.append(dict(variant='model fit: per-formula AUC of the dose-ordered final LightGBM (seeds 0,1,2)', rule='-', r2_test_seed_values=';'.join(f'{ld_[s]:.4f}' for s in sorted(ld_)), added=ADDED))
    tsv(pd.DataFrame(rows), 'dose_variants')


def do_plots():
    """Figures (and the cheap tables they use) only; the heavy tables come from `report`."""
    fins = {k: v for k, v in ((ms, load_final(*ms)) for ms in MS) if v is not None}
    gd = report_drops(fins)
    cvd = {ms: report_cv(*ms) for ms in MS}
    cvd = {k: v for k, v in cvd.items() if v is not None}
    dthr = dose_threshold(fins) if ('A', 'b') in fins and 'dose_rows' in fins[('A', 'b')]['runs'].get(('lgb', 0), {}) else None
    plot_all(fins, gd, cvd, dthr)
    log('plots done')


def do_report():
    fins = {k: v for k, v in ((ms, load_final(*ms)) for ms in MS) if v is not None}
    log('final files:', [f'{m}/{s}' for (m, s) in fins])
    report_sets()
    report_test(fins)
    for (m_, s_), fin_ in fins.items():             # ladder records of the extra jobs (set (a) ladder, models added after review (round 1)) join the final run's records
        if m_ == 'A':
            fin_['ablation'] = load_extras('A', s_)[0]
    report_ablation(fins)
    report_h1(fins)
    report_cv_contrasts()
    report_sensitivity()
    report_ablation_strata(fins)
    report_size_strata(fins)
    report_h1_strata(fins)
    report_ladder_extra()
    report_interactions()
    report_shift()
    report_mono_source()
    report_h1_transfer()
    report_repeated_splits()
    report_positive_control()
    report_holm()
    report_split_sens3()
    report_dose_variants()
    c2_diag(fins)
    report_strata(fins)
    report_transfer()
    gd = report_drops(fins)
    cvd = {ms: report_cv(*ms) for ms in MS}
    cvd = {k: v for k, v in cvd.items() if v is not None}
    for name in ('cv_metrics', 'group_cv', 'shap_cv', 'lr_coef'):
        parts = [v[name] for v in cvd.values() if name in v and len(v[name])]
        if parts:
            tsv(pd.concat(parts, ignore_index=True), name)
    json.dump({f'{m}/{s}': dict(n_runs=v['n_runs'], **v['summ']) for (m, s), v in cvd.items()}, open(f'{S3}/stability_summary.json', 'w'), indent=1, default=float)
    # test-side SHAP table, interactions, surrogate
    srows, irows, sur, rule_rows = [], [], {}, []
    for (m, s), fin in fins.items():
        names, groups = fin['names'], np.array(fin['groups'])
        for ln in ('lgb', 'cb'):
            rec = fin['runs'].get((ln, 0))
            if rec is None or 'shap_abs' not in rec:
                continue
            for j, n in enumerate(names):
                srows.append(dict(model_set=f'{m}/{s}', learner=ln, feature=n, group=groups[j], mean_abs_shap_test=rec['shap_abs'][j],
                                  spearman_feature_vs_shap=rec['shap_sign'][j]))
        rl = fin['runs'].get(('lr', 0))
        if rl is not None:
            for n, cf in rl['coef'].items():
                srows.append(dict(model_set=f'{m}/{s}', learner='lr_coef', feature=n, group='', mean_abs_shap_test=cf))
        if ('cb', 0) in fin['runs']:
            tp = top_pairs(fin)
            if tp is not None:
                d, _ = tp
                d.insert(0, 'model_set', f'{m}/{s}'); irows.append(d)
        if ('lgb', 0) in fin['runs']:
            txt, fid = surrogate(fin)
            sur[f'{m}/{s}'] = dict(rules=txt, fidelity=fid)
            rdf, rtxt = rules_by_stratum(fin, m, s)
            if rdf is not None and len(rdf):
                rule_rows.append(rdf)
                sur[f'{m}/{s}']['rules'] += '\n' + rtxt
    if srows:
        tsv(pd.DataFrame(srows), 'shap_test')
    if irows:
        tsv(pd.concat(irows, ignore_index=True), 'shap_interactions_top')
    if rule_rows:
        tsv(pd.concat(rule_rows, ignore_index=True), 'rules_by_stratum')
    with open(f'{S3}/surrogate_rules.txt', 'w') as fh:
        for k, v in sur.items():
            fh.write(f'=== {k}: depth-3 tree on the LightGBM test logit; fidelity {json.dumps(v["fidelity"])}\n{v["rules"]}\n')
    dthr = dose_threshold(fins) if ('A', 'b') in fins and 'dose_rows' in fins[('A', 'b')]['runs'].get(('lgb', 0), {}) else None
    plot_all(fins, gd, cvd, dthr)
    report_ci_check()
    report_selftest()
    write_summary()
    log('report done')


# ---------------------------------------------------------------------- generated text of the sections added after review (round 1)
MONO = 'monograph-derived features (slot, aggregate, dose; no_nbhd_stats) over the indic_formula comparator'
COOC = 'co-occurrence-derived statistics (neighbourhood/pair/efficacy/herb-profile) over no_nbhd_stats'
FULLC = 'all features (monograph-derived + co-occurrence-derived) over the indic_formula comparator'
SEC = dict(glance='7.2', split='7.3', metrics='7.4', p1='7.5', p2='7.6', dose='7.7', cvside='7.8', drops='7.9', bookclass='7.10', splitsens='7.11', holm='7.12', reuse='7.13', limits='7.14', concl='7.15')


RQ_KO = '문헌상 처방 적응증을 구성 약재의 적응증(단일 약재 monograph)으로 어디까지 복원할 수 있고, 용량·조합에 의존하는 어떤 패턴이 처방 계통(herb-set lineage, 누수 단위)을 넘어 일반화되는가. 기록 안의 규칙이며 생물학이 아니다.'   # the one wording of the research question (README section 7 opening paragraph and 7.14 use the same string)


def pc(x):
    return f'{100 * float(x):.1f}%'


def _ci_txt(v, lo, hi, d=4):
    return f'{v:+.{d}f} ({lo:+.{d}f}, {hi:+.{d}f})'


def _cv_cell(setname, contrast, metric='mf'):
    cv = _t('h3_cv_contrasts')
    if cv is None:
        return '-'
    r = _row(cv[cv.set == setname], contrast=contrast, metric=metric)
    if r is None:
        return '-'
    return f'{r["mean"]:+.4f} ± {r.sd_runs:.4f} (15 runs; same sign {r.share_runs_same_sign:.2f}; seed means {r.seed_means})'


def _coverage_text(setname):
    cs, dec = _t('candidate_sets'), _t('indication_decomposition')
    if cs is None or dec is None:
        return ''
    r = _row(cs[cs.scope == 'test'], set=setname); d = _row(dec, scope='test')
    return (f'집합 ({setname})는 test 처방 적응증의 {pc(r.coverage_of_all_true_indications)}(train 어휘 안 적응증의 {pc(r.coverage_of_in_vocabulary_true_indications)})만 후보로 담고, 처방 적응증의 C1/C2/C3 = '
            f'{pc(d.C1_own_herbs)} / {pc(d.C2_other_herbs_only)} / {pc(d.C3_no_monograph_L3)}이다(C1 = 처방 자기 약재의 단일 적응증이 덮음, C2 = 다른 약재만, C3 = 어느 약재에도 없음).')


BAND_ORDER = ['J<0.5', '0.5<=J<0.6', '0.6<=J<0.7', 'J>=0.7']


def _cooc_band_text(hs):
    """Added after review (round 1): the co-occurrence increment (full - no_nbhd_stats) next to the monograph increment, by the nearest-train herb-set Jaccard band of the test formula (h1_strata.tsv; LightGBM, per-formula AUC)."""
    d = hs[(hs.learner == 'LightGBM') & (hs.metric == 'mf') & (hs.stratum_type == 'jaccard_band')]
    dm, dc = d[d.contrast.str.startswith('monograph increment')], d[d.contrast.str.startswith('co-occurrence increment')]
    rows, notes = [], []
    for ms in ('A/b', 'A/c', 'A/a'):
        vals = {}
        for b in BAND_ORDER:
            m_, c_ = _row(dm[dm.model_set == ms], stratum=b), _row(dc[dc.model_set == ms], stratum=b)
            if m_ is None or c_ is None:
                continue
            vals[b] = c_
            rows.append([ms.replace('A/', '('), f'{b}', f'{int(c_.n_test_formulas):,}', f'{_ci_txt(m_.value, m_.lo, m_.hi)} {CLAIM_KO[m_.claim]}', f'{_ci_txt(c_.value, c_.lo, c_.hi)} [{c_.seed_values}] {CLAIM_KO[c_.claim]}'])
            rows[-1][0] += ')'
        if BAND_ORDER[0] in vals and BAND_ORDER[-1] in vals:
            lo_, hi_ = vals[BAND_ORDER[0]], vals[BAND_ORDER[-1]]
            allsup = all(v.claim == 'supported' for v in vals.values())
            notes.append(f'{ms.replace("A/", "(")}) 동시출현 증분은 {BAND_ORDER[0]} 구간 {lo_.value:+.4f}, {BAND_ORDER[-1]} 구간 {hi_.value:+.4f}로 가장 가까운 이웃이 비슷한 구간에서 {"더 작다" if hi_.value < lo_.value else "더 크다"}'
                         f'(모든 구간 `있음`: {"예" if allsup else "아니오"})')
    if not rows:
        return '(해당 결과 없음)'
    return ('**동시출현 증분의 Jaccard 구간별 값**(added after review (round 1); 평가 전용, 재학습 없음. 구간 = test 처방과 가장 가까운 train 처방의 약재 집합 Jaccard. 두 증분 모두 LightGBM, 처방별 AUC, 층 안의 계통 부트스트랩; '
            '`full` − `no_nbhd_stats` = 이웃·쌍·효능 경로·약재 프로필 통계가 더하는 몫):\n\n' +
            _md(rows, ['집합', '구간', 'test 처방', '단일 약재 증분 `no_nbhd_stats` − `indic_formula`', '동시출현 증분 `full` − `no_nbhd_stats` [시드별]']) + '\n\n' + '; '.join(notes) + '.')


def _p1_text():
    """P1: the increment that monograph-derived (single-herb indication) features add over frequency + indication + formula fields, set by set, with its CV twin, strata, source and transfer checks;
    the co-occurrence increment is reported as a separate finding."""
    h1, hs, ms, tr, rs, ho = _t('h1_comparators'), _t('h1_strata'), _t('h1_monograph_source'), _t('h1_transfer'), _t('repeated_splits'), _t('holm_headline_family')
    L = []
    if h1 is None:
        return ['(결과 없음)']
    L.append('**두 양을 따로 보고한다.** (i) 단일 약재 적응증(monograph)에서 나온 특징(슬롯·집계·용량)이 빈도 + 적응증·처방 필드만 쓰는 비교 대조 `indic_formula` 위에 더하는 몫(`no_nbhd_stats` − `indic_formula`)이 연구 질문 '
             '("구성 약재의 적응증으로 어디까지 복원되는가")에 대한 답이다. (ii) 같은 처방 코퍼스의 다른 처방에서 배운 동시출현 통계(이웃·쌍·효능 경로·약재 프로필; `full` − `no_nbhd_stats`)는 별개의 발견이며 약재 적응증에서의 복원이 아니다. '
             '비교 대조 `indic_formula`는 빈도 + 적응증 필드 + 처방 필드만 쓴다(처방 필드의 `f_n_herbs`, `f_fully_dosed`는 약재 목록에서 나온 값이라 들어 있다).')
    rows = []
    for s_ in ('b', 'c', 'a'):
        for ln in ('LightGBM', 'LogReg'):
            d = h1[(h1.set == s_) & (h1.metric == 'mf') & (h1.learner == ln)]
            a, b = _row(d, contrast=MONO), _row(d, contrast=COOC)
            if a is None:
                continue
            cvk = 'M3' if ln == 'LightGBM' else 'M1'
            hp = _row(ho, claim='monograph increment (LightGBM)', model_set=f'A/{s_}') if (ho is not None and ln == 'LightGBM') else None
            rows.append([f'({s_})', ln, f'{_ci_txt(a.value, a.lo, a.hi)} [{a.seed_values}] {CLAIM_KO[a.claim]}', _cv_cell(s_, f'{cvk}[no_nbhd_stats] - {cvk}[indic_formula]') if s_ != 'a' else '-',
                         (f'{hp.holm_p:.3f}' if hp is not None else '-'), f'{_ci_txt(b.value, b.lo, b.hi)} [{b.seed_values}] {CLAIM_KO[b.claim]}'])
    L.append('모델 A, 처방별 AUC 차이(시드 평균, 95% CI, 시드별 값). 모든 "있음" 판정은 train 교차검증 열(15회: 5-fold × 시드 3개)이 같은 방향인 경우에만 쓴다(집합 (a)는 교차검증을 돌리지 않았다).\n\n' +
             _md(rows, ['집합', '학습기', '단일 약재 적응증(monograph) 증분 `no_nbhd_stats` − `indic_formula`', 'train CV 짝', 'Holm 보정 p', '동시출현 증분 `full` − `no_nbhd_stats` (별개의 발견)']))
    L.append(' '.join(_coverage_text(s_) for s_ in ('b', 'c', 'a')))
    if hs is not None:
        d = hs[(hs.learner == 'LightGBM') & (hs.metric == 'mf') & hs.contrast.str.startswith('monograph increment')]
        rows = [[r.model_set, r.stratum_type, r.stratum, f'{int(r.n_test_formulas):,}', f'{int(r.n_test_lineages):,}', f'{_ci_txt(r.value, r.lo, r.hi)} [{r.seed_values}]', CLAIM_KO[r.claim]] for r in d.itertuples()]
        L.append('**검정 층별**(평가 전용, 재학습 없음; 층 = test 처방의 가장 가까운 train 약재 집합 Jaccard 구간, 출처서, 처방 연도와 동의보감 약재 출처 연도(1613)의 선후, 계통 밖 파생 처방 유무(포함 관계, 크기 차이 ≤ 2, 작은 쪽 ≥ 4개)). '
                 'LightGBM, 처방별 AUC, 층 안의 계통 부트스트랩:\n\n' + _md(rows, ['집합', '층 종류', '층', 'test 처방', '계통', '증분 (시드 평균 CI) [시드별]', '판정']))
        crit = []
        for s_ in ('b', 'c'):
            j = _row(d[d.model_set == f'A/{s_}'], stratum='J<0.5'); o = _row(d[d.model_set == f'A/{s_}'], stratum='other books')
            if j is not None and o is not None:
                crit.append(f'({s_}) Jaccard < 0.5 층 {_ci_txt(j.value, j.lo, j.hi)}({CLAIM_KO[j.claim]}), 동의보감이 아닌 처방 층 {_ci_txt(o.value, o.lo, o.hi)}({CLAIM_KO[o.claim]})')
        ok = all(('있음' in c.split('Jaccard < 0.5 층')[1].split('동의보감이')[0]) and ('있음' in c.split('처방 층')[1]) for c in crit) if crit else False
        L.append('**P1 유지 기준**(선언: 증분의 CI가 Jaccard < 0.5 층과 동의보감이 아닌 처방 층에서 0을 제외하고 시드 간 부호가 같을 것): ' + '; '.join(crit) + '. ' +
                 ('두 층 모두에서 기준을 충족하므로 P1은 이 범위에서 유지된다.' if ok else '기준을 충족하지 못하는 층이 있으므로 P1은 충족하는 층으로 한정해 다시 쓴다.'))
        L.append(_cooc_band_text(hs))
    if ms is not None:
        d = ms[(ms.metric == 'mf') & (ms.contrast == 'no_nbhd_stats - indic_formula')]
        rows = [[r.model_set, r.monograph_source, r.learner, f'{int(r.n_test_formulas):,}', f'{_ci_txt(r.value, r.lo, r.hi)} [{r.seed_values}]', CLAIM_KO[r.claim]] for r in d.itertuples()]
        L.append('**단일 약재 적응증의 출처별 재학습**(동의보감 1613과 2004년 교재만 번갈아 쓴다; 다른 출처 약재와 출처 없는 약재는 단일 적응증이 없다. 비교 대조는 같은 후보 행에서 다시 학습):\n\n' +
                 _md(rows, ['집합', '단일 약재 적응증의 출처', '학습기', 'test 처방', '증분 (시드 평균 CI) [시드별]', '판정']))
    if tr is not None:
        d = tr[(tr.metric == 'mf') & (tr.learner == 'LightGBM')]
        rows = [[r.model_set, r.direction, r.population, f'{int(r.n_test_formulas):,}', f'{int(r.n_flagged_formulas):,}', f'{_ci_txt(r.value, r.lo, r.hi)} [{r.seed_values}]', CLAIM_KO[r.claim]] for r in d.itertuples()]
        L.append('**책 계열 전이에서의 단일 약재 증분**(시드 3개; 한쪽 계열의 train 처방으로만 학습·통계, 다른 계열의 test 처방에서 채점; "표시된 처방" = 기준 계열 train 처방 가운데 같은 기본명 또는 약재 집합 Jaccard ≥ 0.6이면서 적응증이 겹치는 처방이 있는 test 처방, '
                 '중복 제거 행은 표시된 처방을 평가에서 뺀 것). 한국서·중국서는 편찬자 기준의 책 분류이며 독립 전통이 아니다(동의보감과 방약합편은 중국 문헌을 편찬한 책이다):\n\n' +
                 _md(rows, ['집합', '방향', '평가 대상', 'test 처방', '표시된 처방', '증분 LightGBM (시드 평균 CI) [시드별]', '판정']))
        dd = d[d.population.str.startswith('deduplicated')]
        okd = len(dd) > 0 and all(r.claim == 'supported' for r in dd.itertuples())
        L.append('"책 분류(편찬자 기준)를 넘어 복제된다"는 표현은 중복을 제거한 행이 모든 방향·집합에서 0을 제외하고 시드 간 부호가 같을 때만 쓴다: ' + ('모든 중복 제거 행이 이 기준을 충족한다. 한국서와 중국서는 독립 전통이 아니므로 독립 전통에서의 복제는 아니다.' if okd else '충족하지 못하는 행이 있으므로 "편찬자 구분을 넘어 견고하다" 이상으로 쓰지 않는다.'))
    if rs is not None:
        s_ = rs[rs.row_type == 'summary over splits']
        rows = [[r.quantity, int(r.n_splits), f'{r["mean"]:+.4f}', f'{r.sd:.4f}', f'{r["min"]:+.4f} ~ {r["max"]:+.4f}', f'{int(r.n_ci_excl0)}/{int(r.n_splits)}', f'{int(r.n_same_sign)}/{int(r.n_splits)}'] for _, r in s_.iterrows()]
        L.append('**반복 분할**(같은 계통을 다시 해시한 분할 5개 + 본 분할, 분할마다 시드 1개, 처방별 AUC; 분할 사이 산포는 계통 부트스트랩 CI와 별개이다):\n\n' +
                 _md(rows, ['양', '분할 수', '평균', '분할 간 SD', '범위', '분할별 CI가 0 제외', '부호 일치']))
        c_ = _row(s_, quantity='co-occurrence increment (LightGBM): full - no_nbhd_stats'); m_ = _row(s_, quantity='monograph increment (LightGBM): no_nbhd_stats - indic_formula')
        if c_ is not None and m_ is not None:
            L.append(f'**동시출현 증분과 단일 약재 증분, 분할 {int(c_["n_splits"])}개**(added after review (round 1); LightGBM, 분할마다 시드 1개, 처방별 AUC; 분할마다 `full`, `no_nbhd_stats`, `indic_formula` 모델은 각 분할에서 학습한 것이다): '
                     f'동시출현 증분 `full` − `no_nbhd_stats`는 평균 {c_["mean"]:+.4f}, 분할 간 SD {c_["sd"]:.4f}이고 분할별 CI가 0을 제외하는 분할은 {int(c_["n_ci_excl0"])}/{int(c_["n_splits"])}이다. '
                     f'단일 약재 증분 `no_nbhd_stats` − `indic_formula`는 평균 {m_["mean"]:+.4f}, SD {m_["sd"]:.4f}, CI가 0을 제외하는 분할 {int(m_["n_ci_excl0"])}/{int(m_["n_splits"])}이다. '
                     f'동시출현 증분의 평균은 단일 약재 증분 평균의 {c_["mean"] / m_["mean"]:.1f}배이다. 이 증분은 코퍼스의 다른 처방에서 배운 통계가 더하는 몫이며 단일 약재 적응증에서의 복원이 아니다.')
    return L


def report_split_sens3():
    """Split sensitivity over 3 seeds (added after review (round 1)): the ladder (M1, M2, M2g, M2s, M2', M3) refit on the Jaccard >= 0.9 split, the name-family split and the size3rule split; seed means with
    the claim rule. Per-formula AUC is the declared P2 metric."""
    rows = []
    for suf, lab in (('_lin09', 'lineage09 (Jaccard >= 0.9)'), ('_fam', 'name family'), ('_size3rule', 'size3rule (pairs of formulas with >= 3 herbs only)')):
        f = f'{WORK}/xs_A_b_split_sens{suf}.pkl'
        if not os.path.exists(f):
            continue
        x = pickle.load(open(f, 'rb')); ab = {k: v['res'] for k, v in x['ablation'].items()}; seeds = sorted({k[2] for k in ab})
        meta = dict(model_set='A/b', split=lab, n_test_formulas=x['meta']['full']['n_eval_formulas'], n_test_lineages=x['meta']['full']['n_eval_lineages'], added=ADDED)
        for a_, b_ in (('M2', 'M1'), ('M2p', 'M2'), ('M2g', 'M2'), ('M2s', 'M2'), ('M2p', 'M2s'), ('M3', 'M2p')):
            if all(('full', a_, sd) in ab and ('full', b_, sd) in ab for sd in seeds):
                for mm in ('mf', 'roc', 'ap'):
                    rows.append(dict(meta, contrast=f'{a_} - {b_}', metric=mm, **seed_contrast([ab[('full', a_, sd)] for sd in seeds], [ab[('full', b_, sd)] for sd in seeds], mm)))
    if rows:
        tsv(pd.DataFrame(rows), 'split_sensitivity_3seeds')


def _lad(df, setname, variant, contrast, population='all test rows', metric='mf'):
    if df is None:
        return None
    return _row(df, model_set=f'A/{setname}', variant=variant, contrast=contrast, population=population, metric=metric)


def _p2_text():
    """P2: decomposition of the non-additive gain M2' - M2 into global x global and slot x one-global parts, with book-class, split and CV checks and the named patterns."""
    ld, ss, ix, cvc = _t('ladder_contrasts'), _t('split_sensitivity_3seeds'), _t('interactions_m2s'), _t('h3_cv_contrasts')
    L = []
    if ld is None:
        return ['(결과 없음)']
    L.append('**분해.** M2′ − M2는 M2가 막은 두 가지를 모두 허용한 값이다. 이를 둘로 나눈다: M2g(슬롯은 서로 격리하고 전역 특징 전체를 한 집합으로 묶음: 전역 × 전역만 허용), M2s((슬롯 i, 전역 j)마다 한 집합: 슬롯 × 전역 하나만 허용, 전역 × 전역 금지). '
             '모든 대비는 모델 A(완전 용량 처방), LightGBM, 시드 3개, 처방별 AUC(P2의 선언된 지표)이다.')
    rows = []
    for s_ in ('b', 'c'):
        for c_, lab in (("M2p - M2", "M2′ − M2 (둘 다 허용; 비가법 전체)"), ('M2g - M2', 'M2g − M2 (전역 × 전역)'), ('M2s - M2', 'M2s − M2 (슬롯 × 전역 하나)'), ('M2p - M2s', "M2′ − M2s"), ('M2p - M2g', "M2′ − M2g")):
            r = _lad(ld, s_, 'full', c_)
            if r is not None:
                cv = _cv_cell(s_, c_.replace(' - ', '[full] - ') + '[full]')
                rows.append([f'({s_})', lab, f'{_ci_txt(r.value, r.lo, r.hi)} [{r.seed_values}]', CLAIM_KO[r.claim], cv])
    L.append(_md(rows, ['집합', '대비', '시드 평균 차이 (95% CI) [시드별]', '판정', 'train CV 짝 (15회)']))
    kc = []
    for s_ in ('b', 'c'):
        for pop in ('Korean books', 'Chinese books'):
            for c_ in ('M2g - M2', 'M2s - M2'):
                r = _lad(ld, s_, 'full', c_, population=pop)
                if r is not None:
                    kc.append([f'({s_})', {'Korean books': '한국서(편찬 기준)', 'Chinese books': '중국서(편찬 기준)'}[pop], c_.replace('M2p', "M2′"), f'{_ci_txt(r.value, r.lo, r.hi)} [{r.seed_values}]', CLAIM_KO[r.claim]])
    if kc:
        L.append('**책 계열별**(test 처방을 편찬 기준 책 분류로 나눔; 짝지은 부트스트랩):\n\n' + _md(kc, ['집합', '책 분류', '대비', '시드 평균 차이 (95% CI) [시드별]', '판정']))
    if ss is not None:
        d = ss[(ss.metric == 'mf') & ss.contrast.isin(['M2p - M2', 'M2g - M2', 'M2s - M2'])]
        rows = [[r.split, r.contrast.replace('M2p', "M2′"), f'{_ci_txt(r.value, r.lo, r.hi)} [{r.seed_values}]', CLAIM_KO[r.claim]] for r in d.itertuples()]
        L.append('**분할 민감도, 시드 3개**(같은 계통 정의를 바꾸거나 이름 가족으로 나눈 분할에서 모델을 다시 학습):\n\n' + _md(rows, ['분할', '대비', '시드 평균 차이 (95% CI) [시드별]', '판정']))
    # rule
    crit_b = _lad(ld, 'b', 'full', 'M2s - M2'); kb = _lad(ld, 'b', 'full', 'M2s - M2', population='Korean books'); cb = _lad(ld, 'b', 'full', 'M2s - M2', population='Chinese books')
    ss_ok = (ss is not None) and all((_row(ss[ss.split == sp_], contrast='M2s - M2', metric='mf') is not None and _row(ss[ss.split == sp_], contrast='M2s - M2', metric='mf').claim == 'supported') for sp_ in sorted(set(ss.split)))
    named = bool(crit_b is not None and crit_b.claim == 'supported' and kb is not None and kb.claim == 'supported' and cb is not None and cb.claim == 'supported' and ss_ok)
    L.append('**P2 규칙**(선언: "약재 × 처방 맥락"이라고 부르려면 슬롯 × 전역 하나의 대비(M2s − M2)가 두 책 분류와 3시드 분할 민감도에서 모두 0을 제외하고 시드 간 부호가 같을 것): ' +
             (f'M2s − M2는 전체 {CLAIM_KO[crit_b.claim]}, 한국서 {CLAIM_KO[kb.claim]}, 중국서 {CLAIM_KO[cb.claim]}, 분할 민감도 {"모두 있음" if ss_ok else "일부 없음"}이다. ' if crit_b is not None and kb is not None and cb is not None else '') +
             ('기준을 충족하므로 슬롯 × 전역 하나의 비가법 이득을 "약재 속성 × 처방 맥락"으로 부른다.' if named else
              '기준을 충족하지 못하므로 P2는 "약재 × 처방 맥락 패턴이 일반화된다"로 쓰지 않는다. 쓸 수 있는 것은 M2g − M2(전역 × 전역; 약재 정보가 없는 표본 통계끼리의 상호작용)와 M2s − M2가 각각 위 값이라는 기술뿐이며, '
              '내용이 확인되지 않은 작은 비가법 이득으로 적는다.'))
    if ix is not None:
        d = ix[(ix.model_set == 'A/b') & (ix['rank'] <= 15)]
        has_th = 'sign_change_at_g' in d.columns
        thr = lambda r: (f'{r.mean_I_lowest_tercile_of_g:+.4f} / {r.mean_I_highest_tercile_of_g:+.4f}; ' + (f'{r.sign_change_at_g:.4g}' if pd.notna(r.sign_change_at_g) else '없음')) if has_th and pd.notna(r.mean_I_lowest_tercile_of_g) else '-'
        rows = [[int(r['rank']), r.slot_property, r.global_feature, f'{r.mean_abs:.4f}', f'{r.mean_signed:+.4f}', f'{r.spearman_g_vs_I:+.2f}' if pd.notna(r.spearman_g_vs_I) else '-', thr(r),
                 f'{int(r.seeds_in_top15)}/{int(r.n_seeds)}', f'{r.mean_signed_korean:+.4f} / {r.mean_signed_chinese:+.4f}', r.verdict] for _, r in d.iterrows()]
        L.append('**찾아낸 패턴**(M2s 모델의 슬롯 속성 × 전역 하나 상호작용; SHAP 상호작용값을 쓰려면 shap 패키지가 필요한데 설치되어 있지 않아, 슬롯 속성을 모든 슬롯에서 기준값으로 되돌린 대비와 전역을 기준값으로 되돌린 대비의 이중 차분으로 정확히 계산했다; 실패한 후보도 함께 적는다. '
                 '표는 집합 (b), 시드 평균 상위 15개, 방향 = 평균 부호와 전역값과의 스피어만 상관, 시드 안정 = 시드마다 상위 15위 안, 한국서/중국서 = 책 분류별 평균 부호). 전체 쌍은 `interactions_m2s.tsv`, 이전 단계의 `shap_interactions_top.tsv`와 `surrogate_rules.txt`도 참고:\n\n' +
                 _md(rows, ['순위', '슬롯 속성(모든 슬롯 합)', '전역 특징', '평균 |I|', '평균 I', '스피어만', '전역의 하위 / 상위 3분위 평균 I; 부호가 바뀌는 전역값(문턱)', '시드 안정', '한국서 / 중국서 평균 I', '판정']))
    d_nc = ld[(ld.variant == 'no_compound_len') & (ld.metric == 'mf') & (ld.population == 'all test rows') & ld.contrast.isin(['M2p - M2', 'M2g - M2', 'M2s - M2', 'M3 - M2p'])]
    if len(d_nc):
        rows = [[r.model_set, r.contrast.replace('M2p', "M2′"), f'{_ci_txt(r.value, r.lo, r.hi)} [{r.seed_values}]', CLAIM_KO[r.claim]] for r in d_nc.itertuples()]
        L.append('**`ind_is_compound`와 `ind_name_len`을 뺀 변형**(적응증 이름의 길이·복합어 여부는 약재와 무관한 특징이다):\n\n' + _md(rows, ['집합', '대비', '시드 평균 차이 (95% CI) [시드별]', '판정']))
    return L


def _n1_text():
    eq, ld, pc_ = _t('equivalence_m3_m2p'), _t('ladder_contrasts'), _t('positive_control')
    L = []
    if eq is None:
        return ['(결과 없음)']
    L.append('**N1의 범위.** "학습된 상호작용이 약재 슬롯 사이에서 더 보태는 것이 없다"는 진술은 다음 범위에서만 쓴다: LightGBM, 완전 용량 처방(슬롯 10개 이내에 용량 순위로 약재가 들어가는 처방), 후보 집합 (b)와 (c), '
             '쌍 통계(`pair_rate_*`)와 약재 간 집계 특징(`agg_*`, `herb_rate_*`)이 이미 주어진 조건. 슬롯에는 약재 정체성이 없으므로 특정 약재 쌍(藥對)은 `pair_rate_*` 주효과를 통해서만 검정되며, 약재 정체성 슬롯 검정은 돌리지 않았다. '
             f'적응증이 약재 단일 적응증 어휘 밖인 경우(C3)와 집합 (a)의 일부(아래)는 따로 본다. 선언한 동등성 한계는 ±{EQ_MARGIN} 이다(세 지표 모두; 시험 채점 전에 PROGRESS에 선언). TOST식 판정: 시드 평균 대비의 90% 구간이 한계 안에 들면 "동등".')
    d = eq[eq.contrast == "M3 - M2'"]
    rows = [[r.model_set, r.variant, {'mf': '처방별 AUC', 'roc': '풀링 ROC-AUC', 'ap': '풀링 PR-AUC'}[r.metric], _ci_txt(r.value, r.lo95, r.hi95), f'({r.lo90:+.4f}, {r.hi90:+.4f})', '예' if r.within_margin else '아니오', f'{pc(r.share_test_formulas_gt10_herbs)}']
            for r in d.itertuples()]
    L.append('M3 − M2′ (슬롯 사이 학습된 상호작용), 변형별:\n\n' + _md(rows, ['집합', '특징 변형', '지표', '시드 평균 차이 (95% CI)', '90% 구간', '한계 안', '슬롯 10개 초과 처방의 비율(test)']))
    cc = d[(d.model_set == 'A/c') & (d.variant == 'full') & (d.metric == 'roc')]
    if len(cc):
        r = cc.iloc[0]
        L.append(f'집합 (c)의 풀링 ROC에서 M3 − M2′는 {_ci_txt(r.value, r.lo95, r.hi95)}이다' + (': 0보다 작다. 슬롯 사이 자유도를 더 주면 풀링 순위가 약간 나빠진다' if r.hi95 < 0 else (': 0보다 크다' if r.lo95 > 0 else ': 0과 구분되지 않는다')) +
                 (f'(90% 구간이 ±{EQ_MARGIN} 한계 안이므로 한계 안에서). 이 값을 숨기지 않고 그대로 보고한다.' if r.within_margin else f'(90% 구간이 ±{EQ_MARGIN} 한계를 벗어난다). 이 값을 숨기지 않고 그대로 보고한다.'))
    if ld is not None:
        d2 = ld[(ld.population == 'all test rows') & (ld.metric == 'mf') & ld.contrast.isin(['M2p - M2', 'M3 - M2p']) & ld.variant.isin(['herb_only', 'herb_only_small'])]
        if len(d2):
            rows = [[r.model_set, {'herb_only': '약재 속성만(슬롯 + 적응증·처방 필드)', 'herb_only_small': '약재 속성만, 약재 10개 이하 처방'}[r.variant], r.contrast.replace('M2p', "M2′"), f'{int(r.n_test_formulas):,}', f'{_ci_txt(r.value, r.lo, r.hi)} [{r.seed_values}]', CLAIM_KO[r.claim]] for r in d2.itertuples()]
            L.append('**약재 속성만 쓰는 사다리**(집계·용량 합·약재 프로필·쌍·이웃·효능 특징을 모두 뺀다: 슬롯 × 슬롯 경로가 집계 안에 숨을 수 없다)와 **약재 10개 이하 처방**(슬롯 10개가 처방 전체를 덮는다):\n\n' +
                     _md(rows, ['집합', '변형', '대비', 'test 처방', '시드 평균 차이 (95% CI) [시드별]', '판정']))
        d3 = ld[(ld.model_set == 'A/a') & (ld.population == 'all test rows') & (ld.metric == 'mf') & ld.contrast.isin(['M2p - M2', 'M3 - M2p']) & (ld.variant == 'full')]
        if len(d3):
            rows = [[r.model_set, r.contrast.replace('M2p', "M2′"), f'{_ci_txt(r.value, r.lo, r.hi)} [{r.seed_values}]', CLAIM_KO[r.claim]] for r in d3.itertuples()]
            L.append('**후보 집합 (a)**(어휘 전체, C3 포함):\n\n' + _md(rows, ['집합', '대비', '시드 평균 차이 (95% CI) [시드별]', '판정']))
    L += _pc_text()
    return L


def _pc_det():
    """smallest flip fraction at which M3 - M2' excludes 0 in the cross-slot positive control (per-formula AUC; one seed), with the table rows"""
    pcv = _t('positive_control')
    if pcv is None:
        return None
    x = pcv[pcv.design.str.startswith('cross-slot') & (pcv.metric == 'mf') & (pcv.contrast == "M3 - M2p")].sort_values('target_effect')
    if not len(x):
        return None
    d = x[x.lo > 0]
    return dict(x=x, det=(d.iloc[0] if len(d) else None))


def _pc_text():
    """7.16: the two positive controls (added after review, round 1): the cross-slot rule that no aggregate encodes, and the earlier aggregate rule kept as the contrast."""
    pc_, rk, ld = _t('positive_control'), _t('positive_control_rule_checks'), _t('ladder_contrasts')
    L = []
    if pc_ is None:
        return L
    i, j, p = XSLOT
    xs, ag = pc_[pc_.design.str.startswith('cross-slot') & (pc_.metric == 'mf')], pc_[pc_.design.str.startswith('aggregate') & (pc_.metric == 'mf')]
    if len(xs) and rk is not None:
        g = lambda chk, key=None: rk[rk.check.str.startswith(chk)] if key is None else rk[rk.check.str.startswith(chk) & rk.item.str.startswith(key)]
        mc = g('largest |correlation|').iloc[0]; ncand = int(g('candidate search', 'number').iloc[0].value)
        a1, a2 = g('AUC of predicting', 'slot i features').iloc[0], g('AUC of predicting', 'the same').iloc[0]
        rtr, rte = g('rule region (train').iloc[0], g('rule region (test').iloc[0]
        nglob = len(g('Pearson correlation of the rule with a global feature (train rows)'))
        L.append(f'**양성 대조 1: 슬롯 사이 효과만 심은 규칙**(added after review (round 1); 시드 1개씩, 그렇게 표시). 약재 속성은 처방 수준의 값이라 속성만으로 만든 규칙은 처방 안의 순위를 바꾸지 못한다. 그래서 규칙을 한 슬롯의 행 수준 `has_e`에 묶었다: '
                 f'슬롯 {i}의 약재가 적응증과 일치(`has_e_L3` = 1)하고 슬롯 {j}의 약재의 속성이 `{p}`인 후보 행에서 음성의 비율 π를 양성으로 바꿔 train과 test 모두에 심고 M2, M2′, M3를 다시 학습했다(집합 (b), 모델 A). '
                 f'M2′는 한 슬롯의 특징과 모든 전역 특징을 한 경로에 함께 쓸 수 있지만 슬롯 {i}와 슬롯 {j}의 특징은 한 경로에 함께 쓰지 못한다. 슬롯 번호 {i}, {j}와 속성은 선언한 기준으로 후보 {ncand}개 가운데에서 골랐다: '
                 f'규칙 영역이 train 행의 {pc(XSLOT_CRIT["min_rows_share"])} 이상, 슬롯 {j}의 속성 조건을 만족하는 행이 슬롯 {i}의 `has_e` 행 가운데 {pc(XSLOT_CRIT["frac"][0])}~{pc(XSLOT_CRIT["frac"][1])}, 규칙 영역의 양성률이 슬롯 {i}의 나머지 `has_e` 행과 ±{pc(XSLOT_CRIT["nat_ratio"])} 이내, '
                 f'그 가운데 전역 특징과의 상관이 가장 작은 규칙(`positive_control_rule_checks.tsv`). 확인 결과: 규칙 지시자와 전역 특징 {nglob}개의 피어슨 상관 절댓값은 train, test, 전체 행에서 최대 {mc.value:.3f}({mc["item"]}; 기준 < {XSLOT_CRIT["max_corr"]}); '
                 f'슬롯 {i}의 특징과 전역 특징만으로 슬롯 {j}의 속성 조건을 예측하는 test AUC는 {a1.value:.3f}이다(슬롯 {j}의 특징을 더하면 {a2.value:.3f}). 규칙 영역은 train 행의 {pc(rtr.value2)}({int(rtr.value):,}행), test 행의 {pc(rte.value2)}({int(rte.value):,}행)이다.')
        rows = []
        for tg_ in sorted(set(xs.target_effect)):
            g3, g2, g32 = (_row(xs[xs.target_effect == tg_], contrast=c_) for c_ in ("M3 - M2p", "M2p - M2", "M3 - M2"))
            rows.append([f'{tg_:g}', f'{g3.pi:g}', f'{g3.expected_effect:+.4f}', f'{int(g3.n_flips_eval):,}', f'{_ci_txt(g3.value, g3.lo, g3.hi)} {CLAIM_KO[g3.claim]}', f'{_ci_txt(g2.value, g2.lo, g2.hi)} {CLAIM_KO[g2.claim]}', f'{_ci_txt(g32.value, g32.lo, g32.hi)} {CLAIM_KO[g32.claim]}'])
        L.append('**기대 효과**는 심은 규칙에서 슬롯 사이 항이 더하는 처방별 AUC의 크기이다: 심기 전 M2′ 점수에 규칙 행의 로그오즈 이동 d를 더한 점수의 test 처방별 AUC에서, 슬롯 ' + str(i) + '의 `has_e` 행에만 이동 d를 더한 점수(슬롯 가산 모델이 심은 신호에서 배울 수 있는 최선)의 값을 뺀다(두 점수 모두 d를 격자에서 최대화; 심은 test 라벨에서 계산). '
                 'π는 기대 효과가 목표값의 5% 안이 되도록 골랐다(`positive_control_design.tsv`). 처방별 AUC 차이(시드 1개, 95% CI):\n\n' +
                 _md(rows, ['목표 효과', 'π', '기대 효과(계산)', '심은 양성(test)', 'M3 − M2′', 'M2′ − M2', 'M3 − M2']))
        dt = _pc_det()
        obs = _lad(ld, 'b', 'full', "M3 - M2p")
        if dt is not None and dt['det'] is not None:
            r = dt['det']
            below = dt['x'][dt['x'].target_effect < r.target_effect]
            L.append(f'M3 − M2′의 CI가 0을 제외하는 가장 작은 π는 {r.pi:g}이다(기대 효과 {r.expected_effect:+.4f}, 실현된 M3 − M2′ {_ci_txt(r.value, r.lo, r.hi)}; 시드 1개). 이 값이 N1이 인용하는 감지 한계이다(이 형태의 규칙, 완전 용량 처방, 집합 (b)). '
                     + ('더 작은 π에서는 CI가 0을 포함했다(' + '; '.join(f'기대 효과 {q.expected_effect:+.4f}에서 실현 {_ci_txt(q.value, q.lo, q.hi)}' for q in below.itertuples()) + '). ' if len(below) else '') +
                     f'실현된 값은 기대 효과의 {r.value / r.expected_effect:.2f}배이다(M3가 심은 상호작용을 일부만 배운다). '
                     + (f'심지 않은 자료에서 관측한 M3 − M2′(집합 (b))는 {_ci_txt(obs.value, obs.lo, obs.hi)}이고 CI 상한은 감지 한계에서 실현된 값 {r.value:+.4f}보다 {"작다" if obs.hi < r.value else "크다"}. ' if obs is not None else '') +
                     f'감지 한계에서 실현된 값은 동등 한계 ±{EQ_MARGIN}보다 {"크다" if r.value > EQ_MARGIN else "작다"}. 따라서 N1은 이 형태의 슬롯 사이 효과 가운데 실현 크기가 약 {r.value:+.4f} 이상인 것을 제외하며, 그보다 작은 효과는 이 방법으로 0과 구분되지 않는다.')
        elif dt is not None:
            L.append(f'M3 − M2′는 기대 효과 {dt["x"].expected_effect.max():+.4f}까지의 어느 π에서도 CI가 0을 제외하지 않았다. 이 양성 대조는 감지 한계를 정하지 못했고, N1의 동등성 판정은 추정값의 불확실성(±{EQ_MARGIN} 한계) 위에서만 선다.')
    if len(ag):
        rows = []
        for pi_ in sorted(set(ag.pi)):
            g3, g2, g32 = (_row(ag[ag.pi == pi_], contrast=c_) for c_ in ("M3 - M2p", "M2p - M2", "M3 - M2"))
            rows.append([f'{pi_:g}', f'{_ci_txt(g3.value, g3.lo, g3.hi)} {CLAIM_KO[g3.claim]}', f'{_ci_txt(g2.value, g2.lo, g2.hi)} {CLAIM_KO[g2.claim]}', f'{_ci_txt(g32.value, g32.lo, g32.hi)} {CLAIM_KO[g32.claim]}'])
        L.append('**양성 대조 2: 집계 특징으로도 표현되는 규칙**(먼저 돌린 대조; 시드 1개): 두 개 이상의 슬롯이 `has_e`인 후보 행에서 음성의 비율 π를 양성으로 바꿨다. 이 규칙은 has_e인 약재 수(`agg_n_herbs_with_e_*`)로도 표현되므로 M2′의 슬롯 × 전역 경로가 배우고, '
                 'M3 − M2′가 아니라 M2′ − M2에 나타난다. 이 때문에 위 대조 1로 바꾸었다. 처방별 AUC 차이:\n\n' + _md(rows, ['π', 'M3 − M2′', 'M2′ − M2', 'M3 − M2']))
    return L


def _dose2_text():
    """Dose analyses added after review (round 1): wording check over all partitions, relative dose, dose-blind slot ordering, model-level modulation test."""
    dv, dt, ld, ho = _t('dose_variants'), _t('dose_threshold_train_test'), _t('ladder_contrasts'), _t('holm_headline_family')
    L = []
    if dt is None:
        return ['(결과 없음)']
    allr = []
    d1 = dt[dt.measure == 'shap_has_e']
    for r in d1.itertuples():
        allr.append(('raw dose share and Keum z, dose-ordered slots', r.rule, r.r2_test, r.hi, r.chosen_on_train))
    if dv is not None:
        for r in dv[dv.rule != '-'].itertuples():
            allr.append((r.variant, r.rule, r.r2_test, r.hi, r.chosen_on_train))
    mx = max(allr, key=lambda t: t[2])
    k1 = _row(d1, rule='Keum grade 1 vs rest (z > -1; fixed)'); ch = _row(d1, chosen_on_train=True)
    L.append(f'**진술(검사한 모든 분할에 대해).** 슬롯의 has_e 플래그 SHAP 분산 가운데 어떤 용량 분할(train에서 맞춘 것이든 Keum 등급이든; 원 용량 몫, 상대 용량, 슬롯 정렬 두 가지)도 test 표본 밖 R² {mx[2]:.4f}(상한 {mx[3]:.4f}; "{mx[0]}", "{mx[1]}")을 넘겨 설명하지 못한다. '
             f'Keum 1등급 경계의 R²는 {k1.r2_test:.4f}, train이 고른 규칙의 R²는 {ch.r2_test:.4f}이다(두 값의 차이는 7.10절). 이것은 효과 측도 하나(has_e 플래그 SHAP)와 모델 하나(집합 (b), LightGBM)에 대한 진술이고, 용량이 적응증 기록과 무관하다는 진술이 아니다.')
    if dv is not None:
        rows = [[r.variant, r.rule + (' **(train이 고름)**' if r.chosen_on_train else ''), r.thresholds, f'{r.r2_train_cv:.4f}', f'{_c(r.r2_test, r.lo, r.hi, sign=False)} [{r.r2_test_seed_values}]',
                 ('-' if r.rule.startswith('Keum grade 1') else f'{_c(r.minus_keum_grade1, r.minus_keum_grade1_lo, r.minus_keum_grade1_hi)} {CLAIM_KO[r.minus_keum_grade1_claim]}')] for r in dv[dv.rule != '-'].itertuples()]
        L.append('**세 가지 용량 표현**(효과 측도 = 슬롯의 has_e 플래그 SHAP; 같은 규칙 절차: train 보류 fold R²로 규칙 선택, test 표본 밖 R²는 시드 평균): (1) 원 용량 몫, 용량 순서 슬롯(7.10절의 주 분석을 같은 절차로 다시 계산), (2) 상대 용량 = 슬롯 약재의 처방 내 용량(g) / '
                 '그 약재의 train 처방 중앙 용량(약재마다 통상 용량이 달라 원 용량 몫이 약재 정체성을 섞는다는 지적), (3) 원 용량 몫이되 슬롯을 약재 빈도 순서로 배정(용량을 모르는 순서; 모델·SHAP·train CV를 따로 다시 돌림). 문턱의 단위: 용량 몫, 상대 용량(중앙 용량의 배수):\n\n' +
                 _md(rows, ['표현', '규칙', '문턱 (train에서 선택)', 'train 보류 fold R²', 'test 표본 밖 R² (시드 평균, 95% CI) [시드별]', 'Keum 1등급 대비 (시드 평균 CI) 판정']))
        fm = dv[dv.rule == '-']
        if len(fm) >= 2:
            fo_, do_ = fm[fm.variant.str.contains('frequency-ordered')].iloc[0], fm[fm.variant.str.contains('dose-ordered')].iloc[0]
            mf_ = dv[dv.rule != '-'].copy(); mf_['fo'] = mf_.variant.str.contains('dose-blind')
            mx_f, mx_d = mf_[mf_.fo].r2_test.max(), mf_[~mf_.fo & mf_.variant.str.startswith('raw')].r2_test.max()
            L.append(f'슬롯 순서에 따른 모델 적합(최종 LightGBM의 처방별 AUC, 시드 0, 1, 2): 용량 순서 {do_.r2_test_seed_values}, 빈도 순서 {fo_.r2_test_seed_values}. '
                     f'슬롯을 용량 정보 없이 빈도 순서로 배정하면 같은 규칙들의 test 표본 밖 R²가 최대 {mx_f:.4f}로 줄어든다(용량 순서 슬롯의 원 용량 몫에서는 최대 {mx_d:.4f}). 따라서 용량 순서 슬롯에서 본 R²는 슬롯 자리(용량 순위)에 실린 용량 정보와 분리되지 않는다.')
    if ld is not None:
        e2 = _t('equivalence_dose_modulation')
        rows = []
        for r in ld[(ld.contrast == 'M2 - M2nd') & (ld.metric == 'mf') & (ld.population == 'all test rows') & (ld.variant == 'full')].itertuples():
            q = _row(e2, model_set=r.model_set, variant='full', metric='mf') if e2 is not None else None
            rows.append([r.model_set, f'{_ci_txt(r.value, r.lo, r.hi)} [{r.seed_values}]', CLAIM_KO[r.claim], (f'({q.lo90:+.4f}, {q.hi90:+.4f}); ' + ('한계 안' if q.within_margin else '한계 밖')) if q is not None else '-',
                         _cv_cell(r.model_set[-1], 'M2[full] - M2nd[full]')])
        if rows:
            L.append('**모델 수준의 용량 조절 검정.** M2nd = M2에서 같은 슬롯 안의 `has_e` × `dose_share` 상호작용만 금지한 모델(슬롯마다 겹치는 두 집합으로 구현). M2 − M2nd가 0이면 슬롯 안에서 용량이 적응증 신호를 조절하는 학습 가능한 효과가 없다. '
                     '처방별 AUC, 시드 평균:\n\n' + _md(rows, ['집합', 'M2 − M2nd (95% CI) [시드별]', '판정', f'90% 구간; ±{EQ_MARGIN} 한계(M3 − M2′와 같은 값을 이 대비에 나중에 적용; 처방별 AUC)', 'train CV 짝 (집합 (c)는 CV를 돌리지 않았다)']) +
                     '\n\n(이전 분석에서 쓰던 합계 용량 몫 `dose_sum_with_e` 측도와 슬롯 합 SHAP 측도의 R²는 본문 헤드라인에서 뺐다. 두 값은 `dose_threshold.json`과 `dose_threshold_train_test.tsv`에 남아 있다.)')
    return L


def _holm_text():
    ho = _t('holm_headline_family')
    if ho is None:
        return ['(결과 없음)']
    rows = [[r.claim, r.model_set, f'{_ci_txt(r.value, r.lo, r.hi)} [{r.seed_values}]', f'{r.p:.4f}', f'{r.holm_p:.4f}', '예' if r.survives_holm_0_05 else '아니오', CLAIM_KO[r.claim_rule]] for r in ho.rename(columns={'survives_holm_0.05': 'survives_holm_0_05'}).itertuples()]
    return [f'헤드라인 가족 = 단일 약재 증분(집합 b, c; LightGBM), M2s − M2, M3 − M2′, 슬롯 안 `has_e` × `dose_share`(M2 − M2nd), 집합 (b), (c)의 같은 대비를 합쳐 {len(ho)}개. 양측 p값은 시드 평균 대비의 계통 부트스트랩 분포에서 구했고(분포의 한쪽 꼬리 비율의 2배, 부트스트랩 횟수의 역수가 하한), Holm 단계 보정을 적용했다. '
            '"있음" 판정(CI 규칙)은 그대로 두고 Holm 열은 가족 전체를 보았을 때의 다중성 확인이다.\n\n' + _md(rows, ['대비', '집합', '시드 평균 차이 (95% CI) [시드별]', '양측 p', 'Holm 보정 p', '0.05에서 유지', '판정(CI 규칙)'])]


def _shift_text():
    sh = _t('oof_covariate_shift')
    if sh is None:
        return ['(결과 없음)']
    d = sh.assign(a=sh.std_mean_diff.abs()).sort_values('a', ascending=False)
    rows = []
    for st_ in sorted(set(d.set)):
        for r in d[d.set == st_].head(5).itertuples():
            rows.append([f'({r.set})', r.feature, f'{r.train_mean:.4g}', f'{r.test_mean:.4g}', f'{r.std_mean_diff:+.3f}', f'{r.ks:.3f}', f'{r.train_nan_rate:.3f} / {r.test_nan_rate:.3f}'])
    return ['train 후보 행(교차검증의 보류 fold 통계로 만든 특징)과 test 후보 행(전체 train 통계로 만든 특징)에서 통계 특징의 분포를 비교했다. 표준화 평균 차이 = (test 평균 − train 평균) / 합동 표준편차, KS = 두 표본의 최대 분포 차이. '
            '집합마다 표준화 평균 차이의 절댓값이 큰 5개(전체 표는 `oof_covariate_shift.tsv`). 이 이동은 train에서 정한 문턱과 규칙을 test에 쓸 때의 가정(train 보류 fold 분포 ≈ test 분포)을 점검하는 것이며, 큰 값은 해당 특징의 train 기반 선택이 test에 그대로 옮겨지지 않을 수 있음을 뜻한다:\n\n' +
            _md(rows, ['집합', '특징', 'train 평균', 'test 평균', '표준화 평균 차이', 'KS', 'NaN 비율 train / test'])]


def _verdicts():
    """One verdict per claim (P1, P2, N1, D), derived from the TSVs with the declared rules."""
    hs, tr, ld, ss, eq, e2, dv = _t('h1_strata'), _t('h1_transfer'), _t('ladder_contrasts'), _t('split_sensitivity_3seeds'), _t('equivalence_m3_m2p'), _t('equivalence_dose_modulation'), _t('dose_variants')
    out = []
    if hs is not None:
        d = hs[(hs.learner == 'LightGBM') & (hs.metric == 'mf') & hs.contrast.str.startswith('monograph increment')]
        ok = all((_row(d[d.model_set == f'A/{s_}'], stratum=st_) is not None and _row(d[d.model_set == f'A/{s_}'], stratum=st_).claim == 'supported') for s_ in ('b', 'c') for st_ in ('J<0.5', 'other books'))
        trok = False
        if tr is not None:
            dd = tr[(tr.metric == 'mf') & (tr.learner == 'LightGBM') & tr.population.str.startswith('deduplicated')]
            trok = len(dd) > 0 and bool((dd.claim == 'supported').all())
        out.append('**P1 (단일 약재 증분).** ' + ('유지한다: 증분이 Jaccard < 0.5 층과 동의보감이 아닌 처방 층에서 집합 (b), (c) 모두 `있음`이다(7.15절).' if ok else '선언한 층 기준을 충족하지 못하는 층이 있어 충족하는 층으로 한정한다(7.15절).') +
                   (' 책 분류(편찬자 기준) 전이의 중복 제거 행이 모든 방향·집합에서 `있음`이므로 "편찬자 구분을 넘어 복제된다"고 쓸 수 있다. 독립 전통의 복제는 아니다.' if trok else ' 책 분류 전이의 중복 제거 행에 `있음`이 아닌 것이 있으므로 "편찬자 구분을 넘어 견고하다" 이상으로 쓰지 않는다.'))
    ms = _t('h1_monograph_source')
    if ms is not None and out:
        d = ms[(ms.metric == 'mf') & (ms.contrast == 'no_nbhd_stats - indic_formula') & (ms.learner == 'LightGBM')]
        sp = []
        for s_ in ('b', 'c'):
            for key, lab in (('동의보감', '동의보감 monograph만'), ('운곡본초학', '2004년 교재 monograph만')):
                r = _row(d[d.model_set == f'A/{s_}'], monograph_source=[x for x in set(d.monograph_source) if x.startswith(key)][0]) if len(d[d.model_set == f'A/{s_}']) else None
                if r is not None:
                    sp.append(f'({s_}) {lab} {_ci_txt(r.value, r.lo, r.hi)} {CLAIM_KO[r.claim]}')
        if sp:
            dsel = lambda key, s_: _row(d[(d.model_set == f'A/{s_}') & d.monograph_source.str.startswith(key)], metric='mf')
            od = [dsel('동의보감', s_) for s_ in ('b', 'c')]; ot = [dsel('운곡본초학', s_) for s_ in ('b', 'c')]
            tail = ''
            if all(r is not None for r in od + ot):
                tail = (' 증분은 동의보감 monograph에서 오고 2004년 교재 monograph만으로는 구분되지 않는다.' if (all(r.claim == 'supported' for r in od) and not any(r.claim == 'supported' for r in ot)) else
                        ' 두 출처 모두 `있음`이다.' if all(r.claim == 'supported' for r in od + ot) else ' 출처별 판정이 갈리므로 위 행을 그대로 읽는다.')
            out[-1] += ' 단일 약재 적응증의 출처를 한 권으로 제한해 다시 학습한 증분(7.15절): ' + '; '.join(sp) + '.' + tail
    if ld is not None:
        crit_b = _lad(ld, 'b', 'full', 'M2s - M2'); kb = _lad(ld, 'b', 'full', 'M2s - M2', population='Korean books'); cb = _lad(ld, 'b', 'full', 'M2s - M2', population='Chinese books')
        ss_ok = (ss is not None) and all((_row(ss[ss.split == sp_], contrast='M2s - M2', metric='mf') is not None and _row(ss[ss.split == sp_], contrast='M2s - M2', metric='mf').claim == 'supported') for sp_ in sorted(set(ss.split)))
        named = bool(crit_b is not None and kb is not None and cb is not None and crit_b.claim == 'supported' and kb.claim == 'supported' and cb.claim == 'supported' and ss_ok)
        g = _lad(ld, 'b', 'full', 'M2g - M2'); sx = _lad(ld, 'b', 'full', 'M2s - M2')
        m2p = _lad(ld, 'b', 'full', 'M2p - M2'); m2p_ap = _lad(ld, 'b', 'full', 'M2p - M2', metric='ap')
        out.append('**P2 (비가법 이득).** ' + ('슬롯 × 전역 하나의 대비가 선언한 규칙을 충족한다(7.16절).' if named else
                   (f'선언한 규칙(M2s − M2가 두 책 분류와 3시드 분할 민감도에서 모두 `있음`)을 충족하지 못하므로 P2("약재 × 처방 맥락의 일반화 가능한 패턴")를 철회한다. 남는 진술은 다음뿐이다. 집합 (b)에서 M2′ − M2는 {_ci_txt(m2p.value, m2p.lo, m2p.hi)}'
                    + (f'(풀링 PR-AUC {_ci_txt(m2p_ap.value, m2p_ap.lo, m2p_ap.hi)}, {CLAIM_KO[m2p_ap.claim]})' if m2p_ap is not None else '') +
                    f'이고, 이를 나눈 M2g − M2(전역 × 전역)는 {_ci_txt(g.value, g.lo, g.hi)}, M2s − M2(슬롯 × 전역 하나)는 {_ci_txt(sx.value, sx.lo, sx.hi)}이다. 어느 쪽도 내용이 확인되지 않은 작은 비가법 이득으로만 적는다(7.16절).') if (g is not None and sx is not None and m2p is not None) else '선언한 규칙을 충족하지 못한다(7.16절).'))
    if eq is not None:
        d = eq[(eq.contrast == "M3 - M2'") & (eq.variant == 'full')]
        parts = []
        for s_ in ('b', 'c'):
            x = d[d.model_set == f'A/{s_}']
            if len(x):
                parts.append(f'({s_}) 세 지표 중 {int(x.within_margin.sum())}/{len(x)}개가 ±{EQ_MARGIN} 안')
        bad = eq[(eq.contrast == "M3 - M2'") & (eq.variant != 'full') & ~eq.within_margin.astype(bool)]
        bad_t = ('; 다른 특징 변형 중 한계 안에 들지 않은 것: ' + ', '.join(f'{r.model_set} {r.variant} {({"mf": "처방별 AUC", "roc": "풀링 ROC", "ap": "풀링 PR"})[r.metric]}' for r in bad.itertuples())) if len(bad) else ''
        dt = _pc_det(); pc_t = ''
        if dt is not None and dt['det'] is not None:
            r = dt['det']
            pc_t = (f' 슬롯 사이 효과만 심은 양성 대조(7.16절)에서 M3 − M2′의 CI가 0을 제외하는 가장 작은 π는 {r.pi:g}(기대 효과 {r.expected_effect:+.4f}, 실현 {r.value:+.4f}; 시드 1개)이며, 이것이 N1이 인용하는 감지 한계이다. '
                    f'더 작은 π에서는 CI가 0을 포함했으므로 N1은 이 형태의 효과 가운데 실현 크기가 약 {r.value:+.4f} 이상인 것만 제외한다.')
        elif dt is not None:
            pc_t = ' 양성 대조(7.16절)에서 M3 − M2′는 심은 효과를 CI가 0을 제외하는 크기로 드러내지 못했으므로, 이 영은 감지 한계를 보인 것이 아니라 추정값의 불확실성(동등 한계)에 기댄다.'
        out.append(f'**N1 (슬롯 사이 학습된 상호작용).** 전체 특징에서 M3 − M2′의 90% 구간이 동등 한계 안인지: ' + '; '.join(parts) + bad_t + '. 이 영은 7.16절에 적은 범위(LightGBM, 완전 용량 처방, 집합 (b), (c), 쌍 통계와 약재 간 집계가 주어진 조건)에서만 쓴다.' + pc_t)
    if e2 is not None and dv is not None:
        d = e2[(e2.variant == 'full') & (e2.metric == 'mf')]
        mx = dv[dv.rule != '-'].r2_test.max()
        out.append('**D (용량).** 모델 수준 조절 대비 M2 − M2nd의 90% 구간이 ±' + str(EQ_MARGIN) + ' 안인지(처방별 AUC): ' + '; '.join(f'{r.model_set} {"안" if r.within_margin else "밖"}' for r in d.itertuples()) +
                   f'. 어떤 용량 분할도 has_e SHAP 분산의 test 표본 밖 R² {mx:.4f}를 넘겨 설명하지 못한다(7.17절). 원 용량 몫에 대한 영이며 용량이 기록과 무관하다는 진술이 아니다.')
    return out


def _concl_text():
    """Conclusion: the claims of section 7 mapped to the research question (every number from the TSVs through the functions above)."""
    ld, ho, h1, eq = _t('ladder_contrasts'), _t('holm_headline_family'), _t('h1_comparators'), _t('equivalence_m3_m2p')
    L = ['**연구 질문.** ' + RQ_KO]
    rows = []
    if h1 is not None:
        for s_ in ('b', 'c'):
            d = h1[(h1.set == s_) & (h1.metric == 'mf') & (h1.learner == 'LightGBM')]
            b = _row(d, contrast=MONO)
            hp = _row(ho, claim='monograph increment (LightGBM)', model_set=f'A/{s_}') if ho is not None else None
            if b is not None:
                rows.append(['복원: 단일 약재 적응증이 더하는 몫', f'({s_})', f'{_ci_txt(b.value, b.lo, b.hi)} {CLAIM_KO[b.claim]}; Holm p {hp.holm_p:.3f}' if hp is not None else f'{_ci_txt(b.value, b.lo, b.hi)} {CLAIM_KO[b.claim]}',
                             f'처방별 AUC. {_coverage_text(s_)}'])
    if ld is not None:
        for s_ in ('b', 'c'):
            for c_, lab in (('M2g - M2', '조합: 전역 × 전역(약재 정보 없는 표본 통계끼리)'), ('M2s - M2', '조합: 슬롯 × 전역 하나'), ('M3 - M2p', "조합: 슬롯 사이 학습된 상호작용 M3 − M2′")):
                r = _lad(ld, s_, 'full', c_)
                if r is not None:
                    rows.append([lab, f'({s_})', f'{_ci_txt(r.value, r.lo, r.hi)} {CLAIM_KO[r.claim]}', '처방별 AUC; 슬롯 사이 항은 동등 한계 ±' + str(EQ_MARGIN) + '(7.16절)'])
            r = _lad(ld, s_, 'full', 'M2 - M2nd')
            if r is not None:
                rows.append(['용량: 슬롯 안 has_e × dose_share 조절(모델 수준)', f'({s_})', f'{_ci_txt(r.value, r.lo, r.hi)} {CLAIM_KO[r.claim]}', '처방별 AUC (7.17절)'])
    L.append(_md(rows, ['질문의 부분', '집합', '시드 평균 차이 (95% CI)', '단위와 범위']) if rows else '(결과 없음)')
    L += _verdicts()
    gen = []
    tr = _t('h1_transfer')
    if tr is not None:
        d = tr[(tr.metric == 'mf') & (tr.learner == 'LightGBM') & tr.population.str.startswith('deduplicated')]
        if len(d):
            gen.append('단일 약재 증분의 책 계열 전이(중복 제거 행; 7.15절): ' + '; '.join(f'{r.model_set} {r.direction} {CLAIM_KO[r.claim]}' for r in d.itertuples()))
    if ld is not None:
        t_ = []
        for s_ in ('b', 'c'):
            for pop, lab in (('Korean books', '한국서'), ('Chinese books', '중국서')):
                r = _lad(ld, s_, 'full', 'M2s - M2', population=pop)
                if r is not None:
                    t_.append(f'({s_}) {lab} {CLAIM_KO[r.claim]}')
        if t_:
            gen.append('슬롯 × 전역 하나(M2s − M2)의 책 분류별 판정(7.16절): ' + ', '.join(t_))
    L.append('**일반화.** 계통을 넘는 일반화는 시드 평균 CI가 0을 제외하고 시드 간 부호가 같으며(`있음`), train CV 짝이 같은 방향이고, 책 분류(편찬자 기준) 두 곳에서 성립하는 경우에만 "성립"으로 쓴다. 아래는 책 분류별 판정이며 하나라도 `있음`이 아니면 그 양은 책 분류 두 곳에서 성립한다고 쓰지 않는다. '
             + ('; '.join(gen) + '. ' if gen else '') + '한국서·중국서는 편찬자 구분이고 독립 전통이 아니다. 일반화는 큰 계통이 전부 train에 있는 분할에서 주로 작은 계통에 대해 검정되었다(7.3절). 시드 평균 CI는 하나의 고정된 test 집합에서 모델 잡음만 평균한다(7.2절).')
    L.append('**검정하지 않은 것.** ICD-11 TM1 등 외부 질병 분류에 대한 어휘 정렬(N5), 포제(가공) 변형(N11), 약재 정체성을 가진 슬롯(N3; 약대 쌍의 직접 검정)은 이 연구에서 돌리지 않았다. 슬롯에 약재 정체성이 없으므로 N1의 영(null)은 약재 정체성 쌍에 대해서는 말하지 않는다.')
    return L


def _main_block():
    """README header block "현재 주요 결과" (between the main markers): five lines of what the TSVs support; every number comes from a TSV."""
    h1, ho, rs, ld, eq, e2, dv, tr, dec, cs = (_t(n) for n in ('h1_comparators', 'holm_headline_family', 'repeated_splits', 'ladder_contrasts', 'equivalence_m3_m2p', 'equivalence_dose_modulation', 'dose_variants', 'h1_transfer', 'indication_decomposition', 'candidate_sets'))
    L = []
    a = []
    for s_ in ('b', 'c'):
        g = _row(h1[(h1.set == s_) & (h1.metric == 'mf') & (h1.learner == 'LightGBM')], contrast=MONO)
        a.append(f'({s_}) test {_ci_txt(g.value, g.lo, g.hi)} {CLAIM_KO[g.claim]}, train CV {_cv_cell(s_, "M3[no_nbhd_stats] - M3[indic_formula]").split(" (")[0]}')
    dd = tr[(tr.metric == 'mf') & (tr.learner == 'LightGBM') & tr.population.str.startswith('deduplicated')]
    s_ = rs[rs.row_type == 'summary over splits']
    m_ = _row(s_, quantity='monograph increment (LightGBM): no_nbhd_stats - indic_formula'); c_ = _row(s_, quantity='co-occurrence increment (LightGBM): full - no_nbhd_stats')
    L.append('- **복원(P1).** 구성 약재의 단일 약재 적응증(monograph)이 빈도 + 적응증·처방 필드 위에 더하는 처방별 AUC(LightGBM): ' + '; '.join(a) +
             f'. 책 분류 전이의 중복 제거 행 {int((dd.claim == "supported").sum())}/{len(dd)}개가 `있음`이고, 분할 {int(m_["n_splits"])}개에서 평균 {m_["mean"]:+.4f}(SD {m_["sd"]:.4f}, CI가 0을 제외 {int(m_["n_ci_excl0"])}/{int(m_["n_splits"])}). (7.15절)')
    L.append(f'- **동시출현(별개의 발견).** 같은 코퍼스의 다른 처방에서 배운 통계(`full` − `no_nbhd_stats`)가 더하는 몫은 분할 {int(c_["n_splits"])}개에서 평균 {c_["mean"]:+.4f}(SD {c_["sd"]:.4f}, CI가 0을 제외 {int(c_["n_ci_excl0"])}/{int(c_["n_splits"])})로 단일 약재 증분의 {c_["mean"] / m_["mean"]:.1f}배이며, 단일 약재 적응증에서의 복원이 아니다. (7.15절)')
    d = _row(dec, scope='test')
    L.append(f'- **닿는 범위.** test 처방 적응증의 C1/C2/C3 = {pc(d.C1_own_herbs)} / {pc(d.C2_other_herbs_only)} / {pc(d.C3_no_monograph_L3)}(C1 = 자기 약재의 단일 적응증이 덮음, C2 = 다른 약재만, C3 = 어느 약재에도 없음)이고, 후보 집합 (b)는 test 처방 적응증의 ' +
             pc(_row(cs[cs.scope == 'test'], set='b').coverage_of_all_true_indications) + '만 담는다. (7.14절)')
    parts = []
    for s_ in ('b', 'c'):
        r = _lad(ld, s_, 'full', "M3 - M2p")
        x = eq[(eq.contrast == "M3 - M2'") & (eq.variant == 'full') & (eq.model_set == f'A/{s_}')]
        parts.append(f'({s_}) {_ci_txt(r.value, r.lo, r.hi)}, 세 지표 중 {int(x.within_margin.sum())}/{len(x)}개가 ±{EQ_MARGIN} 안')
    dt = _pc_det(); sx = _lad(ld, 'b', 'full', 'M2s - M2')
    L.append('- **조합(N1 영과 범위).** 슬롯 사이 학습된 상호작용 M3 − M2′는 ' + '; '.join(parts) + '. ' +
             (f'슬롯 사이 효과만 심은 양성 대조의 감지 한계는 π = {dt["det"].pi:g}(기대 효과 {dt["det"].expected_effect:+.4f}, 실현 {dt["det"].value:+.4f}; 시드 1개)이다. ' if (dt is not None and dt['det'] is not None) else '양성 대조는 감지 한계를 정하지 못했다. ') +
             f'슬롯 × 전역 하나 M2s − M2는 (b) {_ci_txt(sx.value, sx.lo, sx.hi)} {CLAIM_KO[sx.claim]}이나 비가법 이득의 일반화 규칙(P2)은 충족하지 못했다. (7.16절)')
    x = e2[(e2.variant == 'full') & (e2.metric == 'mf')]
    inm = ', '.join(q.model_set + (' 안' if q.within_margin else ' 밖') for q in x.itertuples())
    mx = dv[dv.rule != '-'].r2_test.max(); r = _lad(ld, 'b', 'full', 'M2 - M2nd')
    L.append(f'- **용량(D 영과 범위).** 슬롯 안 `has_e` × `dose_share` 조절 M2 − M2nd는 (b) {_ci_txt(r.value, r.lo, r.hi)} {CLAIM_KO[r.claim]}이고 두 집합 모두 ±{EQ_MARGIN} 안이며({inm}), '
             f'어떤 용량 분할도 `has_e` SHAP 분산의 test 표본 밖 R² {mx:.4f}를 넘겨 설명하지 못한다. (7.17절)')
    return ['**현재 주요 결과**(`python step3_models.py report`가 `results/step3/*.tsv`에서 쓴 것; 판정 규칙과 범위는 7.14절):', ''] + L


def _head_block():
    """README head (between the head markers): one research question, the framing sentence, the claims mapped to it (numbers from the TSVs through _concl_text), significance, related work and references."""
    L = ['### 7.0 요약, 틀, 의의, 관련 연구 (리뷰 후 추가)',
         '**요약.** ' + _lead_p1() + ' 같은 코퍼스의 다른 처방에서 배운 동시출현 통계가 더하는 몫은 이와 별개의 발견이며 단일 약재 적응증에서의 복원이 아니다(7.15절). 질문의 각 부분에 대한 판정은 7.14절의 표에 있다.',
         '**틀.** 이 문서는 벤치마크 우열을 겨루는 것이 아니라 세 가지를 발견으로 보고한다: (i) 처방 적응증을 구성 약재의 단일 적응증(monograph)으로 닿을 수 있는 몫(C1/C2/C3)과 그 위에서 monograph 정보가 더하는 몫(P1), '
         '(ii) 슬롯 사이에서 학습된 상호작용이 더하는 몫이 동등 한계 안이라는 영(N1)과 그 범위, 그리고 비가법 이득의 분해(P2), (iii) 용량 분할이 학습된 has_e 신호에서 설명하는 몫(D). '
         'HEPM이나 FSPGCN과 같은 기존 모델에 대한 우위를 주장하지 않는다. HEPM 영감 농축 기준선은 HEPM의 재현이 아니며(초기하 농축만 쓰고 지식그래프와 군신 선택이 없다), FSPGCN은 서지를 확인하지 못해 비교하지 않았다.']
    L += ['**의의.** 이 결과는 연구 질문 안에서만 읽는다. 단일 약재 monograph 사전이 처방 단위 적응증 기록을 어디까지 설명하는지(닿는 적응증과 닿지 않는 적응증의 경계)를 정량으로 주고, monograph에서 나온 정보 가운데 처방 기록에 실제로 더해지는 몫과 같은 코퍼스의 동시출현 통계에서 오는 몫을 구분한다. '
          '조합과 용량에 관한 영 결과는 같은 모델 계열·특징·범위(7.16절)에서의 상한을 정한다. 문헌 검색과 적응증 주석(8절)의 설계에 쓰는 근거이며, 환자에게 처방을 고르는 근거가 아니다(변증과 안전성 평가가 필요하다).',
          '**관련 연구.** 처방–증상·적응증 관계는 증상 수준 약재 사상 데이터베이스(SymMap; Wu 등 2019)와 네트워크 의학으로 약재–증상 효과를 대규모로 추정한 연구(Gan 등 2023)가 다뤄 왔고, 처방 추천 쪽에서는 증후를 인식하는 다중 그래프 합성곱(SMGCN; Jin 등 2020)이 있다. '
          '한의 문헌 안에서는 Keum 등(2021)이 동의보감 처방의 군약을 가중치 비율로 정해 주치병증을 비교했다(7.10절과 4절이 이 규칙을 쓴다). HEPM(Li 2026)은 지식그래프와 군신 선택을 쓰는 처방 모델이다. '
          '이 문서의 차이는 모델 비교가 아니라, 같은 계통 분할 아래에서 monograph 정보·슬롯 사이 상호작용·용량 각각이 처방 적응증 기록에 더하는 몫을 분해해 통계적으로 보고하는 데 있다. 서지 가운데 SymMap, Gan 등, SMGCN은 이 환경에서 온라인으로 확인하지 못했고 기억과 검토 의견서에 따라 적었다. 투고 전에 확인한다.',
          '**참고문헌.**\n'
          '- Keum Y, Song S, Lee B, Song J. 東醫寶鑑에서 熟地黃, 川芎, 當歸, 白芍藥이 군약으로 사용된 방제의 주치병증 비교 (A study of disease prescription using Rehmannia glutinosa, Cnidium officinale, Angelica gigas, Paeonia lactiflora in Dongeuibogam). 한국의사학회지(The Journal of Korean Medical History) 2021;34(2):89-96. doi:10.15521/jkmh.2021.34.2.089 (저자 표기: 금유정, 송시훈, 이병욱, 송지청; 본문 확인).\n'
          '- Li (2026). HEPM. Methods of Information in Medicine. doi:10.1055/a-2841-4549 (이 환경에서 서지 전체를 열람하지 못해 DOI와 연도만 확인된 항목이다).\n'
          '- Wu Y, Zhang F, Yang K, et al. SymMap: an integrative database of traditional Chinese medicine enhanced by symptom mapping. Nucleic Acids Res 2019;47(D1):D1110-D1117. doi:10.1093/nar/gky1021 (확인 전).\n'
          '- Gan X, Shu Z, Wang X, et al. Network medicine framework reveals generic herb-symptom effectiveness of traditional Chinese medicine. Sci Adv 2023;9(43):eadh0215. doi:10.1126/sciadv.adh0215 (확인 전).\n'
          '- Jin Y, Zhang W, He X, Wang X, Wang X. Syndrome-aware herb recommendation with multi-graph convolution network. In: Proc IEEE 36th Int Conf Data Engineering (ICDE) 2020:145-156. doi:10.1109/ICDE48307.2020.00020 (확인 전).']
    return '\n\n'.join(L)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['final', 'cv', 'transfer', 'blockdrop', 'extra', 'report', 'plots', 'summary', 'late_a', 'late_b', 'late_c', 'design'])
    ap.add_argument('--model', default='B'); ap.add_argument('--set', default='b')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--folds', default='0,1,2,3,4')
    ap.add_argument('--learners', default='lgb,cb,lr')
    ap.add_argument('--no-drops', action='store_true')
    ap.add_argument('--ablate', action='store_true'); ap.add_argument('--ablate-cv', action='store_true'); ap.add_argument('--dose', action='store_true')
    ap.add_argument('--seeds', default='0,1,2'); ap.add_argument('--suffix', default='')
    ap.add_argument('--shap-n', type=int, default=None)
    ap.add_argument('--job', default='constraints'); ap.add_argument('--cv', action='store_true'); ap.add_argument('--transfer', default='')
    a = ap.parse_args()
    lrn = tuple(a.learners.split(','))
    if a.stage == 'report':
        do_report()
    elif a.stage == 'design':                          # cross-slot positive control: rule search, checks and flip fractions (needs final_A_b.pkl; writes positive_control_design.tsv)
        xslot_design()
    elif a.stage == 'plots':
        do_plots()
    elif a.stage == 'summary':
        write_summary()
    elif a.stage == 'late_a':                          # tables that depend on the extra constraint runs (after the last extra job)
        report_ladder_extra()
    elif a.stage == 'late_b':                          # tables that depend on the salted splits, the transfer runs and the dose-blind slot order
        report_h1_transfer(); report_repeated_splits(); report_positive_control(); report_holm(); report_split_sens3(); report_dose_variants()
    elif a.stage == 'late_c':                          # checks and text, after late_a and late_b
        report_interactions(); report_ci_check(); report_selftest(); write_summary()
    elif a.stage == 'extra':
        sds = [int(x) for x in a.seeds.split(',')]
        if a.cv:                                       # train-only CV twin (5 lineage folds), one seed per call
            fo = cv_masks(a.seed)
            for k in [int(x) for x in a.folds.split(',')]:
                out = run_extra((spl == 'train') & (fo != k), (spl == 'train') & (fo == k), a.model, a.set, [a.seed], EXTRA[a.job], tag=f'cvx s{a.seed} f{k}', boot=False)
                dump(out, f'{"xcvextra" if a.suffix else "cvextra"}_{a.model}_{a.set}_{a.job}_s{a.seed}_f{k}{a.suffix}')
        elif a.transfer:                               # book-class transfer of an extra job: reference statistics and training from one class only, scored on the other class's test formulas
            kor = AF.book_class.values == 'Korean'
            pm, em = {'C2K': ((spl == 'train') & ~kor, (spl == 'test') & kor), 'K2C': ((spl == 'train') & kor, (spl == 'test') & ~kor)}[a.transfer]
            out = run_extra(pm, em, a.model, a.set, sds, EXTRA[a.job], tag=f'extra {a.job} {a.transfer}')
            dump(out, f'xs_{a.model}_{a.set}_{a.job}_{a.transfer}{a.suffix}')
        else:
            out = run_extra(spl == 'train', spl == 'test', a.model, a.set, sds, EXTRA[a.job], tag=f'extra {a.job}')
            dump(out, f'{"xs" if a.suffix else "extra"}_{a.model}_{a.set}_{a.job}{a.suffix}')       # a suffix marks a special run (other split, monograph source, slot order): file prefix xs_
    elif a.stage == 'blockdrop':
        blk = ['context', 'pair', 'efficacy', 'herb']
        out = run_partition(spl == 'train', spl == 'test', a.model, a.set, [0, 1, 2], ('lgb', 'lr'), drops=False, shap_n=0, keep=False,
                            tag='blockdrop', drop_block=blk)
        out['block'] = blk
        dump(out, f'blockdrop_{a.model}_{a.set}')
    elif a.stage == 'transfer':
        # lineage transfer: reference statistics and training only from one book class, scored on the other class's test formulas
        kor = AF.book_class.values == 'Korean'
        for dn, (pm, em) in {'C2K': ((spl == 'train') & ~kor, (spl == 'test') & kor), 'K2C': ((spl == 'train') & kor, (spl == 'test') & ~kor)}.items():
            out = run_partition(pm, em, a.model, a.set, [0], ('lgb', 'lr'), drops=False, shap_n=0, keep=True, tag=f'transfer {dn}')
            dump(out, f'transfer_{a.model}_{a.set}_{dn}')
    elif a.stage == 'final':
        out = run_partition(spl == 'train', spl == 'test', a.model, a.set, [int(x) for x in a.seeds.split(',')], lrn, drops=not a.no_drops,
                            shap_n=a.shap_n if a.shap_n is not None else 60000, keep=True, tag='final', ablate=a.ablate, dose=a.dose)
        dump(out, f'final_{a.model}_{a.set}{a.suffix}')
    else:
        fo = cv_masks(a.seed)
        for k in [int(x) for x in a.folds.split(',')]:
            out = run_partition((spl == 'train') & (fo != k), (spl == 'train') & (fo == k), a.model, a.set, [a.seed], lrn,
                                drops=not a.no_drops, shap_n=a.shap_n if a.shap_n is not None else 30000, boot=False, tag=f'cv s{a.seed} f{k}',
                                ablate='cv' if a.ablate_cv else False, dose=a.dose)
            dump(out, f'{"xcv" if a.suffix else "cv"}_{a.model}_{a.set}_s{a.seed}_f{k}{a.suffix}')
