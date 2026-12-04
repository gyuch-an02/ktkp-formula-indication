#!/usr/bin/env python3
"""Static data of the KTKP rule study, shared by analysis.py (the old step 1/2/survey script) and step3_models.py (the study):
the tables, the analysis set and its lineage split, the L1-L3 match arrays, the vocabulary (indications with >= MIN_VOCAB TRAIN
formulas, no test counts), the formula x herb incidence and dose shares, the union counts, the Jaccard matrix, the step-2 score
helpers, the bootstrap / histogram-metric helpers and the compound disease names. Importing the module executes it once per
process; it reads data/ktkp_api/tables/*.tsv, writes nothing and is deterministic for a given set of tables and environment.
ENV_READ holds the environment variables this module reads, as they were at import (None = unset); a stamp records it.
No network, no LLM. Fixed seeds.
(Until 2026-11-23 step3_models.py executed these blocks from analysis.py's source text; they were moved here verbatim.)
"""
import os, re, sys, json, time, unicodedata, collections
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata
from ktkp_parse import name_matcher

ROOT = Path(__file__).resolve().parents[2]   # repository root (this file is experiments/ktkp_rules/analysis_static.py)
ENV_READ = {k: os.environ.get(k) for k in ('KTKP_TABLES', 'KTKP_KNN', 'KTKP_MIN_VOCAB', 'KTKP_SPLIT', 'KTKP_SPLIT_SALT', 'KTKP_MONO_SOURCE')}
T = ENV_READ['KTKP_TABLES'] or str(ROOT / 'data' / 'ktkp_api' / 'tables')   # KTKP_TABLES: input hook of test_outer_cv_fold_local.py; unset = the real tables
SEED, NNULL, NBOOT, KNN, MINLEN, MIN_VOCAB = 20261119, 20, 2000, 20, 2, 5
KNN = int(ENV_READ['KTKP_KNN'] or KNN)                          # sensitivity overrides (t1_controls.sh); unset = the values above
MIN_VOCAB = int(ENV_READ['KTKP_MIN_VOCAB'] or MIN_VOCAB)
rng = np.random.default_rng(SEED)
NFKC = lambda s: unicodedata.normalize('NFKC', s or '')
t0 = time.time()
LOG_LINES = []                                                   # analysis.py (script) writes these to its run.log; the study keeps no log file


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    LOG_LINES.append(s)


def core_name(nm):
    return NFKC(nm).split('(')[0].strip()


def rd(n):
    return pd.read_csv(f'{T}/{n}.tsv', sep='\t', dtype=str, keep_default_na=False)


# ================================================================ load
formula = rd('formula')
for c in ['n_herbs', 'n_herbs_in_mat', 'n_herbs_dosed', 'fully_dosed', 'has_detail', 'n_ind', 'n_ind_pre', 'ind_known', 'n_books']:
    formula[c] = formula[c].astype(int)
for c in ['year_primary', 'earliest_year']:
    formula[c] = pd.to_numeric(formula[c], errors='coerce')
fh = rd('formula_herb')
fh['dose_g'] = pd.to_numeric(fh.dose_g, errors='coerce')
fi = rd('formula_ind')
herb = rd('herb')
for c in ['n_mono_ind', 'n_formulas', 'n_eft']:
    herb[c] = herb[c].astype(int)
herb['mono_year'] = pd.to_numeric(herb.mono_year, errors='coerce')
hi = rd('herb_ind')
dis = rd('disease')
split = rd('split')
# Label level (DESIGN 6-4): a process started with --ipc reads every disease code of the formula indications, the herb monograph
# indications and the disease table as the IPC A61P classes of the disease record (disease.tsv column ipc, ktkp_parse.ipc_classes;
# all of them when there are several); everything below then runs unchanged on the classes. Without --ipc: the disease codes.
LABEL = 'ipc' if '--ipc' in sys.argv else 'code'
if LABEL == 'ipc':
    _cls = {c: v.split('|') for c, v in zip(dis.disCd, dis.ipc) if v}

    def _to_classes(t):
        assert t.disCd.isin(_cls).all(), 'a disease without an IPC class (DESIGN 6-4: every disease record has one)'
        return t.assign(disCd=t.disCd.map(_cls)).explode('disCd').drop_duplicates(['preCd' if 'preCd' in t else 'medCd', 'disCd']).reset_index(drop=True)

    fi, hi = _to_classes(fi), _to_classes(hi)
    _codes = sorted({c for v in _cls.values() for c in v})
    dis = pd.DataFrame(dict(disCd=_codes, name=_codes, aliases='', west='', fetched='1', ipc=_codes))
cov_summary = json.load(open(f'{T}/coverage_summary.json'))
# Split / grouping unit. KTKP_SPLIT: 'lineage' (primary: families joined by 가감/가미 names and herb-set Jaccard >= 0.8 on all formula pairs, lineage-level 80/20),
# 'lineage09' (Jaccard >= 0.9, sensitivity), 'lineage07' (Jaccard >= 0.7, sensitivity), 'size3rule' (>= 0.8 but only pairs of formulas with >= 3 herbs, as in the earlier analysis; sensitivity),
# 'family' (exact-base-name split, kept as a secondary column).
# Every leave-own-group-out statistic, neighbour exclusion, bootstrap and CV fold uses the group (fam_id), so with a lineage split
# a formula's whole lineage is excluded, not only its name family.
SPLIT_MODE = ENV_READ['KTKP_SPLIT'] or 'lineage'
SPLIT_COLS = {'lineage': ('split_lineage', 'lineage'), 'lineage09': ('split_lineage09', 'lineage09'), 'lineage07': ('split_lineage07', 'lineage07'), 'size3rule': ('split_size3rule', 'lineage_size3rule')}
if SPLIT_MODE == 'family':
    formula = formula.merge(split.rename(columns={'family': 'base_name'}), on='base_name', how='left')
    formula['split'] = formula['split'].fillna('train')
    formula['grp'] = np.where(formula.base_name != '', formula.base_name, '#' + formula.preCd)
else:
    assert SPLIT_MODE in SPLIT_COLS, SPLIT_MODE
    formula['split'] = formula[SPLIT_COLS[SPLIT_MODE][0]]
    formula['grp'] = formula[SPLIT_COLS[SPLIT_MODE][1]]

# Repeated-split analysis (added after review, round 1): KTKP_SPLIT_SALT=n re-hashes the same lineages into a different 80/20 split (n = 1..5; unset = the split used everywhere else).
if ENV_READ['KTKP_SPLIT_SALT']:
    import lineage_split
    formula['split'] = lineage_split.split_of(formula['grp'].values, ENV_READ['KTKP_SPLIT_SALT'])

herb_idx = {c: i for i, c in enumerate(herb.medCd)}
nH = len(herb)
dis_idx = {c: i for i, c in enumerate(dis.disCd)}
nD = len(dis)
dname = dis.name.tolist()
dcore = [core_name(n) for n in dname]
dalias = [[core_name(a) for a in s.split('|') if core_name(a)] for s in dis.aliases]
dalias_raw = [[a.strip() for a in s.split('|') if a.strip()] for s in dis.aliases]     # alias names with their hanja

fh = fh[fh.medCd.isin(herb_idx)]
fh_h = fh.medCd.map(herb_idx).values
herbs_of = collections.defaultdict(list)
for p, h in zip(fh.preCd, fh_h):
    herbs_of[p].append(h)
dose_of = {}
for p, h, d in zip(fh.preCd, fh_h, fh.dose_g):
    dose_of.setdefault(p, {})[h] = d
ind_of = collections.defaultdict(list)
for p, d in zip(fi.preCd, fi.disCd):
    ind_of[p].append(dis_idx[d])

# herb popularity deciles (number of formulas containing the herb, all 20,120 formulas)
pop = np.bincount(fh_h, minlength=nH)
# herbs used by no formula (3,605 of the 5,500) form class 0; the others are split into popularity deciles 1..10
used = np.where(pop > 0)[0]
_o = used[np.argsort(pop[used], kind='stable')]
decile = np.zeros(nH, int)
decile[_o] = 1 + np.arange(len(_o)) * 10 // len(_o)
pools = [np.where(decile == q)[0] for q in range(11)]

# monograph disease sets
hd_pairs = hi.assign(h=hi.medCd.map(herb_idx), d=hi.disCd.map(dis_idx)).dropna()
HD = np.array(sorted(set(hd_pairs.d.astype(int))))
hd_pos = {d: i for i, d in enumerate(HD)}
nHD = len(HD)
Hd = np.zeros((nH, nHD), bool)
Hd[hd_pairs.h.astype(int).values, [hd_pos[int(d)] for d in hd_pairs.d]] = True
# Monograph-source analysis (added after review, round 1): KTKP_MONO_SOURCE = dongui | textbook keeps the monograph indications of the herbs whose source book is the 東醫寶鑑 (1613) or the
# 耘谷本草學 (2004) textbook only; the other herbs lose their single-herb indications. Unset = every source (the analysis used everywhere else).
MONO_SOURCE = ENV_READ['KTKP_MONO_SOURCE'] or 'all'
if MONO_SOURCE != 'all':
    _keep = herb.mono_book_key.values == {'dongui': '東醫寶鑑', 'textbook': '耘谷本草學'}[MONO_SOURCE]
    Hd[~_keep] = False
    herb.loc[~_keep, 'n_mono_ind'] = 0
log(f'[load] formulas {len(formula)} herbs {nH} diseases {nD} herb-diseases {nHD}  t={time.time()-t0:.0f}s')

# ---------------------------------------------------------------- analysis universe
formula['analysis'] = ((formula.ind_known == 1) & (formula.n_ind > 0) & (formula.n_herbs_in_mat > 0)).astype(int)
AF = formula[formula.analysis == 1].reset_index(drop=True)
nF = len(AF)
fam_codes, fam_id = np.unique(AF.grp.values, return_inverse=True)
nFam = len(fam_codes)
cov_summary.update(analysis_formulas=nF, analysis_families=nFam, analysis_train=int((AF.split == 'train').sum()),
                   analysis_test=int((AF.split == 'test').sum()), analysis_fully_dosed=int((AF.fully_dosed == 1).sum()),
                   analysis_excluded_ind_known_but_no_ind_or_no_herb=int(formula.ind_known.sum() - nF))
log(f'[analysis set] split {SPLIT_MODE}  formulas {nF}  groups {nFam}  train {int((AF.split=="train").sum())} test {int((AF.split=="test").sum())}')

# ================================================================ matching L1/L2/L3
def build_match(minlen, aliases=False):
    """Matcher over the monograph diseases (HD): names, plus their aliases when aliases=True (ktkp_parse.name_matcher: hanja when
    both names have hanja, Hangul otherwise)."""
    items = [(dname[d], hd_pos[d]) for d in HD] + ([(a, hd_pos[d]) for d in HD for a in dalias_raw[d]] if aliases else [])
    return name_matcher(items, minlen)


IND = np.array(sorted({d for p in AF.preCd for d in ind_of[p]}))
ind_pos = {d: i for i, d in enumerate(IND)}
nIND = len(IND)


def build_M(minlen):
    """L1 = the same disease code; L2 = the names match; L3 = names and aliases match, aliases on both sides."""
    match, match_alias = build_match(minlen), build_match(minlen, aliases=True)
    rows = {1: [], 2: [], 3: []}
    for d in IND:
        l1 = {hd_pos[d]} if d in hd_pos else set()
        l2 = match([dname[d]]) | l1
        l3 = match_alias([dname[d]] + dalias_raw[d]) | l2
        rows[1].append(l1); rows[2].append(l2); rows[3].append(l3)
    out = []
    for L in (1, 2, 3):
        M = np.zeros((nIND, nHD), bool)
        for i, s in enumerate(rows[L]):
            if s:
                M[i, list(s)] = True
        out.append(M)
    return out


def herbmat(M):   # (nIND x nHerb): indication d matched by some monograph disease of herb h
    return (M.astype(np.float32) @ Hd.T.astype(np.float32)) > 0


M = build_M(MINLEN)
A = [herbmat(m) for m in M]
A3d = np.ascontiguousarray(np.stack(A, -1))               # nIND x nH x 3
Mp3d = np.ascontiguousarray(np.stack(M, -1))              # nIND x nHD x 3
log(f'[match] minlen={MINLEN} IND {nIND}  matched-herb-disease per indication L1/L2/L3 mean:',
    [round(float(m.sum(1).mean()), 2) for m in M], f't={time.time()-t0:.0f}s')
M1 = build_M(1)
A3d_raw = np.ascontiguousarray(np.stack([herbmat(m) for m in M1], -1))

# ---------------------------------------------------------------- null sampler
def draw_null(Hs, Hall):
    """NNULL random herb sets, same size as Hs, each herb replaced by one from the same popularity decile,
    excluding every herb of the formula itself; no repeats inside a draw."""
    out = np.empty((NNULL, len(Hs)), int)
    dq = decile[Hs]
    excl = np.zeros(nH, bool); excl[Hall] = True
    for q in np.unique(dq):
        pos = np.where(dq == q)[0]
        pool = pools[q]
        keys = rng.random((NNULL, len(pool)))
        keys[:, excl[pool]] = 2.0
        c = len(pos)
        if c >= len(pool):
            sel = np.tile(np.arange(len(pool)), (NNULL, 1))[:, :c]
        else:
            sel = np.argpartition(keys, c - 1, axis=1)[:, :c]
        out[:, pos] = pool[sel]
    return out


def evalset(I, Hs, Hall, raw=False):
    """Coverage of indications I (rows of IND) by union of herbs Hs at L1/L2/L3, real and decile-matched null."""
    k = len(Hs)
    a = A3d[I]                                             # nI x nH x 3
    cov = a[:, Hs, :].any(1)                               # nI x 3
    Hdr = Hd[Hs]; U = Hdr.any(0)
    res = dict(cov=cov, usize=int(U.sum()), k=k)
    if k == 0:
        res.update(null_cov=np.zeros(3), null_cnt=np.zeros(3), null_usize=0.0, prec=np.full(3, np.nan), null_prec=np.full(3, np.nan))
        return res
    dr = draw_null(Hs, Hall)                               # NNULL x k
    nc = a[:, dr.ravel(), :].reshape(len(I), NNULL, k, 3).any(2)    # nI x NNULL x 3
    res['null_cov'] = nc.mean(0).mean(0)                   # mean over indications then draws -> (3,)
    res['null_cnt'] = nc.sum(0).mean(0)
    Ud = Hd[dr].any(1)                                     # NNULL x nHD
    res['null_usize'] = float(Ud.sum(1).mean())
    mp = Mp3d[I].any(0)                                    # nHD x 3
    nu = U.sum()
    res['prec'] = (mp & U[:, None]).sum(0) / nu if nu else np.full(3, np.nan)
    nud = Ud.sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        pn = ((Ud[:, :, None] & mp[None]).sum(1)) / nud[:, None]
    res['null_prec'] = np.nanmean(pn, 0) if np.isfinite(pn).any() else np.full(3, np.nan)
    if raw:
        res['cov_raw'] = A3d_raw[I][:, Hs, :].any(1)
        nr = A3d_raw[I][:, dr.ravel(), :].reshape(len(I), NNULL, k, 3).any(2)
        res['null_cov_raw'] = nr.mean(0).mean(0)
    return res




# ================================================================ step 2 block: vocabulary, labels, union counts, Jaccard, score helpers
from sklearn.metrics import roc_auc_score, average_precision_score

t2 = time.time()
cnt_all = np.bincount(np.concatenate([ind_of[p] for p in AF.preCd[AF.split.values == 'train']]), minlength=nD)   # vocabulary from TRAIN formulas only
V = np.where(cnt_all >= MIN_VOCAB)[0]
nV = len(V)
v_pos = {d: i for i, d in enumerate(V)}
Y = np.zeros((nF, nV), bool)
for i, p in enumerate(AF.preCd):
    for d in ind_of[p]:
        if d in v_pos:
            Y[i, v_pos[d]] = True
Yf = Y.astype(np.float32)
B3 = A3d[[ind_pos[d] for d in V], :, 2].T.astype(np.float32)       # herb x vocab (L3 match)
X = sp.lil_matrix((nF, nH), dtype=np.float32)
Wd = sp.lil_matrix((nF, nH), dtype=np.float32)
fd = AF.fully_dosed.values == 1
for i, p in enumerate(AF.preCd):
    hs = sorted(set(herbs_of[p]))
    for h in hs:
        X[i, h] = 1.0
    if fd[i]:
        ds = {h: 0.0 for h in hs}
        for h, d in dose_of[p].items():
            if h in ds and np.isfinite(d):
                ds[h] += d
        tot = sum(ds.values())
        if tot > 0:
            for h in hs:
                Wd[i, h] = ds[h] / tot
fd &= np.asarray(Wd.sum(1)).ravel() > 0
X, Wd = X.tocsr(), Wd.tocsr()
C = np.asarray(X @ B3, dtype=np.float32)                            # (ii) union count
Cd = np.asarray(Wd @ B3, dtype=np.float32)                          # (iii) dose-weighted share
Cd[~fd] = np.nan
Xd = X.toarray()
inter = Xd @ Xd.T
sz = Xd.sum(1)
J = inter / (sz[:, None] + sz[None, :] - inter)
del inter, Xd
log(f'[step2] vocab {nV} (>= {MIN_VOCAB} formulas)  formulas {nF}  fully dosed {int(fd.sum())}  pos rate (a) {Y.mean():.4f}  t={time.time()-t2:.0f}s')


def pct_rank_rows(M):
    return rankdata(M, axis=1) / M.shape[1]


def scores_for(tmask, pmask):
    Ti = np.where(tmask)[0]
    tot = Yf[pmask].sum(0)
    Fm = sp.csr_matrix((np.ones(int(pmask.sum())), (fam_id[pmask], np.where(pmask)[0])), shape=(nFam, nF))
    famsum = np.asarray(Fm @ Yf)
    s_i = tot[None, :] - famsum[fam_id[Ti]]
    s_iv = np.zeros((len(Ti), nV), np.float32)
    nnb = np.zeros(len(Ti))
    for a in range(0, len(Ti), 256):
        tc = Ti[a:a + 256]
        Jc = J[tc].copy()
        bad = (~pmask[None, :]) | (fam_id[None, :] == fam_id[tc][:, None]) | (Jc >= 0.9) | (Jc <= 0)
        Jc[bad] = -1
        idx = np.argpartition(-Jc, KNN - 1, axis=1)[:, :KNN]       # ponytail: ties at the K-th place broken by index order
        valid = np.take_along_axis(Jc, idx, 1) > 0
        s_iv[a:a + 256] = (valid[:, :, None] * Yf[idx]).sum(1) / np.maximum(valid.sum(1), 1)[:, None]
        nnb[a:a + 256] = valid.sum(1)
    c = C[Ti]
    s_ii = c
    s_iii = Cd[Ti]
    s_v1 = c + s_i / (s_i.max() + 1.0)
    return Ti, nnb, dict(i_freq=s_i.astype(np.float32), ii_union=s_ii, iii_dose=s_iii, iv_context=s_iv,
                         v1_union_then_freq=s_v1.astype(np.float32))


def boot_w(nf, B=NBOOT, seed=SEED):
    g = np.random.default_rng(seed)
    return g.multinomial(nf, np.full(nf, 1.0 / nf), size=B).astype(np.float32)


def bin_values(v, maxbins=2048):
    u = np.unique(v)
    if len(u) <= maxbins:
        return np.searchsorted(u, v), len(u)
    sub = v if len(v) <= 2_000_000 else v[rng.choice(len(v), 2_000_000, replace=False)]
    edges = np.unique(np.quantile(sub, np.linspace(0, 1, maxbins + 1)[1:-1]))
    return np.searchsorted(edges, v, side='left'), len(edges) + 1


def hist_metrics(P, N):
    """P, N: (B x nb) positive / negative counts per score bin (ascending score). Returns ROC-AUC, average precision."""
    cumN = np.cumsum(N, 1) - N
    Pt, Nt = P.sum(1), N.sum(1)
    roc = (P * (cumN + 0.5 * N)).sum(1) / (Pt * Nt)
    Pd_, Nd_ = P[:, ::-1], N[:, ::-1]
    tp, fp = np.cumsum(Pd_, 1), np.cumsum(Nd_, 1)
    prec = tp / np.maximum(tp + fp, 1)
    ap = (Pd_ * prec).sum(1) / Pt
    return roc, ap


# --- compound disease names (general rule: a name of >=4 characters is compound when it splits into two
#     parts of >= 2 characters that are each the core name of some disease in the table)
cores = {c for c in dcore if len(c) >= 2}
def compound_split(c):
    for i in range(2, len(c) - 1):
        if c[:i] in cores and c[i:] in cores:
            return (c[:i], c[i:])
    return None
comp_split = [compound_split(c) if len(c) >= 4 else None for c in dcore]
is_comp = np.array([s is not None for s in comp_split])
