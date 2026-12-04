#!/usr/bin/env python3
"""KTKP rule study, interpretable positive patterns (README section 11).
R1 dose role (군약): conditional logistic regression on the C1 (formula, indication) pairs of fully dosed formulas, which herb's monograph supplies the indication.
R2 herb pairs (藥對): pair lift beyond the additive single-herb model, stable pairs from two lineage halves, per-formula AUC increment over the single-herb rates.
R3 therapeutic categories (IPC A61P of the KTKP disease records): C1/C2/C3 at category level and category-level reconstruction with three feature sets.
step3_models is imported read-only (tables, lineage split, raw features, out-of-fold corpus statistics, learners, per-formula AUC, lineage bootstrap).
Stages: python -I rules_tests.py ipc | r1 | r2 | r3 | selftest | report [--design]   (see rules_run.sh). No network, no LLM, CPU only.
Every number in the README section and summary.md is written by `report` from results/rules/*.tsv.
"""
import os, sys, re, json, time, glob, pickle, datetime, itertools, collections, types
STAGE = sys.argv[1] if len(sys.argv) > 1 else ''
THREADS = int(os.environ.get('RULES_THREADS', 4))
BLAS = 1 if STAGE == 'r1' else THREADS                    # r1 runs THREADS bootstrap processes with one BLAS thread each
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = str(BLAS)
os.environ.setdefault('STEP3_THREADS', str(BLAS))
os.environ.setdefault('STEP3_OUT', 'rules/_s3')            # step3_models' prefix log and work directory stay inside results/rules/_s3
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(f'{HERE}/../..')
OUT = f'{HERE}/results/rules'
WORK = f'{OUT}/_work'
os.makedirs(WORK, exist_ok=True)
SEEDS = (0, 1, 2)
SEED0 = 20261120
# ---- declared constants (README 11.1); none is tuned on test labels
R1_BOOT = 500                                  # lineage-bootstrap draws per seed for the conditional logistic coefficients (3 seeds, pooled for the CI)
GRID_K = (5, 10, 20, 40)                       # R2: minimum number of train formulas holding both herbs
GRID_TAU = (0.5, 1.0, 1.5)                     # R2: minimum |lift| (natural-log odds) in both halves
PRIOR_C = 2.0                                  # R2: pseudo-observations that shrink the observed pair cell towards the additive expectation
JMIN = 3                                       # R2: minimum number of formulas holding both herbs and the indication (train)
NTEST_MIN = 3                                  # R2: minimum test / book-class support for a direction statement
MIN_CAT = 5                                    # R3: category vocabulary = categories documented in >= 5 train formulas (as the indication vocabulary of step 3)
BOOT = 2000
LARGER_RULE = 'category-level CI lower bound > term-level CI upper bound'
t00 = time.time()


def log(*a):
    print(f'[{time.time()-t00:6.0f}s]', *a, flush=True)


def progress(msg):
    with open(f'{OUT}/PROGRESS.txt', 'a') as f:
        f.write(f'{datetime.datetime.now():%H:%M} {msg}\n')
    log('PROGRESS', msg)


def tsv(df, name, fmt='%.6g'):
    df.to_csv(f'{OUT}/{name}.tsv', sep='\t', index=False, float_format=fmt)
    log(f'wrote {name}.tsv ({len(df)} rows)')


def import_s3():
    """step3_models is edited by other agents: retry the import if it fails mid-edit."""
    sys.path.insert(0, HERE)
    err = None
    for k in range(6):
        try:
            import step3_models as s3
            return s3
        except Exception as e:                                   # noqa
            err = e
            log(f'import step3_models failed ({type(e).__name__}: {e}); retry {k+1}/6 in 60 s')
            for m in [m for m in sys.modules if m.startswith('step3_models')]:
                del sys.modules[m]
            time.sleep(60)
    raise err


# ====================================================================== IPC (A61P) codes of the KTKP disease records
def parse_ipc(s):
    """'A61P 31/00, A61P 17/00' -> [(31, '31/00'), (17, '17/00')]; a bare 'A61P' (no group) -> []."""
    return [(int(m.group(1)), f'{int(m.group(1))}/{int(m.group(2)):02d}') for m in re.finditer(r'A61P\s*(\d+)\s*/\s*(\d+)', s or '')]


def stage_ipc():
    rows = []
    for f in sorted(glob.glob(f'{ROOT}/data/ktkp_api/dis/*.xml')):
        s = open(f, encoding='utf-8').read()
        c, i = re.search(r'<disCd>([^<]*)</disCd>', s), re.search(r'<disIpcCd>([^<]*)</disIpcCd>', s)
        raw = i.group(1).strip() if i else ''
        p = parse_ipc(raw)
        rows.append(dict(disCd=c.group(1), ipc_raw=raw, main='|'.join(sorted({str(a) for a, _ in p}, key=int)), sub='|'.join(sorted({b for _, b in p}, key=lambda x: tuple(map(int, x.split('/'))))),
                         n_codes=len(p)))
    df = pd.DataFrame(rows)
    tsv(df, 'dis_ipc')
    mains = collections.Counter(a for r in df.main for a in (r.split('|') if r else []))
    subs = collections.Counter(b for r in df['sub'] for b in (r.split('|') if r else []))
    summ = pd.DataFrame([dict(item='diseases', n=len(df)), dict(item='diseases with an IPC field', n=int((df.ipc_raw != '').sum())),
                         dict(item='diseases with >= 1 A61P group code', n=int((df.n_codes > 0).sum())),
                         dict(item='diseases with a bare A61P (no group)', n=int(((df.ipc_raw != '') & (df.n_codes == 0)).sum())),
                         dict(item='diseases with >= 2 group codes', n=int((df.n_codes > 1).sum())),
                         dict(item='main groups observed', n=len(mains)), dict(item='subgroups observed', n=len(subs))])
    tsv(summ, 'ipc_summary')
    log(summ.to_string())


# ====================================================================== R1: dose role, conditional logistic regression
def keum_grades(a):
    """Keum et al. 2021 grade rule of analysis.py's dose-role lens: 1: a > B - C/Nmax, 2: a > B - 2C/Nmax, 3: a > B - 3C/Nmax, else 4; all shares equal -> every herb grade 1.
    The strict inequalities are evaluated on z = (a - B) Nmax / C with a 1e-9 tolerance, so that exact ties (common with round doses, e.g. shares 0.2 and 0.8
    give z = -2) do not depend on floating-point rounding."""
    B, C = a.max(), a.std()
    Nmax = int(np.sum(np.isclose(a, B)))
    if C == 0:
        return np.ones(len(a), int)
    z = (a - B) * Nmax / C
    return np.where(z > -1 + 1e-9, 1, np.where(z > -2 + 1e-9, 2, np.where(z > -3 + 1e-9, 3, 4)))


class CLogit:
    """Exact conditional logistic regression. Stratum s holds n_s herbs (padded to n), k_s of them with y = 1. P(y | k) = prod_{pos} w_j / e_k(w), e_k = elementary symmetric
    polynomial of the weights w_j = exp(x_j beta). Forward / backward recursions give e_k and the inclusion probabilities pi_j = w_j e_{k-1}(w_{-j}) / e_k(w).
    Needs 1 <= k_s < n_s (other strata carry no information and are removed by the caller)."""
    def __init__(self, Z, y, valid):
        self.Z, self.valid, self.y = np.ascontiguousarray(Z, float), valid, (y & valid).astype(float)
        self.S, self.n, self.p = Z.shape
        self.k = self.y.sum(1).astype(int)
        self.K = int(self.k.max())
        idx = self.k[:, None] - 1 - np.arange(self.K + 1)[None, :]
        self.gidx, self.gmask, self.rows = np.clip(idx, 0, None), idx >= 0, np.arange(self.S)

    def fg(self, beta, m=None):
        S, n, K = self.S, self.n, self.K
        m = np.ones(S) if m is None else m
        eta = self.Z @ beta
        mx = np.where(self.valid, eta, -np.inf).max(1, keepdims=True)
        w = np.where(self.valid, np.exp(eta - mx), 0.0)
        F = np.zeros((n + 1, S, K + 1)); F[0, :, 0] = 1.0
        for j in range(n):
            F[j + 1] = F[j]; F[j + 1, :, 1:] += w[:, j, None] * F[j, :, :-1]
        B = np.zeros((n + 1, S, K + 1)); B[n, :, 0] = 1.0
        for j in range(n - 1, -1, -1):
            B[j] = B[j + 1]; B[j, :, 1:] += w[:, j, None] * B[j + 1, :, :-1]
        ek = F[n, self.rows, self.k]
        ll = ((eta - mx) * self.y).sum(1) - np.log(ek)
        pi = np.zeros((S, n))
        for j in range(n):
            pi[:, j] = w[:, j] * (F[j] * np.take_along_axis(B[j + 1], self.gidx, 1) * self.gmask).sum(1) / ek
        g = np.einsum('s,sn,snp->p', m, self.y - pi, self.Z)
        return -(m * ll).sum(), -g

    def fit(self, m=None, x0=None):
        ms = float(self.S if m is None else m.sum())
        r = minimize(lambda b: tuple(v / ms for v in self.fg(b, m)), np.zeros(self.p) if x0 is None else x0, jac=True, method='BFGS', options=dict(gtol=1e-7, maxiter=200))
        return r.x


def r1_build(s3):
    """One stratum per (fully dosed formula, documented indication) pair whose indication is listed (L3) in the monograph of >= 1 herb of the formula (C1 pair). Rows = the herbs of the formula
    with a positive dose share. y = the herb's monograph contains the indication (L3; L1 kept for the sensitivity). Dose rank = 1 + number of herbs with a larger share (ties share the better rank)."""
    AF, Wd, A3, ind_pos, ind_of = s3.AF, s3.Wd, s3.A3d, s3.ind_pos, s3.G['ind_of']
    spl = np.asarray(s3.spl)
    poptr = np.asarray(s3.X[spl == 'train'].sum(0)).ravel()            # herb popularity = number of train formulas holding the herb
    L = collections.defaultdict(list)
    for i in np.where(s3.fd)[0]:
        r = Wd[i]
        hs, a = r.indices, r.data.astype(float)
        rk = 1 + (a[None, :] > a[:, None] + 1e-6).sum(1)
        gr = keum_grades(a)
        for d in sorted(set(ind_of[AF.preCd.values[i]])):
            y3 = A3[ind_pos[d], hs, 2]
            if not y3.any():
                continue
            L['f'].append(i); L['d'].append(d); L['y3'].append(y3.astype(bool)); L['y1'].append(A3[ind_pos[d], hs, 0].astype(bool))
            L['rank'].append(np.minimum(rk, 4)); L['grade'].append(gr)
            L['logpop'].append(np.log1p(poptr[hs])); L['lognm'].append(np.log1p(s3.NMONO[hs])); L['mono'].append(s3.NMONO[hs] > 0); L['share'].append(a)
    nmax = max(len(x) for x in L['y3'])
    S = len(L['f'])

    def pad(key, dt):
        out = np.zeros((S, nmax), dt)
        for s, x in enumerate(L[key]):
            out[s, :len(x)] = x
        return out
    P = dict(y3=pad('y3', bool), y1=pad('y1', bool), rank=pad('rank', int), grade=pad('grade', int), logpop=pad('logpop', float), lognm=pad('lognm', float),
             mono=pad('mono', bool), share=pad('share', float), f=np.array(L['f']), d=np.array(L['d']))
    nh = np.array([len(x) for x in L['y3']])
    P['valid'] = np.arange(nmax)[None, :] < nh[:, None]
    P['n'] = nh
    P['fam'] = s3.fam_id[P['f']]
    P['split'] = spl[P['f']]
    P['book'] = AF.book_class.values[P['f']]
    return P


def r1_design(P, sel, coding, ykey='y3', mono_only=False):
    valid = P['valid'][sel].copy()
    if mono_only:
        valid &= P['mono'][sel]
    y = P[ykey][sel] & valid
    k, nv = y.sum(1), valid.sum(1)
    keep = (nv >= 2) & (k >= 1) & (k < nv)
    cat = (P['rank'] if coding == 'rank' else P['grade'])[sel]
    Z = np.stack([cat == 1, cat == 2, cat == 3, P['logpop'][sel], P['lognm'][sel]], -1)
    return Z[keep], y[keep], valid[keep], keep


_BOOT = {}


def _boot_one(a):
    sd, b = a
    cl, famd, nl, b0 = _BOOT['cl'], _BOOT['famd'], _BOOT['nl'], _BOOT['b0']
    cnt = np.random.default_rng([SEED0, 11, sd, b]).multinomial(nl, np.full(nl, 1.0 / nl))
    return cl.fit(cnt[famd].astype(float), x0=b0)


def r1_boot(cl, fam, beta):
    """Lineage bootstrap of the coefficients: lineages resampled with replacement, every stratum of a drawn lineage carries its multiplicity. -> (len(SEEDS), R1_BOOT, p)."""
    u, famd = np.unique(fam, return_inverse=True)
    _BOOT.update(cl=cl, famd=famd, nl=len(u), b0=beta)
    jobs = [(sd, b) for sd in SEEDS for b in range(R1_BOOT)]
    if THREADS > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(THREADS) as pool:
            res = pool.map(_boot_one, jobs, chunksize=10)
    else:
        res = [_boot_one(j) for j in jobs]
    return np.array(res).reshape(len(SEEDS), R1_BOOT, -1)


def r1_term_names(coding):
    return [f'{coding}1', f'{coding}2', f'{coding}3', 'log_popularity', 'log_n_mono_ind']


def r1_perm_rows(P, sel, label):
    """Within-stratum check without a model: rank-1 herbs (ties included) cover the indication more often than the k/n expected if the k covering herbs were placed at random. Excess = mean over strata of
    (share of rank-1 herbs that cover) - k/n, lineage bootstrap."""
    valid = P['valid'][sel]; y = P['y3'][sel] & valid
    k, nv = y.sum(1), valid.sum(1)
    keep = (nv >= 2) & (k < nv)
    top = (P['rank'][sel] == 1) & valid
    obs = (y & top).sum(1) / top.sum(1)
    ex = (obs - k / nv)[keep]
    fam = P['fam'][sel][keep]
    u, famd = np.unique(fam, return_inverse=True)
    s_ex, s_n = np.bincount(famd, ex), np.bincount(famd).astype(float)
    W = np.random.default_rng([SEED0, 12]).multinomial(len(u), np.full(len(u), 1.0 / len(u)), size=BOOT).astype(float)
    dr = (W @ s_ex) / (W @ s_n)
    return dict(label=label, strata=int(keep.sum()), lineages=len(u), obs_rank1_cover=float(obs[keep].mean()), expected=float((k / nv)[keep].mean()), excess=float(ex.mean()),
                lo=float(np.percentile(dr, 2.5)), hi=float(np.percentile(dr, 97.5)))


def stage_r1():
    s3 = import_s3()
    P = r1_build(s3)
    pickle.dump({k: v for k, v in P.items()}, open(f'{WORK}/r1_strata.pkl', 'wb'), protocol=4)
    log(f'R1 strata {len(P["f"])} nmax {P["valid"].shape[1]}')
    scopes = {'all': lambda p: np.ones(len(p['f']), bool), 'Korean': lambda p: p['book'] == 'Korean', 'Chinese': lambda p: p['book'] == 'Chinese'}
    cfgs = [dict(variant='primary', coding=c, split=s, scope=sc) for c in ('rank', 'grade') for s in ('train', 'test') for sc in scopes]
    cfgs += [dict(variant=v, coding='rank', split=s, scope='all') for v in ('L1', 'mono_herbs') for s in ('train', 'test')]
    rows, desc, perm = [], [], []
    for cfg in cfgs:
        t = time.time()
        sel = (P['split'] == cfg['split']) & scopes[cfg['scope']](P)
        yk, mo = ('y1' if cfg['variant'] == 'L1' else 'y3'), cfg['variant'] == 'mono_herbs'
        Z, y, valid, keep = r1_design(P, sel, cfg['coding'], yk, mo)
        cl = CLogit(Z, y, valid)
        beta = cl.fit()
        bt = r1_boot(cl, P['fam'][sel][keep], beta)
        pooled = bt.reshape(-1, bt.shape[-1])
        cfg_txt = ' '.join(f'{k}={v}' for k, v in cfg.items())
        for j, nm in enumerate(r1_term_names(cfg['coding'])):
            lo, hi = np.percentile(pooled[:, j], [2.5, 97.5])
            per = [np.percentile(bt[s, :, j], [2.5, 97.5]) for s in range(len(SEEDS))]
            rows.append(dict(**cfg, term=nm, beta=beta[j], odds_ratio=np.exp(beta[j]), or_lo=np.exp(lo), or_hi=np.exp(hi), beta_lo=lo, beta_hi=hi,
                             n_seeds_ci_excl_null=int(sum(l_ > 0 or h_ < 0 for l_, h_ in per)), n_seeds=len(SEEDS), n_strata=int(keep.sum()), n_rows=int(valid.sum()),
                             n_formulas=int(len(np.unique(P['f'][sel][keep]))), n_lineages=int(len(np.unique(P['fam'][sel][keep])))))
        if cfg['variant'] == 'primary' and cfg['coding'] == 'rank':
            perm.append(r1_perm_rows(P, sel, f'{cfg["split"]}/{cfg["scope"]}'))
        log(f'R1 {cfg_txt}: strata {int(keep.sum())} beta {np.round(beta, 3)} ({time.time()-t:.0f}s)')
        tsv(pd.DataFrame(rows), 'r1_coef_partial')                      # kept while the run is in progress; r1_coef.tsv is written at the end
    tsv(pd.DataFrame(rows), 'r1_coef')
    os.remove(f'{OUT}/r1_coef_partial.tsv')
    tsv(pd.DataFrame(perm), 'r1_permutation')
    for sp_ in ('train', 'test'):
        for sc in scopes:
            sel = (P['split'] == sp_) & scopes[sc](P)
            valid = P['valid'][sel]; y = P['y3'][sel] & valid
            k, nv = y.sum(1), valid.sum(1)
            inf = (nv >= 2) & (k >= 1) & (k < nv)
            desc.append(dict(split=sp_, scope=sc, formulas=int(len(np.unique(P['f'][sel]))), lineages=int(len(np.unique(P['fam'][sel]))), c1_pairs=int(sel.sum()), informative_strata=int(inf.sum()),
                             all_herbs_cover=int((k == nv).sum()), single_herb_strata=int((nv < 2).sum()), rows_informative=int(nv[inf].sum()), mean_herbs_per_stratum=float(nv[inf].mean()),
                             mean_covering_herbs=float(k[inf].mean()), rank1_is_unique=float((((P['rank'][sel] == 1) & valid).sum(1) == 1)[inf].mean())))
    tsv(pd.DataFrame(desc), 'r1_strata')


# ====================================================================== R2: herb pairs beyond single herbs
def lineage_label(s3, seed, salt):
    """a fixed 0/1 label per lineage, per seed (independent of any reference set)."""
    return np.random.default_rng([SEED0, 21, salt, seed]).integers(0, 2, size=s3.nFam)[s3.fam_id]


def lift_block(Q, Ye, Hs, a, b, chunk=4000):
    """Pair lift of every (pair, indication) in the formulas of this block. For the pair (a, b) and indication e the four cells of the 2 x 2 table (both herbs / only a / only b / neither) are
    counted (rows of Q = pair incidence, Hs = herb incidence, Ye = labels). Additive expectation of the 'both' cell on the logit scale: lo(only a) + lo(only b) - lo(neither), with lo(y, n) = log((y + .5) / (n - y + .5))
    (Haldane smoothing). Lift = logit((y_ab + c p0) / (n_ab + c)) - logit(p0), p0 = expit(expectation), c = PRIOR_C pseudo-observations: shrunk to 0 where the pair is rare.
    Returns (lift, joint count y_ab, standard error of the shrunk logit)."""
    N = Q.shape[0]
    nh = np.asarray(Hs.sum(0)).ravel()
    yh = np.asarray(Hs.T @ Ye)
    ytot = Ye.sum(0)
    nab = np.asarray(Q.sum(0)).ravel()
    yab = np.asarray(Q.T @ Ye)
    L = np.empty(yab.shape, np.float32); SE = np.empty(yab.shape, np.float32)
    lo = lambda y, n: np.log((y + .5) / (n - y + .5))
    for s in range(0, len(a), chunk):
        c = slice(s, s + chunk)
        na, nb, n_ = nh[a[c]][:, None], nh[b[c]][:, None], nab[c][:, None]
        y_ = yab[c].astype(np.float64)
        ya, yb = yh[a[c]] - y_, yh[b[c]] - y_
        y0 = ytot[None, :] - yh[a[c]] - yh[b[c]] + y_
        e0 = lo(ya, na - n_) + lo(yb, nb - n_) - lo(y0, N - na - nb + n_)
        p0 = 1.0 / (1.0 + np.exp(-e0))
        pt = (y_ + PRIOR_C * p0) / (n_ + PRIOR_C)
        L[c] = np.log(pt / (1 - pt)) - e0
        SE[c] = 1.0 / np.sqrt((n_ + PRIOR_C) * pt * (1 - pt))
    return L, yab.astype(np.float32), SE


def r2_prepare(s3):
    ctx = types.SimpleNamespace(s3=s3)
    ctx.E = np.where(s3.MVOC)[0]                                          # set (b) indications all lie in the monograph vocabulary
    ctx.ecol = np.full(s3.nV, -1); ctx.ecol[ctx.E] = np.arange(len(ctx.E))
    rb = s3.ROWS['b']
    ctx.ii, ctx.vv, ctx.y = rb['ii'], rb['vv'], rb['y'].astype(bool)
    assert (np.diff(ctx.ii) >= 0).all() and (ctx.ecol[ctx.vv] >= 0).all()
    ctx.rowptr = np.searchsorted(ctx.ii, np.arange(s3.nF + 1))
    ctx.rc = ctx.ecol[ctx.vv]
    ctx.Ye = np.ascontiguousarray(s3.Yf[:, ctx.E], np.float32)
    keys = s3.PT['KEYS']
    allk = np.concatenate(keys)
    uq, inv = np.unique(allk, return_inverse=True)
    ctx.PIDcat, ctx.poff = inv.astype(np.int32), np.concatenate([[0], np.cumsum([len(k) for k in keys])])
    ctx.nGP, ctx.pa, ctx.pb = len(uq), (uq // s3.nH).astype(np.int32), (uq % s3.nH).astype(np.int32)
    ctx.XH = s3.XH
    return ctx


def build_ref(ctx, Pm, kmin, hl):
    """Pair tables of the reference formulas Pm: pairs held by >= kmin of them, lift on all of Pm and on each of its two lineage halves (labels hl)."""
    P = np.where(Pm)[0]
    cat = np.concatenate([ctx.PIDcat[ctx.poff[i]:ctx.poff[i + 1]] for i in P])
    rp = np.repeat(np.arange(len(P)), ctx.poff[P + 1] - ctx.poff[P])
    cnt = np.bincount(cat, minlength=ctx.nGP)
    keep = np.where(cnt >= kmin)[0]
    remap = np.full(ctx.nGP, -1, np.int32); remap[keep] = np.arange(len(keep))
    c2 = remap[cat]; m = c2 >= 0
    Q = sp.csr_matrix((np.ones(m.sum(), np.float32), (rp[m], c2[m])), shape=(len(P), len(keep)))
    a, b = ctx.pa[keep], ctx.pb[keep]
    Ye, Hs = ctx.Ye[P], ctx.XH[P]
    ref = dict(P=P, remap=remap, a=a, b=b, supp=cnt[keep])
    ref['L'], ref['jt'], ref['SE'] = lift_block(Q, Ye, Hs, a, b)
    for h in (0, 1):
        sub = hl[P] == h
        ref[f'L{h+1}'] = lift_block(Q[sub], Ye[sub], Hs[sub], a, b)[0]
    return ref


def stable_mask(ref, k, tau):
    """(pair, indication) entries with >= k formulas holding the pair, >= JMIN holding the pair and the indication, and a lift of the same sign (also on all of Pm) exceeding tau in both halves."""
    L1, L2 = ref['L1'], ref['L2']
    s = (ref['supp'] >= k)[:, None] & (ref['jt'] >= JMIN)
    return s & (np.sign(L1) == np.sign(L2)) & (np.sign(ref['L']) == np.sign(L1)) & (np.minimum(np.abs(L1), np.abs(L2)) > tau)


def pair_features(ctx, ref, T, k, tau):
    """Maximum lift over the stable pairs (for that indication) inside each formula of T; 0 where the formula has none. -> (len(T), len(E))."""
    S = stable_mask(ref, k, tau)
    out = np.zeros((len(T), len(ctx.E)), np.float32)
    act = np.where(S.any(1))[0]
    if len(act) == 0:
        return out
    pos = np.full(len(S), -1); pos[act] = np.arange(len(act))
    Lm = np.where(S[act], ref['L'][act], -np.inf).astype(np.float32)
    for r, t in enumerate(T):
        c = ref['remap'][ctx.PIDcat[ctx.poff[t]:ctx.poff[t + 1]]]
        c = pos[c[c >= 0]]
        c = c[c >= 0]
        if len(c):
            f = Lm[c].max(0)
            out[r] = np.where(np.isfinite(f), f, 0.0)
    return out


def oof_feats(ctx, Pm, Em, seed, grid, nfold=5):
    """Row features of set (b) for the formulas Pm (out-of-fold: a lineage group of Pm is scored from the other groups, as label_stats_oof of step 3, same group assignment) and Em (from all of Pm):
    herb_rate_max / herb_rate_mean (step 3's herb-profile statistics) and the pair-lift feature for every (k, tau) of the grid."""
    s3 = ctx.s3
    nrow = len(ctx.ii)
    H = np.full((2, nrow), np.nan, np.float32)
    PF = {g: np.zeros(nrow, np.float32) for g in grid}
    fams = np.unique(s3.fam_id[np.where(Pm)[0]])
    perm = np.random.default_rng(s3.SEED + 31 * seed + 3).permutation(fams)
    fo = {f: j % nfold for j, f in enumerate(perm)}
    inner = np.full(s3.nF, -1)
    inner[Pm] = np.array([fo[f] for f in s3.fam_id[Pm]])
    hl = lineage_label(s3, seed, 1)
    kmin = min(k for k, _ in grid)
    jobs = [(Pm & (inner != j), np.where(Pm & (inner == j))[0]) for j in range(nfold)] + [(Pm, np.where(Em)[0])]
    for refmask, T in jobs:
        hmax, hmean = s3.rate_stats(refmask, T, s3.XH, False, s3.MINSUP)
        ref = build_ref(ctx, refmask, kmin, hl)
        Fg = {g: pair_features(ctx, ref, T, *g) for g in grid}
        for r, t in enumerate(T):
            sl = slice(ctx.rowptr[t], ctx.rowptr[t + 1])
            H[0, sl], H[1, sl] = hmax[r][ctx.vv[sl]], hmean[r][ctx.vv[sl]]
            for g in grid:
                PF[g][sl] = Fg[g][r][ctx.rc[sl]]
        del ref
    return H, PF


def mf_only(s3, score, ii, y):
    fa = s3.formula_auc(score, y, ii).dropna()
    return float(fa.groupby(s3.fam_id[fa.index.values]).mean().mean())


def lr_scores(s3, cols, names, rtr, rev, y):
    """L2 logistic regression (step 3's LRModel: standardised features, NaN -> mean plus indicator) on the given columns; -> scores of the evaluation rows."""
    X_ = np.column_stack(cols)
    return s3.LRModel().fit(X_[rtr], y[rtr], names).predict(X_[rev])


def r2_tune(ctx, seed, grid):
    """(k, tau) by lineage-half cross-validation inside train: references = one train half (the pair tables, their own two halves, the out-of-fold single-herb rates and the LR all come from it),
    evaluation = the other train half, both directions. Criterion = mean over the two directions of the per-formula AUC (lineage mean) of the pair model minus the single-herb model."""
    s3 = ctx.s3
    tr = np.asarray(s3.spl) == 'train'
    cvh = lineage_label(s3, seed, 2)
    rows = []
    for a in (0, 1):
        t = time.time()
        Pm, Em = tr & (cvh == a), tr & (cvh == 1 - a)
        H, PF = oof_feats(ctx, Pm, Em, seed, grid)
        rtr, rev = Pm[ctx.ii], Em[ctx.ii]
        yev, iev = ctx.y[rev], ctx.ii[rev]
        m1 = mf_only(s3, lr_scores(s3, [H[0], H[1]], ['herb_rate_max', 'herb_rate_mean'], rtr, rev, ctx.y), iev, yev)
        for g in grid:
            s2 = lr_scores(s3, [H[0], H[1], PF[g]], ['herb_rate_max', 'herb_rate_mean', 'pair_lift_max'], rtr, rev, ctx.y)
            m2 = mf_only(s3, s2, iev, yev)
            rows.append(dict(seed=seed, ref_half=a, k=g[0], tau=g[1], mf_single=m1, mf_pair=m2, increment=m2 - m1))
        log(f'R2 tune seed {seed} direction {a}->{1-a} done ({time.time()-t:.0f}s)')
    df = pd.DataFrame(rows)
    best = df.groupby(['k', 'tau']).increment.mean().reset_index().sort_values(['increment', 'k', 'tau'], ascending=[False, True, True]).iloc[0]
    return (int(best.k), float(best.tau)), df


def r2_top_pairs(ctx, ref, k, tau, seed):
    """Stable positive (pair, indication) entries of the all-train reference with test / Korean / Chinese counts, plus the control of entries that pass k and tau on all of train only."""
    s3 = ctx.s3
    S = stable_mask(ref, k, tau)
    pos = S & (ref['L'] > 0)
    # control: positive entries passing the support, joint count and threshold on all of train, but not the two-halves rule
    ctrl = (ref['supp'] >= k)[:, None] & (ref['jt'] >= JMIN) & (ref['L'] > tau) & ~S
    pi, ei = np.where(pos)
    cpi, cei = np.where(ctrl)
    spl = np.asarray(s3.spl)
    cls = s3.AF.book_class.values
    out = {}
    for nm, m_ in (('test', spl == 'test'), ('train_Korean', (spl == 'train') & (cls == 'Korean')), ('train_Chinese', (spl == 'train') & (cls == 'Chinese'))):
        F = np.where(m_)[0]
        cat = np.concatenate([ctx.PIDcat[ctx.poff[i]:ctx.poff[i + 1]] for i in F])
        rp = np.repeat(np.arange(len(F)), ctx.poff[F + 1] - ctx.poff[F])
        c2 = ref['remap'][cat]; m = c2 >= 0
        Q = sp.csr_matrix((np.ones(m.sum(), np.float32), (rp[m], c2[m])), shape=(len(F), len(ref['a'])))
        Lb, yb, _ = lift_block(Q, ctx.Ye[F], ctx.XH[F], ref['a'], ref['b'])
        out[nm] = (Lb, yb, np.asarray(Q.sum(0)).ravel())
    return dict(pi=pi, ei=ei, cpi=cpi, cei=cei, ext=out)


def stage_r2():
    s3 = import_s3()
    ctx = r2_prepare(s3)
    grid = [(k, t) for k in GRID_K for t in GRID_TAU]
    spl = np.asarray(s3.spl)
    tr, te = spl == 'train', spl == 'test'
    rtr, rev = tr[ctx.ii], te[ctx.ii]
    ii_te, y_te = ctx.ii[rev], ctx.y[rev]
    w_te = np.ones(len(y_te), np.float32)
    W = s3.boot_w(len(np.unique(s3.fam_id[ii_te])), BOOT, s3.SEED + 7)
    tune_rows, fin_rows, res1, res2, chosen, sub1, sub2 = [], [], [], [], {}, [], []
    for sd in SEEDS:
        (k, tau), tdf = r2_tune(ctx, sd, grid)
        tune_rows.append(tdf); chosen[sd] = (k, tau)
        progress(f'R2 seed {sd}: (k, tau) chosen on train lineage halves = ({k}, {tau}); train labels only, test untouched')
        t = time.time()
        H, PF = oof_feats(ctx, tr, te, sd, [(k, tau)])
        s1 = lr_scores(s3, [H[0], H[1]], ['herb_rate_max', 'herb_rate_mean'], rtr, rev, ctx.y)
        s2 = lr_scores(s3, [H[0], H[1], PF[(k, tau)]], ['herb_rate_max', 'herb_rate_mean', 'pair_lift_max'], rtr, rev, ctx.y)
        r1_, r2_ = s3.evaluate(s1, ii_te, y_te, w_te, W), s3.evaluate(s2, ii_te, y_te, w_te, W)
        res1.append(r1_); res2.append(r2_)
        pfv = PF[(k, tau)][rev]
        fnz = np.zeros(s3.nF, bool); fnz[ii_te[pfv != 0]] = True                    # formulas with >= 1 stable (pair, indication) entry among their candidates
        mk = fnz[ii_te]
        Wm = s3.boot_w(len(np.unique(s3.fam_id[ii_te[mk]])), BOOT, s3.SEED + 7)
        sub1.append(s3.evaluate(s1[mk], ii_te[mk], y_te[mk], w_te[mk], Wm)); sub2.append(s3.evaluate(s2[mk], ii_te[mk], y_te[mk], w_te[mk], Wm))
        fin_rows.append(dict(seed=sd, k=k, tau=tau, mf_single=r1_['mf'], mf_pair=r2_['mf'], increment=r2_['mf'] - r1_['mf'], roc_single=r1_['roc'], roc_pair=r2_['roc'], ap_single=r1_['ap'], ap_pair=r2_['ap'],
                             test_rows=int(rev.sum()), test_rows_with_stable_pair=int((pfv != 0).sum()), n_test_formulas_valid=r1_['n_valid_formulas'],
                             train_rows=int(rtr.sum()), seconds=time.time() - t))
        log(f'R2 final seed {sd}: single {r1_["mf"]:.4f} pair {r2_["mf"]:.4f} inc {r2_["mf"]-r1_["mf"]:+.4f}')
        if sd == SEEDS[0]:
            ref = build_ref(ctx, tr, k, lineage_label(s3, sd, 1))
            tp = r2_top_pairs(ctx, ref, k, tau, sd)
            pickle.dump(dict(ref={x: ref[x] for x in ('a', 'b', 'supp', 'jt', 'L', 'SE')}, tp=tp, k=k, tau=tau), open(f'{WORK}/r2_toppairs.pkl', 'wb'), protocol=4)
            r2_write_pairs(ctx, ref, tp, k, tau)
    tsv(pd.concat(tune_rows), 'r2_tuning')
    tsv(pd.DataFrame(fin_rows), 'r2_final_seeds')
    rows = []
    for mm in ('mf', 'roc', 'ap'):
        c = s3.seed_contrast(res2, res1, mm)
        rows.append(dict(metric=mm, **c))
    tsv(pd.DataFrame(rows), 'r2_increment')
    tsv(pd.DataFrame([dict(subset='formulas with a stable pair among their candidates', metric=mm, n_formulas=sub1[0]['n_valid_formulas'], **s3.seed_contrast(sub2, sub1, mm)) for mm in ('mf', 'roc', 'ap')]), 'r2_increment_subset')
    progress('R2 test scored (3 seeds), r2_increment.tsv written')


def r2_write_pairs(ctx, ref, tp, k, tau):
    s3 = ctx.s3
    pi, ei = tp['pi'], tp['ei']
    z = ref['L'][pi, ei] / ref['SE'][pi, ei]
    Lt, yt, nt = tp['ext']['test']; Lk, yk, nk = tp['ext']['train_Korean']; Lc, yc, nc = tp['ext']['train_Chinese']
    herb, dis, V = s3.herb.name.values, s3.dis.name.values, s3.V
    allr = pd.DataFrame(dict(pair=pi, e=ei, lift_train=ref['L'][pi, ei], se_train=ref['SE'][pi, ei], z_train=z, n_both_train=ref['supp'][pi], n_both_e_train=ref['jt'][pi, ei],
                             lift_test=Lt[pi, ei], n_both_test=nt[pi], n_both_e_test=yt[pi, ei], lift_Korean=Lk[pi, ei], n_both_Korean=nk[pi], lift_Chinese=Lc[pi, ei], n_both_Chinese=nc[pi]))
    allr['herb_a'], allr['herb_b'] = herb[ref['a'][pi]], herb[ref['b'][pi]]
    allr['indication'] = dis[V[ctx.E[ei]]]
    allr['test_support'] = allr.n_both_test >= NTEST_MIN
    allr['test_confirmed'] = allr.test_support & (allr.lift_test > 0)
    allr['book_support'] = (allr.n_both_Korean >= NTEST_MIN) & (allr.n_both_Chinese >= NTEST_MIN)
    allr['replicated_ko_zh'] = allr.book_support & (allr.lift_Korean > 0) & (allr.lift_Chinese > 0)
    allr = allr.sort_values('z_train', ascending=False).reset_index(drop=True)
    tsv(allr.head(20), 'r2_top20_pairs')
    cpi, cei = tp['cpi'], tp['cei']
    ctrl = pd.DataFrame(dict(lift_test=Lt[cpi, cei], n_both_test=nt[cpi]))
    summ = []
    for nm, d in (('stable (pair, indication) entries, lift > 0', allr), ('control: pass k, joint count and tau on all of train but not the two-halves rule', ctrl)):
        sup = d[d.n_both_test >= NTEST_MIN]
        summ.append(dict(group=nm, entries=len(d), with_test_support=len(sup), test_lift_positive=int((sup.lift_test > 0).sum()), rate=float((sup.lift_test > 0).mean()) if len(sup) else np.nan,
                         mean_test_lift=float(sup.lift_test.mean()) if len(sup) else np.nan, k=k, tau=tau))
    tsv(pd.DataFrame(summ), 'r2_stable_confirmation')
    tsv(allr, 'r2_stable_pairs_all')


# ====================================================================== R3: therapeutic categories (IPC A61P)
def r3_labels(s3, level):
    """-> (cat names, Dm: disease index -> category membership (sparse), Ycat: formula x category (documented), vocabulary mask)."""
    ipc = pd.read_csv(f'{OUT}/dis_ipc.tsv', sep='\t', dtype=str, keep_default_na=False)
    col = 'main' if level == 'main' else 'sub'
    cats = sorted({c for r in ipc[col] for c in r.split('|') if c}, key=lambda x: tuple(map(int, x.split('/'))))
    cid = {c: j for j, c in enumerate(cats)}
    didx = s3.G['dis_idx']
    r, c = [], []
    for code, v in zip(ipc.disCd.values, ipc[col].values):
        for x in v.split('|'):
            if x:
                r.append(didx[code]); c.append(cid[x])
    Dm = sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(len(didx), len(cats)))
    Dm.data[:] = 1
    ind_of = s3.G['ind_of']
    rows, cols = [], []
    for i, p in enumerate(s3.AF.preCd.values):
        ds = sorted(set(ind_of[p]))
        if ds:
            m = np.unique(Dm[ds].indices)
            rows += [i] * len(m); cols += list(m)
    Yc = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(s3.nF, len(cats)))
    Yc.data[:] = 1
    ntr = np.asarray(Yc[np.asarray(s3.spl) == 'train'].sum(0)).ravel()
    voc = ntr >= MIN_CAT
    return np.array(cats)[voc], Dm[:, np.where(voc)[0]], Yc[:, np.where(voc)[0]].toarray().astype(np.float32), ntr[voc]


def r3_mono(s3, Dm):
    """Monograph-category features from the herb dictionary only (no labels): a herb covers a category when one of its monograph diseases (exact disease record) has that IPC category."""
    HD = s3.G['HD']
    Hcnt = np.asarray(s3.G['Hd'].astype(np.float32) @ Dm[HD], np.float32)         # herb x category: number of monograph diseases of the herb in the category
    Hcov = (Hcnt > 0).astype(np.float32)
    rs = Hcnt.sum(1, keepdims=True)
    HS = np.divide(Hcnt, rs, out=np.zeros_like(Hcnt), where=rs > 0)
    X = s3.X
    nh = np.asarray(X.sum(1)).ravel()
    n_herbs = np.asarray(X @ Hcov, np.float32)
    n_pairs = np.asarray(X @ Hcnt, np.float32)
    den = np.asarray(X @ rs).ravel()
    mx = np.zeros_like(n_herbs)
    for i in range(s3.nF):
        hs = X.indices[X.indptr[i]:X.indptr[i + 1]]
        if len(hs):
            mx[i] = HS[hs].max(0)
    return dict(n_herbs=n_herbs, share_herbs=n_herbs / np.maximum(nh, 1)[:, None], n_pairs=n_pairs,
                share_pairs=np.where(den[:, None] > 0, n_pairs / np.maximum(den, 1)[:, None], np.nan).astype(np.float32), max_herb_share=mx, covered_by_dictionary=Hcov.any(0))


class CatLabels:
    """Context manager: step 3's label statistics (label_stats_oof: frequency, kNN context, pair, efficacy path, herb profile; reference train formulas only, own lineage excluded) computed for the
    category labels instead of the indication labels. Swaps the label matrix and its width in step3_models and in analysis.py's namespace for the duration, then restores them."""
    def __init__(self, s3, Yc):
        self.s3, self.Yc = s3, Yc.astype(np.float32)

    def __enter__(self):
        s3, G = self.s3, self.s3.G
        self.old = (s3.Yf, s3.nV, G['Yf'], G['nV'], G['C'], G['Cd'])
        nc = self.Yc.shape[1]
        s3.Yf = G['Yf'] = self.Yc; s3.nV = G['nV'] = nc
        G['C'] = np.zeros((s3.nF, nc), np.float32); G['Cd'] = np.full((s3.nF, nc), np.nan, np.float32)
        return self

    def __exit__(self, *a):
        s3, G = self.s3, self.s3.G
        s3.Yf, s3.nV, G['Yf'], G['nV'], G['C'], G['Cd'] = self.old


def r3_assemble(s3, st, mo, ii, vv):
    """Columns (name, group, array): comp = category frequency (out-of-fold, per 1000 reference formulas) + formula fields (as step 3); mono = counts and shares of the formula's herbs whose monograph covers the
    category; cooc = the co-occurrence statistics of step 3 (kNN context, pair, efficacy path, herb profile)."""
    cols = []
    add = lambda n, g, a: cols.append((n, g, np.asarray(a, np.float32)))
    add('cat_ind_freq', 'comp', st['freqr'][ii, vv] * 1000)
    add('f_n_herbs', 'comp', s3.NH[ii]); add('f_earliest_year', 'comp', s3.YEAR[ii]); add('f_korean_book', 'comp', s3.KOREAN[ii])
    for k, nm in enumerate(s3.FORMS):
        add(f'f_form_{nm}', 'comp', s3.FORM[ii] == k)
    add('f_fully_dosed', 'comp', s3.FD[ii])
    for k in range(len(s3.TOP_BOOKS) + 1):
        add(f'f_book_{k}', 'comp', s3.BOOK[ii] == k)
    add('agg_n_herbs_cov_cat', 'mono', mo['n_herbs'][ii, vv]); add('share_herbs_cov_cat', 'mono', mo['share_herbs'][ii, vv])
    add('agg_n_mono_pairs_cat', 'mono', mo['n_pairs'][ii, vv]); add('share_mono_pairs_cat', 'mono', mo['share_pairs'][ii, vv]); add('max_herb_cat_share', 'mono', mo['max_herb_share'][ii, vv])
    add('ctx_knn20', 'cooc', st['ctx'][ii, vv]); add('pair_rate_max', 'cooc', st['pmax'][ii, vv]); add('pair_rate_mean', 'cooc', st['pmean'][ii, vv])
    add('eft_path_max', 'cooc', st['emax'][ii, vv]); add('eft_path_mean', 'cooc', st['emean'][ii, vv])
    add('herb_rate_max', 'cooc', st['hmax'][ii, vv]); add('herb_rate_mean', 'cooc', st['hmean'][ii, vv])
    return np.column_stack([c[2] for c in cols]), [c[0] for c in cols], np.array([c[1] for c in cols])


R3_SETS = (('comparator', ('comp',)), ('comparator+monograph-category', ('comp', 'mono')), ('comparator+monograph-category+co-occurrence', ('comp', 'mono', 'cooc')))
R3_CONTRASTS = (('monograph-category over comparator', 1, 0), ('co-occurrence over comparator+monograph-category', 2, 1), ('monograph-category + co-occurrence over comparator', 2, 0))


def r3_decomposition(s3, Yc, mo, level, cats):
    """C1 / C2 / C3 of the documented (formula, category) pairs: C1 = a herb of the formula covers the category, C2 = no herb of the formula but some other herb of the dictionary does, C3 = no herb does."""
    spl = np.asarray(s3.spl)
    pos = Yc > 0
    c1 = pos & (mo['n_herbs'] > 0)
    c3 = pos & ~mo['covered_by_dictionary'][None, :]
    c2 = pos & ~c1 & ~c3
    rows = []
    for nm, m in (('train', spl == 'train'), ('test', spl == 'test'), ('train Korean', (spl == 'train') & (s3.AF.book_class.values == 'Korean')), ('train Chinese', (spl == 'train') & (s3.AF.book_class.values == 'Chinese')),
                  ('test Korean', (spl == 'test') & (s3.AF.book_class.values == 'Korean')), ('test Chinese', (spl == 'test') & (s3.AF.book_class.values == 'Chinese'))):
        a, b, c = int(c1[m].sum()), int(c2[m].sum()), int(c3[m].sum())
        rows.append(dict(level=level, scope=nm, formulas=int(m.sum()), categories=len(cats), documented_pairs=a + b + c, C1=a, C2=b, C3=c, C1_share=a / max(a + b + c, 1), C2_share=b / max(a + b + c, 1),
                         C3_share=c / max(a + b + c, 1), C1_over_C1_C2=a / max(a + b, 1), candidate_pairs=int(m.sum()) * len(cats), pos_rate=(a + b + c) / max(int(m.sum()) * len(cats), 1),
                         candidate_pairs_covered=int((mo['n_herbs'][m] > 0).sum())))
    return rows


def stage_r3(level):
    s3 = import_s3()
    cats, Dm, Yc, ntr = r3_labels(s3, level)
    nc = len(cats)
    mo = r3_mono(s3, Dm)
    spl = np.asarray(s3.spl)
    tr, te = spl == 'train', spl == 'test'
    tsv(pd.DataFrame(r3_decomposition(s3, Yc, mo, level, cats)), f'r3_{level}_decomposition')
    tsv(pd.DataFrame(dict(category=cats, train_formulas=ntr)), f'r3_{level}_vocab')
    progress(f'R3 {level}: {nc} categories (>= {MIN_CAT} train formulas), documented pairs {int(Yc.sum())}')
    ii = np.repeat(np.arange(s3.nF), nc).astype(np.int32)
    vv = np.tile(np.arange(nc), s3.nF).astype(np.int32)
    y = Yc[ii, vv] > 0
    with CatLabels(s3, Yc):
        t = time.time()
        st = s3.label_stats_oof(tr, te, SEEDS[0])
        log(f'R3 {level}: category label statistics ({time.time()-t:.0f}s)')
    Xa, names, groups = r3_assemble(s3, st, mo, ii, vv)
    del st
    ev = te[ii]
    iiev, yev, wev = ii[ev], y[ev], np.ones(int(ev.sum()), np.float32)
    covered = (mo['n_herbs'][ii, vv] > 0)
    fdm = s3.FD[ii] > 0
    subsets = {'all candidates': np.ones(len(ii), bool), 'categories covered by a herb of the formula': covered, 'fully dosed formulas': fdm}
    Ws = {nm: s3.boot_w(len(np.unique(s3.fam_id[ii[ev & m]])), BOOT, s3.SEED + 7) for nm, m in subsets.items()}
    res = {}
    for sd in SEEDS:
        es = s3.inner_es_mask(ii, tr, sd) & tr[ii]
        fit = tr[ii] & ~es
        for ln in ('lr', 'lgb'):
            for si, (sname, gs) in enumerate(R3_SETS):
                cols = np.where(np.isin(groups, gs))[0]
                nm = [names[j] for j in cols]
                t = time.time()
                m = s3.fit_model(ln, Xa[fit][:, cols], y[fit], Xa[es][:, cols], y[es], nm, s3.SEED + sd)
                sc = s3.predict(ln, m, Xa[ev][:, cols])
                for sub, mk in subsets.items():
                    mm = mk[ev]
                    res[(ln, si, sub, sd)] = s3.evaluate(sc[mm], iiev[mm], yev[mm], wev[mm], Ws[sub])
                log(f'R3 {level} seed {sd} {ln} {sname}: mf {res[(ln, si, "all candidates", sd)]["mf"]:.4f} roc {res[(ln, si, "all candidates", sd)]["roc"]:.4f} ({time.time()-t:.0f}s)')
        progress(f'R3 {level} seed {sd} done (test scored)')
    met, inc = [], []
    for (ln, si, sub, sd), r in res.items():
        met.append(dict(level=level, learner=ln, feature_set=R3_SETS[si][0], subset=sub, seed=sd, mf=r['mf'], roc=r['roc'], ap=r['ap'], n_valid_formulas=r['n_valid_formulas'], n_rows=r['n_rows'], n_pos=r['n_pos']))
    for ln in ('lr', 'lgb'):
        for sub in subsets:
            for lab, a, b in R3_CONTRASTS:
                for mm in ('mf', 'roc', 'ap'):
                    c = s3.seed_contrast([res[(ln, a, sub, sd)] for sd in SEEDS], [res[(ln, b, sub, sd)] for sd in SEEDS], mm)
                    inc.append(dict(level=level, learner=ln, subset=sub, contrast=lab, metric=mm, **c))
    tsv(pd.DataFrame(met), f'r3_{level}_metrics')
    tsv(pd.DataFrame(inc), f'r3_{level}_increments')
    tsv(pd.DataFrame(dict(feature=names, group=groups)), f'r3_{level}_features')


# ====================================================================== selftest
def selftest():
    lines = []
    say = lambda s: (lines.append(s), print(s, flush=True))
    rng = np.random.default_rng(1)
    # 1. conditional logistic regression against brute force (likelihood, gradient) and recovery of a known coefficient
    S, n, p = 7, 5, 3
    Z = rng.normal(size=(S, n, p)); valid = np.ones((S, n), bool); valid[2, 4:] = False; valid[5, 3:] = False
    y = np.zeros((S, n), bool)
    for s in range(S):
        nv = valid[s].sum(); k = 1 + s % 2
        y[s, rng.choice(nv, k, replace=False)] = True
    Z[~valid] = 0
    cl = CLogit(Z, y, valid)
    beta = rng.normal(size=p) * 0.5
    ll = 0.0
    for s in range(S):
        idx = np.where(valid[s])[0]; k = int(y[s].sum())
        den = sum(np.exp(sum(Z[s, j] @ beta for j in c)) for c in itertools.combinations(idx, k))
        ll += sum(Z[s, j] @ beta for j in np.where(y[s])[0]) - np.log(den)
    f, g = cl.fg(beta)
    assert abs(f + ll) < 1e-9, (f, ll)
    num = np.array([(cl.fg(beta + 1e-6 * e)[0] - cl.fg(beta - 1e-6 * e)[0]) / 2e-6 for e in np.eye(p)])
    assert np.allclose(num, g, atol=1e-5), (num, g)
    say('conditional logistic regression: log-likelihood equals brute-force enumeration, analytic gradient equals finite differences')
    Sg, ng = 4000, 8
    Zs = rng.normal(size=(Sg, ng, 2)); true = np.array([0.8, -0.5]); ys = np.zeros((Sg, ng), bool)
    for s in range(Sg):
        w = np.exp(Zs[s] @ true)
        ys[s, rng.choice(ng, p=w / w.sum())] = True                          # k = 1: the softmax is the exact conditional law
    bh = CLogit(Zs, ys, np.ones((Sg, ng), bool)).fit()
    assert np.abs(bh - true).max() < 0.15, bh
    say(f'conditional logistic regression recovers a simulated coefficient: {np.round(bh, 3)} vs {true}')
    # 2. IPC parsing
    assert parse_ipc('A61P 31/00, A61P 17/00') == [(31, '31/00'), (17, '17/00')] and parse_ipc('A61P') == [] and parse_ipc('A61P43/00') == [(43, '43/00')] and parse_ipc('A61P 1/4') == [(1, '1/04')]
    say('IPC parsing: two codes, bare A61P (none), missing space, one-digit subgroup')
    # 3. pair lift: additive table -> 0, interaction -> positive and symmetric, empty pair cell -> 0
    PRI = PRIOR_C
    def tab(nab, yab, na, ya, nb, yb, n0, y0):
        Ye = np.zeros((nab + na + nb + n0, 1), np.float32); H = np.zeros((nab + na + nb + n0, 2), np.float32); Qd = np.zeros((nab + na + nb + n0, 1), np.float32)
        r = 0
        for cnt, yc, ha, hb in ((nab, yab, 1, 1), (na, ya, 1, 0), (nb, yb, 0, 1), (n0, y0, 0, 0)):
            for j in range(cnt):
                Ye[r + j, 0] = j < yc; H[r + j] = (ha, hb); Qd[r + j, 0] = ha * hb
            r += cnt
        return sp.csr_matrix(Qd), Ye, sp.csr_matrix(H)
    # only a 5%, only b 7.5%, neither 3%: additive expectation on the logit scale = logit(.05) + logit(.075) - logit(.03) -> p0 = 0.1215, i.e. 49 of 400
    Qm, Ye, Hm = tab(400, 49, 400, 20, 400, 30, 400, 12)
    L0 = lift_block(Qm, Ye, Hm, np.array([0]), np.array([1]))[0][0, 0]
    Qm2, Ye2, Hm2 = tab(400, 120, 400, 20, 400, 30, 400, 12)
    L1 = lift_block(Qm2, Ye2, Hm2, np.array([0]), np.array([1]))[0][0, 0]
    Lsw = lift_block(Qm, Ye, Hm, np.array([1]), np.array([0]))[0][0, 0]
    Qe, Yee, Hme = tab(0, 0, 400, 20, 400, 30, 400, 12)
    Le = lift_block(Qe, Yee, Hme, np.array([0]), np.array([1]))[0][0, 0]
    assert abs(L0) < 0.1 and L1 > 0.5 and abs(L0 - Lsw) < 1e-6 and abs(Le) < 1e-5, (L0, L1, Lsw, Le)
    say(f'pair lift: near-additive table {L0:+.3f}, doubled both-cell rate {L1:+.3f}, symmetric in (a, b), empty both cell {Le:+.1e}')
    # 4. the literal reading (additive model fitted on the formulas containing a or b only) is saturated: three cells, three parameters
    cells = np.array([[1, 0], [0, 1], [1, 1]], float)
    A_ = np.column_stack([np.ones(3), cells])
    lo = np.log(np.array([0.1, 0.2, 0.3]) / (1 - np.array([0.1, 0.2, 0.3])))
    sol = np.linalg.solve(A_, lo)
    assert np.allclose(A_ @ sol, lo)
    say('additive logistic model on the formulas containing a or b only: 3 cells, 3 parameters, exact fit for any table (lift identically 0), hence the neither-group reference')
    # 5. with step 3's tables: labels of the evaluation side never enter the features; Keum grades; category labels; monograph-category features are label-free
    s3 = import_s3()
    ctx = r2_prepare(s3)
    spl = np.asarray(s3.spl)
    tr = spl == 'train'
    fams = np.unique(s3.fam_id[tr]); keepf = np.random.default_rng(3).choice(fams, len(fams) // 4, replace=False)
    Pm = tr & np.isin(s3.fam_id, keepf)
    Em = (spl == 'test') & np.isin(s3.fam_id, np.unique(s3.fam_id[spl == 'test'])[:300])
    g = [(10, 0.5)]
    H1, PF1 = oof_feats(ctx, Pm, Em, 0, g)
    ye, yf0 = ctx.Ye.copy(), s3.Yf.copy()                                                          # scramble the labels of the evaluation formulas
    ye[Em] = rng.random((int(Em.sum()), ye.shape[1])) < 0.1; s3.Yf[Em] = rng.random((int(Em.sum()), s3.nV)) < 0.1
    old = ctx.Ye; ctx.Ye = ye
    H2, PF2 = oof_feats(ctx, Pm, Em, 0, g)
    ctx.Ye = old; s3.Yf[:] = yf0
    assert np.array_equal(H1, H2, equal_nan=True) and np.array_equal(PF1[g[0]], PF2[g[0]]), 'evaluation labels leaked into the features'
    say('R2: single-herb rates and pair-lift features of the reference and evaluation formulas are identical when the evaluation labels are scrambled')
    pm = lineage_label(s3, 0, 1); cv = lineage_label(s3, 0, 2)
    assert (pm[tr] != cv[tr]).any() and (pm[tr] == cv[tr]).any()
    for a, want in (([0.2, 0.8], [3, 1]), ([0.5, 0.3, 0.2], [1, 2, 3]), ([0.25, 0.25, 0.5], [3, 3, 1]), ([1 / 3] * 3, [1, 1, 1])):
        assert keum_grades(np.asarray(a, np.float32).astype(float)).tolist() == want, (a, want)       # [0.2, 0.8]: z = -2 exactly, a tie, so grade 3
    off = []
    for i in np.where(s3.fd)[0]:
        a = s3.Wd[i].data.astype(float)
        z, B_, C_, Nm = s3.keum_z(i, a[0])
        if keum_grades(a)[0] != (1 if C_ == 0 else s3.grade_of(z)):
            off.append(abs(z - np.round(z)))
    assert max(off, default=0) < 1e-5, max(off)
    say(f'R1: Keum grades follow the rule on constructed shares (ties included); step 3 grade_of(keum_z), computed in float32, differs only at exact ties '
        f'({len(off)} of {int(s3.fd.sum())} fully dosed formulas, first herb)')
    cats, Dm, Yc, ntr = r3_labels(s3, 'main')
    ipc = pd.read_csv(f'{OUT}/dis_ipc.tsv', sep='\t', dtype=str, keep_default_na=False).set_index('disCd')
    ind_of, dnames = s3.G['ind_of'], s3.dis.disCd.values
    for i in rng.choice(s3.nF, 60, replace=False):
        want = {c for d in set(ind_of[s3.AF.preCd.values[i]]) for c in ipc.loc[dnames[d], 'main'].split('|') if c}
        got = {cats[j] for j in np.where(Yc[i] > 0)[0]}
        assert got == want & set(cats), i
    say(f'R3: category labels of 60 formulas equal the union of their indications\' IPC main groups (vocabulary {len(cats)} groups)')
    mo1 = r3_mono(s3, Dm)
    s3.Yf[:] = 0; ctx.Ye[:] = 0                                                                     # the monograph-category features must not read formula labels
    mo2 = r3_mono(s3, Dm)
    assert all(np.array_equal(mo1[k], mo2[k], equal_nan=True) for k in ('n_herbs', 'share_herbs', 'n_pairs', 'share_pairs', 'max_herb_share'))
    say('R3: monograph-category features are computed from the herb dictionary and the formula herb lists only')
    open(f'{OUT}/selftest.txt', 'w').write('\n'.join(lines) + '\n')
    progress(f'selftest {len(lines)} checks passed')


# ====================================================================== report: summary.md and README section 11 (numbers come from results/rules/*.tsv and the declared constants above)
BEGIN, END = '<!-- rules:begin -->', '<!-- rules:end -->'
SEC = '## 11. 해석 가능한 규칙: 군약 용량 역할, 약대, 치료 범주'
CLAIMS = [
    'R1: test에서 1순위(용량 몫 최대) 약재의 오즈비가 1보다 크고, 계통 부트스트랩 CI가 1을 제외하며, 3 시드 모두 같다.',
    'R2: 안정 쌍 특징을 더한 로지스틱 회귀의 처방별 AUC 증분이 0보다 크다(test, 시드 평균 CI가 0을 제외하고 3 시드 부호가 같다).',
    'R3a: monograph-범주 특징의 처방별 AUC 증분이 0보다 크다(주군과 소군 두 수준, 두 학습기, 같은 규칙).',
    'R3b: 그 증분이 용어 수준 증분(7절 H1, 집합 (b), 같은 학습기)보다 크다. "크다"의 판정 규칙: 범주 수준 증분 CI의 하한이 용어 수준 증분 CI의 상한보다 큼. 점추정만 크고 CI가 겹치면 "점추정만 크다", 아니면 "크지 않다"고 쓴다.']


def rd(name):
    f = f'{OUT}/{name}.tsv'
    return pd.read_csv(f, sep='\t', keep_default_na=False, na_values=['']) if os.path.exists(f) else None


def md_table(rows, heads):
    return '\n'.join(['| ' + ' | '.join(heads) + ' |', '|' + '---|' * len(heads)] + ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows])


def declare():
    """declared claims into PROGRESS.txt, once, before any test scoring"""
    f = f'{OUT}/PROGRESS.txt'
    cur = open(f).read() if os.path.exists(f) else ''
    if 'DECLARED' in cur:
        return
    for c in CLAIMS:
        progress(f'DECLARED (before test scoring) {c}')


def design_md():
    ip = rd('ipc_summary').set_index('item').n
    src = open(f'{HERE}/step3_models.py', encoding='utf-8').read()
    rq = re.search(r"^RQ_KO = '(.*)'", src, re.M).group(1)
    pct = 100.0 * ip['diseases with >= 1 A61P group code'] / ip['diseases']
    g = ', '.join(str(k) for k in GRID_K); t = ', '.join(str(x) for x in GRID_TAU)
    L = [SEC, '',
         '(이 절은 `python rules_tests.py report`가 `results/rules/*.tsv`와 코드의 선언 상수에서 쓴다. 손으로 쓴 수치는 없다. 11.1–11.5는 test를 채점하기 전에 선언하고 커밋했다. 순서는 `results/rules/PROGRESS.txt`에 시각으로 남아 있다.)', '',
         '### 11.1 질문과 공통 규칙 (test 채점 전에 확정)', '',
         f'연구 질문(7절과 같은 문장): {rq}', '',
         '지금까지는 약재 수준의 강건한 결과는 있으나 이름 붙은 규칙은 없다. 아래 세 시험은 해석할 수 있는 양의 패턴을 겨냥한다. R1: 용량 순위가 높은 약재가 처방의 적응증을 더 자주 공급하는가. R2: 약재 쌍이 단일 약재 모형 위에 정보를 더하는가. R3: 치료 범주(IPC A61P)에서 약재 사전이 처방의 범주를 얼마나 설명하는가.', '',
         f'분할은 7절의 계통 분할(`step3_models.spl`)이고 부트스트랩, 학습용 통계, 교차검증 fold를 모두 계통 단위로 묶는다. test 라벨은 어떤 선택(문턱, k, 하이퍼파라미터, 계수)에도 쓰지 않는다. 문턱과 k는 train 안에서 계통 단위 교차검증 반으로 정한다. 신뢰구간은 계통 부트스트랩 95%이다. 효과는 CI가 0(오즈비는 1)을 제외하고 부호가 모든 시드에서 같을 때만 "있다"고 쓴다. 시드는 {len(SEEDS)}개이다(R1은 부트스트랩 난수, R2는 계통 반 분할과 fold 배정, R3은 조기 종료 분할과 LightGBM 시드). 계산은 CPU만 쓴다. 약재와 적응증의 일치 수준은 7절의 L3(정확 코드, 이름, 별칭 부분문자열 규칙)이다. 코드는 `rules_tests.py`이고 `step3_models.py`는 읽기 전용으로 불러 쓴다.', '',
         '**선언한 주장(결과를 보기 전).**'] + [f'- {c}' for c in CLAIMS] + ['',
         '### 11.2 R1: 군약, 용량 순위가 높은 약재가 적응증을 공급하는가', '',
         '**모집단과 층.** 완전 용량 처방과 그 처방의 문헌 적응증 중 처방 약재 하나 이상의 monograph에 L3로 있는 것(C1 쌍)이다. 약재 용량 몫이 양수인 약재만 센다. (처방, 적응증) 쌍 하나가 한 층이고 층 안의 행은 그 처방의 약재이다. C1 쌍만 쓰는 까닭은 C2, C3 적응증은 처방의 어떤 약재도 공급하지 않아 "누가 공급하나"에 답이 없기 때문이다.', '',
         '**결과 변수와 모형.** y = 약재 h의 monograph에 적응증 e가 있음. 층마다 y = 1인 약재 수가 다르므로 정확 조건부 로지스틱 회귀(층 안에서 y = 1인 약재 집합의 정확 조건부 우도)를 쓴다. y = 1이 없거나 전부이거나 약재가 하나뿐인 층은 정보가 없어 뺀다. 공변량은 처방 안 용량 순위 더미(1 = 용량 몫 최대, 같은 몫은 같은 순위, 2, 3, 기준 범주 4 이상), log(1 + 약재 인기도; 인기도는 train 처방 중 그 약재를 가진 수), log(1 + n_mono_ind)이다. monograph가 없는 약재도 행에 넣는다(y = 0이고 n_mono_ind 공변량이 흡수한다).', '',
         f'**추정과 확인.** train과 test 각각에서 추정하고 test를 확인으로 본다. CI는 계통 부트스트랩(시드 {len(SEEDS)} × {R1_BOOT}회, 풀링)이다. 용량 순위 대신 Keum 등가 등급(`analysis.py` 용량 역할 렌즈의 규칙, 1–3등급 더미, 기준 4등급)으로 되풀이하고 한국서와 중국서를 따로 보고한다. 민감도: (i) 적응증을 L1(정확 코드)로 정의, (ii) monograph가 있는 약재만 행으로 쓴다. 모형 없는 확인: 층마다 1순위 약재가 적응증을 공급하는 비율에서 k/n(공급 약재 k개를 층 안에 무작위로 놓았을 때의 기댓값)을 뺀 초과량의 층 평균이다.', '',
         '### 11.3 R2: 약대(약재 쌍), 단일 약재를 넘는가', '',
         '**쌍 lift.** train 처방을 쌍 (a, b)에 대해 넷으로 나눈다(둘 다 / a만 / b만 / 둘 다 없음). 칸마다 적응증 e 비율의 로짓 lo(Haldane +0.5 평활)를 쓴다. 쌍 칸의 가법 기대는 lo(a만) + lo(b만) − lo(없음)이다. lift = logit((y_ab + c·p0)/(n_ab + c)) − logit(p0), p0는 가법 기대 확률이고 c = ' + f'{PRIOR_C:g}' + '(쌍이 드물면 lift가 0으로 줄어드는 관측 수)이다. 가법 모형 부분은 지시 문안과 한 가지가 다르다(11.5).', '',
         f'**안정 쌍.** (쌍, 적응증)이 train에서 쌍을 가진 처방 ≥ k개, 쌍과 적응증을 함께 가진 처방 ≥ {JMIN}개이고, train 계통을 무작위로 가른 두 반에서 lift의 부호가 같으며(전체 train에서도 같다) 두 반 모두에서 |lift| > τ일 때 안정이라 부른다. k와 τ는 격자 k ∈ {{{g}}}, τ ∈ {{{t}}}(자연로그 오즈)에서 train 계통 두 반 교차검증으로 고른다. train을 계통 단위로 두 반 A, B로 가르고, A만 참조로 삼아 안정 쌍과 단일 약재 비율(참조 안 5-fold 계통 OOF)과 로지스틱 회귀를 만든 뒤 B에서 처방별 AUC 증분(쌍 모형 − 단일 약재 모형)을 잰다. B → A도 한다. 두 방향 평균이 가장 큰 (k, τ)를 쓴다(동점이면 작은 k, 작은 τ). 시드마다 반 분할이 달라 시드마다 선택이 다를 수 있다.', '',
         '**비교.** 집합 (b)의 (처방, e) 후보에서 로지스틱 회귀 둘을 견준다. 하나는 단일 약재 비율 herb_rate_max, herb_rate_mean(7절의 약재 프로필 통계)만 쓰고, 다른 하나는 거기에 pair_lift_max(처방의 안정 쌍 중 그 적응증의 최대 lift, 안정 쌍이 없으면 0)를 더한다. train 행의 두 특징은 train 계통 5그룹 OOF로 만든다(step 3과 같은 그룹 배정). test 행은 모든 train을 참조로 한다. 증분 = 처방별 AUC 계통 평균의 차이이고 계통 부트스트랩으로 CI를 낸다.', '',
         f'**목록.** 시드 {SEEDS[0]}의 안정 쌍 중 lift > 0인 항목을 train z(lift / SE)로 정렬한 상위 20개이다. 각 항목에 train lift와 지지, test lift와 지지(쌍을 가진 test 처방 ≥ {NTEST_MIN}개일 때 방향 판정), 한국서와 중국서 train lift(각각 ≥ {NTEST_MIN}개일 때 복제 판정)를 단다. 대조로 같은 k, 공동 지지, τ를 전체 train에서만 넘고 두 반 규칙은 통과하지 못한 항목의 test 확인율을 낸다.', '',
         '### 11.4 R3: 치료 범주(IPC A61P)', '',
         f'**범주.** 질병 XML의 `disIpcCd`를 쓴다. 코드가 여럿이면(예: `A61P 31/00, A61P 17/00`) 질병은 여러 범주에 든다. 주군은 A61P 뒤 번호(A61P 1), 소군은 번호/세부 전체(A61P 1/00과 1/10은 다른 범주)이다. 관측: 질병 {int(ip["diseases"]):,}개 중 {int(ip["diseases with >= 1 A61P group code"]):,}개({pct:.1f}%)가 군 코드를 가지고 {int(ip["diseases with a bare A61P (no group)"])}개는 군 없는 "A61P"뿐이어서 범주가 없다. 주군은 {int(ip["main groups observed"])}개, 소군은 {int(ip["subgroups observed"])}개가 나타난다. 어휘는 train 처방 {MIN_CAT}개 이상에 기록된 범주이다(7절 적응증 어휘와 같은 규칙).', '',
         '**C1/C2/C3.** 처방의 문헌 범주 하나(처방 × 범주)가 C1 = 처방 약재 하나 이상의 monograph 질병이 그 범주에 속함, C2 = 처방 약재에는 없고 약재 사전의 다른 약재에는 있음, C3 = 어떤 약재에도 없음이다. 약재가 범주를 덮는지는 monograph 질병의 IPC 범주로 정하며 L3 일치를 거치지 않는다.', '',
         '**후보와 모형.** 후보 = 분석 처방 모두 × 어휘 범주이고 라벨은 처방의 문헌 적응증 중 그 범주에 속하는 것이 하나라도 있는지이다. 특징 집합 셋(수준마다): (1) 비교 대조 = 범주 빈도(train OOF)와 처방 필드(7절과 같은 열); (2) + monograph-범주 특징(처방 약재 중 monograph가 그 범주를 덮는 약재의 수와 몫, 처방 약재의 monograph 질병 중 그 범주의 수와 몫, 약재별 범주 몫의 최대); (3) + 범주 동시 출현 통계(7절의 이웃 맥락, 쌍, 효능 경로, 약재 프로필을 범주 라벨로 다시 계산한 것, train 계통 5그룹 OOF). 통계 계산은 `step3_models.label_stats_oof`를 범주 라벨 행렬로 바꿔 끼워 그대로 쓴다. 학습기는 로지스틱 회귀와 LightGBM(7절 설정), 시드 3개, test 처방별 AUC와 계통 부트스트랩이다. 후보 전체를 1차 평가로 하고, 처방 약재가 범주를 덮는 후보만(집합 (b)에 해당), 완전 용량 test 처방만(7절 H1과 같은 처방)을 2차로 낸다.', '',
         '**증분.** (2) − (1), (3) − (2), (3) − (1) 세 대비를 처방별 AUC 계통 평균, 풀링 ROC-AUC, PR-AUC로 보고한다. 용어 수준 증분은 `results/step3/h1_comparators.tsv`의 집합 (b) "monograph-derived features ... over the indic_formula comparator"(같은 학습기, 처방별 AUC)이며, 값은 보고 때 그 파일에서 읽어 `r3_term_level_reference.tsv`에 옮겨 적는다. 두 증분은 서로 다른 예측 문제(후보 집합, 처방 집합, 특징)에서 나오므로 짝 대비가 아니라 서로의 CI를 견주는 서술이다.', '',
         '### 11.5 선언한 설계와 지시 문안의 차이', '',
         '- **층.** 지시 문안은 "처방마다 자기 층"이다. 결과 변수가 적응증마다 다르므로 처방 하나를 한 층으로 하면 서로 다른 적응증의 행이 섞인다. (처방, 적응증) 쌍을 층으로 잡았다. 층은 모두 한 처방 안에 있어 처방 안 비교라는 요구는 지킨다.',
         '- **가법 모형.** 지시 문안은 "a 또는 b를 가진 train 처방에 적합한 a, b 주효과의 가법 로지스틱 모형"이다. 그 처방만으로 적합하면 칸이 셋(a만, b만, 둘 다)이고 모수가 셋(절편, a, b)이라 모형이 포화여서 lift가 항상 0이다(selftest가 확인한다). 그래서 둘 다 없는 처방을 기준 칸으로 더하고 가법 기대를 세 칸 밖(쌍 칸을 빼고)에서 만들었다.',
         f'- **IPC 포괄.** 지시 문안은 22개 주군과 포괄 100%이다. 자료의 주군은 {int(ip["main groups observed"])}개이고 포괄은 {pct:.1f}%이다(위 11.4). 있는 그대로 쓴다.',
         '- **시드.** R1은 모형이 결정적이므로 시드가 부트스트랩 난수 3개이다. 시드 판정 규칙은 7절과 같다(CI가 0을 제외하고 모든 시드에서 부호가 같음).',
         '']
    return L


def write_readme(text):
    f = f'{HERE}/results/README.md'
    s = open(f, encoding='utf-8').read()
    block = f'{BEGIN}\n{text.rstrip()}\n{END}'
    if BEGIN in s:
        a, b = s.index(BEGIN), s.index(END) + len(END)
        s = s[:a] + block + s[b:]
    else:
        s = s.rstrip('\n') + '\n\n' + block + '\n'
    open(f + '.rules.tmp', 'w', encoding='utf-8').write(s)
    os.replace(f + '.rules.tmp', f)


def vk(c, v):
    """verdict words of a seed contrast; a significant negative contrast must not read as 'effect present'"""
    return '음의 방향으로 있음(증분 < 0)' if c == 'supported' and v < 0 else VK.get(c, c)


VK = {'supported': '있음', 'not distinguishable from 0': '0과 구분 안 됨', 'CI excludes 0, sign differs across seeds': '시드 간 부호 다름'}
LNAME = {'lr': 'LogReg', 'lgb': 'LightGBM'}
F4 = lambda v: f'{v:+.4f}'
cell = lambda v, lo, hi, f=F4: f'{f(v)} [{f(lo)}, {f(hi)}]'
orc = lambda r: f'{r.odds_ratio:.3f} [{r.or_lo:.3f}, {r.or_hi:.3f}]'


def r1_verdict(r):
    if r.or_lo > 1 and r.n_seeds_ci_excl_null == r.n_seeds:
        return '있음'
    if r.or_hi < 1 and r.n_seeds_ci_excl_null == r.n_seeds:
        return '1 미만(반대 방향)'
    if r.or_lo > 1 or r.or_hi < 1:
        return 'CI는 1을 제외하나 시드 간 다름'
    return '1과 구분 안 됨'


def term_level_reference():
    h = pd.read_csv(f'{HERE}/results/step3/h1_comparators.tsv', sep='\t', keep_default_na=False)
    h = h[(h.set == 'b') & h.contrast.str.startswith('monograph-derived features') & (h.metric == 'mf')]
    out = h[['learner', 'metric', 'value', 'lo', 'hi', 'seed_values', 'claim']].copy()
    for c in ('value', 'lo', 'hi'):
        out[c] = out[c].astype(float)
    out.insert(0, 'source', 'results/step3/h1_comparators.tsv: set b, monograph-derived features over the indic_formula comparator, per-formula AUC (model A, fully dosed formulas)')
    tsv(out, 'r3_term_level_reference')
    return out.set_index('learner')


def r1_block(L, c, st, pm):
    st_ = ['| 구간 | 범위 | 처방 | 계통 | C1 쌍 | 정보 있는 층 | 전 약재가 공급 | 층당 약재(평균) | 층당 공급 약재(평균) | 1순위 약재가 하나뿐인 층 비율 |', '|---|---|---|---|---|---|---|---|---|---|']
    for r in st.itertuples():
        st_.append(f'| {r.split} | {r.scope} | {r.formulas:,} | {r.lineages:,} | {r.c1_pairs:,} | {r.informative_strata:,} | {r.all_herbs_cover:,} | {r.mean_herbs_per_stratum:.2f} | {r.mean_covering_herbs:.2f} | {r.rank1_is_unique:.3f} |')
    L += ['**모집단.** 정보 있는 층 = 공급 약재가 1개 이상이고 전부는 아니며 약재가 둘 이상인 C1 쌍.', ''] + st_ + ['']
    prim = c[c.variant == 'primary']
    for coding, title in (('rank', '용량 순위(1 = 용량 몫 최대; 기준 범주 = 순위 4 이상)'), ('grade', 'Keum 등급(기준 범주 = 4등급)')):
        d = prim[prim.coding == coding]
        L += [f'**{title}.** 오즈비 [계통 부트스트랩 95% CI]. 시드 열은 시드별 CI가 1을 제외한 개수(전체 {len(SEEDS)}).', '',
              '| 구간 | 범위 | 항 | 오즈비 | 층 | 계통 | 시드 | 판정 |', '|---|---|---|---|---|---|---|---|']
        for r in d[d.term.str.endswith('1') & ~d.term.str.startswith('log')].itertuples():
            L.append(f'| {r.split} | {r.scope} | {r.term} | {orc(r)} | {r.n_strata:,} | {r.n_lineages:,} | {r.n_seeds_ci_excl_null}/{r.n_seeds} | {r1_verdict(r)} |')
        L += ['']
        L += ['전체 항(test, 전체 범위).', '', '| 항 | 오즈비 | 시드 |', '|---|---|---|']
        for r in d[(d.split == 'test') & (d.scope == 'all')].itertuples():
            L.append(f'| {r.term} | {orc(r)} | {r.n_seeds_ci_excl_null}/{r.n_seeds} |')
        L += ['']
    sv = c[c.variant != 'primary']
    L += ['**민감도(순위 코딩, 전체 범위).**', '', '| 변형 | 구간 | 순위 1 오즈비 | 층 | 판정 |', '|---|---|---|---|---|']
    nm = {'L1': '적응증을 L1(정확 코드)로 정의', 'mono_herbs': 'monograph가 있는 약재만 행으로'}
    for r in sv[sv.term == 'rank1'].itertuples():
        L.append(f'| {nm[r.variant]} | {r.split} | {orc(r)} | {r.n_strata:,} | {r1_verdict(r)} |')
    L += ['', '**모형 없는 확인.** 층마다 1순위 약재(같은 몫은 모두)가 공급하는 비율에서 기댓값 k/n을 뺀 초과량의 층 평균.', '',
          '| 범위 | 층 | 계통 | 1순위 약재 공급 비율 | 기댓값 | 초과량 [CI] |', '|---|---|---|---|---|---|']
    for r in pm.itertuples():
        L.append(f'| {r.label} | {r.strata:,} | {r.lineages:,} | {r.obs_rank1_cover:.3f} | {r.expected:.3f} | {cell(r.excess, r.lo, r.hi)} |')
    L += ['']
    t = prim[(prim.coding == 'rank') & (prim.split == 'test') & (prim.scope == 'all') & (prim.term == 'rank1')].iloc[0]
    L += [f'**선언한 R1 주장.** test 전체 범위에서 순위 1의 오즈비는 {orc(t)}이고 시드별 CI가 1을 제외한 것은 {t.n_seeds_ci_excl_null}/{t.n_seeds}: **{r1_verdict(t)}**.', '']
    return L


def results_md():
    nmm = {'mf': '처방별 AUC', 'roc': '풀링 ROC-AUC', 'ap': '풀링 PR-AUC'}
    L = ['', '### 11.6 R1 결과: 군약, 용량 순위와 적응증 공급 (test 채점은 한 번)', '']
    c, st, pm = rd('r1_coef'), rd('r1_strata'), rd('r1_permutation')
    if c is None:
        L += ['(R1 결과 파일이 없다.)']
    else:
        L = r1_block(L, c, st, pm)
    # ------------------------------------------------------------------ R2
    L += ['### 11.7 R2 결과: 약대(약재 쌍)', '']
    inc, fin, tun, sub, top, conf = (rd(x) for x in ('r2_increment', 'r2_final_seeds', 'r2_tuning', 'r2_increment_subset', 'r2_top20_pairs', 'r2_stable_confirmation'))
    if inc is None:
        L += ['(R2 결과 파일이 없다.)']
    else:
        L += ['**train에서 고른 (k, τ)와 train 교차검증 증분.** 증분 = 쌍 모형 − 단일 약재 모형의 처방별 AUC. train 계통 두 반 교차검증의 두 방향 평균이다.', '',
              '| 시드 | k | τ | train 교차검증 증분(고른 값) | 격자 최대 | 격자 최소 | test 처방별 AUC 단일 | test 쌍 | test 증분 | 안정 쌍이 있는 test 행 | test 행 |', '|---|---|---|---|---|---|---|---|---|---|---|']
        g = tun.groupby(['seed', 'k', 'tau']).increment.mean().reset_index()
        for r in fin.itertuples():
            gg = g[g.seed == r.seed]
            ch = gg[(gg.k == r.k) & (gg.tau == r.tau)].increment.iloc[0]
            L.append(f'| {r.seed} | {r.k} | {r.tau:g} | {F4(ch)} | {F4(gg.increment.max())} | {F4(gg.increment.min())} | {r.mf_single:.4f} | {r.mf_pair:.4f} | {F4(r.increment)} | {r.test_rows_with_stable_pair:,} | {r.test_rows:,} |')
        L += ['', '**test 증분(시드 평균, 계통 부트스트랩 95% CI).**', '', '| 지표 | 증분 [CI] | 시드별 | 시드 부호 | 판정 |', '|---|---|---|---|---|']
        for r in inc.itertuples():
            L.append(f'| {nmm[r.metric]} | {cell(r.value, r.lo, r.hi)} | {r.seed_values} | {r.n_seeds_same_sign}/{r.n_seeds} | {vk(r.claim, r.value)} |')
        if sub is not None:
            L += ['', '**진단(선언한 주장 밖; test 채점 전에 코드에 넣었다).** 후보 중 안정 쌍 항목이 하나라도 있는 test 처방만으로 같은 증분을 낸다.', '', '| 지표 | 처방 수 | 증분 [CI] | 판정 |', '|---|---|---|---|']
            for r in sub.itertuples():
                L.append(f'| {nmm[r.metric]} | {r.n_formulas:,} | {cell(r.value, r.lo, r.hi)} | {vk(r.claim, r.value)} |')
        m = inc[inc.metric == 'mf'].iloc[0]
        L += ['', f'**선언한 R2 주장.** test 처방별 AUC 증분 {cell(m.value, m.lo, m.hi)}, 시드 부호 같음 {m.n_seeds_same_sign}/{m.n_seeds}: **{'주장 성립' if (m.claim == 'supported' and m.value > 0) else '주장 불성립'}**({vk(m.claim, m.value)}).', '']
        L += ['**안정 쌍의 test 확인.** 시드 0의 안정 항목(lift > 0)의 test 방향과, 두 반 규칙만 통과하지 못한 대조 항목의 test 방향.', '',
              '| 묶음 | 항목 | test 지지 있음 | test lift > 0 | 비율 | test lift 평균 |', '|---|---|---|---|---|---|']
        for r in conf.itertuples():
            L.append(f'| {r.group} | {r.entries:,} | {r.with_test_support:,} | {r.test_lift_positive:,} | {r.rate:.3f} | {r.mean_test_lift:+.3f} |')
        al = rd('r2_stable_pairs_all')
        sp_ = al[al.n_both_test >= NTEST_MIN]
        L += ['', f'test 확인의 읽는 법: 안정 항목 {len(al):,}개 중 test에 쌍을 가진 처방이 {NTEST_MIN}개 이상인 것은 {len(sp_):,}개이고, 그중 쌍과 적응증을 함께 가진 test 처방이 하나 이상인 것은 {int((sp_.n_both_e_test > 0).sum()):,}개({(sp_.n_both_e_test > 0).mean():.3f})이다. 적응증이 드물어 쌍 처방 수가 적은 test에서는 함께 가진 처방이 0이면 test lift가 음수로 크게 나온다(lift는 가법 기대 대비 로짓).']
        L += ['', f'**상위 20개 안정 쌍**(시드 {SEEDS[0]}, train z 순; test 방향은 쌍을 가진 test 처방 ≥ {NTEST_MIN}개일 때만, 한국서·중국서 복제는 각각 ≥ {NTEST_MIN}개일 때만).', '',
              '| 순위 | 약재 쌍 | 적응증 | train lift (SE) | 쌍 처방 / 함께 | test lift (쌍 처방) | test 방향 | 한국서 lift (n) | 중국서 lift (n) | 한·중 복제 |', '|---|---|---|---|---|---|---|---|---|---|']
        for k_, r in enumerate(top.itertuples(), 1):
            tdir = ('없음(지지 부족)' if not r.test_support else ('확인' if r.lift_test > 0 else '반대'))
            rep = ('판정 불가' if not r.book_support else ('예' if r.replicated_ko_zh else '아니오'))
            L.append(f'| {k_} | {r.herb_a} + {r.herb_b} | {r.indication} | {r.lift_train:+.2f} ({r.se_train:.2f}) | {r.n_both_train:.0f} / {r.n_both_e_train:.0f} | {r.lift_test:+.2f} ({r.n_both_test:.0f}) | {tdir} | {r.lift_Korean:+.2f} ({r.n_both_Korean:.0f}) | {r.lift_Chinese:+.2f} ({r.n_both_Chinese:.0f}) | {rep} |')
        L += ['']
    # ------------------------------------------------------------------ R3
    L += ['### 11.8 R3 결과: 치료 범주(IPC A61P)', '']
    ref = term_level_reference()
    lev = {'main': '주군(A61P 번호)', 'sub': '소군(A61P 번호/세부)'}
    verdicts = []
    for lv in ('main', 'sub'):
        dec, met, inc3 = rd(f'r3_{lv}_decomposition'), rd(f'r3_{lv}_metrics'), rd(f'r3_{lv}_increments')
        if dec is None or inc3 is None:
            L += [f'({lev[lv]} 결과 파일이 없다.)', '']
            continue
        L += [f'#### {lev[lv]}: 범주 {int(dec.categories.iloc[0])}개', '',
              '**C1/C2/C3.**', '', '| 범위 | 처방 | 문헌 (처방, 범주) 쌍 | C1 | C2 | C3 | C1/(C1+C2) | 양성 비율 |', '|---|---|---|---|---|---|---|---|']
        for r in dec.itertuples():
            L.append(f'| {r.scope} | {r.formulas:,} | {r.documented_pairs:,} | {r.C1:,} ({r.C1_share:.3f}) | {r.C2:,} ({r.C2_share:.3f}) | {r.C3:,} ({r.C3_share:.3f}) | {r.C1_over_C1_C2:.3f} | {r.pos_rate:.4f} |')
        L += ['', '**수준(test, 시드 평균, 처방별 AUC; 후보 전체).**', '', '| 학습기 | 특징 집합 | 처방별 AUC | 풀링 ROC-AUC | 풀링 PR-AUC |', '|---|---|---|---|---|']
        m_ = met[met.subset == 'all candidates'].groupby(['learner', 'feature_set'], sort=False)[['mf', 'roc', 'ap']].mean().reset_index()
        for r in m_.itertuples():
            L.append(f'| {LNAME[r.learner]} | {r.feature_set} | {r.mf:.4f} | {r.roc:.4f} | {r.ap:.4f} |')
        L += ['', '**증분(시드 평균, 계통 부트스트랩 95% CI; 시드 부호는 같은 시드 수 / 전체).**', '', '| 후보 | 학습기 | 대비 | 지표 | 증분 [CI] | 시드별 | 시드 부호 | 판정 |', '|---|---|---|---|---|---|---|---|']
        for r in inc3.itertuples():
            if r.metric == 'mf' or r.subset == 'all candidates':
                L.append(f'| {r.subset} | {LNAME[r.learner]} | {r.contrast} | {nmm[r.metric]} | {cell(r.value, r.lo, r.hi)} | {r.seed_values} | {r.n_seeds_same_sign}/{r.n_seeds} | {vk(r.claim, r.value)} |')
        L += ['']
        for r in inc3[(inc3.contrast == 'monograph-category over comparator') & (inc3.metric == 'mf') & (inc3.subset.isin(['all candidates', 'fully dosed formulas']))].itertuples():
            t_ = ref.loc[LNAME[r.learner]]
            big = '크다' if r.lo > t_.hi else ('점추정만 크다' if r.value > t_.value else '크지 않다')
            verdicts.append(dict(level=lv, learner=LNAME[r.learner], subset=r.subset, value=r.value, lo=r.lo, hi=r.hi, claim=r.claim, term_value=t_.value, term_lo=t_.lo, term_hi=t_.hi, larger=big))
    if verdicts:
        V = pd.DataFrame(verdicts)
        tsv(V, 'r3_verdicts')
        L += ['#### 선언한 R3 주장', '', f'R3a: monograph-범주 증분 > 0(처방별 AUC, CI가 0을 제외하고 시드 부호가 같음). R3b: 용어 수준 증분(7절 H1; 같은 학습기)보다 큼. 용어 수준 값은 `results/step3/h1_comparators.tsv`에서 읽은 것이다(집합 (b), 모델 A, 완전 용량 처방; 이 표의 "완전 용량 처방" 행이 같은 처방 집합이다).', '',
              '| 수준 | 학습기 | 후보 | 범주 수준 증분 [CI] | R3a | 용어 수준 증분 [CI] | R3b: 더 큰가 |', '|---|---|---|---|---|---|---|']
        for r in V.itertuples():
            L.append(f'| {lev[r.level]} | {r.learner} | {r.subset} | {cell(r.value, r.lo, r.hi)} | {vk(r.claim, r.value)} | {cell(r.term_value, r.term_lo, r.term_hi)} | {r.larger} |')
        L += ['']
    L += ['### 11.9 읽기', '']
    L += read_md(rd('r1_coef')[lambda d: d.variant == 'primary'] if rd('r1_coef') is not None else None, inc, ref)
    L += ['### 11.10 한계와 실패', '',
          '- R1의 결과 변수는 monograph에 적응증이 있는지이고 처방 자체의 효과가 아니다. 순위 1 약재가 적응증을 더 자주 공급한다는 것은 처방이 그 약재의 기록된 적응증과 맞춰 기록되었다는 뜻이지 약리 효과가 아니다.',
          '- 용량 몫은 한 처방 안에서 순위를 매기며, 순위 1이 여럿인 처방(같은 몫)은 모두 1로 센다. 약재 인기도와 monograph 항목 수는 공변량으로 조정했으나 그 밖의 교란(예: 군약이 흔히 주치 약재로 알려진 약재라는 사실)은 조정하지 못한다.',
          '- R2의 쌍 lift는 두 약재가 함께 있을 때의 비율이 가법 기대보다 얼마나 높은지이다. 쌍이 든 처방은 같은 계통에 몰려 있으므로(계통 반 분할로 이를 줄였으나) 안정 쌍의 대부분은 큰 계통 하나에서 오는 것일 수 있다.',
          '- R3의 범주 라벨은 IPC 치료 활성 코드이며 질병 하나에 코드가 여럿일 수 있다. 약재의 범주 덮음은 monograph 질병의 IPC 코드로 정하고 L3 이름 일치를 거치지 않는다. 용어 수준 증분과의 비교는 서로 다른 예측 문제(후보 수, 양성 비율, 처방 집합)의 서술 비교이다.',
          '- 이 절의 모든 test 값은 한 번 채점한 것이며 선언한 판정 규칙을 결과를 본 뒤 바꾸지 않았다.', '']
    return L


def read_md(prim, inc, ref):
    """one paragraph per question; every sentence is a template whose numbers come from the TSVs read above"""
    L = []
    if prim is None:
        return ['(R1 결과 파일이 없다.)', '']
    t = prim[(prim.coding == 'rank') & (prim.split == 'test') & (prim.scope == 'all') & (prim.term == 'rank1')].iloc[0]
    tk = prim[(prim.coding == 'rank') & (prim.split == 'test') & (prim.scope == 'Korean') & (prim.term == 'rank1')].iloc[0]
    tc = prim[(prim.coding == 'rank') & (prim.split == 'test') & (prim.scope == 'Chinese') & (prim.term == 'rank1')].iloc[0]
    L.append(f'**R1.** test 전체에서 순위 1 약재의 오즈비는 {orc(t)}({r1_verdict(t)}). 한국서 {orc(tk)}({r1_verdict(tk)}), 중국서 {orc(tc)}({r1_verdict(tc)}).')
    if inc is not None:
        m = inc[inc.metric == 'mf'].iloc[0]
        L.append(f'**R2.** 안정 쌍 특징의 test 처방별 AUC 증분은 {cell(m.value, m.lo, m.hi)}({vk(m.claim, m.value)}).')
    v = rd('r3_verdicts')
    if v is not None:
        for r in v[v.subset == 'all candidates'].itertuples():
            L.append(f'**R3, {("주군" if r.level == "main" else "소군")}, {r.learner}.** monograph-범주 증분 {cell(r.value, r.lo, r.hi)}({vk(r.claim, r.value)}); 용어 수준 {cell(r.term_value, r.term_lo, r.term_hi)}보다 {r.larger}.')
    return ['\n\n'.join(L), '']


def report(design=False):
    if design:
        declare()
    L = design_md() if design else design_md() + results_md()
    text = '\n'.join(L)
    open(f'{OUT}/summary.md', 'w', encoding='utf-8').write('# 해석 가능한 규칙 요약\n\n' + text.replace(SEC, '## 요약', 1) + '\n')
    write_readme(text)
    progress('report written: README section 11 ' + ('(design and declared claims only, before test scoring)' if design else '(design and results)'))



if __name__ == '__main__':
    st = STAGE
    if st == 'ipc':
        stage_ipc()
    elif st == 'r1':
        stage_r1()
    elif st == 'r2':
        stage_r2()
    elif st == 'r3':
        for lv in (sys.argv[2:] or ['main', 'sub']):
            stage_r3(lv)
    elif st == 'selftest':
        selftest()
    elif st == 'report':
        report(design='--design' in sys.argv)
    else:
        print(__doc__)
