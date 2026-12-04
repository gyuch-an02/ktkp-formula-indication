#!/usr/bin/env python3
"""KTKP README 13: one nested test, H0 (additive herb contributions) against H1 (H0 plus herb-pair terms). No network, no LLM.
stage `inputs` (stemma-ranking venv) pulls the tables from step3_models once; every other stage runs in the torch venv (GPU) and never imports step3_models.
Test labels are read only by the stages `score` and `report` (and by the stages that print a test number after the declared scoring stage)."""
import os, sys, time, json, pickle, datetime, itertools, collections
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'      # so that CUDA_VISIBLE_DEVICES means the nvidia-smi index (never 2 or 4: the vLLM servers)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f'{HERE}/results/additivity'
WORK = f'{OUT}/_work'
os.makedirs(WORK, exist_ok=True)
import numpy as np
import pandas as pd
import scipy.sparse as sp
t00 = time.time()

# declared constants (README 13)
SEEDS = [0, 1, 2]
GRID_H, GRID_M, GRID_P = [0.3, 1, 3, 10, 30, 100, 300], [0.3, 1, 3, 10, 30], [1, 3, 10, 30, 100, 300, 1000]
FILT_K, FILT_L = [2, 3, 5, 10, 20], [1, 2, 3]
B_BOOT, BOOT_SEED, MARGIN = 2000, 20261120, 0.05
N_NULL, N_PLANT, K_PLANTS, DELTA_X = 20, 5, [10, 100, 1000], [0.5, 1.0, 2.0]       # 0.5x and 2x (K = 100) only if the verdict is inconclusive
N_FULL_NULL = 3
B_, E_ = '<!-- additivity:begin -->', '<!-- additivity:end -->'


def log(*a):
    print(f'[{time.time()-t00:6.0f}s]', *a, flush=True)


def progress(msg):
    with open(f"{WORK if os.environ.get('ADD_SMOKE') else OUT}/PROGRESS.txt", 'a') as f:
        f.write(f"{datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))):%H:%M} {msg}\n")
    log('PROGRESS', msg)


def stage_inputs():
    """Every indication with >= 1 train positive (README 13.2), rebuilt from analysis.py's ind_of; monograph counts m(f,e) from the same L3 match; HERB 2.0 formulas appended as extra scoring rows."""
    sys.path.insert(0, HERE)
    os.environ.setdefault('STEP3_OUT', 'additivity/_s3')
    os.environ.setdefault('STEP3_THREADS', '8')
    import step3_models as s3
    import external_herb2 as eh
    G, AF = s3.G, s3.AF
    nH, nF = int(s3.nH), len(AF)
    spl = np.asarray(s3.spl); trm = spl == 'train'
    ind_of, ind_pos, A3d = G['ind_of'], G['ind_pos'], G['A3d']
    tc = np.zeros(len(G['dis']), np.int64)
    for p in AF.preCd[trm]:
        for d in set(ind_of[p]): tc[d] += 1
    Ed = np.flatnonzero(tc >= 1); nE = len(Ed); epos = {int(d): i for i, d in enumerate(Ed)}
    log(f'indications with >= 1 train positive: {nE} (of {len(G["dis"])} diseases); with >= 5: {(tc>=5).sum()}, >= 20: {(tc>=20).sum()}, >= 50: {(tc>=50).sum()}')
    rows = [sorted(set(map(int, s3.herbs_of[p]))) for p in AF.preCd]
    mat = lambda rows_, n: sp.csr_matrix((np.ones(sum(map(len, rows_)), np.float32), (np.repeat(np.arange(len(rows_)), [len(x) for x in rows_]), np.concatenate([np.asarray(x, np.int64) for x in rows_]))), shape=(len(rows_), n))
    Mh = mat(rows, nH)
    Y = np.zeros((nF, nE), bool)
    for i, p in enumerate(AF.preCd):
        for d in ind_of[p]:
            if d in epos: Y[i, epos[d]] = True
    B3 = sp.csr_matrix(np.asarray(A3d[[ind_pos[int(d)] for d in Ed], :, 2]).T > 0)          # herb x indication: the herb's monograph lists e (L3 match, as 7 and 8)
    C = np.asarray((Mh @ B3.astype(np.float32)).todense(), np.float32)
    # ---- HERB 2.0 (the 1,971 formulas that are not duplicated in KTKP; the mappings of external_herb2.py)
    P = eh.load('prep'); F = P['F']; F = F[F.primary].reset_index(drop=True)
    Xe, _, nhe, forme = eh.ext_inputs(F)
    nm_map, al_map = eh.disease_maps()
    Ye = np.zeros((len(F), nE), bool); n_all_pairs = n_in_E = 0
    for i, terms in enumerate(F.terms.values):
        ds = {d for t in terms for d in eh.term_diseases(t, nm_map, al_map)}
        n_all_pairs += len(ds)
        for d in ds:
            if d in epos: Ye[i, epos[d]] = True; n_in_E += 1
    Ce = np.asarray((Xe.tocsr() @ B3.astype(np.float32)).todense(), np.float32)
    S = lambda x: np.asarray(list(x), dtype=object)
    cat = lambda a, b: np.concatenate([np.asarray(a), np.asarray(b)])
    inp = dict(preCd=cat(S(AF.preCd.values), S('H2_' + F.Formula_id.astype(str))), split=cat(spl, np.full(len(F), 'ext')), fam=cat(np.asarray(s3.fam_id), -1 - np.arange(len(F))),
               book=cat(S(AF.primary_book_name.values), np.full(len(F), '', dtype=object)), form=cat(s3.FORM, forme), nh=cat(s3.NH, nhe), fd=cat(np.asarray(s3.fd), np.zeros(len(F), bool)),
               top=cat(np.asarray(s3.PT['SLOT_H'][:, 0]), -np.ones(len(F), int)), Mh=sp.vstack([Mh, Xe.tocsr()], format='csr'), Y=np.vstack([Y, Ye]), C=np.vstack([C, Ce]), B3=B3, nF_ktkp=nF,
               herb_name=S(s3.herb.name.values), dis_codes=S(s3.dis.disCd.values[Ed]), dis_name=S(s3.dis.name.values[Ed]), dis_idx=Ed, train_count=tc[Ed],
               ext_pairs_all=n_all_pairs, ext_pairs_in_E=n_in_E, ext_name=S(F['name'].values))
    pickle.dump(inp, open(f'{WORK}/inputs.pkl', 'wb'), protocol=4)
    log(f'inputs: ktkp formulas {nF} (train {trm.sum()}, test {(spl=="test").sum()}), lineages {len(np.unique(s3.fam_id))}, herbs {nH}, indications {nE}; HERB 2.0 primary formulas {len(F)}; '
        f'HERB 2.0 (formula, disease) pairs {n_all_pairs}, in the indication set {n_in_E} ({n_in_E/max(n_all_pairs,1):.3f}); train positives total {Y[trm].sum()}')




# ====================================================================== torch part (stemma-ranking venv has no torch; the cdcs venv has it and the GPU)
BAND_EDGES = [5, 10, 20, 50]                     # train-positive bands: 1-4, 5-9, 10-19, 20-49, 50+
BAND_NAMES = ['1-4', '5-9', '10-19', '20-49', '50+']
NESTED = [1, 5, 20, 50]


def load():
    d = pickle.load(open(f'{OUT}/_work/inputs.pkl', 'rb'))
    d['nF'], d['nH'] = d['Mh'].shape; d['nE'] = d['Y'].shape[1]
    Mh = d['Mh'].tocsr(); Mh.sort_indices(); d['Mh'] = Mh
    trm = d['split'] == 'train'
    d['tcnt'] = d['Y'][trm].sum(0).astype(np.int64)
    d['band'] = np.digitize(d['tcnt'], BAND_EDGES)
    d['prev'] = d['tcnt'] / trm.sum()
    d['nlin'] = int(d['fam'].max()) + 1
    keys, rows, cache = [], [], {}
    for i in range(d['nF']):
        hs = Mh.indices[Mh.indptr[i]:Mh.indptr[i + 1]]; k = len(hs)
        if k < 2: continue
        if k not in cache: cache[k] = np.triu_indices(k, 1)
        a, b = cache[k]
        keys.append(hs[a].astype(np.int64) * d['nH'] + hs[b]); rows.append(np.full(len(a), i, np.int32))
    d['pk'], d['pr'] = np.concatenate(keys), np.concatenate(rows)
    return d


class Ctx:
    """Feature matrices for one fitting-train set tr (row indices) over all rows of d. No threshold on herbs, books or sizes: every herb, book and size seen in tr has a column (L2 handles rarity); unseen ones are zero columns.
    The pair superset is every herb pair in >= 2 train formulas; a filter (k, lin) keeps pairs in >= k train formulas spanning >= lin train lineages. m(f,e) is standardised per indication with train mean and sd."""
    def __init__(self, d, tr):
        self.d, self.tr = d, np.asarray(tr)
        nF, nH = d['nF'], d['nH']; Mh = d['Mh']
        trm = np.zeros(nF, bool); trm[self.tr] = True; self.trm = trm
        cnt = np.asarray(Mh[self.tr].sum(0)).ravel()
        hk = np.flatnonzero(cnt >= 1); self.hk = hk
        pos = -np.ones(nH, int); pos[hk] = np.arange(len(hk))
        tj = np.where(d['fd'] & (d['top'] >= 0), pos[np.maximum(d['top'], 0)], -1)
        ii = np.flatnonzero(tj >= 0)
        topm = sp.csr_matrix((np.ones(len(ii), np.float32), (ii, tj[ii])), shape=(nF, len(hk)))
        pres = Mh[:, hk]
        oh = lambda v, n: sp.csr_matrix((np.ones((v >= 0).sum(), np.float32), (np.flatnonzero(v >= 0), v[v >= 0])), shape=(nF, n))
        self.books = sorted(set(d['book'][self.tr]) - {''})
        bi = {b: i for i, b in enumerate(self.books)}
        bk = np.array([bi.get(b, -1) for b in d['book']])
        self.sizes = np.unique(d['nh'][self.tr]); si = {int(s): i for i, s in enumerate(self.sizes)}
        sz = np.array([si.get(int(s), -1) for s in d['nh']])
        fdc = sp.csr_matrix(d['fd'].astype(np.float32)[:, None])
        self.npres, self.ntop = pres.shape[1], topm.shape[1]
        self.herbblk = sp.hstack([pres, topm], format='csr')
        self.metablk = sp.hstack([oh(bk, len(self.books)), oh(d['form'], 7), oh(sz, len(self.sizes)), fdc], format='csr')
        self.base = sp.hstack([self.herbblk, self.metablk], format='csr')
        self.nh_ = self.herbblk.shape[1]
        self.blk = np.r_[np.zeros(self.nh_, int), np.ones(self.metablk.shape[1], int)]
        mu = d['C'][self.tr].mean(0); sd = d['C'][self.tr].std(0)
        self.M = np.where(sd > 0, (d['C'] - mu) / np.where(sd > 0, sd, 1), 0).astype(np.float32)
        sel = trm[d['pr']]; K = d['pk'][sel]; Fm = d['fam'][d['pr'][sel]]
        uk, ck = np.unique(K, return_counts=True)
        kf = np.unique(K * d['nlin'] + Fm)
        nl = np.bincount(np.searchsorted(uk, kf // d['nlin']), minlength=len(uk))
        ok = ck >= 2; self.pkeys, self.pcnt, self.pnl = uk[ok], ck[ok], nl[ok]
        ix = np.searchsorted(self.pkeys, d['pk']); ix[ix == len(self.pkeys)] = 0
        hit = self.pkeys[ix] == d['pk']
        self.P2 = sp.csr_matrix((np.ones(hit.sum(), np.float32), (d['pr'][hit], ix[hit])), shape=(nF, len(self.pkeys)))
        log(f'ctx: train {len(self.tr)} herbs {len(hk)} books {len(self.books)} sizes {len(self.sizes)} base cols {self.base.shape[1]} pairs(k>=2) {len(self.pkeys)}')

    def filters(self):
        out, seen = [], set()
        for k in FILT_K:
            for l in FILT_L:
                idx = np.flatnonzero((self.pcnt >= k) & (self.pnl >= l))
                key = hash(idx.tobytes())
                if len(idx) and key not in seen: seen.add(key); out.append((k, l))
        return out

    def pairs_f(self, f):
        return np.flatnonzero((self.pcnt >= f[0]) & (self.pnl >= f[1]))

    def X(self, kind, f=None, P=None):
        """kind: base (meta only), h0, h0_nodose (no herb x top-dose, no dose-known column), h1 (+ pair block of filter f; P overrides the pair matrix, e.g. the shuffled one). -> matrix, block ids (0 herb, 1 meta, 2 pair)"""
        if kind == 'base': return self.metablk, np.ones(self.metablk.shape[1], int)
        if kind == 'h0': return self.base, self.blk
        if kind == 'h0_nodose':
            c = np.r_[np.arange(self.npres), self.nh_ + np.arange(self.metablk.shape[1] - 1)]
            return self.base[:, c], self.blk[c]
        P = self.P2[:, self.pairs_f(f)] if P is None else P
        return sp.hstack([self.base, P], format='csr'), np.r_[self.blk, np.full(P.shape[1], 2)]


try:
    import torch
    import torch.nn.functional as Fn
    DEV, DT = 'cuda', torch.float64
    assert torch.cuda.mem_get_info()[0] > 30e9, 'the visible GPU has under 30 GB free (a vLLM GPU?): refusing to run'
except ImportError:      # the inputs stage runs in the stemma-ranking venv
    DEV = DT = None
LAM_INT, CHUNK_ELEMS, MAX_IT, TOL = 0.01, 2e7, 1500, 1e-2


def tsp(M):
    M = M.tocsr(); M.sort_indices()
    return torch.sparse_csr_tensor(torch.from_numpy(M.indptr.astype(np.int64)).to(DEV), torch.from_numpy(M.indices.astype(np.int64)).to(DEV),
                                   torch.from_numpy(M.data.astype(np.float64)).to(DEV), size=M.shape, dtype=DT)


def tdev(a):
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64)).to(DEV)


def fit(X, XT, Y, M, blk, lam, th0=None, max_iter=MAX_IT, tol=TOL):
    """Multi-output L2 logistic regression, one ridge problem per indication column: logit = X W + b + m g, loss = sum BCE + sum_col pen |W_col|^2 + lam_int |b|^2 + lam_m |g|^2.
    lam: (3, nE) tensor of the penalties of the herb, meta and pair blocks per indication (g shares the meta penalty); blk: block id of each column of X. The columns of Y do not interact."""
    p, nE = X.shape[1], Y.shape[1]
    pe = torch.cat([lam[blk], torch.full((1, nE), LAM_INT, dtype=DT, device=DEV), lam[1:2]], 0)
    # diagonal preconditioning: optimise u with th = u * sc, sc = pe^-1/2 (intercept row left at 1), so every penalised direction has the
    # same penalty curvature; without it L-BFGS stalled at max_iter when penalties spanned 10 to 1e5 across bands (H1, H1shuf)
    sc = torch.where(pe > 0, pe.clamp_min(1e-30).rsqrt(), torch.ones_like(pe)); sc[p] = 1.0
    th = ((th0 / sc) if th0 is not None else torch.zeros(p + 2, nE, dtype=DT, device=DEV)).requires_grad_(True)
    def eval_(u_, grad):
        th_ = u_ * sc
        W, b, g = th_[:p], th_[p], th_[p + 1]
        Z = torch.sparse.mm(X, W) + b + M * g
        R = torch.sigmoid(Z) - Y
        gr = torch.empty_like(th_)
        gr[:p] = torch.sparse.mm(XT, R) + 2 * pe[:p] * W
        gr[p] = R.sum(0) + 2 * LAM_INT * b
        gr[p + 1] = (R * M).sum(0) + 2 * lam[1] * g
        return (Fn.softplus(Z) - Y * Z).sum() + (pe * th_ * th_).sum(), gr * sc
    def closure():
        with torch.no_grad():
            l, gr = eval_(th, True); th.grad = gr
        return l
    opt = torch.optim.LBFGS([th], lr=1, max_iter=max_iter, tolerance_grad=tol, tolerance_change=1e-12, history_size=20, line_search_fn='strong_wolfe')
    opt.step(closure)
    with torch.no_grad():
        mg = eval_(th, True)[1].abs().amax(0)
    if float(mg.max()) > tol:  # every fit (CV, final, replicate) reports non-convergence; the watchdog halts on this line
        log(f'NONCONV fit: max|grad| {float(mg.max()):.3g} > {tol} in {int((mg > tol).sum())} of {nE} indications (p {p})')
    del opt; torch.cuda.empty_cache()
    return (th * sc).detach(), mg


def logit(th, X, M):
    p = X.shape[1]
    return torch.sparse.mm(X, th[:p]) + th[p] + M * th[p + 1]


def col_ll(Z, Y):
    return -(Fn.softplus(Z) - Y * Z).sum(0)


def make_folds(fam_tr, seed, k=5):
    u, inv = np.unique(fam_tr, return_inverse=True)
    sz = np.bincount(inv); rng = np.random.default_rng(seed)
    load_ = np.zeros(k); fo = np.zeros(len(u), int)
    for j in rng.permutation(len(u)):
        f = int(np.argmin(load_)); fo[j] = f; load_[f] += sz[j]
    return fo[inv]


def chunks(nc, p):
    ch = int(max(64, min(nc, CHUNK_ELEMS // max(p, 1))))
    return [(a, min(a + ch, nc)) for a in range(0, nc, ch)]


def lam_of(sel_lam, cols=None):
    """(3, ncol) tensor from per-indication arrays"""
    a = np.stack(sel_lam) if cols is None else np.stack([x[cols] for x in sel_lam])
    return tdev(a)


def cv_sweep(Xs, blk, ctx, folds, d, Yl, cfgs, cols, use_m=True):
    """lineage-grouped CV on the train rows for a list of (lam_herb, lam_meta, lam_pair) shared by the indication columns `cols`; warm starts along the list.
    -> LL (ncfg x ncols held-out log-likelihood summed over train formulas), maxgrad (ncfg x ncols, worst fold)"""
    tr = ctx.tr; k = int(folds.max()) + 1; p = Xs.shape[1]; cols = np.asarray(cols)
    FS = []
    for f in range(k):
        ia, ih = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        Xa, Xh = Xs[tr[ia]], Xs[tr[ih]]
        FS.append((ia, ih, tsp(Xa), tsp(Xa.T.tocsr()), tsp(Xh)))
    blkt = torch.from_numpy(blk).to(DEV)
    LL = np.zeros((len(cfgs), len(cols))); MG = np.zeros((len(cfgs), len(cols)))
    for (c0, c1) in chunks(len(cols), p):
        cc = cols[c0:c1]; nc = len(cc)
        Y = tdev(Yl[tr][:, cc]); M = tdev(ctx.M[tr][:, cc]) if use_m else torch.zeros_like(Y)
        th = [None] * k
        for ci, (lh, lm, lp) in enumerate(cfgs):
            lam = torch.tensor([lh, lm, lp], dtype=DT, device=DEV)[:, None].expand(3, nc).contiguous()
            tot = torch.zeros(nc, dtype=DT, device=DEV); mg = torch.zeros(nc, dtype=DT, device=DEV)
            for f in range(k):
                ia, ih, Xa, XaT, Xh = FS[f]; ia_t, ih_t = torch.from_numpy(ia).to(DEV), torch.from_numpy(ih).to(DEV)
                th[f], g = fit(Xa, XaT, Y[ia_t], M[ia_t], blkt, lam, th[f]); mg = torch.maximum(mg, g)
                tot += col_ll(logit(th[f], Xh, M[ih_t]), Y[ih_t])
            LL[ci, c0:c1], MG[ci, c0:c1] = tot.cpu().numpy(), mg.cpu().numpy()
        del Y, M, th
    return LL, MG


def fit_predict(Xs, blk, ctx, folds, d, Yl, lam_np, rows_out, use_m=True, oof=True, cb=None, final=True):
    """Penalties per indication (lam_np: three arrays of length nE). OOF scores on train rows (lineage folds) and final-fit scores on rows_out. cb(th, cols) sees every final fit (pair weights).
    -> Zoof (ntr x nE float32 or None), Zout (nrows_out x nE float32 or None), max|grad| over indications"""
    tr = ctx.tr; k = int(folds.max()) + 1 if oof else 0; p = Xs.shape[1]; nE = d['nE']
    Zoof = np.zeros((len(tr), nE), np.float32) if oof else None; Zout = np.zeros((len(rows_out), nE), np.float32) if final else None
    mgs = np.zeros(nE); blkt = torch.from_numpy(blk).to(DEV)
    Xtr, Xo = tsp(Xs[tr]), tsp(Xs[rows_out]); XtrT = tsp(Xs[tr].T.tocsr())
    FS = []
    if oof:
        for f in range(k):
            ia, ih = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
            Xa = Xs[tr[ia]]; FS.append((ia, ih, tsp(Xa), tsp(Xa.T.tocsr()), tsp(Xs[tr[ih]])))
    for (c0, c1) in chunks(nE, p):
        cc = np.arange(c0, c1); nc = len(cc)
        Y = tdev(Yl[tr][:, cc]); M = tdev(ctx.M[tr][:, cc]) if use_m else torch.zeros_like(Y)
        lam = lam_of(lam_np, cc); mg = torch.zeros(nc, dtype=DT, device=DEV)
        if oof:
            Zc = torch.empty(len(tr), nc, dtype=DT, device=DEV)
            for f in range(k):
                ia, ih, Xa, XaT, Xh = FS[f]; ia_t, ih_t = torch.from_numpy(ia).to(DEV), torch.from_numpy(ih).to(DEV)
                th, g = fit(Xa, XaT, Y[ia_t], M[ia_t], blkt, lam); mg = torch.maximum(mg, g)
                Zc[ih_t] = logit(th, Xh, M[ih_t])
            Zoof[:, c0:c1] = Zc.cpu().numpy().astype(np.float32); del Zc
        if final:
            th, g = fit(Xtr, XtrT, Y, M, blkt, lam); mg = torch.maximum(mg, g)
            Mo = tdev(ctx.M[rows_out][:, cc]) if use_m else torch.zeros(len(rows_out), nc, dtype=DT, device=DEV)
            Zout[:, c0:c1] = logit(th, Xo, Mo).cpu().numpy().astype(np.float32)
            if cb is not None: cb(th, cc)
        mgs[c0:c1] = mg.cpu().numpy(); del Y, M
    return Zoof, Zout, mgs



# ====================================================================== shuffle, calibrator, selection, models
def curveball(P, groups, seed, mult=10):
    """degree-preserving randomisation of a binary csr matrix: curveball trades between rows of the same group (row sums and column sums are kept inside each group)"""
    rng = np.random.default_rng(seed)
    P = P.tocsr()
    rows = [set(P.indices[P.indptr[i]:P.indptr[i + 1]].tolist()) for i in range(P.shape[0])]
    for g in groups:
        g = np.asarray([i for i in g if rows[i]])
        if len(g) < 2: continue
        pr = rng.integers(len(g), size=(mult * len(g), 2))
        for a_, b_ in pr:
            if a_ == b_: continue
            i, j = g[a_], g[b_]
            a, b = rows[i], rows[j]
            ab, ba = a - b, b - a
            if not ab or not ba: continue
            pool = list(ab | ba); rng.shuffle(pool); n = len(ab); both = a & b
            rows[i], rows[j] = both | set(pool[:n]), both | set(pool[n:])
    r = np.repeat(np.arange(P.shape[0]), [len(x) for x in rows])
    c = np.concatenate([np.fromiter(x, np.int64, len(x)) for x in rows]) if len(r) else np.zeros(0, np.int64)
    return sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=P.shape)


def ns_basis(z, kn):
    """natural cubic spline basis without the constant (Hastie et al.): z and K-2 nonlinear terms; linear beyond the outer knots"""
    K = len(kn)
    dk = lambda k: (torch.clamp(z - kn[k], min=0) ** 3 - torch.clamp(z - kn[K - 1], min=0) ** 3) / (kn[K - 1] - kn[k])
    return [z] + [dk(k) - dk(K - 2) for k in range(K - 2)]


KN_Q = {3: [0.50, 0.90, 0.99], 4: [0.50, 0.80, 0.95, 0.99], 5: [0.50, 0.70, 0.85, 0.95, 0.99], 6: [0.40, 0.60, 0.80, 0.90, 0.96, 0.99]}
CAL_BINS, CAL_KNOTS = [1, 3, 5], [3, 4, 5, 6]
CAL_RIDGE = 1.0


def cal_bins(prev, nb):
    """equal-count bins of indications by train prevalence (ties broken by index)"""
    rk = np.empty(len(prev), int); rk[np.lexsort((np.arange(len(prev)), prev))] = np.arange(len(prev))
    return (rk * nb // len(prev)).astype(int)


class Calib:
    """generic non-additivity stage: per prevalence bin of e, logistic regression of y on a natural spline of the score, log formula size and score x size; fitted on out-of-fold train scores
    (all positive cells, negative cells subsampled with weights 1/q when there are more than `cap` of them)"""
    def __init__(self, Z, Y, nh, prev, nb, nk, cap=15_000_000, max_iter=200):
        self.bin, self.nk = cal_bins(prev, nb), nk
        ls = torch.log(torch.from_numpy(nh.astype(np.float64)).to(DEV))
        g = torch.Generator(DEV); g.manual_seed(0)
        self.par = []
        for b in range(nb):
            cols = np.flatnonzero(self.bin == b)
            z = tdev(Z[:, cols]).reshape(-1); y = tdev(Y[:, cols]).reshape(-1)
            sz = ls[:, None].expand(-1, len(cols)).reshape(-1)
            kn = torch.quantile(z[torch.randperm(len(z), device=DEV, generator=g)[:4_000_000]], torch.tensor(KN_Q[nk], dtype=DT, device=DEV))
            nneg = float((y == 0).sum()); q = min(1.0, cap / max(nneg, 1.0))
            keep = (y > 0) | (torch.rand(len(z), device=DEV, generator=g) < q)
            wt = torch.where(y[keep] > 0, torch.ones((), dtype=DT, device=DEV), torch.full((), 1 / q, dtype=DT, device=DEV))
            z, y, sz = z[keep], y[keep], sz[keep]
            F = torch.stack(ns_basis(z, kn) + [sz, z * sz], 1)
            mu, sd = F.mean(0), F.std(0) + 1e-9
            F = (F - mu) / sd
            w = torch.zeros(F.shape[1] + 1, dtype=DT, device=DEV, requires_grad=True)
            opt = torch.optim.LBFGS([w], lr=1, max_iter=max_iter, tolerance_grad=1e-6, tolerance_change=1e-12, line_search_fn='strong_wolfe')
            def cl():
                opt.zero_grad()
                t = F @ w[1:] + w[0]
                l = (wt * (Fn.softplus(t) - y * t)).sum() + CAL_RIDGE * (w[1:] ** 2).sum()
                l.backward(); return l
            opt.step(cl)
            self.par.append((cols, kn, mu, sd, w.detach())); del F, z, y, sz
            torch.cuda.empty_cache()

    def apply(self, Z, nh):
        """Z (n x nE numpy) -> calibrated logits (numpy float32)"""
        out = np.zeros(Z.shape, np.float32)
        ls = torch.log(torch.from_numpy(nh.astype(np.float64)).to(DEV))
        for cols, kn, mu, sd, w in self.par:
            z = tdev(Z[:, cols]); sz = ls[:, None].expand_as(z)
            F = torch.stack([f.reshape(-1) for f in ns_basis(z, kn)] + [sz.reshape(-1), (z * sz).reshape(-1)], 1)
            out[:, cols] = (((F - mu) / sd) @ w[1:] + w[0]).reshape(z.shape).cpu().numpy().astype(np.float32)
        return out


def cal_select(Zoof, Ytr, nh_tr, folds, prev):
    """knots (3-6) and prevalence bins (1, 3, 5) of the calibrator by lineage-grouped CV on the out-of-fold train scores of H0"""
    res = []
    for nb in CAL_BINS:
        for nk in CAL_KNOTS:
            tot = 0.0
            for f in range(int(folds.max()) + 1):
                a, h = folds != f, folds == f
                cal = Calib(Zoof[a], Ytr[a], nh_tr[a], prev, nb, nk, cap=6_000_000, max_iter=100)
                Zc = cal.apply(Zoof[h], nh_tr[h])
                tot += float(col_ll(tdev(Zc), tdev(Ytr[h])).sum())
            res.append((nb, nk, tot)); log(f'  calibrator bins {nb} knots {nk}: held-out LL {tot:.1f}')
    best = max(res, key=lambda r: r[2])
    return best[0], best[1], res


# ---- penalty selection: grid per train-frequency band, bracketed by extension (README 13.3)
LADDER = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000, 1e4, 3e4, 1e5]


def nb_(v, s):
    i = LADDER.index(v) + s
    return LADDER[i] if 0 <= i < len(LADDER) else None


def grid_select(evalf, axes_vals, extend=True, tag=''):
    """evalf(list of cfg tuples) -> (LL ncfg x ncol, maxgrad). Returns best cfg (summed held-out LL over the band's columns), table cfg -> (LL per column, maxgrad per column).
    If the best cfg lies on an edge of the evaluated range of an axis, the ladder neighbour is added (all values of the other axes) and the band is re-evaluated, until the optimum is interior."""
    ev = {}
    def run(cfgs):
        cfgs = [c for c in cfgs if c not in ev]
        if not cfgs: return
        LL, MG = evalf(cfgs)
        for c, l, g in zip(cfgs, LL, MG): ev[c] = (l, g)
    run(sorted(itertools.product(*axes_vals), key=lambda c: c[::-1]))
    while True:
        tot = {c: v[0].sum() for c, v in ev.items()}
        best = max(tot, key=tot.get)
        if not extend or os.environ.get('ADD_SMOKE'): return best, ev
        add = []
        for a in range(len(axes_vals)):
            vals = sorted({c[a] for c in ev})
            for edge, s in ((vals[0], -1), (vals[-1], 1)):
                if best[a] == edge and nb_(edge, s) is not None:
                    nv = nb_(edge, s)
                    for oth in itertools.product(*[sorted({c[j] for c in ev}) if j != a else [nv] for j in range(len(axes_vals))]): add.append(oth)
        if not add: return best, ev
        log(f'  {tag}: optimum {best} on an edge; adding {sorted(set(add))[:6]}')
        run(sorted(set(add), key=lambda c: c[::-1]))


def ladder_around(v, w=1):
    i = LADDER.index(v); return [LADDER[j] for j in range(max(0, i - w), min(len(LADDER), i + w + 1))]


class Sel(dict):
    """selected settings: lh, lm, lp, slp (arrays over the 5 bands), f (pair filter), plus tables for the TSV"""


def X_h1(ctx, f, P=None):
    return ctx.X('h1', f, P=P)


def sweep_h0(ctx, d, Yl, folds, b, axes=None, extend=True):
    cols = np.flatnonzero(d['band'] == b); X0, b0 = ctx.X('h0')
    ax = axes or [GRID_H, GRID_M]
    f = lambda cfgs: cv_sweep(X0, b0, ctx, folds, d, Yl, [(lh, lm, 0.0) for lh, lm in cfgs], cols)
    return grid_select(f, ax, extend, tag=f'H0 band {BAND_NAMES[b]}')


def sweep_pair(ctx, d, Yl, folds, b, lh, lm, f, P=None, axes=None, extend=True, tag='H1'):
    cols = np.flatnonzero(d['band'] == b); Xs, blk = ctx.X('h1', f, P=P)
    ev = lambda cfgs: cv_sweep(Xs, blk, ctx, folds, d, Yl, [(lh, lm, lp) for lp, in cfgs], cols)
    return grid_select(ev, axes or [GRID_P], extend, tag=f'{tag} band {BAND_NAMES[b]}')


def select_full(ctx, d, Yl, folds, groups_shuf, seed):
    """real-data selection (train only): H0 per band, the pair filter on the >= 20 bands, lam_pair per band for H1 and the shuffled control"""
    S = Sel(lh=np.zeros(5), lm=np.zeros(5), lp=np.zeros(5), slp=np.zeros(5), tabs=[])
    for b in range(5):
        best, ev = sweep_h0(ctx, d, Yl, folds, b); S['lh'][b], S['lm'][b] = best
        S['tabs'] += [dict(model='H0', band=BAND_NAMES[b], k=np.nan, lin=np.nan, lam_herb=c[0], lam_meta=c[1], lam_pair=np.nan, cv_LL=float(v[0].sum()), max_grad=float(v[1].max()), n_ind=len(v[0])) for c, v in ev.items()]
        log(f'H0 band {BAND_NAMES[b]}: lam_herb {best[0]} lam_meta {best[1]}  (indications {(d["band"]==b).sum()})')
    # pair filter on the >= 20 bands
    flt = ctx.filters(); fr = []
    for f in flt:
        tot = 0.0
        for b in (3, 4):
            best, ev = sweep_pair(ctx, d, Yl, folds, b, S['lh'][b], S['lm'][b], f, tag=f'filter {f}')
            tot += ev[best][0].sum()
            S['tabs'] += [dict(model='H1 filter', band=BAND_NAMES[b], k=f[0], lin=f[1], lam_herb=S['lh'][b], lam_meta=S['lm'][b], lam_pair=c[0], cv_LL=float(v[0].sum()), max_grad=float(v[1].max()), n_ind=len(v[0])) for c, v in ev.items()]
        fr.append((f, tot, len(ctx.pairs_f(f)))); log(f'pair filter k>={f[0]}, lineages>={f[1]}: pairs {len(ctx.pairs_f(f))}, held-out LL (>= 20 bands, best lam_pair per band) {tot:.1f}')
    S['f'] = max(fr, key=lambda r: r[1])[0]; S['filters'] = fr
    log(f'chosen pair filter {S["f"]}')
    for b in range(5):
        best, ev = sweep_pair(ctx, d, Yl, folds, b, S['lh'][b], S['lm'][b], S['f']); S['lp'][b] = best[0]
        S['tabs'] += [dict(model='H1', band=BAND_NAMES[b], k=S['f'][0], lin=S['f'][1], lam_herb=S['lh'][b], lam_meta=S['lm'][b], lam_pair=c[0], cv_LL=float(v[0].sum()), max_grad=float(v[1].max()), n_ind=len(v[0])) for c, v in ev.items()]
    P = curveball(ctx.P2[:, ctx.pairs_f(S['f'])], groups_shuf, seed * 1000 + 7)
    for b in range(5):
        best, ev = sweep_pair(ctx, d, Yl, folds, b, S['lh'][b], S['lm'][b], S['f'], P=P, tag='H1shuf'); S['slp'][b] = best[0]
        S['tabs'] += [dict(model='H1shuf', band=BAND_NAMES[b], k=S['f'][0], lin=S['f'][1], lam_herb=S['lh'][b], lam_meta=S['lm'][b], lam_pair=c[0], cv_LL=float(v[0].sum()), max_grad=float(v[1].max()), n_ind=len(v[0])) for c, v in ev.items()]
    log(f'lam_pair per band H1 {S["lp"]} shuffled {S["slp"]}')
    return S, P


def select_near(ctx, d, Yl, folds, S0, P):
    """replicates: re-select within one ladder step of the real-data choice for the >= 20 bands; the other bands keep the real-data penalties; the pair filter stays"""
    S = Sel(lh=S0['lh'].copy(), lm=S0['lm'].copy(), lp=S0['lp'].copy(), slp=S0['slp'].copy(), f=S0['f'], tabs=[])
    for b in (3, 4):
        best, _ = sweep_h0(ctx, d, Yl, folds, b, axes=[ladder_around(S0['lh'][b]), ladder_around(S0['lm'][b])], extend=False); S['lh'][b], S['lm'][b] = best
        best, _ = sweep_pair(ctx, d, Yl, folds, b, S['lh'][b], S['lm'][b], S['f'], axes=[ladder_around(S0['lp'][b])], extend=False); S['lp'][b] = best[0]
        best, _ = sweep_pair(ctx, d, Yl, folds, b, S['lh'][b], S['lm'][b], S['f'], P=P, axes=[ladder_around(S0['slp'][b])], extend=False, tag='H1shuf'); S['slp'][b] = best[0]
    return S


def run_eval(ctx, d, Yl, folds, S, P, rows_out, cal=None, extra=True, cb=None, want_p=False, tag=''):
    """final models at the selected penalties: OOF scores on train rows (lineage folds), scores on rows_out, calibrators. Returns dict with raw Z, calibrated Zc, per-indication OOF LL, calibrator choice."""
    band, tr = d['band'], ctx.tr; nE = d['nE']; Zero = np.zeros(nE)
    lamh, lamm, lamp, lams = S['lh'][band], S['lm'][band], S['lp'][band], S['slp'][band]
    R = dict(Z={}, Zc={}, oof_ll={}, mg={}, cal=None)
    Ytr = Yl[tr]; nh_tr = d['nh'][tr]
    def one(name, Xs, blk, lam, use_m=True, oof=True, calibrate=True, cbk=None):
        t0 = time.time()
        Zo, Zt, mg = fit_predict(Xs, blk, ctx, folds, d, Yl, lam, rows_out, use_m=use_m, oof=oof, cb=cbk)
        R['Z'][name], R['mg'][name] = Zt, mg
        if oof: R['oof_ll'][name] = -(np.logaddexp(0, Zo.astype(np.float64)) - Ytr * Zo).sum(0)
        if oof and calibrate:
            if R['cal'] is None:
                nb, nk, cr = cal_select(Zo, Ytr, nh_tr, folds, d['prev']) if cal is None else (cal[0], cal[1], [])
                R['cal'] = (nb, nk); R['cal_tab'] = cr; log(f'  calibrator: bins {nb} knots {nk}')
            c = Calib(Zo, Ytr, nh_tr, d['prev'], *R['cal'])
            R['Zc'][name] = c.apply(Zt, d['nh'][rows_out])
            if want_p and name == 'h0': R['p_oof'] = 1 / (1 + np.exp(-c.apply(Zo, nh_tr).astype(np.float64)))
        log(f'  {tag} model {name}: {time.time()-t0:.0f}s, max|grad| {mg.max():.3g}, indications above tol {(mg > TOL).sum()}')
    Xh, bh = ctx.X('h0'); Xb, bb = ctx.X('base')
    one('h0', Xh, bh, [lamh, lamm, Zero])
    one('h1', *X_h1(ctx, S['f']), [lamh, lamm, lamp], cbk=cb)
    one('shuf', *X_h1(ctx, S['f'], P=P), [lamh, lamm, lams])
    one('base', Xb, bb, [Zero, lamm, Zero], use_m=False, oof=extra, calibrate=False)
    if extra:
        one('bm', Xb, bb, [Zero, lamm, Zero], use_m=True, oof=False, calibrate=False)
        one('nodose', *ctx.X('h0_nodose'), [lamh, lamm, Zero])
        one('nomono', Xh, bh, [lamh, lamm, Zero], use_m=False)
    return R


# ====================================================================== helpers: lineage bootstrap, per-formula metrics, replicates
class Agg:
    """lineage bootstrap over the scoring formulas: one resampling matrix shared by every statistic, so contrasts and ratios use the same resamples"""
    def __init__(self, lin, B=B_BOOT, seed=BOOT_SEED):
        u, self.inv = np.unique(lin, return_inverse=True); self.nl = len(u)
        idx = np.random.default_rng(seed).integers(self.nl, size=(B, self.nl))
        self.c = np.stack([np.bincount(i, minlength=self.nl) for i in idx]).astype(np.float64)

    def sums(self, x):
        return np.bincount(self.inv, weights=np.asarray(x, np.float64), minlength=self.nl)

    def draws(self, x, w=None):
        w = np.ones(len(x)) if w is None else np.asarray(w, np.float64)
        return (self.c @ self.sums(np.asarray(x, np.float64) * w)) / (self.c @ self.sums(w))

    def point(self, x, w=None):
        w = np.ones(len(x)) if w is None else np.asarray(w, np.float64)
        return float((np.asarray(x, np.float64) * w).sum() / w.sum())


def cint(dr, level=95):
    a = (100 - level) / 2
    return float(np.percentile(dr, a)), float(np.percentile(dr, 100 - a))


def ll_rows(Z, Y):
    Z = Z.astype(np.float64)
    return -(np.logaddexp(0, Z) - Y * Z).sum(1)


def auc_ap(Z, Y, pos=None):
    """per-formula AUC and AP over the E_fit columns. pos: positives to use (default Y); other positives are dropped from the pool."""
    from scipy.stats import rankdata
    pos = Y > 0 if pos is None else pos
    neg = Y == 0
    pool = pos | neg
    Zm = np.where(pool, Z.astype(np.float64), -np.inf)
    rk = rankdata(Zm, axis=1) - (~pool).sum(1, keepdims=True)
    npos, nneg = pos.sum(1), neg.sum(1)
    ok = (npos > 0) & (nneg > 0)
    auc = np.where(ok, ((rk * pos).sum(1) - npos * (npos + 1) / 2) / np.maximum(npos * nneg, 1), np.nan)
    o = np.argsort(-Zm, axis=1, kind='stable')
    ys = np.take_along_axis(pos.astype(np.float64), o, 1)
    pl = np.take_along_axis(pool.astype(np.float64), o, 1)
    cum = np.cumsum(ys, 1); rank = np.cumsum(pl, 1)
    ap = np.where(ok, (cum / np.maximum(rank, 1) * ys).sum(1) / np.maximum(npos, 1), np.nan)
    return auc, ap, ok


def max_jaccard(d, tr, te):
    Mt = (d['Mh'][te] > 0).astype(np.float32); Mr = (d['Mh'][tr] > 0).astype(np.float32)
    inter = (Mt @ Mr.T).tocsr()
    nt, nr = np.asarray(Mt.sum(1)).ravel(), np.asarray(Mr.sum(1)).ravel()
    out = np.zeros(len(te))
    for i in range(len(te)):
        a, b = inter.indptr[i], inter.indptr[i + 1]
        if b > a:
            j = inter.indices[a:b]; x = inter.data[a:b]
            out[i] = (x / (nt[i] + nr[j] - x)).max()
    return out



def save_w(obj, name):
    with open(f'{WORK}/{name}.tmp', 'wb') as f: pickle.dump(obj, f, protocol=4)
    os.replace(f'{WORK}/{name}.tmp', f'{WORK}/{name}')


def load_w(name):
    with open(f'{WORK}/{name}', 'rb') as f: return pickle.load(f)


# ====================================================================== stages that need the GPU (train labels only until `score`)
SMOKE = int(os.environ.get('ADD_SMOKE', '0'))            # development: every SMOKE-th indication and one-value grids; never used for results
if SMOKE:
    GRID_H, GRID_M, GRID_P, FILT_K, FILT_L = [3], [3], [30], [5, 10], [1]
    WORK = f'{OUT}/_smoke'; os.makedirs(WORK, exist_ok=True)


def subcols(d, keep):
    for k in ('Y', 'C'): d[k] = d[k][:, keep]
    for k in ('tcnt', 'band', 'prev', 'dis_codes', 'dis_name', 'dis_idx', 'train_count'): d[k] = d[k][keep]
    d['B3'] = d['B3'][:, keep]; d['nE'] = len(keep)
    return d


def sub_smoke(d):
    if not SMOKE: return d
    return subcols(d, np.arange(0, d['nE'], SMOKE))


def setup():
    d = sub_smoke(load()); sp_ = d['split']
    return d, np.flatnonzero(sp_ == 'train'), np.flatnonzero(sp_ == 'test'), np.flatnonzero(sp_ == 'ext')


def train_only(d, tr):
    Y = np.zeros_like(d['Y']); Y[tr] = d['Y'][tr]; return Y


def v_collector(ctx, store, keep=2000):
    """keeps the `keep` largest |v| (pair index in the selected filter, indication, v) of every chunk of the final H1 fit"""
    off = ctx.base.shape[1]
    def cb(th, cc):
        v = th[off:th.shape[0] - 2]
        if v.shape[0] == 0: return
        n = min(keep, v.numel()); a = torch.topk(v.abs().reshape(-1), n).indices
        j, e = a // v.shape[1], a % v.shape[1]
        store.append((j.cpu().numpy(), cc[e.cpu().numpy()], v.reshape(-1)[a].cpu().numpy().astype(np.float32)))
    return cb


def v_rank_collector(ctx, terms):
    """exact rank of the planted (pair, indication) terms by |v| among all (pair, indication) cells of the final H1 fit: the sorted |v| of every chunk and the planted |v| are kept"""
    off = ctx.base.shape[1]; sorted_, vals = [], np.full(len(terms), np.nan)
    tj = np.array([t[0] for t in terms]); te_ = np.array([t[1] for t in terms])
    def cb(th, cc):
        v = th[off:th.shape[0] - 2]
        if v.shape[0] == 0: return
        sorted_.append(v.abs().reshape(-1).sort().values.cpu().numpy().astype(np.float32))
        m = np.flatnonzero(np.isin(te_, cc))
        if len(m): vals[m] = v.abs()[torch.from_numpy(tj[m]).to(DEV), torch.from_numpy(np.searchsorted(cc, te_[m])).to(DEV)].cpu().numpy()
    def ranks():
        return np.array([1 + sum(len(s) - np.searchsorted(s, x, side='right') for s in sorted_) for x in vals]), sum(len(s) for s in sorted_)
    return cb, ranks


def stage_real(seed, ystar=None, name=None):
    seed = int(seed); d, tr, te, ext = setup(); ctx = Ctx(d, tr); folds = make_folds(d['fam'][tr], seed)
    Yl = train_only(d, tr) if ystar is None else ystar
    nm = name or f'real_s{seed}'; sf = f'{nm}_sel.pkl'
    if os.path.exists(f'{WORK}/{sf}'): S, P = load_w(sf)
    else:
        t0 = time.time(); S, P = select_full(ctx, d, Yl, folds, [tr, np.r_[te, ext]], seed); S['sel_seconds'] = time.time() - t0; save_w((S, P), sf)
        progress(f'{nm}: selection done in {S["sel_seconds"]/60:.0f} min (train only): lam_herb {S["lh"].tolist()} lam_meta {S["lm"].tolist()} filter {S["f"]} lam_pair {S["lp"].tolist()} shuffled {S["slp"].tolist()}')
    store = []; rows_out = np.r_[te, ext]
    R = run_eval(ctx, d, Yl, folds, S, P, rows_out, cb=v_collector(ctx, store), want_p=(seed == 0 and ystar is None), tag=nm)
    R.update(S=S, tr=tr, te=te, ext=ext, topv=store, seed=seed)
    R['dref'] = float((R['oof_ll']['h0'].sum() - R['oof_ll']['base'].sum()) / len(tr))
    if 'p_oof' in R: np.save(f'{WORK}/p_oof_s{seed}.npy', R.pop('p_oof').astype(np.float32))
    save_w(R, f'{nm}.pkl')
    progress(f'{nm} done (train labels only; scoring rows not evaluated): D_ref (OOF LL(H0) - LL(base) per train formula) {R["dref"]:.4f}; calibrator bins {R["cal"][0]} knots {R["cal"][1]}')
    return R


def stage_halves():
    import copy
    d, tr, te, ext = setup(); R0 = load_w('real_s0.pkl'); S, P = load_w('real_s0_sel.pkl'); ctx = Ctx(d, tr); Yl = train_only(d, tr)
    u = np.unique(d['fam'][tr]); perm = np.random.default_rng(7).permutation(u); half = set(perm[:len(u) // 2].tolist())
    ing = np.array([f in half for f in d['fam'][tr]])
    jj = np.concatenate([t[0] for t in R0['topv']]); ee = np.concatenate([t[1] for t in R0['topv']]); vv = np.concatenate([t[2] for t in R0['topv']])
    out = {}
    for hi, sel in enumerate((tr[ing], tr[~ing])):
        c2 = copy.copy(ctx); c2.tr = sel; got = np.full(len(jj), np.nan, np.float32); off = ctx.base.shape[1]
        def cb(th, cc, got=got):
            m = np.isin(ee, cc)
            if m.any(): got[m] = th[off + torch.from_numpy(jj[m]).to(DEV), torch.from_numpy(np.searchsorted(cc, ee[m])).to(DEV)].cpu().numpy()
        lam = lambda b_: [S['lh'][d['band']], S['lm'][d['band']], S['lp'][d['band']]]
        Xs, blk = ctx.X('h1', S['f'])
        fit_predict(Xs, blk, c2, None, d, Yl, lam(0), te[:1], oof=False, cb=cb)
        out[hi] = got
    save_w(dict(j=jj, e=ee, v=vv, v1=out[0], v2=out[1], n1=int(ing.sum()), n2=int((~ing).sum())), 'halves.pkl')
    progress('halves done (H1 at the seed-0 penalties on two random halves of the train lineages)')


def synth(d, tr, te, R0, rng):
    """semi-synthetic labels: y* ~ Bernoulli(p) with p the calibrated H0+ probability (out-of-fold on train rows, fitted-model on test rows)"""
    p = np.zeros((d['nF'], d['nE']), np.float32)
    p[tr] = np.load(f'{WORK}/p_oof_s0.npy'); p[te] = 1 / (1 + np.exp(-R0['Zc']['h0'][:len(te)].astype(np.float64)))
    return p


def stage_null(r, full=False):
    r = int(r); d, tr, te, ext = setup(); R0 = load_w('real_s0.pkl'); S0, P0 = load_w('real_s0_sel.pkl')
    p = np.clip(synth(d, tr, te, R0, None), 1e-9, 1 - 1e-9)
    rng = np.random.default_rng(1000 + r); rows = np.r_[tr, te]
    Yl = np.zeros_like(d['Y']); Yl[rows] = rng.random((len(rows), d['nE'])) < p[rows]
    if full:
        R = stage_real(100 + r, ystar=Yl, name=f'fullnull_{r}'); ll = vec_ll(R, Yl[te], d)
        save_w(dict(kind='fullnull', rep=r, ll=ll, S={k: R['S'][k] for k in ('lh', 'lm', 'lp', 'slp', 'f')}), f'fullnull_ll_{r}.pkl')
        progress(f'full-selection null {r} done: Delta {np.mean(ll["h1c"][0] - ll["h0c"][0]):+.5f}'); return
    ctx = Ctx(d, tr); folds = make_folds(d['fam'][tr], 100 + r)
    P = curveball(ctx.P2[:, ctx.pairs_f(S0['f'])], [tr, np.r_[te, ext]], (100 + r) * 1000 + 7)
    S = select_near(ctx, d, Yl, folds, S0, P)
    R = run_eval(ctx, d, Yl, folds, S, P, te, cal=R0['cal'], extra=False, tag=f'null {r}')
    out = dict(kind='null', rep=r, ll=vec_ll(R, Yl[te], d), S={k: S[k] for k in ('lh', 'lm', 'lp', 'slp', 'f')})
    save_w(out, f'null_{r}.pkl'); f = out['ll']
    progress(f'null {r} done (synthetic labels): Delta {np.mean(f["h1c"][0] - f["h0c"][0]):+.5f}; H1+ - H1shuf+ {np.mean(f["h1c"][0] - f["shufc"][0]):+.5f}')


def vec_ll(R, Yte, d):
    """per-formula log-likelihood on the nested indication sets (rows 0..3 = tcnt >= 1, 5, 20, 50)"""
    out = {}
    n_ = len(Yte)
    for n in ('h0c', 'h1c', 'shufc'): out[n] = np.stack([ll_rows(R['Zc'][n[:-1]][:n_][:, d['tcnt'] >= t], Yte[:, d['tcnt'] >= t]) for t in NESTED]).astype(np.float32)
    out['base'] = np.stack([ll_rows(R['Z']['base'][:n_][:, d['tcnt'] >= t], Yte[:, d['tcnt'] >= t]) for t in NESTED]).astype(np.float32)
    return out


def oracle_delta(p0, cnt, rows, cols, delta):
    lg = np.log(p0[np.ix_(rows, cols)] / (1 - p0[np.ix_(rows, cols)])) + delta * cnt[np.ix_(rows, cols)]
    p1 = 1 / (1 + np.exp(-lg)); q = p0[np.ix_(rows, cols)]
    kl = p1 * (np.log(p1) - np.log(q)) + (1 - p1) * (np.log(1 - p1) - np.log(1 - q))
    return float(kl.sum(1).mean())


def draw_terms(d, ctx, S0, K, rng):
    """K (pair, indication) terms: pairs of the selected filter, indications with >= 20 train positives in the middle tertile of train prevalence"""
    pidx = ctx.pairs_f(S0['f']); el = np.flatnonzero(d['tcnt'] >= 20)
    srt = el[np.argsort(d['prev'][el], kind='stable')]; mid = srt[len(srt) // 3: 2 * len(srt) // 3]
    terms = set()
    while len(terms) < K: terms.add((int(rng.integers(len(pidx))), int(rng.choice(mid))))
    terms = sorted(terms); P2c = ctx.P2[:, pidx].tocsc()
    cnt = np.zeros((d['nF'], d['nE']), np.float32)
    for j, e in terms: cnt[P2c.indices[P2c.indptr[j]:P2c.indptr[j + 1]], e] += 1
    return terms, cnt


def solve_delta(p0, cnt, te, terms, target):
    cols = np.unique([e for _, e in terms]); lo, hi = 0.0, 40.0
    for _ in range(50):
        mdl = (lo + hi) / 2
        if oracle_delta(p0, cnt, te, cols, mdl) < target: lo = mdl
        else: hi = mdl
    return (lo + hi) / 2, oracle_delta(p0, cnt, te, cols, (lo + hi) / 2)


def stage_plant(kp, x, r):
    kp, x, r = int(kp), int(x), int(r); K = K_PLANTS[kp]; mult = DELTA_X[x]
    d, tr, te, ext = setup(); R0 = load_w('real_s0.pkl'); S0, P0 = load_w('real_s0_sel.pkl'); ctx = Ctx(d, tr)
    p0 = np.clip(synth(d, tr, te, R0, None), 1e-9, 1 - 1e-9)
    seed = 200 + 100 * kp + 10 * x + r; rng = np.random.default_rng(seed)
    pidx = ctx.pairs_f(S0['f']); terms, cnt = draw_terms(d, ctx, S0, K, rng); target = mult * MARGIN * R0['dref']
    delta, orc = solve_delta(p0, cnt, te, terms, target)
    lg = np.log(p0 / (1 - p0)) + delta * cnt; rows = np.r_[tr, te]
    Yl = np.zeros_like(d['Y']); Yl[rows] = rng.random((len(rows), d['nE'])) < 1 / (1 + np.exp(-lg[rows]))
    folds = make_folds(d['fam'][tr], seed)
    P = curveball(ctx.P2[:, pidx], [tr, np.r_[te, ext]], seed * 1000 + 7)
    S = select_near(ctx, d, Yl, folds, S0, P); cbk, ranks = v_rank_collector(ctx, terms)
    R = run_eval(ctx, d, Yl, folds, S, P, te, cal=R0['cal'], extra=False, cb=cbk, tag=f'plant K{K} x{mult:g} rep {r}')
    rank, nv = ranks()
    out = dict(kind='plant', K=K, mult=mult, rep=r, delta=delta, target=target, oracle=orc, ll=vec_ll(R, Yl[te], d), S={k: S[k] for k in ('lh', 'lm', 'lp', 'slp', 'f')}, rank=rank, nv=int(nv))
    save_w(out, f'plant_{kp}_{x}_{r}.pkl'); f = out['ll']
    progress(f'plant K{K} x{mult:g} rep {r} done (synthetic labels): delta {delta:.3f} oracle {orc:.5f} (target {target:.5f}) Delta {np.mean(f["h1c"][0] - f["h0c"][0]):+.5f}; planted terms in the top 1% of |v|: {int((rank <= 0.01 * nv).sum())}/{K}')


def book_folds(d, tr_all):
    """book-grouped 5-fold over all books (greedy balance by formula count, seeded)"""
    bk = d['book'][:d['nF_ktkp']]; u, inv = np.unique(bk, return_inverse=True); sz = np.bincount(inv)
    rng = np.random.default_rng(11); load_ = np.zeros(5); fo = np.zeros(len(u), int)
    for j in sorted(rng.permutation(len(u)), key=lambda j: -sz[j]):
        f = int(np.argmin(load_)); fo[j] = f; load_[f] += sz[j]
    return fo[inv]


def stage_books(fold):
    fold = int(fold); d, tr0, te0, ext = setup(); R0 = load_w('real_s0.pkl'); S0, _ = load_w('real_s0_sel.pkl')
    bf = book_folds(d, None); te = np.flatnonzero(bf == fold); bad = np.unique(d['fam'][te])
    tr = np.flatnonzero((bf != fold) & ~np.isin(d['fam'][:d['nF_ktkp']], bad))
    ctx = Ctx(d, tr); folds = make_folds(d['fam'][tr], fold); Yl = d['Y'].copy(); Yl[np.setdiff1d(np.arange(d['nF']), tr)] = False
    # the band of an indication in the fold's train is not used: penalties are the real-data penalties by the band of the REAL train count (declared: fixed at the real-data choice)
    P = curveball(ctx.P2[:, ctx.pairs_f(S0['f'])], [tr, te], 31 + fold)
    R = run_eval(ctx, d, Yl, folds, S0, P, te, cal=R0['cal'], extra=False, tag=f'books fold {fold}')
    out = dict(te=te, ntr=len(tr), nbooks=len(np.unique(d['book'][te])), ll=vec_ll(R, d['Y'][te], d))
    save_w(out, f'books_{fold}.pkl')
    progress(f'books fold {fold} done (penalties fixed at the real-data choice): test formulas {len(te)}, train formulas {len(tr)}')




# ====================================================================== test scoring: every number of README 13 comes from this stage's TSVs (the first stage that reads test labels)
MODELS = [('base', 'Z', 'base'), ('bm', 'Z', 'bm'), ('h0', 'Z', 'h0'), ('h0c', 'Zc', 'h0'), ('h1', 'Z', 'h1'), ('h1c', 'Zc', 'h1'), ('shuf', 'Z', 'shuf'), ('shufc', 'Zc', 'shuf'), ('nodosec', 'Zc', 'nodose'), ('nomonoc', 'Zc', 'nomono')]
LABEL = dict(base='baseline', bm='baseline + m', h0='H0', h0c='H0+', h1='H1', h1c='H1+', shuf='H1shuf', shufc='H1shuf+', nodosec='H0+ without dose-role block', nomonoc='H0+ without m term')


def tsv(df, name):
    df.to_csv(f'{OUT}/{name}', sep='\t', index=False, float_format='%.6g')


def set_masks(d):
    tc = d['tcnt']; m = {f'>= {t}': tc >= t for t in NESTED}
    m.update({f'band {BAND_NAMES[b]}': d['band'] == b for b in range(5)}); return m


def stage_score():
    d, tr, te, ext = setup(); nT = len(te); nS = len(SEEDS)
    Yte, Yex, lin = d['Y'][te], d['Y'][ext], d['fam'][te]
    Rs = [load_w(f'real_s{s}.pkl') for s in SEEDS]
    Zof = lambda R, k, n, rows: R[k][n][rows]
    rows_te, rows_ex = slice(0, nT), slice(nT, None)
    masks = set_masks(d); prim = masks['>= 1']
    # per-formula log-likelihood of every model on every set and seed
    LLs = {sn: {mn: np.stack([ll_rows(R[k][n][rows_te][:, m], Yte[:, m]) for R in Rs]) for mn, k, n in MODELS} for sn, m in masks.items()}
    maxj_f = f'{WORK}/maxj.npy'
    if not os.path.exists(maxj_f): np.save(maxj_f, max_jaccard(d, tr, te))
    maxj = np.load(maxj_f); low3 = maxj <= np.quantile(maxj, 1 / 3)
    aggs = {}
    def A_(key, sel):
        if key not in aggs: aggs[key] = Agg(lin[sel])
        return aggs[key]
    allsel = np.ones(nT, bool); rows = []
    def add(table, group, qty, pts, drw, level, point=None, n=None, **kw):
        lo, hi = cint(drw, level) if drw is not None else (np.nan, np.nan)
        pts = list(pts) + [np.nan] * (3 - len(pts))
        rows.append(dict(table=table, group=group, quantity=qty, point=float(np.mean(pts[:nS])) if point is None else float(point), lo=lo, hi=hi, level=level, s0=pts[0], s1=pts[1], s2=pts[2], n=nT if n is None else n, **kw))
    def stats(table, group, setname, sel=allsel):
        L = LLs[setname]; ag = A_((table, group), sel); S = lambda n: L[n][:, sel]
        Dl, Dd = S('h1c') - S('h0c'), S('h0c') - S('base'); dm, Dm = Dl.mean(0), Dd.mean(0)
        add(table, group, 'Delta', Dl.mean(1), ag.draws(dm), 95, n=int(sel.sum()))
        add(table, group, 'D (LL(H0+) - LL(baseline))', Dd.mean(1), ag.draws(Dm), 95, n=int(sel.sum()))
        add(table, group, 'rho', Dl.mean(1) / Dd.mean(1), ag.draws(dm) / ag.draws(Dm), 90, point=dm.mean() / Dm.mean(), n=int(sel.sum()))
    # ---- main, nested sets and bands
    for sn in masks: stats('sets', sn, sn)
    stats('main', 'all', '>= 1')
    ag = A_(('main', 'all'), allsel); L1 = LLs['>= 1']
    for n in ('base', 'bm', 'h0', 'h0c', 'h1c', 'shufc', 'nodosec', 'nomonoc'):
        add('LL', LABEL[n], 'LL per formula', L1[n].mean(1), ag.draws(L1[n].mean(0)), 95)
        add('share', LABEL[n], 'information share', (L1[n].mean(1) - L1['base'].mean(1)) / -L1['base'].mean(1), (ag.draws(L1[n].mean(0)) - ag.draws(L1['base'].mean(0))) / -ag.draws(L1['base'].mean(0)), 95, point=(L1[n].mean() - L1['base'].mean()) / -L1['base'].mean())
    for a, b, lab in [('h1c', 'shufc', 'H1+ - H1shuf+'), ('shufc', 'h0c', 'H1shuf+ - H0+'), ('h1', 'h0', 'H1 - H0 (before the calibrator)')]:
        v = L1[a] - L1[b]; add('control', 'all', lab, v.mean(1), ag.draws(v.mean(0)), 95)
    for a, lab in [('nodosec', 'dose-role block (H0+ - H0+ without it)'), ('nomonoc', 'm term (H0+ - H0+ without it)')]:
        v = L1['h0c'] - L1[a]; add('yardstick', 'all', lab, v.mean(1), ag.draws(v.mean(0)), 95)
        add('yardstick', 'all', lab + ' as a multiple of the margin (margin = 0.05 D)', (v.mean(1)) / (MARGIN * (L1['h0c'] - L1['base']).mean(1)), ag.draws(v.mean(0)) / (MARGIN * ag.draws((L1['h0c'] - L1['base']).mean(0))), 95, point=v.mean() / (MARGIN * (L1['h0c'] - L1['base']).mean()))
    # ---- AUC / AP (primary set)
    cols = np.flatnonzero(prim); AU = {}
    for n in ('base', 'bm', 'h0', 'h0c', 'h1c', 'shufc'):
        k, nn = [(k, nn) for m_, k, nn in MODELS if m_ == n][0]
        AU[n] = [auc_ap(R[k][nn][rows_te][:, cols], Yte[:, cols]) for R in Rs]
    okA = AU['h0c'][0][2]
    for n in AU:
        for q, nm in [(0, 'AUC per formula'), (1, 'AP per formula')]:
            v = np.stack([x[q] for x in AU[n]]); vm = np.nanmean(v, 0)
            add('AUC' if q == 0 else 'AP', LABEL[n], nm, [np.nanmean(x) for x in v], A_(('auc', 'ok'), okA).draws(np.nan_to_num(vm[okA])), 95, n=int(okA.sum()))
    for q, nm, t in [(0, 'AUC per formula', 'AUC'), (1, 'AP per formula', 'AP')]:
        v = np.stack([a[q] - b[q] for a, b in zip(AU['h1c'], AU['h0c'])]); vm = np.nanmean(v, 0)
        add(t, 'H1+ - H0+', nm, [np.nanmean(x) for x in v], A_(('auc', 'ok'), okA).draws(np.nan_to_num(vm[okA])), 95, n=int(okA.sum()))
    # ---- composition dissimilar: deciles, tertile, thresholds
    q10 = np.quantile(maxj, np.linspace(0, 1, 11)); dec = np.clip(np.searchsorted(q10, maxj, side='right') - 1, 0, 9)
    for k_ in range(10): stats('jaccard_decile', f'decile {k_ + 1} (max Jaccard {q10[k_]:.3f}-{q10[k_ + 1]:.3f})', '>= 1', dec == k_)
    stats('dissimilar', 'lowest tertile of max Jaccard', '>= 1', low3)
    for th in (0.5, 0.3): stats('dissimilar', f'max Jaccard < {th}', '>= 1', maxj < th)
    # ---- frequency
    ctx = Ctx(d, tr); S0 = load_w('real_s0_sel.pkl')[0]; pidx = ctx.pairs_f(S0['f'])
    Pm = ctx.P2[:, pidx].tocsr()[te]; npair = np.asarray(Pm.sum(1)).ravel()
    mpf = np.where(npair > 0, (Pm @ ctx.pcnt[pidx]) / np.maximum(npair, 1), np.nan); qs = np.nanquantile(mpf, [1 / 3, 2 / 3])
    for lab, sel in [('no selected pair', npair == 0), ('pair frequency tertile 1 (rarest)', (npair > 0) & (mpf <= qs[0])), ('pair frequency tertile 2', (npair > 0) & (mpf > qs[0]) & (mpf <= qs[1])), ('pair frequency tertile 3 (most frequent)', (npair > 0) & (mpf > qs[1]))]:
        stats('frequency', lab, '>= 1', sel)
    hc = np.asarray(d['Mh'][tr].sum(0)).ravel(); mh = np.asarray(d['Mh'][te] @ hc).ravel() / np.maximum(np.asarray(d['Mh'][te].sum(1)).ravel(), 1); med = np.median(mh)
    for lab, sel in [('mean herb frequency <= median', mh <= med), ('mean herb frequency > median', mh > med)]: stats('frequency', lab, '>= 1', sel)
    # ---- emergent indications
    Mte = d['C'][te][:, cols]; Yp = Yte[:, cols]; em, li, neg = Yp & (Mte == 0), Yp & (Mte > 0), ~Yp
    rows.append(dict(table='emergent', group='all test positives', quantity='share of positives that are emergent', point=em.sum() / Yp.sum(), lo=np.nan, hi=np.nan, level=0, s0=np.nan, s1=np.nan, s2=np.nan, n=int(Yp.sum())))
    rows.append(dict(table='emergent', group='all test positives', quantity='emergent positives (count)', point=em.sum(), lo=np.nan, hi=np.nan, level=0, s0=np.nan, s1=np.nan, s2=np.nan, n=int(em.sum())))
    EA = {n: [(auc_ap(R['Zc'][n][rows_te][:, cols], Yp, pos=em), auc_ap(R['Zc'][n][rows_te][:, cols], Yp, pos=li)) for R in Rs] for n in ('h0', 'h1')}
    okE, okL = EA['h0'][0][0][2], EA['h0'][0][1][2]
    for n, lab in [('h0', 'H0+'), ('h1', 'H1+')]:
        v = np.stack([x[0][0] for x in EA[n]]); add('emergent', lab, 'AUC of emergent positives vs all negatives', [np.nanmean(x) for x in v], A_(('em', 'e'), okE).draws(np.nan_to_num(np.nanmean(v, 0))[okE]), 95, n=int(okE.sum()))
        v = np.stack([x[1][0] for x in EA[n]]); add('emergent', lab, 'AUC of listed positives vs all negatives', [np.nanmean(x) for x in v], A_(('em', 'l'), okL).draws(np.nan_to_num(np.nanmean(v, 0))[okL]), 95, n=int(okL.sum()))
    v = np.stack([a[0][0] - b[0][0] for a, b in zip(EA['h1'], EA['h0'])]); add('emergent', 'H1+ - H0+', 'AUC of emergent positives', [np.nanmean(x) for x in v], A_(('em', 'e'), okE).draws(np.nan_to_num(np.nanmean(v, 0))[okE]), 95, n=int(okE.sum()))
    cl = {}
    for n in ('h0', 'h1'):
        lp_ = [(-np.logaddexp(0, -R['Zc'][n][rows_te][:, cols].astype(np.float64)), -np.logaddexp(0, R['Zc'][n][rows_te][:, cols].astype(np.float64))) for R in Rs]
        cl[n] = dict(em=np.stack([(a * em).sum(1) for a, b in lp_]), li=np.stack([(a * li).sum(1) for a, b in lp_]), ng=np.stack([(b * neg).sum(1) for a, b in lp_]))
    for part, lab in [('em', 'emergent positives'), ('li', 'listed positives'), ('ng', 'negatives')]:
        for n, nm in [('h0', 'H0+'), ('h1', 'H1+')]: add('emergent_LL', nm, f'LL contribution of {lab} per formula', cl[n][part].mean(1), ag.draws(cl[n][part].mean(0)), 95)
        v = cl['h1'][part] - cl['h0'][part]; add('emergent_LL', 'H1+ - H0+', f'LL contribution of {lab} per formula', v.mean(1), ag.draws(v.mean(0)), 95)
    # ---- source held out
    bk = [load_w(f'books_{f}.pkl') for f in range(5) if os.path.exists(f'{WORK}/books_{f}.pkl')]
    if bk:
        for f, b in enumerate(bk):
            L = b['ll']; Dl, Dd = L['h1c'][0] - L['h0c'][0], L['h0c'][0] - L['base'][0]; agb = Agg(d['fam'][b['te']])
            add('books', f'fold {f} ({b["nbooks"]} books)', 'Delta', [Dl.mean()], agb.draws(Dl), 95, n=len(b['te'])); add('books', f'fold {f} ({b["nbooks"]} books)', 'rho', [Dl.mean() / Dd.mean()], agb.draws(Dl) / agb.draws(Dd), 90, n=len(b['te']))
        tp = np.concatenate([b['te'] for b in bk]); agp = Agg(d['fam'][tp]); Dl = np.concatenate([b['ll']['h1c'][0] - b['ll']['h0c'][0] for b in bk]); Dd = np.concatenate([b['ll']['h0c'][0] - b['ll']['base'][0] for b in bk])
        add('books', 'pooled over the folds', 'Delta', [Dl.mean()], agp.draws(Dl), 95, n=len(tp)); add('books', 'pooled over the folds', 'rho', [Dl.mean() / Dd.mean()], agp.draws(Dl) / agp.draws(Dd), 90, n=len(tp))
    # ---- HERB 2.0 (untouched confirmation)
    aex = Agg(np.arange(len(ext))); cx = prim
    Lx = {mn: np.stack([ll_rows(R[k][n][rows_ex][:, cx], Yex[:, cx]) for R in Rs]) for mn, k, n in MODELS}
    Dl, Dd = Lx['h1c'] - Lx['h0c'], Lx['h0c'] - Lx['base']
    add('herb2', 'HERB 2.0', 'Delta', Dl.mean(1), aex.draws(Dl.mean(0)), 95, n=len(ext)); add('herb2', 'HERB 2.0', 'D (LL(H0+) - LL(baseline))', Dd.mean(1), aex.draws(Dd.mean(0)), 95, n=len(ext))
    add('herb2', 'HERB 2.0', 'rho', Dl.mean(1) / Dd.mean(1), aex.draws(Dl.mean(0)) / aex.draws(Dd.mean(0)), 90, point=Dl.mean() / Dd.mean(), n=len(ext))
    v = Lx['h1c'] - Lx['shufc']; add('herb2', 'HERB 2.0', 'H1+ - H1shuf+', v.mean(1), aex.draws(v.mean(0)), 95, n=len(ext))
    for n in ('base', 'h0c', 'h1c'):
        a = [auc_ap(R[[k for m_, k, nn in MODELS if m_ == n][0]][[nn for m_, k, nn in MODELS if m_ == n][0]][rows_ex][:, cols], Yex[:, cols]) for R in Rs]; okx = a[0][2]; v = np.stack([x[0] for x in a])
        add('herb2', 'HERB 2.0', f'AUC per formula ({LABEL[n]})', [np.nanmean(x) for x in v], aex.draws(np.nan_to_num(np.nanmean(v, 0))[okx]) if False else Agg(np.arange(int(okx.sum()))).draws(np.nan_to_num(np.nanmean(v, 0))[okx]), 95, n=int(okx.sum()))
    res = pd.DataFrame(rows)
    # ---- null, planted, full-selection null
    nulls = [load_w(f'null_{r}.pkl') for r in range(N_NULL) if os.path.exists(f'{WORK}/null_{r}.pkl')]
    ndel = np.array([np.mean(x['ll']['h1c'][0] - x['ll']['h0c'][0]) for x in nulls]); nthr = float(ndel.mean() + 1.645 * ndel.std(ddof=1)) if len(nulls) > 1 else np.nan; n95 = float(np.percentile(ndel, 95)) if len(nulls) else np.nan
    tsv(pd.DataFrame(dict(rep=[x['rep'] for x in nulls], Delta=ndel, H1p_minus_H1shufp=[np.mean(x['ll']['h1c'][0] - x['ll']['shufc'][0]) for x in nulls], D=[np.mean(x['ll']['h0c'][0] - x['ll']['base'][0]) for x in nulls],
                          lam_pair_50plus=[x['S']['lp'][4] for x in nulls], lam_herb_50plus=[x['S']['lh'][4] for x in nulls], lam_meta_50plus=[x['S']['lm'][4] for x in nulls])), 'null.tsv')
    fn = [load_w(f'fullnull_ll_{r}.pkl') for r in range(N_FULL_NULL) if os.path.exists(f'{WORK}/fullnull_ll_{r}.pkl')]
    tsv(pd.DataFrame([dict(rep=x['rep'], Delta_full_selection=float(np.mean(x['ll']['h1c'][0] - x['ll']['h0c'][0])), pair_filter=str(x['S']['f']), within_null_mean_1p645sd=bool(abs(np.mean(x['ll']['h1c'][0] - x['ll']['h0c'][0]) - ndel.mean()) <= 1.645 * ndel.std(ddof=1))) for x in fn]), 'null_full_selection.tsv')
    pl = []
    for f in sorted(os.listdir(WORK)):
        if not f.startswith('plant_'): continue
        o = load_w(f); l = o['ll']; dv, cv = l['h1c'][0] - l['h0c'][0], l['h1c'][0] - l['shufc'][0]; ci_d, ci_c = cint(ag.draws(dv), 95), cint(ag.draws(cv), 95); dd_ = float(dv.mean()); dlow = float(dv[low3].mean())
        a, b, c, e_ = ci_d[0] > 0, dd_ > nthr, ci_c[0] > 0, dlow > 0; rk = o['rank']
        pl.append(dict(K=o['K'], mult=o['mult'], rep=o['rep'], delta=o['delta'], target_Delta=o['target'], oracle_Delta=o['oracle'], Delta=dd_, Delta_lo=ci_d[0], Delta_hi=ci_d[1], contrast=float(cv.mean()), contrast_lo=ci_c[0], Delta_lowest_tertile=dlow,
                       a_CI_above0=a, b_above_null=b, c_above_shuf=c, d_lowest_tertile_positive=e_, detected=bool(a and b and c and e_), median_pct_rank=float(np.nanmedian(rk) / o['nv']), top1pct=int((rk <= 0.01 * o['nv']).sum()), top100=int((rk <= 100).sum())))
    pl = pd.DataFrame(pl); tsv(pl, 'planted.tsv')
    pw = pl.groupby(['K', 'mult']).agg(replicates=('rep', 'count'), detection_rate=('detected', 'mean'), oracle_Delta=('oracle_Delta', 'mean'), target_Delta=('target_Delta', 'mean'), Delta=('Delta', 'mean'), top1pct=('top1pct', 'mean'), median_pct_rank=('median_pct_rank', 'mean')).reset_index() if len(pl) else pd.DataFrame()
    if len(pw):
        Dref = Rs[0]['dref']; pw['oracle_rho_pct_of_D'] = pw.oracle_Delta / Dref; tsv(pw, 'power.tsv')
    # ---- selection and E tables
    sel = pd.DataFrame([dict(seed=SEEDS[i], band=BAND_NAMES[b], lam_herb=R['S']['lh'][b], lam_meta=R['S']['lm'][b], lam_pair=R['S']['lp'][b], lam_pair_shuf=R['S']['slp'][b], pair_k=R['S']['f'][0], pair_lineages=R['S']['f'][1],
                            calib_bins=R['cal'][0], calib_knots=R['cal'][1], max_grad_h0=float(R['mg']['h0'][d['band'] == b].max()), max_grad_h1=float(R['mg']['h1'][d['band'] == b].max()), unconverged_h1=int((R['mg']['h1'][d['band'] == b] > TOL).sum()),
                            selection_minutes=R['S']['sel_seconds'] / 60) for i, R in enumerate(Rs) for b in range(5)]); tsv(sel, 'selection.tsv')
    tsv(pd.DataFrame([dict(seed=SEEDS[i], **t) for i, R in enumerate(Rs) for t in R['S']['tabs']]), 'selection_grid.tsv')
    tsv(pd.DataFrame([dict(seed=SEEDS[i], pair_k=k[0], pair_l=k[1], n_pairs=n, cv_LL=t) for i, R in enumerate(Rs) for k, t, n in R['S']['filters']]), 'pair_filters.tsv')
    tsv(pd.DataFrame([dict(seed=SEEDS[i], calib_bins=a, calib_knots=b, cv_LL=c) for i, R in enumerate(Rs) for a, b, c in R['cal_tab']]), 'calibrator_cv.tsv')
    nte_pos = Yte.sum(0); cover = float(nte_pos[prim].sum() / max(Yte.sum(), 1))
    ef = pd.DataFrame(dict(code=d['dis_codes'], name=d['dis_name'], train_pos=d['tcnt'], test_pos=nte_pos, band=[BAND_NAMES[b] for b in d['band']])); tsv(ef, 'indications.tsv')
    bandrows = [dict(band=BAND_NAMES[b], n_indications=int((d['band'] == b).sum()), train_positives=int(d['tcnt'][d['band'] == b].sum()), test_positives=int(nte_pos[d['band'] == b].sum())) for b in range(5)]; tsv(pd.DataFrame(bandrows), 'bands.tsv')
    # ---- interpretation: terms
    R0 = Rs[0]; H = load_w('halves.pkl') if os.path.exists(f'{WORK}/halves.pkl') else None
    jj = np.concatenate([t[0] for t in R0['topv']]); ee = np.concatenate([t[1] for t in R0['topv']]); vv = np.concatenate([t[2] for t in R0['topv']])
    pk = ctx.pkeys[pidx]; hi_, hj_ = pk // d['nH'], pk % d['nH']; P2c = ctx.P2[:, pidx].tocsc(); trm = np.zeros(d['nF'], bool); trm[tr] = True; pos_te = {int(f): i for i, f in enumerate(te)}
    p0 = 1 / (1 + np.exp(-R0['Zc']['h0'][rows_te].astype(np.float64))); p1 = 1 / (1 + np.exp(-R0['Zc']['h1'][rows_te].astype(np.float64))); B3 = d['B3'].tocsr()
    def term_row(q):
        j, e, v = int(jj[q]), int(ee[q]), float(vv[q]); rr = P2c.indices[P2c.indptr[j]:P2c.indptr[j + 1]]; rt, rte = rr[trm[rr]], rr[~trm[rr] & (rr < d['nF_ktkp'])]
        ti = np.array([pos_te[int(f)] for f in rte if int(f) in pos_te], int)
        o = float(Yte[ti, e].sum()) if len(ti) else 0.0; e0 = float(p0[ti, e].sum()) if len(ti) else 0.0; e1 = float(p1[ti, e].sum()) if len(ti) else 0.0
        v1 = float(H['v1'][q]) if H else np.nan; v2 = float(H['v2'][q]) if H else np.nan; st = bool(np.sign(v1) == np.sign(v) == np.sign(v2)) if H else False; emg = (B3[hi_[j], e] == 0) and (B3[hj_[j], e] == 0)
        return dict(herb_i=d['herb_name'][int(hi_[j])], herb_j=d['herb_name'][int(hj_[j])], indication=d['dis_name'][e], v=v, v_half1=v1, v_half2=v2, train_formulas_with_pair=len(rt), train_positives=float(d['Y'][rt, e].sum()), test_formulas_with_pair=len(ti),
                    test_positives=o, test_expected_H0plus=e0, test_expected_H1plus=e1, lift_vs_H0plus=o / e0 if e0 > 0 else np.nan, sign_stable_in_halves=st, emergent_for_pair=bool(emg), replicates=bool(st and len(ti) >= 3 and ((o > e0) if v > 0 else (o < e0))))
    top = np.argsort(-np.abs(vv))[:20]; tsv(pd.DataFrame([term_row(q) for q in top]), 'terms_top20_absv.tsv')
    if H:
        st_ = (np.sign(H['v1']) == np.sign(vv)) & (np.sign(H['v2']) == np.sign(vv)) & (vv > 0); cand = np.flatnonzero(st_); cand = cand[np.argsort(-vv[cand])[:30]]; tsv(pd.DataFrame([term_row(q) for q in cand]), 'terms_stable_positive.tsv')
    # ---- decision
    g = lambda t, gr, q: res[(res.table == t) & (res.group == gr) & (res.quantity == q)].iloc[0]
    dl, rh, dlow3, ctr = g('main', 'all', 'Delta'), g('main', 'all', 'rho'), g('dissimilar', 'lowest tertile of max Jaccard', 'Delta'), g('control', 'all', 'H1+ - H1shuf+')
    pw1 = {int(k): float(pw[(pw.K == k) & (pw.mult == 1.0)].detection_rate.iloc[0]) if len(pw) and ((pw.K == k) & (pw.mult == 1.0)).any() else np.nan for k in K_PLANTS}
    crit = [('a', 'Delta 95% CI above 0 and Delta > 0 in all seeds', bool(dl.lo > 0 and all(dl[f's{i}'] > 0 for i in range(nS))), f'Delta {dl.point:+.5f} [{dl.lo:+.5f}, {dl.hi:+.5f}], seeds {dl.s0:+.5f}/{dl.s1:+.5f}/{dl.s2:+.5f}'),
            ('b', 'Delta above null mean + 1.645 SD', bool(dl.point > nthr), f'Delta {dl.point:+.5f} vs {nthr:+.5f} (null mean {ndel.mean():+.5f}, SD {ndel.std(ddof=1):.5f}, empirical 95th percentile {n95:+.5f}, n={len(nulls)})'),
            ('c', '95% CI of H1+ - H1shuf+ above 0', bool(ctr.lo > 0), f'{ctr.point:+.5f} [{ctr.lo:+.5f}, {ctr.hi:+.5f}]'),
            ('d', 'Delta > 0 in the lowest tertile of max Jaccard', bool(dlow3.point > 0), f'{dlow3.point:+.5f} [{dlow3.lo:+.5f}, {dlow3.hi:+.5f}]'),
            ('e', '90% CI of rho not entirely within +-0.05', bool(rh.lo < -MARGIN or rh.hi > MARGIN), f'rho {rh.point:+.4f} [{rh.lo:+.4f}, {rh.hi:+.4f}]'),
            ('f', '90% CI of rho within +-0.05', bool(rh.lo >= -MARGIN and rh.hi <= MARGIN), f'rho {rh.point:+.4f} [{rh.lo:+.4f}, {rh.hi:+.4f}]'),
            ('g', 'planted terms at 1x the margin detected in >= 80% of replicates for every K', bool(all(x >= 0.8 for x in pw1.values())), 'detection rate ' + ', '.join(f'K={k}: {v:.2f}' for k, v in pw1.items()))]
    ok = {c[0]: c[2] for c in crit}
    dec0 = 'combination-specific information exists' if all(ok[k] for k in 'abcde') else ('additive sufficient' if ok['f'] and ok['g'] else 'inconclusive')
    dec = dec0; below = bool(dec == 'additive sufficient' and dl.lo > 0 and all(dl[f's{i}'] > 0 for i in range(nS)))
    detmin = float(pw[pw.detection_rate >= 0.8].oracle_rho_pct_of_D.min()) if len(pw) and (pw.detection_rate >= 0.8).any() else np.nan
    hd, hr = g('herb2', 'HERB 2.0', 'Delta'), g('herb2', 'HERB 2.0', 'rho')
    pend = [k for k, ok_ in (('b', len(nulls) >= N_NULL), ('g', all(np.isfinite(v) for v in pw1.values()) and len(pl) >= N_PLANT * len(K_PLANTS))) if not ok_]
    if pend:
        dec = 'interim (criteria ' + ', '.join(pend) + ' pending): ' + ('a, c, d, e hold' if all(ok[k] for k in 'acde') else 'not all of a, c, d, e hold') + '; f ' + ('holds' if ok['f'] else 'does not hold'); below = False
    dtab = pd.DataFrame([dict(criterion=c[0], statement=c[1], holds=c[2], pending=c[0] in pend, value=c[3]) for c in crit] + [dict(criterion='decision', statement=dec, holds=True, value=('detectable pair contribution below the margin; ' if below else '') + f'smallest oracle Delta/D detected in >= 80% of planted replicates: {detmin}'),
                         dict(criterion='HERB 2.0 (secondary, not part of the verdict)', statement='descriptive', holds=True, value=f'Delta {hd.point:+.5f} [{hd.lo:+.5f}, {hd.hi:+.5f}], rho {hr.point:+.4f} [{hr.lo:+.4f}, {hr.hi:+.4f}]')])
    tsv(dtab, 'decision.tsv'); tsv(res, 'results.tsv')
    ex_cov = dict(pairs_all=int(d['ext_pairs_all']), pairs_in_E=int(d['ext_pairs_in_E']), formulas=int(len(ext)), formulas_with_positive_in_E=int((Yex.sum(1) > 0).sum()), test_pos_share_in_E=cover)
    json.dump(dict(n_E=int(d['nE']), test_pos_share_in_E=cover, n_test=nT, n_train=len(tr), n_test_lineages=int(len(np.unique(lin))), null_mean=float(ndel.mean()) if len(nulls) else None, null_sd=float(ndel.std(ddof=1)) if len(nulls) > 1 else None, null_threshold=nthr, null_p95=n95, null_n=len(nulls),
                   dref=Rs[0]['dref'], margin_Delta=MARGIN * Rs[0]['dref'], decision=dec, below=below, detmin=None if np.isnan(detmin) else detmin, herb=ex_cov, n_lowest_tertile=int(low3.sum()), n_dissimilar05=int((maxj < 0.5).sum()), n_dissimilar03=int((maxj < 0.3).sum()),
                   n_books_folds=len(bk), failed=os.path.exists(f'{WORK}/failed.txt')), open(f'{OUT}/summary.json', 'w'), indent=1)
    progress(f'score done: Delta {dl.point:+.5f} [{dl.lo:+.5f}, {dl.hi:+.5f}] rho {rh.point:+.4f} [{rh.lo:+.4f}, {rh.hi:+.4f}]; decision: {dec}; HERB 2.0 Delta {hd.point:+.5f}')


# ====================================================================== declaration (fixed text; written to README 13 and PROGRESS before any test scoring)
DECL = r"""## 13. 조합 특이 정보 시험: 가산 모형 H0 대 약재 쌍 모형 H1 (코드 `additivity.py`, 작업 `additivity_run.sh`, 결과 `results/additivity/`; 사용자 설계 검토 후 추가 (2026-11-20))

### 13.0 왜 이 절이 있고 무엇을 시험하나

사용자 설계 검토 후 추가 (2026-11-20). 앞 절들은 질문을 여러 개로 나누어 시험했으나 어느 것도 한 질문을 판정하지 못했다. 이 절은 그 분석들을 대체하는 하나의 중첩 비교를 선언한다. 이유는 셋이다. (1) 다른 처방의 기록이 약재 monograph보다 처방 적응증을 더 잘 예측한다는 결과는 두 자료의 종류와 양이 달라 놀랍지 않고, 약재 조합이 자체 정보를 갖는지는 시험하지 못한다. (2) 교차 슬롯 시험(M3 - M2')은 두 팔 모두 쌍 통계와 처방 집계를 가져서 쌍의 기여를 따로 보지 못했다. (3) 앞선 양성 대조는 심은 효과의 약 3분의 1만 회복해, 영결과를 동등으로 읽을 수 없었다. 이 절의 설계는 같은 파이프라인 안에 영가설 아래의 모의 자료와 심은 효과의 검출력을 함께 둔다.

**이 시험이 말하는 것.** 문헌에 기록된 처방 적응증의 패턴이 약재 쌍에 특이적인 정보를 갖는지를 본다. 약리적 상승작용(synergy)은 시험하지 않는다. 어떤 약재 쌍이 서로 다른 처방 계통에서 반복해 같은 적응증과 함께 기록되었다는 사실만 센다.

**수치를 정한 방식.** 선언 뒤에 사용자가 "왜 양성 20개 이상 같은 문턱을 그렇게 정했나"를 물었다. 처음 설계의 여러 값이 임의였다. 이 절의 모든 값은 아래 네 종류 중 하나이고, 종류는 13.13의 표에 적었다.

1. train에서 계통 단위 CV로 정한다. 격자가 최적을 감싸야 하며, 최적이 가장자리이면 격자를 넓힌다(train만 사용, 기록을 남긴다).
2. 없앤다. L2 벌점이 희귀한 열을 이미 다룬다. 약재, 책, 처방 크기, 적응증에 문턱이 없다.
3. 계산을 위해 둔다. 값에 따른 결과를 보고하고 채점 전에 선택을 선언한다.
4. 명시한 판단. 한계 |ρ| <= @MARGIN@ 하나뿐이다.

### 13.1 가설과 기호

처방 f와 적응증 e에 대해 y(f,e)는 e가 f의 문헌 적응증이면 1, 아니면 0이다. 적응증 집합 E는 train 처방 1곳 이상에서 양성인 질병 코드 전부이다(@NE@개). 행은 모든 (f, e), e가 E의 원소인 쌍이다(후보 집합 (b)가 아니다). train 양성이 0인 적응증은 H0과 H1의 점수가 같아 Δ와 ρ에 0을 더하므로 집합에서 뺀다. m(f,e)는 f의 약재 중 monograph가 e를 적응증으로 적은 약재의 수이다(7절과 같은 L3 대응). b(e)는 적응증별 절편, w(h,e)는 약재 h와 적응증 e의 가중, v(ij,e)는 약재 쌍 (i,j)와 적응증 e의 가중, γ(e)는 m 항의 가중이다.

- **H0(가산).** logit P(y(f,e)=1) = b(e) + 처방 f의 약재 h에 걸친 w(h,e)의 합 + 용량·메타데이터 항 + γ(e)·m(f,e).
- **H1(조합).** H0에 처방 f의 약재 쌍 (i,j)에 걸친 v(ij,e)의 합을 더하고 나머지는 모두 같다.
- H0의 약재 항 w는 기록에서 학습한 것이고 m 항은 monograph에서 온 것이다. 둘은 약재 지식의 두 정의이지 경쟁하는 기전이 아니다.
- **H1이 옳다(조합 특이 정보)** 는 것은 문헌 적응증에 약재 쌍 특이 정보가 있고 그것이 처음 보는 처방 계통으로 일반화한다는 뜻이다.

### 13.2 자료와 특징

- 처방은 분석 처방 18,126개이고 계통 분할은 7절의 `step3_models.spl`(train @NTR@, test @NTE@)이다. 계통은 `fam_id`이다.
- **적응증.** `analysis.py`의 `ind_of`에서 다시 만든 라벨이다(7절의 `Y`는 train 처방 5곳 이상인 1,889개만 담는다). train 양성 수로 다섯 구간을 나눈다: 1-4(@B0@개), 5-9(@B1@개), 10-19(@B2@개), 20-49(@B3@개), 50 이상(@B4@개). 중첩 집합은 train 양성 1 이상(주, @NE@개), 5 이상(@N5@개), 20 이상(@N20@개), 50 이상(@N50@개)이다. 같은 맞춤에서 모든 중첩 집합과 구간의 Δ와 ρ를 낸다.
- **약재.** train 처방에 든 모든 약재가 존재 열 하나와 최고 용량 열 하나를 가진다. 문턱도 희귀 약재를 묶는 열도 없다. train에 없는 약재는 열이 없다.
- **약재 x 최고 용량.** 용량이 모두 있는 처방에서 그 약재가 가장 큰 용량 순위이면 1이다(7절의 슬롯 1과 같은 규칙). 용량 있음 표지 열을 더한다.
- **메타데이터.** train에 나온 모든 출처 책의 원-핫, 제형(7종), 처방 크기마다 한 열(train에 나온 크기 전부; 문턱 없음). train에 없는 책이나 크기는 영 열이다.
- **m 항.** m(f,e)는 적응증마다 train 평균과 표준편차로 표준화한다.
- **약재 쌍.** train 처방 k곳 이상에 함께 들고 그 처방이 train 계통 l개 이상에 걸친 쌍이다. (k, l)은 k가 2, 3, 5, 10, 20이고 l이 1, 2, 3인 격자에서 train CV로 고른다(결과가 같은 쌍 집합이 되는 조합은 한 번만 센다). 쌍 집합은 train 처방만으로 만든다(라벨을 쓰지 않는다).
- **HERB 2.0 처방.** 같은 열 구성으로 `external_herb2.py`의 약재와 적응증 대응을 써서 만든 처방 @NEXT@개(KTKP와 중복되지 않는 것)를 채점 행으로만 붙인다. 용량 열과 처음 보는 책은 영 열이다.
- 모든 가중치는 적응증별이다. 적응증마다 하나씩 로지스틱 회귀를 맞추는 것과 같은 다중 출력 모형 하나로 계산한다.

### 13.3 맞춤(train만)

- L2 벌점을 블록별로 따로 둔다: λ_herb(약재 존재와 약재 x 최고 용량), λ_meta(메타데이터 열과 γ), λ_pair(쌍 열). 절편은 0.01의 약한 벌점만 둔다. 손실은 행 전체의 합이다.
- **벌점 선택은 train 양성 구간별이다.** 한 적응증의 최적 벌점은 그 적응증의 양성 수에 달려 있다. train에서 계통 단위 5겹 CV(시드가 겹 배정을 정한다)를 돌려 구간마다 보류 로그우도의 합이 가장 큰 벌점을 고른다.
  - H0: λ_herb와 λ_meta를 격자 λ_herb @GRID_H@ x λ_meta @GRID_M@에서 구간별로 고른다.
  - H1: λ_herb와 λ_meta는 같은 구간의 H0 선택에 고정하고 λ_pair를 구간별로 격자 @GRID_P@에서 고른다(격자에 '쌍 없음'이 없다).
  - **쌍 문턱 (k, l)** 은 가장 큰 두 구간(양성 20 이상)에서 정하고 모든 구간에 쓴다. 후보마다 두 구간에서 구간별 최적 λ_pair의 보류 로그우도를 더해 가장 큰 것을 고른다.
  - **격자 확장.** 구간의 최적이 격자 가장자리이면 사다리(0.01, 0.03, 0.1, 0.3, 1, 3, 10, ...)의 이웃 값을 더해(train만) 최적이 안쪽에 올 때까지 다시 맞춘다. 확장은 PROGRESS와 `selection_grid.tsv`에 남긴다.
  - 기준선(절편과 메타데이터만, m 없음)은 같은 구간 H0의 λ_meta를 쓴다.
- **test 라벨.** test 라벨은 평가에만 쓰고 맞춤이나 어떤 선택(벌점, 쌍 문턱, 보정기, 격자 확장)에도 쓰지 않는다.
- 구현은 GPU(torch, float64, L-BFGS)이다. m과 다른 열은 표준화하고 반복 수 상한을 1500으로 둔다. **수렴 기준은 모든 적응증의 최대 |기울기|가 0.01 미만**이고, 고른 설정마다 수렴 여부를 `selection.tsv`에 기록한다. 적응증들이 서로 얽히지 않아 공동 최적해가 적응증별 최적해이다.
- **계산 대체안(채점 전 선언).** 주 집합(train 양성 1 이상)의 실제 자료 선택이 빈 GPU에서 약 3시간을 넘으면 주 집합을 2 이상으로, 그래도 넘으면 5 이상으로 바꾼다. 실제 선택 시간은 PROGRESS에 쓴다.

### 13.4 일반 비가산 단계: H0+와 H1+

가산은 한 척도에서만 성립하고, 같은 e를 가리키는 약재가 여럿일 때의 포화는 조합 특이적이 아니다. 그래서 두 모형 모두에 같은 보정기를 얹는다. 보정기는 train의 계통 단위 보류 점수 z(고른 설정의 CV 보류 겹 점수)에 맞춘다. 적응증을 train 유병률로 나눈 구간(같은 크기, 동률은 색인 순서)마다 로지스틱 회귀 y ~ z의 자연 스플라인 + 처방 크기(약재 수의 로그) + z x 크기를 맞춘다. **매듭 수(3, 4, 5, 6)와 유병률 구간 수(1, 3, 5)는 H0의 보류 점수에 대한 계통 단위 CV로 고른다**(보류 로그우도 합이 큰 쪽). 매듭은 구간 점수의 분위로 두고(3개: 0.50, 0.90, 0.99; 4개: 0.50, 0.80, 0.95, 0.99; 5개: 0.50, 0.70, 0.85, 0.95, 0.99; 6개: 0.40, 0.60, 0.80, 0.90, 0.96, 0.99) 같은 형태의 보정기를 H0, H1, H1shuf에 각각의 보류 점수로 맞춰 H0+, H1+, H1shuf+를 얻는다. 보정기는 약재 쌍을 보지 못하므로 쌍 정보를 나를 수 없다. 보정 전 차이 H1 - H0도 함께 낸다. 보정기 계수의 L2 벌점(1.0)과 음성 칸 표본추출(상한 1,500만 칸, 가중치 1/q)은 수치 안정과 계산을 위한 고정값이며 바꾸어 보지 않았다.

### 13.5 지표와 불확실성

- **LL.** test 처방 하나의 E 행에 걸친 로그우도의 합을 test 처방에 대해 평균한 값이다(처방당 nat). **Δ = LL(H1+) - LL(H0+)** 이다. **ρ = Δ / [LL(H0+) - LL(기준선)]** 이고 쌍 정보가 단일 약재가 담은 정보의 몇 분의 몇인지를 나타낸다. 기준선은 b(e)와 메타데이터만 쓴다.
- 보조 지표는 처방별 AUC와 AP(E 행 안에서, 양성과 음성이 모두 있는 처방의 평균)이다.
- **불확실성.** 시드 @NSEED@개(시드가 CV 겹, 섞기, 심기를 정한다). 머리 수치는 시드 평균 처방별 벡터이고 test 계통 부트스트랩 @BOOT@회로 Δ는 95% CI, ρ는 90% CI를 낸다. 시드별 값도 모두 낸다.

### 13.6 대조

1. **용량 대조 H1shuf.** 처방 x 쌍 행렬(고른 (k, l)의 쌍 열)을 행 합과 열 합을 지키는 무작위화(curveball 교환)로 바꾸고 train 처방끼리, 나머지 처방끼리 따로 섞는다. 같은 방식(구간별 λ_pair 선택, 쌍 문턱은 H1과 같게 고정)으로 튜닝하고 H1+ - H1shuf+를 낸다.
2. **반합성 영 분포.** 실제 train으로 맞춘 H0+가 모든 처방의 확률 p(f,e)를 준다(train 처방은 보류 점수에 보정기를 건 값, test 처방은 최종 모형 값). y* ~ Bernoulli(p)를 뽑아 파이프라인을 y* train에 다시 돌리고 y* test에서 Δ를 잰다. **영 반복 @NNULL@회 이상.** 판정은 영 분포의 평균 + 1.645 표준편차를 쓰고 경험적 95 백분위수도 낸다.
   - **반복 안의 재선택.** 반복마다 양성 20 이상 두 구간에서 실제 선택의 사다리 이웃(+-1단계) 안에서 벌점을 다시 고르고(λ_herb, λ_meta, λ_pair, λ_pair(H1shuf)), 쌍 문턱과 다른 구간은 실제 자료의 선택을 쓴다. 이 단순화가 영 분포를 바꾸지 않는지 영 반복 @NFULL@회에서 쌍 문턱과 모든 격자를 포함한 전체 재선택으로 확인한다.
3. **심은 항.** 실제 H1 선택(시드 0)의 쌍 집합과 train 양성 20 이상 적응증 가운데 train 유병률의 가운데 3분위인 e에서 (쌍, e) 항 K개를 무작위로 골라 그 쌍을 가진 처방의 로짓에 δ를 더한다. **K는 10, 100, 1000** 이다. δ는 심은 모형과 안 심은 모형의 test 기댓값 Δ(오라클 Δ)가 한계의 배수가 되도록 이분법으로 정한다. 한계 Δ는 @MARGIN@ x D이고 D는 시드 0의 train 보류 점수에서 잰 처방당 (H0 - 기준선) 로그우도이다. 배수는 모든 K에서 1배이다(K = 100의 0.5배와 2배는 판정이 '결정 못 함'일 때만 돌린다). K마다 @NPLANT@회 반복하고 검출 비율과 심은 항의 회수 순위(모든 (쌍, 적응증) 칸에서 |v|의 순위)를 낸다. 한계 상한(δ <= 40)에 닿아 오라클 Δ가 목표에 못 미치는 경우는 도달한 오라클 Δ를 쓴다.
4. **약재 빈도.** 쌍 train 빈도 3분위(쌍을 가진 test 처방을 그 처방이 가진 쌍의 평균 train 빈도로 나눈다)와 test 처방의 평균 약재 train 빈도 중앙값 이하/초과로 Δ와 ρ를 나눠 낸다.

### 13.7 일반화 점검

- **출처 분리.** 분석 처방의 출처 책 전체를 책 단위로 5겹으로 나눈다(책의 처방 수로 균형을 맞춘 배정, 시드 고정). 각 겹의 test는 그 겹 책들의 처방이고 train은 나머지 처방에서 그 test 처방과 계통을 공유하는 처방을 뺀 것이다. 벌점과 쌍 문턱은 실제 자료의 선택으로 고정하고(계산을 위해 둔 값; 시드 0만) 약재와 쌍 집합과 보정기는 겹의 train에서 다시 만든다. 겹별과 합친 Δ와 ρ를 낸다.
- **조성이 다른 처방.** test 처방마다 어떤 train 처방과의 약재 집합 Jaccard 최댓값을 구하고 그 값의 10분위별 Δ와 ρ를 낸다(그림). 판정에는 최댓값이 가장 낮은 3분위의 Δ를 쓴다. 최댓값 < 0.5와 < 0.3 부분집합도 낸다.

### 13.8 발현 적응증

사용자의 예(약재 A는 두통, 약재 B는 불면, A+B는 복통에도 기록)를 따라 test 양성(f,e)을 발현(e가 어느 구성 약재의 monograph에도 없음)과 열거(어느 한 약재 monograph에 있음)로 나눈다. H0+와 H1+에서 양성 중 발현의 몫, 발현 양성의 처방별 AUC(발현 양성 대 그 처방의 모든 음성), 발현과 열거 양성의 LL 기여를 낸다.

### 13.9 부분 A와 잣대

- 기준선, 기준선 + m만, H0(기록에서 학습한 약재 항), H0+, H1+ 각각의 LL, 정보의 몫, AUC를 낸다. 정보의 몫은 (LL(모형) - LL(기준선)) / (-LL(기준선))로, 기준선이 남긴 음의 로그우도 가운데 모형이 없앤 비율이다. 약재 지식의 두 정의(monograph 항, 기록에서 학습한 항)를 경쟁하는 기전이 아니라 두 정의로 보인다.
- **한계의 잣대.** 같은 척도에서 H0+에서 용량 역할 블록(약재 x 최고 용량과 용량 있음 표지)을 뺀 모형과 m 항을 뺀 모형(벌점은 H0의 선택 그대로)의 LL을 내고, 두 블록이 더하는 정보와 Δ를 나란히 둔다. 이것들은 결정에 쓰이지 않는다.

### 13.10 판정 규칙(결과를 보기 전에 선언; 한계는 |ρ| <= @MARGIN@, 명시한 판단)

- **조합 특이 정보가 있다.** 다음이 모두 성립한다: (a) Δ의 95% CI가 0 위이고 시드 3개 모두 Δ > 0; (b) Δ가 반합성 영 분포의 평균 + 1.645 표준편차보다 큼; (c) H1+ - H1shuf+의 95% CI가 0 위; (d) 조성이 다른 처방 중 가장 낮은 3분위에서 Δ > 0; (e) ρ의 90% CI가 [-@MARGIN@, +@MARGIN@] 안에 완전히 들어가지 않음.
- **가산으로 충분하다.** 다음이 모두 성립한다: (f) ρ의 90% CI가 [-@MARGIN@, +@MARGIN@] 안에 있음; (g) K가 10, 100, 1000 모두에서 한계 1배로 심은 항이 반복의 80% 이상에서 검출됨. 이때 Δ의 95% CI가 0을 빼고 시드 부호가 모두 같으면 "한계 아래의 검출되는 쌍 기여"라고 쓴다.
- **결정 못 함.** 둘 다 아니면 이것이다. 이때 심기에서 80% 이상 검출된 가장 작은 오라클 ρ를 낸다.
- 위에 없는 모든 결과는 기술용이며 주장을 뒷받침하지 않는다.
- **심기 반복에서의 검출 정의.** 그 반복의 Δ의 95% CI가 0 위(a의 CI 부분), Δ가 영 기준보다 큼(b), H1+ - H1shuf+의 95% CI가 0 위(c), 가장 낮은 3분위 Δ > 0(d)이 모두 성립하면 검출이다.

### 13.11 HERB 2.0 보조 외부 점검(판정에 관여하지 않음)

KTKP train으로 맞춘 모형(시드마다, 다시 맞추지 않음)을 KTKP와 중복되지 않는 HERB 2.0 처방 @NEXT@개에 그대로 채점한다. 이 집합은 이 대조에 쓴 적이 없다. 처음 보는 책과 없는 용량은 두 모형 모두에서 영 열을 쓴다. 적용 범위(약재와 적응증 대응 비율)를 보고하고, Δ, ρ, AUC를 처방 부트스트랩(@BOOT@회)으로 낸다. 이 결과는 보조 외부 점검이며 13.10의 판정에 들어가지 않는다.

### 13.12 해석 출력

- 쌍이 정보를 가지든 아니든 |v|가 가장 큰 20개 (쌍, 적응증) 항을 낸다. 항마다 train 지지(그 쌍을 가진 train 처방 수와 그 중 양성 수), test 지지, 재현 여부를 쓴다. 재현은 v의 부호가 train 계통의 두 무작위 반쪽 모두에서 같고, test에서 그 쌍을 가진 처방이 3곳 이상이며 관측 양성 수가 H0+ 기댓값과 v와 같은 쪽에 있음이다.
- 쌍이 정보를 가지면 훈련 안정성(두 반쪽 부호 일치) 순으로 상위 항을 한국어 약재명으로 적고, 항마다 쌍을 가진 test 처방에서의 보류 lift(관측 양성 수 / H0+ 기댓값)와 발현 여부를 낸다.

### 13.13 선언한 선택(결과를 보기 전)

@VALTAB@

- **반합성 확률.** train 처방은 보류 점수를 쓴다(과적합한 모형 내 점수가 아니라). 영 분포는 반복 하나(시드 하나)의 Δ에서 얻은 것이고 실제 Δ는 시드 평균이다. 시드 평균의 흩어짐이 더 작으므로 이 비교는 (b)에서 보수적이다.
- **계산 때문에 단순화한 것.** 반복에서 H1shuf의 쌍 문턱은 H1과 같게 고정한다. 출처 분리는 시드 0만, 실제 선택의 벌점으로 돌린다. 모든 점검에서 E의 행은 같다.
- **고정했지만 바꾸어 보지 않은 값.** 절편 벌점 0.01, 보정기 계수 벌점 1.0, 보정기 음성 칸 상한, 쌍 집합 하한 k >= 2(k = 1인 쌍은 열을 하나 만들 뿐 train에서 다른 처방과 비교가 안 된다), 구간 경계(1, 5, 10, 20, 50).
"""


def val_table():
    rows = [('λ_herb, λ_meta (H0, 구간별)', 1, '구간별 CV; 격자 @GRID_H@ x @GRID_M@, 가장자리면 확장'), ('λ_pair (H1, H1shuf, 구간별)', 1, '구간별 CV; 격자 @GRID_P@, 가장자리면 확장'),
            ('쌍 문턱 (k, l)', 1, 'CV(양성 20 이상 두 구간); k @FK@ x l @FL@'), ('보정기 매듭 수와 유병률 구간 수', 1, 'CV; 매듭 3-6, 구간 1/3/5'),
            ('약재, 책, 처방 크기, 적응증 문턱(처음 설계의 5, 30, 구간 묶음, 양성 20 이상)', 2, '없앰; L2가 처리'), ('쌍의 계통 수 3 이상', 2, '없앰; 쌍 문턱 l의 격자로 대체'),
            ('시드 수, 부트스트랩 횟수', 3, '시드 @NSEED@, 부트스트랩 @BOOT@; 시드별 값을 모두 보고'), ('영 반복 수, 심기 반복 수, K의 값', 3, '영 @NNULL@, 심기 K 10/100/1000 각 @NPLANT@회(1배); 판정이 \'결정 못 함\'이면 K = 100의 0.5배와 2배를 더함'),
            ('수렴 기준(최대 |기울기| 0.01), 반복 상한 1500, 청크 크기', 3, '계산용; 수렴 여부를 설정마다 기록'), ('반복 안 재선택 범위 +-1단계, H1shuf 쌍 문턱 고정, 출처 분리 시드 0', 3, '계산용; 위 13.6, 13.7에 선언'),
            ('한계 |ρ| <= @MARGIN@', 4, '명시한 판단; ρ의 전체 CI를 함께 보고하고 용량 역할 블록과 m 항이 더하는 정보를 잣대로 둠')]
    t = '| 값 | 종류 | 선택 방식 |\n|---|---|---|\n'
    return t + '\n'.join(f'| {a} | {b} | {c} |' for a, b, c in rows)


def decl_text():
    d = pickle.load(open(f'{OUT}/_work/inputs.pkl', 'rb')); trm = d['split'] == 'train'; tc = d['Y'][trm].sum(0); ba = np.digitize(tc, BAND_EDGES)
    rep = {'@GRID_H@': str(GRID_H), '@GRID_M@': str(GRID_M), '@GRID_P@': str(GRID_P), '@FK@': str(FILT_K), '@FL@': str(FILT_L), '@NSEED@': str(len(SEEDS)), '@BOOT@': f'{B_BOOT:,}', '@NNULL@': str(N_NULL),
           '@NFULL@': str(N_FULL_NULL), '@NPLANT@': str(N_PLANT), '@MARGIN@': f'{MARGIN:g}', '@NE@': f'{len(tc):,}', '@NTR@': f'{trm.sum():,}', '@NTE@': f'{(d["split"] == "test").sum():,}',
           '@N5@': f'{(tc >= 5).sum():,}', '@N20@': f'{(tc >= 20).sum():,}', '@N50@': f'{(tc >= 50).sum():,}', '@NEXT@': f'{(d["split"] == "ext").sum():,}', **{f'@B{b}@': f'{(ba == b).sum():,}' for b in range(5)}}
    t = DECL.replace('@VALTAB@', val_table())
    for k, v in rep.items(): t = t.replace(k, v)
    return t


def put_readme(sec):
    rd = f'{HERE}/results/README.md'
    t = open(rd).read()
    blk = B_ + '\n' + sec.rstrip() + '\n' + E_ + '\n'
    if B_ in t:
        a, b = t.index(B_), t.index(E_) + len(E_) + 1
        t = t[:a] + blk + t[b:]
    else:
        t = t.rstrip('\n') + '\n\n' + blk
    open(rd, 'w').write(t)


def stage_declare():
    sec = decl_text() + '\n### 13.14 결과\n\n아직 채점하지 않았다(선언만 있음).\n'
    open(f'{OUT}/section13.md', 'w').write(sec)
    put_readme(sec)
    progress('DECLARATION (revised) written to README 13: H0 additive vs H1 pairs on every indication with >= 1 train positive; thresholds removed; per-band penalties by lineage CV; pair filter (k, l) grid; calibrator by CV; margin |rho|<=0.05; rule (a)-(g) in 13.10; HERB 2.0 as a secondary external check in 13.11; test labels used for evaluation only')




# ====================================================================== selftest
def stage_selftest():
    from sklearn.linear_model import LogisticRegression
    d, tr, te, ext = setup(); ctx = Ctx(d, tr); res = []
    chk = lambda name, ok, info='': (res.append((name, bool(ok), info)), log('selftest', name, bool(ok), info))
    chk('train and test lineages are disjoint', not (set(d['fam'][tr]) & set(d['fam'][te])), f'{len(set(d["fam"][tr]))} train, {len(set(d["fam"][te]))} test lineages')
    fo = make_folds(d['fam'][tr], 0); ft = d['fam'][tr]
    chk('CV folds are lineage-disjoint and cover train', all(not (set(ft[fo == a]) & set(ft[fo == b])) for a in range(5) for b in range(a + 1, 5)) and len(fo) == len(tr), f'fold sizes {np.bincount(fo).tolist()}')
    bf = book_folds(d, None); okb = True
    for f in range(5):
        te_b = np.flatnonzero(bf == f); bad = np.unique(d['fam'][te_b]); tr_b = np.flatnonzero((bf != f) & ~np.isin(d['fam'][:d['nF_ktkp']], bad)); okb &= not (set(d['fam'][tr_b]) & set(d['fam'][te_b])) and not (set(d['book'][tr_b]) & set(d['book'][te_b]))
    chk('source-held-out train and test share no lineage', okb, 'five folds')
    rng = np.random.default_rng(0); sample = rng.choice(len(ctx.pkeys), 200, replace=False); okc = True; Mt = d['Mh'][tr].tocsc()
    for j in sample:
        a, b = divmod(int(ctx.pkeys[j]), d['nH']); both = Mt[:, a].multiply(Mt[:, b]).tocoo().row
        okc &= (len(both) == ctx.pcnt[j]) and (len(np.unique(d['fam'][tr][both])) == ctx.pnl[j]) and ctx.pcnt[j] >= 2
    chk('pair counts and lineage counts recompute from train rows only; every herb column occurs in train', okc and bool((np.asarray(d['Mh'][tr].sum(0)).ravel()[ctx.hk] >= 1).all()), '200 pairs checked')
    P = ctx.P2[:, ctx.pairs_f(S0f(ctx))].tocsr(); Ps = curveball(P, [tr, np.r_[te, ext]], 1); g2 = np.r_[te, ext]
    okr = all(np.array_equal(np.asarray(P[g].sum(1)).ravel(), np.asarray(Ps[g].sum(1)).ravel()) and np.array_equal(np.asarray(P[g].sum(0)).ravel(), np.asarray(Ps[g].sum(0)).ravel()) for g in (tr, g2))
    chg = float(abs(P[tr] - Ps[tr]).sum() / (2 * P[tr].sum()))
    chk('shuffle preserves row sums and column sums (train rows and scoring rows separately)', okr and chg > 0.3, f'share of train entries moved {chg:.2f}')
    ag = Agg(d['fam'][te]); x = np.random.default_rng(1).normal(size=len(te)) + 1
    chk('lineage bootstrap: mean of draws close to the point estimate, CI covers it', abs(ag.draws(x).mean() - x.mean()) < 0.01 and cint(ag.draws(x))[0] < x.mean() < cint(ag.draws(x))[1], f'{ag.draws(x).mean():.4f} vs {x.mean():.4f}')
    # GPU fit against sklearn on 3 indications (uniform penalty), and zeroed pair block
    Yl = train_only(d, tr); X0, b0 = ctx.X('h0'); cols = np.flatnonzero(d['band'] == 4)[:3]; lam = torch.tensor([3.0, 3.0, 0.0], dtype=DT, device=DEV)[:, None].expand(3, len(cols)).contiguous()
    Xtr = X0[tr]; M = tdev(ctx.M[tr][:, cols]); Y = tdev(Yl[tr][:, cols]); th, mg = fit(tsp(Xtr), tsp(Xtr.T.tocsr()), Y, M, torch.from_numpy(b0).to(DEV), lam)
    Zg = logit(th, tsp(X0[te]), tdev(ctx.M[te][:, cols])).cpu().numpy(); dif = []
    for i, e in enumerate(cols):
        lr = LogisticRegression(C=1 / (2 * 3.0), tol=1e-9, max_iter=5000).fit(sp.hstack([Xtr, sp.csr_matrix(ctx.M[tr][:, [e]])], format='csr'), Yl[tr][:, e])
        dif.append(float(np.abs(lr.decision_function(sp.hstack([X0[te], sp.csr_matrix(ctx.M[te][:, [e]])], format='csr')) - Zg[:, i]).max()))
    chk('GPU multi-output fit agrees with sklearn logistic regression at equal penalties', max(dif) < 0.1, f'max |logit difference| on test rows for 3 indications {max(dif):.3f} (intercept penalty 0.01 here, none in sklearn)')
    Pz = ctx.P2[:, ctx.pairs_f(S0f(ctx))] * 0; X1, b1 = ctx.X('h1', S0f(ctx), P=Pz); lam1 = torch.tensor([3.0, 3.0, 30.0], dtype=DT, device=DEV)[:, None].expand(3, len(cols)).contiguous()
    X1tr = X1[tr]; th1, _ = fit(tsp(X1tr), tsp(X1tr.T.tocsr()), Y, M, torch.from_numpy(b1).to(DEV), lam1)
    Z1 = logit(th1, tsp(X1[te]), tdev(ctx.M[te][:, cols])).cpu().numpy(); chk('H1 with the pair block zeroed reproduces the H0 scores', float(np.abs(Zg - Z1).max()) < 1e-4, f'max |logit difference| {float(np.abs(Zg - Z1).max()):.2e}')
    # subset of indications (every 20th): train-stage scores do not depend on test labels; planted terms are recovered when delta is large
    R0 = load_w('real_s0.pkl'); S0, _ = load_w('real_s0_sel.pkl'); keep = np.union1d(np.arange(0, d['nE'], 20), np.flatnonzero(d['tcnt'] >= 20)[:9]); ds = subcols(dict(d), keep)  # ponytail: keep >= 3 frequent indications so planted terms have a middle tertile
    ctx2 = Ctx(ds, tr); folds = make_folds(ds['fam'][tr], 9); Ya = train_only(ds, tr); rows_out = np.r_[te, ext]
    P = curveball(ctx2.P2[:, ctx2.pairs_f(S0['f'])], [tr, rows_out], 5)
    Rb = run_eval(ctx2, ds, Ya, folds, S0, P, te, cal=R0['cal'], extra=False, tag='selftest A')
    Y3 = Ya.copy(); Y3[rows_out] = np.random.default_rng(4).random((len(rows_out), len(keep))) < 0.3
    Rc = run_eval(ctx2, ds, Y3, folds, S0, P, te, cal=R0['cal'], extra=False, tag='selftest B')
    chk('train-stage scores do not depend on test or external labels', (dz := max(float(np.abs(np.asarray(Rb[g][k], float) - np.asarray(Rc[g][k], float)).max()) for g in ('Zc', 'Z') for k in Rb[g])) < 1e-4, f'max |score difference| {dz:.2e}; test and external labels replaced by random draws')
    p0 = np.clip(1 / (1 + np.exp(-R0['Zc']['h0'][:len(te)][:, keep].astype(np.float64))), 1e-9, 1 - 1e-9); p0f = np.zeros((ds['nF'], len(keep))); p0f[te] = p0; p0f[tr] = np.load(f'{WORK}/p_oof_s0.npy')[:, keep]; p0f = np.clip(p0f, 1e-9, 1 - 1e-9)
    rng = np.random.default_rng(6); terms, cnt = draw_terms(ds, ctx2, S0, 100, rng); delta, orc = solve_delta(p0f, cnt, te, terms, 0.3)
    chk('planted-term solver hits the target oracle Delta', abs(orc - 0.3) < 1e-3 or delta > 39.9, f'delta {delta:.2f}, oracle {orc:.4f}')
    rows = np.r_[tr, te]; lg = np.log(p0f / (1 - p0f)) + delta * cnt; Yp = np.zeros_like(ds['Y']); Yp[rows] = rng.random((len(rows), len(keep))) < 1 / (1 + np.exp(-lg[rows]))
    cbk, ranks = v_rank_collector(ctx2, terms); S1 = Sel(lh=S0['lh'], lm=S0['lm'], lp=np.full(5, 10.0), slp=S0['slp'], f=S0['f'], tabs=[])
    run_eval(ctx2, ds, Yp, folds, S1, P, te, cal=R0['cal'], extra=False, cb=cbk, tag='selftest planted'); rk, nv = ranks()
    chk('planted terms are recovered when delta is large', np.median(rk) <= 0.01 * nv and (rk <= 0.05 * nv).mean() > 0.5, f'oracle Delta {orc:.3f}, median rank {np.median(rk):.0f} of {nv}, share in the top 5% {(rk <= 0.05 * nv).mean():.2f}')
    open(f'{OUT}/selftest.txt', 'w').write('\n'.join(f'{"PASS" if ok else "FAIL"}  {n}  [{i}]' for n, ok, i in res) + f'\n{sum(ok for _, ok, _ in res)}/{len(res)} passed\n')
    progress(f'selftest {sum(ok for _, ok, _ in res)}/{len(res)}')


def S0f(ctx):
    return (5, 1) if (5, 1) in ctx.filters() else ctx.filters()[0]


# ====================================================================== report: section13.md, summary.md, README 13 and one figure; every number is read from the TSVs
def results_md():
    rd = lambda n: pd.read_csv(f'{OUT}/{n}', sep='\t') if os.path.exists(f'{OUT}/{n}') else None
    R, dec, sel, sj, bands = rd('results.tsv'), rd('decision.tsv'), rd('selection.tsv'), json.load(open(f'{OUT}/summary.json')), rd('bands.tsv')
    power, null, fnull, pf = rd('power.tsv'), rd('null.tsv'), rd('null_full_selection.tsv'), rd('pair_filters.tsv')
    q = lambda t, g, k: R[(R.table == t) & (R.group == g) & (R.quantity == k)].iloc[0]
    c4 = lambda r, dg=4: f'{r.point:+.{dg}f} [{r.lo:+.{dg}f}, {r.hi:+.{dg}f}]'
    sd = lambda r, dg=4: ' / '.join(f'{r[k]:+.{dg}f}' for k in ('s0', 's1', 's2'))
    md = lambda rows, heads: '| ' + ' | '.join(heads) + ' |\n|' + '---|' * len(heads) + '\n' + '\n'.join('| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows)
    dl, rh, Dd = q('main', 'all', 'Delta'), q('main', 'all', 'rho'), q('main', 'all', 'D (LL(H0+) - LL(baseline))')
    decision = dec[dec.criterion == 'decision'].iloc[0]; dec['pending'] = dec['pending'].fillna(False).astype(bool); crit = dec[dec.criterion.isin(list('abcdefg'))]
    interim = decision.statement.startswith('interim')
    KOR = {'combination-specific information exists': '조합 특이 정보가 있다', 'additive sufficient': '가산으로 충분하다', 'inconclusive': '결정 못 함'}
    holds = lambda r: '대기' if r.pending else ('성립' if r.holds else '불성립')
    L = ['### 13.14 결과 (모든 수는 `results/additivity/`의 TSV에서 만들었다)', '']
    if interim:
        L += [f'**중간 보고(규칙 (b)와 (g)는 반복을 돌리는 중이라 대기).** 처방당 로그우도 이득 Δ = {c4(dl)} nat (95% CI), 쌍 정보의 몫 ρ = {c4(rh)} (90% CI). 시드별 Δ {sd(dl)}. 규칙 (a), (c), (d), (e)와 (f)는 아래 표에 있다. 한계는 |ρ| <= {MARGIN:g}이다.', '']
    else:
        L += [f'**판정: {KOR[decision.statement]}.** 처방당 로그우도 이득 Δ = {c4(dl)} nat (95% CI), 쌍 정보의 몫 ρ = {c4(rh)} (90% CI). 시드별 Δ {sd(dl)}. 한계는 |ρ| <= {MARGIN:g}이다.', '']
    L += ['#### 13.14.1 자료와 선택', '',
          f'적응증 {sj["n_E"]:,}개(train 양성 1 이상)가 test 양성의 {100*sj["test_pos_share_in_E"]:.1f}%를 덮는다(나머지는 train 양성이 없는 적응증으로 H0과 H1에서 점수가 같아 Δ와 ρ에 0을 더한다). train {sj["n_train"]:,}, test {sj["n_test"]:,} 처방, test 계통 {sj["n_test_lineages"]:,}개.', '',
          md([[r.band, f'{r.n_indications:,}', f'{r.train_positives:,}', f'{r.test_positives:,}'] for r in bands.itertuples()], ['train 양성 구간', '적응증 수', 'train 양성 합', 'test 양성 합']), '',
          md([[r.seed, r.band, r.lam_herb, r.lam_meta, r.lam_pair, r.lam_pair_shuf, f'({r.pair_k}, {r.pair_lineages})', f'{r.calib_bins}/{r.calib_knots}', f'{r.max_grad_h1:.3g}', r.unconverged_h1] for r in sel.itertuples()],
             ['시드', '구간', 'λ_herb', 'λ_meta', 'λ_pair(H1)', 'λ_pair(H1shuf)', '쌍 문턱(k, 계통)', '보정기 구간/매듭', 'H1 최대 |기울기|', '수렴 못 한 적응증(H1)']), '',
          f'선택 시간은 시드당 {sel.selection_minutes.mean():.0f}분이다(`selection.tsv`). 격자 확장과 CV 곡선은 `selection_grid.tsv`, 쌍 문턱 후보의 CV는 `pair_filters.tsv`, 보정기 후보의 CV는 `calibrator_cv.tsv`에 있다.', '']
    L += ['#### 13.14.2 판정 규칙', '', md([[r.criterion, r.statement, holds(r), r.value] for r in crit.itertuples()], ['규칙', '내용', '결과', '값']), '']
    if len(sj) and sj.get('null_n'):
        L += [f'반합성 영 분포 {sj["null_n"]}회: 평균 {sj["null_mean"]:+.5f}, SD {sj["null_sd"]:.5f}, 평균 + 1.645 SD = {sj["null_threshold"]:+.5f}, 경험적 95 백분위수 {sj["null_p95"]:+.5f}. 한계 Δ(= {MARGIN:g} x D, D = {sj["dref"]:.4f} nat/처방) = {sj["margin_Delta"]:.5f}.', '']
    if not interim:
        L += ['판정: **' + KOR[decision.statement] + '**. ' + str(decision.value), '']
    L += ['#### 13.14.3 주 결과: 쌍 항이 더하는 정보', '',
          md([[lab, c4(q('LL', lab, 'LL per formula')), c4(q('share', lab, 'information share')), c4(q('AUC', lab, 'AUC per formula')), c4(q('AP', lab, 'AP per formula'))] for lab in ['baseline', 'baseline + m', 'H0', 'H0+', 'H1+']],
             ['모형', '처방당 LL [95% CI]', '정보의 몫 [95% CI]', '처방별 AUC [95% CI]', '처방별 AP [95% CI]']), '',
          '(부분 A: 기준선은 절편과 메타데이터만, "기준선 + m"은 여기에 monograph 개수 m을 더한 것, H0은 기록에서 학습한 약재 항, H0+와 H1+는 같은 보정기를 얹은 것이다. 정보의 몫 = (LL(모형) - LL(기준선)) / (-LL(기준선)). 두 약재 지식 정의는 경쟁하는 기전이 아니다.)', '',
          md([['Δ = LL(H1+) - LL(H0+)', c4(dl), sd(dl)], ['D = LL(H0+) - LL(기준선)', c4(Dd), sd(Dd)], ['ρ = Δ / D', c4(rh), sd(rh)]] +
             [[lab, c4(q('control', 'all', k)), sd(q('control', 'all', k))] for lab, k in [('H1+ - H1shuf+', 'H1+ - H1shuf+'), ('H1shuf+ - H0+', 'H1shuf+ - H0+'), ('H1 - H0 (보정기 전)', 'H1 - H0 (before the calibrator)')]] +
             [[f'처방별 {t}, H1+ - H0+', c4(q(t, 'H1+ - H0+', f'{t} per formula')), sd(q(t, 'H1+ - H0+', f'{t} per formula'))] for t in ('AUC', 'AP')], ['양', '값 [CI]', '시드 0 / 1 / 2']), '']
    L += ['**한계의 잣대(같은 척도).** H0+에서 한 블록을 뺄 때 줄어드는 로그우도이다.', '',
          md([[r.group.replace('dose-role block (H0+ - H0+ without it)', '용량 역할 블록(약재 x 최고 용량, 용량 있음 표지)').replace('m term (H0+ - H0+ without it)', 'm 항(monograph 개수)'), c4(r), ''] for r in R[(R.table == 'yardstick') & (R.quantity == 'm')].itertuples()] if False else
             [[('용량 역할 블록(약재 x 최고 용량, 용량 있음 표지)' if 'dose' in r.quantity else 'm 항(monograph 개수)') + (' / 한계(0.05 D)의 배수' if 'multiple' in r.quantity else ''), c4(r)] for r in R[R.table == 'yardstick'].itertuples()], ['블록', '처방당 LL 이득 [95% CI]']), '']
    sets_ = R[(R.table == 'sets') & (R.quantity == 'Delta')]
    L += ['#### 13.14.4 중첩 집합과 구간', '', '같은 맞춤에서 train 양성 수 기준 집합마다 Δ와 ρ를 냈다(부분집합이므로 집합끼리 겹친다; 구간은 서로소).', '',
          md([[r.group, f'{int(r.n):,}', c4(r), c4(q('sets', r.group, 'rho'))] for r in sets_.itertuples()], ['적응증 집합', 'test 처방', 'Δ [95% CI]', 'ρ [90% CI]']), '']
    if null is not None and len(null):
        L += ['#### 13.14.5 반합성 영 분포와 검출력', '', f'**영.** H0+가 만든 y*에서 파이프라인을 {len(null)}회 다시 돌린 Δ: 평균 {null.Delta.mean():+.5f}, SD {null.Delta.std():.5f}; H1+ - H1shuf+ 평균 {null.H1p_minus_H1shufp.mean():+.5f}.', '']
        if fnull is not None and len(fnull): L += [f'전체 재선택(쌍 문턱과 모든 격자 포함)을 한 영 반복 {len(fnull)}회의 Δ는 ' + ', '.join(f'{x:+.5f}' for x in fnull.Delta_full_selection) + f'이고, 부분 재선택 영 분포의 평균 +- 1.645 SD 안에 든 것은 {int(fnull.within_null_mean_1p645sd.sum())}회이다.', '']
    else: L += ['#### 13.14.5 반합성 영 분포와 검출력', '', '반복을 돌리는 중이다(규칙 (b)와 (g)는 대기).', '']
    if power is not None and len(power):
        L += [md([[int(r.K), f'{r.mult:g}x', f'{r.oracle_Delta:.5f}', f'{r.oracle_rho_pct_of_D:.3f}', f'{r.Delta:+.5f}', f'{r.detection_rate:.2f} ({int(round(r.detection_rate * r.replicates))}/{int(r.replicates)})', f'{r.top1pct:.1f}', f'{100 * r.median_pct_rank:.1f}%'] for r in power.itertuples()],
                  ['심은 항 수 K', '배율', '오라클 Δ', '오라클 ρ', '찾은 Δ(평균)', '검출 비율', '|v| 상위 1%에 든 심은 항', '심은 항의 |v| 순위 중앙값(백분율)']), '']
        if sj.get('detmin') is not None: L += [f'검출 비율 80% 이상인 가장 작은 오라클 ρ는 {sj["detmin"]:.3f}이다.', '']
    L += ['#### 13.14.6 약재 빈도, 조성이 다른 처방, 출처 분리', '',
          md([[r.group, f'{int(r.n):,}', c4(r), c4(q('frequency', r.group, 'rho'))] for r in R[(R.table == 'frequency') & (R.quantity == 'Delta')].itertuples()], ['약재 빈도 구분', '처방 수', 'Δ [95% CI]', 'ρ [90% CI]']), '',
          '**조성이 다른 처방.** test 처방을 train 처방과의 약재 Jaccard 최댓값의 10분위로 나눈 Δ이다(작을수록 train과 조성이 다르다). 판정 (d)는 가장 낮은 3분위를 쓴다.', '',
          md([[r.group, f'{int(r.n):,}', c4(r), c4(q('jaccard_decile', r.group, 'rho'))] for r in R[(R.table == 'jaccard_decile') & (R.quantity == 'Delta')].itertuples()] +
             [[g, f'{int(q("dissimilar", g, "Delta").n):,}', c4(q('dissimilar', g, 'Delta')), c4(q('dissimilar', g, 'rho'))] for g in ['lowest tertile of max Jaccard', 'max Jaccard < 0.5', 'max Jaccard < 0.3']], ['최댓값 구간', '처방 수', 'Δ [95% CI]', 'ρ [90% CI]']), '']
    if (R.table == 'books').any():
        L += ['**출처 분리.** 책 단위 5겹(벌점과 쌍 문턱은 실제 선택에 고정, 시드 0).', '', md([[g, f'{int(q("books", g, "Delta").n):,}', c4(q('books', g, 'Delta')), c4(q('books', g, 'rho'))] for g in R[R.table == 'books'].group.unique()], ['겹', 'test 처방 수', 'Δ [95% CI]', 'ρ [90% CI]']), '']
    em = lambda g, k: q('emergent', g, k)
    L += ['#### 13.14.7 발현 적응증', '',
          f'test 양성 {int(q("emergent", "all test positives", "emergent positives (count)").point):,}개 중 발현(e가 어느 구성 약재 monograph에도 없음)은 {100*q("emergent", "all test positives", "share of positives that are emergent").point:.1f}%이다.', '',
          md([[lab, c4(em(lab, 'AUC of emergent positives vs all negatives')), c4(em(lab, 'AUC of listed positives vs all negatives'))] for lab in ['H0+', 'H1+']] + [['H1+ - H0+', c4(em('H1+ - H0+', 'AUC of emergent positives')), '']], ['모형', '발현 양성의 처방별 AUC [95% CI]', '열거 양성의 처방별 AUC [95% CI]']), '',
          md([[lab, g, c4(q('emergent_LL', g, f'LL contribution of {lab_} per formula'))] for lab, lab_ in [('발현 양성', 'emergent positives'), ('열거 양성', 'listed positives'), ('음성', 'negatives')] for g in ['H0+', 'H1+', 'H1+ - H0+']], ['구성', '모형', '처방당 LL 기여 [95% CI]']), '']
    hx = lambda k: q('herb2', 'HERB 2.0', k)
    L += ['#### 13.14.8 HERB 2.0 보조 외부 점검(판정에 관여하지 않음)', '',
          f'KTKP와 중복되지 않는 HERB 2.0 처방 {sj["herb"]["formulas"]:,}개 중 적응증 집합에 양성이 하나 이상인 처방은 {sj["herb"]["formulas_with_positive_in_E"]:,}개이고, 적응증 대응이 닿은 (처방, 질병) 쌍은 {sj["herb"]["pairs_in_E"]:,}/{sj["herb"]["pairs_all"]:,}이다. 모형은 KTKP train으로 맞춘 그대로(처음 보는 책과 없는 용량은 영 열)이다.', '',
          md([['Δ', c4(hx('Delta')), sd(hx('Delta'))], ['D', c4(hx('D (LL(H0+) - LL(baseline))')), sd(hx('D (LL(H0+) - LL(baseline))'))], ['ρ', c4(hx('rho')), sd(hx('rho'))], ['H1+ - H1shuf+', c4(hx('H1+ - H1shuf+')), '']] +
             [[f'처방별 AUC, {lab}', c4(hx(f'AUC per formula ({lab})')), ''] for lab in ['baseline', 'H0+', 'H1+']], ['양', '값 [CI]', '시드 0 / 1 / 2']), '']
    tt = pd.read_csv(f'{OUT}/terms_top20_absv.tsv', sep='\t')
    tfm = lambda t: md([[f'{r.herb_i} + {r.herb_j}', r.indication, f'{r.v:+.2f}', f'{r.v_half1:+.2f} / {r.v_half2:+.2f}', f'{r.train_positives:.0f}/{r.train_formulas_with_pair}', f'{r.test_positives:.0f}/{r.test_formulas_with_pair}', f'{r.test_expected_H0plus:.2f}', '예' if r.emergent_for_pair else '아니오', '예' if r.replicates else '아니오'] for r in t.itertuples()],
                       ['약재 쌍', '적응증', 'v', '반쪽 1 / 2의 v', 'train 양성/처방', 'test 양성/처방', 'test H0+ 기댓값', '발현(두 약재 monograph에 없음)', '재현'])
    L += ['#### 13.14.9 가장 큰 |v| 항 20개와 훈련 안정 항', '', tfm(tt), '']
    if os.path.exists(f'{OUT}/terms_stable_positive.tsv'):
        t2 = pd.read_csv(f'{OUT}/terms_stable_positive.tsv', sep='\t'); L += [f'두 반쪽에서 부호가 같은 양의 항 중 v가 큰 30개(`terms_stable_positive.tsv`)에서 재현한 항은 {int(t2.replicates.sum())}개이다. 위 20개 중 재현한 항은 {int(tt.replicates.sum())}개이다.', '']
    L += ['#### 13.14.10 읽는 법과 한계', '',
          '- 이 시험은 문헌 기록의 패턴을 보며 약리 상승작용을 보지 않는다. 같은 약재 쌍이 서로 다른 처방 계통에서 반복해 같은 적응증과 함께 적혔다는 사실만 센다.',
          '- 심은 효과는 로짓에 더해지는 (쌍, 적응증) 항이고 H1이 그대로 담을 수 있는 형태이다. 검출력은 이 형태의 효과에 대한 것이다.',
          '- 한계 ±0.05(ρ)는 사용자 설계의 값이고 자료로 정한 동등 한계가 아니다. 용량 역할 블록과 m 항이 더하는 정보를 잣대로 함께 둔다.',
          '- H1shuf는 train 처방끼리, 나머지 처방끼리 섞어 행·열 합을 지키지만 계통 안의 쌍 묶음 구조는 섞으면서 사라진다.',
          '- 점검(`selftest.txt`): ' + (open(f'{OUT}/selftest.txt').read().strip().splitlines()[-1] if os.path.exists(f'{OUT}/selftest.txt') else '아직 없음') + '.', '']
    return '\n'.join(L)


def make_fig():
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    except ImportError:  # ponytail: the torch venv has no matplotlib; the figure is made later with another interpreter
        log('figure skipped: matplotlib is not installed for this interpreter')
        return
    R = pd.read_csv(f'{OUT}/results.tsv', sep='\t'); sj = json.load(open(f'{OUT}/summary.json'))
    nf, pf = f'{OUT}/null.tsv', f'{OUT}/planted.tsv'; null = pd.read_csv(nf, sep='\t') if os.path.exists(nf) else pd.DataFrame(); pl = pd.read_csv(pf, sep='\t') if os.path.exists(pf) else pd.DataFrame()
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
    sets = [('main', 'all', 'all test formulas'), ('dissimilar', 'lowest tertile of max Jaccard', 'lowest Jaccard tertile')] + [('sets', f'>= {t}', f'train positives >= {t}') for t in NESTED[1:]] + [('books', g, g) for g in R[R.table == 'books'].group.unique()] + [('herb2', 'HERB 2.0', 'HERB 2.0')]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    for a, qn, lab in [(ax[0], 'Delta', 'Delta (nats per formula)'), (ax[1], 'rho', 'rho')]:
        for i, (t, g, nm) in enumerate(sets):
            r = R[(R.table == t) & (R.group == g) & (R.quantity == qn)].iloc[0]; a.errorbar(r.point, -i, xerr=[[r.point - r.lo], [r.hi - r.point]], fmt='o', color='k', ms=3, lw=1)
        a.axvline(0, color='0.6', lw=0.6); a.set_yticks(-np.arange(len(sets))); a.set_yticklabels([x[2] for x in sets] if qn == 'Delta' else []); a.set_xlabel(lab)
    ax[1].axvspan(-MARGIN, MARGIN, color='0.9', zorder=0)
    if len(null): ax[2].scatter(np.zeros(len(null)), null.Delta, s=8, color='0.4')
    if len(pl):
        for i, ((K, m), g) in enumerate(pl[pl.mult == 1.0].groupby(['K', 'mult'])): ax[2].scatter(np.full(len(g), i + 1), g.Delta, s=8, color='k'); ax[2].scatter([i + 1], [g.oracle_Delta.mean()], marker='_', s=60, color='C3')
    ax[2].axhline(R[(R.table == 'main') & (R.quantity == 'Delta') & (R.group == 'all')].point.iloc[0], color='C0', lw=0.8)
    ax[2].set_xticks(range(1 + len(K_PLANTS))); ax[2].set_xticklabels(['null'] + [f'K={k}' for k in K_PLANTS]); ax[2].set_ylabel('Delta (nats per formula)'); ax[2].set_xlabel('replicates (planted: 1x the margin; red = oracle Delta)')
    fig.tight_layout(); fig.savefig(f'{OUT}/fig_additivity.png', dpi=200)


def stage_report():
    sec = decl_text() + '\n' + results_md()
    open(f'{OUT}/section13.md', 'w').write(sec)
    open(f'{OUT}/summary.md', 'w').write('# 조합 특이 정보 시험: 가산 H0 대 약재 쌍 H1 (요약; 자세한 선언은 README 13절)\n\n' + results_md().replace('### ', '## '))
    put_readme(sec); make_fig()
    progress('report written (section13.md, summary.md, README 13, fig_additivity.png not committed)')


if __name__ == '__main__':
    st, args = sys.argv[1], sys.argv[2:]
    {'inputs': stage_inputs, 'real': stage_real, 'halves': stage_halves, 'null': stage_null, 'fullnull': lambda r: stage_null(r, True), 'plant': stage_plant, 'books': stage_books,
     'score': lambda: stage_score(), 'report': lambda: stage_report(), 'selftest': lambda: stage_selftest(), 'declare': lambda: stage_declare()}[st](*args)
