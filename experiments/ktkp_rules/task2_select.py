#!/usr/bin/env python3
"""KTKP rule study, task 2: indication set Q -> formula selection, end to end over the full test pool, with many baselines and learners.

Tables, the lineage split, the (formula F, indication e) raw features, the out-of-fold corpus statistics and the pointwise learners are step3_models.py (imported, not re-implemented).
Design (README section 8):
  * query Q = a formula's documented indications inside the step-3 vocabulary (>= 5 train formulas), |Q| >= 2; graded relevance of F' = |ind(F') & Q| / |Q|, binary = covers all of Q;
  * every test query ranks all test formulas (the source formula included); all metrics over the full pool;
  * stage 1 = step-3 aggregation (mean p or sum log p of the step-3 pointwise model over Q), computed for the whole pool by matrix products;
  * stage 2 = 11 learners re-rank the stage-1 top K = 250; formulas below keep their stage-1 order;
  * train and validation queries get pools of the test pool's size (own lineage + random fill), so train, validation and test see the same K / pool;
  * leak control: a (query in group k, candidate in group j) pair uses reference groups other than {k, j} (blocks kk included) for both the statistics and the stage-1 model.
Stages (results/task2/_work): selftest | blocka --block B | stage1 --part choose|check|rows|captured | blockb --block B | blocka_e2e --block B --jobs lr|lgb | fit | ablate_e2e | ablate_rr | report
No network, no LLM. GPU: STEP3_DEVICE=gpu on the card in CUDA_VISIBLE_DEVICES; logistic regression and metrics on the CPU (STEP3_THREADS=4).
"""
import os, sys, json, time, argparse, itertools, glob, subprocess, io
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault('STEP3_DEVICE', 'gpu')
import numpy as np
import pandas as pd
import step3_models as s3            # tables, lineage split, raw features, OOF statistics, pointwise learners (one definition)

OUT = f'{HERE}/results/task2'
WORK = f'{OUT}/_work'
os.makedirs(WORK, exist_ok=True)
ES_SEED = int(os.environ.get('T2_ES_SEED', 0))             # draw of the validation (early-stopping) lineages; seed s of the fits uses draw s


def ws(seed):
    """Work directory of a validation-lineage draw (draw 0 lives in WORK itself); blocks, stage-1 matrices and decisions are shared in WORK."""
    return WORK if seed == 0 else f'{WORK}/es{seed}'


WS = ws(ES_SEED)
os.makedirs(WS, exist_ok=True)
SEED = s3.SEED
NGRP = 5                                                          # step-3 out-of-fold groups
K = 250                                                           # stage-1 shortlist size
spl, fam_id, Y, Yf, C, X = s3.spl, s3.fam_id, s3.Y, s3.Yf, s3.C, s3.X
nF, nV = s3.nF, s3.nV
NV = nV
TRN, TST = spl == 'train', spl == 'test'
KOR = s3.AF.book_class.values == 'Korean'
log = s3.log
CONFIG = dict(device=s3.DEVICE, host_threads=s3.THREADS, cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES', ''),
              cuda_device_order=os.environ.get('CUDA_DEVICE_ORDER', ''))


def groups_of_train(seed=0):
    """The 5 lineage groups of step 3's label_stats_oof (same permutation rule), -1 for test formulas."""
    fams = np.unique(fam_id[TRN])
    perm = np.random.default_rng(SEED + 31 * seed + 3).permutation(fams)
    fo = {f: j % NGRP for j, f in enumerate(perm)}
    return np.array([fo.get(f, -1) if t else -1 for f, t in zip(fam_id, TRN)])


GRP = groups_of_train(0)
QS = np.where(Y.sum(1) >= 2)[0]                                   # query formulas (train and test)
QSZ_ALL = Y.sum(1).astype(np.int32)
QPTR = np.r_[0, np.cumsum(QSZ_ALL)]                               # CSR of every formula's indication list (vocabulary indices)
QIDX = np.nonzero(Y)[1].astype(np.int32)
assert (np.nonzero(Y)[0] == np.repeat(np.arange(nF), QSZ_ALL)).all()

QSZ = QSZ_ALL                                                     # |Q| of every formula
POOL = int(TST.sum())
assert POOL == int((s3.spl == "test").sum())
TF, TEF = np.where(TRN)[0], np.where(TST)[0]                 # train / test formulas (index into the analysis set)
POSF = np.full(nF, -1); POSF[TF] = np.arange(len(TF))
QTR, QTE = QS[TRN[QS]], QS[TST[QS]]                          # train / test queries (|Q| >= 2 inside the vocabulary)


# ====================================================================== per-(Q,F) features and learners
FNAME = pd.read_csv(f'{HERE}/results/formula_lineage.tsv', sep='\t', usecols=['preCd', 'base_name'], dtype=str)
NREC = s3.AF.base_name.map(FNAME.base_name.value_counts()).values.astype(np.float32)   # records carrying the formula's name (all 20,120 records)
NBOOK = s3.AF.n_books.values.astype(np.float32)
XH = s3.XH
PROPS = np.asarray((XH @ s3.HF) / np.maximum(np.asarray(XH.sum(1)), 1), np.float32)     # share of herbs with each temperature / taste / meridian tag
LAYERS = ['pop', 'mono', 'dose', 'herb', 'cross', 'comp']
LAYER_NAMES = {'pop': 'frequency/popularity', 'mono': 'monograph match', 'dose': 'dose', 'herb': 'single-herb context',
               'cross': 'cross-herb (pair context)', 'comp': 'composition context'}
s3.COUNT_LIKE = tuple(s3.COUNT_LIKE) + ('cnt_',)                    # logistic regression takes log1p of the count-like columns


def seg_reduce(v, seg, op):
    if op == 'mean':
        s = np.add.reduceat(np.nan_to_num(v), seg); n = np.add.reduceat((~np.isnan(v)).astype(np.float32), seg)
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)
    if op == 'sum':
        return np.add.reduceat(np.nan_to_num(v), seg)
    return (np.fmax if op == 'max' else np.fmin).reduceat(v, seg)


def block_features(qid, fid, st, pwm):
    """Features for rows (query qid, candidate fid): step-3 pair features aggregated over e in Q.
    st = corpus statistics for the candidates; pwm = pointwise LightGBM (model B, set (a))."""
    ln = QSZ_ALL[qid]
    seg = np.r_[0, np.cumsum(ln)[:-1]]
    pos = np.arange(int(ln.sum())) - np.repeat(seg, ln)
    vv = QIDX[np.repeat(QPTR[qid], ln) + pos]
    ii = np.repeat(fid, ln)
    Xa, names, _ = s3.assemble(ii, vv, st, False)
    col = {n: Xa[:, j] for j, n in enumerate(names)}
    q = lambda n, op: seg_reduce(col[n], seg, op)
    cols = {}
    add = lambda layer, n, a: cols.__setitem__((layer, n), np.asarray(a, np.float32))
    for op in ('mean', 'min', 'max'):
        add('pop', f'ind_freq_{op}', q('ind_freq', op))
    add('pop', 'cnt_q_size', ln); add('pop', 'f_pop_records', NREC[fid]); add('pop', 'f_pop_books', NBOOK[fid])
    for lv in ('L1', 'L3'):
        cov = seg_reduce((col[f'agg_n_herbs_with_e_{lv}'] > 0).astype(np.float32), seg, 'sum')
        add('mono', f'cnt_cover_{lv}', cov); add('mono', f'cover_share_{lv}', cov / ln)
        add('mono', f'cnt_herbs_{lv}_mean', q(f'agg_n_herbs_with_e_{lv}', 'mean'))
    add('mono', 'cnt_herbs_L3_max', q('agg_n_herbs_with_e_L3', 'max'))
    add('dose', 'dose_sum_mean', q('dose_sum_with_e', 'mean')); add('dose', 'dose_sum_total', np.where(np.isnan(q('dose_sum_with_e', 'mean')), np.nan, seg_reduce(col['dose_sum_with_e'], seg, 'sum')))
    add('dose', 'dose_max_max', q('dose_max_with_e', 'max'))
    add('herb', 'agg_nmono_min_min', q('agg_nmono_min_with_e', 'min')); add('herb', 'agg_nmono_min_mean', q('agg_nmono_min_with_e', 'mean'))
    for op in ('mean', 'min', 'max'):
        add('herb', f'herb_rate_mean_{op}', q('herb_rate_mean', op))
    for op in ('mean', 'max'):
        add('herb', f'herb_rate_max_{op}', q('herb_rate_max', op))
    for j, n in enumerate(s3.HF_NAMES):
        add('herb', f'prop_{n}', PROPS[fid, j])
    for nm in ('pair_rate_mean', 'pair_rate_max'):
        for op in ('mean', 'max'):
            add('cross', f'{nm}_{op}', q(nm, op))
    for nm in ('ctx_knn20', 'eft_path_mean', 'eft_path_max'):
        for op in ('mean', 'max'):
            add('comp', f'{nm}_{op}', q(nm, op))
    add('comp', 'cnt_f_n_herbs', s3.NH[fid]); add('comp', 'f_earliest_year', s3.YEAR[fid]); add('comp', 'f_korean_book', s3.KOREAN[fid])
    # stacked pointwise model: probability that the pair (F', e) is documented
    logit = s3.predict('lgb', pwm, Xa)
    p = np.exp(-np.logaddexp(0, -logit))
    pw_mean, pw_min = seg_reduce(p, seg, 'mean'), seg_reduce(p, seg, 'min')
    cols[('pw', 'pw_mean_p')] = pw_mean.astype(np.float32); cols[('pw', 'pw_min_p')] = pw_min.astype(np.float32)
    keys = list(cols)
    F = np.column_stack([cols[k] for k in keys])
    return F, [k[1] for k in keys], [k[0] for k in keys]




def pointwise_model(Pm, st, seed=0):
    """Step 3's pointwise learner (LightGBM, model B, set (a)) trained on reference formulas Pm with their out-of-fold statistics."""
    r = s3.ROWS['a']
    sel = Pm[r['ii']]
    ii, vv, y = r['ii'][sel], r['vv'][sel], r['y'][sel]
    Xa, names, _ = s3.assemble(ii, vv, st, False)
    es = s3.inner_es_mask(ii, Pm, seed)
    m = s3.fit_model('lgb', Xa[~es], y[~es], Xa[es], y[es], names, s3.SEED + seed)
    return m, names




def group_sizes(qid_rows):
    """Run lengths of consecutive equal query ids (rows of a query are contiguous)."""
    b = np.r_[0, np.where(qid_rows[1:] != qid_rows[:-1])[0] + 1, len(qid_rows)]
    return np.diff(b)




def cols_for(d, upto=None, with_pw=True):
    """Column indices: raw layers up to and including `upto` (a layer name; None = all raw layers) plus the stacked pointwise columns."""
    keep = LAYERS if upto is None else LAYERS[:LAYERS.index(upto) + 1]
    return [j for j, l in enumerate(d.layers) if l in keep or (l == 'pw' and with_pw)]




LEARNERS = {            # name: (family, library / loss)
    'lr': ('pointwise, binary label', 'LogReg'), 'lgb_bin': ('pointwise, binary label', 'LightGBM binary'), 'cb_bin': ('pointwise, binary label', 'CatBoost Logloss'),
    'lr_graded': ('pointwise, graded label', 'LogReg (fractional label)'), 'lgb_xent': ('pointwise, graded label', 'LightGBM cross-entropy'),
    'cb_xent': ('pointwise, graded label', 'CatBoost CrossEntropy'),
    'xgb_pair': ('pairwise', 'XGBoost rank:pairwise'), 'cb_pairlogit': ('pairwise', 'CatBoost PairLogit'),
    'lgb_lambdarank': ('listwise', 'LightGBM lambdarank'), 'xgb_ndcg': ('listwise', 'XGBoost rank:ndcg'), 'cb_yetirank': ('listwise', 'CatBoost YetiRank'),
}


HP_GRID = {'small': dict(leaves=15, depth=4, C=0.1), 'default': dict(leaves=31, depth=6, C=1.0), 'large': dict(leaves=63, depth=8, C=10.0)}   # declared grid, chosen on validation


def hp_selected():
    """Learner -> hyper-parameter setting chosen on the draw-0 validation queries (default where no selection exists)."""
    f = f'{WORK}/hp_selected.json'
    return json.load(open(f)) if os.path.exists(f) else {}


class LRFrac(s3.LRModel):
    """Step-3 logistic regression with a fractional target r in [0,1]: every row counts r as a positive and 1-r as a negative (sample weights)."""
    C = 1.0

    def fit(self, Xf, r, names):
        self.cl = np.array([any(k in n for k in s3.COUNT_LIKE) for n in names])
        Z = self._log(Xf)
        self.mu = np.nan_to_num(np.nanmean(Z, 0)); self.sd = np.nanstd(Z, 0); self.sd[~(self.sd > 0)] = 1.0
        self.nanc = np.where(np.isnan(Xf).any(0))[0]
        self.names = list(names) + [names[j] + '__isnan' for j in self.nanc]
        Tm = self._tf(Xf)
        pos = r > 0
        from sklearn.linear_model import LogisticRegression
        self.clf = LogisticRegression(C=self.C, penalty='l2', solver='lbfgs', max_iter=200, tol=1e-4)
        self.clf.fit(np.vstack([Tm[pos], Tm]), np.r_[np.ones(int(pos.sum())), np.zeros(len(Tm))], sample_weight=np.r_[r[pos], 1.0 - r])
        self.coef = self.clf.coef_.ravel()
        return self


def fit_predict(name, d, rtr, res, Xcols, seed, nround=1000, es_rounds=50, hp='default'):
    """Fit one learner on the rows rtr (early stopping on the rows res) with feature columns Xcols; return a score function and a settings string.
    hp picks a setting of the declared grid (HP_GRID: tree size / regularisation); 'default' is the setting used since the first run."""
    import lightgbm as lgb
    G_ = HP_GRID[hp]
    tag = '' if hp == 'default' else f'; hp={hp}'
    Xtr, Xes = d.F[rtr][:, Xcols], d.F[res][:, Xcols]
    nm = [d.names[j] for j in Xcols]
    gtr, ges = group_sizes(d.qid[rtr]), group_sizes(d.qid[res])
    cnt_tr, cnt_es = d.c[rtr], d.c[res]
    maxc = int(d.c.max())
    if name in ('lr', 'lgb_bin', 'cb_bin'):
        kind = {'lr': 'lr', 'lgb_bin': 'lgb', 'cb_bin': 'cb'}[name]
        if hp == 'default':
            m = s3.fit_model(kind, Xtr, d.bin[rtr], Xes, d.bin[res], nm, s3.SEED + seed)
            return (lambda Xm: s3.predict(kind, m, Xm)), f'step-3 {kind} settings, binary label (covers all of Q)'
        if kind == 'lr':
            lm = LRFrac(); lm.C = G_['C']
            m = lm.fit(Xtr, d.bin[rtr].astype(np.float64), nm)
            return (lambda Xm: m.predict(Xm)), f'step-3 logistic regression settings, binary label (covers all of Q){tag}, C={G_["C"]}'
        if kind == 'lgb':
            m = s3.fit_model('lgb', Xtr, d.bin[rtr], Xes, d.bin[res], nm, s3.SEED + seed, extra=dict(num_leaves=G_['leaves']))
            return (lambda Xm: s3.predict('lgb', m, Xm)), f'step-3 lgb settings, binary label (covers all of Q){tag}, num_leaves={G_["leaves"]}'
        from catboost import CatBoostClassifier, Pool
        m = CatBoostClassifier(loss_function='Logloss', iterations=nround, learning_rate=0.12, depth=G_['depth'], l2_leaf_reg=3, border_count=128, random_seed=s3.SEED + seed,
                               verbose=0, allow_writing_files=False, early_stopping_rounds=es_rounds, use_best_model=True, task_type='GPU', devices='0')
        m.fit(Pool(Xtr, d.bin[rtr], feature_names=nm), eval_set=Pool(Xes, d.bin[res], feature_names=nm))
        return (lambda Xm: m.predict(Xm, prediction_type='RawFormulaVal')), f'step-3 cb settings, binary label (covers all of Q){tag}, depth={G_["depth"]}'
    if name == 'lr_graded':
        lm = LRFrac(); lm.C = G_['C']
        m = lm.fit(Xtr, d.rel[rtr].astype(np.float64), nm)
        return (lambda Xm: m.predict(Xm)), f'step-3 logistic regression settings, fractional label c/|Q| (weights){tag}' + ('' if hp == 'default' else f', C={G_["C"]}')
    if name == 'lgb_xent':
        p = dict(s3.LGB_PARAMS, objective='cross_entropy', seed=s3.SEED + seed, num_threads=s3.THREADS, device_type='gpu', gpu_platform_id=0, gpu_device_id=0, num_leaves=G_['leaves'])
        p.pop('force_row_wise', None); p.pop('deterministic', None)
        m = lgb.train(p, lgb.Dataset(Xtr, d.rel[rtr], feature_name=nm), nround, valid_sets=[lgb.Dataset(Xes, d.rel[res])],
                      callbacks=[lgb.early_stopping(es_rounds, verbose=False)])
        return (lambda Xm: m.predict(Xm, raw_score=True, num_threads=s3.THREADS)), f'step-3 LightGBM settings, cross-entropy on fractional label c/|Q|{tag}' + ('' if hp == 'default' else f', num_leaves={G_["leaves"]}')
    if name == 'cb_xent':
        from catboost import CatBoostClassifier, Pool
        m = CatBoostClassifier(loss_function='CrossEntropy', iterations=nround, learning_rate=0.12, depth=G_['depth'], l2_leaf_reg=3, border_count=128, random_seed=s3.SEED + seed,
                              verbose=0, allow_writing_files=False, early_stopping_rounds=es_rounds, use_best_model=True, task_type='GPU', devices='0')
        m.fit(Pool(Xtr, d.rel[rtr], feature_names=nm), eval_set=Pool(Xes, d.rel[res], feature_names=nm))
        return (lambda Xm: m.predict(Xm, prediction_type='RawFormulaVal')), f'step-3 CatBoost settings, GPU, CrossEntropy on fractional label c/|Q|{tag}' + ('' if hp == 'default' else f', depth={G_["depth"]}')
    if name == 'lgb_lambdarank':
        p = dict(s3.LGB_PARAMS, objective='lambdarank', metric='ndcg', eval_at=[10], label_gain=[float(i) for i in range(maxc + 1)], seed=s3.SEED + seed,
                 num_threads=s3.THREADS, device_type='gpu', gpu_platform_id=0, gpu_device_id=0, num_leaves=G_['leaves'])
        p.pop('force_row_wise', None); p.pop('deterministic', None)
        dtr = lgb.Dataset(Xtr, cnt_tr, group=gtr, feature_name=nm); dva = lgb.Dataset(Xes, cnt_es, group=ges, reference=dtr)
        m = lgb.train(p, dtr, nround, valid_sets=[dva], callbacks=[lgb.early_stopping(es_rounds, verbose=False)])
        return (lambda Xm: m.predict(Xm, num_threads=s3.THREADS)), f'step-3 LightGBM tree settings, lambdarank, linear label_gain, ndcg@10 early stopping{tag}' + ('' if hp == 'default' else f', num_leaves={G_["leaves"]}')
    if name in ('xgb_pair', 'xgb_ndcg'):
        import xgboost as xgb
        obj = 'rank:pairwise' if name == 'xgb_pair' else 'rank:ndcg'
        p = dict(objective=obj, eval_metric='ndcg@10', ndcg_exp_gain=False, eta=0.1, max_depth=G_['depth'], subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0,
                 min_child_weight=1.0, tree_method='hist', device='cuda', seed=s3.SEED + seed, nthread=s3.THREADS,
                 lambdarank_pair_method='mean' if name == 'xgb_pair' else 'topk', lambdarank_num_pair_per_sample=8 if name == 'xgb_pair' else 10)
        dtr = xgb.DMatrix(Xtr, cnt_tr.astype(np.float32), qid=np.repeat(np.arange(len(gtr)), gtr), feature_names=nm)
        dva = xgb.DMatrix(Xes, cnt_es.astype(np.float32), qid=np.repeat(np.arange(len(ges)), ges), feature_names=nm)
        m = xgb.train(p, dtr, nround, evals=[(dva, 'es')], early_stopping_rounds=es_rounds, verbose_eval=False)
        bi = m.best_iteration
        return (lambda Xm: m.predict(xgb.DMatrix(Xm, feature_names=nm), iteration_range=(0, bi + 1))), f'XGBoost {xgb.__version__} {obj} ({p["lambdarank_pair_method"]}, {p["lambdarank_num_pair_per_sample"]} pairs), linear gain, device cuda{tag}' + ('' if hp == 'default' else f', max_depth={G_["depth"]}')
    if name in ('cb_pairlogit', 'cb_yetirank'):
        from catboost import CatBoostRanker, Pool
        loss = 'PairLogit' if name == 'cb_pairlogit' else 'YetiRank'
        m = CatBoostRanker(loss_function=loss, eval_metric='NDCG:top=10', iterations=nround, learning_rate=0.12, depth=G_['depth'], l2_leaf_reg=3, border_count=128,
                           random_seed=s3.SEED + seed, verbose=0, allow_writing_files=False, early_stopping_rounds=es_rounds, use_best_model=True,
                           task_type='GPU', devices='0')
        gid_tr, gid_es = np.repeat(np.arange(len(gtr)), gtr), np.repeat(np.arange(len(ges)), ges)
        m.fit(Pool(Xtr, d.rel[rtr], group_id=gid_tr, feature_names=nm), eval_set=Pool(Xes, d.rel[res], group_id=gid_es, feature_names=nm))
        return (lambda Xm: m.predict(Xm)), f'CatBoost {loss}, GPU, relevance label c/|Q|, NDCG@10 early stopping{tag}' + ('' if hp == 'default' else f', depth={G_["depth"]}')
    raise ValueError(name)



# ====================================================================== metrics
DISC = 1.0 / np.log2(np.arange(2, 12))


def query_metrics(S, R, B, src, valid=None):
    """Per-query metrics for score matrix S (nq x N), graded relevance R, binary B, source column src (-1 if absent). valid: columns kept (rest dropped).
    Returns dict of arrays (NaN where undefined) and the random-order expectations. Ties in S are broken by the stored column order (a fixed random order)."""
    nq, N = S.shape
    if valid is None:
        valid = np.ones_like(S, bool)
    S = np.where(valid, S, -np.inf); R = np.where(valid, R, 0.0); B = B & valid
    Ne = valid.sum(1)
    order = np.argsort(-S, axis=1, kind='stable')
    Rs, Bs = np.take_along_axis(R, order, 1), np.take_along_axis(B, order, 1)
    dcg = (Rs[:, :10] * DISC).sum(1)
    idcg = (np.sort(R, 1)[:, ::-1][:, :10] * DISC).sum(1)
    okq = idcg > 0
    ndcg = np.where(okq, dcg / np.where(okq, idcg, 1), np.nan)
    rnd_ndcg = np.where(okq, np.cumsum(DISC)[np.minimum(Ne, 10) - 1] * R.sum(1) / Ne / np.where(okq, idcg, 1), np.nan)   # discount over min(10, Ne) positions
    Rt = B.sum(1)
    hits = np.cumsum(Bs, 1)
    ap = np.where(Rt > 0, (hits / np.arange(1, N + 1) * Bs).sum(1) / np.maximum(Rt, 1), np.nan)
    rec10 = np.where(Rt > 0, hits[:, 9] / np.maximum(Rt, 1), np.nan)
    H = np.cumsum(1.0 / np.arange(1, N + 1))[Ne - 1]
    ap_rnd = np.where(Rt > 0, (H + (Rt - 1) / np.maximum(Ne - 1, 1) * (Ne - H)) / Ne, np.nan)
    rank = np.argsort(order, 1)
    from scipy.special import gammaln
    half = (R >= 0.5) & valid                                  # formulas covering at least half of Q (added after review, round 1)
    m_half = half.sum(1)
    cover10 = np.where(m_half > 0, (Rs[:, :10] >= 0.5).any(1).astype(float), np.nan)
    kk = np.minimum(10, Ne)
    with np.errstate(all='ignore'):
        pnone = np.where(Ne - m_half >= kk, np.exp(gammaln(Ne - m_half + 1) - gammaln(Ne - m_half - kk + 1) - gammaln(Ne + 1) + gammaln(Ne - kk + 1)), 0.0)
    rnd_cover = np.where(m_half > 0, 1.0 - pnone, np.nan)
    has = src >= 0
    rank_src = np.where(has, rank[np.arange(nq), np.maximum(src, 0)] + 1.0, np.nan)
    hit = np.where(has, rank[np.arange(nq), np.maximum(src, 0)] < 10, False) & has
    hit &= valid[np.arange(nq), np.maximum(src, 0)] | ~has
    hit_rnd = np.where(has & valid[np.arange(nq), np.maximum(src, 0)], np.minimum(10, Ne) / Ne, 0.0)
    return dict(primary=ndcg - rnd_ndcg, ndcg10=ndcg, ndcg10_random=rnd_ndcg, map=ap, recall10=rec10, hit10_source=hit.astype(float), cover_half10=cover10, rank_source=rank_src,
                rnd=dict(primary=np.where(okq, 0.0, np.nan), map=ap_rnd, recall10=np.where(Rt > 0, np.minimum(10, Ne) / Ne, np.nan), hit10_source=hit_rnd, cover_half10=rnd_cover))


def boot_ci(vals, loc, W):
    ok = ~np.isnan(vals)
    Sm = np.bincount(loc, weights=np.where(ok, vals, 0), minlength=W.shape[1]); Nm = np.bincount(loc, weights=ok.astype(float), minlength=W.shape[1])
    b = (W @ Sm) / (W @ Nm)
    return float(vals[ok].mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def metric_selftest():
    # 1 query, 10 candidates, |Q|=2: relevance counts [2,1,0,...]; ranking the covering formula first gives 1, last gives a low value
    c = np.array([[2, 1] + [0] * 8]); R, B = c / 2.0, c == 2
    S = np.array([[9.0, 5, 1, 2, 0, 3, 1.5, 0.5, 2.5, 0.2]])
    m = query_metrics(S, R, B, np.array([0]))
    assert abs(m['ndcg10'][0] - 1.0) < 1e-9 and abs(m['map'][0] - 1.0) < 1e-9 and m['hit10_source'][0] == 1
    m2 = query_metrics(-S, R, B, np.array([0]))
    assert abs(m2['map'][0] - 1 / 10) < 1e-9 and m2['hit10_source'][0] == 1 and m2['ndcg10'][0] < 0.5
    # random expectations against Monte Carlo over random score orders (N=10: closed forms are exact, the average of 20000 draws must agree)
    rng = np.random.default_rng(0)
    M = query_metrics(rng.random((20000, 10)), np.tile(R, (20000, 1)), np.tile(B, (20000, 1)), np.zeros(20000, int))
    assert abs(np.nanmean(M['primary'])) < 5e-3                      # nDCG@10 minus its random expectation averages 0 under random scores
    assert abs(np.nanmean(M['map']) - m['rnd']['map'][0]) < 5e-3, (np.nanmean(M['map']), m['rnd']['map'])
    assert abs(np.nanmean(M['recall10']) - m['rnd']['recall10'][0]) < 1e-9
    # dropping columns via `valid` is the same as never having had them
    v = np.ones((1, 10), bool); v[0, 9] = False
    m3 = query_metrics(S, R, B, np.array([0]), v)
    assert abs(m3['ndcg10'][0] - 1.0) < 1e-9
    W = s3.boot_w(3, 200, 1)
    est, lo, hi = boot_ci(np.array([1.0, 1.0, 1.0]), np.array([0, 1, 2]), W)
    assert est == lo == hi == 1.0
    print('selftest ok')



def score_rows(fn, d, rmask, Xcols):
    return fn(d.F[rmask][:, Xcols]).astype(np.float32)



def progress(msg):
    with open(f'{OUT}/PROGRESS.txt', 'a') as f:
        f.write(f'{time.strftime("%H:%M")} {msg}\n')
    log('PROGRESS', msg)


# ====================================================================== validation lineages and pools
LARGE = 91                                                         # largest lineage in the test split (design D6b)
ES_SLACK = 1.1                                                     # validation lineages hold >= ES_SLACK x POOL formulas, so own-lineage members can be dropped from a pool and be replaced


def es_lineages(seed=0):
    """Early-stopping (validation) lineages of draw `seed`: train lineages no larger than the largest test lineage (LARGE; added after review, round 1: larger lineages
    would make the own-lineage share of a validation pool incomparable with the test pools), in the seeded permutation, until they hold >= ES_SLACK x POOL train formulas."""
    cnt = np.bincount(fam_id[TRN], minlength=fam_id.max() + 1)
    lin = np.unique(fam_id[TRN])
    lin = lin[cnt[lin] <= LARGE]
    perm = np.random.default_rng(SEED + 17 * seed + 5).permutation(lin)
    cum = np.cumsum(cnt[perm])
    k = int(np.searchsorted(cum, int(np.ceil(ES_SLACK * POOL)))) + 1
    return perm[:k], int(cum[k - 1]), len(np.unique(fam_id[TRN]))


ES_L, ES_N, N_LIN = es_lineages(ES_SEED)
LSZ = np.bincount(fam_id, minlength=fam_id.max() + 1)[fam_id]      # lineage size (formulas of the analysis set) of every formula
ES_F = np.isin(fam_id, ES_L) & TRN                            # validation formulas
QES, QTRN = QTR[ES_F[QTR]], QTR[~ES_F[QTR]]                  # validation / training queries


OWN_TARGET = LSZ[QTE]                                              # own-lineage sizes of the test queries: the test pool holds the whole lineage


def build_pools():
    """Per-query pools of POOL formulas: a part of the query's own lineage (source included) + random fill from the other eligible formulas (fixed seed per query).
    Own-lineage matching (added after review, round 1): within a role (training or validation queries) the queries are ordered by the size of their own lineage and each gets the
    own-lineage count that the test queries have at the same quantile (min of that count and the lineage size; the source always stays), so the distribution of the own-lineage share
    in the pools equals the test distribution (the test pool holds the whole lineage of every test query). Train lineages are larger than test lineages, so own-lineage members are
    subsampled. Training queries: eligible = train formulas outside the validation lineages. Validation queries: eligible = validation formulas.
    The test pool is all test formulas in a fixed random column order (columns of every method's score matrix follow it)."""
    out = {}
    tsorted = np.sort(OWN_TARGET)
    for role, qs, elig in (('train', QTRN, TRN & ~ES_F), ('es', QES, ES_F)):
        eidx = np.where(elig)[0]
        own_n = np.bincount(fam_id[eidx], minlength=fam_id.max() + 1)[fam_id[qs]]
        tie = np.random.default_rng([SEED, 4245, len(qs)] + ([ES_SEED] if ES_SEED else [])).random(len(qs))
        order = np.lexsort((tie, own_n))
        ranks = np.empty(len(qs), np.int64); ranks[order] = np.arange(len(qs))
        target = tsorted[np.minimum(((ranks + 0.5) / len(qs) * len(tsorted)).astype(int), len(tsorted) - 1)]
        pools = np.empty((len(qs), POOL), np.int32)
        for i, q in enumerate(qs):
            same = fam_id[eidx] == fam_id[q]
            own, rest = eidx[same], eidx[~same]
            rng = np.random.default_rng([SEED, 4242, int(q)] + ([ES_SEED] if ES_SEED else []))
            t = int(target[i])
            if len(own) > t:
                others = own[own != q]
                own = np.concatenate([[q], rng.choice(others, t - 1, replace=False)]).astype(own.dtype)
            p = np.concatenate([own, rest[rng.choice(len(rest), POOL - len(own), replace=False)]])
            pools[i] = p[rng.permutation(POOL)]
        out[role] = pools
    out['test'] = TEF[np.random.default_rng([SEED, 4243]).permutation(POOL)]
    return out


def pool_check(pools):
    rows = []
    for role, qs in (('train', QTRN), ('es', QES)):
        P = pools[role]
        elig = (TRN & ~ES_F) if role == 'train' else ES_F
        assert P.shape == (len(qs), POOL) and elig[P].all()
        assert all(len(np.unique(p)) == POOL for p in P[::50])
        own = fam_id[P] == fam_id[qs][:, None]
        assert (P == qs[:, None]).any(1).all(), 'source formula must be in its own pool'
        big = LSZ[qs] > LARGE
        rows.append(dict(role=role, queries=len(qs), pool=POOL, own_lineage_share=float(own.mean()), own_members_mean=float(own.sum(1).mean()), own_members_p50=float(np.median(own.sum(1))), own_members_p90=float(np.percentile(own.sum(1), 90)), own_lineage_share_excl_queries_in_lineages_gt_91=float(own[~big].mean()),
                         own_lineage_share_only_queries_in_lineages_gt_91=float(own[big].mean()) if big.any() else np.nan, share_queries_in_lineages_gt_91=float(big.mean()),
                         eligible_formulas=int(elig.sum())))
    own = fam_id[pools['test']][None, :] == fam_id[QTE][:, None]
    assert (pools['test'][None, :] == QTE[:, None]).any(1).all()
    big = LSZ[QTE] > LARGE
    rows.append(dict(role='test', queries=len(QTE), pool=POOL, own_lineage_share=float(own.mean()), own_members_mean=float(own.sum(1).mean()), own_members_p50=float(np.median(own.sum(1))), own_members_p90=float(np.percentile(own.sum(1), 90)), own_lineage_share_excl_queries_in_lineages_gt_91=float(own[~big].mean()),
                     own_lineage_share_only_queries_in_lineages_gt_91=float(own[big].mean()) if big.any() else np.nan, share_queries_in_lineages_gt_91=float(big.mean()), eligible_formulas=POOL))
    assert not (ES_F[QTRN]).any() and not (ES_F[pools['train']]).any(), 'validation lineages must be absent from training queries and training pools'
    assert (pools['es'][:, :1] >= 0).all() and ES_F[pools['es']].all() and not TST[pools['train']].any()
    return pd.DataFrame(rows)


# ====================================================================== blocks: stage-1 scores for the whole pool (pass a), features for the shortlist (pass b)
def blocks():
    return ['test'] + [f'{j}{k}' for j, k in itertools.combinations_with_replacement(range(NGRP), 2)]


def block_sets(b):
    if b == 'test':
        return TRN.copy(), TST.copy(), None
    j, k = int(b[0]), int(b[1])
    return TRN & ~np.isin(GRP, [j, k]), TRN & np.isin(GRP, [j, k]), (j, k)


def leak_assert(b, Pm, Em, jk):
    """Reference groups do not overlap {k, j}; the test reference is train only; targets are exactly the groups j and k (or the test set)."""
    if b == 'test':
        assert not (Pm & ~TRN).any() and not (Pm & TST).any() and int(Pm.sum()) == int(TRN.sum()) and (Em == TST).all()
    else:
        assert not (Pm & np.isin(GRP, jk)).any() and not (Pm & ~TRN).any() and (Em == (TRN & np.isin(GRP, jk))).all() and not (Pm & Em).any()
    return dict(block=b, reference=int(Pm.sum()), targets=int(Em.sum()), reference_in_groups_j_k=0, reference_outside_train=0, ok=True)


def logit_matrix(pwm, st, cand, chunk=500):
    out = np.empty((len(cand), NV), np.float32)
    for a in range(0, len(cand), chunk):
        e = cand[a:a + chunk]
        X, _, _ = s3.assemble(np.repeat(e, NV), np.tile(np.arange(NV), len(e)), st, False)
        out[a:a + chunk] = s3.predict('lgb', pwm, X).reshape(len(e), NV)
    return out


def aggregate(qs, logit):
    """Stage-1 aggregations for queries qs over candidates with the given logits (candidates x vocabulary): mean p and sum log p over Q."""
    Qm = Yf[qs].astype(np.float32)
    p = 1.0 / (1.0 + np.exp(-logit)); lp = -np.logaddexp(0, -logit)
    return (Qm @ p.T) / QSZ[qs][:, None], Qm @ lp.T


def run_blocka(b):
    t = time.time()
    Pm, Em, jk = block_sets(b)
    info = leak_assert(b, Pm, Em, jk)
    st = s3.label_stats_oof(Pm, Em, 0)
    pwm, names = pointwise_model(Pm, st)
    pwm.save_model(f'{WORK}/pw_{b}.txt')
    cand = np.where(Em)[0]
    logit = logit_matrix(pwm, st, cand)
    out = {}
    if b == 'test':
        out['q'], out['c'] = QTE, cand
        out['mean'], out['logsum'] = aggregate(QTE, logit)
        np.save(f'{WORK}/logit_test.npy', logit)
        # full-pool one-stage baselines that need the reference: HEPM enrichment and case-based
        H = np.empty_like(logit)
        for a in range(0, len(cand), 500):
            e = cand[a:a + 500]
            H[a:a + 500] = s3.hyper_scores(Pm, np.repeat(e, NV), np.tile(np.arange(NV), len(e))).reshape(len(e), NV)
        out['hepm'] = Yf[QTE].astype(np.float32) @ H.T
        out['cbr'] = case_based(QTE, cand, Pm)
    else:
        j, k = jk
        for qg, cg in ((k, j), (j, k)) if j != k else ((k, k),):
            qs = QTR[GRP[QTR] == qg]
            cm = np.where(Em & (GRP == cg))[0]
            sub = np.searchsorted(cand, cm)
            m, l = aggregate(qs, logit[sub])
            out[f'q{qg}c{cg}_q'], out[f'q{qg}c{cg}_c'], out[f'q{qg}c{cg}_mean'], out[f'q{qg}c{cg}_logsum'] = qs, cm, m, l
    np.savez(f'{WORK}/a_{b}.npz', **out)
    json.dump(info, open(f'{WORK}/leak_{b}.json', 'w'))
    log(f'block a {b} done ({time.time()-t:.0f}s)')


def case_based(qs, cand, Pm, top=20):
    """Case-based baseline over the whole pool: weight = Jaccard of indication sets to the `top` most similar reference formulas; score = sum(weight x herb Jaccard)."""
    import scipy.sparse as sp
    P = np.where(Pm)[0]
    Qm = Yf[qs].astype(np.float32)
    inter = Qm @ Yf[P].T
    Ji = inter / np.maximum(Qm.sum(1)[:, None] + Yf[P].sum(1)[None, :] - inter, 1)
    idx = np.argpartition(-Ji, top - 1, axis=1)[:, :top]
    w = np.take_along_axis(Ji, idx, 1)
    Wm = sp.csr_matrix((w.ravel(), (np.repeat(np.arange(len(qs)), top), P[idx].ravel())), shape=(len(qs), nF))
    return np.asarray(Wm @ s3.G['J'][:, cand], np.float32)


def load_stage1():
    """Stage-1 score matrices: train queries x train formulas (both aggregations) and the test arrays."""
    nq, nt = len(QTR), len(TF)
    posq = np.full(nF, -1); posq[QTR] = np.arange(nq)
    Sm, Sl = np.full((nq, nt), np.nan, np.float32), np.full((nq, nt), np.nan, np.float32)
    for b in blocks()[1:]:
        z = np.load(f'{WORK}/a_{b}.npz')
        for key in {k.split('_')[0] for k in z.files}:
            ix = np.ix_(posq[z[f'{key}_q']], POSF[z[f'{key}_c']])
            Sm[ix], Sl[ix] = z[f'{key}_mean'], z[f'{key}_logsum']
    assert not np.isnan(Sm).any() and not np.isnan(Sl).any(), 'missing stage-1 blocks'
    z = np.load(f'{WORK}/a_test.npz')
    assert (z['q'] == QTE).all()
    return posq, Sm, Sl, z


def counts(qs, pool_ids):
    """|ind(F') & Q| for queries qs and pool formulas (rows of pool_ids; or one shared pool)."""
    Qm = Yf[qs].astype(np.float32)
    if pool_ids.ndim == 1:
        return np.rint(Qm @ Yf[pool_ids].T).astype(np.int16)
    out = np.empty(pool_ids.shape, np.int16)
    for a in range(0, len(qs), 200):
        full = Qm[a:a + 200] @ Yf[TF].T
        out[a:a + 200] = np.rint(np.take_along_axis(full, POSF[pool_ids[a:a + 200]], 1)).astype(np.int16)
    return out


def captured_fraction(S, c, qsz, k=K):
    """Per query: graded relevance mass inside the stage-1 top k over the whole pool mass; mean over queries."""
    top = np.argpartition(-S, k - 1, axis=1)[:, :k]
    rel = c / qsz[:, None]
    return float((np.take_along_axis(rel, top, 1).sum(1) / rel.sum(1)).mean())


def stage1(part):
    pools = build_pools()
    chk = pool_check(pools)
    chk.insert(0, 'es_draw', ES_SEED)
    posq, Sm, Sl, zt = load_stage1()
    S = {'mean_p': Sm, 'sum_logp': Sl}
    tpos = np.searchsorted(TEF, pools['test'])                     # test formulas in test-pool column order
    if part == 'check':                                            # other draws: log the captured mass of both aggregations (the choice stays the draw-0 decision)
        rows = []
        for role, qs in (('train', QTRN), ('validation', QES)):
            P = pools['train' if role == 'train' else 'es']
            c = counts(qs, P)
            for a, M_ in S.items():
                rows.append(dict(es_draw=ES_SEED, role=role, aggregation=a, K=K, pool=POOL, captured_relevance_mass=captured_fraction(np.take_along_axis(M_[posq[qs]], POSF[P], 1), c, QSZ[qs]), queries=len(qs)))
        pd.DataFrame(rows).to_csv(f'{WS}/choice_check.tsv', sep='\t', index=False, float_format='%.5g')
        chk.to_csv(f'{WS}/pool_check.tsv', sep='\t', index=False, float_format='%.5g')
        progress(f'stage-1 choice check on validation draw {ES_SEED} (choice stays mean_p from draw 0): ' + ', '.join(f'{r["role"]} {r["aggregation"]} {r["captured_relevance_mass"]:.4f}' for r in rows) +
                 '; pools: ' + '; '.join(f'{r.role} own-lineage share {r.own_lineage_share:.4f}' for r in chk.itertuples()))
        return
    if part == 'choose':
        assert ES_SEED == 0, 'the aggregation is chosen once, on the draw-0 validation queries'
        rows = []
        cs = {}
        for role, qs in (('train', QTRN), ('validation', QES)):
            P = pools['train' if role == 'train' else 'es']
            c = counts(qs, P)
            for a, M in S.items():
                g = np.take_along_axis(M[posq[qs]], POSF[P], 1)
                cs[(role, a)] = captured_fraction(g, c, QSZ[qs])
                rows.append(dict(role=role, aggregation=a, K=K, pool=POOL, captured_relevance_mass=cs[(role, a)], queries=len(qs)))
        # monograph lookup: tie direction (formula size) fixed on training queries only
        cov = (s3.PT['CNT3'] > 0).astype(np.float32)
        qs, P = QTRN[:1500], pools['train'][:1500]
        cvm = np.take_along_axis(Yf[qs].astype(np.float32) @ cov[TF].T, POSF[P], 1)
        c = counts(qs, P)
        tb = {lab: float(np.nanmean(pool_metrics(cvm * 1000 + d * s3.NH[P] * 0.01, c, QSZ[qs], np.full(len(qs), -1))['primary'])) for lab, d in (('smaller_first', -1), ('larger_first', 1))}
        tb['chosen'] = 'smaller_first' if tb['smaller_first'] >= tb['larger_first'] else 'larger_first'
        json.dump(tb, open(f'{WORK}/tiebreak.json', 'w'))
        choice = 'mean_p' if cs[('validation', 'mean_p')] >= cs[('validation', 'sum_logp')] else 'sum_logp'
        json.dump(dict(chosen=choice, rule='larger mean per-query share of graded relevance mass inside the stage-1 top 250 on the validation queries (ties: mean_p)',
                       validation={a: cs[('validation', a)] for a in S}), open(f'{WORK}/aggregator_choice.json', 'w'))
        pd.DataFrame(rows).to_csv(f'{WORK}/captured_train_validation.tsv', sep='\t', index=False, float_format='%.5g')
        chk.to_csv(f'{OUT}/pool_check.tsv', sep='\t', index=False, float_format='%.5g')
        progress(f'stage 1 choice (validation only): {choice}; captured mass at K=250 on validation queries: ' + ', '.join(f'{a} {cs[("validation", a)]:.4f}' for a in S) +
                 '; train queries: ' + ', '.join(f'{a} {cs[("train", a)]:.4f}' for a in S) +
                 f'. Pools: ' + '; '.join(f'{r.role} size {r.pool} own-lineage share {r.own_lineage_share:.4f}' for r in chk.itertuples()))
        return
    choice = json.load(open(f'{WORK}/aggregator_choice.json'))['chosen']
    M, Mt = S[choice], (zt['mean'] if choice == 'mean_p' else zt['logsum'])
    rng = np.random.default_rng([SEED, 4244] + ([ES_SEED] if ES_SEED else []))
    R = {k: [] for k in ('qid', 'fid', 'c', 'role', 'pos', 's1')}
    ev = {}
    for role, qs, P, rl in (('train', QTRN, pools['train'], 0), ('es', QES, pools['es'], 1), ('test', QTE, None, 2)):
        if role == 'test' and ES_SEED > 0:                         # the test rows (and their order) are the draw-0 rows: the test side does not depend on the validation draw
            z0 = np.load(f'{WORK}/rows.npz'); m0 = z0['role'] == 2
            for k in R:
                R[k].append(z0[k][m0])
            continue
        if role == 'test':
            g = Mt[:, tpos]
            c = counts(QTE, pools['test']); P = np.tile(pools['test'], (len(QTE), 1))
        else:
            g = np.take_along_axis(M[posq[qs]], POSF[P], 1)
            c = counts(qs, P)
        top = np.argpartition(-g, K - 1, axis=1)[:, :K]
        for i in range(len(qs)):
            top[i] = top[i][rng.permutation(K)]
        R['qid'].append(np.repeat(qs, K)); R['fid'].append(np.take_along_axis(P, top, 1).ravel()); R['c'].append(np.take_along_axis(c, top, 1).ravel())
        R['role'].append(np.full(len(qs) * K, rl, np.int8)); R['pos'].append(top.ravel().astype(np.int32)); R['s1'].append(np.take_along_axis(g, top, 1).ravel())
        if role != 'train':
            ev[role] = dict(qid=qs, pool=P, c=c, s1=g)
    np.savez(f'{WS}/rows.npz', **{k: np.concatenate(v) for k, v in R.items()})
    cc, qq, rr = np.concatenate(R['c']), np.concatenate(R['qid']), np.concatenate(R['role'])
    open(f'{OUT}/train_binary_positives{"" if ES_SEED == 0 else f"_es{ES_SEED}"}.txt', 'w').write(f'training rows {int((rr == 0).sum())}; binary positives (covers all of Q) {int(((cc == QSZ[qq]) & (rr == 0)).sum())}\n')
    np.savez(f'{WS}/val_eval.npz', **ev['es'], s1_mean=np.take_along_axis(Sm[posq[QES]], POSF[pools['es']], 1), s1_logsum=np.take_along_axis(Sl[posq[QES]], POSF[pools['es']], 1))
    if ES_SEED > 0:
        log(f'stage 1 rows saved for validation draw {ES_SEED}: {sum(len(x) for x in R["qid"])} rows')
        return
    np.savez(f'{WORK}/test_eval.npz', qid=QTE, pool=pools['test'], c=ev['test']['c'][:, :], s1=ev['test']['s1'], s1_mean=zt['mean'][:, tpos], s1_logsum=zt['logsum'][:, tpos],
             hepm=zt['hepm'][:, tpos], cbr=zt['cbr'][:, tpos])
    log(f'stage 1 rows saved: {sum(len(x) for x in R["qid"])} rows')


def captured_test():
    """Test captured mass (labels used only here and in the report, after the choice was written and the code committed)."""
    z = np.load(f'{WORK}/test_eval.npz'); cz = json.load(open(f'{WORK}/aggregator_choice.json'))
    rows = []
    for a, k in (('mean_p', 's1_mean'), ('sum_logp', 's1_logsum')):
        rows.append(dict(role='test', aggregation=a, K=K, pool=POOL, captured_relevance_mass=captured_fraction(z[k], z['c'], QSZ[z['qid']]), queries=len(z['qid'])))
    v = np.load(f'{WORK}/val_eval.npz')
    for a, k in (('mean_p', 's1_mean'), ('sum_logp', 's1_logsum')):
        rows.append(dict(role='validation', aggregation=a, K=K, pool=POOL, captured_relevance_mass=captured_fraction(v[k], v['c'], QSZ[v['qid']]), queries=len(v['qid'])))
    tr = pd.read_csv(f'{WORK}/captured_train_validation.tsv', sep='\t')
    df = pd.concat([tr[tr.role == 'train'], pd.DataFrame(rows)]).reset_index(drop=True)
    df['chosen'] = df.aggregation == cz['chosen']
    df.to_csv(f'{OUT}/stage1_captured_mass.tsv', sep='\t', index=False, float_format='%.5g')
    progress('stage 1 done; captured relevance mass at K=250 (' + cz['chosen'] + ' chosen on validation): ' +
             '; '.join(f'{r.role} {r.aggregation} {r.captured_relevance_mass:.4f}' for r in df.itertuples()))


def run_blockb(b):
    """Features of the shortlist rows of this block (same statistics and stage-1 model as pass a)."""
    import lightgbm as lgb
    t = time.time()
    z = np.load(f'{WS}/rows.npz')
    Pm, Em, jk = block_sets(b)
    leak_assert(b, Pm, Em, jk)
    if b == 'test':
        sel = z['role'] == 2
    else:
        j, k = jk
        gq, gf = GRP[z['qid']], GRP[z['fid']]
        sel = (z['role'] < 2) & (((gq == j) & (gf == k)) | ((gq == k) & (gf == j)))
    rows = np.where(sel)[0]
    st = s3.label_stats_oof(Pm, Em, 0)
    pwm = lgb.Booster(model_file=f'{WORK}/pw_{b}.txt')
    F, fn, fl = block_features(z['qid'][rows], z['fid'][rows], st, pwm)
    np.savez(f'{WS}/feat_{b}.npz', rows=rows, F=F, names=np.array(fn), layers=np.array(fl))
    log(f'block b {b} done: {F.shape} ({time.time()-t:.0f}s)')


# ====================================================================== stage 2 data and metrics
LAYER_OVERRIDE = {'f_earliest_year': 'pop', 'f_korean_book': 'pop'}      # formula metadata belongs to layer 1 (README 8.3)


class Data2:
    def __init__(self):
        z = np.load(f'{WS}/rows.npz')
        self.qid, self.fid, self.c, self.role, self.pos, self.s1 = z['qid'], z['fid'], z['c'].astype(np.int32), z['role'], z['pos'], z['s1']
        parts = [np.load(f) for f in sorted(glob.glob(f'{WS}/feat_*.npz'))]
        n = len(self.qid)
        self.F = np.full((n, parts[0]['F'].shape[1]), np.nan, np.float32)
        done = np.zeros(n, bool)
        for p in parts:
            assert not done[p['rows']].any()
            self.F[p['rows']] = p['F']; done[p['rows']] = True
        assert done.all(), f'{(~done).sum()} rows without features'
        self.names = list(parts[0]['names'])
        self.layers = [LAYER_OVERRIDE.get(nm, l) for nm, l in zip(self.names, parts[0]['layers'])]
        self.qsz = QSZ[self.qid]
        self.rel, self.bin = self.c / self.qsz, self.c == self.qsz
        self.nq = n // K
        self.q1 = self.qid[::K]
        assert (self.qid.reshape(-1, K) == self.q1[:, None]).all()
        self.qrole = self.role[::K]


def two_stage_scores(S1, pos, s2):
    """Full-pool scores: the K re-ranked formulas (columns `pos`, learner scores s2) above everything else, which keeps its stage-1 order."""
    nq = S1.shape[0]
    rank1 = np.argsort(np.argsort(-S1, axis=1, kind='stable'), axis=1)
    final = -rank1.astype(np.float64)
    rk2 = np.argsort(np.argsort(-s2, axis=1, kind='stable'), axis=1)
    final[np.arange(nq)[:, None], pos] = 1e6 - rk2
    return final


def pool_metrics(S, c, qsz, src, valid=None):
    assert (S.shape[1] if valid is None else valid.sum(1).min()) >= 10
    return query_metrics(S, c / qsz[:, None], c == qsz[:, None], src, valid)


def val_primary(d, sc_es):
    v = np.load(f'{WS}/val_eval.npz')
    ch = json.load(open(f'{WORK}/aggregator_choice.json'))['chosen']
    S1 = v['s1_mean'] if ch == 'mean_p' else v['s1_logsum']
    m = d.role == 1
    F = two_stage_scores(S1, d.pos[m].reshape(-1, K), sc_es.reshape(-1, K))
    return float(np.nanmean(pool_metrics(F, v['c'], QSZ[v['qid']], np.full(len(v['qid']), -1))['primary']))


def do_fit(jobs, seed, ablate=False, grid=None):
    """Fit the learners. grid = a setting name: grid mode (draw 0, model seed 0 only; saves the validation score, no predictions) for the hyper-parameter selection;
    otherwise every learner uses the setting selected on validation (hp_selected.json; 'default' if none)."""
    assert seed == ES_SEED, 'fit seed s must run with T2_ES_SEED=s (seed s = validation draw s + model seed s)'
    if grid:
        assert seed == 0 and not ablate
    d = Data2()
    rtr, res, rte = d.role == 0, d.role == 1, d.role == 2
    log(f'train rows {int(rtr.sum())} ({int(rtr.sum()) // K} queries), validation rows {int(res.sum())}, test rows {int(rte.sum())}')
    sel = hp_selected()
    for name in jobs:
        t = time.time()
        hp = grid or sel.get(name, 'default')
        for step in (LAYERS if ablate else [None]):
            cols = cols_for(d, step, with_pw=not ablate)
            fn, settings = fit_predict(name, d, rtr, res, cols, seed, hp=hp)
            sc_es = score_rows(fn, d, res, cols)
            if grid:
                json.dump(dict(learner=name, hp=hp, val_primary=val_primary(d, sc_es), settings=settings), open(f'{WORK}/grid_{name}_{hp}.json', 'w'))
                log(f'grid {name} {hp}: validation primary {val_primary(d, sc_es):.4f} ({time.time()-t:.0f}s) {settings}')
                continue
            sc_te = score_rows(fn, d, rte, cols)
            tag = f'{name}_s{seed}' + (f'_{step}' if ablate else '')
            np.savez(f'{WS}/pred_{tag}.npz', es=sc_es, test=sc_te)
            meta = dict(learner=name, family=LEARNERS[name][0], library=LEARNERS[name][1], settings=settings, hp=hp, seed=seed, n_features=len(cols), step=step or 'all',
                        val_primary=val_primary(d, sc_es), n_train_queries=int(rtr.sum()) // K, n_val_queries=int(res.sum()) // K, seconds=round(time.time() - t),
                        config=dict(CONFIG, lr_device='CPU' if name.startswith('lr') else None))
            json.dump(meta, open(f'{WS}/meta_{tag}.json', 'w'))
            log(f'fit {tag}: validation primary {meta["val_primary"]:.4f} ({meta["seconds"]}s) {settings}')


def select_hp():
    """Hyper-parameter selection on the draw-0 validation queries (model seed 0): the setting of the declared grid with the largest validation primary per learner (ties: default)."""
    rows = []
    for name in LEARNERS:
        g = {hp: json.load(open(f'{WORK}/grid_{name}_{hp}.json')) for hp in HP_GRID if os.path.exists(f'{WORK}/grid_{name}_{hp}.json')}
        assert len(g) == len(HP_GRID), f'{name}: grid incomplete'
        best = max(g, key=lambda h: (round(g[h]['val_primary'], 6), h == 'default'))
        for hp, v in g.items():
            rows.append(dict(learner=name, hp=hp, validation_primary=v['val_primary'], selected=hp == best, settings=v['settings'], added_after_review='round 1'))
    df = pd.DataFrame(rows)
    df.to_csv(f'{OUT}/hyperparameters_selected.tsv', sep='\t', index=False, float_format='%.5g')
    json.dump({r.learner: r.hp for r in df[df.selected].itertuples()}, open(f'{WORK}/hp_selected.json', 'w'))
    progress('hyper-parameters selected on draw-0 validation: ' + ', '.join(f'{r.learner}={r.hp}' for r in df[df.selected].itertuples()))


# ====================================================================== end-to-end layer ablation (primary): step-3 pointwise model + layers, full test pool, no stage 2
E2E_LAYERS = {
    1: ['ind_freq', 'ind_is_compound', 'ind_name_len', 'ind_has_west'] + [f'f_book_{i}' for i in range(11)] + ['f_korean_book', 'f_earliest_year'] +
       [f'f_form_{n}' for n in s3.FORMS] + ['f_fully_dosed', 'f_pop_records', 'f_pop_books'],
    2: ['agg_n_herbs_with_e_L1', 'agg_n_herbs_with_e_L3'],
    3: ['dose_sum_with_e', 'dose_max_with_e', 'dose_min_with_e'],
    4: ['agg_nmono_min_with_e', 'agg_nmono_max_with_e', 'herb_rate_max', 'herb_rate_mean'] + [f'prop_{n}' for n in s3.HF_NAMES],
    5: ['pair_rate_max', 'pair_rate_mean'],
    6: ['ctx_knn20', 'eft_path_max', 'eft_path_mean', 'f_n_herbs'],
}
E2E_NAMES = {1: 'frequency, popularity and formula metadata', 2: 'monograph match', 3: 'dose', 4: 'single-herb context', 5: 'pair context', 6: 'composition context'}


def pair_features(ii, vv, st):
    X, names, _ = s3.assemble(ii, vv, st, False)
    ex = np.column_stack([NREC[ii], NBOOK[ii], PROPS[ii]]).astype(np.float32)
    return np.hstack([X, ex]), names + ['f_pop_records', 'f_pop_books'] + [f'prop_{n}' for n in s3.HF_NAMES]


def do_ablate_e2e(kind, seed=0):
    """Cumulative layers on the step-3 pointwise model (rows: step-3 set (a), train formulas, out-of-fold statistics from the test block); each layered model is
    scored over the full test pool (all test formulas x vocabulary) and aggregated by the stage-1 aggregation chosen on validation."""
    t = time.time()
    Pm, Em = TRN.copy(), TST.copy()
    st = s3.label_stats_oof(Pm, Em, 0)
    r = s3.ROWS['a']; sel = Pm[r['ii']]
    ii, vv, y = r['ii'][sel], r['vv'][sel], r['y'][sel]
    X, names = pair_features(ii, vv, st)
    assert sorted(sum(E2E_LAYERS.values(), [])) == sorted(names), 'layer table must cover each column exactly once'
    es = s3.inner_es_mask(ii, Pm, seed)
    models = {}
    for L in range(1, 7):
        cols = [names.index(n) for l in range(1, L + 1) for n in E2E_LAYERS[l]]
        nm = [names[j] for j in cols]
        models[L] = (s3.fit_model(kind, X[~es][:, cols], y[~es], X[es][:, cols], y[es], nm, s3.SEED + seed), cols)
        log(f'e2e {kind} layer {L}: {len(cols)} columns fitted ({time.time()-t:.0f}s)')
    cand = TEF
    logits = {L: np.empty((len(cand), NV), np.float32) for L in models}
    for a in range(0, len(cand), 400):
        e = cand[a:a + 400]
        Xc, _ = pair_features(np.repeat(e, NV), np.tile(np.arange(NV), len(e)), st)
        for L, (m, cols) in models.items():
            logits[L][a:a + 400] = s3.predict(kind, m, Xc[:, cols]).reshape(len(e), NV)
    np.savez(f'{WORK}/abl_e2e_{kind}.npz', **{f'logit_{L}': logits[L] for L in logits})
    json.dump(dict(kind=kind, seed=seed, config=dict(CONFIG, lr_device='CPU' if kind == 'lr' else None), n_columns={L: len(models[L][1]) for L in models}), open(f'{WORK}/abl_e2e_{kind}.json', 'w'))
    progress(f'ablation end-to-end ({kind}) scored over the full test pool ({time.time()-t:.0f}s)')


# ====================================================================== new baselines (added after review, round 1): herb-profile naive Bayes and low-rank matrix factorisation
NB_ALPHAS = (0.01, 0.1, 1.0, 10.0)                       # Laplace smoothing grid of the naive-Bayes baseline, chosen on validation
MF_RANKS = (8, 16, 32, 64)                               # rank grid of the matrix-factorisation baseline, chosen on validation
MF_LAMBDAS = (0.01, 0.1)                                 # ridge grid of the herb-factor fit, chosen on validation together with the rank
ALS_RANKS = (16, 32, 64, 128)                           # second matrix-factorisation family: alternating least squares on the whole objective (rank and ridge chosen on validation)
ALS_LAMBDAS = (0.1, 1.0)
BASE_CONFIGS = ['hepm', 'cbr'] + [f'nb_a{a}' for a in NB_ALPHAS] + [f'mf_r{r}_l{l}' for l in MF_LAMBDAS for r in MF_RANKS] + \
    [f'nbm_a{a}' for a in NB_ALPHAS] + [f'mfals_r{r}_l{l}' for l in ALS_LAMBDAS for r in ALS_RANKS]
BASE2 = ('nbm', 'mfals')                                 # configurations stored in the second set of block files
XNORM = None


def herb_norm():
    """Formula x herb incidence with every row scaled to sum 1 (a formula embeds as the mean of its herbs' factors)."""
    global XNORM
    if XNORM is None:
        import scipy.sparse as sp
        n = np.maximum(np.asarray(XH.sum(1)).ravel(), 1)
        XNORM = sp.diags(1.0 / n) @ XH
        XNORM = XNORM.tocsr()
    return XNORM


def nb_model(Pm, alpha):
    """Herb-profile naive Bayes from the reference formulas Pm: for every indication q, log-odds(q | herbs of f) = prior log-odds + sum over herbs h of f of
    log P(h | q) - log P(h | not q), with Laplace-smoothed co-occurrence rates; returns (W herbs x vocabulary, b vocabulary)."""
    P = np.where(Pm)[0]
    Xp, Yp = XH[P], Yf[P]
    N = float(len(P))
    nq = Yp.sum(0).astype(np.float64)
    c = np.asarray(Xp.T @ Yp, np.float64)
    d = np.asarray(Xp.sum(0)).ravel().astype(np.float64)
    ph_q = (c + alpha) / (nq[None, :] + 2 * alpha)
    ph_nq = (d[:, None] - c + alpha) / (N - nq[None, :] + 2 * alpha)
    return (np.log(ph_q) - np.log(ph_nq)).astype(np.float32), np.log((nq + alpha) / (N - nq + alpha)).astype(np.float32)


def nb_logsig(model, cand):
    """log P(q | herbs of f) for every candidate formula and indication, [candidates x vocabulary]."""
    W, b = model
    L = np.asarray(XH[cand] @ W) + b[None, :]
    return -np.logaddexp(0, -L)


def mf_models(Pm):
    """Low-rank factorisation of the reference formula-indication matrix: indication factors from a truncated SVD, herb factors by ridge regression of the formula factors
    on the row-normalised herb incidence, so a formula embeds as the mean of its herbs' factors. Returns (V indications x r_max, {lambda: H herbs x r_max})."""
    from sklearn.utils.extmath import randomized_svd
    P = np.where(Pm)[0]
    Yp = Yf[P]
    _, _, Vt = randomized_svd(Yp, n_components=max(MF_RANKS), n_iter=4, random_state=SEED)
    V = Vt.T.astype(np.float32)
    Z = Yp @ V
    Xn = herb_norm()[P]
    gram = (Xn.T @ Xn).toarray().astype(np.float64)
    rhs = np.asarray(Xn.T @ Z, np.float64)
    Hs = {}
    for lam in MF_LAMBDAS:
        Hs[lam] = np.linalg.solve(gram + lam * np.eye(gram.shape[0]), rhs).astype(np.float32)
    return V, Hs


def base_scores(qs, cm, Pm, nbm, mfm, hepm_H, cand):
    """All baseline configurations for queries qs x candidate formulas cm (a subset of `cand`)."""
    Qm = Yf[qs].astype(np.float32)
    sub = np.searchsorted(cand, cm)
    out = {'hepm': Qm @ hepm_H[sub].T, 'cbr': case_based(qs, cm, Pm)}
    for a, LS in nbm.items():
        out[f'nb_a{a}'] = Qm @ LS[sub].T
    V, Hs = mfm
    Xn = herb_norm()
    for lam, H in Hs.items():
        E = np.asarray(Xn[cm] @ H)
        for r in MF_RANKS:
            out[f'mf_r{r}_l{lam}'] = (Qm @ V[:, :r]) @ E[:, :r].T
    return {k: np.asarray(v, np.float32) for k, v in out.items()}


def run_blocka_base(b):
    """Baseline score matrices of one block (same layout as the stage-1 matrices of pass a): reference = the block's reference groups, so no query or candidate label of the block is used."""
    t = time.time()
    Pm, Em, jk = block_sets(b)
    leak_assert(b, Pm, Em, jk)
    cand = np.where(Em)[0]
    nbm = {a: nb_logsig(nb_model(Pm, a), cand) for a in NB_ALPHAS}
    mfm = mf_models(Pm)
    Hh = np.empty((len(cand), NV), np.float32)
    for a in range(0, len(cand), 500):
        e = cand[a:a + 500]
        Hh[a:a + 500] = s3.hyper_scores(Pm, np.repeat(e, NV), np.tile(np.arange(NV), len(e))).reshape(len(e), NV)
    out = {}
    if b == 'test':
        sc = base_scores(QTE, cand, Pm, nbm, mfm, Hh, cand)
        out['q'], out['c'] = QTE, cand
        out.update(sc)
    else:
        j, k = jk
        for qg, cg in ((k, j), (j, k)) if j != k else ((k, k),):
            qs = QTR[GRP[QTR] == qg]
            cm = np.where(Em & (GRP == cg))[0]
            sc = base_scores(qs, cm, Pm, nbm, mfm, Hh, cand)
            out[f'q{qg}c{cg}_q'], out[f'q{qg}c{cg}_c'] = qs, cm
            for k_, v_ in sc.items():
                out[f'q{qg}c{cg}_{k_}'] = v_
    np.savez(f'{WORK}/base_{b}.npz', **out)
    log(f'block base {b} done ({time.time()-t:.0f}s)')


def nbm_logp(Pm, alpha, cand):
    """Herb-profile naive Bayes, profile-average form: p(q | f) = mean over the herbs h of f of the Laplace-smoothed rate P(q | h); returns log p [candidates x vocabulary]."""
    P = np.where(Pm)[0]
    c = np.asarray(XH[P].T @ Yf[P], np.float64)
    d = np.asarray(XH[P].sum(0)).ravel().astype(np.float64)
    rate = ((c + alpha) / (d[:, None] + 2 * alpha)).astype(np.float32)
    return np.log(np.asarray(herb_norm()[cand] @ rate) + 1e-12)


def mfals_models(Pm, iters=6):
    """Low-rank factorisation fitted on the whole objective ||Y - X~ H V^T||^2 + lambda ||H||^2 by alternating least squares (X~ = row-normalised herb incidence, so a formula embeds
    as the mean of its herbs' factors), started from the truncated SVD of Y. Returns {(rank, lambda): (V indications x rank, H herbs x rank)}."""
    from sklearn.utils.extmath import randomized_svd
    from scipy.linalg import cho_factor, cho_solve
    P = np.where(Pm)[0]
    Yp = Yf[P]
    Yp64 = np.asarray(Yp, np.float64)
    Xn = herb_norm()[P]
    gram = (Xn.T @ Xn).toarray().astype(np.float64)
    _, _, Vt0 = randomized_svd(Yp, n_components=max(ALS_RANKS), n_iter=4, random_state=SEED)
    out = {}
    for lam in ALS_LAMBDAS:
        cf = cho_factor(gram + lam * np.eye(gram.shape[0]), lower=True)    # one factorisation per ridge; cho_solve is O(n^2 r) (a general solve on the factor took ~160 s per call)
        for r in ALS_RANKS:
            V = Vt0[:r].T.astype(np.float64)
            for _ in range(iters):
                rhs = np.asarray(Xn.T @ (Yp @ V), np.float64)
                H = cho_solve(cf, rhs)
                E = np.asarray(Xn @ H, np.float64)
                V = np.linalg.solve(E.T @ E + 1e-3 * np.eye(r), E.T @ Yp64).T
            out[(r, lam)] = (V.astype(np.float32), H.astype(np.float32))
    return out


def run_blocka_base2(b):
    """Second set of baseline score matrices (profile-average naive Bayes, ALS matrix factorisation), same layout and leak control as run_blocka_base."""
    t = time.time()
    Pm, Em, jk = block_sets(b)
    leak_assert(b, Pm, Em, jk)
    cand = np.where(Em)[0]
    LP = {a: nbm_logp(Pm, a, cand) for a in NB_ALPHAS}
    mf = mfals_models(Pm)
    Xn = herb_norm()

    def scores(qs, cm):
        Qm = Yf[qs].astype(np.float32)
        sub = np.searchsorted(cand, cm)
        o = {f'nbm_a{a}': Qm @ LP[a][sub].T for a in NB_ALPHAS}
        for (r, lam), (V, H) in mf.items():
            o[f'mfals_r{r}_l{lam}'] = (Qm @ V) @ np.asarray(Xn[cm] @ H).T
        return {k: np.asarray(v, np.float32) for k, v in o.items()}
    out = {}
    if b == 'test':
        out['q'], out['c'] = QTE, cand
        out.update(scores(QTE, cand))
    else:
        j, k = jk
        for qg, cg in ((k, j), (j, k)) if j != k else ((k, k),):
            qs = QTR[GRP[QTR] == qg]
            cm = np.where(Em & (GRP == cg))[0]
            out[f'q{qg}c{cg}_q'], out[f'q{qg}c{cg}_c'] = qs, cm
            for k_, v_ in scores(qs, cm).items():
                out[f'q{qg}c{cg}_{k_}'] = v_
    np.savez(f'{WORK}/base2_{b}.npz', **out)
    log(f'block base2 {b} done ({time.time()-t:.0f}s)')


def base_file(b, name):
    return f'{WORK}/base2_{b}.npz' if name.startswith(BASE2) else f'{WORK}/base_{b}.npz'


def base_test_scores(name):
    z = np.load(base_file('test', name))
    return z['q'], z['c'], z[name]


def load_base_train(name):
    """Baseline `name` for all train queries x train formulas (assembled from the block files)."""
    posq = np.full(nF, -1); posq[QTR] = np.arange(len(QTR))
    M = np.full((len(QTR), len(TF)), np.nan, np.float32)
    for b in blocks()[1:]:
        z = np.load(base_file(b, name))
        for key in {k.split('_')[0] for k in z.files if k.startswith('q')}:
            M[np.ix_(posq[z[f'{key}_q']], POSF[z[f'{key}_c']])] = z[f'{key}_{name}']
    assert not np.isnan(M).any(), f'missing baseline blocks for {name}'
    return posq, M


def select_base():
    """Choose the naive-Bayes smoothing and the matrix-factorisation rank and ridge on the draw-0 validation queries (largest primary metric on the validation pools)."""
    D = draw_data(0, 'mean_p')
    rows = []
    for name in [c for c in BASE_CONFIGS if c.startswith(('nb', 'mf'))]:
        posq, M = load_base_train(name)
        S = np.take_along_axis(M[posq[D['q']]], POSF[D['pool']], 1)
        rows.append(dict(config=name, family='naive_bayes' if name.startswith('nb') else 'matrix_factorisation',
                         validation_primary=float(np.nanmean(pool_metrics(S, D['c'], D['qsz'], D['src'])['primary'])), added_after_review='round 1'))
        del M
    df = pd.DataFrame(rows)
    df['selected'] = df.groupby('family').validation_primary.transform('max') == df.validation_primary
    df.to_csv(f'{OUT}/baseline_selection.tsv', sep='\t', index=False, float_format='%.5g')
    json.dump({r.family: r.config for r in df[df.selected].itertuples()}, open(f'{WORK}/baseline_selected.json', 'w'))
    progress('baselines selected on draw-0 validation: ' + ', '.join(f'{r.family}={r.config} ({r.validation_primary:.4f})' for r in df[df.selected].itertuples()))


# ====================================================================== layer subsets and Shapley contributions (added after review, round 1)
NLAY = 6
ALLMASK = (1 << NLAY) - 1                                   # all six layers
KINDS = ('lgb', 'lr')
SMK = '_smoke' if os.environ.get('T2_SMOKE') else ''
AGGS = ('mean_p', 'sum_logp')


def subset_columns(names, S):
    return [names.index(n) for l in range(1, NLAY + 1) if (S >> (l - 1)) & 1 for n in E2E_LAYERS[l]]


def subset_name(S):
    return '+'.join(f'L{l}' for l in range(1, NLAY + 1) if (S >> (l - 1)) & 1) or 'none'


def test_pool_order():
    return TEF[np.random.default_rng([SEED, 4243]).permutation(POOL)]


def agg_scores(Qm, qn, lg, agg):
    if agg == 'mean_p':
        return (Qm @ (1.0 / (1.0 + np.exp(-lg))).T) / qn[:, None]
    return Qm @ (-np.logaddexp(0, -lg)).T


def fit_subsets(kind, seed, Pm, st):
    r = s3.ROWS['a']; sel = Pm[r['ii']]
    ii, vv, y = r['ii'][sel], r['vv'][sel], r['y'][sel]
    X, names = pair_features(ii, vv, st)
    assert sorted(sum(E2E_LAYERS.values(), [])) == sorted(names), 'layer table must cover each column exactly once'
    es = s3.inner_es_mask(ii, Pm, seed)
    models = {}
    for S in ([1, 3, ALLMASK] if os.environ.get('T2_SMOKE') else range(1, ALLMASK + 1)):       # T2_SMOKE=1: three subsets only (code check)
        cols = subset_columns(names, S)
        nm = [names[j] for j in cols]
        models[S] = (s3.fit_model(kind, X[~es][:, cols], y[~es], X[es][:, cols], y[es], nm, s3.SEED + seed), cols)
    return models


def do_subsets(kind, seed):
    """All 63 non-empty subsets of the six layers, fitted on the train formulas (set (a), out-of-fold statistics) and scored over the full test pool with both aggregations.
    Saves the per-query primary metric of every subset (the empty subset is 0 by definition) and the full-pool score matrices of the full model."""
    t = time.time()
    Pm, Em = TRN.copy(), TST.copy()
    st = s3.label_stats_oof(Pm, Em, 0)
    models = fit_subsets(kind, seed, Pm, st)
    log(f'subsets {kind} seed {seed}: 63 models fitted ({time.time()-t:.0f}s)')
    pool = test_pool_order(); tpos = np.searchsorted(TEF, pool)
    Qm = Yf[QTE].astype(np.float32); qn = QSZ[QTE].astype(np.float32)
    Sc = {a: {S: np.empty((len(QTE), len(TEF)), np.float32) for S in models} for a in AGGS}
    for a0 in range(0, len(TEF), 400):
        e = TEF[a0:a0 + 400]
        Xc, _ = pair_features(np.repeat(e, NV), np.tile(np.arange(NV), len(e)), st)
        for S, (m, cols) in models.items():
            lg = s3.predict(kind, m, Xc[:, cols]).reshape(len(e), NV)
            for a in AGGS:
                Sc[a][S][:, a0:a0 + 400] = agg_scores(Qm, qn, lg, a)
    c = counts(QTE, pool).astype(float); src = (pool[None, :] == QTE[:, None]).argmax(1)
    V = {a: np.zeros((ALLMASK + 1, len(QTE)), np.float32) for a in AGGS}
    for a in AGGS:
        for S in models:
            V[a][S] = pool_metrics(Sc[a][S][:, tpos], c, QSZ[QTE], src)['primary']
        np.save(f'{WORK}/l6_test_{kind}_s{seed}_{a}{SMK}.npy', Sc[a][ALLMASK][:, tpos])
    np.savez(f'{WORK}/subsets_test_{kind}_s{seed}{SMK}.npz', mean_p=V['mean_p'], sum_logp=V['sum_logp'])
    progress(f'layer subsets {kind} seed {seed} (test, 63 fits + full-pool scoring) done ({time.time()-t:.0f}s)')


def val_sets():
    """Per validation-lineage draw: validation queries and validation formulas (sorted)."""
    out = {}
    for d in (0, 1, 2):
        el = es_lineages(d)[0]
        out[d] = (QTR[np.isin(fam_id[QTR], el)], np.where(np.isin(fam_id, el) & TRN)[0])
    return out


def run_blocka_subsets(b, kind, seed=0):
    """Validation counterpart of the layer subsets: the 63 subset models are fitted on the block's reference groups (no query or candidate of the block in training) and scored for the
    validation queries x validation formulas of each draw that fall into this block's group pairs. Uses the aggregation chosen on validation (single model seed)."""
    t = time.time()
    Pm, Em, jk = block_sets(b)
    assert b != 'test'
    leak_assert(b, Pm, Em, jk)
    agg = json.load(open(f'{WORK}/aggregator_choice.json'))['chosen']
    st = s3.label_stats_oof(Pm, Em, 0)
    models = fit_subsets(kind, seed, Pm, st)
    vs = val_sets()
    j, k = jk
    dirs = ((k, j), (j, k)) if j != k else ((k, k),)
    need_c = np.unique(np.concatenate([vs[d][1][Em[vs[d][1]]] for d in vs]))
    need_q = np.unique(np.concatenate([vs[d][0][np.isin(GRP[vs[d][0]], [j, k])] for d in vs]))
    Qm = Yf[need_q].astype(np.float32); qn = QSZ[need_q].astype(np.float32)
    Sc = {S: np.empty((len(need_q), len(need_c)), np.float32) for S in models}
    for a0 in range(0, len(need_c), 400):
        e = need_c[a0:a0 + 400]
        Xc, _ = pair_features(np.repeat(e, NV), np.tile(np.arange(NV), len(e)), st)
        for S, (m, cols) in models.items():
            Sc[S][:, a0:a0 + 400] = agg_scores(Qm, qn, s3.predict(kind, m, Xc[:, cols]).reshape(len(e), NV), agg)
    out = {}
    for d in vs:
        for qg, cg in dirs:
            qd = vs[d][0][GRP[vs[d][0]] == qg]; cd = vs[d][1][GRP[vs[d][1]] == cg]
            iq, ic = np.searchsorted(need_q, qd), np.searchsorted(need_c, cd)
            out[f'd{d}_q{qg}c{cg}_q'], out[f'd{d}_q{qg}c{cg}_c'] = qd, cd
            out[f'd{d}_q{qg}c{cg}_s'] = np.stack([Sc[S][np.ix_(iq, ic)] if S in Sc else np.zeros((len(iq), len(ic)), np.float32) for S in range(1, ALLMASK + 1)])
    np.savez(f'{WORK}/subsets_val_{kind}_{b}{SMK}.npz', **out)
    log(f'block subsets {kind} {b} done ({time.time()-t:.0f}s)')


def load_val_subsets(kind, d):
    """Validation scores of the 63 subsets for the validation queries x formulas of draw d, assembled from the block files: [63, queries, formulas] (queries and formulas sorted)."""
    qd, fd = val_sets()[d]
    A = np.full((ALLMASK, len(qd), len(fd)), np.nan, np.float32)
    for b in blocks()[1:]:
        z = np.load(f'{WORK}/subsets_val_{kind}_{b}.npz')
        for key in {k.rsplit('_', 1)[0] for k in z.files if k.startswith(f'd{d}_')}:
            q, c = z[f'{key}_q'], z[f'{key}_c']
            if len(q) and len(c):
                A[:, np.searchsorted(qd, q)[:, None], np.searchsorted(fd, c)[None, :]] = z[f'{key}_s']
    assert not np.isnan(A).any(), f'missing validation subset blocks ({kind}, draw {d})'
    return qd, fd, A


def shapley_coeffs():
    """Shapley weights over the six layers as a [layers x 64] matrix acting on the vector of subset values v(S) (v of the empty set = 0)."""
    from math import comb
    C = np.zeros((NLAY, ALLMASK + 1))
    for S in range(ALLMASK + 1):
        n = bin(S).count('1')
        for i in range(NLAY):
            if not (S >> i) & 1:
                w = 1.0 / (NLAY * comb(NLAY - 1, n))
                C[i, S | (1 << i)] += w
                C[i, S] -= w
    return C


def shapley_boot(V, lin, mask, B=2000):
    """Shapley contributions, leave-one-layer-out gains and all subset values of per-query values V [64, queries] with lineage-bootstrap replicates (same weights for every row)."""
    idx = np.where(mask)[0]
    lins, loc = np.unique(lin[idx], return_inverse=True)
    W = s3.boot_w(len(lins), B, SEED + 7)
    Vi = V[:, idx].astype(np.float64)
    Sm = np.stack([np.bincount(loc, weights=Vi[s], minlength=len(lins)) for s in range(ALLMASK + 1)])
    Nm = np.bincount(loc, minlength=len(lins)).astype(np.float64)
    vb = (Sm @ W.T) / (Nm @ W.T)
    v0 = Vi.mean(1); vb[0] = 0.0; v0[0] = 0.0
    C = shapley_coeffs()
    drop = np.array([ALLMASK ^ (1 << i) for i in range(NLAY)])
    return dict(v0=v0, vb=vb, phi0=C @ v0, phib=C @ vb, lolo0=v0[ALLMASK] - v0[drop], lolob=vb[ALLMASK][None, :] - vb[drop], n=len(idx))




def run_blocka_e2e(b, kind, seed=0):
    """Validation corroboration of the layer ablation (added after the audit): the same cumulative layered pointwise models as the end-to-end ablation, but trained per block on the reference
    groups other than {k, j} (so no query or candidate of the block is in training) and scored for the block's (query group, candidate group) pairs.
    Saves the chosen aggregation of every layer for train-side queries x train formulas; the validation queries of any draw read their pools from it."""
    t = time.time()
    Pm, Em, jk = block_sets(b)
    assert b != 'test'
    leak_assert(b, Pm, Em, jk)
    chosen = json.load(open(f'{WORK}/aggregator_choice.json'))['chosen']
    st = s3.label_stats_oof(Pm, Em, 0)
    r = s3.ROWS['a']; sel = Pm[r['ii']]
    ii, vv, y = r['ii'][sel], r['vv'][sel], r['y'][sel]
    X, names = pair_features(ii, vv, st)
    es = s3.inner_es_mask(ii, Pm, seed)
    models = {}
    for L in range(1, 7):
        cols = [names.index(n) for l in range(1, L + 1) for n in E2E_LAYERS[l]]
        nm = [names[j] for j in cols]
        models[L] = (s3.fit_model(kind, X[~es][:, cols], y[~es], X[es][:, cols], y[es], nm, s3.SEED + seed), cols)
    cand = np.where(Em)[0]
    logits = {L: np.empty((len(cand), NV), np.float32) for L in models}
    for a in range(0, len(cand), 400):
        e = cand[a:a + 400]
        Xc, _ = pair_features(np.repeat(e, NV), np.tile(np.arange(NV), len(e)), st)
        for L, (m, cols) in models.items():
            logits[L][a:a + 400] = s3.predict(kind, m, Xc[:, cols]).reshape(len(e), NV)
    out = {}
    j, k = jk
    for qg, cg in ((k, j), (j, k)) if j != k else ((k, k),):
        qs = QTR[GRP[QTR] == qg]
        cm = np.where(Em & (GRP == cg))[0]
        sub = np.searchsorted(cand, cm)
        out[f'q{qg}c{cg}_q'], out[f'q{qg}c{cg}_c'] = qs, cm
        for L in models:
            m_, l_ = aggregate(qs, logits[L][sub])
            out[f'q{qg}c{cg}_L{L}'] = (m_ if chosen == 'mean_p' else l_).astype(np.float32)
    np.savez(f'{WORK}/e2e_{kind}_{b}.npz', **out)
    log(f'e2e block {kind} {b} done ({time.time()-t:.0f}s)')


def load_e2e_blocks(kind):
    """Layered-model scores (train-side queries x train formulas), per layer, from the block files."""
    posq = np.full(nF, -1); posq[QTR] = np.arange(len(QTR))
    M = {L: np.full((len(QTR), len(TF)), np.nan, np.float32) for L in range(1, 7)}
    for b in blocks()[1:]:
        z = np.load(f'{WORK}/e2e_{kind}_{b}.npz')
        for key in {k.split('_')[0] for k in z.files}:
            ix = np.ix_(posq[z[f'{key}_q']], POSF[z[f'{key}_c']])
            for L in M:
                M[L][ix] = z[f'{key}_L{L}']
    assert not any(np.isnan(v).any() for v in M.values())
    return posq, M


def representatives():
    """Rule declared in advance: within each family the learner with the largest 3-seed mean validation primary (full validation pool)."""
    rows = []
    for nm, (fam, lib) in LEARNERS.items():
        v = [json.load(open(f))['val_primary'] for f in (f'{ws(sd)}/meta_{nm}_s{sd}.json' for sd in (0, 1, 2)) if os.path.exists(f)]
        if v:
            rows.append(dict(learner=nm, family=fam.split(',')[0], library=lib, validation_primary_mean=float(np.mean(v)), n_seeds=len(v)))
    df = pd.DataFrame(rows)
    df['representative'] = df.groupby('family').validation_primary_mean.transform('max') == df.validation_primary_mean
    # added after the audit (G2): the pointwise representative may carry the binary label, which mixes label and family; same-label representatives use the graded-label pointwise learners only
    df['label_type'] = ['binary' if LEARNERS[n][0].endswith('binary label') else 'graded' if LEARNERS[n][0].endswith('graded label') else 'ranking (graded)' for n in df.learner]
    ok = df.family != 'pointwise'
    ok = ok | (df.label_type == 'graded')
    df['validation_primary_for_same_label'] = np.where(ok, df.validation_primary_mean, np.nan)
    df['representative_same_label'] = df.groupby('family').validation_primary_for_same_label.transform('max') == df.validation_primary_for_same_label
    return df.drop(columns='validation_primary_for_same_label')


# ====================================================================== report: every number comes from the result TSVs
METRICS = ['primary', 'map', 'recall10', 'hit10_source', 'cover_half10']
MLAB = {'primary': 'nDCG@10 minus random', 'map': 'MAP', 'recall10': 'Recall@10', 'hit10_source': 'Hit@10 of source', 'cover_half10': 'top 10 holds a formula covering >= half of Q'}
BASE = [('random', 'random (expected)'), ('popularity', 'formula popularity'), ('monograph_lookup', 'monograph lookup'), ('hepm_like', 'HEPM-inspired enrichment'),
        ('case_based', 'case-based (similar documented sets)'), ('naive_bayes', 'herb-profile naive Bayes (added after review)'), ('matrix_factorisation', 'low-rank matrix factorisation (added after review)'), ('step3_mean_p', 'step-3 aggregation: mean p'), ('step3_sum_logp', 'step-3 aggregation: sum log p')]
SEEDS = (0, 1, 2)
FAM_CONTRASTS = [('lgb_lambdarank', 'lgb_xent', 'lightgbm', 'family, same label (graded)'), ('cb_yetirank', 'cb_pairlogit', 'catboost', 'family, same label (graded)'),
                 ('cb_yetirank', 'cb_xent', 'catboost', 'family, same label (graded)'), ('cb_pairlogit', 'cb_xent', 'catboost', 'family, same label (graded)'),
                 ('xgb_ndcg', 'xgb_pair', 'xgboost', 'family, same label (graded)'),
                 ('lgb_xent', 'lgb_bin', 'lightgbm', 'label (graded minus binary), not a family contrast'), ('cb_xent', 'cb_bin', 'catboost', 'label (graded minus binary), not a family contrast'),
                 ('lr_graded', 'lr', 'logistic regression', 'label (graded minus binary), not a family contrast')]


def load_test():
    z = np.load(f'{WORK}/test_eval.npz')
    q, pool = z['qid'], z['pool']
    assert (q == QTE).all()
    inv = np.full(nF, -1); inv[pool] = np.arange(POOL)
    r = np.load(f'{WORK}/rows.npz')
    m = r['role'] == 2
    assert (r['qid'][m][::K] == q).all()
    jmax = np.asarray(s3.G['J'][np.ix_(q, TF)]).max(1)                      # nearest-train herb-set Jaccard of every test query formula
    dongui = s3.AF.primary_book_name.values[q] == '동의보감'
    return dict(n=len(q), q=q, pool=pool, c=z['c'].astype(np.int32), qsz=QSZ[q], src=inv[q], lin=fam_id[q], kor=KOR[q], z=z, jmax=jmax, dongui=dongui,
                pos=r['pos'][m].reshape(-1, K), own=fam_id[pool][None, :] == fam_id[q][:, None], chosen=json.load(open(f'{WORK}/aggregator_choice.json'))['chosen'])


def baseline_matrices(te):
    z, pool, n = te['z'], te['pool'], te['n']
    sign = -1 if json.load(open(f'{WORK}/tiebreak.json'))['chosen'] == 'smaller_first' else 1
    cov = (s3.PT['CNT3'] > 0).astype(np.float32)
    cover = Yf[te['q']].astype(np.float32) @ cov[pool].T
    bsel = json.load(open(f'{WORK}/baseline_selected.json'))
    tpos = np.searchsorted(TEF, pool)
    bt = {}
    for fam_ in ('naive_bayes', 'matrix_factorisation'):
        qq, cc_, arr = base_test_scores(bsel[fam_])
        assert (qq == te['q']).all() and (cc_ == TEF).all()
        bt[fam_] = arr[:, tpos]
    return {'random': np.zeros((n, POOL)), 'popularity': np.tile((NBOOK[pool] + NREC[pool] / 1e4)[None, :], (n, 1)),
            'monograph_lookup': cover * 1000 + sign * s3.NH[pool][None, :] * 0.01, 'hepm_like': z['hepm'], 'case_based': z['cbr'],
            'naive_bayes': bt['naive_bayes'], 'matrix_factorisation': bt['matrix_factorisation'],
            'step3_mean_p': z['s1_mean'], 'step3_sum_logp': z['s1_logsum']}


def pq(S, te, valid=None):
    m = pool_metrics(S, te['c'].astype(float), te['qsz'], te['src'], valid)
    out = {k: m[k] for k in METRICS}
    out['rank_source'] = m['rank_source']
    out['rnd'] = m['rnd']
    return out


def seed_avg(per_seed):
    return {k: np.mean([d[k] for d in per_seed], axis=0) for k in METRICS + ['rank_source']}


class Boot:
    """Lineage bootstrap for a subset of test queries (same draws for every method, so differences are paired)."""
    def __init__(self, te, mask):
        self.idx = np.where(mask)[0]
        self.lins, self.loc = np.unique(te['lin'][self.idx], return_inverse=True)
        self.W = s3.boot_w(len(self.lins), 2000, SEED + 7)

    def ci(self, v):
        v = v[self.idx]
        return boot_ci(v, self.loc, self.W) + (int((~np.isnan(v)).sum()),)

    def replicates(self, v):
        v = v[self.idx]
        ok = ~np.isnan(v)
        Sm = np.bincount(self.loc, weights=np.where(ok, v, 0), minlength=self.W.shape[1]); Nm = np.bincount(self.loc, weights=ok.astype(float), minlength=self.W.shape[1])
        return float(v[ok].mean()), (self.W @ Sm) / (self.W @ Nm)

    def diff(self, a, b):
        return boot_ci(a[self.idx] - b[self.idx], self.loc, self.W)


def build_methods(te, valid=None):
    """per-query metrics of every method: dict name -> {'avg': seed-averaged arrays, 'seeds': [per-seed arrays]}."""
    out = {}
    B = baseline_matrices(te)
    for nm, _ in BASE:
        m = pq(B[nm], te, valid)
        out[nm] = dict(avg=dict({k: (m['rnd'][k] if nm == 'random' else m[k]) for k in METRICS}, rank_source=(np.full(te['n'], (POOL + 1) / 2.0) if nm == 'random' else m['rank_source'])), seeds=[])
    s1 = te['z']['s1_mean'] if te['chosen'] == 'mean_p' else te['z']['s1_logsum']
    for nm in LEARNERS:
        per = []
        for sd in SEEDS:
            f = f'{ws(sd)}/pred_{nm}_s{sd}.npz'
            if os.path.exists(f):
                per.append(pq(two_stage_scores(s1, te['pos'], np.load(f)['test'].reshape(-1, K)), te, valid))
        if per:
            out[nm] = dict(avg=seed_avg(per), seeds=[{k: d[k] for k in METRICS + ['rank_source']} for d in per])
    per = []                                                   # end-to-end L6 LightGBM (the full pointwise model on the 66 columns, no second stage), 3 seeds
    for sd in SEEDS:
        f = f'{WORK}/l6_test_lgb_s{sd}_{te["chosen"]}.npy'
        if os.path.exists(f):
            per.append(pq(np.load(f), te, valid))
    if per:
        out['e2e_lgb_L6'] = dict(avg=seed_avg(per), seeds=[{k: d[k] for k in METRICS + ['rank_source']} for d in per])
    return out


def summarize(M, te, mask, cond):
    bt = Boot(te, mask)
    rows = []
    for nm, d in M.items():
        for mt in METRICS:
            est, lo, hi, n = bt.ci(d['avg'][mt])
            if nm == 'random':
                lo = hi = np.nan
            sv = [float(np.nanmean(s[mt][bt.idx])) for s in d['seeds']]
            rows.append(dict(method=nm, metric=mt, value=est, lo=lo, hi=hi, n_queries=n, seed_mean=float(np.mean(sv)) if sv else np.nan,
                             seed_sd=float(np.std(sv, ddof=1)) if len(sv) > 1 else np.nan, n_seeds=len(sv), condition=cond))
    return rows, bt


def tag_rows(rows, fam, lab, cfg):
    for r in rows:
        r['family'], r['label'], r['config'] = fam[r['method']], lab[r['method']], cfg.get(r['method'], 'CPU, no learning' if fam[r['method']] == 'baseline' else '')
    return rows


def pair_row(M, a, b, bt, comparison, extra=None):
    out = []
    for mt in METRICS:
        e, lo, hi = bt.diff(M[a]['avg'][mt], M[b]['avg'][mt])
        if M[a]['seeds'] and M[b]['seeds']:
            sd = [float(np.nanmean(sa[mt][bt.idx] - sb[mt][bt.idx])) for sa, sb in zip(M[a]['seeds'], M[b]['seeds'])]
        elif M[a]['seeds']:
            sd = [float(np.nanmean(sa[mt][bt.idx] - M[b]['avg'][mt][bt.idx])) for sa in M[a]['seeds']]
        elif M[b]['seeds']:                                   # deterministic first method against a seeded one (stage 1 minus L6): the sign check runs over the seeds of the second
            sd = [float(np.nanmean(M[a]['avg'][mt][bt.idx] - sb[mt][bt.idx])) for sb in M[b]['seeds']]
        else:
            sd = []
        same = True if (not M[a]['seeds'] and not M[b]['seeds']) else bool(len(sd) > 1 and (all(x > 0 for x in sd) or all(x < 0 for x in sd)))
        excl = bool(lo > 0 or hi < 0)
        out.append(dict(comparison=comparison, metric=mt, diff=e, lo=lo, hi=hi, ci_excludes_0=excl, seed_diffs=';'.join(f'{x:+.4f}' for x in sd), sign_same_in_all_seeds=same,
                        verdict=('above' if e > 0 else 'below') if (excl and same) else 'not distinguishable', **(extra or {})))
    return out


def e2e_matrices(te):
    """End-to-end layer ablation: step-3 pointwise model + layers, aggregated by the chosen aggregation, full test pool; columns in test-pool order."""
    tpos = np.searchsorted(TEF, te['pool'])
    S = {}
    for kind in ('lr', 'lgb'):
        f = f'{WORK}/abl_e2e_{kind}.npz'
        if not os.path.exists(f):
            continue
        z = np.load(f)
        for L in range(1, 7):
            m, l = aggregate(QTE, z[f'logit_{L}'])
            S[f'e2e_{kind}_L{L}'] = (m if te['chosen'] == 'mean_p' else l)[:, tpos]
    return S


def md_table(df, cols, header):
    L = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    for r in df[cols].itertuples(index=False):
        L.append('| ' + ' | '.join(r) + ' |')
    return '\n'.join(L)


def fmt(v, lo=None, hi=None, nd=3):
    return f'{v:.{nd}f}' if lo is None or np.isnan(lo) else f'{v:.{nd}f} ({lo:.{nd}f}, {hi:.{nd}f})'


LSTRATA = [('own-lineage size 1', lambda z: z == 1), ('own-lineage size 2-5', lambda z: (z >= 2) & (z <= 5)), ('own-lineage size 6-20', lambda z: (z >= 6) & (z <= 20)),
           ('own-lineage size >20', lambda z: z > 20)]


def lineage_size_distribution():
    rows = []
    for d in (0, 1, 2):
        esf = np.isin(fam_id, es_lineages(d)[0]) & TRN
        for role, qs in ((f'training queries (draw {d})', QTR[~esf[QTR]]), (f'validation queries (draw {d})', QTR[esf[QTR]])):
            z = LSZ[qs]
            rows.append(dict(role=role, queries=len(qs), **{f'p{q}': float(np.percentile(z, q)) for q in (10, 25, 50, 75, 90, 99)}, max=int(z.max()), mean=float(z.mean()),
                             share_in_lineages_gt_91=float((z > LARGE).mean())))
    z = LSZ[QTE]
    rows.append(dict(role='test queries', queries=len(QTE), **{f'p{q}': float(np.percentile(z, q)) for q in (10, 25, 50, 75, 90, 99)}, max=int(z.max()), mean=float(z.mean()),
                     share_in_lineages_gt_91=float((z > LARGE).mean())))
    pd.DataFrame(rows).to_csv(f'{OUT}/lineage_size_distribution.tsv', sep='\t', index=False, float_format='%.5g')


def draw_data(d, chosen):
    z = np.load(f'{ws(d)}/val_eval.npz'); r = np.load(f'{ws(d)}/rows.npz')
    m = r['role'] == 1
    q = z['qid']
    return dict(q=q, pool=z['pool'], c=z['c'].astype(np.int32), qsz=QSZ[q], s1=z['s1_mean'] if chosen == 'mean_p' else z['s1_logsum'], s1_mean=z['s1_mean'], s1_logsum=z['s1_logsum'],
                pos=r['pos'][m].reshape(-1, K), lin=fam_id[q], lsz=LSZ[q], src=(z['pool'] == q[:, None]).argmax(1))


def combine_draws(items):
    """items = [(per-query values, lineage ids)] one per validation draw: mean of the draw means, CI from the draw-wise averaged lineage-bootstrap replicates."""
    ests, reps = [], []
    for v, lin in items:
        bt = Boot(dict(lin=lin), np.ones(len(v), bool))
        e, b = bt.replicates(v)
        ests.append(e); reps.append(b)
    b = np.mean(reps, axis=0)
    return float(np.mean(ests)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), ests


def validation_checks(chosen):
    """Validation-set corroboration (added after the audit; extended after review, round 1) for claims that involve no selection on validation, validation by own-lineage size,
    and the validation-minus-test gap. Every draw's validation queries are scored by that draw's learners (seed = draw), by the stage-1 aggregations, by the baselines (block-level
    reference, no label of the block's queries or candidates) and by the block-level layer models."""
    per, dd = {}, {}
    bsel = json.load(open(f'{WORK}/baseline_selected.json'))
    sign = -1 if json.load(open(f'{WORK}/tiebreak.json'))['chosen'] == 'smaller_first' else 1
    cov = (s3.PT['CNT3'] > 0).astype(np.float32)
    bcache = {}
    for d in (0, 1, 2):
        D = draw_data(d, chosen); dd[d] = D
        mm = {}
        pm = lambda S: {k: v for k, v in pool_metrics(S, D['c'], D['qsz'], D['src']).items() if k in METRICS}
        mm['step3_mean_p'], mm['step3_sum_logp'] = pm(D['s1_mean']), pm(D['s1_logsum'])
        for nm in LEARNERS:
            f = f'{ws(d)}/pred_{nm}_s{d}.npz'
            if os.path.exists(f):
                mm[nm] = pm(two_stage_scores(D['s1'], D['pos'], np.load(f)['es'].reshape(-1, K)))
        q, pool = D['q'], D['pool']
        mm['popularity'] = pm(NBOOK[pool] + NREC[pool] / 1e4)
        cover = np.take_along_axis(Yf[q].astype(np.float32) @ cov.T, pool, 1)
        mm['monograph_lookup'] = pm(cover * 1000 + sign * s3.NH[pool] * 0.01)
        for nm, cfg in (('hepm_like', 'hepm'), ('case_based', 'cbr'), ('naive_bayes', bsel['naive_bayes']), ('matrix_factorisation', bsel['matrix_factorisation'])):
            if cfg not in bcache:
                bcache[cfg] = load_base_train(cfg)
            posq, M_ = bcache[cfg]
            mm[nm] = pm(np.take_along_axis(M_[posq[q]], POSF[pool], 1))
        rr = pool_metrics(np.zeros(pool.shape), D['c'], D['qsz'], D['src'])['rnd']
        mm['random'] = {k: rr[k] for k in METRICS}
        qd, fd, A = load_val_subsets('lgb', d)
        mm['e2e_lgb_L6'] = pm(np.take_along_axis(A[ALLMASK - 1], np.searchsorted(fd, pool), 1))
        del A
        per[d] = mm
    stage1 = 'step3_' + chosen
    test_s1 = pd.read_csv(f'{OUT}/paired_vs_stage1.tsv', sep='\t'); test_s1 = test_s1[test_s1.metric == 'primary'].set_index('comparison')
    test_l6 = pd.read_csv(f'{OUT}/paired_vs_l6.tsv', sep='\t'); test_l6 = test_l6[test_l6.metric == 'primary'].set_index('comparison')
    rows = []

    def add(claim, name, a_, b_, test_row):
        items = [(per[d][a_]['primary'] - per[d][b_]['primary'], dd[d]['lin']) for d in (0, 1, 2) if a_ in per[d] and b_ in per[d]]
        if len(items) < 3:
            return
        e, lo, hi, ests = combine_draws(items)
        td = None if test_row is None else float(test_row['diff'])
        rows.append(dict(claim=claim, comparison=name, diff=e, lo=lo, hi=hi, per_draw_diffs=';'.join(f'{x:+.4f}' for x in ests), ci_excludes_0=bool(lo > 0 or hi < 0),
                         sign_same_in_all_draws=bool(all(x > 0 for x in ests) or all(x < 0 for x in ests)), test_diff=td,
                         agrees_with_test=None if td is None else bool((lo > 0 or hi < 0) and (e > 0) == (td > 0) and all((x > 0) == (td > 0) for x in ests))))
    for nm in LEARNERS:
        k1 = f'{nm} - stage 1 alone ({stage1})'
        add('learner minus stage 1', k1, nm, stage1, test_s1.loc[k1] if k1 in test_s1.index else None)
    for nm in LEARNERS:
        k6 = f'{nm} - end-to-end L6 LightGBM (same 66 raw columns, no stage 2)'
        add('learner minus end-to-end L6 LightGBM', k6, nm, 'e2e_lgb_L6', test_l6.loc[k6] if k6 in test_l6.index else None)
    for nm in ('random', 'popularity', 'monograph_lookup', 'hepm_like', 'case_based', 'naive_bayes', 'matrix_factorisation'):      # added after review (round 1)
        kb = f'{nm} - stage 1 alone ({stage1})'
        tr = pd.Series({'diff': -float(test_s1.loc[kb, 'diff'])}) if kb in test_s1.index else None
        if nm == 'random':                                    # the primary metric is measured above the random expectation, so stage 1 minus random is stage 1's own primary value
            tm_ = pd.read_csv(f'{OUT}/test_metrics.tsv', sep='\t')
            tr = pd.Series({'diff': float(tm_[(tm_.method == stage1) & (tm_.metric == 'primary')].value.iloc[0])})
        add('stage 1 minus baseline', f'{stage1} - {nm}', stage1, nm, tr)
    pwl = pd.read_csv(f'{OUT}/paired_within_library.tsv', sep='\t')                      # added after review (round 1): the same-library family and label contrasts of the test table, checked on validation
    pwl = pwl[(pwl.metric == 'primary') & pwl.contrast_kind.str.startswith(('family', 'label'))].drop_duplicates('comparison').set_index('comparison')
    for cmp_ in pwl.index:
        a_, b_ = cmp_.split(' - ')
        add('family or label contrast, same library', cmp_, a_, b_, pwl.loc[cmp_])
    vc = pd.DataFrame(rows)
    vc['added_after_review'] = np.where(vc.claim.isin(['stage 1 minus baseline', 'family or label contrast, same library']), 'round 1', '')
    vc.to_csv(f'{OUT}/validation_corroboration.tsv', sep='\t', index=False, float_format='%.5g')
    # --- validation by own-lineage size (3-draw combination)
    srows = []
    for sn, fn in LSTRATA + [('all validation queries', lambda z: np.ones(len(z), bool)), ('own-lineage size >91', lambda z: z > LARGE)]:
        for nm in ['step3_mean_p', 'step3_sum_logp'] + list(LEARNERS):
            for mt in METRICS:
                items = [(per[d][nm][mt][fn(dd[d]['lsz'])], dd[d]['lin'][fn(dd[d]['lsz'])]) for d in (0, 1, 2) if nm in per[d] and fn(dd[d]['lsz']).sum() >= 5]
                if len(items) == 3:
                    e, lo, hi, ests = combine_draws(items)
                    srows.append(dict(stratum=sn, method=nm, metric=mt, value=e, lo=lo, hi=hi, per_draw=';'.join(f'{x:.4f}' for x in ests), n_queries_per_draw=';'.join(str(len(i[0])) for i in items), pool=POOL))
    pd.DataFrame(srows).to_csv(f'{OUT}/validation_by_lineage_size.tsv', sep='\t', index=False, float_format='%.5g')
    # --- validation minus test (added after the audit)
    mt_ = pd.read_csv(f'{OUT}/test_metrics.tsv', sep='\t'); mt_ = mt_[mt_.metric == 'primary'].set_index('method')
    grows = []
    for nm in ['step3_mean_p', 'step3_sum_logp'] + list(LEARNERS):
        if nm in per[0] and nm in mt_.index:
            v = [float(np.nanmean(per[d][nm]['primary'])) for d in (0, 1, 2)]
            grows.append(dict(method=nm, validation_primary_mean_over_draws=float(np.mean(v)), per_draw=';'.join(f'{x:.4f}' for x in v), test_primary=float(mt_.loc[nm, 'value']),
                              validation_minus_test=float(np.mean(v) - mt_.loc[nm, 'value'])))
    pd.DataFrame(grows).to_csv(f'{OUT}/validation_vs_test_gap.tsv', sep='\t', index=False, float_format='%.5g')


EARLIER = '4c61c732'          # commit of the earlier analysis whose test formulas shaped this design (its formula_lineage.tsv holds that split)


def split_overlap():
    """How much of the test set was already the test set of the earlier analysis, read from that commit's formula_lineage.tsv (git history), not from a column of the current tables.
    If git history is unavailable the committed split_overlap.tsv is kept."""
    f = f'{OUT}/split_overlap.tsv'
    try:
        raw = subprocess.run(['git', '-C', HERE, 'show', f'{EARLIER}:experiments/ktkp_rules/results/formula_lineage.tsv'], capture_output=True, text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        assert os.path.exists(f), 'git history of the earlier analysis is not available and no split_overlap.tsv exists'
        return
    fl = pd.read_csv(io.StringIO(raw), sep='\t', usecols=['preCd', 'split_lineage']).set_index('preCd')
    earlier = (fl.loc[s3.AF.preCd.values].split_lineage == 'test').values
    now = TST
    pd.DataFrame([dict(analysis_formulas=len(now), earlier_test=int(earlier.sum()), test=int(now.sum()), in_both=int((earlier & now).sum()), share_of_test_that_was_earlier_test=float((earlier & now).sum() / now.sum()),
                       share_of_earlier_test_still_in_test=float((earlier & now).sum() / earlier.sum()))]).to_csv(f, sep='\t', index=False, float_format='%.5g')


BEFORE = '7103f2e9'           # commit of the results before the own-lineage matching of the pools (read from git history for the before/after table)


def git_task2_tsv(name):
    raw = subprocess.run(['git', '-C', HERE, 'show', f'{BEFORE}:experiments/ktkp_rules/results/task2/{name}'], capture_output=True, text=True, check=True).stdout
    return pd.read_csv(io.StringIO(raw), sep='\t')


def median_ci(r, bt):
    """Median of per-query values with a lineage-bootstrap CI (weighted median over the multinomial lineage weights)."""
    v = r[bt.idx]
    order = np.argsort(v, kind='stable')
    vs, loc = v[order], bt.loc[order]
    cum = np.cumsum(bt.W[:, loc], axis=1)
    meds = vs[(cum >= 0.5 * cum[:, -1:]).argmax(1)]
    return float(np.median(v)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def rank_tables(te, M, strata):
    """Rank of the source formula in the full pool (added after review, round 1): median rank, rank as a fraction of the pool, Hit@1/10/50/100 (learners: mean of the 3 seeds' indicators;
    the median uses the seed-averaged rank). The random row is the expectation."""
    rows = []
    for sn, mk in strata.items():
        bt = Boot(te, mk)
        for nm, d in M.items():
            if nm == 'random':
                rows.append(dict(method=nm, stratum=sn, n_queries=int(mk.sum()), median_rank=(POOL + 1) / 2.0, median_rank_lo=np.nan, median_rank_hi=np.nan, median_rank_fraction=0.5,
                                 **{f'hit{k}': k / POOL for k in (1, 10, 50, 100)}, **{f'hit{k}_lo': np.nan for k in (1, 10, 50, 100)}, **{f'hit{k}_hi': np.nan for k in (1, 10, 50, 100)}, added_after_review='round 1'))
                continue
            r = d['avg']['rank_source']
            med, lo, hi = median_ci(r, bt)
            seeds = [x['rank_source'] for x in d['seeds']] or [r]
            row = dict(method=nm, stratum=sn, n_queries=int(mk.sum()), median_rank=med, median_rank_lo=lo, median_rank_hi=hi, median_rank_fraction=med / POOL)
            for k in (1, 10, 50, 100):
                h = np.mean([(x <= k).astype(float) for x in seeds], axis=0)
                est, l_, u_, _ = bt.ci(h)
                row.update({f'hit{k}': est, f'hit{k}_lo': l_, f'hit{k}_hi': u_})
            row['added_after_review'] = 'round 1'
            rows.append(row)
    pd.DataFrame(rows).to_csv(f'{OUT}/rank_distribution.tsv', sep='\t', index=False, float_format='%.5g')


def pool_matching_change(main):
    """Before/after the own-lineage matching of the train and validation pools (added after review, round 1): test metrics, verdicts against stage 1 and the representatives."""
    try:
        old, oldp, oldr = git_task2_tsv('test_metrics.tsv'), git_task2_tsv('paired_vs_stage1.tsv'), git_task2_tsv('representatives.tsv')
    except (subprocess.CalledProcessError, FileNotFoundError):
        return
    rows = []
    for nm in main.method.unique():
        for mt in ('primary', 'map', 'recall10', 'hit10_source'):
            o, n_ = old[(old.method == nm) & (old.metric == mt)], main[(main.method == nm) & (main.metric == mt)]
            if len(o) and len(n_):
                rows.append(dict(method=nm, metric=mt, before=o.value.iloc[0], before_lo=o.lo.iloc[0], before_hi=o.hi.iloc[0], after=n_.value.iloc[0], after_lo=n_.lo.iloc[0], after_hi=n_.hi.iloc[0],
                                 change=n_.value.iloc[0] - o.value.iloc[0], added_after_review='round 1'))
    pd.DataFrame(rows).to_csv(f'{OUT}/pool_matching_change.tsv', sep='\t', index=False, float_format='%.5g')
    newp = pd.read_csv(f'{OUT}/paired_vs_stage1.tsv', sep='\t')
    vr = []
    for cmp_ in newp[newp.metric == 'primary'].comparison:
        o, n_ = oldp[(oldp.metric == 'primary') & (oldp.comparison == cmp_)], newp[(newp.metric == 'primary') & (newp.comparison == cmp_)]
        if len(o):
            vr.append(dict(comparison=cmp_, before_diff=o['diff'].iloc[0], before_verdict=o.verdict.iloc[0], after_diff=n_['diff'].iloc[0], after_verdict=n_.verdict.iloc[0],
                           changed=o.verdict.iloc[0] != n_.verdict.iloc[0], added_after_review='round 1'))
    pd.DataFrame(vr).to_csv(f'{OUT}/pool_matching_verdicts.tsv', sep='\t', index=False, float_format='%.5g')
    newr = pd.read_csv(f'{OUT}/representatives.tsv', sep='\t')
    rr = []
    for fam_, g in newr.groupby('family'):
        o = oldr[(oldr.family == fam_) & oldr.representative]
        rr.append(dict(family=fam_, before=','.join(o.learner), after=','.join(g[g.representative].learner), same_label_before=','.join(oldr[(oldr.family == fam_) & oldr.representative_same_label].learner),
                       same_label_after=','.join(g[g.representative_same_label].learner), added_after_review='round 1'))
    pd.DataFrame(rr).to_csv(f'{OUT}/pool_matching_representatives.tsv', sep='\t', index=False)


def do_report():
    t = time.time()
    te = load_test()
    n = te['n']
    chosen = te['chosen']
    lab = dict(BASE); lab.update({k: v[1] for k, v in LEARNERS.items()})
    fam = {k: 'baseline' for k, _ in BASE}; fam.update({k: v[0] for k, v in LEARNERS.items()})
    fam['e2e_lgb_L6'] = 'baseline (end-to-end ablation L6, no stage 2)'; lab['e2e_lgb_L6'] = 'end-to-end L6 LightGBM (66 raw columns, no stage 2)'
    metas = {nm: json.load(open(f'{WORK}/meta_{nm}_s0.json')) for nm in LEARNERS if os.path.exists(f'{WORK}/meta_{nm}_s0.json')}
    cfg = {nm: json.dumps(m['config']) for nm, m in metas.items()}
    allq = np.ones(n, bool)
    # ---- full pool (primary condition)
    M = build_methods(te)
    stage1 = 'step3_' + chosen
    for nm, d in M.items():
        for mt in METRICS:
            assert not np.isnan(d['avg'][mt]).any(), f'{nm} {mt}: metrics must be defined on all {n} test queries in the full pool'
    rows, bt = summarize(M, te, allq, 'full pool')
    cap = pd.read_csv(f'{OUT}/stage1_captured_mass.tsv', sep='\t')
    capt = cap[cap.role == 'test'].set_index('aggregation').captured_relevance_mass
    for r in tag_rows(rows, fam, lab, cfg):
        r['stage1_captured_mass_at_K'] = capt[chosen] if not r['family'].startswith('baseline') else (capt['mean_p'] if r['method'] == 'step3_mean_p' else capt['sum_logp'] if r['method'] == 'step3_sum_logp' else np.nan)
    main = pd.DataFrame(rows)
    main.to_csv(f'{OUT}/test_metrics.tsv', sep='\t', index=False, float_format='%.5g')
    # ---- per seed
    sr = []
    for nm, d in M.items():
        for sd, s_ in zip(SEEDS, d['seeds']):
            sr.append(dict(learner=nm, seed=sd, **{mt: float(np.nanmean(s_[mt])) for mt in METRICS}))
            for mt in METRICS[:1]:
                e, lo, hi = bt.diff(s_[mt], M[stage1]['avg'][mt])
                sr[-1].update(primary_minus_stage1=e, primary_minus_stage1_lo=lo, primary_minus_stage1_hi=hi)
    pd.DataFrame(sr).to_csv(f'{OUT}/seeds_test_metrics.tsv', sep='\t', index=False, float_format='%.5g')
    # ---- paired differences: against stage 1 alone, within library, across family representatives
    reps = representatives()
    for nm in reps.learner:
        reps.loc[reps.learner == nm, 'test_primary_seed_avg'] = float(np.nanmean(M[nm]['avg']['primary']))
    reps.to_csv(f'{OUT}/representatives.tsv', sep='\t', index=False, float_format='%.5g')
    p1 = []
    for nm in LEARNERS:
        if nm in M:
            p1 += pair_row(M, nm, stage1, bt, f'{nm} - stage 1 alone ({stage1})')
    for nm in [k for k, _ in BASE[1:]] + (['e2e_lgb_L6'] if 'e2e_lgb_L6' in M else []):
        if nm != stage1:
            p1 += pair_row(M, nm, stage1, bt, f'{nm} - stage 1 alone ({stage1})')
    pd.DataFrame(p1).to_csv(f'{OUT}/paired_vs_stage1.tsv', sep='\t', index=False, float_format='%.5g')
    # learners minus the end-to-end L6 LightGBM: same 66 raw columns, no second stage (added after the audit); stage 1 itself lacks 26 of these columns
    pl6 = []
    if 'e2e_lgb_L6' in M:
        for nm in LEARNERS:
            if nm in M:
                pl6 += pair_row(M, nm, 'e2e_lgb_L6', bt, f'{nm} - end-to-end L6 LightGBM (same 66 raw columns, no stage 2)')
        pl6 += pair_row(M, stage1, 'e2e_lgb_L6', bt, f'{stage1} - end-to-end L6 LightGBM (same 66 raw columns, no stage 2)')
    pd.DataFrame(pl6).to_csv(f'{OUT}/paired_vs_l6.tsv', sep='\t', index=False, float_format='%.5g')
    pw = []
    for a_, b_, lib, kind in FAM_CONTRASTS:
        if a_ in M and b_ in M:
            pw += pair_row(M, a_, b_, bt, f'{a_} - {b_}', dict(library=lib, contrast_kind=kind))
    for col, kind in (('representative_same_label', 'across families, same-label representatives (graded-label pointwise; rule added after the audit)'),
                      ('representative', 'across families, declared representatives (the pointwise representative may carry the binary label, so label and family are mixed; note added after the audit)')):
        rp = reps[reps[col]].set_index('family').learner.to_dict()
        for fa, fb in (('listwise', 'pointwise'), ('listwise', 'pairwise'), ('pairwise', 'pointwise')):
            if fa in rp and fb in rp:
                pw += pair_row(M, rp[fa], rp[fb], bt, f'{fa} ({rp[fa]}) - {fb} ({rp[fb]})', dict(library='across families', contrast_kind=kind))
    pd.DataFrame(pw).to_csv(f'{OUT}/paired_within_library.tsv', sep='\t', index=False, float_format='%.5g')
    # ---- strata
    tl = LSZ[te['q']]
    strata = {'|Q|=2': te['qsz'] == 2, '|Q|=3': te['qsz'] == 3, '|Q|>=4': te['qsz'] >= 4, 'Korean books': te['kor'], 'Chinese books': ~te['kor']}
    strata.update({sn: fn(tl) for sn, fn in LSTRATA})
    jm = te['jmax']                                           # added after review (round 1): nearest-train Jaccard bands and the 동의보감 / other-books split
    strata.update({'nearest-train Jaccard < 0.5': jm < 0.5, 'nearest-train Jaccard 0.5-0.6': (jm >= 0.5) & (jm < 0.6), 'nearest-train Jaccard 0.6-0.7': (jm >= 0.6) & (jm < 0.7),
                   'nearest-train Jaccard >= 0.7': jm >= 0.7, 'Dongui Bogam (동의보감) formulas': te['dongui'], 'formulas of other books': ~te['dongui']})
    srows = []
    for sn, mk in strata.items():
        r_, _ = summarize(M, te, mk, 'full pool')
        for r in tag_rows(r_, fam, lab, cfg):
            r['stratum'] = sn
        srows += r_
    pd.DataFrame(srows).to_csv(f'{OUT}/test_by_stratum.tsv', sep='\t', index=False, float_format='%.5g')
    lineage_size_distribution()
    rank_tables(te, M, dict({'all': allq}, **strata))
    # ---- sensitivity: pool without the query's own lineage
    valid = ~te['own']
    Mn = build_methods(te, valid)
    r_, bt_n = summarize(Mn, te, allq, 'pool without own lineage')
    keep_bin = ((te['c'] == te['qsz'][:, None]) & valid).any(1)
    for r in tag_rows(r_, fam, lab, cfg):
        r['n_queries_with_binary_positive'] = int(keep_bin.sum())
        if r['metric'] == 'hit10_source':
            r.update(value=np.nan, lo=np.nan, hi=np.nan, n_queries=0)
    pd.DataFrame(r_).to_csv(f'{OUT}/test_pool_without_own_lineage.tsv', sep='\t', index=False, float_format='%.5g')
    pn = []
    for nm in LEARNERS:
        if nm in Mn:
            pn += [x for x in pair_row(Mn, nm, stage1, bt_n, f'{nm} - stage 1 alone ({stage1}), pool without own lineage') if x['metric'] != 'hit10_source']
    pd.DataFrame(pn).to_csv(f'{OUT}/paired_vs_stage1_without_own_lineage.tsv', sep='\t', index=False, float_format='%.5g')
    # ---- ablations
    report_ablations(te, M, bt, strata, fam)
    split_overlap()
    pool_matching_change(main)
    if os.path.exists(f'{WORK}/subsets_val_lgb_44.npz') and os.path.exists(f'{WORK}/subsets_val_lr_44.npz'):
        validation_checks(chosen)
    pcs, ccs = [], []
    for d in (0, 1, 2):
        f = f'{WORK}/pool_check_draw0.tsv' if d == 0 else f'{ws(d)}/pool_check.tsv'
        x = pd.read_csv(f, sep='\t')
        if 'es_draw' not in x:
            x.insert(0, 'es_draw', d)
        pcs.append(x)
        f = f'{WORK}/choice_check_draw0.tsv' if d == 0 else f'{ws(d)}/choice_check.tsv'
        x = pd.read_csv(f, sep='\t')
        if 'es_draw' not in x:
            x.insert(0, 'es_draw', d)
        ccs.append(x)
    pd.concat(pcs).to_csv(f'{OUT}/pool_check.tsv', sep='\t', index=False, float_format='%.5g')
    pd.concat(ccs).to_csv(f'{OUT}/stage1_choice_check.tsv', sep='\t', index=False, float_format='%.5g')
    # ---- bookkeeping
    leaks = [json.load(open(f)) for f in sorted(glob.glob(f'{WORK}/leak_*.json'))]
    pd.DataFrame(leaks).to_csv(f'{OUT}/leak_assertions.tsv', sep='\t', index=False)
    pd.DataFrame([dict({kk: vv for kk, vv in v.items() if kk != 'config'}, config=json.dumps(v['config'])) for k, v in metas.items()]).to_csv(
        f'{OUT}/run_configs.tsv', sep='\t', index=False, float_format='%.5g')
    plot_forest(main, lab)
    write_summary(te)
    progress(f'report done ({time.time()-t:.0f}s)')


def step_rows(S_by_name, order, te, strata, tags, bt_all):
    """metrics + CI for each ablation step and paired consecutive-step differences, overall / Korean / Chinese."""
    rows, drows = [], []
    pqs = {nm: pq(S_by_name[nm], te) for nm in order}
    for sn, mk in (('all', np.ones(te['n'], bool)), ('Korean books', te['kor']), ('Chinese books', ~te['kor'])):
        bt = Boot(te, mk)
        for nm in order:
            for mt in METRICS:
                est, lo, hi, nq = bt.ci(pqs[nm][mt])
                rows.append(dict(model=tags[nm]['model'], step=tags[nm]['step'], layers=tags[nm]['layers'], n_columns=tags[nm].get('n_columns'), stratum=sn, metric=mt, value=est, lo=lo, hi=hi,
                                 n_queries=nq, config=tags[nm].get('config', '')))
        for a_, b_ in zip(order[:-1], order[1:]):
            if tags[a_]['model'] != tags[b_]['model']:
                continue
            e, lo, hi = bt.diff(pqs[b_]['primary'], pqs[a_]['primary'])
            ref = bool(tags[b_].get('reference'))
            drows.append(dict(model=tags[b_]['model'], step=f'{tags[a_]["step"]} -> {tags[b_]["step"]}', kind='column-set comparison (drops the 26 added columns, different model; not a layer step)' if ref else 'layer step',
                              stratum=sn, diff=e, lo=lo, hi=hi, ci_excludes_0=bool(lo > 0 or hi < 0)))
    return rows, drows


LAYER_LABEL = {1: 'frequency, popularity and formula metadata', 2: 'monograph match', 3: 'dose', 4: 'single-herb context', 5: 'pair context', 6: 'composition context'}
CHAIN = [1, 3, 7, 15, 31, 63]                              # cumulative order L1, L1+L2, ... (the single order of the first analysis, now read off the subset fits)
KIND_NAME = {'lgb': 'LightGBM', 'lr': 'logistic regression'}


def load_subsets_test(kind, agg):
    return [np.load(f'{WORK}/subsets_test_{kind}_s{sd}.npz')[agg] for sd in SEEDS if os.path.exists(f'{WORK}/subsets_test_{kind}_s{sd}.npz')]


def layer_tables(te, M, stage1):
    """Layer contributions from all 64 layer subsets (added after review, round 1): Shapley contribution of every layer, leave-one-layer-out gain from the full model, the value of
    every subset, the cumulative order read off the subsets, and the validation counterpart (block-level models, 3 validation draws, one model seed)."""
    chosen = te['chosen']
    masks = {'all': np.ones(te['n'], bool), 'Korean books': te['kor'], 'Chinese books': ~te['kor']}
    C = shapley_coeffs()
    sh, lo_, sub, chain, steps = [], [], [], [], []
    res = {}
    for kind in KINDS:
        seeds = load_subsets_test(kind, chosen)
        if len(seeds) < len(SEEDS):
            continue
        vbar = np.mean(seeds, axis=0)
        for sn, mk in masks.items():
            r = shapley_boot(vbar, te['lin'], mk)
            res[(kind, sn)] = r
            idx = np.where(mk)[0]
            seed_phi = np.array([C @ np.r_[0.0, Vs[1:, idx].mean(1)] for Vs in seeds])
            seed_lo = np.array([Vs[ALLMASK, idx].mean() - np.r_[0.0, Vs[1:, idx].mean(1)][[ALLMASK ^ (1 << i) for i in range(NLAY)]] for Vs in seeds])
            for i in range(NLAY):
                lo, hi = np.percentile(r['phib'][i], [2.5, 97.5])
                sh.append(dict(learner=KIND_NAME[kind], source='test', stratum=sn, layer=f'L{i + 1}', layer_name=LAYER_LABEL[i + 1], shapley=r['phi0'][i], lo=lo, hi=hi,
                               per_seed=';'.join(f'{x:+.4f}' for x in seed_phi[:, i]), ci_excludes_0=bool(lo > 0 or hi < 0),
                               sign_same_in_all_seeds=bool((seed_phi[:, i] > 0).all() or (seed_phi[:, i] < 0).all()), n_queries=r['n'], seeds=len(seeds), added_after_review='round 1'))
                lo, hi = np.percentile(r['lolob'][i], [2.5, 97.5])
                lo_.append(dict(learner=KIND_NAME[kind], source='test', stratum=sn, layer=f'L{i + 1}', layer_name=LAYER_LABEL[i + 1], gain_from_full_model=r['lolo0'][i], lo=lo, hi=hi,
                                per_seed=';'.join(f'{x:+.4f}' for x in seed_lo[:, i]), ci_excludes_0=bool(lo > 0 or hi < 0), n_queries=r['n'], seeds=len(seeds), added_after_review='round 1'))
            for S in range(1, ALLMASK + 1):
                lo, hi = np.percentile(r['vb'][S], [2.5, 97.5])
                sub.append(dict(learner=KIND_NAME[kind], stratum=sn, subset=subset_name(S), n_layers=bin(S).count('1'), value=r['v0'][S], lo=lo, hi=hi, n_queries=r['n'], seeds=len(seeds), added_after_review='round 1'))
            for j, S in enumerate(CHAIN):
                lo, hi = np.percentile(r['vb'][S], [2.5, 97.5])
                chain.append(dict(model=KIND_NAME[kind], step=f'L{j + 1}', layers=' + '.join(LAYER_LABEL[x] for x in range(1, j + 2)),
                                  n_columns=sum(len(E2E_LAYERS[x]) for x in range(1, j + 2)), stratum=sn, metric='primary', value=r['v0'][S], lo=lo, hi=hi, n_queries=r['n'],
                                  config=json.dumps(dict(CONFIG, lr_device='CPU' if kind == 'lr' else None)), seeds=len(seeds)))
                if j:
                    d_ = r['vb'][S] - r['vb'][CHAIN[j - 1]]
                    lo, hi = np.percentile(d_, [2.5, 97.5])
                    steps.append(dict(model=KIND_NAME[kind], step=f'L{j} -> L{j + 1}', kind='layer step', stratum=sn, diff=r['v0'][S] - r['v0'][CHAIN[j - 1]], lo=lo, hi=hi, ci_excludes_0=bool(lo > 0 or hi < 0)))
            if kind == 'lgb':                                  # the step-3 model (stage 1) as a column-set comparison, not a layer step
                bt_ = Boot(te, mk)
                e, lo, hi, nq = bt_.ci(M[stage1]['avg']['primary'])
                chain.append(dict(model='LightGBM', step='step-3 model (stage 1; column-set comparison)', layers='the 40 step-3 columns only (drops f_pop_records, f_pop_books and the 24 prop_* columns)',
                                  n_columns=40, stratum=sn, metric='primary', value=e, lo=lo, hi=hi, n_queries=nq, config='', seeds=0))
                e, lo, hi = bt_.diff(M[stage1]['avg']['primary'], vbar[ALLMASK])
                steps.append(dict(model='LightGBM', step='L6 -> step-3 model (stage 1; column-set comparison)', kind='column-set comparison (drops the 26 added columns, different model; not a layer step)',
                                  stratum=sn, diff=e, lo=lo, hi=hi, ci_excludes_0=bool(lo > 0 or hi < 0)))
    # validation side
    vrows = []
    for kind in KINDS:
        if not os.path.exists(f'{WORK}/subsets_val_{kind}_44.npz'):
            continue
        rs = []
        for d in (0, 1, 2):
            qd, fd, A = load_val_subsets(kind, d)
            z = np.load(f'{ws(d)}/val_eval.npz')
            assert (z['qid'] == qd).all()
            pool = z['pool']; pos = np.searchsorted(fd, pool)
            c = z['c'].astype(float); src = (pool == qd[:, None]).argmax(1)
            V = np.zeros((ALLMASK + 1, len(qd)))
            for S in range(1, ALLMASK + 1):
                V[S] = pool_metrics(np.take_along_axis(A[S - 1], pos, 1), c, QSZ[qd], src)['primary']
            del A
            rs.append(shapley_boot(V, fam_id[qd], np.ones(len(qd), bool)))
        phi0 = np.mean([r['phi0'] for r in rs], axis=0)
        phib = np.mean([r['phib'] for r in rs], axis=0)
        lolo0 = np.mean([r['lolo0'] for r in rs], axis=0)
        lolob = np.mean([r['lolob'] for r in rs], axis=0)
        for i in range(NLAY):
            lo, hi = np.percentile(phib[i], [2.5, 97.5])
            per_d = [r['phi0'][i] for r in rs]
            sh.append(dict(learner=KIND_NAME[kind], source='validation (3 draws, one block-level model seed)', stratum='all', layer=f'L{i + 1}', layer_name=LAYER_LABEL[i + 1], shapley=phi0[i], lo=lo, hi=hi,
                           per_seed=';'.join(f'{x:+.4f}' for x in per_d), ci_excludes_0=bool(lo > 0 or hi < 0), sign_same_in_all_seeds=bool(all(x > 0 for x in per_d) or all(x < 0 for x in per_d)),
                           n_queries=int(np.mean([r['n'] for r in rs])), seeds=1, added_after_review='round 1'))
            lo, hi = np.percentile(lolob[i], [2.5, 97.5])
            lo_.append(dict(learner=KIND_NAME[kind], source='validation (3 draws, one block-level model seed)', stratum='all', layer=f'L{i + 1}', layer_name=LAYER_LABEL[i + 1], gain_from_full_model=lolo0[i],
                            lo=lo, hi=hi, per_seed=';'.join(f'{r["lolo0"][i]:+.4f}' for r in rs), ci_excludes_0=bool(lo > 0 or hi < 0), n_queries=int(np.mean([r['n'] for r in rs])), seeds=1, added_after_review='round 1'))
    shd = pd.DataFrame(sh)
    shd.to_csv(f'{OUT}/layer_shapley.tsv', sep='\t', index=False, float_format='%.5g')
    pd.DataFrame(lo_).to_csv(f'{OUT}/layer_leave_one_out.tsv', sep='\t', index=False, float_format='%.5g')
    pd.DataFrame(sub).to_csv(f'{OUT}/layer_subsets.tsv', sep='\t', index=False, float_format='%.5g')
    pd.DataFrame(chain).to_csv(f'{OUT}/ablation_end_to_end.tsv', sep='\t', index=False, float_format='%.5g')
    pd.DataFrame(steps).to_csv(f'{OUT}/ablation_end_to_end_steps.tsv', sep='\t', index=False, float_format='%.5g')
    # a layer "adds" only if its Shapley contribution excludes 0 (positive) overall, in Korean and in Chinese books, and on validation; the test sign must hold in every seed
    ar = []
    for kind in KINDS:
        for i in range(NLAY):
            g = lambda src, st: shd[(shd.learner == KIND_NAME[kind]) & (shd.source.str.startswith(src)) & (shd.stratum == st) & (shd.layer == f'L{i + 1}')]
            ga, gk, gc, gv = g('test', 'all'), g('test', 'Korean books'), g('test', 'Chinese books'), g('validation', 'all')
            if not len(ga) or not len(gv):
                continue
            pos_ = lambda x: bool(x.lo.iloc[0] > 0)
            ar.append(dict(learner=KIND_NAME[kind], layer=f'L{i + 1}', layer_name=LAYER_LABEL[i + 1], shapley_all=ga.shapley.iloc[0], lo_all=ga.lo.iloc[0], hi_all=ga.hi.iloc[0],
                           positive_all=pos_(ga), sign_same_in_all_seeds=bool(ga.sign_same_in_all_seeds.iloc[0]) and bool(ga.shapley.iloc[0] > 0), positive_korean=pos_(gk), positive_chinese=pos_(gc),
                           positive_validation=pos_(gv), adds=pos_(ga) and bool(ga.sign_same_in_all_seeds.iloc[0]) and pos_(gk) and pos_(gc) and pos_(gv), added_after_review='round 1'))
    pd.DataFrame(ar).to_csv(f'{OUT}/layer_adds.tsv', sep='\t', index=False, float_format='%.5g')


def report_ablations(te, M, bt, strata, fam):
    stage1 = 'step3_' + te['chosen']
    s1 = te['z']['s1_mean'] if te['chosen'] == 'mean_p' else te['z']['s1_logsum']
    layer_tables(te, M, stage1)
    # secondary: re-ranker layer ablation, conditional on the stage-1 shortlist
    ch = f'{WORK}/ablate_rr_choice.json'
    if os.path.exists(ch):
        best = json.load(open(ch))['listwise_representative']
        S2, order, tags = {}, [], {}
        for nm in ('lr_graded', best):
            steps = [(l, f'{WORK}/pred_{nm}_s0_{l}.npz') for l in LAYERS] + [('all raw layers + stacked step-3 probability', f'{WORK}/pred_{nm}_s0.npz')]
            for l, f in steps:
                if os.path.exists(f):
                    key = f'{nm}:{l}'
                    S2[key] = two_stage_scores(s1, te['pos'], np.load(f)['test'].reshape(-1, K))
                    order.append(key)
                    mf_ = f'{WORK}/meta_{nm}_s0_{l}.json' if l in LAYERS else f'{WORK}/meta_{nm}_s0.json'      # the number of features of each fit, as recorded when it was fitted
                    tags[key] = dict(model=nm, step=l, layers=(' + '.join(E2E_NAMES.get({'pop': 1, 'mono': 2, 'dose': 3, 'herb': 4, 'cross': 5, 'comp': 6}[x], x) for x in LAYERS[:LAYERS.index(l) + 1]) if l in LAYERS else l),
                                     n_columns=json.load(open(mf_))['n_features'] if os.path.exists(mf_) else None)
        r, d = step_rows(S2, order, te, None, tags, None)
        pd.DataFrame(r).to_csv(f'{OUT}/ablation_reranker_conditional.tsv', sep='\t', index=False, float_format='%.5g')
        pd.DataFrame(d).to_csv(f'{OUT}/ablation_reranker_conditional_steps.tsv', sep='\t', index=False, float_format='%.5g')


def plot_forest(main, lab):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p = main[main.metric == 'primary'].sort_values('value')
    fig, ax = plt.subplots(figsize=(7, 0.34 * len(p) + 1))
    y = np.arange(len(p))
    ax.errorbar(p.value, y, xerr=[np.nan_to_num(p.value - p.lo), np.nan_to_num(p.hi - p.value)], fmt='o', color='k', ms=4, lw=1)
    ax.set_yticks(y); ax.set_yticklabels(p.label, fontsize=7); ax.axvline(0, color='0.6', lw=0.6)
    ax.set_xlabel('nDCG@10 minus random expectation, full pool, test\n(learners: mean of 3 seeds; 95% lineage bootstrap CI)', fontsize=7)
    fig.tight_layout(); fig.savefig(f'{OUT}/fig_task2_primary.png', dpi=150); plt.close(fig)


def extra_tables(te, order):
    """Tables added after review (round 1): hyper-parameter and baseline selection, pool matching before/after, layer contributions, rank distribution, strata by Jaccard band and book."""
    L = []
    rd = lambda f: pd.read_csv(f'{OUT}/{f}', sep='\t')
    hs = rd('hyperparameters_selected.tsv')
    L += ['### Hyper-parameter settings of the declared grid, chosen on the draw-0 validation queries (added after review, round 1)', '', '| learner | ' + ' | '.join(HP_GRID) + ' | selected |', '|---|' + '---|' * (len(HP_GRID) + 1)]
    for nm in LEARNERS:
        g = hs[hs.learner == nm]
        if len(g):
            L.append(f'| {nm} | ' + ' | '.join(f'{g[g.hp == h].validation_primary.iloc[0]:.4f}' for h in HP_GRID) + f' | {g[g.selected].hp.iloc[0]} |')
    L += ['']
    bs = rd('baseline_selection.tsv')
    L += ['### Baseline settings chosen on the draw-0 validation queries (added after review, round 1)', '', '| baseline | configuration | validation primary | selected |', '|---|---|---|---|']
    for r in bs.itertuples():
        L.append(f'| {r.family} | {r.config} | {r.validation_primary:.4f} | {"yes" if r.selected else ""} |')
    L += ['']
    pm = rd('pool_matching_change.tsv'); pm = pm[pm.metric == 'primary']
    L += ['### Before and after the own-lineage matching of the train and validation pools, test primary metric (added after review, round 1)', '', '| method | before | after | change |', '|---|---|---|---|']
    for nm in order:
        g = pm[pm.method == nm]
        if len(g):
            r = g.iloc[0]
            L.append(f'| {nm} | {fmt(r.before, r.before_lo, r.before_hi)} | {fmt(r.after, r.after_lo, r.after_hi)} | {r.change:+.3f} |')
    pv_ = rd('pool_matching_verdicts.tsv')
    L += ['', '| comparison with stage 1 (primary) | before: difference, verdict | after: difference, verdict | verdict changed |', '|---|---|---|---|']
    for r in pv_.itertuples():
        L.append(f'| {r.comparison} | {r.before_diff:+.3f}, {r.before_verdict} | {r.after_diff:+.3f}, {r.after_verdict} | {"yes" if r.changed else ""} |')
    L += ['']
    if os.path.exists(f'{OUT}/layer_shapley.tsv'):
        sh = rd('layer_shapley.tsv'); ad = rd('layer_adds.tsv'); lo = rd('layer_leave_one_out.tsv')
        for kn in KIND_NAME.values():
            L += [f'### Layer contributions, {kn}: Shapley value over all 64 layer subsets (primary metric; test 3 seeds, validation 3 draws with one block-level model seed; added after review, round 1)', '',
                  '| layer | test, all queries | test, Korean books | test, Chinese books | validation | leave-one-layer-out (test, all) | adds |', '|---|---|---|---|---|---|---|']
            for i in range(1, NLAY + 1):
                def cell(src, st):
                    g = sh[(sh.learner == kn) & sh.source.str.startswith(src) & (sh.stratum == st) & (sh.layer == f'L{i}')]
                    return fmt(g.shapley.iloc[0], g.lo.iloc[0], g.hi.iloc[0]) if len(g) else ''
                g = lo[(lo.learner == kn) & lo.source.str.startswith('test') & (lo.stratum == 'all') & (lo.layer == f'L{i}')]
                a = ad[(ad.learner == kn) & (ad.layer == f'L{i}')]
                L.append(f'| L{i} {LAYER_LABEL[i]} | {cell("test", "all")} | {cell("test", "Korean books")} | {cell("test", "Chinese books")} | {cell("validation", "all")} | ' +
                         (fmt(g.gain_from_full_model.iloc[0], g.lo.iloc[0], g.hi.iloc[0]) if len(g) else '') + f' | {"yes" if len(a) and a.adds.iloc[0] else "no"} |')
            L += ['']
    rk = rd('rank_distribution.tsv')
    r0 = rk[rk.stratum == 'all']
    L += [f'### Rank of the source formula in the full pool of {POOL} (median rank, share of the pool, Hit@k; learners: mean of 3 seeds; random = expectation; added after review, round 1)', '',
          '| method | median rank (95% CI) | median rank / pool | Hit@1 | Hit@10 | Hit@50 | Hit@100 |', '|---|---|---|---|---|---|---|']
    for nm in order:
        g = r0[r0.method == nm]
        if len(g):
            r = g.iloc[0]
            L.append(f'| {nm} | {fmt(r.median_rank, r.median_rank_lo, r.median_rank_hi, 0)} | {r.median_rank_fraction:.3f} | ' + ' | '.join(fmt(r[f"hit{k}"], r[f"hit{k}_lo"], r[f"hit{k}_hi"]) for k in (1, 10, 50, 100)) + ' |')
    L += ['']
    ts = rd('test_by_stratum.tsv')
    bands = ['nearest-train Jaccard < 0.5', 'nearest-train Jaccard 0.5-0.6', 'nearest-train Jaccard 0.6-0.7', 'nearest-train Jaccard >= 0.7', 'Dongui Bogam (동의보감) formulas', 'formulas of other books']
    for mt in ('primary', 'hit10_source'):
        nq = {b: int(ts[(ts.stratum == b) & (ts.metric == mt)].n_queries.iloc[0]) for b in bands}
        L += [f'### Strata by the nearest-train herb-set Jaccard of the target formula and by book, {MLAB[mt]} (added after review, round 1)', '', '| method | ' + ' | '.join(f'{b} (n={nq[b]})' for b in bands) + ' |', '|---|' + '---|' * len(bands)]
        for nm in order:
            g = ts[(ts.method == nm) & (ts.metric == mt)]
            if len(g):
                r = {x.stratum: x for x in g.itertuples()}
                L.append(f'| {g.label.iloc[0]} | ' + ' | '.join(fmt(r[b].value, r[b].lo, r[b].hi) for b in bands) + ' |')
        L += ['']
    return L


def write_summary(te):
    """summary.md and the README results block, written from the TSVs."""
    main = pd.read_csv(f'{OUT}/test_metrics.tsv', sep='\t')
    chosen = te['chosen']
    L = []
    cap = pd.read_csv(f'{OUT}/stage1_captured_mass.tsv', sep='\t')
    L += ['### Stage 1: captured graded relevance mass at K=250', '', '| role | aggregation | queries | pool | K | captured mass | chosen |', '|---|---|---|---|---|---|---|']
    for r in cap.itertuples():
        L.append(f'| {r.role} | {r.aggregation} | {r.queries} | {r.pool} | {r.K} | {r.captured_relevance_mass:.3f} | {"yes" if r.chosen else ""} |')
    cc = pd.read_csv(f'{OUT}/stage1_choice_check.tsv', sep='\t')
    L += ['', '### Stage-1 choice check on the three validation-lineage draws (the aggregation stays the draw-0 decision)', '', '| validation draw | role | aggregation | captured mass at K=250 |', '|---|---|---|---|']
    for r in cc.itertuples():
        L.append(f'| {r.es_draw} | {r.role} | {r.aggregation} | {r.captured_relevance_mass:.3f} |')
    sn_ = pd.read_csv(f'{OUT}/test_pool_without_own_lineage.tsv', sep='\t')
    L += ['', f'### Main table: test, full pool of {POOL} formulas, {te["n"]} queries (95% lineage-bootstrap CI; learners = mean of 3 seeds per query); the pool without the query\'s own lineage is co-primary', '',
          '| method | family | primary: nDCG@10 minus random | primary, own lineage removed (co-primary) | seed mean ± SD (primary) | MAP | Recall@10 | Hit@10 of source | top 10 holds a formula covering >= half of Q | stage-1 captured mass |', '|---|---|---|---|---|---|---|---|---|---|']
    order = [k for k, _ in BASE] + list(LEARNERS)
    for nm in order:
        g = main[main.method == nm]
        if not len(g):
            continue
        r = {x.metric: x for x in g.itertuples()}
        sdv = f'{r["primary"].seed_mean:.3f} ± {r["primary"].seed_sd:.3f}' if r['primary'].n_seeds > 1 else '-'
        cp = r['primary'].stage1_captured_mass_at_K
        gn = sn_[(sn_.method == nm) & (sn_.metric == 'primary')]
        co = fmt(gn.value.iloc[0], gn.lo.iloc[0], gn.hi.iloc[0]) if len(gn) else ''
        L.append(f'| {r["primary"].label} | {r["primary"].family} | {fmt(r["primary"].value, r["primary"].lo, r["primary"].hi)} | {co} | {sdv} | ' +
                 ' | '.join(fmt(r[k].value, r[k].lo, r[k].hi) for k in ('map', 'recall10', 'hit10_source', 'cover_half10')) + f' | {"" if np.isnan(cp) else f"{cp:.3f}"} |')
    L += ['']
    pv = pd.read_csv(f'{OUT}/paired_vs_stage1.tsv', sep='\t')
    pv = pv[pv.metric == 'primary']
    L += [f'### Paired differences against stage 1 alone ({"step3_" + chosen}), primary metric, seed-averaged', '',
          'Stage 1 is the pointwise model on the 40 step-3 columns; the re-rankers also have 26 more columns (f_pop_records, f_pop_books, 24 prop_*), so "learner minus stage 1" mixes the extra columns and the second stage. The fair test of the second stage is the next table.', '',
          '| comparison | difference (95% CI) | per-draw/seed differences | verdict |', '|---|---|---|---|']
    for r in pv.itertuples():
        L.append(f'| {r.comparison} | {fmt(r.diff, r.lo, r.hi)} | {r.seed_diffs if isinstance(r.seed_diffs, str) else ""} | {r.verdict} |')
    L += ['']
    p6 = pd.read_csv(f'{OUT}/paired_vs_l6.tsv', sep='\t'); p6 = p6[p6.metric == 'primary']
    L += ['### Fair test of the second stage: each learner minus the end-to-end L6 LightGBM (same 66 raw columns, no stage 2), primary metric, seed-averaged', '',
          '| comparison | difference (95% CI) | per-draw/seed differences | verdict |', '|---|---|---|---|']
    for r in p6.itertuples():
        L.append(f'| {r.comparison} | {fmt(r.diff, r.lo, r.hi)} | {r.seed_diffs if isinstance(r.seed_diffs, str) else ""} | {r.verdict} |')
    L += ['']
    pw = pd.read_csv(f'{OUT}/paired_within_library.tsv', sep='\t')
    L += ['### Family contrasts (seed-averaged): only within one library and one label type (graded); label contrasts are listed separately and are not family contrasts; a family ordering is stated only where the verdict is not "not distinguishable"', '',
          '| library | kind | comparison | primary difference (95% CI) | per-draw/seed | verdict | MAP | Recall@10 |', '|---|---|---|---|---|---|---|---|']
    for k in pw.comparison.unique():
        g = {x.metric: x for x in pw[pw.comparison == k].itertuples()}
        L.append(f'| {g["primary"].library} | {g["primary"].contrast_kind} | {k} | {fmt(g["primary"].diff, g["primary"].lo, g["primary"].hi)} | {g["primary"].seed_diffs} | {g["primary"].verdict} | {fmt(g["map"].diff, g["map"].lo, g["map"].hi)} | {fmt(g["recall10"].diff, g["recall10"].lo, g["recall10"].hi)} |')
    L += ['']
    rp = pd.read_csv(f'{OUT}/representatives.tsv', sep='\t')
    L += ['### Family representatives (rule: largest 3-seed mean validation primary within the family, each seed on its own validation draw)', '',
          'Note added after the audit: the declared pointwise representative can be a binary-label learner, so a contrast against it mixes label and family. The same-label column restricts the pointwise family to the graded-label learners.', '',
          '| family | learner | label | validation primary (3-seed mean) | test primary (seed-averaged) | declared representative | same-label representative |', '|---|---|---|---|---|---|---|']
    for r in rp.itertuples():
        L.append(f'| {r.family} | {r.learner} | {r.label_type} | {r.validation_primary_mean:.3f} | {r.test_primary_seed_avg:.3f} | {"yes" if r.representative else ""} | {"yes" if r.representative_same_label else ""} |')
    L += ['']
    for nm_, ttl in (('ablation_end_to_end', 'End-to-end layer ablation (primary): step-3 pointwise model + layers, full test pool, no stage 2'),
                     ('ablation_reranker_conditional', 'Secondary, conditional on the stage-1 shortlist: re-ranker layer ablation (seed 0)')):
        f = f'{OUT}/{nm_}.tsv'
        if not os.path.exists(f):
            continue
        ab = pd.read_csv(f, sep='\t'); ab = ab[ab.metric == 'primary']
        dd = pd.read_csv(f'{OUT}/{nm_}_steps.tsv', sep='\t')
        L += [f'### {ttl}', '', '| model | step | layers | columns | all | Korean books | Chinese books |', '|---|---|---|---|---|---|---|']
        for (mo, st), g in ab.groupby(['model', 'step'], sort=False):
            r = {x.stratum: x for x in g.itertuples()}
            L.append(f'| {mo} | {st} | {g.layers.iloc[0]} | {"" if pd.isna(g.n_columns.iloc[0]) else int(g.n_columns.iloc[0])} | ' + ' | '.join(fmt(r[k].value, r[k].lo, r[k].hi) for k in ('all', 'Korean books', 'Chinese books')) + ' |')
        if 'kind' not in dd:
            dd['kind'] = 'layer step'
        L += ['', f'Paired differences between consecutive steps ({nm_}):', '', '| model | step | kind | all | Korean books | Chinese books |', '|---|---|---|---|---|---|']
        for (mo, st), g in dd.groupby(['model', 'step'], sort=False):
            r = {x.stratum: x for x in g.itertuples()}
            L.append(f'| {mo} | {st} | {g.kind.iloc[0]} | ' + ' | '.join(fmt(r[k].diff, r[k].lo, r[k].hi) for k in ('all', 'Korean books', 'Chinese books')) + ' |')
        L += ['']
    ts = pd.read_csv(f'{OUT}/test_by_stratum.tsv', sep='\t')
    sts = ['|Q|=2', '|Q|=3', '|Q|>=4', 'Korean books', 'Chinese books']
    nq = {s: int(ts[(ts.stratum == s) & (ts.metric == 'primary')].n_queries.iloc[0]) for s in sts}
    lst = [sn for sn, _ in LSTRATA]
    nql = {s: int(ts[(ts.stratum == s) & (ts.metric == 'primary')].n_queries.iloc[0]) for s in lst}
    for mt in ('primary',):
        L += [f'### Strata by the query\'s own-lineage size (evaluation only), {MLAB[mt]}', '', '| method | ' + ' | '.join(f'{s} (n={nql[s]})' for s in lst) + ' |', '|---|' + '---|' * len(lst)]
        for nm in order:
            g = ts[(ts.method == nm) & (ts.metric == mt)]
            if len(g):
                r = {x.stratum: x for x in g.itertuples()}
                L.append(f'| {g.label.iloc[0]} | ' + ' | '.join(fmt(r[s].value, r[s].lo, r[s].hi) for s in lst) + ' |')
        L += ['']
    vl = pd.read_csv(f'{OUT}/validation_by_lineage_size.tsv', sep='\t')
    vl = vl[vl.metric == 'primary']
    vs = [x for x in vl.stratum.unique()]
    nv = {x: vl[vl.stratum == x].n_queries_per_draw.iloc[0] for x in vs}
    L += ['### Validation queries (train side) by own-lineage size, primary metric (mean over the 3 validation draws; learner seed s on draw s)', '', '| method | ' + ' | '.join(f'{x} (n per draw = {nv[x]})' for x in vs) + ' |', '|---|' + '---|' * len(vs)]
    for nm in ['step3_mean_p', 'step3_sum_logp'] + list(LEARNERS):
        g = vl[vl.method == nm]
        if len(g):
            r = {x.stratum: x for x in g.itertuples()}
            L.append(f'| {nm} | ' + ' | '.join(fmt(r[x].value, r[x].lo, r[x].hi) if x in r else '' for x in vs) + ' |')
    L += ['']
    vc = pd.read_csv(f'{OUT}/validation_corroboration.tsv', sep='\t')
    L += ['### Validation corroboration of the test claims that involve no selection on validation (primary metric; mean over the 3 validation draws, CI from the draw-averaged lineage bootstrap)', '',
          'Layered models are trained per block on reference groups other than the block\'s two groups, so no validation query or candidate was in their training; learners and stage 1 are those of the main run.', '',
          'Agreement means: the validation CI excludes 0, its sign equals the sign of the test difference, and the sign is the same in all 3 draws.', '',
          '| claim | comparison | validation difference (95% CI) | per-draw | test difference | validation agrees with test |', '|---|---|---|---|---|---|']
    for r in vc.itertuples():
        L.append(f'| {r.claim} | {r.comparison} | {fmt(r.diff, r.lo, r.hi)} | {r.per_draw_diffs} | {"" if pd.isna(r.test_diff) else f"{r.test_diff:+.3f}"} | {"" if pd.isna(r.agrees_with_test) else ("yes" if r.agrees_with_test else "no")} |')
    L += ['']
    gp = pd.read_csv(f'{OUT}/validation_vs_test_gap.tsv', sep='\t')
    L += ['### Validation minus test, primary metric (validation labels feed the statistics behind the training rows; early-stopping optimism may also contribute)', '', '| method | validation (mean of 3 draws) | per draw | test | validation minus test |', '|---|---|---|---|---|']
    for r in gp.itertuples():
        L.append(f'| {r.method} | {r.validation_primary_mean_over_draws:.3f} | {r.per_draw} | {r.test_primary:.3f} | {r.validation_minus_test:+.3f} |')
    L += ['']
    so = pd.read_csv(f'{OUT}/split_overlap.tsv', sep='\t').iloc[0]
    L += [f'### Overlap of the test set with the test set of the earlier analysis (commit {EARLIER})', '', '| analysis formulas | earlier test | test | in both | share of test that was earlier test | share of earlier test still in test |', '|---|---|---|---|---|---|',
          f'| {int(so.analysis_formulas)} | {int(so.earlier_test)} | {int(so.test)} | {int(so.in_both)} | {so.share_of_test_that_was_earlier_test:.3f} | {so.share_of_earlier_test_still_in_test:.3f} |', '']
    ld = pd.read_csv(f'{OUT}/lineage_size_distribution.tsv', sep='\t')
    L += ['### Lineage size of the queries (formulas per lineage) and own-lineage share in the pools', '', '| role | queries | p10 | p25 | median | p75 | p90 | p99 | max | share in lineages > 91 |', '|---|---|---|---|---|---|---|---|---|---|']
    for r in ld.itertuples():
        L.append(f'| {r.role} | {r.queries} | {r.p10:.0f} | {r.p25:.0f} | {r.p50:.0f} | {r.p75:.0f} | {r.p90:.0f} | {r.p99:.0f} | {r.max} | {r.share_in_lineages_gt_91:.3f} |')
    pc = pd.read_csv(f'{OUT}/pool_check.tsv', sep='\t')
    L += ['', '| validation draw | role | queries | pool | own-lineage share in the pool | own-lineage members: mean / median / 90th percentile | excluding queries in lineages > 91 | only queries in lineages > 91 |', '|---|---|---|---|---|---|---|---|']
    for r in pc.itertuples():
        L.append(f'| {r.es_draw} | {r.role} | {r.queries} | {r.pool} | {r.own_lineage_share:.4f} | {r.own_members_mean:.1f} / {r.own_members_p50:.0f} / {r.own_members_p90:.0f} | {r.own_lineage_share_excl_queries_in_lineages_gt_91:.4f} | {"" if np.isnan(r.own_lineage_share_only_queries_in_lineages_gt_91) else f"{r.own_lineage_share_only_queries_in_lineages_gt_91:.4f}"} |')
    L += ['']
    for mt in ('primary', 'recall10'):
        L += [f'### Strata, {MLAB[mt]}', '', '| method | ' + ' | '.join(f'{s} (n={nq[s]})'.replace('|', '\\|') for s in sts) + ' |', '|---|' + '---|' * len(sts)]
        for nm in order:
            g = ts[(ts.method == nm) & (ts.metric == mt)]
            if len(g):
                r = {x.stratum: x for x in g.itertuples()}
                L.append(f'| {g.label.iloc[0]} | ' + ' | '.join(fmt(r[s].value, r[s].lo, r[s].hi) for s in sts) + ' |')
        L += ['']
    sn = pd.read_csv(f'{OUT}/test_pool_without_own_lineage.tsv', sep='\t')
    npri = int(sn[(sn.method == 'step3_' + chosen) & (sn.metric == 'primary')].n_queries.iloc[0])
    L += [f'### Sensitivity: pool without the query own lineage (primary metric on {npri} of {te["n"]} queries, the others have no relevant formula left; {int(sn.n_queries_with_binary_positive.iloc[0])} queries keep a binary positive, MAP and Recall@10 use only those; Hit@10 of the source is undefined)', '',
          '| method | primary | MAP (binary-positive queries only) | Recall@10 (binary-positive queries only) | top 10 holds a formula covering >= half of Q |', '|---|---|---|---|---|']
    for nm in order:
        g = {x.metric: x for x in sn[sn.method == nm].itertuples()}
        if g:
            L.append(f'| {g["primary"].label} | ' + ' | '.join(fmt(g[k].value, g[k].lo, g[k].hi) for k in ('primary', 'map', 'recall10', 'cover_half10')) + ' |')
    L += [''] + extra_tables(te, order)
    open(f'{OUT}/summary.md', 'w').write('\n'.join(L) + '\n')
    write_readme_block(te, main, L)


def write_readme_block(te, main, L):
    """README results block: findings are sentences whose numbers are filled from the TSVs, then summary.md's tables, then failures and limitations."""
    chosen = te['chosen']
    stage1 = 'step3_' + chosen                                # (shadows the stage-1 function of this module inside this function)
    rd = lambda f: pd.read_csv(f'{OUT}/{f}', sep='\t')
    pv = rd('paired_vs_stage1.tsv'); pv = pv[pv.metric == 'primary'].set_index('comparison')
    p6 = rd('paired_vs_l6.tsv'); p6 = p6[p6.metric == 'primary'].set_index('comparison')
    g1 = lambda m: main[(main.method == m) & (main.metric == 'primary')].iloc[0]
    st1, other, l6 = g1('step3_' + chosen), g1('step3_' + ('sum_logp' if chosen == 'mean_p' else 'mean_p')), g1('e2e_lgb_L6')
    nm_ = lambda x: x.split(' - ')[0]
    lrn = [k for k in LEARNERS]
    def split(df):
        ix = [i for i in df.index if nm_(i) in lrn]
        return ([i for i in ix if df.loc[i, 'verdict'] == 'above'], [i for i in ix if df.loc[i, 'verdict'] == 'below'], [i for i in ix if df.loc[i, 'verdict'] == 'not distinguishable'])
    u1, d1, n1 = split(pv)
    u6, d6, n6 = split(p6)
    cap = rd('stage1_captured_mass.tsv')
    cap_s = '; '.join(f'{r.role} {r.aggregation} {r.captured_relevance_mass:.3f}' for r in cap.itertuples())
    cc = rd('stage1_choice_check.tsv')
    cc_s = '; '.join(f'추첨 {d}: ' + ', '.join(f'{r.aggregation} {r.captured_relevance_mass:.3f}' for r in cc[(cc.es_draw == d) & (cc.role == "validation")].itertuples()) for d in (0, 1, 2))
    pw = rd('paired_within_library.tsv'); pw = pw[pw.metric == 'primary']
    fam = pw[pw.contrast_kind.str.startswith('family')]
    dec = fam[fam.verdict != 'not distinguishable']
    lab_ = pw[pw.contrast_kind.str.startswith('label')]
    rp = rd('representatives.tsv')
    sn = rd('test_pool_without_own_lineage.tsv')
    so = rd('split_overlap.tsv').iloc[0]
    vc = rd('validation_corroboration.tsv')
    gp = rd('validation_vs_test_gap.tsv').set_index('method')
    ci = lambda r: fmt(r.value, r.lo, r.hi)
    best_bin = {mt: main[(main.metric == mt) & (main.method != 'random')].sort_values('value', ascending=False).iloc[0] for mt in ('map', 'recall10', 'hit10_source')}
    npri = int(sn[(sn.method == 'step3_' + chosen) & (sn.metric == 'primary')].n_queries.iloc[0])
    lname = lambda ix: ', '.join(nm_(i) for i in ix) or '없음'
    vmap = {r.comparison: r.agrees_with_test for r in vc.itertuples()}                  # validation corroboration of each verdict (B3): every "above"/"below" verdict names its validation row
    def vname(ix, tmpl):
        out = []
        for i in ix:
            a = vmap.get(tmpl.format(nm=nm_(i)))
            out.append(nm_(i) + ('(검증 일치)' if a is True else '(검증 불일치)' if a is False else ''))
        return ', '.join(out) or '없음'
    vtag = lambda c: '(검증 일치)' if vmap.get(c) is True else '(검증 불일치)' if vmap.get(c) is False else ''
    def btag(b):                                              # a baseline named in a stage-1 verdict: the validation row 'stage 1 minus baseline'
        a = vmap.get(f'{stage1} - {b}')
        return b + ('(검증 일치)' if a is True else '(검증 불일치)' if a is False else '')
    T1, T6 = 'nm - stage 1 alone (' + stage1 + ')', 'nm - end-to-end L6 LightGBM (same 66 raw columns, no stage 2)'
    T1, T6 = T1.replace('nm', '{nm}', 1), T6.replace('nm', '{nm}', 1)
    F = [f'- **1단계.** 집계는 {chosen}(검증 질의에서 상위 250이 담는 분수 관련도 질량이 큰 쪽)이다. 포착 질량(K = 250): {cap_s}. 다른 두 검증 추첨에서 점검한 검증 질량(선택은 추첨 0의 것을 유지): {cc_s}. 1단계만 쓴 test 주 지표는 {ci(st1)}, 다른 집계는 {ci(other)}이다. 평균 p 기준선은 이전 분석(커밋 {EARLIER})의 test를 본 뒤 처음 생각해 낸 것이고, 이 분석에서는 두 집계를 처음부터 기준선으로 선언했다.',
         f'- **이전 분석과의 관계(공개).** 현재 test 처방의 {100 * so.share_of_test_that_was_earlier_test:.1f}%가 이전 분석(커밋 {EARLIER})의 test 처방이었다(이전 test의 {100 * so.share_of_earlier_test_still_in_test:.1f}%가 현재 test에 남음; 계통 해시는 그대로이고 계통이 합쳐졌을 뿐이다). 이전 분석의 test 결과가 이 설계(1단계 = 3단계 집계, 평균 p 기준선, 전체 풀 평가, 조기 종료 재설계)를 만들었다. 이 분석 안에서의 순서는 깨끗했다(집계 선택과 설계·코드 커밋이 test 포착 질량 계산보다 앞섰다). 그러므로 이 test 수치는 손대지 않은 hold-out이 아니다. 아래 검증 질의 표가 선택에 쓰이지 않은 주장에 대해 test 밖의 교차 확인을 준다.',
         f'- **학습기가 1단계에 더하는가(주의: 열 수가 다르다).** 1단계는 3단계 열 40개만 쓰고 재순위 학습기는 열 26개를 더 가지므로 "학습기 − 1단계"는 추가 열과 2단계를 섞는다. 시드 평균 점수의 짝지은 CI가 0을 포함하지 않고 시드 3개의 부호가 모두 같은 경우만 센다. 1단계보다 높은 학습기(검증 3추첨 교차 확인 표시): {vname(u1, T1)}. 낮은 학습기: {vname(d1, T1)}. 구분되지 않는 학습기 {len(n1)}개: {lname(n1)}. 1단계보다 낮은 기준선(검증 3추첨 교차 확인 표시): {", ".join(btag(nm_(i)) for i in pv.index if nm_(i) not in lrn and not nm_(i).startswith("step3_") and pv.loc[i, "verdict"] == "below") or "없음"}. 로그 p 합은 1단계의 다른 집계이며 1단계 선택에 검증을 썼으므로 검증 교차 확인이 없다(summary 표).',
         f'- **2단계의 공정한 시험.** 같은 66개 열을 쓰는 끝에서 끝까지 L6 LightGBM(2단계 없음; test 주 지표 {ci(l6)})과 비교한다. L6보다 높은 학습기(검증 3추첨 교차 확인 표시): {vname(u6, T6)}. 낮은 학습기: {vname(d6, T6)}. 구분되지 않는 학습기 {len(n6)}개: {lname(n6)}. 1단계 − L6: {fmt(p6.loc[[i for i in p6.index if nm_(i).startswith("step3_")][0], "diff"], p6.loc[[i for i in p6.index if nm_(i).startswith("step3_")][0], "lo"], p6.loc[[i for i in p6.index if nm_(i).startswith("step3_")][0], "hi"])}.',
         f'- **검증 질의의 교차 확인.** 선택에 검증을 쓰지 않은 주장 {len(vc)}개(학습기 − 1단계, 학습기 − L6, 1단계 − 기준선과 같은 라이브러리 안의 계열·라벨 대비[뒤의 둘은 검토 후 추가]; 층 기여는 Shapley 표의 검증 열) 중 검증 3추첨에서 CI가 0 밖이고 부호가 test 차이와 같으며 추첨 3개의 부호가 같은 것("일치")은 {int(vc.agrees_with_test.fillna(False).sum())}개이다. 일치하지 않는 {int((~vc.agrees_with_test.fillna(False).astype(bool)).sum())}개: ' + '; '.join(f'{r.comparison.split(" (")[0]} 검증 {fmt(r.diff, r.lo, r.hi)} 대 test {r.test_diff:+.3f}' for r in vc[~vc.agrees_with_test.fillna(False).astype(bool)].itertuples()) + '. 일치 여부는 test 차이의 CI가 아니라 점추정 부호를 기준으로 한다(표의 정의).',
         '- **계열(같은 라벨 안에서만).** 같은 라이브러리·같은 분수 라벨 안에서 시드 평균 CI가 0을 포함하지 않고 부호가 같은 차이: ' + ('; '.join(f'{r.comparison} {fmt(r.diff, r.lo, r.hi)}{vtag(r.comparison)}' for r in dec.itertuples()) if len(dec) else '없음') + '. 라벨 차이(분수 − 이진, 계열 비교 아님): ' + '; '.join(f'{r.comparison} {fmt(r.diff, r.lo, r.hi)}({r.verdict}){vtag(r.comparison)}' for r in lab_.itertuples()) + '. 그 밖의 순서는 주장하지 않는다.',
         '- **대표 학습기(검증 규칙).** 선언된 규칙: ' + ', '.join(f'{r.family} {r.learner}(검증 {r.validation_primary_mean:.3f}, test {r.test_primary_seed_avg:.3f})' for r in rp[rp.representative].itertuples()) + '. 감사 뒤에 덧붙인 주의: 점별 대표가 이진 라벨 학습기일 수 있어 대표 사이 대비는 라벨과 계열을 섞는다. 같은 라벨 대표(점별은 분수 라벨 학습기만): ' + ', '.join(f'{r.family} {r.learner}' for r in rp[rp.representative_same_label].itertuples()) + '(감사 뒤에 덧붙인 규칙).',
         f'- **이진 지표.** 전체 풀에서 이진 정답은 원 처방 자신(과 같은 계통 처방)이다. MAP 최고 점추정은 {best_bin["map"].label} {ci(best_bin["map"])}, Recall@10은 {best_bin["recall10"].label} {ci(best_bin["recall10"])}, 원 처방 Hit@10은 {best_bin["hit10_source"].label} {ci(best_bin["hit10_source"])}이다(점추정 순서이며 방법 사이 차이는 짝지은 표에서만 읽는다).',
         f'- **원 처방과 같은 계통을 뺀 풀.** 주 지표는 {npri}개 질의에서 계산한다(나머지는 관련 처방이 남지 않는다). 이진 정답이 남는 질의는 {te["n"]}개 중 {int(sn.n_queries_with_binary_positive.iloc[0])}개다.']
    # ---- findings added after review (round 1)
    pn1 = rd('paired_vs_stage1_without_own_lineage.tsv'); pn1 = pn1[pn1.metric == 'primary'].set_index('comparison')
    pn1.index = [i.replace(', pool without own lineage', '') for i in pn1.index]
    un, dn, nn_ = split(pn1)
    F.append(f'- **원 처방과 같은 계통을 뺀 풀(공동 1차, 주 지표 질의 {npri}개)에서 학습기 − 1단계.** 높은 학습기: {lname(un)}. 낮은 학습기: {lname(dn)}. 구분되지 않는 학습기 {len(nn_)}개: {lname(nn_)}. 이 풀에서 이진 정답이 남는 질의는 {int(sn.n_queries_with_binary_positive.iloc[0])}개이므로 이진 지표를 인용할 때는 n = {int(sn.n_queries_with_binary_positive.iloc[0])}을 함께 적는다.')
    pm = rd('pool_matching_change.tsv'); pm = pm[pm.metric == 'primary'].set_index('method')
    pvv, rr_ = rd('pool_matching_verdicts.tsv'), rd('pool_matching_representatives.tsv')
    pcx = rd('pool_check.tsv'); pc0 = pcx[pcx.es_draw == 0].set_index('role')
    chg = [pm.loc[k, 'change'] for k in lrn if k in pm.index]
    changed = pvv[pvv.changed].comparison.tolist()
    F.append(f'- **자기 계통 몫 맞춤(검토 후 추가).** train·검증 풀에서 자기 계통 처방을 test 분포에 맞춰 덜어 냈다(추첨 0의 풀 안 자기 계통 처방 수 평균: train {pc0.loc["train", "own_members_mean"]:.1f}, 검증 {pc0.loc["es", "own_members_mean"]:.1f}, test {pc0.loc["test", "own_members_mean"]:.1f}). 1단계는 풀에 의존하지 않아 변하지 않는다. 학습기의 test 주 지표 변화는 {min(chg):+.3f} ~ {max(chg):+.3f}이다. 1단계 대비 판정이 바뀐 비교 {len(changed)}개: {", ".join(x.split(" - ")[0] for x in changed) or "없음"}. 대표 학습기(선언된 규칙): ' + '; '.join(f'{r.family} {r.before} → {r.after}' for r in rr_.itertuples()) + '. 하이퍼파라미터는 선언된 격자(`hyperparameters_selected.tsv`)에서 검증으로 다시 골랐다.')
    try:                                                      # binary-label learners: the validation-vs-test sign flip before and after the own-lineage matching (added after review, round 1)
        vb_ = git_task2_tsv('validation_corroboration.tsv').set_index('comparison')
        vn_ = vc.set_index('comparison')
        cells = []
        for nm in ('lr', 'lgb_bin', 'cb_bin'):
            k = f'{nm} - stage 1 alone ({stage1})'
            if k in vb_.index and k in vn_.index:
                cells.append(f'{nm}: 맞춤 전 검증 {vb_.loc[k, "diff"]:+.3f}, test {vb_.loc[k, "test_diff"]:+.3f}; 맞춤 뒤 검증 {vn_.loc[k, "diff"]:+.3f}, test {vn_.loc[k, "test_diff"]:+.3f}')
        flip = [nm for nm in ('lr', 'lgb_bin', 'cb_bin') if f'{nm} - stage 1 alone ({stage1})' in vn_.index and np.sign(vn_.loc[f'{nm} - stage 1 alone ({stage1})', 'diff']) != np.sign(vn_.loc[f'{nm} - stage 1 alone ({stage1})', 'test_diff'])]
        big = [nm for nm in ('lr', 'lgb_bin', 'cb_bin') if f'{nm} - stage 1 alone ({stage1})' in vn_.index and abs(vn_.loc[f'{nm} - stage 1 alone ({stage1})', 'diff'] - vn_.loc[f'{nm} - stage 1 alone ({stage1})', 'test_diff']) > 0.01]
        F.append('- **이진 라벨 학습기의 검증 − test 부호(자기 계통 몫 맞춤 전후; 학습기 − 1단계, 주 지표).** ' + '; '.join(cells) + f'. 맞춤 뒤에도 검증과 test의 부호가 다른 이진 라벨 학습기: {", ".join(flip) or "없음"}. 검증 차이와 test 차이의 크기가 0.01 넘게 다른 학습기: {", ".join(big) or "없음"}(`validation_vs_test_gap.tsv`).')
    except (subprocess.CalledProcessError, FileNotFoundError, KeyError):
        pass
    base_nm = [k for k, _ in BASE if k not in ('random', 'step3_mean_p', 'step3_sum_logp')]
    bl = lambda v: [k for k in base_nm if f'{k} - stage 1 alone ({stage1})' in pv.index and pv.loc[f'{k} - stage 1 alone ({stage1})', 'verdict'] == v]
    bsel = json.load(open(f'{WORK}/baseline_selected.json'))
    F.append(f'- **기준선.** 기준선은 무작위(기댓값), 처방 인기도, 약재 단일 적응증 조회, HEPM 영감 농축(HEPM-inspired), 사례 기반과, 검토 후 더한 약재 프로필 나이브 베이즈(`{bsel["naive_bayes"]}`), 저순위 행렬 분해(`{bsel["matrix_factorisation"]}`)이다. 로그 p 합은 1단계의 다른 집계이지 기준선이 아니다. 1단계보다 구분되게 낮은 기준선(검증 3추첨 교차 확인 표시): {", ".join(btag(k) for k in bl("below")) or "없음"}; 높은 기준선: {", ".join(btag(k) for k in bl("above")) or "없음"}; 구분되지 않는 기준선: {", ".join(bl("not distinguishable")) or "없음"}. 나이브 베이즈 test 주 지표 {ci(g1("naive_bayes"))}, 행렬 분해 {ci(g1("matrix_factorisation"))}.')
    if os.path.exists(f'{OUT}/layer_adds.tsv'):
        ad, sh, lo_ = rd('layer_adds.tsv'), rd('layer_shapley.tsv'), rd('layer_leave_one_out.tsv')
        for kn in KIND_NAME.values():
            a_ = ad[ad.learner == kn]
            g_ = sh[(sh.learner == kn) & sh.source.str.startswith('test') & (sh.stratum == 'all')]
            l_ = lo_[(lo_.learner == kn) & (lo_.source == 'test') & (lo_.stratum == 'all')]
            pos_t = [r.layer for r in g_.itertuples() if r.lo > 0]
            adds_ = list(a_[a_.adds].layer)
            rest_ = [x for x in a_.layer if x not in adds_]
            close = ('여섯 층 모두 이 규칙을 통과했다(64개 부분집합에 걸친 평균 한계 이득이며 한 순서의 증가가 아니다).' if not rest_ else
                     f'"각 층이 더한다"는 주장은 하지 않는다(규칙을 통과하지 못한 층: {", ".join(rest_)}).')
            F.append(f'- **층 기여, {kn}(64개 부분집합의 Shapley 값; 주 지표).** test 전체에서 CI가 0 위인 층: {", ".join(pos_t) or "없음"}. 한국서·중국서·검증에서도 모두 0 위이고 test 시드 부호가 같아 "더한다"고 말하는 층: {", ".join(adds_) or "없음"}. 값: ' +
                     ', '.join(f'{r.layer} {fmt(r.shapley, r.lo, r.hi)}' for r in g_.itertuples()) +
                     f'. {close} 한 순서에서 본 누적 증가는 순서에 의존한다. 전체 모델에서 한 층을 뺄 때 test 점수가 떨어지는 층(CI가 0 위): {", ".join(l_[l_.lo > 0].layer) or "없음"}; 오히려 오르는 층(CI가 0 아래): {", ".join(l_[l_.hi < 0].layer) or "없음"}.')
    rk = rd('rank_distribution.tsv'); r0 = rk[rk.stratum == 'all'].set_index('method')
    s1r, rnd_ = r0.loc[stage1], r0.loc['random']
    cvr = main[(main.method == stage1) & (main.metric == 'cover_half10')].iloc[0]
    cvn = main[(main.method == 'random') & (main.metric == 'cover_half10')].iloc[0]
    F.append(f'- **절대 수준.** 문서화된 처방이 상위 10에 드는 비율은 1단계에서 {fmt(s1r.hit10, s1r.hit10_lo, s1r.hit10_hi)}로 약 {round(1 / s1r.hit10)}개 질의 중 1개이고, 무작위 기댓값은 {rnd_.hit10:.4f}(약 {round(1 / rnd_.hit10)}개 중 1개)이다. 1단계에서 원 처방 순위의 중앙값은 {fmt(s1r.median_rank, s1r.median_rank_lo, s1r.median_rank_hi, 0)}(풀 {POOL}개의 {100 * s1r.median_rank_fraction:.1f}%), Hit@1 {s1r.hit1:.3f}, Hit@50 {s1r.hit50:.3f}, Hit@100 {s1r.hit100:.3f}이다. 상위 10에 Q의 절반 이상을 덮는 처방이 든 질의의 비율은 1단계 {fmt(cvr.value, cvr.lo, cvr.hi)}, 무작위 기댓값 {cvn.value:.3f}이다.')
    ts_ = rd('test_by_stratum.tsv'); ts_ = ts_[(ts_.method == stage1) & (ts_.metric == 'primary')].set_index('stratum')
    strat = ['nearest-train Jaccard < 0.5', 'nearest-train Jaccard 0.5-0.6', 'nearest-train Jaccard 0.6-0.7', 'nearest-train Jaccard >= 0.7', 'Dongui Bogam (동의보감) formulas', 'formulas of other books']
    F.append('- **층별 1단계 주 지표(평가 전용).** ' + '; '.join(f'{k} (n={int(ts_.loc[k, "n_queries"])}) {fmt(ts_.loc[k, "value"], ts_.loc[k, "lo"], ts_.loc[k, "hi"])}' for k in strat) + '.')
    if 'own-lineage size 1' in ts_.index:                     # cold-start observation (decision wording item 20): target formulas whose lineage holds no other formula
        sg = ts_.loc['own-lineage size 1']
        rel = '전체 점추정보다 낮다' if sg.hi < st1.value else '전체 점추정보다 높다' if sg.lo > st1.value else '전체 점추정과 구분되지 않는다'
        F.append(f'- **단독 계통 처방(콜드스타트 관찰; 평가 전용, 짝짓지 않은 기술 비교).** 계통에 처방이 1개뿐인 목표 처방(n={int(sg.n_queries)})의 1단계 주 지표는 {fmt(sg.value, sg.lo, sg.hi)}이고 전체 질의의 {fmt(st1.value, st1.lo, st1.hi)}와 비교해 {rel}(단독 계통 CI가 전체 점추정을 {"포함한다" if sg.lo <= st1.value <= sg.hi else "포함하지 않는다"}).')
    F.append(f'- **질의 선택과 해석 범위.** |Q| ≥ 2는 test 처방 {POOL}개 중 {te["n"]}개를 남기고 그중 한국서는 {int(te["kor"].sum())}개이다. 가장 큰 test 계통은 {int(LSZ[TEF].max())}개이고 이보다 큰 계통은 모두 train에 있어, 계통 간 일반화는 주로 작은 계통에서 검증된다. 시드 평균 CI는 고정된 test 하나에서 모델 잡음을 평균한 것이며 분할 변동은 포함하지 않는다.')
    bsr = rd('baseline_selection.tsv'); nbm_ = bsr[bsr.config.str.startswith('nbm_')].validation_primary
    nbm_s = (f'프로필 평균 형태의 {len(nbm_)}개 설정은 검증 주 지표가 모두 {nbm_.iloc[0]:.4f}로 같았고(무작위 기댓값보다 낮다) 선택되지 않았다. ' if len(nbm_) and nbm_.round(6).nunique() == 1 else '')
    lrn_gap = [k for k in lrn if k in gp.index]
    gmin, gmax = min(gp.loc[k, 'validation_minus_test'] for k in lrn_gap), max(gp.loc[k, 'validation_minus_test'] for k in lrn_gap)
    big_test = int(LSZ[TEF].max())
    lim = ['- 학습기는 1단계가 올려 준 상위 250 안에서만 순서를 바꾼다. 250 밖의 관련 처방은 학습기가 건질 수 없다(포착 질량 표). 지표는 전체 풀 기준이므로 1단계가 놓친 것은 모든 학습기에 같은 손실이다.',
           '- train 질의의 1단계 점수는 후보 그룹마다 다른 접힘 모델(OOF)에서 나온다. test는 하나의 모델이다.',
           f'- 시드 s는 모델 시드와 조기 종료(검증) 계통의 s번째 추첨을 함께 바꾼다(검증 계통이 풀 크기 {POOL}개 이상이 될 때까지 계통을 모으는 같은 규칙; 로지스틱 회귀도 추첨에 따라 달라진다). 학습 불확실성은 시드 3개로 거칠게만 본다. CI는 test 질의(계통 부트스트랩)의 불확실성이며 학습 불확실성은 포함하지 않는다.',
           f'- 평균 p 집계와 1단계 설계는 이전 분석(커밋 {EARLIER})의 test를 본 뒤에 만들어졌다(이 분석에서는 처음부터 선언). 현재 test는 이전 test와 크게 겹치고 설계가 이전 test 결과에 반응했다(위 공개 문단).',
           f'- 검증 계통의 라벨이 학습 행의 통계에 들어간다(학습 행은 자기 그룹을 뺀 나머지 그룹의 통계를 쓰고, 그 그룹에 검증 계통 처방이 있다). 검증 점수가 낙관적일 수 있다. 관찰된 검증 − test는 학습기에서 {gmin:+.3f} ~ {gmax:+.3f}(부호가 일정하지 않다), 1단계에서 {gp.loc["step3_" + chosen, "validation_minus_test"]:+.3f}이다(`validation_vs_test_gap.tsv`; 조기 종료의 낙관과 추첨별 검증 질의의 차이도 섞여 있어 편향의 크기는 확인되지 않았다). 대표 학습기 규칙과 조건부 제거의 학습기 선택이 검증 점수에 의존하므로 이 점을 감안해 읽는다.',
           '- 이진 라벨 점별 학습기(지시된 설정)는 양성이 희박하다(학습 행의 이진 정답 수는 `train_binary_positives.txt`). 분수 라벨 점별 통제와 짝지어 읽는다.',
           '- 어휘 밖 적응증은 질의와 관련도에서 빠진다.', '- LightGBM OpenCL GPU 학습은 비결정적일 수 있다(시드 표가 이 변동을 거칠게 보여 준다).',
           '- 이 결과는 문헌 검색과 적응증 주석의 용도에 대한 것이다. 환자 수준의 처방 선택은 변증과 안전성 평가가 필요해 범위 밖이고, 순위는 처방용으로 쓸 수 없다.',
           '- 층 기여는 64개 부분집합의 평균 한계 이득이다. 검증 쪽 층 모델은 블록 단위 학습의 모델 시드 1개이고 검증 추첨 3개로 평균했다. 이 층 배정(8.3절 표) 밖의 층 분할에서는 값이 달라질 수 있다.',
           '- 하이퍼파라미터는 선언된 격자 3개 설정에서 추첨 0 검증으로 골랐고(모델 시드 0) 다른 추첨과 시드에는 같은 설정을 쓴다. 격자 밖은 탐색하지 않았다.',
           '- 검증 계통은 test의 가장 큰 계통 이하의 계통에서만 뽑고 풀 크기의 1.1배 이상을 담는다(자기 계통 처방을 덜어 내고 다른 처방으로 채울 여유). 추첨에 따라 검증 풀의 자기 계통 몫이 test와 다를 수 있다(`pool_check.tsv`).',
           f'- 나이브 베이즈(선택: `{bsel["naive_bayes"]}`)는 처방에 든 약재만 쓰고 약재 사이 독립을 가정한다. 곱 형태는 큰 처방일수록 항이 많아 크기에 치우친다. {nbm_s}'
           f'행렬 분해(선택: `{bsel["matrix_factorisation"]}`)는 {"교대 최소제곱(ALS)" if bsel["matrix_factorisation"].startswith("mfals") else "절단 SVD와 릿지 회귀"}로 학습한 것이다(설정은 `baseline_selection.tsv`).',
           '- 이번 라운드에서 하지 않은 것(한계로 적는다): 어휘를 ICD-11 제26장에 고정하는 일, 가공 변형, 약재 정체성 슬롯(특정 약대 조합).',
           f'- train 풀의 질의 계통 몫이 test 풀보다 크다(`pool_check.tsv`): 큰 계통이 train에 들어 있기 때문이며 풀 크기와 구성 규칙만으로는 맞출 수 없다. 계통 크기 > 91 층의 기준 91은 20,120개 전체 처방에서 가장 큰 test 계통의 크기이고, 분석 집합에서 가장 큰 test 계통은 {big_test}개이다(층은 "어떤 test 계통보다 큰"의 뜻이다).']
    block = ['', f'결과는 `report`가 `results/task2/*.tsv`에서 쓴 것이다. test 질의 {te["n"]}개, 전체 풀 {POOL}개.', '', '**발견(수치는 TSV에서 채움)**', ''] + F + ['', '**표** (같은 내용이 `results/task2/summary.md`)', ''] + L + ['', '**실패와 한계**', ''] + lim + ['']
    if os.environ.get('T2_NO_README'):
        open(f'{OUT}/summary.md', 'a').write('\n### Failures and limitations\n\n' + '\n'.join(lim) + '\n')
        return
    p = f'{HERE}/results/README.md'
    s = open(p).read()
    a, b = s.index('<!-- results-begin -->'), s.index('<!-- results-end -->')
    open(p, 'w').write(s[:a] + '<!-- results-begin -->\n' + '\n'.join(block) + '\n' + s[b:])
    open(f'{OUT}/summary.md', 'a').write('\n### Failures and limitations\n\n' + '\n'.join(lim) + '\n')


# ====================================================================== rigour checks
def selftest():
    lines = []
    say = lambda s: (lines.append(s), print(s, flush=True))
    # 1. metric unit tests: closed forms (N = 10) and full-pool versions (N = 60; ideal over the whole pool)
    metric_selftest()
    say('metrics: closed-form checks (N=10) ok')
    rng = np.random.default_rng(1)
    N, nq = 60, 20000
    c = np.zeros((1, N), int); c[0, [3, 17, 29]] = [2, 1, 2]; qs = np.array([2])
    R, B = c / 2.0, c == 2
    top = np.zeros((1, N)); top[0, 3] = 3.0                          # best formula (relevance 1) at rank 1, the rest in index order: 17 and 29 sit at ranks 18 and 30
    m = query_metrics(top - np.arange(N)[None, :] * 1e-3, R, B, np.array([3]))
    ideal = (np.sort(R[0])[::-1][:10] * DISC).sum()
    dcg = 1.0 * DISC[0]
    assert abs(m['ndcg10'][0] - dcg / ideal) < 1e-12 and m['ndcg10'][0] < 1, 'nDCG ideal must be over the full pool, not over what was retrieved'
    Sr = rng.random((nq, N))
    Mr = query_metrics(Sr, np.tile(R, (nq, 1)), np.tile(B, (nq, 1)), np.full(nq, 3))
    ref = query_metrics(Sr[:1], R, B, np.array([3]))['rnd']
    assert abs(np.nanmean(Mr['primary'])) < 4e-3, np.nanmean(Mr['primary'])
    assert abs(np.nanmean(Mr['map']) - ref['map'][0]) < 4e-3 and abs(np.nanmean(Mr['recall10']) - ref['recall10'][0]) < 4e-3
    assert abs(np.nanmean(Mr['hit10_source']) - ref['hit10_source'][0]) < 4e-3
    say(f'metrics: full-pool random expectations match Monte Carlo (N={N}): primary {np.nanmean(Mr["primary"]):+.4f}, MAP {np.nanmean(Mr["map"]):.4f} vs {ref["map"][0]:.4f}, '
        f'Recall@10 {np.nanmean(Mr["recall10"]):.4f} vs {ref["recall10"][0]:.4f}, Hit@10 {np.nanmean(Mr["hit10_source"]):.4f} vs {ref["hit10_source"][0]:.4f}; nDCG ideal over the full pool ok')
    # 2. pools and validation lineages
    pools = build_pools()
    chk = pool_check(pools)
    say(f'validation lineages: {len(ES_L)} of {N_LIN} train lineages ({len(ES_L)/N_LIN:.3f}) hold {ES_N} formulas (>= {POOL}); training queries {len(QTRN)}, validation queries {len(QES)}')
    for r in chk.itertuples():
        say(f'pool {r.role}: queries {r.queries}, size {r.pool}, own-lineage share {r.own_lineage_share:.4f}, eligible formulas {r.eligible_formulas}')
    # 2b. validation-lineage draws (added after the audit): each draw holds >= POOL formulas, its lineages are absent from its training rows, test rows are shared
    z0 = np.load(f'{WORK}/rows.npz') if os.path.exists(f'{WORK}/rows.npz') else None
    for d in (0, 1, 2):
        el, en, _ = es_lineages(d)
        assert en >= POOL
        f = f'{ws(d)}/rows.npz'
        if os.path.exists(f):
            z = np.load(f)
            esf = np.isin(fam_id, el) & TRN
            tr = z['role'] == 0
            assert not esf[z['qid'][tr]].any() and not esf[z['fid'][tr]].any(), f'draw {d}: validation lineages in training rows'
            va = z['role'] == 1
            assert esf[z['qid'][va]].all() and esf[z['fid'][va]].all(), f'draw {d}: validation rows must stay inside the validation lineages'
            assert (z['role'] == 2).sum() == (z0['role'] == 2).sum() and (z['fid'][z['role'] == 2] == z0['fid'][z0['role'] == 2]).all(), f'draw {d}: test shortlist must be shared'
            say(f'validation draw {d}: {len(el)} lineages, {en} formulas; training rows hold no validation-lineage formula; validation rows stay inside; test shortlist identical to draw 0')
        else:
            say(f'validation draw {d}: {len(el)} lineages, {en} formulas (rows not built yet)')
    # 3. leak assertions of every block definition
    for b in blocks():
        Pm, Em, jk = block_sets(b)
        leak_assert(b, Pm, Em, jk)
    say(f'leak assertions: {len(blocks())} block definitions ok (reference groups disjoint from {{k, j}}, test reference = train only)')
    # 4. test labels do not reach test statistics (and the stage-1 model is trained on train rows only)
    Pm, Em = TRN.copy(), TST.copy()
    sel = Pm[s3.ROWS['a']['ii']]
    assert not TST[s3.ROWS['a']['ii'][sel]].any()
    st_a = s3.label_stats_oof(Pm, Em, 0)
    keys = ('freq', 'ctx', 'pmax', 'pmean', 'emax', 'emean', 'hmax', 'hmean')
    saved = Yf[TST].copy(); Yf[TST] = 0
    try:
        st_b = s3.label_stats_oof(Pm, Em, 0)
    finally:
        Yf[TST] = saved
    for k in keys:
        assert np.allclose(st_a[k][TST], st_b[k][TST], equal_nan=True), k
    say('source labels: zeroing every test formula label leaves all test-side corpus statistics unchanged (a test formula\'s own labels never enter its stage-1 score)')
    # 6. checks added after review (round 1)
    rng = np.random.default_rng(5)
    Rr = np.zeros((1, 60)); Rr[0, [3, 11, 40]] = [1.0, 0.5, 0.5]; Rr[0, [5, 6]] = 0.25
    Mc = query_metrics(rng.random((100000, 60)), np.tile(Rr, (100000, 1)), np.tile(Rr >= 1.0, (100000, 1)), np.full(100000, 3))
    ref = query_metrics(rng.random((1, 60)), Rr, Rr >= 1.0, np.array([3]))['rnd']['cover_half10'][0]
    assert abs(np.nanmean(Mc['cover_half10']) - ref) < 5e-3, (np.nanmean(Mc['cover_half10']), ref)
    assert abs(np.nanmean(Mc['rank_source']) - 30.5) < 0.2
    say(f'metrics: top-10 coverage expectation matches Monte Carlo ({np.nanmean(Mc["cover_half10"]):.4f} vs {ref:.4f}); the random rank of the source averages {np.nanmean(Mc["rank_source"]):.1f} (expected 30.5)')
    Vt = np.zeros((ALLMASK + 1, 7)); Vt[1:] = rng.random((ALLMASK, 7))
    r_ = shapley_boot(Vt, np.arange(7), np.ones(7, bool), B=50)
    assert abs(r_['phi0'].sum() - Vt[ALLMASK].mean()) < 1e-12 and np.allclose(r_['phib'].sum(0), r_['vb'][ALLMASK])
    from itertools import combinations as _cb
    from math import factorial as _f
    v_ = Vt.mean(1)
    i_ = 2
    bf = sum(_f(len(S_)) * _f(NLAY - len(S_) - 1) / _f(NLAY) * (v_[sum(1 << l for l in S_) | (1 << i_)] - v_[sum(1 << l for l in S_)])
             for k_ in range(NLAY) for S_ in _cb([l for l in range(NLAY) if l != i_], k_))
    assert abs(bf - r_['phi0'][i_]) < 1e-12
    say('Shapley: the layer values sum to v(all layers) - v(empty) and match the brute-force definition on random subset values')
    _, nm_ = pair_features(np.array([0, 1]), np.array([0, 1]), {k: np.zeros((nF, nV), np.float32) for k in ('freq', 'freqr', 'ctx', 'pmax', 'pmean', 'emax', 'emean', 'hmax', 'hmean')})
    assert sorted(sum(E2E_LAYERS.values(), [])) == sorted(nm_) and len(nm_) == 66
    say('layers: the six layers partition the 66 columns exactly once')
    pls = build_pools()
    chk2 = pool_check(pls)
    sh_ = chk2.set_index('role').own_lineage_share
    assert abs(sh_['train'] / sh_['test'] - 1) < 0.05, sh_
    say(f'pools (draw {ES_SEED}): own-lineage share train {sh_["train"]:.5f}, validation {sh_["es"]:.5f}, test {sh_["test"]:.5f} (train within 5% of test)')
    P_ = np.where(TRN)[0]
    nbm_ = nb_model(TRN, 1.0)
    h_ = int(np.argmax(np.asarray(XH[P_].sum(0)).ravel())); q_ = int(np.argmax(Yf[P_].sum(0)))
    x_ = (XH[P_][:, h_].toarray().ravel() > 0); y_ = Yf[P_][:, q_] > 0
    exp_ = np.log(((x_ & y_).sum() + 1.0) / (y_.sum() + 2.0)) - np.log(((x_ & ~y_).sum() + 1.0) / ((~y_).sum() + 2.0))
    assert abs(float(nbm_[0][h_, q_]) - exp_) < 1e-4
    say('naive Bayes: the herb log-ratio equals the Laplace-smoothed co-occurrence definition for a checked herb and indication; reference formulas are the train formulas only')
    f_ = int(P_[np.asarray(XH[P_].sum(1)).ravel() > 0][0])                  # profile-average naive Bayes: mean over the herbs of f of the Laplace-smoothed rate P(q | herb)
    hs_ = np.where(XH[f_].toarray().ravel() > 0)[0]
    XP_, yq_ = XH[P_], Yf[P_][:, q_] > 0
    rate_ = [(((XP_[:, h].toarray().ravel() > 0) & yq_).sum() + 1.0) / ((XP_[:, h].toarray().ravel() > 0).sum() + 2.0) for h in hs_]
    assert abs(float(nbm_logp(TRN, 1.0, np.array([f_]))[0, q_]) - np.log(np.mean(rate_) + 1e-12)) < 1e-4
    from scipy.linalg import cho_factor as _cf, cho_solve as _cs
    A_ = rng.random((30, 30)); A_ = A_ @ A_.T + np.eye(30); B_ = rng.random((30, 5))
    assert np.allclose(_cs(_cf(A_, lower=True), B_), np.linalg.solve(A_, B_), atol=1e-9)
    say('profile-average naive Bayes: log p(q | f) equals the log of the mean over the herbs of f of the Laplace-smoothed rate P(q | herb) for a checked formula and indication; the ALS ridge step (Cholesky solve) equals the general solve')
    say(f'run settings: STEP3_THREADS={s3.THREADS}, device={s3.DEVICE}, CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES", "")}, CUDA_DEVICE_ORDER={os.environ.get("CUDA_DEVICE_ORDER", "")}')
    open(f'{OUT}/selftest_log.txt', 'w').write('\n'.join(lines) + '\n')
    progress('selftest passed: metrics (closed forms, full-pool ideal), pools, leak assertions for 16 blocks, test-label invariance')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['selftest', 'blocka', 'stage1', 'blockb', 'blocka_e2e', 'blocka_base', 'blocka_base2', 'select_base', 'subsets', 'blocka_subsets', 'select_hp', 'fit', 'ablate_e2e', 'ablate_rr', 'report'])
    ap.add_argument('--grid', default='')
    ap.add_argument('--block', default='test')
    ap.add_argument('--part', default='choose')
    ap.add_argument('--jobs', default='')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    elif a.stage == 'blocka':
        for b in a.block.split(','):
            run_blocka(b)
    elif a.stage == 'blocka_e2e':
        for b in a.block.split(','):
            run_blocka_e2e(b, a.jobs or 'lr')
    elif a.stage == 'blockb':
        for b in a.block.split(','):
            run_blockb(b)
    elif a.stage == 'stage1':
        if a.part == 'captured':
            captured_test()
        else:
            stage1(a.part)
    elif a.stage == 'blocka_base':
        for b in a.block.split(','):
            run_blocka_base(b)
    elif a.stage == 'blocka_base2':
        for b in a.block.split(','):
            run_blocka_base2(b)
    elif a.stage == 'select_base':
        select_base()
    elif a.stage == 'subsets':
        do_subsets(a.jobs or 'lgb', a.seed)
    elif a.stage == 'blocka_subsets':
        for b in a.block.split(','):
            run_blocka_subsets(b, a.jobs or 'lgb')
    elif a.stage == 'select_hp':
        select_hp()
    elif a.stage == 'fit':
        do_fit(a.jobs.split(','), a.seed, grid=a.grid or None)
    elif a.stage == 'ablate_e2e':
        do_ablate_e2e(a.jobs or 'lr', a.seed)
    elif a.stage == 'ablate_rr':
        if a.jobs:
            do_fit(a.jobs.split(','), a.seed, ablate=True)
        else:
            reps = representatives()
            lw = reps[(reps.family == 'listwise') & reps.representative].learner.iloc[0]
            json.dump(dict(listwise_representative=lw), open(f'{WORK}/ablate_rr_choice.json', 'w'))
            progress(f'conditional re-ranker ablation will use lr_graded and the listwise representative {lw} (validation rule)')
    elif a.stage == 'report':
        do_report()
