#!/usr/bin/env python3
"""Legacy module of the earlier eight-source design (100 fixed rounds, set b, neighbour votes). The DESIGN.md pipeline (simple_run.py) imports
only `fit_rows` and `auc_rows` from it; everything else described below belongs to the earlier design and is not run by the driver.

Task 1 (indication prediction): eight source models on lineage folds of the training lineages and on the fixed test lineages.

Models: M0 = baseline B; M1 = B+T; M2 = B+E; M3 = B+C; M4 = B+T+E; M5 = B+T+C; M6 = B+E+C; M7 = B+T+E+C.
  B (no source): candidate prior and name features, herb count, dose completeness, dose shares of the dose-ordered herb slots.
    The source book, earliest year and dosage form (group meta of step3_models.assemble) are in no arm (removed 2026-11-22;
    the earlier runs with them: results/outer_cv_meta).
  T (traditional knowledge): monograph indications of the constituent herbs (slot matches, counts, doses of the matching herbs),
    monograph size, nature, taste and meridian of each slot herb, rates over the herbs' efficacy terms.
  E (prescription records): herb-set neighbour vote, herb-pair rates, herb rates (max, mean, dose-weighted), herb popularity.
  C (chemical composition from KTKP herb-compound links): compound rates (max, mean, dose-weighted), compound-set neighbour
    vote, formula-level composition summaries (chem_features.py).
Development-only arms (set a, training-lineage folds) add one C representation to M4: M4+Crate, M4+Cknn, M4+Csum; added
after the first CV results, M0+Cdisj and M4+Cdisj use the compound-set neighbour vote over formulas sharing no herb with the target.
Structure source S (added 2026-11-22 night, PROTOCOL.md "구조 기반 화합물 정보원 설계"; only with KTKP_STRUCT=1, which also adds
the S statistics and columns in step3_models): the C features computed by the same code with the herbs' Morgan fingerprint bits
(struct_bits.py) as items in place of the compound records. Arms M0+S = B+S, M4+S = B+T+E+S (primary contrast M4+S - M4, the
frame of M7 - M4), M7+S = B+T+E+C+S. Runs: OUTER_CV_OUT=outer_cv_struct (results/outer_cv_struct/README.md).

Each split: the vocabulary (indications of >= 5 fitting formulas), book categories and every label statistic come from the
fitting lineages; statistics of fitting rows are cross-fitted over five lineage groups (step3_models.label_stats_oof). Fitting
rows: set a = all positives + up to 100 sampled negatives per fully dosed formula over the vocabulary; set b = every candidate
that a constituent herb's monograph lists. Evaluation scores every candidate of the set for every fully dosed held-out formula:
per-formula ROC AUC and average precision, Recall@10 over all documented indications (ties broken in a fixed random term
order), coverage (documented indications inside the candidate set), and, for set a, the same on the candidates that no
constituent monograph lists. Lineage-weighted summaries and paired lineage-bootstrap contrasts in report().

Usage: outer_cv.py --seed S --fold K      one split; K = test fits on all training lineages and scores the test lineages
       outer_cv.py [--test]               report of the folds (or of the test lineages)
Environment: KTKP_SPLIT=lineage (default) | lineage09 | lineage07 selects the lineage threshold (output results/outer_cv[_<split>]).
  Controls (t1_controls.sh; unset = the settings above): OUTER_CV_OUT output directory (relative to results/ or absolute),
  OUTER_CV_ARMS comma-separated subset of arms, OUTER_CV_MINSUP vocabulary minimum support, OUTER_CV_NNEG sampled negatives per
  formula; analysis.py reads KTKP_KNN (neighbours of both votes), KTKP_MIN_VOCAB and KTKP_TABLES (permuted monographs).
  Learning curve (record_support.py, added 2026-11-22; unset = off): OUTER_CV_FITFRAC = f keeps round(f x n) of the n fitting
  lineages of the split (nested fixed-seed sample, the same as TASK2_FITFRAC); everything is then computed from the kept lineages.
  Fixed-candidate curve (record_support_fracfix.py, added 2026-11-22; unset = off): OUTER_CV_CANDFRAC = c (c <= f) takes the
  candidate indications (vocabulary) from the first round(c x n) lineages of the same order instead of the kept lineages.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
SPLIT = os.environ.get('KTKP_SPLIT', 'lineage')
OUT = HERE / 'results' / os.environ.get('OUTER_CV_OUT', 'outer_cv' if SPLIT == 'lineage' else f'outer_cv_{SPLIT}')
NROUND, TOP = 100, 10
SMOKE = bool(os.environ.get('OUTER_CV_SMOKE'))       # code check only: 10% of the lineages, 5 rounds, output results/_smoke_outer_cv
if SMOKE:
    OUT, NROUND = HERE / 'results' / '_smoke_outer_cv', 5
FITFRAC = float(os.environ.get('OUTER_CV_FITFRAC', 1))
CANDFRAC = float(os.environ.get('OUTER_CV_CANDFRAC', 0))   # 0 = off: candidates from the fitting lineages
SEEDS = (0, 1, 2)
SETS = 'ab'
B = ('indic', 'formula', 'shape')
T = ('slot', 'agg', 'dose', 'efficacy')
E = ('context', 'pair', 'herb')
C = ('chem_rate', 'chem_knn', 'chem_sum')
S = ('struct_rate', 'struct_knn', 'struct_sum')
TK = ('slot', 'agg', 'dose')     # monograph features that use no documented label (T without the efficacy-term rates)
ARMS = dict(M0=B, M1=B + T, M2=B + E, M3=B + C, M4=B + T + E, M5=B + T + C, M6=B + E + C, M7=B + T + E + C,
            M1k=B + TK, M4k=B + TK + E)   # added 2026-11-22 after the audit: does label-free monograph knowledge add to records?
DEV_ARMS = {'M4+Crate': B + T + E + ('chem_rate',), 'M4+Cknn': B + T + E + ('chem_knn',), 'M4+Csum': B + T + E + ('chem_sum',),
            # added after the first CV results: compound-set neighbours restricted to formulas sharing no herb with the target
            'M0+Cdisj': B + ('chem_disjoint',), 'M4+Cdisj': B + T + E + ('chem_disjoint',)}
STRUCT_ARMS = {'M0+S': B + S, 'M4+S': B + T + E + S, 'M7+S': B + T + E + C + S}   # with KTKP_STRUCT=1 only
METRICS = ('auc', 'ap', 'hits', 'auc_unmatched', 'hits_unmatched')
CONTRASTS = [('M1', 'M0'), ('M2', 'M0'), ('M3', 'M0'), ('M4', 'M0'), ('M7', 'M0'),
             ('M4', 'M1'), ('M4', 'M2'), ('M5', 'M1'), ('M5', 'M3'), ('M6', 'M2'), ('M6', 'M3'),
             ('M7', 'M4'), ('M7', 'M5'), ('M7', 'M6'), ('M2', 'M1'), ('M3', 'M1'), ('M3', 'M2'),
             ('M4+Crate', 'M4'), ('M4+Cknn', 'M4'), ('M4+Csum', 'M4'), ('M0+Cdisj', 'M0'), ('M4+Cdisj', 'M4'),
             ('M7', 'neighbour'), ('M7', 'frequency'), ('M1k', 'M0'), ('M4k', 'M2'), ('M4', 'M4k'), ('M1', 'M1k'),
             ('M4+S', 'M4'), ('M0+S', 'M0'), ('M7+S', 'M7')]
# Overlap of two sources: increment of X on top of Y minus increment of X alone (negative = shared information).
OVERLAPS = {'T&E': ('M4', 'M2', 'M1', 'M0'), 'T&C': ('M5', 'M3', 'M1', 'M0'), 'E&C': ('M6', 'M3', 'M2', 'M0')}


def fit_rows(s, formulas, vocab, setname, seed=None):
    """Fitting rows (formula index, indication index) of set a (positives + up to 100 sampled negatives per formula, the
    sample fixed per formula and, with a seed, per (seed, formula); seed None = the earlier key of the formula alone) or set b
    (all candidates listed by a constituent monograph)."""
    if setname == 'b':
        fi, vi = np.nonzero(s.C[np.ix_(formulas, vocab)] > 0)
        return formulas[fi], vocab[vi]
    ii, vv = [], []
    nneg = int(os.environ.get('OUTER_CV_NNEG', s.NNEG_A))
    for i in formulas:
        positive = s.Y[i, vocab]
        pos, neg = vocab[positive], vocab[~positive]
        sample = np.random.default_rng([s.SEED + 101, *([] if seed is None else [seed]), int(i)]).choice(
            neg, min(nneg, len(neg)), replace=False)
        vv.append(np.concatenate((pos, sample)))
        ii.append(np.full(len(vv[-1]), i))
    return np.concatenate(ii), np.concatenate(vv)


def setup(seed, fold, out):
    """One split: the shared module, fitting / held-out masks, fold vocabulary, book categories, cross-fitted statistics and
    learner settings. fold: 0-4 (training-lineage folds of the seed) or 'test'. out: directory under results/ for diagnostics."""
    os.environ['STEP3_OUT'] = out
    os.environ['KTKP_SPLIT'] = SPLIT
    os.environ['STEP3_SLOT_ORDER'] = 'dose'
    for key in ('KTKP_SPLIT_SALT', 'KTKP_MONO_SOURCE'):
        os.environ.pop(key, None)
    import step3_models as s

    if fold == 'test':
        train, valid = s.spl == 'train', s.spl == 'test'
    else:
        fold_of = s.cv_masks(seed)
        train, valid = (fold_of >= 0) & (fold_of != fold), fold_of == fold
        assert ((train | valid) == (s.spl == 'train')).all()
    if SMOKE:
        keep = np.isin(s.fam_id, np.random.default_rng(0).choice(s.nFam, s.nFam // 10, replace=False))
        train, valid = train & keep, valid & keep
    if CANDFRAC:      # fixed candidates: the nested sample of round(c x n) lineages, drawn before the fitting subsample
        lin = np.unique(s.fam_id[train])
        cand_lin = lin[np.argsort(np.random.default_rng(20261122).permutation(s.nFam)[lin])][:int(round(CANDFRAC * len(lin)))]
        cand_train = train & np.isin(s.fam_id, cand_lin)
    if FITFRAC < 1:   # learning curve: the first round(f x n) fitting lineages in a fixed random order (nested across f)
        lin = np.unique(s.fam_id[train])
        keep = lin[np.argsort(np.random.default_rng(20261122).permutation(s.nFam)[lin])][:int(round(FITFRAC * len(lin)))]
        train = train & np.isin(s.fam_id, keep)
        s.FIT_LINEAGES = dict(fit_lineages_split=len(lin), fit_lineages=len(keep))
    assert train.any() and valid.any() and not (train & valid).any()
    assert not np.intersect1d(s.fam_id[train], s.fam_id[valid]).size

    counts = s.Y[train].sum(axis=0)
    minsup = int(os.environ.get('OUTER_CV_MINSUP', s.MINSUP))
    assert minsup >= s.G['MIN_VOCAB'], 'the static vocabulary would truncate the fold vocabulary: set KTKP_MIN_VOCAB too'
    vocab = np.flatnonzero(counts >= minsup)
    if CANDFRAC:
        fixed = np.flatnonzero(s.Y[cand_train].sum(axis=0) >= minsup)
        assert CANDFRAC <= FITFRAC and np.isin(fixed, vocab).all() and not (cand_train & ~train).any()
        vocab = fixed
        s.CAND = dict(candfrac=CANDFRAC, cand_lineages=len(cand_lin), fitting_lineages=int(np.unique(s.fam_id[train]).size),
                      candidate_indications=s.dis.disCd.to_numpy(str)[s.V[vocab]].tolist())
    books = s.AF.primary_book_name
    s.TOP_BOOKS = books[train].value_counts().index[:10].tolist()
    s.BOOK = books.map({name: i for i, name in enumerate(s.TOP_BOOKS)}).fillna(len(s.TOP_BOOKS)).to_numpy()
    stats = s.label_stats_oof(train, valid, seed)
    np.testing.assert_allclose(stats['freqr'][valid][:, vocab], np.broadcast_to(
        counts[vocab] / int(train.sum()), (int(valid.sum()), len(vocab))), atol=1e-9)

    params = dict(s.LGB_PARAMS, seed=s.SEED + seed, num_threads=s.THREADS)
    if s.DEVICE == 'gpu':
        params.update(device_type='gpu', gpu_platform_id=0, gpu_device_id=0)
        params.pop('force_row_wise')
        params.pop('deterministic')
    return s, train, valid, vocab, stats, params


def auc_rows(S, pos, mask):
    """Per-row ROC AUC among the entries of mask (average ranks for tied scores); NaN without a positive and a negative."""
    R = rankdata(np.where(mask, S, np.nan), axis=1, nan_policy='omit')
    npos = (pos & mask).sum(1)
    nneg = mask.sum(1) - npos
    rank_sum = np.where(pos & mask, R, 0).sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        auc = (rank_sum - npos * (npos + 1) / 2) / (npos * nneg)
    return np.where((npos > 0) & (nneg > 0), auc, np.nan)


def formula_metrics(S, pos, cand, unmatched):
    """Rows = formulas, columns = terms in the fixed tie-break order. S: scores (-inf outside the candidates); pos: documented
    candidates; unmatched: candidates that no constituent monograph lists."""
    order = np.argsort(-S, axis=1, kind='stable')
    ranked = np.take_along_axis(pos, order, 1)
    npos = pos.sum(1)
    precision = np.cumsum(ranked, 1) / np.arange(1, ranked.shape[1] + 1)
    return dict(auc=auc_rows(S, pos, cand),
                ap=np.where(npos > 0, (precision * ranked).sum(1) / np.maximum(npos, 1), np.nan),
                hits=ranked[:, :TOP].sum(1),
                auc_unmatched=auc_rows(S, pos & unmatched, cand & unmatched),
                hits_unmatched=np.take_along_axis(pos & unmatched, order, 1)[:, :TOP].sum(1))


def run(seed, fold, sets, dump=None):
    """dump: path prefix of the fold-locality test (test_outer_cv_fold_local.py); arrays go there instead of the result files."""
    tag = f's{seed}_f{fold}'
    s, train, valid, vocab, stats, params = setup(
        seed, fold, f'{os.path.relpath(OUT, HERE / "results")}/_work/{tag}' if dump is None else f'outer_cv/_selftest/{Path(dump).name}')
    formulas = np.flatnonzero(valid & s.fd)
    documented = np.array([len(set(s.G['ind_of'][p])) for p in s.AF.preCd[formulas]])
    order = vocab[np.random.default_rng(s.SEED).permutation(len(vocab))]   # fixed random order of the fold vocabulary: tie-break
    section = OUT / '_work' / tag
    for setname in sets:
        if dump is None and (section / f'{setname}.json').exists():
            continue
        arms = dict(ARMS, **(DEV_ARMS if setname == 'a' and fold != 'test' else {}), **(STRUCT_ARMS if s.STRUCT else {}))
        if os.environ.get('OUTER_CV_ARMS'):
            arms = {k: arms[k] for k in os.environ['OUTER_CV_ARMS'].split(',')}
        ti, tv = fit_rows(s, np.flatnonzero(train & s.fd), vocab, setname)
        y_train = s.Y[ti, tv]
        X_train, names, groups = s.assemble(ti, tv, stats, slots=True)
        models = {}
        for arm, group_set in arms.items():
            cols = np.flatnonzero(np.isin(groups, group_set))
            models[arm] = cols, s.lgb.train(params, s.lgb.Dataset(np.ascontiguousarray(X_train[:, cols]), y_train,
                                            feature_name=[names[j] for j in cols]), num_boost_round=NROUND)
        col_sha = [hashlib.sha256(np.ascontiguousarray(X_train[:, j]).tobytes()).hexdigest() for j in range(X_train.shape[1])]
        del X_train
        methods = [*models, *(('frequency', 'neighbour') if setname == 'a' else ())]
        res = {m: {k: np.full(len(formulas), np.nan) for k in METRICS} for m in methods}
        reach, reach_unmatched, random_hits = np.zeros(len(formulas)), np.zeros(len(formulas)), np.zeros(len(formulas))
        row_sha, dumped = [], {m: [] for m in methods}
        for chunk in np.array_split(np.arange(len(formulas)), max(1, -(-len(formulas) // 150))):
            f = formulas[chunk]
            pos = s.Y[np.ix_(f, order)]
            listed = s.C[np.ix_(f, order)] > 0
            cand = np.ones_like(listed) if setname == 'a' else listed
            fi, li = np.nonzero(cand)
            ii, vv = f[fi], order[li]
            X, _, _ = s.assemble(ii, vv, stats, slots=True)
            if dump is not None:
                row_sha += [hashlib.blake2b(r.tobytes(), digest_size=16).digest() for r in X]
            scores = {arm: s.predict('lgb', m, X[:, cols]) for arm, (cols, m) in models.items()}
            if setname == 'a':
                scores.update(frequency=stats['freqr'][ii, vv], neighbour=stats['ctx'][ii, vv])
            del X
            for name, v in scores.items():
                S = np.full(pos.shape, -np.inf)
                S[fi, li] = v
                for k, a in formula_metrics(S, pos & cand, cand, cand & ~listed).items():
                    res[name][k][chunk] = a
                if dump is not None:
                    dumped[name].append(v)
            reach[chunk] = (pos & cand).sum(1)
            reach_unmatched[chunk] = (pos & cand & ~listed).sum(1)
            ncand = cand.sum(1)
            random_hits[chunk] = reach[chunk] * np.minimum(TOP, ncand) / np.maximum(ncand, 1)   # expected hits of a random ranking
        table = pd.DataFrame(dict(formula=s.AF.preCd.to_numpy(str)[formulas],
                                  lineage=s.G['fam_codes'][s.fam_id[formulas]].astype(str),
                                  documented=documented, reachable=reach, reachable_unmatched=reach_unmatched, random_hits=random_hits,
                                  **{f'{k}_{m}': res[m][k] for m in methods for k in METRICS}))
        assert (table.documented >= table.reachable).all()
        for m in methods:
            assert (table[f'hits_{m}'] <= np.minimum(TOP, table.reachable)).all()
        if dump is not None:
            np.savez(f'{dump}_{setname}.npz', valid_formulas=s.AF.preCd.to_numpy(str)[valid], vocab=s.V[vocab], static_vocab=s.V,
                     books=np.array(s.TOP_BOOKS, str), train_rows=np.stack((ti, s.V[tv])), y_train=y_train,
                     x_train=np.array(col_sha), x_valid=np.array(row_sha, 'S16'), documented_pairs=s.Y[np.ix_(formulas, order)],
                     **{f'score_{m}': np.concatenate(v) for m, v in dumped.items()})
            table.to_csv(f'{dump}_{setname}.tsv.gz', sep='\t', index=False, compression={'method': 'gzip', 'mtime': 0})
            continue
        section.mkdir(parents=True, exist_ok=True)
        table.to_csv(section / f'{setname}.tsv.gz', sep='\t', index=False, compression={'method': 'gzip', 'mtime': 0})
        common = dict(set=setname, seed=seed, fold=str(fold), split=SPLIT, vocabulary=len(vocab),
                      fit_formulas=int((train & s.fd).sum()), heldout_formulas=len(formulas), fit_rows=len(ti),
                      fit_positives=int(y_train.sum()), documented=int(documented.sum()), reachable=int(reach.sum()),
                      reachable_unmatched=int(reach_unmatched.sum()),
                      features={arm: int(len(cols)) for arm, (cols, _) in models.items()},
                      fit_row_sha256=hashlib.sha256(np.stack((ti, tv)).tobytes()).hexdigest(),
                      **(dict(fitfrac=FITFRAC, **s.FIT_LINEAGES) if FITFRAC < 1 else {}), **(s.CAND if CANDFRAC else {}))
        (section / f'{setname}.json').write_text(json.dumps(common))
        s.log(f'{tag} set {setname}: AUC ' + ', '.join(f'{m} {np.nanmean(res[m]["auc"]):.4f}' for m in methods)
              + (f'; Recall@10 M7 {res["M7"]["hits"].sum() / documented.sum():.4f}' if 'M7' in res else ''))


def lineage_summary(data, methods, contrasts, overlaps, seeds):
    """Lineage-weighted levels and paired contrasts. Per-formula AUC / AP: mean within lineage and seed, mean over the seeds
    available for the lineage, equal lineage weights. Recall@10: pooled hits / documented indications (lineage sums averaged over
    seeds); unmatched Recall@10: over the documented candidates that no constituent monograph lists. 95% percentile intervals from
    2000 lineage-bootstrap draws shared by all methods and contrasts."""
    per = data.copy()
    for a, b in contrasts:
        for k in METRICS:
            per[f'{k}_{a}-{b}'] = per[f'{k}_{a}'] - per[f'{k}_{b}']
    for name, (a, b, c, d) in overlaps.items():
        for k in METRICS:
            per[f'{k}_{name}'] = per[f'{k}_{a}'] - per[f'{k}_{b}'] - per[f'{k}_{c}'] + per[f'{k}_{d}']
    labels = [*methods, *(f'{a}-{b}' for a, b in contrasts), *overlaps]
    mean_cols = [f'{k}_{m}' for m in labels for k in ('auc', 'ap', 'auc_unmatched')]
    sum_cols = [f'{k}_{m}' for m in labels for k in ('hits', 'hits_unmatched')] + ['documented', 'reachable', 'reachable_unmatched']
    by = per.groupby(['lineage', 'seed'])
    lin = pd.concat([by[mean_cols].mean(), by[sum_cols].sum()], axis=1).groupby('lineage').mean()
    bys = per.groupby('seed')
    n = len(lin)
    W = np.random.default_rng(20261126).multinomial(n, np.full(n, 1 / n), size=2000).astype(float)
    rows = []
    for m in labels:
        row = dict(method=m, kind='level' if m in methods else 'overlap' if m in overlaps else 'contrast', n_lineages=n,
                   n_formulas=int(per.formula.nunique()))
        for k in ('auc', 'ap', 'auc_unmatched'):
            v = lin[f'{k}_{m}']
            ok = v.notna().to_numpy()
            vv, Wk = (v.to_numpy(), W) if ok.all() else (v.to_numpy()[ok], W[:, ok])
            row[k] = vv.mean()
            row[f'{k}_lo'], row[f'{k}_hi'] = np.percentile(Wk @ vv / Wk.sum(1), [2.5, 97.5])
            for sd in seeds:
                g = per[per.seed == sd].groupby('lineage')[f'{k}_{m}'].mean()
                row[f'{k}_seed{sd}'] = g.mean()
        for k, den in (('hits', 'documented'), ('hits_unmatched', 'reachable_unmatched')):
            name = 'recall10' if k == 'hits' else 'recall10_unmatched'
            v, d = lin[f'{k}_{m}'].to_numpy(), lin[den].to_numpy()
            row[name] = v.sum() / d.sum()
            row[f'{name}_lo'], row[f'{name}_hi'] = np.percentile((W @ v) / (W @ d), [2.5, 97.5])
            for sd in seeds:
                row[f'{name}_seed{sd}'] = bys.get_group(sd)[f'{k}_{m}'].sum() / bys.get_group(sd)[den].sum()
        rows.append(row)
    cover = dict(documented=lin.documented.sum(), reachable=lin.reachable.sum(), reachable_unmatched=lin.reachable_unmatched.sum())
    return pd.DataFrame(rows), cover


def report(test=False):
    folds = ['test'] if test else range(5)
    prefix = 'test_' if test else ''
    out = []
    for setname in SETS:
        parts = [pd.read_csv(p, sep='\t', dtype={'lineage': str, 'formula': str}).assign(seed=sd, fold=str(k))
                 for sd in SEEDS for k in folds for p in [OUT / '_work' / f's{sd}_f{k}' / f'{setname}.tsv.gz'] if p.exists()]
        if not parts:
            continue
        data = pd.concat(parts, ignore_index=True)
        seeds = sorted(data.seed.unique())
        assert not data.duplicated(['seed', 'formula']).any()
        assert data.groupby('seed').formula.nunique().nunique() == 1, 'every seed must cover the same held-out formulas'
        methods = [m for m in [*ARMS, *DEV_ARMS, *STRUCT_ARMS, 'frequency', 'neighbour'] if f'auc_{m}' in data]
        contrasts = [(a, b) for a, b in CONTRASTS if a in methods and b in methods]
        overlaps = {k: v for k, v in OVERLAPS.items() if set(v) <= set(methods)}
        summary, cover = lineage_summary(data, methods, contrasts, overlaps, seeds)
        summary.insert(0, 'set', setname)
        summary['coverage'] = cover['reachable'] / cover['documented']
        summary['documented'], summary['reachable'], summary['reachable_unmatched'] = cover['documented'], cover['reachable'], cover['reachable_unmatched']
        summary['random_recall10'] = data.groupby('seed').random_hits.sum().mean() / data.groupby('seed').documented.sum().mean()
        out.append(summary)
    summary = pd.concat(out, ignore_index=True)
    summary['split'] = SPLIT
    summary.to_csv(OUT / f'{prefix}summary.tsv', sep='\t', index=False, float_format='%.8f')
    meta = [json.loads((OUT / '_work' / f's{sd}_f{k}' / f'{st}.json').read_text())
            for sd in SEEDS for k in folds for st in SETS if (OUT / '_work' / f's{sd}_f{k}' / f'{st}.json').exists()]
    pd.DataFrame(meta).to_csv(OUT / f'{prefix}fold_metrics.tsv', sep='\t', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--fold', choices=['0', '1', '2', '3', '4', 'test'])
    parser.add_argument('--sets', default=SETS)
    parser.add_argument('--test', action='store_true', help='report of the test-lineage runs')
    args = parser.parse_args()
    if set(args.sets) - set(SETS):
        parser.error('--sets must contain letters a, b')
    if args.seed is None:
        report(args.test)
    elif args.fold is None:
        parser.error('--seed requires --fold')
    else:
        run(args.seed, 'test' if args.fold == 'test' else int(args.fold), args.sets)
