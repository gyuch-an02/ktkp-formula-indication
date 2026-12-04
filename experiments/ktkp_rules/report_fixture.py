#!/usr/bin/env python3
"""Synthetic split folders for the tests of simple_report.py and simple_summary.py, written in the layout of INTERFACE.md
(per-split tables, done.json with stamps and calibration checks, permutation and fixed-round files, the learning curves of CV seed 0 fold 0, the tuning table and the
configuration every fit records). No KTKP data."""
import json
import shutil

import numpy as np
import pandas as pd

import provenance as pv
import simple_features as sf
import simple_report as sr
import simple_run as sr_run

pv.dirty = lambda root=pv.ROOT: ''          # the fixture's stamps (and the report process's own) are those of a clean tree whatever the real one is
# a stamp that is current in this process (real code hashes of the files loaded so far, libraries, environment: provenance.stale is
# empty), with a made-up commit; OTHER differs from it in a compared key
STAMP = dict(pv.current(sr.THREADS, inputs=(), smoke=True), git_commit='c0ffee', git_clean=True, design_sha256='d1')
OTHER = dict(STAMP, python='0.0')
NC, MODELS_T = 25, {1: list(sr.sr_ALL), 2: list(sr.MODELS)}                # candidates per split; models of a split by task
CV_FORMULAS = [(f'P{i:03d}', f'L{i // 2:03d}') for i in range(60)]         # 60 formulas, 30 lineages
TEST_FORMULAS = [(f'T{i:03d}', f'LT{i // 2:03d}') for i in range(20)]
SPLITS = [(sd, k) for sd in range(3) for k in (*range(sr.NGROUP), 'test')]
LABEL_AUC = {}          # (root, task, seed, fold, model) -> the split's (Label-AUC, weighted) of the scores write_split saved: the permutation files are built on them


def formulas_of(sd, k):
    """Held-out formulas of a split: lineage-disjoint folds in CV (the lineage order shifts with the seed), the test lineages."""
    if k == 'test':
        return TEST_FORMULAS
    return [(f, l) for f, l in CV_FORMULAS if (int(l[1:]) + sd) % sr.NGROUP == k]


def write_tsv(path, df):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep='\t', index=False, compression='gzip')


def measures(rng, rank_pos, documented, k_rel):
    """ndcg/recall at 5, 10, 20, per-positive AUC (no ties) from the 1-based ranks of the k_rel candidate positives."""
    out = {}
    for kk, nd, rc in ((5, 'ndcg5', 'recall5'), (10, 'ndcg', 'recall'), (20, 'ndcg20', 'recall20')):
        gain = sum(1 / np.log2(x + 1) for x in rank_pos if x <= kk)
        out[nd] = gain / sum(1 / np.log2(i + 1) for i in range(1, min(kk, documented) + 1))
        out[rc] = sum(x <= kk for x in rank_pos) / documented
    neg = NC - k_rel
    srt = sorted(rank_pos)
    out['aucpos'] = [((NC - x) - (k_rel - 1 - j)) / neg for j, x in enumerate(srt)] if neg else []
    return out, srt


def calib(rng, rows, slope=1.0, intercept=0.0):
    p = np.sort(rng.random(10)) * 0.2
    return dict(slope=slope, intercept=intercept, rows=rows, deciles=[[float(p[d] * rows / 10), float(p[d] * rows / 10 * 1.1), rows // 10]
                                                                       for d in range(10)])


P50_SHIFT = dict(ndcg=-0.003, recall=-0.002, auc=0.001, logloss=0.004)         # the patience-50 measures = the main (patience-100) measures + this x (1 + the model's index)


def p50_shift(task, model, column):
    """What the fixture adds to the main (patience-100) value of `column` (e.g. ndcg20_B3) to make its patience-50 value."""
    return P50_SHIFT[column.split('_')[0].rstrip('0123456789')] * (1 + MODELS_T[task].index(model))


def choice(task, model, part='ranking'):
    """The configuration index the fixture's tuning.tsv chooses for a model: by the model's place in its task's list, the dose part shifted."""
    return (MODELS_T[task].index(model) + (3 if part == 'dose' else 0)) % len(sr_run.TUNE_GRID)


def write_tuning(root, task, stamp=STAMP, moved=None):
    """results/simple_t<T>/tuning.tsv and tuning.json and the histories _work/tune/<model>_c<k>.npz + .json: the eight configurations of every model (and, Task 2,
    dose part) with three-round histories in which `choice` wins; the winner of a model of odd place trained to the cap (its history is padded to
    simple_run.CAP rounds with its best value: best round 3, which the stage's at_cap does not count), the winner of the others has best round 2 of 3 rounds,
    the last grid configuration of a model it does not win has its best round the last of its three rounds (the stage's at_cap counts it; training did not reach
    the cap). moved: {(model, part): index} chosen instead of `choice`."""
    moved, rows, hists = moved or {}, [], {}
    for i, m in enumerate(MODELS_T[task]):
        for part in ('ranking', 'dose') if task == 2 else ('ranking',):
            win = moved.get((m, part), choice(task, m, part))
            up = part == 'ranking'                                   # both parts are lower-better (binary log loss, L2)
            at_cap = [1.0, 0.5, 0.1]
            at_cap = at_cap + at_cap[-1:] * (sr_run.CAP - len(at_cap))
            early = [1.0, 0.1, 0.5]
            hist = {k: ([at_cap if i % 2 else early] if k == win else [[1.0, 0.6, 0.7]])[0] for k in range(len(sr_run.TUNE_GRID))}
            if win != 7:
                hist[7] = [0.9, 0.8, 0.7]
            rows += sr_run.tuning_rows(task, m, part, hist)
            for k, h in hist.items():
                hists.setdefault((m, k), {})['rank' if up else 'dose'] = np.array(h, dtype=np.float64)
    work = root / f'simple_t{task}' / '_work' / 'tune'
    work.mkdir(parents=True, exist_ok=True)
    for (m, k), arrays in hists.items():                  # the stage's files of one model and configuration: the arrays, and the json that marks them done
        sr_run.save_arrays(work / f'{m}_c{k}.npz', arrays)
        (work / f'{m}_c{k}.json').write_text(json.dumps(dict(rounds=3, rounds_run=len(arrays['rank']), stamp=stamp, files=pv.file_hashes(work, [work / f'{m}_c{k}.npz']))))
    path = root / f'simple_t{task}' / 'tuning.tsv'
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, sep='\t', index=False, float_format='%.17g')
    path.with_name('tuning.json').write_text(json.dumps(dict(stamp=stamp, files=pv.file_hashes(path.parent, [path]))))


def configs(task, m, match='code'):
    """What the fit of model m records of its training rule and configuration (INTERFACE.md): patience and cap, the ranking choice and, for the Task 2 main-rule fits, the dose choice."""
    return dict(sr_run.rule(), config=sr_run.config_of(choice(task, m)), **(dict(dose_config=sr_run.config_of(choice(task, m, 'dose'))) if task == 2 and match == 'code' else {}))


def write_curve(path, task, m):
    """curves/<model>.tsv of a CV seed 0 fold 0 main-rule fit (INTERFACE.md): 60 rounds, the held-out value at the rounds of CURVE_AT and at the chosen
    rounds the fixture's done.json records (rounds, rounds_patience50; Task 2 dose_rounds)."""
    n, rb, p50, db = 60, 10 + len(m), 3 + len(m), 5
    r, frames = np.arange(1, n + 1), []
    for part in ('rank', 'dose') if task == 2 else ('rank',):
        up = part == 'rank'
        fit = 0.9 - 0.6 * np.exp(-r / 12) if up else 1.2 * np.exp(-r / 15)
        es = 0.05 + 0.03 * np.exp(-((r - rb) / 25.0) ** 2) if up else 0.4 + 0.6 * np.exp(-r / 10) + 0.0004 * (r - db) ** 2
        ks = sorted({k for k in sr_run.CURVE_AT if k <= n} | ({rb, p50} if up else {db}))
        frames.append(pd.DataFrame(dict(part=part, round=r, fit=fit, es=es, heldout=np.where(np.isin(r, ks), es * 0.9, np.nan))))
    sr_run.write_curves(path, frames)


def write_split(root, task, sd, k, match='code', stamp=STAMP, slope0=1.0, drop=None, tweak=None):
    """One split folder (INTERFACE.md). drop: a formula to leave out; tweak: function(formulas_df, positives_df) -> None."""
    rng = np.random.default_rng(1000 * sd + (99 if k == 'test' else int(k)) + 10 * task)
    work = root / (f'simple_t{task}' + ('' if match == 'code' else f'_{match}')) / '_work' / f's{sd}_f{k}'
    models = MODELS_T[task] if match == 'code' else ['B1', 'B2']
    frows, prows, scores = [], [], {m: [] for m in models}
    rng_raw = np.random.default_rng(9000 + 1000 * sd + (99 if k == 'test' else int(k)) + 10 * task)         # a stream of its own for the raw-structure models: the others keep their values
    own = lambda m, r: rng_raw if m in sr_run.RAW_MODELS else r
    for f, lin in formulas_of(sd, k):
        if f == drop:
            continue
        kr = int(rng.integers(0, 4))
        doc = kr + int(rng.integers(0, 3)) + (1 if kr == 0 else 0)
        pos = rng.choice(NC, kr, replace=False)
        fr = dict(formula=f, lineage=lin, documented=doc, relevant=kr, auc_defined=int(0 < kr < NC))
        pr = [dict(formula=f, lineage=lin, candidate=f'c{c}', freq_share=float(rng.random() * 0.1)) for c in pos]
        for m in models:
            score = own(m, rng).random(NC)
            scores[m].append(score.astype(np.float32))
            rank = np.empty(NC, int)
            rank[np.argsort(-score)] = np.arange(1, NC + 1)
            ms, srt = measures(rng, rank[pos], doc, kr)
            order = np.argsort(rank[pos])
            fr.update({f'{a}_{m}': ms[a] for a in ('ndcg', 'recall', 'ndcg5', 'recall5', 'ndcg20', 'recall20')})
            fr[f'auc_{m}'] = float(np.mean(ms['aucpos'])) if kr and ms['aucpos'] else np.nan
            fr[f'logloss_{m}'] = float(0.01 + 0.04 * own(m, rng).random())
            for j, i in enumerate(order):
                pr[i].update({f'hit_{m}': int(srt[j] <= 10), f'aucpos_{m}': ms['aucpos'][j] if ms['aucpos'] else np.nan,
                              f'rank_{m}': int(srt[j])})
        frows.append(fr)
        prows += pr
    F, P = pd.DataFrame(frows), pd.DataFrame(prows)
    if tweak:
        tweak(F, P)
    write_tsv(work / 'formulas.tsv.gz', F)
    if match == 'code':                                         # the patience-50 table: the main (patience-100) values + a shift per measure and model (INTERFACE.md)
        F50 = F.copy()
        for c in F.columns:
            if '_' in c and c.split('_', 1)[1] in models:
                F50[c] = F[c] + p50_shift(task, c.split('_', 1)[1], c)
        write_tsv(work / 'formulas_patience50.tsv.gz', F50)
    write_tsv(work / 'positives.tsv.gz', P)
    if match == 'code':                                         # the held-out raw scores of every model (INTERFACE.md): the report's Label-AUC
        S = {m: np.array(v) for m, v in scores.items()}           # the formulas of F, in its order
        sr_run.save_arrays(work / 'scores.npz', S)
        lab = np.zeros((len(F), NC), bool)
        lab[pd.Index(F.formula).get_indexer(P.formula), [int(c[1:]) for c in P.candidate]] = True
        for m in models:
            LABEL_AUC[str(root), task, sd, str(k), m] = tuple(float(x[0]) for x in sf.label_auc(S[m], lab, np.zeros(len(F), int), np.ones((1, 1))))
    write_tsv(work / 'candidates.tsv.gz', pd.DataFrame(dict(candidate=[f'c{c}' for c in range(NC)], reference_formulas=10,
                                                            share=0.1, freq_share=0.1)))
    if task == 2 and match == 'code':
        D = pd.DataFrame(dict(formula=F.formula, lineage=F.lineage, herbs=4))
        for m in models:
            D[f'spearman_{m}'] = np.where(np.arange(len(D)) % 3 == 0, np.nan, rng.random(len(D)))
            D[f'overlap_{m}'] = rng.random(len(D))
        write_tsv(work / 'dose.tsv.gz', D)
    rng50 = np.random.default_rng(7000 + 1000 * sd + (99 if k == 'test' else int(k)) + 10 * task)          # a stream of its own: the others keep their values
    meta = dict(task=task, seed=sd, fold=str(k), match=match, heldout=len(F), candidates=NC, fitting_rows=100, fitting_queries=20,
                early_stopping_rows=30, early_stopping_queries=10, calibration_formulas=11, reference_formulas=50, seconds=1.0,
                blocks={'R': {'dimension': NC}, 'candidates_absent_from_fitting_groups': 3, 'fitting_group_formulas': 40}, stamp=stamp,
                models={m: dict(rounds=10 + len(m), rounds_run=110 + len(m), fit_seconds=1.0, total_seconds=2.0, nnz=5, columns=7, **configs(task, m, match),
                                platt=[1.0, -3.0], calibration_check=calib(own(m, rng), len(F) * NC, slope0 + 0.01 * (sd + (0 if k == 'test' else int(k))),
                                                                          0.02 * sd),
                                **(dict(dose_rounds=5, dose_rounds_run=105, dose_seconds=1.0) if task == 2 and match == 'code' else {}),
                                **(dict(rounds_patience50=3 + len(m), platt_patience50=[1.1, -2.9],
                                        calibration_check_patience50=calib(own(m, rng50), len(F) * NC, slope0 + 0.3 + 0.01 * sd, 0.1 + 0.02 * sd))
                                   if match == 'code' else {}))
                        for m in models})
    meta['files'] = pv.file_hashes(work, [p for p in sorted(work.iterdir()) if p.is_file() and p.suffix != '.json'])          # the sha256 of the data files (V06)
    (work / 'done.json').write_text(json.dumps(meta))
    for m in models:                                           # the fit file of each model carries the stamp (INTERFACE.md) and the hash of its data
        (work / 'fits').mkdir(exist_ok=True)
        (work / 'fits' / f'{m}.npz').write_bytes(f'{m} {sd} {k}'.encode())
        curves = sr_run.curve_files(task, sd, k, match, m)                  # CV seed 0 fold 0, main match rule: the curve file the fit json lists
        if curves:
            curves = [work / 'curves' / f'{m}.tsv']
            write_curve(curves[0], task, m)
        (work / 'fits' / f'{m}.json').write_text(json.dumps(dict(rounds=3, **configs(task, m, match), stamp=stamp,
                                                                files=pv.file_hashes(work / 'fits', [work / 'fits' / f'{m}.npz', *curves]))))
    return work


def build(root, tasks=(1, 2), names=False, splits=None, **kw):
    """Synthetic simple_t<T> folders under root (also the match-rule runs simple_t<T>_name with names=True) and point the report's
    out_dir at them."""
    for task in tasks:
        write_tuning(root, task, kw.get('stamp', STAMP))
        for sd, k in (SPLITS if splits is None else splits):
            write_split(root, task, sd, k, **kw)
            if names:
                write_split(root, task, sd, k, 'name', **kw)
    sr.out_dir = lambda task, match='code': root / (f'simple_t{task}' + ('' if match == 'code' else f'_{match}'))
    return root


def delta(i):
    return (i - 50) * 0.005


def write_perm(root, task, src, ks, stamp=STAMP, skip=(), bad_stamp=()):
    model, ref = sr.perm_model(src)
    for f in sr.FOLDS:
        work = root / f'simple_t{task}' / '_work' / f's0_f{f}'
        F = pd.read_csv(work / 'formulas.tsv.gz', sep='\t')
        for i in ks:
            if (f, i) in skip:
                continue
            d = pd.DataFrame(dict(formula=F.formula, **{k: F[f'{k}_{ref}'] + delta(i) for k in sr.MEASURES}))
            write_tsv(work / 'perm' / f'{src}_{i:03d}.tsv.gz', d)
            la = LABEL_AUC[str(root), task, 0, str(f), ref]                 # the permuted model's split value = the reference's + delta(i), like the measures
            (work / 'perm' / f'{src}_{i:03d}.json').write_text(json.dumps(
                dict(herbs_permuted=10, nnz=4, platt=[1, 0], rounds=7, label_auc=la[0] + delta(i), label_auc_weighted=la[1] + delta(i), **sr_run.rule(), config=sr_run.config_of(choice(task, model)), stamp=dict(stamp, threads=9) if (f, i) in bad_stamp else stamp,
                     files=pv.file_hashes(work / 'perm', [work / 'perm' / f'{src}_{i:03d}.tsv.gz']))))


def write_rounds(root, task, shift, stamp=STAMP, models=sr.FIXED_MODELS, bad=None):
    for f in sr.FOLDS:
        work = root / f'simple_t{task}' / '_work' / f's0_f{f}'
        F = pd.read_csv(work / 'formulas.tsv.gz', sep='\t')
        for m in models:
            write_tsv(work / 'rounds' / f'{m}_100.tsv.gz', pd.DataFrame(dict(formula=F.formula, **{k: F[f'{k}_{m}'] + shift[k] for k in sr.MEASURES})))
            (work / 'rounds' / f'{m}_100.json').write_text(json.dumps(dict(fit_seconds=3.0, platt=[1, 0], config=sr_run.config_of(choice(task, m)), calibration_check=calib(np.random.default_rng(f), 600, 0.9, 0.05),
                                                                           stamp=dict(stamp, threads=9) if bad == (f, m) else stamp,
                                                                           files=pv.file_hashes(work / 'rounds', [work / 'rounds' / f'{m}_100.tsv.gz']))))


SHIFT = dict(ndcg=0.01, recall=0.02, auc=-0.01, logloss=0.03)               # fixed-round refits = the early-stopped fits + this


def full_run(tmp, smoke=False, ipc=False):
    """Both tasks with their match-rule runs, permutations of I and fixed-round refits under tmp, then the whole report (tables and figures).
    smoke: the smoke split set only (CV seed 0 fold 0; the report's set_plan(True) stays in force until the caller sets set_plan(False)).
    ipc: also the IPC label level of Task 1 (DESIGN 6-4), reported as `simple_report.py --ipc` would (Task 1 only, no match-rule run), in
    tmp/simple_t1_ipc."""
    sr.set_plan(smoke)
    if ipc:
        saved = sr.TASKS, sr.MATCHES, sr.LABEL
        sr.TASKS, sr.MATCHES, sr.LABEL = (1,), ('code',), 'ipc'
        other = report_one(tmp.parent / (tmp.name + '_ipc'), (1,), False, smoke)
        sr.TASKS, sr.MATCHES, sr.LABEL = saved
    root = report_one(tmp, (1, 2), True, smoke)
    if ipc:
        shutil.move(other / 'simple_t1', root / 'simple_t1_ipc')
    return root


def report_one(tmp, tasks, names, smoke):
    """The tasks' runs (and their match-rule runs when names), permutations of I and fixed-round refits under tmp, then sr.main()."""
    root = build(tmp, tasks=tasks, names=names, splits=[(0, 0)] if smoke else None)
    for task in tasks:
        write_rounds(root, task, SHIFT)
        write_perm(root, task, 'I', range(1, sr.NPERM + 1))
    sr.outside_share = lambda run, folds: pd.concat([pd.read_csv(root / 'simple_t1' / '_work' / f's{sd}_f{k}' / 'formulas.tsv.gz', sep='\t',
                                                               usecols=['formula']).assign(seed=sd, u=lambda d: np.where(np.arange(len(d)) % 3 == 0, 0.0, 0.1))
                                                   for sd in sr.SEEDS for k in folds], ignore_index=True)
    sr.main()
    return root
