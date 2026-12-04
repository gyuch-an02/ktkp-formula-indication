#!/usr/bin/env python3
"""Ten LightGBM models per task on herb-block profiles (DESIGN.md sections 2-8, 6-1, 6-2).

Task 1, formula F -> indications: one row per (F, candidate indication e); a binary model of the probability that F documents e.
Task 2, indications Q of a formula -> herbs: one row per (Q, candidate herb h), the same binary model; and dose
prediction given the true herb set: one row per (Q, candidate herb of the fully dosed formula), LightGBM regression of the log
dose share, predictions turned into shares by a softmax within the formula.
Columns (herb blocks, profiles and coverage: simple_features.py):
  B1           candidate identity (categorical: T1 index in the fold vocabulary, T2 index in the fold herb vocabulary) and
               T1: log(share of the reference formulas with e); T2 ranking: log(share of the reference formulas with h);
               T2 dose: herb identity, the number of herbs of the formula and h's median dose share in reference formulas (U).
               B1 depends on the candidate only (T2 dose: and the herb count).
  B2           B1 + listed indications: T1 the dose-weighted share of F's herbs whose entry lists e (sum of their dose
               shares); T2 the share of the formula's documented indications (all of them) that h's entry lists. Match rule
               'code' (main) or 'name' (sensitivity).
  B3           B2 + the given side's composition K. T2: the formula's indications as a multi-hot over the fold vocabulary (also in
               the dose part). T1 (user decision 11-25, candidate-specific columns only): the one column match:K, the cosine of F's
               dose shares over the candidate herbs (the share outside them is not in the vector) and the centroid of the candidate
               indication (the unweighted mean of those dose shares over the fully dosed reference formulas that document it); the
               herb dose-share columns and the outside share are not in the matrix. From the formula itself and the references.
  +H, +R, +C   per block, T1: F's dose-weighted profile and its coverage (summed dose shares of the herbs with the block);
               T2: the herb's own vector and a has-block indicator. H = H1-H4, R = R (co-occurrence) + U (usage), C = C1 + C2.
               Every block of sf.MATCHED (H1-H4, R, C1, C2; not U) also gets one matching column match:<b> (user decision 11-24): T1 the
               cosine of F's profile and the centroid of the candidate indication (the unweighted mean of the profiles of the fully dosed
               reference formulas that document it and have coverage > 0), T2 the cosine of the herb's vector and the mean of the centroids of
               the query's indications (Split.match; NaN when the formula or herb lacks the block, no centroid exists or a norm is 0).
               T1 (user decision 11-25): the profiles of H1-H4, R, C1, C2 are formula-level values, the same in every candidate row of a
               formula, so they are not columns of a T1 model (RAW not in parts); they are still computed, the matching columns are made
               from them. U (no matching column) stays, its three columns and its coverage included. A T1 model with the marker RAW in its
               parts (RAW_MODELS: B3-raw, B3+H+R+C-raw, the auxiliary raw-structure analysis) has exactly the columns of before 11-25 (the
               herb dose shares of K, the profiles) and no match:K.
  B2-equal     (T1 only, outside the ten) B2 with the listed-indication column at equal herb weights: the share of F's
               herbs whose entry lists e.
Models (MODELS, both tasks): B1, B2, B3, B3+H, B3+R, B3+C, B3+H+R, B3+H+C, B3+R+C, B3+H+R+C. T1 also fits SECONDARY (B2 +
every combination of H, R, C: the results without the herb composition), ORDER (DESIGN 6-3: B1 + every non-empty subset of K, H, R, C
without I, so that the 32 subsets of I, K, H, R, C are all models), B2-equal and RAW_MODELS (B3-raw, B3+H+R+C-raw: the auxiliary
raw-structure analysis, user decision 11-25; they go through the tune stage, the fits of the main match rule and the report, not the
permutations, the match-rule runs or the fixed-round refits).

Split first: the fitting lineages of a fold (CV: the other four folds of the seed; test: every training lineage) fall into
five lineage groups (the grouping of step3_models.label_stats_oof, salt 3 for T1 and 5 for T2, over every formula of the
fitting lineages); group 0 (CAL) calibrates, group 1 (ES) chooses the number of rounds, groups 2-4 (FIT, "fitting groups") are all the
model side sees. Candidate indications = indications documented in >= 5 formulas of the fitting groups; candidate herbs =
herbs of >= 5 formulas of the fitting groups. Reference formulas = every formula of the fitting groups (Task 2: with herbs),
dosed or not, whatever its indications. One model per fit: it is fitted on the rows of the fitting groups, the number of rounds
is the best round of the stopping measure on the early-stopping group (patience-100 rule), group 0 calibrates it (Platt scaling on its scores of group 0's
formulas over all candidates) and the held-out formulas are scored by the same model. Everything the model uses comes from the
fitting groups: vocabularies, candidate frequency, H2-H4 columns, the R blocks (co-occurrence and usage), median dose shares
and the centroids of the matching columns are computed from the fitting groups for the early-stopping group, group 0 and the
held-out rows, and the R blocks (and the Task 2 dose medians, which are U's) and the centroids (built with that part's vectors,
R's from the co-use without the group) from the fitting groups without the row's own group for the fitting rows (lineage
cross-fitting); candidate-level values are the same for every formula, so the candidate frequency and the column sets of H2-H4
use all fitting groups.
Rows: fitting rows (groups 2-4): every formula of the fitting side, with or without a candidate positive (T1 fully dosed formulas;
T2 formulas with herbs; user decision 2026-12-02: the binary log likelihood of the whole formula x candidate matrix),
outer_cv.fit_rows set a (all positives + 100 negatives sampled per (seed, formula)) and task2_formula.fit_pairs (all candidate
herbs + 100 others), each query's candidates in the fixed tie order, weighted by the inverse of the sampling probability (ipw_weights:
a positive 1, a sampled negative (candidates - positives) / negatives sampled, so that the weighted log likelihood of the sample estimates
the one of every candidate). Early stopping (group 1): every candidate of each of its formulas, unweighted. Group 0 and held-out formulas:
all candidates of every formula (T1 fully dosed formulas, T2 every formula with herbs). Dose part: fully dosed formulas with >= 1 candidate herb, target and softmax over the candidate herbs
(shares renormalised over them, as task2_formula.Ctx.W), B1 with all herbs of the formula; rows of the fitting groups fit,
those of the early-stopping group choose its round (L2), held-out formulas scored.
LightGBM: library defaults (learning rate 0.1, 31 leaves, ...) except the three parameters of the tuning grid (DESIGN 6-1: feature_fraction,
min_data_in_leaf, lambda_l2; TUNE_GRID, the default configuration first), objective binary with the row weights above (user decision 2026-12-02;
it was lambdarank until the run of 2026-12-01; dose part: regression), deterministic,
force_row_wise, 3 threads, seed step3_models.SEED + seed; binary relevance; a block a formula (T1) or herb (T2) lacks is NaN.
Tuning (the tune stage, user decision 11-24): on CV seed 0 fold 0 every model of the main match rule is fitted once per configuration of
the grid with the training rule (run_tune; the held-out rows are never touched) and the configuration with the best stopping measure at its best
round is chosen (select_tuning: the lowest binary log loss; ties go to the earlier configuration); the dose regression of Task 2 is tuned the
same way on its L2.
results/simple_t<T>/tuning.tsv holds the table; every later fit of a model (all splits and seeds, both match rules, the permutation
refits, the fixed-round refits, the dose regression) uses its model's chosen configuration (tuned) and records it in its json.
Rounds (DESIGN 6-1, user decision 11-25: early stopping with patience PATIENCE = 100): every model that stops by validation (the binary
models, the permutation refits, the Task 2 dose regression) is trained until the stopping measure has not improved for PATIENCE rounds, at most
CAP = 10,000 rounds (an upper bound only), recording the stopping measure of every round it trains (user decision 2026-12-02: LightGBM's
binary_logloss, in nats per row, over every candidate of the early-stopping formulas, unweighted; the validation Dataset is built batch by batch
against the training bins; dose part: L2 on its rows); the round that has the lowest value (the first round that reaches it, LightGBM's
strict-improvement rule: best_round) is the model: its booster predicts and saves the trees up to it (best_iteration), and scoring, Platt
calibration, the saved booster and everything downstream use that round.
Learning curves (user request 11-24): every ranking fit of the main match rule on CV seed 0 fold 0 (and, in Task 2, its dose regression) records
by round, inside the fit, the binary log loss (L2) on the fitting rows as trained (LightGBM's own metric on the weighted training Dataset), the
stopping measure of the early-stopping group and, at the round counts of CURVE_AT and at the patience-100 and patience-50 rounds, the held-out
measure (the unweighted binary log loss of the raw probabilities over every candidate of the held-out formulas; dose: L2), predicted once through
the trees in segments (start_iteration, num_iteration): curves/<model>.tsv, listed with its sha256 in the fit json (Split.curve, write_curves). Such a fit
is trained for max(CURVE_AT[-1] = 1,000, the rounds the patience-100 rule trains) rounds, never beyond the cap (train: its own stopping callback, which
waits for round 1,000), and kept at the round the patience-100 rule keeps (best_round with the patience): the first trees of a deterministic run are those
of the stopping run, so the model, its scores and its tables are the stopping run's; only the rounds after the stop, up to round 1,000, are extra.
LightGBM results can change with the thread count: every run uses 3 threads.
Measures per held-out formula: nDCG@k and Recall@k (over all documented items; k = 5, 10, 20), ROC AUC (formulas with a
candidate positive and a negative), log loss (bits per formula: summed over its candidates) of the calibrated scores; the held-out
raw scores of every main-rule split (scores.npz) for the report's Label-AUC (per candidate, across formulas); calibration check on the held-out
candidate rows: slope (logistic regression of the label on the calibrated logit), calibration-in-the-large (the logit as
offset) and sums of predicted probability and observed positives by decile. Dose part: Spearman correlation of predicted and
documented shares (>= 3 dosed candidate herbs, documented shares not all equal) and overlap sum(min) / sum(max).
Every run carries the provenance stamp (provenance.py): it records the sha256 of every repository file the process loaded,
the inputs, libraries and environment; an output is reused only when what it recorded equals the current files and environment
(the commit may differ); environment variables that change a fit must be unset.

Usage: simple_run.py --task T --seed S --fold K [--match name]   one split (K = 0-4, or test); --match name: B1, B2 only
       simple_run.py --task T --seed S --fold K [--match M] --model NAME   one model of the split (kept in _work/.../fits/;
                                                                  the split run then reuses it)
       simple_run.py --task T --fold K --perm SOURCE:a-b          permutations a..b of SOURCE (I, H, R, C) on CV seed 0
       simple_run.py --task T --fold 0 --tune MODEL:K            configuration K (0-7: TUNE_GRID) of MODEL on CV seed 0 fold 0 (run_tune)
       simple_run.py --task T --fold 0 --tune-select             tuning.tsv of the task from the stopping histories of every model
                                                                  and configuration (select_tuning)
       simple_run.py --task T --fold K --rounds MODEL:N           MODEL refitted with N = 100, 300 or 1000 fixed rounds (no early
                                                                  stopping) on CV seed 0 (N = 100: DESIGN 6-1's sensitivity)
       --smoke (any of them): allow a dirty tree; the stamp then says not clean and is never reused by a main run.
       --ipc (Task 1, main match rule; any of them but --match name): the IPC label level (DESIGN 6-4): analysis_static reads every disease
             code as its IPC A61P classes, the outputs go to results/simple_t1_ipc (its own tuning.tsv).
Environment: STEP3_DEVICE=cpu STEP3_THREADS=3 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_WAIT_POLICY=PASSIVE.
"""
import argparse
import fcntl
import io
import json
import os
import resource
import sys
import time
import zipfile
from itertools import combinations, product
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import spearmanr

import outer_cv
import provenance as pv
import simple_features as sf
import task2_formula

HERE = Path(__file__).resolve().parent
THREADS, NGROUP, CAL, ES, CHUNK = 3, 5, 0, 1, 50_000  # CAL: calibration group; ES: early-stopping group; CHUNK: rows per batch
FIT = tuple(j for j in range(NGROUP) if j not in (CAL, ES))   # the three fitting groups
STOP, PATIENCE, CAP = 50, 100, 10_000   # DESIGN 6-1: patience of the sensitivity rule, patience of the training rule, the cap (an upper bound only)
OBJECTIVE = 'binary'                     # DESIGN 6-1 (user decision 2026-12-02): every ranking fit; the stopping measure is LightGBM's binary_logloss (lower is better)
CURVE_AT = (1, 2, 5, 10, 20, 50, 100, 200, 300, 500, 750, 1000)    # rounds of the learning curves' held-out values (DESIGN 6-1); the last is the least length of a curve fit
TUNE_GRID = tuple(product((1.0, 0.3), (20, 2000), (0.0, 10.0)))   # (feature_fraction, min_data_in_leaf, lambda_l2), the fixed order; the library default is first
TUNE_SMOKE = (0, len(TUNE_GRID) - 1)               # a smoke run tunes on the default and the configuration that changes all three parameters


def config_of(k):
    """The LightGBM parameters of configuration k of TUNE_GRID."""
    return dict(zip(('feature_fraction', 'min_data_in_leaf', 'lambda_l2'), TUNE_GRID[k]))


DEFAULT = config_of(0)                              # the library defaults of the three parameters
SOURCES = {'H': ('H1', 'H2', 'H3', 'H4'), 'R': ('R', 'U'), 'C': ('C1', 'C2')}
combos = lambda base, head: {f'{base}+' + '+'.join(g): (*head, *(b for x in g for b in SOURCES[x]))
                              for k in (1, 2, 3) for g in combinations('HRC', k)}
MODELS = {'B1': (), 'B2': ('I',), 'B3': ('I', 'K'), **combos('B3', ('I', 'K'))}      # the ten models of both tasks
SECONDARY = combos('B2', ('I',))                    # Task 1 only: without the herb composition
ORDER = {'B1+' + '+'.join(g): tuple(b for x in g for b in (('K',) if x == 'K' else SOURCES[x]))
         for k in (1, 2, 3, 4) for g in combinations('KHRC', k)}   # Task 1 only (DESIGN 6-3): B1 + every non-empty subset of K, H, R, C, no I
EXTRA = {'B2-equal': ('Ieq',)}                      # Task 1 only (DESIGN 6)
RAW = 'raw'                                         # in a Task 1 model's parts: the formula-level raw columns (K's herb shares, the block profiles), as before 11-25
RAW_MODELS = {'B3-raw': (*MODELS['B3'], RAW), 'B3+H+R+C-raw': (*MODELS['B3+H+R+C'], RAW)}       # Task 1 only: the auxiliary raw-structure models (DESIGN 6)
ALL = {**MODELS, **SECONDARY, **ORDER, **EXTRA, **RAW_MODELS}
LISTED = ('I', 'Ieq')
BASE, FULL, FULL2 = 'B3', 'B3+H+R+C', 'B2+H+R+C'   # base of the three-factor comparison; full model; secondary full model
FULL_RAW = f'{FULL}-raw'                            # the raw-structure full model: the feature-level SHAP of Task 1 (DESIGN 11)
SAVE = {1: (FULL, FULL2, FULL_RAW), 2: (FULL,)}     # models of CV seed 0 saved for the SHAP step
SAVE_TEST = {1: (FULL, FULL_RAW)}                   # and of the test split, seed 0 (DESIGN 11 point 4: the example formula is a test lineage)


def perm_model(source):
    """(model, reference) of a permutation statistic: I: B2 - B1; H, R, C: the group added to B3."""
    return ('B2', 'B1') if source == 'I' else (f'{BASE}+{source}', BASE)


def models_of(task, match='code'):
    """The models fitted on a split: the ten (+ T1 SECONDARY, ORDER, B2-equal and RAW_MODELS); match rule 'name': B1 and B2 only."""
    if match != 'code':
        return {k: MODELS[k] for k in ('B1', 'B2')}
    return {**MODELS, **(dict(SECONDARY, **ORDER, **EXTRA, **RAW_MODELS) if task == 1 else {})}
ROUNDS = (100, 300, 1000)                # fixed-round refits (--rounds); 100 is DESIGN 6-1's fixed-round sensitivity
PERM_SEED = 20261123
MEASURES = ('ndcg', 'recall', 'auc', 'logloss')
CUTS = ('ndcg5', 'recall5', 'ndcg20', 'recall20')    # @5 and @20 next to the main @10 (DESIGN 7); per-formula files only
DOSE_MEASURES = ('spearman', 'overlap')


SMOKE = '--smoke' in sys.argv     # set for every stage script the driver starts with --smoke (dirty tree allowed; DESIGN 10)
LABEL = 'ipc' if '--ipc' in sys.argv else 'code'   # DESIGN 6-4: the label level, read from the same flag by analysis_static (Task 1 only)


def grid_indices(smoke=None):
    """The configurations of TUNE_GRID the tune stage fits: all of them, in a smoke run (smoke default: SMOKE) TUNE_SMOKE."""
    return TUNE_SMOKE if (SMOKE if smoke is None else smoke) else tuple(range(len(TUNE_GRID)))


def out_dir(task, match='code'):
    """results/simple_t<T>[_ipc][_<match>]: _ipc for the IPC label level (DESIGN 6-4; Task 1 and the main match rule only)."""
    assert LABEL == 'code' or (task == 1 and match == 'code'), 'the IPC level is Task 1 with the main match rule only'
    return pv.RESULTS / (f'simple_t{task}' + ('_ipc' if LABEL == 'ipc' else '') + ('' if match == 'code' else f'_{match}'))


def load(out):
    """step3_models with the environment of task2_formula.Ctx (STEP3_OUT = out, a folder of the output root provenance.RESULTS: results/
    or KTKP_RESULTS). Raises when an environment
    variable that changes the fits is set (provenance.check_env)."""
    pv.check_env()
    os.environ.update(STEP3_OUT=os.path.relpath(pv.RESULTS / out, HERE / 'results'),      # step3_models joins it to <code folder>/results/
                      KTKP_SPLIT=task2_formula.SPLIT, STEP3_SLOT_ORDER='dose')
    import step3_models
    return step3_models


def lineage_groups(s, members, seed, salt):
    """Inner lineage group (0-4) of each formula in members, as in step3_models.label_stats_oof (salt 3) and
    task2_formula.oof_stats (salt 5)."""
    fams = np.random.default_rng(s.SEED + 31 * seed + salt).permutation(np.unique(s.fam_id[members]))
    group = dict(zip(fams, np.arange(len(fams)) % NGROUP))
    return np.array([group[f] for f in s.fam_id[members]])


def stack(blocks):
    """sp.vstack of a list of CSR blocks (emptied while copying) without holding two full copies."""
    n, nnz = sum(b.shape[0] for b in blocks), sum(b.nnz for b in blocks)
    it = np.int32 if nnz < 2 ** 31 - 1 else np.int64
    data, idx, ptr = np.empty(nnz, np.float32), np.empty(nnz, it), np.zeros(n + 1, it)
    r = z = 0
    ncol = blocks[0].shape[1]
    while blocks:
        b = blocks.pop(0)
        data[z:z + b.nnz], idx[z:z + b.nnz], ptr[r + 1:r + 1 + b.shape[0]] = b.data, b.indices, b.indptr[1:] + z
        r, z = r + b.shape[0], z + b.nnz
    return sp.csr_matrix((data, idx, ptr), shape=(n, ncol), copy=False)


def tie_sorted(f, e, tie):
    """Rows (query f, candidate e) with each query's candidates in the fixed tie order (key tie[e] ascending), queries in
    order (the fixed order the evaluation breaks ties in; the binary objective does not depend on the row order)."""
    o = np.lexsort((tie[e], f))
    return f[o], e[o]


def ipw_weights(y, sizes, ncand):
    """Row weights of the sampled fitting rows (DESIGN 6-1, user decision 2026-12-02): y the labels in row order, queries (formulas) contiguous
    with `sizes` rows each, ncand candidates per formula. A positive weighs 1 (every positive is a row); a negative weighs (ncand - positives of
    its formula) / (negatives sampled for the formula), the inverse of its probability to be sampled, so that the weighted binary log likelihood
    of the rows is the one of every candidate in expectation (1 when every negative was taken)."""
    y = np.asarray(y, bool)
    q = np.repeat(np.arange(len(sizes)), sizes)
    npos = np.bincount(q, weights=y, minlength=len(sizes))
    nneg = np.asarray(sizes) - npos
    return np.where(y, 1.0, ((ncand - npos) / np.maximum(nneg, 1))[q])


def best_round(h, higher=False, stop=None):
    """The 1-based round of the history h (the validation metric, one value per round) that LightGBM's early-stopping callback keeps: a
    round replaces the best one only when it is strictly better, so the first of equal values stays. stop: the callback's patience, the
    scan ends at the first round i with i - best >= stop (checked after the update, as the callback does); None: the best round of the
    whole history. higher: larger is better; default smaller (binary log loss, L2: every stopping measure since 2026-12-02)."""
    best = 0
    for i, v in enumerate(h):
        if (v > h[best]) if higher else (v < h[best]):
            best = i
        if stop is not None and i - best >= stop:
            break
    return best + 1


def train(params, ds, valid, cap=None, higher=False, track_fit=False, patience=None):
    """The training rule (DESIGN 6-1): lgb.train with LightGBM's early-stopping callback on `valid`, stopping when the validation metric (the
    metric of params: binary_logloss, or l2; lower is better unless `higher`) has not improved for `patience` rounds (default
    PATIENCE), at most `cap` rounds (default CAP; both read when training starts). best_iteration is the first round of the best value
    (best_round with the patience, which is the callback's own value); predict and save_model use the trees up to it, `num_iteration=k` gives any
    earlier round. The booster's rounds_run is the number of rounds the rule trains (best round + patience, or the cap). track_fit: also record the
    metric of params (binary_logloss, weighted, or l2) on the training Dataset every round, as the booster's `fit_history` (the learning
    curve). Such a run has no early_stopping callback: it trains
    max(CURVE_AT[-1], the rounds the rule trains) rounds, never beyond the cap (curve_stop: it ends at the first round >= CURVE_AT[-1] at which the
    patience rule has stopped), and gets the same best_iteration and rounds_run from best_round, so the model is the stopping run's (training is
    deterministic) and the rounds after the stop are the curve's only. Returns the booster and the validation metric per round trained."""
    hist, patience, cap = {}, PATIENCE if patience is None else patience, CAP if cap is None else cap

    def curve_stop(env):
        h = list(hist['es'].values())[-1]
        if len(h) >= min(CURVE_AT[-1], cap) and best_round(h, higher, patience) + patience <= len(h):      # the rule has stopped, and the curve has its length
            raise lgb.callback.EarlyStopException(env.iteration, env.evaluation_result_list)
    curve_stop.order = 30                                                                                     # after record_evaluation (20), where early_stopping is

    model = lgb.train(params, ds, num_boost_round=cap, valid_sets=[ds, valid] if track_fit else [valid],
                      valid_names=['fit', 'es'] if track_fit else ['es'],
                      callbacks=[lgb.record_evaluation(hist), curve_stop if track_fit else lgb.early_stopping(patience, verbose=False)])
    h = list(hist['es'].values())[-1]
    assert np.isfinite(h).all(), 'the stopping measure is not finite (a validation set without weight?)'
    model.best_iteration = best_round(h, higher, patience)
    model.rounds_run = min(model.best_iteration + patience, len(h))
    if track_fit:
        model.fit_history = list(hist['fit'].values())[0]
    return model, h


class EsRows(lgb.Sequence):
    """The rows of every candidate of every early-stopping query, query by query with the candidates in the fixed tie order,
    handed to LightGBM batch by batch so that the whole matrix is never in memory (D12)."""
    batch_size = 4096

    def __init__(self, split, parts):
        self.split, self.parts = split, parts

    def __len__(self):
        return len(self.split.targets[ES]) * self.split.ncand

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            r = np.arange(*idx.indices(len(self)))
        else:
            r = np.atleast_1d(idx)
        m = self.split.ncand
        M = self.split.matrix(ES, r // m, self.split.cand_order[r % m], self.parts).toarray()
        return M[0] if isinstance(idx, (int, np.integer)) else M


def dose_measures(z, w):
    """Dose measures of one held-out formula (Task 2). z: the model's predictions (log dose share) for its dosed candidate herbs,
    w: their documented dose shares. The predicted shares are the softmax of z. Returns (overlap, spearman): overlap = sum of the
    elementwise minima over the sum of the maxima of predicted and documented shares; Spearman correlation of predicted and
    documented shares, NaN unless the formula has >= 3 dosed candidate herbs and the documented shares are not all equal (DESIGN 8)."""
    p = np.exp(z - z.max())
    p /= p.sum()
    overlap = np.minimum(p, w).sum() / np.maximum(p, w).sum()
    return overlap, (spearmanr(p, w).statistic if len(w) >= 3 and np.ptp(w) > 0 else np.nan)


class Split:
    """Rows and column parts of one split of one task. data: dict(Y, X, W) (labels, herb incidence, dose shares) replacing the
    module's arrays (tests); perm: (source, k) permutes the herb -> vector assignment of the source among the herbs that occur
    in >= 1 formula of the fitting groups and have a block of the source (the blocks of a source move together)."""

    def __init__(self, task, seed, fold, match='code', data=None, perm=None):
        self.task, self.seed, self.fold = task, seed, fold
        self._match = {}                                 # (reference key, block) -> the candidate side of the matching column (match_side)
        s = self.s = load('_step3')                      # step3_models' (empty) work folder: one for all processes (P16)
        X = sp.csr_matrix(s.X, dtype=np.float32)
        X.data[:] = 1
        D = self.D = SimpleNamespace(**{**dict(Y=s.Y, X=X, W=sp.csr_matrix(s.Wd, dtype=np.float32), Doc=sf.documented(s)),
                                        **(data or {})})              # Doc: formula x every documented indication
        if fold == 'test':
            fit, held = s.spl == 'train', s.spl == 'test'
        else:
            fold_of = s.cv_masks(seed)
            fit, held = (fold_of >= 0) & (fold_of != fold), fold_of == fold
        assert fit.any() and held.any() and not np.intersect1d(s.fam_id[fit], s.fam_id[held]).size
        # split first: lineage groups of the fitting lineages, then the vocabularies from the fitting groups
        fit_all = np.flatnonzero(fit)
        salt = 3 if task == 1 else 5
        g_all = lineage_groups(s, fit_all, seed, salt)
        group_of = lambda F: g_all[np.searchsorted(fit_all, F)]
        self.g_all = g_all
        self.fit_groups = fit_all[np.isin(g_all, FIT)]                  # every formula of the three fitting groups
        vocab = np.flatnonzero(np.asarray(D.Y[self.fit_groups].sum(0)).ravel() >= s.MINSUP)
        hv = np.flatnonzero(np.asarray(D.X[self.fit_groups].sum(0)).ravel() >= s.MINSUP)
        Q = sp.csr_matrix(D.Y[:, vocab], dtype=np.float32)                # formula x vocabulary (documented)
        c = self.c = SimpleNamespace(s=s, vocab=vocab, hv=hv, Q=Q, fit_all=fit_all,
                                     order=np.random.default_rng(s.SEED + 7).permutation(len(hv)))   # T2 tie-break order
        if task == 1:
            ref = fit_all
            calF = ref[s.fd[ref]]                                  # calibration formulas: selected like the held-out ones
            self.held = np.flatnonzero(held & s.fd)
            self.ncand = len(c.vocab)
            labels = lambda F: D.Y[np.ix_(F, c.vocab)]
            fitF = calF                                            # fitting and early-stopping formulas: every one, with or without a candidate positive (DESIGN 6-1, 2026-12-02)
            ii, vv = outer_cv.fit_rows(SimpleNamespace(Y=D.Y, NNEG_A=s.NNEG_A, SEED=s.SEED), fitF, c.vocab, 'a', seed)
            fi, ci = np.searchsorted(fitF, ii), np.searchsorted(c.vocab, vv)
            doc_count = lambda F: np.asarray(D.Doc[F].sum(1)).ravel().astype(int)           # every documented indication
            self.documented = doc_count(self.held)
            self.tie = np.argsort(np.random.default_rng(s.SEED).permutation(self.ncand))   # outer_cv.run's tie-break order
            count = lambda r: np.asarray(D.Y[np.ix_(r, c.vocab)].sum(0)).ravel()
        else:
            XH = D.X[:, c.hv].tocsr()
            herbs = np.asarray(D.X.sum(1)).ravel() > 0
            ref = fit_all[herbs[fit_all]]                                  # every fitting-side formula with herbs (D10)
            c.fit = fitF = ref                                             # targets of the fitting rows: every one, with or without a candidate herb (2026-12-02)
            c.held = self.held = np.flatnonzero(held & herbs)              # every held-out formula with herbs, whatever its indications
            calF = ref                                                     # calibration formulas: selected like the held-out ones
            self.ncand = len(c.hv)
            labels = lambda F: XH[F].toarray() > 0
            fi, ci = task2_formula.fit_pairs(SimpleNamespace(fit=fitF, XH=XH, hv=c.hv, s=s), seed)
            doc_count = lambda F: np.asarray(D.X[F].sum(1)).ravel().astype(int)             # every documented herb
            self.documented = doc_count(self.held)
            self.tie = c.order                                                                    # task2_formula.run's
            count = lambda r: np.asarray(XH[r].sum(0)).ravel()
        self.labels = labels
        g_ref, g_fit = group_of(ref), group_of(fitF)
        model_ref = ref[np.isin(g_ref, FIT)]
        self.refs = {**{j: ref[np.isin(g_ref, FIT) & (g_ref != j)] for j in FIT}, ES: model_ref, CAL: model_ref, 'held': model_ref}
        self.targets = {**{j: fitF[g_fit == j] for j in (*FIT, ES)}, CAL: calF[group_of(calF) == CAL], 'held': self.held}
        self.ref_count, self.n_ref = count(model_ref), len(model_ref)             # candidate frequency in the references
        with np.errstate(divide='ignore'):
            self.freq = np.log(self.ref_count / len(model_ref)).astype(np.float32)
        self.freq[~np.isfinite(self.freq)] = np.nan                     # a candidate absent from the references: missing
        # sampled rows (positives + 100 negatives) of the fitting groups, ordered by group, then formula: whole queries are
        # contiguous
        keep = g_fit[fi] != CAL
        order = np.lexsort((np.arange(keep.sum()), g_fit[fi[keep]]))
        fi, ci = fi[keep][order], ci[keep][order]
        rg = g_fit[fi]
        local = np.empty(len(fitF), int)
        for j in range(NGROUP):
            local[g_fit == j] = np.arange((g_fit == j).sum())
        # each query's rows in the fixed tie order of the evaluation, fitting rows too (B02; the order of the LambdaRank fits before 2026-12-02)
        self.rows = {j: tie_sorted(local[fi[rg == j]], ci[rg == j], self.tie) for j in FIT}
        sizes = lambda F: np.diff(np.flatnonzero(np.r_[True, np.diff(F) != 0, True]))       # query sizes in row order
        self.y = np.concatenate([labels(self.targets[j])[self.rows[j]] for j in FIT])
        self.sizes = sizes(np.concatenate([self.targets[j][self.rows[j][0]] for j in FIT]))
        self.w = ipw_weights(self.y, self.sizes, self.ncand)             # the inverse of each row's sampling probability (DESIGN 6-1, 2026-12-02)
        self.cand_order = np.argsort(self.tie)                           # candidates by ascending tie key
        self.es_documented = doc_count(self.targets[ES])                # documented items of the early-stopping queries

        # herb blocks: label-free ones once, R and U per reference; a permutation acts on the herbs that have the source's blocks
        static = sf.herb_blocks(s, np.flatnonzero(np.asarray(D.X[model_ref].sum(0)).ravel() > 0))
        static['I'] = sf.listed(s, c.vocab, match) if task == 1 else sf.listed_all(s, match)   # T2: the full listed matrix
        ref_blocks = lambda r: dict(R=sf.co_use(D.X, r, c.hv), U=sf.usage(D.X, D.W, r, s.fd))
        dyn = {j: ref_blocks(self.refs[j]) for j in FIT}
        dyn[ES] = dyn[CAL] = dyn['held'] = ref_blocks(model_ref)
        if perm is not None:
            source, k = perm
            names = ('I',) if source == 'I' else SOURCES[source]
            used = np.asarray(D.X[self.fit_groups].sum(0)).ravel() > 0     # herbs of >= 1 formula of the fitting groups
            has = [(dyn['held'] if b in ('R', 'U') else static)[b][1] for b in names]
            herbs = np.flatnonzero(used & np.any(has, 0))
            p = sf.permutation(herbs, s.nH, (PERM_SEED, 'IHRC'.index(source), k))
            if source == 'R':
                dyn = {key: {b: (V[p], h[p]) for b, (V, h) in B.items()} for key, B in dyn.items()}
            else:
                static.update({b: (static[b][0][p], static[b][1][p]) for b in names})
            self.perm_herbs = len(herbs)
        self.blocks = {key: dict(static, **dyn[key]) for key in self.refs}

        # column parts per reference key: T1 rows of the key's targets, T2 rows of the candidates (+ the targets' queries)
        self.I, self.Ieq, self.part, self.cov, self.comp = {}, {}, {}, {}, {}
        L = static['I'][0]
        outside = np.ones(s.nH, np.float32)
        outside[c.hv] = 0
        for key in self.refs:
            T, B = self.targets[key], {b: v for b, v in self.blocks[key].items() if b != 'I'}
            if task == 1:
                self.I[key] = np.asarray(D.W[T] @ L, np.float32)
                nh = np.asarray(D.X[T].sum(1)).ravel()
                self.Ieq[key] = np.asarray(sp.diags(1 / nh) @ D.X[T] @ L, np.float32)     # equal herb weights
                WT = sp.csr_matrix(D.W[T], dtype=np.float32)
                self.comp[key] = sp.hstack([WT[:, c.hv], sp.csr_matrix(WT @ outside[:, None])], format='csr', dtype=np.float32)
                self.part[key] = {b: sp.csr_matrix(sf.pool(D.W[T], V, has)) for b, (V, has) in B.items()}
                self.cov[key] = {b: sf.coverage(D.W[T], has) for b, (V, has) in B.items()}
            else:
                Q, n_doc = c.Q[T], D.Doc[T]       # K: vocabulary indications; I: all documented indications (D15)
                assert n_doc.sum(1).min() > 0
                self.I[key] = (np.asarray(n_doc @ L[c.hv].T) / np.asarray(n_doc.sum(1))).astype(np.float32)
                self.part[key] = {b: sp.csr_matrix(np.where(has[c.hv, None], V[c.hv], np.nan).astype(np.float32))
                                  for b, (V, has) in B.items()}
                self.comp[key] = Q                                                       # K: the query multi-hot
                self.cov[key] = {b: has[c.hv].astype(np.float32) for b, (V, has) in B.items()}
        if task == 2:
            self.dose_setup(D)

    def dose_setup(self, D):
        """Dose part: rows (fully dosed target formula, its dosed candidate herbs). Target and softmax: dose shares renormalised
        over the formula's candidate herbs. B1: the number of herbs of the formula (all of them) and h's median dose share from U
        (all-herb shares of the reference formulas, cross-fitted like U)."""
        s, c = self.s, self.c
        W = sp.csr_matrix(D.W, dtype=np.float32)[:, c.hv].tocsr()
        tot = np.asarray(W.sum(1)).ravel()
        Wc = (sp.diags(1 / np.where(tot > 0, tot, 1)) @ W).tocsr()
        Wc.eliminate_zeros()
        herbs = np.asarray(D.X.sum(1)).ravel().astype(np.float32)
        self.dose_rows, self.dose_med, self.dose_y, self.dose_n = {}, {}, {}, {}
        for key in self.refs:
            V, has = self.blocks[key]['U']
            self.dose_med[key] = np.where(has[c.hv], V[c.hv, 1], np.nan).astype(np.float32)
            T = self.targets[key]
            pos = np.flatnonzero(s.fd[T] & (np.diff(Wc[T].indptr) > 0))
            M = Wc[T[pos]]
            self.dose_rows[key] = (np.repeat(pos, np.diff(M.indptr)), M.indices)
            self.dose_y[key] = M.data
            self.dose_n[key] = herbs[T]                                         # herbs of each target formula
        self.dosed_candidates = np.diff(Wc[self.held].indptr)                   # dosed candidate herbs of each held-out formula


    def match_side(self, key, b):
        """The candidate side of the matching column match:<b> of the rows of reference key (user decision 11-24; DESIGN 5), built once and kept.
        mu = the centroid of every indication of the fold vocabulary: the unweighted mean of the profiles p_b(F') (Task 1's: dose-weighted over
        the herbs that have the block, with this key's herb vectors) of the fully dosed reference formulas F' of this key that document the
        indication and have coverage c_b(F') > 0 (NaN row: none does). So a fitting row of group g gets centroids of the fitting groups without g
        (and R's co-use without g), the early-stopping, calibration and held-out rows the centroids of all fitting groups. b = 'K' (Task 1, user
        decision 11-25): the profile is the formula's dose shares over the candidate herbs, not renormalised (the share outside them is not part
        of it), and every fully dosed reference formula that documents the indication counts. Returns (unit rows of
        the matched candidate vectors with their mask: Task 1 the candidate indications' centroids, Task 2 the candidate herbs' own vectors;
        the centroids themselves for Task 2's query centroid, float32)."""
        key = key if key in FIT else 'held'                      # the early-stopping, calibration and held-out rows share references and blocks
        if (key, b) not in self._match:
            s, c, D = self.s, self.c, self.D
            ref = self.refs[key]
            ref = ref[s.fd[ref]]                                 # the fully dosed reference formulas
            if b == 'K':                                         # Task 1 composition (user decision 11-25): the dose shares over the candidate herbs, every fully dosed reference counts
                assert self.task == 1, 'the composition is matched in Task 1 only'
                mu = sf.centroids(c.Q[ref], sp.csr_matrix(D.W[ref])[:, c.hv], np.ones(len(ref)))
            else:
                V, has = self.blocks[key][b]
                mu = sf.centroids(c.Q[ref], sf.pool(D.W[ref], V, has), sf.coverage(D.W[ref], has))
            self._match[key, b] = ((sf.unit(mu), None) if self.task == 1 else (sf.unit(self.part[key][b].toarray()), mu.astype(np.float32)))
        return self._match[key, b]

    def match(self, key, b, f, e):
        """The matching column match:<b> of the rows (target f of reference key, candidate e): Task 1 cos(p_b(F), mu_b(e)), Task 2
        cos(v_b(h), nu_b(Q)) with nu_b(Q) the mean of the centroids mu_b(e') of the query's vocabulary indications that have one. NaN when the
        formula (T1) or herb (T2) lacks the block, when no centroid exists, or when a norm is 0. float32, one value per row. b = 'K' (Task 1): cos of
        the formula's dose shares over the candidate herbs and the centroid of e; NaN also for a formula none of whose herbs is a candidate herb."""
        right, mu = self.match_side(key, b)
        u, back = np.unique(f, return_inverse=True)
        if self.task == 1:
            L = (self.comp[key][u][:, :len(self.c.hv)] if b == 'K' else self.part[key][b][u]).toarray()
        else:
            L = sf.query_centroid(self.c.Q[self.targets[key][u]], mu)
        return sf.cosines(L, right)[back, e]

    def matrix(self, key, f, e, parts, dose=False):
        """CSR rows (target f of reference key, candidate e): identity, B1, [listed indications], [block coverage], [matching: K (T1), then every
        block of sf.MATCHED], [T2 composition K: query multi-hot], [blocks]. Task 1 without RAW in parts (user decision 11-25): only the columns that
        depend on the candidate, K is the one column match:K and the profiles of the matched blocks are left out (only U's profile stays);
        with RAW: the herb dose shares and the outside share of K, the profiles of every block, no match:K (the columns of before 11-25)."""
        only = self.task == 1 and RAW not in parts
        base = [e, self.dose_n[key][f], self.dose_med[key][e]] if dose else [e, self.freq[e]]
        blocks = [b for b in parts if b not in LISTED and b not in ('K', RAW)]
        dense = (base + ([self.I[key][f, e]] if 'I' in parts else []) + ([self.Ieq[key][f, e]] if 'Ieq' in parts else [])
                 + [self.cov[key][b][f if self.task == 1 else e] for b in blocks] + ([self.match(key, 'K', f, e)] if only and 'K' in parts else [])
                 + [self.match(key, b, f, e) for b in blocks if b in sf.MATCHED])
        P = self.part[key]
        sparse = ([self.comp[key][f]] if 'K' in parts and not only else []) + [P[b][f if self.task == 1 else e] for b in blocks
                                                                                if not (only and b in sf.MATCHED)]
        return sp.hstack([sp.csr_matrix(np.column_stack(dense).astype(np.float32))] + sparse, format='csr', dtype=np.float32)

    def scores(self, model, key, parts, iteration=None):
        """Raw scores (log-odds) of every candidate for every target of reference key (targets x candidates), float32; ties are broken in
        the fixed candidate order, never by label (DESIGN 6-1).
        iteration: the first k trees of the booster instead of its best_iteration."""
        T, m = len(self.targets[key]), self.ncand
        out = np.empty((T, m), np.float32)
        step = max(1, CHUNK // m)
        for a in range(0, T, step):
            b = min(a + step, T)
            f, e = np.repeat(np.arange(a, b), m), np.tile(np.arange(m), b - a)
            out[a:b] = model.predict(self.matrix(key, f, e, parts), num_iteration=iteration, raw_score=True, num_threads=THREADS).reshape(b - a, m)
        return out

    def params(self, objective, cfg=None):
        """LightGBM parameters: the fixed ones and the three of the tuning grid (cfg, a config_of dict; default: the library defaults).
        The Datasets are built with them too (min_data_in_leaf pre-filters features when a Dataset is constructed)."""
        return dict(objective=objective, deterministic=True, force_row_wise=True, num_threads=THREADS, verbosity=-1,
                    seed=self.s.SEED + self.seed, **(cfg or DEFAULT))

    def train_set(self, parts, params):
        """Dataset of the fitting rows with their inverse-probability weights (ipw_weights) and its size (columns, non-zeros)."""
        rows = stack([self.matrix(j, f[a:a + CHUNK], e[a:a + CHUNK], parts)
                      for j in FIT for f, e in [self.rows[j]] for a in range(0, len(f), CHUNK)])
        info = dict(columns=rows.shape[1], nnz=int(rows.nnz))
        return lgb.Dataset(rows, self.y.astype(int), weight=self.w, categorical_feature=[0], params=params).construct(), info

    def es_valid(self, parts, ds):
        """The validation Dataset of the early-stopping formulas (every candidate of each, unweighted, built against the bins of ds); the
        stopping measure is LightGBM's binary_logloss on it (D12; user decision 2026-12-02). Every row weighs 1, set in the constructed Dataset:
        LightGBM 4 gives a Dataset built from a Sequence against a weighted reference weights of 0 (its log loss is then 0 / 0) and drops
        weights that are all 1 when they are passed to the constructor or set_weight, so set_field writes them."""
        y = self.labels(self.targets[ES])[:, self.cand_order].ravel().astype(int)
        vs = lgb.Dataset(EsRows(self, parts), y, reference=ds, categorical_feature=[0]).construct()
        vs.set_field('weight', np.ones(len(y), np.float32))
        return vs

    def train_model(self, parts, cfg=None, rounds=None, curve=False):
        """The binary model (OBJECTIVE) on the weighted rows of the fitting groups with the configuration cfg (default: the library defaults),
        trained until the binary log loss over every candidate of the early-stopping formulas (train, es_valid) has not improved for PATIENCE
        rounds, at most CAP, and kept at its lowest round, or for a fixed number of boosting rounds (rounds; no stopping measure). Sets self.model
        and self.es_history (the rounds trained; a curve fit: at least CURVE_AT[-1] rounds), touches no held-out or calibration row. curve: also
        record LightGBM's weighted binary log loss on the fitting rows every round (self.fit_history; the learning curve, stopping rule only). Returns the fit info: columns, nnz, build_seconds,
        fit_seconds, rounds (the chosen round), rounds_run (the rounds the rule trains), and for the stopping rule patience and cap."""
        assert not (curve and rounds), 'the learning curve is recorded by the stopping-rule fit'
        params = self.params(OBJECTIVE, cfg)
        t = time.time()
        ds, info = self.train_set(parts, params)
        if rounds is None:
            vs = self.es_valid(parts, ds)
        t1 = time.time()
        if rounds is None:
            model, self.es_history = train(dict(params, metric='binary_logloss'), ds, vs, track_fit=curve)
            self.fit_history = model.fit_history if curve else None
            del vs
        else:
            model = lgb.train(params, ds, num_boost_round=rounds)
        self.model = model
        del ds
        info.update(build_seconds=round(t1 - t, 1), fit_seconds=round(time.time() - t1, 1),
                    rounds=model.best_iteration if rounds is None else rounds,
                    rounds_run=model.rounds_run if rounds is None else rounds, **(rule() if rounds is None else {}))
        return info

    def fit(self, parts, rounds=None, cfg=None, curve=False):
        """train_model, then Platt scaling on its scores of group 0 (all candidates of its formulas) and the held-out scores of the same
        model. cfg: the configuration of the model (config_of; tuned(task, model) in the pipeline), recorded in the info. Returns
        held-out scores, (slope, intercept), the info (timings, rounds, config). curve: see train_model."""
        t = time.time()
        cfg = cfg or DEFAULT
        info = self.train_model(parts, cfg, rounds, curve)
        self.cal_scores = self.scores(self.model, CAL, parts).ravel()             # all candidates of group 0's formulas
        ab = sf.platt(self.cal_scores, self.labels(self.targets[CAL]).ravel())
        S = self.scores(self.model, 'held', parts)
        info.update(total_seconds=round(time.time() - t, 1), config=cfg)
        return S, ab, info

    def rescored(self, parts, k):
        """Held-out scores and the Platt fit of the first k trees of the fitted model (self.model): the calibration group's scores of
        those trees, Platt scaling on them. No refit (the patience-50 sensitivity, DESIGN 6-1)."""
        cal = self.scores(self.model, CAL, parts, k).ravel()
        return self.scores(self.model, 'held', parts, k), sf.platt(cal, self.labels(self.targets[CAL]).ravel())

    def heldout_logloss(self, model, parts, ks):
        """The binary log loss (nats per row, unweighted, as LightGBM's binary_logloss) over every candidate of the held-out formulas of the
        raw probabilities of the first k trees of `model` for every k of ks (ascending), the rows predicted through the trees once in total:
        each chunk of formulas is predicted in the segments between consecutive k (predict start_iteration, num_iteration) and the segment sums
        (the log-odds, float64, as LightGBM sums the trees) are accumulated."""
        T, m = len(self.targets['held']), self.ncand
        P, tot = self.labels(self.held), np.zeros(len(ks))
        step = max(1, CHUNK // m)
        for a in range(0, T, step):
            b = min(a + step, T)
            X = self.matrix('held', np.repeat(np.arange(a, b), m), np.tile(np.arange(m), b - a), parts)
            y, acc, prev = P[a:b].ravel(), np.zeros(X.shape[0]), 0
            for i, k in enumerate(ks):
                acc += model.predict(X, start_iteration=prev, num_iteration=k - prev, raw_score=True, num_threads=THREADS)
                prev = k
                tot[i] += np.where(y, np.logaddexp(0, -acc), np.logaddexp(0, acc)).sum()
        return tot / (T * m)

    def heldout_l2(self, model, parts, ks):
        """L2 (mean squared error of the log dose share) of the held-out dose rows at the first k trees of the dose regression, k in ks (ascending);
        the rows are predicted once through the trees, as in heldout_logloss."""
        f, e = self.dose_rows['held']
        X, true = self.matrix('held', f, e, parts, dose=True), np.log(self.dose_y['held'])
        acc, prev, out = np.zeros(X.shape[0]), 0, []
        for k in ks:
            acc += model.predict(X, start_iteration=prev, num_iteration=k - prev, raw_score=True, num_threads=THREADS)
            prev = k
            out.append(float(np.mean((acc - true) ** 2)))
        return np.array(out)

    def curve(self, parts, part='rank'):
        """The learning curve of the fit just made with curve=True (DESIGN 6-1), one row per boosting round: part, round, fit (the metric on the fitting
        rows as trained: LightGBM's weighted binary log loss on the sampled rows; dose: L2), es (the stopping measure of the early-stopping group),
        heldout (the held-out binary log loss, heldout_logloss; dose: L2, at the rounds of CURVE_AT that were trained and at the patience-100 round
        (the model's) and, for the ranking part, the round patience
        STOP would have kept; empty elsewhere). part 'rank' or 'dose'."""
        rank = part == 'rank'
        es, fit, model = (self.es_history, self.fit_history, self.model) if rank else (self.dose_history, self.dose_fit_history, self.dose_model)
        n = len(es)
        ks = sorted({*(k for k in CURVE_AT if k <= n), model.best_iteration, *([best_round(es, False, STOP)] if rank else [])})
        d = pd.DataFrame(dict(part=part, round=np.arange(1, n + 1), fit=fit, es=es, heldout=np.nan))
        d.loc[d['round'].isin(ks), 'heldout'] = (self.heldout_logloss if rank else self.heldout_l2)(model, parts, ks)
        return d

    def evaluate(self, S, ab):
        """Per held-out formula measures, per documented candidate (hit in the top 10, AUC among the formula's others) and the
        calibration check on the held-out candidate rows: slope (logistic regression of the outcome on the calibrated logit),
        intercept (calibration-in-the-large: the logit as offset), rows, and per decile of predicted probability the sum of the
        predicted probabilities, the positives and the rows."""
        P = self.labels(self.held)
        m = sf.rank_metrics(S, P, self.documented, self.tie, (5, sf.TOP, 20))
        m['logloss'] = sf.log_loss_bits(S, P, ab).sum(1)                 # bits per formula (DESIGN 7, user decision 2026-12-02): summed over its candidates
        order = np.lexsort((np.broadcast_to(self.tie, S.shape), -S), axis=1)
        m['top10'] = order[:, :sf.TOP].astype(np.int16)                 # candidate indices of the ten best scores, best first
        rank = np.empty_like(S, dtype=np.int32)
        np.put_along_axis(rank, order, np.broadcast_to(np.arange(S.shape[1], dtype=np.int32), S.shape), 1)
        fi, ci = np.nonzero(P)
        neg = [np.sort(S[i][~P[i]]) for i in range(len(S))]      # per-positive AUC (DESIGN 7): the positive against the formula's candidate NEGATIVES, ties half
        lo = np.array([np.searchsorted(neg[i], S[i, j], 'left') for i, j in zip(fi, ci)])
        hi = np.array([np.searchsorted(neg[i], S[i, j], 'right') for i, j in zip(fi, ci)])
        nneg = np.array([len(neg[i]) for i in fi])
        pos = dict(hit=rank[fi, ci] < sf.TOP, aucpos=np.where(nneg > 0, (lo + hi) / 2 / np.maximum(nneg, 1), np.nan),
                   rank=rank[fi, ci] + 1)                                   # 1-based rank in the fixed tie order
        z = (ab[0] * S.astype(np.float64) + ab[1]).ravel()
        prob, y = 1 / (1 + np.exp(-z)), P.ravel()
        decile = np.minimum((np.argsort(np.argsort(prob, kind='stable'), kind='stable') * 10) // len(prob), 9)
        check = dict(slope=sf.platt(z, y)[0], intercept=sf.citl(z, y), rows=int(len(y)),
                     deciles=[[float(prob[decile == d].sum()), float(y[decile == d].sum()), int((decile == d).sum())] for d in range(10)])
        return m, (fi, ci), pos, check

    def train_dose(self, parts, cfg=None, curve=False):
        """The dose regression (LightGBM, log dose share) on the rows of the fitting groups with the configuration cfg, the training rule of
        train: stopped when the L2 loss of the early-stopping group has not improved for PATIENCE rounds (at most CAP), kept at its lowest round.
        Sets self.dose_model, dose_rounds, dose_rounds_run and dose_history (curve: at least CURVE_AT[-1] rounds and also the L2 on the fitting rows
        every round, dose_fit_history); touches no held-out row."""
        X = sp.vstack([self.matrix(j, *self.dose_rows[j], parts, dose=True) for j in FIT], format='csr')
        y = np.log(np.concatenate([self.dose_y[j] for j in FIT]))
        params = self.params('regression', cfg)
        ds = lgb.Dataset(X, y, categorical_feature=[0], params=params).construct()
        vs = lgb.Dataset(self.matrix(ES, *self.dose_rows[ES], parts, dose=True), np.log(self.dose_y[ES]), reference=ds)
        model, self.dose_history = train(dict(params, metric='l2'), ds, vs, track_fit=curve)        # the training rule on the L2 loss
        self.dose_model, self.dose_rounds, self.dose_rounds_run = model, model.best_iteration, model.rounds_run
        self.dose_fit_history = model.fit_history if curve else None

    def fit_dose(self, parts, cfg=None, curve=False):
        """Dose given the true herb set: train_dose (configuration cfg, default: the library defaults); softmax of the predictions within
        each held-out formula; per held-out formula Spearman and overlap."""
        self.train_dose(parts, cfg, curve)
        model = self.dose_model
        f, e = self.dose_rows['held']
        z = model.predict(self.matrix('held', f, e, parts, dose=True), num_threads=THREADS)
        true = self.dose_y['held']
        out = {k: np.full(len(self.held), np.nan) for k in DOSE_MEASURES}
        for i in np.unique(f):
            sl = f == i
            out['overlap'][i], out['spearman'][i] = dose_measures(z[sl], true[sl])
        return out, np.isin(np.arange(len(self.held)), f)


def describe(x):
    """Dimensions and coverage of the herb blocks (reference of the held-out rows; 'used' = herbs of >= 1 analysis formula)."""
    s, c = x.s, x.c
    used = np.asarray(s.X.sum(0)).ravel() > 0
    out = {}
    for b, (V, has) in x.blocks['held'].items():
        out[b] = dict(dimension=int(V.shape[1]), herbs=int(has.sum()), herbs_used=int((has & used).sum()), used=int(used.sum()),
                      herb_vocabulary=int(has[c.hv].sum()), herb_vocabulary_size=len(c.hv))
        if x.task == 1 and b != 'I':
            out[b]['heldout_formulas_without'] = float(np.isnan(x.part['held'][b][:, [0]].toarray()).mean())
            out[b]['heldout_mean_coverage'] = float(x.cov['held'][b].mean())
    out['candidates_absent_from_fitting_groups'] = int(np.isnan(x.freq).sum())
    out['fitting_group_formulas'] = len(x.fit_groups)
    return out


def columns(x, parts):
    """Names of the model columns in Split.matrix order (block, index inside the block)."""
    s, c = x.s, x.c
    only = x.task == 1 and RAW not in parts
    blocks = [b for b in parts if b not in LISTED and b not in ('K', RAW)]
    rows = ([('identity', 0), ('frequency', 0)] + [(b, 0) for b in parts if b in LISTED] + [(f'cov:{b}', 0) for b in blocks]
            + ([('match:K', 0)] if only and 'K' in parts else []) + [(f'match:{b}', 0) for b in blocks if b in sf.MATCHED])
    if 'K' in parts and not only:
        rows += ([('K', h) for h in s.herb.medCd.to_numpy(str)[c.hv]] + [('K', 'outside')] if x.task == 1 else
                 [('K', d) for d in s.dis.disCd.to_numpy(str)[s.V[c.vocab]]])
    for b in blocks:
        if only and b in sf.MATCHED:
            continue
        names = (s.herb.medCd.to_numpy(str)[c.hv] if b == 'R' else ['log_share', 'median_dose_share', 'largest_dose_share']
                 if b == 'U' else range(x.blocks['held'][b][0].shape[1]))
        rows += [(b, n) for n in names]
    return pd.DataFrame(rows, columns=['block', 'name'])


def save_arrays(path, arrays):
    """np.load-able .npz of named arrays whose bytes depend on the arrays only (np.savez stamps the writing time into the zip)."""
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_STORED) as z:
        for k, v in arrays.items():
            buf = io.BytesIO()
            np.save(buf, v)
            z.writestr(zipfile.ZipInfo(f'{k}.npy', date_time=(1980, 1, 1, 0, 0, 0)), buf.getvalue())


def claim(path):
    """An exclusive lock on path (released when the process ends); None if another process holds it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, 'w')
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except BlockingIOError:
        return None


def saved_models(task, seed, fold, match, name):
    """The booster and column file a fit saves (models/t<T>_s0_f<K>_<MODEL>.txt, _columns.tsv): the SAVE models of CV seed 0 and
    the SAVE_TEST models of the test split, seed 0, main match rule; none for any other fit. The fit json lists exactly these, so a
    seed 1 or 2 fit never lists the seed-0 booster of its fold (it did when that file happened to exist when its job finished)."""
    if seed == 0 and match == 'code' and name in (SAVE_TEST.get(task, ()) if fold == 'test' else SAVE[task]):
        base = out_dir(task) / 'models' / f't{task}_s0_f{fold}_{name}'
        return [Path(f'{base}.txt'), Path(f'{base}_columns.tsv')]
    return []


def curve_files(task, seed, fold, match, name):
    """The learning-curve file of a fit (_work/s0_f0/curves/<model>.tsv): written by the ranking fits of the main match rule on CV seed 0 fold 0
    only; none for any other fit. The fit json lists exactly these (like saved_models)."""
    return [out_dir(task) / '_work' / 's0_f0' / 'curves' / f'{name}.tsv'] if seed == 0 and fold == 0 and match == 'code' else []


def write_curves(path, frames):
    """curves/<model>.tsv: the frames of Split.curve (ranking part; Task 2 also the dose part) one under the other, 17 significant digits."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(path, sep='\t', index=False, float_format='%.17g')


def patience50(x, parts):
    """The patience-50 sensitivity of a fit (DESIGN 6-1), computed from the same booster and stopping history, no second fit (the history ends at
    the round the patience-100 rule stops, and patience 50 stops no later: the round is fully determined by it, asserted): the round
    LightGBM's early_stopping(STOP) would have kept (best_round of x.es_history with the patience: the first round i with i - best >= STOP
    gives best, none: the best round overall), the held-out and calibration-group scores of the first k trees, Platt scaling refitted on
    those calibration scores, and every measure evaluate() gives at that round. Returns (arrays with the prefix p50_, info)."""
    t = time.time()
    k = best_round(x.es_history, False, STOP)
    assert k <= x.model.best_iteration, (k, x.model.best_iteration)      # patience 50 stops no later than the training rule's patience (PATIENCE > STOP), inside the history the fit recorded
    S, ab = x.rescored(parts, k)
    m, _, p, check = x.evaluate(S, ab)
    arrays = {**{f'p50_m_{q}': m[q] for q in MEASURES + CUTS}, **{f'p50_p_{q}': v for q, v in p.items()}, 'p50_top10': m['top10']}
    return arrays, dict(rounds_patience50=k, platt_patience50=ab, calibration_check_patience50=check, patience50_seconds=round(time.time() - t, 1))


def fit_one(x, task, seed, fold, match, name, parts):
    """Fit and evaluate one model of a split: per-formula measures, per-positive hit / AUC / rank, dose measures (T2), the
    model's info (the best round of the stopping measure, timings, Platt, calibration check). Saves the booster and its column file
    (models/t<T>_s0_f<K>_<MODEL>.txt, _columns.tsv) of the SAVE models of CV seed 0 and of the SAVE_TEST models of the test split,
    seed 0: the model fitted and evaluated here, no second fit."""
    curve = bool(curve_files(task, seed, fold, match, name))                                  # CV seed 0 fold 0, main match rule: the learning curve
    S, ab, info = x.fit(parts, cfg=tuned(task, name), curve=curve)                            # the model's chosen configuration (DESIGN 6-1)
    saved = saved_models(task, seed, fold, match, name)                                       # for the SHAP step
    if saved:
        saved[0].parent.mkdir(parents=True, exist_ok=True)
        x.model.save_model(str(saved[0]))
        columns(x, parts).to_csv(saved[1], sep='\t', index_label='column')
    m, _, p, check = x.evaluate(S, ab)
    arrays = {**{f'm_{k}': m[k] for k in MEASURES + CUTS}, **{f'p_{k}': v for k, v in p.items()}, 'top10': m['top10'],
              'stopping': np.array(x.es_history[:info['rounds_run']])}   # float64: the chosen round is re-derivable from it exactly; the rounds the rule trains (a curve fit has more)
    if match == 'code':                                         # raw scores of every candidate (with the Platt parameters in info): the report's Label-AUC (DESIGN 7)
        arrays['scores'] = S
    if match == 'code':                                         # the patience-50 sensitivity of the main match rule's ranking fits (not the match-rule runs)
        a50, i50 = patience50(x, parts)
        arrays.update(a50)
        info.update(i50)
    if task == 2 and match == 'code':
        t = time.time()
        d, dosed = x.fit_dose(parts, tuned(task, name, 'dose'), curve=curve)
        arrays.update({f'd_{k}': d[k] for k in DOSE_MEASURES}, d_dosed=dosed, dose_stopping=np.array(x.dose_history[:x.dose_rounds_run]))
        info.update(dose_seconds=round(time.time() - t, 1), dose_rounds=x.dose_rounds, dose_rounds_run=x.dose_rounds_run,
                    dose_config=tuned(task, name, 'dose'))
    if curve:                                                   # the held-out values at the recorded rounds: one incremental pass over the trees
        t = time.time()
        write_curves(curve_files(task, seed, fold, match, name)[0], [x.curve(parts, 'rank'), *([x.curve(parts, 'dose')] if task == 2 else [])])
        info.update(curve_seconds=round(time.time() - t, 1))
    info = dict(info, platt=ab, calibration_check=check, maxrss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1))
    x.s.log(f'simple t{task} s{seed}_f{fold} {name}: ' + ', '.join(f'{k} {np.nanmean(m[k]):.4f}' for k in MEASURES)
            + f'; {info["rounds"]} rounds; ' + str({k: v for k, v in info.items() if k not in ('platt', 'calibration_check', 'platt_patience50', 'calibration_check_patience50')}))
    return arrays, info


def has(info, want):
    """Does the record `info` (a json, or a model's entry in done.json) hold every key of `want` with that value?"""
    return all(info.get(k) == v for k, v in want.items())


def fresh(path, stamp, want=None):
    """An output is reused only when it exists, its stamp equals the current one (inputs, libraries, environment) and every file
    of `code` it recorded still has the recorded sha256 (provenance.same; the commit may differ: C01, P05, D28), so has every data file
    its json lists (provenance.files_changed, V06), and its json holds `want` (the configuration tuning.tsv chooses for the model
    that made it: a fit whose configuration differs is stale)."""
    return path.exists() and pv.same(pv.read(path), stamp) and not pv.files_changed(path) and has(json.loads(path.read_text()), want or {})


def fresh_split(work, stamp, task, match):
    """fresh() for a split's done.json, whose every model entry holds the configuration tuning.tsv now chooses for it."""
    path = work / 'done.json'
    return fresh(path, stamp) and all(has(i, wanted(task, m, match)) for m, i in json.loads(path.read_text())['models'].items())


def tuning_path(task):
    return out_dir(task) / 'tuning.tsv'


def choices(t, model, part='ranking', where='tuning.tsv'):
    """The configuration (a config_of dict) the tuning table t (a DataFrame of tuning.tsv) chose for the model's ranking part or, in Task 2, its
    dose regression. Stops when it holds no or more than one chosen row for the model and part, or when the row's values are not those of
    its index in TUNE_GRID."""
    r = t[(t.model == model) & (t.part == part) & t.chosen]
    if len(r) != 1:
        raise RuntimeError(f'{where}: {len(r)} chosen rows for model {model}, part {part} (one is required)')
    r = r.iloc[0]
    if (float(r.feature_fraction), int(r.min_data_in_leaf), float(r.lambda_l2)) != TUNE_GRID[int(r.config)]:
        raise RuntimeError(f'{where}: the configuration of {model} ({part}) is not configuration {int(r.config)} of TUNE_GRID')
    return config_of(int(r.config))


def tuned(task, model, part='ranking'):
    """The configuration tuning.tsv of the task chose for the model (choices). Every fit asks for it, so no fit runs without the tune stage;
    the match-rule runs read the main rule's table too. Stops when the table or its json is missing or when the table was replaced after its
    json was written (V06)."""
    path = tuning_path(task)
    if not path.exists() or not path.with_name('tuning.json').exists():
        raise RuntimeError(f'no tuning table {path}: run the tune stage first (DESIGN 6-1)')
    if pv.files_changed(path.with_name('tuning.json')):
        raise RuntimeError(f'{path} changed after the tune stage wrote it (tuning.json records its sha256)')
    return choices(pd.read_csv(path, sep='\t'), model, part, str(path))


def rule():
    """The training rule as a fit records it (keys patience, cap and objective): what a fit or a tuning history that stopped by validation must hold
    to be current."""
    return dict(patience=PATIENCE, cap=CAP, objective=OBJECTIVE)


def wanted(task, name, match='code'):
    """What the json of a fit of `name` must record to be current: the training rule (keys patience and cap: a fit made with another rule is
    stale), its ranking configuration and, for the dose regression of the Task 2 main-rule fits, its dose configuration (keys config and
    dose_config of the fit info)."""
    return dict(rule(), config=tuned(task, name), **(dict(dose_config=tuned(task, name, 'dose')) if task == 2 and match == 'code' else {}))


def select_tuning(values):
    """The index of the best of the configurations' stopping values (given in the order of TUNE_GRID): the smallest (ranking: binary log loss,
    user decision 2026-12-02; dose: L2); the earlier configuration of the fixed order when values are equal (best_round: the first stays)."""
    return best_round(values, False) - 1


def tuning_rows(task, model, part, hist):
    """The rows of tuning.tsv for one model and part. hist: {configuration index k: the stopping value of every round the run trained}.
    Per configuration: its best round (best_round) and the stopping value at it; chosen: the best value (select_tuning, over the
    configurations in grid order); at_cap: the best round is the last round trained (the run reached the cap while still improving)."""
    ks = sorted(hist)
    best = {k: best_round(hist[k], False) for k in ks}                  # both parts: lower is better
    value = {k: float(hist[k][best[k] - 1]) for k in ks}
    win = ks[select_tuning([value[k] for k in ks])]
    return [dict(task=task, model=model, part=part, config=k, **config_of(k), best_round=best[k], stopping_value=value[k],
                 chosen=k == win, at_cap=best[k] >= len(hist[k])) for k in ks]


def write_tuning(task, rows, stamp):
    """tuning.tsv of the task from the rows of tuning_rows, then tuning.json (written last: the stamp and the sha256 of the table)."""
    path = tuning_path(task)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, sep='\t', index=False, float_format='%.17g')
    path.with_name('tuning.json').write_text(json.dumps(dict(stamp=stamp, files=pv.file_hashes(path.parent, [path]))))


def run_tune(task, model, k, stamp):
    """Configuration k of TUNE_GRID for one model on CV seed 0 fold 0, main match rule: the binary ranking part (and, in Task 2, the dose
    regression) trained with the training rule (patience PATIENCE, at most CAP rounds) on the fitting groups, the stopping measure of the
    early-stopping group recorded every round trained (_work/tune/<model>_c<k>.npz: `rank`, Task 2 also `dose`, float64). No calibration or
    held-out row is touched. The sidecar json (written last, with the stamp, the rule and the sha256 of the npz) marks it done."""
    assert 0 <= k < len(TUNE_GRID) and model in models_of(task), (model, k)
    work = out_dir(task) / '_work' / 'tune'
    path = work / f'{model}_c{k}.npz'
    lock = claim(path.with_suffix('.lock'))
    if lock is None or fresh(path.with_suffix('.json'), stamp, rule()):
        return
    t = time.time()
    x = Split(task, 0, 0)
    stamp = pv.seal(stamp)
    cfg, parts = config_of(k), ALL[model]
    info = x.train_model(parts, cfg)
    arrays = dict(rank=np.array(x.es_history))
    info.update(config_index=k, config=cfg)
    if task == 2:
        t1 = time.time()
        x.train_dose(parts, cfg)
        arrays['dose'] = np.array(x.dose_history)
        info.update(dose_rounds=x.dose_rounds, dose_seconds=round(time.time() - t1, 1))
    work.mkdir(parents=True, exist_ok=True)
    save_arrays(path, arrays)
    path.with_suffix('.json').write_text(json.dumps(dict(info, stamp=stamp, files=pv.file_hashes(work, [path]))))
    x.s.log(f'simple t{task} tune {model} c{k} {cfg}: {info["rounds"]} rounds, stopping {arrays["rank"][info["rounds"] - 1]:.6f}; '
            f'{time.time() - t:.0f} s with loading')


def run_tune_select(task, stamp):
    """tuning.tsv of the task (DESIGN 6-1): for every model of the main match rule and part (ranking; Task 2 also dose) the best round and
    stopping value of every configuration of grid_indices() read from _work/tune, the chosen configuration (tuning_rows): columns task,
    model, part, config, feature_fraction, min_data_in_leaf, lambda_l2, best_round, stopping_value, chosen, at_cap. tuning.json beside it
    (written last): the stamp and the sha256 of the table. Stops when a history is missing, has another stamp or was changed."""
    load('_step3')                                                 # the same modules as every fit (the stamp lists the files loaded)
    stamp = pv.seal(stamp)
    work, rows = out_dir(task) / '_work' / 'tune', []
    for name in models_of(task):
        hist = {}
        for k in grid_indices():
            j = work / f'{name}_c{k}.json'
            if not fresh(j, stamp, rule()):
                raise RuntimeError(f'tune: {j} is missing, has another stamp, a changed file or another training rule; run the tune stage')
            hist[k] = np.load(j.with_suffix('.npz'))
        for part in ('ranking', 'dose') if task == 2 else ('ranking',):
            rows += tuning_rows(task, name, part, {k: h['rank' if part == 'ranking' else 'dose'] for k, h in hist.items()})
    write_tuning(task, rows, stamp)


def run(task, seed, fold, match, only, stamp):
    """One split. only = a model name: fit that model and keep its result in _work/<split>/fits/ (one job per model);
    otherwise every model (results kept in fits/ with the current stamp are reused) and the split's tables and done.json. A fit
    or a done.json with another stamp (or one whose recorded code files changed) is not reused: it is refitted."""
    tag = f's{seed}_f{fold}'
    work = out_dir(task, match) / '_work' / tag
    fits = work / 'fits'
    if only is not None:
        assert only in models_of(task, match), only
        lock = claim(fits / f'{only}.lock')
        if lock is None or fresh(fits / f'{only}.json', stamp, wanted(task, only, match)) or fresh_split(work, stamp, task, match):
            return
    else:
        lock = claim(work / '.lock')
        if lock is None or fresh_split(work, stamp, task, match):
            return
    t0 = time.time()
    x = Split(task, seed, fold, match)
    stamp = pv.seal(stamp)                              # step3_models and its modules are loaded now
    s, c = x.s, x.c
    s.log(f'simple t{task} {match} {tag}: parts ready, {len(x.y)} fitting rows, {len(x.es_documented) * x.ncand} early-stopping rows, '
          f'{len(x.held)} held-out formulas')
    results = {}
    for name, parts in models_of(task, match).items():
        if only is not None and name != only:
            continue
        if fresh(fits / f'{name}.json', stamp, wanted(task, name, match)):
            z = np.load(fits / f'{name}.npz')
            results[name] = ({k: z[k] for k in z.files}, json.loads((fits / f'{name}.json').read_text()))
            results[name][1].pop('stamp'), results[name][1].pop('files')
            continue
        arrays, info = results[name] = fit_one(x, task, seed, fold, match, name, parts)
        fits.mkdir(parents=True, exist_ok=True)
        save_arrays(fits / f'{name}.tmp.npz', arrays)
        os.replace(fits / f'{name}.tmp.npz', fits / f'{name}.npz')
        saved = saved_models(task, seed, fold, match, name) + curve_files(task, seed, fold, match, name)      # the files this fit wrote, nothing else
        (fits / f'{name}.json').write_text(json.dumps(dict(info, stamp=stamp, files=pv.file_hashes(fits, [fits / f'{name}.npz', *saved]))))
                                                                                        # written last: marks the model as done
    if only is not None:
        return
    ids = dict(formula=s.AF.preCd.to_numpy(str)[x.held], lineage=s.G['fam_codes'][s.fam_id[x.held]].astype(str))
    relevant = x.labels(x.held).sum(1)
    table = pd.DataFrame(dict(ids, documented=x.documented, relevant=relevant, auc_defined=((relevant > 0) & (relevant < x.ncand)).astype(int)))
    table50 = table.copy() if match == 'code' else None          # formulas_patience50.tsv.gz: the columns of formulas.tsv.gz at the patience-50 round
    fi, ci = np.nonzero(x.labels(x.held))
    cand = s.dis.disCd.to_numpy(str)[s.V[c.vocab]] if task == 1 else s.herb.medCd.to_numpy(str)[c.hv]
    pos = pd.DataFrame(dict(formula=table.formula.to_numpy()[fi], lineage=table.lineage.to_numpy()[fi], candidate=cand[ci],
                            freq_share=np.exp(x.freq)[ci]))
    dose = (pd.DataFrame(dict(ids, herbs=x.dose_n['held'], dosed_candidates=x.dosed_candidates))
            if task == 2 and match == 'code' else None)
    meta = dict(stamp=stamp, task=task, label=LABEL, seed=seed, fold=str(fold), match=match, fitting_rows=len(x.y), fitting_queries=len(x.sizes),
                early_stopping_rows=len(x.es_documented) * x.ncand, early_stopping_queries=len(x.es_documented),
                calibration_formulas=len(x.targets[CAL]), heldout=len(x.held), candidates=x.ncand, models={})
    for name, (arrays, info) in results.items():
        for k in MEASURES + CUTS:
            table[f'{k}_{name}'] = arrays[f'm_{k}']
            if table50 is not None:
                table50[f'{k}_{name}'] = arrays[f'p50_m_{k}']
        pos[f'hit_{name}'] = arrays['p_hit'].astype(int)
        pos[f'aucpos_{name}'], pos[f'rank_{name}'] = arrays['p_aucpos'], arrays['p_rank']
        if dose is not None:
            for k in DOSE_MEASURES:
                dose[f'{k}_{name}'] = arrays[f'd_{k}']
            dose['dosed'] = arrays['d_dosed']
        meta['models'][name] = info
    work.mkdir(parents=True, exist_ok=True)
    save_arrays(work / 'top10.npz', {name: arrays['top10'] for name, (arrays, _) in results.items()})
    if match == 'code':
        save_arrays(work / 'scores.npz', {name: arrays['scores'] for name, (arrays, _) in results.items()})
    gz = dict(sep='\t', index=False, compression={'method': 'gzip', 'mtime': 0})
    table.to_csv(work / 'formulas.tsv.gz', **gz)
    if table50 is not None:
        table50.to_csv(work / 'formulas_patience50.tsv.gz', **gz)
    pd.concat([pd.DataFrame(dict(model=name, part=part, round=np.arange(1, len(arrays[key]) + 1), value=arrays[key]))
               for name, (arrays, _) in results.items() for part, key in (('rank', 'stopping'), ('dose', 'dose_stopping')) if key in arrays]
              ).to_csv(work / 'stopping.tsv.gz', **gz, float_format='%.17g')
    pos.to_csv(work / 'positives.tsv.gz', **gz)
    pd.DataFrame(dict(candidate=cand, reference_formulas=x.ref_count, share=x.ref_count / x.n_ref,
                      freq_share=np.exp(x.freq))).to_csv(work / 'candidates.tsv.gz', **gz)    # as in positives.tsv.gz
    if dose is not None:
        dose[dose.dosed].drop(columns='dosed').to_csv(work / 'dose.tsv.gz', **gz)
    meta.update(blocks=describe(x), reference_formulas=x.n_ref, seconds=round(time.time() - t0),
                files=pv.file_hashes(work, [work / f for f in ('formulas.tsv.gz', 'formulas_patience50.tsv.gz', 'stopping.tsv.gz', 'positives.tsv.gz', 'candidates.tsv.gz', 'top10.npz',
                                                               'scores.npz', 'dose.tsv.gz') if (work / f).exists()]))
    (work / 'done.json').write_text(json.dumps(meta, indent=1))


def run_perm(task, fold, source, k, stamp):
    """Permutation k of the herb -> vector assignment of source on CV seed 0: refit B2 (I) or B3 + the source (H, R, C). The
    sidecar json (written last, with the stamp) marks it done; a result with another stamp is refitted."""
    path = out_dir(task) / '_work' / f's0_f{fold}' / 'perm' / f'{source}_{k:03d}.tsv.gz'
    lock = claim(path.with_suffix('.lock'))
    model = perm_model(source)[0]                       # the refit uses the configuration tuning.tsv chose for the model it refits
    if lock is None or (path.exists() and fresh(path.parent / f'{source}_{k:03d}.json', stamp, dict(rule(), config=tuned(task, model)))):
        return
    t = time.time()
    x = Split(task, 0, fold, perm=(source, k))
    stamp = pv.seal(stamp)
    S, ab, info = x.fit(ALL[model], cfg=tuned(task, model))
    m, _, _, _ = x.evaluate(S, ab)
    la, lw = sf.label_auc(S, x.labels(x.held), np.zeros(len(x.held), int), np.ones((1, 1)))     # DESIGN 7: the split's Label-AUC, every formula weight 1
    info.update(label_auc=float(la[0]), label_auc_weighted=float(lw[0]))
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(formula=x.s.AF.preCd.to_numpy(str)[x.held], **{k_: m[k_] for k_ in MEASURES})).to_csv(
        path, sep='\t', index=False, compression={'method': 'gzip', 'mtime': 0})
    (path.parent / f'{source}_{k:03d}.json').write_text(json.dumps(dict(herbs_permuted=x.perm_herbs, platt=ab, **info, stamp=stamp,
                                                                       files=pv.file_hashes(path.parent, [path]))))
    x.s.log(f'simple t{task} perm {source} {k} fold {fold}: {x.perm_herbs} herbs permuted; {info}; '
            f'{time.time() - t:.0f} s with loading')


def run_rounds(task, fold, model, rounds, stamp):
    """Boosting-round sensitivity on CV seed 0: MODEL fitted with `rounds` (100, 300 or 1000) boosting rounds, everything else as
    the main run."""
    assert rounds in ROUNDS and model in ALL, (model, rounds)
    path = out_dir(task) / '_work' / f's0_f{fold}' / 'rounds' / f'{model}_{rounds}.tsv.gz'
    lock = claim(path.with_suffix('.lock'))
    if lock is None or (path.exists() and fresh(path.parent / f'{model}_{rounds}.json', stamp, dict(config=tuned(task, model)))):
        return
    x = Split(task, 0, fold)
    stamp = pv.seal(stamp)
    S, ab, info = x.fit(ALL[model], rounds=rounds, cfg=tuned(task, model))
    m, _, _, check = x.evaluate(S, ab)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(formula=x.s.AF.preCd.to_numpy(str)[x.held], **{k: m[k] for k in MEASURES})).to_csv(
        path, sep='\t', index=False, compression={'method': 'gzip', 'mtime': 0})
    (path.parent / f'{model}_{rounds}.json').write_text(json.dumps(dict(platt=ab, calibration_check=check, **info, stamp=stamp,
                                                                       files=pv.file_hashes(path.parent, [path]))))
    x.s.log(f'simple t{task} rounds {model} {rounds} fold {fold}: ' + ', '.join(f'{k} {np.nanmean(m[k]):.4f}' for k in MEASURES)
            + f'; {info}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--task', type=int, choices=(1, 2), required=True)
    ap.add_argument('--seed', type=int, choices=(0, 1, 2), default=0)
    ap.add_argument('--fold', choices=('0', '1', '2', '3', '4', 'test'), required=True)
    ap.add_argument('--match', choices=('code', 'name'), default='code')
    ap.add_argument('--perm', help='SOURCE:a-b, e.g. R:1-11')
    ap.add_argument('--rounds', help='MODEL:N, e.g. B2+H+R+C:300')
    ap.add_argument('--model', help='fit this model of the split only (kept for the split run)')
    ap.add_argument('--tune', help='MODEL:K, e.g. B3+H+R+C:3: configuration K (0-7) of the tuning grid on CV seed 0 fold 0')
    ap.add_argument('--tune-select', action='store_true', help='tuning.tsv of the task from the stopping histories of the tune stage')
    ap.add_argument('--smoke', action='store_true', help='allow a dirty tree (the stamp then says not clean; a main run never reuses it)')
    ap.add_argument('--ipc', action='store_true', help='the IPC label level (DESIGN 6-4; Task 1, main match rule): results/simple_t1_ipc')
    a = ap.parse_args()
    fold = a.fold if a.fold == 'test' else int(a.fold)
    pv.require_builds()                       # the table, structure-mapping and fingerprint builds left their stamps and their outputs are intact (N-CP-04)
    stamp = pv.current(THREADS, smoke=a.smoke)
    if a.tune or a.tune_select:
        assert fold == 0 and a.seed == 0 and a.match == 'code'
        if a.tune:
            model, k = a.tune.rsplit(':', 1)
            run_tune(a.task, model, int(k), stamp)
        else:
            run_tune_select(a.task, stamp)
    elif a.rounds:
        model, n = a.rounds.rsplit(':', 1)
        assert fold != 'test' and a.seed == 0 and a.match == 'code'
        run_rounds(a.task, fold, model, int(n), stamp)
    elif a.perm:
        source, ks = a.perm.split(':')
        first, last = map(int, ks.split('-'))
        assert source in 'IHRC' and fold != 'test' and a.seed == 0 and a.match == 'code' and 1 <= first <= last
        for k in range(first, last + 1):
            run_perm(a.task, fold, source, k, stamp)
    else:
        run(a.task, a.seed, fold, a.match, a.model, stamp)
