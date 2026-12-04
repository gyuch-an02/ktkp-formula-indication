#!/usr/bin/env python3
"""Tables of simple_run.py (DESIGN.md sections 6-1 and 7), written to results/simple_t<T>/. Both tasks use the ten-model ladder
B1, B2, B3, B3 + every combination of H, R, C; the three-factor comparison is relative to B3.
  levels.tsv           per model and measure: CV (3 seeds x 5 folds) and test (3 seeds); the ten models; a row 'coverage' (model 'all': the
                       share of each formula's documented items that are candidates, the ceiling Recall@k at k >= the documented count). The primary measure
                       (DESIGN 7, user decision 2026-12-03; 2026-12-02 named two) first: Label-AUC (label_auc; per split, the mean over the candidates of the
                       ROC AUC of the held-out formulas' scores for that candidate, ties half; the run's value the mean over its splits;
                       label_auc_w: weighted by the candidates' positives, the sensitivity), then the secondary Deviance R2 (dev_r2 = 1 - LL(model) / LL(B1),
                       LL the lineage summary of the per-formula log loss in bits); then the per-formula measures (log loss in bits per
                       formula, AUC per formula, nDCG@10, Recall@10)
  contrasts.tsv        paired differences A - B: B2 - B1, B3 - B2, every single-group addition between the B3 models,
                       B3+H+R+C - B3; Deviance R2 contrasts are (LL(B) - LL(A)) / LL(B1)
  commonality.tsv      per feature group g: added to B3 (B3+g - B3), conditional increment with the other two groups present
                       (B3+H+R+C minus the model without g), their difference; all three added to B3, and that minus the sum
                       of the three conditional increments
  frequency_thirds.tsv B2 - B1, B3 - B2, B3+g - B3, conditional increments and B3+H+R+C - B3 per third of the evaluated positive
                       pairs by candidate frequency in the model's reference formulas (share; thirds cut at the 1/3 and 2/3
                       quantiles of the CV positive pairs pooled over seeds, applied unchanged to test): hit@10 (the documented
                       candidate is in the top 10; not Recall@10) and per-positive AUC of the documented candidate against the
                       formula's candidate negatives (ties count half); pairs, not formulas, are the units, averaged within (lineage, seed)
  calibration.tsv      per model: mean over splits of the held-out calibration slope and intercept; deciles of predicted
                       probability (pooled over splits: mean predicted probability and observed rate)
  calibration_name.tsv, calibration_seed0.tsv   the same for B1 and B2 of the match-rule 'name' runs and for CV seed 0 alone (the observed
                       models of the permutation and fixed-round tables); slope and intercept stand beside every log-loss row of every
                       table (D20, no threshold), the models behind a row in the column `models` where it has more than one
  permutation.tsv      permutation tests on CV seed 0 (I: B2 - B1; H, R, C: B3+g - B3); status: reported (all 99 permutations of
                       every fold, with the main run's stamp), 'incomplete (n of 99)' (no p) or 'not run' (DESIGN 6-1); the per-formula
                       measures and Label-AUC (its weighted variant too: the split's value, mean over the 5 folds; a permutation refit records
                       its split's value in its json); the Deviance R2 increment has the p of the log-loss row (B1 is not refitted)
  permutation_task<T>.tsv, .md   the same with the count of permutations at least as good as the observed, and the
                       non-zero ratio (whole permuted fitting matrix / observed) over folds and permutations
  permutation_nnz.tsv  per fold and permutation: non-zeros of the permuted model's fitting matrix and of the observed one
  equal_weights.tsv    Task 1: B2 - B2-equal (listed-indication column with dose shares vs equal herb weights) and B2-equal
  secondary_levels.tsv, secondary_contrasts.tsv, secondary_commonality.tsv   Task 1 only, without the herb composition: the
                       B2 + H/R/C models, their nested contrasts and B2+H+R+C - B2, B3+H+R+C - B2+H+R+C; increments over B2
  raw_levels.tsv, raw_contrasts.tsv   Task 1, the auxiliary raw-structure analysis (user decision 11-25; DESIGN 5, 6): the levels of B3, B3-raw, B3+H+R+C and
                       B3+H+R+C-raw (the -raw models have the formula-level raw columns of before 11-25, the others the candidate-specific columns only) and the
                       contrasts B3-raw - B3, B3+H+R+C-raw - B3+H+R+C, B3+H+R+C-raw - B3-raw; the same bootstrap and formulas as the main tables. No permutation, match-rule
                       or fixed-round run exists for the -raw models; tables.md states how many of their best rounds sit at the cap (chosen_rounds.tsv)
  rare_herbs.tsv, rare_herbs_u.tsv   Task 1, exploratory (DESIGN 6-2, added after results were seen): held-out formulas with
                       u(F) = 0 and u(F) > 0, u = summed dose share of the formula's herbs outside the fold's candidate-herb
                       vocabulary (recomputed here from the fold's fitting groups; equals the 'outside' column of B3's composition):
                       formulas, lineages, levels of B2, B3, B3+H+R+C, contrasts B3 - B2, B3+g - B3, B3+H+R+C - B3; quartiles of u > 0
  order_effects.tsv    Task 1 (DESIGN 6-3): per group of I, K, H, R, C and measure, the mean increment of the group over the subsets of the other
                       four of each size (size 0: B1 + g - B1; size 4: B3+H+R+C minus the model without g) and their mean, the Shapley value (general
                       dominance); from the 32 models of the subsets (MODELS, SECONDARY, ORDER), per formula, then the lineage summary; for
                       Label-AUC and Deviance R2 from the models' values per bootstrap draw
  cutoff_levels.tsv, cutoff_contrasts.tsv   nDCG and Recall at 5, 10, 20, 50 and 100 (DESIGN 7; @10 is the main cutoff; @50 and @100 the
                       sensitivity, computed here from the ranks of positives.tsv.gz; a cutoff only when every split has more candidates): the ten models,
                       and the two references (DESIGN 7): random (the expected value of a uniformly random order of the candidates) and ceiling
                       (every candidate positive first),
                       B2 - B1, B3 - B2, B3+g - B3, the conditional increments B3+H+R+C minus the model without g,
                       B3+H+R+C - B3; rare_herbs_cutoffs.tsv the same rows as rare_herbs.tsv
  ranks.tsv            the 1-based rank of the documented candidates among the candidates per model (DESIGN 7): quartiles over the
                       positive rows pooled over seeds, the number of rows, the median of 100 x rank / the split's candidate count (the
                       rank percentile) and the median over the evaluated formulas of their split's candidate count (a random order puts a
                       positive at (candidates + 1) / 2 on average)
  chosen_rounds.tsv    rounds chosen by the patience-100 rule (DESIGN 6-1: early stopping, cap 10,000; the round with the best stopping measure up to
                       the stop) per model over the splits of a run: median, min, max, the same three of the rounds the rule trained
                       (median_run, min_run, max_run), the same three of the round patience 50 would have chosen from the same history
                       (the sensitivity; not for the dose models), splits whose training ran into the cap; Task 2 also the dose models
  patience50_levels.tsv, patience50_contrasts.tsv   the sensitivity of DESIGN 6-1, built exactly like levels.tsv and contrasts.tsv (same
                       bootstrap, same formulas, the four measures) from formulas_patience50.tsv.gz (every split's measures at the
                       round patience 50 would have chosen, the same booster, Platt refitted; no second fit): models B1, B2, B3, B3+H,
                       B3+R, B3+C, B3+H+R+C; contrasts B2 - B1, B3 - B2, B3+g - B3, B3+H+R+C - B3; CV and test;
                       patience50_calibration.tsv: their held-out calibration (slope, intercept, deciles)
  fixed_vs_early.tsv   sensitivity (DESIGN 6-1): B2, B3, B3+H+R+C refitted with 100 fixed rounds on CV seed 0 (the same code, data and
                       splits; the driver's sensitivity stage) next to the main run's patience-100 fits of the same splits (arm 'patience 100'),
                       paired per formula: levels, B3 - B2, B3+H+R+C - B2, B3+H+R+C - B3, and patience 100 minus fixed; mean fit seconds
  tuning.tsv           (written by the tune stage; read here, its stamp and sha256 checked, and printed in tables.md) the LightGBM configuration of
                       every model, chosen on the early-stopping group of CV seed 0 fold 0 from the 8 configurations of the grid (DESIGN 6-1);
                       the report stops when a fit, a permutation refit or a fixed-round refit was made with another configuration
  tuning_rounds.tsv    tuning.tsv plus rounds_run (the rounds each configuration trained: the length of its stopping history in _work/tune) and at_cap
                       as chosen_rounds.tsv counts it: training reached the cap (rounds_run >= the cap, 10,000). tuning.tsv's own at_cap (best round = last round
                       trained) stays as the tune stage wrote it; the report cannot change it (its sha256 and the stamps of the fits record simple_run.py)
  figures/<name>.png and .pdf   the learning-curve figures (simple_figures.py; DESIGN 6-1) of CV seed 0 fold 0: learning_curves_t1 (the ten models of the
                       ladder), learning_curves_t1_secondary (the seven B2-based models and B2-equal), learning_curves_t1_raw (the two raw-structure models), learning_curves_t2, dose_curves_t2; drawn from
                       curves/<model>.tsv (simple_run.py writes them inside the fits; common_stamp checks their sha256), 183 mm wide, one panel per
                       model: the fitting rows, the early-stopping group and the held-out fold by boosting round, the patience-100 and patience-50 rounds
  permutation_rule.tsv DESIGN 6-1: per group, CV B3+g - B3 (I: B2 - B1) in Label-AUC and in log loss with their intervals; permutations run
                       when the Label-AUC interval lies above zero or the log-loss interval below zero (I always; user decision 2026-12-02).
                       `python simple_report.py --rule` writes it for both tasks before the
                       permutation stage and prints the groups to run ('1:IH 2:I'); the full report checks it is unchanged
  candidate_frequency.tsv   per (run, seed, fold, candidate): reference formulas documenting (T1) or using (T2) the candidate,
                       the share, and its third under the cut-offs of frequency_thirds.tsv; candidate_frequency_thirds.tsv: per run
                       and third the two cut-offs, the number of candidates (seed-fold rows and per split) and of positive pairs
  dose_levels.tsv, dose_contrasts.tsv   Task 2 dose prediction given the true herb set (Spearman, overlap)
  sensitivity.tsv      B2 - B1 with the listed-indication match rule 'name' (results/simple_t<T>_name) next to rule 'code'
  runs.tsv             per split and model: rows, columns, seconds, memory, Platt slope and intercept
  stamp.json           the provenance stamp (provenance.py) every split and fit of the four runs carries; the report stops when they
                       differ or no longer match the code files, input tables and environment they recorded (DESIGN 10);
                       report_run.json: the stamp of the report process itself (its commit, the code files it loaded)
  tables.md            the tables in Markdown (pasted into README.md)
Summaries (DESIGN 2): per-formula (or per-pair) values averaged within (lineage, seed), over seeds, then with equal lineage
weights; 95% percentile intervals from 2,000 lineage-bootstrap draws (seed 20261126) shared by all rows; Label-AUC and Deviance R2,
which are not means over formulas, are recomputed under each draw (Label-AUC with each formula weighted by its lineage's multiplicity
in the draw). This is the scheme of
outer_cv.lineage_summary, except that Recall here is the mean of the per-formula Recall@k (DESIGN 2), not pooled hits over
documented items. nDCG, Recall and log loss are averaged over the same formulas (every held-out formula, DESIGN 7); AUC only
over the formulas with a candidate positive and a candidate negative; every table row carries n_formulas and n_lineages.
Contrasts are A - B for every measure; log loss is lower-better (a negative difference is lower held-out log loss of the
calibrated scores).

    python simple_report.py            both tasks: results/simple_t1, results/simple_t2
    python simple_report.py --ipc      the IPC label level of Task 1 (DESIGN 6-4): results/simple_t1_ipc (no match-rule run there)
"""
import json
import sys
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scipy.sparse as sp

import provenance as pv
import simple_features as sf
import simple_figures
from simple_run import ALL as sr_ALL, BASE, DOSE_MEASURES, FULL, FULL2, LABEL, MEASURES, MODELS, NGROUP, ORDER, RAW_MODELS, SECONDARY, SMOKE, THREADS, choices, has, out_dir, perm_model
from simple_run import rule as training_rule

SEEDS, FOLDS, RUNS, SPLIT_KEYS, NPERM, SMOKE_PLAN = (), (), (), (), 0, False


def set_plan(smoke):
    """The splits the report covers (V04, DESIGN 10). A main run: the CV splits (seeds 0-2 x folds 0-4) and the test split (seeds 0-2),
    and 99 permutations per group. A smoke run (--smoke): the smoke split set of the driver, CV seed 0 fold 0, no test split and 2
    permutations per group, so that every stage can be run on real outputs before the main run. The match-rule runs are in both."""
    global SEEDS, FOLDS, RUNS, SPLIT_KEYS, NPERM, SMOKE_PLAN
    SMOKE_PLAN = bool(smoke)
    SEEDS = (0,) if smoke else (0, 1, 2)                              # the CV and test seeds
    FOLDS = (0,) if smoke else tuple(range(NGROUP))
    RUNS = (('cv', FOLDS),) if smoke else (('cv', FOLDS), ('test', ['test']))
    SPLIT_KEYS = (*FOLDS, *(() if smoke else ('test',)))
    NPERM = 2 if smoke else 99                                        # permutations planned per group (DESIGN 7); the driver's NPERM


set_plan(SMOKE)
TASKS = (1,) if LABEL == 'ipc' else (1, 2)  # the IPC label level (--ipc, DESIGN 6-4) is Task 1 with the main match rule: results/simple_t1_ipc
MATCHES = ('code',) if LABEL == 'ipc' else ('code', 'name')
CI = 95                                     # percent of the lineage-bootstrap interval
CUT_K = (5, 10, 20, 50, 100)                # DESIGN 7: @10 the main cutoff, @5 and @20 next to it, @50 and @100 the sensitivity (from the ranks)
cut_cols = lambda k: ('ndcg', 'recall') if k == 10 else (f'ndcg{k}', f'recall{k}')     # the nDCG@k and Recall@k columns
CUT_COL = {k: cut_cols(k) for k in CUT_K}
NAMES = dict(coverage='coverage', label_auc='Label-AUC', label_auc_w='Label-AUC (weighted)', dev_r2='Deviance R2', ndcg='nDCG@10', recall='Recall@10', auc='AUC',
             logloss='log loss (bits per formula)', spearman='Spearman', overlap='overlap',
             **{c: f'{n}@{k}' for k in CUT_K if k != 10 for c, n in zip(CUT_COL[k], ('nDCG', 'Recall'))})
CUTM = ('ndcg5', 'ndcg', 'ndcg20', 'recall5', 'recall', 'recall20')      # replaced in main() by cut_measures(): the cutoffs below every split's candidate count
REF = ('random', 'ceiling')                 # DESIGN 7: the reference rows of the cutoff tables (with_reference)
PRIMARY = ('label_auc', 'label_auc_w', 'dev_r2')   # DESIGN 7: Label-AUC the primary measure (user decision 2026-12-03), Deviance R2 secondary (both primary on 2026-12-02); label_auc_w: the weighted sensitivity
SHOWN = (*PRIMARY, 'logloss', 'auc', 'ndcg', 'recall')   # the columns of the main levels and contrasts tables, primary first
GROUPS = 'IKHRC'                            # DESIGN 6-3: the five groups of the order effects (Task 1)
ORDER_PARTS = [f'size {n}' for n in range(len(GROUPS))] + ['Shapley']   # the rows of order_effects.tsv per group: size 0 = added first, size 4 = last


def ladder(base):
    """The combinations of H, R, C over `base`: models, nested single-group contrasts, the model without g, main contrasts."""
    full = f'{base}+H+R+C'
    models = [base] + [f'{base}+' + '+'.join(g) for k in (1, 2, 3) for g in combinations('HRC', k)]
    groups = {m: frozenset(m.split('+')[1:]) for m in models}
    nested = [(a, b) for b in groups for a in groups if groups[b] < groups[a] and len(groups[a] - groups[b]) == 1] + [(full, base)]
    without = lambda g: '+'.join([base, *[x for x in 'HRC' if x != g]])
    main = [(f'{base}+{g}', base) for g in 'HRC'] + [(full, without(g)) for g in 'HRC'] + [(full, base)]
    return SimpleNamespace(base=base, full=full, models=models, nested=nested, without=without, main=main)


LAD, LAD2 = ladder(BASE), ladder('B2')
assert LAD.full == FULL and LAD2.full == FULL2 and list(MODELS) == ['B1', 'B2', *LAD.models] and list(SECONDARY) == LAD2.models[1:]
NESTED = [('B2', 'B1'), ('B3', 'B2')] + LAD.nested
MAIN = [('B2', 'B1'), ('B3', 'B2')] + LAD.main
NESTED2 = LAD2.nested + [(FULL, FULL2)]                    # Task 1 secondary: without the herb composition
RAW_LEVELS = [BASE, 'B3-raw', FULL, f'{FULL}-raw']          # the auxiliary raw-structure analysis (DESIGN 6): the -raw models next to the main models they pair with
RAW_NESTED = [('B3-raw', BASE), (f'{FULL}-raw', FULL), (f'{FULL}-raw', 'B3-raw')]
assert list(RAW_MODELS) == ['B3-raw', f'{FULL}-raw']
P50_MODELS = ['B1', 'B2', BASE, *[f'{BASE}+{g}' for g in 'HRC'], FULL]                 # the patience-50 sensitivity (DESIGN 6-1)
P50_NESTED = [('B2', 'B1'), ('B3', 'B2'), *[(f'{BASE}+{g}', BASE) for g in 'HRC'], (FULL, BASE)]
RARE = [('B3', 'B2'), *[(f'B3+{g}', 'B3') for g in 'HRC'], (FULL, 'B3')]          # rare-herb subgroup contrasts (DESIGN 6-2)
CUTC = [('B2', 'B1'), *RARE[:4], *[(FULL, LAD.without(g)) for g in 'HRC'], (FULL, 'B3')]   # at the three cutoffs


def coverage(t, run):
    """levels.tsv row of the coverage (DESIGN 7; user point 2026-12-02): per formula, its documented items that are candidates of its split /
    all its documented items (relevant / documented; the ceiling Recall@k for k >= its documented count), the share any model can rank; the
    lineage summary and bootstrap of the other measures; model 'all' (it depends on the split, not on the model)."""
    return lineage(t.assign(coverage=t.relevant / t.documented), ['coverage']).drop(columns='column').assign(measure='coverage', model='all', run=run)


def draws(n):
    """The 2,000 lineage-bootstrap draws over n lineages (seed 20261126; draws x lineages, each lineage's multiplicity), the same for every row
    of the report."""
    return np.random.default_rng(20261126).multinomial(n, np.full(n, 1 / n), size=2000).astype(float)


def lineage(per, cols, boot=True):
    """value, lo, hi of each column of per (rows: formula or pair, with lineage and seed); n_rows (formula-seed rows), n_formulas
    (distinct per.formula, when it has one) and n_lineages count what has a value in that column."""
    lin = per.groupby(['lineage', 'seed'])[cols].mean().groupby('lineage').mean()
    n = len(lin)
    W = draws(n) if boot else None
    rows = []
    for col in cols:
        v = lin[col].to_numpy()
        ok = ~np.isnan(v)
        have = per[col].notna().to_numpy()
        row = dict(column=col, value=v[ok].mean(), n_lineages=int(ok.sum()),
                   n_rows=int(have.sum()), n_formulas=int(per.formula[have].nunique()) if 'formula' in per else np.nan)
        if boot:
            row['lo'], row['hi'] = np.percentile(W[:, ok] @ v[ok] / W[:, ok].sum(1), [(100 - CI) / 2, (100 + CI) / 2])
        rows.append(row)
    return pd.DataFrame(rows)


def lineage_draws(per, cols):
    """Per column of per: the lineage summary of lineage() followed by its value under each of the 2,000 bootstrap draws (1 + 2,000 values; the
    pieces of a ratio such as Deviance R2, recomputed per draw)."""
    lin = per.groupby(['lineage', 'seed'])[cols].mean().groupby('lineage').mean()
    W, out = draws(len(lin)), {}
    for col in cols:
        v = lin[col].to_numpy()
        ok = ~np.isnan(v)
        out[col] = np.concatenate([[v[ok].mean()], W[:, ok] @ v[ok] / W[:, ok].sum(1)])
    return out


def label_auc_run(task, folds, models, t, seeds=None, boot=True):
    """Label-AUC (DESIGN 7, user decision 2026-12-02) of each model over the splits of a run (seeds, default every seed of the plan): per split,
    simple_features.label_auc on its held-out raw scores (scores.npz) and labels (positives.tsv.gz), every formula weighted by its lineage's
    multiplicity in each bootstrap draw (draws() over the lineages of t, the run's formulas table, in lineage()'s order); the run's value is the
    mean over its splits (in a draw, over the splits with a value). Returns ({model: {'label_auc': values, 'label_auc_w': values}}, {(seed, fold): {model: (label_auc, label_auc_w)}}):
    values = the point value then one per draw (boot) or the point value alone; the second dict holds each split's point values."""
    lins = np.array(sorted(t.lineage.unique()))
    M = np.vstack([np.ones(len(lins)), draws(len(lins))]) if boot else np.ones((1, len(lins)))
    vals, point = {m: [] for m in models}, {}
    for sd in (SEEDS if seeds is None else seeds):
        for k in folds:
            work = out_dir(task) / '_work' / f's{sd}_f{k}'
            F = pd.read_csv(work / 'formulas.tsv.gz', sep='\t', dtype={'formula': str, 'lineage': str}, usecols=['formula', 'lineage', 'relevant'])
            cand = pd.Index(pd.read_csv(work / 'candidates.tsv.gz', sep='\t', dtype={'candidate': str}).candidate)
            pos = pd.read_csv(work / 'positives.tsv.gz', sep='\t', dtype={'formula': str, 'candidate': str}, usecols=['formula', 'candidate'])
            fi, ci = pd.Index(F.formula).get_indexer(pos.formula), cand.get_indexer(pos.candidate)
            assert cand.is_unique and F.formula.is_unique and (fi >= 0).all() and (ci >= 0).all(), f'{work}: positives outside the formulas or candidates'
            P = np.zeros((len(F), len(cand)), bool)
            P[fi, ci] = True
            assert (P.sum(1) == F.relevant).all(), f'{work}: positives per formula != relevant'
            u, lin = np.unique(np.searchsorted(lins, F.lineage), return_inverse=True)
            assert (lins[u] == np.unique(F.lineage)).all(), f'{work}: a lineage outside the run'
            point[sd, k] = {}
            with np.load(work / 'scores.npz') as sc:
                for m in models:
                    assert sc[m].shape == P.shape, f'{work}: scores of {m} do not match the formulas and candidates'
                    a, w = sf.label_auc(sc[m], P, lin, M[:, u])
                    vals[m].append((a, w))
                    point[sd, k][m] = (a[0], w[0])
    # a split whose draw weights no candidate with both classes has no value in that draw and is left out of its mean (small lineage counts only)
    return {m: dict(label_auc=np.nanmean([a for a, _ in v], 0), label_auc_w=np.nanmean([w for _, w in v], 0)) for m, v in vals.items()}, point


def draw_rows(vals, t, run, key):
    """Rows like lineage()'s for values computed per bootstrap draw: vals {(measure, name): the point value then one per draw}; key 'model' or
    'contrast' (the column `name` goes to); the counts are those of the run's formulas (every held-out formula, DESIGN 7)."""
    q = ((100 - CI) / 2, (100 + CI) / 2)
    return pd.DataFrame([dict(value=v[0], n_lineages=t.lineage.nunique(), n_rows=len(t), n_formulas=t.formula.nunique(), lo=np.percentile(v[1:], q[0]),
                              hi=np.percentile(v[1:], q[1]), measure=k, **{key: name}, run=run) for (k, name), v in vals.items()])


def primary_values(t, la, models):
    """{(measure, model): the point value then one per draw} of the primary measures (DESIGN 7): Label-AUC and its weighted variant (la, from
    label_auc_run) and Deviance R2 = 1 - LL(model) / LL(B1), LL the lineage summary of the per-formula log loss in bits, both recomputed per draw."""
    ll = {c.split('_', 1)[1]: v for c, v in lineage_draws(t, [f'logloss_{m}' for m in dict.fromkeys(['B1', *models])]).items()}
    return {**{(k, m): la[m][k] for k in PRIMARY[:2] for m in models}, **{('dev_r2', m): 1 - ll[m] / ll['B1'] for m in models}}


def primary(t, la, run, models=MODELS, nested=NESTED):
    """The levels and contrasts rows of the primary measures (primary_values); a contrast A - B is the difference per draw (Deviance R2:
    (LL(B) - LL(A)) / LL(B1))."""
    v = primary_values(t, la, models)
    return (draw_rows(v, t, run, 'model'),
            draw_rows({(k, f'{a} - {b}'): v[k, a] - v[k, b] for k in PRIMARY for a, b in nested}, t, run, 'contrast'))


def load(task, folds, seeds=None, name='formulas', match='code', base=None):
    seeds = SEEDS if seeds is None else seeds
    paths = [(base or out_dir(task, match)) / '_work' / f's{sd}_f{k}' for sd in seeds for k in folds]
    missing = [p.name for p in paths if not (p / 'done.json').exists()]
    assert not missing, f'task {task} {match}: splits not done: {missing}'
    t = pd.concat([pd.read_csv(p / f'{name}.tsv.gz', sep='\t', dtype={'formula': str, 'lineage': str, 'candidate': str})
                   .copy().assign(seed=int(p.name[1])) for p in paths], ignore_index=True)
    if name in ('formulas', 'formulas_patience50'):
        check_formulas(t, task)
    return t


def check_formulas(t, task):
    """DESIGN 2 and 7 (D13, D15): every seed covers the same held-out formulas; nDCG, Recall and log loss are defined for every
    one of them; AUC is NaN exactly for the formulas without a candidate positive or without a candidate negative."""
    sets = t.groupby('seed').formula.apply(frozenset)
    assert sets.nunique() == 1, f'task {task}: every seed must cover the same held-out formulas'
    assert t.groupby('seed').formula.apply(lambda f: f.is_unique).all(), f'task {task}: a formula twice in one seed'
    full = [c for c in t if c.split('_')[0] in ('ndcg', 'recall', 'ndcg5', 'recall5', 'ndcg20', 'recall20', 'logloss')]
    assert not t[full].isna().any().any(), f'task {task}: nDCG, Recall and log loss must be defined for every held-out formula'
    for c in (c for c in t if c.startswith('auc_') and c != 'auc_defined'):
        assert t[c].isna().eq(t.auc_defined == 0).all(), f'task {task}: {c} is NaN exactly where auc_defined is 0'


def check_patience50(t, t50, task):
    """DESIGN 6-1: formulas_patience50 (the sensitivity) holds the very formulas of formulas.tsv.gz, in the same order, with the same
    documented / relevant / auc_defined, and the same columns: the two sets of tables differ in the round of each model only."""
    ids = ['formula', 'lineage', 'seed', 'documented', 'relevant', 'auc_defined']
    assert t50[ids].equals(t[ids]) and list(t50.columns) == list(t.columns), \
        f'task {task}: formulas_patience50 must hold the formulas and columns of formulas, in the same order'


def verify_inputs(t, pos, models):
    """The per-positive outputs (positives.tsv.gz) agree with the per-formula measures (formulas.tsv.gz): nDCG@k and Recall@k
    rebuilt from the 1-based ranks of the documented candidates with the DESIGN 7 definitions (ideal DCG and Recall denominator
    over all documented items), the number of positives per formula = relevant <= documented, AUC = mean of the per-positive AUCs."""
    n = pos.groupby(['seed', 'formula']).size()
    f = t.set_index(['seed', 'formula'])
    assert n.reindex(f.index).fillna(0).astype(int).eq(f.relevant).all(), 'positives per formula != relevant'
    assert (f.documented >= f.relevant).all(), 'documented < relevant'
    key = pos.set_index(['seed', 'formula']).index
    by = [key.get_level_values(0), key.get_level_values(1)]
    for m in models:
        for k in (5, 10, 20):
            nd, rc = CUT_COL[k]
            if f'{nd}_{m}' not in t:
                continue
            for col, want in zip((f'{nd}_{m}', f'{rc}_{m}'), at_k(f, pos, m, k)):
                assert np.allclose(f[col], want, atol=1e-9), f'{col}: formulas.tsv.gz disagrees with the ranks in positives.tsv.gz'
        auc = pd.Series(pos[f'aucpos_{m}'].to_numpy()).groupby(by).mean().reindex(f.index)
        assert np.allclose(f[f'auc_{m}'], auc, atol=1e-9, equal_nan=True), f'auc_{m}: disagrees with aucpos in positives.tsv.gz'
    return True


def at_k(f, pos, m, k):
    """nDCG@k and Recall@k of model m per formula of f (indexed by seed and formula, with `documented`) from the 1-based ranks of the
    documented candidates in pos (DESIGN 7: binary gain, discount 1 / log2(rank + 1), the ideal and the Recall denominator over every
    documented item, candidates or not)."""
    by = [pos.seed.to_numpy(), pos.formula.to_numpy()]
    rank = pos[f'rank_{m}'].to_numpy()
    ideal = np.array([(1 / np.log2(np.arange(2, min(k, d) + 2))).sum() for d in f.documented])
    gain = pd.Series(np.where(rank <= k, 1 / np.log2(rank + 1), 0.0)).groupby(by).sum().reindex(f.index).fillna(0)
    hits = pd.Series((rank <= k).astype(float)).groupby(by).sum().reindex(f.index).fillna(0)
    return gain.to_numpy() / ideal, hits.to_numpy() / f.documented.to_numpy()


def with_deep_cutoffs(t, pos, models, ks=(50, 100)):
    """t (formulas.tsv.gz of a run) with nDCG@k and Recall@k for k in ks (DESIGN 7, the sensitivity at 50 and 100), computed from the
    ranks of positives.tsv.gz by at_k, the definition verify_inputs checks against the stored @5, @10 and @20; no refit."""
    f = t.set_index(['seed', 'formula'])
    cols = {}
    for m in models:
        for k in ks:
            nd, rc = cut_cols(k)
            cols[f'{nd}_{m}'], cols[f'{rc}_{m}'] = at_k(f, pos, m, k)
    return pd.concat([t, pd.DataFrame(cols, index=t.index)], axis=1)


def candidate_counts(task, folds):
    """(seed, formula) -> the number of candidates of the formula's split (done.json)."""
    paths = [(sd, out_dir(task) / '_work' / f's{sd}_f{k}') for sd in SEEDS for k in folds]
    return pd.concat([pd.read_csv(p / 'formulas.tsv.gz', sep='\t', usecols=['formula'], dtype={'formula': str})
                      .assign(seed=sd, n=json.loads((p / 'done.json').read_text())['candidates']) for sd, p in paths]).set_index(['seed', 'formula']).n


def dcg_top(m):
    """sum of 1 / log2(r + 1) for r = 1..m, for each m of an array."""
    c = np.concatenate([[0.0], np.cumsum(1 / np.log2(np.arange(2, int(np.max(m)) + 2)))])
    return c[np.asarray(m, int)]


def with_reference(t, n, measures):
    """t plus, for the cutoff measures, the columns <measure>_random and <measure>_ceiling (DESIGN 7, the references next to the models):
    random = the expected value when the n candidates of the formula's split are in a uniformly random order (each of the `relevant`
    candidate positives at each rank with probability 1 / n), ceiling = every candidate positive first. Same definitions as at_k:
    the ideal DCG and the Recall denominator over every documented item, candidates or not."""
    f = t.set_index(['seed', 'formula'])
    N, P, D = n.reindex(f.index).to_numpy(), f.relevant.to_numpy(), f.documented.to_numpy()
    assert not np.isnan(N).any(), 'a formula without the candidate count of its split'
    cols = {}
    for k in CUT_K:
        nd, rc = cut_cols(k)
        if nd not in measures:
            continue
        ideal = dcg_top(np.minimum(k, D))
        cols[f'{nd}_random'], cols[f'{nd}_ceiling'] = P / N * dcg_top(np.minimum(k, N)) / ideal, dcg_top(np.minimum(k, P)) / ideal
        cols[f'{rc}_random'], cols[f'{rc}_ceiling'] = P * np.minimum(k, N) / N / D, np.minimum(k, P) / D
    return pd.concat([t, pd.DataFrame(cols, index=t.index)], axis=1)


def ranks(pos, n, models, run):
    """ranks.tsv rows of a run (DESIGN 7): per model, the quartiles of the rank of the documented candidates (positive rows pooled over
    seeds), the number of rows and the median over the evaluated formulas of their split's candidate count."""
    N = n.reindex(pd.MultiIndex.from_arrays([pos.seed, pos.formula])).to_numpy()          # the candidates of each positive row's split
    return pd.DataFrame([dict(model=m, q25=np.percentile(pos[f'rank_{m}'], 25), median=np.median(pos[f'rank_{m}']),
                              q75=np.percentile(pos[f'rank_{m}'], 75), median_percentile=np.median(100 * pos[f'rank_{m}'] / N), rows=len(pos),
                              candidates=float(n.median()), run=run) for m in models])


def cut_measures(candidates):
    """DESIGN 7: the cutoff columns reported, in the order nDCG then Recall by k: k of CUT_K below every split's candidate count
    (`candidates`: the counts of the report's splits; a cutoff at or above it holds every candidate)."""
    ks = [k for k in CUT_K if k < min(candidates)]
    return tuple(CUT_COL[k][0] for k in ks) + tuple(CUT_COL[k][1] for k in ks)


def subset_model(S):
    """DESIGN 6-3: the Task 1 model of a subset S of the groups I, K, H, R, C: I and K -> B3 + the others, I alone -> B2 + the others,
    no I -> B1 + K, H, R, C in that order (B1 for the empty set)."""
    S = set(S)
    if 'I' in S:
        return ('B3' if 'K' in S else 'B2') + ''.join(f'+{g}' for g in 'HRC' if g in S)
    return 'B1' + ''.join(f'+{g}' for g in 'KHRC' if g in S)


def order_parts(get, g):
    """For group g (DESIGN 6-3), with get(model) the values of a model (per formula, or per bootstrap draw): the mean increment of g over the
    subsets of the other four groups of each size (size 0: B1 + g - B1, the first; size 4: the full model minus the model without g, the last)
    and their mean, the Shapley value (general dominance; the mean over every order of the five groups of the increment at g)."""
    others = [x for x in GROUPS if x != g]
    v = lambda S: get(subset_model(S))
    size = {n: sum(v((*S, g)) - v(S) for S in combinations(others, n)) / len(list(combinations(others, n))) for n in range(len(others) + 1)}
    return {**{f'size {n}': size[n] for n in size}, 'Shapley': sum(size.values()) / len(size)}


def order_effects(t, measures, run):
    """order_effects.tsv rows of a run (DESIGN 6-3): per group, part (size 0-4, Shapley) and measure; the lineage summary of the
    per-formula values. Stops unless the five Shapley values add up to B3+H+R+C - B1 for every formula (efficiency)."""
    parts = {}
    for k in measures:
        total = 0
        for g in GROUPS:
            for part, val in order_parts(lambda m: t[f'{k}_{m}'], g).items():
                parts[f'{k}|{g}|{part}'] = val
            total = total + parts[f'{k}|{g}|Shapley']
        want = t[f'{k}_{subset_model(GROUPS)}'] - t[f'{k}_B1']
        assert np.allclose(total[want.notna()], want[want.notna()], atol=1e-9), f'{k}: the Shapley values do not add up to the full model - B1'
    per = pd.concat([t[['formula', 'lineage', 'seed']], pd.DataFrame(parts, index=t.index)], axis=1)
    return split2(lineage(per, list(parts)), ['measure', 'group', 'part']).assign(run=run)


def order_effects_draws(t, vals, run):
    """order_effects.tsv rows of the primary measures (DESIGN 6-3 and 7): the same parts from the models' values per bootstrap draw (vals
    {(measure, model): point then draws}, primary_values of the 32 subset models). Stops unless the Shapley values add up to B3+H+R+C - B1."""
    rows = {}
    for k in PRIMARY:
        total = 0
        for g in GROUPS:
            for part, val in order_parts(lambda m: vals[k, m], g).items():
                rows[k, f'{g}|{part}'] = val
            total = total + rows[k, f'{g}|Shapley']
        assert np.allclose(total, vals[k, subset_model(GROUPS)] - vals[k, 'B1'], atol=1e-9), f'{k}: the Shapley values do not add up to the full model - B1'
    d = draw_rows(rows, t, run, 'column')
    d[['group', 'part']] = d.column.str.split('|', expand=True)
    return d.drop(columns='column')


def diff(t, a, b, measures=MEASURES):
    return {f'{k}|{a} - {b}': t[f'{k}_{a}'] - t[f'{k}_{b}'] for k in measures}


def populations(lev, run):
    """Formulas and lineages behind each measure of a run: the same for nDCG, Recall and log loss, fewer for AUC (D13)."""
    return lev[lev.model == 'B1'][['measure', 'n_rows', 'n_formulas', 'n_lineages']].assign(run=run)


def split2(df, names):
    df[names] = df.column.str.split('|', expand=True)
    return df.drop(columns='column')


def levels_contrasts(t, measures, run, models=MODELS, nested=NESTED):
    lev = lineage(t, [f'{k}_{m}' for m in models for k in measures if f'{k}_{m}' in t])
    lev[['measure', 'model']] = lev.column.str.split('_', n=1, expand=True)
    con = t[['formula', 'lineage', 'seed']].assign(**{k: v for a, b in nested for k, v in diff(t, a, b, measures).items()})
    con = split2(lineage(con, [c for c in con if '|' in c]), ['measure', 'contrast'])
    return lev.drop(columns='column').assign(run=run), con.assign(run=run)


def commonality(t, measures, run, lad=LAD):
    parts, b = {}, lad.base
    for k in measures:
        cond = 0
        for g in 'HRC':
            added, c = t[f'{k}_{b}+{g}'] - t[f'{k}_{b}'], t[f'{k}_{lad.full}'] - t[f'{k}_{lad.without(g)}']
            parts.update({f'{k}|{g}|added to {b}': added, f'{k}|{g}|conditional increment, other two present': c,
                          f'{k}|{g}|added minus conditional': added - c})
            cond = cond + c
        total = t[f'{k}_{lad.full}'] - t[f'{k}_{b}']
        parts.update({f'{k}|H+R+C|added to {b}': total, f'{k}|H+R+C|added minus sum of conditional increments': total - cond})
    return split2(lineage(t[['formula', 'lineage', 'seed']].assign(**parts), list(parts)), ['measure', 'group', 'part']).assign(run=run)


def cutoffs(pos):
    """DESIGN 7: the 1/3 and 2/3 quantiles of the candidate's reference share over the CV held-out positive pairs pooled over
    seeds. A candidate absent from the references (missing share) counts as 0."""
    return np.quantile(pos.freq_share.fillna(0).to_numpy(), [1 / 3, 2 / 3])


def third_of(share, q):
    """0, 1, 2: the third of each share under the cut-offs q; a share exactly at a cut-off goes to the lower third."""
    return np.searchsorted(q, np.nan_to_num(np.asarray(share, float)), side='left')


def thirds(pos, run, q):
    """B2 - B1, B3 - B2, B3+g - B3, conditional increments and B3+H+R+C - B3 per third of the positive pairs of a run under the
    cut-offs q (those of the CV run, also for test): hit@10 (the documented candidate is in the top 10; the candidates only, so
    not Recall@10) and the AUC of the documented candidate against the formula's candidate negatives (ties count half). nDCG and log loss are per
    formula, not per pair, and are not split. Realised pairs and formulas per third are in the rows."""
    pos = pos.assign(third=third_of(pos.freq_share, q))
    rows = []
    for third, g in pos.groupby('third'):
        cols = {f'{k}|{m}': g[f'{k}_{m}'] for k in ('hit', 'aucpos') for m in ('B1', 'B2', 'B3', FULL)}
        cols.update({k: v for a, b in MAIN for k, v in diff(g, a, b, ('hit', 'aucpos')).items()})
        bounds = (0, q[0]) if third == 0 else (q[third - 1], q[third] if third < 2 else 1)
        rows.append(lineage(g[['formula', 'lineage', 'seed']].assign(**cols), list(cols)).assign(
            third=third + 1, share_from=bounds[0], share_to=bounds[1], pairs=len(g), pairs_per_seed=len(g) / g.seed.nunique()))
    thr = split2(pd.concat(rows, ignore_index=True), ['measure', 'contrast'])
    thr['measure'] = thr.measure.map(dict(hit='hit@10', aucpos='AUC'))
    return thr.assign(run=run)


def calibration(task, folds, run, match='code', seeds=None, key='calibration_check'):
    """Held-out calibration of every model in done.json (B2-equal included), DESIGN 7: slope (logistic regression of the outcome
    on the calibrated logit) and intercept (calibration-in-the-large, logit as offset) of each split, averaged over the splits
    weighted by the split's held-out candidate rows; deciles of the predicted probability summed over the splits (sum of the
    predicted probabilities, sum of the outcomes, rows) and turned into the mean predicted probability and observed rate. match: the
    listed-indication match rule of the run (the name-rule runs hold B1 and B2 only); seeds: default every seed of the run; key: the
    calibration check read from done.json (calibration_check_patience50 for the patience-50 sensitivity)."""
    metas = [json.loads((out_dir(task, match) / '_work' / f's{sd}_f{k}' / 'done.json').read_text()) for sd in (SEEDS if seeds is None else seeds) for k in folds]
    models = list(metas[0]['models'])
    assert all(list(x['models']) == models for x in metas), 'every split must hold the same models'
    rows = []
    for m in models:
        checks = [x['models'][m][key] for x in metas]
        n = np.array([c['rows'] for c in checks], float)
        dec = np.array([c['deciles'] for c in checks]).sum(0)                    # 10 x (predicted, observed, rows), over splits
        row = dict(run=run, model=m, rows=int(n.sum()), slope=float(np.average([c['slope'] for c in checks], weights=n)),
                   intercept=float(np.average([c['intercept'] for c in checks], weights=n)))
        for d in range(10):
            row[f'd{d + 1}_pred'], row[f'd{d + 1}_obs'], row[f'd{d + 1}_n'] = dec[d, 0] / dec[d, 2], dec[d, 1] / dec[d, 2], int(dec[d, 2])
        rows.append(row)
    return pd.DataFrame(rows)


def with_calibration(w, cal, key='model'):
    """Slope and intercept of the model(s) next to each log-loss row of a wide table (DESIGN 7: no threshold). key 'model': one
    model per row; key 'contrast': 'A - B' rows get 'slope A / slope B'."""
    c = cal.set_index('model')
    if key == 'model':
        return w.assign(slope=w.model.map(c.slope), intercept=w.model.map(c.intercept))
    ab = [r.split(' - ') for r in w.contrast]
    f = lambda col: [f'{c[col][a]:.3f} / {c[col][b]:.3f}' if a in c.index and b in c.index else '' for a, b in ab]
    return w.assign(slope=f('slope'), intercept=f('intercept'))


def calib_cells(cal, models):
    """Slope and intercept of `models` (calibration table: one row per model) joined with ' / ', '-' for a model it lacks."""
    c = cal.set_index('model')
    f = lambda col, fmt: ' / '.join(fmt.format(c[col][m]) if m in c.index else '-' for m in models)
    return f('slope', '{:.3f}'), f('intercept', '{:+.3f}')


def with_models(w, cal, models):
    """w with the columns models, slope and intercept: for each row the models behind it (list per row) and their calibration
    (D20: slope and intercept next to every log-loss row; no threshold)."""
    cc = [calib_cells(cal, m) for m in models]
    return w.assign(models=[' / '.join(m) for m in models], slope=[x[0] for x in cc], intercept=[x[1] for x in cc])


def commonality_models(lad, group, part):
    """The models behind a row of the commonality table: B+g and B (added), full and the model without g (conditional), the four of
    them for the difference of the two; for H+R+C the full model and B, the difference of the sum of the conditional increments adds
    the three models without one group."""
    b, full = lad.base, lad.full
    if group == 'H+R+C':
        return [full, b] if part.startswith('added to') else [full, b, *(lad.without(g) for g in 'HRC')]
    if part.startswith('added to'):
        return [f'{b}+{group}', b]
    return [full, lad.without(group)] if part.startswith('conditional') else [f'{b}+{group}', b, full, lad.without(group)]




def permutation_rule(task, con):
    """DESIGN 6-1 (user decision 2026-12-02): the groups whose permutation test is run. I (B2 - B1) always; H, R, C where the CV 95% interval
    of the increment B3+g - B3 lies entirely above zero in Label-AUC or entirely below zero in log loss (the two primary measures; Deviance R2
    has the log-loss interval scaled by LL(B1)). con: contrasts table with the CV rows of label_auc and logloss."""
    rows = []
    for g in 'IHRC':
        a, b = perm_model(g)
        r = {k: one_row(con, f'{a} - {b}', k) for k in ('label_auc', 'logloss')}
        rows.append(dict(task=task, group=g, statistic=f'{a} - {b}', label_auc=r['label_auc'].value, label_auc_lo=r['label_auc'].lo,
                         label_auc_hi=r['label_auc'].hi, logloss=r['logloss'].value, logloss_lo=r['logloss'].lo, logloss_hi=r['logloss'].hi,
                         run_permutations=bool(g == 'I' or r['label_auc'].lo > 0 or r['logloss'].hi < 0)))
    return pd.DataFrame(rows)


def one_row(con, contrast, measure):
    """The CV row of a contrast and measure; an error when it is not exactly one."""
    r = con[(con.run == 'cv') & (con.contrast == contrast) & (con.measure == measure)]
    assert len(r) == 1, f'{len(r)} CV rows for {contrast} {measure}'
    return r.iloc[0]


def rule(task):
    """The permutation rule from the CV splits alone (the driver runs it before the permutation stage); the intervals are the
    ones of the full report (the same lineages and bootstrap draws)."""
    t = load(task, FOLDS)
    pairs = list(map(perm_model, 'IHRC'))
    con = t[['formula', 'lineage', 'seed']].assign(**{k: v for a, b in pairs for k, v in diff(t, a, b, ('logloss',)).items()})
    con = split2(lineage(con, [c for c in con if '|' in c]), ['measure', 'contrast']).assign(run='cv')
    models = sorted({m for p in pairs for m in p})
    la, _ = label_auc_run(task, FOLDS, models, t)
    v = {(k, m): la[m][k] for k in ('label_auc',) for m in models}
    return permutation_rule(task, pd.concat([con, draw_rows({('label_auc', f'{a} - {b}'): v['label_auc', a] - v['label_auc', b] for a, b in pairs},
                                                             t, 'cv', 'contrast')], ignore_index=True))


def permutation(task, rule_t, common):
    """Observed: CV seed 0 of the main run. Null: the same statistic with the refitted model of each permutation k = 1..99.
    A group is reported only when it is in the rule, all 99 permutations exist in every fold and every permutation file carries
    the stamp of the main run (`common`); otherwise status is 'incomplete (n of 99)' (n = permutations complete in every fold
    with the right stamp) or 'not run', with no p. One-sided p in the direction of improvement. Label-AUC and its weighted variant
    (DESIGN 7): the mean over the 5 folds of the split values (observed: model minus reference of label_auc_run; null: the permutation
    refit's own value, from its json, minus the observed reference of the fold)."""
    rows, nnz = [], []
    t = load(task, FOLDS, (0,))
    _, la = label_auc_run(task, FOLDS, sorted({m for g in 'IHRC' for m in perm_model(g)}), t, seeds=(0,), boot=False)
    pdir = lambda k: out_dir(task) / '_work' / f's0_f{k}' / 'perm'
    tun = tuning_table(task)
    for src in 'IHRC':
        model, ref = perm_model(src)
        planned = bool(rule_t.set_index('group').run_permutations[src])
        want, valid = dict(training_rule(), config=choices(tun, model)), []                 # a refit made with another configuration than the model's choice, or with another training rule, is stale: not counted
        for k in FOLDS:
            ok = {i for i in range(1, NPERM + 1) if (pdir(k) / f'{src}_{i:03d}.tsv.gz').exists() and (pdir(k) / f'{src}_{i:03d}.json').exists()
                  and pv.same(pv.read(pdir(k) / f'{src}_{i:03d}.json'), common)
                  and not pv.files_changed(pdir(k) / f'{src}_{i:03d}.json')
                  and has(json.loads((pdir(k) / f'{src}_{i:03d}.json').read_text()), want)}
            valid.append(ok)
        n = len(set.intersection(*valid))
        status = 'not run' if not planned else 'reported' if n == NPERM else f'incomplete ({n} of {NPERM})'
        obs = lineage(t[['formula', 'lineage', 'seed']].assign(**diff(t, model, ref)), [f'{k}|{model} - {ref}' for k in MEASURES], False)
        null = {k: [] for k in MEASURES}
        if status == 'reported':
            obs_nnz = {k: json.loads((out_dir(task) / '_work' / f's0_f{k}' / 'done.json').read_text())['models'][model]['nnz']
                       for k in FOLDS}
            nnz.extend(dict(task=task, group=src, fold=k, permutation=i, herbs_permuted=m['herbs_permuted'], nnz=m['nnz'],
                            observed_nnz=obs_nnz[k], ratio=m['nnz'] / obs_nnz[k], rounds=m.get('rounds'))
                       for k in FOLDS for i in range(1, NPERM + 1)
                       for m in [json.loads((pdir(k) / f'{src}_{i:03d}.json').read_text())])
            for i in range(1, NPERM + 1):
                pm = pd.concat([pd.read_csv(pdir(k) / f'{src}_{i:03d}.tsv.gz', sep='\t', dtype={'formula': str})
                                for k in FOLDS]).set_index('formula').loc[t.formula]
                d = t[['formula', 'lineage', 'seed']].assign(**{k: pm[k].to_numpy() - t[f'{k}_{ref}'].to_numpy() for k in MEASURES})
                for k, v in zip(MEASURES, lineage(d, list(MEASURES), False).value):
                    null[k].append(v)
        r = [d['ratio'] for d in nnz if d['group'] == src]
        for i, k in enumerate(('label_auc', 'label_auc_w')):          # DESIGN 7: the split values, mean over the folds
            obs_la = np.mean([la[0, f][model][i] - la[0, f][ref][i] for f in FOLDS])
            key = ('label_auc', 'label_auc_weighted')[i]
            z = np.array([np.mean([json.loads((pdir(f) / f'{src}_{j:03d}.json').read_text())[key] - la[0, f][ref][i] for f in FOLDS])
                          for j in range(1, NPERM + 1)]) if status == 'reported' else np.array([])
            rep = status == 'reported'
            rows.append(dict(task=task, group=src, statistic=f'{model} - {ref}', measure=NAMES[k], status=status, observed=obs_la,
                             permutations=n if planned else 0, planned=NPERM,
                             nnz_ratio_mean=np.mean(r) if rep else np.nan, nnz_ratio_min=np.min(r) if rep else np.nan,
                             nnz_ratio_max=np.max(r) if rep else np.nan, null_mean=z.mean() if rep else np.nan, null_min=z.min() if rep else np.nan,
                             null_max=z.max() if rep else np.nan, p=sf.p_value(z, obs_la) if rep else np.nan, direction='permuted >= observed',
                             count=int((z >= obs_la).sum()) if rep else np.nan))
        for k, o in zip(MEASURES, obs.value):
            z, sign = np.array(null[k]), -1 if k == 'logloss' else 1
            rep = status == 'reported'
            rows.append(dict(task=task, group=src, statistic=f'{model} - {ref}', measure=NAMES[k], status=status, observed=o,
                             permutations=n if planned else 0, planned=NPERM,
                             nnz_ratio_mean=np.mean(r) if rep else np.nan, nnz_ratio_min=np.min(r) if rep else np.nan,
                             nnz_ratio_max=np.max(r) if rep else np.nan,
                             null_mean=z.mean() if rep else np.nan, null_min=z.min() if rep else np.nan,
                             null_max=z.max() if rep else np.nan, p=sf.p_value(sign * z, sign * o) if rep else np.nan,
                             direction='permuted <= observed' if sign < 0 else 'permuted >= observed',
                             count=int((sign * z >= sign * o).sum()) if rep else np.nan))
    return pd.DataFrame(rows), pd.DataFrame(nnz)


def equal_weights(t, run):
    """Task 1: B2 - B2-equal, paired per formula, and the B2-equal level."""
    d = t[['formula', 'lineage', 'seed']].assign(**diff(t, 'B2', 'B2-equal'), **{f'{k}|B2-equal': t[f'{k}_B2-equal'] for k in MEASURES})
    return split2(lineage(d, [c for c in d if '|' in c]), ['measure', 'row']).assign(run=run)


def perm_md(task, p):
    """permutation_task<T>.md: the permutation table with counts and non-zero ratios."""
    head = [f'# Task {task} permutation tests' + (', herb ranking' if task == 2 else ''), '',
            f'(CV seed 0, 5 folds, {NPERM} permutations per group; DESIGN 6-1 runs I (B2 - B1) always and H, R, C only where the '
            'CV 95% interval of B3+g - B3 lies above zero in Label-AUC or below zero in log loss. A group is reported only when all permutations of all folds '
            "exist with the main run's stamp; otherwise it shows 'incomplete (n of 99)' and no p. Every permutation refits with "
            'the same rule (patience 100).)', '',
            'Observed: the paired lineage-weighted difference of the main run (I: B2 - B1; H, R, C: B3+g - B3). Null: the same',
            'difference with the model refitted on permuted herb vectors (uniform permutation among the herbs that occur in >= 1',
            "formula of the fold's fitting groups and have a block of the group; the blocks of a group move together; R =",
            'co-occurrence + usage). Label-AUC: the mean over the 5 folds of the split values (the permuted model\'s own value minus the',
            'observed reference). The Deviance R2 increment has the p of log loss (B1 is not refitted). count = permutations at least as',
            'good as the observed (Label-AUC, nDCG@10, Recall@10, AUC: permuted >= observed; log loss, lower-better: permuted <= observed);',
            'one-sided p = (1 + count) / (1 + n). nnz ratio = non-zeros',
            'of the whole permuted fitting matrix / the observed one, over 5 folds x n permutations (permutation_nnz.tsv).'
            + (' The dose part was not permuted.' if task == 2 else ''), '',
            'slope and intercept: of the observed models A / B of the statistic (CV seed 0 held-out calibration; the permuted models\' is not recorded).', '',
            '| group | statistic | measure | observed | null mean [min, max] | count | p | nnz ratio mean [min, max] | slope | intercept |',
            '|---|---|---|---|---|---|---|---|---|---|']
    body = [f'| {r.group} | {r.statistic} | {r.measure} | {r.observed:+.6f} | {r.status} | | | | {r.slope} | {r.intercept} |' if r.status != 'reported' else
            f'| {r.group} | {r.statistic} | {r.measure} | {r.observed:+.6f} | {r.null_mean:+.6f} [{r.null_min:+.6f}, '
            f'{r.null_max:+.6f}] | {r.count:.0f} of {r.permutations} ({r.direction}) | {r.p:.2f} | {r.nnz_ratio_mean:.3f} '
            f'[{r.nnz_ratio_min:.3f}, {r.nnz_ratio_max:.3f}] | {r.slope} | {r.intercept} |' for r in p.itertuples()]
    return '\n'.join(head + body) + '\n'


def outside_u(W, hv, nH):
    """u(F) (DESIGN 6-2): the summed dose share of the herbs outside the candidate-herb vocabulary hv, one value per row of W
    (the formulas' dose shares over all nH herbs)."""
    outside = np.ones(nH, np.float32)
    outside[hv] = 0
    return np.asarray(W @ outside).ravel()


def outside_share(run, folds):
    """u(F) of every held-out formula of the Task 1 splits of a run, keyed by (seed, formula): the summed dose share of its
    herbs outside the fold's candidate-herb vocabulary (herbs of >= 5 formulas of the fitting groups, as simple_run.Split
    builds it)."""
    import simple_run as sr
    s = sr.load('simple_t1/_report_log')
    X = sp.csr_matrix(s.X, dtype=np.float32)
    X.data[:] = 1
    W = sp.csr_matrix(s.Wd, dtype=np.float32)
    idx = pd.Series(np.arange(len(s.AF)), index=s.AF.preCd.to_numpy(str))
    out = []
    for sd in SEEDS:
        for k in folds:
            fold_of = s.cv_masks(sd)
            fit = (s.spl == 'train') if k == 'test' else (fold_of >= 0) & (fold_of != k)
            fit_all = np.flatnonzero(fit)
            G = fit_all[np.isin(sr.lineage_groups(s, fit_all, sd, 3), sr.FIT)]       # the fitting groups
            hv = np.flatnonzero(np.asarray(X[G].sum(0)).ravel() >= s.MINSUP)
            work = out_dir(1) / '_work' / f's{sd}_f{k}'
            assert len(hv) == json.loads((work / 'done.json').read_text())['blocks']['R']['dimension'], (sd, k)
            f = pd.read_csv(work / 'formulas.tsv.gz', sep='\t', dtype={'formula': str}, usecols=['formula']).formula
            out.append(pd.DataFrame(dict(seed=sd, formula=f, u=outside_u(W[idx[f].to_numpy()], hv, s.nH))))
    return pd.concat(out, ignore_index=True)


def rare_herbs(t, u, run, measures=MEASURES):
    """Task 1, exploratory (DESIGN 6-2): the subgroups u = 0 and u > 0 of the held-out formulas."""
    t = t.merge(u, on=['seed', 'formula'], how='left', validate='one_to_one')
    assert t.u.notna().all()
    rows, quart = [], []
    for name, g in (('u = 0', t[t.u <= 0]), ('u > 0', t[t.u > 0])):
        cols = {f'{k}|{m}': g[f'{k}_{m}'] for m in ('B2', 'B3', FULL) for k in measures}
        cols.update({c: v for a, b in RARE for c, v in diff(g, a, b, measures).items()})
        r = split2(lineage(g[['formula', 'lineage', 'seed']].assign(**cols), list(cols)), ['measure', 'row'])
        rows.append(r.assign(subgroup=name, formula_seed_rows=len(g), formulas=g.formula.nunique(), lineages=g.lineage.nunique()))
    q = t.u[t.u > 0].quantile([0, .25, .5, .75, 1]).to_numpy()
    return (pd.concat(rows, ignore_index=True).assign(run=run),
            pd.DataFrame([dict(run=run, rows_u_positive=int((t.u > 0).sum()), rows=len(t), min=q[0], q1=q[1], median=q[2], q3=q[3],
                               max=q[4])]))


def chosen_rounds(task, folds, run, models):
    """Rounds chosen by the patience-100 rule per model over the splits of a run (CV: 3 seeds x 5 folds; test: 3 seeds): median, min, max; the same
    three of the rounds the rule trained (rounds_run: the chosen round + 100, or the cap); the same three of the round patience 50 would have chosen
    from the same stopping history (DESIGN 6-1's sensitivity; NaN for the dose models, which have none); the number of splits whose training ran
    into the cap (rounds_run is the cap: the measure may still have been improving); Task 2 also the dose models."""
    import simple_run as sr
    metas = [json.loads((out_dir(task) / '_work' / f's{sd}_f{k}' / 'done.json').read_text()) for sd in SEEDS for k in folds]
    rows = []
    for part, key, run_key in (('ranking', 'rounds', 'rounds_run'), ('dose', 'dose_rounds', 'dose_rounds_run')):
        for m in models:
            r = np.array([x['models'][m][key] for x in metas if key in x['models'][m]])
            if len(r):
                ran = np.array([x['models'][m][run_key] for x in metas if key in x['models'][m]])
                fs = np.array([x['models'][m]['fit_seconds' if part == 'ranking' else 'dose_seconds'] for x in metas])
                p50 = np.array([x['models'][m]['rounds_patience50'] for x in metas]) if part == 'ranking' else np.full(1, np.nan)
                rows.append(dict(run=run, part=part, model=m, splits=len(r), median=float(np.median(r)), min=int(r.min()),
                                 max=int(r.max()), median_run=float(np.median(ran)), min_run=int(ran.min()), max_run=int(ran.max()),
                                 median_patience50=float(np.median(p50)), min_patience50=float(p50.min()), max_patience50=float(p50.max()),
                                 at_cap=int((ran >= sr.CAP).sum()), median_seconds=float(np.median(fs))))
    return pd.DataFrame(rows)


def sr_cap():
    import simple_run as sr
    return sr.CAP


FIXED, FIXED_MODELS = 100, ('B2', BASE, FULL)               # the fixed-round sensitivity (DESIGN 6-1): rounds and models
FIXED_PAIRS = [(BASE, 'B2'), (FULL, 'B2'), (FULL, BASE)]


def fixed_vs_early(task, common):
    """DESIGN 6-1 sensitivity on CV seed 0: B2, B3, B3+H+R+C refitted with 100 fixed rounds (rounds/<model>_100 of every fold, same
    code, data and splits as the main run, stamp checked) next to the main run's patience-100 fits of the same splits, paired per
    formula. Rows: levels, B3 - B2, B3+H+R+C - B2, B3+H+R+C - B3; arms: fixed, patience 100, patience 100 minus fixed."""
    t = load(task, FOLDS, (0,))
    work = lambda k: out_dir(task) / '_work' / f's0_f{k}'
    tun = tuning_table(task)
    fixed, secs, fixed_cal = {}, {}, []
    for m in FIXED_MODELS:
        need = [work(k) / 'rounds' / f'{m}_{FIXED}.{x}' for k in FOLDS for x in ('tsv.gz', 'json')]
        missing = [str(x) for x in need if not x.exists()]
        assert not missing, f'task {task}: fixed-round refits missing: {missing[:3]}'
        metas = [json.loads((work(k) / 'rounds' / f'{m}_{FIXED}.json').read_text()) for k in FOLDS]
        for k, meta in enumerate(metas):
            pv.require_same(meta.get('stamp'), common, f'rounds/{m}_{FIXED} of fold {k}')
            pv.require_files(work(k) / 'rounds' / f'{m}_{FIXED}.json', f'rounds/{m}_{FIXED} of fold {k}')
            stale_fit(f'rounds/{m}_{FIXED} of fold {k}', meta, dict(config=choices(tun, m)))
        pm = pd.concat([pd.read_csv(work(k) / 'rounds' / f'{m}_{FIXED}.tsv.gz', sep='\t', dtype={'formula': str})
                        for k in FOLDS]).set_index('formula').loc[t.formula]
        cc = [x['calibration_check'] for x in metas]                     # D20: the refit's calibration, weighted by held-out rows
        n_ = np.array([c['rows'] for c in cc], float)
        fixed_cal.append(dict(model=m, slope=np.average([c['slope'] for c in cc], weights=n_), intercept=np.average([c['intercept'] for c in cc], weights=n_)))
        fixed.update({f'{k}_{m}': pm[k].to_numpy() for k in MEASURES})
        secs[m] = (np.mean([x['fit_seconds'] for x in metas]),
                   np.mean([json.loads((work(k) / 'done.json').read_text())['models'][m]['fit_seconds'] for k in FOLDS]))
    f = t[['formula', 'lineage', 'seed']].assign(**fixed)
    parts = {}
    for k in MEASURES:
        for m in FIXED_MODELS:
            parts.update({f'{k}|{m}|fixed {FIXED}': f[f'{k}_{m}'], f'{k}|{m}|patience 100': t[f'{k}_{m}'],
                          f'{k}|{m}|patience 100 minus fixed': t[f'{k}_{m}'] - f[f'{k}_{m}']})
        for a, b in FIXED_PAIRS:
            e, x = t[f'{k}_{a}'] - t[f'{k}_{b}'], f[f'{k}_{a}'] - f[f'{k}_{b}']
            parts.update({f'{k}|{a} - {b}|fixed {FIXED}': x, f'{k}|{a} - {b}|patience 100': e, f'{k}|{a} - {b}|patience 100 minus fixed': e - x})
    out = lineage(t[['formula', 'lineage', 'seed']].assign(**parts), list(parts))
    out[['measure', 'row', 'arm']] = out.column.str.split('|', expand=True)
    arm = out.arm.str.replace(f'fixed {FIXED}', 'fixed', regex=False)
    cal_e, cal_f = calibration(task, FOLDS, 'cv', seeds=(0,)), pd.DataFrame(fixed_cal)       # CV seed 0, as the table
    sc = [calib_cells(cal_f if a.startswith('fixed') else cal_e, r.split(' - ')) if not a.startswith('patience 100 minus') else ('', '')
          for r, a in zip(out.row, out.arm)]
    out['slope'], out['intercept'] = [x[0] for x in sc], [x[1] for x in sc]
    out['fit_seconds'] = [secs[r][0 if a.startswith('fixed') else 1] if r in secs and not a.startswith('patience 100 minus') else np.nan
                          for r, a in zip(out.row, out.arm)]
    return out.drop(columns='column').assign(arm=arm)


FIGURES = {1: (('learning_curves_t1', list(MODELS), 'rank'), ('learning_curves_t1_secondary', [*SECONDARY, 'B2-equal'], 'rank'),
               ('learning_curves_t1_raw', list(RAW_MODELS), 'rank')),
           2: (('learning_curves_t2', list(MODELS), 'rank'), ('dose_curves_t2', list(MODELS), 'dose'))}       # name, models, part (DESIGN 6-1)


def figures(task):
    """The learning-curve figures of the task (simple_figures.draw) from the curve files of the main match rule's CV seed 0 fold 0 fits and the
    rounds their done.json records; written under <task folder>/figures/ as png and pdf. The fits' json lists the sha256 of each curve file and
    common_stamp has checked it. Stops when a curve file is missing."""
    work = out_dir(task) / '_work' / 's0_f0'
    info = json.loads((work / 'done.json').read_text())['models']
    missing = [m for _, models, _ in FIGURES[task] for m in models if not (work / 'curves' / f'{m}.tsv').exists()]
    assert not missing, f'task {task}: learning curves missing: {missing[:3]} (the fits of CV seed 0 fold 0 write them; DESIGN 6-1)'
    curves = {m: pd.read_csv(work / 'curves' / f'{m}.tsv', sep='\t') for m in info}
    for name, models, part in FIGURES[task]:
        rounds = {m: (info[m]['rounds'], info[m]['rounds_patience50']) if part == 'rank' else (info[m]['dose_rounds'], None) for m in models}
        simple_figures.plt.close(simple_figures.draw(name, models, curves, rounds, part, out_dir(task) / 'figures'))


def candidate_frequency(task, pos_by_run):
    """Per (seed, fold, candidate): reference formulas documenting (Task 1) or using (Task 2) the candidate, the share, and its
    third under the CV cut-offs of the frequency-thirds table (also for test); and per run and third the cut-offs and counts."""
    rows, summ = [], []
    q = cutoffs(pos_by_run['cv'])
    for run, folds in RUNS:
        share = pos_by_run[run].freq_share.fillna(0).to_numpy()
        for sd in SEEDS:
            for k in folds:
                c = pd.read_csv(out_dir(task) / '_work' / f's{sd}_f{k}' / 'candidates.tsv.gz', sep='\t', dtype={'candidate': str})
                c['third'] = third_of(c.freq_share, q) + 1
                rows.append(c.assign(run=run, seed=sd, fold=str(k)))
        c = pd.concat([r for r in rows if r.run.iloc[0] == run])
        pth = third_of(share, q) + 1
        for third in (1, 2, 3):
            summ.append(dict(run=run, third=third, cut_1=q[0], cut_2=q[1], share_from=0 if third == 1 else q[third - 2],
                             share_to=q[third - 1] if third < 3 else 1, candidate_split_rows=int((c.third == third).sum()),
                             candidates_per_split=float((c.third == third).sum() / c[['seed', 'fold']].drop_duplicates().shape[0]),
                             positive_pairs=int((pth == third).sum()),
                             positive_pairs_per_seed=float((pth == third).sum() / pos_by_run[run].seed.nunique())))
    cols = ['run', 'seed', 'fold', 'candidate', 'reference_formulas', 'share', 'freq_share', 'third']
    return pd.concat(rows, ignore_index=True)[cols], pd.DataFrame(summ)


def sensitivity(task):
    rows = []
    for run, folds in RUNS:
        for match in ('code', 'name'):
            t = load(task, folds, match=match)
            r = split2(lineage(t[['formula', 'lineage', 'seed']].assign(**diff(t, 'B2', 'B1')), [f'{k}|B2 - B1' for k in MEASURES]),
                       ['measure', 'contrast'])
            rows.append(r.assign(run=run, match=match))
    return pd.concat(rows, ignore_index=True)


def md(df, cols, fmt='{:+.4f}'):
    out = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.iterrows():
        out.append('| ' + ' | '.join(fmt.format(r[c]) if isinstance(r[c], float) else str(r[c]) for c in cols) + ' |')
    return '\n'.join(out)


def write_table(df, path):
    """A report table as tsv with 10 significant digits: a reader that rounds a value again (simple_summary.py) gets what tables.md
    shows, which rounds the full value once (audit N1: with 6 decimals 0.02335045 became 0.023350 and then 0.0233, tables.md 0.0234)."""
    df.to_csv(path, sep='\t', index=False, float_format='%.10g')


def cells(df, fmt):
    """'value [lo, hi]'; log loss with six decimals."""
    out = []
    for r in df.itertuples():
        f = fmt.replace('.4f', '.6f') if getattr(r, 'measure', '') == 'logloss' else fmt
        out.append(f'{f.format(r.value)} [{f.format(r.lo)}, {f.format(r.hi)}]')
    return df.assign(cell=out)


def wide(df, index, measures):
    w = df.pivot_table(index=index, columns='measure', values='cell', aggfunc='first')
    return w[[k for k in measures if k in w]].reset_index().rename(columns=NAMES)


def tuning_table(task):
    """tuning.tsv of the task as the tune stage wrote it (DESIGN 6-1); stops when it or its json is missing or when the table was replaced
    after its json was written (V06)."""
    path = out_dir(task) / 'tuning.tsv'
    assert path.exists() and path.with_name('tuning.json').exists(), f'task {task}: the tuning table is missing: {path} (the driver\'s tune stage writes it; DESIGN 6-1)'
    pv.require_files(path.with_name('tuning.json'), f'the tuning table of task {task}')
    return pd.read_csv(path, sep='\t')


def tuning_rounds(task, tun):
    """tun (tuning.tsv) with rounds_run, the rounds each configuration trained (the length of its stopping history _work/tune/<model>_c<k>.npz, whose sha256
    its json records), and at_cap as chosen_rounds.tsv counts it: training reached the cap (rounds_run >= the cap). The column the tune stage wrote (the best round
    is the last round trained) misses a run that trained to the cap with its best round earlier (Task 2 B3, configuration 5: best round 969, 1,000 trained); it
    stays in tuning.tsv, which this report only reads."""
    work, ran = out_dir(task) / '_work' / 'tune', []
    for r in tun.itertuples():
        j = work / f'{r.model}_c{r.config}.json'
        pv.require_files(j, f'the tuning history of {r.model} c{r.config}, task {task}')
        with np.load(j.with_suffix('.npz')) as h:
            ran.append(len(h['rank' if r.part == 'ranking' else 'dose']))
    ran = np.array(ran)
    assert (ran >= tun.best_round.to_numpy()).all(), f'task {task}: a best round of tuning.tsv lies beyond the rounds its history trained'
    return tun.assign(rounds_run=ran, at_cap=ran >= sr_cap())


def want_of(tun, task, model, match='code'):
    """What a fit of `model` must record: the training rule (patience, cap), its ranking choice of tuning.tsv and, for the Task 2 main-rule fits, its
    dose choice (simple_run.wanted on the report's table)."""
    return dict(training_rule(), config=choices(tun, model), **(dict(dose_config=choices(tun, model, 'dose')) if task == 2 and match == 'code' else {}))


def stale_fit(what, info, want):
    """Stop when the record of a fit does not hold the training rule of the code and the configuration tuning.tsv chooses for its model: the fit is stale."""
    if not has(info, want):
        raise RuntimeError(f'{what}: fitted with rule patience {info.get("patience")} cap {info.get("cap")} and configuration {info.get("config")} (dose {info.get("dose_config")}), the code and tuning.tsv want {want}: the fit is stale')


def tuning_md(tun):
    """The tuning table of tables.md (DESIGN 6-1): every configuration of every model and part with its best round and stopping value, the
    chosen one marked, and how many best rounds are at the cap."""
    d = tun.assign(configuration=[f'{r.feature_fraction:g} / {r.min_data_in_leaf} / {r.lambda_l2:g}' for r in tun.itertuples()],
                   chosen=tun.chosen.map({True: 'chosen', False: ''}), at_cap=tun.at_cap.map({True: 'cap', False: ''}))
    ch = tun[tun.chosen]
    return ['### Tuning: LightGBM configuration per model (DESIGN 6-1; CV seed 0 fold 0, main match rule)', '',
            f'Every model is fitted once per configuration of the grid with the training rule (early stopping with patience 100, at most {sr_cap():,} rounds; kept at the best round of the early-stopping group); '
            'the configuration with the lowest stopping value at its best round is chosen (ties: the earlier configuration of the grid) and every fit of the model '
            'uses it. configuration: feature_fraction / min_data_in_leaf / lambda_l2 (the first row of a model is the library default). stopping_value: the '
            'binary log loss (nats per row, LightGBM\'s binary_logloss) over every candidate of the early-stopping formulas (part ranking; user decision 2026-12-02) '
            'or the L2 of the early-stopping dose rows (part dose) at the best round, lower is better; '
            f'rounds_run: the rounds the run trained (the best round + patience 100, or the cap); cap: the run trained to the cap of {sr_cap():,} rounds (rounds_run >= the cap, as at_cap of chosen_rounds.tsv; '
            f'its best round may be earlier; tuning_rounds.tsv). {int(ch.at_cap.sum())} of the {len(ch)} chosen configurations and {int(tun.at_cap.sum())} of the '
            f'{len(tun)} configurations trained to the cap.', '',
            md(d, ['model', 'part', 'config', 'configuration', 'best_round', 'rounds_run', 'stopping_value', 'chosen', 'at_cap'], '{:.6f}'), '']


def common_stamp():
    """DESIGN 10 (D28): the stamp of every split of the report's four runs (code and match-rule runs, both tasks) and of the fit
    file of every model in it (_work/s<S>_f<K>/fits/<model>.json) must be identical (apart from time, host and commit), and
    what it recorded (hashes of the code files the fits loaded, of the input tables, the libraries, the environment) must equal
    the files and environment now: a later commit that leaves those files alone does not invalidate the fits. Returns the common
    stamp. A missing stamp, a missing fit file, a difference or a stale record stops the report. The tuning table (tuning.json) carries the
    same stamp, and every fit (done.json entry and fit json) records the configuration tuning.tsv chooses for its model (stale_fit)."""
    found, tun = {}, {task: tuning_table(task) for task in TASKS}
    for task in TASKS:
        found[f'tuning.json of task {task}'] = pv.read(out_dir(task) / 'tuning.json')
        for match in MATCHES:
            for sd in SEEDS:
                for k in SPLIT_KEYS:
                    work = out_dir(task, match) / '_work' / f's{sd}_f{k}'
                    assert (work / 'done.json').exists(), f'splits not done: {work / "done.json"}'
                    found[str(work / 'done.json')] = pv.read(work / 'done.json')
                    pv.require_files(work / 'done.json', 'the splits of the report')
                    for m, info in json.loads((work / 'done.json').read_text())['models'].items():
                        want = want_of(tun[task], task, m, match)
                        stale_fit(f'{work / "done.json"} model {m}', info, want)
                        assert (work / 'fits' / f'{m}.json').exists(), f'no fit file for {m}: {work / "fits" / f"{m}.json"}'
                        found[str(work / 'fits' / f'{m}.json')] = pv.read(work / 'fits' / f'{m}.json')
                        pv.require_files(work / 'fits' / f'{m}.json', 'the fits of the report')
                        stale_fit(f'{work / "fits" / f"{m}.json"}', json.loads((work / 'fits' / f'{m}.json').read_text()), want)
    return pv.require_accepted(found, 'the splits and fits of the report', threads=THREADS, allow_dirty=SMOKE)


def write_stamps(common):
    """stamp.json beside the tables of each task (the common stamp of the fits) and, in report_run.json, the stamp of the report
    process itself: the commit it ran at and the sha256 of every repository file it loaded (simple_report.py among them)."""
    own = pv.current(THREADS, inputs=(), smoke=SMOKE)                 # a main run refuses a dirty tree (N-CP-03)
    run = dict(report_git_commit=own['git_commit'], report_git_clean=own['git_clean'], report_stamp=own)
    for task in TASKS:
        pv.write(out_dir(task) / 'stamp.json', common)
        (out_dir(task) / 'report_run.json').write_text(json.dumps(run, indent=1))


def main():
    global CUTM
    common = common_stamp()
    for task in TASKS:
        out = out_dir(task)
        res, pos_by_run = {}, {}
        CUTM = cut_measures([json.loads((out / '_work' / f's{sd}_f{k}' / 'done.json').read_text())['candidates'] for sd in SEEDS for k in SPLIT_KEYS])
        for run, folds in RUNS:
            t = load(task, folds)
            pos_by_run[run] = load(task, folds, name='positives')
            ranked = [m for m in sr_ALL if f'rank_{m}' in pos_by_run[run]]
            verify_inputs(t, pos_by_run[run], ranked)
            ncand = candidate_counts(task, folds)
            tc = with_reference(with_deep_cutoffs(t, pos_by_run[run], ranked), ncand, CUTM)     # plus @50, @100 and the references (DESIGN 7): the cutoff tables only
            res.setdefault('ranks', []).append(ranks(pos_by_run[run], ncand, list(MODELS), run))
            la, _ = label_auc_run(task, folds, [m for m in sr_ALL if f'logloss_{m}' in t], t)        # DESIGN 7: Label-AUC of every model, per draw
            lev, con = levels_contrasts(t, MEASURES, run)
            plev, pcon = primary(t, la, run)
            lev, con = pd.concat([coverage(t, run), plev, lev], ignore_index=True), pd.concat([pcon, con], ignore_index=True)
            res.setdefault('populations', []).append(populations(lev, run))
            res.setdefault('levels', []).append(lev)
            res.setdefault('contrasts', []).append(con)
            res.setdefault('commonality', []).append(commonality(t, MEASURES, run))
            t50 = load(task, folds, name='formulas_patience50')
            ids = ['formula', 'lineage', 'seed', 'documented', 'relevant', 'auc_defined']
            check_patience50(t, t50, task)
            lev50, con50 = levels_contrasts(t50, MEASURES, run, P50_MODELS, P50_NESTED)
            res.setdefault('patience50_levels', []).append(lev50)
            res.setdefault('patience50_contrasts', []).append(con50)
            cal50 = calibration(task, folds, run, key='calibration_check_patience50')
            res.setdefault('patience50_calibration', []).append(cal50[cal50.model.isin(P50_MODELS)].reset_index(drop=True))
            lev, con = levels_contrasts(tc, CUTM, run, [*MODELS, *REF], CUTC)
            res.setdefault('cutoff_levels', []).append(lev)
            res.setdefault('cutoff_contrasts', []).append(con)
            res.setdefault('frequency_thirds', []).append(thirds(pos_by_run[run], run, cutoffs(pos_by_run['cv'])))
            res.setdefault('chosen_rounds', []).append(chosen_rounds(task, folds, run, list(MODELS) + (
                list(SECONDARY) + list(ORDER) + ['B2-equal', *RAW_MODELS] if task == 1 else [])))
            res.setdefault('calibration', []).append(calibration(task, folds, run))
            if 'name' in MATCHES:
                res.setdefault('calibration_name', []).append(calibration(task, folds, run, 'name'))      # B1 and B2 of the name-rule runs (D20)
            if task == 1:
                subsets = [subset_model(S) for n in range(len(GROUPS) + 1) for S in combinations(GROUPS, n)]
                res.setdefault('order_effects', []).append(pd.concat([order_effects_draws(t, primary_values(t, la, subsets), run),
                                                                      order_effects(t, MEASURES, run)], ignore_index=True))
                res.setdefault('equal_weights', []).append(equal_weights(t, run))
                u = outside_share(run, folds)
                rh, rq = rare_herbs(t, u, run)
                res.setdefault('rare_herbs', []).append(rh)
                res.setdefault('rare_herbs_u', []).append(rq)
                res.setdefault('rare_herbs_cutoffs', []).append(rare_herbs(tc, u, run, CUTM)[0])
                lev, con = levels_contrasts(t, MEASURES, run, list(SECONDARY), NESTED2)
                res.setdefault('secondary_levels', []).append(lev)
                res.setdefault('secondary_contrasts', []).append(con)
                res.setdefault('secondary_commonality', []).append(commonality(t, MEASURES, run, LAD2))
                lev, con = levels_contrasts(t, MEASURES, run, RAW_LEVELS, RAW_NESTED)
                res.setdefault('raw_levels', []).append(lev)
                res.setdefault('raw_contrasts', []).append(con)
            if task == 2:
                lev, con = levels_contrasts(load(task, folds, name='dose'), DOSE_MEASURES, run)
                res.setdefault('dose_levels', []).append(lev)
                res.setdefault('dose_contrasts', []).append(con)
                res.setdefault('dose_populations', []).append(populations(lev, run))
        res = {k: pd.concat(v, ignore_index=True) for k, v in res.items()}
        if 'name' in MATCHES:
            res['sensitivity'] = sensitivity(task)
        res['calibration_seed0'] = calibration(task, FOLDS, 'cv', seeds=(0,))          # the observed models of the permutation table (CV seed 0)
        C = res['contrasts']
        res['permutation_rule'] = permutation_rule(task, C)
        old = out / 'permutation_rule.tsv'                    # written by --rule before the permutation stage
        if old.exists():
            pv.require_same(pv.read(out / 'permutation_rule.stamp.json'), common, f'permutation_rule.tsv of task {task}')
            assert pd.read_csv(old, sep='\t').run_permutations.tolist() == res['permutation_rule'].run_permutations.tolist(), \
                'the permutations were run for other groups than the rule now selects'
        res['permutation'], res['permutation_nnz'] = permutation(task, res['permutation_rule'], common)
        sc = [calib_cells(res['calibration_seed0'], st.split(' - ')) for st in res['permutation'].statistic]       # D20: of the observed models
        res['permutation']['slope'], res['permutation']['intercept'] = [x[0] for x in sc], [x[1] for x in sc]
        res['fixed_vs_early'] = fixed_vs_early(task, common)
        res['tuning_rounds'] = tuning_rounds(task, tuning_table(task))
        res['candidate_frequency'], res['candidate_frequency_thirds'] = candidate_frequency(task, pos_by_run)
        for name, df in res.items():
            write_table(df, out / f'{name}.tsv')
        pt = res['permutation'][['group', 'statistic', 'measure', 'status', 'direction', 'observed', 'null_mean', 'null_min', 'null_max',
                                 'permutations', 'count', 'p', 'nnz_ratio_mean', 'nnz_ratio_min', 'nnz_ratio_max', 'slope', 'intercept']]
        write_table(pt, out / f'permutation_task{task}.tsv')
        (out / f'permutation_task{task}.md').write_text(perm_md(task, pt))
        runs = []
        for d in sorted((out / '_work').glob('s*_f*/done.json')):
            meta = json.loads(d.read_text())
            for m, info in meta['models'].items():
                runs.append(dict(split=d.parent.name, model=m, fitting_rows=meta['fitting_rows'], heldout=meta['heldout'],
                                 candidates=meta['candidates'], **{k: v for k, v in info.items() if k not in ('platt', 'calibration_check', 'platt_patience50', 'calibration_check_patience50')},
                                 platt_slope=info['platt'][0], platt_intercept=info['platt'][1], split_seconds=meta['seconds']))
        pd.DataFrame(runs).to_csv(out / 'runs.tsv', sep='\t', index=False)

        text = ['**Smoke run: CV seed 0 fold 0 only, no test split, 2 permutations per group; not a result of the study.**', ''] if SMOKE_PLAN else []
        if LABEL == 'ipc':
            text += ['**IPC label level (DESIGN 6-4): every indication is read as the IPC A61P classes of its disease record; candidates, labels, '
                     'the listed-indication column and the centroids are classes. No match-rule run and no SHAP at this level.**', '']
        for run, _ in RUNS:
            sel = lambda k: res[k][res[k].run == run]
            L = cells(sel('levels'), '{:.4f}')
            cal = sel('calibration')
            text += [f'### Levels, {run}', '',
                     'Primary measure (DESIGN 7, user decision 2026-12-03): Label-AUC (per split, the mean over the candidates of the ROC AUC of the '
                     'held-out formulas\' scores for that candidate, ties half; mean over the splits; B1 scores every formula alike, so its Label-AUC is 0.5) '
                     'with its variant weighted by the candidates\' positives; secondary: Deviance R2 = 1 - LL(model) / LL(B1) (LL: log loss in bits per formula, '
                     'lineage-weighted); both recomputed under every bootstrap draw. Then the per-formula measures. slope and intercept: held-out calibration '
                     'of the model (DESIGN 7; 1 and 0 are perfect). Coverage (every model): the share of the documented items that are candidates of the '
                     f'split, {L[L.measure == "coverage"].cell.iloc[0]}; the primary measures are computed among the candidates only.', '',
                     md(with_calibration(wide(L, 'model', SHOWN).set_index('model').loc[list(MODELS)].reset_index(), cal),
                        ['model', *[NAMES[k] for k in SHOWN], 'slope', 'intercept'], '{:.3f}'), '']
            pop = sel('populations').assign(measure=lambda d: d.measure.map(NAMES))
            text += [f'### Formulas and lineages behind each measure, {run}', '',
                     'nDCG, Recall and log loss are averaged over every evaluated formula; AUC only over the formulas with a '
                     'candidate positive and a candidate negative (DESIGN 7); n_rows counts formula-seed rows.', '', md(pop, ['measure', 'n_rows', 'n_formulas', 'n_lineages']), '']
            C = cells(sel('contrasts'), '{:+.4f}')
            w = wide(C, 'contrast', SHOWN).set_index('contrast').loc[[f'{a} - {b}' for a, b in NESTED]].reset_index()
            text += [f'### Nested contrasts (A - B), {run}', '', 'Deviance R2: (LL(B) - LL(A)) / LL(B1). slope and intercept: of A / of B.', '',
                     md(with_calibration(w, cal, 'contrast'), ['contrast', *[NAMES[k] for k in SHOWN], 'slope', 'intercept']), '']
            L50, C50, cal50 = cells(sel('patience50_levels'), '{:.4f}'), cells(sel('patience50_contrasts'), '{:+.4f}'), sel('patience50_calibration')
            text += [f'### Patience-50 sensitivity: levels, {run}', '',
                     'The round patience 50 would have chosen from the same stopping history (DESIGN 6-1), the first k trees of the same booster, Platt '
                     'refitted on their calibration-group scores; no second fit. slope and intercept: held-out calibration of the model at that round.', '',
                     md(with_calibration(wide(L50, 'model', MEASURES).set_index('model').loc[P50_MODELS].reset_index(), cal50),
                        ['model', *[NAMES[k] for k in MEASURES], 'slope', 'intercept'], '{:.3f}'), '',
                     f'### Patience-50 sensitivity: nested contrasts (A - B), {run}', '', 'slope and intercept: of A / of B at that round.', '',
                     md(with_calibration(wide(C50, 'contrast', MEASURES).set_index('contrast').loc[[f'{a} - {b}' for a, b in P50_NESTED]].reset_index(),
                                         cal50, 'contrast'), ['contrast', *[NAMES[k] for k in MEASURES], 'slope', 'intercept']), '']
            M = wide(cells(sel('commonality'), '{:+.4f}'), ['group', 'part'], MEASURES)
            text += [f'### Feature groups added to B3 and conditional increments, {run}', '',
                     'models: the models behind a row, in the order of slope and intercept (held-out calibration; DESIGN 7).', '',
                     md(with_models(M, cal, [commonality_models(LAD, g, q) for g, q in zip(M.group, M.part)]),
                        ['group', 'part', *[NAMES[k] for k in MEASURES], 'models', 'slope', 'intercept']), '']
            CL, CC = cells(sel('cutoff_levels'), '{:.4f}'), cells(sel('cutoff_contrasts'), '{:+.4f}')
            text += [f'### nDCG and Recall by cutoff: levels, {run}', '',
                     'DESIGN 7: @10 is the main cutoff; @50 and @100 are the sensitivity, computed from the saved ranks of the documented candidates '
                     '(no refit); a cutoff is reported only when every split has more candidates. random: the expected value of a uniformly random '
                     'order of the candidates; ceiling: every candidate positive first (the documented indications outside the candidates stay '
                     'in the ideal DCG and the Recall denominator); AUC is 0.5 and 1 for the two.', '',
                     md(wide(CL, 'model', CUTM).set_index('model').loc[[*MODELS, *REF]].reset_index(), ['model', *[NAMES[k] for k in CUTM]]), '',
                     f'### Rank of the documented candidates, {run}', '',
                     'Rank (1 = first) of each documented indication that is a candidate, over the positive rows of all seeds; candidates: the '
                     'median over the evaluated formulas of their split\'s candidate count (a random order puts a positive at (candidates + 1) / 2 on average); '
                     'median_percentile: the median of 100 x rank / the split\'s candidate count (a random order: about 50).', '',
                     md(sel('ranks'), ['model', 'q25', 'median', 'q75', 'median_percentile', 'rows', 'candidates'], '{:.0f}'), '',
                     f'### nDCG and Recall by cutoff: contrasts (A - B), {run}', '',
                     md(wide(CC, 'contrast', CUTM).set_index('contrast').loc[[f'{a} - {b}' for a, b in CUTC]].reset_index(),
                        ['contrast', *[NAMES[k] for k in CUTM]]), '']
            T = cells(sel('frequency_thirds')[sel('frequency_thirds').contrast.str.contains(' - ')], '{:+.4f}')
            w = T.pivot_table(index=['contrast', 'measure'], columns='third', values='cell', aggfunc='first').reset_index()
            w.columns = ['contrast', 'measure', *[f'third {c}' for c in w.columns[2:]]]
            b = sel('frequency_thirds').drop_duplicates('third')
            text += [f'### Candidate-frequency thirds, {run}', '',
                     'Thirds of the positive pairs by the candidate\'s share of reference formulas; cut-offs from the CV pairs of all seeds, '
                     'applied unchanged to test, a pair at a cut-off in the lower third. Share range (pairs per seed): ' + '; '.join(
                         f'{r.third}: {r.share_from:.4f}-{r.share_to:.4f} ({r.pairs_per_seed:.0f})' for r in b.itertuples()) +
                     '. hit@10: the documented candidate is in the top 10 (candidates only, not Recall@10); AUC: of the documented '
                     'candidate against the formula\'s candidate negatives (ties count half). nDCG and log loss are per formula and not split.', '',
                     md(w, list(w.columns)), '']
            if task == 1:
                OM = [*PRIMARY, *(k for k in MEASURES if k != 'logloss')]    # log loss in order_effects.tsv (its rows mix all 32 models' calibration)
                O = wide(cells(sel('order_effects'), '{:+.4f}'), ['group', 'part'], OM)
                O = O.assign(o=lambda d: d.group.map(GROUPS.index) * 10 + d.part.map(ORDER_PARTS.index)).sort_values('o')
                text += [f'### Order of the groups I, K, H, R, C (DESIGN 6-3): increments by the size of the subset they are added to, {run}', '',
                         'size n: the mean increment of the group over the subsets of n of the other four groups (size 0: B1 + g - B1, added first; size 4: '
                         'B3+H+R+C minus the model without g, added last); Shapley: the mean of the five, i.e. the increment averaged over every order of the '
                         'five groups. The five Shapley values add up to B3+H+R+C - B1. Shared information is split among the groups '
                         'that hold it; not a causal or unique share. Label-AUC and Deviance R2: from the models\' values under every bootstrap draw. '
                         'Log loss: order_effects.tsv.', '',
                         md(O, ['group', 'part', *[NAMES[k] for k in OM]]), '']
            if task == 1:
                E = cells(sel('equal_weights'), '{:+.4f}')
                text += [f'### B2 - B2-equal (listed-indication column: dose shares vs equal herb weights), {run}', '',
                         md(with_models(wide(E, 'row', MEASURES).set_index('row').loc[['B2 - B2-equal', 'B2-equal']].reset_index(), cal,
                                        [r.split(' - ') for r in ['B2 - B2-equal', 'B2-equal']]),
                            ['row', *[NAMES[k] for k in MEASURES], 'models', 'slope', 'intercept']), '']
            if task == 1:
                SL, SC = cells(sel('secondary_levels'), '{:.4f}'), cells(sel('secondary_contrasts'), '{:+.4f}')
                SM = cells(sel('secondary_commonality'), '{:+.4f}')
                text += [f'### Secondary, without the herb composition (B2 + H, R, C): levels, {run}', '',
                         md(with_calibration(wide(SL, 'model', MEASURES).set_index('model').loc[list(SECONDARY)].reset_index(), cal),
                            ['model', *[NAMES[k] for k in MEASURES], 'slope', 'intercept'], '{:.3f}'), '',
                         f'### Secondary, without the herb composition: nested contrasts (A - B), {run}', '',
                         md(with_calibration(wide(SC, 'contrast', MEASURES).set_index('contrast').loc[[f'{a} - {b}' for a, b in NESTED2]].reset_index(),
                                             cal, 'contrast'), ['contrast', *[NAMES[k] for k in MEASURES], 'slope', 'intercept']), '',
                         f'### Secondary, without the herb composition: groups added to B2 and conditional increments, {run}', '',
                         md(with_models(wide(SM, ['group', 'part'], MEASURES), cal,
                                        [commonality_models(LAD2, g, q) for g, q in zip(*[wide(SM, ['group', 'part'], MEASURES)[c] for c in ('group', 'part')])]),
                            ['group', 'part', *[NAMES[k] for k in MEASURES], 'models', 'slope', 'intercept']), '']
            if task == 1:
                RL, RC = cells(sel('raw_levels'), '{:.4f}'), cells(sel('raw_contrasts'), '{:+.4f}')
                CRr = res['chosen_rounds']
                CRr = CRr[(CRr.run == run) & (CRr.part == 'ranking') & CRr.model.isin(list(RAW_MODELS))].set_index('model')
                text += [f'### Raw-structure models, levels, {run}', '',
                         'Auxiliary analysis (DESIGN 5 and 6, user decision 2026-11-25): B3-raw and B3+H+R+C-raw have the formula-level raw columns of before that date (the herb dose '
                         'shares and the outside share, the profiles of every block) next to the coverage and matching columns; B3 and B3+H+R+C have the candidate-specific columns only. '
                         'No permutation, match-rule or fixed-round run exists for the -raw models. Rounds chosen by the patience-100 rule (cap ' + f'{sr_cap():,}' + '): ' + '; '.join(
                             f'{m}: median chosen {CRr.loc[m, "median"]:.0f}, median trained {CRr.loc[m, "median_run"]:.0f}, training ran into the cap in {CRr.loc[m, "at_cap"]} of {CRr.loc[m, "splits"]} splits' for m in RAW_MODELS)
                         + '.', '',
                         md(with_calibration(wide(RL, 'model', MEASURES).set_index('model').loc[RAW_LEVELS].reset_index(), cal),
                            ['model', *[NAMES[k] for k in MEASURES], 'slope', 'intercept'], '{:.3f}'), '',
                         f'### Raw-structure models, nested contrasts (A - B), {run}', '', 'slope and intercept: of A / of B.', '',
                         md(with_calibration(wide(RC, 'contrast', MEASURES).set_index('contrast').loc[[f'{a} - {b}' for a, b in RAW_NESTED]].reset_index(), cal, 'contrast'),
                            ['contrast', *[NAMES[k] for k in MEASURES], 'slope', 'intercept']), '']
            if task == 1:
                def rare(key, measures):
                    RH = cells(sel(key), '{:+.4f}')
                    RH['cell'] = [c.replace('+', '') if ' - ' not in r else c for c, r in zip(RH.cell, RH.row)]
                    w = RH.pivot_table(index=['subgroup', 'row'], columns='measure', values='cell', aggfunc='first')[list(measures)]
                    order = ['B2', 'B3', FULL, *[f'{a} - {b}' for a, b in RARE]]
                    w = w.reset_index().assign(o=lambda d: d.row.map(order.index)).sort_values(['subgroup', 'o'])
                    if 'logloss' in measures:                                   # the model's calibration over all held-out rows (not per subgroup)
                        w = with_models(w, cal, [r.split(' - ') for r in w.row])
                        return md(w.rename(columns=NAMES), ['subgroup', 'row', *[NAMES[k] for k in measures], 'slope', 'intercept'])
                    return md(w.rename(columns=NAMES), ['subgroup', 'row', *[NAMES[k] for k in measures]])
                RQ, n = sel('rare_herbs_u').iloc[0], sel('rare_herbs').drop_duplicates('subgroup')
                text += [f'### Rare-herb subgroup (exploratory, DESIGN 6-2, added after results were seen), {run}', '',
                         'u(F) = summed dose share of the formula\'s herbs outside the fold\'s candidate-herb vocabulary. ' + '; '.join(
                             f'{r.subgroup}: {r.formula_seed_rows} formula-seed rows, {r.formulas} formulas, {r.lineages} lineages'
                             for r in n.itertuples()) + f'. u among the {RQ.rows_u_positive} rows with u > 0: min {RQ["min"]:.4f}, '
                         f'quartiles {RQ["q1"]:.4f} / {RQ["median"]:.4f} / {RQ["q3"]:.4f}, max {RQ["max"]:.4f}. slope and intercept: the '
                         'calibration of the model(s) over all held-out rows of the run, not of the subgroup.', '',
                         rare('rare_herbs', MEASURES), '']
                text += [f'### Rare-herb subgroup (exploratory): nDCG and Recall by cutoff, {run}', '',
                         rare('rare_herbs_cutoffs', CUTM), '']
            K = sel('calibration')
            text += [f'### Calibration check on held-out candidate rows, {run}', '',
                     'slope: logistic regression of the outcome on the calibrated logit; intercept: calibration-in-the-large '
                     '(logit as offset); both averaged over splits weighted by held-out rows. deciles: mean predicted probability / '
                     'observed rate, summed over splits (DESIGN 7).', '',
                     md(K.assign(deciles=[' '.join(f'{getattr(r, f"d{d}_pred"):.4f}/{getattr(r, f"d{d}_obs"):.4f}' for d in range(1, 11))
                                          for r in K.itertuples()]), ['model', 'rows', 'slope', 'intercept', 'deciles'], '{:.3f}'), '']
            if task == 2:
                DL, DC = cells(sel('dose_levels'), '{:.4f}'), cells(sel('dose_contrasts'), '{:+.4f}')
                dp = sel('dose_populations').assign(measure=lambda d: d.measure.map(NAMES))
                text += [f'### Dose prediction given the true herb set: formulas and lineages per measure, {run}', '',
                         'Spearman: formulas with >= 3 dosed candidate herbs whose true shares are not all equal; overlap: every '
                         'dosed formula (DESIGN 8).', '', md(dp, ['measure', 'n_rows', 'n_formulas', 'n_lineages']), '',
                         f'### Dose prediction given the true herb set: levels, {run}', '',
                         md(wide(DL, 'model', DOSE_MEASURES).set_index('model').loc[list(MODELS)].reset_index(),
                            ['model', *[NAMES[k] for k in DOSE_MEASURES]]), '',
                         f'### Dose prediction given the true herb set: nested contrasts (A - B), {run}', '',
                         md(wide(DC, 'contrast', DOSE_MEASURES).set_index('contrast').loc[[f'{a} - {b}' for a, b in NESTED]].reset_index(),
                            ['contrast', *[NAMES[k] for k in DOSE_MEASURES]]), '']
        if 'name' in MATCHES:
            S = cells(res['sensitivity'], '{:+.4f}')
            w = S.pivot_table(index=['run', 'match'], columns='measure', values='cell', aggfunc='first')[list(MEASURES)].reset_index()
            cs = [calib_cells((res['calibration'] if m == 'code' else res['calibration_name']).query('run == @r'), ['B2', 'B1']) for r, m in zip(w.run, w.match)]
            w = w.assign(slope=[x[0] for x in cs], intercept=[x[1] for x in cs])
            text += ['### B2 - B1 by listed-indication match rule', '', 'slope and intercept: of B2 / of B1 under the rule (held-out calibration; the name-rule runs '
                     'hold B1 and B2 only; calibration_name.tsv).', '', md(w.rename(columns=NAMES), ['run', 'match', *[NAMES[k] for k in MEASURES], 'slope', 'intercept']), '']
        p = res['permutation']
        ok = p[p.status == 'reported']
        text += ['### Permutation tests (CV seed 0)', '',
                 'slope and intercept: of the observed models A / B of the statistic (CV seed 0; the permuted models\' calibration is not recorded).', '',
                 md(p.assign(null=[f'{r.null_mean:+.6f} [{r.null_min:+.6f}, {r.null_max:+.6f}]' if r.status == 'reported' else r.status
                                   for r in p.itertuples()], observed=[f'{x:+.6f}' for x in p.observed],
                             permutations=[str(r.permutations) if r.status == 'reported' else '' for r in p.itertuples()],
                             p=[f'{r.p:.2f}' if r.status == 'reported' else '' for r in p.itertuples()]),
                    ['group', 'statistic', 'measure', 'observed', 'null', 'permutations', 'p', 'slope', 'intercept']), '',
                 'Non-zeros of the permuted fitting matrix over the observed one (fold-permutation pairs): ' + (
                     '; '.join(f'{g}: mean {d.nnz_ratio_mean.iloc[0]:.3f}, range {d.nnz_ratio_min.iloc[0]:.3f}-{d.nnz_ratio_max.iloc[0]:.3f}'
                               for g, d in ok.groupby('group', sort=False)) or 'none reported')]
        text += tuning_md(res['tuning_rounds'])
        CR = res['chosen_rounds']
        text += [f'### Rounds chosen by the patience-100 rule (DESIGN 6-1: early stopping, at most {sr_cap():,} rounds, the round with the lowest validation binary log loss of the '
                 'early-stopping group; dose part: the lowest L2)', '',
                 md(CR.assign(**{c: CR[c].map(lambda v: '' if np.isnan(v) else f'{v:.0f}') for c in ('median', 'median_run', 'median_patience50', 'min_patience50', 'max_patience50')},
                              median_seconds=CR.median_seconds.map('{:.0f}'.format)),
                    ['run', 'part', 'model', 'splits', 'median', 'min', 'max', 'median_run', 'min_run', 'max_run', 'median_patience50', 'min_patience50', 'max_patience50', 'at_cap', 'median_seconds']), '',
                 'median, min, max: the chosen (patience-100) rounds over the splits; *_run: the rounds the rule trains (the chosen round + 100, or the cap; the fit of CV seed 0 fold 0 '
                 'that records the learning curve trains on to round 1,000 (or to the rule\'s stop when that is later) for the curve only, its rule rounds are counted here); *_patience50: the rounds patience 50 would have chosen from the same stopping '
                 f'history (ranking models; the sensitivity of DESIGN 6-1); at_cap: splits whose training ran into the cap of {sr_cap():,} (the measure may still have been improving). median_seconds: LightGBM fit time (ranking) or dose fit and scoring time per split, under the run\'s load.', '']
        FV = res['fixed_vs_early']
        ff = lambda r: (f'{r.value:+.6f} [{r.lo:+.6f}, {r.hi:+.6f}]' if r.measure == 'logloss' else f'{r.value:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]')
        FV = FV.assign(cell=[ff(r).replace('+', '') if ' - ' not in r.row and r.arm != 'patience 100 minus fixed' else ff(r) for r in FV.itertuples()],
                       measure=FV.measure.map(NAMES))
        w = FV.pivot_table(index=['row', 'measure'], columns='arm', values='cell', aggfunc='first').reset_index()
        w = w.assign(o=lambda d: d.row.map(lambda r: ([*FIXED_MODELS, *[f'{a} - {b}' for a, b in FIXED_PAIRS]]).index(r)),
                     m=lambda d: d.measure.map(list(NAMES.values()).index)).sort_values(['o', 'm'])
        sl = FV.pivot_table(index=['row', 'measure'], columns='arm', values='slope', aggfunc='first')
        it = FV.pivot_table(index=['row', 'measure'], columns='arm', values='intercept', aggfunc='first')
        w['slope (fixed; patience 100)'] = [f'{sl.loc[(r, m), "fixed"]}; {sl.loc[(r, m), "patience 100"]}' for r, m in zip(w.row, w.measure)]
        w['intercept (fixed; patience 100)'] = [f'{it.loc[(r, m), "fixed"]}; {it.loc[(r, m), "patience 100"]}' for r, m in zip(w.row, w.measure)]
        fs = FV.dropna(subset=['fit_seconds']).drop_duplicates(['row', 'arm']).pivot(index='row', columns='arm', values='fit_seconds')
        text += [f'### Sensitivity: {FIXED} fixed rounds versus patience 100 (CV seed 0, 5 folds; same code, data and splits)', '',
                 f'B2, B3 and B3+H+R+C refitted with {FIXED} fixed rounds and the main run\'s patience-100 fits of the same splits, paired '
                 'per formula. Mean LightGBM fit seconds per fold (fixed / patience 100): ' + '; '.join(
                     f'{m} {fs.loc[m, "fixed"]:.0f} / {fs.loc[m, "patience 100"]:.0f}' for m in FIXED_MODELS) + '.', '',
                 'slope and intercept (held-out calibration of the refit; of the patience-100 fit of CV seed 0): of the model, or A / B for a contrast.', '',
                 md(w, ['row', 'measure', 'fixed', 'patience 100', 'patience 100 minus fixed', 'slope (fixed; patience 100)', 'intercept (fixed; patience 100)']), '']
        PR = res['permutation_rule']
        text += ['### Permutation rule (DESIGN 6-1): H, R, C permuted where the CV 95% interval of B3+g - B3 lies above zero in Label-AUC '
                 'or below zero in log loss (user decision 2026-12-02); I (B2 - B1) always', '',
                 md(PR.assign(run_permutations=PR.run_permutations.map({True: 'run', False: 'not run'})),
                    ['task', 'group', 'statistic', 'label_auc', 'label_auc_lo', 'label_auc_hi', 'logloss', 'logloss_lo', 'logloss_hi', 'run_permutations']), '']
        (out / 'tables.md').write_text('\n'.join(text) + '\n')
        figures(task)
    write_stamps(common)


def write_rule():
    """--rule: permutation_rule.tsv of both tasks from the CV splits, after the stamps of every split and fit are checked (the common
    stamp is written beside it, permutation_rule.stamp.json: the full report stops when it differs; N-CP-07); returns the driver's
    permutation spec ('1:IH 2:I')."""
    common = common_stamp()
    spec = []
    for task in TASKS:
        r = rule(task)
        write_table(r, out_dir(task) / 'permutation_rule.tsv')
        pv.write(out_dir(task) / 'permutation_rule.stamp.json', common)
        spec.append(f'{task}:' + ''.join(r[r.run_permutations].group))
    return ' '.join(spec)


if __name__ == '__main__':
    if '--rule' in sys.argv:
        print(write_rule())
    else:
        main()
