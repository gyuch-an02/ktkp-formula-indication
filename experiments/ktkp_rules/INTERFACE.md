# Interface of the model stage (simple_run.py) to the report stage

What `simple_run.py` writes per split and what `simple_report.py`, `simple_shap.py` and `simple_summary.py` may read. Everything the
report prints comes from these files (decision D26). Everything below is in the code at the commit that carries this file.

Folder of one split: `results/simple_t<T>/_work/s<seed>_f<fold>/` (T = 1 or 2; seed 0-2; fold 0-4 = CV fold, `test` = test
lineages). The match-rule sensitivity (B1, B2 only) is the same layout in `results/simple_t<T>_name/`; no dose file there.
The IPC label level of Task 1 (DESIGN 6-4; every process started with `--ipc`) is the same layout in `results/simple_t1_ipc/`, with the
candidates being IPC A61P classes (`candidate` holds the class, e.g. `A61P 17/02`); `done.json` records `label` (`code` or `ipc`).
`simple_run.out_dir(task, match='code')` is the task folder (under `--ipc`: `simple_t1_ipc`).

Output root (`provenance.RESULTS`): `results/` of the code folder, or the folder the environment variable `KTKP_RESULTS` names.
`run_all.sh` exports its `RES` (default `results`) as `KTKP_RESULTS`, so a smoke run can write outside the repository
(`RES=/some/folder bash run_all.sh --smoke`). It moves what the run produces: `simple_t<T>`, `simple_t<T>_name`, `simple_t1_ipc`, `simple_shap`,
`simple_report.md`, `run_all.log` and step3_models' log folders. The inputs under `results/` (`structure_mapping`, `structure_bits`, `taxonomy_mapping`)
are read from the repository either way, the stamp does not record the root, and the first stages (tables, mapping, bits) write
where they always write.

Rows are held-out formulas. Task 1: the fully dosed formulas of the held-out lineages. Task 2: every formula of the held-out
lineages (D15: all have herbs and indications; no vocabulary condition). Candidates: Task 1 indications, Task 2 herbs, in the
order of `candidates.tsv.gz`.

## Models

`simple_run.MODELS` (ten, both tasks): B1, B2, B3, B3+H, B3+R, B3+C, B3+H+R, B3+H+C, B3+R+C, B3+H+R+C. Task 1 also
`SECONDARY` (B2+H, B2+R, B2+C, B2+H+R, B2+H+C, B2+R+C, B2+H+R+C), `ORDER` (DESIGN 6-3: B1 + every non-empty subset of K, H, R, C without I,
B1+K ... B1+K+H+R+C, fifteen), `EXTRA` (B2-equal) and `RAW_MODELS` (B3-raw, B3+H+R+C-raw: the auxiliary
raw-structure models of DESIGN 6; permutations, match-rule runs and fixed-round refits skip them). `simple_run.models_of(task, match)`
lists the models a split holds. Task 2: the dose part (regression) has the same ten models; it is stored beside the ranking part
under the same model name.

Columns of a model (`simple_run.columns(split, parts)`, in the order of `Split.matrix`): `identity`, `frequency`, the listed share (`I`, B2-equal `Ieq`), `cov:<b>` (block
coverage), then the matching columns `match:<b>` and, from 2026-11-25, in Task 1 the composition's `match:K` first of them (a model with the composition; the cosine of the
formula's dose shares over the candidate herbs and the centroid of the candidate indication). **Task 1 models have candidate-specific columns only (DESIGN 5, user decision
2026-11-25):** no `K` column (herb dose shares, outside share) and no profile of H1-H4, R, C1, C2; the usage block `U` keeps its three columns (it has no matching column).
So B3 has 4 columns and B3+H+R+C 22 (identity, frequency, I, 8 `cov:`, `match:K`, 7 `match:`, 3 `U`). `simple_run.RAW_MODELS` (B3-raw, B3+H+R+C-raw; marker `simple_run.RAW` in
the parts; Task 1 models of the main match rule) has exactly the columns of before that date (the herb dose shares and the outside share as `K`, the profile of every block, no `match:K`). Task 2 columns are unchanged
(`K` = the query indications, the herb vector of every block).

## Files of a split

| file | content | status |
|---|---|---|
| `formulas.tsv.gz` | one row per held-out formula | now |
| `formulas_patience50.tsv.gz` | the columns of `formulas.tsv.gz` at the round patience 50 would have chosen (match `code` only; DESIGN 6-1) | now |
| `positives.tsv.gz` | one row per (held-out formula, documented candidate) | now |
| `candidates.tsv.gz` | one row per candidate | now |
| `dose.tsv.gz` | Task 2, match `code`: one row per held-out fully dosed formula with >= 1 dosed candidate herb | now |
| `top10.npz` | top-10 candidates per held-out formula, every model | now (D25) |
| `scores.npz` | raw scores (log-odds) of every candidate, every split of match `code` (the report's Label-AUC; DESIGN 7, 2026-12-02) | now (D25) |
| `stopping.tsv.gz` | stopping history of every model | now (D12) |
| `done.json` | split meta, per-model fit info, calibration check, stamp | now |
| `perm/<S>_<kkk>.tsv.gz` + `.json` | permutation k of source S (I, H, R, C), CV seed 0 | now |
| `rounds/<model>_<n>.tsv.gz` + `.json` | `model` refitted with n fixed rounds (n = 100, 300, 1000), CV seed 0 | now |
| `curves/<model>.tsv` | the learning curve of one model of the main match rule, CV seed 0 fold 0 only (written inside the fit; the fit json lists its sha256) | now |
| `models/t<T>_s0_f<K>_<model>.txt`, `..._columns.tsv` | saved boosters of CV seed 0 (`SAVE`: T1 B3+H+R+C, B2+H+R+C and the raw-structure B3+H+R+C-raw, T2 B3+H+R+C) and of the test split seed 0 (`SAVE_TEST`: T1 B3+H+R+C and B3+H+R+C-raw; the booster fitted for the evaluation, no extra fit) for SHAP, which explains the DESIGN 11 example (청위산, a test lineage) with it; under `results/simple_t<T>/models/`; the `_columns.tsv` rows are `identity`, `frequency`, the listed share, `cov:<b>`, `match:<b>` (the matching column of every block of H1-H4, R, C1, C2 the model has, and `match:K` of a Task 1 model with the composition; DESIGN 5), `K` (Task 2, and the raw-structure models) and the blocks (Task 2, the raw-structure models, and U) | now |
| `fits/<model>.json` + `.npz` | one fitted model's result, reused by the split run (internal; the report does not read it) | now |
| `tune/<model>_c<k>.json` + `.npz` (in `_work/` of the task folder, not of a split) | the stopping history of configuration k of the tuning grid for one model, CV seed 0 fold 0 (the tune stage) | now |
| `tuning.tsv` + `tuning.json` (in the task folder `results/simple_t<T>/`) | the table of the tune stage and its stamp; the configuration of every model's fits | now |

`formulas.tsv.gz` and `positives.tsv.gz` have one row per formula / per positive in a fixed order; `top10.npz` and `scores.npz`
rows follow `formulas.tsv.gz`, their columns / indices follow `candidates.tsv.gz` (0-based row numbers). The `.npz` files are written
by `simple_run.save_arrays` (the bytes depend on the arrays only) and read with `np.load`.

### formulas.tsv.gz
`formula` (preCd), `lineage`, then
- `documented`: number of distinct documented items of the formula: every indication (Task 1) or herb (Task 2), whether it is a
  candidate or not. Recall's denominator and the nDCG ideal take it (D13).
- `relevant`: how many of them are candidates (candidate positives).
- `auc_defined`: 1 when `relevant` >= 1 and `relevant` < number of candidates, else 0. The `auc_*` columns are
  NaN exactly when it is 0. Every other measure is defined for every row.
- per model m: `ndcg_m`, `recall_m`, `ndcg5_m`, `recall5_m`, `ndcg20_m`, `recall20_m`, `auc_m`, `logloss_m`.
  nDCG@k (D13): binary gains, discount 1/log2(rank+1) over candidates only, ideal DCG = the first min(k, `documented`) discounts,
  so it is 0 (not NaN) when no documented item is a candidate. Recall@k = hits in the top k / `documented`. `logloss_m`: the sum over
  all candidates, in bits per formula, of the log loss of the Platt-calibrated scores (user decision 2026-12-02; before, the mean over the
  candidates). Ties in score are broken by one fixed random candidate order (D23).

### formulas_patience50.tsv.gz (match `code` splits only)
Same rows, same columns as `formulas.tsv.gz` (ids, `documented`, `relevant`, `auc_defined`, then the measures of every model), the measures
taken at the round the patience-50 rule would have chosen (DESIGN 6-1): the first k trees of the same booster, Platt refitted on their
calibration-group scores. The match-rule runs (`name`), permutations, fixed-round refits and the dose model have none.

### positives.tsv.gz
`formula`, `lineage`, `candidate`, `freq_share` (share of the reference formulas holding the candidate), then per model m
`hit_m` (rank <= 10), `aucpos_m` (position AUC among the formula's negatives, NaN without a negative), `rank_m` (1-based, fixed
tie order; enough for @5 and @20).

### candidates.tsv.gz
`candidate` (disCd for Task 1, medCd for Task 2), `reference_formulas`, `share`, `freq_share` (= exp of the model's B1 frequency;
NaN when absent from the references).

### dose.tsv.gz (Task 2)
`formula`, `lineage`, `herbs` (number of herbs of the formula, all of them: B1's count), `dosed_candidates` (number of its dosed
candidate herbs: the rows the dose model scores), per model m `spearman_m` (NaN unless `dosed_candidates` >= 3 and not all true
shares equal; D23), `overlap_m` (sum of min / sum of max of predicted and true shares, both renormalised over the formula's
dosed candidate herbs; defined for every row). Both come from `simple_run.dose_measures(z, w)` (z: predicted log shares, w: true shares
of one formula's dosed candidates), a pure function.

### top10.npz (D25; every split, both match rules)
One array per model name: int16, shape (held-out formulas, 10), the candidate indices of the ten best scores, best first, ties in
the fixed order. `hit_m` in positives.tsv.gz is exactly "candidate index in this row".

### scores.npz (D25; every split of match `code`, CV and test)
One array per model name: float32, shape (held-out formulas, candidates), the raw score of every candidate (the log-odds of the binary
objective, `predict(raw_score=True)`; before 2026-12-02 the LambdaRank score of CV seed 0 only). With the Platt parameters of `done.json`
(`models[m].platt` = [slope, intercept]; calibrated logit = slope * score + intercept) and the labels (`positives.tsv.gz` rows give the
positive cells) log loss, calibration and the top-10 diversity can be recomputed; the report computes Label-AUC from it (DESIGN 7).

### stopping.tsv.gz (D12; written by every split run, both match rules)
Long format, columns `model`, `part`, `round` (1-based), `value`. `part` = `rank`: the stopping measure (the round is chosen on it), per boosting
round: LightGBM's binary_logloss (nats per row, unweighted) over ALL candidates of every early-stopping formula, those without a candidate
positive included (user decision 2026-12-02; before, the mean nDCG@10 of the formulas with a candidate positive); `part` = `dose` (Task 2): the
L2 loss of the dose regression on the early-stopping rows. Both are lower-better. Training rule (DESIGN 6-1):
every model is trained until the measure has not improved for `PATIENCE` = 100 rounds, at most the cap of 10,000 rounds (`CAP`), so the history of a model and part
ends at the stop round (`rounds_run` = the chosen round + 100, or 10,000 when the cap came first), also for the fit of CV seed 0 fold 0 that records a learning curve
(its longer history, to round 1,000 or to the stop when that is later, is in the curve file); the chosen round (`done.json` `models[m].rounds`, `dose_rounds`) is the first strict minimum of the recorded
values, and the model kept (scores, Platt fit, saved booster) has the trees up to it. The values are float64 (written with 17 significant
digits; the `stopping` array of the fit file is float64 too), so the chosen round can be re-derived from them exactly.

### tuning.tsv and tuning.json (task folder; the tune stage, DESIGN 6-1)
One row per (model, part, configuration): `task`, `model`, `part` (`ranking`; Task 2 also `dose`), `config` (0-7: the index into `simple_run.TUNE_GRID`;
a smoke run holds 0 and 7), `feature_fraction`, `min_data_in_leaf`, `lambda_l2` (that configuration's values), `best_round` (the first round of the best
stopping value: the first minimum of the binary log loss for `ranking` (2026-12-02), of the early-stopping L2 for `dose`), `stopping_value` (at
that round, 17 significant digits), `chosen` (exactly one row per model and part: the lowest `stopping_value`, the earlier configuration when equal),
`at_cap` (`best_round` is the last round trained: the run reached the cap while still improving; the report's `tuning_rounds.tsv` adds `rounds_run`, the length of the history, and counts `at_cap` as `chosen_rounds.tsv` does: rounds trained >= the cap). Models: `simple_run.models_of(task)` of the main match rule; the match-rule runs read
the choices of their models (B1, B2) from here. `tuning.json`: `stamp` and `files` (the sha256 of the table; `simple_run.tuned` stops when the table
changed after it was written). `_work/tune/<model>_c<k>.npz`: the arrays `rank` (the stopping measure of every round, float64) and, Task 2, `dose`
(the L2 of the dose regression's early-stopping rows of every round); its `.json`: `config_index`, `config`, the fit info (`rounds`, `rounds_run`, `patience`, `cap`, `objective`, `columns`, `nnz`,
timings; Task 2 `dose_rounds`, `dose_seconds`), `stamp`, `files`.

### fits/<model>.npz (internal)
The arrays of one fit: `m_<measure>` (per held-out formula, the measures of `formulas.tsv.gz`), `p_hit`, `p_aucpos`, `p_rank` (per positive), `top10`,
`stopping` (float64 stopping measure per round trained, `rounds_run` rows), `scores` (every split of match `code`), Task 2 `d_spearman`, `d_overlap`, `d_dosed`, `dose_stopping`; the
patience-50 sensitivity of the match-rule `code` fits: `p50_m_<measure>`, `p50_p_hit`, `p50_p_aucpos`, `p50_p_rank`, `p50_top10` (the same at the patience round).

### done.json
Top level: `task`, `seed`, `fold` (string), `match`, `fitting_rows`, `fitting_queries`, `early_stopping_rows` (all
candidates of the early-stopping queries), `early_stopping_queries` (queries with a candidate positive), `calibration_formulas`, `heldout`, `candidates`, `reference_formulas`, `seconds`, `blocks` (per herb block:
`dimension`, `herbs`, `herbs_used`, `used`, `herb_vocabulary`, `herb_vocabulary_size`, Task 1 also `heldout_formulas_without`,
`heldout_mean_coverage`; plus `candidates_absent_from_fitting_groups` (renamed from `..._groups_1_4`) and
`fitting_group_formulas`), `stamp`, and `models`: model name -> fit info:
`columns`, `nnz`, `build_seconds`, `fit_seconds`, `rounds` (chosen round: the best round of the stopping measure), `rounds_run` (rounds the training rule trains: the chosen round + `patience`, or `cap`), `patience` and `cap` (the training rule the fit
was made with; a fit whose `patience` or `cap` differs from the code's is stale), `total_seconds`, `config`
(the LightGBM parameters feature_fraction, min_data_in_leaf, lambda_l2 of the model: its row of `tuning.tsv`; a fit whose `config` differs from the table is stale; the permutation
and fixed-round jsons record it too), `platt`
([slope, intercept] of the Platt fit on the calibration group), `maxrss_gb`, Task 2 also `dose_seconds`, `dose_rounds`,
`dose_rounds_run`, `dose_config` (the dose regression's configuration), for the models of the match-rule `code` also the patience-50 sensitivity (`simple_run.patience50`): `rounds_patience50` (the round
LightGBM's early_stopping(50) would have kept, derived from the stopping history), `platt_patience50`, `calibration_check_patience50` (as below, at that
round) and `patience50_seconds`, and
- `calibration_check` (D20), on the split's held-out candidate rows after Platt scaling: `slope` (coefficient of a
  logistic regression of the outcome on the calibrated logit), `intercept` (calibration-in-the-large: the logit as offset,
  intercept only), `rows` (held-out candidate rows), `deciles` (10 triples `[sum of predicted probability, sum of observed
  positives, rows]`, deciles of the predicted probability, in this split). Across splits: slope and intercept are averaged
  weighted by `rows`; deciles are summed. Every model has it, B2-equal included.
- The fits carry the same `stamp` in `fits/<model>.json`; it is not repeated per model in done.json.

### perm/<S>_<kkk>.tsv.gz and .json
`formula` and the four measures `ndcg`, `recall`, `auc`, `logloss` per held-out formula (same definitions as formulas.tsv.gz,
metric side: D13) of the permuted model B3+S (S = H, R, C) or B2 (S = I). `.json`: `herbs_permuted`, `platt`, `label_auc` and
`label_auc_weighted` (the split's Label-AUC of the permuted model and its positives-weighted variant, DESIGN 7; 2026-12-02), the fit info of the
model (`columns`, `nnz` of the fitting matrix, rounds ...), `stamp`.

### rounds/<model>_<n>.tsv.gz and .json
Same columns as the permutation table for `model` fitted with n fixed rounds (no early stopping); `.json`: `platt`,
`calibration_check` (as above), fit info, `stamp`.

### curves/<model>.tsv (CV seed 0 fold 0, main match rule, every model of the task; DESIGN 6-1)
Long format, one row per boosting round up to max(1,000, the stop of the patience-100 rule), never beyond the cap (this fit does not stop at the patience-100 round before round 1,000) and part: `part` (`rank`; Task 2 also `dose`), `round` (1-based), `fit` (the metric on the fitting
rows as trained: LightGBM's binary log loss on the training Dataset, weighted by the fitting weights, whose rows are the positives and the sampled negatives, so its level is not comparable to the other
two; `dose`: the L2 of the log dose share), `es` (the stopping measure of the early-stopping group, every round of the curve: the first `rounds_run` values are those of `stopping.tsv.gz`; `dose`: its
L2), `heldout` (the unweighted binary log loss, nats per row, of the raw probabilities over all candidates of the held-out formulas of the first `round` trees; `dose`: the L2 of the held-out dose rows; empty except at
the rounds of `simple_run.CURVE_AT` that were trained and at the patience-100 round (`rounds`, `dose_rounds` of done.json: the model's) and, for `rank`, the round patience 50 would have
kept (`rounds_patience50`)). The held-out values come from one incremental prediction through the trees (`Split.heldout_logloss`, `Split.heldout_l2`). Float values with
17 significant digits. The fit json lists the file (`../curves/<model>.tsv`) with its sha256; `simple_run.curve_files` says which fits write one; the figures are drawn from them.

## Stamp (provenance.py, D28)
Every json above carries `stamp` (or has a `stamp.json` beside it): `provenance.current(threads, inputs, smoke)`, sealed with
`provenance.seal(stamp)` once the process has imported everything (step3_models is imported when the first Split is built). The
stamp holds `git_commit`, `git_clean`, `code` ({repository-relative path: sha256} of every repository file the process loaded,
run_all.sh included when the driver runs it), `inputs`, `libraries`, `python`, `threads`, `env_vars`, `design_sha256`, `info`.
The commit, the design hash and `info` are recorded, never compared. A main run needs a clean tree for the pipeline paths
(`provenance.CODE`); `--smoke` allows a dirty one (`git_clean: false`; a main run neither reuses nor accepts such outputs).
Reuse of a split, fit, permutation or rounds file only when `provenance.same(stored, current)`: equal in every compared key,
and each file under the stored `code` still has its sha256. A stage that reads other stages' outputs calls
`provenance.require_accepted({name: stamp}, what, threads)`: (i) all stamps identical, (ii) the recorded code and input hashes,
libraries, python, threads and environment variables equal what the current files and environment give; it returns the common
stamp. So a commit that touches only files a stage's inputs did not load (simple_report.py, DESIGN.md) leaves the fits accepted.
All stages of one run call `current` with the same `threads` (3) and under the driver's environment, so the stamps are equal.
Variables that change a fit (`provenance.ENV_UNSET`) must be unset: `current` and `simple_run.load` raise otherwise.
The report's own stamp is `report_run.json` (`report_stamp`), SHAP's is `simple_shap/run.json` and `shap_stamp` in each SHAP split;
`stamp.json` of the report and SHAP folders is the common stamp of the fits they read. `simple_t<T>/permutation_rule.stamp.json` is the
common stamp when `--rule` wrote the rule. A report, SHAP or summary process stamps itself with `smoke` only when it was started with `--smoke`
(`simple_run.SMOKE`): a main run refuses a dirty tree, and the summary accepts the report's and SHAP's process stamps only when they equal the
fits' environment and the code files they loaded are unchanged (`provenance.require_process`).

Result jsons (`fits/<model>.json`, `tune/*.json`, `tuning.json`, `done.json`, `perm/*.json`, `rounds/*.json`) also carry `files`: {path relative to the
json's folder: sha256} of the data files they describe (the fit's `.npz`, for a saved model its booster and column file under `models/`, for CV seed 0 fold 0 its curve file;
done.json's tables, scores and top-10 lists). `provenance.files_changed` / `require_files` stop a stage when one was replaced or removed.
`build_tables.py`, `map_pubchem.py build`, `struct_bits.py` and `map_gbif.py build` write `stamp.json` beside their outputs (`provenance.stamp_build`: code, inputs, libraries,
environment, sha256 of each output; no commit, host or design hash); `tables/stamp.json` lies inside the hashed tables folder, the chemistry and taxonomy stamps (with `herb_bits.tsv.gz`, `chem_structure.tsv` and `family_taxonomy.tsv`) are
in `MODEL_INPUTS`, so every fit's stamp carries them; `simple_run.py` stops unless the four stamps exist and their outputs are intact (`require_builds`).

## Python entry points the report and SHAP use
- `simple_run.Split(task, seed, fold, match='code', data=None, perm=None)`: the rows and column parts of a split without fitting
  (SHAP rebuilds the rows of saved models with it; the old `log` argument is gone). `simple_run.load(out)`:
  step3_models with `STEP3_OUT` set from `out`, a folder of the output root (`provenance.RESULTS`; KTKP_RESULTS or results/).
- `simple_run` constants: `MODELS`, `SECONDARY`, `EXTRA`, `RAW`, `RAW_MODELS`, `ALL`, `MEASURES`, `CUTS`, `DOSE_MEASURES`, `FIT`, `CAL`, `ES`, `STOP`
  (the patience of the sensitivity rule, DESIGN 6-1), `PATIENCE` (the patience of the training rule, DESIGN 6-1), `CAP` (the most rounds a model is trained: an upper bound), `BASE`, `FULL`, `FULL2`, `SAVE`,
  `FULL_RAW`, `SAVE_TEST`, `ROUNDS`, `SMOKE`, `TUNE_GRID`, `TUNE_SMOKE`, `DEFAULT`, `CURVE_AT`, `curve_files(task, seed, fold, match, name)`, `write_curves(path, frames)`, `perm_model(source)`, `models_of(task, match)`, `config_of(k)`, `grid_indices(smoke)`,
  `OBJECTIVE` ('binary', DESIGN 6), `ipw_weights(y, sizes, ncand)` (the fitting rows' weights), `tuned(task, model, part)` (the chosen configuration of tuning.tsv; every fit calls it), `select_tuning(values)` (the lowest value, the earlier on a tie), `tuning_rows(task, model, part, hist)`,
  `run_tune(task, model, k, stamp)`, `run_tune_select(task, stamp)`, `write_tuning(task, rows, stamp)`, `wanted(task, name, match)` (what a fit's json must record), `rule()` (the training rule a fit records: the keys patience, cap and objective), `choices(table, model, part)` (the choice of a tuning table, which the report reads too), `fresh(path, stamp, want)`; `train(params, ds, valid, cap, higher, track_fit, patience)`: the
  training rule (early stopping with PATIENCE; the booster's best_iteration is the first best round, its rounds_run the rounds the rule trains; track_fit: trained for max(`CURVE_AT[-1]` = 1,000, the rounds the rule trains) rounds, never beyond the cap, for the learning curve, same model); `best_round(h, higher, stop)`: the round LightGBM's early-stopping
  callback keeps for a metric history (lower is better unless higher; stop None: the best round of the whole history).
- `simple_run.dose_measures(z, w)`: the Task 2 dose measures of one formula (overlap, Spearman with its population rule).
- `simple_features`: `platt`, `log_loss_bits`, `rank_metrics`, `ndcg_from_hits`, `p_value`, `permutation`; `citl` (D20: calibration-in-the-large);
  `label_auc(S, P, lin, M)` (DESIGN 7: Label-AUC and its positives-weighted variant of one split, per row of lineage weights M).
- `provenance` (D28): `current`, `seal`, `same`, `stale`, `require_accepted`, `require_same`, `require_process`, `code_files`, `dirty`, `read`, `write`,
  `file_hashes`, `files_changed`, `require_files`, `stamp_build`, `build_problems`, `require_builds`, `venvs`.
- `simple_report.set_plan(smoke)`: the splits the report covers (a smoke run: CV seed 0 fold 0 only, no test split, 2 permutations per group; `simple_shap.FOLDS` and `simple_summary.runs()` follow).
- Command line: `simple_run.py --task T --fold 0 --tune MODEL:K` (configuration K of the tuning grid for one model), `--task T --fold 0 --tune-select` (tuning.tsv),
  `simple_run.py --task T --seed S --fold K [--match name] [--model NAME]` (split or one model),
  `--task T --fold K --perm SOURCE:a-b`, `--task T --fold K --rounds MODEL:N` (K = 0-4; N = 100, 300 or 1000; the driver runs 100),
  `--smoke` allows a dirty tree (and, for simple_report.py, simple_shap.py and simple_summary.py, selects the smoke split set).
