#!/usr/bin/env python3
"""Tests of simple_report.py on synthetic split folders written in the layout of INTERFACE.md (no KTKP data, no fitting; seconds).

    python test_simple_report.py     (exit code 1 on any failure)
"""
import gzip
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

import provenance as pv
import report_fixture as fx
import simple_report as sr
from report_fixture import CV_FORMULAS, MODELS_T, NC, OTHER, SPLITS, STAMP, TEST_FORMULAS, build, delta, formulas_of, write_split, write_tsv

checks = []
sr.SMOKE = True            # the tests run on any tree; the main-mode refusal of a dirty tree is tested with a mocked one below


def check(name, ok):
    checks.append((name, bool(ok)))


tmp = Path(tempfile.mkdtemp(prefix='report_test_'))
write_perm = lambda *a, **k: fx.write_perm(root, *a, **k)                # root: the run under test, set before the call
write_rounds = lambda *a, **k: fx.write_rounds(root, *a, **k)

# ---- D13: one population for nDCG, Recall and log loss; AUC only where defined; counts printed (C08, C25) ----
root = build(tmp / 'a')
for task in (1, 2):
    t = sr.load(task, range(sr.NGROUP))
    lev, con = sr.levels_contrasts(t, sr.MEASURES, 'cv')
    b = lev[lev.model == 'B1'].set_index('measure')
    n_def = int(t.auc_defined.sum())
    check(f'task {task} populations: nDCG, Recall and log loss cover every held-out formula ({len(t)} formula-seed rows), '
          f'AUC only the {n_def} with a candidate positive and a negative',
          (b.loc[['ndcg', 'recall', 'logloss'], 'n_rows'] == len(t)).all() and b.loc['auc', 'n_rows'] == n_def < len(t)
          and (b.loc[['ndcg', 'recall', 'logloss'], 'n_formulas'] == len(CV_FORMULAS)).all())
    pop = sr.populations(lev, 'cv').set_index('measure')
    check(f'task {task} populations table: lineages equal for nDCG/Recall/log loss, fewer or equal for AUC',
          pop.loc['ndcg', 'n_lineages'] == pop.loc['recall', 'n_lineages'] == pop.loc['logloss', 'n_lineages'] == 30
          and pop.loc['auc', 'n_lineages'] <= 30)
    check(f'task {task} contrasts carry the counts', {'n_formulas', 'n_lineages'} <= set(con.columns))
    pos = sr.load(task, range(sr.NGROUP), name='positives')
    check(f'task {task} per-positive ranks reproduce nDCG@5/10/20, Recall@5/10/20 (ideal over all documented items) and AUC',
          sr.verify_inputs(t, pos, [m for m in MODELS_T[task] if f'rank_{m}' in pos]))
    ts = sr.load(task, ['test'])
    check(f'task {task} test run loads and has the same formulas in every seed', ts.groupby('seed').size().nunique() == 1)

# a formula missing in one seed (the Task 2 vocabulary problem): the report stops
for task in (1, 2):
    r2 = build(tmp / f'b{task}', tasks=(task,))
    sd, k = 1, next(k for k in range(sr.NGROUP) if any(f == 'P010' for f, _ in formulas_of(1, k)))
    write_split(r2, task, sd, k, drop='P010')
    try:
        sr.load(task, range(sr.NGROUP))
        ok = False
    except AssertionError as e:
        ok = 'same held-out formulas' in str(e)
    check(f'task {task}: a held-out formula missing in one seed stops the report', ok)

# an nDCG that disagrees with the ranks (ideal over documented candidates only, the pre-fix rule) is caught
def bad_ideal(F, P):
    F['ndcg_B2'] = F['ndcg_B2'] * 0.5 + 0.1


r3 = build(tmp / 'c', tasks=(1,), tweak=bad_ideal)
t, pos = sr.load(1, range(sr.NGROUP)), sr.load(1, range(sr.NGROUP), name='positives')
try:
    sr.verify_inputs(t, pos, ['B2'])
    ok = False
except AssertionError as e:
    ok = 'ndcg_B2' in str(e)
check('a per-formula nDCG that disagrees with the per-positive ranks is caught', ok)


def nan_ndcg(F, P):
    F.loc[F.relevant == 0, 'ndcg_B1'] = np.nan                           # the pre-fix population rule: NaN without a candidate positive


r4 = build(tmp / 'd', tasks=(1,), tweak=nan_ndcg)
try:
    sr.load(1, range(sr.NGROUP))
    ok = False
except AssertionError as e:
    ok = 'defined for every held-out formula' in str(e)
check('nDCG undefined for formulas without a candidate positive (another population than Recall) stops the report', ok)

# ---- D20 calibration table (C09 table side, C10, C21, C19) ----
root = build(tmp / 'e')
for task in (1, 2):
    # unequal weights: split (0, 0) gets 3x the rows and slope 2
    work = root / f'simple_t{task}' / '_work' / 's0_f0'
    meta = json.loads((work / 'done.json').read_text())
    for m in meta['models'].values():
        m['calibration_check'].update(rows=m['calibration_check']['rows'] * 3, slope=2.0, intercept=-1.0)
        m['calibration_check']['deciles'] = [[a * 3, b * 3, c * 3] for a, b, c in m['calibration_check']['deciles']]
    (work / 'done.json').write_text(json.dumps(meta))
    metas = [json.loads((root / f'simple_t{task}' / '_work' / f's{sd}_f{k}' / 'done.json').read_text()) for sd in range(3) for k in range(5)]
    cal = sr.calibration(task, range(sr.NGROUP), 'cv')
    check(f'task {task} calibration table: models = the keys of done.json ({len(metas[0]["models"])}; B2-equal included in Task 1)',
          list(cal.model) == list(metas[0]['models']) and (task == 2 or 'B2-equal' in set(cal.model)))
    n = np.array([x['models']['B3']['calibration_check']['rows'] for x in metas], float)
    sl = np.array([x['models']['B3']['calibration_check']['slope'] for x in metas])
    it = np.array([x['models']['B3']['calibration_check']['intercept'] for x in metas])
    row = cal[cal.model == 'B3'].iloc[0]
    check(f'task {task} calibration: slope and intercept are averages over splits weighted by held-out rows (not plain means)',
          np.isclose(row.slope, (n * sl).sum() / n.sum()) and np.isclose(row.intercept, (n * it).sum() / n.sum())
          and not np.isclose(row.slope, sl.mean()) and row.rows == n.sum())
    dec = np.array([x['models']['B3']['calibration_check']['deciles'] for x in metas])
    check(f'task {task} calibration: deciles summed over splits (pooled rate = sum of outcomes / sum of rows)',
          np.isclose(row.d3_pred, dec[:, 2, 0].sum() / dec[:, 2, 2].sum()) and np.isclose(row.d3_obs, dec[:, 2, 1].sum() / dec[:, 2, 2].sum())
          and row.d3_n == dec[:, 2, 2].sum())
    lv = pd.DataFrame(dict(model=['B1', 'B3'], logloss=['0.1', '0.2']))
    wc = sr.with_calibration(lv, cal)
    check(f'task {task} slope and intercept sit next to the log-loss rows', list(wc.slope) == list(cal.set_index('model').slope[['B1', 'B3']])
          and list(wc.intercept) == list(cal.set_index('model').intercept[['B1', 'B3']]))
    wc = sr.with_calibration(pd.DataFrame(dict(contrast=['B3 - B2', 'B9 - B1'])), cal, 'contrast')
    check(f'task {task} contrast rows show the slope of A / B', wc.slope[0] == f'{cal.set_index("model").slope["B3"]:.3f} / '
          f'{cal.set_index("model").slope["B2"]:.3f}' and wc.slope[1] == '')

# ---- D21 frequency thirds (C11, C12, C20) ----
def toy_pairs(shares, seed=0, lin_size=2):
    n = len(shares)
    d = pd.DataFrame(dict(formula=[f'F{i // 2}' for i in range(n)], lineage=[f'L{i // (2 * lin_size)}' for i in range(n)], seed=seed,
                          freq_share=shares))
    rng = np.random.default_rng(5)
    for m in sr.MODELS:
        d[f'hit_{m}'] = rng.integers(0, 2, n)
        d[f'aucpos_{m}'] = rng.random(n)
    return d


cv_pairs = toy_pairs([0.1] * 3 + [0.2] * 3 + [0.3] * 3 + [0.4] * 3)
q = sr.cutoffs(cv_pairs)
check('cut-offs: the 1/3 and 2/3 quantiles of the CV pairs', np.allclose(q, [0.2, 0.3]))
check('a pair exactly at a cut-off goes to the lower third; missing share counts as 0 (lowest third)',
      list(sr.third_of([0.05, 0.2, 0.25, 0.3, 0.31, np.nan], q)) == [0, 0, 1, 1, 2, 0])
thr = sr.thirds(cv_pairs, 'cv', q)
cnt = thr.drop_duplicates('third').set_index('third').pairs
check('thirds: realised pairs (ties at the cut-off stay in the lower third)', list(cnt) == [6, 3, 3])
check('thirds: the split measures are hit@10 and AUC only, contrasts and levels', set(thr.measure) == {'hit@10', 'AUC'}
      and 'B2 - B1' in set(thr.contrast) and 'B3+H+R+C - B3' in set(thr.contrast) and 'B3+H+R+C - B3+H+R' in set(thr.contrast))
test_pairs = toy_pairs([0.2, 0.25, 0.3, 0.31, 0.01], seed=0)
tt = sr.thirds(test_pairs, 'test', q)                                     # the CV cut-offs, not the test pairs' own quantiles
check('test run: the CV cut-offs are applied unchanged', list(tt.drop_duplicates('third').set_index('third').pairs) == [2, 2, 1]
      and np.allclose(tt.drop_duplicates('third').share_from, [0, 0.2, 0.3]) and not np.allclose(sr.cutoffs(test_pairs), q))
row = thr[(thr.third == 1) & (thr.measure == 'hit@10') & (thr.contrast == 'B1')].iloc[0]
g0 = cv_pairs[cv_pairs.freq_share <= 0.2]
lin = g0.groupby(['lineage', 'seed']).hit_B1.mean().groupby('lineage').mean()
check('thirds: lineage-weighted mean of the pairs of the third', np.isclose(row.value, lin.mean()) and row.n_rows == len(g0))
root = build(tmp / 'f')
for task in (1, 2):
    pos = {run: sr.load(task, folds, name='positives') for run, folds in (('cv', range(sr.NGROUP)), ('test', ['test']))}
    cf, cs = sr.candidate_frequency(task, pos)
    qq = sr.cutoffs(pos['cv'])
    check(f'task {task} candidate_frequency: test uses the CV cut-offs; pairs per third add up to the run\'s pairs',
          all(np.allclose(cs[cs.run == r][['cut_1', 'cut_2']].iloc[0], qq) for r in ('cv', 'test'))
          and all(cs[cs.run == r].positive_pairs.sum() == len(pos[r]) for r in ('cv', 'test')))

# ---- D22 permutation rule, C07 incomplete permutations, C17 formatting (C05, C06, C07, C22) ----
def toy_con(ll=None, **iv):
    """CV contrast rows of the four permutation statistics: Label-AUC intervals iv[g], log-loss intervals ll[g] (default across zero)."""
    rows = []
    for g in 'IHRC':
        a, b = sr.perm_model(g)
        for k, (lo, hi) in (('label_auc', iv.get(g, (-0.01, 0.01))), ('logloss', (ll or {}).get(g, (-0.01, 0.01)))):
            rows.append(dict(run='cv', contrast=f'{a} - {b}', measure=k, value=(lo + hi) / 2, lo=lo, hi=hi))
    return pd.DataFrame(rows)


rl = sr.permutation_rule(1, toy_con(I=(-0.01, 0.002), H=(0.001, 0.01), R=(-0.01, 0.01), C=(-0.01, -0.001)))
check('permutation rule: I always; H, R, C when the CV Label-AUC interval lies entirely above zero (above / across / below)',
      dict(zip(rl.group, rl.run_permutations)) == dict(I=True, H=True, R=False, C=False))
rl2 = sr.permutation_rule(1, toy_con(ll=dict(R=(-0.02, -0.001), C=(0.001, 0.02))))
check('permutation rule (2026-12-02): or when the CV log-loss interval lies entirely below zero (R below, C above, H across: R only)',
      dict(zip(rl2.group, rl2.run_permutations)) == dict(I=True, H=False, R=True, C=False))
check('permutation rule: an interval whose end is exactly 0 does not qualify (Label-AUC lower end, log-loss upper end)',
      not sr.permutation_rule(1, toy_con(H=(0.0, 0.01), ll=dict(H=(-0.01, 0.0)))).set_index('group').run_permutations['H'])

root = build(tmp / 'g', names=True)
t = sr.load(1, range(sr.NGROUP))
lev, con = sr.levels_contrasts(t, sr.MEASURES, 'cv')
gate = sr.rule(1)
la, _ = sr.label_auc_run(1, range(sr.NGROUP), list(sr.MODELS), t)
plev, pcon = sr.primary(t, la, 'cv')
full = sr.permutation_rule(1, pd.concat([pcon, con], ignore_index=True))
cols = ['label_auc', 'label_auc_lo', 'label_auc_hi', 'logloss', 'logloss_lo', 'logloss_hi']
check('the gate (--rule, CV splits only) gives the intervals of the full report',
      full.group.tolist() == gate.group.tolist() and np.allclose(full[cols], gate[cols])
      and full.run_permutations.tolist() == gate.run_permutations.tolist())


write_perm(1, 'I', range(1, 100))
write_perm(1, 'H', range(1, 100), skip={(2, 50)})                          # one permutation missing in one fold
write_perm(1, 'R', range(1, 5))                                            # the stopped run: 4 of 99
write_perm(1, 'C', range(1, 100))                                          # complete, but the rule does not run C
rule_t = pd.DataFrame(dict(group=list('IHRC'), run_permutations=[True, True, True, False]))
perm, nnz = sr.permutation(1, rule_t, STAMP)
st = perm.drop_duplicates('group').set_index('group').status
check('permutation: complete group is reported; a group short of permutations in one fold is "incomplete (98 of 99)"; the stopped run '
      'with 4 is "incomplete (4 of 99)"; a group outside the rule is "not run"',
      st.to_dict() == dict(I='reported', H='incomplete (98 of 99)', R='incomplete (4 of 99)', C='not run'))
check('permutation: no p, null or count for incomplete and not-run groups; no nnz ratios either',
      perm[perm.status != 'reported'][['p', 'null_mean', 'count', 'nnz_ratio_mean']].isna().all().all() and set(nnz.group) == {'I'})
obs = sr.lineage(t[t.seed == 0][['formula', 'lineage', 'seed']].assign(**sr.diff(t[t.seed == 0], 'B2', 'B1')),
                 [f'{k}|B2 - B1' for k in sr.MEASURES], False).value.to_numpy()
nulls = np.array([delta(i) for i in range(1, 100)])
want = []
for k, o in zip(sr.MEASURES, obs):
    cnt = (nulls <= o).sum() if k == 'logloss' else (nulls >= o).sum()
    want.append((1 + cnt) / 100)
got = perm[(perm.group == 'I') & perm.measure.isin([sr.NAMES[k] for k in sr.MEASURES])].set_index('measure').loc[[sr.NAMES[k] for k in sr.MEASURES]]
check('permutation p = (1 + count) / (1 + 99), one-sided, flipped for log loss; count printed',
      np.allclose(got.p, want) and got.permutations.eq(99).all() and got.planned.eq(99).all())
_, la_pt = sr.label_auc_run(1, sr.FOLDS, ['B1', 'B2'], t, seeds=(0,), boot=False)
gl = perm[perm.group == 'I'].set_index('measure')
ok = True
for i, k in enumerate(('label_auc', 'label_auc_w')):
    o = np.mean([la_pt[0, f]['B2'][i] - la_pt[0, f]['B1'][i] for f in sr.FOLDS])
    r = gl.loc[sr.NAMES[k]]
    ok &= (np.isclose(r.observed, o) and np.isclose(r.null_mean, 0.0, atol=1e-9) and np.isclose(r.null_min, delta(1))
           and np.isclose(r.p, (1 + sum(delta(j) >= o for j in range(1, 100))) / 100))
check('permutation Label-AUC (2026-12-02): observed = mean over folds of the split values B2 - B1; null = the refit\'s json value minus '
      'the observed reference of its fold; p one-sided upward, for the macro and the weighted variant', ok)
check('permutation: the null statistic is the permuted model minus the reference (mean over lineages)',
      np.allclose(got.null_mean, 0.0, atol=1e-9) and np.allclose(got.null_min, delta(1)) and np.allclose(got.null_max, delta(99)))
check('permutation: nnz ratio = permuted nnz / observed nnz over folds x permutations', len(nnz) == 5 * 99 and np.allclose(nnz.ratio, 4 / 5))
write_perm(1, 'H', [50], bad_stamp={(2, 50), (3, 50)})                    # fills the gap with files of another code version
perm2, _ = sr.permutation(1, rule_t, STAMP)
check('permutation: files with another stamp are not counted (incomplete, no p)',
      perm2[perm2.group == 'H'].status.eq('incomplete (98 of 99)').all() and perm2[perm2.group == 'H'].p.isna().all())
write_perm(1, 'H', [50])                                                   # now every fold has permutation 50 with the right stamp
perm3, _ = sr.permutation(1, rule_t, STAMP)
check('permutation: a group becomes reported once all 99 files of the right stamp exist',
      perm3[perm3.group == 'H'].status.eq('reported').all())
pf = root / 'simple_t1' / '_work' / 's0_f1' / 'perm' / 'H_007.tsv.gz'                       # V06: a permutation file replaced after its json
keep = pf.read_bytes()
pf.write_bytes(keep + b'x')
perm4, _ = sr.permutation(1, rule_t, STAMP)
pf.write_bytes(keep)
check('permutation: a result file replaced after its json is not counted (V06; incomplete, no p)',
      perm4[perm4.group == 'H'].status.eq('incomplete (98 of 99)').all() and perm4[perm4.group == 'H'].p.isna().all())
md_text = sr.perm_md(1, perm.assign(slope='1.000 / 0.990', intercept='+0.000 / +0.010')[['group', 'statistic', 'measure', 'status', 'direction', 'observed', 'null_mean', 'null_min', 'null_max',
                              'permutations', 'count', 'p', 'nnz_ratio_mean', 'nnz_ratio_min', 'nnz_ratio_max', 'slope', 'intercept']])
check('permutation .md: p printed unsigned with 2 decimals; incomplete and not-run groups are labelled, no +nan',
      '+nan' not in md_text and 'nan' not in md_text and 'incomplete (4 of 99)' in md_text and '| not run |' in md_text
      and f'| {got.p.iloc[0]:.2f} |' in md_text and '+0.0' not in md_text.split('| I |')[1].split('\n')[0].split('|')[-4])
sr.out_dir = lambda task, match='code': root / (f'simple_t{task}' + ('' if match == 'code' else f'_{match}'))
spec = sr.write_rule()
check('--rule writes permutation_rule.tsv and returns the groups for the driver', (root / 'simple_t1' / 'permutation_rule.tsv').exists()
      and (root / 'simple_t2' / 'permutation_rule.tsv').exists() and len(spec.split()) == 2
      and all(x.split(':')[1].startswith('I') for x in spec.split()))
check('--rule checks the stamps of every split (it needs the common stamp) and writes it beside the rule (N-CP-07)',
      all(pv.read(root / f'simple_t{t}' / 'permutation_rule.stamp.json') == STAMP for t in (1, 2)))

# ---- D24: one pipeline, the fixed-100-round sensitivity comes from this run (P04, B17) ----
src = Path(sr.__file__).read_text()
check('the report reads nothing from simple_prev / simple_prev100 and has no old-vs-new comparison',
      'simple_prev' not in src and 'old_vs_new' not in src and 'PREV' not in src)
root = build(tmp / 'h', tasks=(1,))


shift = fx.SHIFT
write_rounds(1, shift)
fv = sr.fixed_vs_early(1, STAMP)
t0 = sr.load(1, range(sr.NGROUP), (0,))
lv = sr.lineage(t0[['formula', 'lineage', 'seed']].assign(x=t0.ndcg_B3), ['x']).value[0]
g = lambda row, arm, meas='ndcg': fv[(fv.row == row) & (fv.arm == arm) & (fv.measure == meas)].iloc[0]
check('fixed vs early: the patience-100 arm is the main run on the same splits, the fixed arm is the 100-round refit, paired '
      'differences patience 100 minus fixed',
      np.isclose(g('B3', 'patience 100').value, lv) and np.isclose(g('B3', 'fixed').value, lv + shift['ndcg'])
      and np.isclose(g('B3', 'patience 100 minus fixed').value, -shift['ndcg']) and np.isclose(g('B3+H+R+C', 'patience 100 minus fixed', 'logloss').value, -shift['logloss']))
check('fixed vs early: levels of B2, B3, B3+H+R+C and the contrasts B3 - B2, B3+H+R+C - B2, B3+H+R+C - B3',
      set(fv.row) == {'B2', 'B3', 'B3+H+R+C', 'B3 - B2', 'B3+H+R+C - B2', 'B3+H+R+C - B3'} and set(fv.arm) == {'fixed', 'patience 100', 'patience 100 minus fixed'}
      and np.isclose(g('B3 - B2', 'patience 100 minus fixed').value, 0))
check('fixed vs early: mean fit seconds of both arms', g('B3', 'fixed').fit_seconds == 3.0 and g('B3', 'patience 100').fit_seconds == 1.0)
for bad, what in (((2, 'B3'), 'a refit with another stamp'), (None, 'a missing refit')):
    write_rounds(1, shift, bad=bad)
    if what == 'a missing refit':
        next((root / 'simple_t1' / '_work' / 's0_f3' / 'rounds').glob('B2_100.json')).unlink()
    try:
        sr.fixed_vs_early(1, STAMP)
        ok = False
    except (RuntimeError, AssertionError) as e:
        ok = ('stamp differs' in str(e)) if bad else ('missing' in str(e))
    check(f'fixed vs early stops on {what}', ok)
write_rounds(1, shift)
rf = root / 'simple_t1' / '_work' / 's0_f2' / 'rounds' / 'B2_100.tsv.gz'
keep_r = rf.read_bytes()
rf.write_bytes(keep_r + b'x')
try:
    sr.fixed_vs_early(1, STAMP)
    ok = False
except RuntimeError as e:
    ok = 'no longer match' in str(e)
rf.write_bytes(keep_r)
check('a fixed-round refit replaced after its json stops the report (V06)', ok)

# ---- D28: the report stops when the stamps of its inputs differ, and writes the common stamp (P05, P12) ----
root = build(tmp / 'i', names=True)
check('common stamp: every split and fit of the four runs carries the same one; it is returned', sr.common_stamp() == STAMP)
for what, path, edit in (('a split of another python', 'done.json', lambda m: m.update(stamp=OTHER)),
                         ('a fit file with another code hash', 'fits/B2.json', lambda m: m.update(stamp=dict(STAMP, code=dict(STAMP['code'], **{
                             next(iter(STAMP['code'])): '0' * 64})))),
                         ('a fit file with another set of loaded files', 'fits/B2.json', lambda m: m.update(stamp=dict(STAMP, code={
                             k: v for k, v in list(STAMP['code'].items())[1:]}))),
                         ('a fit file with no stamp', 'fits/B1.json', lambda m: m.pop('stamp')),
                         ('a split with no stamp', 'done.json', lambda m: m.pop('stamp'))):
    p = root / 'simple_t2_name' / '_work' / 's2_ftest' / path
    keep = p.read_text()
    meta = json.loads(keep)
    edit(meta)
    p.write_text(json.dumps(meta))
    try:
        sr.common_stamp()
        ok = False
    except RuntimeError as e:
        ok = 'differ' in str(e) or 'no provenance stamp' in str(e)
    check(f'the report stops on {what} (also in a match-rule run)', ok)
    p.write_text(keep)
# D28 refined: the commit and the design text are recorded, not compared; the recorded code files are checked against the files now
for what, path, edit in (('a split of another commit', 'done.json', lambda m: m.update(stamp=dict(STAMP, git_commit='older'))),
                         ('a fit file of another design hash', 'fits/B2.json', lambda m: m.update(stamp=dict(STAMP, design_sha256='older')))):
    p = root / 'simple_t2_name' / '_work' / 's2_ftest' / path
    keep = p.read_text()
    meta = json.loads(keep)
    edit(meta)
    p.write_text(json.dumps(meta))
    check(f'the report accepts {what} (the commit and the design text are not compared)', sr.common_stamp()['code'] == STAMP['code'])
    p.write_text(keep)
first = next(iter(STAMP['code']))
STALE = dict(STAMP, code=dict(STAMP['code'], **{first: '0' * 64}))             # a file the fits recorded has another sha256 now
build(tmp / 'i_stale', names=True, stamp=STALE)
try:
    sr.common_stamp()
    ok = False
except RuntimeError as e:
    ok = 'no longer matches' in str(e) and first in str(e)
build(tmp / 'i', names=True)
check('the report stops when a code file the fits recorded has another sha256 now, though all stamps are identical', ok)
gone = root / 'simple_t1' / '_work' / 's1_f2' / 'fits' / 'B3.json'
keep = gone.read_text()
gone.unlink()
try:
    sr.common_stamp()
    ok = False
except AssertionError as e:
    ok = 'no fit file for B3' in str(e)
gone.write_text(keep)
check('the report stops when a model of done.json has no fit file', ok)
# V06: a data file replaced after its json was written is detected (the json lists the sha256 of the files it describes)
for rel, what in (('formulas.tsv.gz', 'a split table'), ('fits/B2.npz', 'a fit file'), ('positives.tsv.gz', 'the positive pairs'),
                  ('formulas_patience50.tsv.gz', 'the patience-50 table')):
    p = root / 'simple_t1' / '_work' / 's1_f2' / rel
    keep = p.read_bytes()
    p.write_bytes(keep + b'x')
    try:
        sr.common_stamp()
        ok = False
    except RuntimeError as e:
        ok = 'no longer match' in str(e) and p.name in str(e)
    p.write_bytes(keep)
    check(f'the report stops when {what} was replaced after the run (V06)', ok)
sr.common_stamp()
sr.write_stamps(STAMP)
rr = json.loads((root / 'simple_t1' / 'report_run.json').read_text())
check('stamp.json written beside the tables of both tasks; report_run.json holds the stamp of the report process (its own code)',
      all(pv.read(root / f'simple_t{t}' / 'stamp.json') == STAMP for t in (1, 2)) and rr['report_git_commit']
      and 'experiments/ktkp_rules/simple_report.py' in rr['report_stamp']['code'] and rr['report_stamp']['inputs'] == {})

# N-CP-03: a main run refuses a dirty tree in the report's own stamp and stops on the outputs of a dirty one; a smoke run does neither
real_dirty = pv.dirty
pv.dirty = lambda root=pv.ROOT: ' M experiments/ktkp_rules/simple_report.py'
sr.SMOKE = False
try:
    sr.write_stamps(STAMP)
    ok = False
except RuntimeError as e:
    ok = 'uncommitted' in str(e)
finally:
    pv.dirty, sr.SMOKE = real_dirty, True
check('the report refuses to stamp itself on a dirty tree in a main run', ok)
build(tmp / 'i_dirty', names=True, stamp=dict(STAMP, git_clean=False))
accepted_in_smoke = sr.common_stamp()['git_clean'] is False
sr.SMOKE = False
try:
    sr.common_stamp()
    ok = False
except RuntimeError as e:
    ok = 'dirty tree' in str(e)
sr.SMOKE = True
check('a smoke run accepts the outputs of a dirty tree; a main run stops on them', accepted_in_smoke and ok)
root = build(tmp / 'i', names=True)

# ---- the whole report on the synthetic runs: every table is written, nothing is NaN where it should not be ----
root = fx.full_run(tmp / 'full')
root_full = root
tabs = {f.name for f in (root / 'simple_t1').glob('*.tsv')}
check('main: the tables of both tasks are written', {'levels.tsv', 'contrasts.tsv', 'calibration.tsv', 'permutation.tsv', 'fixed_vs_early.tsv',
                                                      'frequency_thirds.tsv', 'populations.tsv', 'permutation_rule.tsv', 'sensitivity.tsv'} <= tabs
      and (root / 'simple_t2' / 'tables.md').exists() and (root / 'simple_t2' / 'dose_levels.tsv').exists())
md1 = (root / 'simple_t1' / 'tables.md').read_text()
check('main: tables.md has no separate rounds-diagnostic section (the learning curves are figures)', 'Rounds diagnostic' not in md1 and not (root / 'simple_t1' / 'early_stopping_curve.tsv').exists())
check('main: no NaN cell in tables.md', not [l for l in md1.splitlines() if 'nan' in l.lower()])
check('main: tables.md prints slope and intercept next to log loss, hit@10 for the thirds and the permutation status',
      '| slope | intercept |' in md1 and 'hit@10' in md1 and '| not run |' in md1 and f"| {pd.read_csv(root / 'simple_t1' / 'permutation.tsv', sep=chr(9)).query('status == \"reported\"').p.iloc[0]:.2f} |" in md1 and 'simple_prev' not in md1 and 'Previous run' not in md1)

# ---- tuning (DESIGN 6-1): the table in tables.md; a fit, permutation or fixed-round refit made with another configuration than tuning.tsv chooses is stale ----
import simple_run as sr_run
TU = pd.read_csv(root_full / 'simple_t1' / 'tuning.tsv', sep='\t')                   # as the tune stage wrote it: at_cap = the best round is the last round trained
TR = pd.read_csv(root_full / 'simple_t1' / 'tuning_rounds.tsv', sep='\t')           # the report's: rounds_run, at_cap = training reached the cap (as chosen_rounds.tsv counts it)
sec_t = md1[md1.index('### Tuning'):md1.index('### Rounds chosen by the patience-100 rule')]
ch_ = TR[TR.chosen]
check('main: tables.md has the tuning table: a row per configuration of every model with the chosen one marked, the three values in one cell with the library '
      'default first, the rounds trained, and the counts of configurations that trained to the cap (chosen and all)',
      '| model | part | config | configuration | best_round | rounds_run | stopping_value | chosen | at_cap |' in sec_t and sec_t.count('| chosen |') - 1 == len(ch_) == len(MODELS_T[1])
      and sec_t.count('\n| ') == len(TR) + 1 == 8 * len(MODELS_T[1]) + 1 and '| B1 | ranking | 0 | 1 / 20 / 0 |' in sec_t and sec_t.count('| cap |') == int(TR.at_cap.sum())
      and f'{int(ch_.at_cap.sum())} of the {len(ch_)} chosen configurations and {int(TR.at_cap.sum())} of the {len(TR)} configurations trained to the cap' in sec_t
      and 0 < ch_.at_cap.sum() < len(ch_))
check('main: tuning_rounds.tsv counts at_cap as chosen_rounds.tsv does (training reached the cap: rounds_run >= the cap), not as tuning.tsv does (best round = last round trained): '
      'a configuration that trained to the cap with its best round earlier counts, one whose best round is the last of a short history does not; tuning.tsv itself is untouched',
      list(TR.columns) == [*TU.columns, 'rounds_run'] and (TR.best_round == TU.best_round).all() and (TR.chosen == TU.chosen).all() and np.allclose(TR.stopping_value, TU.stopping_value)
      and (TR.at_cap == (TR.rounds_run >= sr_run.CAP)).all() and (TR.rounds_run >= TR.best_round).all()
      and (TR.at_cap & TR.chosen & (TR.best_round < TR.rounds_run)).any() and (TR.at_cap & ~TU.at_cap).any() and (~TR.at_cap & TU.at_cap).any()
      and int(TR.at_cap.sum()) != int(TU.at_cap.sum()) and not pv.files_changed(root_full / 'simple_t1' / 'tuning.json'))
tu2 = pd.read_csv(root_full / 'simple_t2' / 'tuning.tsv', sep='\t')
dj = json.loads((root_full / 'simple_t2' / '_work' / 's0_f0' / 'done.json').read_text())['models']['B3']
check('main: the Task 2 tuning table has the dose regression\'s part beside the ranking part, one chosen row each; the fits record the chosen configurations',
      set(tu2.part) == {'ranking', 'dose'} and tu2.groupby(['model', 'part']).chosen.sum().eq(1).all() and len(tu2) == 8 * 2 * len(MODELS_T[2])
      and dj['config'] == sr_run.config_of(int(tu2[tu2.chosen & (tu2.model == 'B3') & (tu2.part == 'ranking')].config.iloc[0]))
      and dj['dose_config'] == sr_run.config_of(int(tu2[tu2.chosen & (tu2.model == 'B3') & (tu2.part == 'dose')].config.iloc[0]))
      and dj['config'] != dj['dose_config'])


def stops(fn, *words):
    try:
        fn()
        return False
    except (RuntimeError, AssertionError) as e:
        return all(w in str(e) for w in words)


sr.out_dir = lambda task, match='code': root_full / (f'simple_t{task}' + ('' if match == 'code' else f'_{match}'))
npz_ = root_full / 'simple_t1' / '_work' / 'tune' / 'B3_c0.npz'
keep_npz = npz_.read_bytes()
npz_.write_bytes(keep_npz + b'x')
check('tuning: a stopping history replaced after its json was written stops the table of rounds trained (V06)', stops(lambda: sr.tuning_rounds(1, sr.tuning_table(1)), 'no longer match', 'B3 c0'))
npz_.write_bytes(keep_npz)

rt_ = build(tmp / 'tu', names=True)
sr.set_plan(False)
work_t = rt_ / 'simple_t1' / '_work' / 's0_f0'
dj_path, fj_path = work_t / 'done.json', work_t / 'fits' / 'B3.json'
common_ok = sr.common_stamp()
d0, f0 = dj_path.read_text(), fj_path.read_text()
other_cfg = sr_run.config_of((fx.choice(1, 'B3') + 1) % 8)
dj_ = json.loads(d0)
dj_['models']['B3']['config'] = other_cfg
dj_path.write_text(json.dumps(dj_))
bad_done = stops(sr.common_stamp, 'stale', 'B3', 'tuning.tsv want')
dj_path.write_text(d0)
fj_ = json.loads(f0)
fj_['config'] = other_cfg
fj_path.write_text(json.dumps(fj_))
bad_fit = stops(sr.common_stamp, 'stale', 'fits')
fj_path.write_text(f0)
fx.write_tuning(rt_, 1, moved={('B3', 'ranking'): (fx.choice(1, 'B3') + 1) % 8})            # tuning.tsv now chooses another configuration for B3
bad_moved = stops(sr.common_stamp, 'stale', 'B3')
fx.write_tuning(rt_, 1)
dj2 = json.loads((rt_ / 'simple_t2' / '_work' / 's0_f0' / 'done.json').read_text())
dj2['models']['B3']['dose_config'] = sr_run.config_of((fx.choice(2, 'B3', 'dose') + 1) % 8)
(rt_ / 'simple_t2' / '_work' / 's0_f0' / 'done.json').write_text(json.dumps(dj2))
bad_dose = stops(sr.common_stamp, 'stale', 'B3', 'dose')
fx.write_split(rt_, 2, 0, 0)                                                                      # the fixture's own split again (tuning unchanged): current
dj_ = json.loads(d0)
dj_['models']['B3']['patience'] = sr_run.STOP                                                     # a fit made with another training rule (patience 50)
dj_path.write_text(json.dumps(dj_))
bad_rule = stops(sr.common_stamp, 'stale', 'B3', 'patience 50')
dj_ = json.loads(d0)
del dj_['models']['B3']['cap']                                                                    # a fit that records no rule (trained to the cap, no patience)
dj_path.write_text(json.dumps(dj_))
bad_norule = stops(sr.common_stamp, 'stale', 'B3', 'cap None')
dj_path.write_text(d0)
check('tuning: the report stops on a fit whose configuration differs from tuning.tsv (a done.json entry, a fit json, a moved choice, the dose regression\'s own choice) or that was made with '
      'another training rule (patience 50, no rule recorded) and accepts the fits once they hold the rule and the configuration',
      bad_done and bad_fit and bad_moved and bad_dose and bad_rule and bad_norule and sr.common_stamp() == common_ok)
tp_ = rt_ / 'simple_t1' / 'tuning.tsv'
keep_t = tp_.read_text()
tp_.write_text(keep_t.replace('True', 'False', 1))
changed_tab = stops(sr.common_stamp, 'tuning', 'sha256')
tp_.write_text(keep_t)
fx.write_tuning(rt_, 1, stamp=OTHER)
other_stamp = stops(sr.common_stamp, 'differ')
fx.write_tuning(rt_, 1)
tj_ = rt_ / 'simple_t1' / 'tuning.json'
tj_keep = tj_.read_text()
tp_.unlink()
tj_.unlink()
missing_tab = stops(sr.common_stamp, 'tuning table is missing')
fx.write_tuning(rt_, 1)
check('tuning: the report stops on a tuning table replaced after its json, on one with another stamp than the fits, and on a missing one; it passes again when restored',
      changed_tab and other_stamp and missing_tab and sr.common_stamp() == common_ok)
# a permutation or fixed-round refit made with another configuration than the model's choice is stale: the permutation file is not counted, the rounds file stops the report
fx.write_perm(rt_, 1, 'I', range(1, 100))
pj_path = rt_ / 'simple_t1' / '_work' / 's0_f2' / 'perm' / 'I_007.json'
pj_ = json.loads(pj_path.read_text())
pj_['config'] = other_cfg
pj_path.write_text(json.dumps(pj_))
perm_t, _ = sr.permutation(1, pd.DataFrame(dict(group=list('IHRC'), run_permutations=[True, False, False, False])), STAMP)
check('tuning: a permutation refit made with another configuration than the refitted model\'s choice (B2 for I) is stale: that group is incomplete, not reported',
      perm_t[perm_t.group == 'I'].status.eq('incomplete (98 of 99)').all() and json.loads(pj_path.read_text())['config'] != sr_run.config_of(fx.choice(1, 'B2')))
fx.write_rounds(rt_, 1, fx.SHIFT)
sr.fixed_vs_early(1, STAMP)
rj_path = rt_ / 'simple_t1' / '_work' / 's0_f1' / 'rounds' / 'B3_100.json'
rj_ = json.loads(rj_path.read_text())
rj_['config'] = other_cfg
rj_path.write_text(json.dumps(rj_))
check('tuning: a fixed-round refit made with another configuration than the model\'s choice stops the report', stops(lambda: sr.fixed_vs_early(1, STAMP), 'stale', 'rounds/B3_100'))
root = root_full                                                                                # the later checks work on the run of the whole report
sr.out_dir = lambda task, match='code': root_full / (f'simple_t{task}' + ('' if match == 'code' else f'_{match}'))

# ---- the learning-curve figures (DESIGN 6-1), drawn by the report from the curve files of CV seed 0 fold 0 ----
import re
import simple_figures as sfig
want_figs = {1: ['learning_curves_t1', 'learning_curves_t1_secondary', 'learning_curves_t1_raw'], 2: ['learning_curves_t2', 'dose_curves_t2']}
png_w = lambda f: plt_.imread(f).shape[1]
import matplotlib.pyplot as plt_
ok = True
for task_, names in want_figs.items():
    for name in names:
        png, pdf = root_full / f'simple_t{task_}' / 'figures' / f'{name}.png', root_full / f'simple_t{task_}' / 'figures' / f'{name}.pdf'
        mb = [float(v) for v in re.search(rb'/MediaBox\s*\[([^\]]*)\]', pdf.read_bytes()).group(1).split()]
        ok &= png.stat().st_size > 5000 and pdf.stat().st_size > 5000 and png_w(png) == round(183 / 25.4 * 300) and abs(mb[2] - mb[0] - 183 / 25.4 * 72) < 0.5
check('figures: the report writes learning_curves_t1, learning_curves_t1_secondary, learning_curves_t1_raw (the two raw-structure models), learning_curves_t2 and dose_curves_t2 as png and pdf under '
      'figures/ of the task folder, 183 mm wide', ok and sorted(f.name for f in (root_full / 'simple_t1' / 'figures').glob('*.png')) == ['learning_curves_t1.png', 'learning_curves_t1_raw.png', 'learning_curves_t1_secondary.png'])
curve_files_ = {m: pd.read_csv(root_full / 'simple_t2' / '_work' / 's0_f0' / 'curves' / f'{m}.tsv', sep='\t') for m in MODELS_T[2]}
done2 = json.loads((root_full / 'simple_t2' / '_work' / 's0_f0' / 'done.json').read_text())['models']
for part_, stem, ylab in (('rank', 'probe_rank', 'binary log loss'), ('dose', 'probe_dose', 'L2')):
    rounds_ = {m: (done2[m]['rounds'], done2[m]['rounds_patience50']) if part_ == 'rank' else (done2[m]['dose_rounds'], None) for m in sr.MODELS}
    fg = sfig.draw(stem, list(sr.MODELS), curve_files_, rounds_, part_, tmp / 'figprobe')
    ax = [a_ for a_ in fg.axes if a_.get_visible()]
    ok = len(ax) == len(sr.MODELS) == 10 and [a_.get_title(loc='left') for a_ in ax] == list(sr.MODELS) and ax[0].get_gridspec().get_geometry() == (3, 4)
    ok &= abs(fg.get_figwidth() - 183 / 25.4) < 1e-9 and all(a_.get_xscale() == 'log' for a_ in ax) and ax[0].get_ylabel().startswith(ylab[:2]) and ax[4].get_ylabel().startswith(ylab[:2])
    for a_, m in zip(ax, sr.MODELS):
        cd_ = curve_files_[m][curve_files_[m].part == part_]
        ln = a_.lines
        v = sorted(l.get_xdata()[0] for l in ln if len(l.get_xdata()) == 2 and l.get_xdata()[0] == l.get_xdata()[1])
        data = [l for l in ln if len(l.get_xdata()) != 2 or l.get_xdata()[0] != l.get_xdata()[1]]
        ho = cd_.dropna(subset=['heldout'])
        ok &= (np.array_equal(data[0].get_xdata(), cd_['round']) and np.array_equal(data[0].get_ydata(), cd_.fit) and np.array_equal(data[1].get_ydata(), cd_.es)
               and np.array_equal(data[2].get_xdata(), ho['round']) and np.array_equal(data[2].get_ydata(), ho.heldout)
               and v == sorted([r_ for r_ in rounds_[m] if r_ is not None]) and len(v) == (2 if part_ == 'rank' else 1))
    texts = [t_.get_text() for t_ in fg.legends[0].get_texts()]
    ok &= (any('sampled candidates' in t_ and 'not comparable' in t_ for t_ in texts) if part_ == 'rank' else 'patience-100 round' in texts) and len(texts) == (5 if part_ == 'rank' else 4)
    check(f'figures ({part_}): ten panels on a 3 x 4 grid, one per model in the ladder\'s order, a log round axis, the three curves drawn from the curve file (fitting rows and '
          'early-stopping group every round, the held-out fold at its recorded rounds), vertical lines at the patience-100 round' + (' and the patience-50 round' if part_ == 'rank' else '')
          + ', the legend says what the fitting-row curve measures' if part_ == 'rank' else ', the dose panels name no patience round', ok)
    sfig.plt.close(fg)
fg = sfig.draw('probe_sec', [*sr.SECONDARY, 'B2-equal'], {m: pd.read_csv(root_full / 'simple_t1' / '_work' / 's0_f0' / 'curves' / f'{m}.tsv', sep='\t') for m in [*sr.SECONDARY, 'B2-equal']},
               {m: (11, 4) for m in [*sr.SECONDARY, 'B2-equal']}, 'rank', tmp / 'figprobe')
check('figures: the secondary set has the seven B2-based models and B2-equal, eight panels on a 2 x 4 grid', len([a_ for a_ in fg.axes if a_.get_visible()]) == 8
      and fg.axes[0].get_gridspec().get_geometry() == (2, 4))
sfig.plt.close(fg)
fg = sfig.draw('probe_raw', list(sr.RAW_MODELS), {m: pd.read_csv(root_full / 'simple_t1' / '_work' / 's0_f0' / 'curves' / f'{m}.tsv', sep='\t') for m in sr.RAW_MODELS},
               {m: (11, 4) for m in sr.RAW_MODELS}, 'rank', tmp / 'figprobe')
check('figures: the raw-structure set has the two raw models, two panels in the first row of the grid, titled with the model names',
      [a_.get_title(loc='left') for a_ in fg.axes if a_.get_visible()] == list(sr.RAW_MODELS) and fg.axes[0].get_gridspec().get_geometry() == (1, 4))
sfig.plt.close(fg)
def cap_curves(n, models=sr.MODELS):
    r_ = np.arange(1, n + 1)
    return {m: pd.DataFrame(dict(part='rank', round=r_, fit=0.1 + 1e-4 * r_, es=0.1 + 5e-5 * r_, heldout=np.where(np.isin(r_, [1, 10, 100, 1000, n]), 0.1, np.nan))) for m in models}


fg_cap = sfig.draw('probe_cap', list(sr.MODELS), cap_curves(1000), {m: (100, 50) for m in sr.MODELS}, 'rank', tmp / 'figprobe')
fg_300 = sfig.draw('probe_300', list(sr.MODELS), cap_curves(300), {m: (100, 50) for m in sr.MODELS}, 'rank', tmp / 'figprobe')
im_cap = plt_.imread(tmp / 'figprobe' / 'probe_cap.png')
ink_cols = np.flatnonzero((im_cap[..., :3].min(2) < 0.99).any(0))
g_cap, g_300 = fg_cap.axes[0].get_gridspec(), fg_300.axes[0].get_gridspec()
check('figures: the "1,000" of the last column\'s round axis is not cut at the right edge (the old layout left ink in the last pixel column: "1,00"); the label is there, within the page, '
      'the figure is still 183 mm wide, and a figure whose axes end at 300 rounds keeps the old right margin and every other margin',
      ink_cols.max() < im_cap.shape[1] - 4 and ink_cols.max() > im_cap.shape[1] - 60 and im_cap.shape[1] == round(183 / 25.4 * 300) and abs(fg_cap.get_figwidth() - 183 / 25.4) < 1e-9
      and g_300.right == 0.995 and g_cap.right < g_300.right and (g_cap.left, g_cap.top, g_cap.bottom, g_cap.wspace, g_cap.hspace) == (g_300.left, g_300.top, g_300.bottom, g_300.wspace, g_300.hspace)
      and any(t_.get_text() == '1,000' for ax in fg_cap.axes for t_ in ax.get_xticklabels()))
sfig.plt.close(fg_cap)
sfig.plt.close(fg_300)
for n_long in (3000, 10000):                  # a curve is longer than 1,000 rounds when the patience-100 stop is (the cap is 10,000): the round axis still lays out, "10,000" included
    fg_long = sfig.draw(f'probe_{n_long}', list(sr.MODELS), cap_curves(n_long), {m: (100, 50) for m in sr.MODELS}, 'rank', tmp / 'figprobe')
    im_long = plt_.imread(tmp / 'figprobe' / f'probe_{n_long}.png')
    ink_long = np.flatnonzero((im_long[..., :3].min(2) < 0.99).any(0))
    labels_long = {t_.get_text() for ax in fg_long.axes for t_ in ax.get_xticklabels()}
    check(f'figures: a curve of {n_long:,} rounds lays out like the 1,000-round one: 183 mm wide, no ink at the right edge, the labels 1, 10, 100, 1,000' + (' and 10,000' if n_long == 10000 else '') + ', no tick beyond the curve',
          ink_long.max() < im_long.shape[1] - 4 and im_long.shape[1] == round(183 / 25.4 * 300)
          and {'1', '10', '100', '1,000'} <= labels_long and ('10,000' in labels_long) == (n_long == 10000))
    sfig.plt.close(fg_long)
ink_rows, tops = {}, {}
for n_, models_ in ((2, list(sr.RAW_MODELS)), (8, [*sr.SECONDARY, 'B2-equal']), (10, list(sr.MODELS))):          # a grid of one, two and three rows
    fg_n = sfig.draw(f'probe_rows{n_}', models_, cap_curves(1000, models_), {m: (100, 50) for m in models_}, 'rank', tmp / 'figprobe')
    im_n = plt_.imread(tmp / 'figprobe' / f'probe_rows{n_}.png')
    ink_rows[n_], tops[n_] = np.flatnonzero((im_n[..., :3].min(2) < 0.99).any(1)), fg_n.axes[0].get_gridspec().top
    sfig.plt.close(fg_n)
check('figures: the panel titles are not cut at the top edge of a one-row grid (the raw-structure figure: ink in the first pixel row, "B3-raw" cut), whatever the number of rows; '
      'the top margin gives way only where a title hangs over (the two- and three-row grids keep it)',
      all(r_.min() >= 3 for r_ in ink_rows.values()) and tops[2] < 0.965 and tops[8] == tops[10] == 0.965)
mc = root_full / 'simple_t1' / '_work' / 's0_f0' / 'curves' / 'B3.tsv'
keep_c = mc.read_bytes()
mc.write_bytes(keep_c + b'\n')
try:
    sr.common_stamp()
    ok = False
except RuntimeError as e:
    ok = 'no longer match' in str(e) and 'curves' in str(e)
mc.write_bytes(keep_c)
mc.unlink()
missing_ok = stops(lambda: sr.figures(1), 'learning curves missing', 'B3')
mc.write_bytes(keep_c)
check('figures: a curve file replaced after its fit json stops the report (V06, the fit json lists it), a missing curve file stops the figures', ok and missing_ok and sr.common_stamp() == STAMP)

# ---- C23 u(F) and the rare-herb split, C24 dose populations, C26 contrast sets and arithmetic ----
Wt = sp.csr_matrix(np.array([[0.5, 0.3, 0.2, 0, 0], [0.4, 0, 0, 0.35, 0.25], [0, 0, 0, 0, 1.0]], np.float32))
u3 = sr.outside_u(Wt, np.array([0, 1, 2]), 5)
check('u(F) is the summed dose share of the herbs outside the candidate-herb vocabulary', np.allclose(u3, [0, 0.6, 1.0]))
t1 = sr.load(1, range(sr.NGROUP))
uu = t1[['seed', 'formula']].assign(u=lambda d: np.where(d.formula.str[1:].astype(int) % 4 == 0, 0.0, 0.2 + 0.01 * d.formula.str[1:].astype(int)))
rh, rq = sr.rare_herbs(t1, uu, 'cv')
n0 = int((uu.u <= 0).sum())
sub = rh.drop_duplicates('subgroup').set_index('subgroup')
check('rare-herb split: u = 0 and u > 0 rows add up to every formula-seed row; formulas and lineages counted per subgroup',
      sub.formula_seed_rows['u = 0'] == n0 and sub.formula_seed_rows['u > 0'] == len(t1) - n0
      and sub.formulas['u = 0'] == t1[t1.formula.isin(uu[uu.u <= 0].formula)].formula.nunique()
      and sub.lineages['u > 0'] == t1[t1.formula.isin(uu[uu.u > 0].formula)].lineage.nunique())
check('rare-herb split: the u quartiles are those of the formulas with u > 0 and a missing u is refused',
      rq.rows_u_positive.iloc[0] == len(t1) - n0 and np.isclose(rq['min'].iloc[0], uu.u[uu.u > 0].min())
      and np.isclose(rq.q3.iloc[0], uu.u[uu.u > 0].quantile(.75)))
try:
    sr.rare_herbs(t1, uu.iloc[1:], 'cv')
    ok = False
except Exception:
    ok = True
check('rare-herb split: a held-out formula without u stops the report', ok)
rows = {r for r in rh.row}
check('rare-herb split: levels B2, B3, B3+H+R+C and the DESIGN 6-2 contrasts',
      rows == {'B2', 'B3', 'B3+H+R+C', 'B3 - B2', 'B3+H - B3', 'B3+R - B3', 'B3+C - B3', 'B3+H+R+C - B3'})
dl = sr.load(2, range(sr.NGROUP), name='dose')
lev, _ = sr.levels_contrasts(dl, sr.DOSE_MEASURES, 'cv')
pop = sr.populations(lev, 'cv').set_index('measure')
check('dose populations: Spearman over fewer formulas than overlap (undefined for < 3 herbs or equal shares), counts printed',
      pop.loc['overlap', 'n_rows'] == len(dl) and pop.loc['spearman', 'n_rows'] == dl.spearman_B1.notna().sum() < len(dl))
check('dose tables: levels for the ten models, nested contrasts', set(lev.model) == set(sr.MODELS))

# contrast sets of DESIGN 6-1 and 7, typed from the text
H, R_, C_ = 'B3+H', 'B3+R', 'B3+C'
design_main = [('B2', 'B1'), ('B3', 'B2'), (H, 'B3'), (R_, 'B3'), (C_, 'B3'), ('B3+H+R+C', 'B3+R+C'), ('B3+H+R+C', 'B3+H+C'),
               ('B3+H+R+C', 'B3+H+R'), ('B3+H+R+C', 'B3')]
check('the report\'s main contrasts are exactly those of DESIGN 6-1: B2-B1, B3-B2, B3+g-B3, full minus the model without g, full-B3',
      sr.MAIN == design_main)
edges = [('B3+H', 'B3'), ('B3+R', 'B3'), ('B3+C', 'B3'), ('B3+H+R', 'B3+H'), ('B3+H+R', 'B3+R'), ('B3+H+C', 'B3+H'), ('B3+H+C', 'B3+C'),
         ('B3+R+C', 'B3+R'), ('B3+R+C', 'B3+C'), ('B3+H+R+C', 'B3+H+R'), ('B3+H+R+C', 'B3+H+C'), ('B3+H+R+C', 'B3+R+C')]
check('nested contrasts: B2-B1, B3-B2, every single-group addition between the B3 models (the cube\'s 12 edges), full-B3',
      sorted(sr.NESTED) == sorted([('B2', 'B1'), ('B3', 'B2'), *edges, ('B3+H+R+C', 'B3')]))
check('rare-herb contrasts = DESIGN 6-2 and cutoff contrasts = B2-B1, B3-B2, B3+g-B3, conditional increments, full-B3',
      sr.RARE == [('B3', 'B2'), (H, 'B3'), (R_, 'B3'), (C_, 'B3'), ('B3+H+R+C', 'B3')]
      and sr.CUTC == [('B2', 'B1'), ('B3', 'B2'), (H, 'B3'), (R_, 'B3'), (C_, 'B3'), *design_main[5:8], ('B3+H+R+C', 'B3')])
# commonality on a 2-lineage toy: lineage L1 = formulas a, b; L2 = c, d; one seed
toy = pd.DataFrame(dict(formula=list('abcd'), lineage=['L1', 'L1', 'L2', 'L2'], seed=0))
rng = np.random.default_rng(11)
for m in ['B3', 'B3+H', 'B3+R', 'B3+C', 'B3+H+R', 'B3+H+C', 'B3+R+C', 'B3+H+R+C']:
    toy[f'ndcg_{m}'] = rng.random(4)
cm = sr.commonality(toy, ('ndcg',), 'cv').set_index(['group', 'part']).value
lin = lambda x: x.groupby(toy.lineage).mean().mean()
cond = {g: lin(toy['ndcg_B3+H+R+C'] - toy[f'ndcg_B3+{"+".join(x for x in "HRC" if x != g)}']) for g in 'HRC'}
add = {g: lin(toy[f'ndcg_B3+{g}'] - toy['ndcg_B3']) for g in 'HRC'}
total = lin(toy['ndcg_B3+H+R+C'] - toy['ndcg_B3'])
check('commonality arithmetic: added to B3, conditional increment (full minus without g), their difference, total, total minus sum',
      all(np.isclose(cm[(g, 'added to B3')], add[g]) and np.isclose(cm[(g, 'conditional increment, other two present')], cond[g])
          and np.isclose(cm[(g, 'added minus conditional')], add[g] - cond[g]) for g in 'HRC')
      and np.isclose(cm[('H+R+C', 'added to B3')], total)
      and np.isclose(cm[('H+R+C', 'added minus sum of conditional increments')], total - sum(cond.values())))
toy['ndcg_B2'], toy['ndcg_B2-equal'] = rng.random(4), rng.random(4)
for m in sr.MEASURES[1:]:
    toy[f'{m}_B2'], toy[f'{m}_B2-equal'] = rng.random(4), rng.random(4)
eq = sr.equal_weights(toy, 'cv').set_index(['measure', 'row']).value
check('equal weights: B2 - B2-equal paired per formula and the B2-equal level',
      np.isclose(eq[('ndcg', 'B2 - B2-equal')], lin(toy.ndcg_B2 - toy['ndcg_B2-equal'])) and np.isclose(eq[('ndcg', 'B2-equal')], lin(toy['ndcg_B2-equal'])))
# the auxiliary raw-structure analysis (user decision 11-25): levels of B3, B3-raw, B3+H+R+C, B3+H+R+C-raw and the three contrasts, paired per formula, the same lineage bootstrap
for m in ('B3-raw', 'B3+H+R+C-raw'):
    toy[f'ndcg_{m}'] = rng.random(4)
rl, rc = sr.levels_contrasts(toy, ('ndcg',), 'cv', sr.RAW_LEVELS, sr.RAW_NESTED)
rv = rl.set_index('model').value
rcv = rc.set_index('contrast').value
check('raw-structure analysis: levels of B3, B3-raw, B3+H+R+C, B3+H+R+C-raw and the contrasts B3-raw - B3, B3+H+R+C-raw - B3+H+R+C, B3+H+R+C-raw - B3-raw by the same arithmetic (paired per formula, '
      'equal lineage weights, the same bootstrap draws)',
      sr.RAW_LEVELS == ['B3', 'B3-raw', 'B3+H+R+C', 'B3+H+R+C-raw'] and list(rl.model) == sr.RAW_LEVELS and all(np.isclose(rv[m], lin(toy[f'ndcg_{m}'])) for m in sr.RAW_LEVELS)
      and list(rc.contrast) == [f'{a} - {b}' for a, b in sr.RAW_NESTED] and np.isclose(rcv['B3-raw - B3'], lin(toy['ndcg_B3-raw'] - toy.ndcg_B3))
      and np.isclose(rcv['B3+H+R+C-raw - B3+H+R+C'], lin(toy['ndcg_B3+H+R+C-raw'] - toy['ndcg_B3+H+R+C'])) and np.isclose(rcv['B3+H+R+C-raw - B3-raw'], lin(toy['ndcg_B3+H+R+C-raw'] - toy['ndcg_B3-raw']))
      and (rc.lo <= rc.value).all() and (rc.value <= rc.hi).all() and rc.n_lineages.eq(2).all())
r1 = pd.read_csv(root_full / 'simple_t1' / 'raw_levels.tsv', sep='\t')
r2 = pd.read_csv(root_full / 'simple_t1' / 'raw_contrasts.tsv', sep='\t')
L1 = pd.read_csv(root_full / 'simple_t1' / 'levels.tsv', sep='\t')
L1 = L1[L1.measure.isin(sr.MEASURES)]                    # the per-formula measures (raw_levels.tsv has no primary rows)
md_raw = (root_full / 'simple_t1' / 'tables.md').read_text()
cr1 = pd.read_csv(root_full / 'simple_t1' / 'chosen_rounds.tsv', sep='\t')
rb = cr1[(cr1.run == 'cv') & (cr1.part == 'ranking') & cr1.model.isin(list(sr.RAW_MODELS))].set_index('model')
check('raw-structure analysis in the report: raw_levels.tsv and raw_contrasts.tsv (Task 1 only, CV and test, the four measures) with the same bootstrap and formula sets as levels.tsv; levels of the shared models equal levels.tsv; '
      'tables.md has the two sections with slope and intercept, the chosen and trained rounds and the count of fits that ran into the cap; the raw models are in chosen_rounds.tsv; Task 2 has none',
      set(r1.model) == set(sr.RAW_LEVELS) and set(r1.run) == {'cv', 'test'} and set(r1.measure) == set(sr.MEASURES) and set(r2.contrast) == {f'{a} - {b}' for a, b in sr.RAW_NESTED}
      and np.allclose(r1[r1.model == 'B3'].sort_values(['run', 'measure']).value.to_numpy(), L1[L1.model == 'B3'].sort_values(['run', 'measure']).value.to_numpy())
      and np.allclose(r1[r1.model == 'B3'].sort_values(['run', 'measure']).lo.to_numpy(), L1[L1.model == 'B3'].sort_values(['run', 'measure']).lo.to_numpy())
      and '### Raw-structure models, levels, cv' in md_raw and '### Raw-structure models, nested contrasts (A - B), test' in md_raw and 'B3+H+R+C-raw - B3-raw' in md_raw
      and f'B3-raw: median chosen {rb.loc["B3-raw", "median"]:.0f}, median trained {rb.loc["B3-raw", "median_run"]:.0f}, training ran into the cap in {rb.loc["B3-raw", "at_cap"]} of {rb.loc["B3-raw", "splits"]} splits' in md_raw
      and not any(w in md_raw for w in ('undertrained', 'does not converge', 'under any patience')) and not (root_full / 'simple_t2' / 'raw_levels.tsv').exists() and len(rb) == 2)
pm_ = pd.read_csv(root_full / 'simple_t1' / 'permutation.tsv', sep='\t')
fe_ = pd.read_csv(root_full / 'simple_t1' / 'fixed_vs_early.tsv', sep='\t')
check('raw-structure models have no permutation, no fixed-round refit and no match-rule run: the permutation statistics and the fixed-round rows name none of them, and the name-rule runs hold B1 and B2 only',
      not any('raw' in str(x) for x in (*pm_.statistic, *fe_.row)) and sr.perm_model('H')[0] == 'B3+H' and all('raw' not in sr.perm_model(g)[0] for g in 'IHRC')
      and all('raw' not in m for m in sr.FIXED_MODELS) and list(sr_run.models_of(1, 'name')) == ['B1', 'B2'] and 'B3-raw' in sr_run.models_of(1) and 'B3-raw' not in sr_run.models_of(2))
for task in (1, 2):
    sens = sr.sensitivity(task)
    nm, cd = sr.load(task, range(sr.NGROUP), match='name'), sr.load(task, range(sr.NGROUP))
    want = sr.lineage(nm[['formula', 'lineage', 'seed']].assign(x=nm.ndcg_B2 - nm.ndcg_B1), ['x']).value[0]
    got = sens[(sens.run == 'cv') & (sens.match == 'name') & (sens.measure == 'ndcg')].value.iloc[0]
    check(f'task {task} sensitivity: B2 - B1 under the name rule is computed from the simple_t{task}_name splits; the code rule from the main splits',
          np.isclose(got, want) and set(sens.match) == {'code', 'name'} and np.isclose(
              sens[(sens.run == 'cv') & (sens.match == 'code') & (sens.measure == 'ndcg')].value.iloc[0],
              sr.lineage(cd[['formula', 'lineage', 'seed']].assign(x=cd.ndcg_B2 - cd.ndcg_B1), ['x']).value[0]))
# chosen rounds: median, min, max and splits at the cap, every model of done.json, dose part in Task 2
for task in (1, 2):
    for sd, k, r, rr in ((0, 0, sr_run.CAP - 95, sr_run.CAP), (0, 1, sr_run.CAP, sr_run.CAP), (0, 2, 100, 200)):       # chosen round and the rounds the rule trained (the cap: CAP - 95 + 100 > CAP)
        p = root / f'simple_t{task}' / '_work' / f's{sd}_f{k}' / 'done.json'
        meta = json.loads(p.read_text())
        meta['models']['B1']['rounds'], meta['models']['B1']['rounds_run'] = r, rr
        p.write_text(json.dumps(meta))
    cr = sr.chosen_rounds(task, range(sr.NGROUP), 'cv', list(json.loads(p.read_text())['models']))
    b1 = cr[(cr.model == 'B1') & (cr.part == 'ranking')].iloc[0]
    metas = [json.loads((root / f'simple_t{task}' / '_work' / f's{sd}_f{k}' / 'done.json').read_text()) for sd in range(3) for k in range(5)]
    allr = np.array([x['models']['B1']['rounds'] for x in metas])
    allrun = np.array([x['models']['B1']['rounds_run'] for x in metas])
    check(f'task {task} chosen rounds: median, min, max of the chosen and of the trained rounds and the splits whose training ran into the cap (10,000), from done.json',
          b1['median'] == np.median(allr) and b1['min'] == allr.min() == 12 and b1['max'] == sr_run.CAP == 10_000 and b1.at_cap == 2 and b1.splits == 15
          and b1.median_run == np.median(allrun) and b1.min_run == allrun.min() == 112 and b1.max_run == sr_run.CAP
          and set(cr[cr.part == 'ranking'].model) == set(metas[0]['models']) and (task == 1 or len(cr[cr.part == 'dose']) == len(sr.MODELS)))
    check(f'task {task} chosen rounds: the rounds patience 50 would have chosen (median, min, max of rounds_patience50) next to the patience-100 rounds; none for the dose models',
          (b1[['median_patience50', 'min_patience50', 'max_patience50']] == 3 + len('B1')).all()
          and cr[cr.part == 'dose'][['median_patience50', 'min_patience50', 'max_patience50']].isna().all().all()
          and list(cr.columns) == ['run', 'part', 'model', 'splits', 'median', 'min', 'max', 'median_run', 'min_run', 'max_run', 'median_patience50', 'min_patience50', 'max_patience50', 'at_cap', 'median_seconds'])

# ---- N-DS-04 (D20): slope and intercept next to every log-loss row, in every table, the name-rule runs included ----
def md_tables(text):
    """The Markdown tables of tables.md as (header cells, rows of cells)."""
    out, cur = [], []
    for line in text.splitlines() + ['']:
        if line.startswith('|'):
            cur.append([c.strip() for c in line.strip().strip('|').split('|')])
        elif cur:
            out.append((cur[0], cur[2:]))
            cur = []
    return out


bad = []
for task in (1, 2):
    for run_tab in md_tables((root_full / f'simple_t{task}' / 'tables.md').read_text()):
        head, rows = run_tab
        if 'n_rows' in head:                                              # counts of formulas and lineages, not values
            continue
        has = 'log loss (bits)' in head or ('measure' in head and any(r[head.index('measure')] == 'log loss (bits)' for r in rows))
        if has and not (any(h.startswith('slope') for h in head) and any(h.startswith('intercept') for h in head)):
            bad.append((task, head[:3]))
check('every table with a log-loss column or row also has slope and intercept columns (D20; no threshold)', not bad and len(md_tables(md1)) > 10)
fvt = pd.read_csv(root_full / 'simple_t1' / 'fixed_vs_early.tsv', sep='\t')
cn = pd.read_csv(root_full / 'simple_t1' / 'calibration_name.tsv', sep='\t')
ptt = pd.read_csv(root_full / 'simple_t1' / 'permutation.tsv', sep='\t')
check('the name-rule runs are calibrated too (calibration_name.tsv: B1 and B2), the fixed-round refits and permutations carry slope and intercept of their models',
      set(cn.model) == {'B1', 'B2'} and set(cn.run) == {'cv', 'test'} and fvt[fvt.arm == 'fixed'].slope.str.contains('0.900').all()
      and fvt[fvt.arm == 'patience 100 minus fixed'].slope.isna().all() and ptt.slope.notna().all() and ptt.slope.str.contains(' / ').all())

# ---- DESIGN 6-1: the patience-50 sensitivity tables, built like levels.tsv and contrasts.tsv from formulas_patience50.tsv.gz ----
for task in (1, 2):
    d = root_full / f'simple_t{task}'
    L50, C50, K50 = (pd.read_csv(d / f'patience50_{n}.tsv', sep='\t') for n in ('levels', 'contrasts', 'calibration'))
    L0, C0, K0 = (pd.read_csv(d / f'{n}.tsv', sep='\t') for n in ('levels', 'contrasts', 'calibration'))
    idx = lambda m: 1 + MODELS_T[task].index(m)
    lvl = L50.merge(L0, on=['run', 'model', 'measure'], suffixes=('', '_main'))
    sh = np.array([fx.P50_SHIFT[r.measure] * idx(r.model) for r in lvl.itertuples()])
    ok_lev = (len(L50) == len(sr.P50_MODELS) * len(sr.MEASURES) * 2 == len(lvl) and set(L50.model) == set(sr.P50_MODELS)
              and set(L50.measure) == set(sr.MEASURES) and set(L50.run) == {'cv', 'test'}
              and np.allclose(lvl.value, lvl.value_main + sh) and np.allclose(lvl.lo, lvl.lo_main + sh) and np.allclose(lvl.hi, lvl.hi_main + sh)
              and (lvl[['n_rows', 'n_formulas', 'n_lineages']].to_numpy() == lvl[['n_rows_main', 'n_formulas_main', 'n_lineages_main']].to_numpy()).all())
    con = C50.merge(C0, on=['run', 'contrast', 'measure'], suffixes=('', '_main'))
    shc = np.array([fx.P50_SHIFT[r.measure] * (idx(r.contrast.split(' - ')[0]) - idx(r.contrast.split(' - ')[1])) for r in con.itertuples()])
    ok_con = (len(C50) == len(sr.P50_NESTED) * len(sr.MEASURES) * 2 == len(con) and set(C50.contrast) == {f'{a} - {b}' for a, b in sr.P50_NESTED}
              and set(C50.contrast) == {'B2 - B1', 'B3 - B2', 'B3+H - B3', 'B3+R - B3', 'B3+C - B3', 'B3+H+R+C - B3'}
              and np.allclose(con.value, con.value_main + shc) and np.allclose(con.lo, con.lo_main + shc) and np.allclose(con.hi, con.hi_main + shc))
    check(f'task {task} patience-50 tables: the levels of B1, B2, B3, B3+H, B3+R, B3+C, B3+H+R+C and the contrasts B2 - B1, B3 - B2, B3+g - B3, B3+H+R+C - B3, '
          'CV and test, are the main tables\' values moved by the fixture\'s shifts: same formulas, lineages and bootstrap draws', ok_lev and ok_con)
    check(f'task {task} patience-50 tables: no NaN in value, interval or counts', not L50[['value', 'lo', 'hi', 'n_rows', 'n_lineages']].isna().any().any()
          and not C50[['value', 'lo', 'hi', 'n_rows', 'n_lineages']].isna().any().any())
    kk = K50.merge(K0, on=['run', 'model'], suffixes=('', '_main'))
    check(f'task {task} patience-50 calibration: the seven models, slope and intercept from calibration_check_patience50 (not the main run\'s)',
          set(K50.model) == set(sr.P50_MODELS) and len(K50) == 14 and (kk.slope - kk.slope_main > 0.2).all() and not K50[['slope', 'intercept']].isna().any().any())
    md_ = (d / 'tables.md').read_text()
    heads = [l for l in md_.splitlines() if l.startswith('### Patience-50')]
    check(f'task {task} tables.md: patience-50 levels and contrasts for CV and test, with slope and intercept',
          heads == ['### Patience-50 sensitivity: levels, cv', '### Patience-50 sensitivity: nested contrasts (A - B), cv',
                    '### Patience-50 sensitivity: levels, test', '### Patience-50 sensitivity: nested contrasts (A - B), test']
          and 'B3+H+R+C - B3' in md_[md_.index('### Patience-50 sensitivity: nested'):] and not [l for l in md_.splitlines() if 'nan' in l.lower() and l.startswith('|')])
    cr_ = pd.read_csv(d / 'chosen_rounds.tsv', sep='\t')
    check(f'task {task} chosen_rounds.tsv: the patience-50 rounds beside the patience-100 rounds, the rounds trained and the count of splits that ran into the cap',
          {'median_run', 'min_run', 'max_run', 'median_patience50', 'min_patience50', 'max_patience50', 'at_cap'} <= set(cr_.columns)
          and 'median_patience50' in md_[md_.index('### Rounds chosen by the patience-100 rule'):md_.index('### Rounds chosen by the patience-100 rule') + 900]
          and 'median_run' in md_[md_.index('### Rounds chosen by the patience-100 rule'):md_.index('### Rounds chosen by the patience-100 rule') + 900])
t_ = sr.load(1, range(sr.NGROUP))
t50_ = sr.load(1, range(sr.NGROUP), name='formulas_patience50')
sr.check_patience50(t_, t50_, 1)
bad_ok = []
for name, edit in (('a formula dropped', lambda d: d.iloc[1:]), ('formulas in another order', lambda d: d.iloc[::-1]),
                   ('another documented count', lambda d: d.assign(documented=d.documented + 1)), ('a model column missing', lambda d: d.drop(columns='ndcg_B2'))):
    try:
        sr.check_patience50(t_, edit(t50_.copy()), 1)
        bad_ok.append(False)
    except AssertionError as e:
        bad_ok.append('same order' in str(e))
check('the report stops when formulas_patience50 does not hold the formulas and columns of formulas.tsv.gz (a formula dropped, another order, another count, a missing column)',
      all(bad_ok))
check('the patience-50 table of the match-rule runs does not exist (the sensitivity is for the main match rule)',
      not any((root_full / 'simple_t1_name' / '_work').glob('*/formulas_patience50.tsv.gz'))
      and all('rounds_patience50' not in json.loads(p.read_text())['models']['B1'] for p in (root_full / 'simple_t1_name' / '_work').glob('*/done.json')))

# ---- V04: a smoke run covers the smoke split set only; a main run still requires every split ----
sroot = fx.full_run(tmp / 'smoke', smoke=True)
stabs = {f.name for f in (sroot / 'simple_t1').glob('*.tsv')}
slev = pd.read_csv(sroot / 'simple_t1' / 'levels.tsv', sep='\t')
sperm = pd.read_csv(sroot / 'simple_t1' / 'permutation.tsv', sep='\t')
smd = (sroot / 'simple_t1' / 'tables.md').read_text()
check('smoke: the report runs on CV seed 0 fold 0 of both tasks and the match-rule runs: every table is written, no test rows, no test section',
      {'levels.tsv', 'contrasts.tsv', 'calibration.tsv', 'permutation.tsv', 'fixed_vs_early.tsv', 'frequency_thirds.tsv', 'sensitivity.tsv'} <= stabs
      and set(slev.run) == {'cv'} and smd.startswith('**Smoke run') and not md1.startswith('**Smoke') and '### Levels, cv' in smd and '### Levels, test' not in smd and (sroot / 'simple_t2' / 'dose_levels.tsv').exists())
check('smoke: two permutations per group are planned and reported for I (status reported, planned 2)',
      sr.NPERM == 2 and sperm[sperm.group == 'I'].status.eq('reported').all() and sperm.planned.eq(2).all())
sr.set_plan(False)
try:
    sr.common_stamp()
    ok = False
except AssertionError as e:
    ok = 'splits not done' in str(e)
check('a main run on the smoke outputs stops: it still requires every split', ok and sr.NPERM == 99 and sr.SEEDS == (0, 1, 2) and sr.SPLIT_KEYS == (0, 1, 2, 3, 4, 'test'))
sr.set_plan(True)
check('smoke: the plan is the smoke split set (CV seed 0 fold 0, no test) with 2 permutations',
      sr.SEEDS == (0,) and sr.FOLDS == (0,) and sr.RUNS == (('cv', (0,)),) and sr.SPLIT_KEYS == (0,) and sr.NPERM == 2)
sr.set_plan(False)

n1 = tmp / 'n1.tsv'                                                     # audit N1: 0.02335045 -> 6 decimals 0.023350 -> 0.0233
sr.write_table(pd.DataFrame(dict(value=[0.02335045], n=[3])), n1)
check('tables keep 10 significant digits: a value rounded again from the tsv equals the full value rounded once (tables.md)',
      f"{pd.read_csv(n1, sep=chr(9)).value[0]:.4f}" == f'{0.02335045:.4f}' == '0.0234')
# ---- DESIGN 6-3: order effects of I, K, H, R, C (the 32 subset models) ----
from itertools import combinations as _comb
_subsets = [S for n in range(6) for S in _comb('IKHRC', n)]
check('order: the 32 subsets of I, K, H, R, C are 32 distinct fitted Task 1 models (MODELS, SECONDARY, ORDER)',
      len({sr.subset_model(S) for S in _subsets}) == 32 and all(sr.subset_model(S) in sr_run.models_of(1) for S in _subsets)
      and sr.subset_model(()) == 'B1' and sr.subset_model('IK') == 'B3' and sr.subset_model('IH') == 'B2+H' and sr.subset_model('KHC') == 'B1+K+H+C'
      and sr_run.ORDER['B1+K+R'] == ('K', 'R', 'U'))


def _game(v, n=6):
    """formula rows (2 lineages) whose value of model S is v(S) for measure ndcg (the other measures 0)."""
    t = pd.DataFrame(dict(formula=[f'f{i}' for i in range(n)], lineage=[f'L{i % 2}' for i in range(n)], seed=0))
    return pd.concat([t, pd.DataFrame({f'{k}_{sr.subset_model(S)}': (v(set(S)) if k == 'ndcg' else 0.0) + np.zeros(n) for S in _subsets for k in sr.MEASURES})], axis=1)


a = dict(I=0.4, K=0.3, H=0.2, R=0.1, C=0.0)
oe = sr.order_effects(_game(lambda S: sum(a[g] for g in S)), sr.MEASURES, 'cv').query('measure == "ndcg"').set_index(['group', 'part']).value
check('order: an additive measure gives each group its own effect at every size and as its Shapley value',
      all(np.isclose(oe[(g, p)], a[g]) for g in a for p in ['size 0', 'size 1', 'size 2', 'size 3', 'size 4', 'Shapley']))
oe = sr.order_effects(_game(lambda S: float(bool(S & {'K', 'H'}))), sr.MEASURES, 'cv').query('measure == "ndcg"').set_index(['group', 'part']).value
check('order: two groups with the same information gain 1 when added first, 0 when added last, and share it (Shapley 1/2 each; 0 for the others)',
      np.isclose(oe[('K', 'size 0')], 1) and np.isclose(oe[('K', 'size 4')], 0) and np.isclose(oe[('K', 'Shapley')], 0.5)
      and np.isclose(oe[('H', 'Shapley')], 0.5) and all(np.isclose(oe[(g, 'Shapley')], 0) for g in 'IRC'))
oe = sr.order_effects(_game(lambda S: float(len(S) >= 2) + 0.1 * ('I' in S)), sr.MEASURES, 'cv').query('measure == "ndcg"')
check('order: the five Shapley values add up to B3+H+R+C - B1 (efficiency; the report asserts it per formula)',
      np.isclose(oe[oe.part == 'Shapley'].value.sum(), 1.1))
O = pd.read_csv(root_full / 'simple_t1' / 'order_effects.tsv', sep='\t')
check('main: order_effects.tsv of Task 1 (5 groups x 6 parts x (3 primary + 4 per-formula measures), CV and test) and its section in tables.md; none for Task 2',
      len(O) == 5 * 6 * 7 * 2 and set(O.run) == {'cv', 'test'} and set(O.measure) == {*sr.PRIMARY, *sr.MEASURES} and '### Order of the groups I, K, H, R, C' in md1
      and not (root_full / 'simple_t2' / 'order_effects.tsv').exists())
# the primary measures (2026-12-02): order effects from the models' values per bootstrap draw (point + draws), efficiency per draw
gv = {(k, sr.subset_model(S)): np.array([sum(a[g] for g in S), len(S) >= 2, 0.1 * ('I' in S) + len(S) ** 2]) * (1 + i) for i, k in enumerate(sr.PRIMARY) for S in _subsets}
od = sr.order_effects_draws(_game(lambda S: 0.0), gv, 'cv').set_index(['measure', 'group', 'part'])
check('order (primary measures, per draw): additive draw gives each group its own effect; Shapley values add up to the full model - B1 in every draw (the value column is the point)',
      all(np.isclose(od.loc[('label_auc', g, 'Shapley'), 'value'], a[g]) for g in sr.GROUPS)
      and np.isclose(od.xs('dev_r2', level='measure').xs('Shapley', level='part').value.sum(), 3 * sum(a.values()))
      and len(od) == 3 * 5 * 6 and od.n_lineages.eq(2).all())

# ---- DESIGN 7: nDCG and Recall at 50 and 100 from the ranks, a cutoff only below every split's candidate count ----
check('cutoffs: k is reported only below every split\'s candidate count (25 candidates: 5, 10, 20; 955: up to 100)',
      sr.cut_measures([25, 30]) == ('ndcg5', 'ndcg', 'ndcg20', 'recall5', 'recall', 'recall20')
      and sr.cut_measures([955, 1200])[-2:] == ('recall50', 'recall100') and len(sr.cut_measures([955])) == 10)
_t = sr.load(1, range(sr.NGROUP), base=root_full / 'simple_t1')
_p = sr.load(1, range(sr.NGROUP), name='positives', base=root_full / 'simple_t1')
_d = sr.with_deep_cutoffs(_t, _p, ['B1', 'B3'], ks=(NC,))
_n10, _r10 = sr.at_k(_t.set_index(['seed', 'formula']), _p, 'B3', 10)
check('cutoffs: at_k at 10 equals the stored nDCG@10 and Recall@10; at every candidate (k = the candidate count) Recall = relevant / documented',
      np.allclose(_n10, _t.ndcg_B3) and np.allclose(_r10, _t.recall_B3)
      and np.allclose(_d[f'recall{NC}_B3'], _t.relevant / _t.documented) and np.allclose(_d[f'recall{NC}_B1'], _t.relevant / _t.documented))
CLv = pd.read_csv(root_full / 'simple_t1' / 'cutoff_levels.tsv', sep='\t')
check('main: the cutoff tables hold the cutoffs below the fixture\'s 25 candidates only (no @50, @100)',
      set(CLv.measure) == {'ndcg5', 'ndcg', 'ndcg20', 'recall5', 'recall', 'recall20'})
_f = pd.DataFrame(dict(formula=['a', 'b'], lineage='L', seed=0, documented=[4, 3], relevant=[2, 3]))
_n = pd.Series([10, 10], index=pd.MultiIndex.from_tuples([(0, 'a'), (0, 'b')], names=['seed', 'formula']))
_r = sr.with_reference(_f, _n, ('ndcg5', 'ndcg', 'ndcg20', 'recall5', 'recall', 'recall20')).iloc[0]
_disc = lambda m: sum(1 / np.log2(r + 1) for r in range(1, m + 1))
check('references by hand (DESIGN 7): 2 candidate positives of 4 documented among 10 candidates; ceiling = both first, random = 2/10 of '
      'the top-k discount sum; Recall at k >= the candidates = relevant / documented for both',
      np.isclose(_r.ndcg_ceiling, _disc(2) / _disc(4)) and np.isclose(_r.ndcg_random, 0.2 * _disc(10) / _disc(4))
      and np.isclose(_r.ndcg5_random, 0.2 * _disc(5) / _disc(4)) and np.isclose(_r.recall5_random, 2 * 5 / 10 / 4)
      and np.isclose(_r.recall_ceiling, 0.5) and np.isclose(_r.recall20_random, 0.5) and np.isclose(_r.recall5_ceiling, 0.5))
_rng = np.random.default_rng(0)
_mc = pd.DataFrame([dict(seed=i, formula='a', rank_X=r) for i in range(4000) for r in _rng.permutation(10)[:2] + 1])
_fm = pd.DataFrame(dict(seed=range(4000), formula='a', documented=4)).set_index(['seed', 'formula'])
check('references: random equals the mean of at_k over random orders of the candidates (4,000 draws)',
      abs(sr.at_k(_fm, _mc, 'X', 5)[0].mean() - _r.ndcg5_random) < 0.01 and abs(sr.at_k(_fm, _mc, 'X', 5)[1].mean() - _r.recall5_random) < 0.01)
_rk = pd.read_csv(root_full / 'simple_t1' / 'ranks.tsv', sep='\t')
check('main: the cutoff levels have the random and ceiling rows, random below every model and ceiling above; ranks.tsv per model and run',
      {'random', 'ceiling'} <= set(CLv.model)
      and all(CLv[(CLv.model == 'random') & (CLv.measure == k)].value.iloc[0] < CLv[(CLv.model == 'ceiling') & (CLv.measure == k)].value.iloc[0]
              for k in ('ndcg', 'recall'))
      and set(_rk.model) == set(sr.MODELS) and set(_rk.run) == {r for r, _ in sr.RUNS} and (_rk.candidates == NC).all()
      and '### Rank of the documented candidates, cv' in (root_full / 'simple_t1' / 'tables.md').read_text())

# DESIGN 7 (user point 2026-12-02): coverage = documented items that are candidates / all documented items, per formula, then the lineage summary
_tc = pd.DataFrame(dict(formula=list('abc'), lineage=['L1', 'L1', 'L2'], seed=0, relevant=[1, 0, 2], documented=[2, 1, 2]))
_cv = sr.coverage(_tc, 'cv').iloc[0]
_L = pd.read_csv(root_full / 'simple_t1' / 'levels.tsv', sep='\t')
check('coverage by hand: formulas .5, 0 (L1) and 1 (L2) -> lineage means .25 and 1 -> .625; model all, measure coverage; levels.tsv holds it for CV and test, '
      'between 0 and 1; tables.md names it',
      np.isclose(_cv.value, .625) and _cv.model == 'all' and _cv.measure == 'coverage' and _cv.n_lineages == 2 and _cv.lo <= _cv.value <= _cv.hi
      and set(_L[_L.measure == 'coverage'].run) == {'cv', 'test'} and _L[_L.measure == 'coverage'].value.between(0, 1).all()
      and 'Coverage (every model)' in (root_full / 'simple_t1' / 'tables.md').read_text())

# DESIGN 7 (2026-12-02): the rank percentile, median of 100 x rank / the candidates of the row's split
_pos = pd.DataFrame(dict(seed=[0, 0, 1, 1], formula=['a', 'b', 'a', 'a'], rank_X=[1, 30, 10, 40]))
_n = pd.Series([10, 100, 50], index=pd.MultiIndex.from_tuples([(0, 'a'), (0, 'b'), (1, 'a')], names=['seed', 'formula']))
_rr = sr.ranks(_pos, _n, ['X'], 'cv').iloc[0]
check('ranks: median_percentile = median of 100 x rank / candidates of the split (10, 30, 20, 80 -> 25)', np.isclose(_rr.median_percentile, 25)
      and np.isclose(_rr['median'], 20) and 'median_percentile' in _rk.columns and _rk.median_percentile.between(0, 100).all())
# Deviance R2 (DESIGN 7, 2026-12-02): 1 - LL(model) / LL(B1), LL the lineage summary of the per-formula log loss; a contrast A - B is
# (LL(B) - LL(A)) / LL(B1); both recomputed under each bootstrap draw (two lineages: L1 holds a, b; L2 holds c, d)
toy_ll = pd.DataFrame(dict(formula=list('abcd'), lineage=['L1', 'L1', 'L2', 'L2'], seed=0, logloss_B1=[4., 4, 2, 2], logloss_B2=[2., 2, 2, 2], logloss_B3=[1., 1, 2, 2]))
la_toy = {m: dict(label_auc=np.full(2001, v), label_auc_w=np.full(2001, v + .05)) for m, v in (('B1', .5), ('B2', .6), ('B3', .7))}
pl_, pc_ = sr.primary(toy_ll, la_toy, 'cv', models=('B1', 'B2', 'B3'), nested=(('B2', 'B1'), ('B3', 'B2')))
dv_ = pl_[pl_.measure == 'dev_r2'].set_index('model').value
dc_ = pc_[pc_.measure == 'dev_r2'].set_index('contrast')
W_ = sr.draws(2)
ll1_, ll3_ = W_ @ [4, 2] / W_.sum(1), W_ @ [1, 2] / W_.sum(1)                # LL(B2) = 2 in every draw
d32 = (2 - ll3_) / ll1_
check('Deviance R2 by hand: LL(B1) = 3, LL(B2) = 2, LL(B3) = 1.5 -> R2 0, 1/3, 1/2; B3 - B2 = (2 - 1.5) / 3 = 1/6; its interval the percentiles of (LL(B2) - LL(B3)) / LL(B1) over the draws',
      np.allclose(dv_[['B1', 'B2', 'B3']], [0, 1 / 3, 0.5]) and np.isclose(dc_.loc['B3 - B2', 'value'], 1 / 6)
      and np.isclose(dc_.loc['B3 - B2', 'lo'], np.percentile(d32, 2.5)) and np.isclose(dc_.loc['B3 - B2', 'hi'], np.percentile(d32, 97.5))
      and np.isclose(dc_.loc['B2 - B1', 'value'], 1 / 3) and pl_[pl_.measure == 'dev_r2'].n_lineages.eq(2).all())
check('primary rows: Label-AUC and its weighted variant pass through as levels and differences of the draws',
      np.isclose(pl_.set_index(['measure', 'model']).value[('label_auc', 'B2')], .6) and np.isclose(pc_.set_index(['measure', 'contrast']).value[('label_auc_w', 'B3 - B2')], .1))

# ---- DESIGN 6-4: the IPC label level (--ipc): Task 1 alone, no match-rule run, the same tables ----
_saved = (sr.TASKS, sr.MATCHES, sr.LABEL, sr.out_dir, sr.outside_share)
sr.TASKS, sr.MATCHES, sr.LABEL = (1,), ('code',), 'ipc'
sr.set_plan(False)
root = build(tmp / 'ipc', tasks=(1,))
fx.write_rounds(root, 1, fx.SHIFT)
fx.write_perm(root, 1, 'I', range(1, sr.NPERM + 1))
sr.outside_share = lambda run, folds: pd.concat([pd.read_csv(root / 'simple_t1' / '_work' / f's{sd}_f{k}' / 'formulas.tsv.gz', sep='\t', usecols=['formula'])
                                                 .assign(seed=sd, u=lambda d: np.where(np.arange(len(d)) % 3 == 0, 0.0, 0.1)) for sd in sr.SEEDS for k in folds], ignore_index=True)
sr.main()
mdi = (root / 'simple_t1' / 'tables.md').read_text()
check('IPC level: the report covers Task 1 without match-rule runs (no sensitivity table or section, no name calibration), says so, '
      'and writes the main, order and permutation tables', 'IPC label level (DESIGN 6-4)' in mdi and 'by listed-indication match rule' not in mdi
      and not (root / 'simple_t1' / 'sensitivity.tsv').exists() and not (root / 'simple_t1' / 'calibration_name.tsv').exists()
      and not (root / 'simple_t2').exists() and all((root / 'simple_t1' / f).exists() for f in ('levels.tsv', 'order_effects.tsv', 'permutation.tsv')))
sr.TASKS, sr.MATCHES, sr.LABEL, sr.out_dir, sr.outside_share = _saved
check('IPC level: simple_run.out_dir is results/simple_t1_ipc under --ipc, refuses Task 2 and the name rule there; analysis_static reads the same flag',
      __import__('subprocess').run([sys.executable, '-c', 'import sys; sys.argv.append("--ipc"); import simple_run as r; '
                                    'assert r.out_dir(1).name == "simple_t1_ipc"\n'
                                    'for a in ((2,), (1, "name")):\n'
                                    '    try: r.out_dir(*a); raise SystemExit(1)\n'
                                    '    except AssertionError: pass'], cwd=Path(sr.__file__).parent).returncode == 0
      and sr_run.LABEL == 'code' and sr_run.out_dir(1).name == 'simple_t1' and sr_run.out_dir(2, 'name').name == 'simple_t2_name')

fails = [n for n, ok in checks if not ok]
for n, ok in checks:
    print('PASS' if ok else 'FAIL', n)
print(f'{len(checks) - len(fails)} PASS, {len(fails)} FAIL')
sys.exit(1 if fails else 0)
