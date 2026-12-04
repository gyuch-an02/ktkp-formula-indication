#!/usr/bin/env python3
"""Tests of simple_summary.py on the synthetic runs of report_fixture.py (the whole report is run first): every number comes from a
report table, a missing section or row stops the summary with a clear error, the stamps are checked, and no number is typed in
the source.

    python test_simple_summary.py     (exit code 1 on any failure)
"""
import ast
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import provenance as pv
import report_fixture as fx
import simple_report as rep
import simple_run as sr
import simple_summary as ss

checks = []
rep.SMOKE = sr.SMOKE = True        # the tests run on any tree (a main run refuses a dirty one: tested with a mocked dirty tree below)


def check(name, ok):
    checks.append((name, bool(ok)))


tmp = Path(tempfile.mkdtemp(prefix='summary_test_'))
root = fx.full_run(tmp / 'full', ipc=True)
doc = ss.build(root)
lines = doc.splitlines()
heads = [l for l in lines if re.match(r'## \d+\. ', l)]
check('every section of the plan is in the document, numbered in order', [h.split('. ', 1)[1] for h in heads] == list(ss.TITLES.values())
      and [int(h[3:].split('.')[0]) for h in heads] == list(range(1, len(ss.TITLES) + 1)))
n = {k: i + 1 for i, k in enumerate(ss.TITLES)}
check('cross-references use the actual section numbers', f'표는 {n["rounds"]}절' in doc and f'{n["perm"]}절)' in doc and f'({n["calib"]}절)' in doc)

# numbers come from the tables
T1 = ss.Task(root, 1)
c = ss.one(T1.contrasts, run='cv', contrast='B2 - B1', measure='ndcg')
check('headline: the B2 - B1 nDCG@10 contrast is the cell of contrasts.tsv', f'{c.value:+.4f} [{c.lo:+.4f}, {c.hi:+.4f}]' in doc)
lv = ss.one(T1.levels, run='test', model=sr.FULL, measure='auc')
check('headline: a level of the test run is the cell of levels.tsv', f'{lv.value:.4f} [{lv.lo:.4f}, {lv.hi:.4f}]' in doc)
# DESIGN 7 (user point 2026-12-02): the first line of every task/run summary holds the coverage (levels.tsv, model all) and the random/ceiling references
check('headline: the first line of each task/run summary is the coverage cell of levels.tsv, next to the random and ceiling references, before the primary measures',
      all(ss.cell(ss.one(T.levels, run=run, model='all', measure='coverage'), False) in ss.headline(T, run).splitlines()[0]
          and '(coverage)' in ss.headline(T, run).splitlines()[0] and '무작위' in ss.headline(T, run).splitlines()[0]
          and ss.headline(T, run).splitlines()[1].startswith('- 주 척도 ')
          for T in (T1, ss.Task(root, 2), ss.Task(root, 1, 'simple_t1_ipc')) for run in ('cv', 'test')))
ll = ss.one(T1.contrasts, run='cv', contrast='B3 - B2', measure='logloss')
check('headline: log loss differences with six decimals', f'{ll.value:+.6f} [{ll.lo:+.6f}, {ll.hi:+.6f}]' in doc)
perm = ss.one(T1.permutation, group='I', measure=rep.NAMES['label_auc'])
perm_ll = ss.one(T1.permutation, group='I', measure=rep.NAMES['logloss'])
check('permutation line: the two primary measures (Label-AUC, log loss; 2026-12-02): observed, null mean, count and p of the reported group; groups not reported say why',
      f'{perm.measure} 관측 {perm.observed:+.4f}, 섞은 것의 평균 {perm.null_mean:+.4f}' in doc and f'p = {perm.p:.2f}' in doc
      and f'{perm_ll.measure} 관측 {perm_ll.observed:+.4f}, 섞은 것의 평균 {perm_ll.null_mean:+.4f}' in doc
      and ('돌리지 않았다' in doc or '끝나지 않았다' in doc))
check('permutation line: the numbers after the null mean are its range, labelled so, not a bracket that reads as an interval (audit N2)',
      f'섞은 것의 평균 {perm.null_mean:+.4f} (범위 {perm.null_min:+.4f} ~ {perm.null_max:+.4f})' in doc
      and f'섞은 것의 평균 {perm.null_mean:+.4f} [' not in doc)
check('dose line: Task 2 B3 - B2 is the query-indication indicator, and every value says its run (audit N3)',
      '질의 적응증 표시(B3 − B2' in doc and '약재 구성을 아는 B3 − B2' not in doc and 'B1 수준(교차검증)' in doc)
check('permutation line: the share of the observed statistic that remains under permutation, from the observed value and the null mean already printed (no interpretation)',
      f'평균은 관측의 {perm.null_mean / perm.observed:.0%}, 관측만큼 좋거나 더 좋은 {perm["count"]:.0f}회' in doc)

# section 1 (audit): the Task 2 remark of the B3 - B2 label is printed in Task 2 blocks only; a generated line per task lists the printed contrasts whose interval includes zero
T2 = ss.Task(root, 2)
i1, i2 = (doc.index(f'**{h}, 교차검증**') for h in ('Task 1 (처방 → 적응증)', 'Task 2 (적응증 → 약재)'))
i3 = doc.index('**Task 2 용량 예측')
remark = '약재 구성(B3 − B2; Task 2는 질의 적응증 표시)'
check('section 1: the label of B3 - B2 carries the Task 2 remark in the Task 2 blocks only (one per run), the Task 1 blocks say 약재 구성(B3 − B2)',
      doc[i1:i2].count('약재 구성(B3 − B2)') == len(ss.runs()) and 'Task 2는 질의 적응증 표시' not in doc[i1:i2] and doc[i2:i3].count(remark) == len(ss.runs()) and '약재 구성(B3 − B2)' not in doc[i2:i3])
base_, full_ = sr.BASE, sr.FULL
printed = [(a, m) for a in ('B2 - B1', 'B3 - B2', *(f'{sr.BASE}+{g} - {sr.BASE}' for g in 'HRC'), f'{sr.FULL} - {sr.BASE}') for m in ('label_auc', 'dev_r2')] \
    + [('B2 - B1', m) for m in ('ndcg', 'recall', 'auc')] + [('B3 - B2', m) for m in ('ndcg', 'auc', 'logloss')] + [(f'{base_}+{g} - {base_}', m) for m in ('ndcg', 'auc') for g in 'HRC'] \
    + [(f'{full_} - {base_}', m) for m in ('ndcg', 'auc', 'logloss')] + [(f'{full_} - {rep.LAD.without(g)}', 'ndcg') for g in 'HRC']


def zeros(t, dose):
    """The line the summary should print for a task, worked out from the tables: the printed contrasts (and, Task 2, the printed dose contrasts) whose interval includes zero, per run."""
    parts = []
    for run, name in ss.runs().items():
        pairs = [(t.contrasts, a, m) for a, m in printed] + ([(t.dose_contrasts, a, 'spearman') for a in (['B3 - B2', full_ + ' - ' + base_] if run == 'cv' else [full_ + ' - ' + base_])] if dose else [])
        hit = [f'{a.replace(" - ", " − ")} {rep.NAMES[m]}' + (' (용량)' if m == 'spearman' else '') for df, a, m in pairs if (lambda r: r.lo <= 0 <= r.hi)(ss.one(df, run=run, contrast=a, measure=m))]
        parts.append(f'{name} {len(hit)}개' + (': ' + ', '.join(hit) if hit else ''))
    return '- 위에 적은 대비 가운데 구간이 영을 포함하는 것: ' + '; '.join(parts) + '.'


z1, z2 = zeros(T1, False), zeros(T2, True)
check('section 1: after the run blocks of each task one generated line lists the printed contrasts whose interval includes zero, per run (Task 2 also the dose contrasts), worked out from the tables',
      doc[i1:i2].count('위에 적은 대비 가운데') == 1 and z1 in doc[i1:i2] and doc[i2:i3].count('위에 적은 대비 가운데') == 1 and z2 in doc[i2:i3]
      and doc[i1:i2].index(z1) > doc[i1:i2].rindex('- 전체 모형 수준') and doc[i2:i3].index(z2) > doc[i2:i3].rindex('- 전체 모형 수준'))
# doctored intervals: a contrast whose interval is moved over zero is listed, one moved off zero is not
c_path = root / 'simple_t1' / 'contrasts.tsv'
keep_c = c_path.read_text()
c_df = pd.read_csv(c_path, sep='\t')
for run_ in ss.runs():
    for a_, m_, lo_, hi_ in (('B3 - B2', 'ndcg', -0.01, 0.01), ('B2 - B1', 'auc', 0.01, 0.02)):
        c_df.loc[(c_df.run == run_) & (c_df.contrast == a_) & (c_df.measure == m_), ['lo', 'hi']] = [lo_, hi_]
c_df.to_csv(c_path, sep='\t', index=False)
doc_z = ss.build(root)
c_path.write_text(keep_c)
line_z = [l for l in doc_z[doc_z.index('**Task 1 (처방 → 적응증)'):].splitlines() if l.startswith('- 위에 적은 대비')][0]
check('section 1: a contrast whose interval is moved over zero is listed in each run, one moved off zero is not',
      line_z.count('B3 − B2 nDCG@10') == len(ss.runs()) and 'B2 − B1 AUC' not in line_z)
# DESIGN 7 (user decision 2026-12-03): the verdict per group from the Label-AUC intervals of B3+g - B3 in every run; the permutation p beside it
def verdict_of(doc_, g):
    line_ = [l for l in doc_[doc_.index('**Task 1 (처방 → 적응증)'):].splitlines() if l.startswith('- 판정(')][0]
    return line_.split(f'; {g} ' if g != 'H' else ': H ')[1].split('(')[0]
c_df = pd.read_csv(c_path, sep='\t')
want = {g: '더한다' if (c_df[(c_df.contrast == f'B3+{g} - B3') & (c_df.measure == 'label_auc')].lo > 0).all() else '더하지 않는다' for g in 'HRC'}
for run_ in ss.runs():                                   # H above zero in every run, R below zero in the test run only
    c_df.loc[(c_df.run == run_) & (c_df.contrast == 'B3+H - B3') & (c_df.measure == 'label_auc'), ['lo', 'hi']] = [0.01, 0.02]
    c_df.loc[(c_df.run == run_) & (c_df.contrast == 'B3+R - B3') & (c_df.measure == 'label_auc'), ['lo', 'hi']] = [-0.01, 0.02] if run_ == 'test' else [0.01, 0.02]
c_df.to_csv(c_path, sep='\t', index=False)
doc_v = ss.build(root)
c_path.write_text(keep_c)
p_c = ss.one(T1.permutation, group='C', measure=rep.NAMES['label_auc'])
check('verdict: a group adds only when its Label-AUC interval of B3+g - B3 lies above zero in CV and in test, read from contrasts.tsv; one line per task '
      'and for the IPC level; the permutation p (or why there is none) beside it',
      [verdict_of(doc, g) for g in 'HRC'] == [want[g] for g in 'HRC'] and verdict_of(doc_v, 'H') == '더한다' and verdict_of(doc_v, 'R') == '더하지 않는다'
      and doc.count('- 판정(') == 3 and (f'순열 p = {p_c.p:.2f}' if p_c.status == 'reported' else '순열') in doc.split('- 판정(')[1].split('\n')[0])
check('tables of the report are embedded verbatim', T1.block('Levels, cv') in doc and T1.block('Candidate-frequency thirds, test') in doc
      and ss.Task(root, 2).block('Dose prediction given the true herb set: levels, cv') in doc)
cr = ss.one(T1.chosen_rounds, run='cv', part='ranking', model=sr.FULL)
check('rounds line: median, minimum, maximum from chosen_rounds.tsv', f'{sr.FULL}: 중앙값 {cr["median"]:.0f}라운드(범위 {cr["min"]}–{cr["max"]}' in doc)
for task_, T_ in ((1, T1), (2, ss.Task(root, 2))):
    para = [l for l in doc.splitlines() if l.startswith(f'nDCG@10 대비를 인내 {sr.PATIENCE} 조기 종료')]
    cb, cp = T_.contrast('cv', 'B3+H+R+C - B3', 'ndcg'), ss.cell(ss.one(T_.patience50_contrasts, run='cv', contrast='B3+H+R+C - B3', measure='ndcg'))
    tb, tp = T_.contrast('test', 'B2 - B1', 'ndcg'), ss.cell(ss.one(T_.patience50_contrasts, run='test', contrast='B2 - B1', measure='ndcg'))
    r_ = ss.one(T_.chosen_rounds, run='cv', part='ranking', model=sr.FULL)
    mine = para[task_ - 1] if len(para) == 2 else ''
    check(f'task {task_} round-rule paragraph: the nDCG@10 contrasts of the patience-100 rule and of the patience-50 sensitivity side by side, CV and test, from contrasts.tsv '
          'and patience50_contrasts.tsv, and the median rounds of the full model under both rules',
          len(para) == 2 and f'B3+H+R+C − B3 {cb} / {cp}' in mine and f'B2 − B1 {tb} / {tp}' in mine and cb != cp
          and all(f'{a} − {b} ' in mine for a, b in rep.P50_NESTED) and f'{r_["median"]:.0f} / {r_.median_patience50:.0f}' in mine
          and mine.count('교차검증:') == 1 and mine.count('test:') == 1)
check('the patience-50 levels and contrasts of both runs are embedded verbatim in the task sections; the rounds line names the patience-100 rounds and those of patience 50',
      T1.block('Patience-50 sensitivity: levels, cv') in doc and T1.block('Patience-50 sensitivity: nested contrasts (A - B), test') in doc
      and ss.Task(root, 2).block('Patience-50 sensitivity: levels, test') in doc and f'인내 {sr.STOP}이면 중앙값 ' in doc and f'인내 {sr.PATIENCE}으로 정한 라운드' in doc
      and '조기 종료로 정한 라운드' not in doc and f'인내 {sr.STOP}은 같은 적합에서 민감도로만 계산했다' in doc and '규칙 B' not in doc
      and f'조기 종료 묶음의 척도가 {sr.PATIENCE}라운드 좋아지지 않을 때까지(상한 {sr.CAP:,}라운드) 돌려' in doc)
p50_path = root / 'simple_t1' / 'patience50_contrasts.tsv'
keep_p = p50_path.read_bytes()
p50_path.unlink()
try:
    ss.build(root)
    ok = False
except FileNotFoundError as e:
    ok = 'patience50_contrasts.tsv' in str(e)
p50_path.write_bytes(keep_p)
check('a missing patience-50 table stops the summary and names the file', ok)
cal = ss.one(T1.calibration, run='cv', model=sr.BASE)
check('calibration line from calibration.tsv', f'기울기 {cal.slope:.3f}, 절편 {cal.intercept:+.3f}' in doc)
# an independent count of the nested contrasts whose whole interval is on the worse side
cc = T1.contrasts
nested = {f'{a} - {b}' for a, b in rep.NESTED}
bad = lambda run: sum(1 for r in cc[cc.run == run].itertuples() if r.contrast in nested and ((r.measure == 'logloss' and r.lo > 0) or (r.measure != 'logloss' and r.hi < 0)))
check('limit: the count of larger-is-worse contrasts is recomputed from contrasts.tsv', f'Task 1에서 교차검증 {bad("cv")}건, test {bad("test")}건' in doc)
sz = ss.one(T1.populations, run='cv', measure='ndcg')
check('design: evaluated formulas and lineages from populations.tsv, group sizes from done.json',
      f'평가 처방 {sz.n_formulas:,}개(계통 {sz.n_lineages:,}개)' in doc and f'적합 행 {T1.done()["fitting_rows"]:,}개' in doc)
# tuning (DESIGN 6-1): the chosen configurations and the best rounds at the cap come from tuning.tsv
for task_, T_ in ((1, T1), (2, ss.Task(root, 2))):
    tu = pd.read_csv(root / f'simple_t{task_}' / 'tuning_rounds.tsv', sep='\t')           # at_cap = training reached the cap, as chosen_rounds.tsv counts it
    ok = True
    for part_ in ('ranking', 'dose'):
        p_ = tu[tu.part == part_]
        if p_.empty:
            ok &= task_ == 1 and part_ == 'dose'
            continue
        c_ = p_[p_.chosen]
        for (ff, leaf, l2), g in c_.groupby(['feature_fraction', 'min_data_in_leaf', 'lambda_l2']):
            ok &= f'({ff:g}, {leaf}, {l2:g}) {len(g)}개({", ".join(g.model)})' in doc
        ok &= f'{len(c_)}개의 선택: ' in doc and f'상한 {sr.CAP:,}라운드까지 학습한 선택은 {int(c_.at_cap.sum())}개이고, 설정 전체로는 {int(p_.at_cap.sum())} / {len(p_)}개다' in doc and '에 닿은 선택' not in doc
    check(f'task {task_} tuning: the models per chosen configuration and the configurations that trained to the cap are counted from tuning_rounds.tsv (ranking part; Task 2 also the dose regression), '
          'the tuning table of tables.md is embedded verbatim', ok and T_.block('Tuning') in doc and (task_ == 2 or '용량 회귀 ' not in ss.tuning_lines(T_)))
check('design line: the three tuned settings and the number of configurations of the grid (the default among them) are stated',
      'feature_fraction, min_data_in_leaf, lambda_l2 세 설정만' in doc and f'격자 {len(sr.TUNE_GRID)}개' in doc)
# the learning-curve figures (DESIGN 6-1) are named, not embedded; a missing one stops the summary
figs = [f'simple_t{t}/figures/{name}.png' for t in (1, 2) for name, _, _ in rep.FIGURES[t]]
png = root / figs[0]
keep_png = png.read_bytes()
png.unlink()
try:
    ss.build(root)
    ok = False
except FileNotFoundError as e:
    ok = 'learning-curve figures missing' in str(e) and figs[0] in str(e)
png.write_bytes(keep_png)
check('learning curves: the summary names the five figure files (learning_curves_t1, learning_curves_t1_secondary, learning_curves_t1_raw, learning_curves_t2, dose_curves_t2) and stops when one is missing; '
      'the old rounds-diagnostic table is gone', all(f'`{f}`' in doc for f in figs) and len(figs) == 5 and any('learning_curves_t1_raw' in f for f in figs) and ok and 'Rounds diagnostic' not in doc
      and '라운드 곡선(Task 1 B3' not in doc)
r_ = pd.read_csv(root / 'simple_t1' / 'chosen_rounds.tsv', sep='\t')
rr_ = {m: r_[(r_.run == 'cv') & (r_.part == 'ranking') & (r_.model == m)].iloc[0] for m in sr.RAW_MODELS}
check('raw-structure models: the summary lists them in the design section, embeds the levels and contrasts of the report (CV and test), and states their rounds, the rounds trained and how many fits ran into the cap '
      '(read from chosen_rounds.tsv)',
      '날것 구조 보조 모형(Task 1): B3-raw, B3+H+R+C-raw' in doc and doc.count('날것 구조 보조 모형: 수준') == 2 and doc.count('날것 구조 보조 모형: 대비') == 2
      and ss.Task(root, 1).block('Raw-structure models, levels, cv') in doc and ss.Task(root, 1).block('Raw-structure models, nested contrasts (A - B), test') in doc
      and all(f'{m}: 중앙값 {r["median"]:.0f}라운드(범위 {r["min"]}–{r["max"]}), 학습한 라운드 중앙값 {r.median_run:.0f}, 상한 {sr.CAP:,}까지 돌린 분할 {r.at_cap}개 / {r.splits}개' in doc for m, r in rr_.items())
      and '날것 구조 보조 모형(Task 1, 교차검증)의 최적 라운드, 학습한 라운드와 상한까지 돌린 분할: ' in doc
      and not any(w in doc for w in ('수렴하지 않고', '어떤 인내에서도', '덜 학습된 채')))                     # the old sentence claimed what the rounds above contradict (audit)
check('the stamp heads the document', lines[0].startswith('<!-- provenance: the fits ran at commit ' + fx.STAMP['git_commit'][:8]))

# no typed numbers: every digit in a string literal of the source is part of a label (measure, model, task, section reference)
src = Path(ss.__file__).read_text()
tree = ast.parse(src)
skip = {id(x) for node in ast.walk(tree) if isinstance(node, ast.FormattedValue) and node.format_spec is not None for x in ast.walk(node.format_spec)}
label = re.compile(r'@\d+|dev_r2|\b[BQH]\d(?:-equal)?|Task \d|DESIGN \d+(?:-\d)?|^\d+\. |Q\d|\{:[^}]*\}|\bs\d_f\d\b|sha256|simple_t\d|utf-8|A61P|3분위|[Pp]atience-50|[Pp]atience-100|patience50|lambda_l2')
typed = []
for node in ast.walk(tree):
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip:
        rest = label.sub('', node.value)
        if re.search(r'\d', rest) and not (ast.get_docstring(tree) and node.value == ast.get_docstring(tree, clean=False)):
            typed.append(node.value[:60])
check('simple_summary.py types no number outside labels (' + (f'found: {typed[:3]}' if typed else 'none') + ')', not typed)

# a missing section or row stops the summary with an error that names it
md = (root / 'simple_t1' / 'tables.md')
keep = md.read_text()
md.write_text(keep.replace('### Levels, cv', '### Niveaux, cv'))
try:
    ss.build(root)
    ok = False
except KeyError as e:
    ok = 'Levels, cv' in str(e)
md.write_text(keep)
check('a missing tables.md section stops the summary and names it', ok)
lv_path = root / 'simple_t1' / 'levels.tsv'
keep_l = lv_path.read_text()
pd.read_csv(lv_path, sep='\t').query("not (run == 'cv' and model == 'B2' and measure == 'ndcg')").to_csv(lv_path, sep='\t', index=False)
try:
    ss.build(root)
    ok = False
except KeyError as e:
    ok = "'B2'" in str(e) and 'ndcg' in str(e)
lv_path.write_text(keep_l)
check('a missing row of a table stops the summary and names the key', ok)
try:
    (root / 'simple_t2' / 'dose_levels.tsv').rename(root / 'dose_levels.bak')
    ss.build(root)
    ok = False
except FileNotFoundError as e:
    ok = 'dose_levels.tsv' in str(e)
(root / 'dose_levels.bak').rename(root / 'simple_t2' / 'dose_levels.tsv')
check('a missing table file stops the summary and names it', ok)

# stamps
for what, edit in (('the two tasks\' report stamps differ', lambda: pv.write(root / 'simple_t2' / 'stamp.json', fx.OTHER)),
                   ('a split carries another stamp than the report', lambda: (root / 'simple_t1' / '_work' / 's0_f0' / 'done.json').write_text(
                       json.dumps(dict(json.loads((root / 'simple_t1' / '_work' / 's0_f0' / 'done.json').read_text()), stamp=fx.OTHER)))),
                   ('the SHAP folder carries another stamp', lambda: (root / 'simple_shap').mkdir(exist_ok=True) or pv.write(
                       root / 'simple_shap' / 'stamp.json', fx.OTHER))):
    keep = {p: p.read_text() for p in (root / 'simple_t2' / 'stamp.json', root / 'simple_t1' / '_work' / 's0_f0' / 'done.json')}
    edit()
    try:
        ss.build(root)
        ok = False
    except RuntimeError as e:
        ok = 'differ' in str(e)
    for p, txt in keep.items():
        p.write_text(txt)
    (root / 'simple_shap' / 'stamp.json').unlink(missing_ok=True)
    check(f'the summary stops when {what}', ok)
pv.write(root / 'simple_shap' / 'stamp.json', fx.STAMP)
shap_doc = ss.build(root)
check('a SHAP folder with the report\'s stamp is mentioned, the raw-structure model\'s README too (the feature-level SHAP)', 'results/simple_shap/README.md' in shap_doc and 'results/simple_shap/raw/README.md' in shap_doc)
(root / 'simple_shap' / 'stamp.json').unlink()
check('without a SHAP folder the document says so', '아직 만들지 않았다' in ss.build(root))
# N-CP-03: the process stamps of the report and of SHAP are checked, and the header names the commits and the summary's own code
rr_path = root / 'simple_t1' / 'report_run.json'
keep_rr = rr_path.read_text()
rr = json.loads(keep_rr)
first = next(iter(rr['report_stamp']['code']))
for what, edit, words in (('a code file of the report process changed since it ran', lambda d: d['report_stamp']['code'].update({first: '0' * 64}), ('changed since it ran', first)),
                          ('the report process ran with another thread count', lambda d: d['report_stamp'].update(threads=9), ('differs', 'threads')),
                          ('the report process left no stamp', lambda d: d.pop('report_stamp'), ('no process stamp',)),
                          ('the report process ran on a dirty tree (a main run)', lambda d: d['report_stamp'].update(git_clean=False), ('differs', 'git_clean'))):
    d = json.loads(keep_rr)
    edit(d)
    rr_path.write_text(json.dumps(d))
    try:
        ss.build(root)
        ok = False
    except RuntimeError as e:
        ok = all(w in str(e) for w in words)
    rr_path.write_text(keep_rr)
    check(f'the summary stops when {what}', ok)
(root / 'simple_shap').mkdir(exist_ok=True)
pv.write(root / 'simple_shap' / 'stamp.json', fx.STAMP)
pv.write(root / 'simple_shap' / 'run.json', dict(rr['report_stamp'], code={first: '0' * 64}))
try:
    ss.build(root)
    ok = False
except RuntimeError as e:
    ok = 'SHAP process' in str(e) and 'changed since it ran' in str(e)
pv.write(root / 'simple_shap' / 'run.json', rr['report_stamp'])
check('the summary stops when a code file of the SHAP process changed since it ran, and accepts the SHAP process stamp otherwise', ok and 'SHAP' in ss.build(root))
(root / 'simple_shap' / 'run.json').unlink()
(root / 'simple_shap' / 'stamp.json').unlink()
own = pv.current(sr.THREADS, inputs=(), smoke=True)
head = ss.build(root, own).splitlines()[0]
check('the header of simple_report.md names the commit of the fits, of the report tables and of the summary with the sha256 of simple_summary.py',
      f'fits ran at commit {fx.STAMP["git_commit"][:8]}' in head and f'report tables at commit {rr["report_git_commit"][:8]}' in head
      and f'this summary at commit {own["git_commit"][:8]}' in head and own['code']['experiments/ktkp_rules/simple_summary.py'][:12] in head)
ss.ROOT = root
ss.main()
check('main writes results/simple_report.md', (root / 'simple_report.md').read_text() == ss.build(root, own))

# N-DS-04 (D20): the headline quotes slope and intercept of both models next to each log-loss contrast
cl = lambda t, run, m: ss.one(t.calibration, run=run, model=m)
hl = [l for l in doc.splitlines() if 'log loss' in l and ('B3 − B2' in l or '셋 모두' in l) and '기울기' in l]
check('headline: the log-loss contrasts (B3 - B2, full - B3) carry the calibration slope and intercept of both models, read from calibration.tsv',
      len(hl) >= 4 and f'{cl(T1, "cv", "B3").slope:.3f} / {cl(T1, "cv", "B2").slope:.3f}' in doc
      and f'{cl(T1, "cv", rep.FULL).slope:.3f} / {cl(T1, "cv", rep.BASE).slope:.3f}' in doc and f'{cl(T1, "cv", "B3").intercept:+.3f} / {cl(T1, "cv", "B2").intercept:+.3f}' in doc)
# N-DS-06: the permutation sentence of the limits is read from permutation.tsv
T2 = ss.Task(root, 2)
pl = ss.perm_limit((('Task 1', T1), ('Task 2', T2)))
ri = ss.one(T1.permutation, group='I', measure=rep.NAMES['label_auc'])
check('limits: the permutation sentence quotes the groups reported with their p and the non-zero ratio from permutation.tsv, and names the groups not run; no result claim is typed',
      pl in doc and f'I(p = {ri.p:.2f})' in pl and f'{ri.nnz_ratio_min:.2f}–{ri.nnz_ratio_max:.2f}배' in pl and 'H(돌리지 않음)' in pl and '증분의 일부만이' not in doc)
# the split's own counts sit among the block entries of done.json (describe()): the block table skips them, the sizes line quotes them
bl = T1.done()['blocks']
check('design: done.json blocks hold two plain counts next to the block dicts; the block table lists only the blocks, the sizes line the counts',
      not isinstance(bl['candidates_absent_from_fitting_groups'], dict) and '| candidates_absent_from_fitting_groups |' not in doc
      and f'적합 묶음의 처방 {bl["fitting_group_formulas"]:,}개' in doc and f'{bl["candidates_absent_from_fitting_groups"]:,}개; ' in doc)
# DESIGN 6-3 and 6-4: the order effects of Task 1 and the IPC level are read from their tables
TI = ss.Task(root, 1, 'simple_t1_ipc')
oi = ss.one(TI.order_effects, run='cv', group='K', part='Shapley', measure='label_auc')
o1 = ss.one(T1.order_effects, run='cv', group='I', part=rep.ORDER_PARTS[0], measure='dev_r2')
check('order and IPC: the order lines (Label-AUC, Deviance R2, nDCG@10) quote order_effects.tsv of both levels, the IPC section holds its tables and the IPC headline its contrasts',
      all(ss.order_line(T_, 'cv', k) in doc for T_ in (T1, TI) for k in ('label_auc', 'dev_r2', 'ndcg')) and f'{o1.value:+.4f} [{o1.lo:+.4f}, {o1.hi:+.4f}]' in doc
      and f'{oi.value:+.4f} [{oi.lo:+.4f}, {oi.hi:+.4f}]' in doc and TI.block('Levels, test') in doc and TI.block('Permutation tests') in doc
      and ss.headline(TI, 'cv') in doc and '## ' + str(n['ipc']) + '. ' + ss.TITLES['ipc'] in doc)
for what, folder in (('the IPC report folder is missing', 'simple_t1_ipc'),):
    (root / folder).rename(root / (folder + '.bak'))
    try:
        ss.build(root)
        ok = False
    except RuntimeError as e:
        ok = 'simple_t1_ipc' in str(e)
    (root / (folder + '.bak')).rename(root / folder)
    check(f'the summary stops when {what}', ok)
# V04: the summary of a smoke run (CV seed 0 fold 0, no test split) is written from the smoke report tables
sroot = fx.full_run(tmp / 'smoke', smoke=True, ipc=True)
sdoc = ss.build(sroot)
check('smoke: the summary is built from the smoke report: the cross-validation sections only, no test section or test number, the plan\'s permutation count',
      '교차검증' in sdoc and 'test' not in ''.join(l for l in sdoc.splitlines() if l.startswith('**Task') or l.startswith('### test'))
      and not [l for l in sdoc.splitlines() if l.startswith('### test')] and f'그룹마다 {rep.NPERM}회' in sdoc and rep.NPERM == 2 and list(ss.runs()) == ['cv'] and '스모크 실행' in sdoc and '스모크 실행' not in doc)
rep.set_plan(False)
check('a main run reads the test split too', list(ss.runs()) == ['cv', 'test'])

fails = [n for n, ok in checks if not ok]
for n_, ok in checks:
    print('PASS' if ok else 'FAIL', n_)
print(f'{len(checks) - len(fails)} PASS, {len(fails)} FAIL')
sys.exit(1 if fails else 0)
