#!/usr/bin/env python3
"""results/simple_report.md: one document with every number of the DESIGN.md run, for making slides (decision D26).

The document is generated from the report tables of the same run (results/simple_t<T>/*.tsv and tables.md, written by
simple_report.py) and the run's done.json; no number is typed here: every value is read from a file, and a missing row or section
raises an error that names it. The numbers that describe the design come from the modules' constants. The summary stops unless the
report's stamp (results/simple_t<T>/stamp.json and results/simple_t1_ipc/stamp.json, the IPC level of DESIGN 6-4) is the same for both tasks
and the IPC level and equals the stamp of the splits it reads, and, when
results/simple_shap exists, its stamp too, and unless that stamp still matches the code files, input tables and environment it
recorded (provenance.require_accepted), and unless the process stamps of the report (report_run.json) and of SHAP (run.json) agree
with it and the code files those processes loaded are unchanged (provenance.require_process; N-CP-03). A main run needs a clean tree
(--smoke allows a dirty one). The header of simple_report.md names the commit of the fits, of the report tables and of this summary,
and the sha256 of simple_summary.py.
Run: python simple_summary.py [--smoke]
"""
import json
from pathlib import Path

import pandas as pd

import provenance as pv
import simple_report as rep
import simple_run as sr

ROOT = pv.RESULTS
ALL_RUNS = {'cv': '교차검증', 'test': 'test'}


def runs():
    """The runs of this plan (a smoke run has no test split)."""
    return {r: n for r, n in ALL_RUNS.items() if r in dict(rep.RUNS)}


def one(df, **kw):
    """The single row of df that matches kw; an error that names what is missing."""
    q = df
    for k, v in kw.items():
        q = q[q[k] == v]
    if len(q) != 1:
        raise KeyError(f'{len(q)} rows for {kw}')
    return q.iloc[0]


def cell(r, signed=True, measure=None):
    """'value [lo, hi]'; log loss (bits per formula) with six decimals."""
    f = ('{:+.6f}' if signed else '{:.6f}') if (measure or getattr(r, 'measure', '')) == 'logloss' else ('{:+.4f}' if signed else '{:.4f}')
    return f'{f.format(r.value)} [{f.format(r.lo)}, {f.format(r.hi)}]'


class Task:
    """The report tables of one task and the sections of its tables.md."""

    def __init__(self, root, task, folder=None):
        self.root, self.task, self.dir = root, task, root / (folder or f'simple_t{task}')
        self.md = (self.dir / 'tables.md').read_text(encoding='utf-8')

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        p = self.dir / f'{name}.tsv'
        if not p.exists():
            raise FileNotFoundError(f'{p} (written by simple_report.py)')
        self.__dict__[name] = pd.read_csv(p, sep='\t')
        return self.__dict__[name]

    def level(self, run, model, measure):
        return cell(one(self.levels, run=run, model=model, measure=measure), False)

    def contrast(self, run, name, measure):
        return cell(one(self.contrasts, run=run, contrast=name, measure=measure))

    def block(self, prefix):
        """The lines of the tables.md section whose header starts with prefix; an error when it is absent."""
        lines, on, found = [], False, False
        for line in self.md.splitlines():
            if line.startswith('### '):
                on = line[4:].startswith(prefix)
                found = found or on
                continue
            if on:
                lines.append(line)
        if not found:
            raise KeyError(f'task {self.task}: tables.md has no section {prefix!r}')
        return '\n'.join(lines).strip()

    def done(self, fold='s0_f0'):
        return json.loads((self.dir / '_work' / fold / 'done.json').read_text())


FOLDERS = ('simple_t1', 'simple_t2', 'simple_t1_ipc')        # the report folders of a run: both tasks and the IPC level of Task 1 (DESIGN 6-4)


def check_stamps(root, folders=FOLDERS):
    """Stop unless the report's stamps of the report folders (both tasks and the IPC level), the splits read here and the SHAP folder carry
    one stamp that still matches the code files, input tables and environment it recorded (provenance.require_accepted). Returns it."""
    stamps = {f'report stamp of {t}': pv.read(root / t / 'stamp.json') for t in folders}
    stamps.update({f'{t} split s0_f0': pv.read(root / t / '_work' / 's0_f0' / 'done.json') for t in folders})
    if (root / 'simple_shap' / 'stamp.json').exists():
        stamps['results/simple_shap'] = pv.read(root / 'simple_shap' / 'stamp.json')
    common = pv.require_accepted(stamps, 'the summary inputs', threads=sr.THREADS, allow_dirty=sr.SMOKE)
    for t in folders:                                 # the processes that made the tables: same run, same code as when they ran (N-CP-03)
        pv.require_process(json.loads((root / t / 'report_run.json').read_text()).get('report_stamp'), common,
                           f'the report process of {t}', allow_dirty=sr.SMOKE)
    if (root / 'simple_shap' / 'run.json').exists():
        pv.require_process(pv.read(root / 'simple_shap' / 'run.json'), common, 'the SHAP process', allow_dirty=sr.SMOKE)
    return common


def worse_count(t):
    """Nested contrasts whose whole interval lies on the worse side (the larger model is worse), per run."""
    c = t.contrasts
    nested = {f'{a} - {b}' for a, b in rep.NESTED}
    c = c[c.contrast.isin(nested)]
    bad = ((c.measure != 'logloss') & (c.hi < 0)) | ((c.measure == 'logloss') & (c.lo > 0))
    return {run: int(bad[c.run == run].sum()) for run in runs()}


def perm_lines(t):
    """One line per permutation group, Label-AUC (the primary measure) and log loss (DESIGN 7): observed, mean of the null and its share of the
    observed value, the count at least as good, p; or why it was not reported."""
    out = []
    for g in 'IHRC':
        rows = [one(t.permutation, group=g, measure=rep.NAMES[k]) for k in ('label_auc', 'logloss')]
        r = rows[0]
        if r.status == 'reported':
            out.append(f'- {g} ({r.statistic}): ' + '; '.join(
                f'{x.measure} 관측 {x.observed:+.4f}, 섞은 것의 평균 {x.null_mean:+.4f} (범위 {x.null_min:+.4f} ~ {x.null_max:+.4f}), '   # the null's range, not an interval
                f'평균은 관측의 {x.null_mean / x.observed:.0%}, 관측만큼 좋거나 더 좋은 {x["count"]:.0f}회 / {x.permutations}회, p = {x.p:.2f}' for x in rows) + '.')
        elif r.status == 'not run':
            out.append(f'- {g} ({r.statistic}): 돌리지 않았다(이 실행의 순열 규칙: 교차검증 구간이 Label-AUC에서 영보다 위에도, log loss에서 영보다 아래에도 있지 않다; DESIGN 6-1).')
        else:
            out.append(f'- {g} ({r.statistic}): 끝나지 않았다, {r.status}; p를 내지 않는다.')
    return '\n'.join(out)


def verdict(t):
    """DESIGN 7 (the verdict rule): per group of H, R, C, 'adds' when the Label-AUC interval of B3+g - B3 lies above zero in every run
    (cv and test), from contrasts.tsv; beside it the permutation p of Label-AUC (permutation.tsv, the first CV seed), which does not change the verdict."""
    la = rep.PRIMARY[0]
    out = []
    for g in 'HRC':
        rows = {run: one(t.contrasts, run=run, contrast=f'B3+{g} - B3', measure=la) for run in runs()}
        p = one(t.permutation, group=g, measure=rep.NAMES[la])
        pt = f'순열 p = {p.p:.2f}' if p.status == 'reported' else ('순열 돌리지 않음' if p.status == 'not run' else f'순열 {p.status}')
        out.append(f'{g} {"더한다" if all(r.lo > 0 for r in rows.values()) else "더하지 않는다"}('
                   + ', '.join(f'{name} {cell(rows[run])}' for run, name in runs().items()) + f'; {pt})')
    return (f'- 판정(DESIGN 7: B3+g − B3의 {rep.NAMES[la]} {rep.CI}% 구간이 ' + '과 '.join(runs().values()) + ' 모두에서 영보다 위면 더한다): '
            + '; '.join(out) + '. 순열 p는 실제 배정이 섞은 배정보다 나은지를 재며 판정을 바꾸지 않는다.')


def perm_limit(tasks):
    """The permutation sentence of the limits section, read from permutation.tsv (Label-AUC rows): per task the groups reported (p), the groups
    not run or unfinished, and the non-zeros of the permuted fitting matrices over the observed ones (min-max over groups)."""
    out = []
    for title, t in tasks:
        rows = [one(t.permutation, group=g, measure=rep.NAMES['label_auc']) for g in 'IHRC']
        done = [r for r in rows if r.status == 'reported']
        text = f'{title}: 끝난 그룹 ' + (', '.join(f'{r.group}(p = {r.p:.2f})' for r in done) or '없음')
        rest = [f'{r.group}({"돌리지 않음" if r.status == "not run" else r.status})' for r in rows if r.status != 'reported']
        text += ('; 그 밖의 그룹 ' + ', '.join(rest)) if rest else ''
        if done:
            text += f'; 순열 모형의 비어 있지 않은 칸 수는 관측 모형의 {min(r.nnz_ratio_min for r in done):.2f}–{max(r.nnz_ratio_max for r in done):.2f}배'
        out.append(text)
    return '**순열 결과.** ' + '. '.join(out) + '. 순열은 벡터 내용뿐 아니라 자료의 밀도도 바꾸므로, 밀도 비가 관측 모형과 같지 않으면 p값은 둘의 합친 효과를 잰다.'


def headline(t, run, seen=None):
    """Task summary sentences for one run (cv or test); the first line holds the coverage (levels.tsv, model all) and the random and ceiling references; numbers from levels.tsv, contrasts.tsv, cutoff_levels.tsv (the random and ceiling
    references) and ranks.tsv. seen: a list that gets (run, contrast, measure) of
    every contrast printed, which zero_line reads."""
    N, A, L, R = (rep.NAMES[k] for k in ('ndcg', 'auc', 'logloss', 'recall'))

    def c(name, m):
        if seen is not None:
            seen.append((run, name, m))
        return t.contrast(run, name, m)

    full, base = sr.FULL, sr.BASE
    la, dv = rep.PRIMARY[0], rep.PRIMARY[2]                     # Label-AUC and Deviance R2 (DESIGN 7)
    LA, DV = rep.NAMES[la], rep.NAMES[dv]
    both = lambda name: f'{LA} {c(name, la)}, {DV} {c(name, dv)}'
    cal = lambda a, b: ' (기울기 ' + ' / '.join(f'{one(t.calibration, run=run, model=m).slope:.3f}' for m in (a, b)) + ', 절편 ' + ' / '.join(
        f'{one(t.calibration, run=run, model=m).intercept:+.3f}' for m in (a, b)) + f': {a} / {b})'     # D20: next to every log-loss number
    ref = lambda m, k: cell(one(t.cutoff_levels, run=run, model=m, measure=k), False)
    rk = lambda m: one(t.ranks, run=run, model=m)
    out = [f'- 기록된 {"약재" if t.task == 2 else "적응증"} 중 후보 어휘에 있어 어느 모형이든 순위를 매길 수 있는 몫(coverage) {t.level(run, "all", "coverage")}; '
           f'주 척도는 후보 안에서만 계산한다. 척도의 범위(DESIGN 7): {N} 무작위 순서 {ref("random", "ndcg")}, 상한 {ref("ceiling", "ndcg")}; {R} 무작위 {ref("random", "recall")}, '
           f'상한 {ref("ceiling", "recall")}. 기록된 후보 {"약재" if t.task == 2 else "적응증"}의 순위 중앙값'
           f'(후보 {rk("B1").candidates:.0f}개 중, 무작위면 평균 {(rk("B1").candidates + 1) / 2:.0f}): '
           + ' → '.join(f'{m} {rk(m)["median"]:.0f}' for m in ('B1', 'B2', base, full)) + '.',
           f'- 주 척도 {LA}와 보조 척도 {DV}(DESIGN 7; B1은 모든 처방에 같은 점수를 주어 {LA}가 무작위 수준이고 {DV}의 기준이다): {LA} '
           + ' → '.join(f'{m} {t.level(run, m, la)}' for m in ('B1', 'B2', base, full)) + f'; {DV} '
           + ' → '.join(f'{m} {t.level(run, m, dv)}' for m in ('B2', base, full))
           + f'; 양성 수 가중 {LA}(민감도) {t.level(run, full, rep.PRIMARY[1])}({full}).',
           f'- {LA}(주 척도)와 {DV}(보조)의 대비: I(B2 − B1) {both("B2 - B1")}; K(B3 − B2) {both("B3 - B2")}; '
           + '; '.join(f'{g}(B3+{g} − B3) {both(f"B3+{g} - B3")}' for g in 'HRC') + f'; 셋 모두({full} − B3) {both(full + " - " + base)}.',
           f'- 주치(B2 − B1): {N} {t.level(run, "B1", "ndcg")} → {t.level(run, "B2", "ndcg")}, 차이 {c("B2 - B1", "ndcg")}; '
           f'{R} {c("B2 - B1", "recall")}; {A} {c("B2 - B1", "auc")}.',
           f'- 약재 구성(B3 − B2{"; Task 2는 질의 적응증 표시" if t.task == 2 else ""}): {N} {c("B3 - B2", "ndcg")}, {A} {c("B3 - B2", "auc")}, {L} {c("B3 - B2", "logloss")}{cal("B3", "B2")}.',
           f'- B3에 한 그룹을 더하면({N}): H {c("B3+H - B3", "ndcg")}, R {c("B3+R - B3", "ndcg")}, C {c("B3+C - B3", "ndcg")}. '
           f'{A}: H {c("B3+H - B3", "auc")}, R {c("B3+R - B3", "auc")}, C {c("B3+C - B3", "auc")}.',
           f'- 셋 모두({full} − B3): {N} {c(full + " - " + base, "ndcg")}, {A} {c(full + " - " + base, "auc")}, {L} {c(full + " - " + base, "logloss")}{cal(full, base)}.',
           f'- 다른 두 그룹이 B3 위에 있을 때의 조건부 증분({N}): ' + ', '.join(
               f'{g} {c(full + " - " + rep.LAD.without(g), "ndcg")}' for g in 'HRC') + '.',
           f'- 전체 모형 수준: {N} {t.level(run, full, "ndcg")}, {R} {t.level(run, full, "recall")}, {A} {t.level(run, full, "auc")}.']
    return '\n'.join(out)


def order_line(t, run, measure='ndcg'):
    """DESIGN 6-3, one line per group of I, K, H, R, C from order_effects.tsv: the increment when the group is added first (to B1), last (to the
    other four) and the Shapley value (the mean over every order)."""
    first, last, shap = rep.ORDER_PARTS[0], rep.ORDER_PARTS[-2], rep.ORDER_PARTS[-1]
    o = lambda g, part: cell(one(t.order_effects, run=run, group=g, part=part, measure=measure))
    return '\n'.join(f'- {g}: 처음 {o(g, first)}, 마지막 {o(g, last)}, 모든 순서의 평균(Shapley) {o(g, shap)}.' for g in rep.GROUPS)


def zero_line(t, seen):
    """One line of the task's summary section after its last run block: the contrasts printed above (seen: (run, contrast, measure) of contrasts.tsv, or, with
    measure Spearman, of dose_contrasts.tsv) whose interval includes zero (lo <= zero <= hi), per run, read from the tables; the count says none."""
    parts = []
    for run, name in runs().items():
        hit = []
        for r, a, m in dict.fromkeys(seen):
            if r != run:
                continue
            row = one(t.dose_contrasts if m == 'spearman' else t.contrasts, run=run, contrast=a, measure=m)
            if row.lo <= 0 <= row.hi:
                hit.append(f'{a.replace(" - ", " − ")} {rep.NAMES[m]}' + (' (용량)' if m == 'spearman' else ''))
        parts.append(f'{name} {len(hit)}개' + (': ' + ', '.join(hit) if hit else ''))
    return '- 위에 적은 대비 가운데 구간이 영을 포함하는 것: ' + '; '.join(parts) + '.'


def rule_paragraph(t):
    """One paragraph per task (DESIGN 6-1): the headline nDCG@10 contrasts of the patience-100 rule (the main run) and of the patience-50 sensitivity (the same
    boosters at the round the patience-50 rule would have chosen) side by side, per run, and the rounds of the full model under both rules. Read from
    contrasts.tsv, patience50_contrasts.tsv and chosen_rounds.tsv."""
    N = rep.NAMES['ndcg']
    per_run = []
    for run, name in runs().items():
        both = [f'{a} − {b} ' + t.contrast(run, f'{a} - {b}', 'ndcg') + ' / ' + cell(one(t.patience50_contrasts, run=run, contrast=f'{a} - {b}', measure='ndcg'))
                for a, b in rep.P50_NESTED]
        per_run.append(f'{name}: ' + '; '.join(both))
    r = one(t.chosen_rounds, run='cv', part='ranking', model=sr.FULL)
    return (f'{N} 대비를 인내 {sr.PATIENCE} 조기 종료(조기 종료 묶음의 척도가 {sr.PATIENCE}라운드 좋아지지 않으면 멈추고 가장 좋은 라운드를 쓴다; 상한 {sr.CAP:,}라운드) / 인내 {sr.STOP} 민감도(같은 부스터에서 인내 {sr.STOP}이 골랐을 '
            f'라운드, 다시 맞추지 않았다) 순서로 나란히 둔다. ' + '. '.join(per_run) + f'. {sr.FULL}의 라운드 중앙값(교차검증)은 {r["median"]:.0f} / {r.median_patience50:.0f}이다.')


def dims(t):
    """The feature blocks of the first split: columns, candidate herbs, held-out coverage (done.json)."""
    rows = ['| 블록 | 칸 수 | 후보 약재 어휘 | held-out 처방의 평균 보유율 |', '|---|---|---|---|']
    for b, v in t.done()['blocks'].items():
        if not isinstance(v, dict):                              # the split's counts (candidates absent from the fitting groups, ...) are in sizes()
            continue
        cov = v.get('heldout_mean_coverage')
        rows.append(f'| {b} | {v.get("dimension", "")} | {v.get("herb_vocabulary_size", "")} | {"" if cov is None else f"{cov:.3f}"} |')
    return '\n'.join(rows)


def sizes(t):
    """Population rows of the evaluation (populations.tsv) and the first split's group sizes (done.json)."""
    d, p = t.done(), t.populations
    out = []
    for run, name in runs().items():
        a, b = one(p, run=run, measure='ndcg'), one(p, run=run, measure='auc')
        out.append(f'- {name}: 평가 처방 {a.n_formulas:,}개(계통 {a.n_lineages:,}개); 처방별 AUC는 후보 양성과 음성이 모두 있는 '
                   f'{b.n_formulas:,}개(계통 {b.n_lineages:,}개)에서 정의된다.')
    out.append(f'- 첫 분할(seed {d["seed"]}, 접힘 {d["fold"]}): 적합 행 {d["fitting_rows"]:,}개(질의 {d["fitting_queries"]:,}개), 조기 종료 행 '
               f'{d["early_stopping_rows"]:,}개, 보정 처방 {d["calibration_formulas"]:,}개, held-out 처방 {d["heldout"]:,}개, 후보 {d["candidates"]:,}개 '
               f'(그 중 적합 묶음에 한 번도 나오지 않는 후보 {d["blocks"]["candidates_absent_from_fitting_groups"]:,}개; 적합 묶음의 처방 {d["blocks"]["fitting_group_formulas"]:,}개).')
    return '\n'.join(out)


def rounds_lines(t):
    out = []
    for m in (sr.BASE, sr.FULL):
        r = one(t.chosen_rounds, run='cv', part='ranking', model=m)
        out.append(f'{m}: 중앙값 {r["median"]:.0f}라운드(범위 {r["min"]}–{r["max"]}; 학습한 라운드 중앙값 {r.median_run:.0f}, 상한까지 돌린 분할 {r.at_cap}개; 인내 {sr.STOP}이면 중앙값 {r.median_patience50:.0f}라운드, '
                   f'범위 {r.min_patience50:.0f}–{r.max_patience50:.0f})')
    return '; '.join(out)


def tuning_lines(t):
    """What tuning.tsv chose (DESIGN 6-1), one line per part (ranking models; Task 2 also the dose regression): the models per chosen
    configuration (feature_fraction, min_data_in_leaf, lambda_l2) and how many configurations trained to the cap (tuning_rounds.tsv: at_cap as
    chosen_rounds.tsv counts it, rounds trained >= the cap)."""
    c, out = t.tuning_rounds, []
    for part, name in (('ranking', '순위 모형'), ('dose', '용량 회귀')):
        p = c[c.part == part]
        if p.empty:
            continue
        ch, by = p[p.chosen], {}
        for r in ch.itertuples():
            by.setdefault(f'({r.feature_fraction:g}, {r.min_data_in_leaf}, {r.lambda_l2:g})', []).append(r.model)
        out.append(f'- {name} {len(ch)}개의 선택: ' + '; '.join(f'{k} {len(v)}개({", ".join(v)})' for k, v in by.items())
                   + f'. 상한 {sr.CAP:,}라운드까지 학습한 선택은 {int(ch.at_cap.sum())}개이고, 설정 전체로는 {int(p.at_cap.sum())} / {len(p)}개다.')
    return '\n'.join(out)


def raw_rounds_line(t):
    """The rounds the patience-100 rule chose and trained for the two raw-structure models (cross-validation) and how many of their fits ran into the cap (chosen_rounds.tsv)."""
    out = []
    for m in sr.RAW_MODELS:
        r = one(t.chosen_rounds, run='cv', part='ranking', model=m)
        out.append(f'{m}: 중앙값 {r["median"]:.0f}라운드(범위 {r["min"]}–{r["max"]}), 학습한 라운드 중앙값 {r.median_run:.0f}, 상한 {sr.CAP:,}까지 돌린 분할 {r.at_cap}개 / {r.splits}개')
    return '; '.join(out)


def calibration_line(t):
    return ', '.join(f'{m}: 기울기 {one(t.calibration, run="cv", model=m).slope:.3f}, 절편 {one(t.calibration, run="cv", model=m).intercept:+.3f}'
                     for m in (sr.BASE, sr.FULL))


def fixed_line(t):
    f = t.fixed_vs_early
    return ', '.join(f'{m}: 인내 {sr.PATIENCE} {cell(one(f, row=m, measure="ndcg", arm=f"patience {sr.PATIENCE}"), False)}, 고정 {rep.FIXED}라운드 '
                     f'{cell(one(f, row=m, measure="ndcg", arm="fixed"), False)}' for m in rep.FIXED_MODELS)


TITLES = dict(summary='한 장 요약', design='설계', first='Task 1: 전체 표', second='Task 2: 전체 표', ipc='Task 1, IPC 분류 수준(DESIGN 6-4): 전체 표',
              sens='주치 일치 규칙 민감도(B2 − B1)',
              perm='순열 검정', rounds='학습 라운드', calib='보정 확인(log loss를 읽을 때)', limits='알고 있어야 할 한계', open='따로 볼 것')


def build(root=ROOT, own=None):
    """The text of simple_report.md from the report tables under root. own: the stamp of this process (main passes it; the header
    names its commit and the sha256 of simple_summary.py)."""
    stamp = check_stamps(root)
    report = json.loads((root / 'simple_t1' / 'report_run.json').read_text())
    T1, T2, TI = Task(root, 1), Task(root, 2), Task(root, 1, 'simple_t1_ipc')
    n = {k: i + 1 for i, k in enumerate(TITLES)}                 # section numbers follow the order of TITLES
    S = {k: [] for k in TITLES}
    sec = lambda t, p, run: t.block(f'{p}, {run}')
    tasks = ((T1, 'Task 1 (처방 → 적응증)', 'first'), (T2, 'Task 2 (적응증 → 약재)', 'second'))
    S['summary'] += ['**질문.** (Q1) 약재의 주치와 용량으로 처방의 적응증을 예측할 수 있는가? (Q2) 주치와 약재 구성을 아는 상태에서 약재의 '
                     '본초학적 속성(H), 약재끼리의 공출현(R), 화합물(C)이 예측 성능을 더 높이는가?', '']
    dose_seen = []                                       # the dose contrasts printed in the dose block, which the zero line of Task 2 counts too
    dl = lambda m, k: cell(one(T2.dose_levels, run='cv', model=m, measure=k), False)

    def dc(a, run, k):
        dose_seen.append((run, a, k))
        return cell(one(T2.dose_contrasts, run=run, contrast=a, measure=k))

    full_base = sr.FULL + ' - ' + sr.BASE
    dose = ['**Task 2 용량 예측 (실제 약재 집합이 주어졌을 때)**',
            f'- B1 수준(교차검증): Spearman {dl("B1", "spearman")}, 분포 겹침 {dl("B1", "overlap")}.',
            f'- 질의 적응증 표시(B3 − B2; Task 2의 B3, DESIGN 8), 교차검증: Spearman {dc("B3 - B2", "cv", "spearman")}; '
            f'셋 모두(B3+H+R+C − B3), 교차검증: Spearman {dc(full_base, "cv", "spearman")} '
            + (f'(test {dc(full_base, "test", "spearman")}).' if 'test' in runs() else '.'), '']
    for t, title, _ in tasks:
        seen = []
        for run, name in runs().items():
            S['summary'] += [f'**{title}, {name}**', headline(t, run, seen), '']
        S['summary'] += [zero_line(t, seen + (dose_seen if t is T2 else [])), verdict(t), '']
        S['summary'] += [f'**학습 라운드 규칙 비교 ({title})**', rule_paragraph(t), '']
        S['summary'] += [f'**순열 검정 ({title}, 교차검증 첫 seed, 그룹마다 {rep.NPERM}회; 자세한 표는 {n["perm"]}절)**', perm_lines(t), '']
    S['summary'] += dose
    la, dv = rep.PRIMARY[0], rep.PRIMARY[2]
    LA, DV, N = rep.NAMES[la], rep.NAMES[dv], rep.NAMES['ndcg']
    S['summary'] += [f'**넣는 순서 (Task 1; DESIGN 6-3; 교차검증)** I(주치), K(약재 구성), H, R, C의 부분집합 모형 '
                     f'{2 ** len(rep.GROUPS)}개에서 그룹마다 처음(B1에 넣을 때), 마지막(나머지 넷이 있을 때)의 증분과 모든 순서의 평균. 자세한 표는 {n["first"]}절.',
                     f'{LA}:', order_line(T1, 'cv', la), f'{DV}:', order_line(T1, 'cv', dv), f'{N}:', order_line(T1, 'cv'), '']
    for run, name in runs().items():
        S['summary'] += [f'**Task 1, IPC 분류 수준 (DESIGN 6-4), {name}**', headline(TI, run), '']
    S['summary'] += [verdict(TI), '']
    S['summary'] += [f'**IPC 분류 수준의 넣는 순서 (교차검증)**', f'{LA}:', order_line(TI, 'cv', la), f'{DV}:', order_line(TI, 'cv', dv), f'{N}:', order_line(TI, 'cv'), '',
                     f'**IPC 분류 수준의 순열 검정 (교차검증 첫 seed, 그룹마다 {rep.NPERM}회; {n["ipc"]}절)**', perm_lines(TI), '']
    S['design'] += [
        f'- 평가: train 안에서 계통 단위 {sr.NGROUP}겹 교차검증 × seed {len(rep.SEEDS)}개, 그다음 test. 각 접힘의 학습 계통은 적합 {len(sr.FIT)}묶음, 조기 종료 묶음 하나, 보정 묶음 하나다.',
        f'- 학습기: LightGBM binary(처방–후보 쌍마다 기록 여부; 추출한 음성은 추출 확률의 역수로 가중; Task 2 용량은 회귀), 조기 종료 척도는 조기 종료 묶음의 모든 후보에 대한 binary log loss, 라이브러리 기본값에서 시작해 feature_fraction, min_data_in_leaf, lambda_l2 세 설정만 모형마다 같은 격자 '
        f'{len(sr.TUNE_GRID)}개(기본값이 그 안에 있다)에서 조기 종료 묶음으로 골랐다(교차검증 첫 seed·첫 접힘; {n["rounds"]}절). 모든 모형을 조기 종료 묶음의 척도가 '
        f'{sr.PATIENCE}라운드 좋아지지 않을 때까지(상한 {sr.CAP:,}라운드) 돌려 그 척도가 가장 좋은 라운드를 쓴다(인내 {sr.PATIENCE}). 인내 {sr.STOP}은 같은 적합에서 민감도로만 계산했다.',
        f'- 모형 {len(sr.MODELS)}개: ' + ', '.join(sr.MODELS) + '. 보조(Task 1): ' + ', '.join(sr.SECONDARY) + ', B2-equal. 날것 구조 보조 모형(Task 1): ' + ', '.join(sr.RAW_MODELS)
        + '(이전의 날것 칸 그대로; 주 모형은 후보에 따라 달라지는 칸만 가진다. DESIGN 5). 넣는 순서를 보는 모형(Task 1, DESIGN 6-3; I 없이 B1에 K, H, R, C의 부분집합을 더한 것): '
        + ', '.join(sr.ORDER) + '.',
        f'- 주 척도(DESIGN 7): {rep.NAMES[rep.PRIMARY[0]]}(분할마다 후보별로 기록된 처방과 아닌 처방의 점수 AUC를 후보에 걸쳐 평균, 분할에 걸쳐 평균; 양성 수 가중 평균은 민감도). '
        f'보조 척도: {rep.NAMES[rep.PRIMARY[2]]}(B1 대비 log loss가 줄어든 비율: (log loss(B1) − log loss(모형)) / log loss(B1); log loss는 처방당 bit). 둘 다 계통 bootstrap의 추출마다 다시 계산한다. '
        f'그룹 g가 더한다는 판정은 B3+g − B3의 {rep.NAMES[rep.PRIMARY[0]]} {rep.CI}% 구간이 교차검증과 test 모두에서 영보다 위일 때다. 두 척도가 엇갈리는 곳의 원인 분석(DESIGN 7)은 `results/logloss_parts/README.md`.',
        '- 나머지 척도: log loss(보정한 점수, 처방당 bit), 처방별 AUC, nDCG@10, Recall@10; nDCG와 Recall은 @5, @20과 민감도로 @50, @100도 보고한다(@50과 @100은 저장된 순위에서 계산; '
        '후보 수보다 작은 절단점만).',
        '- IPC 분류 수준(DESIGN 6-4): 적응증을 KTKP 질병 기록의 IPC A61P 하위분류로 읽고(코드가 여럿이면 모두) Task 1의 같은 모형, 조정, 분할, 학습 규칙, 순열 규칙으로 '
        '다시 학습하고 평가했다. 일치 규칙 민감도와 SHAP은 이 수준에서 하지 않는다.', '']
    for t, _, key in tasks:
        S['design'] += [f'### {TITLES[key].split(":")[0]}', '', sizes(t), '', dims(t), '']
    S['design'] += [f'### {TITLES["ipc"].split(":")[0]}', '', sizes(TI), '']
    for t, _, key in tasks:
        for run, name in runs().items():
            S[key] += [f'### {name}: 수준', sec(t, 'Levels', run), '', f'### {name}: 대비', sec(t, 'Nested contrasts (A - B)', run), '',
                       f'### {name}: 인내 {sr.STOP} 민감도: 수준', t.block(f'Patience-50 sensitivity: levels, {run}'), '',
                       f'### {name}: 인내 {sr.STOP} 민감도: 대비', t.block(f'Patience-50 sensitivity: nested contrasts (A - B), {run}'), '',
                       f'### {name}: 그룹을 B3에 더한 증분과 조건부 증분', sec(t, 'Feature groups added to B3 and conditional increments', run), '',
                       f'### {name}: nDCG와 Recall 절단점별 수준', sec(t, 'nDCG and Recall by cutoff: levels', run), '',
                       f'### {name}: nDCG와 Recall 절단점별 대비', sec(t, 'nDCG and Recall by cutoff: contrasts (A - B)', run), '',
                       f'### {name}: 후보 빈도 3분위별', sec(t, 'Candidate-frequency thirds', run), '',
                       f'### {name}: 평가 처방과 계통 수', sec(t, 'Formulas and lineages behind each measure', run), '']
            if key == 'first':
                S[key] += [f'### {name}: 넣는 순서(DESIGN 6-3)', sec(t, 'Order of the groups I, K, H, R, C (DESIGN 6-3): increments by the size of the subset they are added to', run), '',
                           f'### {name}: 날것 구조 보조 모형: 수준', sec(t, 'Raw-structure models, levels', run), '',
                           f'### {name}: 날것 구조 보조 모형: 대비', sec(t, 'Raw-structure models, nested contrasts (A - B)', run), '',
                           f'### {name}: 희귀 약재 부분집합(탐색적)',
                           sec(t, 'Rare-herb subgroup (exploratory, DESIGN 6-2, added after results were seen)', run), '']
            else:
                S[key] += [f'### {name}: 용량 예측 수준', sec(t, 'Dose prediction given the true herb set: levels', run), '',
                           f'### {name}: 용량 예측 대비', sec(t, 'Dose prediction given the true herb set: nested contrasts (A - B)', run), '',
                           f'### {name}: 용량 예측의 처방과 계통 수',
                           sec(t, 'Dose prediction given the true herb set: formulas and lineages per measure', run), '']
    for run, name in runs().items():
        S['ipc'] += [f'### {name}: 수준', sec(TI, 'Levels', run), '', f'### {name}: 대비', sec(TI, 'Nested contrasts (A - B)', run), '',
                     f'### {name}: 넣는 순서(DESIGN 6-3)', sec(TI, 'Order of the groups I, K, H, R, C (DESIGN 6-3): increments by the size of the subset they are added to', run), '',
                     f'### {name}: 그룹을 B3에 더한 증분과 조건부 증분', sec(TI, 'Feature groups added to B3 and conditional increments', run), '',
                     f'### {name}: nDCG와 Recall 절단점별 수준', sec(TI, 'nDCG and Recall by cutoff: levels', run), '',
                     f'### {name}: nDCG와 Recall 절단점별 대비', sec(TI, 'nDCG and Recall by cutoff: contrasts (A - B)', run), '',
                     f'### {name}: 보조, 약재 구성 없이(B2 + H, R, C)', sec(TI, 'Secondary, without the herb composition (B2 + H, R, C): levels', run), '',
                     f'### {name}: 평가 처방과 계통 수', sec(TI, 'Formulas and lineages behind each measure', run), '']
    S['ipc'] += ['### 순열 검정', TI.block('Permutation tests'), '', TI.block('Permutation rule'), '',
                 '### 조정과 라운드', TI.block('Tuning'), '', TI.block('Rounds chosen by the patience-100 rule'), '']
    S['sens'] += ['코드 규칙(질병 코드가 같을 때만)과 이름 규칙(두 이름에 한자가 모두 있으면 한자, 아니면 한글; 별칭은 양쪽).', '']
    S['perm'] += ['약재 → 벡터 배정을 섞고 모형을 다시 맞춘다(DESIGN 7). 교차검증 첫 seed. 그룹마다 모든 순열이 끝났을 때만 p를 낸다.', '']
    S['rounds'] += ['모형마다 같은 조정 예산(설정 ' + f'{len(sr.TUNE_GRID)}개, 조기 종료 묶음에서 인내 {sr.PATIENCE} 규칙의 최적 라운드의 척도가 가장 좋은 설정; DESIGN 6-1)으로 정한 설정:', '',
                    '**Task 1**', tuning_lines(T1), '', '**Task 2**', tuning_lines(T2), '',
                    f'인내 {sr.PATIENCE}으로 정한 라운드(DESIGN 6-1; 인내 {sr.STOP} 민감도의 라운드는 같은 기록에서 구했다). Task 1: {rounds_lines(T1)}. Task 2: {rounds_lines(T2)}.', '',
                    f'날것 구조 보조 모형(Task 1, 교차검증)의 최적 라운드, 학습한 라운드와 상한까지 돌린 분할: {raw_rounds_line(T1)}.', '']
    S['calib'] += [f'교차검증, Task 1: {calibration_line(T1)}. Task 2: {calibration_line(T2)}.', '']
    for t, title, key in tasks:
        head = f'### {title.split(" (")[0]}'
        S['sens'] += [head, t.block('B2 - B1 by listed-indication match rule'), '']
        S['perm'] += [head, t.block('Permutation tests'), '', t.block('Permutation rule'), '']
        S['rounds'] += [head, t.block('Tuning'), '', t.block('Rounds chosen by the patience-100 rule'), '', t.block('Sensitivity: '), '']
        S['calib'] += [head, t.block('Calibration check on held-out candidate rows, cv'), '']
    figs = [root / f'simple_t{t}' / 'figures' / f'{name}.png' for t in (1, 2) for name, _, _ in rep.FIGURES[t]]
    missing = [str(f) for f in figs if not f.exists()]
    if missing:
        raise FileNotFoundError(f'learning-curve figures missing: {missing} (written by simple_report.py)')
    S['rounds'] += ['학습 곡선(DESIGN 6-1): 교차검증 첫 seed·첫 접힘의 주 일치 규칙 적합이 라운드마다 적합 행·조기 종료 묶음·held-out 접힘의 값을 기록한다. 그림(png와 pdf): '
                    + ', '.join(f'`{f.relative_to(root)}`' for f in figs) + '.', '']
    w1, w2 = worse_count(T1), worse_count(T2)
    limits = [
        perm_limit(((title.split(' (')[0], t) for t, title, _ in tasks)),
        '**세 그룹은 서로 겹친다.** 하나만 더한 것과 셋을 더한 것을 함께 읽는다(그룹별 증분과 조건부 증분).',
        '**더 큰 모형이 더 작은 모형보다 나쁜 경우**: 구간 전체가 악화 쪽인 중첩 대비가 Task 1에서 ' + ', '.join(f'{name} {w1[r]}건' for r, name in runs().items())
        + ', Task 2에서 ' + ', '.join(f'{name} {w2[r]}건' for r, name in runs().items()) + '이다.',
        f'**log loss**는 보정 기울기와 절편({n["calib"]}절)과 함께 읽는다.',
        '**Recall@k의 분모와 nDCG@k의 이상 순서**는 기록된 적응증(Task 2는 약재) 전부이며 후보에 없는 것도 센다. 처방별 AUC는 후보 양성과 음성이 모두 있는 처방에서만 정의된다.',
        '**평균**은 처방이 아니라 계통에 같은 가중을 준다.',
        '**넣는 순서의 몫**(Shapley 값)은 겹치는 정보를 그 정보를 가진 그룹들에 나눈 것이다. 그룹의 인과적 중요도나 고유 정보량이 아니다.',
        '**IPC 분류 수준**에서는 서로 다른 적응증이 한 분류에 들어가므로 같은 분류의 다른 적응증도 맞힌 것으로 센다. 측정 단위만 바뀌고 질문은 같다.',
        '**test**는 seed 세 개로 세 번 맞춘 모형의 평균이다.',
        '후보 어휘와 빈도는 적합 묶음의 처방(용량이 없는 처방 포함)에서 센다.',
        '해석 범위: 문헌에 기록된 처방–적응증 관계의 예측 성능이며, 생물학적 상호작용이나 인과적 기전을 보인 것이 아니다.']
    S['limits'] += [f'{i}. {x}' for i, x in enumerate(limits, 1)] + ['']
    shap = ('SHAP 분석(DESIGN 11): `results/simple_shap/README.md`; 칸 수준의 SHAP은 날것 구조 보조 모형의 `results/simple_shap/raw/README.md`; 같은 stamp의 저장 모형에서 만들었다.' if (root / 'simple_shap' / 'stamp.json').exists()
            else 'SHAP 분석(DESIGN 11): 이 실행에서는 아직 만들지 않았다.')
    S['open'] += [f'- {shap}', f'- {rep.FIXED}라운드 고정 민감도(교차검증 첫 seed): {fixed_line(T1)}. 표는 {n["rounds"]}절.']
    mine = (f'; this summary at commit {own["git_commit"][:8]} (clean {own["git_clean"]}), simple_summary.py sha256 '
            f'{own["code"]["experiments/ktkp_rules/simple_summary.py"][:12]}' if own else '')
    head = [f'<!-- provenance: the fits ran at commit {stamp["git_commit"][:8]} (clean {stamp["git_clean"]}); the report tables at commit '
            f'{report["report_git_commit"][:8]} (clean {report["report_git_clean"]}){mine}; DESIGN sha256 {stamp["design_sha256"][:12]}; '
            'the full stamps are results/simple_t1/stamp.json and report_run.json -->', '',
            '# KTKP 처방–적응증 예측: 결과 정리 (발표 자료용)', '',
            *([f'**스모크 실행: 교차검증의 첫 seed와 첫 접힘만, test 없음, 그룹마다 순열 {rep.NPERM}회. 이 연구의 결과가 아니다.**', ''] if rep.SMOKE_PLAN else []),
            '이 문서의 모든 수치는 같은 실행의 보고서 표(`results/simple_t1`, `results/simple_t2`, `results/simple_t1_ipc`)에서 `simple_summary.py`가 읽어 넣었다. '
            f'값 뒤의 대괄호는 {rep.CI}% 구간이다(계통 bootstrap). log loss는 낮을수록 좋으므로 차이가 음수이면 개선이다. '
            f'모형을 맞춘 commit {stamp["git_commit"][:8]}, 보고서 표를 만든 commit {report["report_git_commit"][:8]}.', '']
    body = [x for k in TITLES for x in (f'## {n[k]}. {TITLES[k]}', '', *S[k])]
    return '\n'.join(head + body) + '\n'


def main():
    text = build(ROOT, pv.current(sr.THREADS, inputs=(), smoke=sr.SMOKE))       # a main run refuses a dirty tree (N-CP-03)
    (ROOT / 'simple_report.md').write_text(text, encoding='utf-8')
    print(len(text.splitlines()), 'lines ->', ROOT / 'simple_report.md')


if __name__ == '__main__':
    main()
