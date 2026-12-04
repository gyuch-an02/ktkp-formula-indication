#!/usr/bin/env python3
"""Why Label-AUC and log loss can disagree (DESIGN 7 (c); user decision 2026-12-03; post hoc and descriptive: no fit, no test statistic).

Label-AUC ranks the held-out formulas within each candidate. Log loss also scores how well the model knows each candidate's overall rate. Per
split (seed, fold) and model, every entry (formula, candidate) of the log loss (bits, Platt-calibrated as in simple_run evaluate) is split into
  base     the log loss of the model's mean calibrated probability for that candidate over the split's held-out formulas (what the model says
           about the candidate's rate, nothing about which formula), and
  within   the rest (log loss minus base): what the formula-to-formula differences of the probabilities add; Label-AUC looks only at these.
A formula's value is the sum over the candidates (bits per formula, as the report's log loss), over all candidates and per third of the candidates by
frequency (the share of the reference formulas, candidates.tsv.gz; equal-count thirds per split in the order of (share, candidate key)).
Label-AUC is computed over the same candidate sets (simple_features.label_auc). Levels of B3, B3+H, B3+R, B3+C, B3+H+R+C and the contrasts
B3+g - B3 (g = H, R, C) and B3+H+R+C - B3, with the report's lineage summary and bootstrap draws (simple_report.lineage_draws; Label-AUC per draw
as simple_report.label_auc_run), CV (seeds x folds) and test, for results/simple_t1 (code level), simple_t1_ipc (IPC level) and simple_t2.
Checks before writing: the parts sum to each formula's log loss in formulas.tsv.gz; the all-candidate Label-AUC equals levels.tsv and the
all-candidate log-loss contrast equals contrasts.tsv; the three runs carry one stamp that still matches the files (provenance.require_accepted).
Writes results/logloss_parts/parts.tsv (one row per folder, run, kind, name, subset, measure), splits.tsv (the point values of every split, for
the seed-to-seed spread), README.md (the tables) and run.json (stamps).
    python logloss_parts.py [--smoke]
"""
import argparse
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd

import provenance as pv
import simple_features as sf
import simple_report as rep

FOLDERS = ('simple_t1', 'simple_t1_ipc', 'simple_t2')
MODELS = ('B3', 'B3+H', 'B3+R', 'B3+C', 'B3+H+R+C')
CONTRASTS = (('B3+H', 'B3'), ('B3+R', 'B3'), ('B3+C', 'B3'), ('B3+H+R+C', 'B3'))
SUBSETS = ('all', 'rare', 'middle', 'common')        # all candidates, then the frequency thirds, least frequent first
PARTS = ('logloss', 'logloss_base', 'logloss_within')
OUT = pv.RESULTS / 'logloss_parts'


def parts(S, P, ab):
    """Per entry of S (formulas x candidates scores) with labels P: (total, base), the log loss in bits after Platt scaling ab (sf.log_loss_bits)
    and the log loss of the candidate's mean calibrated probability over the rows; within = total - base."""
    total = sf.log_loss_bits(S, P, ab)
    q = (1 / (1 + np.exp(-(ab[0] * np.asarray(S, np.float64) + ab[1])))).mean(0)
    q = np.clip(q, 1e-300, 1 - 1e-16)                 # a mean of probabilities strictly inside (0, 1) unless every row saturates
    return total, np.where(P, -np.log2(q), -np.log2(1 - q))


def thirds(share, key):
    """0, 1, 2 per candidate: equal-count thirds in the order of (share, key), least frequent first (sizes differ by at most one)."""
    order = np.lexsort((key, share))
    out = np.empty(len(share), int)
    out[order] = np.arange(len(share)) * 3 // len(share)
    return out


def read_split(work):
    """The held-out formulas (formula, lineage, logloss_<model>), the candidates (candidate, share) and the labels P of one split."""
    F = pd.read_csv(work / 'formulas.tsv.gz', sep='\t', dtype={'formula': str, 'lineage': str})
    cand = pd.read_csv(work / 'candidates.tsv.gz', sep='\t', dtype={'candidate': str})
    pos = pd.read_csv(work / 'positives.tsv.gz', sep='\t', dtype={'formula': str, 'candidate': str}, usecols=['formula', 'candidate'])
    fi, ci = pd.Index(F.formula).get_indexer(pos.formula), pd.Index(cand.candidate).get_indexer(pos.candidate)
    assert (fi >= 0).all() and (ci >= 0).all(), f'{work}: positives outside the formulas or candidates'
    P = np.zeros((len(F), len(cand)), bool)
    P[fi, ci] = True
    return F, cand, P


def run_values(folder, seeds, folds):
    """({(measure, model, subset): the point value then one per bootstrap draw}, the per-formula table, the per-split point values (seed, fold,
    model, subset, Label-AUC and the plain mean of each log-loss part over the split's formulas)) for one run (the seeds x folds of folder)."""
    works = [pv.RESULTS / folder / '_work' / f's{sd}_f{k}' for sd in seeds for k in folds]
    splits = [read_split(w) for w in works]
    lins = np.array(sorted(set().union(*(F.lineage for F, _, _ in splits))))
    M = np.vstack([np.ones(len(lins)), rep.draws(len(lins))])
    la, per, pts = {}, [], []
    for w, (sd, k), (F, cand, P) in zip(works, [(sd, k) for sd in seeds for k in folds], splits):
        u, lin = np.unique(np.searchsorted(lins, F.lineage), return_inverse=True)
        third = thirds(cand.share.to_numpy(np.float64), cand.candidate.to_numpy(str))
        cols = {'all': np.ones(len(cand), bool), **{s: third == i for i, s in enumerate(SUBSETS[1:])}}
        rows = pd.DataFrame(dict(formula=F.formula, lineage=F.lineage, seed=sd))
        with np.load(w / 'scores.npz') as sc:
            for m in MODELS:
                S, ab = sc[m], json.loads((w / 'fits' / f'{m}.json').read_text())['platt']
                total, base = parts(S, P, ab)
                assert np.allclose(total.sum(1), F[f'logloss_{m}'], rtol=1e-6, atol=1e-6), f'{w} {m}: the log loss differs from formulas.tsv.gz'
                for s, c in cols.items():
                    rows[f'logloss|{m}|{s}'] = total[:, c].sum(1)
                    rows[f'logloss_base|{m}|{s}'] = base[:, c].sum(1)
                    rows[f'logloss_within|{m}|{s}'] = (total[:, c] - base[:, c]).sum(1)
                    la.setdefault((m, s), []).append(sf.label_auc(S[:, c], P[:, c], lin, M[:, u])[0])
                    pts.append(dict(seed=sd, fold=k, model=m, subset=s, label_auc=la[m, s][-1][0],
                                    **{x: rows[f'{x}|{m}|{s}'].mean() for x in PARTS}))
        per.append(rows)
    t = pd.concat(per, ignore_index=True)
    vals = {tuple(k.split('|')): v for k, v in rep.lineage_draws(t, [c for c in t if '|' in c]).items()}
    vals.update({('label_auc', m, s): np.nanmean(v, 0) for (m, s), v in la.items()})
    return vals, t, pd.DataFrame(pts)


def folder_table(folder):
    """(The rows of parts.tsv for one folder: levels and contrasts, every run of the plan, checked against levels.tsv and contrasts.tsv; the
    per-split point values of splits.tsv.)"""
    rows, split_rows = [], []
    lev = pd.read_csv(pv.RESULTS / folder / 'levels.tsv', sep='\t')
    con = pd.read_csv(pv.RESULTS / folder / 'contrasts.tsv', sep='\t')
    q = ((100 - rep.CI) / 2, (100 + rep.CI) / 2)
    for run, folds in rep.RUNS:
        vals, t, pts = run_values(folder, rep.SEEDS, folds)
        split_rows.append(pts.assign(folder=folder, run=run))
        for m in ('B3', 'B3+C'):
            want = lev[(lev.run == run) & (lev.model == m) & (lev.measure == 'label_auc')].value.item()
            assert abs(vals['label_auc', m, 'all'][0] - want) < 1e-9, f'{folder} {run} {m}: Label-AUC differs from levels.tsv'
        for a, b in CONTRASTS:
            want = con[(con.run == run) & (con.contrast == f'{a} - {b}') & (con.measure == 'logloss')].value.item()
            got = vals['logloss', a, 'all'][0] - vals['logloss', b, 'all'][0]
            assert abs(got - want) < 1e-6, f'{folder} {run} {a} - {b}: the log-loss contrast {got} differs from contrasts.tsv {want}'
        for (k, m, s), v in vals.items():
            rows.append(dict(folder=folder, run=run, kind='level', name=m, subset=s, measure=k, value=v[0], lo=np.percentile(v[1:], q[0]),
                             hi=np.percentile(v[1:], q[1])))
        for a, b in CONTRASTS:
            for k in ('label_auc', *PARTS):
                for s in SUBSETS:
                    d = vals[k, a, s] - vals[k, b, s]
                    rows.append(dict(folder=folder, run=run, kind='contrast', name=f'{a} - {b}', subset=s, measure=k, value=d[0],
                                     lo=np.percentile(d[1:], q[0]), hi=np.percentile(d[1:], q[1])))
    return pd.DataFrame(rows), pd.concat(split_rows, ignore_index=True)


def by_seed(sp):
    """Per folder, run, seed and contrast: the mean over the folds of the split differences A - B (all candidates), Label-AUC and log loss."""
    a = sp[sp.subset == 'all'].set_index(['folder', 'run', 'seed', 'fold', 'model'])[['label_auc', 'logloss']]
    out = [(a.xs(x, level='model') - a.xs(y, level='model')).groupby(['folder', 'run', 'seed']).mean().assign(contrast=f'{x} - {y}')
           for x, y in CONTRASTS]
    return pd.concat(out).reset_index()


def readme(tab, sp, stamp):
    """The contrasts of parts.tsv as Markdown, one table per folder and run, then the contrasts per seed (by_seed)."""
    head = {'label_auc': 'ΔLabel-AUC', 'logloss': 'Δlog loss', 'logloss_base': 'Δbase', 'logloss_within': 'Δwithin'}
    out = ['# Label-AUC와 log loss의 갈림 (DESIGN 7 (c), 사후·기술적)', '',
           f'<!-- fits at commit {stamp["git_commit"][:8]}; written by logloss_parts.py -->', '',
           '처방별 log loss(bit, 처방의 후보 전체 합)를 후보마다 두 몫으로 나눈다. base: 그 후보에 대한 모형의 평균 확률(분할의 held-out 처방에 걸친 평균)로 '
           '모든 처방을 채웠을 때의 log loss. within: 나머지(log loss − base), 처방마다 확률이 달라서 생기는 몫이며 Label-AUC가 보는 것은 이것뿐이다. '
           'Δ는 대비(A − B)이고 log loss는 음수가 개선이다. 후보 3분위: 분할마다 참조 처방 빈도(share) 순으로 후보 수를 셋으로 나눈 것(rare가 가장 드묾). '
           '값 뒤의 대괄호는 95% 계통 bootstrap 구간(보고서와 같은 추출).', '']
    for (folder, run), g in tab[tab.kind == 'contrast'].groupby(['folder', 'run'], sort=False):
        out += [f'## {folder}, {run}', '', '| contrast | subset | ' + ' | '.join(head.values()) + ' |', '|' + '---|' * (2 + len(head))]
        for (name, s), h in g.groupby(['name', 'subset'], sort=False):
            cell = lambda k: (lambda r: f'{r.value:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]')(h[h.measure == k].iloc[0])
            out.append(f'| {name} | {s} | ' + ' | '.join(cell(k) for k in head) + ' |')
        out.append('')
    seeds = by_seed(sp)
    out += ['## seed별 (분할 값의 접힘 평균, 후보 전체, bootstrap 없음; 보고서의 대비는 세 seed를 모은 계통 요약)', '',
            '| folder | run | contrast | ' + ' | '.join(f'seed {s}: ΔLabel-AUC / Δlog loss' for s in sorted(seeds.seed.unique())) + ' |',
            '|' + '---|' * (3 + seeds.seed.nunique())]
    for (folder, run, name), g in seeds.groupby(['folder', 'run', 'contrast'], sort=False):
        out.append(f'| {folder} | {run} | {name} | ' + ' | '.join(f'{r.label_auc:+.4f} / {r.logloss:+.4f}' for r in g.sort_values('seed').itertuples()) + ' |')
    return '\n'.join(out) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    smoke = ap.parse_args().smoke
    rep.set_plan(smoke)
    stamps = {f: pv.read(pv.RESULTS / f / 'stamp.json') for f in FOLDERS}
    common = pv.require_accepted(stamps, 'logloss_parts', threads=3, allow_dirty=smoke)
    own = pv.current(threads=3, inputs=(), smoke=smoke)
    with Pool(len(FOLDERS)) as pool:
        tabs = pool.map(folder_table, FOLDERS)
    tab, sp = (pd.concat(x, ignore_index=True) for x in zip(*tabs))
    OUT.mkdir(exist_ok=True)
    tab.to_csv(OUT / 'parts.tsv', sep='\t', index=False, float_format='%.10g')
    sp.to_csv(OUT / 'splits.tsv', sep='\t', index=False, float_format='%.10g')
    (OUT / 'README.md').write_text(readme(tab, sp, common), encoding='utf-8')
    (OUT / 'run.json').write_text(json.dumps(dict(fits=common, process=own), indent=1))


if __name__ == '__main__':
    main()
