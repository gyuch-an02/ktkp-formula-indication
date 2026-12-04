#!/usr/bin/env python3
"""Repeated permutation test of the monograph reassignment control (PROTOCOL.md, "문헌 재배정 대조를 반복 순열 검정으로 확장").

Permutation k = 1..99 permutes the herb -> monograph assignment with seed t1_controls.PERM_SEED + k (t1_controls.permute: the
same pool of 1,872 herbs and the same construction as the single permuted control; herbs drawn to keep their own monograph are
kept, counted as fixed points). Per permutation the arm M4k (records + label-free monographs) is refitted on the five folds of
CV seed 0, Task 1 (outer_cv.py, set a) and Task 2 (task2_formula.py); M2 (records only) does not read the monographs, so the saved
seed-0 values of results/outer_cv and results/task2 are used (permutation 1 also refits M2: m2_identity.tsv).
Statistic: lineage-weighted mean over the held-out formulas of AUC(M4k permuted) - AUC(M2) (per-formula difference, mean within
lineage, equal lineage weights: the seed-0 averaging of outer_cv.lineage_summary / task2_formula.summarize); Task 2 also the
known-size F1 (f1true). Observed: the same with the saved true-monograph M4k. One-sided p = (1 + #{null >= observed}) / (1 + K),
K = the number of complete permutations (1..K, both tasks).

  perm99.py tables K DIR    permuted tables of permutation K into DIR (other tables symlinked)
  perm99.py collect K DIR   per-formula M4k values of the runs in DIR/t1, DIR/t2 -> results/{outer_cv,task2}_perm99/perm/pKKK.tsv.gz
  perm99.py repro DIR       true-tables refit of M4k (seed 0, fold 0) in DIR/t1, DIR/t2 versus the saved values -> m4k_reproduction.tsv
  perm99.py report          null.tsv, summary.tsv, null.png in both result directories
Runs: perm99_run.sh.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import t1_controls as t1c
import task2_formula as t2

warnings.simplefilter('ignore', pd.errors.PerformanceWarning)   # task2_formula's column-wise frames

RES = t1c.RES
OUT = {'t1': RES / 'outer_cv_perm99', 't2': RES / 'task2_perm99'}
CV = [str(k) for k in range(5)]
METRICS = {'t1': ('auc',), 't2': ('auc', 'f1true')}
N = 99


def seed(k):
    return t1c.PERM_SEED + k


def p_value(null, observed):
    """One-sided permutation p: (1 + #{null >= observed}) / (1 + len(null))."""
    return (1 + int((np.asarray(null) >= observed).sum())) / (1 + len(null))


def contrast(lineage, x):
    """Lineage-weighted mean of per-formula values x (NaN skipped)."""
    return pd.Series(np.asarray(x, float)).groupby(np.asarray(lineage)).mean().mean()


def t1_table(work, folds=CV):
    t = t1c.load(work, (0,))
    assert sorted(t.fold.unique()) == folds, (work, 'the folds of seed 0')
    return t.reset_index(drop=True)


def t2_table(out, folds=CV):
    raw, _ = t2.load(out, folds, (0,))
    return raw, t2.per_formula(raw)


def real(task):
    """Saved seed-0 per-formula table (Task 2: raw table and per-formula metrics)."""
    return t1_table(RES / 'outer_cv' / '_work') if task == 't1' else t2_table(RES / 'task2')


def compare(p, r, arm):
    """Columns of arm in p versus r on the same rows: (columns, all identical incl. NaN, max |difference|)."""
    cols = [c for c in p if c.endswith(f'_{arm}')]
    a, b = p[cols].to_numpy(float), r[cols].to_numpy(float)
    return len(cols), bool(np.array_equal(a, b, equal_nan=True)), float(np.nanmax(np.abs(a - b)))


def check_rows(p, r):
    assert p.formula.tolist() == r.formula.tolist(), 'same held-out formulas in the same order'


def collect(k, W):
    p1, r1 = t1_table(W / 't1' / '_work'), real('t1')
    (p2raw, p2), (r2raw, r2) = t2_table(W / 't2'), real('t2')
    check_rows(p1, r1), check_rows(p2, r2)
    if 'auc_M2' in p1:              # identity check of the records-only arm (permutation 1)
        rows = [dict(task=task, permutation=k, **dict(zip(('columns', 'identical', 'max_abs_diff'), compare(p, r, 'M2'))))
                for task, p, r in (('t1', p1, r1), ('t2', p2raw, r2raw))]
        for row in rows:
            pd.DataFrame([row]).to_csv(OUT[row['task']] / 'm2_identity.tsv', sep='\t', index=False)
            assert row['identical'], row
    for task, p in (('t1', p1), ('t2', p2)):
        (OUT[task] / 'perm').mkdir(parents=True, exist_ok=True)
        p[['formula', *(f'{m}_M4k' for m in METRICS[task])]].to_csv(
            OUT[task] / 'perm' / f'p{k:03d}.tsv.gz', sep='\t', index=False, compression={'method': 'gzip', 'mtime': 0})


def repro(W):
    p1, r1 = t1_table(W / 't1' / '_work', ['0']), real('t1')
    r1 = r1[r1.fold == '0'].reset_index(drop=True)
    (p2raw, _), (r2raw, _) = t2_table(W / 't2', ['0']), t2_table(RES / 'task2', ['0'])
    check_rows(p1, r1), check_rows(p2raw, r2raw)
    for task, p, r in (('t1', p1, r1), ('t2', p2raw, r2raw)):
        OUT[task].mkdir(parents=True, exist_ok=True)
        pd.DataFrame([dict(task=task, seed=0, fold=0, **dict(zip(('columns', 'identical', 'max_abs_diff'), compare(p, r, 'M4k'))))]).to_csv(
            OUT[task] / 'm4k_reproduction.tsv', sep='\t', index=False)


def report():
    done = lambda k: all((OUT[t] / 'perm' / f'p{k:03d}.tsv.gz').exists() for t in OUT)
    K = next((k - 1 for k in range(1, N + 1) if not done(k)), N)         # permutations 1..K complete for both tasks
    assert K > 0, 'no complete permutation'
    fixed = [int((pool == donor).sum()) for k in range(1, K + 1) for _, pool, donor in [t1c.permute(seed(k))]]
    saved = {'t1': pd.read_csv(RES / 'outer_cv_sens' / 'summary.tsv', sep='\t').query("variant == 'default' and contrast == 'M4k-M2'"),
             't2': pd.read_csv(RES / 'task2_sens' / 'summary.tsv', sep='\t').query("variant == 'default' and contrast == 'M4k-M2'")}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for task in OUT:
        r = real('t1') if task == 't1' else real('t2')[1]
        null = pd.DataFrame(dict(permutation=range(1, K + 1), seed=[seed(k) for k in range(1, K + 1)], fixed_points=fixed))
        rows = []
        for m in METRICS[task]:
            observed = contrast(r.lineage, r[f'{m}_M4k'] - r[f'{m}_M2'])
            assert abs(observed - saved[task][m].item()) < 5e-9, (task, m, observed, 'the saved seed-0 contrast (outer_cv_sens / task2_sens default)')
            col = 'statistic' if m == 'auc' else f'statistic_{m}'
            stats = []
            for k in range(1, K + 1):
                p = pd.read_csv(OUT[task] / 'perm' / f'p{k:03d}.tsv.gz', sep='\t', dtype={'formula': str})
                check_rows(p, r)
                stats.append(contrast(r.lineage, p[f'{m}_M4k'] - r[f'{m}_M2']))
            null[col] = v = np.array(stats)
            lo, hi = np.percentile(v, [2.5, 97.5])
            rows.append(dict(metric=m, contrast='M4k-M2', observed=observed, null_mean=v.mean(), null_sd=v.std(ddof=1), null_min=v.min(),
                             null_max=v.max(), null_p2_5=lo, null_p97_5=hi, n_ge_observed=int((v >= observed).sum()),
                             p=p_value(v, observed), K=K))
        null.to_csv(OUT[task] / 'null.tsv', sep='\t', index=False, float_format='%.10f')
        summary = pd.DataFrame(rows)
        summary.to_csv(OUT[task] / 'summary.tsv', sep='\t', index=False, float_format='%.10f')
        print(task, summary.to_string(index=False), sep='\n')
        fig, axes = plt.subplots(1, len(rows), figsize=(3.2 * len(rows), 2.6), squeeze=False)
        for ax, row in zip(axes[0], rows):
            col = 'statistic' if row['metric'] == 'auc' else f'statistic_{row["metric"]}'
            ax.hist(null[col], bins=20, color='0.6')
            ax.axvline(row['observed'], color='k', lw=1)
            ax.set_xlabel(f'{row["metric"]}: M4k - M2 (seed 0, 5 folds)')
            ax.set_ylabel('permutations')
        fig.tight_layout()
        fig.savefig(OUT[task] / 'null.png', dpi=150)
        plt.close(fig)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'tables':
        tabs, pool, donor = t1c.permute(seed(int(sys.argv[2])))
        t1c.write_tables(tabs, Path(sys.argv[3]))
        print(f'permutation {sys.argv[2]} (seed {seed(int(sys.argv[2]))}): {len(pool)} herbs, {int((pool == donor).sum())} fixed points')
    elif cmd == 'collect':
        collect(int(sys.argv[2]), Path(sys.argv[3]))
    elif cmd == 'repro':
        repro(Path(sys.argv[2]))
    else:
        report()
