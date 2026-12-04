#!/usr/bin/env python3
"""Task 1 controls (runs in t1_controls.sh).

  t1_controls.py tables DIR   KTKP tables with the herb -> monograph assignment permuted (fixed seed) among the herbs that are used
                              by some formula and have monograph content (indications, nature / taste, meridians or efficacy terms):
                              herb h receives the whole monograph record of herb pi(h) (herb.tsv monograph columns, herb_ind.tsv,
                              herb_eft.tsv); every other table is a symlink to the real one. Formulas, labels, doses, compounds and
                              lineages are unchanged, so B, E and C are the same and only T describes the wrong herbs.
  t1_controls.py report       results/outer_cv_permuted/paired.tsv: real and permuted monograph arms paired on the same held-out
                              formulas (lineage bootstrap of outer_cv.lineage_summary); results/outer_cv_sens/summary.tsv: contrasts
                              per sensitivity variant, the default row from the seed-0 splits of results/outer_cv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import outer_cv

HERE = Path(__file__).resolve().parent
TABLES = HERE.parents[1] / 'data' / 'ktkp_api' / 'tables'   # <repository>/data/ktkp_api/tables
RES = HERE / 'results'
PERM_SEED = 20261122
MONO_COLS = ['tmprmnt', 'actPart', 'mono_book', 'mono_book_key', 'mono_year', 'n_mono_ind', 'n_eft']
SENS = ['minsup3', 'minsup10', 'knn10', 'knn50', 'nneg50', 'nneg300']
SENS_CONTRASTS = [('M4k', 'M2'), ('M4', 'M2'), ('M7', 'M4')]


def permute(seed):
    """Tables herb, herb_ind, herb_eft with the herb -> monograph assignment permuted by seed (see the module docstring); the pool
    (row indices of herb.tsv) and donor[k], the herb whose monograph pool[k] receives. perm99.py uses other seeds."""
    rd = lambda n: pd.read_csv(TABLES / f'{n}.tsv', sep='\t', dtype=str, keep_default_na=False)
    herb, hi, he, fh = rd('herb'), rd('herb_ind'), rd('herb_eft'), rd('formula_herb')
    has = (herb.n_mono_ind.astype(int) > 0) | (herb.tmprmnt != '') | (herb.actPart != '') | herb.medCd.isin(he.medCd)
    pool = np.flatnonzero(has & herb.medCd.isin(fh.medCd))
    donor = pool[np.random.default_rng(seed).permutation(len(pool))]      # herb pool[k] receives the monograph of donor[k]
    herb.loc[pool, MONO_COLS] = herb.loc[donor, MONO_COLS].to_numpy()
    to = dict(zip(herb.medCd[donor], herb.medCd[pool]))
    for t in (hi, he):
        t['medCd'] = t.medCd.map(lambda c: to.get(c, c))
    return dict(herb=herb, herb_ind=hi, herb_eft=he), pool, donor


def write_tables(tabs, out):
    """The permuted tables into out, every other table as a symlink to the real one."""
    out.mkdir(parents=True, exist_ok=True)
    for name, t in tabs.items():
        t.to_csv(out / f'{name}.tsv', sep='\t', index=False)
        back = pd.read_csv(out / f'{name}.tsv', sep='\t', dtype=str, keep_default_na=False)
        assert back.equals(t), name
    for f in TABLES.iterdir():
        if not (out / f.name).exists():
            (out / f.name).symlink_to(f)


def tables(out):
    tabs, pool, donor = permute(PERM_SEED)
    write_tables(tabs, out)
    print(f'{len(pool)} herbs permuted, {int((pool == donor).sum())} keep their own monograph')
    (RES / 'outer_cv_permuted').mkdir(parents=True, exist_ok=True)
    (RES / 'outer_cv_permuted' / 'permutation.tsv').write_text(
        f'quantity\tvalue\nherbs_permuted\t{len(pool)}\nherbs_keeping_own_monograph\t{int((pool == donor).sum())}\n', encoding='utf-8')


def load(work, seeds=outer_cv.SEEDS):
    parts = [pd.read_csv(p, sep='\t', dtype={'lineage': str, 'formula': str}).assign(seed=sd, fold=str(k))
             for sd in seeds for k in range(5) for p in [work / f's{sd}_f{k}' / 'a.tsv.gz'] if p.exists()]
    return pd.concat(parts, ignore_index=True)


def report():
    real, perm = load(RES / 'outer_cv' / '_work'), load(RES / 'outer_cv_permuted' / '_work')
    key = ['seed', 'formula']
    assert real[key].equals(perm[key]), 'same held-out formulas in the same order'
    same = {m: max(np.nanmax(np.abs(real[f'{k}_{m}'] - perm[f'{k}_{m}'])) for k in ('auc', 'ap', 'hits')) for m in ('M0', 'M2', 'frequency', 'neighbour')}
    arms = [c[4:] for c in perm.columns if c.startswith('auc_M') and c[4:] not in same]
    data = real.join(perm[[f'{k}_{m}' for m in arms for k in outer_cv.METRICS]].rename(columns=lambda c: c + 'perm'))
    methods = ['M0', 'M2', *arms, *(m + 'perm' for m in arms)]
    contrasts = [('M4k', 'M2'), ('M4kperm', 'M2'), ('M4k', 'M4kperm'), ('M4', 'M2'), ('M4perm', 'M2'), ('M4', 'M4perm'),
                 ('M1k', 'M0'), ('M1kperm', 'M0'), ('M1', 'M0'), ('M1perm', 'M0')]
    paired, _ = outer_cv.lineage_summary(data, methods, contrasts, {}, sorted(data.seed.unique()))
    paired.insert(0, 'set', 'a')
    paired['note'] = 'unmatched metrics of *perm use the permuted monograph listing'
    paired.to_csv(RES / 'outer_cv_permuted' / 'paired.tsv', sep='\t', index=False, float_format='%.8f')
    print('max |real - permuted| of arms without T (auc, ap, hits):', same)
    print(paired.loc[paired.kind == 'contrast', ['method', 'auc', 'auc_lo', 'auc_hi', 'recall10', 'recall10_lo', 'recall10_hi']].to_string(index=False))

    rows = []
    for variant, work, seeds in [('default', RES / 'outer_cv' / '_work', (0,)), *((v, RES / 'outer_cv_sens' / v / '_work', (0,)) for v in SENS)]:
        data = load(work, seeds)
        assert sorted(data.fold.unique()) == list('01234'), (variant, 'all five folds of seed 0')
        methods = sorted({m for a, b in SENS_CONTRASTS for m in (a, b)})
        summary, _ = outer_cv.lineage_summary(data, methods, SENS_CONTRASTS, {}, [0])
        for _, r in summary[summary.kind == 'contrast'].iterrows():
            rows.append(dict(variant=variant, contrast=r.method, auc=r.auc, auc_lo=r.auc_lo, auc_hi=r.auc_hi,
                             recall10=r.recall10, recall10_lo=r.recall10_lo, recall10_hi=r.recall10_hi,
                             n_lineages=r.n_lineages, n_formulas=r.n_formulas))
    sens = pd.DataFrame(rows)
    sens.to_csv(RES / 'outer_cv_sens' / 'summary.tsv', sep='\t', index=False, float_format='%.8f')
    print(sens.to_string(index=False))


if __name__ == '__main__':
    tables(Path(sys.argv[2])) if sys.argv[1] == 'tables' else report()
