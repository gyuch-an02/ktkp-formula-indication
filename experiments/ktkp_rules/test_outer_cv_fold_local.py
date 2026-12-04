#!/usr/bin/env python3
"""Fold-locality test of outer_cv.py (seed 0, fold 0; sets b and a).

Every indication of the held-out formulas of the fold is replaced by a random indication and the fold is refitted. Fold-local
code must give the same fold vocabulary, book categories, fitting rows, labels and features, the same held-out rows and
features, and the same scores of every model and comparator (all of them, including the source-C statistics, come from the
fitting lineages only). The real-label run must also reproduce the saved per-formula metrics in results/outer_cv/_work/s0_f0/.
Since 2026-11-22 night both refits also build the structure source S (KTKP_STRUCT=1): its columns are among the compared
features and its arms (outer_cv.STRUCT_ARMS) among the compared scores; the saved table has no S arms, so the reproduction check
compares its columns and requires every extra column to belong to an S arm.

    python test_outer_cv_fold_local.py     (two refits in parallel, about 30 min on 3 CPU threads each; exit code 1 on any failure)
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from outer_cv import METRICS, STRUCT_ARMS

HERE = Path(__file__).resolve().parent
TABLES = HERE.parents[1] / 'data' / 'ktkp_api' / 'tables'   # <repository>/data/ktkp_api/tables
RES = HERE / 'results' / 'outer_cv'
OUT = RES / '_selftest'
SEED, FOLD, SETS = 0, 0, 'ba'
ENV = dict(os.environ, STEP3_DEVICE='cpu', STEP3_THREADS='3', OMP_NUM_THREADS='3', OPENBLAS_NUM_THREADS='3',
           MKL_NUM_THREADS='3', OMP_WAIT_POLICY='PASSIVE',   # the settings of the outer CV run (results/outer_cv/README.md)
           KTKP_STRUCT='1')                                 # structure source S as well


def fit(tag, tables):
    code = f'import outer_cv; outer_cv.run({SEED}, {FOLD}, {SETS!r}, dump={str(OUT / tag)!r})'
    return subprocess.Popen([sys.executable, '-c', code], cwd=HERE, env=dict(ENV, KTKP_TABLES=str(tables)))


def load(tag):
    return {k: dict(np.load(OUT / f'{tag}_{k}.npz')) for k in SETS}


def heldout_formulas():
    path = OUT / 'heldout_formulas.txt'
    code = (f'import step3_models as m; open({str(path)!r}, "w").write("\\n".join(m.AF.preCd.to_numpy(str)[m.cv_masks({SEED}) == {FOLD}]))')
    subprocess.run([sys.executable, '-c', code], cwd=HERE, env=dict(ENV, STEP3_OUT='outer_cv/_selftest/heldout', KTKP_SPLIT='lineage'), check=True)
    return path.read_text().split()


def perturbed_tables(valid_formulas):
    d = OUT / 'tables_perturbed'
    d.mkdir(parents=True, exist_ok=True)
    for f in TABLES.iterdir():
        if f.name != 'formula_ind.tsv' and not (d / f.name).exists():
            (d / f.name).symlink_to(f)
    fi = pd.read_csv(TABLES / 'formula_ind.tsv', sep='\t', dtype=str, keep_default_na=False)
    v = fi.preCd.isin(valid_formulas).to_numpy()
    fi.loc[v, 'disCd'] = np.random.default_rng(20261121).choice(fi.disCd[~v].unique(), v.sum())
    fi.to_csv(d / 'formula_ind.tsv', sep='\t', index=False)
    return d, int(v.sum())


def compare(a, b, setname):
    rows = []
    add = lambda check, ok, note='': rows.append(dict(set=setname, check=check, passed=bool(ok), note=note))
    add('held-out formulas', np.array_equal(a['valid_formulas'], b['valid_formulas']))
    add('fold vocabulary', np.array_equal(a['vocab'], b['vocab']), f"{len(a['vocab'])} indications")
    add('book categories', np.array_equal(a['books'], b['books']))
    same_train = np.array_equal(a['train_rows'], b['train_rows'])
    add('fitting rows', same_train, f"{a['train_rows'].shape[1]} rows")
    add('fitting labels', same_train and np.array_equal(a['y_train'], b['y_train']))
    diff = int((a['x_train'] != b['x_train']).sum())
    add('fitting features (per-column sha256)', diff == 0, f"{len(a['x_train'])} columns, {diff} differ")
    same = a['x_valid'].shape == b['x_valid'].shape and bool((a['x_valid'] == b['x_valid']).all())
    add('held-out rows and features (per-row hash)', same, f"{len(a['x_valid'])} rows")
    for key in sorted(k for k in a if k.startswith('score_')):
        d = np.abs(a[key] - b[key]).max() if a[key].shape == b[key].shape else np.inf
        add(f'held-out scores, {key[6:]}', d == 0, f'max |difference| {d:.3g}')
    add('structure arms scored', all(f'score_{m}' in a for m in STRUCT_ARMS), ', '.join(STRUCT_ARMS))
    changed = float((a['documented_pairs'] != b['documented_pairs']).mean())
    add('perturbation changed held-out labels', changed > 0, f'{changed:.4f} of held-out formula x term cells')
    sv = len(np.setxor1d(a['static_vocab'], b['static_vocab']))
    add('perturbation changed the whole-cohort vocabulary', sv > 0, f'{sv} indications enter or leave it')
    return rows


def reproduce(setname):
    read = lambda p: pd.read_csv(p, sep='\t', dtype={'lineage': str, 'formula': str})
    saved, new = read(RES / '_work' / f's{SEED}_f{FOLD}' / f'{setname}.tsv.gz'), read(OUT / f'real_{setname}.tsv.gz')
    extra = [c for c in new.columns if c not in saved.columns]
    same = (set(saved.columns) <= set(new.columns) and saved.formula.equals(new.formula)
            and len(extra) == len(STRUCT_ARMS) * len(METRICS) and all(c.split('_')[-1] in STRUCT_ARMS for c in extra))
    new = new[saved.columns] if same else new
    num = saved.select_dtypes('number').columns
    d = np.nanmax(np.abs(saved[num].to_numpy() - new[num].to_numpy())) if same else np.inf
    same_nan = same and bool((saved[num].isna().to_numpy() == new[num].isna().to_numpy()).all())
    return dict(set=setname, check='real-label run reproduces the saved per-formula metrics', passed=bool(same_nan and d < 1e-12),
                note=f'{len(new)} formulas, max |difference| {d:.3g}; {len(extra)} extra columns of the S arms')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tables, n = perturbed_tables(heldout_formulas())
    jobs = [fit('real', TABLES), fit('perturbed', tables)]
    assert all(j.wait() == 0 for j in jobs)
    real, perturbed = load('real'), load('perturbed')
    rows = []
    for k in SETS:
        rows.append(reproduce(k))
        rows += compare(real[k], perturbed[k], k)
    df = pd.DataFrame(rows)
    df.to_csv(RES / 'fold_locality_test.tsv', sep='\t', index=False)
    print(f'{n} formula-indication rows of the held-out formulas replaced')
    print(df.to_string(index=False))
    sys.exit(0 if df.passed.all() else 1)


if __name__ == '__main__':
    main()
