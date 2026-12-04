#!/usr/bin/env python3
"""Fold-locality test of task2_formula.py (seed 0, fold 0).

Task 2 predicts herbs and doses from the documented indications, so the held-out labels are the herbs. Every herb of the
held-out formulas of the fold is replaced by a random herb of the other formulas (doses kept) and the fold is refitted.
Fold-local code must give the same vocabulary, candidate herbs, fitting rows, labels and features, the same held-out
features and the same scores of every model and comparator. The real-label run must also reproduce the saved per-formula
table in results/task2/_work/s0_f0/. Rules of the evaluation are recomputed from the tables for the real-label run: the
candidate herbs and the novel pairs (from every formula of the fitting lineages), the copied formula (a fitting formula, all
its herbs), the dose rows (fully dosed formulas with a documented candidate herb), K = documented herb count, the proposed and
proposed unseen pairs of the top-K_med sets and the equal-share weighted Jaccard (from the dumped top-K_med sets and the doses).
Since 2026-11-22 night both refits also build the structure source S (KTKP_STRUCT=1): its columns are among the compared
features and its arms among the compared scores; the saved table has no S arms, so the reproduction check compares its columns
and requires every extra column to belong to an S arm.

    python test_task2_fold_local.py     (two refits in parallel; exit code 1 on any failure)
"""
import itertools
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ['KTKP_STRUCT'] = '1'      # structure source S in both refits and in task2_formula.ARMS (read at import)
import task2_formula  # noqa: E402

HERE = Path(__file__).resolve().parent
TABLES = HERE.parents[1] / 'data' / 'ktkp_api' / 'tables'   # <repository>/data/ktkp_api/tables
RES = HERE / 'results' / 'task2'
OUT = RES / '_selftest'
SEED, FOLD = 0, 0
ENV = dict(os.environ, STEP3_DEVICE='cpu', STEP3_THREADS='3', OMP_NUM_THREADS='3', OPENBLAS_NUM_THREADS='3',
           MKL_NUM_THREADS='3', OMP_WAIT_POLICY='PASSIVE', CUDA_VISIBLE_DEVICES='', CUDA_DEVICE_ORDER='PCI_BUS_ID')


def fit(tag, tables):
    code = f'import task2_formula; task2_formula.run({SEED}, {FOLD}, dump={str(OUT / tag)!r})'
    return subprocess.Popen([sys.executable, '-c', code], cwd=HERE, env=dict(ENV, KTKP_TABLES=str(tables)))


def heldout_formulas():
    """Held-out formulas of the fold; also writes the formulas of the fitting lineages and the herb codes in index order."""
    code = (f'import step3_models as m; fo = m.cv_masks({SEED}); w = lambda n, a: open({str(OUT)!r} + "/" + n, "w").write("\\n".join(a)); '
            f'w("heldout_formulas.txt", m.AF.preCd.to_numpy(str)[fo == {FOLD}]); '
            f'w("fit_lineage_formulas.txt", m.AF.preCd.to_numpy(str)[(fo >= 0) & (fo != {FOLD})]); w("herb_codes.txt", m.herb.medCd.to_numpy(str))')
    subprocess.run([sys.executable, '-c', code], cwd=HERE, env=dict(ENV, STEP3_OUT='task2/_selftest/heldout', KTKP_SPLIT='lineage'), check=True)
    return (OUT / 'heldout_formulas.txt').read_text().split()


def rule_checks(t, real):
    """Evaluation rules recomputed from the tables (real-label run t, dump real)."""
    codes = np.array((OUT / 'herb_codes.txt').read_text().split())
    fh = pd.read_csv(TABLES / 'formula_herb.tsv', sep='\t', dtype=str, keep_default_na=False)
    herbs = fh[fh.medCd.isin(codes)].groupby('preCd').medCd.agg(frozenset)
    fit_all = (OUT / 'fit_lineage_formulas.txt').read_text().split()
    cnt = pd.Series([h for f in fit_all for h in herbs[f]]).value_counts()
    cand = frozenset(cnt.index[cnt >= 5])
    seen = {pr for f in fit_all for pr in itertools.combinations(sorted(herbs[f] & cand), 2)}
    rows = []
    add = lambda check, ok, note='': rows.append(dict(check=check, passed=bool(ok), note=note))
    add('rule: candidates = herbs of >= 5 formulas of the fitting lineages', set(codes[real['candidates']]) == cand, f'{len(cand)}')
    own = [sorted(herbs[f] & cand) for f in t.formula]
    add('rule: candidate pairs and novel pairs (no formula of the fitting lineages has the pair)',
        t.candidates_documented.tolist() == [len(h) for h in own]
        and t.novel_pairs.tolist() == [sum(pr not in seen for pr in itertools.combinations(h, 2)) for h in own], f'{int(t.novel_pairs.sum())} novel')
    c = t[t.copy_formula.fillna('') != '']
    ok = (c.copy_formula.isin(set(real['fit_formulas'])).all()
          and (c.copy_size == [len(herbs[f]) for f in c.copy_formula]).all()
          and (c.hits_copy_copy == [len(herbs[a] & herbs[b]) for a, b in zip(c.formula, c.copy_formula)]).all())
    add('rule: copy = all herbs of a fitting formula', ok, f'{len(c)} of {len(t)} formulas have a copy')
    add('rule: dose rows = fully dosed formulas with a documented candidate herb',
        (t.dose_mae_M7.notna() == (t.fully_dosed & (t.candidates_documented > 0))).all(), f'{int(t.dose_mae_M7.notna().sum())}')
    hc = [col for col in t if col.startswith('hits_true_')]
    ok = all((np.sign(t[col] - t[col.replace('true', 'kmed')]) * np.sign(t.documented - t.kmed) >= 0).all() for col in hc)
    add('rule: K = documented herb count (hits nested with K = median)', ok and len(hc) == len(task2_formula.ARMS) + 1, f'{len(hc)} methods')

    cands, models = codes[real['candidates']], [*task2_formula.ARMS, 'neighbour']
    ok, n_unseen = True, 0
    for m in models:
        top = cands[real[f'top_{m}']]                        # held-out formulas x K_med herb codes
        unseen = np.array([sum(tuple(sorted(pr)) not in seen for pr in itertools.combinations(row, 2)) for row in top])
        k = top.shape[1]
        ok &= bool((t[f'proposed_{m}'] == k * (k - 1) // 2).all() and (t[f'propunseen_{m}'].to_numpy() == unseen).all()
                   and (t[f'anyunseen_{m}'].to_numpy() == (unseen > 0)).all() and (t[f'novelhits_{m}'] <= t[f'propunseen_{m}']).all())
        n_unseen += int(unseen.sum())
    ncopy = np.array([len(herbs[f] & cand) if f else 0 for f in t.copy_formula.fillna('')])
    ok &= bool((t.proposed_copy.to_numpy() == ncopy * (ncopy - 1) // 2).all() and (t.propunseen_copy == 0).all())
    add('rule: proposed pairs = pairs of the top-K_med set (copy: its candidate herbs); proposed unseen = no formula of the fitting '
        'lineages has the pair', ok, f'{n_unseen} proposed unseen pairs over {len(models)} methods')

    fd = t.formula[t.fully_dosed].tolist()
    d = fh[fh.preCd.isin(set(fd))].drop_duplicates(['preCd', 'medCd'], keep='last')     # analysis.py keeps the last dose row of a herb
    d = d.assign(g=pd.to_numeric(d.dose_g, errors='coerce').fillna(0))
    w = {f: (x.g / x.g.sum()).set_axis(x.medCd).to_dict() for f, x in d.groupby('preCd')}
    worst, ok = 0.0, (t.full_wjac_equal_M7.notna() == t.fully_dosed).all()
    pos = dict(zip(t.formula, range(len(t))))
    for m in task2_formula.ARMS:
        for f in fd:
            top = cands[real[f'top_{m}'][pos[f]]]
            p = dict.fromkeys(top, 1 / len(top))
            u = set(p) | set(w[f])
            v = sum(min(p.get(h, 0), w[f].get(h, 0)) for h in u) / sum(max(p.get(h, 0), w[f].get(h, 0)) for h in u)
            worst = max(worst, abs(v - t[f'full_wjac_equal_{m}'].iat[pos[f]]))
    add('rule: full_wjac_equal = weighted Jaccard of the top-K_med herbs at shares 1/K with the documented dose shares',
        ok and worst < 1e-5, f'{len(fd)} fully dosed formulas, max |difference| {worst:.2g} (float32 shares)')
    return rows


def perturbed_tables(held):
    d = OUT / 'tables_perturbed'
    d.mkdir(parents=True, exist_ok=True)
    for f in TABLES.iterdir():
        if f.name != 'formula_herb.tsv' and not (d / f.name).exists():
            (d / f.name).symlink_to(f)
    fh = pd.read_csv(TABLES / 'formula_herb.tsv', sep='\t', dtype=str, keep_default_na=False)
    v = fh.preCd.isin(held).to_numpy()
    fh.loc[v, 'medCd'] = np.random.default_rng(20261122).choice(fh.medCd[~v].unique(), v.sum())
    fh.to_csv(d / 'formula_herb.tsv', sep='\t', index=False)
    return d, int(v.sum())


def compare(a, b):
    rows = []
    add = lambda check, ok, note='': rows.append(dict(check=check, passed=bool(ok), note=note))
    for key in ('fit_formulas', 'held_formulas', 'vocab', 'candidates'):
        add(key.replace('_', ' '), np.array_equal(a[key], b[key]), f'{len(a[key])}')
    same = np.array_equal(a['fit_rows'], b['fit_rows'])
    add('fitting rows', same, f"{a['fit_rows'].shape[1]} rows")
    add('fitting labels', same and np.array_equal(a['y_fit'], b['y_fit']))
    diff = int((a['x_fit'] != b['x_fit']).sum())
    add('fitting features (per-column sha256)', diff == 0, f"{len(a['x_fit'])} columns, {diff} differ")
    same = a['x_held'].shape == b['x_held'].shape and bool((a['x_held'] == b['x_held']).all())
    add('held-out features (per-row hash)', same, f"{len(a['x_held'])} rows")
    for key in sorted(k for k in a if k.startswith('score_')):
        d = np.abs(a[key] - b[key]).max() if a[key].shape == b[key].shape else np.inf
        add(f'held-out scores, {key[6:]}', d == 0, f'max |difference| {d:.3g}')
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tables, n = perturbed_tables(heldout_formulas())
    jobs = [fit('real', TABLES), fit('perturbed', tables)]
    assert all(j.wait() == 0 for j in jobs)
    real, perturbed = dict(np.load(OUT / 'real.npz')), dict(np.load(OUT / 'perturbed.npz'))
    rows = compare(real, perturbed)
    read = lambda p: pd.read_csv(p, sep='\t', dtype={'lineage': str, 'formula': str, 'copy_formula': str})
    t_real, t_pert = read(OUT / 'real.tsv.gz'), read(OUT / 'perturbed.tsv.gz')
    changed = float((t_real.hits_kmed_M7 != t_pert.hits_kmed_M7).mean()) if len(t_real) == len(t_pert) else 1.0
    rows += rule_checks(t_real, real)
    rows.append(dict(check='perturbation changed the held-out herb labels', passed=changed > 0, note=f'{changed:.4f} of formulas change M7 hits'))
    saved = read(RES / '_work' / f's{SEED}_f{FOLD}' / 'formulas.tsv.gz')
    struct = [m for m in task2_formula.ARMS if m.endswith('+S')]
    extra = [col for col in t_real.columns if col not in saved.columns]
    same = (set(saved.columns) <= set(t_real.columns) and saved.formula.equals(t_real.formula) and len(struct) == 3
            and len(extra) > 0 and all(col.split('_')[-1] in struct for col in extra))
    num = saved.select_dtypes('number').columns
    d = np.nanmax(np.abs(saved[num].to_numpy(float) - t_real[num].to_numpy(float))) if same else np.inf
    rows.append(dict(check='real-label run reproduces the saved per-formula table', passed=bool(same and d < 1e-9),
                     note=f'max |difference| {d:.3g}; {len(extra)} extra columns of the S arms {struct}'))
    df = pd.DataFrame(rows)
    df.to_csv(RES / 'fold_locality_test.tsv', sep='\t', index=False)
    print(f'{n} formula-herb rows of the held-out formulas replaced')
    print(df.to_string(index=False))
    sys.exit(0 if df.passed.all() else 1)


if __name__ == '__main__':
    main()
