#!/usr/bin/env python3
"""Tests of simple_shap.py: its small rules on toy inputs and the whole SHAP stage on a small synthetic split folder (a saved
booster, top-10 lists, scores and a report stamp in the INTERFACE.md layout; no KTKP data, no fitting of the study's models).

    python test_simple_shap.py     (exit code 1 on any failure)
"""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp

import provenance as pv
import simple_run as sr
import simple_shap as ss

checks = []
sr.SMOKE = True            # the tests run on any tree (a main run refuses a dirty one)


def check(name, ok):
    checks.append((name, bool(ok)))


# ---- small rules ----
check('family label: the Latin name, else romanised', ss.family_label('벼과(禾本科 : Gramineae)') == 'Gramineae'
      and ss.family_label('두충과(Eucommiaceae)') == 'Eucommiaceae')
check('romanisation, syllable by syllable', ss.romanise('감초(甘草)') == 'gamcho' and ss.romanise('청열해독') == 'cheongyeolhaedok'
      and ss.romanise('열매') == 'yeolmae')
P = np.zeros((3, 300), bool)
P[0, [1, 5]] = P[2, 7] = True
P[1, :250] = True
f, e, y = ss.sample_rows(P, np.array([10, 11, 12]), 100, 1)
for i, npos in enumerate((2, 250, 1)):
    ei, yi = e[f == i], y[f == i]
    assert yi[:npos].all() and not yi[npos:].any() and len(set(ei)) == len(ei) == npos + min(100, 300 - npos)
check('sample: every positive and up to n distinct negatives per formula', True)
check('sample: reproducible', np.array_equal(e, ss.sample_rows(P, np.array([10, 11, 12]), 100, 1)[1]))

# row sets: the union of the sample and the top-10 candidates, each row once, with the membership of the three sets
top = np.tile(np.arange(10), (3, 1)) + 100                                # candidates 100-109 for every formula
fr, er, mem = ss.row_sets(P, np.array([10, 11, 12]), top, 100, 1)
key = fr * 300 + er
check('row sets: every (formula, candidate) once', len(np.unique(key)) == len(key))
sf_, se_, sy_ = ss.sample_rows(P, np.array([10, 11, 12]), 100, 1)
check('row sets: sample = the sample rows, positive = the sample\'s positives, top10 = the saved lists',
      set(key[mem[0]]) == set(sf_ * 300 + se_) and set(key[mem[2]]) == set((sf_ * 300 + se_)[sy_])
      and set(key[mem[1]]) == set(np.repeat(np.arange(3), 10) * 300 + top.ravel())
      and mem[2].sum() == P.sum() and (mem[0] | mem[1]).all())

# TreeSHAP sums and the set sums (row sets x column sets)
rng = np.random.default_rng(0)
X = sp.random(600, 30, density=0.3, format='lil', random_state=1, dtype=np.float32)
X[:, 0] = rng.integers(0, 5, (600, 1)).astype(np.float32)
X = X.tocsr()
lab = (X[:, 1].toarray().ravel() + rng.random(600) > 0.8).astype(int)
model = lgb.train(dict(objective='lambdarank', verbosity=-1, deterministic=True, num_threads=1, min_data_in_leaf=5),
                  lgb.Dataset(X, lab, group=[20] * 30, categorical_feature=[0]), num_boost_round=20)
phi, bias, raw = ss.contributions(model, X)
check('TreeSHAP: contributions + expected value = raw score on every row', phi.shape == X.shape
      and np.abs(np.asarray(phi.sum(1)).ravel() + bias - raw).max() < 1e-9)
phi = sp.csr_matrix(np.array([[1.0, -1.0, 2.0], [0.0, 3.0, -3.0]]))
M = sp.csr_matrix(np.array([[1, 0, 1], [1, 0, 1], [0, 1, 1]], float))
Z = np.array([[True, True], [False, True]])
net, signed, sab, cs, ca = ss.set_sums(phi, M, Z)
check('set sums by hand (sets {c0, c1}, {c2}, {c0, c1, c2}; row sets {both rows}, {row 1}): net, signed, abs',
      np.allclose(net, [[3, 5, 2], [3, 3, 0]]) and np.allclose(signed, [[3, -1, 2], [3, -3, 0]]) and np.allclose(sab, [[5, 5, 10], [3, 3, 6]]))
check('set sums by hand: per-column signed and absolute sums of each row set',
      np.allclose(cs, [[1, 2, -1], [0, 3, -3]]) and np.allclose(ca, [[1, 4, 5], [0, 3, 3]]))

# ---- point 6: top-10 diversity, by hand ----
L = {'B1': np.tile([0, 1], (4, 1)), 'A': np.array([[0, 1], [0, 2], [3, 4], [0, 1]]), 'same': np.tile([5, 6], (4, 1)),
     'disjoint': np.arange(8).reshape(4, 2)}
dv = ss.diversity(L, npairs=20000, seed=1).set_index('model')
check('diversity: B1 gives one list for every formula (distinct 2, Jaccard 1, all 2 shared with itself)',
      dv.distinct['B1'] == 2 and np.isclose(dv.mean_jaccard['B1'], 1) and dv.shared_with_base['B1'] == 2 and np.isclose(dv.top10_share['B1'], 1))
check('diversity: distinct, shared with the base list, Jaccard of disjoint lists is 0 and of identical lists 1',
      dv.distinct['A'] == 5 and np.isclose(dv.shared_with_base['A'], (2 + 1 + 0 + 2) / 4) and dv.mean_jaccard['disjoint'] == 0
      and np.isclose(dv.mean_jaccard['same'], 1) and dv.shared_with_base['same'] == 0)
dvA = dv.loc['A']
check('diversity: share of places held by the 10 most frequent candidates (all 5 candidates here) = 1; Jaccard of A is between the extremes',
      np.isclose(dvA.top10_share, 1.0) and 0 < dvA.mean_jaccard < 1)
big = {'B1': np.tile(np.arange(10), (30, 1)), 'M': np.arange(300).reshape(30, 10) % 40}
dvb = ss.diversity(big, npairs=5000, seed=3).set_index('model')
check('diversity: 300 places over 40 candidates (20 held 8 times, 20 held 7 times): the 10 most frequent hold 80 of 300', np.isclose(dvb.top10_share['M'], 80 / 300) and dvb.distinct['M'] == 40)

# ---- a synthetic split folder: boosters, top-10 lists, scores, stamp ----
NF, NC_, NB = 24, 130, 12
STAMP = dict(pv.current(sr.THREADS, inputs=(), smoke=True), git_commit='c0ffee', git_clean=True, design_sha256='d')   # current in this process
OTHER = dict(STAMP, python='0.0')
RAW = ([('identity', 0), ('frequency', 0), ('I', 0)] + [(f'cov:{b}', 0) for b in ('H1', 'H2', 'H3', 'H4', 'R', 'U', 'C1', 'C2')]
       + [(f'match:{b}', 0) for b in ('H1', 'H2', 'H3', 'H4', 'R', 'C1', 'C2')]
       + [('K', 'M1'), ('K', 'M2'), ('K', 'M3'), ('K', 'outside')] + [('H1', j) for j in range(24)] + [('H2', j) for j in range(3)]
       + [('H3', j) for j in range(2)] + [('H4', j) for j in range(2)] + [('R', 'M1'), ('R', 'M2'), ('R', 'M3')]
       + [('U', 'log_share'), ('U', 'median_dose_share'), ('U', 'largest_dose_share')] + [('C1', j) for j in range(2)]
       + [('C2', j) for j in range(4)])
# Task 1 since 11-25: candidate-specific columns only (identity, frequency, the listed share, the coverage of every block, the matching columns match:K, H1-H4, R, C1, C2, then U)
NEW1 = ([('identity', 0), ('frequency', 0), ('I', 0)] + [(f'cov:{b}', 0) for b in ('H1', 'H2', 'H3', 'H4', 'R', 'U', 'C1', 'C2')] + [('match:K', 0)]
        + [(f'match:{b}', 0) for b in ('H1', 'H2', 'H3', 'H4', 'R', 'C1', 'C2')] + [('U', 'log_share'), ('U', 'median_dose_share'), ('U', 'largest_dose_share')])
LAYOUT = {1: NEW1, 2: RAW}
NAMES = dict(herb=dict(M1='감초(甘草)', M2='인삼(人蔘)', M3='당귀(當歸)'), dis=dict(D1='두통', D2='기침', D3='복통'),
             H2=[('E1', '청열해독'), ('E2', '보기'), ('E3', '거풍')], H3=['뿌리', '열매'], H4=['콩과(Leguminosae)', '벼과(禾本科 : Gramineae)'],
             C1=['cls_alkaloid', 'cls_flavonoid'])
tmp = Path(tempfile.mkdtemp(prefix='shap_test_'))
sr.out_dir = lambda task, match='code': tmp / (f'simple_t{task}' + ('' if match == 'code' else f'_{match}'))
ss.OUT = tmp / 'simple_shap'


def synth(task, k):
    """One split: a trained booster per saved model over (formula, candidate) rows, its columns file, scores, top-10 lists, positives. Task 1 holds the full model with the
    candidate-specific columns (NEW1) and the raw-structure model B3+H+R+C-raw (RAW); Task 2 the full model with RAW."""
    rng = np.random.default_rng(100 * task + (7 if k == 'test' else k))
    new = task == 1                                                                 # Task 1: the candidate-specific columns, Task 2 the raw layout
    freq = rng.random(NC_).astype(np.float32)
    prof = sp.random(NF, 3 if new else 47, density=0.4, format='csr', random_state=int(rng.integers(1e6)), dtype=np.float32)
    profr = sp.random(NF, 47, density=0.4, format='csr', random_state=int(rng.integers(1e6)), dtype=np.float32)       # the raw model's profiles
    I = (rng.random((NF, NC_)) < 0.05).astype(np.float32)
    mk = rng.random((NF, NC_)).astype(np.float32)                                   # match:K
    Pm = (I + 0.4 * (np.arange(NC_) % 5 == 0)[None] * (mk if new else prof[:, [0]].toarray()) + 0.3 * rng.random((NF, NC_))) > 0.95
    Ptrain = Pm.copy()
    Pm = Pm | (rng.random((NF, NC_)) < 0.03)                                    # noise positives the model never saw
    if k == 'test':
        Pm[0, [3, 8, 14]] = True                                                # the example formula has documented candidates

    def matrix_new(f, e):
        dense = np.column_stack([e, freq[e], I[f, e]] + [np.ones(len(f))] * 8 + [mk[f, e]] + [np.ones(len(f))] * 7).astype(np.float32)
        return sp.hstack([sp.csr_matrix(dense), prof[f]], format='csr', dtype=np.float32)

    def matrix_raw(f, e):
        dense = np.column_stack([e, freq[e], I[f, e]] + [np.ones(len(f))] * 15).astype(np.float32)
        return sp.hstack([sp.csr_matrix(dense), (profr if new else prof)[f]], format='csr', dtype=np.float32)

    f, e = np.repeat(np.arange(NF), NC_), np.tile(np.arange(NC_), NF)
    kinds = {ss.NAME: (matrix_new if new else matrix_raw, LAYOUT[task])}
    if new:
        kinds[ss.RAW_NAME] = (matrix_raw, RAW)
    forms = np.array([f'P{k}{i:02d}' for i in range(NF)], dtype='<U12')
    if k == 'test':
        forms[0] = ss.EXAMPLE                                                   # the example formula lies in a test lineage
    cand = np.array([f'c{c}' for c in range(NC_)])
    src = sr.out_dir(task) / '_work' / f's0_f{k}'
    src.mkdir(parents=True, exist_ok=True)
    (sr.out_dir(task) / 'models').mkdir(exist_ok=True)
    (src / 'fits').mkdir(exist_ok=True)
    models, mats, top10, scs, ranks = {}, {}, {}, {}, {}
    for nm, (mat, layout) in kinds.items():
        Xall = mat(f, e)
        mats[nm] = mat
        models[nm] = lgb.train(dict(objective='lambdarank', verbosity=-1, deterministic=True, force_row_wise=True, num_threads=1, min_data_in_leaf=5, seed=1),
                               lgb.Dataset(Xall, Ptrain[f, e].astype(int), group=np.full(NF, NC_), categorical_feature=[0]), num_boost_round=15)
        scores = models[nm].predict(Xall).reshape(NF, NC_).astype(np.float32)
        order = np.argsort(-scores, axis=1, kind='stable')
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.arange(1, NC_ + 1)[None].repeat(NF, 0), 1)
        top10[nm], scs[nm], ranks[nm] = order[:, :10].astype(np.int16), scores, rank
        mdl = sr.out_dir(task) / 'models' / f't{task}_s0_f{k}_{nm}'
        models[nm].save_model(f'{mdl}.txt')
        pd.DataFrame(layout, columns=['block', 'name']).rename_axis('column').reset_index().to_csv(f'{mdl}_columns.tsv', sep='\t', index=False)
    top10.update({'B1': np.tile(np.arange(10, dtype=np.int16), (NF, 1)), 'B2': np.array([rng.permutation(NC_)[:10] for _ in range(NF)], np.int16)})
    np.savez(src / 'top10.npz', **top10)
    np.savez(src / 'scores.npz', **scs)
    pf, pe = np.nonzero(Pm)
    pd.DataFrame(dict(formula=forms[pf], lineage='L', candidate=cand[pe], **{f'rank_{nm}': ranks[nm][pf, pe] for nm in kinds},
                      **{f'hit_{nm}': (ranks[nm][pf, pe] <= 10).astype(int) for nm in kinds})).to_csv(src / 'positives.tsv.gz', sep='\t', index=False)
    pd.DataFrame(dict(candidate=cand)).to_csv(src / 'candidates.tsv.gz', sep='\t', index=False)
    pd.DataFrame(dict(formula=forms)).to_csv(src / 'formulas.tsv.gz', sep='\t', index=False)
    for nm in kinds:                                                            # the fit's json lists the booster and its column file (V06)
        mdl = sr.out_dir(task) / 'models' / f't{task}_s0_f{k}_{nm}'
        (src / 'fits' / f'{nm}.json').write_text(json.dumps(dict(stamp=STAMP, files=pv.file_hashes(src / 'fits', [f'{mdl}.txt', f'{mdl}_columns.tsv']))))
    (src / 'done.json').write_text(json.dumps(dict(task=task, fold=str(k), stamp=STAMP, files=pv.file_hashes(
        src, [p for p in sorted(src.iterdir()) if p.is_file() and p.suffix != '.json']))))
    pv.write(sr.out_dir(task) / 'stamp.json', STAMP)
    (sr.out_dir(task) / 'report_run.json').write_text(json.dumps(dict(report_stamp=dict(STAMP, inputs={}, code=pv.code_hashes(
        files=['experiments/ktkp_rules/simple_report.py'])))))             # the report process: its own code files (N-CP-03)
    ids = np.arange(NF) + 1000 * (k if k != 'test' else 9)
    return lambda t, kk, nm=ss.NAME: SimpleNamespace(matrix=mats[nm], P=Pm, ids=ids, formula=forms, formula_name=np.array([f'처방{i}' for i in range(NF)]), cand=cand,
                                                     cand_name=np.array([f'후보{c}' for c in range(NC_)]), names=NAMES, model=models[nm])


# column table
raw = pd.DataFrame(RAW, columns=['block', 'name'])
ct = ss.column_table(raw, NAMES, 1)
cnt = ct.group.value_counts()
check('column table (raw layout: Task 2, the raw-structure model): every column in a group (B1 2, Listed 1, K 4, H 39, R 9, C 10: the matching columns count in their block\'s group), unique keys, labels readable',
      len(ct) == len(RAW) == 65 and cnt.to_dict() == dict(B1=2, Listed=1, K=4, H=39, R=9, C=10) and ct.key.is_unique)
check('column table: a matching column is its own block (H matching, R matching, C matching) with the key and label of its block',
      ct.block[ct.key == 'match:H2'].iloc[0] == 'H matching' and ct.group[ct.key == 'match:H2'].iloc[0] == 'H' and ct.label[ct.key == 'match:R'].iloc[0] == 'R matching: R'
      and ct.block[ct.key == 'match:C1'].iloc[0] == 'C matching' and ct.group[ct.key == 'match:C2'].iloc[0] == 'C'
      and (ct.block == 'H matching').sum() == 4 and (ct.block == 'R matching').sum() == 1 and (ct.block == 'C matching').sum() == 2
      and set(ct.block) <= set(ss.BLOCKS) and all(b in ss.SET_LABEL for b in ss.BLOCKS) and {ss.GROUP_OF[b] for b in ss.BLOCKS if b.endswith('matching')} == {'K', 'H', 'R', 'C'})
check('column table: names and labels (H1 nature/taste/meridian in order, efficacy, used part, family, K herb, usage)',
      ct.label[ct.key == 'nature:한(寒)'].iloc[0] == 'H nature: cold' and ct.label[ct.key == 'meridian:삼초(三焦)'].iloc[0] == 'H meridian: triple energizer'
      and ct.label[ct.key == 'efficacy:E2'].iloc[0] == 'H efficacy: bogi' and ct.label[ct.key == 'family:벼과(禾本科 : Gramineae)'].iloc[0] == 'H family: Gramineae'
      and ct.label[ct.key == 'K:M1'].iloc[0] == 'K: gamcho' and ct.label[ct.key == 'K:outside'].iloc[0] == 'K outside'
      and ct.label[ct.key == 'usage:log_share'].iloc[0] == 'R usage: log_share' and ct.block[ct.key == 'class:cls_alkaloid'].iloc[0] == 'compound class')
new1 = ss.column_table(pd.DataFrame(NEW1, columns=['block', 'name']), NAMES, 1)
check('column table (Task 1, candidate-specific columns): 22 columns, B1 2, Listed 1, K 1 (match:K, the block K matching), H 8 (4 coverage, 4 matching), R 6 (2 coverage, match:R, 3 usage), C 4; '
      'no composition, property or fingerprint block; unique keys',
      len(new1) == 22 and new1.group.value_counts().to_dict() == dict(B1=2, Listed=1, K=1, H=8, R=6, C=4) and new1.key.is_unique
      and new1.block[new1.key == 'match:K'].iloc[0] == 'K matching' and new1.group[new1.key == 'match:K'].iloc[0] == 'K'
      and new1.label[new1.key == 'match:K'].iloc[0] == 'K matching: K' and ss.GROUP_OF['K matching'] == 'K' and ss.SET_LABEL['K matching'] == 'K matching'
      and not {'composition', 'nature', 'taste', 'meridian', 'efficacy', 'used part', 'family', 'compound class', 'fingerprint', 'co-occurrence'} & set(new1.block)
      and (new1.block == 'H matching').sum() == 4 and (new1.block == 'usage').sum() == 3)
raw2 = raw.copy()
raw2.loc[raw.block == 'K', 'name'] = ['D1', 'D2', 'D3', 'D4']
ct2 = ss.column_table(raw2, NAMES, 2)
check('column table, Task 2: the composition columns are the query indications', ct2.label[ct2.key == 'K:D1'].iloc[0] == 'K: dutong'
      and ct2.group.value_counts()['K'] == 4)
try:
    ss.column_table(pd.DataFrame(dict(block=['mystery'], name=[0])), NAMES, 1)
    ok = False
except ValueError:
    ok = True
check('column table: an unknown block stops the run', ok)

builds = {(t, k): synth(t, k) for t in (1, 2) for k in range(5)}
run = lambda t, k, **kw: ss.run(t, k, build=builds[(t, k)], nneg=100, **kw)
run(1, 0)
w = ss.OUT / '_work' / 't1_f0'
dn = json.loads((w / 'done.json').read_text())
sets = pd.read_csv(w / 'sets.tsv', sep='\t')
check('run: the saved model reproduces the saved scores and the SHAP sums reproduce the raw scores', dn['sum_check_max_abs_diff'] < 1e-6
      and dn['saved_score_max_abs_diff'] < 1e-4 and dn['stamp'] == STAMP)
b0 = builds[(1, 0)](1, 0)
fr_, er_, mem_ = ss.row_sets(b0.P, b0.ids, np.load(sr.out_dir(1) / '_work' / 's0_f0' / 'top10.npz')[ss.NAME], 100, ss.SHAP_SEED)
check('run: the three row sets have the sizes of row_sets (sample, top 10 incl. overlap, positives)',
      dn['rows_per_set'] == dict(zip(ss.ROW_SETS, map(int, mem_.sum(1)))) and dn['rows'] == len(fr_)
      and (sets.groupby('rows_set').rows.first().to_dict() == dict(zip(ss.ROW_SETS, map(int, mem_.sum(1))))))
# an independent computation of the group sums on the sample rows
Xs = b0.matrix(fr_, er_)
model0 = lgb.Booster(model_file=str(sr.out_dir(1) / 'models' / f't1_s0_f0_{ss.NAME}.txt'))
dense = model0.predict(Xs.toarray(), pred_contrib=True)[:, :-1]
ctab = ss.column_table(pd.DataFrame(NEW1, columns=['block', 'name']), NAMES, 1)
for rs, mask in zip(ss.ROW_SETS, mem_):
    for g in ('H', 'K', 'B1', 'R'):
        cols_g = (ctab.group == g).to_numpy()
        gsum = dense[mask][:, cols_g].sum(1)
        row = sets[(sets.rows_set == rs) & (sets.level == 'group') & (sets['set'] == g)].iloc[0]
        check(f'run: group {g}, rows {rs}: net, signed and abs sums equal an independent computation',
              np.isclose(row.sum_net, np.abs(gsum).sum()) and np.isclose(row.sum_signed, gsum.sum())
              and np.isclose(row.sum_abs, np.abs(dense[mask][:, cols_g]).sum()) and row.columns == cols_g.sum())
colt = pd.read_csv(w / 'columns.tsv.gz', sep='\t', keep_default_na=False)
check('run: per-column |SHAP| of the sample rows add up to the group sums and the model splits on a subset of the columns',
      np.isclose(colt.sum_abs_sample.sum(), np.abs(dense[mem_[0]]).sum()) and 0 < (colt.splits > 0).sum() < len(colt))
pr = pd.read_csv(w / 'pairs.tsv.gz', sep='\t', dtype=str)
check('run: one pair per positive row, with the saved rank', len(pr) == int(mem_[2].sum()) and (pr['rank'].astype(int) > 0).all())
# stops
for what, edit in (('scores that the loaded model does not reproduce', lambda s: np.savez(s / 'scores.npz', **{ss.NAME: np.load(s / 'scores.npz')[ss.NAME] + 0.01})),):
    src = sr.out_dir(1) / '_work' / 's0_f1'
    keep, keep_json = (src / 'scores.npz').read_bytes(), (src / 'done.json').read_text()
    edit(src)
    try:
        run(1, 1)
        ok = False
    except RuntimeError as e:
        ok = 'no longer match' in str(e) and 'scores.npz' in str(e)           # V06: replaced after the run's json was written
    check('run stops on scores replaced after the run (their sha256 is in done.json)', ok)
    dj = json.loads(keep_json)
    dj['files']['scores.npz'] = pv.sha256(src / 'scores.npz')                    # a run that wrote these scores itself
    (src / 'done.json').write_text(json.dumps(dj))
    try:
        run(1, 1)
        ok = False
    except AssertionError as e:
        ok = 'does not reproduce' in str(e)
    (src / 'scores.npz').write_bytes(keep)
    (src / 'done.json').write_text(keep_json)
    check(f'run stops on {what}', ok)
    mfile = sr.out_dir(1) / 'models' / f't1_s0_f1_{ss.NAME}.txt'
    keep_m = mfile.read_text()
    mfile.write_text(keep_m + '\n')
    try:
        run(1, 1)
        ok = False
    except RuntimeError as e:
        ok = 'no longer match' in str(e) and mfile.name in str(e) and 'booster' in str(e)
    mfile.write_text(keep_m)
    check('run stops on a saved booster replaced after the run (the fit\'s json lists its sha256)', ok)
    import shutil
    shutil.rmtree(ss.OUT / '_work' / 't1_f1', ignore_errors=True)
src = sr.out_dir(1) / '_work' / 's0_f2' / 'done.json'
keep = src.read_text()
src.write_text(json.dumps(dict(task=1, stamp=OTHER)))
try:
    run(1, 2)
    ok = False
except RuntimeError as e:
    ok = 'differ' in str(e) and 'task 1 fold 2' in str(e)
src.write_text(keep)
check('run stops when the split carries another stamp than the report', ok)
pv.write(sr.out_dir(2) / 'stamp.json', OTHER)
try:
    run(1, 2)
    ok = False
except RuntimeError as e:
    ok = 'differ' in str(e) and 'report stamp of task 2' in str(e)
pv.write(sr.out_dir(2) / 'stamp.json', STAMP)
check('run stops when the report stamps of the two tasks differ', ok)
rrp = sr.out_dir(1) / 'report_run.json'
keep_rr = rrp.read_text()
rrj = json.loads(keep_rr)
rrj['report_stamp']['code'] = {'experiments/ktkp_rules/simple_report.py': '0' * 64}
rrp.write_text(json.dumps(rrj))
try:
    run(1, 2)
    ok = False
except RuntimeError as e:
    ok = 'report process of task 1' in str(e) and 'changed since it ran' in str(e)
rrp.write_text(keep_rr)
check('run stops when simple_report.py changed since the report ran (the report process stamp, N-CP-03)', ok)
dpath = ss.OUT / '_work' / 't1_f0' / 'done.json'
dpath.write_text(json.dumps(dict(dn, stamp=OTHER)))
try:
    run(1, 0)
    ok = False
except RuntimeError as e:
    ok = 'existing SHAP split' in str(e)
check('an existing SHAP split of another stamp is not reused', ok)
dpath.write_text(json.dumps(dn))
run(1, 0)                                                                  # the same stamps: reused without a word
first = next(iter(dn['shap_stamp']['code']))
dpath.write_text(json.dumps(dict(dn, shap_stamp=dict(dn['shap_stamp'], code=dict(dn['shap_stamp']['code'], **{first: '0' * 64})))))
try:
    run(1, 0)
    ok = False
except RuntimeError as e:
    ok = 'this script' in str(e) and first in str(e)
dpath.write_text(json.dumps(dn))
check('an existing SHAP split is not reused when a code file of the SHAP process changed since (shap_stamp)', ok)
check('every SHAP split records the stamp of the SHAP process itself, with simple_shap.py among its code files',
      'experiments/ktkp_rules/simple_shap.py' in dn['shap_stamp']['code'] and dn['shap_stamp']['inputs'] == {})

# ---- the example formula: explained only with a saved test-split booster ----
builds[(1, 'test')] = synth(1, 'test')
run(1, 'test')
tp = pd.read_csv(ss.OUT / '_work' / 't1_ftest' / 'pairs.tsv.gz', sep='\t', dtype=str)
bt = builds[(1, 'test')](1, 'test')
check('test fold: only the example formula\'s documented candidates are explained, with the test booster',
      set(tp.formula) == {ss.EXAMPLE} and len(tp) == int(bt.P[0].sum()) and json.loads((ss.OUT / '_work' / 't1_ftest' / 'done.json').read_text())['example']['formula'] == ss.EXAMPLE)
tpos = pd.read_csv(sr.out_dir(1) / '_work' / 's0_ftest' / 'positives.tsv.gz', sep='\t', dtype={'formula': str, 'candidate': str})
trank = dict(zip(zip(tpos.formula, tpos.candidate), tpos[f'rank_{ss.NAME}']))
check('test fold: every example pair carries its rank from the test split\'s positives.tsv.gz (not 0)',
      len(tp) > 0 and all(int(r['rank']) == trank[(r.formula, r.candidate)] > 0 for _, r in tp.iterrows()))

# ---- all folds, then the report ----
for t in (1, 2):
    for k in range(5):
        run(t, k)
for k in range(5):
    run(1, k, name=ss.RAW_NAME)                                                # the auxiliary raw-structure model, Task 1 only
run(1, 'test', name=ss.RAW_NAME)
ss.report()
tabs = {n: pd.read_csv(ss.OUT / f'{n}.tsv', sep='\t', skiprows=1, keep_default_na=False) for n in
        ('groups', 'groups_folds', 'columns_top30', 'withinH_top15', 'examples', 'diversity', 'checks')}
g = tabs['groups']
check('report: groups of every row set (sample, top10, positive) for both tasks with mean and range over the 5 folds (Task 1: K is match:K alone)',
      set(g.rows_set) == set(ss.ROW_SETS) and set(g.task) == {1, 2} and {'net_mean', 'net_min', 'net_max', 'signed_mean'} <= set(g.columns)
      and len(g[(g.task == 1) & (g.rows_set == 'top10') & (g.level == 'group')]) == 6)
gs = tabs['groups_folds']
one = gs[(gs.task == 1) & (gs.fold == 0) & (gs.rows_set == 'sample') & (gs.level == 'group')]
check('report: shares of the groups of a row set add up to 1; net contribution is at most the mean summed |SHAP|',
      np.isclose(one.share.sum(), 1) and (one.net <= one.mean_abs + 1e-12).all())
check('report: signed mean can be negative while the net contribution cannot', (gs.net >= 0).all() and (gs.signed < 0).any())
wh = tabs['withinH_top15']
check('report, Task 1 (candidate-specific columns): the within-H table lists the four H matching columns and the four H coverage columns, and the within-H slide is drawn from the two H blocks; '
      'Task 2 keeps the property blocks',
      set(wh[wh.task == 1].block) == {'H coverage', 'H matching'} and (wh[wh.task == 1].block == 'H matching').sum() == 4 and (wh[wh.task == 1].block == 'H coverage').sum() == 4
      and (ss.OUT / 'slide_right_withinH.png').exists() and (set(wh[wh.task == 2].block) - {'H coverage', 'H matching'}) and (ss.OUT / 'slide_right_withinH_t2.png').exists())
ex = tabs['examples']
pairs = ex.drop_duplicates(['task', 'example', 'fold', 'formula', 'candidate'])
check('report examples: 5 pairs ranked 1-10 and 5 ranked below 100 per task, up to 8 raising and 8 lowering columns each',
      all((pairs[(pairs.task == t) & pairs.example.str.startswith('drawn')].example.value_counts().to_dict() == {'drawn, rank <= 10': 5, 'drawn, rank > 100': 5}) for t in (1, 2))
      and (pairs[pairs.example == 'drawn, rank <= 10']['rank'] <= 10).all() and (pairs[pairs.example == 'drawn, rank > 100']['rank'] > 100).all()
      and ex[ex.direction == 'up'].shap.gt(0).all() and ex[ex.direction == 'down'].shap.lt(0).all()
      and ex.groupby(['task', 'example', 'formula', 'candidate', 'direction']).size().max() <= ss.NTOP)
dtest = json.loads((ss.OUT / '_work' / 't1_ftest' / 'done.json').read_text())
check('test fold: the loaded test booster reproduces the run\'s saved top-10 list of the example formula; the stamp is the test split\'s own',
      dtest['example']['saved_top10_max_abs_diff'] < 1e-4 and dtest['stamp'] == STAMP)
tsrc = sr.out_dir(1) / '_work' / 's0_ftest'
keep_top = (tsrc / 'top10.npz').read_bytes()
z = dict(np.load(tsrc / 'top10.npz'))
z[ss.NAME] = z[ss.NAME].copy()
z[ss.NAME][0] = np.argsort(np.load(tsrc / 'scores.npz')[ss.NAME][0])[:10]                      # ten worst candidates: another model's list
np.savez(tsrc / 'top10.npz', **z)
keep_done = (tsrc / 'done.json').read_text()
dj = json.loads(keep_done)
dj['files']['top10.npz'] = pv.sha256(tsrc / 'top10.npz')                                       # a run that wrote this list itself
(tsrc / 'done.json').write_text(json.dumps(dj))
import shutil
shutil.rmtree(ss.OUT / '_work' / 't1_ftest')
try:
    run(1, 'test')
    ok = False
except AssertionError as e:
    ok = 'does not reproduce' in str(e) and 'top-10' in str(e)
(tsrc / 'top10.npz').write_bytes(keep_top)
(tsrc / 'done.json').write_text(keep_done)
shutil.rmtree(ss.OUT / '_work' / 't1_ftest', ignore_errors=True)
run(1, 'test')
check('test fold: the run stops when the saved test booster does not reproduce the run\'s top-10 list of the example', ok)
check('report examples: the example formula appears (Task 1, saved test booster) and only then',
      (ex[(ex.task == 1)].example == 'Cheongwi-san B, test split').any() and not (ex[(ex.task == 2)].example == 'Cheongwi-san B, test split').any())
dv = tabs['diversity']
d1 = dv[(dv.task == 1) & (dv.model == 'B1')].iloc[0]
check('report diversity: B1 gives the same ten candidates to every formula of every fold',
      d1.distinct == 10 and d1.shared_with_base == 10 and np.isclose(d1.top10_share, 1) and np.isclose(d1.mean_jaccard, 1) and d1.formulas == 5 * NF)
check('report diversity: every model of the top-10 file has a row, both tasks (Task 1 also the raw-structure model)', set(dv[dv.task == 2].model) == {ss.NAME, 'B1', 'B2'}
      and set(dv[dv.task == 1].model) == {ss.NAME, ss.RAW_NAME, 'B1', 'B2'} and set(dv.task) == {1, 2})
check('report: stamp written (the common stamp of the fits) and the SHAP process\'s own in run.json, README and figures present',
      pv.read(ss.OUT / 'stamp.json') == STAMP and 'experiments/ktkp_rules/simple_shap.py' in pv.read(ss.OUT / 'run.json')['code'] and (ss.OUT / 'README.md').exists()
      and (ss.OUT / 'slide_left_top10.png').exists() and 'Task 2' in (ss.OUT / 'README.md').read_text())
check('report: the caveat heads every table', all((ss.OUT / f'{n}.tsv').read_text().startswith('# SHAP here decomposes') for n in tabs))
# the auxiliary raw-structure model B3+H+R+C-raw (Task 1): the same stage in results/simple_shap/raw/, with the raw layout (K herb columns, properties), its own README, no diversity table
RO = ss.OUT / 'raw'
rdn = json.loads((RO / '_work' / 't1_f0' / 'done.json').read_text())
rg = pd.read_csv(RO / 'groups.tsv', sep='\t', skiprows=1, keep_default_na=False)
rwh = pd.read_csv(RO / 'withinH_top15.tsv', sep='\t', skiprows=1, keep_default_na=False)
rcols = pd.read_csv(RO / '_work' / 't1_f0' / 'columns.tsv.gz', sep='\t', keep_default_na=False)
rrd = (RO / 'README.md').read_text()
check('raw-structure model: explained in its own folder with the raw column layout (65 columns: K herb dose shares and the outside share, 24 + 3 + 2 + 2 property columns, 4 fingerprint bits), '
      'the booster reproduces its saved scores, only Task 1',
      rdn['model'] == ss.RAW_NAME and rdn['sum_check_max_abs_diff'] < 1e-6 and rdn['saved_score_max_abs_diff'] < 1e-4 and len(rcols) == len(RAW) and (rcols.block == 'composition').sum() == 4
      and set(rg.task) == {1} and not (ss.OUT / '_work' / 't1_f0' / 'done.json').read_text() == (RO / '_work' / 't1_f0' / 'done.json').read_text() and not (RO / '_work' / 't2_f0').exists())
check('raw-structure model: its group table has the composition columns in K (4) and the property blocks in H; the within-H table lists property blocks (not only coverage and matching) and the slide '
      'is drawn from them; the main model\'s Task 1 table has K = match:K alone',
      int(rg[(rg.rows_set == 'sample') & (rg.set == 'K')].columns_mean.iloc[0]) == 4 and {'nature', 'taste', 'meridian'} <= set(rwh.block) and {'nature', 'taste', 'meridian', 'efficacy', 'used part', 'family'} <= set(ss.H_BLOCKS)
      and (RO / 'slide_right_withinH.png').exists() and (RO / 'slide_left_top10.png').exists() and (RO / 'blocks_t1.png').exists()
      and int(g[(g.task == 1) & (g.rows_set == 'sample') & (g.set == 'K')].columns_mean.iloc[0]) == 1)
check('raw-structure model: its README says it is the auxiliary raw-structure model with the raw columns of before 2026-11-25 and points to the main one; the main README points to raw/; '
      'the raw folder has no diversity table, its checks list Task 1 only, it carries the stamp and the SHAP process\'s own',
      'auxiliary raw-structure model B3+H+R+C-raw' in rrd and 'candidate-specific columns only' in rrd and '`raw/`' in (ss.OUT / 'README.md').read_text() and 'Top-10 diversity' not in rrd
      and not (RO / 'diversity.tsv').exists() and (ss.OUT / 'diversity.tsv').exists() and set(pd.read_csv(RO / 'checks.tsv', sep='\t', skiprows=1).task) == {1}
      and pv.read(RO / 'stamp.json') == STAMP and 'experiments/ktkp_rules/simple_shap.py' in pv.read(RO / 'run.json')['code'])
rtest = json.loads((RO / '_work' / 't1_ftest' / 'done.json').read_text())
rex = pd.read_csv(RO / 'examples.tsv', sep='\t', skiprows=1, keep_default_na=False)
check('raw-structure model: the test-split booster of the raw model reproduces its saved top-10 list of the example formula and the example appears in its examples',
      rtest['model'] == ss.RAW_NAME and rtest['example']['saved_top10_max_abs_diff'] < 1e-4 and (rex.example == 'Cheongwi-san B, test split').any())
for what, edit_ in (('the raw-structure model\'s booster replaced after the run (the fit json lists it)', None),):
    mfile = sr.out_dir(1) / 'models' / f't1_s0_f1_{ss.RAW_NAME}.txt'
    keep_m = mfile.read_text()
    mfile.write_text(keep_m + '\n')
    try:
        run(1, 1, name=ss.RAW_NAME)
        ok = False
    except RuntimeError as e:
        ok = 'no longer match' in str(e) and mfile.name in str(e) and 'booster' in str(e)
    mfile.write_text(keep_m)
    check(f'run stops on {what}', ok)
try:
    run(2, 0, name=ss.RAW_NAME)
    ok = False
except (FileNotFoundError, RuntimeError, KeyError):
    ok = True
check('the raw-structure model has no Task 2 SHAP (there is no such saved model)', ok)

# hit@10 disagreeing with the top-10 file stops point 6
pos = sr.out_dir(1) / '_work' / 's0_f0' / 'positives.tsv.gz'
keep = pos.read_bytes()
pp = pd.read_csv(pos, sep='\t')
pp.loc[0, f'hit_{ss.NAME}'] = 1 - pp.loc[0, f'hit_{ss.NAME}']
pp.to_csv(pos, sep='\t', index=False)
try:
    ss.diversity_tables(1)
    ok = False
except AssertionError as e:
    ok = 'disagrees with hit@10' in str(e)
pos.write_bytes(keep)
check('point 6 stops when top10.npz disagrees with hit@10 of positives.tsv.gz', ok)

# N-DS-02: the fingerprint bits are explained but shown only as the block (DESIGN 11)
fpc = pd.read_csv(ss.OUT / '_work' / 't2_f0' / 'columns.tsv.gz', sep='\t', keep_default_na=False)
fpc = fpc[fpc.block == 'fingerprint']
det = pd.read_csv(ss.OUT / '_work' / 't2_f0' / 'detail.tsv.gz', sep='\t')
colsf = pd.read_csv(ss.OUT / '_work' / 't2_f0' / 'columns.tsv.gz', sep='\t', keep_default_na=False)
check('fingerprint bits (Task 2): they are columns of the model with SHAP mass in the split\'s column file and in the block table, but not in the global column ranking, '
      'the within-H table or the per-pair examples',
      len(fpc) == 4 and fpc.sum_abs_sample.gt(0).any() and 'C fingerprint' in set(tabs['groups'].label)
      and 'fingerprint' not in set(tabs['columns_top30'].block) and 'fingerprint' not in set(tabs['examples'].block)
      and not colsf.iloc[det.col.to_numpy()].block.eq('fingerprint').any() and (tabs['columns_top30'].groupby('task')['rank'].min() == 1).all())

# V04: a smoke run explains fold 0 only (ss.FOLDS); the report is built from it
ss.FOLDS = (0,)
ss.report()
sck = pd.read_csv(ss.OUT / 'checks.tsv', sep='\t', skiprows=1)
sdv = pd.read_csv(ss.OUT / 'diversity.tsv', sep='\t', skiprows=1)
check('smoke: the SHAP report covers fold 0 only (checks and diversity of one fold per task) and stamps it', set(sck.fold) == {0}
      and set(sck.task) == {1, 2} and (sdv.formulas == NF).all() and pv.read(ss.OUT / 'stamp.json') == STAMP)
ss.FOLDS = tuple(range(5))

fails = [n for n, ok in checks if not ok]
for n, ok in checks:
    print('PASS' if ok else 'FAIL', n)
print(f'{len(checks) - len(fails)} PASS, {len(fails)} FAIL')
sys.exit(1 if fails else 0)
