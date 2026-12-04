#!/usr/bin/env python3
"""TreeSHAP values of the full model B3+H+R+C (DESIGN.md section 11, decision D25): both tasks, CV seed 0, folds 0-4. Task 1's B3+H+R+C has the
candidate-specific columns only since 11-25 (22 columns: DESIGN 5); the feature-level SHAP (properties, herb composition, profiles) is run on the auxiliary
raw-structure model B3+H+R+C-raw (results/simple_shap/raw/, the same tables and figures, Task 1 only; `--model B3+H+R+C-raw`).

No refit. The boosters of the main run (results/simple_t<T>/models/t<T>_s0_f<K>_B3+H+R+C.txt with their *_columns.tsv) are
loaded; the rows are rebuilt with simple_run.Split (features only, no fitting) and the run stops unless the loaded model
reproduces the run's saved scores (_work/s0_f<K>/scores.npz) on the rows it explains and unless every input carries the
report's stamp (results/simple_t<T>/stamp.json; provenance.py): the stamps of the splits and of both reports must be identical
and still match the code files, input tables and environment they recorded (D28). The stamp of this script's own process (its
code files) is kept in every split's done.json (shap_stamp) and in results/simple_shap/run.json.
Rows (union, each explained once): (sample) every positive row of the held-out formulas (T2: queries) and NNEG other
candidates per formula drawn with rng([SHAP_SEED, formula index]); (top10) the model's ten best candidates of every held-out
formula (_work/s0_f<K>/top10.npz); (positive) the sample's positive rows. DESIGN 11 point 5 aggregates each of the three sets.
Contributions: Booster.predict(pred_contrib=True); on every row the contributions plus the expected value must equal the raw score.
Groups: B1 (candidate identity, frequency), Listed (the listed-indication share, i.e. 주치), K (the composition: T1 the
herb dose shares, T2 the query indications), H, R (co-occurrence, usage U), C, each with its coverage columns and its matching columns match:<b>
(the cosine of the profile or herb vector with the centroid; they count in the block's group and are a block of their own: H matching, R matching, C matching;
Task 1's composition K is the one column match:K, the block K matching, since 11-25). Fingerprint bits are explained like every
column but shown only as the block C fingerprint: the per-column ranking and the per-pair examples leave them out (DESIGN 11).
Point 6 (top-10 diversity of every model) is computed from the saved top-10 lists.
The example formula 청위산(淸胃散)B (P0004324) lies in a test lineage: it is explained only when the run saved the
test split's booster (t<T>_s0_ftest_B3+H+R+C.txt, saved by simple_run for Task 1: SAVE_TEST); the run stops unless that booster
reproduces the run's saved top-10 list of the example formula; otherwise the examples are the 10 drawn CV pairs.

Usage: simple_shap.py --task T --fold K [--model M]   one split (K = 0-4, or test when the test booster was saved); M: B3+H+R+C (default) or, Task 1, B3+H+R+C-raw
       simple_shap.py --report              tables, README.md and figures in results/simple_shap/ and results/simple_shap/raw/ (after all splits)
Environment as run_all.sh (3 threads, CPU).
"""
import argparse
import json
import re
import resource
import time
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp

import provenance as pv
import simple_features as sf
import simple_run as sr

HERE = Path(__file__).resolve().parent
OUT = pv.RESULTS / 'simple_shap'
NAME = sr.FULL
RAW_NAME = sr.FULL_RAW                                # Task 1's auxiliary raw-structure model: the feature-level SHAP, in results/simple_shap/raw/
MODELS_OF = {1: (NAME, RAW_NAME), 2: (NAME,)}


def out_of(name):
    """The folder of the SHAP outputs of a model: results/simple_shap for the full model, its raw/ folder for the raw-structure model."""
    return OUT if name == NAME else OUT / 'raw'


SHAP_SEED, NNEG, CHUNK, NTOP, NEX, NPAIRS = 20261123, 100, 10_000, 8, 5, 100_000
FOLDS = (0,) if sr.SMOKE else tuple(range(sr.NGROUP))   # CV seed 0 folds the run explains; a smoke run has the smoke split set, fold 0 (V04)
EXAMPLE = 'P0004324'                                  # 청위산(淸胃散)B, the example formula of manuscript/figures/fig1_design_data.py
ROW_SETS = ['sample', 'top10', 'positive']            # DESIGN 11 point 5: (가) sample, (나) the model's top 10, (다) the positives
CAVEAT = ('SHAP here decomposes the raw score of the binary model (its log-odds, before Platt calibration), not a calibrated probability. A large SHAP value does not mean that the '
          'herb property is a biological cause of the indication; it is a decomposition of the model score. Formula-profile '
          'columns are constant within a formula and act on the score of a candidate only through interaction with the candidate identity; '
          'TreeSHAP splits that interaction credit between the features.')
H1 = [('nature', ['한(寒)', '양(凉)', '평(平)', '온(溫)', '열(熱)'], ['cold', 'cool', 'neutral', 'warm', 'hot']),
      ('taste', ['신(辛)', '감(甘)', '산(酸)', '고(苦)', '함(鹹)', '담(淡)', '삽(澁)'],
       ['pungent', 'sweet', 'sour', 'bitter', 'salty', 'bland', 'astringent']),
      ('meridian', ['간(肝)', '폐(肺)', '비(脾)', '위(胃)', '신(腎)', '심(心)', '대장(大腸)', '방광(膀胱)', '담(膽)', '소장(小腸)',
                    '심포(心包)', '삼초(三焦)'],
       ['liver', 'lung', 'spleen', 'stomach', 'kidney', 'heart', 'large intestine', 'bladder', 'gallbladder',
        'small intestine', 'pericardium', 'triple energizer'])]     # the order of step3_models.herb_props
H1_FLAT = [(kind, n, e) for kind, ns, es in H1 for n, e in zip(ns, es)]              # the 24 H1 columns in order
GROUPS = ['B1', 'Listed', 'K', 'H', 'R', 'C']
BLOCKS = ['identity', 'frequency', 'listed', 'composition', 'K matching', 'nature', 'taste', 'meridian', 'efficacy', 'used part', 'family',
          'H coverage', 'H matching', 'co-occurrence', 'usage', 'R coverage', 'R matching', 'compound class', 'fingerprint', 'C coverage', 'C matching']
GROUP_OF = dict(identity='B1', frequency='B1', listed='Listed', composition='K', **{'K matching': 'K'},
                **{b: 'H' for b in ('nature', 'taste', 'meridian', 'efficacy', 'used part', 'family', 'H coverage', 'H matching')},
                **{b: 'R' for b in ('co-occurrence', 'usage', 'R coverage', 'R matching')},
                **{b: 'C' for b in ('compound class', 'fingerprint', 'C coverage', 'C matching')})
SET_LABEL = {'B1': 'B1 (identity + frequency)', 'Listed': 'Listed indications (주치)', 'K': 'Composition K', 'H': 'H (herb properties)',
             'R': 'R (co-occurrence + usage)', 'C': 'C (compounds)', 'identity': 'Candidate identity', 'frequency': 'Candidate frequency',
             'listed': 'Listed-indication share', 'composition': 'Composition K', 'K matching': 'K matching', 'nature': 'H nature', 'taste': 'H taste',
             'meridian': 'H meridian', 'efficacy': 'H efficacy', 'used part': 'H used part', 'family': 'H family',
             'H coverage': 'H coverage', 'H matching': 'H matching', 'co-occurrence': 'R co-occurrence', 'usage': 'R usage', 'R coverage': 'R coverage',
             'R matching': 'R matching', 'compound class': 'C compound class', 'fingerprint': 'C fingerprint', 'C coverage': 'C coverage', 'C matching': 'C matching'}
H_BLOCKS = ['nature', 'taste', 'meridian', 'efficacy', 'used part', 'family']     # the within-H bars; a model without them (Task 1 since 11-25) shows its two H blocks
H_BLOCKS_MATCHED = ['H coverage', 'H matching']
MEAS = ['net', 'signed', 'mean_abs', 'share', 'columns', 'used_columns', 'per_column', 'per_used_column']

_INI = 'g kk n d tt r m b pp s ss - j jj ch k t p h'.split()
_VOW = 'a ae ya yae eo e yeo ye o wa wae oe yo u wo we wi yu eu ui i'.split()
_FIN = ['', 'k', 'k', 'k', 'n', 'n', 'n', 't', 'l', 'k', 'm', 'l', 'l', 'l', 'p', 'l', 'm', 'p', 'p', 't', 't', 'ng', 't',
        't', 'k', 't', 'p', 't']


def romanise(text):
    """Hangul syllables in Revised Romanization letters, one syllable at a time (no sound-change rules); bracketed parts
    (hanja) and other non-ASCII characters dropped."""
    out = []
    for ch in re.sub(r'\([^)]*\)', '', text):
        k = ord(ch) - 0xAC00
        if 0 <= k < 11172:
            out.append(_INI[k // 588].replace('-', '') + _VOW[k % 588 // 28] + _FIN[k % 28])
        elif ch.isascii():
            out.append(ch)
    return ' '.join(''.join(out).split())


def family_label(name):
    """The Latin name at the end of a KTKP family value (벼과(禾本科 : Gramineae) -> Gramineae), else the romanised name."""
    m = re.search(r'([A-Za-z][A-Za-z/ ]*)\)\s*$', name)
    return m.group(1).strip() if m else romanise(name)


def sample_rows(P, ids, n, seed):
    """Rows (target index, candidate index, label): every positive of each row of P (targets x candidates, bool) and up to n
    of its negatives drawn with rng([seed, ids[i]])."""
    f, e = [], []
    for i, row in enumerate(P):
        neg = np.flatnonzero(~row)
        pick = np.concatenate((np.flatnonzero(row), np.sort(np.random.default_rng([seed, int(ids[i])]).choice(
            neg, min(n, len(neg)), replace=False))))
        f.append(np.full(len(pick), i))
        e.append(pick)
    f, e = np.concatenate(f), np.concatenate(e)
    return f, e, P[f, e]


def row_sets(P, ids, top, n, seed):
    """The rows to explain, each once: (f, e) and a (3 x rows) boolean membership of ROW_SETS (sample, top10, positive).
    P: targets x candidates positives; top: targets x 10 candidate indices of the model's best scores."""
    fs, es, ys = sample_rows(P, ids, n, seed)
    ft, et = np.repeat(np.arange(len(top)), top.shape[1]), np.asarray(top).ravel()
    m = P.shape[1]
    key, inv = np.unique(np.concatenate([fs * m + es, ft * m + et]), return_inverse=True)
    member = np.zeros((3, len(key)), bool)
    member[0, inv[:len(fs)]] = True
    member[1, inv[len(fs):]] = True
    member[2, inv[:len(fs)][ys]] = True
    return key // m, key % m, member


def contributions(model, X):
    """TreeSHAP of the rows of X: (contributions without the expected value, csr; expected value per row; raw score).
    float64 input: LightGBM returns sparse contributions in the input's precision (float32 sums are off by ~1e-7)."""
    X = X.astype(np.float64)
    phi = sp.csr_matrix(model.predict(X, pred_contrib=True, num_threads=sr.THREADS), dtype=np.float64)
    return phi[:, :-1].tocsr(), phi[:, -1].toarray().ravel(), model.predict(X, raw_score=True, num_threads=sr.THREADS)


def set_sums(phi, M, Z):
    """Per column set (columns of M, column x set indicator) and row set (rows of Z, row-set x row indicator), summed over the
    rows of the row set: the net contribution sum |sum of the set's SHAP|, the signed sum (sum of the set's SHAP) and the sum of
    the set's |SHAP| (each row-sets x sets); per column the signed and the absolute sum (row-sets x columns)."""
    G, A = (phi @ M).toarray(), (abs(phi) @ M).toarray()
    Z = sp.csr_matrix(np.asarray(Z, np.float64))
    return Z @ np.abs(G), Z @ G, Z @ A, (Z @ phi).toarray(), (Z @ abs(phi)).toarray()


def column_table(raw, names, task):
    """One row per model column (saved *_columns.tsv: `block`, `name` = index inside the block): group, display block, key (stable
    across folds), name, label. names: lookups from the split ('herb': medCd -> name, 'dis': disCd -> name, 'H2', 'H3', 'H4':
    value names in column order, 'C1': class names; H2: (key, name) in column order, the key being the term's Hanja)."""
    rows = []
    cover = {'cov:H1': 'H', 'cov:H2': 'H', 'cov:H3': 'H', 'cov:H4': 'H', 'cov:R': 'R', 'cov:U': 'R', 'cov:C1': 'C', 'cov:C2': 'C'}
    matched = {f'match:{b}': g for b, g in (('K', 'K'), ('H1', 'H'), ('H2', 'H'), ('H3', 'H'), ('H4', 'H'), ('R', 'R'), ('C1', 'C'), ('C2', 'C'))}
    first = {}
    for block, name in zip(raw.block, raw.name):
        j = first[block] = first.get(block, -1) + 1             # position inside the block
        if block == 'identity':
            rows.append(('identity', 'identity', 'Candidate identity', 'Candidate identity'))
        elif block == 'frequency':
            rows.append(('frequency', 'frequency', 'candidate frequency (log share)', 'Candidate frequency'))
        elif block in ('I', 'Ieq'):
            rows.append(('listed', 'listed', 'listed-indication share', 'Listed-indication share'))
        elif block.startswith('cov:'):
            g = cover[block]
            rows.append((f'{g} coverage', f'cov:{block[4:]}', f'coverage: {block[4:]}', f'{g} coverage: {block[4:]}'))
        elif block.startswith('match:'):
            g = matched[block]
            rows.append((f'{g} matching', block, f'matching: {block[6:]}', f'{g} matching: {block[6:]}'))
        elif block == 'K':
            nm = names['herb' if task == 1 else 'dis'].get(str(name), str(name))
            rows.append(('composition', f'K:{name}', 'other herbs (outside the vocabulary)' if name == 'outside' else nm,
                         'K outside' if name == 'outside' else f'K: {romanise(nm)}'))
        elif block == 'H1':
            kind, nm, en = H1_FLAT[j]
            rows.append((kind, f'{kind}:{nm}', nm, f'H {kind}: {en}'))
        elif block == 'H2':
            rows.append(('efficacy', f'efficacy:{names["H2"][j][0]}', names['H2'][j][1], f'H efficacy: {romanise(names["H2"][j][1])}'))
        elif block == 'H3':
            rows.append(('used part', f'used part:{names["H3"][j]}', names['H3'][j], f'H used part: {romanise(names["H3"][j])}'))
        elif block == 'H4':
            rows.append(('family', f'family:{names["H4"][j]}', names['H4'][j], f'H family: {family_label(names["H4"][j])}'))
        elif block == 'R':
            nm = names['herb'].get(str(name), str(name))
            rows.append(('co-occurrence', f'co-occurrence:{name}', nm, f'R co-occurrence: {romanise(nm)}'))
        elif block == 'U':
            rows.append(('usage', f'usage:{name}', str(name), f'R usage: {name}'))
        elif block == 'C1':
            rows.append(('compound class', f'class:{names["C1"][j]}', names['C1'][j], f'C class: {names["C1"][j].removeprefix("cls_")}'))
        elif block == 'C2':
            rows.append(('fingerprint', f'bit:{j}', f'Morgan bit {j}', f'C fingerprint: bit {j}'))
        else:
            raise ValueError(f'unknown column block {block!r}')
    t = pd.DataFrame(rows, columns=['block', 'key', 'name', 'label'])
    t.insert(0, 'group', t.block.map(GROUP_OF))
    assert t.group.notna().all() and len(t) == len(raw) and t.key.is_unique, 'column table: unmapped block or duplicate key'
    return t


def names_from_split(x):
    """The lookups column_table needs, from a simple_run.Split of the explained fold (the label-free blocks of its held-out
    reference): checked against the block matrices the model sees."""
    s, c = x.s, x.c
    B = x.blocks['held']
    herbs = np.flatnonzero(np.asarray(s.X[x.refs['held']].sum(0)).ravel() > 0)      # simple_features.herb_blocks' `herbs`
    eft = pd.read_csv(f'{s.G["T"]}/herb_eft.tsv', sep='\t', dtype=str, keep_default_na=False).sort_values('eftCd')
    eft_name = {}
    for n in eft.eftName:
        eft_name.setdefault(sf.eft_key(n), n)                                    # H2 columns are terms keyed by their Hanja: a name of the term
    out = dict(herb=dict(zip(s.herb.medCd.to_numpy(str), s.herb.name.to_numpy(str))),
               dis=dict(zip(s.dis.disCd.to_numpy(str), s.dis.name.to_numpy(str))))
    for b, values in (('H2', sf.efficacy_terms(s)), ('H3', sf.used_parts(s)), ('H4', sf.taxonomy_values(s))):
        out[b] = sorted(set().union(*(values[h] for h in herbs)))
        assert np.array_equal(sf.indicators(values, herbs), B[b][0])
    out['H2'] = [(k, eft_name[k]) for k in out['H2']]
    assert len(s.CH['cls_names']) == B['C1'][0].shape[1] and B['C2'][0].shape[1] == sf.NBITS and B['H1'][0].shape[1] == 24
    out['C1'] = list(s.CH['cls_names'])
    return out


def build_real(task, fold, name=NAME):
    """The split's rows without fitting: matrix(f, e) of the columns of model `name`, labels, candidate and formula ids, the column lookups."""
    x = sr.Split(task, 0, fold)
    s, c = x.s, x.c
    parts = sr.ALL[name]
    cand = s.dis.disCd.to_numpy(str)[s.V[c.vocab]] if task == 1 else s.herb.medCd.to_numpy(str)[c.hv]
    return SimpleNamespace(matrix=lambda f, e: x.matrix('held', f, e, parts), P=np.asarray(x.labels(x.held), bool), ids=x.held,
                           formula=s.AF.preCd.to_numpy(str)[x.held], formula_name=s.AF.name.to_numpy(str)[x.held], cand=cand,
                           cand_name=(s.dis.name.to_numpy(str)[s.V[c.vocab]] if task == 1 else s.herb.name.to_numpy(str)[c.hv]),
                           names=names_from_split(x), s=s)


def check_stamps(task, folds, name=NAME):
    """Stop unless the report's stamp of both tasks and every split this script reads (done.json) carry one stamp that still matches
    the code files, input tables and environment it recorded (provenance.require_accepted). Returns it."""
    stamps = {f'report stamp of task {t}': pv.read(sr.out_dir(t) / 'stamp.json') for t in (1, 2)}
    stamps.update({f'task {task} fold {k}': pv.read(sr.out_dir(task) / '_work' / f's0_f{k}' / 'done.json') for k in folds})
    common = pv.require_accepted(stamps, 'SHAP inputs (run simple_report.py first)', threads=sr.THREADS, allow_dirty=sr.SMOKE)
    for t in (1, 2):                                  # the report process that made the tables is the run's and its code is unchanged (N-CP-03)
        pv.require_process(json.loads((sr.out_dir(t) / 'report_run.json').read_text()).get('report_stamp'), common,
                           f'the report process of task {t}', allow_dirty=sr.SMOKE)
    for k in folds:                                   # the data files the run described (scores, top-10 lists, ...) and the saved booster are the ones it wrote (V06)
        src = sr.out_dir(task) / '_work' / f's0_f{k}'
        pv.require_files(src / 'done.json', f'SHAP input, task {task} fold {k}')
        pv.require_files(src / 'fits' / f'{name}.json', f'the saved booster of {name}, task {task} fold {k}')
    return common


def own_stamp():
    """The stamp of this process: commit and the sha256 of every repository file it has loaded (simple_shap.py among them)."""
    return pv.current(sr.THREADS, inputs=(), smoke=sr.SMOKE)           # a main run refuses a dirty tree (N-CP-03)


def run(task, fold, build=build_real, nneg=NNEG, chunk=CHUNK, name=NAME):
    """Explain the saved model `name` of one split (fold 0-4: sets of DESIGN 11 point 5; 'test': the example formula only)."""
    work = out_of(name) / '_work' / f't{task}_f{fold}'
    stamp = check_stamps(task, [fold], name)
    if (work / 'done.json').exists():
        done = json.loads((work / 'done.json').read_text())
        pv.require_same(done.get('stamp'), stamp, f'existing SHAP split t{task}_f{fold}')
        pv.require_same(done.get('shap_stamp'), own_stamp(), f'existing SHAP split t{task}_f{fold} (this script)')
        return
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    src = sr.out_dir(task) / '_work' / f's0_f{fold}'
    mdir = sr.out_dir(task) / 'models'
    model = lgb.Booster(model_file=str(mdir / f't{task}_s0_f{fold}_{name}.txt'))
    b = build(task, fold, name)
    cols = column_table(pd.read_csv(mdir / f't{task}_s0_f{fold}_{name}_columns.tsv', sep='\t'), b.names, task)
    assert model.num_feature() == len(cols), f'model has {model.num_feature()} features, the column table {len(cols)}'
    cols['splits'] = model.feature_importance('split')
    check = dict(task=task, fold=str(fold), model=name, stamp=stamp)
    if fold == 'test':
        keep = np.flatnonzero(b.formula == EXAMPLE)
        f = np.repeat(keep, b.P[keep].sum(1))
        e = np.flatnonzero(b.P[keep[0]]) if len(keep) else np.zeros(0, int)
        member = np.zeros((3, len(f)), bool)
        member[:, :] = True
        check['example'] = dict(formula=EXAMPLE, documented_candidates=int(len(f)))
        if len(keep):       # the loaded booster must be the model that made the run's top-10 list of the example (the test split saves no scores)
            every = np.arange(b.P.shape[1])
            raw_all = model.predict(b.matrix(np.full(len(every), keep[0]), every), raw_score=True, num_threads=sr.THREADS)
            saved = np.load(src / 'top10.npz')[name][keep[0]]
            topdiff = float(np.abs(np.sort(raw_all[saved])[::-1] - np.sort(raw_all)[::-1][:len(saved)]).max())
            assert topdiff <= 1e-4, f'the saved test booster does not reproduce the run (top-10 of {EXAMPLE}: score difference {topdiff:.2e})'
            check['example']['saved_top10_max_abs_diff'] = topdiff
    else:
        top = np.load(src / 'top10.npz')[name]
        f, e, member = row_sets(b.P, b.ids, top, nneg, SHAP_SEED)
    scores = np.load(src / 'scores.npz')[name] if fold != 'test' else None
    sets = pd.DataFrame([('group', g) for g in GROUPS] + [('block', k) for k in BLOCKS if k in set(cols.block)], columns=['level', 'set'])
    sets = sets[sets['set'].isin(set(cols.group) | set(cols.block))].reset_index(drop=True)
    M = sp.csr_matrix(np.column_stack([(cols.group if lv == 'group' else cols.block).to_numpy() == n
                                       for lv, n in sets.itertuples(index=False)]).astype(np.float64))
    nrows = member.sum(1)
    net, signed, sab = np.zeros((3, len(sets))), np.zeros((3, len(sets))), np.zeros((3, len(sets)))
    csigned, cabs = np.zeros((3, len(cols))), np.zeros((3, len(cols)))
    sumdiff = scorediff = 0.0
    pairs, detail = [], []
    pos = pd.read_csv(src / 'positives.tsv.gz', sep='\t', dtype={'formula': str, 'candidate': str})   # every split saves it (the test split too)
    rank = dict(zip(zip(pos.formula, pos.candidate), pos[f'rank_{name}']))
    t1 = time.time()
    for a in range(0, len(f), chunk):
        fa, ea, za = f[a:a + chunk], e[a:a + chunk], member[:, a:a + chunk]
        X = b.matrix(fa, ea)
        phi, b0, raw = contributions(model, X)
        tot = np.asarray(phi.sum(1)).ravel() + b0
        sumdiff = max(sumdiff, float(np.abs(tot - raw).max()))
        if scores is not None:
            scorediff = max(scorediff, float(np.abs(raw - scores[fa, ea]).max()))
        n_, s_, a_, cs_, ca_ = set_sums(phi, M, za)
        net, signed, sab, csigned, cabs = net + n_, signed + s_, sab + a_, csigned + cs_, cabs + ca_
        for r in np.flatnonzero(za[2]):                                         # the positive rows: pairs and their SHAP detail
            ci, cv = phi.indices[phi.indptr[r]:phi.indptr[r + 1]], phi.data[phi.indptr[r]:phi.indptr[r + 1]]
            xv = dict(zip(X.indices[X.indptr[r]:X.indptr[r + 1]], X.data[X.indptr[r]:X.indptr[r + 1]]))
            single = (cols.block.to_numpy() != 'fingerprint')[ci]               # the fingerprint bits are read as a block only (DESIGN 11, N-DS-02)
            ci, cv = ci[single], cv[single]
            pair = (b.formula[fa[r]], b.cand[ea[r]])
            pairs.append((*pair, b.formula_name[fa[r]], b.cand_name[ea[r]], int(rank.get(pair, 0)), raw[r]))
            for d, sel in (('up', np.argsort(-cv, kind='stable')[:NTOP]), ('down', np.argsort(cv, kind='stable')[:NTOP])):
                sel = sel[cv[sel] > 0] if d == 'up' else sel[cv[sel] < 0]
                detail += [(*pair, d, o + 1, int(ci[j]), float(xv.get(ci[j], 0.0)), float(cv[j])) for o, j in enumerate(sel)]
    gz = dict(sep='\t', index=False, compression={'method': 'gzip', 'mtime': 0})
    cols['sum_abs_sample'], cols['sum_abs_top10'], cols['sum_abs_positive'] = cabs
    cols['sum_signed_sample'], cols['sum_signed_top10'], cols['sum_signed_positive'] = csigned
    cols.to_csv(work / 'columns.tsv.gz', **gz)
    used = cols.splits.to_numpy() > 0
    out = []
    for i, rs in enumerate(ROW_SETS):
        out.append(sets.assign(rows_set=rs, rows=int(nrows[i]), columns=np.asarray(M.sum(0)).ravel().astype(int),
                               used_columns=np.asarray(M[used].sum(0)).ravel().astype(int), sum_net=net[i], sum_signed=signed[i], sum_abs=sab[i]))
    pd.concat(out).to_csv(work / 'sets.tsv', sep='\t', index=False)
    pd.DataFrame(pairs, columns=['formula', 'candidate', 'formula_name', 'candidate_name', 'rank', 'score']).to_csv(work / 'pairs.tsv.gz', **gz)
    pd.DataFrame(detail, columns=['formula', 'candidate', 'direction', 'order', 'col', 'value', 'shap']).to_csv(work / 'detail.tsv.gz', **gz)
    assert sumdiff <= 1e-6 and scorediff <= 1e-4, f'the saved model does not reproduce the run (sum {sumdiff:.2e}, scores {scorediff:.2e})'
    check.update(shap_stamp=own_stamp(), rows=int(len(f)), rows_per_set=dict(zip(ROW_SETS, map(int, nrows))), formulas=int(len(np.unique(f))),
                 sum_check_max_abs_diff=sumdiff, saved_score_max_abs_diff=scorediff, shap_seconds=round(time.time() - t1, 1),
                 seconds=round(time.time() - t0, 1), maxrss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1))
    (work / 'done.json').write_text(json.dumps(check, indent=1))


def diversity(lists, base='B1', npairs=NPAIRS, seed=SHAP_SEED):
    """DESIGN 11 point 6, per model: lists = {model: (formulas x 10 candidate ids, int)} over the same formulas. (i) distinct
    candidates that reach a top 10; (ii) share of all top-10 places held by the 10 most frequent candidates; (iii) mean Jaccard of
    the top-10 sets of `npairs` random formula pairs; (iv) mean number of candidates shared with the base model's top 10 of the
    same formula."""
    rng = np.random.default_rng(seed)
    n = len(next(iter(lists.values())))
    i = rng.integers(0, n, npairs)
    j = (i + rng.integers(1, n, npairs)) % n                                      # a different formula
    rows = []
    for m, L in lists.items():
        L = np.asarray(L)
        ids, cnt = np.unique(L, return_counts=True)
        inter = (L[i][:, :, None] == L[j][:, None, :]).sum((1, 2))
        k = L.shape[1]
        shared = (L[:, :, None] == np.asarray(lists[base])[:, None, :]).sum((1, 2))
        rows.append(dict(model=m, formulas=n, distinct=len(ids), top10_share=float(np.sort(cnt)[::-1][:10].sum() / L.size),
                         mean_jaccard=float((inter / (2 * k - inter)).mean()), shared_with_base=float(shared.mean())))
    return pd.DataFrame(rows)


def diversity_tables(task):
    """Point 6 from the saved top-10 lists of CV seed 0, every model, the folds of the run pooled (candidates as ids)."""
    pooled, check = {}, []
    for k in FOLDS:
        src = sr.out_dir(task) / '_work' / f's0_f{k}'
        cand = pd.read_csv(src / 'candidates.tsv.gz', sep='\t', dtype={'candidate': str}).candidate.to_numpy()
        z = np.load(src / 'top10.npz')
        pos = pd.read_csv(src / 'positives.tsv.gz', sep='\t', dtype={'formula': str, 'candidate': str})
        fm = pd.read_csv(src / 'formulas.tsv.gz', sep='\t', dtype={'formula': str}, usecols=['formula']).formula
        for m in z.files:
            pooled.setdefault(m, []).append(cand[z[m]])
        hit = pos[f'hit_{NAME}'].to_numpy().astype(bool)                             # hit@10 is "in the saved top 10"
        top = {f: set(r) for f, r in zip(fm, cand[z[NAME]])}
        check.append(all(c in top[f] for f, c in zip(pos.formula[hit], pos.candidate[hit]))
                     and not any(c in top[f] for f, c in zip(pos.formula[~hit], pos.candidate[~hit])))
    assert all(check), 'top10.npz disagrees with hit@10 of positives.tsv.gz'
    allc = np.unique(np.concatenate([np.concatenate(v).ravel() for v in pooled.values()]))
    lists = {m: np.searchsorted(allc, np.concatenate(v)) for m, v in pooled.items()}
    return diversity(lists).assign(task=task)


def md(df, digits=4):
    """Markdown table (floats to `digits` significant digits)."""
    f = lambda v: f'{v:.{digits}g}' if isinstance(v, (float, np.floating)) else str(v)
    return '\n'.join(['| ' + ' | '.join(map(str, df.columns)) + ' |', '|' + '---|' * df.shape[1]] +
                     ['| ' + ' | '.join(f(v) for v in r) + ' |' for r in df.itertuples(index=False)])


def bars(labels, mean, lo, hi, xlabel, path):
    """Horizontal bars (one grey) with the fold range as a line; Liberation Sans 7 pt, 89 mm wide, no title."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 7, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5,
                         'ytick.major.width': 0.5, 'xtick.major.size': 2, 'ytick.major.size': 2})
    fig, ax = plt.subplots(figsize=(89 / 25.4, 0.45 + 0.16 * len(labels)))
    yy = np.arange(len(labels))[::-1]
    ax.barh(yy, mean, height=0.62, color='0.62', linewidth=0)
    ax.hlines(yy, lo, hi, color='black', linewidth=0.6)
    ax.set_yticks(yy, labels)
    ax.set_xlabel(xlabel)
    ax.set_xlim(0, None)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def aggregate(task, folds=None, name=NAME):
    """Per fold, then mean and range over the folds: the group/block table of every row set (DESIGN 11 points 2, 3, 5) and the
    per-column table (point 1) of the sample rows."""
    folds = FOLDS if folds is None else folds
    W = {k: out_of(name) / '_work' / f't{task}_f{k}' for k in folds}
    per, cols = [], []
    for k, w in W.items():
        st = pd.read_csv(w / 'sets.tsv', sep='\t')
        tot, n = st[st.level == 'group'].groupby('rows_set').sum_abs.sum(), st.rows
        per.append(st.assign(task=task, fold=k, net=st.sum_net / n, signed=st.sum_signed / n, mean_abs=st.sum_abs / n,
                             share=st.sum_abs / st.rows_set.map(tot),
                             per_column=st.sum_abs / n / st['columns'],
                             per_used_column=st.sum_abs / n / st.used_columns.where(st.used_columns > 0)))
        c = pd.read_csv(w / 'columns.tsv.gz', sep='\t', keep_default_na=False)
        cols.append(c.assign(fold=k, mean_abs=c.sum_abs_sample / st[(st.rows_set == 'sample')].rows.iloc[0]))
    per = pd.concat(per)
    per['label'] = per['set'].map(SET_LABEL)
    agg = per.groupby(['rows_set', 'level', 'set', 'label'], sort=False)[MEAS].agg(['mean', 'min', 'max'])
    agg.columns = [f'{m}_{a}' for m, a in agg.columns]
    c5 = pd.concat(cols)
    wide = c5.pivot(index='key', columns='fold', values='mean_abs').reindex(columns=list(folds)).fillna(0)
    col = (c5.drop_duplicates('key').set_index('key')[['group', 'block', 'name', 'label']]
           .assign(mean_abs=wide.mean(1), min=wide.min(1), max=wide.max(1), folds_present=c5.groupby('key').size(),
                   folds_split_on=c5[c5.splits > 0].groupby('key').size()).fillna({'folds_split_on': 0})
           .sort_values('mean_abs', ascending=False, kind='stable').reset_index())
    col = col[col.block != 'fingerprint'].reset_index(drop=True)       # a Morgan bit has no meaning alone: the block C fingerprint is in the group/block table only (DESIGN 11)
    col.insert(0, 'task', task)
    col.insert(1, 'rank', np.arange(1, len(col) + 1))
    return per, agg.reset_index().assign(task=task), col


def examples(task, folds=None, name=NAME):
    """DESIGN 11 point 4: 5 positive pairs ranked 1-10 and 5 ranked below 100, drawn with a fixed seed from the pooled CV pairs,
    with their 8 largest positive and 8 most negative SHAP columns; the example formula when the test booster was explained."""
    folds = FOLDS if folds is None else folds
    W = {k: out_of(name) / '_work' / f't{task}_f{k}' for k in folds}
    cols = {k: pd.read_csv(W[k] / 'columns.tsv.gz', sep='\t', keep_default_na=False) for k in folds}
    pairs = pd.concat([pd.read_csv(W[k] / 'pairs.tsv.gz', sep='\t', dtype={'formula': str, 'candidate': str}).assign(fold=k)
                       for k in folds], ignore_index=True).sort_values(['fold', 'formula', 'candidate'], kind='stable').reset_index(drop=True)
    rng = np.random.default_rng(SHAP_SEED)
    pick = [('drawn, rank <= 10', i) for i in rng.choice(np.flatnonzero((pairs['rank'] <= 10) & (pairs['rank'] > 0)), NEX, replace=False)] + \
           [('drawn, rank > 100', i) for i in rng.choice(np.flatnonzero(pairs['rank'] > 100), NEX, replace=False)]
    chosen = [(e, pairs.loc[i]) for e, i in pick]
    test = out_of(name) / '_work' / f't{task}_ftest'
    if (test / 'done.json').exists():
        cols['test'] = pd.read_csv(test / 'columns.tsv.gz', sep='\t', keep_default_na=False)
        W['test'] = test
        tp = pd.read_csv(test / 'pairs.tsv.gz', sep='\t', dtype={'formula': str, 'candidate': str}).assign(fold='test')
        chosen = [('Cheongwi-san B, test split', r) for _, r in tp.iterrows()] + chosen
    detail, out = {}, []
    for e, r in chosen:
        k = r.fold
        if k not in detail:
            detail[k] = dict(list(pd.read_csv(W[k] / 'detail.tsv.gz', sep='\t', dtype={'formula': str, 'candidate': str})
                                  .groupby(['formula', 'candidate'])))
        d = detail[k][(r.formula, r.candidate)]
        c = cols[k].iloc[d.col.to_numpy()]
        out.append(pd.DataFrame(dict(task=task, example=e, fold=k, formula=r.formula, formula_name=r.formula_name, candidate=r.candidate,
                                     candidate_name=r.candidate_name, candidate_label=romanise(r.candidate_name), rank=r['rank'],
                                     score=r.score, direction=d.direction.to_numpy(), order=d.order.to_numpy(), group=c.group.to_numpy(),
                                     block=c.block.to_numpy(), name=c['name'].to_numpy(), label=c['label'].to_numpy(),
                                     value=d.value.to_numpy(), shap=d.shap.to_numpy())))
    return pd.concat(out)


def report_model(name, tasks):
    """The tables, figures and README of one SHAP model in its folder (out_of(name)): the full model B3+H+R+C of both tasks, or Task 1's auxiliary raw-structure
    model B3+H+R+C-raw (no diversity table: it is a property of the saved top-10 lists of every model, which the full model's folder holds)."""
    out = out_of(name)
    out.mkdir(parents=True, exist_ok=True)
    write = lambda df, fname: (out / fname).write_text(f'# {CAVEAT}\n' + df.to_csv(sep='\t', index=False))
    pf, gs, ct, ht, ex, dv, chk = [], [], [], [], [], [], []
    for t in tasks:
        per, agg, col = aggregate(t, name=name)
        pf.append(per)
        gs.append(agg)
        ct.append(col.head(30))
        h = col[col.group == 'H'].head(15).copy()
        h['rank'] = np.arange(1, len(h) + 1)
        ht.append(h)
        ex.append(examples(t, name=name))
        if name == NAME:
            dv.append(diversity_tables(t))
        for k in FOLDS:
            d = json.loads((out / '_work' / f't{t}_f{k}' / 'done.json').read_text())
            chk.append(dict(task=t, fold=k, rows=d['rows'], **{f'rows_{s}': d['rows_per_set'][s] for s in ROW_SETS},
                            sum_check_max_abs_diff=d['sum_check_max_abs_diff'], saved_score_max_abs_diff=d['saved_score_max_abs_diff'],
                            seconds=d['seconds'], maxrss_gb=d['maxrss_gb']))
        g = agg[(agg.rows_set == 'sample')].set_index('set')
        blk = g[g.level == 'block']
        bars(blk.label, blk.net_mean, blk.net_min, blk.net_max, 'Net contribution, mean |sum of SHAP| (raw score, log-odds)', out / f'blocks_t{t}.png')
        suffix = '' if t == 1 else '_t2'
        top = col.head(10)
        bars(top.label, top.mean_abs, top['min'], top['max'], 'Mean |SHAP| (raw score, log-odds)', out / f'slide_left_top10{suffix}.png')
        hb = g.loc[H_BLOCKS if set(H_BLOCKS) <= set(g.index) else H_BLOCKS_MATCHED]
        bars(hb.label, hb.net_mean, hb.net_min, hb.net_max, 'Net contribution, mean |sum of SHAP| (raw score, log-odds)', out / f'slide_right_withinH{suffix}.png')
    cols = ['task', 'rows_set', 'level', 'set', 'label'] + [f'{m}_{a}' for m in MEAS for a in ('mean', 'min', 'max')]
    tabs = dict(groups=pd.concat(gs)[cols], groups_folds=pd.concat(pf), columns_top30=pd.concat(ct), withinH_top15=pd.concat(ht),
                examples=pd.concat(ex), **(dict(diversity=pd.concat(dv)) if dv else {}), checks=pd.DataFrame(chk))
    for fname, df in tabs.items():
        write(df, f'{fname}.tsv')
    return tabs


def report():
    """Tables (TSV, first line the caveat), README.md and figures from the splits' outputs in results/simple_shap/_work: the full model of both tasks and,
    in results/simple_shap/raw/, Task 1's auxiliary raw-structure model (the feature-level SHAP, DESIGN 5 and 11)."""
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = check_stamps(1, FOLDS)
    check_stamps(2, FOLDS)
    check_stamps(1, FOLDS, RAW_NAME)
    for name in (NAME, RAW_NAME):
        tabs = report_model(name, (1, 2) if name == NAME else (1,))
        pv.write(out_of(name) / 'stamp.json', stamp)
        pv.write(out_of(name) / 'run.json', own_stamp())
        readme(tabs, name)


def readme(t, name=NAME):
    rng = lambda df, m: [f'{a:.4g} ({b:.4g}-{c:.4g})' for a, b, c in zip(df[f'{m}_mean'], df[f'{m}_min'], df[f'{m}_max'])]
    raw = name != NAME
    tasks = (1,) if raw else (1, 2)
    L = [f'# SHAP of the ' + (f'auxiliary raw-structure model {name}' if raw else f'full model {name}') + ' (DESIGN.md section 11)', '', f'**Read with the numbers.** {CAVEAT}', '']
    if raw:
        L += ['**Auxiliary analysis (DESIGN 5, 6 and 11; user decision 2026-11-25).** This model has the formula-level raw columns of before that date (the herb dose shares and the outside share of '
              'K, the profile of every block: properties, efficacy terms, used parts, family, co-occurrence, compound classes, fingerprint) next to the coverage and matching columns, so SHAP can '
              'be read per feature. It is not one of the ten models of the ladder; the main model of Task 1 (`../README.md`) has candidate-specific columns only.', '']
    else:
        L += ['Task 1: this model has candidate-specific columns only (22 columns, DESIGN 5; K is the one column match:K), so its blocks are K matching, H matching, R matching, C matching, '
              'the block coverages, usage, listed share, frequency and identity. The feature-level SHAP (nature, taste, meridian, efficacy, used part, family, herb composition, ...) '
              'is that of the auxiliary raw-structure model B3+H+R+C-raw in `raw/`.', '']
    L += ['## What was computed', '',
          f'- Model: {name}, LightGBM binary objective, CV seed 0, folds 0-4, ' + ('Task 1' if raw else 'both tasks') + ': the boosters the main run saved '
          '(`results/simple_t<T>/models/`), loaded, not refitted; the stamp of the main run is in `stamp.json`.',
          f'- Row sets (DESIGN 11 point 5): sample = every positive row of the held-out formulas and {NNEG} other candidates per '
          f'formula (`default_rng([{SHAP_SEED}, formula index])`); top10 = the model\'s ten best candidates of every held-out formula; '
          'positive = the documented candidates. Each row is explained once; a set aggregates its rows.',
          '- Values: `Booster.predict(pred_contrib=True)` (LightGBM TreeSHAP) on float64 copies of the rows; the expected value is '
          'excluded from every sum. Net contribution = mean over rows of |sum of the set\'s SHAP|; signed = mean of the sum; '
          'mean_abs = mean of the summed |SHAP|; share = mean_abs of a set over the groups\' total. Per fold, then mean (range) over the folds.',
          '- Groups: B1 (identity, frequency), Listed (주치), K (the composition: Task 1 ' + ('the herb dose shares and the outside share' if raw else 'the one column match:K') +
          ', Task 2 query indications), H, R (co-occurrence and usage), C (each with its coverage and matching columns).', '',
          '## Checks (the loaded model reproduces the run)', '', md(t['checks']), '']
    for k in tasks:
        g = t['groups'][(t['groups'].task == k) & (t['groups'].rows_set == 'sample')]
        L += [f'## Task {k}: groups and blocks (sample rows)', '',
              md(pd.DataFrame({'set': g.label, 'net': rng(g, 'net'), 'signed': rng(g, 'signed'), 'mean sum abs': rng(g, 'mean_abs'),
                               'share': rng(g, 'share'), 'columns': rng(g, 'columns'), 'split on': rng(g, 'used_columns'),
                               'per column': rng(g, 'per_column'), 'per used column': rng(g, 'per_used_column')})), '',
              'Top 15 H columns (`withinH_top15.tsv`):', '',
              md(t['withinH_top15'][t['withinH_top15'].task == k][['rank', 'block', 'name', 'label', 'mean_abs', 'min', 'max']]), '',
              'Top 30 columns (`columns_top30.tsv`; the fingerprint bits are not listed one by one, the block C fingerprint is in the groups table above):', '',
              md(t['columns_top30'][t['columns_top30'].task == k][['rank', 'group', 'block', 'name', 'label', 'mean_abs', 'min', 'max', 'folds_split_on']]), '']
    if 'diversity' in t:
        L += ['## Top-10 diversity (DESIGN 11 point 6; `diversity.tsv`)', '',
              'Per model, CV seed 0, the folds of the run pooled: distinct candidates in any top 10, share of top-10 places held by the 10 most '
              'frequent candidates, mean Jaccard of the top-10 sets of random formula pairs, mean overlap with B1\'s top 10.', '', md(t['diversity']), '']
    L += ['## Files', '', '- `groups.tsv` (mean and fold range; rows_set sample / top10 / positive), `groups_folds.tsv`, `columns_top30.tsv`, '
          '`withinH_top15.tsv`, `examples.tsv`, ' + ('`diversity.tsv`, ' if 'diversity' in t else '') + '`checks.tsv`; figures `blocks_t<T>.png`, `slide_left_top10*.png`, '
          '`slide_right_withinH*.png`; `_work/` per split.',
          '- Names: nature, taste and meridian as in the KTKP fields; labels English for nature, taste, meridian, compound class and the '
          'family\'s Latin name; otherwise Hangul romanised syllable by syllable (감초 -> gamcho).']
    (out_of(name) / 'README.md').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--task', type=int, choices=(1, 2))
    ap.add_argument('--fold', choices=('0', '1', '2', '3', '4', 'test'))
    ap.add_argument('--model', choices=(NAME, RAW_NAME), default=NAME, help='the saved model to explain (RAW_NAME: Task 1 only)')
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--smoke', action='store_true', help='allow a dirty tree (the stamps then say not clean); read as simple_run.SMOKE')
    a = ap.parse_args()
    if a.report:
        report()
    else:
        assert a.model == NAME or a.task == 1, 'the raw-structure model exists in Task 1 only'
        run(a.task, a.fold if a.fold == 'test' else int(a.fold), name=a.model)
