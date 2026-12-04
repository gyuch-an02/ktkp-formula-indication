#!/usr/bin/env python3
"""Hand-example tests of the rules in simple_features.py and simple_report.py (no data; a few seconds).

    python test_simple_units.py     (exit code 1 on any failure)
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize
import pandas as pd
import scipy.sparse as sp

import outer_cv
import provenance as pv
import simple_features as sf
import simple_report as sr
import simple_run as sr_run

checks = []


def check(name, ok):
    checks.append((name, bool(ok)))


# pooling: dose-weighted mean over the herbs that have the block, NaN when none has it
V = np.array([[1, 0], [0, 1], [5, 5]], np.float32)
has = np.array([True, True, False])
W = sp.csr_matrix(np.array([[0.5, 0.3, 0.2], [0, 0, 1.0], [0.25, 0.75, 0]], np.float32))
P = sf.pool(W, V, has)
check('pooling: herb without the block left out, weights renormalised', np.allclose(P[0], [0.625, 0.375]))
check('pooling: no herb with the block -> NaN', np.isnan(P[1]).all())
check('pooling: dose-weighted mean', np.allclose(P[2], [0.25, 0.75]))

# block coverage: summed dose shares of the herbs that have the block (the profile itself is renormalised over them)
check('coverage: summed dose shares of the herbs with the block', np.allclose(sf.coverage(W, has), [0.8, 0, 1]))

# indicator blocks (H2-H4): one column per value carried by some herb of the fitting formulas, several values per herb allowed
Mi = sf.indicators([{'root'}, {'root', 'seed'}, {'bark'}, set()], np.array([0, 1, 3]))
check('indicators: columns from the given herbs only, several values per herb',
      np.array_equal(Mi, [[1, 0], [1, 1], [0, 0], [0, 0]]))

# stacking CSR blocks without two full copies
blocks = [sp.random(5, 7, 0.4, format='csr', dtype=np.float32, random_state=i) for i in range(3)]
check('stack: equals scipy vstack', (sr_run.stack(list(blocks)) != sp.vstack(blocks, format='csr')).nnz == 0)

# co-used herbs: the distribution P(h' | h) = n(h, h') / co-uses of h with every other herb, read at the vocabulary herbs, own
# column zero, herbs in no reference formula have no vector (A03)
X = sp.csr_matrix(np.array([[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 1, 0], [0, 0, 0, 1]], np.float32))
R, hasR = sf.co_use(X, np.array([0, 1, 2]), np.array([0, 1, 2]))
check('co-use: P(h\' | h) = co-uses of h and h\' over the co-uses of h with every other herb',
      np.allclose(R[:3], [[0, 1 / 2, 1 / 2], [2 / 3, 0, 1 / 3], [2 / 3, 1 / 3, 0]]) and np.allclose(R[:3].sum(1), 1))
check('co-use: herb outside the reference has none', not hasR[3] and not R[3].any() and hasR[:3].all())
check('co-use: reference formulas only', np.allclose(sf.co_use(X, np.array([0]), np.array([0, 1, 2]))[0][0], [0, 1, 0]))
R2, _ = sf.co_use(X, np.array([0, 1, 2]), np.array([0, 1]))
check('co-use: over a vocabulary, a row sums to the share of the herb\'s co-use that falls on its herbs',
      np.allclose(R2[:3], [[0, 1 / 2], [2 / 3, 0], [2 / 3, 1 / 3]]) and np.allclose(R2[:3].sum(1), [1 / 2, 2 / 3, 1]))
Xs = sp.csr_matrix(np.array([[1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32))      # herb 2 in no formula, herb 0 co-used only with 1
R3, has3 = sf.co_use(Xs, np.arange(3), np.arange(3))
check('co-use: rows of herbs with a co-herb sum to 1, no NaN', np.allclose(R3[:2].sum(1), 1) and not np.isnan(R3).any() and has3.tolist() == [True, True, False])
Xl = sp.csr_matrix(np.array([[1, 0], [1, 1]], np.float32))                       # herb 0 is in a one-herb formula and a pair
check('co-use: a herb that is never co-used has a zero row and is in the support',
      np.allclose(sf.co_use(Xl[:1], np.array([0]), np.array([0, 1]))[0][0], [0, 0]) and sf.co_use(Xl[:1], np.array([0]), np.array([0, 1]))[1][0])

# usage (group R): log share of ALL reference formulas with h (dosed or not); median dose share and share of largest dose share
# (ties count) over the fully dosed reference formulas with h; NaN dose columns for a herb without a fully dosed formula (A02)
Xu = sp.csr_matrix(np.array([[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 1, 0], [0, 1, 0, 1]], np.float32))
Wu = sp.csr_matrix(np.array([[0.5, 0.5, 0, 0], [0.25, 0, 0.75, 0], [0.6, 0.2, 0.2, 0], [0, 0, 0, 0]], np.float32))
fdu = np.array([True, True, True, False])
U, hasU = sf.usage(Xu, Wu, np.arange(4), fdu)
check('usage: log share, median dose share, largest-share rate with ties',
      np.allclose(U[:3], [[np.log(3 / 4), 0.5, 2 / 3], [np.log(3 / 4), 0.35, 0.5], [np.log(2 / 4), 0.475, 0.5]])
      and np.allclose(U[1, 1:], [0.35, 0.5]))
check('usage: a herb only in undosed reference formulas has a finite log share and NaN dose columns',
      hasU.all() and np.isclose(U[3, 0], np.log(1 / 4)) and np.isnan(U[3, 1:]).all() and np.isfinite(U[:3]).all())
U1, has1 = sf.usage(Xu, Wu, np.array([1, 3]), fdu)
check('usage: reference formulas only', np.allclose(U1[0], [np.log(1 / 2), 0.25, 0]) and np.allclose(U1[2], [np.log(1 / 2), 0.75, 1])
      and np.allclose(U1[1, 0], np.log(1 / 2)) and np.isnan(U1[1, 1:]).all() and has1.all())
U2, has2 = sf.usage(Xu, Wu, np.array([1]), fdu)
check('usage: a herb in no reference formula has none (zeros, no block)', not has2[1] and not has2[3] and not U2[1].any() and has2[[0, 2]].all())

# a column some herb lacks (U's dose columns) is pooled over the herbs that have a value there (A02)
Vn = np.array([[1, np.nan], [3, 4], [5, 6]], np.float32)
Pn = sf.pool(sp.csr_matrix(np.array([[0.5, 0.5, 0], [1, 0, 0], [0.2, 0.2, 0.6]], np.float32)), Vn, np.array([True, True, True]))
check('pooling: a column with a missing herb value renormalises over the herbs with a value; NaN when none has one',
      np.allclose(Pn[0], [2, 4]) and np.allclose(Pn[1, 0], 1) and np.isnan(Pn[1, 1]) and np.allclose(Pn[2], [3.8, 5.5]))

# efficacy terms (H2, user decision 11-24): a term is keyed by the Hanja inside the first parentheses of eftName (NFKC, spaces
# removed; a name without parentheses by its whole text), codes with one key are one term, and a four-character term whose two
# halves are both terms of the vocabulary (every row of herb_eft.tsv, herbs outside the herb table included) also marks the halves
check('efficacy key: Hanja of the first parentheses, NFKC (full-width parentheses), spaces removed; the second group is ignored; no parentheses: whole text',
      [sf.eft_key(n) for n in ('보혈(補血)', '보혈（補 血）', '보 혈 (補血)(甲乙)', '補血 益氣')] == ['補血', '補血', '補血', '補血益氣'])
with tempfile.TemporaryDirectory() as tmp:
    (Path(tmp) / 'tables').mkdir()
    rows = [('M1', 'F01', '보혈익기(補血益氣)'), ('M1', 'F02', '보기혈(補氣血)'),            # four-character term with both halves in the vocabulary; a three-character term
            ('M2', 'F03', '보원고본(保元固本)'), ('M2', 'F04', '보원(保元)'),                  # four characters, one half (固本) is no term
            ('M3', 'F05', '보혈(補血)'), ('M3', 'F06', '보혈2(補血)'),                        # two codes, one key
            ('M4', 'F07', '청열해독(清熱解毒)'), ('M5', 'F08', '補血益氣'),                    # M5: no parentheses
            ('M9', 'F09', '익기(益氣)'), ('M9', 'F10', '해독(解毒)'), ('M9', 'F11', '청열(清熱)')]   # M9 is not in the herb table: its terms are vocabulary
    (Path(tmp) / 'tables' / 'herb_eft.tsv').write_text('medCd\teftCd\teftName\teftDesc\n' + ''.join(f'{m}\t{c}\t{n}\t-\n' for m, c, n in rows), encoding='utf-8')
    et = sf.efficacy_terms(SimpleNamespace(herb=pd.DataFrame(dict(medCd=['M1', 'M2', 'M3', 'M4', 'M5', 'M6'])), G=dict(T=Path(tmp) / 'tables')))
check('efficacy terms: a four-character term also gives its two halves when both are terms of the vocabulary (the four-character term stays; '
      'also without parentheses; the vocabulary includes herbs outside the herb table)',
      et[0] >= {'補血益氣', '補血', '益氣'} and et[3] == {'清熱解毒', '清熱', '解毒'} and et[4] == {'補血益氣', '補血', '益氣'})
check('efficacy terms: a three-character term and a four-character term with a half outside the vocabulary stay whole; no half of a term the herb lacks',
      et[0] == {'補血益氣', '補血', '益氣', '補氣血'} and et[1] == {'保元固本', '保元'} and '補血' not in et[1] and '補氣血' not in et[1])
check('efficacy terms: two codes with one key are one term; a herb without a record has none',
      et[2] == {'補血'} and et[5] == set())
Me = sf.indicators(et, np.array([0, 1, 2]))
check('efficacy block: columns = terms (own or as a part) of the given herbs only; every herb marks the columns it carries',
      Me.shape == (6, 6) and Me.sum(1).tolist() == [4, 2, 1, 0, 3, 0])

# used parts (H3): whole useTgt values, whitespace normalised; a value joined by ' 및 ', ',' or '·' also gives each piece that is a value of some
# herb record (A01; user decision 11-24)
with tempfile.TemporaryDirectory() as tmp:
    (Path(tmp) / 'tables').mkdir()
    (Path(tmp) / 'mat').mkdir()
    for m, xml in dict(M1='<r><useTgt> 뿌리,  줄기 </useTgt><useTgt>잎</useTgt></r>', M2='<r><useTgt/></r>', M4='<r><useTgt>뿌리</useTgt></r>',
                       M5='<r><useTgt>뿌리줄기 및 줄기</useTgt><useTgt>꽃·잎·열매</useTgt><useTgt>줄기</useTgt></r>',
                       M6='<r><useTgt>간장,된장</useTgt><useTgt>간장</useTgt></r>').items():
        (Path(tmp) / 'mat' / f'{m}.xml').write_text(xml)
    herb_ = pd.DataFrame(dict(medCd=['M1', 'M2', 'M3', 'M4', 'M5', 'M6']))
    up = sf.used_parts(SimpleNamespace(herb=herb_, G=dict(T=Path(tmp) / 'tables')))
check('used parts: the joined value stays whole (whitespace collapsed) and every piece that is a value of some herb record is also set (M1: 뿌리 of M4, 줄기 of M5), '
      'several fields are several values, no field or record: none',
      up[0] == {'뿌리, 줄기', '뿌리', '줄기', '잎'} and up[1] == set() and up[2] == set() and up[3] == {'뿌리'})
check('used parts: joiners \' 및 \' and \'·\'; a piece that is no value of any record is not set (뿌리줄기, 꽃, 열매, 된장), a partly known value gives its known pieces (잎)',
      up[4] == {'뿌리줄기 및 줄기', '줄기', '꽃·잎·열매', '잎'} and up[5] == {'간장,된장', '간장'})

# taxonomy (H4, user decision 11-24): the GBIF accepted families of the famNm (its own normalised text when none matched), 'order:' + each order and
# 'class:' + each class, joined on map_gbif.norm(famNm) (NFKC, whitespace collapsed); a product of two sources gives two families
import map_gbif
with tempfile.TemporaryDirectory() as tmp:
    cols = ['famNm', 'n_herbs', 'tokens', 'matched_tokens', 'family', 'order', 'class']
    rows = [['콩과(豆科:Leguminosae/Fabaceae)', '3', '', '', 'Fabaceae', 'Fabales', 'Magnoliopsida'],
            ['벼과(禾本科 : Gramineae)/소과(牛科 : Bovidae)', '2', '', '', 'Bovidae|Poaceae', 'Artiodactyla|Poales', 'Liliopsida|Mammalia'],
            ['황산염류', '1', '', '', '', '', ''], ['Bryopsida', '1', '', '', '', '', 'Bryopsida'],
            ['장미과(薔薇科 : Rosaceae)', '1', '', '', 'Rosaceae', 'Rosales', '']]
    (Path(tmp) / 'tax.tsv').write_text('\t'.join(cols) + '\n' + ''.join('\t'.join(r) + '\n' for r in rows), encoding='utf-8')
    famNm = ['콩과(豆科：Leguminosae/Fabaceae)', '벼과(禾本科 :   Gramineae)/소과(牛科 : Bovidae)', '황산염류', 'Bryopsida', '', '장미과(薔薇科 : Rosaceae)', '콩과(豆科:Leguminosae/Fabaceae)']
    tv = sf.taxonomy_values(SimpleNamespace(herb=pd.DataFrame(dict(famNm=famNm))), Path(tmp) / 'tax.tsv')
    try:
        sf.taxonomy_values(SimpleNamespace(herb=pd.DataFrame(dict(famNm=['없는과(Nonexistaceae)']))), Path(tmp) / 'tax.tsv')
        raised = False
    except RuntimeError:
        raised = True
check('taxonomy: the join is on map_gbif.norm(famNm) (a full-width colon and repeated spaces still find the row), the values are the accepted families plus order: and class: values',
      map_gbif.norm('콩과(豆科：Leguminosae/Fabaceae)') == '콩과(豆科:Leguminosae/Fabaceae)' and tv[0] == {'Fabaceae', 'order:Fabales', 'class:Magnoliopsida'} == tv[6]
      and tv[5] == {'Rosaceae', 'order:Rosales'})
check('taxonomy: a product from two sources gives two families, two orders and two classes',
      tv[1] == {'Bovidae', 'Poaceae', 'order:Artiodactyla', 'order:Poales', 'class:Liliopsida', 'class:Mammalia'})
check('taxonomy: no matched family: the normalised famNm itself (with a class when GBIF gives one); no famNm: none; a famNm that is not in the table stops',
      tv[2] == {'황산염류'} and tv[3] == {'Bryopsida', 'class:Bryopsida'} and tv[4] == set() and raised)
Mt = sf.indicators(tv, np.array([0, 5]))
check('taxonomy block: one column per value of the given herbs (family, order and class values), shared by the herbs that carry it',
      Mt.shape == (7, 5) and Mt[[0, 6]].sum(1).tolist() == [3, 3] and Mt[5].sum() == 2 and Mt[1].sum() == 0 and Mt[3].sum() == 0)

# matching scores (user decision 11-24): the centroid of an indication = the unweighted mean of the profiles of the fully dosed reference formulas that
# document it and have coverage > 0; Task 1 cos(p(F), mu(e)); Task 2 cos(v(h), mean of the query's centroids); NaN rules; cross-fitting; model columns
nan = np.nan
Qh = sp.csr_matrix(np.array([[1, 0, 0], [1, 1, 0], [0, 1, 0], [1, 0, 0], [0, 0, 0]], np.float32))
Ph = np.array([[1, 0], [0, 2], [3, 3], [nan, nan], [5, 5]], np.float32)
mu = sf.centroids(Qh, Ph, np.array([0.5, 1, 1, 0, 1]))
check('centroids: the unweighted mean of the profiles of the formulas that document the indication and have coverage > 0 (a formula without coverage is left out, '
      'its NaN profile never enters), NaN for an indication nobody documents',
      np.allclose(mu[0], [0.5, 1]) and np.allclose(mu[1], [1.5, 2.5]) and np.isnan(mu[2]).all() and mu.shape == (3, 2))
nu = sf.query_centroid(sp.csr_matrix(np.array([[1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 0, 0]], np.float32)), mu)
check('query centroid: the mean of the centroids of the query\'s indications that have one; NaN when none has one or the query is empty',
      np.allclose(nu[0], [1, 1.75]) and np.isnan(nu[1]).all() and np.allclose(nu[2], [0.5, 1]) and np.isnan(nu[3]).all())
U_, ok_ = sf.unit(np.array([[3, 4], [0, 0], [nan, 1]]))
S_ = sf.cosines(np.array([[1, 0], [0, 1], [0, 0]]), sf.unit(np.array([[1, 1], [0, 0], [nan, nan], [2, 0]])))
check('unit rows and cosines: length 1; a zero or NaN row has no direction, so its cosine is NaN',
      np.allclose(U_[0], [0.6, 0.8]) and ok_.tolist() == [True, False, False] and S_.shape == (3, 4) and S_.dtype == np.float32
      and np.allclose(S_[0], [1 / np.sqrt(2), nan, nan, 1], equal_nan=True) and np.allclose(S_[1], [1 / np.sqrt(2), nan, nan, 0], equal_nan=True) and np.isnan(S_[2]).all())

# a Split without its constructor: 9 formulas F0-F8 in the lineage groups 2 (F0, F1), 3 (F2, F3), 4 (F4, F5), the early-stopping group (F6) and the held-out set
# (F7, F8); 6 herbs, 3 indications; F5 is not fully dosed; herb 4 has a zero H1 vector, herb 5 has no H1; the block R has other vectors for every reference key,
# as the cross-fitted co-use has; the candidates of Task 2 are the herbs hv
Wd1 = np.zeros((9, 6))
for r, hs, ws in ((0, (0, 1), (.5, .5)), (1, (0, 2), (.6, .4)), (2, (1, 3), (.5, .5)), (3, (2, 3), (.3, .7)), (4, (0, 3), (.5, .5)), (5, (1, 2), (.5, .5)),
                  (6, (4,), (1,)), (7, (0, 1, 3), (.2, .3, .5)), (8, (5,), (1,))):
    Wd1[r, list(hs)] = ws
Qd1 = np.zeros((9, 3))
for r, es in enumerate(([0], [0, 1], [1], [0], [1], [0], [0], [2], [0])):
    Qd1[r, es] = 1
H1v = np.array([[1, 0], [0, 1], [1, 1], [2, 1], [0, 0], [9, 9]], np.float32)
H1h = np.array([1, 1, 1, 1, 1, 0], bool)
Rv = lambda k: np.array([[1, 2, 0, 1], [2, 1, 1, 0], [0, 1, 3, 1], [1, 1, 0, 2], [1, 0, 1, 1], [5, 5, 1, 0]], np.float32) * (1 + {2: 0, 3: 1, 4: 2, 'held': 3}[k])      # one column per candidate herb
Rh = np.array([1, 1, 1, 1, 0, 0], bool)


def fake_split(task, Wd=Wd1, Qd=Qd1, extra=None, hv=(0, 1, 2, 3)):
    x = object.__new__(sr_run.Split)
    x.task, x._match = task, {}
    W = sp.csr_matrix(Wd, dtype=np.float32)
    x.s = SimpleNamespace(fd=np.array([1, 1, 1, 1, 1, 0, 1, 1, 1], bool), herb=pd.DataFrame(dict(medCd=[f'M{i}' for i in range(6)])),
                          dis=pd.DataFrame(dict(disCd=['D0', 'D1', 'D2'])), V=np.arange(3))
    x.D = SimpleNamespace(W=W)
    x.c = SimpleNamespace(Q=sp.csr_matrix(Qd, dtype=np.float32), hv=np.array(hv), vocab=np.arange(3))
    all_ref = np.arange(6)
    x.refs = {2: np.array([2, 3, 4, 5]), 3: np.array([0, 1, 4, 5]), 4: np.array([0, 1, 2, 3]), sr_run.ES: all_ref, sr_run.CAL: all_ref, 'held': all_ref}
    x.targets = {2: np.array([0, 1]), 3: np.array([2, 3]), 4: np.array([4, 5]), sr_run.ES: np.array([6]), sr_run.CAL: np.array([6]), 'held': np.array([7, 8])}
    x.blocks = {k: dict(H1=(H1v, H1h), R=(Rv(k if k in (2, 3, 4) else 'held'), Rh), U=(np.full((6, 3), 0.5, np.float32), np.ones(6, bool)), **(extra or {}))
                for k in x.refs}
    x.cov, x.part, x.I, x.Ieq, x.comp = {}, {}, {}, {}, {}
    x.freq = np.zeros(len(x.c.hv) if task == 2 else 3, np.float32)
    for k, B in x.blocks.items():
        T = x.targets[k]
        if task == 1:
            x.part[k] = {b: sp.csr_matrix(sf.pool(W[T], V, h)) for b, (V, h) in B.items()}
            x.cov[k] = {b: sf.coverage(W[T], h) for b, (V, h) in B.items()}
            outside = np.ones(6, np.float32)
            outside[list(x.c.hv)] = 0
            x.comp[k] = sp.hstack([W[T][:, list(x.c.hv)], sp.csr_matrix(W[T] @ outside[:, None])], format='csr', dtype=np.float32)
        else:
            x.part[k] = {b: sp.csr_matrix(np.where(h[x.c.hv, None], V[x.c.hv], np.nan).astype(np.float32)) for b, (V, h) in B.items()}
            x.cov[k] = {b: h[x.c.hv].astype(np.float32) for b, (V, h) in B.items()}
            x.comp[k] = x.c.Q[T]
        x.I[k] = x.Ieq[k] = np.zeros((len(T), 3 if task == 1 else len(x.c.hv)), np.float32)
    return x


def slow_centroid(x, key, b, ind):
    """The centroid of an indication by loops over the key's fully dosed reference formulas that document it and have coverage > 0; None without one."""
    W, Q = x.D.W.toarray(), x.c.Q.toarray()
    if b == 'K':                                                    # the dose shares over the candidate herbs of every fully dosed reference that documents it
        rows = [W[F][x.c.hv] for F in x.refs[key] if x.s.fd[F] and Q[F, ind] > 0]
        return np.mean(rows, 0) if rows else None
    V, has = x.blocks[key][b]
    rows = [W[F] @ (V * has[:, None]) / (W[F] @ has) for F in x.refs[key] if x.s.fd[F] and Q[F, ind] > 0 and W[F] @ has > 0]
    return np.mean(rows, 0) if rows else None


def cos_(p, m):
    d = np.linalg.norm(p) * np.linalg.norm(m)
    return nan if not np.isfinite(d) or d == 0 else float(p @ m / d)


def slow_match(x, key, b, f, e):
    if b == 'K':
        return nan if (m := slow_centroid(x, key, b, e)) is None else cos_(x.D.W.toarray()[x.targets[key][f]][x.c.hv], m)
    V, has = x.blocks[key][b]
    if x.task == 1:
        W = x.D.W.toarray()[x.targets[key][f]]
        p = W @ (V * has[:, None]) / (W @ has) if W @ has > 0 else np.full(V.shape[1], nan)
        m = slow_centroid(x, key, b, e)
        return nan if m is None else cos_(p, m)
    cents = [slow_centroid(x, key, b, i) for i in np.flatnonzero(x.c.Q.toarray()[x.targets[key][f]])]
    cents = [m for m in cents if m is not None]
    h = x.c.hv[e]
    return nan if not cents or not has[h] else cos_(V[h], np.mean(cents, 0))


x1 = fake_split(1)
ok_vals = True
for key in (2, 3, 4, sr_run.ES, 'held'):
    n_t = len(x1.targets[key])
    ff, ee = np.repeat(np.arange(n_t), 3), np.tile(np.arange(3), n_t)
    for b in ('H1', 'R'):
        got = x1.match(key, b, ff, ee)
        ok_vals &= got.dtype == np.float32 and np.allclose(got, [slow_match(x1, key, b, f, e) for f, e in zip(ff, ee)], atol=1e-6, equal_nan=True)
check('T1 matching: cos(profile of F, centroid of e) equals an independent loop computation on the hand-made fixture, for every reference key and the blocks H1 and R', ok_vals)
p7 = np.array([.2, .3, .5]) @ H1v[[0, 1, 3]]                        # F7 = herbs 0, 1, 3: the dose-weighted profile
m0, m1 = (np.array([.5, .5]) + [1.0, .4] + [1.7, 1.0]) / 3, (np.array([1.0, .4]) + [1, 1] + [1.5, .5]) / 3     # indication 0: F0, F1, F3; indication 1: F1, F2, F4 (the undosed F5 is out)
g7 = x1.match('held', 'H1', np.array([0, 0]), np.array([0, 1]))
check('T1 matching: values worked by hand (F7 against the centroids of indications 0 and 1; the fully dosed references only)',
      np.allclose(g7, [cos_(p7, m0), cos_(p7, m1)], atol=1e-6) and np.allclose(x1.match(sr_run.ES, 'H1', np.array([0]), np.array([0]))[0], nan, equal_nan=True))
nanr = lambda key, f, e: x1.match(key, 'H1', np.array([f]), np.array([e]))[0]
check('T1 matching: NaN when the formula has no herb with the block (F8: only herb 5), when no reference formula gives the indication a centroid (indication 2), '
      'when the profile has no direction (F6: only the zero-vector herb 4); defined elsewhere',
      np.isnan(nanr('held', 1, 0)) and np.isnan(nanr('held', 0, 2)) and np.isnan(nanr(sr_run.ES, 0, 0)) and not np.isnan(nanr('held', 0, 0)) and not np.isnan(nanr(2, 0, 0)))
# cross-fitting: the references of a fitting row exclude its own group (so the row itself), the early-stopping, calibration and held-out rows use all fitting groups
Wb, Qb = Wd1.copy(), Qd1.copy()
Wb[0], Qb[0] = 0, [0, 1, 0]
Wb[0, [3, 4]] = .5                                                  # F0 of group 2: other herbs, another indication
x1b = fake_split(1, Wb, Qb)
side = lambda x, key: x.match_side(key, 'H1')[0][0]
check('T1 cross-fitting: changing a formula of group 2 leaves the centroids used by group 2\'s own rows unchanged and changes those of group 3, group 4 and the held-out rows '
      '(the early-stopping and calibration rows use the held-out references)',
      np.array_equal(side(x1, 2), side(x1b, 2)) and all(not np.array_equal(side(x1, k), side(x1b, k)) for k in (3, 4, 'held'))
      and side(x1, sr_run.ES) is side(x1, 'held') is side(x1, sr_run.CAL) and side(x1, 2) is not side(x1, 3))
check('T1 cross-fitting: each key reads its own vectors of the cross-fitted block R for the profile and the centroids (the rows of group 2 and of group 3 differ)',
      not np.allclose(x1.match(2, 'R', np.array([0, 1]), np.array([0, 0])), x1.match(3, 'R', np.array([0, 1]), np.array([0, 0]))))
# the composition K (user decision 11-25), Task 1: match:K = cos(the formula's dose shares over the candidate herbs, the centroid of the indication), the centroid =
# the unweighted mean of those dose shares over the fully dosed reference formulas that document the indication (no coverage condition; the share outside the
# candidate herbs is not in the vector)
ok_k = True
for key in (2, 3, 4, sr_run.ES, 'held'):
    n_t = len(x1.targets[key])
    ff, ee = np.repeat(np.arange(n_t), 3), np.tile(np.arange(3), n_t)
    got = x1.match(key, 'K', ff, ee)
    ok_k &= got.dtype == np.float32 and np.allclose(got, [slow_match(x1, key, 'K', f, e) for f, e in zip(ff, ee)], atol=1e-6, equal_nan=True)
check('T1 matching K: cos(dose shares of F over the candidate herbs, the centroid of e) equals an independent loop computation on the hand-made fixture, for every reference key', ok_k)
k0 = (np.array([.5, .5, 0, 0]) + [.6, 0, .4, 0] + [0, 0, .3, .7]) / 3                  # indication 0: F0, F1, F3 (the undosed F5 is no reference)
k1 = (np.array([.6, 0, .4, 0]) + [0, .5, 0, .5] + [.5, 0, 0, .5]) / 3                  # indication 1: F1, F2, F4
g7k = x1.match('held', 'K', np.array([0, 0]), np.array([0, 1]))
Wc = Wd1.copy()
Wc[7] = 0
Wc[7, [0, 1, 4]] = (.2, .3, .5)                                                          # F7 with half of its dose on herb 4, outside the candidate herbs
g7c = fake_split(1, Wc).match('held', 'K', np.array([0]), np.array([0]))
check('T1 matching K: values worked by hand (F7 against the means of F0, F1, F3 and of F1, F2, F4); a dose outside the candidate herbs is not in the vector, so it does not move the cosine',
      np.allclose(g7k, [cos_(np.array([.2, .3, 0, .5]), k0), cos_(np.array([.2, .3, 0, .5]), k1)], atol=1e-6) and np.isclose(g7c[0], cos_(np.array([.2, .3, 0, 0]), k0), atol=1e-6))
nank = lambda key, f, e: x1.match(key, 'K', np.array([f]), np.array([e]))[0]
check('T1 matching K: NaN when no reference formula documents the indication (2), when the formula\'s herbs are all outside the candidate herbs (F8, F6), defined elsewhere',
      np.isnan(nank('held', 0, 2)) and np.isnan(nank('held', 1, 0)) and np.isnan(nank(sr_run.ES, 0, 0)) and not np.isnan(nank('held', 0, 0)) and not np.isnan(nank(2, 0, 1)))
sideK = lambda x, key: x.match_side(key, 'K')[0][0]
check('T1 cross-fitting K: changing a formula of group 2 leaves the centroids of group 2\'s own rows unchanged and changes those of group 3, group 4 and the held-out rows '
      '(the early-stopping and calibration rows use the held-out references)',
      np.array_equal(sideK(x1, 2), sideK(x1b, 2)) and all(not np.array_equal(sideK(x1, k), sideK(x1b, k)) for k in (3, 4, 'held'))
      and sideK(x1, sr_run.ES) is sideK(x1, 'held') is sideK(x1, sr_run.CAL))
try:
    fake_split(2).match_side(2, 'K')
    refused = False
except AssertionError:
    refused = True
check('Task 2 has no composition matching column: match_side(K) is refused', refused)
# Task 2: v(h) against the mean of the centroids of the query's indications; hv = herbs 0, 4 (zero vector), 5 (no block), 1
x2 = fake_split(2, hv=(0, 4, 5, 1))
x2.targets['held'] = np.array([0, 7, 1, 8])                         # queries F0 {0}, F7 {2: no centroid}, F1 {0, 1}, F8 {0}
n2 = len(x2.targets['held'])
ff, ee = np.repeat(np.arange(n2), 4), np.tile(np.arange(4), n2)
got2 = x2.match('held', 'H1', ff, ee)
want2 = [slow_match(x2, 'held', 'H1', f, e) for f, e in zip(ff, ee)]
nu1 = (slow_centroid(x2, 'held', 'H1', 0) + slow_centroid(x2, 'held', 'H1', 1)) / 2
check('T2 matching: cos(herb vector, mean of the centroids of the query\'s indications) equals an independent loop computation (a query with two indications, one with the '
      'centroid of its only indication, one without any centroid)',
      np.allclose(got2, want2, atol=1e-6, equal_nan=True) and np.isclose(got2[2 * 4 + 3], cos_(H1v[1], nu1), atol=1e-6) and np.isclose(got2[3], cos_(H1v[1], slow_centroid(x2, 'held', 'H1', 0)), atol=1e-6))
check('T2 matching: NaN for a herb that lacks the block (herb 5), a herb with a zero vector (herb 4), a query none of whose indications has a centroid (F7: indication 2)',
      np.isnan(got2.reshape(n2, 4)[:, [1, 2]]).all() and np.isnan(got2.reshape(n2, 4)[1]).all() and not np.isnan(got2.reshape(n2, 4)[[0, 2, 3]][:, [0, 3]]).any())
x2b = fake_split(2, Wb, Qb, hv=(0, 4, 5, 1))
check('T2 cross-fitting: a formula of group 2 enters the query centroids of group 3, group 4 and the held-out rows, never those of group 2 itself',
      np.array_equal(side(x2, 2), side(x2b, 2)) and all(not np.array_equal(x2.match_side(k, 'H1')[1], x2b.match_side(k, 'H1')[1], equal_nan=True) for k in (3, 4, 'held'))
      and np.array_equal(x2.match_side(2, 'H1')[1], x2b.match_side(2, 'H1')[1], equal_nan=True))
# the columns of every model: match:<b> for the blocks of the model's groups (H: H1-H4, R: R, C: C1, C2; never U), after the coverage columns, as wide as the matrix;
# Task 1 (user decision 11-25) also match:K for a model with the composition, first of the matching columns
blk = {b: (np.arange(12, dtype=np.float32).reshape(6, 2) % 5 + 1, np.ones(6, bool)) for b in ('H2', 'H3', 'H4', 'C1', 'C2')}
for task in (1, 2):
    xm = fake_split(task, extra=blk)
    names_ok = width_ok = order_ok = True
    f_, e_ = (np.array([0, 0, 1]), np.array([0, 1, 2])) if task == 1 else (np.array([0, 1, 1]), np.array([0, 2, 3]))
    for name, prts in (sr_run.ALL if task == 1 else sr_run.MODELS).items():
        cols_ = sr_run.columns(xm, prts)
        mcols = [b[6:] for b in cols_.block if b.startswith('match:')]
        names_ok &= sorted(mcols) == sorted([b for g in 'HRC' for b in sr_run.SOURCES[g] if b in prts and b != 'U'] + (['K'] if task == 1 and 'K' in prts and sr_run.RAW not in prts else [])) and len(mcols) == len(set(mcols))
        X_ = xm.matrix('held', f_, e_, prts)
        width_ok &= X_.shape[1] == len(cols_)
        cov_at, mat_at = [i for i, b in enumerate(cols_.block) if b.startswith('cov:')], [i for i, b in enumerate(cols_.block) if b.startswith('match:')]
        order_ok &= not mat_at or (max(cov_at, default=-1) < min(mat_at) and mat_at == list(range(min(mat_at), max(mat_at) + 1))
                                   and np.allclose(X_.toarray()[:, mat_at], np.column_stack([xm.match('held', b, f_, e_) for b in mcols]), equal_nan=True))
    full = sr_run.columns(xm, sr_run.MODELS['B3+H+R+C'])
    check(f'model columns, Task {task}: every model has match:<b> for exactly the blocks of its groups (B3+H: H1-H4, B3+R: R, B3+C: C1 and C2, all combinations'
          + ('; the B2-based models and B2-equal likewise; match:K for the models with the composition' if task == 1 else '') + '; B1, B2' + ('' if task == 1 else ', B3') + ' none; never U); '
          'the column list is as wide as the matrix; the match columns follow the coverage columns and hold the Split.match values',
          names_ok and width_ok and order_ok and sorted(b for b in full.block if b.startswith('match:')) == sorted(f'match:{b}' for b in (('K',) if task == 1 else ()) + ('H1', 'H2', 'H3', 'H4', 'R', 'C1', 'C2'))
          and [b for b in sr_run.columns(xm, sr_run.MODELS['B3']).block if b.startswith('match:')] == (['match:K'] if task == 1 else [])
          and [b for b in sr_run.columns(xm, sr_run.MODELS['B3+R']).block if b.startswith('match:')] == (['match:K', 'match:R'] if task == 1 else ['match:R']))

# Task 1 columns (user decision 11-25): candidate-specific columns only. The list of every model written out independently of simple_run.columns: identity, frequency,
# the listed share, the coverage of each block of the model's groups, match:K (B3 models), the matching columns, then U's three raw columns (U has no matching column).
x1m = fake_split(1, extra=blk)
f1, e1 = np.array([0, 0, 1, 1]), np.array([0, 1, 2, 0])


def want_t1(name):
    base, groups = name.split('+')[0], name.split('+')[1:]
    blocks = [b for g in 'HRC' if g in groups for b in sr_run.SOURCES[g]]
    return (['identity', 'frequency'] + (['I'] if base in ('B2', 'B3') else ['Ieq'] if name == 'B2-equal' else []) + [f'cov:{b}' for b in blocks]
            + (['match:K'] if base == 'B3' or 'K' in groups else []) + [f'match:{b}' for b in blocks if b != 'U'] + ['U'] * 3 * ('U' in blocks))


raw_blocks = {'K', 'H1', 'H2', 'H3', 'H4', 'R', 'C1', 'C2'}
main1 = {n: p for n, p in sr_run.ALL.items() if sr_run.RAW not in p}                  # the ten models, the seven B2-based models, the fifteen B1-based ones and B2-equal
check('the Task 1 main models are the ten, the seven B2-based ones, the fifteen B1-based ones without I (DESIGN 6-3) and B2-equal (33): no raw-structure model among them',
      len(main1) == 33 and not set(main1) & set(sr_run.RAW_MODELS) and len(sr_run.ORDER) == 15 and all(n.startswith('B1+') and 'I' not in p for n, p in sr_run.ORDER.items()))
lists = {n: list(sr_run.columns(x1m, p).block) for n, p in main1.items()}
check('Task 1 columns: each of the ten models, the seven B2-based models, the fifteen B1-based ones (K = match:K without I) and B2-equal has exactly the written-out list (B3+H+R+C: identity, frequency, I, 8 cov, match:K, 7 match, 3 U = 22; '
      'H = cov:H1-H4 + match:H1-H4; R = cov:R, cov:U + match:R + the 3 U columns; C = cov:C1, cov:C2 + match:C1, match:C2; K = match:K)',
      all(lists[n] == want_t1(n) for n in main1) and len(lists['B3+H+R+C']) == 22 and lists['B3'] == ['identity', 'frequency', 'I', 'match:K']
      and lists['B1'] == ['identity', 'frequency'] and lists['B2-equal'] == ['identity', 'frequency', 'Ieq'] and lists['B1+K'] == ['identity', 'frequency', 'match:K']
      and lists['B1+K+C'] == ['identity', 'frequency', 'cov:C1', 'cov:C2', 'match:K', 'match:C1', 'match:C2'])
check('Task 1 columns: no formula-level raw column in a main model (no K herb column, no block profile of H1-H4, R, C1, C2; only U\'s three columns, which have no matching column), '
      'and every matrix is as wide as its list and holds those columns',
      all(not raw_blocks & set(l) for l in lists.values()) and all(xm_.shape[1] == len(lists[n]) for n, xm_ in ((n, x1m.matrix('held', f1, e1, p)) for n, p in main1.items()))
      and all(l.count('U') in (0, 3) for l in lists.values()))
check('Task 1 columns: every column of a main model but the coverage and U columns depends on the candidate; in the matrix the formula-level columns are only the coverage and U',
      all(np.array_equal(x1m.matrix('held', np.array([0, 0]), np.array([0, 1]), p).toarray()[0][[i for i, b in enumerate(lists[n]) if b.startswith('cov:') or b == 'U']],
                         x1m.matrix('held', np.array([0, 0]), np.array([0, 1]), p).toarray()[1][[i for i, b in enumerate(lists[n]) if b.startswith('cov:') or b == 'U']], equal_nan=True)
          for n, p in main1.items()))
# the raw-structure models are the columns of before 11-25: identity, frequency, I, coverage, matching, then K's herb dose shares and the outside share, the profile of every block
nh = len(x1m.c.hv)
old = lambda parts: (['identity', 'frequency', 'I'] + [f'cov:{b}' for b in parts[2:-1]] + [f'match:{b}' for b in parts[2:-1] if b in sf.MATCHED] + ['K'] * (nh + 1)
                     + [b for b in parts[2:-1] for _ in range(x1m.blocks['held'][b][0].shape[1])])
rawl = {n: list(sr_run.columns(x1m, p).block) for n, p in sr_run.RAW_MODELS.items()}
check('the raw-structure models B3-raw and B3+H+R+C-raw: the columns of before 11-25 (K\'s herb dose shares and the outside share, the profile of every block, no match:K), as wide as their matrix',
      sorted(sr_run.RAW_MODELS) == ['B3+H+R+C-raw', 'B3-raw'] and rawl['B3-raw'] == ['identity', 'frequency', 'I'] + ['K'] * (nh + 1)
      and rawl['B3+H+R+C-raw'] == old(sr_run.RAW_MODELS['B3+H+R+C-raw']) and 'match:K' not in rawl['B3+H+R+C-raw']
      and all(x1m.matrix('held', f1, e1, p).shape[1] == len(rawl[n]) for n, p in sr_run.RAW_MODELS.items()))
Mraw = x1m.matrix('held', f1, e1, sr_run.RAW_MODELS['B3+H+R+C-raw']).toarray()
P_, B_ = x1m.part['held'], ['H1', 'H2', 'H3', 'H4', 'R', 'U', 'C1', 'C2']
by_hand = np.column_stack([e1, x1m.freq[e1], x1m.I['held'][f1, e1]] + [x1m.cov['held'][b][f1] for b in B_] + [x1m.match('held', b, f1, e1) for b in B_ if b != 'U']
                          + [x1m.comp['held'][f1].toarray()] + [P_[b][f1].toarray() for b in B_])
check('the raw-structure model B3+H+R+C-raw: every value is the old column part by part (identity, frequency, listed share, coverage, matching, composition with the outside share, the profiles)',
      Mraw.shape == by_hand.shape and np.allclose(Mraw, by_hand, equal_nan=True, atol=1e-6))
# Task 2 is unchanged: identity, frequency, I, coverage, matching, then the query indications (K), the herb vectors of every block (the columns of before 11-25)
x2m = fake_split(2, extra=blk)
t2_ok = True
for name, prts in sr_run.MODELS.items():
    bl = [b for b in prts if b not in sr_run.LISTED and b != 'K']
    want = (['identity', 'frequency'] + (['I'] if 'I' in prts else []) + [f'cov:{b}' for b in bl] + [f'match:{b}' for b in bl if b in sf.MATCHED] + ['K'] * 3 * ('K' in prts)
            + [b for b in bl for _ in range(x2m.blocks['held'][b][0].shape[1] if b != 'R' else len(x2m.c.hv))])
    t2_ok &= list(sr_run.columns(x2m, prts).block) == want and 'match:K' not in want
check('Task 2 columns are unchanged: the query indications as K, the herb vector of every block, coverage and matching columns for the blocks of the groups, no match:K', t2_ok)

# sampled negatives of the fitting rows: keyed by (seed, formula) in both tasks (B14): the same seed gives the same rows, another
# seed other negatives and the same positives, and a formula's negatives do not depend on which other formulas are in the call
import task2_formula
rng = np.random.default_rng(7)
Ys = rng.random((8, 400)) < 0.02
fake = SimpleNamespace(Y=Ys, NNEG_A=100, SEED=11)
voc = np.arange(400)
a0, a0b, a1 = (outer_cv.fit_rows(fake, np.arange(8), voc, 'a', k) for k in (0, 0, 1))
sub = outer_cv.fit_rows(fake, np.array([3, 5]), voc, 'a', 0)
one = lambda r, i: np.sort(r[1][r[0] == i])
check('negatives T1: same seed same rows, another seed other negatives with the same positives',
      all(np.array_equal(u, v) for u, v in zip(a0, a0b)) and not np.array_equal(a0[1], a1[1])
      and all(np.array_equal(np.flatnonzero(Ys[i]), np.intersect1d(one(a0, i), np.flatnonzero(Ys[i]))) for i in range(8)))
check('negatives T1: a formula\'s sample does not depend on the other formulas of the call',
      all(np.array_equal(one(a0, i), one(sub, i)) for i in (3, 5)))
XH2 = sp.csr_matrix(rng.random((8, 400)) < 0.02, dtype=np.float32)
c2 = SimpleNamespace(s=SimpleNamespace(SEED=11), fit=np.arange(8), XH=XH2, hv=np.arange(400))
p0, p0b, p1 = (task2_formula.fit_pairs(c2, k) for k in (0, 0, 1))
check('negatives T2: fit_pairs uses its seed (same seed same rows, another seed other negatives, same positives)',
      all(np.array_equal(u, v) for u, v in zip(p0, p0b)) and not np.array_equal(p0[1], p1[1])
      and np.array_equal(np.sort(p0[1][np.isin(p0[1], XH2[0].indices) & (p0[0] == 0)]), np.sort(XH2[0].indices)))
check('negatives: no seed keeps the earlier key (the stored task 2 and outer CV results)',
      not np.array_equal(task2_formula.fit_pairs(c2)[1], p0[1]) and np.array_equal(task2_formula.fit_pairs(c2)[1], task2_formula.fit_pairs(c2, None)[1]))

# saved arrays: np.load-able, and the bytes depend on the arrays only (np.savez writes the clock time into the zip)
import time
with tempfile.TemporaryDirectory() as tmp:
    arrs = dict(top10=np.arange(20, dtype=np.int16).reshape(2, 10), scores=np.random.default_rng(0).random((3, 4)).astype(np.float32))
    sr_run.save_arrays(Path(tmp) / 'a.npz', arrs)
    time.sleep(2.1)
    sr_run.save_arrays(Path(tmp) / 'b.npz', arrs)
    z = np.load(Path(tmp) / 'a.npz')
    check('saved arrays: np.load reads them back and two saves at different times are byte-identical',
          sorted(z.files) == ['scores', 'top10'] and all(np.array_equal(z[k], v) and z[k].dtype == v.dtype for k, v in arrs.items())
          and (Path(tmp) / 'a.npz').read_bytes() == (Path(tmp) / 'b.npz').read_bytes())

# permutation generator
herbs = np.array([2, 5, 7, 8, 11])
p1, p1b, p2 = sf.permutation(herbs, 15, (1, 0, 1)), sf.permutation(herbs, 15, (1, 0, 1)), sf.permutation(herbs, 15, (1, 0, 2))
check('permutation: deterministic for a seed', np.array_equal(p1, p1b))
check('permutation: differs between seeds', not np.array_equal(p1, p2))
others = np.setdiff1d(np.arange(15), herbs)
check('permutation: herbs without the block fixed', np.array_equal(p1[others], others))
Vh = np.random.default_rng(0).random((15, 3))
check('permutation: multiset of vectors preserved', np.array_equal(np.sort(Vh[p1][herbs], 0), np.sort(Vh[herbs], 0))
      and sorted(map(tuple, Vh[p1])) == sorted(map(tuple, Vh)))
check('permutation: a bijection of the herbs', np.array_equal(np.sort(p1[herbs]), herbs))

# permutation p value
check('p value: ties count as at least the observed', np.isclose(sf.p_value([0.1, 0.5, 0.3], 0.3), 3 / 4))
check('p value: minimum 1 / (1 + n)', np.isclose(sf.p_value(np.zeros(19), 1.0), 1 / 20))

# log loss after Platt scaling (bits), and the Platt fit
check('log loss: p = 1/2 costs 1 bit', np.allclose(sf.log_loss_bits([0, 0], np.array([True, False]), (1, 0)), [1, 1]))
check('log loss: p = 3/4', np.allclose(sf.log_loss_bits([np.log(3)] * 2, np.array([True, False]), (1, 0)),
                                       [-np.log2(0.75), -np.log2(0.25)]))
check('log loss: slope and intercept applied', np.allclose(sf.log_loss_bits([1.0], np.array([True]), (2, -2)), [1]))
check('log loss per formula (2026-12-02): the sum over its candidates, two candidates at p = 1/2 cost 2 bits',
      np.allclose(sf.log_loss_bits(np.zeros((1, 2)), np.array([[True, False]]), (1, 0)).sum(1), [2]))

# inverse-probability weights of the sampled fitting rows (user decision 2026-12-02): positives 1, a sampled negative (N_cand - n+) / m, m the negatives sampled
w_ = sr_run.ipw_weights(np.array([1, 0, 0, 0, 0]), [3, 2], 10)
check('IPW weights: query 1 (1 positive, 2 of 9 negatives sampled) 1, 4.5, 4.5; query 2 (no positive, 2 of 10 sampled) 5, 5; each query\'s weights add up to the candidates',
      np.allclose(w_, [1, 4.5, 4.5, 5, 5]) and np.allclose(np.add.reduceat(w_, [0, 3]), [10, 10]))

# Label-AUC (DESIGN 7, 2026-12-02): per candidate, the AUC of the formulas' scores (ties half), over the candidates with both classes; macro and weighted by positives
S_ = np.array([[.9, .3, .2, .5], [.5, .3, .4, .5], [.5, .3, .6, .5], [.1, .3, .8, .5]])
P_ = np.array([[1, 0, 0, 1], [1, 0, 0, 1], [0, 0, 0, 1], [0, 0, 1, 1]], bool)
la_, lw_ = sf.label_auc(S_, P_, np.zeros(4, int), np.ones((1, 1)))
check('Label-AUC by hand: candidate 0 (positives .9, .5 against .5, .1: 3.5 of 4 pairs, the tie half) 0.875, candidate 2 1; candidate 1 (no positive) and 3 (no negative) '
      'are left out; macro (0.875 + 1) / 2, weighted by positives (2 x 0.875 + 1) / 3',
      np.allclose(la_, [0.9375]) and np.allclose(lw_, [2.75 / 3]))
check('Label-AUC: a candidate whose scores are equal for every formula has AUC 0.5 (B1)', np.allclose(sf.label_auc(np.tile([[.3, .1, .2, .4]], (4, 1)), P_, np.zeros(4, int), np.ones((1, 1)))[0], [0.5]))
lin_ = np.array([0, 0, 1, 2])
M_draw = np.array([[1, 1, 1], [2, 0, 1], [0, 3, 0]], float)                # lineage multiplicities: the identity, a draw, a draw with one lineage
dup = lambda r: np.repeat(np.arange(4), r[lin_].astype(int))             # the formulas repeated by their lineage's multiplicity
got_ = sf.label_auc(S_, P_, lin_, M_draw)
want_ = [sf.label_auc(S_[dup(r)], P_[dup(r)], np.zeros(len(dup(r)), int), np.ones((1, 1))) for r in M_draw]
check('Label-AUC under bootstrap weights = the Label-AUC of the formulas repeated by their lineage\'s multiplicity (a lineage drawn twice counts twice, '
      'one not drawn not at all; candidate 2 loses its only positive in the second draw and is left out; a draw of one lineage has no candidate with both classes: NaN)',
      np.allclose(got_[0][:2], [w[0][0] for w in want_[:2]]) and np.allclose(got_[1][:2], [w[1][0] for w in want_[:2]]) and np.isnan(got_[0][2]) and np.isnan(want_[2][0][0]))
for name, sc, yy in (('empty input', [], []), ('no positive', [0.1, 0.2], [False, False]), ('only positives', [0.1, 0.2], [True, True])):
    try:
        sf.platt(sc, yy)
        raised = False
    except AssertionError:
        raised = True
    check(f'Platt: {name} raises instead of returning a degenerate fit', raised)
rng = np.random.default_rng(1)
score = rng.normal(size=200_000)
a, b = sf.platt(score, rng.random(len(score)) < 1 / (1 + np.exp(-(1.5 * score - 2))))
check('Platt: recovers slope and intercept', abs(a - 1.5) < 0.03 and abs(b + 2) < 0.03)
# rare positives (rate ~0.002, like Task 1): the maximum-likelihood fit equals an independent optimiser's (Nelder-Mead)
score = rng.normal(size=20_000) * 0.7 - 1
yr = rng.random(len(score)) < 1 / (1 + np.exp(-(1.2 * score - 5)))
nll = lambda w: np.sum(np.logaddexp(0, w[0] * score + w[1]) - yr * (w[0] * score + w[1]))
nm = minimize(nll, [1.0, -5.0], method='Nelder-Mead', options=dict(xatol=1e-10, fatol=1e-12, maxiter=20_000)).x
ab = np.array(sf.platt(score, yr))
p_ = 1 / (1 + np.exp(-(ab[0] * score + ab[1])))
print(f'Platt on rare positives: {yr.sum()} positives; Newton {ab}, Nelder-Mead {nm}')
check('Platt: equals Nelder-Mead on rare positives', np.abs(ab - nm).max() < 1e-5 and nll(ab) <= nll(nm) + 1e-8)
check('Platt: gradient ~0 at the fit', np.abs([np.sum((p_ - yr) * score), np.sum(p_ - yr)]).max() < 1e-6)

# calibration-in-the-large (D20): the intercept with the logit as offset and slope 1
check('CITL: predicted probabilities that sum to the positives give 0 for any logit scale',
      all(np.isclose(sf.citl(sc * np.array([0.0, 0.0, 1.0, -1.0, 1.0, -1.0]), np.array([1, 0, 1, 0, 0, 1])), 0, atol=1e-9) for sc in (1, 3)))
check('CITL: known value (4 rows at logit 0, one positive: a = log(1/3))', np.isclose(sf.citl(np.zeros(4), np.array([1, 0, 0, 0])), np.log(1 / 3)))
rng = np.random.default_rng(4)
zc = rng.normal(size=100_000) * 2
yc = rng.random(len(zc)) < 1 / (1 + np.exp(-(0.5 * zc + 1)))                 # true slope 0.5, true intercept 1
nllc = lambda a: np.sum(np.logaddexp(0, zc + a[0]) - yc * (zc + a[0]))
a_nm = minimize(nllc, [0.0], method='Nelder-Mead', options=dict(xatol=1e-10, fatol=1e-12)).x[0]
slope_c, icpt_c = sf.platt(zc, yc)
check('CITL: equals an independent one-parameter optimiser and differs from the joint fit\'s intercept when the slope is not 1',
      abs(sf.citl(zc, yc) - a_nm) < 1e-6 and abs(slope_c - 0.5) < 0.03 and abs(icpt_c - 1) < 0.03 and abs(sf.citl(zc, yc) - icpt_c) > 0.2)
try:
    sf.citl([0.0, 1.0], [False, False])
    raised = False
except AssertionError:
    raised = True
check('CITL: no positive raises', raised)

# ranking measures
S = np.array([[3, 2, 1, 0], [1, 1, 1, 1], [0, 1, 2, 3.]])
Pm = np.array([[0, 1, 0, 1], [1, 0, 0, 0], [0, 0, 0, 0]], bool)
m = sf.rank_metrics(S, Pm, np.array([3, 1, 2]), np.array([3, 2, 1, 0]))
check('nDCG@10: binary gains over the ideal DCG of min(10, documented items), the documented non-candidate included',
      np.isclose(m['ndcg'][0], (1 / np.log2(3) + 1 / np.log2(5)) / (1 + 1 / np.log2(3) + 1 / np.log2(4))))
check('nDCG@10: ties in the fixed order (candidate 0 last)', np.isclose(m['ndcg'][1], 1 / np.log2(5)))
check('nDCG@10: 0, not NaN, when no documented item is a candidate; NaN only when nothing is documented',
      m['ndcg'][2] == 0 and np.isnan(sf.rank_metrics(S[:1], Pm[:1], np.array([0]), np.array([3, 2, 1, 0]))['ndcg'][0]))
check('Recall@10: over all documented items', np.allclose(m['recall'], [2 / 3, 1, 0]))
check('AUC: outer_cv.auc_rows (average ranks for ties)', np.isclose(m['auc'][0], 0.25) and np.isclose(m['auc'][1], 0.5)
      and np.isnan(m['auc'][2]))
S12 = np.tile(np.arange(12, 0, -1.), (1, 1))
check('Recall@10: only the top 10 count', np.isclose(sf.rank_metrics(S12, np.eye(12, dtype=bool)[[10]], np.array([1]),
                                                                    np.arange(12))['recall'][0], 0))
# @5 and @20 (DESIGN 7): 25 candidates scored 25..1, documented at positions 3, 7 and 15 (1-based), 4 documented items
S25, P25 = np.arange(25, 0, -1.)[None], np.isin(np.arange(25), [2, 6, 14])[None]
m = sf.rank_metrics(S25, P25, np.array([4]), np.arange(25), (5, 10, 20))
g = 1 / np.log2(np.array([3, 7, 15]) + 1)
ideal = np.cumsum(1 / np.log2(np.arange(2, 6)))
check('nDCG@5/@10/@20: hits within k over the ideal DCG of min(k, documented items) (4 documented, 3 of them candidates)',
      np.allclose([m['ndcg5'][0], m['ndcg'][0], m['ndcg20'][0]], [g[0] / ideal[3], g[:2].sum() / ideal[3], g.sum() / ideal[3]]))
m2 = sf.rank_metrics(S25, P25, np.array([2]), np.arange(25), (1, 3))
check('nDCG@k: the ideal is cut at k (2 documented, k = 1 and 3)',
      np.allclose([m2['ndcg1'][0], m2['ndcg3'][0]], [0, g[0] / (1 + 1 / np.log2(3))]))
check('Recall@5/@10/@20: hits within k over all documented items', np.allclose([m['recall5'][0], m['recall'][0], m['recall20'][0]],
                                                                               [1 / 4, 2 / 4, 3 / 4]))
Pall = np.array([[1, 1, 1, 1], [0, 0, 0, 0], [1, 0, 0, 0]], bool)
mm = sf.rank_metrics(np.array([[3, 2, 1, 0.]] * 3), Pall, np.array([4, 2, 1]), np.arange(4))
check('AUC: defined only with a positive and a negative candidate (the auc_defined rule); nDCG and Recall defined for every row',
      np.isnan(mm['auc'][:2]).all() and not np.isnan(mm['auc'][2]) and not np.isnan(mm['ndcg']).any() and not np.isnan(mm['recall']).any())
check('cutoffs: @10 keys unchanged by asking for 5 and 20',
      all(np.array_equal(m[k], sf.rank_metrics(S25, P25, np.array([4]), np.arange(25))[k], equal_nan=True) for k in ('ndcg', 'recall', 'auc')))

# lineage summary: the scheme of outer_cv.lineage_summary (mean in lineage and seed, mean over seeds, equal lineage weights,
# 2,000 bootstrap draws with seed 20261126)
rng = np.random.default_rng(2)
n = 600
d = pd.DataFrame(dict(formula=[f'F{i % 300}' for i in range(n)], lineage=[f'L{i % 300 // 3:03d}' for i in range(n)],
                      seed=np.repeat([0, 1], n // 2), auc_A=rng.random(n), ap_A=rng.random(n), hits_A=rng.integers(0, 3, n),
                      auc_unmatched_A=rng.random(n), hits_unmatched_A=rng.integers(0, 2, n), documented=3, reachable=3,
                      reachable_unmatched=2))
d.loc[::7, 'auc_A'] = np.nan
ref = outer_cv.lineage_summary(d, ['A'], [], {}, [0, 1])[0].iloc[0]
mine = sr.lineage(d.rename(columns={'auc_A': 'x'}), ['x']).iloc[0]
check('lineage summary equals outer_cv.lineage_summary (value and interval)',
      np.allclose([mine.value, mine.lo, mine.hi], [ref.auc, ref.auc_lo, ref.auc_hi]))

# the training rule (DESIGN 6-1, simple_run.train): early stopping with patience PATIENCE = 100 and the cap CAP = 10,000 as an upper bound; the metric of
# every round trained (binary log loss since 2026-12-02, lower is better) is recorded and the model is the first round of the best value; the booster
# predicts and saves the trees up to it
import lightgbm as lgb
rng = np.random.default_rng(3)
def rank_data(nq):
    Xs = rng.random((nq * 10, 4))
    return Xs, (Xs[:, 0] + 0.5 * rng.random(nq * 10) > 1.0).astype(int), np.full(nq, 10)
Xa, ya, ga = rank_data(60)
Xv, yv, gv = rank_data(30)
par = dict(objective='binary', metric='binary_logloss', deterministic=True, force_row_wise=True, num_threads=1, verbosity=-1, seed=1)
stops = []
for cap, pat in ((12, 100), (150, 5), (150, 100)):
    ds = lgb.Dataset(Xa, ya, params=par).construct()
    model, hist = sr_run.train(par, ds, lgb.Dataset(Xv, yv, reference=ds), cap=cap, patience=pat)
    best = int(np.argmin(hist)) + 1
    stops.append(len(hist) < cap)
    check(f'training rule (cap {cap}, patience {pat}): the training stops {pat} rounds after the first best round or at the cap, the history holds every round trained; '
          'best iteration = first minimum of the validation binary log loss; rounds_run = the rounds trained',
          len(hist) == min(best + pat, cap) == model.rounds_run and model.best_iteration == best == sr_run.best_round(hist) == sr_run.best_round(hist, stop=pat))
    k = (best + 1) // 2
    check(f'training rule (cap {cap}, patience {pat}): predict and save_model use the trees up to the best round, num_iteration gives an earlier round',
          model.num_trees() == best and np.array_equal(model.predict(Xv), model.predict(Xv, num_iteration=best))
          and lgb.Booster(model_str=model.model_to_string()).num_trees() == best
          and np.array_equal(model.predict(Xv, num_iteration=k), lgb.train(par, ds, num_boost_round=k).predict(Xv)))
check('training rule: runs that stopped before the cap and runs that ran into it both occur in these cases', any(stops) and not all(stops))
check('best_round: the first of equal values stays, a later round must be strictly better; smaller is better by default (every stopping measure since 2026-12-02), larger with higher',
      sr_run.best_round([.1, .3, .2, .3, .1], higher=True) == 2 and sr_run.best_round([.5, .3, .3, .1, .1]) == 4
      and sr_run.best_round([.2]) == 1 and sr_run.best_round([.4, .2, .2, .2]) == 2 and sr_run.best_round([.1, .3, .2]) == 1)
# the stop round and the chosen round on histories written by hand (patience 100, as the rule): a plateau, a second peak after the patience, a second peak inside it,
# a monotone rise to the cap, ties
def stop_of(h, stop=100):
    best = sr_run.best_round(h, stop=stop)
    return best, min(best + stop, len(h))                                   # the chosen round and the rounds the rule trains
plateau = [i / 50 for i in range(1, 51)] + [1.0] * 250                     # rises for 50 rounds, then nothing
late_out = [i / 50 for i in range(1, 51)] + [0.5] * 150 + [2.0] * 100      # the second peak starts 150 rounds after the first: after the patience
late_in = [i / 50 for i in range(1, 51)] + [0.5] * 90 + [2.0] * 160        # starts 91 rounds after the first: inside the patience
rise = [i / 1000 for i in range(1, 1001)]                                  # still rising at the cap
ties = [0.2, 0.5, 0.5, 0.5] + [0.1] * 300                                  # the first of equal values stays; equal values are no improvement
plateau, late_out, late_in, rise, ties = ([-v for v in h] for h in (plateau, late_out, late_in, rise, ties))     # as losses: lower is better
check('stop round and chosen round on hand histories: a plateau stops 100 rounds after its first round, a second peak after the patience is missed and one inside it is kept, '
      'a monotone rise runs into the cap and is kept at the cap, ties keep the first',
      stop_of(plateau) == (50, 150) and stop_of(late_out) == (50, 150) and stop_of(late_in) == (141, 241) and stop_of(rise) == (1000, 1000)
      and stop_of(ties) == (2, 102) and stop_of(plateau[:120]) == (50, 120) and sr_run.best_round(late_out, stop=100) == 50 and sr_run.best_round(late_out[:200]) == 50
      and sr_run.best_round(late_out) == 201 and (sr_run.PATIENCE, sr_run.STOP, sr_run.CAP, sr_run.OBJECTIVE) == (100, 50, 10_000, 'binary'))
cap0, pat0 = sr_run.CAP, sr_run.PATIENCE
sr_run.CAP, sr_run.PATIENCE = 60, 4                                              # the defaults are the module's constants, read when training starts
ds = lgb.Dataset(Xa, ya, params=par).construct()
model, hist = sr_run.train(par, ds, lgb.Dataset(Xv, yv, reference=ds))
sr_run.CAP, sr_run.PATIENCE = 12, pat0
ds = lgb.Dataset(Xa, ya, params=par).construct()
model2, hist2 = sr_run.train(par, ds, lgb.Dataset(Xv, yv, reference=ds))
sr_run.CAP, sr_run.PATIENCE = cap0, pat0
check('training rule: without arguments the training uses the module\'s PATIENCE and CAP (patience 4 stops 4 rounds after the best round, cap 12 stops the run)',
      len(hist) == sr_run.best_round(hist) + 4 < 60 and model.rounds_run == len(hist) and len(hist2) == model2.rounds_run == 12)
# a toy where the signal needs many trees, rows of each query listing the positives first (as the sampled fitting rows do): the early-stopping rows
# are handed over in the fixed tie order (simple_run.tie_sorted); the binary log loss is a mean over rows, so the order of the rows changes nothing
# (it did change LambdaRank's validation nDCG of tied rounds, the reason for the fixed order)
def toy(nq, n=30):
    Xs = rng.random((nq * n, 6))
    z = np.sin(6 * Xs[:, 0]) + np.cos(5 * Xs[:, 1]) * Xs[:, 2] + 0.3 * rng.standard_normal(len(Xs))
    y = np.zeros(len(Xs), int)
    q = np.repeat(np.arange(nq), n)
    for i in range(nq):
        y[i * n + np.argsort(-z[i * n:(i + 1) * n])[:3]] = 1
    o = np.lexsort((-y, q))                                              # positives first in each query
    return Xs[o], y[o], q[o]
Xa, ya, qa = toy(300)
Xv, yv, qv = toy(150)
tie = rng.permutation(30)
cand = np.tile(np.arange(30), 150)[np.lexsort((-yv, qv))]              # a candidate index per validation row
par = dict(objective='binary', metric='binary_logloss', deterministic=True, force_row_wise=True, num_threads=1, verbosity=-1, seed=1)
ds = lgb.Dataset(Xa, ya, params=par).construct()
leak, hl = sr_run.train(par, ds, lgb.Dataset(Xv, yv, reference=ds), cap=300)
fq, fe = sr_run.tie_sorted(qv, cand, tie)
o = np.lexsort((tie[cand], qv))
fixed, hf = sr_run.train(par, ds, lgb.Dataset(Xv[o], yv[o], reference=ds), cap=300)
check('tie_sorted: queries in order, candidates of a query in the fixed tie order', np.array_equal(fq, qv[o])
      and np.array_equal(fe, cand[o]) and all((np.diff(tie[fe[fq == i]]) > 0).all() for i in range(150)))
check('training rule, rows in the fixed tie order: a best round beyond the first on a signal that needs many trees '
      f'(chosen {fixed.best_iteration}); the validation binary log loss and the chosen round are those of the positives-first order',
      fixed.best_iteration > 20 and fixed.best_iteration == leak.best_iteration and np.allclose(hl, hf, rtol=0, atol=1e-12))
par = dict(par, objective='regression', metric='l2')
ds = lgb.Dataset(Xa, Xa[:, 0] + rng.random(len(Xa)), params=par).construct()
model, hist = sr_run.train(par, ds, lgb.Dataset(Xv, Xv[:, 0] + rng.random(len(Xv)), reference=ds), cap=300, higher=False, patience=10)
check('training rule (dose, L2): stopped 10 rounds after the best round, best iteration = first minimum of the validation L2, the booster predicts at it',
      model.best_iteration == int(np.argmin(hist)) + 1 == sr_run.best_round(hist, higher=False) < 290 and len(hist) == model.rounds_run == model.best_iteration + 10 < 300
      and model.num_trees() == model.best_iteration and np.array_equal(model.predict(Xv), model.predict(Xv, num_iteration=model.best_iteration)))

# provenance stamp: see test_provenance.py; the environment check (provenance.check_env, P07) follows
for var, val in (('OUTER_CV_NNEG', '5'), ('TASK2_NNEG', '5'), ('KTKP_TABLES', '/x'), ('KTKP_SPLIT', 'family')):
    os.environ[var] = val
    try:
        pv.check_env()
        ok = False
    except RuntimeError as e:
        ok = var in str(e)
    del os.environ[var]
    check(f'environment: {var} set stops the run (P07)', ok)
os.environ.update(KTKP_SPLIT='lineage', STEP3_THREADS='3')
try:
    pv.check_env()
    ok = True
except RuntimeError:
    ok = False
del os.environ['KTKP_SPLIT'], os.environ['STEP3_THREADS']
check('environment: KTKP_SPLIT=lineage and the thread variables are allowed', ok)
# the model stage refuses the variables too: simple_run.load (every Split) and the command line before any work
os.environ['TASK2_NNEG'] = '5'
try:
    sr_run.load('_step3')
    ok = False
except RuntimeError as e:
    ok = 'TASK2_NNEG' in str(e)
del os.environ['TASK2_NNEG']
check('environment: simple_run.load refuses a variable that changes the fits', ok)
r = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / 'simple_run.py'), '--task', '1', '--fold', '0', '--smoke'],
                   capture_output=True, text=True, env=dict(os.environ, OUTER_CV_NNEG='5'))
check('environment: simple_run.py OUTER_CV_NNEG=5 exits with an error before any work (P07)',
      r.returncode != 0 and 'OUTER_CV_NNEG' in r.stderr and 'Traceback' in r.stderr and 'simple_t1' not in r.stdout)

# early stopping on LightGBM's binary log loss over every candidate of the early-stopping queries, unweighted, while the fitting rows carry the
# inverse-probability weights (user decision 2026-12-02); best iteration = first minimum of the recorded measure
Xa, ya, ga = rank_data(60)
Xv, yv, gv = rank_data(30)
wa = sr_run.ipw_weights(ya, ga, 25)                                       # as if each query's 10 rows were sampled from 25 candidates
ll_ = lambda p, y, w=None: float(np.average(-(y * np.log(p) + (1 - y) * np.log(1 - p)), weights=w))     # nats per row
par = dict(objective='binary', metric='binary_logloss', deterministic=True, force_row_wise=True, num_threads=1, verbosity=-1, seed=1)
ds = lgb.Dataset(Xa, ya, weight=wa, params=par).construct()
model, hist = sr_run.train(par, ds, lgb.Dataset(Xv, yv, reference=ds), cap=300, patience=8)
best = int(np.argmin(hist)) + 1
check('training rule on the binary log loss: best iteration = first minimum of the recorded validation log loss, the run stops 8 rounds after it, '
      'the model predicts at the best round, and the recorded value is the unweighted mean log loss (nats per row) of the best round\'s probabilities',
      model.best_iteration == best and len(hist) == model.rounds_run == best + 8 < 300 and model.num_trees() == best
      and np.isclose(ll_(model.predict(Xv), yv), hist[best - 1], rtol=1e-9) and np.isclose(ll_(model.predict(Xv, num_iteration=3), yv), hist[2], rtol=1e-9))
# LightGBM's own early stopping on the same data: the training rule's model (patience 100, simple_run.train) and the round patience 50 would have chosen (derived
# from the recorded history, no second fit) are the best_iteration of lgb.early_stopping(100) and lgb.early_stopping(50); the history of a stopped run is the
# first part of the cap-long run's (training is deterministic) and patience 50 stops no later than patience 100, so the history determines both rounds
M_, D_ = 20, 6
def slow(seed, nq_fit=150, nq_val=60):
    """Queries whose signal needs many shallow trees (lr 0.03, 4 leaves), so the validation log loss keeps finding new minima after plateaus."""
    r = np.random.default_rng(seed)
    def make(nq):
        X = r.random((nq, M_, D_))
        z = np.sin(6 * X[:, :, 0]) + np.cos(5 * X[:, :, 1]) * X[:, :, 2] + 0.5 * r.standard_normal((nq, M_))
        return X, z >= np.sort(z, axis=1)[:, [-2]]
    return make(nq_fit), make(nq_val)
slow_par = dict(objective='binary', metric='binary_logloss', deterministic=True, force_row_wise=True, num_threads=1, verbosity=-1, seed=1,
                num_leaves=4, learning_rate=0.03)
def lgb_run(seed, cap, callbacks, par=None):
    """lgb.train on the data of slow(seed) with the given callbacks (record_evaluation added): the booster and the history of its validation set."""
    (Xt_, Pt_), (Xv_, Pv_) = slow(seed)
    par = par or slow_par
    ds = lgb.Dataset(Xt_.reshape(-1, D_), Pt_.ravel().astype(int), params=par).construct()
    vs = lgb.Dataset(Xv_.reshape(-1, D_), Pv_.ravel().astype(int), reference=ds)
    hist = {}
    booster = lgb.train(par, ds, num_boost_round=cap, valid_sets=[vs], valid_names=['es'], callbacks=[*callbacks, lgb.record_evaluation(hist)])
    return booster, next(iter(hist['es'].values())), ds, vs
same, prefix, k50s, derived, reached, differs, bounded = [], [], [], [], [], [], []
for seed, cap in ((2, 600), (1, 600), (2, 40), (4, 600), (12, 600), (3, 120)):
    (Xt_, Pt_), (Xv_, Pv_) = slow(seed)
    ds = lgb.Dataset(Xt_.reshape(-1, D_), Pt_.ravel().astype(int), params=slow_par).construct()
    mine, hist = sr_run.train(slow_par, ds, lgb.Dataset(Xv_.reshape(-1, D_), Pv_.ravel().astype(int), reference=ds), cap=cap)
    own100, h100, _, _ = lgb_run(seed, cap, [lgb.early_stopping(100, verbose=False)])
    own50, _, _, _ = lgb_run(seed, cap, [lgb.early_stopping(50, verbose=False)])
    _, full, _, _ = lgb_run(seed, cap, [])                                              # no stopping: every round up to the cap
    k50 = sr_run.best_round(hist, stop=50)
    same.append(mine.best_iteration == own100.best_iteration and hist == h100 and mine.rounds_run == len(hist))
    prefix.append(hist == full[:len(hist)])
    derived.append(k50 == sr_run.best_round(full, stop=50) == own50.best_iteration)
    bounded.append(k50 <= mine.best_iteration)
    reached.append(len(hist) < cap)
    differs.append(k50 != mine.best_iteration)
check('training rule: the model\'s round, the history and the rounds trained equal those of LightGBM\'s own early_stopping(100) on the same data (patience reached or not)',
      all(same) and any(reached) and not all(reached))
check('the history of a stopped run is the first part of the cap-long run\'s history (deterministic training); patience 50 is derived from either history '
      'and equals the best_iteration of LightGBM\'s early_stopping(50), and is never later than the model\'s round',
      all(prefix) and all(derived) and all(bounded) and any(differs) and not all(differs))
# a patience of 5 on the same data and the first-best-round rule against a callback that keeps the last of equal values
for seed, cap in ((4, 600), (3, 120)):
    (Xt_, Pt_), (Xv_, Pv_) = slow(seed)
    ds = lgb.Dataset(Xt_.reshape(-1, D_), Pt_.ravel().astype(int), params=slow_par).construct()
    mine, hist = sr_run.train(slow_par, ds, lgb.Dataset(Xv_.reshape(-1, D_), Pv_.ravel().astype(int), reference=ds), cap=cap, patience=5)
    own, _, _, _ = lgb_run(seed, cap, [lgb.early_stopping(5, verbose=False)])
    check(f'training rule, patience 5 (seed {seed}, cap {cap}): the best iteration equals LightGBM\'s early_stopping(5)', mine.best_iteration == own.best_iteration == sr_run.best_round(hist, stop=5))
# the cap of 10,000 (user decision 2026-11-27) changes no model that stops before round 1,000: the same rounds, history and predictions as under the earlier cap 1,000
(Xt_, Pt_), (Xv_, Pv_) = slow(2)
dsa = lgb.Dataset(Xt_.reshape(-1, D_), Pt_.ravel().astype(int), params=slow_par).construct()
m_old, h_old = sr_run.train(slow_par, dsa, lgb.Dataset(Xv_.reshape(-1, D_), Pv_.ravel().astype(int), reference=dsa), cap=1000)
dsb = lgb.Dataset(Xt_.reshape(-1, D_), Pt_.ravel().astype(int), params=slow_par).construct()
m_new, h_new = sr_run.train(slow_par, dsb, lgb.Dataset(Xv_.reshape(-1, D_), Pv_.ravel().astype(int), reference=dsb))
own_old, h_own, _, _ = lgb_run(2, 1000, [lgb.early_stopping(100, verbose=False)])
check('cap 10,000: a fit that stops before round 1,000 is the fit it was under the cap 1,000 (same chosen round, rounds trained, history and predictions; the default cap is the new constant) '
      'and LightGBM\'s own early_stopping(100) keeps its round',
      sr_run.CAP == 10_000 and len(h_new) == m_new.rounds_run < 1000 and m_new.best_iteration == m_old.best_iteration == own_old.best_iteration and h_new == h_old == h_own
      and m_new.rounds_run == m_old.rounds_run and np.array_equal(m_new.predict(Xv_.reshape(-1, D_)), m_old.predict(Xv_.reshape(-1, D_))))
# every fit that stops by validation takes its cap from the module's constant: no call of train() in simple_run.py passes a cap, and the numbers 1,000 and 10,000 occur only
# in the constants CAP (with PATIENCE), CURVE_AT and ROUNDS (the fixed-round refits)
import ast
tree = ast.parse((Path(__file__).resolve().parent / 'simple_run.py').read_text(encoding='utf-8'))
calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, 'id', None) == 'train']
consts = {n.lineno for n in ast.walk(tree) if isinstance(n, ast.Constant) and n.value in (1000, 10000) and not isinstance(n.value, bool)}
allowed = {n.lineno for t in tree.body if isinstance(t, ast.Assign) and {getattr(g, 'id', None) for q in t.targets for g in ast.walk(q)} & {'CAP', 'CURVE_AT', 'ROUNDS'}
           for n in ast.walk(t) if hasattr(n, 'lineno')}
check('cap 10,000: every stopping fit of simple_run.py (the ranking fits, tuning, permutations, the dose regression, all through train) takes the cap from CAP: no call of train passes cap=, '
      'and the numbers 1,000 and 10,000 occur only in the constants CAP, CURVE_AT and ROUNDS',
      len(calls) == 2 and not any(k.arg == 'cap' for c in calls for k in c.keywords) and consts and consts <= allowed)
par_l2 = dict(slow_par, objective='regression', metric='l2')
r_ = np.random.default_rng(8)
Xr = r_.random((400, D_))
yr_ = np.sin(6 * Xr[:, 0]) + Xr[:, 1] * Xr[:, 2] + 0.7 * r_.standard_normal(400)
dsr = lgb.Dataset(Xr[:250], yr_[:250], params=par_l2).construct()
mine, hist = sr_run.train(par_l2, dsr, lgb.Dataset(Xr[250:], yr_[250:], reference=dsr), cap=300, higher=False, patience=50)
dsr2 = lgb.Dataset(Xr[:250], yr_[:250], params=par_l2).construct()
own = lgb.train(par_l2, dsr2, num_boost_round=300, valid_sets=[lgb.Dataset(Xr[250:], yr_[250:], reference=dsr2)], valid_names=['es'],
                callbacks=[lgb.early_stopping(50, verbose=False)])
check('training rule, dose regression (L2, smaller is better), patience 50: the round and the rounds trained equal LightGBM\'s early_stopping(50)',
      mine.best_iteration == own.best_iteration == sr_run.best_round(hist, higher=False, stop=50) and own.best_iteration + 50 < 300 and len(hist) == mine.rounds_run == own.best_iteration + 50)

# patience50 (the fit's sensitivity): a Split without data (the rows of 60 calibration and 50 held-out queries of 20 candidates), a booster
# trained to the cap, then the measures at the patience round against an independent evaluation of a booster trained for that many rounds
(Xt_, Pt_), (Xe_, Pe_) = slow(4)                                       # patience 50 stops this one earlier than patience 100
(Xc_, Pc_), (Xh_, Ph_) = slow(30, 60, 50)
class Fake(sr_run.Split):
    def __init__(self):
        self.task, self.ncand, self.tie = 1, M_, np.random.default_rng(5).permutation(M_)
        self.Xall, self.Pall = np.concatenate([Xc_, Xh_]), np.concatenate([Pc_, Ph_])
        self.targets = {sr_run.CAL: np.arange(len(Xc_)), 'held': np.arange(len(Xc_), len(Xc_) + len(Xh_))}
        self.held = self.targets['held']
        self.documented = self.Pall[self.held].sum(1) + 1
        self.labels = lambda F: self.Pall[F]

    def matrix(self, key, f, e, parts):
        return self.Xall[self.targets[key][f], e]
ds = lgb.Dataset(Xt_.reshape(-1, D_), Pt_.ravel().astype(int), params=slow_par).construct()
fk = Fake()
fk.model, fk.es_history = sr_run.train(slow_par, ds, lgb.Dataset(Xe_.reshape(-1, D_), Pe_.ravel().astype(int), reference=ds), cap=600)
a50, i50 = sr_run.patience50(fk, ())
k = i50['rounds_patience50']
direct = lgb.train(slow_par, lgb.Dataset(Xt_.reshape(-1, D_), Pt_.ravel().astype(int), params=slow_par).construct(), num_boost_round=k)
score = lambda X: direct.predict(X.reshape(-1, D_), raw_score=True).reshape(len(X), M_).astype(np.float32)
Sh, ab = score(Xh_), sf.platt(score(Xc_).ravel(), Pc_.ravel())
want = sf.rank_metrics(Sh, Ph_, fk.documented, fk.tie, (5, sf.TOP, 20))
want['logloss'] = sf.log_loss_bits(Sh, Ph_, ab).sum(1)                    # bits per formula (2026-12-02)
m_main = fk.evaluate(fk.scores(fk.model, 'held', ()), sf.platt(fk.scores(fk.model, sr_run.CAL, ()).ravel(), Pc_.ravel()))[0]
check('patience50: the round is the patience rule\'s on the recorded history and differs from the best round',
      k == sr_run.best_round(fk.es_history, stop=sr_run.STOP) < fk.model.best_iteration and sr_run.STOP == 50)
check('patience50: every measure of the held-out formulas (nDCG, Recall at 5, 10, 20, AUC, log loss) equals an independent evaluation of a '
      'booster trained for k rounds, Platt refitted on its calibration-group scores; the booster itself keeps its best round',
      all(np.allclose(a50[f'p50_m_{q}'], want[q], atol=1e-12, equal_nan=True) for q in sr_run.MEASURES + sr_run.CUTS)
      and np.allclose(i50['platt_patience50'], ab) and fk.model.best_iteration != k and not np.allclose(m_main['ndcg'], want['ndcg'])
      and np.array_equal(a50['p50_top10'], np.lexsort((np.broadcast_to(fk.tie, Sh.shape), -Sh), axis=1)[:, :sf.TOP].astype(np.int16)))
check('patience50: the calibration check and the per-positive outputs are those of evaluate() at that round, nothing else is recomputed',
      np.allclose(fk.evaluate(Sh, i50['platt_patience50'])[3]['slope'], i50['calibration_check_patience50']['slope'], atol=1e-6)
      and set(a50) == {f'p50_m_{q}' for q in sr_run.MEASURES + sr_run.CUTS} | {'p50_p_hit', 'p50_p_aucpos', 'p50_p_rank', 'p50_top10'}
      and set(i50) == {'rounds_patience50', 'platt_patience50', 'calibration_check_patience50', 'patience50_seconds'})
bi_ = fk.model.best_iteration
fk.model.best_iteration = k - 1
try:
    sr_run.patience50(fk, ())
    ok = False
except AssertionError:
    ok = True
fk.model.best_iteration = bi_
check('patience50: a patience-50 round later than the model\'s round (impossible while the training rule\'s patience is larger) stops the fit instead of scoring it', ok)
check('nDCG from hits: ideal over min(k, documented items), the documented non-candidates included',
      np.allclose(sf.ndcg_from_hits(np.array([[1, 0, 1], [0, 0, 0]], bool), np.array([3, 2])),
                  [(1 + 1 / np.log2(4)) / (1 + 1 / np.log2(3) + 1 / np.log2(4)), 0]))
check('permutation statistic: I is B2 against B1, H, R, C are the group added to B3 against B3',
      sr_run.perm_model('I') == ('B2', 'B1') and sr_run.perm_model('H') == ('B3+H', 'B3') and sr_run.perm_model('C') == ('B3+C', 'B3'))

# Task 2 dose measures (C24), by hand. z = log of the predicted shares, so the softmax gives them back; w = documented shares.
dm = sr_run.dose_measures
rho = lambda z, w: dm(np.log(z), np.array(w))
o, r = rho([.5, .3, .2], [.2, .3, .5])             # overlap: min .2+.3+.2 = .7 over max .5+.3+.5 = 1.3; the ranks are exactly reversed
check('dose measures: three herbs, predicted shares .5/.3/.2 against documented .2/.3/.5: overlap 0.7/1.3, Spearman -1',
      np.isclose(o, 0.7 / 1.3) and np.isclose(r, -1.0))
o, r = rho([.5, .3, .2], [.5, .3, .2])
check('dose measures: predicted = documented: overlap 1, Spearman 1', np.isclose(o, 1) and np.isclose(r, 1))
o, r = rho([.5, .3, .2], [.4, .4, .2])             # ties in the documented shares: ranks 2.5, 2.5, 1 against 3, 2, 1: rho = 1.5 / sqrt(2 x 1.5)
check('dose measures: tied documented shares use mid-ranks (Spearman 1.5 / sqrt(3)); overlap (.4+.3+.2) / (.5+.4+.2)',
      np.isclose(r, 1.5 / np.sqrt(3)) and np.isclose(o, 0.9 / 1.1))
o, r = rho([.7, .3], [.4, .6])
check('dose measures: two herbs: overlap (.4+.3) / (.7+.6), Spearman is NaN (needs >= 3 dosed candidate herbs)', np.isclose(o, 0.7 / 1.3) and np.isnan(r))
o, r = rho([.5, .3, .2], [1 / 3] * 3)
check('dose measures: three herbs with all documented shares equal: Spearman NaN, overlap (1/3+.3+.2) / (.5+1/3+1/3)',
      np.isnan(r) and np.isclose(o, (1 / 3 + .3 + .2) / (.5 + 1 / 3 + 1 / 3)))
o, r = dm(np.array([1000., 999., 998.]), np.array([.6, .3, .1]))
p3 = np.exp(np.array([0., -1, -2])) / np.exp(np.array([0., -1, -2])).sum()
check('dose measures: the softmax is shift-invariant (no overflow at large z): the predicted shares are e^0, e^-1, e^-2 normalised',
      np.isclose(o, np.minimum(p3, [.6, .3, .1]).sum() / np.maximum(p3, [.6, .3, .1]).sum()) and np.isclose(r, 1.0))

# output root: KTKP_RESULTS moves every output path of the model, report, SHAP and summary stages (and step3_models' log folder); unset is results/
probe = ("import os, sys, types, simple_run as sr, simple_shap as ss, simple_summary as sm\n"
         "sys.modules['step3_models'] = types.ModuleType('step3_models')       # the real module loads the whole study\n"
         "sr.load('simple_t1/_report_log')\n"
         "print(sr.out_dir(1), sr.out_dir(2, 'name'), ss.OUT, sm.ROOT, os.path.normpath(f'{sr.HERE}/results/' + os.environ['STEP3_OUT']), sep='\\n')")
here_ = Path(__file__).resolve().parent
env_ = {k: v for k, v in os.environ.items() if k != 'KTKP_RESULTS'}
with tempfile.TemporaryDirectory() as root_:
    moved = subprocess.run([sys.executable, '-c', probe], cwd=here_, env=dict(env_, KTKP_RESULTS=root_), capture_output=True, text=True).stdout.split('\n')
    plain = subprocess.run([sys.executable, '-c', probe], cwd=here_, env=env_, capture_output=True, text=True).stdout.split('\n')
    root_ = str(Path(root_).resolve())
    check('output root: KTKP_RESULTS moves simple_t<T>, the match-rule runs, simple_shap, simple_report.md and step3_models\' log folder; unset it is results/',
          moved[:5] == [f'{root_}/simple_t1', f'{root_}/simple_t2_name', f'{root_}/simple_shap', root_, f'{root_}/simple_t1/_report_log']
          and plain[:5] == [f'{here_}/results/simple_t1', f'{here_}/results/simple_t2_name', f'{here_}/results/simple_shap', f'{here_}/results',
                            f'{here_}/results/simple_t1/_report_log'])

# tuning (DESIGN 6-1): the grid, the selection rule and its tie order, the table and the reader every fit calls
from itertools import product
import json
check('tuning grid: the 8 configurations feature_fraction {1.0, 0.3} x min_data_in_leaf {20, 2000} x lambda_l2 {0, 10}, the library default first; a smoke '
      'run tunes the default and the configuration that changes all three; the module\'s stage lists the same',
      sr_run.TUNE_GRID == tuple(product((1.0, 0.3), (20, 2000), (0.0, 10.0))) and sr_run.TUNE_GRID[0] == (1.0, 20, 0.0)
      and sr_run.config_of(0) == sr_run.DEFAULT == dict(feature_fraction=1.0, min_data_in_leaf=20, lambda_l2=0.0)
      and sr_run.grid_indices(False) == tuple(range(8)) and sr_run.grid_indices(True) == sr_run.TUNE_SMOKE == (0, 7)
      and all(a != b for a, b in zip(sr_run.TUNE_GRID[0], sr_run.TUNE_GRID[7])))
Xa, ya, ga = rank_data(60)
par = dict(objective='binary', metric='binary_logloss', deterministic=True, force_row_wise=True, num_threads=1, verbosity=-1, seed=1)
m0 = lgb.train(par, lgb.Dataset(Xa, ya, params=par), num_boost_round=5)
m1 = lgb.train(dict(par, **sr_run.DEFAULT), lgb.Dataset(Xa, ya, params=dict(par, **sr_run.DEFAULT)), num_boost_round=5)
m2 = lgb.train(dict(par, **sr_run.config_of(7)), lgb.Dataset(Xa, ya, params=dict(par, **sr_run.config_of(7))), num_boost_round=5)
check('tuning: the default configuration trains the very model the library defaults train (its three values are LightGBM\'s own defaults); '
      'the configuration that changes all three trains another',
      m0.model_to_string() == m1.model_to_string() and m1.model_to_string() != m2.model_to_string()
      and '[feature_fraction: 0.3]' in m2.model_to_string() and '[min_data_in_leaf: 2000]' in m2.model_to_string() and '[lambda_l2: 10]' in m2.model_to_string())
# selection: ranking = lowest stopping value (binary log loss, 2026-12-02) at the configuration's best round; a tie goes to the earlier configuration of the fixed order
hist = {0: [.90, .80, .80], 1: [.90, .70, .75], 2: [.90, .80, .70], 3: [.90, .80, .75]}      # best values .80 (round 2), .70 (2), .70 (3), .75 (3)
rows = sr_run.tuning_rows(1, 'B3', 'ranking', hist)
r_ = pd.DataFrame(rows)
check('tuning selection (ranking): the lowest value at the best round wins, the earlier configuration when two tie, exactly one chosen row; '
      'the best round is the first one that reaches the configuration\'s best value; at_cap = the best round is the last round',
      r_.chosen.tolist() == [False, True, False, False] and r_.best_round.tolist() == [2, 2, 3, 3] and np.allclose(r_.stopping_value, [.8, .7, .7, .75])
      and r_.at_cap.tolist() == [False, False, True, True] and r_.config.tolist() == [0, 1, 2, 3]
      and list(r_.columns) == ['task', 'model', 'part', 'config', 'feature_fraction', 'min_data_in_leaf', 'lambda_l2', 'best_round', 'stopping_value', 'chosen', 'at_cap']
      and r_.feature_fraction.tolist() == [1.0, 1.0, 1.0, 1.0] and r_.min_data_in_leaf.tolist() == [20, 20, 2000, 2000] and r_.lambda_l2.tolist() == [0.0, 10.0, 0.0, 10.0])
rows = pd.DataFrame(sr_run.tuning_rows(1, 'B3', 'ranking', {k: v for k, v in hist.items() if k != 1}))
check('tuning selection: ties are broken by the fixed order, not by the order of the entries or by the later configuration (configurations 2 and 3 tie at '
      '.70; with 1 absent the later of equal values never wins over the earlier); the smallest value wins',
      rows[rows.chosen].config.tolist() == [2] and sr_run.select_tuning([.3, .3, .3]) == 0 and sr_run.select_tuning([.3, .1, .1]) == 1
      and sr_run.select_tuning([.2, .1]) == 1 and sr_run.select_tuning([.1, .2]) == 0)
dose = {0: [.9, .5, .6], 1: [.9, .4, .45], 2: [.9, .6, .4], 3: [.9, .3, .31]}                 # best (lowest) values .5 (round 2), .4 (2), .4 (3), .3 (2)
rd = pd.DataFrame(sr_run.tuning_rows(2, 'B3', 'dose', dose))
rt = pd.DataFrame(sr_run.tuning_rows(2, 'B3', 'dose', {k: dose[k] for k in (1, 2)}))              # configurations 1 and 2 tie at .4
check('tuning selection (dose regression): the lowest L2 of the early-stopping rows at the best round wins; on a tie the earlier configuration',
      rd.chosen.tolist() == [False, False, False, True] and rd.best_round.tolist() == [2, 2, 3, 2] and (rd.part == 'dose').all()
      and rt.chosen.tolist() == [True, False] and rt.best_round.tolist() == [2, 3])
check('tuning rows: a smoke grid (configurations 0 and 7 only) gives rows for those and keeps their grid values',
      pd.DataFrame(sr_run.tuning_rows(1, 'B1', 'ranking', {0: [.9, .8], 7: [.9, .7]})).pipe(
          lambda d: d.config.tolist() == [0, 7] and d.chosen.tolist() == [False, True] and d.feature_fraction.tolist() == [1.0, 0.3] and d.min_data_in_leaf.tolist() == [20, 2000]))
# the table is read back by tuned(): the choice of the model and part, stopping when the table or its json is missing or the table changed after it
with tempfile.TemporaryDirectory() as tdir:
    out0_, tun = sr_run.out_dir, Path(tdir)
    sr_run.out_dir = lambda task, match='code': tun / (f'simple_t{task}' + ('' if match == 'code' else f'_{match}'))
    try:
        stamp_ = pv.current(sr_run.THREADS, inputs=(), smoke=True)
        try:
            sr_run.tuned(1, 'B3')
            ok = False
        except RuntimeError as e:
            ok = 'tune stage' in str(e)
        check('tuned: no tuning table stops the fit and names the tune stage (no fit runs with a default it was not given)', ok)
        t2 = {'B3': {0: [.9, .8], 1: [.9, .7], 2: [.9, .9], 3: [.9, .8]}, 'B2': {0: [.9, .7], 1: [.9, .8], 2: [.9, .8], 3: [.9, .8]}}   # ranking: B3 -> 1, B2 -> 0
        d2 = {'B3': {0: [.9, .8], 1: [.9, .7], 2: [.9, .6], 3: [.9, .8]}, 'B2': {0: [.9, .5], 1: [.9, .7], 2: [.9, .9], 3: [.9, .6]}}   # dose: B3 -> 2, B2 -> 0
        both = lambda tt: [r for m in tt for r in sr_run.tuning_rows(2, m, 'ranking', tt[m]) + sr_run.tuning_rows(2, m, 'dose', d2[m])]
        sr_run.write_tuning(2, both(t2), stamp_)
        check('tuned: the chosen configuration of each model and part (Task 2: the ranking part and the dose regression choose independently)',
              sr_run.tuned(2, 'B3') == sr_run.config_of(1) and sr_run.tuned(2, 'B3', 'dose') == sr_run.config_of(2)
              and sr_run.tuned(2, 'B2') == sr_run.config_of(0) and sr_run.tuned(2, 'B2', 'dose') == sr_run.config_of(0))
        t_ = pd.read_csv(sr_run.tuning_path(2), sep='\t')
        check('tuning.tsv: values written with 17 digits, booleans, one chosen row per model and part; tuning.json holds the stamp and the sha256 of the table',
              t_.groupby(['model', 'part']).chosen.sum().eq(1).all() and len(t_) == 16 and pv.same(pv.read(sr_run.tuning_path(2).with_name('tuning.json')), stamp_)
              and pv.files_changed(sr_run.tuning_path(2).with_name('tuning.json')) == [])
        w_ = sr_run.wanted(2, 'B3'), sr_run.wanted(2, 'B3', 'name')
        check('wanted: a fit records the training rule (patience, cap, objective), a Task 2 main-rule fit its ranking and its dose configuration, a match-rule fit its ranking configuration only (it reads the main rule\'s choice)',
              w_[0] == dict(patience=100, cap=10_000, objective='binary', config=sr_run.config_of(1), dose_config=sr_run.config_of(2))
              and w_[1] == dict(patience=100, cap=10_000, objective='binary', config=sr_run.config_of(1))
              and sr_run.rule() == dict(patience=sr_run.PATIENCE, cap=sr_run.CAP, objective=sr_run.OBJECTIVE))
        # a record is current only when it holds the configuration the table chooses
        (tun / 'x').write_text('x')
        js = tun / 'fit.json'
        js.write_text(json.dumps(dict(stamp=stamp_, files={'x': pv.sha256(tun / 'x')}, **w_[0])))
        check('fresh: a json with the current stamp is reused only when it holds the wanted configuration (a fit whose configuration differs from tuning.tsv is stale)',
              sr_run.fresh(js, stamp_) and sr_run.fresh(js, stamp_, w_[0]) and not sr_run.fresh(js, stamp_, dict(config=sr_run.config_of(0)))
              and not sr_run.fresh(js, stamp_, dict(w_[0], dose_config=sr_run.config_of(3))) and not sr_run.fresh(js, dict(stamp_, threads=9), w_[0]))
        js_old = tun / 'fit_other_rule.json'                                 # a fit made with another rule: patience 50, no patience (trained to the cap) or another cap
        for name_, rule_ in (('p50', dict(w_[0], patience=sr_run.STOP)), ('cap', dict(w_[0], cap=3000)), ('cap 1,000 of the earlier main run', dict(w_[0], cap=1000)), ('none', {k: v for k, v in w_[0].items() if k != 'patience'}),
                             ('a LambdaRank fit', dict(w_[0], objective='lambdarank')), ('the runs before 2026-12-02 recorded no objective', {k: v for k, v in w_[0].items() if k != 'objective'})):
            js_old.write_text(json.dumps(dict(stamp=stamp_, files={'x': pv.sha256(tun / 'x')}, **rule_)))
            check(f'fresh: a fit made with another training rule is stale ({name_})', not sr_run.fresh(js_old, stamp_, w_[0]) and sr_run.fresh(js_old, stamp_))
        # a changed table: B3 now chooses another configuration, so the record of the earlier choice is stale while B2's choice (and a record of it) is not
        js2 = tun / 'fit2.json'
        js2.write_text(json.dumps(dict(stamp=stamp_, files={'x': pv.sha256(tun / 'x')}, **sr_run.wanted(2, 'B2'))))
        sr_run.write_tuning(2, both({**t2, 'B3': {**t2['B3'], 1: [.9, .95]}}), stamp_)          # configuration 1 of B3 gets worse: 0 and 3 tie, 0 is earlier
        check('a changed tuning.tsv makes the record of the earlier choice stale (B3 now chooses another configuration), a record of an unchanged choice stays current',
              not sr_run.fresh(js, stamp_, sr_run.wanted(2, 'B3')) and sr_run.tuned(2, 'B3') == sr_run.config_of(0)
              and sr_run.fresh(js2, stamp_, sr_run.wanted(2, 'B2')))
        tp = sr_run.tuning_path(2)
        keep = tp.read_text()
        tp.write_text(keep.replace('True', 'False', 1))
        try:
            sr_run.tuned(2, 'B3')
            ok = False
        except RuntimeError as e:
            ok = 'changed after' in str(e)
        tp.write_text(keep)
        check('tuned: a table replaced after its json was written is refused (V06)', ok and sr_run.tuned(2, 'B3') == sr_run.tuned(2, 'B3'))
        two = pd.read_csv(tp, sep='\t')
        two.loc[(two.model == 'B2') & (two.part == 'ranking'), 'chosen'] = True
        two.to_csv(tp, sep='\t', index=False, float_format='%.17g')
        tp.with_name('tuning.json').write_text(json.dumps(dict(stamp=stamp_, files=pv.file_hashes(tp.parent, [tp]))))
        try:
            sr_run.tuned(2, 'B2')
            ok = False
        except RuntimeError as e:
            ok = 'chosen rows' in str(e)
        check('tuned: not exactly one chosen row for a model and part stops the fit', ok)
        bad = pd.read_csv(tp, sep='\t')
        bad.loc[bad.model == 'B3', 'lambda_l2'] = 3.0
        bad.to_csv(tp, sep='\t', index=False, float_format='%.17g')
        tp.with_name('tuning.json').write_text(json.dumps(dict(stamp=stamp_, files=pv.file_hashes(tp.parent, [tp]))))
        try:
            sr_run.tuned(2, 'B3')
            ok = False
        except RuntimeError as e:
            ok = 'TUNE_GRID' in str(e)
        check('tuned: a configuration whose values are not those of its grid index stops the fit', ok)
    finally:
        sr_run.out_dir = out0_

# learning curves (DESIGN 6-1): the training set's own metric per round, the held-out values by incremental prediction, the curve table
Xa, ya, ga = rank_data(60)
Xv, yv, gv = rank_data(30)
wa = sr_run.ipw_weights(ya, ga, 25)
par = dict(objective='binary', metric='binary_logloss', deterministic=True, force_row_wise=True, num_threads=1, verbosity=-1, seed=1)
data = lambda: (lambda d: (d, lgb.Dataset(Xv, yv, reference=d)))(lgb.Dataset(Xa, ya, weight=wa, params=par).construct())
ds0, vs_ = data()
plain, h_plain = sr_run.train(par, ds0, vs_, cap=40)
ds1, vs_ = data()
tracked, h_tracked = sr_run.train(par, ds1, vs_, cap=40, track_fit=True)
check('learning curve: with track_fit the training Dataset\'s own binary log loss, weighted by the fitting weights, is recorded every round (fit_history, one value per round) next to the '
      'unweighted validation log loss; both equal an independent evaluation at the first k trees; the booster and the validation history are those of the run without it',
      len(tracked.fit_history) == len(h_tracked) == tracked.num_trees() == 40 and tracked.best_iteration == plain.best_iteration
      and np.array_equal(h_tracked, h_plain) and tracked.model_to_string().split('end of trees')[0] == plain.model_to_string().split('end of trees')[0]
      and all(np.isclose(tracked.fit_history[k - 1], ll_(tracked.predict(Xa, num_iteration=k), ya, wa), rtol=1e-9) for k in (1, 2, 5, 20, 40))
      and not all(np.isclose(tracked.fit_history[k - 1], ll_(tracked.predict(Xa, num_iteration=k), ya), rtol=1e-6) for k in (1, 5))
      and all(np.isclose(h_tracked[k - 1], ll_(tracked.predict(Xv, num_iteration=k), yv), rtol=1e-9) for k in (1, 5, 40))
      and not hasattr(plain, 'fit_history'))
# a curve fit has no early_stopping callback; it is trained to the cap here (the toy's curve length min(CURVE_AT[-1], cap) is the cap) and kept at the round the patience rule keeps: the stopping run's model, its history cut at the stop
ds2, vs_ = data()
stopped, h_stopped = sr_run.train(par, ds2, vs_, cap=60, patience=5)
ds3, vs_ = data()
tracked5, h_tracked5 = sr_run.train(par, ds3, vs_, cap=60, track_fit=True, patience=5)
check('learning curve: the fit that records the curve trains for max(its curve length, the rule\'s rounds) rounds, here the cap (60) because the length 1,000 is above it, and has the stopping run\'s model: same best iteration, same rounds_run, same predictions, '
      'and the stopping run\'s history is the first rounds_run values of its history',
      len(h_tracked5) == tracked5.num_trees() == len(tracked5.fit_history) == 60 and len(h_stopped) == stopped.rounds_run < 60
      and tracked5.best_iteration == stopped.best_iteration and tracked5.rounds_run == stopped.rounds_run == tracked5.best_iteration + 5
      and h_tracked5[:len(h_stopped)] == h_stopped and np.array_equal(tracked5.predict(Xv), stopped.predict(Xv)))
# a curve fit is trained for max(CURVE_AT[-1], the rounds the rule trains) rounds and never beyond the cap, and keeps the stopping run's model (DESIGN 6-1): the curve length is
# lowered here (CURVE_AT[-1] = floor) so that the rule's stop (R rounds) falls after it, before it, or the cap comes first
R = stopped.rounds_run
at0 = sr_run.CURVE_AT


def curve_fit(floor, cap, patience=5):
    sr_run.CURVE_AT = (floor,)
    try:
        return sr_run.train(par, *data(), cap=cap, track_fit=True, patience=patience)
    finally:
        sr_run.CURVE_AT = at0


late_stop, h_late = curve_fit(R - 2, 60)              # the rule stops at R, after the curve length: the fit trains R rounds, not the cap
short_stop, h_short = curve_fit(R + 10, 60)           # the rule stops at R, before the curve length: the fit trains on to R + 10
capped, h_capped = curve_fit(R + 10, R + 4)           # the cap comes before the curve length (and before the rule's stop)
no_stop, h_nostop = curve_fit(30, 40, patience=1000)  # the rule never stops before the cap: the fit trains to the cap
check('curve fit length: a curve fit trains max(its curve length, the rounds the rule trains) rounds and never beyond the cap (the rule stops after the length: its R rounds; before it: the length; '
      'the cap first: the cap; no stop: the cap), with no more than the stopped run\'s trees kept',
      3 <= R <= 40 and len(h_late) == late_stop.num_trees() == len(late_stop.fit_history) == R and len(h_short) == short_stop.num_trees() == R + 10
      and len(h_capped) == capped.num_trees() == R + 4 and len(h_nostop) == no_stop.num_trees() == 40 == no_stop.rounds_run)
check('curve fit model: whatever its length, the kept model is the stopping run\'s (same best iteration, same rounds_run, same predictions, the history of the stopped run is its first rounds); '
      'with the cap first it still keeps the rule\'s round, and a run that never stops keeps its best round',
      all(m_.best_iteration == stopped.best_iteration and m_.rounds_run == stopped.rounds_run == R and np.array_equal(m_.predict(Xv), stopped.predict(Xv)) and h_[:R] == h_stopped
          for m_, h_ in ((late_stop, h_late), (short_stop, h_short)))
      and capped.best_iteration == sr_run.best_round(h_capped, stop=5) == stopped.best_iteration and capped.rounds_run == R and h_capped[:R] == h_stopped
      and no_stop.best_iteration == sr_run.best_round(h_nostop))
par_l2 = dict(par, objective='regression', metric='l2')
yr = Xa[:, 0] + np.random.default_rng(4).random(len(Xa))
yv_r = Xv[:, 0] + np.random.default_rng(5).random(len(Xv))
dsr = lgb.Dataset(Xa, yr, params=par_l2).construct()
mr, hr = sr_run.train(par_l2, dsr, lgb.Dataset(Xv, yv_r, reference=dsr), cap=30, higher=False, track_fit=True)
check('learning curve (dose regression): the L2 on the fitting rows is recorded every round next to the early-stopping L2 and equals the mean squared error of the first k trees',
      len(mr.fit_history) == len(hr) == 30 and all(np.isclose(mr.fit_history[k - 1], np.mean((mr.predict(Xa, num_iteration=k) - yr) ** 2)) for k in (1, 10, 30))
      and all(np.isclose(hr[k - 1], np.mean((mr.predict(Xv, num_iteration=k) - yv_r) ** 2)) for k in (1, 10, 30)))

# the held-out values are predicted through the trees once, in segments, and equal the full prediction at every recorded round
(Xt_, Pt_), (Xe_, Pe_) = slow(3)
(Xc_, Pc_), (Xh_, Ph_) = slow(30, 60, 50)


class FakeCurve(sr_run.Split):
    def __init__(self):
        self.task, self.ncand, self.tie = 1, M_, np.random.default_rng(5).permutation(M_)
        self.Xall, self.Pall = np.concatenate([Xc_, Xh_]), np.concatenate([Pc_, Ph_])
        self.targets = {sr_run.CAL: np.arange(len(Xc_)), 'held': np.arange(len(Xc_), len(Xc_) + len(Xh_))}
        self.held = self.targets['held']
        self.documented = self.Pall[self.held].sum(1) + 1
        self.labels = lambda F: self.Pall[F]
        self.dose_rows = dict(held=(np.repeat(np.arange(len(Xh_)), M_), np.tile(np.arange(M_), len(Xh_))))
        self.dose_y = dict(held=np.exp(Xh_[:, :, 1].ravel()))

    def matrix(self, key, f, e, parts, dose=False):
        return self.Xall[self.targets[key][f], e]


ds = lgb.Dataset(Xt_.reshape(-1, D_), Pt_.ravel().astype(int), params=slow_par).construct()
fc = FakeCurve()
vsc = lgb.Dataset(Xe_.reshape(-1, D_), Pe_.ravel().astype(int), reference=ds)
fc.model, fc.es_history = sr_run.train(slow_par, ds, vsc, cap=120, track_fit=True)
fc.fit_history = fc.model.fit_history
ks = [1, 2, 5, 10, 40, 41, 120]
inc = fc.heldout_logloss(fc.model, (), ks)
full = [ll_(fc.model.predict(Xh_.reshape(-1, D_), num_iteration=k), Ph_.ravel()) for k in ks]
check('learning curve: the held-out binary log loss (every candidate, unweighted, nats per row) by incremental prediction (the trees in segments, start_iteration / num_iteration) '
      'equals the full prediction of the first k trees at every recorded round, k = 1 .. the last tree, and the rounds are not the best round',
      np.allclose(inc, full, atol=1e-12, rtol=1e-9) and len(set(np.round(full, 6))) > 3)
S1 = np.concatenate([fc.model.predict(fc.matrix('held', np.arange(len(Xh_)).repeat(M_), np.tile(np.arange(M_), len(Xh_)), ()), num_iteration=k, raw_score=True) for k in (7,)])
acc = np.zeros(len(Xh_) * M_)
prev = 0
for k in (3, 7):
    acc += fc.model.predict(fc.matrix('held', np.arange(len(Xh_)).repeat(M_), np.tile(np.arange(M_), len(Xh_)), ()), start_iteration=prev, num_iteration=k - prev, raw_score=True)
    prev = k
check('learning curve: the segment sums of the raw scores add up to the full raw score (float64, no more than rounding apart)', np.allclose(acc, S1, atol=1e-12, rtol=0))
fc.dose_model = lgb.train(dict(par_l2, num_leaves=4), lgb.Dataset(Xt_.reshape(-1, D_), Xt_[:, :, 1].ravel() + 0.3 * Xt_[:, :, 2].ravel(), params=dict(par_l2, num_leaves=4)), num_boost_round=50)
l2 = fc.heldout_l2(fc.dose_model, (), [1, 10, 50])
yy = Xh_[:, :, 1].ravel()
check('learning curve (dose): the held-out L2 by incremental prediction equals the full prediction of the first k trees',
      np.allclose(l2, [np.mean((fc.dose_model.predict(Xh_.reshape(-1, D_), num_iteration=k) - yy) ** 2) for k in (1, 10, 50)], atol=1e-12, rtol=0))
cur = fc.curve((), 'rank')
chosen = {fc.model.best_iteration, sr_run.best_round(fc.es_history, stop=sr_run.STOP)}
have = cur[cur.heldout.notna()]['round'].tolist()
check('learning curve table: one row per round trained with the fitting-row, stopping and held-out values; the held-out value only at the rounds of CURVE_AT that were trained '
      'and at the patience-100 and patience-50 rounds; fit and es are the recorded histories',
      list(cur.columns) == ['part', 'round', 'fit', 'es', 'heldout'] and len(cur) == 120 and (cur.part == 'rank').all() and cur['round'].tolist() == list(range(1, 121))
      and np.array_equal(cur.fit, fc.fit_history) and np.array_equal(cur.es, fc.es_history)
      and have == sorted({k for k in sr_run.CURVE_AT if k <= 120} | chosen) and chosen <= set(have)
      and np.allclose(cur.heldout.dropna(), fc.heldout_logloss(fc.model, (), have)))
fc2 = FakeCurve()                                                                    # the real constants: the curve fit runs on to 1,000 rounds (CURVE_AT[-1], far below the cap 10,000) though the rule stops long before
fc2.model, fc2.es_history = sr_run.train(slow_par, ds, vsc, track_fit=True)
fc2.fit_history = fc2.model.fit_history
stop_run, stop_hist = sr_run.train(slow_par, lgb.Dataset(Xt_.reshape(-1, D_), Pt_.ravel().astype(int), params=slow_par).construct(),
                                   lgb.Dataset(Xe_.reshape(-1, D_), Pe_.ravel().astype(int), reference=ds))
cur2 = fc2.curve((), 'rank')
check('learning curve length: the curve fit records every round up to 1,000 = CURVE_AT[-1] (the rule stops earlier, the cap is 10,000), the held-out value at each round of CURVE_AT including 1,000 and at the model\'s round '
      '(patience 100) and the patience-50 round; the model is the stopping run\'s, which stops long before round 1,000',
      sr_run.CAP == 10_000 and len(cur2) == 1000 == cur2['round'].max() and cur2[cur2.heldout.notna()]['round'].tolist() == sorted(
          {*sr_run.CURVE_AT, fc2.model.best_iteration, sr_run.best_round(fc2.es_history, stop=sr_run.STOP)})
      and stop_run.best_iteration == fc2.model.best_iteration == sr_run.best_round(fc2.es_history, stop=sr_run.PATIENCE) and len(stop_hist) == fc2.model.rounds_run < 1000
      and fc2.es_history[:len(stop_hist)] == stop_hist)
check('learning curve rounds: CURVE_AT is the rounds of the brief and ends at 1,000, the least length of a curve (the cap is higher)', sr_run.CURVE_AT == (1, 2, 5, 10, 20, 50, 100, 200, 300, 500, 750, 1000)
      and sr_run.CURVE_AT[-1] == 1000 < sr_run.CAP)
fc.dose_history, fc.dose_fit_history = list(np.linspace(1, 0.2, 50)), list(np.linspace(1, 0.1, 50))
fc.dose_model.best_iteration = 30
cd = fc.curve((), 'dose')
check('learning curve table (dose): the dose model\'s histories, the held-out L2 at CURVE_AT and at the patience-100 round only (no patience-50 round)',
      (cd.part == 'dose').all() and len(cd) == 50 and cd[cd.heldout.notna()]['round'].tolist() == sorted({k for k in sr_run.CURVE_AT if k <= 50} | {30}))
# the files: only CV seed 0 fold 0 of the main match rule
cf = sr_run.curve_files
check('curve_files: the ranking fits of the main match rule on CV seed 0 fold 0 write curves/<model>.tsv, no other fit writes or lists one',
      [q.name for q in cf(1, 0, 0, 'code', 'B3')] == ['B3.tsv'] and cf(1, 0, 0, 'code', 'B3')[0].parent.name == 'curves' and cf(1, 0, 0, 'code', 'B3')[0].parent.parent.name == 's0_f0'
      and len(cf(2, 0, 0, 'code', 'B3+H+R+C')) == 1 and cf(1, 1, 0, 'code', 'B3') == cf(1, 0, 1, 'code', 'B3') == cf(1, 0, 'test', 'code', 'B3') == cf(1, 0, 0, 'name', 'B2') == [])

# the documents say what the code does (DESIGN 6-1 and 11, INTERFACE.md)
import re
HERE_ = Path(__file__).resolve().parent
design, interface = (HERE_ / 'DESIGN.md').read_text(encoding='utf-8'), (HERE_ / 'INTERFACE.md').read_text(encoding='utf-8')
sec61 = design[design.index('## 6-1.'):design.index('## 6-2.')]
stop = sec61[sec61.index('- **학습 규칙: 인내 100'):sec61.index('- **인내 50 민감도')]
sens = sec61[sec61.index('- **인내 50 민감도'):sec61.index('- 조기 종료 척도는')]
chosen_rows = design[design.index('## 내가 정한 것'):]
check('DESIGN 6-1 states the training rule of simple_run: standard early stopping with patience 100, the cap 10,000 an upper bound only, for the ranking models, the permutation refits '
      'and the dose regression; the unweighted binary log loss over all candidates of the early-stopping formulas (2026-12-02; before nDCG@10, the D13 ideal, ties in the fixed order), the first best round kept, the dose '
      'regression on L2, the history saved as float64; the dated reason with the numbers of the F8_smoke tuning histories; the raw models; the value 100 listed as chosen from that table',
      all(t in stop for t in ('표준 조기 종료', f'PATIENCE = {sr_run.PATIENCE}라운드', f'상한 {sr_run.CAP:,}라운드는 위쪽 한계일 뿐', 'early_stopping(100)', '모든 후보', 'binary_logloss',
                              '가중 없음', '2026-12-02', 'D13', '고정된 순서', '가장 좋았던 라운드', '처음 닿은 라운드', '순열 재적합', '용량 회귀', 'L2', 'stopping.tsv.gz', 'float64',
                              '2026-11-27', '2026-11-25', '2026-11-24', 'F8_smoke', '6–240', '18개 중 17개', '10개 중 7개', '17라운드 0.0940', '240라운드 0.0944', '31라운드 0.2563', '911라운드 0.2596',
                              '112라운드 0.2810', '344라운드 0.2817', '138라운드 0.2758', '936라운드 0.2786', '약 200', '날것 구조 보조 모형 2개', '상한까지 돌린 분할 수는 보고서와 요약이 모형마다 적는다', '기준 모형이 수렴하도록', '1000(seed 2 fold 3)', '10,000에 닿은 적합은 숨기지 않고 보고한다'))
      and (sr_run.PATIENCE, sr_run.STOP, sr_run.CAP, sr_run.OBJECTIVE) == (100, 50, 10_000, 'binary') and '인내 없음' not in stop and '| 조기 종료의 인내 | 100 |' in design
      and '조정 담당이 smoke 실행(F8_smoke' in design)
check('DESIGN 6-1 states the patience-50 sensitivity: computed in the same run from the stopping history, no second fit (the first k trees, Platt refitted), '
      'LightGBM\'s early_stopping(50) best_iteration, the report tables and their models and contrasts; the scope (main match rule\'s ranking fits; not the '
      'permutations, the match-rule runs or the dose model) is in the section of choices made without a user instruction',
      all(t in sens for t in ('두 번째 적합 없음', '처음 k개 나무', 'Platt를 다시', f'early_stopping({sr_run.STOP})', 'best_iteration', '인내 100이 멈춘 라운드에서 끝나고', 'patience50_levels.tsv',
                              'patience50_contrasts.tsv', 'B3+H+R+C − B3', '순열 재적합, 일치 규칙 민감도 실행, 용량 회귀에는 하지 않는다'))
      and '| 인내 50 민감도의 범위 |' in chosen_rows and '순열 재적합, 일치 규칙 민감도 실행, 용량 회귀에는 두지 않는다' in chosen_rows
      and '| 라운드 기록의 정밀도 |' in chosen_rows)
curve_txt = sec61[sec61.index('- **학습 곡선'):sec61.index('- 그 밖(학습률')]
check('DESIGN 6-1 states the learning curves: recorded inside the CV seed 0 fold 0 fits of the main match rule (every ranking model, the dose regression), the fitting-row, '
      'stopping and held-out values by round, the held-out rounds of simple_run.CURVE_AT and both chosen rounds, the incremental prediction, the sampled-candidate caveat, '
      'the file and its sha256; no separate curve stage (no run_curve, no --curve, no B3 curve section)',
      all(t in curve_txt for t in (', '.join(map(str, sr_run.CURVE_AT)), '인내 100(모형)·인내 50의 두 라운드', '교차검증 seed 0 fold 0', 'max(1,000, 인내 100 규칙이 학습하는 라운드)', '상한을 넘지 않는다', '둘째 부스터도', '증분 예측', 'start_iteration', '용량 회귀',
                                   '표본으로 뽑은 후보', '비교할 수 없다', '_work/s0_f0/curves/<모형>.tsv', 'sha256', '별도의 곡선 단계는 없다', 'LightGBM이 학습 Dataset에서 재는 값'))
      and sr_run.CURVE_AT[-1] == 1000 < sr_run.CAP and 'B3의 라운드 곡선' not in design and not hasattr(sr_run, 'run_curve')
      and '--curve' not in (HERE_ / 'run_all.sh').read_text() and 'curve_job' not in (HERE_ / 'run_all.sh').read_text()
      and '| 학습 곡선의 held-out 라운드 |' in chosen_rows)
tune_txt = sec61[sec61.index('- **조정'):sec61.index('- 그 밖(학습률')]
vals = [sorted({g[i] for g in sr_run.TUNE_GRID}, reverse=i == 0) for i in range(3)]
sec10 = design[design.index('## 10.'):design.index('## 11.')]
check('DESIGN 6-1 states the tuning of simple_run: the grid values and their number, the default in the grid and first, the early-stopping group of CV seed 0 fold 0, '
      'the training rule, the selection and its tie rule, the dose regression, tuning.tsv, the use by every later fit (permutations, match rules, fixed rounds), the stale rule, '
      'no held-out or test row, the smoke grid; the choices table holds its row; section 10 lists the stage between the tests and the fits',
      all(t in tune_txt for t in (f'feature_fraction {{{vals[0][0]}, {vals[0][1]}}}', f'min_data_in_leaf {{{vals[1][0]}, {vals[1][1]}}}',
                                  f'lambda_l2 {{{vals[2][0]:g}, {vals[2][1]:g}}}', f'{len(sr_run.TUNE_GRID)}개', 'TUNE_GRID', 'TUNE_SMOKE', '기본값(1.0, 20, 0)',
                                  '교차검증 seed 0 fold 0', '조기 종료 묶음', '학습 규칙(인내 100, 상한 10,000)', '앞선 설정', '용량 회귀', 'tuning.tsv', '순열 재적합', '일치 규칙', '100라운드 고정 refit',
                                  '낡은 것', 'held-out 처방과 test 처방은 쓰이지 않는다', '(0.3, 2000, 10)', '질의 약 20개'))
      and sr_run.TUNE_GRID[0] == (1.0, 20, 0.0) and sr_run.TUNE_GRID[-1] == (0.3, 2000, 10.0)
      and '| 조정 격자와 선택 |' in chosen_rows and '자료를 보지 않고 정한 범위의 한계' in chosen_rows
      and '3. 시험.' in sec10 and sec10.index('3. 시험.') < sec10.index('4. 조정(구동기의 tune') < sec10.index('5. 모형 맞추기') and '학습기: LightGBM binary 목적함수' in design
      and '조정하지 않는다' not in design[design.index('## 6.'):design.index('## 6-1.')])
sec11 = design[design.index('## 11.'):design.index('## 내가 정한 것')]
check('DESIGN 11 names the saved test-split booster: the models of SAVE_TEST, no extra fit, the example 청위산 explained with it; Task 1 also explains the raw-structure model B3+H+R+C-raw '
      '(results/simple_shap/raw/, no diversity table), the models of SAVE and SAVE_TEST include it',
      sr_run.SAVE_TEST == {1: (sr_run.FULL, sr_run.FULL_RAW)} and sr_run.SAVE == {1: (sr_run.FULL, sr_run.FULL2, sr_run.FULL_RAW), 2: (sr_run.FULL,)} and sr_run.FULL_RAW == 'B3+H+R+C-raw'
      and sr_run.FULL in sec11 and 'test 분할' in sec11 and '추가로 맞추지 않는다' in sec11 and '청위산' in sec11
      and all(x in sec11 for x in ('날것 구조 보조 모형 B3+H+R+C-raw에도 한다(results/simple_shap/raw/', '상위 10 목록 다양성만 뺀다', '칸 수준의 해석')))
sm = sr_run.saved_models
check('saved_models: the CV seed 0 SAVE models and the test-split SAVE_TEST models of seed 0 (main match rule) save a booster and its '
      'column file; a seed 1 or 2 fit, a match-rule fit or another model saves and lists none (reproduction check part 2)',
      [q.name for q in sm(1, 0, 0, 'code', sr_run.FULL)] == [f't1_s0_f0_{sr_run.FULL}.txt', f't1_s0_f0_{sr_run.FULL}_columns.tsv']
      and len(sm(1, 0, 'test', 'code', sr_run.FULL)) == 2 and len(sm(2, 0, 3, 'code', sr_run.FULL)) == 2
      and [q.name for q in sm(1, 0, 'test', 'code', sr_run.FULL_RAW)] == [f't1_s0_ftest_{sr_run.FULL_RAW}.txt', f't1_s0_ftest_{sr_run.FULL_RAW}_columns.tsv'] and len(sm(1, 0, 0, 'code', sr_run.FULL_RAW)) == 2
      and sm(2, 0, 0, 'code', sr_run.FULL_RAW) == sm(1, 1, 0, 'code', sr_run.FULL_RAW) == []
      and sm(1, 1, 0, 'code', sr_run.FULL) == sm(2, 2, 4, 'code', sr_run.FULL) == sm(1, 0, 0, 'name', sr_run.FULL) == []
      and sm(2, 0, 'test', 'code', sr_run.FULL) == sm(1, 0, 0, 'code', 'B3') == [])
check('INTERFACE.md: the stopping entry is "now", nothing is planned, the saved models of SAVE and SAVE_TEST are listed',
      '| `stopping.tsv.gz` | stopping history of every model | now (D12) |' in interface and 'planned' not in interface
      and 'SAVE_TEST' in interface and 'test split seed 0' in interface)
bullet = interface[interface.index('- `simple_run` constants:'):interface.index('- `simple_run.dose_measures')]
named = [m.group(1) for m in re.finditer(r'`(\w+)(?:\([^`]*\))?`', bullet)][1:]               # the first is `simple_run` itself
check('INTERFACE.md: every simple_run name it lists exists', len(named) > 15 and all(hasattr(sr_run, n) for n in named))
ent = interface[interface.index('- `provenance` (D28)'):].split('\n')[0]
check('INTERFACE.md: every provenance and simple_features function it lists exists',
      all(hasattr(pv, m.group(1)) for m in re.finditer(r'`(\w+)`', ent.split(':', 1)[1])) and all(hasattr(sf, n) for n in ('platt', 'log_loss_bits', 'rank_metrics', 'ndcg_from_hits', 'p_value', 'permutation', 'citl')))

# F5: the texts say what the code does (verifier rows N-DS-01, 05, 10, 22, 23, 28, 29, 30, 31, 32, 35, 36, 37 and N-AB-01, 02, 03)
import ktkp_parse
rep_src, run_src = (HERE_ / 'simple_report.py').read_text(encoding='utf-8'), (HERE_ / 'simple_run.py').read_text(encoding='utf-8')
sum_src = (HERE_ / 'simple_summary.py').read_text(encoding='utf-8')
check('DESIGN 7 and the report say the per-positive AUC compares with the formula\'s candidate negatives (ties half), as simple_run computes it',
      '후보 음성과 비교한다. 동점은 절반' in design and 'candidate negatives (ties count half)' in rep_src and "other candidates. nDCG" not in rep_src
      and 'candidate NEGATIVES' in run_src)
check('DESIGN 2: other multi-g-value dose texts are read as the mean of the g values (the counts of F1\'s category table), the non-gram units are the code\'s list',
      '모든 g 값의 평균으로 읽는다' in design and '62종류 174개 항목' in design and '109개' in design
      and all(u in design for u in ktkp_parse.NOT_GRAM.pattern.strip('()').split('|')) and ktkp_parse.parse_dose('4.5 g 또는 3.75 g')[0] == 4.125)
check('DESIGN 6 states the auxiliary raw-structure models of Task 1 (B3-raw, B3+H+R+C-raw: the columns of before, tuned, fitted, reported with the three contrasts and a learning-curve figure; no permutation, '
      'match-rule run or fixed-round refit; their rounds and the fits that ran into the cap are reported, no claim about convergence); simple_run holds them in ALL and models_of(1) only; 35 Task 1 models are tuned',
      all(x in design for x in ('날것 구조 보조 모형 (Task 1만; 사용자 결정, 2026-11-25)', 'B3-raw − B3, B3+H+R+C-raw − B3+H+R+C, B3+H+R+C-raw − B3-raw', 'learning_curves_t1_raw',
                                '순열, 일치 규칙 민감도, 100라운드 고정 refit은 없다', '상한까지 돌린 분할 수', 'Task 1 35개'))
      and not any(w in text_ for text_ in (design, sum_src, rep_src) for w in ('어떤 인내에서도', 'under any patience', 'may be compared undertrained'))   # the claim the rounds table contradicts (B3-raw median 288, 0 of 15 at the cap)
      and set(sr_run.RAW_MODELS) <= set(sr_run.ALL) and set(sr_run.RAW_MODELS) <= set(sr_run.models_of(1)) and not set(sr_run.RAW_MODELS) & set(sr_run.models_of(2))
      and list(sr_run.models_of(1, 'name')) == ['B1', 'B2'] and len(sr_run.models_of(1)) == 35 and len(sr_run.models_of(2)) == 10
      and not set(sr_run.RAW_MODELS) & set(sr_run.MODELS) and all(sr_run.RAW in p for p in sr_run.RAW_MODELS.values())
      and sr_run.RAW_MODELS['B3+H+R+C-raw'][:-1] == sr_run.MODELS['B3+H+R+C'])
sec5 = design[design.index('## 5.'):design.index('## 6.')]
side = sec5[sec5.index('- **후보에 따라 달라지는 칸만'):sec5.index('  - 잃는 것')]
check('DESIGN 2 and the table of choices say what simple_run does with the LightGBM seed (SEED + the split\'s seed; it drives the column sampling where feature_fraction < 1, the grid has 0.3, '
      'so the spread across seeds includes it), not that it has no effect',
      'seed=self.s.SEED + self.seed' in run_src and (0.3, 2000, 10) in sr_run.TUNE_GRID and any(g[0] < 1 for g in sr_run.TUNE_GRID)
      and '배깅·특징 표본추출 없음' not in design and '결과에 영향이 없다' not in design and 'LightGBM seed는 기본값에서 영향이 없다' not in design
      and 'step3_models.SEED + 그 분할의 seed' in design and '칸 표본추출을 정한다. 그래서 seed 사이의 퍼짐에는 이것도 들어간다' in design
      and 'LightGBM seed는 feature_fraction < 1인 설정에서 칸 표본추출을 정한다(2절)' in design)
check('DESIGN 5 does not say the profile columns are unchanged: the Task 1 main models have none (B3 has 4 columns, B3+H+R+C 22), the raw-structure models and Task 2 keep them',
      '블록 보유율 칸과 profile 칸은 그대로다' not in design and '블록 보유율 칸은 그대로다. profile 칸은 Task 1의 주 모형(B3는 4칸, B3+H+R+C는 22칸)' in sec5
      and 'B3+H+R+C의 칸은 22개다' in sec5 and '날것 구조 보조 모형(6절)에는 있다; Task 2는 바뀌지 않는다' in sec5)
check('DESIGN 5 gives the side-check values of the candidate-specific columns with their source and, beside them, what the pipeline\'s smoke tuning gave for the same configuration '
      '(B3+H+R+C 0.0985 at round 32 before the pipeline change; 0.0993 at round 100 in the F8_smoke tuning, which the 6-1 text of the dated reason cites)',
      '0.0985(32라운드)' in side and '파이프라인을 바꾸기 전의 곁 점검' in side and 'F8_smoke' in side and 'B3+H+R+C 0.0993(100라운드)' in side and 'F8_smoke' in sec61)
check('DESIGN 6-1 keeps the smoke range 6-240 as the dated reason and adds what the main run gave (chosen_rounds.tsv, 15 CV splits): Task 1 main models 1-511 and none at the cap, '
      'Task 2 B3 9-1000 with 4 of 15 splits at the cap, the other nine Task 2 models 2-719',
      all(t in stop for t in ('6–240', '위의 이유와 수는 2026-11-25의 smoke 실행에서 나왔다', 'chosen_rounds.tsv, 교차검증 15개 분할', 'Task 1 주 모형 18개의 선택 라운드는 1–511이고 상한까지 돌린 적합이 없다',
                              'B3만 상한까지 돌았다(선택 라운드 9–1000, 15개 분할 중 4개)', '나머지 9개는 2–719이다')))
check('DESIGN 5 states the Task 1 candidate-specific columns (user decision 2026-11-25): match:K (cosine of the dose shares over the candidate herbs and the unweighted mean over the fully dosed '
      'reference formulas that document the indication, the outside share not in the vector, cross-fitted like the other matching columns, not permuted), no herb dose-share or profile column, '
      '22 columns of B3+H+R+C, U\'s three columns stay, the reason with its numbers (one fold of the early-stopping group), what is lost, Task 2 unchanged',
      all(x in design for x in ('후보에 따라 달라지는 칸만 (사용자 결정, 2026-11-25)', 'match_K(F, e) = cosine(w(F), μ_K(e))', '후보 약재 밖 약재의 용량 몫은 벡터에 넣지 않는다', '가중 없는 평균',
                                '22개', 'B3 0.0897(867라운드)', 'B3+H+R+C 0.1067(991라운드)', 'B3 0.0892(200라운드)', 'B3+H+R+C 0.0985(32라운드)', '조기 종료 묶음 한 접힘',
                                '순열은 약재 벡터를 섞으므로 이 칸은 섞이지 않는다', '잃는 것', 'B3-raw와 B3+H+R+C-raw', '쓰임 U는 일치 점수가 없어 3칸이 남는다', 'Task 2는 바뀌지 않는다'))
      and len(sr_run.columns(x1m, sr_run.MODELS['B3+H+R+C'])) == 22)
check('INTERFACE.md lists the Task 1 columns: match:K, no K or profile column, 4 and 22 columns, RAW_MODELS with the columns of before 2026-11-25, Task 2 unchanged',
      all(x in interface for x in ('`match:K`', 'B3 has 4 columns and B3+H+R+C 22', '`simple_run.RAW_MODELS`', 'candidate-specific columns only', 'Task 2 columns are unchanged')))
check('DESIGN 3: the efficacy term key (Hanja of the first parentheses, duplicate codes one column) and the split of a four-character term into two halves are in the H2 row',
      all(x in design for x in ('첫 괄호 안 한자', '중복 코드 합침', '정확히 4자', '앞 2자와 뒤 2자')))
check('DESIGN 3: the H3 row says a value joined by 및, comma or middle dot also marks the pieces that are values of the vocabulary; the choices table too',
      all(x in design for x in ("' 및 ', ',' 또는 '·'로 이은 값", '약용부위 조각')))
check('DESIGN 3: the H4 row says GBIF accepted family, order and class, joined on the normalised famNm with the famNm itself as the fallback; the hand correction of four misspelt family names is stated',
      all(x in design for x in ('GBIF', 'order:', 'class:', 'map_gbif.py', 'map_gbif.CORRECTIONS', 'Nymphaeaceae', 'Asterinidae')))
check('DESIGN 3: the character mappings of the code (涩 and 澀 to 澁, 干 to 肝) are in the H1 row', '涩·澀→澁' in design and '干→肝' in design
      and ktkp_parse.VARIANTS[ord('涩')] == '澁' == ktkp_parse.VARIANTS[ord('澀')] and ktkp_parse.VARIANTS[ord('干')] == '肝')
check('DESIGN 4 states the per-column renormalisation of U (simple_features.pool), the coverage c_U counting every herb with U',
      '칸마다 다시 나눈다' in design and 'c_U' in design)
check('docstrings: the thirds say hit@10 and the CV pairs pooled over seeds; the driver\'s stage is called sensitivity; no commit reference in simple_run; the two legacy modules say so',
      'hit@10 (the documented' in rep_src and "driver's rounds stage" not in rep_src and 'final at commit' not in run_src
      and (HERE_ / 'outer_cv.py').read_text(encoding='utf-8')[:400].count('Legacy module') == 1 and (HERE_ / 'task2_formula.py').read_text(encoding='utf-8')[:300].count('Legacy module') == 1
      and 'DESIGN 8)' in run_src and 'predict and save_model use the trees up to it' in run_src)
check('summary texts: the name rule needs hanja on both names; the section of what is not in the run is renamed (the 100-round sensitivity is in it)',
      '두 이름에 한자가 모두 있으면' in sum_src and "open='따로 볼 것'" in sum_src and '이 실행에 포함되지 않은 것' not in sum_src)
f1 = (HERE_ / 'results' / 'full_audit' / 'fixes' / 'F1.md')
check('F1.md names the three family names with a leading author token (verifier N-AB-03)', not f1.exists() or '3 family names' in f1.read_text(encoding='utf-8'))

for name, ok in checks:
    print('PASS' if ok else 'FAIL', name, sep='  ')
sys.exit(0 if all(ok for _, ok in checks) else 1)
