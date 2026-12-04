#!/usr/bin/env python3
"""Hand-example tests of the rules of case_study.py (DESIGN 12): the choice of the hard lineages, the relation of a documented indication to a
top-10 list, the name rule it uses, the pairs outside the union of the herbs' listed indications, the choice of the examples and the
associations. No KTKP data; seconds.

    python test_case_study.py     (exit code 1 on any failure)
"""
import sys

import numpy as np
import pandas as pd

import case_study as cs

checks = []


def check(name, ok):
    checks.append((name, bool(ok)))


# ---- 12-1: hard lineages (>= MIN_FORMULAS formulas, the lowest full-model nDCG@10, ties by lineage key) ----
rows = []
for lin, n, v in (('A', 12, 0.0), ('B', 12, 0.0), ('C', 9, 0.0), ('D', 10, 0.2), ('E', 30, 0.1)):
    for sd in (0, 1, 2):
        rows += [dict(formula=f'{lin}{i}', lineage=lin, seed=sd, **{f'ndcg_{cs.FULL}': v + (0.01 if i == 0 and sd == 0 else 0.0)}) for i in range(n)]
vals = cs.lineage_values(pd.DataFrame(rows), [f'ndcg_{cs.FULL}'])
check('hard lineages: the report summary (formula -> (lineage, seed) -> seed mean) and the distinct formulas per lineage',
      np.isclose(vals.loc['A', f'ndcg_{cs.FULL}'], (0.01 / 12) / 3) and vals.loc['C', 'formulas'] == 9)
check('hard lineages: >= 10 formulas only (C has 9), lowest first, ties by lineage key', cs.hard_lineages(vals, n=3) == ['A', 'B', 'E'])

# ---- 12-1: relation to a top-10 list ----
dis = pd.DataFrame(dict(disCd=['d1', 'd2', 'd3', 'd4', 'd5', 'd6'], name=['두통(頭痛)', '편두통(偏頭痛)', '복통(腹痛)', '해수(咳嗽)', '하(瘕)', '구창(口瘡)'],
                        aliases=['', '', '', '', '', '결가(結痂)'],
                        ipc=['A61P 25/04', 'A61P 25/06', 'A61P 1/00|A61P 43/00', 'A61P 11/14', 'A61P 43/00', 'A61P']))
ipc = cs.ipc_sets(dis)
rel = cs.name_related(dis, set(dis.disCd))
check('name rule: 頭痛 and 偏頭痛 are linked (containment, hanja on both sides); 腹痛 is not; a disease is not related to itself',
      rel('d1') == {'d2'} and rel('d2') == {'d1'} and rel('d3') == set())
R = lambda d, top, iv=True: cs.relation(d, top, iv, rel, ipc)
check('relation: hit first (in the vocabulary only); out of the vocabulary the same code is not a hit',
      R('d1', ['d1', 'd2']) == 'hit' and R('d1', ['d1', 'd2'], iv=False) == 'name-related')
check('relation: name-related before the IPC class; same class needs a subgroup other than 43/00 and bare A61P',
      R('d1', ['d2']) == 'name-related' and R('d3', ['d4']) == 'none' and R('d3', ['d5']) == 'catch-all class only'
      and R('d6', ['d5']) == 'none' and R('d4', ['d3', 'd5']) == 'none')
dis2 = dis.assign(ipc=['A61P 25/04', 'A61P 25/04|A61P 43/00', 'A61P 43/00', 'A61P 11/14', 'A61P 43/00', 'A61P'])
ipc2 = cs.ipc_sets(dis2)
check('relation: a shared subgroup other than the catch-all ones is the same class, also when the catch-all class is shared too',
      cs.relation('d1', ['d2'], True, lambda d: set(), ipc2) == 'same IPC class' and cs.relation('d3', ['d2'], True, lambda d: set(), ipc2) == 'catch-all class only'
      and cs.relation('d1', [], True, lambda d: set(), ipc2) == 'none')

# ---- 12-2: outside the union, every seed in the vocabulary, the selection and the examples ----
pos = []
for sd in (0, 1, 2):
    pos += [dict(formula='F1', lineage='L1', candidate='e1', seed=sd, rank_B1=50, rank_B2=40 + sd, rank_B3=9, **{f'rank_{cs.FULL}': 3}),        # selected
            dict(formula='F1', lineage='L1', candidate='e2', seed=sd, rank_B1=50, rank_B2=5, rank_B3=9, **{f'rank_{cs.FULL}': 3}),              # B2 in the top 10
            dict(formula='F2', lineage='L1', candidate='e3', seed=sd, rank_B1=50, rank_B2=90, rank_B3=9, **{f'rank_{cs.FULL}': 2}),             # same lineage
            dict(formula='F3', lineage='L2', candidate='e1', seed=sd, rank_B1=50, rank_B2=300, rank_B3=9, **{f'rank_{cs.FULL}': 1}),            # same indication
            dict(formula='F4', lineage='L3', candidate='e4', seed=sd, rank_B1=50, rank_B2=30, rank_B3=9, **{f'rank_{cs.FULL}': 11 if sd == 2 else 4}),  # one seed out
            dict(formula='F5', lineage='L4', candidate='e5', seed=sd, rank_B1=50, rank_B2=60, rank_B3=9, **{f'rank_{cs.FULL}': 5})]             # in the union
pos += [dict(formula='F6', lineage='L5', candidate='e6', seed=0, rank_B1=50, rank_B2=600, rank_B3=9, **{f'rank_{cs.FULL}': 1})]                # one seed in the vocabulary
splits = [dict(positives=pd.DataFrame([p for p in pos if p['seed'] == sd])) for sd in (0, 1, 2)]
w = cs.outside_union(splits, union={'F5': {'e5'}, 'F1': {'x'}})
sel = set(zip(w[w.selected].formula, w[w.selected].candidate))
check('outside the union: pairs in the vocabulary of every seed and outside the union only (F5 e5 in the union, F6 e6 in one seed only)',
      set(zip(w.formula, w.candidate)) == {('F1', 'e1'), ('F1', 'e2'), ('F2', 'e3'), ('F3', 'e1'), ('F4', 'e4')})
check('outside the union: selected = the full model in the top 10 in every seed and B2 in none', sel == {('F1', 'e1'), ('F2', 'e3'), ('F3', 'e1')}
      and np.isclose(w.set_index(['formula', 'candidate']).loc[('F1', 'e1'), 'gain'], 41 - 3))
ex = cs.examples(w, n=5)
check('examples: by the median rank gain over B2, one per lineage and per indication (F3 e1 first; F1 e1 shares e1 with it, F2 e3 is then the one of L1)',
      list(zip(ex.formula, ex.candidate)) == [('F3', 'e1'), ('F2', 'e3')])

# ---- 12-2: associations in the reference formulas ----
herbs_of = {'R1': ['a', 'b'], 'R2': ['a', 'b'], 'R3': ['a'], 'R4': ['b', 'c'], 'R5': ['a', 'b', 'c'], 'F': ['a', 'b', 'c']}
docs = {'R1': ['e'], 'R2': [], 'R3': ['e'], 'R4': [], 'R5': ['e']}
pe, single, top = cs.associations(herbs_of, docs, ['R1', 'R2', 'R3', 'R4', 'R5'], 'F', 'e', min_pair=2, n_pairs=2)
check('associations: P(e), P(e | h) with n(h), and the pairs with >= min_pair formulas by P(e | h, h\'), with P(e | h) and P(e | h\')',
      np.isclose(pe, 3 / 5) and single['a'] == (4, 0.75) and single['c'] == (2, 0.5)
      and [(a, b, n) for a, b, n, *_ in top] == [('a', 'b', 3), ('b', 'c', 2)] and np.isclose(top[0][3], 2 / 3) and np.isclose(top[0][4], 0.75))

if __name__ == '__main__':
    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print('PASS' if ok else 'FAIL', n)
    print(f'{len(checks) - len(bad)}/{len(checks)} passed')
    sys.exit(1 if bad else 0)
