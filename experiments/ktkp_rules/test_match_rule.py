#!/usr/bin/env python3
"""Test of the indication-matching rule of analysis_static.py (build_match, build_M).

Rule (DESIGN 5, name match rule): a formula indication matches a monograph indication at L1 when they are the same disease
code; at L2 when their names match; at L3 when a name or alias of the formula indication matches a name or alias of the monograph
indication (aliases on both sides). Two names match when they are equal or one contains the other, containment only when
the shorter has at least MINLEN = 2 characters, compared on the hanja when both names have hanja, on the Hangul core
otherwise. This test rebuilds L2 and L3 of every formula indication from the rule by pairwise comparison (no index) and
compares them with the matrices of analysis_static.py. Hand examples of the rule: test_data_rules.py.

    python test_match_rule.py   (exit code 1 on any failure; about a minute) -> match_rule_test.tsv under the
output root of the run (KTKP_RESULTS, set by run_all.sh), else under a temporary folder; never into the tracked results/ (V07)
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for v in ('KTKP_MONO_SOURCE', 'KTKP_SPLIT', 'KTKP_SPLIT_SALT', 'KTKP_TABLES'):
    os.environ.pop(v, None)
sys.path.insert(0, str(HERE))
import analysis_static                                # the tables, the match arrays and the name rule of this checkout
from ktkp_parse import name_forms
g = vars(analysis_static)
MINLEN, IND, HD, dname, dalias_raw, hd_pos, Mp3d = (g[k] for k in ('MINLEN', 'IND', 'HD', 'dname', 'dalias_raw', 'hd_pos', 'Mp3d'))

forms = {}


def f(name):
    if name not in forms:
        forms[name] = name_forms(name)
    return forms[name]


def matches(a, b):
    """Two names match: hanja compared when both have hanja, Hangul cores otherwise; equal, or contained with the shorter >= MINLEN."""
    (ca, ha), (cb, hb) = f(a), f(b)
    x, y = (ha, hb) if ha and hb else (ca, cb)
    if not x or not y:
        return False
    return x == y or (len(x) >= MINLEN and x in y) or (len(y) >= MINLEN and y in x)


mono_names = {pos: [dname[d]] for d, pos in hd_pos.items()}
mono_all = {pos: [dname[d]] + dalias_raw[d] for d, pos in hd_pos.items()}
shape = (len(IND), len(HD))
L2, L3 = np.zeros(shape, bool), np.zeros(shape, bool)
for k, d in enumerate(IND):
    l1 = [hd_pos[d]] if d in hd_pos else []
    L2[k, l1] = L3[k, l1] = True
    qn, qa = [dname[d]], [dname[d]] + dalias_raw[d]
    for pos in range(len(HD)):
        L2[k, pos] |= any(matches(a, b) for a in qn for b in mono_names[pos])
        L3[k, pos] |= any(matches(a, b) for a in qa for b in mono_all[pos])
    L3[k] |= L2[k]

rows = []


def add(check, ok, note=''):
    rows.append(dict(check=check, passed=bool(ok), note=note))
    print('PASS' if ok else 'FAIL', check, f'({note})' if note else '', flush=True)


for name, mine, level in (('L2', L2, 1), ('L3', L3, 2)):
    bad = int((mine != Mp3d[:, :, level]).any(1).sum())
    add(f'{name} of analysis_static.py equals the rule for every formula indication', bad == 0,
        f'{len(IND)} formula indications x {len(HD)} monograph indications; {bad} rows differ')
add('L1 is inside L2 and L2 inside L3', bool((Mp3d[:, :, 0] <= Mp3d[:, :, 1]).all() and (Mp3d[:, :, 1] <= Mp3d[:, :, 2]).all()))
out = Path(os.environ['KTKP_RESULTS']) if os.environ.get('KTKP_RESULTS') else Path(tempfile.mkdtemp(prefix='match_rule_test_'))
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(out / 'match_rule_test.tsv', sep='\t', index=False)
print(f'wrote {out / "match_rule_test.tsv"}')
sys.exit(0 if all(r['passed'] for r in rows) else 1)
