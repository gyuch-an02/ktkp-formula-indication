#!/usr/bin/env python3
"""Check the compound tables written by build_tables.py against the raw KTKP XML, re-parsed with plain regular expressions.

1. herb_chem.tsv holds exactly the (medCd, chemCd, chemName) triples listed in the herb records (medChemInfos) plus the herb links listed in the
   compound records (chemMedCd; herbs with a herb record only; name of the compound record) that the herb records do not list.
2. chem.tsv holds exactly the compound records that parse, with the same name, molecular formula, weight, class and herb.
3. The linked compounds without a row in chem.tsv are exactly the linked codes whose compound file is missing, unparsable or an empty response.
Run: python test_build_chem.py [TABLES_DIR]   (after build_tables.py; default data/ktkp_api/tables)
"""
import glob
import html
import os
import re
import sys
import xml.etree.ElementTree as ET

import pandas as pd
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[2] / 'data' / 'ktkp_api')   # <repository>/data/ktkp_api
T = sys.argv[1] if len(sys.argv) > 1 else f'{ROOT}/tables'
tag = lambda s, t: html.unescape((re.search(f'<{t}>(.*?)</{t}>', s, re.S) or [None, ''])[1]).strip()
read = lambda p: pd.read_csv(p, sep='\t', dtype=str, keep_default_na=False)
ok = True


def check(name, cond, detail=''):
    global ok
    ok &= bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name + (f' ({detail})' if detail else ''))


# 0. the build left its stamp beside the tables (N-CP-04): code hashes, the raw manifest, library versions, the sha256 of every output
import json
import hashlib
stamp = json.load(open(f'{T}/stamp.json'))
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
files = sorted(str(p.relative_to(T)) for p in Path(T).rglob('*') if p.is_file() and p.name != 'stamp.json')
check('build stamp: stamp.json lists the sha256 of every table file, and each equals the file',
      sorted(stamp['outputs']) == files and all(sha(f'{T}/{f}') == h for f, h in stamp['outputs'].items()))
check('build stamp: it records the code build_tables.py loaded (itself, ktkp_parse.py, lineage_split.py), the raw manifest, both libraries lists and no commit',
      {'experiments/ktkp_rules/build_tables.py', 'experiments/ktkp_rules/ktkp_parse.py', 'experiments/ktkp_rules/lineage_split.py'} <= set(stamp['code'])
      and list(stamp['inputs']) == ['data/ktkp_api/MANIFEST.sha256'] and stamp['libraries']['main'] and 'git_commit' not in stamp)

links, herbs = set(), set()
for f in glob.glob(f'{ROOT}/mat/M*.xml'):
    s = open(f, encoding='utf-8').read()
    herbs.add(tag(s, 'medCd'))
    for blk in re.findall(r'<medChemInfo>(.*?)</medChemInfo>', s, re.S):
        if tag(blk, 'chemCd'):
            links.add((tag(s, 'medCd'), tag(blk, 'chemCd'), tag(blk, 'chemName')))

recs, broken, empty = {}, set(), set()
for f in glob.glob(f'{ROOT}/chem/*.xml'):
    s = open(f, encoding='utf-8').read()
    try:
        ET.fromstring(s)
    except ET.ParseError:
        broken.add(os.path.basename(f)[:-4])
        continue
    if '<item>' in s:
        recs[tag(s, 'chemCd')] = tuple(tag(s, k) for k in ('name', 'cformula', 'mweight', 'clss', 'chemMedCd'))
    else:
        empty.add(os.path.basename(f)[:-4])
hc = read(f'{T}/herb_chem.tsv')
have = {(m, c) for m, c, _ in links}
extra = {(m, c, recs[c][0]) for c in recs for m in (x.strip() for x in recs[c][4].split(',')) if m in herbs and (m, c) not in have}
check('herb_chem.tsv equals the medChemInfo triples of the herb records plus the chemMedCd links of the compound records', set(map(tuple, hc[['medCd', 'chemCd', 'chemName']].values)) == links | extra,
      f'{len(links)} links in herb records, {len(extra)} added from compound records, {len({l[0] for l in links | extra})} herbs')
ch = read(f'{T}/chem.tsv')
check('chem.tsv equals the parsable compound records', {r[0]: tuple(r[1:]) for r in ch[['chemCd', 'name', 'cformula', 'mweight', 'clss', 'chemMedCd']].values} == recs,
      f'{len(recs)} records')

linked = {l[1] for l in links}
files = {os.path.basename(f)[:-4] for f in glob.glob(f'{ROOT}/chem/*.xml')}
expected_missing = {c for c in linked if c not in files or c in broken or c in empty}
check('linked compounds without a record = linked codes with a missing, unparsable or empty file', linked - set(recs) == expected_missing,
      f'missing {sorted(linked - files)}, unparsable {sorted(broken & linked)}, empty {sorted(empty & linked)}')
raise SystemExit(0 if ok else 1)
