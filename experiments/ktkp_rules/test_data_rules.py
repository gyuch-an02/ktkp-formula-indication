#!/usr/bin/env python3
"""Hand-example tests of the data-side rules: the dose parser (build_tables.py), the lineage name rule (lineage_split.py),
the disease-name match rule (analysis_static.py), the compound links and the herb property reader H1 (step3_models.py),
the raw-input manifest, the IPC classes of a disease (DESIGN 6-4). No raw data needed except where a test says so; a few seconds.

    python test_data_rules.py     (exit code 1 on any failure)
"""
import sys

import ktkp_parse as kp

checks = []


def check(name, ok):
    checks.append((name, bool(ok)))


# ---------------------------------------------------------------- A04 / D4: dose parser
pd_ = kp.parse_dose
check('dose: single g', pd_('3.75 g') == (3.75, 'g'))
check("dose: 'a - b g' is the midpoint, as 'a g - b g'", pd_('3.75 - 11.25 g') == pd_('3.75 g - 11.25 g') == (7.5, 'range'))
check('dose: range with ~ and a tight dash', pd_('3 ~ 5 g') == pd_('3-5 g') == (4.0, 'range'))
check("dose: '(또는 ...)' alternative takes the dose stated before the parenthesis", pd_('22.5 g (또는 책에 따라 2.25 g)') == (22.5, 'g'))
check('dose: alternative after a range', pd_('3 g - 5 g (또는 책에 따라 37.5 g)') == (4.0, 'range'))
check('dose: other multi-value texts keep the mean of all g numbers (unchanged category)', pd_('4.5 g 또는 3.75 g') == (4.125, 'range') and pd_('11.25 g - 18.75 g 또는 37.5 g')[0] == (11.25 + 18.75 + 37.5) / 3)
check("dose: a note in parentheses that does not start with '또는' is not an alternative", pd_('3 g (여름에는 많이 사용)') == (3.0, 'g'))
check('dose: volume in parentheses next to g', pd_('15 g (0.18 L)') == (15.0, 'g'))
check('dose: non-gram units and descriptions are not doses', pd_('10 매(枚)') == (None, 'other_unit') and pd_('1 자밤(字)') == (None, 'other_unit') and pd_('적당량')[1] == 'small'
      and pd_('같은 양')[1] == 'equal' and pd_('절반')[1] == 'half' and pd_(None) == (None, 'none'))
check("dose: range in a non-gram unit is not read as grams", pd_('3 - 7 알(粒)') == (None, 'other_unit'))

# ---------------------------------------------------------------- DESIGN 6-4: disease -> IPC A61P classes
ic = kp.ipc_classes
check('IPC: every A61P subgroup of the field, normalised and sorted', ic('A61P 17/04, A61P 17/02') == ['A61P 17/02', 'A61P 17/04']
      and ic('A61P 9/00') == ['A61P 9/00'] and ic('A61P 1/4') == ['A61P 1/04'])
check('IPC: a repeated subgroup is one class; groups of different main groups are kept', ic('A61P 19/02, A61P 21/00, A61P 19/02') == ['A61P 19/02', 'A61P 21/00'])
check("IPC: a bare 'A61P' (no group) is the one class 'A61P'; an empty field has none", ic('A61P') == ['A61P'] and ic('') == [] and ic(None) == [])
check('IPC: A61P 43/00 (the catch-all of KTKP) is a class like any other', ic('A61P 43/00') == ['A61P 43/00'])

# ---------------------------------------------------------------- A05 / D5: lineage name rule
import numpy as np
import pandas as pd
import lineage_split as ls


def lineage_of(names):
    f = pd.DataFrame(dict(preCd=[f'P{i}' for i in range(len(names))], base_name=names))
    return ls.lineages(f, (np.zeros(0, int), np.zeros(0, int), np.zeros(0), np.zeros(0, int)), 0.8)


lk = lineage_of(['사물탕', '사물탕가미방', '가미사물탕', '사물탕가감', '사물탕가감방', '가감사물탕', '사군자탕', '사군자탕가미'])
check('lineage: X, 가미X, X가미방, X가감, X가감방, 가감X form one lineage', len({lk[0], lk[1], lk[2], lk[3], lk[4], lk[5]}) == 1)
check('lineage: X가미 links to X, and does not join another family', lk[7] == lk[6] != lk[0])
lk = lineage_of(['사물탕', '설씨 가미사물탕', '가미방', '가미'])
check('lineage: a leading author token is not handled (decision D5); a bare 가미 name has no stem', len(set(lk)) == 4)
check("lineage: stems('사물탕가미방') = ['사물탕'], stems('가미사물탕') = ['사물탕'], stems('사물탕') = []", ls.stems('사물탕가미방') == ['사물탕'] and ls.stems('가미사물탕') == ['사물탕'] and ls.stems('사물탕') == [])

# ---------------------------------------------------------------- A06 / D6: disease-name match rule
mono = [('경풍(驚風)', 0), ('경풍(痙風)', 1), ('두통(頭痛)', 2), ('편두통(偏頭痛)', 3), ('구창(口瘡)', 4), ('한글만', 5), ('결가(結痂)', 6), ('가(痂)', 6), ('복통(腹痛)', 7)]
mt = kp.name_matcher(mono, 2)
check('name rule: same Hangul, different hanja (驚風 / 痙風) do not match', mt(['경풍(驚風)']) == {0} and mt(['경풍(痙風)']) == {1})
check('name rule: 頭痛 matches 偏頭痛 and itself (containment, shorter >= 2 characters)', mt(['두통(頭痛)']) == {2, 3} and mt(['편두통(偏頭痛)']) == {2, 3})
check('name rule: a name without hanja is compared on its Hangul core; so is a monograph name without hanja', mt(['경풍']) == {0, 1} and mt(['한글만(漢字)']) == {5})
check('name rule: a one-character name matches only an equal name', mt(['痛(통)']) == set() and mt(['가(痂)']) == {6})
check('name rule: aliases of the monograph side count (결가 and 가 are both position 6)', mt(['결가(結痂)']) == {6})
check('name rule: forms of a name', kp.name_forms('경풍(驚風)') == ('경풍', '驚風') and kp.name_forms('한글만') == ('한글만', '') and kp.name_forms('고(abc)') == ('고', ''))

# ---------------------------------------------------------------- A10 / D8: H1 (herb properties)
NAMES = ['cold', 'cool', 'neutral', 'warm', 'hot'] + ['xin', 'gan', 'suan', 'ku', 'xian', 'dan', 'se'] + ['liver', 'lung', 'spleen', 'stomach', 'kidney', 'heart', 'large_intestine', 'bladder', 'gallbladder', 'small_intestine', 'pericardium', 'sanjiao']


def on(t, a=''):
    return {n for n, v in zip(NAMES, kp.props_row(t, a)) if v}


check('H1: 냉(冷) is cold, 난(暖) is warm', on('감(甘), 냉(冷)') == {'gan', 'cold'} and on('난(暖)') == {'warm'})
check('H1: 양(凉) is cool, not cold; 한(寒) cold; 평(平) neutral; 온(溫) warm; 열(熱) hot', on('양(凉)') == {'cool'} and on('한(寒)') == {'cold'} and on('평(平)') == {'neutral'} and on('온(溫)') == {'warm'} and on('열(熱)') == {'hot'})
check('H1: simplified and variant characters map to the traditional forms (温 热 咸 涩 澀)', on('온(温)') == {'warm'} and on('열(热)') == {'hot'} and on('함(咸)') == {'xian'} and on('삽(涩)') == on('삽(澀)') == on('삽(澁)') == {'se'})
check('H1: tastes', on('신(辛), 감(甘), 산(酸), 고(苦), 함(鹹), 담(淡)') == {'xin', 'gan', 'suan', 'ku', 'xian', 'dan'})
check('H1: meridians incl. variants (肾 胆 肠 干) and 心包 does not count as 心', on('', '신(肾), 담(胆), 간(干)') == {'kidney', 'gallbladder', 'liver'} and on('', '심포(心包)') == {'pericardium'} and on('', '심(心), 소장(小腸)') == {'heart', 'small_intestine'} and on('', '대장(大腸)') == {'large_intestine'})
check('H1: a text without any of the characters is all zero', on('무독(無毒)', '') == set())

# ---------------------------------------------------------------- A09 / D7: herb -> compound links, union of both directions
herb_links = {('M1', 'C1', 'name from herb record'), ('M2', 'C2', 'n2')}
chem_records = {'C1': {'name': 'compound C1', 'chemMedCd': 'M1,M3'}, 'C3': {'name': 'compound C3', 'chemMedCd': 'M1, M9'}, 'C4': {'name': 'c4'}}
u = kp.union_links(herb_links, chem_records, {'M1', 'M2', 'M3'})
check('links: herb-record links are kept, compound-record links are added (herbs without a herb record dropped), duplicates once',
      u == [('M1', 'C1', 'name from herb record'), ('M1', 'C3', 'compound C3'), ('M2', 'C2', 'n2'), ('M3', 'C1', 'compound C1')])
check('links: the herb-record name wins when both directions list a pair; a record without chemMedCd adds nothing',
      ('M1', 'C1', 'compound C1') not in u and not any(c == 'C4' for _, c, _ in u))

# ---------------------------------------------------------------- P13: raw-input manifest; P09: stateless family split
import tempfile
from pathlib import Path
import raw_manifest as rm

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    for rel, body in (('pre/P1.xml', 'a'), ('pre/P2.xml', 'b'), ('mat/M1.xml', 'c'), ('discd_api.txt', 'D1'), ('pubchem/name/x.json', '{}')):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(body)
    rm.write(root)

    def stops(group):
        try:
            rm.check(group, root)
            return False
        except SystemExit as e:
            return str(e)
    check('manifest: an unchanged raw directory passes', stops('ktkp') is False and stops('pubchem') is False)
    (root / 'pre/P2.xml').write_text('changed')
    r = stops('ktkp')
    check('manifest: a changed raw file stops the run (and names it)', r and 'changed: pre/P2.xml' in r and stops('pubchem') is False)
    (root / 'pre/P2.xml').write_text('b'); (root / 'pre/P3.xml').write_text('new')
    r = stops('ktkp')
    check('manifest: a raw file that is not in the manifest stops the run', r and 'not in the manifest: pre/P3.xml' in r)
    (root / 'pre/P3.xml').unlink(); (root / 'mat/M1.xml').unlink()
    r = stops('ktkp')
    check('manifest: a file of the manifest missing on disk stops the run', r and 'missing on disk: mat/M1.xml' in r)
    (root / 'MANIFEST.sha256').unlink()
    check('manifest: a missing manifest stops the run', bool(stops('ktkp')))
if (rm.ROOT / 'MANIFEST.sha256').exists():
    check('manifest: the raw files of the study equal data/ktkp_api/MANIFEST.sha256', rm.check('ktkp') is None and rm.check('pubchem') is None)
fam = [f'가{i}탕' for i in range(200)]
check('family split: a hash of the name only (the same families give the same sides whatever else is in the list)',
      list(ls.split_of(fam[:50], 'family')) == list(ls.split_of(fam, 'family'))[:50] and 0.1 < (ls.split_of(fam, 'family') == 'test').mean() < 0.3)

# ---------------------------------------------------------------- DESIGN 6-4: the IPC label level on the real tables (analysis_static --ipc; seconds)
import subprocess
_ipc = subprocess.run([sys.executable, '-c', """
import sys, collections, json
sys.argv.append('--ipc')
import analysis_static as a, pandas as pd
T = a.T
dis = pd.read_csv(f'{T}/disease.tsv', sep='\\t', dtype=str, keep_default_na=False)
cls = {c: set(v.split('|')) - {''} for c, v in zip(dis.disCd, dis.ipc)}
fi = pd.read_csv(f'{T}/formula_ind.tsv', sep='\\t', dtype=str, keep_default_na=False)
hi = pd.read_csv(f'{T}/herb_ind.tsv', sep='\\t', dtype=str, keep_default_na=False)
want_f = collections.defaultdict(set)
for p, d in zip(fi.preCd, fi.disCd):
    want_f[p] |= cls[d]
want_h = collections.defaultdict(set)
for m, d in zip(hi.medCd, hi.disCd):
    want_h[m] |= cls[d]
codes = list(a.dis.disCd)
got_f = all({codes[i] for i in a.ind_of[p]} == want_f[p] for p in a.AF.preCd)
got_h = all({codes[a.HD[j]] for j in a.Hd[a.herb_idx[m]].nonzero()[0]} == want_h[m] for m in want_h if m in a.herb_idx)
print(json.dumps(dict(label=a.LABEL, nF=a.nF, every_disease_has_a_class=all(bool(v) for v in cls.values()), formulas=got_f, herbs=got_h,
                      all_classes=all(c == 'A61P' or c.startswith('A61P ') for c in codes))))
"""], capture_output=True, text=True, cwd=str(__import__('pathlib').Path(__file__).resolve().parent))
try:
    _r = __import__('json').loads(_ipc.stdout.strip().splitlines()[-1])
except Exception:
    _r = {}
check('IPC level on the real tables: analysis_static --ipc reads every formula indication and herb monograph indication as the union of the IPC classes of '
      'its diseases (disease.tsv ipc, the reader ktkp_parse.ipc_classes), every disease has a class and the analysis set keeps all 18,138 formulas',
      _r.get('label') == 'ipc' and _r.get('formulas') and _r.get('herbs') and _r.get('every_disease_has_a_class') and _r.get('all_classes') and _r.get('nF') == 18138)

if __name__ == '__main__':
    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print('PASS' if ok else 'FAIL', n)
    print(f'{len(checks) - len(bad)}/{len(checks)} passed')
    sys.exit(1 if bad else 0)
