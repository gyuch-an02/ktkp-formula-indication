#!/usr/bin/env python3
"""Pure text rules of the KTKP tables (no data, no I/O): the dose parser of build_tables.py, the herb property reader H1 of
step3_models.py and the disease-name matcher of analysis_static.py. Imported by those scripts and by test_data_rules.py."""
import re
import unicodedata
from collections import defaultdict

import numpy as np

# ---------------------------------------------------------------- dose items of preMed (build_tables.py)
ITEM = re.compile(r'^([^()]+\([^()]*\)[A-Za-z]?)(?:\((.*)\))?$')
RANGE = re.compile(r'^\s*([\d.]+)\s*(?:g\s*)?[-~–]\s*([\d.]+)\s*g\s*$')       # 'a g - b g' and 'a - b g'
ALTERNATIVE = re.compile(r'\s*\(또는[^()]*\)\s*$')                            # '22.5 g (또는 책에 따라 2.25 g)'
NOT_GRAM = re.compile(r'개|마리|잔|cm|사발|냥|돈|근|되|홉')


def split_commas(s):
    out, depth, cur = [], 0, ''
    for ch in s:
        depth += ch == '('
        depth -= ch == ')'
        if ch == ',' and depth == 0:
            out.append(cur); cur = ''
        else:
            cur += ch
    out.append(cur)
    return [x.strip() for x in out if x.strip()]


def parse_dose(txt):
    """(dose in g, kind) of the dose text of one preMed item. A range is its midpoint whichever unit placement ('a g - b g' or
    'a - b g'); a parenthesised alternative '(또는 ...)' is dropped, so the dose stated before it counts. Every other text with
    several g numbers (e.g. 'a g 또는 b g', seasonal doses) keeps the earlier rule: the mean of all g numbers, kind 'range'."""
    if txt is None:
        return None, 'none'
    t = ALTERNATIVE.sub('', txt.replace('\xa0', ' '))
    if '같은' in t:
        return None, 'equal'
    if '절반' in t:
        return None, 'half'
    if re.search(r'소량|적당량|약간', t):
        return None, 'small'
    m = RANGE.match(t)
    if m and not NOT_GRAM.search(t):
        return (float(m.group(1)) + float(m.group(2))) / 2, 'range'
    gs = re.findall(r'([\d.]+)\s*g\b', t)
    if gs and not NOT_GRAM.search(t):
        v = [float(x) for x in gs]
        return float(np.mean(v)), ('g' if len(v) == 1 else 'range')
    return None, 'other_unit'


# ---------------------------------------------------------------- disease-name match rule (analysis_static.py, levels L2 and L3)
CJK = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]')


def name_forms(name):
    """(Hangul core, hanja) of a disease name 'Hangul(Hanja)': the text before the first '(' and the first parenthesis when it holds
    Chinese characters ('' when the name has none)."""
    n = unicodedata.normalize('NFKC', name or '')
    m = re.search(r'\(([^()]*)\)', n)
    return n.split('(')[0].strip(), (m.group(1).strip() if m and CJK.search(m.group(1)) else '')


def containment_matcher(items, minlen):
    """items: (key, position) pairs. find(q) = positions of the keys equal to q, containing q or contained in q; containment only
    when the shorter of the two has at least minlen characters (an equal key always matches)."""
    exact, sub = defaultdict(set), defaultdict(set)
    for c, pos in items:
        exact[c].add(pos)
        for i in range(len(c)):
            for j in range(i + minlen, len(c) + 1):
                sub[c[i:j]].add(pos)

    def find(q):
        res = set(exact.get(q, ()))
        if len(q) >= minlen:
            res |= sub.get(q, set())
            for i in range(len(q)):
                for j in range(i + minlen, len(q) + 1):                  # every substring of q, suffixes included
                    res |= exact.get(q[i:j], set())
        return res
    return find


def name_matcher(items, minlen):
    """items: (name, position) pairs of the monograph side (a disease name or one of its aliases). Returns match(names) = the
    positions matched by any of the query names. Two names are compared on their hanja when both have hanja, on their Hangul
    cores otherwise (a Hangul homograph such as 경풍 = 驚風 / 痙風 does not match across different hanja)."""
    forms = [(name_forms(n), pos) for n, pos in items]
    by_hanja = containment_matcher([(hj, p) for (hg, hj), p in forms if hj], minlen)
    by_hangul = containment_matcher([(hg, p) for (hg, hj), p in forms if hg], minlen)
    by_hangul_only = containment_matcher([(hg, p) for (hg, hj), p in forms if hg and not hj], minlen)   # monograph names without hanja

    def match(names):
        res = set()
        for n in names:
            hg, hj = name_forms(n)
            if hj:
                res |= by_hanja(hj) | (by_hangul_only(hg) if hg else set())
            elif hg:
                res |= by_hangul(hg)
        return res
    return match


# ---------------------------------------------------------------- herb properties H1 (step3_models.py)
# Characters of the herb records that the reader maps to the form it reads: 冷 (cold) is 寒, 暖 (warm) is 溫; simplified and variant forms
# (found in the records: 咸 澀 干; known simplified forms: 温 热 涩 肾 胆 肠) become the traditional form the reader looks for (澁 is its taste 'se').
VARIANTS = str.maketrans({'冷': '寒', '暖': '溫', '温': '溫', '热': '熱', '咸': '鹹', '涩': '澁', '澀': '澁', '肾': '腎', '胆': '膽', '肠': '腸', '干': '肝'})
TEMP_CHARS = ('寒', '凉涼', '平', '溫', '熱')                                       # cold cool neutral warm hot ('凉' and '涼' are one value)
TASTE_CHARS = '辛甘酸苦鹹淡澁'                                                       # xin gan suan ku xian dan se
MERIDIANS = ('肝', '肺', '脾', '胃', '腎', '心', '大腸', '膀胱', '膽', '小腸', '心包', '三焦')


def props_row(tmprmnt, act_part):
    """H1 row of a herb from its temperament/taste text and its acting-part text: 5 temperatures, 7 tastes, 12 meridians (0/1).
    A meridian 心 does not count where the text only has 心包."""
    t = unicodedata.normalize('NFKC', tmprmnt or '').translate(VARIANTS)
    a = unicodedata.normalize('NFKC', act_part or '').translate(VARIANTS)
    a_no_pericardium = a.replace('心包', '')
    return ([any(c in t for c in cs) for cs in TEMP_CHARS] + [c in t for c in TASTE_CHARS]
            + [(m in a_no_pericardium if m == '心' else m in a) for m in MERIDIANS])


# ---------------------------------------------------------------- herb -> compound links (build_tables.py)
def union_links(herb_links, chem_records, herbs):
    """(medCd, chemCd, chemName) triples of the union of both KTKP link directions: herb_links = triples listed in the herb
    records (kept as they are); chem_records = {chemCd: record with 'name' and 'chemMedCd' (comma-separated herb codes)} adds the
    herbs the compound records list. Only herbs in `herbs` (those with a herb record) are kept. Returns the sorted unique triples."""
    out = {(m, c) for m, c, _ in herb_links}
    triples = {(m, c, n) for m, c, n in herb_links}
    for c, rec in chem_records.items():
        for m in (x.strip() for x in rec.get('chemMedCd', '').split(',')):
            if m and m in herbs and (m, c) not in out:
                out.add((m, c)); triples.add((m, c, rec.get('name', '')))
    return sorted(triples)


# ---------------------------------------------------------------- disease -> IPC A61P classes (DESIGN 6-4; build_tables.py)
IPC_GROUP = re.compile(r'A61P\s*(\d+)\s*/\s*(\d+)')


def ipc_classes(raw):
    """The IPC classes of a KTKP disease record's disIpcCd: every A61P subgroup it lists ('A61P 17/02, A61P 17/04' ->
    ['A61P 17/02', 'A61P 17/04']; groups normalised as int/two digits, sorted, unique); a field that names A61P without a group is the
    one class 'A61P'; an empty field has none."""
    groups = sorted({(int(a), int(b)) for a, b in IPC_GROUP.findall(raw or '')})
    if groups:
        return [f'A61P {a}/{b:02d}' for a, b in groups]
    return ['A61P'] if 'A61P' in (raw or '') else []
