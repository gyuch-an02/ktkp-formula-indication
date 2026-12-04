#!/usr/bin/env python3
"""Build the KTKP rule-study tables from the raw OpenAPI XML (no network, non-interactive).

    python build_tables.py [--out DIR]     writes DIR (default data/ktkp_api/tables) and prints coverage_summary.json

Reads data/ktkp_api/{list_pre,pre,mat,chem,dis,list_dis}/ and data/ktkp_api/discd_api.txt; first checks them against the
tracked manifest data/ktkp_api/MANIFEST.sha256 (raw_manifest.py) and stops on any difference. The tables are a function of
those files and of this code alone: it reads none of its own earlier output (the name-family split is a hash of the family name,
lineage_split.split_of). It is the only writer of the tables, including the split tables (split*.tsv, formula_lineage.tsv)
and coverage_summary.json; `python lineage_split.py` only checks them.
"""
import argparse, glob, json, os, re, sys, unicodedata, collections
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from pathlib import Path
import raw_manifest
from ktkp_parse import ITEM, ipc_classes, parse_dose, split_commas, union_links

ROOT = str(Path(__file__).resolve().parents[2] / 'data' / 'ktkp_api')   # <repository>/data/ktkp_api
ap = argparse.ArgumentParser(description='Build the KTKP tables from the raw XML.')
ap.add_argument('--out', default=f'{ROOT}/tables', help='output directory (default data/ktkp_api/tables)')
OUT = ap.parse_args().out
raw_manifest.check('ktkp', ROOT)
os.makedirs(OUT, exist_ok=True)
NFKC = lambda s: unicodedata.normalize('NFKC', s or '')
bad_files = collections.Counter()


def read_xml(path, kind):
    try:
        return ET.parse(path).getroot()
    except Exception:
        bad_files[kind] += 1
        return None


def flat(it):
    return {c.tag: (c.text or '').strip() for c in it if len(c) == 0}


def nested(it, grp, child, keys):
    g = it.find(grp)
    if g is None:
        return []
    return [tuple((x.findtext(k) or '').strip() for k in keys) for x in g.findall(child)]


# ---------------------------------------------------------------- load raw
lp = []
for f in sorted(glob.glob(f'{ROOT}/list_pre/p*.xml')):
    r = read_xml(f, 'list_pre')
    if r is not None:
        lp += [flat(it) for it in r.iter('item')]
lp = {r['preCd']: r for r in lp}

pre, pre_empty = {}, 0
for f in sorted(glob.glob(f'{ROOT}/pre/P*.xml')):
    r = read_xml(f, 'pre')
    if r is None:
        continue
    it = r.find('.//item')
    if it is None:
        pre_empty += 1
        continue
    d = flat(it)
    pre[d['preCd']] = d

mat = {}
for f in sorted(glob.glob(f'{ROOT}/mat/M*.xml')):
    r = read_xml(f, 'mat')
    if r is None:
        continue
    it = r.find('.//item')
    if it is None:
        continue
    m = flat(it)
    m['dis'] = nested(it, 'medDisInfos', 'medDisInfo', ('disCd', 'disName'))
    m['eft'] = nested(it, 'medEftInfos', 'medEftInfo', ('eftCd', 'eftName', 'eftDesc'))
    m['pre'] = nested(it, 'medPreInfos', 'medPreInfo', ('preCd', 'preName'))
    m['chem'] = nested(it, 'medChemInfos', 'medChemInfo', ('chemCd', 'chemName'))
    mat[m['medCd']] = m

chem = {}                                  # compound detail records (chem phase of collect.py)
for f in sorted(glob.glob(f'{ROOT}/chem/*.xml')):
    r = read_xml(f, 'chem')
    it = r.find('.//item') if r is not None else None
    if it is not None:
        d = flat(it)
        chem[d['chemCd']] = d

dis = {}
for f in sorted(glob.glob(f'{ROOT}/dis/D*.xml')):
    r = read_xml(f, 'dis')
    if r is None:
        continue
    it = r.find('.//item')
    if it is None:
        continue
    d = flat(it)
    dis[d['disCd']] = d

list_dis = {}
for f in sorted(glob.glob(f'{ROOT}/list_dis/*.xml')):
    r = read_xml(f, 'list_dis')
    if r is not None:
        for it in r.iter('item'):
            d = flat(it)
            list_dis[d['disCd']] = d
if os.path.exists(f'{ROOT}/discd_api.txt'):
    for l in open(f'{ROOT}/discd_api.txt'):
        c = l.strip()
        if re.fullmatch(r'D\d+', c):
            list_dis.setdefault(c, {'disCd': c})
all_dis_codes = set(list_dis) | set(dis)

# ---------------------------------------------------------------- names / books
def base_name(nm):
    """Korean part before '(' with trailing A/B/C... letters removed (hanja dropped)."""
    nm = NFKC(nm).strip()
    b = nm.split('(')[0].strip()
    return re.sub(r'[A-Za-z]+$', '', b).strip()


def core_name(nm):
    return NFKC(nm).split('(')[0].strip()


def parse_year(dt):
    dt = (dt or '').strip()
    m = re.match(r'(\d{4})', dt)
    if m:
        return int(m.group(1))
    m = re.match(r'(\d+)세기(초|중|말)?', dt)
    if m:  # century note -> approximate midpoint (flagged by year_src)
        c = int(m.group(1)); off = {'초': 10, '중': 50, '말': 90, None: 50}[m.group(2)]
        return (c - 1) * 100 + off
    return None


def parse_books(s):
    """list_pre preSrcBook = Korean units, then romanised names. Last Korean unit = primary book;
    earlier units are cited sources. Book key = hanja inside the first '(...)' of a unit (NFKC),
    or the unit text when it has none (modern Hangul-only titles)."""
    s = NFKC(s).replace('))', ')')
    toks = s.split(' ')
    i = next((k for k, t in enumerate(toks) if re.match(r'[A-Za-z]', t)), len(toks))
    kor = ' '.join(toks[:i]).strip()
    units = re.split(r'(?<=\))\s+', kor) if ')' in kor else [kor]
    keys = []
    for u in units:
        m = re.search(r'\(([^()]*)\)', u)
        k = m.group(1).replace('剂', '劑') if m else u
        k = k.split('-')[0].strip()   # edition qualifier after '-'
        keys.append((k, u.split('(')[0].strip()))
    return keys


# books -----------------------------------------------------------------
lp_books = {c: parse_books(r['preSrcBook']) for c, r in lp.items()}
book_year_obs = collections.defaultdict(list)
for c, r in lp.items():
    ks = lp_books[c]
    y = parse_year(r['preSrcBookDt'])
    if ks and y:
        book_year_obs[ks[-1][0]].append(y)
book_year = {k: collections.Counter(v).most_common(1)[0][0] for k, v in book_year_obs.items()}
book_name = {}
_nm = collections.defaultdict(collections.Counter)
for ks in lp_books.values():
    for k, n in ks:
        if not re.search(r'[一-鿿]', n):
            _nm[k][n] += 1
for k, cnt in _nm.items():
    book_name[k] = cnt.most_common(1)[0][0]

KOREAN_CLASSICAL = {'東醫寶鑑', '方藥合編'}   # rule: classical Korean books (fixed list of two) ...


def book_class(key, year):
    # ... plus any book whose edition year is >= 1900 (modern Korean-language compilations)
    if key in KOREAN_CLASSICAL or (year is not None and year >= 1900):
        return 'Korean'
    return 'Chinese'


# ---------------------------------------------------------------- herbs
name2codes = collections.defaultdict(list)
for c, m in mat.items():
    name2codes[NFKC(m['medNm'])].append(c)
name2code = {n: v[0] for n, v in name2codes.items() if len(v) == 1}   # ambiguous names skipped
n_ambig = sum(1 for v in name2codes.values() if len(v) > 1)

inv = collections.defaultdict(set)     # medPreInfos inverted: preCd -> herbs
for c, m in mat.items():
    for p, _ in m['pre']:
        inv[p].add(c)

# dose parser: ktkp_parse.parse_dose ---------------------------------------------
dose_rows = {}    # preCd -> {medCd: (dose, kind)}
detail_items = {}  # preCd -> n parsed items
for p, d in pre.items():
    rows = {}
    n = 0
    for it in split_commas(NFKC(d.get('preMed', ''))):
        m = ITEM.match(it)
        if not m:
            continue
        n += 1
        nm, dose = m.groups()
        c = name2code.get(NFKC(nm))
        if c:
            rows[c] = parse_dose(dose)
    dose_rows[p] = rows
    detail_items[p] = n

# composition ------------------------------------------------------------
fh = []   # (preCd, medCd, dose, kind, src)
comp = {}
for p, r in lp.items():
    s_inv = inv.get(p, set())
    s_cd = {x for x in pre.get(p, {}).get('preMedCd', '').split(',') if x}
    s_nm = {name2code[NFKC(t)] for t in r['preMed'].split()
            if re.match(r'[가-힣]', t) and NFKC(t) in name2code}
    allh = s_inv | s_cd | s_nm
    comp[p] = (allh, s_inv, s_cd, s_nm)
    for h in sorted(allh):
        src = ''.join(k for k, s in (('i', s_inv), ('c', s_cd), ('n', s_nm)) if h in s)
        dv, dk = dose_rows.get(p, {}).get(h, (None, 'nodetail' if p not in pre else 'none'))
        fh.append((p, h, dv, dk, src))
formula_herb = pd.DataFrame(fh, columns=['preCd', 'medCd', 'dose_g', 'dose_kind', 'comp_src'])
formula_herb.to_csv(f'{OUT}/formula_herb.tsv', sep='\t', index=False)

# ---------------------------------------------------------------- indications
dis_inv = collections.defaultdict(set)
for c, d in dis.items():
    for p in d.get('disPreCd', '').split(','):
        if p.strip():
            dis_inv[p.strip()].add(c)
dis_complete = bool(all_dis_codes) and set(dis) >= set(list_dis) and len(list_dis) > 0
fi = []
for p in lp:
    a = {x for x in pre.get(p, {}).get('preDisCd', '').split(',') if x}
    b = dis_inv.get(p, set())
    for c in sorted(a | b):
        fi.append((p, c, 'both' if c in a and c in b else ('pre' if c in a else 'dis')))
formula_ind = pd.DataFrame(fi, columns=['preCd', 'disCd', 'src'])
formula_ind.to_csv(f'{OUT}/formula_ind.tsv', sep='\t', index=False)
nind = formula_ind.groupby('preCd').size()
nind_pre = formula_ind[formula_ind.src != 'dis'].groupby('preCd').size()

# consistency: detail preDisCd vs inverted disPreCd (restricted to fetched diseases)
incons = 0
for p, d in pre.items():
    a = {x for x in d.get('preDisCd', '').split(',') if x} & set(dis)
    if a != dis_inv.get(p, set()):
        incons += 1

# ---------------------------------------------------------------- formula table
rows = []
for p, r in lp.items():
    d = pre.get(p)
    name = NFKC(d['preNm']) if d and d.get('preNm') else NFKC(r['preNm'].split(' ')[0])
    ks = lp_books[p]
    prim = ks[-1][0] if ks else ''
    yp = parse_year(r['preSrcBookDt']) or book_year.get(prim)
    ys = [yp] if yp else []
    ys += [book_year[k] for k, _ in ks[:-1] if k in book_year]
    allh, s_inv, s_cd, s_nm = comp[p]
    inmat = [h for h in allh if h in mat]
    dr = dose_rows.get(p, {})
    fully = bool(d and d.get('preMed') and inmat and detail_items.get(p) == len(dr)
                 and all(h in dr and dr[h][0] is not None for h in inmat))
    rows.append(dict(
        preCd=p, name=name, base_name=base_name(name),
        primary_book=prim, primary_book_name=book_name.get(prim, prim),
        books=';'.join(k for k, _ in ks), n_books=len(ks),
        year_primary=yp, earliest_year=min(ys) if ys else None,
        year_src='stated' if parse_year(r['preSrcBookDt']) and re.match(r'\d{4}', r['preSrcBookDt']) else
        ('century' if parse_year(r['preSrcBookDt']) else ('book_map' if yp else 'none')),
        book_class=book_class(prim, yp),
        n_herbs=len(allh), n_herbs_in_mat=len(inmat),
        n_herbs_dosed=sum(1 for h in allh if dr.get(h, (None,))[0] is not None),
        fully_dosed=int(fully), has_detail=int(d is not None),
        n_ind=int(nind.get(p, 0)), n_ind_pre=int(nind_pre.get(p, 0)),
        ind_known=int(d is not None or dis_complete),
    ))
formula = pd.DataFrame(rows)
formula.to_csv(f'{OUT}/formula.tsv', sep='\t', index=False)

# ---------------------------------------------------------------- herb tables
hr, he, hi = [], [], []
src_key = lambda s: (re.search(r'\(([^()]*)\)', NFKC(s)) or [None, ''])[1].split('-')[0] if s else ''
for c, m in mat.items():
    sb = m.get('medDisSrcBook', '')
    sk = src_key(sb)
    sy = parse_year(re.findall(r'\((\d+)\)\s*$', sb)[0]) if re.findall(r'\((\d+)\)\s*$', sb) else None
    hr.append(dict(medCd=c, name=m['medNm'], core_name=core_name(m['medNm']),
                   tmprmnt=m.get('tmprmnt', ''), actPart=m.get('actPart', ''), famNm=m.get('famNm', ''),
                   scinNm=re.sub('<[^>]+>', '', m.get('scinNm', '')),
                   mono_book=sb, mono_book_key=sk, mono_year=sy,
                   n_mono_ind=len({x[0] for x in m['dis']}), n_eft=len(m['eft']),
                   n_formulas=len(m['pre'])))
    for dcd, dn in m['dis']:
        if dcd:
            hi.append((c, dcd))
    for e in m['eft']:
        he.append((c,) + e)
herb = pd.DataFrame(hr)
herb.to_csv(f'{OUT}/herb.tsv', sep='\t', index=False)
herb_ind = pd.DataFrame(sorted(set(hi)), columns=['medCd', 'disCd'])
herb_ind.to_csv(f'{OUT}/herb_ind.tsv', sep='\t', index=False)
pd.DataFrame(he, columns=['medCd', 'eftCd', 'eftName', 'eftDesc']).to_csv(f'{OUT}/herb_eft.tsv', sep='\t', index=False)
# herb-compound links: the union of the links listed in each herb record and in each compound record (chemMedCd), and the compound attributes from the compound records
# (name, molecular formula, molecular weight, class; no structures in KTKP; the bioactivity text is not kept)
from_herbs = {(c, cc, cn) for c, m in mat.items() for cc, cn in m['chem'] if cc}
herb_chem = pd.DataFrame(union_links(from_herbs, chem, set(mat)), columns=['medCd', 'chemCd', 'chemName'])   # herb records + compound records (chemMedCd)
herb_chem.to_csv(f'{OUT}/herb_chem.tsv', sep='\t', index=False)
pd.DataFrame([{k: d.get(k, '') for k in ('chemCd', 'name', 'cformula', 'mweight', 'clss', 'chemMedCd')} for d in chem.values()]
             ).sort_values('chemCd').to_csv(f'{OUT}/chem.tsv', sep='\t', index=False)

# ---------------------------------------------------------------- disease table
names = {}
for c, d in list_dis.items():
    if d.get('disNm'):
        names[c] = d['disNm']
for c, d in dis.items():
    if d.get('disNm'):
        names[c] = d['disNm']
for p, d in pre.items():
    cs, ns = d.get('preDisCd', '').split(','), d.get('preDis', '').split(',')
    if len(cs) == len(ns):
        for c, n in zip(cs, ns):
            if c:
                names.setdefault(c, n.strip())
for m in mat.values():
    for c, n in m['dis']:
        if c:
            names.setdefault(c, n)
codes = sorted(set(names) | all_dis_codes | set(formula_ind.disCd) | set(herb_ind.disCd))
disease = pd.DataFrame(dict(
    disCd=codes,
    name=[names.get(c, '') for c in codes],
    aliases=['|'.join(x.strip() for x in dis.get(c, {}).get('disAlisNm', '').split(',') if x.strip()) for c in codes],
    west=[dis.get(c, {}).get('westDis', '') for c in codes],
    fetched=[int(c in dis) for c in codes],
    ipc=['|'.join(ipc_classes(dis.get(c, {}).get('disIpcCd', ''))) for c in codes]))    # IPC A61P classes of the record (DESIGN 6-4)
disease.to_csv(f'{OUT}/disease.tsv', sep='\t', index=False)

# ---------------------------------------------------------------- split (name-family level, secondary column split_family)
import lineage_split
fams = sorted({f for f in formula.base_name if f})
split = pd.DataFrame(dict(family=fams, split=lineage_split.split_of(fams, 'family')))     # stateless: a hash of the family name
split.to_csv(f'{OUT}/split.tsv', sep='\t', index=False)

cov = collections.OrderedDict()
# ---------------------------------------------------------------- lineage split (steps 1-3)
# Rule (lineage, split_lineage: herb-set Jaccard >= 0.8 on all formula pairs; lineage09 / split_lineage09: >= 0.9; lineage07 / split_lineage07: >= 0.7; lineage_size3rule / split_size3rule: >= 0.8 but only
# pairs of formulas with >= 3 herbs, as in the earlier analysis) and the reasons are in lineage_split.py. KTKP_SPLIT (analysis.py, step3_models.py) selects the columns.
lineage_split.add_columns(formula, formula_herb)
# old name-family split kept as column `split_family`
formula['split_family'] = formula.base_name.map(dict(zip(split.family, split.split))).fillna('train')
formula.to_csv(f'{OUT}/formula.tsv', sep='\t', index=False)
cov.update(lineage_split.split_tables(formula, OUT))

# ---------------------------------------------------------------- coverage summary
d = formula[formula.has_detail == 1]
cov['formulas_listed'] = len(formula)
cov['formulas_with_detail'] = int(formula.has_detail.sum())
cov['detail_empty_responses'] = pre_empty
cov['detail_with_indication'] = int(((formula.has_detail == 1) & (formula.n_ind_pre > 0)).sum())
cov['detail_without_indication'] = int(((formula.has_detail == 1) & (formula.n_ind_pre == 0)).sum())
cov['formulas_ind_known(analysis universe)'] = int(formula.ind_known.sum())
cov['formulas_ind_partial_only_from_dis'] = int(((formula.has_detail == 0) & (formula.n_ind > 0)).sum())
cov['diseases_listed'] = len(list_dis)
cov['diseases_fetched'] = len(dis)
cov['disease_fetch_complete'] = bool(dis_complete)
cov['herbs_fetched'] = len(mat)
cov['herbs_with_monograph_ind'] = int((herb.n_mono_ind > 0).sum())
cov['herbs_with_compounds'] = int(herb_chem.medCd.nunique())
cov['herb_compound_links'] = len(herb_chem)
cov['herb_compound_links_in_herb_records'] = len({(m, c) for m, c, _ in from_herbs})
cov['herb_compound_links_added_from_compound_records'] = len(herb_chem) - len({(m, c) for m, c, _ in from_herbs})
cov['compounds_linked'] = int(herb_chem.chemCd.nunique())
cov['compound_records'] = len(chem)
cov['compounds_linked_without_record'] = sorted(set(herb_chem.chemCd) - set(chem))
cov['formulas_with_herbs'] = int((formula.n_herbs > 0).sum())
cov['formulas_without_herbs'] = int((formula.n_herbs == 0).sum())
cov['formulas_no_herb_in_mat'] = int((formula.n_herbs_in_mat == 0).sum())
cov['formula_herb_pairs'] = len(formula_herb)
cov['pairs_in_inverted_medPreInfos'] = int(formula_herb.comp_src.str.contains('i').sum())
cov['pairs_added_by_preMedCd_only'] = int((~formula_herb.comp_src.str.contains('i') & formula_herb.comp_src.str.contains('c')).sum())
cov['pairs_added_by_name_only'] = int((formula_herb.comp_src == 'n').sum())
cov['formulas_inv_vs_preMedCd_differ'] = int(sum(1 for p in pre if comp[p][1] != comp[p][2] and comp[p][2]))
cov['list_pre_herb_names_unmapped_to_mat'] = int(sum(1 for r in lp.values() for t in r['preMed'].split()
                                                     if re.match(r'[가-힣]', t) and NFKC(t) not in name2codes))
cov['ambiguous_herb_names(skipped in name map)'] = n_ambig
cov['formulas_fully_dosed'] = int(formula.fully_dosed.sum())
cov['formulas_detail_with_preMed'] = int(sum(1 for p in pre if pre[p].get('preMed')))
cov['detail_preDis_vs_inverted_disPreCd_inconsistent'] = incons
cov['families_total'] = len(fams)
cov['families_test'] = int((split.split == 'test').sum())
cov['bad_xml_files'] = dict(bad_files)
cov['detail_code_range'] = [min(pre), max(pre)] if pre else None
json.dump(cov, open(f'{OUT}/coverage_summary.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(cov, ensure_ascii=False, indent=1))
import provenance                                    # the stamp of this build (N-CP-04): code hashes, the raw manifest, libraries, output hashes
provenance.stamp_build(OUT, [f'{ROOT}/MANIFEST.sha256'])
