#!/usr/bin/env python3
"""Map KTKP compound records (data/ktkp_api/tables/chem.tsv) to PubChem structures by name, validate each match by molecular
formula, and report coverage. Step 1 of a structure-based chemical analysis: no features, no models.

  python map_pubchem.py fetch   # network: PubChem PUG-REST name -> CIDs, then CID -> properties; fills the cache, never refetches
                                # (afterwards: python raw_manifest.py write)
  python map_pubchem.py build [--tables DIR] [--out DIR]
                                # offline, non-interactive: checks the cache against data/ktkp_api/MANIFEST.sha256 (raw_manifest.py),
                                # then DIR/{chem,formula,herb,formula_herb,herb_chem}.tsv (default data/ktkp_api/tables) + cache ->
                                # --out (default results/structure_mapping)/{chem_structure,summary,spot_check}.tsv
                                # run build with an interpreter that has RDKit (../../.venv-chem/bin/python -B) to add the parse check
  python map_pubchem.py selftest

Stdlib only (RDKit optional in build). Raw responses: data/ktkp_api/pubchem/{name,prop}/<sha1 of key>.json (url, status, time, body).

RULES (fixed before the full run, from a pilot of 374 records: 200 random names plus 60 names each to which a candidate rule applied)
Name normalisation. Every name is first normalised (N0): trim, collapse runs of whitespace to one space, drop a space right after
a hyphen ("beta- D-glucopyranoside" -> "beta-D-glucopyranoside"). Lookup variants are then tried in this order; the next one is
tried only when PubChem finds no CID for the previous one (HTTP 404 NotFound). No fuzzy matching, no partial-word search.
  as_is       the N0 name.
  strip_form  the N0 name without a trailing stereo/form descriptor, only if there is one: the part after the last "; ", or a
              final parenthetical, when that part is a DNP-style "...-form" descriptor (its text ends in "form", e.g.
              "; (R)-form", "; (6R*,8S*)-form, erythro-form", " ((+)-form)", " (S-form)") or a bare stereo label list
              ("(S)", "(1R)", "(7R, 10R)", "(+,-)"). The stripped name names the same constitution with stereo unspecified or
              different, so the isomeric SMILES of these hits is not reliable; the connectivity is. Derivative suffixes
              ("; Me ether", "; 3-O-beta-D-glucopyranoside", "; Ac") are never stripped: they change the compound.
Rules tried in the pilot and dropped: alpha/beta/gamma/delta written as Greek letters (rescued 1 of 101 names missed as is;
PubChem synonyms mostly spell the letters out) and ASCII prime -> U+2032 (rescued 0 of 65). strip_form rescued 50 of 71.
Validation. A candidate CID is accepted only if its molecular formula has the same element counts as KTKP's cformula (order-free,
i.e. Hill-order comparison). KTKP formulas carry no charge, so a PubChem charge sign (e.g. flavylium "C15H11O6+") is ignored;
a dotted PubChem formula (salt, hydrate, mixture) is summed over its parts and therefore never equals a single KTKP formula.
Among accepted candidates the first in PubChem's order (its best match) is kept; n_candidates_ok counts the accepted ones.
mw_diff = PubChem MolecularWeight - KTKP mweight (a check, not a criterion).
Status. matched_formula_ok; name_found_formula_mismatch (name hit, no candidate formula equal; the first candidate's formula is
shown, cid stays empty); name_not_found (no variant hit); no_formula_in_KTKP (empty cformula: the CID is filled only if exactly one CID
and |mw_diff| <= 0.01 % of KTKP's weight, otherwise cid stays empty; the structure source C2 does not use these rows, it reads
matched_formula_ok only); error (a needed response is not in the cache or is a
non-final HTTP status).
"""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import raw_manifest

ROOT = Path(__file__).resolve().parents[2]
TAB = ROOT / 'data/ktkp_api/tables'
CACHE = ROOT / 'data/ktkp_api/pubchem'
OUT = Path(__file__).resolve().parent / 'results/structure_mapping'
BASE = 'https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/'
PROPS = 'MolecularFormula,MolecularWeight,ConnectivitySMILES,SMILES,InChIKey,Title,IUPACName'   # SMILES = isomeric (PUG-REST 2025 names)
UA = 'pubchem-name-mapper/1.0 (python-urllib)'      # generic client name; requests carry only public compound names / CIDs
RATE, THREADS, BATCH = 3.0, 3, 100                  # PubChem policy: <= 5 requests/s; we stay at 3/s over all threads
FINAL = (200, 400, 404)                             # cached; anything else is retried with back-off, then left uncached (error)
SEED = 20261122

# ---------------------------------------------------------------- name rules
STEREO_LIST = re.compile(r'\(?\s*(?:\d*[RSEZ]\*?|[+-]|[+-] or [+-])(?:\s*,\s*(?:\d*[RSEZ]\*?|[+-]))*\s*\)?')


def norm(name):
    return re.sub(r'-\s+', '-', re.sub(r'\s+', ' ', name.strip()))


def is_descriptor(t):
    t = t.strip()
    return bool(re.search(r'form\)?$', t, re.I)) or bool(STEREO_LIST.fullmatch(t))


def strip_form(n):
    """n without a trailing stereo/form descriptor, or None."""
    if '; ' in n:
        head, tail = n.rsplit('; ', 1)
        if head.strip() and is_descriptor(tail):
            return head.strip()
    m = re.match(r'^(.*?)\s*(\((?:[^()]|\([^()]*\))*\))$', n)      # final parenthetical (one nesting level)
    if m and m[1].strip() and not m[1].rstrip().endswith('-') and is_descriptor(m[2][1:-1]):
        return m[1].strip()
    return None


def variants(name):
    n0 = norm(name)
    s = strip_form(n0)
    return [('as_is', n0)] + ([('strip_form', s)] if s else [])


# ---------------------------------------------------------------- formulas
def elements(f):
    """Element counts of a formula; PubChem charge signs dropped, dotted parts summed (with leading multipliers). None if unparsable."""
    tot = Counter()
    for part in f.strip().split('.'):
        m = re.fullmatch(r'(\d*)((?:[A-Z][a-z]?\d*)+)([+-]\d*)?', part.strip())
        if not m:
            return None
        k = int(m[1] or 1)
        for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', m[2]):
            tot[el] += k * (int(n) if n else 1)
    return tot


def same_formula(pubchem, ktkp):
    a, b = elements(pubchem), elements(ktkp)
    return a is not None and a == b


# ---------------------------------------------------------------- cache + network
def cpath(kind, key):
    return CACHE / kind / (hashlib.sha1(key.encode()).hexdigest() + '.json')


def name_url(q):
    return BASE + 'name/' + urllib.parse.quote(q, safe='') + '/cids/JSON'


_lock, _next = threading.Lock(), [0.0]


def throttle():
    with _lock:
        t = max(time.monotonic(), _next[0])
        _next[0] = t + 1 / RATE
    time.sleep(max(0.0, t - time.monotonic()))


def get(url):
    """(status, body); 200/400/404 are final, 429/5xx/network errors retried with exponential back-off (None after 6 tries)."""
    for k in range(6):
        throttle()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': UA}), timeout=60) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors='replace')
            if e.code in FINAL:
                return e.code, body
            wait = int(e.headers.get('Retry-After') or 0)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            wait = 0
        time.sleep(max(wait, min(120, 2 * 2 ** k)))
    return None, ''


def cached(kind, key, url):
    """Cached response dict, fetching it once if absent (only final statuses are stored)."""
    p = cpath(kind, key)
    if p.exists():
        return json.loads(p.read_text())
    st, body = get(url)
    rec = {'key': key, 'url': url, 'status': st, 'fetched_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'body': body}
    if st in FINAL:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix('.tmp')
        tmp.write_text(json.dumps(rec, ensure_ascii=False))
        os.replace(tmp, p)
    return rec


def read_cache(kind, key):
    p = cpath(kind, key)
    return json.loads(p.read_text()) if p.exists() else None


def cids_of(rec):
    return json.loads(rec['body'])['IdentifierList']['CID'] if rec and rec['status'] == 200 else []


def load_chem():
    with open(TAB / 'chem.tsv', encoding='utf-8') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def fetch():
    chem = load_chem()
    CACHE.mkdir(parents=True, exist_ok=True)
    log = open(CACHE / 'fetch.log', 'a')
    t0, done, cnt = time.time(), [0], Counter()

    def one(r):
        for rule, q in variants(r['name']):
            rec = cached('name', q, name_url(q))
            if rec['status'] != 404:
                break
        with _lock:
            done[0] += 1
            cnt[rec['status']] += 1
            if done[0] % 250 == 0:
                print(f'[{time.time()-t0:6.0f}s] names {done[0]}/{len(chem)} last-variant status {dict(cnt)}', file=log, flush=True)

    with ThreadPoolExecutor(THREADS) as ex:
        list(ex.map(one, chem))
    # properties of every candidate CID of every name hit
    need = set()
    for r in chem:
        for rule, q in variants(r['name']):
            need.update(cids_of(read_cache('name', q)))
    have = set(load_props())
    todo = sorted(need - have)
    print(f'[{time.time()-t0:6.0f}s] names done; candidate CIDs {len(need)}, to fetch {len(todo)}', file=log, flush=True)
    batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]

    def prop(b):
        key = ','.join(map(str, b))
        cached('prop', key, BASE + 'cid/' + key + '/property/' + PROPS + '/JSON')

    with ThreadPoolExecutor(THREADS) as ex:
        list(ex.map(prop, batches))
    print(f'[{time.time()-t0:6.0f}s] properties done ({len(batches)} batches)', file=log, flush=True)


def load_props():
    P = {}
    for p in (CACHE / 'prop').glob('*.json'):
        rec = json.loads(p.read_text())
        if rec['status'] == 200:
            for x in json.loads(rec['body'])['PropertyTable']['Properties']:
                P[x['CID']] = x
    return P


# ---------------------------------------------------------------- build (offline)
def classify(r, P):
    """One output row for a chem.tsv record, from the cache only."""
    row = dict(chemCd=r['chemCd'], name=r['name'], cformula=r['cformula'], status='', rule='', cid='', pubchem_formula='',
               isomeric_smiles='', connectivity_smiles='', inchikey='', n_candidates_ok='', mw_diff='')
    hit = None
    for rule, q in variants(r['name']):
        rec = read_cache('name', q)
        if rec is None or rec['status'] not in (200, 404):
            row.update(status='error', rule=rule)
            return row, []
        if rec['status'] == 200:
            hit = rule, cids_of(rec)
            break
    if hit is None:
        row['status'] = 'name_not_found'
        return row, []
    rule, cids = hit
    row['rule'] = rule
    if any(c not in P for c in cids):
        row['status'] = 'error'                      # a candidate's properties are missing from the cache
        return row, cids
    mw = float(r['mweight']) if r['mweight'] else None
    if r['cformula'].strip():
        ok = [c for c in cids if same_formula(P[c]['MolecularFormula'], r['cformula'])]
        acc = ok[0] if ok else None
        row['n_candidates_ok'] = len(ok)
        row['status'] = 'matched_formula_ok' if ok else 'name_found_formula_mismatch'
    else:
        d = abs(float(P[cids[0]]['MolecularWeight']) - mw) / mw if mw else None
        acc = cids[0] if len(cids) == 1 and d is not None and d <= 1e-4 else None
        row['status'] = 'no_formula_in_KTKP'
    show = P[acc if acc else cids[0]]
    row['pubchem_formula'] = show['MolecularFormula']
    if mw is not None:
        row['mw_diff'] = round(float(show['MolecularWeight']) - mw, 4)
    if acc:
        row.update(cid=acc, isomeric_smiles=show.get('SMILES', ''), connectivity_smiles=show.get('ConnectivitySMILES', ''),
                   inchikey=show.get('InChIKey', ''))
    return row, cids


def herb_train5(compound_herbs):
    """Herbs in >= 5 train formulas of the analysis set, as analysis.py / data_summary.py define it: formulas with ind_known == 1,
    n_ind > 0, n_herbs_in_mat > 0, split_lineage == train; herbs of formula_herb.tsv that are in herb.tsv, counted once per formula."""
    with open(TAB / 'formula.tsv', encoding='utf-8') as f:
        train = {r['preCd'] for r in csv.DictReader(f, delimiter='\t')
                 if r['ind_known'] == '1' and int(r['n_ind']) > 0 and int(r['n_herbs_in_mat']) > 0 and r['split_lineage'] == 'train'}
    with open(TAB / 'herb.tsv', encoding='utf-8') as f:
        herbs = {r['medCd'] for r in csv.DictReader(f, delimiter='\t')}
    with open(TAB / 'formula_herb.tsv', encoding='utf-8') as f:
        pairs = {(r['preCd'], r['medCd']) for r in csv.DictReader(f, delimiter='\t') if r['preCd'] in train and r['medCd'] in herbs}
    used = Counter(m for _, m in pairs)
    h5 = {m for m, n in used.items() if n >= 5}
    return len(train), h5, h5 & compound_herbs


def build():
    chem, P = load_chem(), load_props()
    rows, cand = [], {}
    for r in chem:
        row, cids = classify(r, P)
        rows.append(row)
        cand[r['chemCd']] = cids
    OUT.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0])
    with open(OUT / 'chem_structure.tsv', 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, cols, delimiter='\t', lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

    S = []
    add = lambda k, v: S.append((k, v))
    n = len(rows)
    stat = Counter(r['status'] for r in rows)
    mapped = {r['chemCd'] for r in rows if r['cid'] != ''}
    times = sorted(json.loads(p.read_text())['fetched_utc'] for k in ('name', 'prop') for p in (CACHE / k).glob('*.json'))
    add('pubchem_query_first_utc', times[0] if times else '')
    add('pubchem_query_last_utc', times[-1] if times else '')
    add('compound_records', n)
    for s in ('matched_formula_ok', 'name_found_formula_mismatch', 'name_not_found', 'no_formula_in_KTKP', 'error'):
        add(f'records_{s}', stat[s])
        add(f'share_{s}', round(stat[s] / n, 4))
    add('records_with_structure', len(mapped))
    add('share_with_structure', round(len(mapped) / n, 4))
    for rule in ('as_is', 'strip_form'):
        add(f'matched_by_rule_{rule}', sum(r['rule'] == rule and r['cid'] != '' for r in rows))
        add(f'name_hits_by_rule_{rule}', sum(r['rule'] == rule and r['status'] != 'name_not_found' for r in rows))
    ok = [r for r in rows if r['status'] == 'matched_formula_ok']
    add('matched_with_more_than_one_formula_ok_candidate', sum(int(r['n_candidates_ok']) > 1 for r in ok))
    add('matched_with_more_than_one_candidate', sum(len(cand[r['chemCd']]) > 1 for r in ok))
    add('matched_pubchem_formula_charged', sum(bool(re.search(r'[+-]', r['pubchem_formula'])) for r in ok))
    d = sorted(abs(float(r['mw_diff'])) for r in ok if r['mw_diff'] != '')
    if d:
        add('matched_abs_mw_diff_median', round(d[len(d) // 2], 4))
        add('matched_abs_mw_diff_max', d[-1])
        add('matched_abs_mw_diff_gt_0.1', sum(x > 0.1 for x in d))

    # link-weighted coverage
    with open(TAB / 'herb_chem.tsv', encoding='utf-8') as f:
        links = [(r['medCd'], r['chemCd']) for r in csv.DictReader(f, delimiter='\t')]
    codes = {r['chemCd'] for r in rows}
    lk = [l for l in links if l[1] in codes]
    add('herb_compound_links', len(links))
    add('herb_compound_links_with_record', len(lk))
    add('link_share_with_structure', round(sum(c in mapped for _, c in lk) / len(lk), 4))
    by_code = {r['chemCd']: r['status'] for r in rows}
    lstat = Counter(by_code[c] for _, c in lk)
    for s in ('matched_formula_ok', 'name_found_formula_mismatch', 'name_not_found', 'no_formula_in_KTKP', 'error'):
        add(f'link_share_{s}', round(lstat[s] / len(lk), 4))

    # per-herb coverage
    hc = defaultdict(set)
    for m, c in lk:
        hc[m].add(c)
    ntrain, h5, h5c = herb_train5(set(hc))
    add('train_formulas_of_analysis_set', ntrain)
    add('herbs_in_5_train', len(h5))
    for tag, hs in (('all_herbs_with_compounds', sorted(hc)), ('herbs_in_5_train_with_compounds', sorted(h5c))):
        cov = sorted(len(hc[m] & mapped) / len(hc[m]) for m in hs)
        add(f'{tag}', len(hs))
        add(f'{tag}_coverage_mean', round(sum(cov) / len(cov), 4))
        add(f'{tag}_coverage_median', round((cov[(len(cov) - 1) // 2] + cov[len(cov) // 2]) / 2, 4))
        for th in (0.5, 0.8):
            add(f'{tag}_share_ge_{int(th*100)}pct', round(sum(x >= th for x in cov) / len(cov), 4))
        add(f'{tag}_share_100pct', round(sum(x == 1 for x in cov) / len(cov), 4))
        add(f'{tag}_share_0pct', round(sum(x == 0 for x in cov) / len(cov), 4))

    # connectivity collapse (accepted records)
    acc = [r for r in rows if r['cid'] != '']
    blk = Counter(r['inchikey'].split('-')[0] for r in acc)
    add('accepted_records', len(acc))
    add('accepted_distinct_cid', len({r['cid'] for r in acc}))
    add('accepted_distinct_inchikey', len({r['inchikey'] for r in acc}))
    add('accepted_distinct_connectivity_block', len(blk))
    add('accepted_records_sharing_cid_with_another', sum(v for v in Counter(r['cid'] for r in acc).values() if v > 1))
    add('accepted_records_sharing_connectivity_with_another', sum(v for v in blk.values() if v > 1))
    add('connectivity_groups_with_more_than_one_record', sum(v > 1 for v in blk.values()))
    ik = defaultdict(set)
    for r in acc:
        ik[r['inchikey'].split('-')[0]].add(r['inchikey'])
    add('accepted_records_in_connectivity_groups_with_distinct_stereo', sum(blk[b] for b, s in ik.items() if len(s) > 1))
    add('connectivity_groups_with_distinct_stereo', sum(len(s) > 1 for s in ik.values()))
    add('accepted_by_strip_form_isomeric_unreliable', sum(r['rule'] == 'strip_form' for r in acc))

    # formula mismatches by element difference (PubChem first candidate minus KTKP)
    def delta(r):
        if '.' in r['pubchem_formula']:
            return 'pubchem_dotted_salt_hydrate_mixture'
        a, b = elements(r['pubchem_formula']), elements(r['cformula'])
        d = {e: a[e] - b[e] for e in set(a) | set(b) if a[e] != b[e]}
        if set(d) == {'H'} and abs(d['H']) <= 2:
            return 'H_only_le2'
        if set(d) == {'O'} and abs(d['O']) == 1:
            return 'O_only_1'
        if set(d) <= {'O', 'H'} and d.get('O', 0) and d.get('H', 0) == 2 * d['O']:
            return 'water_multiple'
        if set(d) == {'C', 'H'} and d['H'] == 2 * d['C']:
            return 'CH2_multiple'
        return 'other'
    dc = Counter(delta(r) for r in rows if r['status'] == 'name_found_formula_mismatch')
    for k in ('pubchem_dotted_salt_hydrate_mixture', 'H_only_le2', 'O_only_1', 'water_multiple', 'CH2_multiple', 'other'):
        add(f'mismatch_delta_{k}', dc[k])

    # RDKit parse check (only when this interpreter has RDKit)
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
        RDLogger.DisableLog('rdApp.*')
        mi = [Chem.MolFromSmiles(r['isomeric_smiles']) for r in acc]
        mc = [Chem.MolFromSmiles(r['connectivity_smiles']) for r in acc]
        import rdkit
        add('rdkit_version', rdkit.__version__)
        add('rdkit_parse_fail_isomeric', sum(m is None for m in mi))
        add('rdkit_parse_fail_connectivity', sum(m is None for m in mc))
        add('rdkit_formula_differs_from_pubchem', sum(m is not None and elements(CalcMolFormula(m)) != elements(r['pubchem_formula'])
                                                      for m, r in zip(mi, acc)))
    except ImportError:
        add('rdkit_version', 'not available in this interpreter')

    with open(OUT / 'summary.tsv', 'w', encoding='utf-8', newline='') as f:
        f.write('quantity\tvalue\n' + ''.join(f'{k}\t{v}\n' for k, v in S))

    # spot check: 40 random accepted and 40 random formula mismatches, KTKP vs PubChem title / IUPAC name / formula
    rng = random.Random(SEED)
    pick = lambda s: rng.sample([r for r in rows if r['status'] == s], min(40, stat[s]))
    with open(OUT / 'spot_check.tsv', 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n')
        w.writerow(['status', 'chemCd', 'ktkp_name', 'ktkp_formula', 'rule', 'cid', 'pubchem_title', 'pubchem_iupac', 'pubchem_formula', 'mw_diff'])
        for r in pick('matched_formula_ok') + pick('name_found_formula_mismatch'):
            c = r['cid'] or cand[r['chemCd']][0]
            w.writerow([r['status'], r['chemCd'], r['name'], r['cformula'], r['rule'], c, P[c].get('Title', ''), P[c].get('IUPACName', ''),
                        P[c]['MolecularFormula'], r['mw_diff']])
    print('\n'.join(f'{k}\t{v}' for k, v in S))
    import provenance                                # the stamp of this build (N-CP-04): code hashes, raw manifest, the tables it read, libraries, output hashes
    provenance.stamp_build(OUT, [ROOT / 'data/ktkp_api/MANIFEST.sha256', *(TAB / f'{t}.tsv' for t in ('chem', 'formula', 'herb', 'formula_herb', 'herb_chem')),
                                 TAB / 'stamp.json'], ['chem_structure.tsv', 'summary.tsv', 'spot_check.tsv'])


def selftest():
    assert norm('  Yomogi alcohol  A ') == 'Yomogi alcohol A' and norm('beta- D-Glc') == 'beta-D-Glc'
    assert strip_form('6,9-Dihydroxyxanthatin; (2E,6beta,8beta,9beta,10beta)-form') == '6,9-Dihydroxyxanthatin'
    assert strip_form('6,8-Dotriacontanediol; (6R*,8S*)-form, erythro-form') == '6,8-Dotriacontanediol'
    assert strip_form('Corynoline; (+ or -)-form') == 'Corynoline'
    assert strip_form('Sophoranol ((+)-form)') == 'Sophoranol' and strip_form('Actinidine (S-form)') == 'Actinidine'
    assert strip_form('Histidine (S)') == 'Histidine' and strip_form('Calamenene(7R, 10R)') == 'Calamenene'
    assert strip_form('alpha-Pinene(+,-)') == 'alpha-Pinene' and strip_form('Ergostenone(24R)') == 'Ergostenone'
    assert strip_form('1-Hydroxycanthin-6-one; Me ether') is None
    assert strip_form('Tricin; 7-O-beta-D-glucopyranoside') is None
    assert strip_form('Glycerol 1-(9,12-octadecadienoate)') is None
    assert strip_form('Petunidin-3-(6\'-malonylglucoside)') is None
    assert strip_form('Benzo-(a)-pyrene') is None and strip_form('Vitamin E') is None
    assert same_formula('C15H11O6+', 'C15H11O6') and same_formula('H12C6O6', 'C6H12O6')
    assert not same_formula('C10H15NO.ClH', 'C10H15NO') and not same_formula('C6H12O6', 'C6H12O5')
    assert elements('2C2H3O2.Ca') == Counter(C=4, H=6, O=4, Ca=1) and elements('C6H5O7-3') == Counter(C=6, H=5, O=7)
    assert variants('beta-Pinene; (R)-form') == [('as_is', 'beta-Pinene; (R)-form'), ('strip_form', 'beta-Pinene')]
    assert variants('Taxifolin') == [('as_is', 'Taxifolin')]
    print('selftest ok')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='KTKP compound records -> PubChem structures.')
    ap.add_argument('mode', nargs='?', default='selftest', choices=['fetch', 'build', 'selftest'])
    ap.add_argument('--tables', help='table directory read by build (default data/ktkp_api/tables)')
    ap.add_argument('--out', help='directory written by build (default results/structure_mapping)')
    a = ap.parse_args()
    TAB, OUT = Path(a.tables or TAB), Path(a.out or OUT)
    if a.mode == 'build':
        raw_manifest.check('pubchem')
    {'fetch': fetch, 'build': build, 'selftest': selftest}[a.mode]()
