#!/usr/bin/env python3
"""Map the families of the KTKP herb records (famNm of data/ktkp_api/tables/herb.tsv) to their order and class in the GBIF Backbone
Taxonomy, for the taxonomy part of block H4 (family, order, class; DESIGN 3, user decision 2026-11-24). No features, no models.

  python map_gbif.py fetch    # network: GBIF species match API, one request per Latin family token; fills the cache, never refetches
                              # (afterwards: python raw_manifest.py write)
  python map_gbif.py build [--tables DIR] [--out DIR]
                              # offline: checks the cache against data/ktkp_api/MANIFEST.sha256 (group gbif), then DIR/herb.tsv
                              # (default data/ktkp_api/tables) + cache -> --out (default results/taxonomy_mapping)/
                              # {family_taxonomy,tokens,summary}.tsv + stamp.json
  python map_gbif.py selftest

Stdlib only. Raw responses: data/ktkp_api/gbif/family/<sha1 of token>.json (key, url, status, fetched_utc, body).

RULES (fixed 2026-11-24 from a pilot of 12 tokens: the 8 tokens that do not end in -aceae/-idae or are misspelt, and 4 old names)
Tokens. famNm is NFKC-normalised (a full-width colon becomes ':'); every parenthesised group gives its text after the last ':',
split at '/' and ','; so does the text outside the parentheses (a bare 'Proboscidae'); a token is one capitalised Latin word
([A-Z][a-z]+). One famNm can give several tokens: alternative names
of one family ('Leguminosae/Fabaceae') or the families of a product from two sources ('벼과(禾本科 : Gramineae)/소과(牛科 : Bovidae)').
A famNm without a token (mineral classes such as 황산염류, 진사족) gets no order and no class.
Match. GET https://api.gbif.org/v1/species/match?name=<token>&rank=FAMILY&verbose=true, GBIF's own exact and fuzzy name matching
with its alternative candidates. In the pilot
the rank hint is what lets the fuzzy matcher repair misspelt families (Rosacean, Myrtaceac, Punicacea, Scarabacidae; the query
without it matched none of them), and old names (Leguminosae, Gramineae, Compositae, Cannabinaceae) match exactly as synonyms.
A token is matched when matchType is EXACT or FUZZY and GBIF places it in a kingdom other than 'incertae sedis' (the pilot's one
fuzzy match to an unplaced name, Grylloidea -> Grylloides, has neither order nor class). Its order and class are GBIF's
classification of the accepted name; a field GBIF leaves empty stays empty (a class-rank token such as Bryopsida gives a class
only). Superfamily or infraorder tokens GBIF does not match (Acridoidea, Scarabaeoidea, Macrura in the pilot) give nothing.
Homonyms (added after the full fetch of 464 tokens, 2026-11-24): where a family name exists in two groups GBIF answers HIGHERRANK
(e.g. Cyprinidae: the fish family and a bivalve synonym); when exactly one of its alternatives is an EXACT, ACCEPTED match at rank
FAMILY, that alternative is taken (Cyprinidae -> Cypriniformes, Saturniidae -> Lepidoptera). Misspellings with several equal fuzzy
candidates or none stay unmatched unless corrected by hand (below); tokens.tsv lists every token and how it matched.
Hand corrections (user decision 2026-11-24; CORRECTIONS). A token is replaced by hand when GBIF does not match it, it is a misspelt
family name (not the name of another rank) and the Korean family name of the same famNm identifies the family; the replacement
applies only in a famNm that has that Korean name. Four tokens meet this: Nymphaceae in 수련과 -> Nymphaeaceae (GBIF: no
candidate), Pteridae in 진주조개과 -> Pteriidae (two fuzzy candidates of equal confidence, Pieridae and Pteriidae), Asteridae in
불가사리과 -> Asteriidae (three), Asterindae in 별불가사리과 -> Asterinidae (two). Left unmatched: Sticaceae in 두태과(兜苔科)
(Stictaceae and Stixaceae are equally close and 兜苔科 is not a family name that can be checked here) and names of another rank or
of no family (the superfamilies Acridoidea, Grylloidea and Scarabaeoidea, the old suborder Macrura, Novaculinidae). The cached
responses of the misspelt tokens stay in the cache; summary.tsv counts the corrected famNm values and their herb records.
famNm. Its families, orders and classes are the unions over its matched tokens of GBIF's accepted family, order and class
(alternative names and misspellings of one family give one family: Leguminosae/Fabaceae -> Fabaceae; modern synonymy merges
too: Pyrolaceae -> Ericaceae). Block H4 keys a herb's family by these accepted families and falls back to the famNm itself
when no token matched (mineral classes, Korean-only names).
"""
import argparse
import csv
import hashlib
import json
import os
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

import raw_manifest

ROOT = Path(__file__).resolve().parents[2]
TAB = ROOT / 'data/ktkp_api/tables'
CACHE = ROOT / 'data/ktkp_api/gbif/family'
OUT = Path(__file__).resolve().parent / 'results/taxonomy_mapping'
BASE = 'https://api.gbif.org/v1/species/match'
UA = 'family-taxonomy-mapper/1.0 (python-urllib)'      # generic client name; requests carry only public Latin family names
RATE = 3.0                                              # requests per second
FINAL = (200,)                                          # GBIF answers 200 also for no match (matchType NONE); anything else is retried
TOKEN_COLS = ['token', 'status', 'matched', 'via', 'matchType', 'rank', 'canonicalName', 'taxonomic_status', 'confidence', 'kingdom',
              'phylum', 'class', 'order', 'family']
FAMILY_COLS = ['famNm', 'n_herbs', 'tokens', 'matched_tokens', 'family', 'order', 'class']
CORRECTIONS = {'Nymphaceae': ('Nymphaeaceae', '수련과'), 'Pteridae': ('Pteriidae', '진주조개과'),     # token: (family, its Korean name)
               'Asteridae': ('Asteriidae', '불가사리과'), 'Asterindae': ('Asterinidae', '별불가사리과')}


def norm(s):
    return ' '.join(unicodedata.normalize('NFKC', s or '').split())


def tokens(fam, fix=True):
    """Latin tokens of a famNm, in order of appearance, without repeats; fix applies the hand corrections."""
    out, f = [], norm(fam)
    names = {s.strip() for s in re.split(r'[/,]', re.sub(r'\([^()]*\)', ' ', f))}      # the Korean family names of the famNm
    for group in re.findall(r'\(([^()]*)\)', f) + [re.sub(r'\([^()]*\)', ' ', f)]:
        for t in re.split(r'[/,]', group.split(':')[-1]):
            t = t.strip()
            if fix and t in CORRECTIONS and CORRECTIONS[t][1] in names:
                t = CORRECTIONS[t][0]
            if re.fullmatch(r'[A-Z][a-z]+', t) and t not in out:
                out.append(t)
    return out


def match(rec):
    """(matched, GBIF fields, via) of a cached response: via 'main' (GBIF's match), 'alternative' (the single EXACT, ACCEPTED,
    FAMILY-rank alternative of a HIGHERRANK or NONE answer) or '' (unmatched; the fields are GBIF's answer)."""
    if not rec or rec.get('status') != 200:
        return False, {}, ''
    d = json.loads(rec['body'])
    if d.get('matchType') in ('EXACT', 'FUZZY') and d.get('kingdom') not in (None, '', 'incertae sedis'):
        return True, d, 'main'
    alt = [a for a in d.get('alternatives', []) if a.get('matchType') == 'EXACT' and a.get('status') == 'ACCEPTED' and a.get('rank') == 'FAMILY']
    if d.get('matchType') in ('HIGHERRANK', 'NONE') and len(alt) == 1:
        return True, alt[0], 'alternative'
    return False, d, ''


# ---------------------------------------------------------------- cache + network
def cpath(token, cache=None):
    return Path(cache or CACHE) / (hashlib.sha1(token.encode()).hexdigest() + '.json')


def url_of(token):
    return BASE + '?' + urllib.parse.urlencode({'name': token, 'rank': 'FAMILY', 'verbose': 'true'})


_next = [0.0]


def get(url):
    """(status, body); 200 is final, anything else is retried with exponential back-off (None after 6 tries)."""
    for k in range(6):
        t = max(time.monotonic(), _next[0])
        _next[0] = t + 1 / RATE
        time.sleep(max(0.0, t - time.monotonic()))
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': UA}), timeout=60) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            wait = int(e.headers.get('Retry-After') or 0)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            wait = 0
        time.sleep(max(wait, min(120, 2 * 2 ** k)))
    return None, ''


def cached(token):
    """Cached response dict, fetching it once if absent (only final statuses are stored)."""
    p = cpath(token)
    if p.exists():
        return json.loads(p.read_text())
    url = url_of(token)
    st, body = get(url)
    rec = {'key': token, 'url': url, 'status': st, 'fetched_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'body': body}
    if st in FINAL:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix('.tmp')
        tmp.write_text(json.dumps(rec, ensure_ascii=False))
        os.replace(tmp, p)
    return rec


def load_families(tab=None):
    """{famNm (normalised): number of herb records}, empty famNm included."""
    with open(Path(tab or TAB) / 'herb.tsv', encoding='utf-8') as f:
        return Counter(norm(r['famNm']) for r in csv.DictReader(f, delimiter='\t'))


def fetch():
    toks = sorted({t for f in load_families() for t in tokens(f)})
    st = Counter(cached(t)['status'] for t in toks)
    print(f'{len(toks)} tokens; statuses {dict(st)}; cache {CACHE}')


# ---------------------------------------------------------------- build (offline)
def write_tsv(path, cols, rows):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, cols, delimiter='\t', lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def build(tab=None, out=None, cache=None, stamp=True):
    fams = load_families(tab)
    out = Path(out or OUT)
    toks = sorted({t for f in fams for t in tokens(f)})
    recs = {t: (json.loads(cpath(t, cache).read_text()) if cpath(t, cache).exists() else None) for t in toks}
    missing = [t for t, r in recs.items() if r is None]
    if missing:
        raise SystemExit(f'{len(missing)} tokens have no cached response (run fetch first), first: {missing[:5]}')
    info = {t: match(r) for t, r in recs.items()}
    unresolved = sorted(c for c, _ in CORRECTIONS.values() if c in info and not info[c][0])
    if unresolved:
        raise SystemExit(f'hand-corrected tokens that GBIF does not match: {unresolved}')
    tok_rows = [dict(token=t, status=recs[t]['status'], matched=int(ok), via=via, matchType=d.get('matchType', ''), rank=d.get('rank', ''),
                     canonicalName=d.get('canonicalName', ''), taxonomic_status=d.get('status', ''), confidence=d.get('confidence', ''),
                     kingdom=d.get('kingdom', ''), phylum=d.get('phylum', ''), order=d.get('order', ''), family=d.get('family', ''),
                     **{'class': d.get('class', '')}) for t, (ok, d, via) in info.items()]
    fam_rows = []
    for f, n in sorted(fams.items()):
        if not f:
            continue
        ts = tokens(f)
        m = [t for t in ts if info[t][0]]
        field = lambda k: '|'.join(sorted({info[t][1].get(k) for t in m} - {None, ''}))
        fam_rows.append(dict(famNm=f, n_herbs=n, tokens='|'.join(ts), matched_tokens='|'.join(m), family=field('family'), order=field('order'),
                             **{'class': field('class')}))
    out.mkdir(parents=True, exist_ok=True)
    write_tsv(out / 'tokens.tsv', TOKEN_COLS, tok_rows)
    write_tsv(out / 'family_taxonomy.tsv', FAMILY_COLS, fam_rows)
    mt = Counter(r['matchType'] for r in tok_rows)
    times = sorted(r['fetched_utc'] for r in recs.values())
    S = [('gbif_query_first_utc', times[0] if times else ''), ('gbif_query_last_utc', times[-1] if times else ''),
         ('herb_records', sum(fams.values())), ('herb_records_with_famNm', sum(n for f, n in fams.items() if f)),
         ('famNm_values', len(fam_rows)), ('famNm_with_token', sum(bool(r['tokens']) for r in fam_rows)),
         ('tokens', len(tok_rows)), ('tokens_matched', sum(r['matched'] for r in tok_rows))]
    S += [(f'tokens_matchType_{k}', mt[k]) for k in sorted(mt)]
    S += [('tokens_matched_fuzzy', sum(r['matched'] and r['matchType'] == 'FUZZY' for r in tok_rows)),
          ('tokens_matched_by_alternative', sum(r['via'] == 'alternative' for r in tok_rows)),
          ('famNm_with_order', sum(bool(r['order']) for r in fam_rows)), ('famNm_with_class', sum(bool(r['class']) for r in fam_rows)),
          ('herb_records_with_order', sum(r['n_herbs'] for r in fam_rows if r['order'])),
          ('herb_records_with_class', sum(r['n_herbs'] for r in fam_rows if r['class'])),
          ('distinct_orders', len({o for r in fam_rows for o in r['order'].split('|') if o})),
          ('distinct_classes', len({c for r in fam_rows for c in r['class'].split('|') if c}))]
    fixed = [n for f, n in fams.items() if f and tokens(f) != tokens(f, fix=False)]
    S += [('famNm_hand_corrected', len(fixed)), ('herb_records_hand_corrected', sum(fixed))]
    with open(out / 'summary.tsv', 'w', encoding='utf-8', newline='') as f:
        f.write('quantity\tvalue\n' + ''.join(f'{k}\t{v}\n' for k, v in S))
    print('\n'.join(f'{k}\t{v}' for k, v in S))
    if stamp:
        import provenance                            # the stamp of this build: code hashes, raw manifest, the table it read, libraries, output hashes
        provenance.stamp_build(out, [ROOT / 'data/ktkp_api/MANIFEST.sha256', Path(tab or TAB) / 'herb.tsv', Path(tab or TAB) / 'stamp.json'],
                               ['family_taxonomy.tsv', 'tokens.tsv', 'summary.tsv'])
    return fam_rows, tok_rows


def selftest():
    assert tokens('콩과(豆科 : Leguminosae/Fabaceae)') == ['Leguminosae', 'Fabaceae']
    assert tokens('고양이과(猫科：Felidae)') == ['Felidae']                                   # full-width colon
    assert tokens('도마뱀붙이과(Gekkonidae)') == ['Gekkonidae']
    assert tokens('벼과(禾本科 : Gramineae)/소과(牛科 : Bovidae)') == ['Gramineae', 'Bovidae']
    assert tokens('규산염류(硅酸鹽類)') == [] and tokens('황산염류') == [] and tokens('') == []
    assert tokens('꿀풀과(脣形科 : Labiatae/Lamiaceae)') == ['Labiatae', 'Lamiaceae']
    assert tokens('Proboscidae') == ['Proboscidae'] and tokens('삼사정계(三斜晶系), 규산염류(硅酸鹽類)') == []
    assert tokens('수련과(Nymphaceae)') == ['Nymphaeaceae'] and tokens('진주조개과(珍珠貝科 : Pteridae)') == ['Pteriidae']   # hand corrections
    assert tokens('불가사리과(Asteridae)') == ['Asteriidae'] and tokens('별불가사리과(Asterindae)') == ['Asterinidae']
    assert tokens('별불가사리과(Asteridae)') == ['Asteridae'] and tokens('Nymphaceae') == ['Nymphaceae']        # only beside its Korean name
    assert tokens('수련과(Nymphaceae)', fix=False) == ['Nymphaceae']
    rec = lambda **d: {'status': 200, 'body': json.dumps(d)}
    assert match(rec(matchType='EXACT', kingdom='Plantae', order='Fabales'))[:3:2] == (True, 'main')
    assert match(rec(matchType='FUZZY', kingdom='Animalia', order='Coleoptera'))[0]
    assert not match(rec(matchType='FUZZY', kingdom='incertae sedis'))[0]
    assert not match(rec(matchType='NONE'))[0] and not match(rec(matchType='HIGHERRANK', kingdom='Plantae'))[0]
    assert not match({'status': None, 'body': ''})[0] and not match(None)[0]
    fish = dict(matchType='EXACT', status='ACCEPTED', rank='FAMILY', kingdom='Animalia', order='Cypriniformes')
    clam = dict(matchType='EXACT', status='SYNONYM', rank='FAMILY', kingdom='Animalia', order='Venerida')
    ok, d, via = match(rec(matchType='HIGHERRANK', kingdom='Animalia', alternatives=[fish, clam]))
    assert ok and via == 'alternative' and d['order'] == 'Cypriniformes'
    assert not match(rec(matchType='HIGHERRANK', alternatives=[fish, dict(fish, order='Other')]))[0]      # two accepted exact: unresolved
    assert not match(rec(matchType='NONE', alternatives=[dict(fish, matchType='FUZZY')]))[0]             # fuzzy alternatives only
    assert url_of('Fabaceae').endswith('name=Fabaceae&rank=FAMILY&verbose=true')
    print('selftest ok')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='KTKP herb families -> GBIF order and class.')
    ap.add_argument('mode', nargs='?', default='selftest', choices=['fetch', 'build', 'selftest'])
    ap.add_argument('--tables', help='table directory read by build (default data/ktkp_api/tables)')
    ap.add_argument('--out', help='directory written by build (default results/taxonomy_mapping)')
    a = ap.parse_args()
    if a.mode == 'build':
        raw_manifest.check('gbif')
        build(a.tables, a.out)
    else:
        {'fetch': fetch, 'selftest': selftest}[a.mode]()
