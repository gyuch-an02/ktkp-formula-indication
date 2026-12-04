#!/usr/bin/env python3
"""PILOT. Biological question: do the documented indications of KTKP formulas follow the network proximity of the herbs' protein targets
to the gene modules of the indications on the human interactome, and does the union of the herbs' targets reach an indication that no single herb reaches?

Mapping (exact rules, no LLM): KTKP hanja (name + aliases) -> simplified Chinese (OpenCC TSCharacters) -> exact match to the Gan 2023 hospital-symptom
name (S6) or herb name (S10). Herb targets: HIT via Gan 2023 (S4-1, herb UID). Interactome: Cheng 2019 (primary), Gan 2023 S2 (sensitivity and validation).
Proximity: closest-distance z of Guney/Menche (Gan 2023) with degree-binned random target sets.
Stages (python -I bio_network.py <stage>): base map prox validate tests t4 report selftest   (see bio_run.sh).
No network, no LLM. All numbers in results/bio/*.tsv; summary.md and README section 9 are written from them.
"""
import os, sys, io, re, csv, gzip, json, time, zipfile, collections, argparse, pickle, datetime, itertools
THREADS = int(os.environ.get('BIO_THREADS', 4))
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = str(THREADS)
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra, connected_components
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(f'{HERE}/../..')
RAW, TAB = f'{ROOT}/data/raw', f'{ROOT}/data/ktkp_api/tables'
OUT = f'{HERE}/results/bio'
WORK = f'{OUT}/_work'                      # intermediate pickles / arrays, not committed
os.makedirs(WORK, exist_ok=True)
GAN_ZIP = f'{RAW}/gan2023_data/sciadv.adh0215_data_s1_to_s15.zip'
SEEDS = (0, 1, 2)                          # randomisation seeds (three independent degree-matched random-set libraries)
NRAND = 1000                               # random target sets per (target set, seed), as in Gan 2023
BIN_MIN = 100                              # Guney degree bins: at least 100 nodes per bin
BOOT = 2000                                # lineage bootstrap draws
B_MINPOS = 5                                # B2: a symptom (SID) enters the mean over SIDs when at least this many formulas of the split document it (declared; 1 = every SID, a sensitivity)
B_MIN_UNITS = 20                            # B1: a stratum with fewer herbs is not tested
NETS = ('cheng2019', 'gan2019')            # primary interactome first
t00 = time.time()


def log(*a):
    print(f'[{time.time()-t00:6.0f}s]', *a, flush=True)


def progress(msg):
    with open(f'{OUT}/PROGRESS.txt', 'a') as f:
        f.write(f'{datetime.datetime.now():%H:%M} {msg}\n')
    log('PROGRESS', msg)


# ====================================================================== raw readers (stdlib xlsx: openpyxl is not installed)
_NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'


def read_xlsx(src):
    z = zipfile.ZipFile(src)
    ss = []
    if 'xl/sharedStrings.xml' in z.namelist():
        for si in ET.fromstring(z.read('xl/sharedStrings.xml')).iter(_NS + 'si'):
            ss.append(''.join(t.text or '' for t in si.iter(_NS + 't')))
    names = [s.get('name') for s in ET.fromstring(z.read('xl/workbook.xml')).iter(_NS + 'sheet')]
    out = {}
    for k, nm in enumerate(names, 1):
        rows = []
        for r in ET.fromstring(z.read(f'xl/worksheets/sheet{k}.xml')).iter(_NS + 'row'):
            d = {}
            for c in r.iter(_NS + 'c'):
                col = re.match(r'[A-Z]+', c.get('r')).group()
                v = c.find(_NS + 'v')
                if c.get('t') == 's' and v is not None:
                    val = ss[int(v.text)]
                elif c.get('t') == 'inlineStr':
                    val = ''.join(t.text or '' for t in c.iter(_NS + 't'))
                else:
                    val = v.text if v is not None else ''
                d[col] = val
            rows.append(d)
        out[nm] = rows
    return out


_GZ = {}


def gan_bytes(prefix):
    """one file of the Gan 2023 supplement (zip in a zip), by file-name prefix"""
    if 'z' not in _GZ:
        z = zipfile.ZipFile(GAN_ZIP)
        _GZ['z'] = zipfile.ZipFile(io.BytesIO(z.read('adh0215_Data_S1_to_S13.zip')))
    z = _GZ['z']
    nm = [n for n in z.namelist() if n.startswith(prefix)]
    assert len(nm) == 1, (prefix, nm)
    return z.read(nm[0])


def gan_csv(prefix, **kw):
    return pd.read_csv(io.BytesIO(gan_bytes(prefix)), encoding='utf-8-sig', **kw)


# ====================================================================== stage base: label-free tables of the analysis set (through step3_models)
def import_s3():
    """step3_models is edited by another agent: retry the import if it fails mid-edit. Its prefix log goes to results/bio/_s3."""
    sys.path.insert(0, HERE)
    os.environ.setdefault('STEP3_OUT', 'bio/_s3')
    os.environ.setdefault('STEP3_THREADS', str(THREADS))
    err = None
    for k in range(6):
        try:
            import step3_models as s3
            return s3
        except Exception as e:                       # noqa
            err = e
            log(f'import step3_models failed ({type(e).__name__}: {e}); retry {k+1}/6 in 60 s')
            for m in [m for m in sys.modules if m.startswith('step3_models')]:
                del sys.modules[m]
            time.sleep(60)
    raise err


def monograph_cover_all(s3):
    """(all KTKP diseases x herbs): disease d is matched (L3 of analysis.py: exact id, name and alias substring rules) by a monograph disease of herb h.
    analysis.py builds this only for the indications of the analysis formulas; the symptom mapping needs it for every disease of the vocabulary."""
    G = s3.G
    match = G['build_match'](G['MINLEN'])
    nD = len(G['dis_idx'])
    M = np.zeros((nD, G['nHD']), np.float32)
    for d in range(nD):
        l1 = {G['hd_pos'][d]} if d in G['hd_pos'] else set()
        l3 = match([G['dcore'][d]] + G['dalias'][d]) | l1
        if l3:
            M[d, list(l3)] = 1
    return (M @ G['Hd'].T.astype(np.float32)) > 0


def stage_base():
    s3 = import_s3()
    AF = s3.AF
    base = dict(preCd=AF.preCd.values, split=np.asarray(s3.spl), fam=np.asarray(s3.fam_id), book_class=AF.book_class.values,
                book=AF.primary_book_name.values, herb_codes=s3.herb.medCd.values, dis_codes=s3.dis.disCd.values,
                herbs_of={p: list(map(int, s3.herbs_of[p])) for p in AF.preCd}, ind_of={p: list(map(int, s3.G['ind_of'][p])) for p in AF.preCd},
                A3all=np.packbits(monograph_cover_all(s3), axis=1), nH=int(s3.nH),
                year=s3.AF.earliest_year.values, herb_names=s3.herb.name.values, dis_names=s3.dis.name.values, dis_aliases=s3.dis.aliases.values,
                split_col=os.environ.get('KTKP_SPLIT', 'lineage'))
    with open(f'{WORK}/base.pkl.tmp', 'wb') as f:
        pickle.dump(base, f, protocol=4)
    os.replace(f'{WORK}/base.pkl.tmp', f'{WORK}/base.pkl')
    log(f'base: formulas {len(base["preCd"])} train {(base["split"]=="train").sum()} test {(base["split"]=="test").sum()} lineages {len(np.unique(base["fam"]))}')


def load_base():
    with open(f'{WORK}/base.pkl', 'rb') as f:
        return pickle.load(f)



# ====================================================================== exact name mapping (no LLM)
_CJK = re.compile(r'[㐀-鿿豈-﫿]+')
_HANGUL = re.compile(r'[가-힣]')
_TC = {}


def to_simp(s):
    """traditional -> simplified, character by character (OpenCC TSCharacters, first listed variant)"""
    if not _TC:
        for l in open(f'{RAW}/opencc_tscharacters/TSCharacters.txt', encoding='utf-8'):
            if l[0] == '#':
                continue
            p = l.rstrip('\n').split('\t')
            if len(p) == 2:
                _TC[p[0]] = p[1].split()[0]
    return ''.join(_TC.get(c, c) for c in s)


def hanja_strings(name, aliases=''):
    """every hanja string of a KTKP name and its aliases: the CJK runs inside parentheses, or the whole string when it holds no hangul"""
    out = []
    for s in [name] + [a for a in (aliases or '').split('|') if a]:
        for m in re.findall(r'\(([^()]*)\)', s):
            out += _CJK.findall(m)
        if not _HANGUL.search(s):
            out += _CJK.findall(s)
    return list(dict.fromkeys(out))


def gan_sid_names():
    rows = read_xlsx(io.BytesIO(gan_bytes('S6.')))['Sheet1'][1:]
    return {r['B']: dict(zh=r['A'], en=r.get('C', ''), genes=[g for g in r.get('D', '').split('|') if g]) for r in rows if r.get('B')}


def gan_herb_names():
    rows = read_xlsx(io.BytesIO(gan_bytes('S10.')))['Mapping to concept id (UID)'][2:]
    return {r['A']: r['B'] for r in rows if r.get('B')}


def build_maps(base):
    """-> (dis_map: disease index -> sorted list of SIDs, herb_map: herb index -> UID or None, tables for the TSV)"""
    sid = gan_sid_names()
    zh2sid = {v['zh']: k for k, v in sid.items()}
    assert len(zh2sid) == len(sid)                                  # symptom names are unique
    uid = gan_herb_names()
    zh2uid = {v: k for k, v in uid.items()}
    assert len(zh2uid) == len(uid)
    dis_rows, dis_map = [], {}
    for i, (c, nm, al) in enumerate(zip(base['dis_codes'], base['dis_names'], base['dis_aliases'])):
        hits = set()
        for h in hanja_strings(nm, al):
            z = to_simp(h)
            if z in zh2sid:
                hits.add(zh2sid[z])
                dis_rows.append(dict(disCd=c, name=nm, hanja=h, simplified=z, SID=zh2sid[z]))
        if hits:
            dis_map[i] = sorted(hits)
    herb_rows, herb_map, amb = [], {}, 0
    for i, (c, nm) in enumerate(zip(base['herb_codes'], base['herb_names'])):
        hits = {}
        for h in hanja_strings(nm):
            z = to_simp(h)
            if z in zh2uid:
                hits[zh2uid[z]] = (h, z)
        if len(hits) == 1:
            u, (h, z) = next(iter(hits.items()))
            herb_map[i] = u
            herb_rows.append(dict(medCd=c, name=nm, hanja=h, simplified=z, UID=u))
        elif len(hits) > 1:
            amb += 1                                                # one KTKP herb, several UIDs: not mapped (never guessed)
    return dis_map, herb_map, pd.DataFrame(dis_rows), pd.DataFrame(herb_rows), dict(ambiguous_herbs=amb, sid=sid, uid=uid)


# ====================================================================== interactome, modules, targets
_SYM = {}


def symbol_tables():
    """gene symbol -> candidate Entrez ids. prim: official symbols of CTD (human genes), HERB 2.0 target table and HIT of Gan 2023; alias: HERB 2.0 alias column."""
    if _SYM:
        return _SYM['prim'], _SYM['alias']
    prim, alias = collections.defaultdict(set), collections.defaultdict(set)
    with gzip.open(f'{RAW}/ctd_chemical_gene/CTD_chem_gene_ixns.tsv.gz', 'rt') as f:
        for l in f:
            if l[0] == '#':
                continue
            p = l.rstrip('\n').split('\t')
            if len(p) > 7 and p[7] == '9606' and p[4].isdigit():
                prim[p[3]].add(int(p[4]))
    h2 = pd.read_csv(f'{RAW}/herb2_target_info_v2/HERB_target_info_v2.txt', sep='\t', dtype=str, usecols=['Gene_symbol', 'Gene_alias_name', 'Entrez_id'])
    for s_, al, e_ in zip(h2.Gene_symbol, h2.Gene_alias_name, h2.Entrez_id):
        if isinstance(e_, str) and e_.isdigit():
            prim[s_].add(int(e_))
            for a_ in (al.split('; ') if isinstance(al, str) else []):
                alias[a_.strip()].add(int(e_))
    hit = gan_csv('S4-1.', dtype=str, usecols=['Gene Symbol', 'entrez_id'])
    for s_, e_ in zip(hit['Gene Symbol'], hit['entrez_id']):
        if isinstance(e_, str) and e_.replace('.0', '').isdigit():
            prim[s_].add(int(e_.replace('.0', '')))
    _SYM['prim'], _SYM['alias'] = prim, alias
    return prim, alias


def resolve_symbol(sym, ix):
    """Entrez id of a symbol inside the net: the official-symbol candidates that are net nodes, kept when exactly one. Obsolete aliases are NOT resolved: Gan 2023 does not
    resolve them either (checked against the closest distances of their S8), so their modules and ours coincide."""
    prim, _ = symbol_tables()
    c = {e for e in prim.get(sym, ()) if e in ix}
    return next(iter(c)) if len(c) == 1 else None


def guney_bins(deg, bin_size=BIN_MIN):
    """degree bins of Guney et al. 2016: walk the sorted distinct degrees and close a bin once it holds >= bin_size nodes; a short last bin joins the previous one"""
    by = collections.defaultdict(list)
    for n, d in enumerate(deg):
        by[int(d)].append(n)
    vals = sorted(by)
    bins, i = [], 0
    while i < len(vals):
        val = list(by[vals[i]])
        while len(val) < bin_size:
            i += 1
            if i == len(vals):
                break
            val.extend(by[vals[i]])
        i += 1
        if len(val) < bin_size and bins:
            bins[-1] = bins[-1] + val
        else:
            bins.append(val)
    return [np.array(sorted(b), np.int64) for b in bins]


class Net:
    """largest connected component of an interactome, SID modules, herb target sets, closest-distance matrix D[sid, node] (uint8), degree bins"""

    def __init__(self, name, sids=None):
        self.name = name
        if name == 'cheng2019':
            rows = read_xlsx(f'{RAW}/cheng2019_interactome/41467_2019_9186_MOESM3_ESM.xlsx')['Human Interactome'][1:]
            e = [(int(r['A']), int(r['B'])) for r in rows if r.get('A', '').isdigit() and r.get('B', '').isdigit()]
        else:
            assert name == 'gan2019'
            e = []
            for l in gan_bytes('S2.').decode().splitlines():
                if l and l[0] != '#':
                    a, b = l.split('\t')[:2]
                    e.append((int(a), int(b)))
        e = np.array([(a, b) for a, b in e if a != b], np.int64)
        e.sort(axis=1)
        e = np.unique(e, axis=0)
        ids = np.unique(e)
        ix = {int(g): k for k, g in enumerate(ids)}
        a = np.array([ix[int(x)] for x in e[:, 0]]); b = np.array([ix[int(x)] for x in e[:, 1]])
        A = sp.coo_matrix((np.ones(len(a), np.float32), (a, b)), shape=(len(ids), len(ids))).tocsr()
        A = ((A + A.T) > 0).astype(np.float32).tocsr()
        nc, lab = connected_components(A, directed=False)
        keep = np.where(lab == np.bincount(lab).argmax())[0]
        self.n_nodes_raw, self.n_edges_raw = len(ids), len(e)
        self.A = A[keep][:, keep].tocsr()
        self.ids = ids[keep]
        self.N = len(keep)
        self.ix = {int(g): k for k, g in enumerate(self.ids)}
        self.deg = np.asarray(self.A.sum(1)).ravel().astype(int)
        self.n_edges = int(self.A.nnz // 2)
        self.bin_nodes = guney_bins(self.deg)
        self.bin_of = np.empty(self.N, np.int32)
        for k, b in enumerate(self.bin_nodes):
            self.bin_of[b] = k
        self.sids = sids
        self.modules, self.D = {}, None

    def set_modules(self, sid_info, sids):
        """modules of hospital symptoms: gene symbols -> Entrez (net nodes only) -> node indices"""
        mods, nsym, nmap = {}, {}, {}
        for s in sids:
            g = set(sid_info[s]['genes'])
            ent = {resolve_symbol(x, self.ix) for x in g} - {None}
            nsym[s], nmap[s] = len(g), len(ent)
            idx = np.array(sorted(self.ix[e] for e in ent), np.int64)
            if len(idx):
                mods[s] = idx
        self.set_module_nodes(mods, nsym, nmap)

    def set_module_nodes(self, mods, nsym=None, nmap=None, key=lambda s: int(s[1:])):
        self.modules = mods
        self.sid_list = sorted(mods, key=key)
        DM = self.dist_matrix()
        self.D = np.stack([DM[mods[s]].min(0) for s in self.sid_list])       # closest distance of every node to module s
        assert self.D.max() < 255
        self.DT = np.ascontiguousarray(self.D.T)                              # (node, sid)
        self.mod_stats = pd.DataFrame(dict(SID=self.sid_list, n_symbols=[(nsym or {}).get(s, np.nan) for s in self.sid_list],
                                           n_entrez=[(nmap or {}).get(s, np.nan) for s in self.sid_list], n_in_net=[len(mods[s]) for s in self.sid_list]))

    def dist_matrix(self):
        """all-pairs shortest-path lengths of the net (uint8), cached in _work"""
        if getattr(self, 'DM', None) is not None:
            return self.DM
        f = f'{WORK}/dist_{self.name}.npy'
        if os.path.exists(f):
            self.DM = np.load(f)
            return self.DM
        from concurrent.futures import ProcessPoolExecutor
        rs = [(self.A, a, min(a + 400, self.N)) for a in range(0, self.N, 400)]
        with ProcessPoolExecutor(THREADS) as ex:
            self.DM = np.vstack(list(ex.map(_bfs_chunk, rs)))
        np.save(f, self.DM)
        return self.DM

    def herb_targets(self):
        """UID -> node indices of its HIT targets (Gan 2023 S4-1)"""
        h = gan_csv('S4-1.', dtype=str, usecols=['概念id', 'entrez_id'])
        h = h.dropna()
        h['e'] = h.entrez_id.str.replace('.0', '', regex=False)
        h = h[h.e.str.isdigit()]
        out = {}
        for u, g in h.groupby('概念id'):
            idx = sorted({self.ix[int(e)] for e in g.e if int(e) in self.ix})
            if idx:
                out[u] = np.array(idx, np.int64)
        return out

    # ---- closest-distance proximity (Guney et al. 2016; Gan 2023): z of the observed closest distance against random target sets AND random modules of the same sizes,
    # ---- matched on degree bins (the closest distances of Gan's own null reproduce only if the module is randomised too; see validate)
    def lib(self, seed, R=NRAND, random_module=True):
        """Random library of one seed (shared by every target set and by every SID of this net).
        Draw r: for every SID a random module (same size and degree-bin counts as the real module) and, for every degree bin, a random permutation of its nodes.
        A random target set with k_b targets in bin b is the first k_b nodes of that bin's permutation (drawn without replacement inside the bin).
        cs[b][r, k, sid] = sum of the closest distances to random module r of the first k+1 nodes of permutation r of bin b."""
        rng = np.random.default_rng(seed)
        DM = self.dist_matrix()
        nb, K = len(self.bin_nodes), len(self.sid_list)
        DR = np.empty((R, self.N, K), np.uint8) if random_module else np.broadcast_to(self.DT[None], (R, self.N, K))   # random_module=False: module fixed (target-only null, kept for the validation table)
        for k, s in enumerate(self.sid_list if random_module else []):
            mod = self.modules[s]
            cnt = np.bincount(self.bin_of[mod], minlength=nb)
            rm = np.empty((R, len(mod)), np.int64); pos = 0
            for b in np.nonzero(cnt)[0]:
                c, nodes = int(cnt[b]), self.bin_nodes[b]
                if c < len(nodes):
                    idx = np.argpartition(rng.random((R, len(nodes)), dtype=np.float32), c - 1, axis=1)[:, :c]
                elif c == len(nodes):
                    idx = np.tile(np.arange(c), (R, 1))
                else:
                    idx = rng.integers(0, len(nodes), (R, c))
                rm[:, pos:pos + c] = nodes[idx]; pos += c
            for r in range(R):
                DR[r, :, k] = DM[rm[r]].min(0)
        cs = []
        for nodes in self.bin_nodes:
            perm = nodes[np.argsort(rng.random((R, len(nodes)), dtype=np.float32), axis=1)]
            cs.append(np.cumsum(np.take_along_axis(DR, perm[:, :, None], axis=1), axis=1, dtype=np.uint32))
        return cs

    def zscores(self, sets, cs, R=NRAND):
        """sets: list of node-index arrays. -> d, z (n_sets, n_sid); z = (d - mean_random) / sd_random over the R paired random draws of the library.
        A bin with more targets than nodes cycles through its permutation (a ceiling that concerns only very large unions; counted in the report)."""
        S, K = len(sets), self.D.shape[0]
        d, z = np.empty((S, K), np.float32), np.empty((S, K), np.float32)
        nb = len(self.bin_nodes)
        sz = np.array([len(b) for b in self.bin_nodes])
        self.n_overflow = 0
        for i, T in enumerate(sets):
            cnt = np.bincount(self.bin_of[T], minlength=nb)
            r = np.zeros((R, K), np.float64)
            for b in np.nonzero(cnt)[0]:
                q, rem = divmod(int(cnt[b]), int(sz[b]))
                if q:
                    r += q * cs[b][:, -1, :]
                    self.n_overflow += 1
                if rem:
                    r += cs[b][:, rem - 1, :]
            r /= len(T)
            d[i] = self.DT[T].sum(0, dtype=np.float64) / len(T)
            sd = r.std(0)
            with np.errstate(divide='ignore', invalid='ignore'):
                z[i] = np.where(sd > 0, (d[i] - r.mean(0)) / sd, np.nan)
        return d, z


def _bfs_chunk(a):
    A, lo, hi = a
    return dijkstra(A, directed=False, indices=np.arange(lo, hi), unweighted=True).astype(np.uint8)


# ====================================================================== per-formula label-free / label tables
def formula_tables(base, dis_map, herb_map, htar):
    """per analysis formula: UIDs of its mapped herbs that have targets in the net (sorted, unique) and the SIDs of its documented indications"""
    uids, docs = [], []
    for p in base['preCd']:
        uids.append(sorted({herb_map[h] for h in base['herbs_of'][p] if h in herb_map and herb_map[h] in htar}))
        docs.append(sorted({s for d in base['ind_of'][p] for s in dis_map.get(d, ())}))
    return uids, docs


def stage_map():
    base = load_base()
    dis_map, herb_map, dt, ht, info = build_maps(base)
    dt.to_csv(f'{OUT}/map_disease.tsv', sep='\t', index=False)
    ht.to_csv(f'{OUT}/map_herb.tsv', sep='\t', index=False)
    net = Net('cheng2019')
    universe = sorted({s for v in dis_map.values() for s in v}, key=lambda s: int(s[1:]))
    net.set_modules(info['sid'], universe)
    htar = net.herb_targets()
    uids, docs = formula_tables(base, dis_map, herb_map, htar)
    sp_, rows = base['split'], []
    masks = dict(train=sp_ == 'train', test=sp_ == 'test', all=np.ones(len(sp_), bool))

    def add(name, fn, denom=None):
        r = dict(measure=name, denominator=denom or '')
        for lab, m in masks.items():
            r[lab] = int(fn(m))
        rows.append(r)
    npair_fh = np.array([len(base['herbs_of'][p]) for p in base['preCd']])
    nmap = np.array([sum(h in herb_map for h in base['herbs_of'][p]) for p in base['preCd']])
    ntar = np.array([len(u) for u in uids])
    npair_fi = np.array([len(base['ind_of'][p]) for p in base['preCd']])
    nmi = np.array([sum(d in dis_map for d in base['ind_of'][p]) for p in base['preCd']])
    nd = np.array([len(d) for d in docs])
    add('formulas (analysis set)', lambda m: m.sum())
    add('lineages', lambda m: len(np.unique(base['fam'][m])))
    add('formula-herb pairs', lambda m: npair_fh[m].sum())
    add('formula-herb pairs mapped to a Gan herb UID', lambda m: nmap[m].sum(), 'formula-herb pairs')
    add('formula-herb pairs mapped, HIT targets in the net (distinct UID per formula)', lambda m: ntar[m].sum(), 'formula-herb pairs')
    add('formulas with >=1 herb with targets', lambda m: (ntar[m] >= 1).sum(), 'formulas (analysis set)')
    add('formulas with >=2 herbs with targets', lambda m: (ntar[m] >= 2).sum(), 'formulas (analysis set)')
    add('formula-indication pairs', lambda m: npair_fi[m].sum())
    add('formula-indication pairs mapped to a hospital symptom', lambda m: nmi[m].sum(), 'formula-indication pairs')
    add('formulas with >=1 mapped documented indication', lambda m: (nd[m] >= 1).sum(), 'formulas (analysis set)')
    add('eligible formulas (>=1 mapped documented indication, >=1 herb with targets)', lambda m: ((nd[m] >= 1) & (ntar[m] >= 1)).sum(), 'formulas (analysis set)')
    add('eligible formulas with >=2 herbs with targets (T2 population)', lambda m: ((nd[m] >= 1) & (ntar[m] >= 2)).sum(), 'formulas (analysis set)')
    add('distinct symptom SIDs documented by eligible formulas', lambda m: len({s for i in np.where(m & (ntar >= 1))[0] for s in docs[i]}))
    cov = pd.DataFrame(rows)
    for lab in masks:
        cov[f'pct_{lab}'] = [round(100 * r[lab] / cov.set_index('measure').loc[r['denominator'], lab], 1) if r['denominator'] else np.nan for _, r in cov.iterrows()]
    cov.to_csv(f'{OUT}/coverage.tsv', sep='\t', index=False)
    A3 = np.unpackbits(base['A3all'], axis=1, count=base['nH']).astype(bool)
    cov_any = A3.any(1)
    el = (nd >= 1) & (ntar >= 1)
    nh = np.array([len(base['herbs_of'][p]) for p in base['preCd']], float)
    kor = base['book_class'] == 'Korean'

    def shares(idx, only_mapped):
        c = np.zeros(3)
        for i in idx:
            hs = base['herbs_of'][base['preCd'][i]]
            for d in base['ind_of'][base['preCd'][i]]:
                if only_mapped and d not in dis_map:
                    continue
                c[0 if A3[d, hs].any() else 1 if cov_any[d] else 2] += 1
        return c / max(c.sum(), 1)
    rep = []
    for lab, m in masks.items():
        if lab == 'all':
            continue
        ia, ie = np.where(m)[0], np.where(m & el)[0]
        sa, se_, sm_ = shares(ia, False), shares(ie, False), shares(ie, True)
        rep += [dict(split=lab, measure='formulas', all_formulas=len(ia), eligible_formulas=len(ie), eligible_mapped_pairs=np.nan),
                dict(split=lab, measure='herbs per formula, median', all_formulas=float(np.median(nh[ia])), eligible_formulas=float(np.median(nh[ie])), eligible_mapped_pairs=np.nan),
                dict(split=lab, measure='herbs per formula, mean', all_formulas=float(nh[ia].mean()), eligible_formulas=float(nh[ie].mean()), eligible_mapped_pairs=np.nan),
                dict(split=lab, measure='share Korean books', all_formulas=float(kor[ia].mean()), eligible_formulas=float(kor[ie].mean()), eligible_mapped_pairs=np.nan),
                dict(split=lab, measure='earliest year, median', all_formulas=float(np.nanmedian(base['year'][ia])), eligible_formulas=float(np.nanmedian(base['year'][ie])), eligible_mapped_pairs=np.nan)]
        for k, nm_ in enumerate(('C1 (own herb monograph covers)', 'C2 (only other herbs cover)', 'C3 (no herb covers)')):
            rep.append(dict(split=lab, measure=f'documented-indication share {nm_}', all_formulas=float(sa[k]), eligible_formulas=float(se_[k]), eligible_mapped_pairs=float(sm_[k])))
    pd.DataFrame(rep).to_csv(f'{OUT}/representativeness.tsv', sep='\t', index=False)
    print(pd.DataFrame(rep).to_string())
    print(cov.to_string())
    print('universe SIDs (mapped from the KTKP disease vocabulary):', len(universe), '; with module genes in the net:', len(net.sid_list))
    print('herbs mapped to UID', len(herb_map), 'of', len(base['herb_codes']), '; UIDs with targets in net', len(htar), 'of', len(info['uid']), '; ambiguous herbs', info['ambiguous_herbs'])
    print('net', net.name, 'nodes', net.N, 'edges', net.n_edges, 'bins', len(net.bin_nodes), 'raw', net.n_nodes_raw, net.n_edges_raw)
    print(net.mod_stats.describe())



# ====================================================================== stage prox: z of every herb and of every formula's union of herb targets
def prox_inputs(net_name):
    base = load_base()
    dis_map, herb_map, _, _, info = build_maps(base)
    universe = sorted({s for v in dis_map.values() for s in v}, key=lambda s: int(s[1:]))     # SIDs reachable from the KTKP disease vocabulary: no label involved
    net = Net(net_name)
    net.set_modules(info['sid'], universe)
    htar = net.herb_targets()
    uids, docs = formula_tables(base, dis_map, herb_map, htar)
    return base, dis_map, herb_map, info, net, htar, uids, docs


def stage_prox():
    rows = []
    for name in NETS:
        base, dis_map, herb_map, info, net, htar, uids, docs = prox_inputs(name)
        ul = sorted(htar, key=lambda u: int(u[1:]))
        keys = sorted({tuple(u) for u in uids if len(u) >= 2})
        union = [np.unique(np.concatenate([htar[u] for u in k])) for k in keys]
        log(f'{name}: net nodes {net.N} edges {net.n_edges}; SIDs {len(net.sid_list)}; herb sets {len(ul)}; union sets {len(keys)} (sizes median {np.median([len(x) for x in union]):.0f}, max {max(len(x) for x in union)})')
        out = dict(net=name, sid_list=net.sid_list, uid_list=ul, union_keys=keys, zh=[], dh=None, zu=[], du=None, mod_stats=net.mod_stats)
        for seed in SEEDS:
            t = time.time(); cs = net.lib(seed); t_lib = time.time() - t
            t = time.time(); dh, zh = net.zscores([htar[u] for u in ul], cs); t_h = time.time() - t
            t = time.time(); du, zu = net.zscores(union, cs); t_u = time.time() - t
            out['zh'].append(zh); out['zu'].append(zu); out['dh'], out['du'] = dh, du
            rows.append(dict(net=name, seed=seed, n_sid=len(net.sid_list), n_herb_sets=len(ul), n_union_sets=len(keys), union_size_median=float(np.median([len(x) for x in union])),
                             union_size_max=max(len(x) for x in union), sec_library=round(t_lib, 1), sec_herb_sets=round(t_h, 1), sec_union_sets=round(t_u, 1),
                             sec_per_union_set=round(t_u / len(keys), 4), n_bin_overflow=net.n_overflow))
            log(rows[-1])
            if seed == SEEDS[0] and name == NETS[0]:
                progress(f'cost of union-target proximity: library {t_lib:.0f}s per seed (R={NRAND}, {len(net.sid_list)} SIDs), {t_u/len(keys)*1000:.1f} ms per union set, {len(keys)} unique unions {t_u:.0f}s per seed; all formulas feasible, no subset needed')
            del cs
        with open(f'{WORK}/prox_{name}.pkl', 'wb') as f:
            pickle.dump(out, f, protocol=4)
        pd.DataFrame(rows).to_csv(f'{OUT}/cost.tsv', sep='\t', index=False)
    progress('prox done: herb and union z for 3 seeds, both interactomes')


# ====================================================================== stage validate: does this code reproduce Gan 2023's own proximity values?
def _cmp(a, ref, d=None, dref=None):
    ok = np.isfinite(a) & np.isfinite(ref)
    df = np.abs(a - ref)[ok]
    r = dict(n_pairs=int(ok.sum()), corr=float(np.corrcoef(a[ok], ref[ok])[0, 1]), median_abs_diff=float(np.median(df)), p90_abs_diff=float(np.percentile(df, 90)),
             frac_within_0_5=float((df < .5).mean()), slope=float(np.polyfit(ref[ok], a[ok], 1)[0]))
    if d is not None:
        okd = np.isfinite(d) & np.isfinite(dref)
        r['d_exact_frac'] = float((np.abs(d - dref)[okd] < 1e-3).mean())
    return r


def stage_validate():
    base = load_base()
    sid_info = gan_sid_names()
    rows = []
    S8 = gan_csv('S8.')
    net = Net('gan2019')
    sids = [s for s in sorted(set(S8.SID) & set(sid_info), key=lambda s: int(s[1:]))]
    net.set_modules(sid_info, sids)
    htar = net.herb_targets()
    S8 = S8[S8.herb_UID.isin(htar) & S8.SID.isin(net.sid_list)]
    uids = sorted(S8.herb_UID.unique(), key=lambda u: int(u[1:]))
    piv = lambda c: S8.pivot(index='herb_UID', columns='SID', values=c).reindex(index=uids, columns=net.sid_list).values
    dref, zref = piv('HIT_proximity_d'), piv('HIT_proximity_z')
    for variant, rm in (('target and module randomised (used)', True), ('target randomised, module fixed', False)):
        for seed in SEEDS:
            cs = net.lib(seed, random_module=rm)
            d, z = net.zscores([htar[u] for u in uids], cs)
            rows.append(dict(benchmark='S8 herb x hospital symptom (HIT z, Gan interactome, S6 gene symbols)', null=variant, seed=seed, **_cmp(z, zref, d, dref)))
            log(rows[-1])
            del cs
    # S5-1: herb x UMLS symptom with the Entrez gene lists of S1 (no symbol mapping involved)
    S1 = {}
    for l in gan_bytes('S1.').decode().splitlines():
        p_ = l.split(); S1[p_[0]] = [int(x) for x in p_[1:]]
    mods = {c: np.array(sorted({net.ix[e] for e in g if e in net.ix}), np.int64) for c, g in sorted(S1.items())[:60]}
    net.set_module_nodes({c: m for c, m in mods.items() if len(m)}, key=lambda c: c)
    P5 = gan_csv('S5-1.').drop_duplicates(['herb_id', 'UMLS_id'])
    P5 = P5[P5.herb_id.isin(htar) & P5.UMLS_id.isin(net.sid_list)]
    u5 = sorted(P5.herb_id.unique(), key=lambda u: int(u[1:]))
    piv5 = lambda c: P5.pivot(index='herb_id', columns='UMLS_id', values=c).reindex(index=u5, columns=net.sid_list).values
    cs = net.lib(SEEDS[0])
    d, z = net.zscores([htar[u] for u in u5], cs)
    rows.append(dict(benchmark='S5-1 herb x UMLS symptom (HIT z, Gan interactome, S1 Entrez genes; first 60 symptoms)', null='target and module randomised (used)', seed=SEEDS[0],
                     **_cmp(z, piv5('proximity_z'), d, piv5('proximity_d'))))
    log(rows[-1])
    pd.DataFrame(rows).to_csv(f'{OUT}/validation.tsv', sep='\t', index=False)
    progress('validate done: proximity code vs Gan 2023 S8 / S5-1 (validation.tsv)')




# ====================================================================== stage combo: size-matched combination null, separation of herb target sets, herb-size variants (primary interactome only)
R_COMB = int(os.environ.get('BIO_RCOMB', 50))   # random combinations per (herb set, anchor herb), per seed
SIZE_BINS = 10                                  # herb target-set-size quantile bins for matching the random herbs
COMB_SEED = 20261120
SPLITS = tuple(os.environ.get('BIO_SPLITS', 'train,test').split(','))   # BIO_SPLITS=train while debugging: test is scored once, in the final run
SMOKE = int(os.environ.get('BIO_SMOKE', 0))   # >0: only the first SMOKE herb sets and one seed (debugging)
TAUS = (-1.645, 0.0)                            # 'proximal' = herb z <= tau: strict (one-sided 5%, primary) and 'closer than random' (sensitivity), both declared in advance
_CB = {}


def log_size(arr):
    return np.log(np.maximum(np.asarray(arr, np.float64), 1.0))


def herb_threshold(base, uids, htar):
    """train-median number of targets over the distinct herbs of the train formulas (no label involved)"""
    tr = {u for i, us in enumerate(uids) if base['split'][i] == 'train' for u in us}
    return float(np.median([len(htar[u]) for u in sorted(tr)]))


def fit_size(Z, x):
    """per-SID least squares of z on log size: (a, b) with z ~ a + b x; Z (n, K)"""
    xm = x - x.mean()
    ok = np.isfinite(Z)
    Zc = np.where(ok, Z, 0.0)
    cnt = ok.sum(0)
    zm = Zc.sum(0) / np.maximum(cnt, 1)
    b = (np.where(ok, (Z - zm) * xm[:, None], 0.0).sum(0)) / np.maximum((np.where(ok, xm[:, None] ** 2, 0.0)).sum(0), 1e-12)
    return zm - b * x.mean(), b


def eligible(docs_in, uids_v, minherbs):
    return [i for i in range(len(docs_in)) if docs_in[i] and len(uids_v[i]) >= minherbs]


def _comb_worker(a):
    ki, brow = a
    g = _CB
    key = g['keys'][ki]
    rows = [g['hidx'][u] for u in key]
    others = [r for r in rows if r != brow]
    rng = np.random.default_rng([COMB_SEED, g['seed'], ki, brow])
    need = collections.Counter(g['dec'][o] for o in others)
    keyset = set(rows)
    combos = np.empty((R_COMB, len(others)), np.int64)
    pos = 0
    for d, m in need.items():
        pool = np.array([x for x in g['pool'][d] if x not in keyset], np.int64)
        idx = np.argsort(rng.random((R_COMB, len(pool))), axis=1)[:, :m]
        combos[:, pos:pos + m] = pool[idx]
        pos += m
    sets = [np.unique(np.concatenate([g['htl'][brow]] + [g['htl'][c] for c in row])) for row in combos]
    _, zu = g['net'].zscores(sets, g['cs'])
    us = log_size([len(x) for x in sets])
    zh, zr = g['zh'], g['zhres']
    full = np.concatenate([np.full((R_COMB, 1), brow), combos], axis=1)
    Er = zu - np.nanmin(zh[full], axis=1)
    Ec = (zu - (g['au'] + g['bu'] * us[:, None])) - np.nanmin(zr[full], axis=1)
    return (ki, brow), (np.nanmean(Er, 0).astype(np.float32), np.nanstd(Er, 0).astype(np.float32), np.nanmean(Ec, 0).astype(np.float32), np.nanstd(Ec, 0).astype(np.float32))


def _sep_worker(a):
    DM, H = _CB['DM'], _CB['htl']
    i, j = a
    A, B = H[i], H[j]
    def daa(T):
        if len(T) == 1:
            return 0.0
        m = DM[np.ix_(T, T)].astype(np.float32)
        np.fill_diagonal(m, np.inf)
        return float(m.min(1).mean())
    m = DM[np.ix_(A, B)]
    dab = (m.min(1).sum() + m.min(0).sum()) / (len(A) + len(B))          # Menche et al. 2015: <d_AB> over all targets of both sets
    return (i, j), float(dab - (daa(A) + daa(B)) / 2)


def stage_combo():
    import multiprocessing as mp
    name = NETS[0]
    base, dis_map, herb_map, info, net, htar, uids, docs = prox_inputs(name)
    with open(f'{WORK}/prox_{name}.pkl', 'rb') as f:
        px = pickle.load(f)
    ul, K = px['uid_list'], len(px['sid_list'])
    hidx = {u: k for k, u in enumerate(ul)}
    htl = [htar[u] for u in ul]
    nT = np.array([len(x) for x in htl])
    thr = herb_threshold(base, uids, htar)
    sidset = set(px['sid_list'])
    docs_in = [[x for x in d if x in sidset] for d in docs]
    uids_big = [[u for u in us if len(htar[u]) >= thr] for us in uids]
    ke = lambda uv: sorted({tuple(uv[i]) for i in eligible(docs_in, uv, 2)})
    keys = {'all': ke(uids), 'big': ke(uids_big)}
    if SMOKE:
        keys = {v: k[:SMOKE] for v, k in keys.items()}
    log(f'combo: herb threshold (train median targets) {thr:.0f}; eligible keys all {len(keys["all"])} big {len(keys["big"])}; R_COMB {R_COMB}')
    dec = np.digitize(nT, np.quantile(nT, np.linspace(0, 1, SIZE_BINS + 1)[1:-1]))
    pool = {d: [k for k in range(len(ul)) if dec[k] == d] for d in np.unique(dec)}
    usz = {v: log_size([len(np.unique(np.concatenate([htar[u] for u in k]))) for k in keys[v]]) for v in keys}
    usz_px = log_size([len(np.unique(np.concatenate([htar[u] for u in k]))) for k in px['union_keys']])
    out = dict(thr=thr, R=R_COMB, keys=keys, usize=usz, uid_list=ul, nT=nT, fit_h=[], fit_u=[], zu_big=[], null={'all': [], 'big': []}, sep=None)
    # union z of the restricted herb sets (observed), per seed; library per seed shared with the null
    t_all = time.time()
    for si, seed in enumerate(SEEDS[:1] if SMOKE else SEEDS):
        cs = net.lib(seed)
        zh = px['zh'][si].astype(np.float64)
        ah, bh = fit_size(zh, np.log(np.maximum(nT, 1.0)))
        au, bu = fit_size(px['zu'][si].astype(np.float64), usz_px)
        out['fit_h'].append((ah, bh)); out['fit_u'].append((au, bu))
        zhres = zh - (ah + bh * np.log(np.maximum(nT, 1.0))[:, None])
        _, zub = net.zscores([np.unique(np.concatenate([htar[u] for u in k])) for k in keys['big']], cs)
        out['zu_big'].append(zub)
        for v in ('all', 'big'):
            tasks = set()
            for ki, k in enumerate(keys[v]):
                rows = [hidx[u] for u in k]
                zz = zh[rows]; zr = zhres[rows]
                for arr in (zz, zr):
                    ok = np.where(np.isfinite(arr), arr, np.inf)
                    tasks.update((ki, rows[j]) for j in set(ok.argmin(0).tolist()))
            tasks = sorted(tasks)
            _CB.update(net=net, cs=cs, keys=keys[v], hidx=hidx, htl=htl, dec=dec, pool=pool, zh=zh, zhres=zhres, au=au, bu=bu, seed=seed)
            t = time.time()
            with mp.get_context('fork').Pool(THREADS) as P:
                res = {}
                for n_, (kk, vv) in enumerate(P.imap_unordered(_comb_worker, tasks, chunksize=8)):
                    res[kk] = vv
                    if n_ % 2000 == 0:
                        log(f'  combo {v} seed {seed}: {n_}/{len(tasks)} ({time.time()-t:.0f}s)')
            out['null'][v].append(res)
            log(f'combo {v} seed {seed}: {len(tasks)} (herb set, anchor) pairs x {R_COMB} draws in {time.time()-t:.0f}s')
            progress(f'combo null {v} seed {seed}: {len(tasks)} anchors x {R_COMB} draws, {time.time()-t:.0f}s ({(time.time()-t_all)/60:.0f} min total)')
        del cs
    # separation s_AB (Menche) of every herb pair inside an eligible herb set; seed free
    pairs = sorted({(min(hidx[a_], hidx[b_]), max(hidx[a_], hidx[b_])) for v in keys for k in keys[v] for a_, b_ in itertools.combinations(k, 2)})
    _CB.update(DM=net.dist_matrix(), htl=htl)
    t = time.time()
    with mp.get_context('fork').Pool(THREADS) as P:
        out['sep'] = dict(P.imap_unordered(_sep_worker, pairs, chunksize=64))
    log(f'separation: {len(pairs)} herb pairs in {time.time()-t:.0f}s; share separated (s_AB >= 0): {np.mean([v >= 0 for v in out["sep"].values()]):.3f}')
    with open(f'{WORK}/combo_{name}{"_smoke" if SMOKE else ""}.pkl', 'wb') as f:
        pickle.dump(out, f, protocol=4)
    progress('combo done: size-matched combination null (3 seeds), restricted-herb unions, pair separation')


# ====================================================================== tests T1-T3
def auc1(sc, y):
    """AUC of documented (y) vs undocumented SIDs of one formula, ties count half"""
    pos, neg = sc[y], sc[~y]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def prevalence(Y, split):
    """frequency baseline: share of TRAIN formulas that document each SID (test rows never enter)"""
    return Y[split == 'train'].mean(0)


def sid_strata(base, dis_map, sid_list, herb_map=None):
    """(analysis formula x SID) -> 1 / 2 / 3, from herb monographs only (no formula label):
    C1 some herb of the formula has a monograph matching an indication that maps to the SID; C2 not C1, but some other herb has; C3 no herb has."""
    A3 = np.unpackbits(base['A3all'], axis=1, count=base['nH']).astype(bool)             # (disease, herb)
    d_of = collections.defaultdict(list)
    for d, ss in dis_map.items():
        for x in ss:
            d_of[x].append(d)
    anyherb = np.array([A3[d_of[x]].any(0) if d_of[x] else np.zeros(base['nH'], bool) for x in sid_list])        # (sid, herb): herb has a monograph for the SID
    St = np.full((len(base['preCd']), len(sid_list)), 3, np.int8)
    for i, p in enumerate(base['preCd']):
        hs = base['herbs_of'][p]
        c1 = anyherb[:, hs].any(1)
        St[i] = np.where(c1, 1, np.where(anyherb.any(1), 2, 3))
    return St



VARIANTS = ('all', 'big', 'cov')   # all mapped herbs | herbs with >= train-median number of targets | all herbs, z residualised on log target count (per SID)


def tests_inputs(name, variant='all'):
    """Per-formula score arrays (seed, formula, SID); NaN outside the evaluation population. Higher = closer = predicts 'documented'.
    best: -(min z over the formula's herbs); union: -(z of the union of targets); delta: size-matched combination-null score (see README 9.2);
    ce1/prox1/cs1 (tau -1.645) and ce0/prox0/cs0 (tau 0): complementary-exposure fraction, both-proximal fraction, complementary share among both-proximal pairs;
    generic: -(mean z of the SID over all herbs); freq: train prevalence of the SID."""
    base, dis_map, herb_map, info, net, htar, uids, docs = prox_inputs(name)
    with open(f'{WORK}/prox_{name}.pkl', 'rb') as f:
        px = pickle.load(f)
    sids = px['sid_list']
    assert sids == net.sid_list
    K, nF, nS = len(sids), len(base['preCd']), len(SEEDS)
    si = {x: k for k, x in enumerate(sids)}
    Y = np.zeros((nF, K), bool)
    for i, ds in enumerate(docs):
        for x in ds:
            if x in si:
                Y[i, si[x]] = True
    ul = px['uid_list']
    ui = {u: k for k, u in enumerate(ul)}
    nT = np.array([len(htar[u]) for u in ul])
    cb = None
    if name == NETS[0] and os.path.exists(f'{WORK}/combo_{name}.pkl'):
        with open(f'{WORK}/combo_{name}.pkl', 'rb') as f:
            cb = pickle.load(f)
    if variant != 'all':
        assert cb is not None, 'run stage combo first'
    zh = [z.astype(np.float64) for z in px['zh']]
    if variant == 'big':
        uids = [[u for u in us if len(htar[u]) >= cb['thr']] for us in uids]
        keys, ZU = cb['keys']['big'], cb['zu_big']
        keep_h = nT >= cb['thr']
    else:
        keys, ZU = px['union_keys'], [z.astype(np.float64) for z in px['zu']]
        keep_h = np.ones(len(ul), bool)
    if variant == 'cov':
        usz = log_size([len(np.unique(np.concatenate([htar[u] for u in k]))) for k in keys])
        zh = [z - (cb['fit_h'][sd][0] + cb['fit_h'][sd][1] * log_size(nT)[:, None]) for sd, z in enumerate(zh)]
        ZU = [z - (cb['fit_u'][sd][0] + cb['fit_u'][sd][1] * usz[:, None]) for sd, z in enumerate(ZU)]
    ki = {k: n for n, k in enumerate(keys)}
    sidset = set(sids)
    docs_in = [[x for x in d if x in sidset] for d in docs]
    nu = np.array([len(u) for u in uids])
    elig = [i for i in range(nF) if docs_in[i] and nu[i] >= 1]
    arr = {n: np.full((nS if n != 'freq' else 1, nF, K), np.nan, np.float32) for n in ('best', 'union', 'delta', 'generic', 'freq', 'ce1', 'prox1', 'cs1', 'ce0', 'prox0', 'cs0')}
    prev = prevalence(Y, base['split'])
    for sd in range(nS):
        arr['generic'][sd] = -np.nanmean(zh[sd][keep_h], axis=0)
    nullv = None if cb is None else cb['null']['big' if variant == 'big' else 'all']
    kn = None if cb is None else {k: n for n, k in enumerate(cb['keys']['big' if variant == 'big' else 'all'])}
    sep = None if cb is None else cb['sep']
    inf = lambda z: np.where(np.isfinite(z), z, np.inf)
    for i in elig:
        rows = [ui[u] for u in uids[i]]
        k = len(rows)
        for sd in range(nS):
            Z = zh[sd][rows]
            best = inf(Z).min(0)
            best = np.where(np.isfinite(best), best, np.nan)
            arr['best'][sd, i] = -best
            if k < 2:
                continue
            kk = ki[tuple(uids[i])]
            zu = ZU[sd][kk]
            arr['union'][sd, i] = -zu
            if nullv is not None:
                bsel = inf(Z).argmin(0)
                mu = np.full(K, np.nan); sdv = np.full(K, np.nan)
                for j in np.unique(bsel):
                    e = nullv[sd].get((kn[tuple(uids[i])], rows[j]))                # the null is keyed by the index in the eligible key list of the combo stage
                    if e is None:
                        continue
                    m = bsel == j
                    mj, sj = (e[2], e[3]) if variant == 'cov' else (e[0], e[1])
                    mu[m], sdv[m] = mj[m], sj[m]
                with np.errstate(all='ignore'):
                    arr['delta'][sd, i] = np.where(sdv > 0, -((zu - best) - mu) / sdv, np.nan)
            if variant != 'cov' and sep is not None:
                pa, pb = np.array(list(itertools.combinations(range(k), 2))).T
                sp_ = np.array([sep[(min(rows[a_], rows[b_]), max(rows[a_], rows[b_]))] >= 0 for a_, b_ in zip(pa, pb)])
                for tag, tau in (('1', TAUS[0]), ('0', TAUS[1])):
                    both = (Z[pa] <= tau) & (Z[pb] <= tau)
                    ce = both & sp_[:, None]
                    arr['prox' + tag][sd, i] = both.mean(0)
                    arr['ce' + tag][sd, i] = ce.mean(0)
                    nb = both.sum(0)
                    with np.errstate(all='ignore'):
                        arr['cs' + tag][sd, i] = np.where(nb > 0, ce.sum(0) / nb, np.nan)
    ok_rows = np.zeros(nF, bool)
    ok_rows[elig] = True
    arr['freq'][0] = np.where(ok_rows[:, None], prev[None], np.nan)                 # train prevalence of the SID, same for every formula
    arr['generic'] = np.where(ok_rows[None, :, None], arr['generic'][:, :1, :], np.nan)
    return dict(base=base, sids=sids, Y=Y, best=arr['best'], arr=arr, nu=nu, strata=sid_strata(base, dis_map, sids), prev=prev, dis_map=dis_map, uids=uids,
                variant=variant, name=name, has_combo=cb is not None, htar=htar)


# measure groups: (population minimum, arrays that must be finite, [(measure, builder)]); builder maps the per-formula AUC dict to a list over seeds of arrays
def _g1():
    return [('AUC best single herb', lambda A: A['best']), ('AUC frequency baseline', lambda A: A['freq']), ('AUC SID-generic proximity', lambda A: A['generic']),
            ('best single herb - 0.5', lambda A: [a - .5 for a in A['best']]), ('frequency baseline - 0.5', lambda A: [a - .5 for a in A['freq']]),
            ('SID-generic proximity - 0.5', lambda A: [a - .5 for a in A['generic']]),
            ('best single herb - frequency baseline', lambda A: [a - A['freq'][0] for a in A['best']]),
            ('best single herb - SID-generic proximity', lambda A: [a - g for a, g in zip(A['best'], A['generic'])])]


GROUPS_T = {
    'T1': (('best', 'freq', 'generic'), (1, 2), _g1()),
    'T2 combination null': (('best', 'delta'), (2,), [('AUC best single herb (T2 population)', lambda A: A['best']), ('AUC combination-null score', lambda A: A['delta']),
                                                      ('combination-null score - 0.5', lambda A: [a - .5 for a in A['delta']])]),
    'T2 raw union (reference, size-confounded)': (('best', 'union'), (2,), [('AUC union of targets (raw z)', lambda A: A['union']), ('union of targets - best single herb (raw z)', lambda A: [u - b for u, b in zip(A['union'], A['best'])])]),
}
for _t, _tau in (('1', TAUS[0]), ('0', TAUS[1])):
    GROUPS_T[f'T2 complementary exposure (tau {_tau})'] = ((f'ce{_t}', f'prox{_t}'), (2,), [
        ('AUC complementary-exposure fraction', lambda A, t=_t: A['ce' + t]), ('complementary-exposure fraction - 0.5', lambda A, t=_t: [a - .5 for a in A['ce' + t]]),
        ('AUC both-proximal fraction (control)', lambda A, t=_t: A['prox' + t]),
        ('complementary-exposure fraction - both-proximal fraction', lambda A, t=_t: [a - b for a, b in zip(A['ce' + t], A['prox' + t])])])
    GROUPS_T[f'T2 complementary share (tau {_tau})'] = ((f'cs{_t}',), (2,), [
        ('AUC complementary share among both-proximal pairs', lambda A, t=_t: A['cs' + t]), ('complementary share - 0.5', lambda A, t=_t: [a - .5 for a in A['cs' + t]])])


def lin_boot(vals, fam, W_seed):
    """per-lineage mean of per-formula values, then the mean over lineages; B bootstrap draws resample lineages (the step-3 'mf' estimator)"""
    lin, inv = np.unique(fam, return_inverse=True)
    m = np.bincount(inv, weights=vals, minlength=len(lin)) / np.bincount(inv, minlength=len(lin))
    W = np.random.default_rng(W_seed).multinomial(len(lin), np.full(len(lin), 1.0 / len(lin)), size=BOOT).astype(np.float32)
    return float(m.mean()), (W @ m.astype(np.float32)) / len(lin), len(lin)


def contrast(vs, fam, W_seed):
    """vs: per-seed list of per-formula value vectors (one entry when the method has no seed). -> seed-mean estimate, CI of the seed mean (draw-wise mean over seeds), claim"""
    res = [lin_boot(v, fam, W_seed) for v in vs]
    pts = np.array([r[0] for r in res])
    dr = np.mean([r[1] for r in res], axis=0)
    lo, hi = np.percentile(dr, [2.5, 97.5])
    per = [np.percentile(r[1], [2.5, 97.5]) for r in res]
    c = dict(value=float(pts.mean()), lo=float(lo), hi=float(hi), se=float(dr.std()), mdd80=float(2.8 * dr.std()), seed_values=';'.join(f'{x:+.4f}' for x in pts), n_seeds=len(pts),
             n_seeds_same_sign=int((np.sign(pts) == np.sign(pts.mean())).sum()), n_lineages=res[0][2])
    ex = lo > 0 or hi < 0
    if len(pts) == 1:
        c['claim'] = 'CI excludes 0 (1 seed)' if ex else 'not distinguishable from 0 (1 seed)'
    else:
        c['claim'] = ('supported' if c['n_seeds_same_sign'] == len(pts) else 'CI excludes 0, sign differs across seeds') if ex else 'not distinguishable from 0'
    return c



def collect(T, fsel, kind, names):
    """per-formula AUC of documented vs undocumented SIDs for every array in names, over the SIDs where all of them are finite (and in the stratum)"""
    nS = {n: T['arr'][n].shape[0] for n in names}
    out = {n: [[] for _ in range(nS[n])] for n in names}
    keep, npos = [], 0
    Y = T['Y']
    for i in fsel:
        msk = np.ones(Y.shape[1], bool) if kind == 'all' else T['strata'][i] == int(kind[1])
        for n in names:
            msk &= np.isfinite(T['arr'][n][:, i, :]).all(0)
        y = Y[i][msk]
        if y.sum() == 0 or (~y).sum() == 0:
            continue
        keep.append(i); npos += int(y.sum())
        for n in names:
            for sd in range(nS[n]):
                out[n][sd].append(auc1(T['arr'][n][sd, i][msk], y))
    return keep, {n: [np.array(v) for v in out[n]] for n in names}, npos


def stage_tests():
    allrows = []
    for name in NETS:
        for variant in (VARIANTS if name == NETS[0] and os.path.exists(f'{WORK}/combo_{name}.pkl') else ('all',)):
            T = tests_inputs(name, variant)
            base, sp_ = T['base'], T['base']['split']
            fam, bc = base['fam'], base['book_class']
            cells = [('all', 'all', 'all')] + [(f'C{k}', 'all', f'C{k}') for k in (1, 2, 3)] + [(b.lower(), b, 'all') for b in ('Korean', 'Chinese')]
            for gname, (names, pops, items) in GROUPS_T.items():
                if gname != 'T1' and not T['has_combo']:
                    continue
                if variant == 'cov' and ('exposure' in gname or 'share' in gname):
                    continue
                for split in SPLITS:
                    for popmin in pops:
                        for label, book, kind in cells:
                            fsel = np.where((sp_ == split) & (T['nu'] >= popmin) & T['Y'].any(1) & ((bc == book) if book != 'all' else True))[0]
                            keep, A, npos = collect(T, fsel, kind, names)
                            if len(keep) < 20:
                                continue
                            f_ = fam[keep]
                            for mname, fn in items:
                                c = contrast(fn(A), f_, 20261119 + 7)
                                if mname.startswith('AUC'):
                                    c['claim'] = 'level, not tested'
                                allrows.append(dict(net=name, variant=variant, group=gname, split=split, population=f'>={popmin} herb' + ('s' if popmin > 1 else ''), stratum=label,
                                                    measure=mname, n_formulas=len(keep), n_pos=npos, **c))
            log(f'{name} {variant}: tests done ({len(allrows)} rows)')
    df = pd.DataFrame(allrows)
    df.to_csv(f'{OUT}/tests.tsv' if 'test' in SPLITS else f'{WORK}/tests_{"_".join(SPLITS)}.tsv', sep='\t', index=False)
    progress(f'tests T1-T3 done on {",".join(SPLITS)}: {len(df)} rows')


# ====================================================================== T4: the declared proximity score as one feature of the step-3 logistic regression and LightGBM (model B, set (b), mapped pairs only)
def stage_t4():
    s3 = import_s3()
    T = tests_inputs(NETS[0])
    assert (T['base']['preCd'] == s3.AF.preCd.values).all()
    spl = np.asarray(s3.spl)
    P, E = spl == 'train', spl == 'test'
    st = s3.label_stats_oof(P, E, 0)
    r = s3.ROWS['b']
    sel = (P | E)[r['ii']]
    ii, vv, y, w = r['ii'][sel], r['vv'][sel], r['y'][sel], r['w'][sel]
    si = {x: k for k, x in enumerate(T['sids'])}
    ks_of_v = [[si[x] for x in T['dis_map'].get(int(d), ()) if x in si] for d in s3.V]
    nS = len(SEEDS)
    prox = np.full((nS, len(ii)), np.nan, np.float32)
    for v in np.unique(vv):
        ks = ks_of_v[v]
        if not ks:
            continue
        rows = np.where(vv == v)[0]
        for sd in range(nS):
            z = -T['best'][sd][ii[rows]][:, ks]                           # z of the best single herb, closer = more negative
            with np.errstate(all='ignore'):
                prox[sd, rows] = np.where(np.isfinite(z).any(1), np.nanmin(np.where(np.isfinite(z), z, np.inf), 1), np.nan)
    mapped = np.isfinite(prox).all(0)
    ii, vv, y, w, prox = ii[mapped], vv[mapped], y[mapped], w[mapped], prox[:, mapped]
    Xa, names, _ = s3.assemble(ii, vv, st, False)
    tr, ev = P[ii], E[ii]
    nfl = len(np.unique(s3.fam_id[ii[ev]]))
    W = s3.boot_w(nfl, 2000, s3.SEED + 7)
    log(f'T4: mapped rows train {int(tr.sum())} (pos {int(y[tr].sum())}) test {int(ev.sum())} (pos {int(y[ev].sum())}), test lineages {nfl}, features {len(names)}')
    res = {(ln, k): [] for ln in ('lr', 'lgb') for k in ('base', 'prox')}
    for sd in range(nS):
        es = s3.inner_es_mask(ii, P, sd) & tr
        fit = tr & ~es
        for k in ('base', 'prox'):
            Xk = Xa if k == 'base' else np.column_stack([Xa, prox[sd]])
            nm = names if k == 'base' else names + ['prox_best_z']
            for ln in ('lr', 'lgb'):
                m = s3.fit_model(ln, Xk[fit], y[fit], Xk[es], y[es], nm, s3.SEED + sd)
                res[(ln, k)].append(s3.evaluate(s3.predict(ln, m, Xk[ev]), ii[ev], y[ev], w[ev], W))
                log(f'  seed {sd} {ln} {k}: mf {res[(ln, k)][-1]["mf"]:.4f} roc {res[(ln, k)][-1]["roc"]:.4f} ap {res[(ln, k)][-1]["ap"]:.4f}')
    rows = []
    for ln in ('lr', 'lgb'):
        for mm in ('mf', 'roc', 'ap'):
            c = s3.seed_contrast(res[(ln, 'prox')], res[(ln, 'base')], mm)
            rows.append(dict(learner=ln, metric=mm, without=float(np.mean([a[mm] for a in res[(ln, 'base')]])), with_proximity=float(np.mean([a[mm] for a in res[(ln, 'prox')]])),
                             n_train_rows=int(tr.sum()), n_train_pos=int(y[tr].sum()), n_test_rows=int(ev.sum()), n_test_pos=int(y[ev].sum()), n_test_lineages=nfl,
                             n_test_formulas_valid=res[(ln, 'base')][0]['n_valid_formulas'], **c))
    pd.DataFrame(rows).to_csv(f'{OUT}/t4.tsv', sep='\t', index=False)
    progress('T4 done (t4.tsv)')



# ====================================================================== selftest
# ====================================================================== B1 / B2 (added after review, round 1): herb-level positive control; formula ranking within each symptom
SRC_KEY = {'東醫寶鑑': 'dongui', '耘谷本草學': 'textbook'}
B1_STRATA = ('all', 'dongui', 'textbook')


def herb_positives(base, dis_map, herb_map, ss, us, mode='exact'):
    """(stratum, herb UID) -> set of candidate SIDs that the herb's monograph indications reach. stratum 'all' = every monograph, 'dongui' / 'textbook' = herbs whose monograph source is that book.
    mode 'exact': herb_ind.tsv disease code -> dis_map (the exact symptom mapping of the formula tests). mode 'l3': the monograph match of the C1/C2/C3 strata (A3all: exact id, name and alias substring rules).
    Only herb tables and the disease -> SID map are used: no formula label."""
    herb = pd.read_csv(f'{TAB}/herb.tsv', sep='\t')
    src_of = {c: SRC_KEY.get(k) for c, k in zip(herb.medCd, herb.mono_book_key)}
    per = collections.defaultdict(set)                                            # herb index -> SIDs
    if mode == 'exact':
        hix = {c: i for i, c in enumerate(base['herb_codes'])}
        dix = {c: i for i, c in enumerate(base['dis_codes'])}
        hi = pd.read_csv(f'{TAB}/herb_ind.tsv', sep='\t')
        for m, d in zip(hi.medCd, hi.disCd):
            if m in hix and d in dix and dix[d] in dis_map:
                per[hix[m]].update(s for s in dis_map[dix[d]] if s in ss)
    else:
        A3 = np.unpackbits(base['A3all'], axis=1, count=base['nH']).astype(bool)
        d_of = collections.defaultdict(list)
        for d, v in dis_map.items():
            for s in v:
                if s in ss:
                    d_of[s].append(d)
        for s, ds in d_of.items():
            for h in np.where(A3[ds].any(0))[0]:
                per[int(h)].add(s)
    out = collections.defaultdict(set)
    for h, sset in per.items():
        if sset and h in herb_map and herb_map[h] in us:
            u = herb_map[h]
            out[('all', u)] |= sset
            k = src_of.get(base['herb_codes'][h])
            if k:
                out[(k, u)] |= sset
    return out


def summarize(pts, draws):
    """per-seed estimates and per-seed bootstrap draws -> value, CI of the seed mean, claim (the rule of contrast(): the CI excludes 0 and the sign holds in every seed)"""
    pts = np.asarray(pts, float)
    dr = np.mean(draws, axis=0)
    lo, hi = np.percentile(dr, [2.5, 97.5])
    c = dict(value=float(pts.mean()), lo=float(lo), hi=float(hi), se=float(dr.std()), mdd80=float(2.8 * dr.std()), seed_values=';'.join(f'{x:+.4f}' for x in pts), n_seeds=len(pts),
             n_seeds_same_sign=int((np.sign(pts) == np.sign(pts.mean())).sum()))
    ex = lo > 0 or hi < 0
    if len(pts) == 1:
        c['claim'] = 'CI excludes 0 (1 seed)' if ex else 'not distinguishable from 0 (1 seed)'
    else:
        c['claim'] = ('supported' if c['n_seeds_same_sign'] == len(pts) else 'CI excludes 0, sign differs across seeds') if ex else 'not distinguishable from 0'
    return c


def declared_positive(c):
    """B1 and B2 declare a positive direction: a CI that excludes 0 on the negative side is not support"""
    if c['value'] < 0 and c['claim'] in ('supported', 'CI excludes 0 (1 seed)'):
        c['claim'] = 'CI excludes 0, opposite to the declared direction'
    return c


def b1_herb_auc(Zs, pm):
    """Per-herb AUCs. Zs: list over seeds of (herbs, SIDs) z (NaN allowed); pm: bool (herbs, SIDs), the SIDs of the herb's monograph. Herbs with >= 1 positive and >= 1 negative SID.
    Scores (higher = closer = 'monograph SID'): z -> -z; gen -> -(mean z of the SID over the OTHER herbs); cen -> -(z - gen); freq -> share of the other herbs whose monograph has the SID."""
    n = pm.shape[0]
    freq = (pm.sum(0)[None, :] - pm) / (n - 1)
    G, fin = [], []
    for Z in Zs:
        f = np.isfinite(Z)
        Z0 = np.where(f, Z, 0.0)
        G.append((Z0.sum(0)[None, :] - Z0) / np.maximum(f.sum(0)[None, :] - f, 1))
        fin.append(f)
    fin = np.logical_and.reduce(fin)
    out = dict(z=[[] for _ in Zs], gen=[[] for _ in Zs], cen=[[] for _ in Zs], freq=[], rows=[], npos=0, nneg=0, sids=set())
    for r in np.where(pm.any(1))[0]:
        m = fin[r]
        y = pm[r][m]
        if y.sum() == 0 or (~y).sum() == 0:
            continue
        out['rows'].append(int(r)); out['npos'] += int(y.sum()); out['nneg'] += int((~y).sum())
        out['sids'].update(np.where(pm[r] & fin[r])[0].tolist())
        for k, Z in enumerate(Zs):
            out['z'][k].append(auc1(-Z[r][m], y))
            out['gen'][k].append(auc1(-G[k][r][m], y))
            out['cen'][k].append(auc1(-(Z[r][m] - G[k][r][m]), y))
        out['freq'].append(auc1(freq[r][m], y))
    for k_ in ('z', 'gen', 'cen'):
        out[k_] = [np.array(v) for v in out[k_]]
    out['freq'] = np.array(out['freq'])
    return out


def b1_items(A, zs, mode, st):
    """the contrasts of one (z source, positives, stratum) cell; herbs are the units of the bootstrap"""
    nh = len(A['rows'])
    z, gen, cen, fr = A['z'], A['gen'], A['cen'], A['freq']
    items = [('AUC herb z', z, True, None), ('AUC SID-generic z', gen, True, None), ('AUC SID-centred z (z minus SID-generic)', cen, True, None), ('AUC SID frequency among herbs', [fr], True, None),
             ('z - 0.5', [a - .5 for a in z], False, 'declared'), ('z - SID-generic z', [a - g for a, g in zip(z, gen)], False, 'declared'),
             ('SID-centred z - 0.5', [a - .5 for a in cen], False, 'declared'), ('z - SID frequency', [a - fr for a in z], False, None)]
    out = []
    for mname, vs, level, decl in items:
        c = contrast(vs, np.arange(nh), 20261119 + 9)
        c = dict(c, claim='level, not tested') if level else (declared_positive(c) if decl else c)
        out.append(dict(z_source=zs, positives=mode, stratum=st, measure=mname, n_herbs=nh, n_pos_pairs=A['npos'], n_neg_pairs=A['nneg'], n_sids=len(A['sids']), **c))
    return out


def stage_b1():
    base = load_base()
    dis_map, herb_map, _, _, info = build_maps(base)
    srcs = {}
    for name in NETS:
        with open(f'{WORK}/prox_{name}.pkl', 'rb') as f:
            px = pickle.load(f)
        srcs[name] = ([z.astype(np.float64) for z in px['zh']], px['uid_list'], px['sid_list'])
    zc, ul, sids = srcs[NETS[0]]
    # Gan 2023 S8: the authors' own precomputed HIT proximity z (Gan interactome), for the herbs and candidate SIDs it holds
    S8 = gan_csv('S8.').drop_duplicates(['herb_UID', 'SID'])
    piv = S8.pivot(index='herb_UID', columns='SID', values='HIT_proximity_z')
    u8, s8 = [u for u in ul if u in piv.index], [s for s in sids if s in piv.columns]
    srcs['gan2023_S8'] = ([piv.reindex(index=u8, columns=s8).values.astype(np.float64)], u8, s8)
    ux, sx = {u: k for k, u in enumerate(ul)}, {s: k for k, s in enumerate(sids)}
    iu, is_ = [ux[u] for u in u8], [sx[s] for s in s8]
    srcs['cheng2019_on_S8_pairs'] = ([z[np.ix_(iu, is_)] for z in zc], u8, s8)
    order = (NETS[0], 'gan2023_S8', 'cheng2019_on_S8_pairs', NETS[1])
    ss, us = set(sids), set(ul)
    rows, cov = [], []
    for mode in ('exact', 'l3'):
        P = herb_positives(base, dis_map, herb_map, ss, us, mode)
        for st in B1_STRATA:
            ps = {u: v for (k, u), v in P.items() if k == st}
            cov.append(dict(positives=mode, stratum=st, z_source='(all herbs with targets)', n_herbs=len(ps), n_pos_pairs=sum(len(v) for v in ps.values()), n_neg_pairs=np.nan,
                            n_sids=len({s for v in ps.values() for s in v}), tested=len(ps) >= B_MIN_UNITS))
            for zs in order:
                Zs, uids, sidl = srcs[zs]
                ui, si = {u: k for k, u in enumerate(uids)}, {s: k for k, s in enumerate(sidl)}
                pm = np.zeros((len(uids), len(sidl)), bool)
                for u, v in ps.items():
                    if u in ui:
                        for s in v:
                            if s in si:
                                pm[ui[u], si[s]] = True
                A = b1_herb_auc(Zs, pm)
                nh = len(A['rows'])
                cov.append(dict(positives=mode, stratum=st, z_source=zs, n_herbs=nh, n_pos_pairs=A['npos'], n_neg_pairs=A['nneg'], n_sids=len(A['sids']), tested=nh >= B_MIN_UNITS))
                if nh < B_MIN_UNITS:
                    continue
                rows += b1_items(A, zs, mode, st)
        log(f'b1 {mode}: {len(rows)} rows')
    # Added after the B1 result (the KTKP monograph control was null and has few herbs): the same contrasts with Gan 2023's own herb x symptom labels in S8 ('clinical occurrence', 'effective')
    # and Gan's own z, over all 160 symptoms and 384 herbs of S8. Does the proximity z carry herb-level knowledge on an independent, larger label set?
    S8a = gan_csv('S8.').drop_duplicates(['herb_UID', 'SID'])
    za = S8a.pivot(index='herb_UID', columns='SID', values='HIT_proximity_z')
    for flag, lab in (('clinical occurrence', 'gan_clinical_occurrence'), ('effective', 'gan_effective')):
        fm = S8a.pivot(index='herb_UID', columns='SID', values=flag).reindex(index=za.index, columns=za.columns).values.astype(bool)
        A = b1_herb_auc([za.values.astype(np.float64)], fm)
        cov.append(dict(positives=lab, stratum='all', z_source='gan2023_S8 (all 160 symptoms)', n_herbs=len(A['rows']), n_pos_pairs=A['npos'], n_neg_pairs=A['nneg'], n_sids=len(A['sids']), tested=len(A['rows']) >= B_MIN_UNITS))
        rows += b1_items(A, 'gan2023_S8 (all 160 symptoms)', lab, 'all')
    pd.DataFrame(rows).to_csv(f'{OUT}/b1_herb_auc.tsv', sep='\t', index=False)
    pd.DataFrame(cov).to_csv(f'{OUT}/b1_coverage.tsv', sep='\t', index=False)
    progress(f'B1 done: herb-level positive control, {len(rows)} rows (b1_herb_auc.tsv, b1_coverage.tsv)')


def best_z_all(zh, uids, ui):
    """(formulas, SIDs): minimum z over the formula's herbs (NaN when the formula has no herb with targets), for EVERY formula"""
    out = np.full((len(uids), zh.shape[1]), np.nan)
    for i, us in enumerate(uids):
        if us:
            m = zh[[ui[u] for u in us]]
            b = np.where(np.isfinite(m), m, np.inf).min(0)
            out[i] = np.where(np.isfinite(b), b, np.nan)
    return out


def b2_cov(uids, htar, nF):
    """per formula: number of herbs with targets and size of the union of their targets"""
    k, nt, cache = np.array([len(u) for u in uids], float), np.zeros(nF), {}
    for i, u in enumerate(uids):
        if u:
            key = tuple(u)
            if key not in cache:
                cache[key] = len(np.unique(np.concatenate([htar[x] for x in u])))
            nt[i] = cache[key]
    return k, nt


def b2_design(k, nt, flex=False):
    a, b = np.log(np.maximum(k, 1.0)), np.log(np.maximum(nt, 1.0))
    return np.stack([np.ones_like(a), a, b] + ([a * a, b * b, a * b] if flex else []), 1)


def fit_cols(X, Z):
    """least squares of every column of Z (n, K) on X (n, p) over the rows where that column is finite -> (p, K)"""
    B = np.full((X.shape[1], Z.shape[1]), np.nan)
    for j in range(Z.shape[1]):
        m = np.isfinite(Z[:, j])
        if m.sum() > X.shape[1]:
            B[:, j] = np.linalg.lstsq(X[m], Z[m, j], rcond=None)[0]
    return B


def sid_auc_mat(sc, V, Y, cols, Wf):
    """AUC of documented vs undocumented formulas within every SID in cols. Row 0 = point estimate (unit weights); rows 1.. = weighted AUCs with the bootstrap formula weights Wf (B, formulas)
    (pair weight = product of the two formula weights; NaN when a side has no weight). sc, V, Y: (formulas, SIDs)."""
    out = np.full((1 + Wf.shape[0], len(cols)), np.nan)
    for j, s in enumerate(cols):
        p, n = V[:, s] & Y[:, s], V[:, s] & ~Y[:, s]
        a, b = sc[p, s], sc[n, s]
        C = (a[:, None] > b[None]).astype(np.float32) + np.float32(0.5) * (a[:, None] == b[None])
        out[0, j] = C.mean()
        Wp, Wn = Wf[:, p], Wf[:, n]
        num = ((Wp @ C) * Wn).sum(1)
        den = Wp.sum(1) * Wn.sum(1)
        with np.errstate(all='ignore'):
            out[1:, j] = np.where(den > 0, num / den, np.nan)
    return out


def sid_summary(mats, v):
    """mean over SIDs of the per-SID AUC matrices (one per seed); v (B, nS) = bootstrap counts of the SIDs"""
    pts, dr = [], []
    for M in mats:
        pts.append(np.nanmean(M[0]))
        Mb = M[1:]
        f = np.isfinite(Mb)
        w = v * f
        dr.append((np.where(f, Mb, 0.0) * w).sum(1) / np.maximum(w.sum(1), 1e-12))
    return summarize(pts, dr)


def stage_b2():
    rows = []
    for name, variant in (('cheng2019', 'all'), ('cheng2019', 'big'), ('gan2019', 'all')):
        T = tests_inputs(name, variant)
        base = T['base']
        sp_, fam = base['split'], base['fam']
        with open(f'{WORK}/prox_{name}.pkl', 'rb') as f:
            px = pickle.load(f)
        ui = {u: k for k, u in enumerate(px['uid_list'])}
        uids, nF = T['uids'], len(T['uids'])
        k_, nt_ = b2_cov(uids, T['htar'], nF)
        X, Xf = b2_design(k_, nt_), b2_design(k_, nt_, True)
        fit_rows = (sp_ == 'train') & (k_ >= 1)                                    # label-free: every train formula with a herb with targets
        S = {n: [] for n in ('raw', 'size', 'res', 'resf')}
        for sd in range(len(SEEDS)):
            Zb = best_z_all(px['zh'][sd].astype(np.float64), uids, ui)
            fit, fitf = X @ fit_cols(X[fit_rows], Zb[fit_rows]), Xf @ fit_cols(Xf[fit_rows], Zb[fit_rows])
            S['raw'].append(-Zb); S['size'].append(-fit); S['res'].append(-(Zb - fit)); S['resf'].append(-(Zb - fitf))
            ee = np.isfinite(T['arr']['best'][sd]) & np.isfinite(S['raw'][sd])
            assert np.allclose(T['arr']['best'][sd][ee], S['raw'][sd][ee], atol=1e-3), 'best-herb score differs from the T1 score'
        S['delta'] = [T['arr']['delta'][sd].astype(np.float64) for sd in range(len(SEEDS))] if T['has_combo'] else None
        Y, strata, nu = T['Y'], T['strata'], T['nu']
        for split in SPLITS:
            lin, inv = np.unique(fam[sp_ == split], return_inverse=True)
            W = np.random.default_rng(20261119 + 11).multinomial(len(lin), np.full(len(lin), 1.0 / len(lin)), size=BOOT).astype(np.float32)
            lidx = {l: i for i, l in enumerate(lin)}
            for popmin in (1, 2):
                if popmin == 2 and S['delta'] is None:
                    continue
                fsel = np.where((sp_ == split) & (nu >= popmin) & Y.any(1))[0]
                Wf = W[:, [lidx[fam[i]] for i in fsel]]
                names = ('raw', 'size', 'res', 'resf') if popmin == 1 else ('raw', 'res', 'delta')
                for st in (('all', 'C1', 'C2') if popmin == 1 else ('all',)):
                    for mp in ((B_MINPOS, 1) if (name, variant, st, popmin) == ('cheng2019', 'all', 'all', 1) else (B_MINPOS,)):
                        V = np.ones((len(fsel), Y.shape[1]), bool)
                        for n_ in names:
                            for sd in range(len(SEEDS)):
                                V &= np.isfinite(S[n_][sd][fsel])
                        if st != 'all':
                            V &= strata[fsel] == int(st[1])
                        Ys = Y[fsel]
                        npos, nneg = (V & Ys).sum(0), (V & ~Ys).sum(0)
                        cols = [s for s in range(Y.shape[1]) if npos[s] >= mp and nneg[s] >= 1]
                        if len(cols) < 3:
                            continue
                        used = V[:, cols].any(1)
                        meta = dict(net=name, variant=variant, split=split, population=f'>={popmin} herb' + ('s' if popmin > 1 else ''), stratum=st, min_pos=mp, n_sids=len(cols),
                                    n_pos_pairs=int(npos[cols].sum()), n_formulas=int(used.sum()), n_lineages=int(len(np.unique(fam[fsel][used]))))
                        v = np.random.default_rng(20261119 + 13).multinomial(len(cols), np.full(len(cols), 1.0 / len(cols)), size=BOOT).astype(np.float64)
                        M = {n_: [sid_auc_mat(S[n_][sd][fsel], V, Ys, cols, Wf) for sd in range(len(SEEDS))] for n_ in names}
                        sub = lambda A, b: [a - b for a in A]
                        if popmin == 1:
                            items = [('AUC best herb z, raw', M['raw'], 'level'), ('AUC formula size only (regression fit)', M['size'], 'level'), ('AUC best herb z, size-adjusted', M['res'], 'level'),
                                     ('best herb z, size-adjusted - 0.5', sub(M['res'], .5), 'declared'), ('best herb z, raw - 0.5', sub(M['raw'], .5), 'ref'),
                                     ('formula size only - 0.5', sub(M['size'], .5), 'ref'), ('best herb z, size-adjusted (flexible) - 0.5', sub(M['resf'], .5), 'declared')]
                        else:
                            items = [('AUC combination-null score', M['delta'], 'level'), ('combination-null score - 0.5', sub(M['delta'], .5), 'declared'),
                                     ('best herb z, size-adjusted - 0.5 (same formulas)', sub(M['res'], .5), 'declared'), ('best herb z, raw - 0.5 (same formulas)', sub(M['raw'], .5), 'ref')]
                        for mname, mats, kind in items:
                            c = sid_summary(mats, v)
                            c = dict(c, claim='level, not tested') if kind == 'level' else (declared_positive(c) if kind == 'declared' else c)
                            rows.append(dict(**meta, measure=mname, **c))
                        log(f'b2 {name}/{variant} {split} >={popmin} {st} min_pos {mp}: {len(cols)} SIDs, {meta["n_pos_pairs"]} documented pairs, {meta["n_formulas"]} formulas')
        del T
    pd.DataFrame(rows).to_csv(f'{OUT}/b2_symptom_auc.tsv' if 'test' in SPLITS else f'{WORK}/b2_{"_".join(SPLITS)}.tsv', sep='\t', index=False)
    progress(f'B2 done on {",".join(SPLITS)}: {len(rows)} rows')


def stage_selftest():
    lines = []

    def ok(name, cond, extra=''):
        lines.append(f'{"PASS" if cond else "FAIL"} {name} {extra}')
        print(lines[-1], flush=True)
        assert cond, name
    base = load_base()
    sid, uid = gan_sid_names(), gan_herb_names()
    # 1. mapping uniqueness
    ok('symptom names of S6 are unique', len({v['zh'] for v in sid.values()}) == len(sid))
    ok('herb names of S10 are unique', len(set(uid.values())) == len(uid))
    dis_map, herb_map, dt, ht, info = build_maps(base)
    ok('every (disease, hanja string) maps to exactly one symptom', (dt.groupby(['disCd', 'hanja']).SID.nunique() == 1).all())
    ok('every mapped hanja string equals its S6 name after OpenCC (exact, no fuzzy rule)', all(to_simp(h) == sid[x]['zh'] for h, x in zip(dt.hanja, dt.SID)))
    ok('every KTKP herb maps to at most one UID and the UID name equals the converted hanja', ht.medCd.is_unique and all(to_simp(h) == uid[u] for h, u in zip(ht.hanja, ht.UID)))
    # 2. the proximity code reproduces Gan's own values (sample)
    sids = [s for s in sorted(set(gan_csv('S8.').SID) & set(sid), key=lambda x: int(x[1:]))][:24]
    net = Net('gan2019')
    net.set_modules(sid, sids)
    htar = net.herb_targets()
    S8 = gan_csv('S8.')
    S8 = S8[S8.herb_UID.isin(htar) & S8.SID.isin(net.sid_list)]
    uids = sorted(S8.herb_UID.unique(), key=lambda u: int(u[1:]))[::6]
    piv = lambda c: S8.pivot(index='herb_UID', columns='SID', values=c).reindex(index=uids, columns=net.sid_list).values
    cs = net.lib(0)
    d, z = net.zscores([htar[u] for u in uids], cs)
    r = _cmp(z, piv('HIT_proximity_z'), d, piv('HIT_proximity_d'))
    ok('closest distances d reproduce Gan S8 (share of pairs equal to 1e-3 >= 0.95)', r['d_exact_frac'] >= 0.95, f"{r['d_exact_frac']:.3f}")
    ok('z reproduces Gan S8 (corr >= 0.9, slope within 0.8-1.1)', r['corr'] >= 0.9 and 0.8 <= r['slope'] <= 1.1, f"corr {r['corr']:.3f} slope {r['slope']:.3f} median abs diff {r['median_abs_diff']:.2f}")
    # calibration: z of fresh random degree-matched sets is ~ N(0, 1)
    rng = np.random.default_rng(99)
    rs = [rng.choice(net.N, 40, replace=False) for _ in range(300)]
    _, zr = net.zscores(rs, cs)
    ok('z of random target sets is centred and unit-scaled (|mean| < 0.4, sd 0.7-1.4; random sets here are NOT degree matched, so a hub bias is allowed)', abs(np.nanmean(zr)) < 0.4 and 0.7 < np.nanstd(zr) < 1.4, f'mean {np.nanmean(zr):.2f} sd {np.nanstd(zr):.2f}')
    # 3. test labels never enter a choice
    nF, K = len(base['preCd']), 8
    rng = np.random.default_rng(1)
    Y = rng.random((nF, K)) < .1
    Y2 = Y.copy(); Y2[base['split'] == 'test'] = ~Y2[base['split'] == 'test']
    ok('frequency baseline uses train rows only', np.allclose(prevalence(Y, base['split']), prevalence(Y2, base['split'])))
    b2 = dict(base, ind_of={p: (list(rng.integers(0, 50, 3)) if base['split'][i] == 'test' else base['ind_of'][p]) for i, p in enumerate(base['preCd'])})
    dm2, hm2, *_ = build_maps(b2)
    ok('symptom universe and herb map do not depend on formula labels', dm2 == dis_map and hm2 == herb_map)
    usid = sorted({x for v in dis_map.values() for x in v}, key=lambda x: int(x[1:]))[:20]
    ok('SID strata (C1/C2/C3) do not depend on formula labels', (sid_strata(b2, dis_map, usid) == sid_strata(base, dis_map, usid)).all())
    htar_c = {u: np.array([0]) for u in info['uid']}
    ok('herb lists per formula do not depend on indications', formula_tables(b2, dis_map, herb_map, htar_c)[0] == formula_tables(base, dis_map, herb_map, htar_c)[0])
    uh = formula_tables(base, dis_map, herb_map, htar)[0]
    ul_ = sorted(htar)
    uh2 = [u if base['split'][i] == 'train' else list(rng.choice(ul_, 3, replace=False)) for i, u in enumerate(uh)]
    ok('the herb-size threshold (study-bias control) uses train formulas only', herb_threshold(base, uh, htar) == herb_threshold(base, uh2, htar))
    # 4. AUC and bootstrap helpers
    from sklearn.metrics import roc_auc_score
    sc, y = rng.integers(0, 6, 60).astype(float), rng.random(60) < .3
    ok('per-formula AUC equals scikit-learn (ties half)', abs(auc1(sc, y) - roc_auc_score(y, sc)) < 1e-12)
    v = rng.random(200); fam = rng.integers(0, 40, 200)
    pt, bd, nl = lin_boot(v, fam, 1)
    ok('lineage bootstrap is centred on the point estimate', abs(bd.mean() - pt) < 0.01 and nl == len(np.unique(fam)))
    # 5. B1 and B2 helpers (added after review, round 1)
    allsid = {x for v in dis_map.values() for x in v}
    ok('B1 monograph SIDs come from the herb tables and the symptom map only (no formula label)',
       herb_positives(base, dis_map, herb_map, allsid, set(htar)) == herb_positives(b2, dis_map, herb_map, allsid, set(htar)) and len(herb_positives(base, dis_map, herb_map, allsid, set(htar))) > 0)
    Zt, pmt = rng.normal(size=(30, 12)), rng.random((30, 12)) < .25
    A = b1_herb_auc([Zt], pmt)
    r0 = A['rows'][0]
    g0 = (Zt.sum(0) - Zt[r0]) / 29
    ok('B1 per-herb AUCs equal scikit-learn and the SID-generic control leaves the herb itself out',
       abs(A['z'][0][0] - roc_auc_score(pmt[r0], -Zt[r0])) < 1e-12 and abs(A['gen'][0][0] - roc_auc_score(pmt[r0], -g0)) < 1e-12 and abs(A['cen'][0][0] - roc_auc_score(pmt[r0], -(Zt[r0] - g0))) < 1e-12)
    sct, Yt = rng.normal(size=(80, 3)), rng.random((80, 3)) < .3
    Vt, Wt = np.ones((80, 3), bool), rng.multinomial(80, np.full(80, 1 / 80), size=400).astype(np.float32)
    M = sid_auc_mat(sct, Vt, Yt, [0, 1, 2], Wt)
    M1 = sid_auc_mat(sct, Vt, Yt, [0, 1, 2], np.ones((1, 80), np.float32))
    ok('B2 per-SID AUC equals scikit-learn; with unit weights the weighted AUC is the same', all(abs(M[0, j] - roc_auc_score(Yt[:, j], sct[:, j])) < 1e-6 for j in range(3)) and np.abs(M1[1] - M[0]).max() < 1e-5)
    ok('B2 bootstrap draws (lineage weights) centre on the point estimate', np.abs(np.nanmean(M[1:], 0) - M[0]).max() < 0.03)
    Xt = b2_design(rng.integers(1, 30, 200).astype(float), rng.integers(5, 900, 200).astype(float))
    Zt2 = Xt @ rng.normal(size=(3, 4)) + rng.normal(size=(200, 4))
    Bt = fit_cols(Xt[:100], Zt2[:100])
    ok('B2 size-adjustment: residuals on the fitted rows are orthogonal to the covariates, and the other rows do not enter the fit',
       np.abs(Xt[:100].T @ (Zt2[:100] - Xt[:100] @ Bt)).max() < 1e-8 and np.allclose(Bt, fit_cols(Xt[:100], np.vstack([Zt2[:100], rng.normal(size=(100, 4))])[:100])))
    zt3 = rng.normal(size=(7, 5))
    ok('B2 best-herb z over every formula is the minimum over its herbs', np.allclose(best_z_all(zt3, [['a', 'c'], [], ['b']], {'a': 0, 'b': 3, 'c': 6})[[0, 2]], np.vstack([zt3[[0, 6]].min(0), zt3[3]])) and np.isnan(best_z_all(zt3, [[]], {})[0]).all())
    mol_selftest(ok)
    open(f'{OUT}/selftest.txt', 'w').write('\n'.join(lines) + '\n')
    progress(f'selftest: {sum(l.startswith("PASS") for l in lines)} checks passed')



# <<< mol compute >>>
# ====================================================================== M1-M3 (added after the B1/B2 nulls, round 1): molecular convergence and indication transfer (README 9.8)
# M1: indication transfer between formulas that share no herb, through similar herb-target vectors (herb-target-shuffle null). M2: the M1 score as one feature of the step-3 model B.
# M3: herb level, is monograph indication similarity associated with target similarity (stratified Mantel permutation test). Every choice below is declared in README 9.8 before test scoring.
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
MOL_K = (5, 10, 20, 50, 100, 200, 500, 1000, 2000)       # declared k grid (top-k neighbours)
MOL_W = ('binary', 'count')                   # declared representation grid: union of the herbs' target sets, or the number of herbs hitting each target
MOL_CVREP = 3                                 # lineage-half splits of the train formulas per selection of (representation, k)
MOL_NSHUF = 20                                # shuffles per seed (3 seeds)
MOL_MINELIG = 20                              # a query formula needs at least this many eligible neighbours
MOL_SEED0 = 20261120
M3_MIN_T, M3_MIN_I, M3_MIN_F = 20, 3, 5       # herb: >= 20 targets and >= 3 monograph indications (formula-derived profile: >= 5 train formulas)
M3_NPERM, M3_BOOT, M3_NPERM_BOOT = 1000, 1000, 30


def genus_of(s):
    m = re.match(r'\s*([A-Za-z]+)', s or '')
    return m.group(1).lower() if m else None


_FAM_SYN = {'labiatae': 'lamiaceae', 'compositae': 'asteraceae', 'umbelliferae': 'apiaceae', 'leguminosae': 'fabaceae', 'papilionaceae': 'fabaceae', 'cruciferae': 'brassicaceae',
            'gramineae': 'poaceae', 'palmae': 'arecaceae', 'guttiferae': 'clusiaceae'}


def fam_keys(s):
    """botanical / zoological family keys of a KTKP famNm string: the Korean family name and every Latin family name in the parentheses (synonyms joined)"""
    keys = set()
    if not isinstance(s, str) or not s.strip():
        return keys
    ko = s.split('(')[0].strip()
    if ko:
        keys.add('ko:' + ko)
    for m in re.findall(r'\(([^()]*)\)', s):
        for t in re.findall(r'[A-Za-z]+', m):
            t = t.lower()
            if t.endswith('ae'):
                keys.add(_FAM_SYN.get(t, t))
    return keys


def _inc(rows, ncol):
    r = np.repeat(np.arange(len(rows)), [len(x) for x in rows])
    c = np.concatenate([np.asarray(x, np.int64) for x in rows]) if len(rows) else np.zeros(0, np.int64)
    return sp.csr_matrix((np.ones(len(c), np.float32), (r, c)), shape=(len(rows), ncol))


def mol_inputs():
    """label-free tables of M1-M3 from the exact mapping of stage map (+ the formula labels Y of step 3 for the reference formulas); cached in _work"""
    f = f'{WORK}/mol_inputs.pkl'
    if os.path.exists(f) and os.path.getmtime(f) >= os.path.getmtime(f'{WORK}/base.pkl'):
        with open(f, 'rb') as fh:
            return pickle.load(fh)
    s3 = import_s3()
    base = load_base()
    assert (base['preCd'] == s3.AF.preCd.values).all()
    dis_map, herb_map, _, _, info = build_maps(base)
    net = Net(NETS[0])
    htar = net.herb_targets()
    uids, _ = formula_tables(base, dis_map, herb_map, htar)
    used = sorted({u for u in herb_map.values() if u in htar})                       # herb UIDs with targets that some KTKP herb maps to
    ui = {u: k for k, u in enumerate(used)}
    tids = sorted({int(t) for u in used for t in htar[u]})
    ti = {t: k for k, t in enumerate(tids)}
    H = np.zeros((len(used), len(tids)), np.float32)
    for u in used:
        H[ui[u], [ti[int(t)] for t in htar[u]]] = 1
    nF, nH = len(base['preCd']), base['nH']
    F = _inc([[ui[u] for u in x] for x in uids], len(used))                           # formula x UID (distinct UIDs with targets)
    Mh = _inc([sorted(set(base['herbs_of'][p])) for p in base['preCd']], nH)          # formula x KTKP herb (all herbs, mapped or not)
    herb = pd.read_csv(f'{TAB}/herb.tsv', sep='\t')
    assert (herb.medCd.values == base['herb_codes']).all()
    gen = [genus_of(x) for x in herb.scinNm.fillna('')]
    gl = sorted({g for g in gen if g})
    gi = {g: k for k, g in enumerate(gl)}
    Gh = _inc([[gi[g]] if g else [] for g in gen], len(gl))
    Gf = (Mh @ Gh).tocsr()
    Gf.data[:] = 1
    nh = np.asarray(Mh.sum(1)).ravel()
    nm = np.array([sum(1 for h in set(base['herbs_of'][p]) if h in herb_map and herb_map[h] in htar) for p in base['preCd']])
    nu = np.asarray(F.sum(1)).ravel()
    pop = (nu >= 2) & (nm >= 0.7 * nh)
    sizes = H.sum(1)
    dec = np.searchsorted(np.quantile(sizes, np.linspace(0, 1, 11)[1:-1]), sizes, side='right')
    # herb level (M3): UID profiles
    hix = {c: i for i, c in enumerate(base['herb_codes'])}
    dix = {c: i for i, c in enumerate(base['dis_codes'])}
    hi = pd.read_csv(f'{TAB}/herb_ind.tsv', sep='\t')
    per, herbs_of_uid = collections.defaultdict(set), collections.defaultdict(list)
    for h, u in herb_map.items():
        if u in ui:
            herbs_of_uid[ui[u]].append(h)
    uid_of_herb = {h: ui[u] for h, u in herb_map.items() if u in ui}
    for m_, d_ in zip(hi.medCd, hi.disCd):
        if m_ in hix and d_ in dix and hix[m_] in uid_of_herb:
            per[uid_of_herb[hix[m_]]].add(dix[d_])
    MI = _inc([sorted(per.get(k, ())) for k in range(len(used))], len(dix))             # UID x disease: exact monograph disease codes
    A3 = np.unpackbits(base['A3all'], axis=1, count=nH).astype(bool)                   # disease x herb: L3 monograph match
    MI3 = _inc([sorted(set(np.where(A3[:, herbs_of_uid[k]].any(1))[0]) if herbs_of_uid[k] else []) for k in range(len(used))], len(dix))
    tax_g = [sorted({gen[h] for h in herbs_of_uid[k] if gen[h]}) for k in range(len(used))]
    tax_f = [sorted(set().union(*[fam_keys(herb.famNm.iloc[h]) for h in herbs_of_uid[k]]) if herbs_of_uid[k] else []) for k in range(len(used))]
    Ytr = np.asarray(s3.Y, bool)[base['split'] == 'train'].astype(np.float32)
    Ftr = F[np.where(base['split'] == 'train')[0]]
    ntr = np.asarray(Ftr.sum(0)).ravel()
    HR = np.asarray(Ftr.T @ Ytr) / np.maximum(ntr, 1)[:, None]                          # herb_rate: P(indication | train formula contains the herb UID)
    HR[ntr < M3_MIN_F] = np.nan
    inp = dict(preCd=base['preCd'], split=base['split'], fam=base['fam'], used=used, tids=tids, H=H, dec=dec, F=F, Mh=Mh, Gf=Gf, nh=nh, nm=nm, nu=nu, pop=pop,
               Y=np.asarray(s3.Y, bool), Cb=np.asarray(s3.C) >= 1, nV=int(s3.nV), MI=MI, MI3=MI3, tax_g=tax_g, tax_f=tax_f, HR=HR.astype(np.float32), n_train_with_uid=ntr,
               n_herbs_ktkp=len(herb_map), n_uid_used=len(used), n_genus=len(gl), n_mapped_herbs=len(uid_of_herb))
    with open(f + '.tmp', 'wb') as fh:
        pickle.dump(inp, fh, protocol=4)
    os.replace(f + '.tmp', f)
    return inp


def mol_ctx(inp):
    """index sets and static eligibility masks: query formulas (population) x train reference formulas (population); no label and no target content enters"""
    sp_, fam, pop = inp['split'], inp['fam'], inp['pop']
    tr, te = np.where(pop & (sp_ == 'train'))[0], np.where(pop & (sp_ == 'test'))[0]
    Mh, Gf = inp['Mh'], inp['Gf']
    nh = inp['nh']
    c = dict(tr=tr, te=te)
    for nm_, Q, R in (('tt', tr, tr), ('et', te, tr)):
        inter = (Mh[Q] @ Mh[R].T).toarray()
        diff = fam[Q][:, None] != fam[R][None, :]
        gsh = (Gf[Q] @ Gf[R].T).toarray()
        c[nm_] = dict(herb=(inter == 0) & diff, genus=(inter == 0) & diff & (gsh == 0), comp=(inter > 0) & diff,
                      J=(inter / (nh[Q][:, None] + nh[R][None, :] - inter)).astype(np.float32))
    allt = np.where(sp_ == 'train')[0]                                                    # compositional comparator over ANY train formula
    c['all'] = allt
    for nm_, Q in (('tt_all', tr), ('et_all', te)):
        inter = (Mh[Q] @ Mh[allt].T).toarray()
        c[nm_] = dict(comp=(inter > 0) & (fam[Q][:, None] != fam[allt][None, :]), J=(inter / (nh[Q][:, None] + nh[allt][None, :] - inter)).astype(np.float32))
    return c


def mol_vec(inp, H, w, rows):
    A = np.asarray((inp['F'][rows] @ H), np.float32)
    if w == 'binary':
        A = (A > 0).astype(np.float32)
    return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)


def topk_sorted(S, E, kmax):
    """per row the kmax most similar eligible columns, sorted by decreasing similarity; -inf marks missing (fewer eligible than kmax)"""
    Sm = np.where(E, S, -np.inf).astype(np.float32)
    kk = min(kmax, Sm.shape[1])
    idx = np.argpartition(-Sm, kk - 1, axis=1)[:, :kk]
    v = np.take_along_axis(Sm, idx, 1)
    o = np.argsort(-v, axis=1, kind='stable')
    return np.take_along_axis(idx, o, 1), np.take_along_axis(v, o, 1)


def knn_rate(idx, v, k, Yp):
    """similarity-weighted rate of every indication among the top-k neighbours (rows of Yp: reference formulas x indications, CSR)"""
    vk, ik = v[:, :k], idx[:, :k]
    w = np.where(np.isfinite(vk), np.maximum(vk, 0), 0.0)
    Wk = sp.csr_matrix((w.ravel(), (np.repeat(np.arange(len(ik)), ik.shape[1]), ik.ravel())), shape=(len(ik), Yp.shape[0]))
    return (Wk @ Yp).toarray() / np.maximum(w.sum(1), 1e-12)[:, None]


def group_auc(score, grp, y, ngrp):
    """per-group AUC, ties count half; grp ascending ints, scores in [0, 1]"""
    key = grp.astype(np.float64) * 4.0 + score.astype(np.float64)
    r = rankdata(key)
    n = np.bincount(grp, minlength=ngrp).astype(float)
    p = np.bincount(grp, weights=y.astype(float), minlength=ngrp)
    start = np.concatenate([[0.0], np.cumsum(n)[:-1]])
    s = np.bincount(grp, weights=r * y, minlength=ngrp) - p * start
    with np.errstate(all='ignore'):
        a = (s - p * (p + 1) / 2) / (p * (n - p))
    a[(p == 0) | (n - p == 0)] = np.nan
    return a


def dense_auc(Sc, Yq):
    r = rankdata(Sc, axis=1)
    p, n = Yq.sum(1).astype(float), Sc.shape[1]
    with np.errstate(all='ignore'):
        a = ((r * Yq).sum(1) - p * (p + 1) / 2) / (p * (n - p))
    a[(p == 0) | (n - p == 0)] = np.nan
    return a


def lin_mean(vals, fam):
    ok = np.isfinite(vals)
    lin, inv = np.unique(fam[ok], return_inverse=True)
    return float((np.bincount(inv, weights=vals[ok]) / np.bincount(inv)).mean())


def set_b_rows(inp, rows):
    """candidate set (b) pairs of the formulas `rows`: (local query index, indication, label)"""
    qi, vi = [], []
    for q, f in enumerate(rows):
        c = np.where(inp['Cb'][f])[0]
        qi.append(np.full(len(c), q)); vi.append(c)
    qi, vi = np.concatenate(qi), np.concatenate(vi)
    return qi, vi, inp['Y'][rows[qi], vi]


def cv_core(inp, S_by, E, rows_q, Yp, ref_rows, kind):
    """lineage-half splits of the train formulas (queries of one half, neighbours from the other): lineage-mean per-formula AUC over candidate set (b) for every (representation, k).
    S_by: representation -> (queries x reference) similarity; E: static eligibility mask (no shared herb, other lineage, ...)"""
    fam = inp['fam']
    lin_all = np.unique(fam[inp['split'] == 'train'])
    qi, vi, yy = set_b_rows(inp, rows_q)
    tab = []
    for r in range(MOL_CVREP):
        hl = np.random.default_rng(MOL_SEED0 + 7 * r).random(len(lin_all)) < 0.5
        qh, rh = hl[np.searchsorted(lin_all, fam[rows_q])], hl[np.searchsorted(lin_all, fam[ref_rows])]
        Ecv = E & (qh[:, None] != rh[None, :])
        nel = Ecv.sum(1)
        for w, S in S_by.items():
            idx, v = topk_sorted(S, Ecv, max(MOL_K))
            for k in MOL_K:
                a = group_auc(knn_rate(idx, v, k, Yp)[qi, vi], qi, yy, len(rows_q))
                a[nel < MOL_MINELIG] = np.nan
                tab.append(dict(kind=kind, representation=w, k=k, rep=r, cv_auc=lin_mean(a, fam[rows_q]), n_formulas=int(np.isfinite(a).sum())))
    return pd.DataFrame(tab)


def shuffled_H(inp, tag, j):
    """herb -> target-set shuffle: the target sets are permuted among the herb UIDs of the same target-count decile (deciles over the 430 UIDs that KTKP herbs map to)"""
    rng = np.random.default_rng(MOL_SEED0 + 1000 * tag + j)
    perm = m3_perm(inp['dec'], rng)
    return inp['H'][perm], perm


def cv_table(inp, ctx, H, variant, Yp, kind):
    tr = ctx['tr']
    A = {w: mol_vec(inp, H, w, tr) for w in MOL_W}
    return cv_core(inp, {w: A[w] @ A[w].T for w in MOL_W}, ctx['tt'][variant], tr, Yp, tr, kind)


def m1_select(inp, ctx, variant, Yp, nsel=3):
    """(representation, k) on train lineage halves. Primary: the largest train-CV gain of the real score over the score of shuffled targets (nsel shuffles of their own); literal: the largest train-CV AUC"""
    real = cv_table(inp, ctx, inp['H'], variant, Yp, 'real')
    shs = pd.concat([cv_table(inp, ctx, shuffled_H(inp, 7, j)[0], variant, Yp, f'shuffle {j}') for j in range(nsel)])
    g = real.groupby(['representation', 'k'], sort=False).cv_auc.mean()
    n = shs.groupby(['representation', 'k'], sort=False).cv_auc.mean()
    tab = pd.DataFrame(dict(cv_auc_real=g, cv_auc_shuffled=n, gain=g - n)).reset_index()
    tab['variant'] = variant
    tab['chosen_by_gain'] = (tab.gain == tab.gain.max())
    tab['chosen_by_auc'] = (tab.cv_auc_real == tab.cv_auc_real.max())
    return tab, real, shs


def cfg_of(tab, col):
    r = tab[tab[col]].iloc[0]
    return str(r.representation), int(r.k)


def test_profile(inp, ctx, H, variant, Yp, cache={}):
    """per-formula AUC (candidate set (b), all indications) of the test population for every (representation, k) of the grid, with the train formulas as reference"""
    tr, te = ctx['tr'], ctx['te']
    if 'rows' not in cache:
        cache['rows'] = set_b_rows(inp, te)
    qi, vi, yy = cache['rows']
    Yte = inp['Y'][te]
    nel = ctx['et'][variant].sum(1)
    A = {w: mol_vec(inp, H, w, np.concatenate([tr, te])) for w in MOL_W}
    out = {}
    for w in MOL_W:
        idx, v = topk_sorted(A[w][len(tr):] @ A[w][:len(tr)].T, ctx['et'][variant], max(MOL_K))
        for k in MOL_K:
            R = knn_rate(idx, v, k, Yp)
            ab, aa = group_auc(R[qi, vi], qi, yy, len(te)), dense_auc(R, Yte)
            ab[nel < MOL_MINELIG] = np.nan
            aa[nel < MOL_MINELIG] = np.nan
            out[(w, k)] = (ab, aa)
    return out


def comp_scores(inp, ctx, kind):
    """compositional neighbours (shared-herb transfer): top-k train formulas of another lineage that share at least one herb, ranked by herb Jaccard, weighted by it; k by the same train-lineage-half CV on the AUC.
    kind 'pop': reference = train formulas of the M1 population; 'any': reference = any train formula"""
    tr, te = ctx['tr'], ctx['te']
    ref = tr if kind == 'pop' else ctx['all']
    Yp = sp.csr_matrix(inp['Y'][ref].astype(np.float32))
    tt, et = (ctx['tt'], ctx['et']) if kind == 'pop' else (ctx['tt_all'], ctx['et_all'])
    rng = np.random.default_rng(MOL_SEED0 + 31)
    noise = lambda J: J + 1e-6 * rng.random(J.shape).astype(np.float32)        # random tie-break among equal Jaccard
    tab = cv_core(inp, {'jaccard': noise(tt['J'])}, tt['comp'], tr, Yp, ref, f'compositional ({kind})')
    k = int(tab.groupby('k').cv_auc.mean().idxmax())
    idx, v = topk_sorted(noise(et['J']), et['comp'], k)
    R = knn_rate(idx, v, k, Yp)
    return tab, k, R, et['comp'].sum(1)


def test_auc(inp, ctx, R, nel):
    """per-formula AUC of a test score matrix (test population x indication): candidate set (b) and all indications; NaN where undefined or fewer than MOL_MINELIG eligible neighbours"""
    te = ctx['te']
    qi, vi, yy = set_b_rows(inp, te)
    ab, aa = group_auc(R[qi, vi], qi, yy, len(te)), dense_auc(R, inp['Y'][te])
    ab[nel < MOL_MINELIG] = np.nan
    aa[nel < MOL_MINELIG] = np.nan
    return ab, aa


def contrast_p(vs, fam, W_seed):
    """contrast() plus the two-sided bootstrap p-value of the seed-mean contrast (the convention of step 3, report_holm)"""
    c = contrast(vs, fam, W_seed)
    dr = np.mean([lin_boot(v, fam, W_seed)[1] for v in vs], axis=0)
    c['p'] = float(max(2 * min((dr <= 0).mean(), (dr >= 0).mean()), 1.0 / (len(dr) + 1)))
    return c


def _save(obj, name):
    with open(f'{WORK}/{name}.tmp', 'wb') as fh:
        pickle.dump(obj, fh, protocol=4)
    os.replace(f'{WORK}/{name}.tmp', f'{WORK}/{name}')


def stage_m1():
    inp = mol_inputs()
    ctx = mol_ctx(inp)
    tr, te, fam = ctx['tr'], ctx['te'], inp['fam']
    Yp = sp.csr_matrix(inp['Y'][tr].astype(np.float32))
    t0 = time.time()
    cvs, chosen = [], {}
    for variant in ('herb', 'genus'):
        tab, _, _ = m1_select(inp, ctx, variant, Yp)
        cvs.append(tab)
        chosen[variant] = dict(gain=cfg_of(tab, 'chosen_by_gain'), auc=cfg_of(tab, 'chosen_by_auc'))
        log(f'M1 selection {variant}: by gain {chosen[variant]["gain"]}, by AUC {chosen[variant]["auc"]} ({time.time()-t0:.0f}s)')
    comp, compk = {}, {}
    for kind in ('pop', 'any'):
        tab, k, R, nel = comp_scores(inp, ctx, kind)
        comp[kind], compk[kind] = (tab, R, nel), k
        c = tab.groupby('k').cv_auc.mean()
        cvs.append(pd.DataFrame(dict(variant=f'compositional neighbours, reference {kind}', representation='herb Jaccard', k=c.index, cv_auc_real=c.values, cv_auc_shuffled=np.nan, gain=np.nan,
                                     chosen_by_gain=False, chosen_by_auc=(c.index == k))))
    pd.concat(cvs).to_csv(f'{OUT}/m1_cv_config.tsv', sep='\t', index=False)
    progress(f'M1 train CV done: herb-disjoint {chosen["herb"]}, genus-disjoint {chosen["genus"]}, compositional k {compk} (m1_cv_config.tsv)')
    if 'test' not in SPLITS:
        return
    freq = inp['Y'][ctx['all']].mean(0)
    Rf = np.tile(freq, (len(te), 1))
    state_f = f'{WORK}/m1_state.pkl'
    state = pickle.load(open(state_f, 'rb')) if os.path.exists(state_f) else {}
    if state.get('chosen') != chosen:
        state = dict(chosen=chosen, prof={})
    prof = state['prof']
    for variant in ('herb', 'genus'):
        if (variant, 'real') not in prof:
            prof[(variant, 'real')] = test_profile(inp, ctx, inp['H'], variant, Yp)
        for sd in SEEDS:
            for j in range(MOL_NSHUF):
                if (variant, sd, j) not in prof:
                    prof[(variant, sd, j)] = test_profile(inp, ctx, shuffled_H(inp, sd, j)[0], variant, Yp)
                if (j + 1) % 10 == 0:
                    _save(state, 'm1_state.pkl')
            log(f'M1 {variant} seed {sd}: {MOL_NSHUF} shuffles scored ({time.time()-t0:.0f}s)')
            progress(f'M1 test scoring {variant} seed {sd} done')
    _save(state, 'm1_state.pkl')
    rows, spread, cov = [], [], []
    ab_f, aa_f = test_auc(inp, ctx, Rf, np.full(len(te), 10 ** 6))
    abc = {k_: test_auc(inp, ctx, comp[k_][1], comp[k_][2]) for k_ in comp}
    for variant in ('herb', 'genus'):
        for ci_, cand in enumerate(('b', 'all')):
            real = prof[(variant, 'real')]
            valid = np.ones(len(te), bool)
            for cfg in real:
                valid &= np.isfinite(real[cfg][ci_])
            if variant == 'herb':
                valid &= np.isfinite(abc['pop'][ci_]) & np.isfinite(abc['any'][ci_])
            f_ = fam[te][valid]
            nlin = len(np.unique(f_))
            qi, vi, yy = set_b_rows(inp, te[valid])
            npos = int(yy.sum()) if cand == 'b' else int(inp['Y'][te[valid]].sum())
            cov.append(dict(variant=variant, cand_set=cand, test_population=len(te), scored_formulas=int(valid.sum()), lineages=nlin, positives=npos,
                            eligible_neighbours_median=float(np.median(ctx['et'][variant].sum(1))), eligible_neighbours_min=int(ctx['et'][variant].sum(1).min())))
            cfgs = [('selected by gain', ) + chosen[variant]['gain'], ('selected by AUC', ) + chosen[variant]['auc']] + [(f'grid {w} k={k}', w, k) for w in MOL_W for k in MOL_K]
            for cname, w, k in cfgs:
                if cname.startswith('grid') and variant != 'herb':
                    continue
                r_ = real[(w, k)][ci_][valid]
                nul = {sd: np.mean([prof[(variant, sd, j)][(w, k)][ci_][valid] for j in range(MOL_NSHUF)], 0) for sd in SEEDS}
                meta = dict(variant=variant, config=cname, representation=w, k=k, cand_set=cand, n_formulas=int(valid.sum()), n_pos=npos)
                items = [('AUC real', [r_], 'level'), ('AUC real - 0.5', [r_ - .5], 'ref'), ('AUC shuffled targets (mean of the shuffles)', [nul[sd] for sd in SEEDS], 'level'),
                         ('AUC real - AUC shuffled targets', [r_ - nul[sd] for sd in SEEDS], 'claim')]
                if variant == 'herb' and not cname.startswith('grid'):
                    fz = [ab_f, aa_f][ci_][valid]
                    cp, ca = abc['pop'][ci_][valid], abc['any'][ci_][valid]
                    items += [('AUC frequency baseline', [fz], 'level'), ('AUC real - frequency', [r_ - fz], 'ref'),
                              ('AUC compositional neighbours (reference: M1 population)', [cp], 'level'), ('AUC compositional neighbours (reference: any train formula)', [ca], 'level'),
                              ('compositional neighbours - frequency', [cp - fz], 'ref'), ('compositional neighbours (any) - frequency', [ca - fz], 'ref'),
                              ('AUC real - compositional neighbours', [r_ - cp], 'ref')]
                for mname, vs, kind in items:
                    c = contrast_p(vs, f_, 20261119 + 7)
                    if kind == 'level':
                        c['claim'] = 'level, not tested'
                    rows.append(dict(**meta, measure=mname, **c))
                if cname in ('selected by gain', 'selected by AUC'):
                    for sd in SEEDS:
                        for j in range(MOL_NSHUF):
                            spread.append(dict(variant=variant, config=cname, cand_set=cand, seed=sd, shuffle=j,
                                               real_minus_shuffled=lin_mean(r_ - prof[(variant, sd, j)][(w, k)][ci_][valid], f_)))
    pd.DataFrame(rows).to_csv(f'{OUT}/m1_auc.tsv', sep='\t', index=False)
    pd.DataFrame(spread).to_csv(f'{OUT}/m1_null_spread.tsv', sep='\t', index=False)
    pd.DataFrame(cov).to_csv(f'{OUT}/m1_coverage.tsv', sep='\t', index=False)
    progress(f'M1 done: {len(rows)} rows (m1_auc.tsv, m1_null_spread.tsv, m1_coverage.tsv)')


# ---------------------------------------------------------------------- M3: herb level, monograph (or formula-derived) indication similarity against target similarity
def jac_binary(X):
    X = sp.csr_matrix(X)
    inter = (X @ X.T).toarray()
    n = np.asarray(X.sum(1)).ravel()
    u = n[:, None] + n[None, :] - inter
    with np.errstate(all='ignore'):
        return np.where(u > 0, inter / u, 0.0)


def ruzicka(R):
    """weighted Jaccard (sum of minima over sum of maxima) of the rows of a non-negative matrix"""
    n = len(R)
    J = np.zeros((n, n))
    for i in range(n):
        mx = np.maximum(R[i][None, :], R).sum(1)
        J[i] = np.where(mx > 0, np.minimum(R[i][None, :], R).sum(1) / np.where(mx > 0, mx, 1), 0.0)
    return J


def wpartial(a, B_, w, Z):
    """weighted correlation of a with every column of B_ after weighted least-squares removal of the columns of Z from all of them"""
    Y = np.column_stack([a, B_])
    ZtW = Z.T * w
    beta = np.linalg.solve(ZtW @ Z, ZtW @ Y)
    R = Y - Z @ beta
    sw = w.sum()
    mu = (R * w[:, None]).sum(0) / sw
    R = R - mu
    cov = (R[:, :1] * R[:, 1:] * w[:, None]).sum(0) / sw
    va = (R[:, 0] ** 2 * w).sum() / sw
    vb = (R[:, 1:] ** 2 * w[:, None]).sum(0) / sw
    return cov / np.sqrt(va * vb)


def m3_perm(dec_e, rng):
    perm = np.arange(len(dec_e))
    for d in np.unique(dec_e):
        g = np.where(dec_e == d)[0]
        perm[g] = rng.permutation(g)
    return perm


def m3_run(inp, simI, ids, pair_filter=None, seeds=SEEDS, nperm=None, nboot=None, cfg=''):
    """Stratified Mantel-type test for the herbs `ids` (indices into inp['used']): Spearman correlation between profile similarity simI (herb x herb, over ids) and target-set Jaccard.
    Null: the target sets are permuted among herbs of the same target-count decile (deciles over these herbs); every permutation keeps the herb set and the profile similarity.
    pair sets: all pairs; cross-family pairs (both families known, no shared family key); all pairs partialled on same-genus and same-family. Returns rows and the draws (for source differences)."""
    nperm = nperm or M3_NPERM
    nboot = nboot or M3_BOOT
    n = len(ids)
    H = inp['H'][ids] > 0
    JT = jac_binary(H)
    sizes = H.sum(1)
    dec_e = np.searchsorted(np.quantile(sizes, np.linspace(0, 1, 11)[1:-1]), sizes, side='right')
    iu, ju = np.triu_indices(n, 1)
    keep = np.ones(len(iu), bool) if pair_filter is None else pair_filter[iu, ju]
    iu, ju = iu[keep], ju[keep]
    tI = simI[iu, ju]
    def share(lists):
        keys = sorted({k for l in lists for k in l})
        ki = {k: j for j, k in enumerate(keys)}
        X = _inc([[ki[k] for k in l] for l in lists], max(len(keys), 1))
        return (X @ X.T).toarray() > 0, np.array([len(l) > 0 for l in lists])
    sg, _ = share([inp['tax_g'][i] for i in ids])
    sf, kn = share([inp['tax_f'][i] for i in ids])
    same_g, same_f = sg[iu, ju], sf[iu, ju]
    cross = kn[iu] & kn[ju] & ~same_f
    Z = np.column_stack([np.ones(len(iu)), same_g.astype(float), same_f.astype(float)])
    Zp = np.linalg.pinv(Z)
    rI, rI_c = rankdata(tI), rankdata(tI[cross])
    aI = rI - Z @ (Zp @ rI)

    def stats(tT):
        rT = rankdata(tT)
        b = rT - Z @ (Zp @ rT)
        return (float(np.corrcoef(rI, rT)[0, 1]), float(np.corrcoef(rI_c, rankdata(tT[cross]))[0, 1]), float(np.corrcoef(aI, b)[0, 1])), rT
    real, rT_real = stats(JT[iu, ju])
    null = {s: [] for s in seeds}
    rT_null = []
    for s in seeds:
        rng = np.random.default_rng(MOL_SEED0 + 5000 + s)
        for p in range(nperm):
            perm = m3_perm(dec_e, rng)
            v, rT = stats(JT[perm[iu], perm[ju]])
            null[s].append(v)
            if s == seeds[0] and p < M3_NPERM_BOOT:
                rT_null.append(rT)
    null = {s: np.array(v) for s, v in null.items()}
    allnull = np.vstack([null[s] for s in seeds])
    # herb bootstrap of the excess (real minus the mean of the permutations): weighted Pearson of the global ranks, pair weight = product of the herb multiplicities
    rng = np.random.default_rng(MOL_SEED0 + 9000)
    BN_ = np.column_stack(rT_null)
    Zc = np.ones((len(iu), 1))
    draws = np.empty((nboot, 3))
    for b in range(nboot):
        m = rng.multinomial(n, np.full(n, 1.0 / n)).astype(float)
        w = m[iu] * m[ju]
        for j, (kind, wj, Zj, a_, rr, nn) in enumerate((('all', w, Zc, rI, rT_real, BN_), ('cross', w * cross, Zc, rI, rT_real, BN_), ('partial', w, Z, rI, rT_real, BN_))):
            if wj.sum() == 0:
                draws[b, j] = np.nan
                continue
            c = wpartial(a_, np.column_stack([rr, nn]), wj, Zj)
            draws[b, j] = c[0] - c[1:].mean()
    rows = []
    for j, kind in enumerate(('all pairs', 'cross-family pairs', 'all pairs, partial on same genus and same family')):
        nm_ = allnull[:, j].mean()
        d = draws[:, j][np.isfinite(draws[:, j])]
        sv = np.array([real[j] - null[s][:, j].mean() for s in seeds])
        lo, hi = np.percentile(d, [2.5, 97.5])
        excess = real[j] - nm_
        p_two = (1 + (np.abs(allnull[:, j] - nm_) >= abs(excess)).sum()) / (1 + len(allnull))
        r = dict(config=cfg, pair_set=kind, n_herbs=n, n_pairs=int((cross.sum() if j == 1 else len(iu))), rho=real[j], null_mean=nm_, null_sd=float(allnull[:, j].std()), excess=excess, lo=float(lo), hi=float(hi),
                 p_two_sided=float(p_two), n_perm=len(allnull), seed_values=';'.join(f'{x:+.4f}' for x in sv), n_seeds=len(seeds), n_seeds_same_sign=int((np.sign(sv) == np.sign(sv.mean())).sum()))
        ex = lo > 0 or hi < 0
        r['claim'] = ('supported' if r['n_seeds_same_sign'] == len(seeds) else 'CI excludes 0, sign differs across seeds') if ex else 'not distinguishable from 0'
        rows.append(r)
    return rows, draws, np.array([[real[j] - null[s][:, j].mean() for j in range(3)] for s in seeds])


def m3_diff_rows(cfg, rowsA, dA, sA, rowsB, dB, sB, labA, labB, n_herbs, seeds=SEEDS):
    """excess of source A minus excess of source B on the same herbs and pairs (paired herb-bootstrap draws and permutations)"""
    out = []
    for j, kind in enumerate(('all pairs', 'cross-family pairs', 'all pairs, partial on same genus and same family')):
        d = (dA[:, j] - dB[:, j])
        d = d[np.isfinite(d)]
        sv = sA[:, j] - sB[:, j]
        pt = rowsA[j]['excess'] - rowsB[j]['excess']
        lo, hi = np.percentile(d, [2.5, 97.5])
        r = dict(config=cfg, pair_set=kind, n_herbs=n_herbs, n_pairs=rowsA[j]['n_pairs'], rho=np.nan, null_mean=np.nan, null_sd=np.nan, excess=pt, lo=float(lo), hi=float(hi),
                 p_two_sided=float(max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1.0 / (len(d) + 1))), n_perm=rowsA[j]['n_perm'], seed_values=';'.join(f'{x:+.4f}' for x in sv), n_seeds=len(seeds),
                 n_seeds_same_sign=int((np.sign(sv) == np.sign(sv.mean())).sum()))
        ex = lo > 0 or hi < 0
        r['claim'] = 'level, not tested' if False else (('supported' if r['n_seeds_same_sign'] == len(seeds) else 'CI excludes 0, sign differs across seeds') if ex else 'not distinguishable from 0')
        r['source'] = f'{labA} minus {labB}'
        out.append(r)
    return out


def stage_m3():
    inp = mol_inputs()
    ntar = inp['H'].sum(1)
    nI, nI3 = np.asarray(inp['MI'].sum(1)).ravel(), np.asarray(inp['MI3'].sum(1)).ravel()
    ok = ntar >= M3_MIN_T
    ids_m, ids_m3, ids_f = np.where(ok & (nI >= M3_MIN_I))[0], np.where(ok & (nI3 >= M3_MIN_I))[0], np.where(ok & (inp['n_train_with_uid'] >= M3_MIN_F))[0]
    ids_b = np.array(sorted(set(ids_m) & set(ids_f)))
    cooc = (inp['F'][np.where(inp['split'] == 'train')[0]].T @ inp['F'][np.where(inp['split'] == 'train')[0]]).toarray() > 0
    rows, herbs = [], []
    t0 = time.time()

    def go(cfg, source, ids, simfun, pair_filter=None):
        r, d, s = m3_run(inp, simfun(ids), ids, pair_filter=pair_filter, cfg=cfg)
        for x in r:
            x['source'] = source
        rows.extend(r)
        herbs.append(dict(config=cfg, source=source, n_herbs=len(ids), n_herbs_family_known=int(sum(len(inp['tax_f'][i]) > 0 for i in ids)), median_targets=float(np.median(ntar[ids])),
                          n_pairs=r[0]['n_pairs'] if pair_filter is None else r[0]['n_pairs'], n_pairs_cross_family=r[1]['n_pairs']))
        log(f'M3 {cfg}: {len(ids)} herbs, {r[0]["n_pairs"]} pairs ({time.time()-t0:.0f}s)')
        return r, d, s
    sim_m = lambda ids: jac_binary(inp['MI'][ids])
    sim_m3 = lambda ids: jac_binary(inp['MI3'][ids])
    sim_f = lambda ids: ruzicka(inp['HR'][ids])
    go('monograph, exact disease codes (primary)', 'monograph', ids_m, sim_m)
    go('monograph, L3 match (sensitivity)', 'monograph L3', ids_m3, sim_m3)
    go('formula-derived herb_rate (train)', 'formula', ids_f, sim_f)
    rA, dA, sA = go('common herbs: monograph', 'monograph', ids_b, sim_m)
    rB, dB, sB = go('common herbs: formula-derived', 'formula', ids_b, sim_f)
    rows.extend(m3_diff_rows('common herbs: monograph minus formula-derived', rA, dA, sA, rB, dB, sB, 'monograph', 'formula', len(ids_b)))
    nc = ~cooc[np.ix_(ids_f, ids_f)]
    go('formula-derived, pairs that never co-occur in a train formula (sensitivity)', 'formula', ids_f, sim_f, pair_filter=nc)
    pd.DataFrame(rows).to_csv(f'{OUT}/m3_herb.tsv', sep='\t', index=False)
    pd.DataFrame(herbs).to_csv(f'{OUT}/m3_herbs.tsv', sep='\t', index=False)
    progress(f'M3 done: {len(rows)} rows (m3_herb.tsv, m3_herbs.tsv)')
# ---------------------------------------------------------------------- M2: the M1 score as one feature of the step-3 model B
def oof_folds(ctx, k=5):
    """lineage-group fold of every train-population formula: the assignment of step3_models.label_stats_oof(P, E, 0) (train families permuted, fold = rank mod 5)"""
    s3 = import_s3()
    fams = np.unique(s3.fam_id[np.where(np.asarray(s3.spl) == 'train')[0]])
    fo = {f: j % k for j, f in enumerate(np.random.default_rng(s3.SEED + 3).permutation(fams))}
    return np.array([fo[f] for f in s3.fam_id[ctx['tr']]])


def m1_feature(inp, ctx, H, rep, k, folds, ii, vv, Yp=None, variant='herb'):
    """M1 score (representation rep, top k, herb-disjoint neighbours of another lineage) of the pairs (formula ii, indication vv); NaN outside the M1 population or with fewer than MOL_MINELIG eligible neighbours.
    Test formulas: reference = every train-population formula. Train formulas: reference = the train-population formulas of the other four lineage-group folds (as the step-3 label statistics)"""
    tr, te = ctx['tr'], ctx['te']
    Yp = sp.csr_matrix(inp['Y'][tr].astype(np.float32)) if Yp is None else Yp
    A = mol_vec(inp, H, rep, np.concatenate([tr, te]))
    At, Ae = A[:len(tr)], A[len(tr):]
    Ett, Eet = ctx['tt'][variant], ctx['et'][variant]
    jobs = []
    for j in range(5):
        q, r = np.where(folds == j)[0], np.where(folds != j)[0]
        jobs.append((tr[q], At[q] @ At[r].T, Ett[np.ix_(q, r)], r))
    jobs.append((te, Ae @ At.T, Eet, np.arange(len(tr))))
    feat = np.full(len(ii), np.nan, np.float32)
    loc = np.full(len(inp['preCd']), -1)
    for qg, S, E, r in jobs:
        loc[:] = -1
        loc[qg] = np.arange(len(qg))
        rows = np.where(loc[ii] >= 0)[0]
        if not len(rows):
            continue
        idx, v = topk_sorted(S, E, k)
        R = knn_rate(idx, v, k, Yp[r])
        f = R[loc[ii[rows]], vv[rows]].astype(np.float32)
        f[E.sum(1)[loc[ii[rows]]] < MOL_MINELIG] = np.nan
        feat[rows] = f
    return feat


def stage_m2():
    inp = mol_inputs()
    ctx = mol_ctx(inp)
    s3 = import_s3()
    assert (inp['preCd'] == s3.AF.preCd.values).all() and (inp['fam'] == np.asarray(s3.fam_id)).all()
    cf = pd.read_csv(f'{OUT}/m1_cv_config.tsv', sep='\t')
    rep, kk = cfg_of(cf[cf.variant == 'herb'], 'chosen_by_gain')
    folds = oof_folds(ctx)
    spl = np.asarray(s3.spl)
    P, E = spl == 'train', spl == 'test'
    st = s3.label_stats_oof(P, E, 0)
    r = s3.ROWS['b']
    sel = (P | E)[r['ii']]
    ii, vv, y, w = r['ii'][sel], r['vv'][sel], r['y'][sel], r['w'][sel]
    t0 = time.time()
    fe = m1_feature(inp, ctx, inp['H'], rep, kk, folds, ii, vv)
    ctrl = [m1_feature(inp, ctx, shuffled_H(inp, 100 + sd, 0)[0], rep, kk, folds, ii, vv) for sd in SEEDS]
    log(f'M2: M1 feature ({rep}, k={kk}) and {len(SEEDS)} shuffled-target controls for {len(ii)} rows ({time.time()-t0:.0f}s)')
    okr = np.isfinite(fe) & np.all([np.isfinite(c) for c in ctrl], 0)
    cov = []
    for nm_, m in (('train', P[ii]), ('test', E[ii])):
        for lab, rm in (('all rows of set (b)', m), ('rows with the M1 feature', m & okr)):
            cov.append(dict(split=nm_, rows=lab, n_rows=int(rm.sum()), n_pos=int(y[rm].sum()), n_formulas=len(np.unique(ii[rm])), n_lineages=len(np.unique(s3.fam_id[ii[rm]])),
                            share_rows=float(rm.sum() / m.sum()), share_pos=float(y[rm].sum() / y[m].sum())))
    pd.DataFrame(cov).to_csv(f'{OUT}/m2_coverage.tsv', sep='\t', index=False)
    ii, vv, y, w, fe, ctrl = ii[okr], vv[okr], y[okr], w[okr], fe[okr], [c[okr] for c in ctrl]
    Xa, names, _ = s3.assemble(ii, vv, st, False)
    tr, ev = P[ii], E[ii]
    nfl = len(np.unique(s3.fam_id[ii[ev]]))
    W = s3.boot_w(nfl, 2000, s3.SEED + 7)
    log(f'M2: rows train {int(tr.sum())} (pos {int(y[tr].sum())}) test {int(ev.sum())} (pos {int(y[ev].sum())}), test lineages {nfl}, features {len(names)}')
    kinds = ('base', 'M1', 'shuffled')
    rf = f'{WORK}/m2_res.pkl'
    key = (rep, kk, len(ii))
    res = pickle.load(open(rf, 'rb')) if os.path.exists(rf) else {}
    if res.get('key') != key:
        res = dict(key=key, r={})
    for sd in range(len(SEEDS)):
        es = s3.inner_es_mask(ii, P, sd) & tr
        fit = tr & ~es
        for kd in kinds:
            Xk = Xa if kd == 'base' else np.column_stack([Xa, fe if kd == 'M1' else ctrl[sd]])
            nm = names if kd == 'base' else names + ['mol_score']
            for ln in ('lr', 'lgb'):
                if (ln, kd, sd) in res['r']:
                    continue
                m = s3.fit_model(ln, Xk[fit], y[fit], Xk[es], y[es], nm, s3.SEED + sd)
                res['r'][(ln, kd, sd)] = s3.evaluate(s3.predict(ln, m, Xk[ev]), ii[ev], y[ev], w[ev], W)
                _save(res, 'm2_res.pkl')
                log(f'  seed {sd} {ln} {kd}: mf {res["r"][(ln, kd, sd)]["mf"]:.4f} roc {res["r"][(ln, kd, sd)]["roc"]:.4f} ap {res["r"][(ln, kd, sd)]["ap"]:.4f} ({time.time()-t0:.0f}s)')
    get = lambda ln, kd: [res['r'][(ln, kd, sd)] for sd in range(len(SEEDS))]
    rows = []
    for ln in ('lr', 'lgb'):
        for mm in ('mf', 'roc', 'ap'):
            for lab, a_, b_ in (('with M1 feature - without', 'M1', 'base'), ('with shuffled-target feature - without', 'shuffled', 'base'), ('with M1 feature - with shuffled-target feature', 'M1', 'shuffled')):
                c = s3.seed_contrast(get(ln, a_), get(ln, b_), mm)
                rows.append(dict(learner=ln, metric=mm, comparison=lab, reference=float(np.mean([a[mm] for a in get(ln, b_)])), compared=float(np.mean([a[mm] for a in get(ln, a_)])),
                                 representation=rep, k=kk, n_train_rows=int(tr.sum()), n_train_pos=int(y[tr].sum()), n_test_rows=int(ev.sum()), n_test_pos=int(y[ev].sum()), n_test_lineages=nfl,
                                 n_test_formulas_valid=get(ln, 'base')[0]['n_valid_formulas'], p=s3._pvals(s3.seed_draws(get(ln, a_), get(ln, b_), mm)), **c))
    pd.DataFrame(rows).to_csv(f'{OUT}/m2.tsv', sep='\t', index=False)
    progress(f'M2 done ({rep}, k={kk}; m2.tsv, m2_coverage.tsv)')


def stage_holm():
    """Holm across the four primary claims of 9.8: M1 (set (b), selected by gain, herb-disjoint, real - shuffled targets), M2 LR, M2 LightGBM, M3 cross-family monograph association"""
    inp = mol_inputs()
    pop = []
    for s_ in ('train', 'test'):
        m_ = inp['split'] == s_
        pop.append(dict(split=s_, formulas=int(m_.sum()), population=int((inp['pop'] & m_).sum()), share=float((inp['pop'] & m_).sum() / m_.sum()),
                        n_herb_uids_with_targets=inp['n_uid_used'], n_targets=len(inp['tids']), n_genus=inp['n_genus']))
    pd.DataFrame(pop).to_csv(f'{OUT}/m_population.tsv', sep='\t', index=False)
    a, b, c = tsv_('m1_auc'), tsv_('m2'), tsv_('m3_herb')
    fam = []
    r = a[(a.variant == 'herb') & (a.config == 'selected by gain') & (a.cand_set == 'b') & (a.measure == 'AUC real - AUC shuffled targets')].iloc[0]
    fam.append(dict(claim='M1: real - shuffled-target AUC, set (b)', effect=r.value, lo=r.lo, hi=r.hi, p=r.p, seed_values=r.seed_values, n_seeds_same_sign=r.n_seeds_same_sign, n_seeds=r.n_seeds, unit='AUC'))
    for ln, nm_ in (('lr', 'logistic regression'), ('lgb', 'LightGBM')):
        r = b[(b.learner == ln) & (b.metric == 'mf') & (b.comparison == 'with M1 feature - without')].iloc[0]
        fam.append(dict(claim=f'M2 {nm_}: per-formula AUC change with the M1 feature', effect=r.value, lo=r.lo, hi=r.hi, p=r.p, seed_values=r.seed_values, n_seeds_same_sign=r.n_seeds_same_sign, n_seeds=r.n_seeds, unit='AUC'))
    r = c[(c.config == 'monograph, exact disease codes (primary)') & (c.pair_set == 'cross-family pairs')].iloc[0]
    fam.append(dict(claim='M3: cross-family monograph association, excess over the permutation mean', effect=r.excess, lo=r.lo, hi=r.hi, p=r.p_two_sided, seed_values=r.seed_values,
                    n_seeds_same_sign=r.n_seeds_same_sign, n_seeds=r.n_seeds, unit='Spearman rho'))
    df = pd.DataFrame(fam).sort_values('p').reset_index(drop=True)
    m = len(df)
    df['holm_p'] = np.minimum(np.maximum.accumulate((m - np.arange(m)) * df.p.values), 1.0)
    df['positive_direction'] = df.effect > 0
    df['ci_excludes_0'] = (df.lo > 0) | (df.hi < 0)
    df['claim_holds'] = (df.holm_p < 0.05) & (df.lo > 0) & (df.n_seeds_same_sign == df.n_seeds) & (df.effect > 0)
    df['family_size'] = m
    df.to_csv(f'{OUT}/holm_mol.tsv', sep='\t', index=False)
    progress(f'Holm over the four primary claims done (holm_mol.tsv): {int(df.claim_holds.sum())} of {m} hold')


def mol_selftest(ok):
    inp = mol_inputs()
    ctx = mol_ctx(inp)
    rng = np.random.default_rng(5)
    H, dec = inp['H'], inp['dec']
    for tag, j in ((0, 3), (1, 7), (7, 0)):
        H2, perm = shuffled_H(inp, tag, j)
        ok(f'M1 target shuffle (tag {tag}, shuffle {j}) is a permutation of the herbs within the target-count deciles and moves most of them',
           np.array_equal(np.sort(perm), np.arange(len(H))) and (dec[perm] == dec).all() and (perm != np.arange(len(H))).mean() > .5 and np.array_equal(H2, H[perm]))
        ok(f'M1 target shuffle (tag {tag}): the multiset of target-set sizes per decile, the target popularity (per-target number of herbs) and the formulas\' herb composition are unchanged',
           all(np.array_equal(np.sort(H2.sum(1)[dec == d]), np.sort(H.sum(1)[dec == d])) for d in np.unique(dec)) and np.array_equal(H2.sum(0), H.sum(0)) and inp['F'].shape[1] == len(H))
    pm = m3_perm(dec, rng)
    ok('M3 permutation keeps every herb inside its target-count decile (is a permutation)', np.array_equal(np.sort(pm), np.arange(len(dec))) and (dec[pm] == dec).all())
    Mh, Gf, fam = inp['Mh'], inp['Gf'], inp['fam']
    for nm_, Q, R in (('test x train', ctx['te'], ctx['tr']), ('train x train', ctx['tr'], ctx['tr'])):
        E_ = ctx['et'] if nm_.startswith('test') else ctx['tt']
        inter = (Mh[Q] @ Mh[R].T).toarray()
        gsh = (Gf[Q] @ Gf[R].T).toarray()
        same = fam[Q][:, None] == fam[R][None, :]
        ok(f'M1 eligibility ({nm_}): neighbours share no KTKP herb and are of another lineage; the genus variant also shares no genus; the compositional set shares a herb',
           not (E_['herb'] & ((inter > 0) | same)).any() and not (E_['genus'] & ((inter > 0) | same | (gsh > 0))).any() and not (E_['comp'] & ((inter == 0) | same)).any()
           and np.array_equal(E_['herb'], (inter == 0) & ~same) and np.array_equal(E_['genus'], (inter == 0) & ~same & (gsh == 0)))
    folds = oof_folds(ctx)
    tr = ctx['tr']
    q0 = tr[folds == 0]
    qi, vi, _ = set_b_rows(inp, q0)
    ii0, vv0 = q0[qi], vi
    Ytr = inp['Y'][tr].astype(np.float32)
    Y2 = Ytr.copy()
    Y2[folds == 0] = rng.random((int((folds == 0).sum()), Y2.shape[1])) < .3
    Y3 = Ytr.copy()
    Y3[folds != 0] = rng.random((int((folds != 0).sum()), Y3.shape[1])) < .3
    f0 = m1_feature(inp, ctx, H, 'count', 50, folds, ii0, vv0)
    f2 = m1_feature(inp, ctx, H, 'count', 50, folds, ii0, vv0, Yp=sp.csr_matrix(Y2))
    f3 = m1_feature(inp, ctx, H, 'count', 50, folds, ii0, vv0, Yp=sp.csr_matrix(Y3))
    fin = np.isfinite(f0)
    ok('M1 score of a train formula does not depend on the labels of its own lineage-group fold (own label, own lineage), and does depend on the other folds (the check is not vacuous)',
       fin.sum() > 1000 and np.array_equal(np.isfinite(f2), fin) and np.allclose(f0[fin], f2[fin]) and np.abs(f0[fin] - f3[fin]).max() > 1e-3, f'({int(fin.sum())} pairs)')
    gt = np.sort(rng.integers(0, 6, 400))
    yt = rng.random(400) < .3
    yt[gt == 5] = False
    sc = np.round(rng.random(400), 1)
    ga = group_auc(sc, gt, yt, 6)
    ok('M1 group_auc equals scikit-learn (ties counted half; a group without a positive is NaN)',
       all(abs(ga[g] - roc_auc_score(yt[gt == g], sc[gt == g])) < 1e-9 for g in range(5)) and np.isnan(ga[5]))
    Rt, Yt = rng.random((9, 30)).round(1), rng.random((9, 30)) < .3
    da = dense_auc(Rt, Yt)
    ok('M1 dense_auc equals scikit-learn', all(abs(da[i] - roc_auc_score(Yt[i], Rt[i])) < 1e-9 for i in range(9) if 0 < Yt[i].sum() < 30))
    St, Et, Yq = rng.random((6, 40)).astype(np.float32), rng.random((6, 40)) < .8, rng.random((40, 5)).round()
    idx, v = topk_sorted(St, Et, 7)
    Rk = knn_rate(idx, v, 4, sp.csr_matrix(Yq.astype(np.float32)))
    nv = np.zeros((6, 5))
    for i in range(6):
        cand = np.where(Et[i])[0]
        top = cand[np.argsort(-St[i, cand], kind='stable')[:4]]
        nv[i] = (St[i, top, None] * Yq[top]).sum(0) / St[i, top].sum()
    ok('M1 knn_rate equals a naive similarity-weighted rate over the top-k eligible neighbours', np.allclose(Rk, nv, atol=1e-5))
# <<< /mol compute >>>


# ====================================================================== report: summary.md and README section 9 (every number comes from results/bio/*.tsv)
BEGIN, END = '<!-- bio:begin -->', '<!-- bio:end -->'


def tsv_(name, **kw):
    f = f'{OUT}/{name}.tsv'
    return pd.read_csv(f, sep='\t', **kw) if os.path.exists(f) else None


def facts():
    f = {}
    if os.path.exists(f'{WORK}/prox_{NETS[0]}.pkl'):
        with open(f'{WORK}/prox_{NETS[0]}.pkl', 'rb') as fh:
            px = pickle.load(fh)
        f.update(n_sid=len(px['sid_list']), n_herbs=len(px['uid_list']), n_unions=len(px['union_keys']))
    if os.path.exists(f'{WORK}/combo_{NETS[0]}.pkl'):
        with open(f'{WORK}/combo_{NETS[0]}.pkl', 'rb') as fh:
            cb = pickle.load(fh)
        f.update(thr=cb['thr'], r_comb=cb['R'])
    return f


def design_md():
    F = facts()
    nsid, nh = F.get('n_sid', '?'), F.get('n_herbs', '?')
    cv_ = tsv_('coverage')
    cpair = '?' if cv_ is None else '/'.join(f'{cv_[cv_.measure.str.startswith("formula-indication pairs mapped")].iloc[0][c]:.1f}%' for c in ('pct_train', 'pct_test')) + '(train/test)'
    nel = '?' if cv_ is None else f"{int(cv_[cv_.measure.str.startswith('eligible formulas (>=1')].iloc[0][['train', 'test']].sum()):,}"
    thr = f"{F['thr']:.0f}" if 'thr' in F else '(train 중앙값)'
    return f"""## 9. 생물학적 질문: 약재 표적과 적응증의 네트워크 근접성

**파일럿.** 이 절 전체가 파일럿이다. 처방–적응증 쌍의 {cpair}만 병원 증상 사전에 사상되기 때문이다(9.3절). 코드 `bio_network.py`, 실행 `bio_run.sh`, 결과 `results/bio/`(표 TSV, `summary.md`, `selftest.txt`; 그림은 승인 전이라 커밋하지 않는다). 이 절의 결과 블록은 `python bio_network.py report`가 `results/bio/*.tsv`에서 직접 써 넣은 것이다(손으로 옮긴 수치 없음). 네트워크·LLM 호출은 없고, 이름 사상은 정확 일치 규칙뿐이다.

### 9.1 질문과 이유

3~8절의 문헌 분석은 두 가지를 보였다. (P1) 약재 수준 정보, 곧 약재 각각의 효과와 약재 × 처방 맥락의 상호작용은 처방 계통과 책(한국서·중국서)을 넘어 일반화되는 적응증 신호를 담는다. (N1) 약재 사이의 조합 효과(M3 − M2′)는 0과 구분되지 않는다. 이 절은 두 결과를 기록 바깥, 곧 단백질 상호작용망 위의 약재 표적에서 다시 확인하는 외부 분자 점검이다.

생물학적으로 중요한 까닭: 네트워크 약리학은 처방이 여러 약재의 협력(synergy)으로 작용한다고 주장한다. 여러 약재의 표적을 합치면 어느 단일 약재도 닿지 못하는 질병 모듈에 닿는다는 것이다. 이 주장을 처방 수천 개의 기록된 용도(분석 대상 처방 {nel}개; 9.3절)에 대어 시험한 것은 우리가 아는 한 이 연구가 처음이다. 두 가지 결과 모두 정보가 있다. (가) 기록된 적응증이 가장 가까운 단일 약재의 근접성만 따르고, 합친 표적이 같은 크기의 무작위 약재 조합보다 더 가깝지 않으면, 분자 수준도 문헌 결과와 같은 그림이다(가산적, 약재 수준). (나) 합친 표적이 같은 크기의 무작위 조합보다 가깝고, 특히 어느 약재의 단일 적응증에도 없는 적응증(C3)에서 그러하면, 분자 수준에서 창발적 조합의 증거이다. 어느 쪽이든 이 절은 기록 안의 규칙(3~8절)을 바꾸지 않는다.

약재 수준 양성 대조와 증상별 순위(added after review (round 1)). 위 두 결과가 영가설에 가까우면 "이 방법은 근접성에 지식이 없다"와 "이 방법은 약재 수준의 지식은 잡지만 처방 수준에서는 없다"를 가를 수 없다. 그래서 두 점검을 더했다. (B1) 약재 수준 양성 대조: 약재 본초(단일 약재 적응증)의 SID가 같은 약재의 다른 SID보다 가까운가, 그리고 어느 약재에나 가까운 SID가 있다는 일반 근접성을 넘는가. (B2) 처방 수준 재검사: SID마다 처방들을 순위 매기면 SID 일반 근접성이 상수로 빠진다. B1이 양성이고 처방 수준 검정(T1, T2, B2)이 영가설로 남으면 분자 신호는 약재 수준에 있고(문헌의 P1과 같은 자리) 약재를 합쳐서 더해지는 분자 수준 조합 신호는 없다는 일관된 답이 되며, B1이 음성이면 근접성이 이 사상 사전에서 약재 수준 지식도 못 잡는 것이라 처방 수준 영가설은 정보가 약하다.

### 9.2 설계 (test 채점 전에 확정)

T1~T4와 파일럿 표지는 처음 설계이다. 패널 심사(검토 라운드 1) 뒤에 다음을 더했다(added after review (round 1)): 조합 영가설(T2 a), 분리·상보 노출(T2 b), 연구 편향 점검, 대표성 표와 최소 검출 차이, 9.1절의 글머리 틀. 모두 test 채점 전에 이 절에 선언했고, 이 절만 담은 커밋이 test 채점 커밋보다 앞선다(`git log`).

그 뒤(같은 라운드)에 test 결과를 본 다음 약재 수준 양성 대조(B1)와 증상별 처방 순위(B2)를 더했다(added after review (round 1); 아래 "B1"과 "B2" 문단, 9.1절의 마지막 문단). 두 점검은 위의 영가설 결과에 대한 해석 점검이라 test 결과를 보고 정한 설계이며 그렇게 표시한다. 이 문단과 B1·B2 설계 문단만 담은 커밋이 B1·B2 채점보다 앞선다(`git log`).

**자료와 사상(정확 일치, LLM 없음).**
- 증상: Gan 등(2023, Sci Adv) 보충 자료 S6의 병원 증상 {len(gan_sid_names())}개(중국어 이름, SID, 유전자 기호 목록). KTKP 질병 이름과 별칭의 한자(괄호 안 한자열, 또는 한글이 없는 문자열)를 OpenCC TSCharacters로 글자별 간체 변환(첫 변환)한 뒤 S6 증상 이름과 정확히 일치하면 그 SID에 사상한다. 후보 SID = 질병 사전(처방과 무관) 어디서든 사상되고 모듈 유전자가 상호작용망에 있는 증상 {nsid}개. 후보가 질병 사전에서 정해지므로 처방 라벨도 test도 들어가지 않는다.
- 약재: KTKP 약재 한자를 같은 방식으로 변환해 S10 약재 UID 이름과 정확히 일치시킨다. 한 약재가 두 UID에 닿으면 사상하지 않는다.
- 약재 표적: HIT(Gan 2023 S4-1, 약재 UID별 표적)의 한 출처만 쓰고, 상호작용망에 표적이 하나도 없는 약재는 쓰지 않는다(표적 있는 약재 UID {nh}개).
- 증상 모듈 유전자: S6 유전자 기호를 CTD(사람), HERB 2.0, HIT 표에서 Entrez로 바꾸되 상호작용망 노드 후보가 정확히 하나일 때만 쓴다. 옛 별칭은 풀지 않는다(Gan 자신의 모듈과 같아지는 것을 S8의 닫힌 거리로 확인했다; 9.4절).
- 상호작용망: Cheng 등(2019)의 최대 연결 성분이 1차이다. Gan 2023 S2 상호작용망은 민감도이다(1차와 모듈·표적은 같고 간선만 다르다).
- 분할과 계통: `step3_models`의 `spl`, `fam_id`(7절과 같은 계통 분할).

**근접성.** 폐쇄 거리(Guney 등 2016, Gan 등 2023): 표적 집합 T에서 모듈 S까지 d(T, S) = T의 각 표적에서 S의 가장 가까운 유전자까지 최단 경로 길이의 평균. z = (d − 무작위 평균) / 무작위 표준편차. 무작위 = 표적 집합과 모듈을 모두 같은 크기·같은 차수 구간(구간당 최소 {BIN_MIN} 노드, Guney 방식; 표적은 구간 안에서 비복원)에서 {NRAND}번 다시 뽑는다. 모듈도 다시 뽑는 것은 Gan 자신의 z가 그래야 재현되기 때문이다(모듈을 고정하면 상관이 떨어진다; 9.4절). 무작위 라이브러리는 시드 {len(SEEDS)}개({', '.join(map(str, SEEDS))})이고 한 시드 안에서는 모든 표적 집합과 SID가 같은 추첨을 쓴다. z는 낮을수록 가깝다.

**평가 단위와 판정.** 처방별 AUC: 처방의 문서화된 SID(양성) 대 문서화되지 않은 후보 SID(음성)를 점수로 순위 매긴다(동점은 절반). 계통 단위로 평균(계통 안 처방 평균, 이어서 계통 평균)하고 계통 부트스트랩 {BOOT}회(모든 대비에 같은 추첨)로 CI를 낸다. 시드 대비는 7절과 같다: 시드 평균의 CI가 0을 빼고 부호가 모든 시드에서 같을 때만 "supported"이다. 같은 규칙을 T1, T2, T4에 쓴다. 대상 처방 = 문서화된 사상 SID가 1개 이상이고 표적 있는 약재가 1개 이상(T2는 2개 이상, 합집합이 단일 약재와 달라지는 처방)인 처방. 빈도 기준선 = train 처방 중 그 SID가 문서화된 비율(test 라벨은 쓰지 않는다). 검정력으로 각 대비의 부트스트랩 표준오차의 2.8배(검정력 80%, 양측 5%의 최소 검출 차이)를 `mdd80` 열에 적는다.

**T1 (문서화 대 비문서화).** 점수 = 처방의 사상된 약재 중 가장 가까운 단일 약재의 z(최소 z, 선언된 집계)의 부호를 바꾼 값. 빈도 기준선과 짝지어 비교하고 0.5와도 비교한다. 대조로 처방과 무관한 SID 일반 근접성(그 SID와 모든 약재 z의 평균)도 같이 낸다. 이것은 "어떤 증상 모듈은 모든 약재에 가깝다"는 효과를 떼어 내는 대조이다.

**T2 (분자 조합; 비교 대상 재정의는 added after review (round 1)).** 합집합 = 처방의 사상된 약재 표적 전부의 합집합(같은 근접성 z). 단일 약재 대 합집합의 원자료 차이는 크기에 섞인다(합집합의 가장 가까운 거리는 가장 가까운 약재보다 늘 같거나 작고, 표적 집합이 클수록 무작위 표준편차가 줄어 z가 부풀어 오른다). 그래서 원자료 "합집합 − 최고 단일 약재"를 주 대비로 쓰지 않고 참고로만 남기며, 주 대비는 둘이다.
- (a) 크기 맞춘 조합 영가설. SID마다 가장 가까운 단일 약재(앵커)를 고르고, 앵커에 처방 자기 약재를 뺀 약재 풀에서 약재 표적 수 십분위가 같은 (k − 1)개 무작위 약재를 더한 합집합을 {F.get('r_comb', 20)}번 만들어 같은 라이브러리로 z를 계산한다. 통계량 E = z(합집합) − (조합 안 약재들의 z 중 최솟값; 관측 처방에서는 앵커의 z와 같다). 점수 = −(E_관측 − 평균 E_무작위) / 표준편차 E_무작위(앵커에 조건부이고 조합 크기를 맞춘, 합집합이 무작위 조합보다 얼마나 더 가까운가). 이 점수의 처방별 AUC가 0.5보다 큰지가 주 대비이다. 계산 비용 때문에 (처방 약재 집합, 앵커)마다 {F.get('r_comb', 20)}번이다.
- (b) 분리와 상보 노출(Cheng 등 2019, Nat Commun; added after review (round 1)). 약재 쌍 A, B의 표적 분리 s_AB = ⟨d_AB⟩ − (⟨d_AA⟩ + ⟨d_BB⟩)/2 (Menche 등 2015; ⟨d_AB⟩는 두 집합 모든 표적의 서로 반대편 집합까지 최단거리 평균). 쌍이 SID에 대해 "상보 노출" = 두 약재가 모두 가까움(z ≤ τ)이고 s_AB ≥ 0(표적 집합이 분리됨). τ = {TAUS[0]}(1차: 단측 5%)와 τ = {TAUS[1]}(민감도; 무작위보다 가까움). 처방–SID 점수 = 쌍 중 상보 노출의 비율. 대조 = 모두 가깝기만 한 쌍의 비율(분리를 보지 않는 점수), 그리고 모두 가까운 쌍 중 상보 노출의 몫. 문서화된 SID에서 상보 노출이 비문서화 SID보다 더 흔한지를 처방별 AUC로 본다.

**T3 (층).** T1과 T2를 다음에서 되풀이한다: (a) C1 = SID로 사상되는 어떤 질병이 처방 자기 약재의 단일 약재 적응증(L3 일치)에 있음, (b) C2 = 자기 약재에는 없고 다른 약재에는 있음, (c) C3 = 어떤 약재에도 없음, 한국서와 중국서. 층은 약재 단일 적응증 사전과 사상표로만 정해지고 처방 라벨은 쓰지 않는다. 창발적 조합이 있다면 C3에서 보여야 한다.

**T4 (예측으로 잇기).** 3단계 모델 B, 후보 집합 (b)의 행 중 어휘 질병이 SID에 사상되고 처방에 표적 있는 약재가 있는 행만 쓴다(train과 test 모두). 선언된 근접성 점수(질병이 SID 여럿이면 가장 가까운 SID의 가장 가까운 약재 z; 모델 시드 s는 근접성 시드 s를 쓴다)를 특징 하나로 3단계 특징 40개에 더해 로지스틱 회귀와 LightGBM을 같은 행·같은 시드에서 더하기 전후로 학습하고, test 처방별 AUC 변화와 계통 부트스트랩 CI를 낸다.

**연구 편향 점검(미리 선언; added after review (round 1)).** 표적이 많은 약재는 연구가 많이 된 약재이고 z도 표적 수에 의존한다. (i) T1과 T2를 표적 수가 train 중앙값({thr}개) 이상인 약재만으로 되풀이한다(중앙값은 train 처방의 약재에서 정한다). (ii) 약재 z와 합집합 z에서 SID별로 표적 수의 로그를 회귀로 뺀 잔차로 되풀이한다(공변량 보정).

**대표성과 검정력(added after review (round 1)).** 사상된 처방 부분집합과 전체 처방을 약재 수, 책 계열, 연도, C1/C2/C3 몫에서 견준다(9.3절). 최소 검출 차이는 위의 `mdd80`이다. 사상된 부분집합에서 3단계 처방별 AUC를 다시 내는 곳은 T4 표의 "더하기 전" 열이다(7절 전체 값과 견준다).

**B1 (약재 수준 양성 대조; added after review (round 1)).** 단위는 약재 UID(표적이 있는 약재 {nh}개 중 본초 적응증이 후보 SID에 사상되는 약재). 양성 SID = 그 약재 본초 적응증(`herb_ind.tsv`의 질병 코드)이 위의 정확 일치 사상으로 닿는 SID, 음성 = 같은 약재의 나머지 후보 SID. 약재별 AUC = 양성 SID가 음성 SID보다 z가 낮을(가까울) 확률(동점은 절반). 대조: (a) SID 일반 근접성(그 SID에서 다른 약재 전체 z의 평균; 그 약재 자신의 z는 뺀다), (b) SID 빈도(다른 약재 중 그 SID를 본초 적응증으로 가진 비율; 참고), (c) SID 일반 근접성을 뺀 z(SID 중심화)의 AUC. 약재 평균을 내고 약재 부트스트랩 {BOOT}회(모든 대비에 같은 추첨)로 CI를 내며 판정 규칙은 위와 같다. z 출처: 1차는 Cheng 상호작용망에서 이 절이 계산한 z(시드 3개); 같은 약재 × SID 쌍의 Gan 2023 S8 미리 계산된 HIT z(Gan 상호작용망; S8에 있는 약재와 후보 SID만; 값 하나); 같은 쌍에서 우리 코드의 Cheng z; 전체 약재 × 후보 SID에서 우리 코드의 Gan 상호작용망 z. 선언된 주장: 1차(Cheng, 정확 일치 양성, 모든 본초 출처)에서 "약재 평균 AUC − 0.5"와 "약재 평균 AUC − SID 일반 근접성의 AUC"가 모두 0보다 크다(CI가 0을 빼고 부호가 모든 시드에서 같다). 층은 약재의 본초 출처 책(동의보감 1613, 운곡본초학 2004)이고 약재가 {B_MIN_UNITS}개 미만이면 검정하지 않는다. 민감도로 양성을 L3 일치(7절 C1의 정의; 본초 질병 이름·별칭의 부분 문자열 규칙)로 넓힌 판을 낸다. 적용 범위(약재 수, 쌍 수)는 결과 표에 함께 싣는다. B1 결과(KTKP 본초 대조가 영가설)를 본 뒤 Gan 2023 자체 약재 × 증상 라벨(S8의 clinical occurrence, effective)로 같은 대비를 한 번 더 냈다. 이것은 위 선언에 없던 참고이며 9.5절에 그렇게 표시했다.

**B2 (증상별 처방 순위; added after review (round 1)).** T1은 처방 안에서 SID를 순위 매기므로 "어떤 증상 모듈은 모든 약재에 가깝다"는 효과가 섞인다. B2는 순위를 SID 안에서 처방 사이로 바꿔 그 효과를 상수로 뺀다. 한 분할의 대상 처방(사상 SID ≥ 1, 표적 있는 약재 ≥ 1)을 SID마다 순위 매기고 문서화된 처방(양성) 대 문서화되지 않은 처방(음성)의 SID별 AUC를 낸다(동점은 절반). 점수 = 처방의 최고 단일 약재 z(최소 z)에서 처방의 약재 수와 약재 표적 합집합 크기(둘 다 로그)에 대한 SID별 최소제곱 회귀의 적합값을 뺀 잔차의 부호를 바꾼 값(약재 수가 많으면 최솟값이 작아지는 크기 효과 제거; 문서화된 처방은 약재가 더 많은 쪽으로 치우친다). 회귀는 train 처방 전체 중 표적 있는 약재가 있는 처방으로, 시드마다 따로 맞추며 라벨을 쓰지 않는다. 문서화된 처방이 {B_MINPOS}개 이상인 SID의 AUC를 SID 평균내고(선언된 최소; 1개 이상은 민감도), CI는 SID와 계통을 함께 다시 뽑는 부트스트랩 {BOOT}회(계통 가중치와 SID 가중치; 한 쌍의 가중치는 두 처방의 계통 가중치의 곱)로 낸다. 참고: 보정 전 최고 단일 약재 z의 AUC, 크기만(회귀 적합값)의 AUC, 제곱·곱 항을 더한 유연한 회귀 보정(민감도). 합집합 점수는 T2(a)의 크기 맞춘 조합 영가설 점수를 같은 방식으로 SID별 AUC로 낸다(약재 ≥ 2). 층: C1 또는 C2로 제한할 때는 그 SID에서 그 층인 처방만 양성과 음성 모두에 쓴다. 민감도: Gan 상호작용망, 표적 많은 약재만. 선언된 주장: test에서 1차(Cheng, 모든 약재, 전체 층, 최소 {B_MINPOS}개)의 보정된 최고 단일 약재 SID 평균 AUC − 0.5가 0보다 크다(CI가 0을 빼고 부호가 모든 시드에서 같다). train은 참고이다.

**구현 검증.** 근접성 코드가 Gan의 미리 계산된 값(S8의 약재 × 증상, S5-1의 약재 × UMLS 증상)을 재현하는지 닫힌 거리와 z로 확인한다(9.4절). `selftest`: 사상 유일성, Gan 값 재현, 무작위 표적의 z 보정, 빈도 기준선·후보 SID·층·약재 목록이 라벨과 무관함, AUC와 부트스트랩 보조 함수.
"""


def write_readme(text):
    f = f'{HERE}/results/README.md'
    s = open(f, encoding='utf-8').read()
    block = f'{BEGIN}\n{text.rstrip()}\n{END}\n'
    if BEGIN in s:
        a, b = s.index(BEGIN), s.index(END) + len(END)
        s = s[:a] + block.rstrip('\n') + s[b:]
    else:
        s = s.rstrip('\n') + '\n\n' + block
    open(f + '.tmp', 'w', encoding='utf-8').write(s)
    os.replace(f + '.tmp', f)


VERD = {'level, not tested': '수준(검정 아님)', 'supported': '지지됨', 'not distinguishable from 0': '0과 구분 안 됨', 'CI excludes 0, sign differs across seeds': 'CI는 0을 빼나 시드 간 부호가 다름',
        'CI excludes 0 (1 seed)': 'CI가 0을 뺌(시드 없음)', 'CI excludes 0, opposite to the declared direction': 'CI가 0을 빼나 선언한 방향과 반대', 'not distinguishable from 0 (1 seed)': '0과 구분 안 됨(시드 없음)'}


def nf_(x):
    return f'{x:,.0f}' if abs(x) >= 100 else f'{x:.3f}'


def cell(r, level=False):
    f = '{:.4f}' if level else '{:+.4f}'
    return f.format(r.value) + ' [' + f.format(r.lo) + ', ' + f.format(r.hi) + ']'


def md_table(rows, heads):
    out = ['| ' + ' | '.join(heads) + ' |', '|' + '---|' * len(heads)]
    out += ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows]
    return '\n'.join(out)


def agree_table():
    rows = []
    with open(f'{WORK}/prox_cheng2019.pkl', 'rb') as f:
        a = pickle.load(f)
    with open(f'{WORK}/prox_gan2019.pkl', 'rb') as f:
        b = pickle.load(f)
    from scipy.stats import spearmanr
    for sd in range(len(SEEDS)):
        for lab, x, y in (('herb z (798 herbs x 65 symptoms)', a['zh'][sd], b['zh'][sd]), ('union z (formula unions x 65 symptoms)', a['zu'][sd], b['zu'][sd])):
            ok = np.isfinite(x) & np.isfinite(y)
            rows.append(dict(quantity=lab, seed=sd, n=int(ok.sum()), pearson=float(np.corrcoef(x[ok], y[ok])[0, 1]), spearman=float(spearmanr(x[ok][::7], y[ok][::7])[0])))
    pd.DataFrame(rows).to_csv(f'{OUT}/interactome_agreement.tsv', sep='\t', index=False)
    return rows


# ---------------------------------------------------------------------- B1 / B2 report blocks (added after review, round 1); every number comes from b1_*.tsv and b2_*.tsv
B1_ZS = {'cheng2019': 'Cheng 상호작용망, 우리 코드(1차)', 'gan2023_S8': 'Gan 2023 S8 미리 계산된 z', 'cheng2019_on_S8_pairs': 'Cheng, 우리 코드, S8과 같은 약재 × SID', 'gan2019': 'Gan 상호작용망, 우리 코드',
         'gan2023_S8 (all 160 symptoms)': 'Gan 2023 S8 z, S8의 증상 160개 전체'}
B1_POS = {'exact': '정확 일치(1차)', 'l3': 'L3 일치(민감도)', 'gan_clinical_occurrence': 'Gan S8 "clinical occurrence"', 'gan_effective': 'Gan S8 "effective"'}
B1_ST = {'all': '모든 본초', 'dongui': '동의보감', 'textbook': '2004 교재'}
B1_MEAS = [('AUC herb z', '약재 z'), ('AUC SID-generic z', 'SID 일반 근접성'), ('AUC SID-centred z (z minus SID-generic)', 'SID 중심화 z'), ('AUC SID frequency among herbs', 'SID 빈도'),
           ('z - 0.5', '약재 z − 0.5'), ('z - SID-generic z', '약재 z − SID 일반 근접성'), ('SID-centred z - 0.5', 'SID 중심화 z − 0.5'), ('z - SID frequency', '약재 z − SID 빈도')]


def b1_md():
    d, cv = tsv_('b1_herb_auc'), tsv_('b1_coverage')
    if d is None:
        return []
    row = lambda zs, pos, st, m: d[(d.z_source == zs) & (d.positives == pos) & (d.stratum == st) & (d.measure == m)]
    out = ['#### B1: 약재 수준 양성 대조 (added after review (round 1))', '',
           '약재별 AUC = 약재 본초 적응증의 SID가 같은 약재의 나머지 후보 SID보다 가까울(z가 낮을) 확률, 값은 약재 평균, CI는 약재 부트스트랩 95%. "SID 일반 근접성"은 그 SID에서 다른 약재 전체 z의 평균(그 약재 자신은 뺌), "SID 중심화 z"는 약재 z에서 그것을 뺀 값, "SID 빈도"는 다른 약재 중 그 SID를 가진 약재의 비율(참고). '
           '선언된 주장: 1차 행의 "약재 z − 0.5"와 "약재 z − SID 일반 근접성"이 모두 0보다 크다.', '',
           '적용 범위(검정 가능한 약재가 20개 미만인 층은 검정하지 않는다):', '']
    c = cv[(cv.z_source != '(all herbs with targets)') & (cv.z_source != 'gan2019') & ((cv.stratum == 'all') | (cv.positives == 'exact'))]
    out += [md_table([(B1_POS[r.positives], B1_ST[r.stratum], B1_ZS.get(r.z_source, r.z_source), f'{r.n_herbs:,}', f'{r.n_pos_pairs:,}', f'{int(r.n_neg_pairs):,}', r.n_sids, '예' if r.tested else '아니오') for r in c.itertuples()],
                    ['양성 정의', '층', 'z 출처', '약재', '양성 쌍', '음성 쌍', '양성 SID 수', '검정']), '']
    rows = []
    for zs in ('cheng2019', 'gan2023_S8', 'cheng2019_on_S8_pairs'):                  # the same contrasts with our code on the Gan interactome are in summary.md
        for m, lab in B1_MEAS:
            r = row(zs, 'exact', 'all', m)
            if len(r):
                r = r.iloc[0]
                rows.append((B1_ZS[zs], lab, f'{r.n_herbs:,}', f'{r.n_pos_pairs:,}', cell(r, m.startswith('AUC')), r.seed_values, VERD[r.claim], f'{r.mdd80:.3f}'))
    out += ['**1차 정의(정확 일치 양성, 모든 본초)**', '', md_table(rows, ['z 출처', '측정', '약재', '양성 쌍', '값 [95% CI]', '시드별', '판정', 'mdd80']), '']
    rows = []
    for pos, st in (('exact', 'dongui'), ('exact', 'textbook'), ('l3', 'all'), ('l3', 'dongui'), ('l3', 'textbook')):
        for zs in ('cheng2019', 'gan2023_S8'):
            for m, lab in (('z - 0.5', '약재 z − 0.5'), ('z - SID-generic z', '약재 z − SID 일반 근접성'), ('SID-centred z - 0.5', 'SID 중심화 z − 0.5')):
                r = row(zs, pos, st, m)
                if len(r):
                    r = r.iloc[0]
                    rows.append((B1_POS[pos], B1_ST[st], B1_ZS[zs], lab, f'{r.n_herbs:,}', f'{r.n_pos_pairs:,}', cell(r, m.startswith('AUC')), r.seed_values, VERD[r.claim], f'{r.mdd80:.3f}'))
    out += ['**본초 출처 층과 L3 일치 민감도**', '', md_table(rows, ['양성 정의', '층', 'z 출처', '측정', '약재', '양성 쌍', '값 [95% CI]', '시드별', '판정', 'mdd80']), '']
    rows = []
    for pos in ('gan_clinical_occurrence', 'gan_effective'):
        for m, lab in B1_MEAS:
            r = row('gan2023_S8 (all 160 symptoms)', pos, 'all', m)
            if len(r):
                r = r.iloc[0]
                rows.append((B1_POS[pos], lab, f'{r.n_herbs:,}', f'{r.n_pos_pairs:,}', cell(r, m.startswith('AUC')), VERD[r.claim], f'{r.mdd80:.3f}'))
    if rows:
        out += ['**KTKP 본초 대조가 영가설로 나온 뒤에 더한 참고(added after the B1 result; 위 선언에 없던 것):** KTKP 본초 사상은 약재 88개·양성 쌍 116개라 검정력이 낮아, Gan 2023의 자체 약재 × 증상 라벨(S8 "clinical occurrence", "effective")과 Gan 자신의 z를 같은 대비로 읽었다. '
                '이 표는 사상 사전과 무관한 외부 대조이며 근접성 z가 약재 수준 지식을 얼마나 담는가를 더 큰 표본에서 본다.', '',
                md_table(rows, ['라벨', '측정', '약재', '양성 쌍', '값 [95% CI]', '판정', 'mdd80']), '']
    return out


B2_MEAS = [('AUC best herb z, raw', '보정 전 최고 약재 z의 AUC'), ('AUC formula size only (regression fit)', '크기만(회귀 적합값)의 AUC'), ('AUC best herb z, size-adjusted', '크기 보정 최고 약재 z의 AUC'),
           ('best herb z, size-adjusted - 0.5', '크기 보정 − 0.5 (선언)'), ('best herb z, raw - 0.5', '보정 전 − 0.5'), ('formula size only - 0.5', '크기만 − 0.5'),
           ('best herb z, size-adjusted (flexible) - 0.5', '크기 보정(유연) − 0.5')]


def b2_md():
    d = tsv_('b2_symptom_auc')
    if d is None:
        return []
    out = ['#### B2: SID마다 처방 순위 (added after review (round 1))', '',
           'SID별 AUC = 그 SID를 문서화한 처방이 문서화하지 않은 처방보다 점수가 높을 확률(대상 처방끼리), 값은 SID 평균(문서화 처방이 선언한 최소 개수 이상인 SID), CI는 SID와 계통을 함께 다시 뽑는 부트스트랩 95%. '
           '"크기 보정"은 처방 약재 수와 표적 합집합 크기(로그)에 대한 SID별 회귀(train에서 맞춤)의 잔차이다.', '']
    for split in ('test', 'train'):
        x = d[(d.net == NETS[0]) & (d.variant == 'all') & (d.split == split) & (d.population == '>=1 herb') & (d.stratum == 'all') & (d.min_pos == B_MINPOS)]
        if not len(x):
            continue
        rows = [(lab, f'{r.n_sids}', f'{r.n_pos_pairs:,}', f'{r.n_formulas:,}', f'{r.n_lineages:,}', cell(r, m.startswith('AUC')), r.seed_values, VERD[r.claim], f'{r.mdd80:.3f}')
                for m, lab in B2_MEAS for r in x[x.measure == m].itertuples()]
        out += [f'**{"test" if split == "test" else "train (참고)"}: 대상 처방(사상 SID ≥ 1, 표적 있는 약재 ≥ 1), 문서화 처방 ≥ {B_MINPOS}개인 SID**', '',
                md_table(rows, ['측정', 'SID', '문서화 쌍', '처방', '계통', '값 [95% CI]', '시드별', '판정', 'mdd80']), '']
    rows = []
    sel = [('cheng2019', 'all', '>=1 herb', 'all', 1, 'best herb z, size-adjusted - 0.5', '모든 SID(문서화 처방 ≥ 1)'), ('cheng2019', 'all', '>=1 herb', 'C1', B_MINPOS, 'best herb z, size-adjusted - 0.5', '층 C1'),
           ('cheng2019', 'all', '>=1 herb', 'C2', B_MINPOS, 'best herb z, size-adjusted - 0.5', '층 C2'), ('cheng2019', 'big', '>=1 herb', 'all', B_MINPOS, 'best herb z, size-adjusted - 0.5', '표적 많은 약재만'),
           ('gan2019', 'all', '>=1 herb', 'all', B_MINPOS, 'best herb z, size-adjusted - 0.5', 'Gan 상호작용망'), ('cheng2019', 'all', '>=1 herb', 'all', B_MINPOS, 'best herb z, size-adjusted (flexible) - 0.5', '유연한 크기 보정'),
           ('cheng2019', 'all', '>=2 herbs', 'all', B_MINPOS, 'combination-null score - 0.5', '합집합 점수(조합 영가설), 약재 ≥ 2'),
           ('cheng2019', 'all', '>=2 herbs', 'all', B_MINPOS, 'best herb z, size-adjusted - 0.5 (same formulas)', '같은 처방의 크기 보정 최고 약재'),
           ('cheng2019', 'big', '>=2 herbs', 'all', B_MINPOS, 'combination-null score - 0.5', '합집합 점수, 표적 많은 약재만')]
    ML = {'best herb z, size-adjusted - 0.5': '크기 보정 − 0.5', 'best herb z, size-adjusted (flexible) - 0.5': '크기 보정(유연) − 0.5', 'combination-null score - 0.5': '조합 영가설 점수 − 0.5',
          'best herb z, size-adjusted - 0.5 (same formulas)': '크기 보정 − 0.5(같은 처방)'}
    for net_, var, pop, st, mp, m, lab in sel:
        r = d[(d.net == net_) & (d.variant == var) & (d.split == 'test') & (d.population == pop) & (d.stratum == st) & (d.min_pos == mp) & (d.measure == m)]
        if len(r):
            r = r.iloc[0]
            rows.append((lab, ML[m], f'{r.n_sids}', f'{r.n_pos_pairs:,}', f'{r.n_formulas:,}', f'{r.n_lineages:,}', cell(r), r.seed_values, VERD[r.claim], f'{r.mdd80:.3f}'))
    if rows:
        out += ['**test 민감도와 합집합 점수**', '', md_table(rows, ['변형', '측정', 'SID', '문서화 쌍', '처방', '계통', '값 [95% CI]', '시드별', '판정', 'mdd80']), '']
    return out


def b12_read():
    """interpretation paragraphs for B1 and B2; wording follows the claim of each contrast"""
    d1, d2, cv = tsv_('b1_herb_auc'), tsv_('b2_symptom_auc'), tsv_('b1_coverage')
    out = []
    sup = lambda r: r is not None and r.claim == 'supported'
    if d1 is not None:
        def r1(zs, pos, st, m):
            x = d1[(d1.z_source == zs) & (d1.positives == pos) & (d1.stratum == st) & (d1.measure == m)]
            return x.iloc[0] if len(x) else None
        c05, cg, cc = (r1(NETS[0], 'exact', 'all', m) for m in ('z - 0.5', 'z - SID-generic z', 'SID-centred z - 0.5'))
        s05, sg, sc_ = (r1('gan2023_S8', 'exact', 'all', m) for m in ('z - 0.5', 'z - SID-generic z', 'SID-centred z - 0.5'))
        l05, lg = (r1(NETS[0], 'l3', 'all', m) for m in ('z - 0.5', 'z - SID-generic z'))
        k05, kg, kc = (r1('gan2023_S8 (all 160 symptoms)', 'gan_clinical_occurrence', 'all', m) for m in ('z - 0.5', 'z - SID-generic z', 'SID-centred z - 0.5'))
        b1pos = sup(c05) and c05.value > 0 and sup(cg) and cg.value > 0
        t = (f'**B1(약재 수준 양성 대조).** 본초 적응증이 후보 SID에 사상되는 약재 {c05.n_herbs:,}개(양성 쌍 {c05.n_pos_pairs:,})에서 약재별 AUC − 0.5는 {cell(c05)}({VERD[c05.claim]}), '
             f'SID 일반 근접성 대비는 {cell(cg)}({VERD[cg.claim]}), SID 중심화 z의 AUC − 0.5는 {cell(cc)}({VERD[cc.claim]})이다(mdd80 {c05.mdd80:.3f}, {cg.mdd80:.3f}, {cc.mdd80:.3f}). ')
        t += ('선언한 주장이 지지된다: 본초 SID는 같은 약재의 다른 SID보다 가깝고 그것은 SID 일반 근접성으로 설명되지 않는다.' if b1pos else
              '선언한 주장(두 대비가 모두 0보다 큼)은 지지되지 않았다.')
        out += [t, '']
        t = ''
        if s05 is not None:
            t += (f'Gan 2023 S8의 미리 계산된 z(같은 쌍, 약재 {s05.n_herbs:,}개, 양성 쌍 {s05.n_pos_pairs:,})에서는 약재 z − 0.5가 {cell(s05)}({VERD[s05.claim]})으로 크지만 SID 일반 근접성 대비가 {cell(sg)}({VERD[sg.claim]}), '
                  f'SID 중심화 z − 0.5가 {cell(sc_)}({VERD[sc_.claim]})이다. 곧 본초 SID가 가깝게 나오는 것은 약재 고유가 아니라 증상 모듈이 어느 약재에나 가깝기 때문이다. ')
        if l05 is not None:
            t += f'양성을 L3 일치로 넓힌 민감도(약재 {l05.n_herbs:,}개, 양성 쌍 {l05.n_pos_pairs:,})에서도 약재 z − 0.5가 {cell(l05)}({VERD[l05.claim]})이나 SID 일반 근접성 대비는 {cell(lg)}({VERD[lg.claim]})이다. '
        hs = d1[(d1.z_source.isin([NETS[0], 'gan2023_S8'])) & ~((d1.positives == 'exact') & (d1.stratum == 'all')) & (d1.positives.isin(['exact', 'l3'])) & d1.measure.isin(['z - SID-generic z', 'SID-centred z - 0.5'])
                & d1.claim.isin(['supported', 'CI excludes 0 (1 seed)']) & (d1.value > 0)]
        nst = int(d1[(d1.z_source.isin([NETS[0], 'gan2023_S8'])) & ~((d1.positives == 'exact') & (d1.stratum == 'all')) & (d1.positives.isin(['exact', 'l3'])) & d1.measure.isin(['z - SID-generic z', 'SID-centred z - 0.5'])].shape[0])
        t += (f'본초 출처 층과 L3 민감도에서 약재 고유 대비(SID 일반 근접성 대비, SID 중심화 z − 0.5) {nst}개 중 선언 방향으로 CI가 0을 빼는 것은 {len(hs)}개이다(다중 비교 보정 없음)'
              + ('' if not len(hs) else ': ' + '; '.join(f'{B1_ST[x.stratum]}·{B1_POS[x.positives]}·{B1_ZS[x.z_source]} {x.measure} {cell(x)}(약재 {x.n_herbs}개)' for x in hs.itertuples())) + '. ')
        out += [t, '']
        if k05 is not None:
            kcc = ('(0보다 크지만 작다)' if (kc.value > 0 and kc.lo > 0) else '(0과 구분되지 않는다)')
            t = (f'**B1 참고(KTKP 본초 대조가 영가설로 나온 뒤에 더함).** KTKP 본초 사상과 무관한 Gan 자체 라벨(clinical occurrence, 약재 {k05.n_herbs:,}개, 양성 쌍 {k05.n_pos_pairs:,})에서는 약재 z − 0.5가 {cell(k05)}이지만 '
                 f'SID 일반 근접성 대비가 {cell(kg)}({VERD[kg.claim]}), SID 중심화 z − 0.5가 {cell(kc)}{kcc}이다. 어느 라벨에서든 근접성 z가 양성 쌍을 가려내는 정도는 대부분 SID 일반 근접성이고, 약재 고유 신호는 있다 해도 작다. ')
            if cc.mdd80 > abs(kc.value):
                t += f'이 크기(SID 중심화 AUC − 0.5 {kc.value:+.4f})는 KTKP 본초 대조의 mdd80 {cc.mdd80:.3f}보다 작아 위 약재 {c05.n_herbs:,}개로는 가려낼 수 없다. '
            out += [t, '']
        if not b1pos:
            out += ['이 설계의 양성 대조는 선언한 기준을 채우지 못했다. 근접성이 약재 수준의 지식도 SID 일반 근접성 너머로 검출하지 못했으므로, 처방 수준 영가설은 "근접성에 적응증 신호가 없다"와 "이 측정과 사상 사전으로는 약재 고유 신호를 볼 수 없다"를 가르지 못한다.', '']
    if d2 is not None:
        sp = 'test' if (d2.split == 'test').any() else 'train'

        def r2(m, net_=NETS[0], var='all', pop='>=1 herb', st='all', mp=B_MINPOS):
            x = d2[(d2.net == net_) & (d2.variant == var) & (d2.split == sp) & (d2.population == pop) & (d2.stratum == st) & (d2.min_pos == mp) & (d2.measure == m)]
            return x.iloc[0] if len(x) else None
        b0, br, bs, bf = (r2(m) for m in ('best herb z, size-adjusted - 0.5', 'best herb z, raw - 0.5', 'formula size only - 0.5', 'best herb z, size-adjusted (flexible) - 0.5'))
        dl = r2('combination-null score - 0.5', pop='>=2 herbs')
        if b0 is not None:
            b2pos = sup(b0) and b0.value > 0
            t = (f'**B2(SID마다 처방 순위, {sp}).** 대상 처방 {b0.n_formulas:,}개(계통 {b0.n_lineages:,}개), 문서화 처방 {B_MINPOS}개 이상인 SID {b0.n_sids}개(문서화 쌍 {b0.n_pos_pairs:,})에서 크기 보정 최고 약재 z의 SID 평균 AUC − 0.5는 '
                 f'{cell(b0)}({VERD[b0.claim]}; mdd80 {b0.mdd80:.3f}). 보정 전은 {cell(br)}({VERD[br.claim]}), 처방 크기만의 AUC − 0.5는 {cell(bs)}({VERD[bs.claim]})이고 유연한 보정은 {cell(bf)}({VERD[bf.claim]})이다. ')
            t += ('선언한 주장이 지지된다: 같은 증상을 문서화한 처방은 크기를 보정한 뒤에도 그 증상 모듈에 더 가까운 약재를 가진다. ' if b2pos else
                  '선언한 주장(보정된 AUC > 0.5)은 지지되지 않았다. ')
            if dl is not None:
                t += f'합집합 점수(크기 맞춘 조합 영가설, 약재 ≥ 2)의 SID 평균 AUC − 0.5는 {cell(dl)}({VERD[dl.claim]}; mdd80 {dl.mdd80:.3f})이다. '
            out += [t, '']
    return out


def b12_sum(p1, n1):
    """one summary paragraph that joins B1, B2 and the formula-level verdicts p1 (T1 supports herb-specific signal) and n1 (T2 supports a combination signal)"""
    d1, d2 = tsv_('b1_herb_auc'), tsv_('b2_symptom_auc')
    if d1 is None or d2 is None:
        return []
    x1 = lambda m: d1[(d1.z_source == NETS[0]) & (d1.positives == 'exact') & (d1.stratum == 'all') & (d1.measure == m)].iloc[0]
    sp = 'test' if (d2.split == 'test').any() else 'train'
    x2 = d2[(d2.net == NETS[0]) & (d2.variant == 'all') & (d2.split == sp) & (d2.population == '>=1 herb') & (d2.stratum == 'all') & (d2.min_pos == B_MINPOS) & (d2.measure == 'best herb z, size-adjusted - 0.5')].iloc[0]
    c05, cg = x1('z - 0.5'), x1('z - SID-generic z')
    b1pos = c05.claim == 'supported' and c05.value > 0 and cg.claim == 'supported' and cg.value > 0
    b2pos = x2.claim == 'supported' and x2.value > 0
    t = f'**요약(B1, B2; added after review (round 1)).** (B1) 약재 수준 양성 대조: 약재 AUC − 0.5 {cell(c05)}({VERD[c05.claim]}), SID 일반 근접성 대비 {cell(cg)}({VERD[cg.claim]}). (B2) SID마다 처방 순위(크기 보정): AUC − 0.5 {cell(x2)}({VERD[x2.claim]}). '
    if b1pos and not b2pos and not p1 and not n1:
        t += '양성 대조는 양성이고 처방 수준 검정(T1, T2, B2)은 영가설로 남는다. 분자 신호는 약재 수준에 있고(문헌의 P1과 같은 자리) 약재를 합쳐서 더해지는 분자 수준 조합 신호는 검출되지 않았다.'
    elif b1pos and b2pos:
        t += '양성 대조가 양성이고 증상별 순위에서도 신호가 있어, 분자 근접성은 약재 수준뿐 아니라 처방 수준의 문서화와도 관련된다.' + ('' if n1 else ' 다만 합친 표적의 조합 신호(T2)는 영가설로 남는다.')
    elif not b1pos:
        t += ('양성 대조가 선언한 기준을 채우지 못했다. 이 설계에서 근접성은 약재 수준의 지식도 SID 일반 근접성을 넘어 검출하지 못했으므로, 처방 수준의 영가설(T1, T2, B2)은 "근접성에 적응증 신호가 없다"와 '
              '"이 측정과 사상 사전으로는 약재 고유 신호를 볼 수 없다"를 가르지 못한다. 분자 수준의 확인은 이 파일럿에서는 이루어지지 않았다(확인되지도 반박되지도 않았다).')
    else:
        t += '양성 대조는 양성이나 증상별 순위(B2)는 선언한 기준을 채우지 못했다.'
    return [t, '']


def results_md():
    d = tsv_('tests')
    if d is None:
        return ''
    cov, rep, val, cost, t4 = tsv_('coverage'), tsv_('representativeness'), tsv_('validation'), tsv_('cost'), tsv_('t4')
    agree_table()
    ag = tsv_('interactome_agreement')
    F = facts()
    g = lambda **kw: d[np.logical_and.reduce([d[k] == v for k, v in kw.items()])]
    one = lambda **kw: g(**kw).iloc[0]
    T = dict(net=NETS[0], variant='all', split='test', stratum='all')
    out = ['', '### 9.3 포괄 범위와 대표성 (파일럿 표지의 근거)', '',
           md_table([(r.measure, f'{r.train:,}', f'{r.test:,}', '' if np.isnan(r.pct_train) else f'{r.pct_train:.1f}%', '' if np.isnan(r.pct_test) else f'{r.pct_test:.1f}%') for r in cov.itertuples()],
                    ['측정', 'train', 'test', 'train 비율', 'test 비율']), '',
           '표지: 처방 수준 포괄은 "문서화된 사상 SID ≥ 1" 처방이 전체의 일부뿐이라 낮다. 아래는 그 처방(대상)이 전체 처방과 얼마나 닮았는지이다. 층 몫은 문서화된 적응증 중 C1/C2/C3의 비율이며 "대상 사상 쌍"은 대상 처방의 사상된 적응증만 센 것이다.', '',
           md_table([(r.split, r.measure, nf_(r.all_formulas), nf_(r.eligible_formulas), '' if np.isnan(r.eligible_mapped_pairs) else nf_(r.eligible_mapped_pairs)) for r in rep.itertuples()],
                    ['분할', '측정', '전체 처방', '대상 처방', '대상 사상 쌍']), '',
           '### 9.4 구현 검증과 계산 비용', '',
           'Gan의 미리 계산된 값과의 일치. `d 일치` = 닫힌 거리가 1e-3 안에서 같은 쌍의 비율(모듈·표적·상호작용망·거리 계산의 검증, 무작위 없음), 나머지는 z의 일치(Gan 자신도 무작위 추첨 한 번의 값이라 완전 일치는 기대하지 않는다).', '',
           md_table([(r.benchmark[:60], r.null, r.seed, f'{r.n_pairs:,}', f'{r.d_exact_frac:.3f}', f'{r.corr:.3f}', f'{r.median_abs_diff:.2f}', f'{r.slope:.2f}') for r in val.itertuples()],
                    ['기준', '무작위 모형', '시드', '쌍', 'd 일치', 'z 상관', 'z 절대차 중앙값', '기울기']), '',
           '두 상호작용망의 근접성 일치(1차 Cheng 대 Gan S2): ' + '; '.join(f'{r["quantity"]} 시드 {r["seed"]} Pearson {r["pearson"]:.3f}' for r in ag.to_dict('records')) + '.', '',
           md_table([(r.net, r.seed, r.n_sid, r.n_herb_sets, r.n_union_sets, f'{r.union_size_median:.0f}', r.union_size_max, r.sec_library, r.sec_herb_sets, r.sec_union_sets, r.sec_per_union_set, r.n_bin_overflow) for r in cost.itertuples()],
                    ['망', '시드', 'SID', '약재 집합', '합집합', '합집합 크기 중앙값', '최대', '라이브러리 초', '약재 초', '합집합 초', '합집합당 초', '구간 초과']), '',
           '계산 비용: 합집합 전체(처방 약재 집합 전부)가 한 시드에 몇 분이라 부분집합이 필요 없었다. 크기 맞춘 조합 영가설만 (약재 집합, 앵커) 쌍당 무작위 조합 ' + str(F.get('r_comb', '?')) + '개로 줄였다.', '',
           '### 9.5 결과 (test 채점은 한 번)', '']
    def block(title, group, pop, measures, net=NETS[0], variant='all', split='test', strata=('all', 'C1', 'C2', 'C3', 'korean', 'chinese')):
        rows = []
        for st in strata:
            for m in measures:
                r = g(net=net, variant=variant, group=group, split=split, population=pop, stratum=st, measure=m)
                if len(r):
                    r = r.iloc[0]
                    lev = m.startswith('AUC')
                    rows.append((st, m, f'{r.n_formulas:,}', f'{r.n_lineages:,}', cell(r, lev), r.seed_values, VERD[r.claim], f'{r.mdd80:.3f}'))
        return ['**' + title + '**', '', md_table(rows, ['층', '측정', '처방', '계통', '값 [95% CI]', '시드별', '판정', 'mdd80']), ''] if rows else []
    for split in ('test', 'train'):
        if len(g(split=split)) == 0:
            continue
        out += [f'#### {"test" if split == "test" else "train (참고)"}', '']
        out += block('T1: 문서화 대 비문서화, 처방별 AUC(대상: 사상 적응증 ≥ 1, 표적 있는 약재 ≥ 1)', 'T1', '>=1 herb',
                     ['AUC best single herb', 'AUC frequency baseline', 'AUC SID-generic proximity', 'best single herb - 0.5', 'best single herb - frequency baseline', 'best single herb - SID-generic proximity'], split=split)
        out += block('T2(a): 크기 맞춘 조합 영가설 점수(대상: 약재 ≥ 2)', 'T2 combination null', '>=2 herbs', ['AUC best single herb (T2 population)', 'AUC combination-null score', 'combination-null score - 0.5'], split=split)
        out += block(f'T2(b): 상보 노출(τ = {TAUS[0]}; 약재 ≥ 2)', f'T2 complementary exposure (tau {TAUS[0]})', '>=2 herbs',
                     ['AUC complementary-exposure fraction', 'complementary-exposure fraction - 0.5', 'AUC both-proximal fraction (control)', 'complementary-exposure fraction - both-proximal fraction'], split=split)
        out += block(f'T2(b) 보조: 모두 가까운 쌍 중 상보 노출의 몫(τ = {TAUS[0]})', f'T2 complementary share (tau {TAUS[0]})', '>=2 herbs', ['AUC complementary share among both-proximal pairs', 'complementary share - 0.5'], split=split)
        out += block('T2 참고(크기에 섞임): 원자료 합집합 z와 최고 단일 약재 z', 'T2 raw union (reference, size-confounded)', '>=2 herbs', ['AUC union of targets (raw z)', 'union of targets - best single herb (raw z)'], split=split, strata=('all',))
    # robustness (test, all strata only)
    rows = []
    for net_, var in ((NETS[0], 'all'), (NETS[0], 'big'), (NETS[0], 'cov'), (NETS[1], 'all')):
        for grp, pop, m in (('T1', '>=1 herb', 'best single herb - frequency baseline'), ('T1', '>=1 herb', 'best single herb - SID-generic proximity'), ('T1', '>=1 herb', 'best single herb - 0.5'),
                            ('T2 combination null', '>=2 herbs', 'combination-null score - 0.5'),
                            (f'T2 complementary exposure (tau {TAUS[0]})', '>=2 herbs', 'complementary-exposure fraction - both-proximal fraction'),
                            (f'T2 complementary exposure (tau {TAUS[1]})', '>=2 herbs', 'complementary-exposure fraction - both-proximal fraction')):
            r = g(net=net_, variant=var, group=grp, split='test', population=pop, stratum='all', measure=m)
            if len(r):
                r = r.iloc[0]
                rows.append((net_, {'all': '모든 약재', 'big': f'표적 ≥ {F.get("thr", 0):.0f}개 약재만', 'cov': '표적 수 보정'}[var], grp, m, f'{r.n_formulas:,}', cell(r), r.seed_values, VERD[r.claim], f'{r.mdd80:.3f}'))
    out += ['#### 민감도: 상호작용망, 연구 편향 점검 (test, 전체 층)', '', md_table(rows, ['망', '약재 집합', '검정', '측정', '처방', '값 [95% CI]', '시드별', '판정', 'mdd80']), '']
    if t4 is not None:
        out += ['#### T4: 근접성 점수를 3단계 모델 B 집합 (b)의 특징으로(사상 쌍만, test)', '',
                md_table([(r.learner, r.metric, f'{r.without:.4f}', f'{r.with_proximity:.4f}', cell(r), r.seed_values, VERD[r.claim], f'{r.n_train_rows:,}/{r.n_train_pos:,}', f'{r.n_test_rows:,}/{r.n_test_pos:,}', r.n_test_lineages, f'{2.8 * (r.hi - r.lo) / 3.92:.4f}')
                         for r in t4.itertuples()], ['학습기', '지표', '더하기 전', '더한 뒤', '차이 [95% CI]', '시드별', '판정', 'train 행/양성', 'test 행/양성', 'test 계통', 'mdd80']), '']
    out += b1_md() + b2_md()
    out += read_md(d, t4, F)
    return '\n'.join(out)


def read_md(d, t4, F):
    """interpretation paragraphs; every number is read from the TSVs and the wording follows the claim of each contrast"""
    sp = 'test' if (d.split == 'test').any() else 'train'

    def R(grp, pop, m, st='all', variant='all', net=NETS[0]):
        r = d[(d.net == net) & (d.variant == variant) & (d.group == grp) & (d.split == sp) & (d.population == pop) & (d.stratum == st) & (d.measure == m)]
        return r.iloc[0] if len(r) else None
    sup = lambda r: r is not None and r.claim == 'supported'
    sgn = lambda r: '크다' if r.value > 0 else '작다'
    out = ['### 9.6 읽기', '', f'아래 문장은 {sp} 표의 값과 판정을 그대로 옮긴 것이다. 판정은 "지지됨"이 아니면 방향을 주장하지 않는다.', '']
    sm = []
    b05_, bg_, a2_ = R('T1', '>=1 herb', 'best single herb - 0.5'), R('T1', '>=1 herb', 'best single herb - SID-generic proximity'), R('T2 combination null', '>=2 herbs', 'combination-null score - 0.5')
    t4m = None if t4 is None else t4[t4.metric == 'mf']
    if b05_ is not None and a2_ is not None:
        p1 = sup(b05_) and b05_.value > 0 and sup(bg_) and bg_.value > 0
        n1 = sup(a2_) and a2_.value > 0
        sm = [f'**요약.** (P1) 최고 단일 약재 근접성은 {"처방 고유의 문서화 신호를 가진다" if p1 else "문서화된 SID와 처방 고유의 연관을 보이지 않는다(0.5와의 차이 " + cell(b05_) + ", 일반 근접성과의 차이 " + cell(bg_) + ")"}. '
              f'(N1) 합친 표적은 같은 크기의 무작위 약재 조합보다 {"문서화된 SID에서 더 가깝다(분자 수준의 조합 신호)" if n1 else "문서화된 SID에서 더 가깝다고 말할 수 없다(점수 AUC − 0.5 = " + cell(a2_) + ", mdd80 " + f"{a2_.mdd80:.3f}" + ")"}. '
              + ('근접성 점수를 3단계 모델에 더한 test 처방별 AUC 변화는 ' + ('0과 구분되지 않는다(' if not (t4m.claim == 'supported').any() else '(') + ', '.join(f'{VERD_L[x.learner]} {cell(x)}' for x in t4m.itertuples()) + '). ' if t4m is not None else '')
              + ('이 파일럿의 포괄 범위 안에서 P1의 분자 수준 대응물은 확인되지 않았고, N1과 어긋나는 분자 수준 조합 신호도 없었다(영가설을 기각하지 못한 것이며, mdd80보다 작은 효과는 배제하지 못한다).' if (not p1 and not n1) else '문헌 결과와의 대응은 아래 표와 판정을 따른다.'), '']
        out += sm + b12_sum(p1, n1)
    b05, bf, bg = (R('T1', '>=1 herb', m) for m in ('best single herb - 0.5', 'best single herb - frequency baseline', 'best single herb - SID-generic proximity'))
    ab, af, ag = (R('T1', '>=1 herb', m) for m in ('AUC best single herb', 'AUC frequency baseline', 'AUC SID-generic proximity'))
    if b05 is not None:
        t = (f'**P1 쪽(T1).** 대상 처방 {b05.n_formulas:,}개(계통 {b05.n_lineages:,}개)에서 가장 가까운 단일 약재 점수의 처방별 AUC는 {ab.value:.4f}이고 0.5와의 차이는 {cell(b05)}({VERD[b05.claim]}). '
             f'빈도 기준선 AUC는 {af.value:.4f}이며 둘의 차이는 {cell(bf)}({VERD[bf.claim]}). 처방과 무관한 SID 일반 근접성의 AUC는 {ag.value:.4f}이고 최고 단일 약재와의 차이는 {cell(bg)}({VERD[bg.claim]}).')
        if sup(bg) and bg.value > 0:
            t += ' 약재 고유 근접성이 SID 일반 근접성을 넘는 문서화 신호를 가진다(문헌 결과 P1과 같은 방향).'
        elif sup(b05) and b05.value > 0:
            t += ' 최고 단일 약재 점수는 0.5보다 높지만, ' + ('SID 일반 근접성보다 낮아' if sup(bg) else 'SID 일반 근접성보다 낫다고 말할 수 없어') + ' 약재 고유 신호는 확인되지 않는다(위 연관은 어느 증상 모듈이 약재 전반에 가까운가로 설명된다).'
        else:
            t += ' 약재 수준 근접성의 신호는 0.5와 구분되지 않는다.'
        if not (sup(b05) and b05.value > 0 and sup(bg) and bg.value > 0):
            t += f' 따라서 이 점검은 P1을 약재 고유 근접성으로는 확인하지 못했다(최고 단일 약재의 0.5 대비 mdd80 {b05.mdd80:.3f}보다 작은 효과는 배제하지 못한다).'
        if sup(bf) and bf.value < 0:
            t += ' 빈도 기준선(어느 증상이 흔히 기록되는가)을 이기지 못한다.'
        elif sup(bf):
            t += ' 빈도 기준선보다 높다.'
        out += [t, '']
    a2, a3, ae = (R(*x) for x in (('T2 combination null', '>=2 herbs', 'combination-null score - 0.5'), ('T2 combination null', '>=2 herbs', 'AUC combination-null score'),
                                  (f'T2 complementary exposure (tau {TAUS[0]})', '>=2 herbs', 'complementary-exposure fraction - both-proximal fraction')))
    if a2 is not None:
        t = (f'**N1 쪽(T2).** (a) 합친 표적이 같은 크기·같은 앵커의 무작위 조합보다 얼마나 더 가까운가의 점수는 처방별 AUC {a3.value:.4f}이고 0.5와의 차이는 {cell(a2)}({VERD[a2.claim]}; 처방 {a2.n_formulas:,}개, 계통 {a2.n_lineages:,}개, mdd80 {a2.mdd80:.3f}). ')
        t += ('문서화된 SID에서 합집합이 무작위 조합보다 더 가까운 정도가 ' + ('더 크다. 이는 분자 수준의 조합 신호로, N1과 어긋나는 방향이다.' if a2.value > 0 else '더 작다.') if sup(a2) else '문서화 여부와 합집합의 무작위 조합 대비 이득 사이에 연관이 없다는 가설을 기각하지 못한다(N1과 같은 방향이되, 위 mdd80보다 작은 효과는 이 표본으로 가려내지 못한다).')
        if ae is not None:
            t += f' (b) 상보 노출 비율의 AUC 차이(모두 가까운 쌍 비율 대비)는 τ = {TAUS[0]}에서 {cell(ae)}({VERD[ae.claim]}).'
        out += [t, '']
    ru = R('T2 raw union (reference, size-confounded)', '>=2 herbs', 'union of targets - best single herb (raw z)')
    if ru is not None and a2 is not None:
        out += [f'**원자료 합집합 대비는 크기에 섞인다.** 합집합 z로 매긴 처방별 AUC에서 최고 단일 약재 AUC를 뺀 값은 {cell(ru)}({VERD[ru.claim]})로 합집합이 단일 약재보다 더 낫다고 읽히지만, 같은 크기의 무작위 약재 조합과 견준 점수는 0.5와의 차이가 {cell(a2)}({VERD[a2.claim]})이다. 원자료 차이가 조합 효과가 아니라 표적 집합의 크기에서 온다는 뜻이다(9.2절 T2).', '']
    sn = tsv_('strata_n')
    if sn is not None:
        ss = sn[sn.split == sp].set_index('stratum')
        cn = ', '.join(f'{k} {int(ss.loc[k, "n_formulas"])}개(문서화 쌍 {int(ss.loc[k, "n_pos"])})' for k in ('C1', 'C2', 'C3') if k in ss.index)
        no = [k for k in ('C1', 'C2', 'C3') if k in ss.index and not ss.loc[k, 'tested']]
        out += [f'**층별 대상 수({sp}).** {cn}.' + (f' 대상 처방이 20개 미만이라 검정하지 않은 층: {", ".join(no)}.' if no else ''), '']
    rows = []
    for st in ('C1', 'C2', 'C3'):
        for grp, pop, m, lab in (('T1', '>=1 herb', 'best single herb - SID-generic proximity', 'T1 최고 단일 약재 − 일반 근접성'), ('T2 combination null', '>=2 herbs', 'combination-null score - 0.5', 'T2(a) 조합 영가설 AUC − 0.5'),
                                 (f'T2 complementary exposure (tau {TAUS[0]})', '>=2 herbs', 'complementary-exposure fraction - both-proximal fraction', 'T2(b) 상보 − 모두 가까움')):
            r = R(grp, pop, m, st)
            if r is not None:
                rows.append(f'{st} {lab}: {cell(r)} ({VERD[r.claim]}; 처방 {r.n_formulas:,}, mdd80 {r.mdd80:.3f})')
    if rows:
        out += ['**층(T3).** 창발적 조합은 C3(어느 약재의 단일 적응증에도 없음)에서 보여야 한다. ' + '; '.join(rows) + '.', '']
    dd = d[(d.net == NETS[0]) & (d.variant == 'all') & (d.split == sp) & d.group.str.startswith('T2') & ~d.group.str.contains('raw union') & (d.claim != 'level, not tested')]
    sup2 = dd[dd.claim == 'supported']
    mt = f'**다중 비교.** {sp}에서 T2 계열 차이 대비 {len(dd)}개(층·τ·검정 포함) 중 "지지됨"은 {len(sup2)}개이고 사전 선언한 1차 대비(전체 층의 T2 a, T2 b)는 위에 있다. 층별 대비는 다중 비교 보정을 하지 않았다.'
    for r_ in sup2.itertuples():
        pre = r_.measure.split(' - ')[0].strip()
        lv = d[(d.net == NETS[0]) & (d.variant == 'all') & (d.group == r_.group) & (d.split == sp) & (d.stratum == r_.stratum) & d.measure.str.startswith('AUC')]
        mt += f' 지지됨: {r_.group} {r_.stratum} {r_.measure} {cell(r_)}; 같은 층의 AUC 수준 = ' + ', '.join(f'{x.measure} {x.value:.4f}' for x in lv.itertuples()) + '.'
    out += [mt, '']
    chk = []
    for lab, var, net_ in (('표적 많은 약재만', 'big', NETS[0]), ('표적 수 보정', 'cov', NETS[0]), ('Gan 상호작용망', 'all', NETS[1])):
        for grp, pop, m, nm in (('T1', '>=1 herb', 'best single herb - SID-generic proximity', 'T1 약재 고유'), ('T1', '>=1 herb', 'best single herb - 0.5', 'T1 0.5 대비'), ('T2 combination null', '>=2 herbs', 'combination-null score - 0.5', 'T2(a)')):
            r0, r1 = R(grp, pop, m), R(grp, pop, m, variant=var, net=net_)
            if r0 is not None and r1 is not None:
                chk.append(f'{lab}·{nm}: {cell(r1)}({VERD[r1.claim]}; 1차와 {"같은 판정" if r1.claim == r0.claim and np.sign(r1.value) == np.sign(r0.value) else "다른 판정 또는 부호"})')
    if chk:
        out += ['**연구 편향과 상호작용망 민감도.** ' + '; '.join(chk) + '.', '']
    if t4 is not None:
        r = {(x.learner, x.metric): x for x in t4.itertuples()}
        tt = ' '.join(f'{VERD_L[k]} 처방별 AUC 변화 {cell(r[(k, "mf")])}({VERD[r[(k, "mf")].claim]}).' for k in ('lr', 'lgb') if (k, 'mf') in r)
        out += [f'**T4.** 사상된 쌍({int(t4.n_test_rows.iloc[0]):,}행, 양성 {int(t4.n_test_pos.iloc[0]):,})에서 근접성 점수를 특징으로 더한 효과: {tt}', '']
    out += b12_read()
    vv_ = tsv_('validation')
    fixed_corr = vv_[vv_['null'].str.contains('module fixed')]['corr'].mean() if vv_ is not None else float('nan')
    md_ = tsv_('map_disease')
    md_share = f'{100 * (md_.hanja.str.len() == 2).mean():.0f}'
    ag_ = tsv_('interactome_agreement')
    ag_ = ag_[ag_.quantity.str.startswith('herb')]
    ag_lo, ag_hi = ag_.pearson.min(), ag_.pearson.max()
    c3 = tsv_('representativeness')
    c3t = c3[(c3.split == sp) & c3.measure.str.contains('C3')].iloc[0] if c3 is not None and ((c3.split == sp) & c3.measure.str.contains('C3')).any() else None
    out += ['### 9.7 한계와 실패', '',
            *([f'- 사상된 문서화 적응증 중 C3(어느 약재의 단일 적응증에도 없음)는 {100 * c3t.eligible_mapped_pairs:.1f}%뿐이다(9.3절). 사상 사전이 한 단어 증상으로 치우쳐 있어 C3 층 대비는 검정력이 낮고 위 mdd80이 그것을 보인다. 창발적 조합이 C3에서 보여야 한다는 설계 논리는 이 파일럿으로는 시험되지 않는다.'] if c3t is not None else []),
            f'- 파일럿이다. 대상 처방은 전체의 일부이고(9.3절) 사상된 질병 이름의 {md_share}%는 한자 두 글자(해수, 두통 같은 일반 증상 이름)이다. 일반 증상에 치우쳐 빈도 기준선이 강한 까닭의 하나이다.',
            f'- 근접성 값 자체가 상호작용망에 의존한다. 두 상호작용망(Cheng 2019 대 Gan S2)의 약재 z는 Pearson {ag_lo:.2f}~{ag_hi:.2f}로만 일치하고(9.4절), 최고 단일 약재 − 0.5는 망에 따라 판정이 갈린다(9.6절 민감도). 1차 결론은 사전 선언한 Cheng 상호작용망 기준이다.',
            '- 약재 표적은 HIT 한 출처이며 연구가 많이 된 약재일수록 표적이 많다(연구 편향). 표적 수 점검(표적 많은 약재만, 표적 수 보정)은 이 편향을 줄일 뿐 없애지 못한다.',
            '- z는 표적 집합이 클수록 무작위 표준편차가 줄어 부풀어 오른다. 그래서 원자료 합집합 대비는 참고로만 두고 크기 맞춘 조합 영가설을 주 대비로 썼다. 영가설은 (약재 집합, 앵커)마다 무작위 조합 ' + str(F.get('r_comb', '?')) + '개라 처방 점수에 잡음이 있다(AUC 평균에서는 줄어든다).',
            '- 조합 영가설은 약재 표적 수 십분위로만 맞췄다. 무작위 약재의 표적 평균 차수, 인기도, 계열은 맞추지 않았다(각 합집합의 z는 이미 차수 구간 무작위 표적으로 보정되어 있다).',
            '- T4는 test를 한 번 채점한 뒤 다른 작업이 `step3_models.py`를 바꿔서 같은 설계로 한 번 다시 계산했고, 두 실행의 모든 판정이 같았다. 이 절에 싣는 것은 다시 계산한 값이다.',
            '- 근접성은 증상 모듈과 가까운 정도이지 약효나 작용 방향이 아니다. 문서화된 적응증과의 연관은 인과 증거가 아니다.',
            '- B1의 본초 사상은 정확 일치 사전이라 약재 수와 양성 쌍이 적다(9.5절 적용 범위 표). 따라서 검정력이 낮고 mdd80보다 작은 약재 고유 효과는 배제하지 못한다. L3 일치(본초 질병 이름·별칭의 부분 문자열 규칙)로 넓힌 판은 민감도이며 정확 일치 사상의 양성 정의와 다르다.',
            '- B1과 B2의 SID 일반 근접성 대조는 약재(처방) 전체에서 계산한 평균이라 SID의 크기(모듈 유전자 수), 연구 편향, 증상의 흔함을 한꺼번에 담는다. 그 효과를 떼는 대신 이름 붙이지 않았다.',
            '- B1 약재 부트스트랩은 약재를 독립으로 본다. 같은 속·과의 약재는 표적과 본초 기록이 닮을 수 있어 CI가 너무 좁을 수 있다. B2는 계통과 SID를 함께 다시 뽑지만 같은 SID에 속한 처방 사이의 다른 의존성은 다루지 않는다.',
            '- B2의 크기 보정은 SID별 선형 회귀(약재 수·합집합 표적 수의 로그)이고 유연한 판(제곱·곱 항)이 민감도이다. 처방 크기와 문서화는 다른 경로로도 얽힐 수 있어(약재가 많은 처방은 적응증이 많다) 크기 보정이 완전하다고 말할 수 없다.',
            '- B1의 Gan 자체 라벨 참고(clinical occurrence, effective)는 KTKP 본초 대조가 영가설로 나온 뒤에 더했다. 위 선언에 없던 분석이라 주장 판정에 쓰지 않았고 외부 대조로만 읽는다.',
            '- 설계 보완(크기 맞춘 조합 영가설, 분리·상보 노출, 편향 점검, 대표성과 검정력, 글머리 틀)은 패널 검토에서 나왔고 test 채점 전에 이 절에 선언했다. 순서는 `results/bio/PROGRESS.txt`에 시각으로 남아 있다.',
            '- B1과 B2는 T1~T4의 test 결과를 본 뒤에 더한 점검이다. 설계와 선언된 주장은 채점 전에 이 절에 적었고(커밋 순서는 `git log`), 그 뒤에 결과를 보고 바꾼 설계는 없다. 예외로 Gan 자체 라벨 참고를 B1 결과를 본 뒤 더했고 그렇게 표시했다.',
            '- 한 번 고친 것: 처음 구현의 무작위 모형은 모듈을 고정했다. Gan의 z와 상관 ' + f"{fixed_corr:.2f}" + '이라 모듈도 다시 뽑는 모형으로 바꿨고(9.4절 표에 둘 다 있다) 이 변경은 어느 test 값도 보기 전에 했다.', '']
    return out


VERD_L = {'lr': '로지스틱 회귀', 'lgb': 'LightGBM'}

def write_summary(text=''):
    parts = ['# 약재 표적과 적응증의 네트워크 근접성 (파일럿) — 전체 표', '',
             '`python bio_network.py report`가 `results/bio/*.tsv`에서 쓴 파일이다. 설계와 읽기는 `results/README.md` 9절. 값은 처방별 AUC 또는 그 차이(계통 평균), CI는 계통 부트스트랩 95%.', '']
    if text:                                    # the question and its biological reason (9.1), then the reading and the limits (9.6, 9.7): the same text as README section 9
        a, b, c = text.index('### 9.1'), text.index('### 9.2'), text.index('### 9.6')
        parts += [text[a:b].rstrip(), '', text[c:].replace(END, '').rstrip(), '']
    for name, title in (('coverage', '포괄 범위'), ('representativeness', '대표성'), ('validation', 'Gan 값 재현'), ('interactome_agreement', '두 상호작용망의 일치'), ('cost', '계산 비용'), ('t4', 'T4'), ('b1_coverage', 'B1 적용 범위'), ('b1_herb_auc', 'B1 전체 표'), ('b2_symptom_auc', 'B2 전체 표'), ('m_population', 'M1~M3 대상 처방'), ('m1_coverage', 'M1 포괄 범위'), ('m1_cv_config', 'M1 선택(train CV) 전체 표'), ('m1_auc', 'M1 전체 표'), ('m2_coverage', 'M2 포괄 범위'), ('m2', 'M2 전체 표'), ('m3_herb', 'M3 전체 표'), ('holm_mol', 'Holm (1차 주장 4개)')):
        t = tsv_(name)
        if t is not None:
            parts += [f'## {title}', '', t.round(4).to_markdown(index=False) if hasattr(t, 'to_markdown') and _has_tab() else t.round(4).to_string(index=False), '']
    d = tsv_('tests')
    if d is not None:
        parts += ['## T1-T3 전체 표', '']
        for (net_, var, grp, split, pop), g_ in d.groupby(['net', 'variant', 'group', 'split', 'population'], sort=False):
            parts += [f'### {net_} / {var} / {grp} / {split} / {pop}', '',
                      md_table([(r.stratum, r.measure, r.n_formulas, r.n_lineages, f'{r.value:+.4f}', f'{r.lo:+.4f}', f'{r.hi:+.4f}', r.seed_values, r.claim, f'{r.mdd80:.3f}') for r in g_.itertuples()],
                               ['층', '측정', '처방', '계통', '값', 'CI 하', 'CI 상', '시드별', '판정', 'mdd80']), '']
    open(f'{OUT}/summary.md', 'w', encoding='utf-8').write('\n'.join(parts) + '\n')


def _has_tab():
    try:
        import tabulate  # noqa
        return True
    except ImportError:
        return False


def strata_n():
    """formulas (with at least one documented and one undocumented SID in the stratum) and documented pairs per stratum; the strata below 20 formulas are not tested"""
    T = tests_inputs(NETS[0], 'all')
    sp_, bc = T['base']['split'], T['base']['book_class']
    rows = []
    for split in ('train', 'test'):
        for label, book, kind in [('all', 'all', 'all')] + [(f'C{k}', 'all', f'C{k}') for k in (1, 2, 3)] + [(b.lower(), b, 'all') for b in ('Korean', 'Chinese')]:
            fsel = np.where((sp_ == split) & (T['nu'] >= 1) & T['Y'].any(1) & ((bc == book) if book != 'all' else True))[0]
            keep, _, npos = collect(T, fsel, kind, ('best',))
            rows.append(dict(split=split, stratum=label, n_formulas=len(keep), n_pos=int(npos), tested=len(keep) >= 20))
    pd.DataFrame(rows).to_csv(f'{OUT}/strata_n.tsv', sep='\t', index=False)


def stage_report():
    if tsv_('tests') is not None:
        strata_n()
    text = design_md()
    text += results_md()
    text = text.rstrip('\n') + '\n' + mol_design_md() + mol_results_md() + mol_reading_md()
    write_readme(text)
    if tsv_('tests') is not None:
        write_summary(text)
    progress('report written: README section 9 and summary.md' if tsv_('tests') is not None else 'report written: README section 9 (design only)')


def stage_plots():
    """results/bio/fig_bio_main.png: the declared contrasts on test as dots with 95% lineage-bootstrap CIs (information only; not committed before the PI approves figures)"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = tsv_('tests')
    d = d[(d.net == NETS[0]) & (d.variant == 'all') & (d.split == 'test')]

    def get(grp, pop, m, st='all'):
        r = d[(d.group == grp) & (d.population == pop) & (d.measure == m) & (d.stratum == st)]
        return r.iloc[0] if len(r) else None
    T2a, T2b = 'T2 combination null', f'T2 complementary exposure (tau {TAUS[0]})'
    main = [('T1  best herb vs 0.5', 'T1', '>=1 herb', 'best single herb - 0.5'), 
            ('T1  best herb vs SID-generic', 'T1', '>=1 herb', 'best single herb - SID-generic proximity'),
            ('T2a combination null vs 0.5', T2a, '>=2 herbs', 'combination-null score - 0.5'),
            ('T2b complementary vs both-proximal', T2b, '>=2 herbs', 'complementary-exposure fraction - both-proximal fraction')]
    strata = [('all', 'all'), ('C1', 'C1'), ('C2', 'C2'), ('C3', 'C3'), ('Korean', 'korean'), ('Chinese', 'chinese')]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1, 1.25]))
    for k, (lab, grp, pop, m) in enumerate(main):
        r = get(grp, pop, m)
        if r is None:
            continue
        y = len(main) - 1 - k
        ax[0].plot([r.lo, r.hi], [y, y], color='0.2', lw=1.6)
        ax[0].plot([r.value], [y], 'o', color='0.1', ms=6)
        ax[0].plot([float(x) for x in r.seed_values.split(';')], [y] * r.n_seeds, '|', color='0.5', ms=9)
    ax[0].axvline(0, color='0.6', lw=.8)
    ax[0].set_yticks(range(len(main))); ax[0].set_yticklabels([m[0] for m in main][::-1], fontsize=9)
    ax[0].set_xlabel('per-formula AUC difference (lineage mean, 95% CI; ticks = seeds)', fontsize=9)
    fr = get('T1', '>=1 herb', 'best single herb - frequency baseline')
    ax[0].set_title('all strata, test', fontsize=10, loc='left')
    if fr is not None:
        ax[0].text(0.0, -0.2, f'best herb vs frequency baseline (off scale): {fr.value:+.3f} [{fr.lo:+.3f}, {fr.hi:+.3f}]', transform=ax[0].transAxes, fontsize=7, color='0.3')
    sub = [('T1  best herb vs SID-generic', 'T1', '>=1 herb', 'best single herb - SID-generic proximity', '#1f77b4'), ('T2a combination null vs 0.5', T2a, '>=2 herbs', 'combination-null score - 0.5', '#d95f02'),
           ('T2b complementary vs both-proximal', T2b, '>=2 herbs', 'complementary-exposure fraction - both-proximal fraction', '#7570b3')]
    for k, (stl, st) in enumerate(strata):
        for j, (lab, grp, pop, m, col) in enumerate(sub):
            r = get(grp, pop, m, st)
            if r is None:
                continue
            y = len(strata) - 1 - k + (1 - j) * 0.22
            ax[1].plot([r.lo, r.hi], [y, y], color=col, lw=1.6)
            ax[1].plot([r.value], [y], 'o', color=col, ms=5, label=lab if k == 0 else None)
            ax[1].text(r.hi, y, f'  n={int(r.n_formulas)}', va='center', fontsize=6, color='0.4')
    ax[1].axvline(0, color='0.6', lw=.8)
    sn = tsv_('strata_n')
    c3 = None if sn is None else sn[(sn.split == 'test') & (sn.stratum == 'C3')]
    lab_s = [('C3\n(' + f'n={int(c3.n_formulas.iloc[0])}, not tested)' if (c3 is not None and len(c3)) else 'C3') if s_[0] == 'C3' else s_[0] for s_ in strata]
    ax[1].set_yticks(range(len(strata))); ax[1].set_yticklabels(lab_s[::-1], fontsize=9)
    ax[1].set_xlabel('per-formula AUC difference (lineage mean, 95% CI)', fontsize=9)
    ax[1].set_title('by stratum, test', fontsize=10, loc='left')
    h_, l_ = ax[1].get_legend_handles_labels()
    fig.legend(h_, l_, fontsize=8, frameon=False, loc='lower center', ncol=3)
    for a in ax:
        a.spines[['top', 'right']].set_visible(False)
        a.tick_params(labelsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(f'{OUT}/fig_bio_main.png', dpi=200)
    progress('plots written: results/bio/fig_bio_main.png (not committed)')
    plots_b12()


def plots_b12():
    """results/bio/fig_bio_herb_level.png: B1 and B2 contrasts as dots with 95% CIs (information only; not committed before the PI approves figures)"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d1, d2 = tsv_('b1_herb_auc'), tsv_('b2_symptom_auc')
    if d1 is None or d2 is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw=dict(width_ratios=[1.35, 1]))
    cols = {'z - 0.5': '#1f77b4', 'z - SID-generic z': '#d95f02', 'SID-centred z - 0.5': '#7570b3'}
    cells = [('KTKP exact, Cheng', NETS[0], 'exact'), ('KTKP exact, Gan S8 z', 'gan2023_S8', 'exact'), ('KTKP L3, Cheng', NETS[0], 'l3'), ('KTKP L3, Gan S8 z', 'gan2023_S8', 'l3'),
             ('Gan clinical occurrence', 'gan2023_S8 (all 160 symptoms)', 'gan_clinical_occurrence'), ('Gan effective', 'gan2023_S8 (all 160 symptoms)', 'gan_effective')]
    for k, (lab, zs, pos) in enumerate(cells):
        for j, m in enumerate(cols):
            r = d1[(d1.z_source == zs) & (d1.positives == pos) & (d1.stratum == 'all') & (d1.measure == m)]
            if not len(r):
                continue
            r = r.iloc[0]
            y = len(cells) - 1 - k + (1 - j) * 0.22
            ax[0].plot([r.lo, r.hi], [y, y], color=cols[m], lw=1.6)
            ax[0].plot([r.value], [y], 'o', color=cols[m], ms=5, label=m if k == 0 else None)
            ax[0].text(max(r.hi, 0) + 0.01, y, f'n={int(r.n_herbs)}', va='center', fontsize=6, color='0.4') if j == 1 else None
    ax[0].axvline(0, color='0.6', lw=.8)
    ax[0].set_yticks(range(len(cells))); ax[0].set_yticklabels([c[0] for c in cells][::-1], fontsize=9)
    ax[0].set_xlabel('per-herb AUC contrast (herb mean, 95% bootstrap CI over herbs)', fontsize=9)
    ax[0].set_title('B1: monograph / label symptoms vs other symptoms', fontsize=10, loc='left')
    ax[0].legend(fontsize=8, frameon=False, loc='lower right')
    sel = [('all SIDs >=5 formulas', NETS[0], 'all', '>=1 herb', 'all', B_MINPOS, 'best herb z, size-adjusted - 0.5'), ('all SIDs >=1 formula', NETS[0], 'all', '>=1 herb', 'all', 1, 'best herb z, size-adjusted - 0.5'),
           ('C1', NETS[0], 'all', '>=1 herb', 'C1', B_MINPOS, 'best herb z, size-adjusted - 0.5'), ('C2', NETS[0], 'all', '>=1 herb', 'C2', B_MINPOS, 'best herb z, size-adjusted - 0.5'),
           ('big herbs only', NETS[0], 'big', '>=1 herb', 'all', B_MINPOS, 'best herb z, size-adjusted - 0.5'), ('Gan interactome', 'gan2019', 'all', '>=1 herb', 'all', B_MINPOS, 'best herb z, size-adjusted - 0.5'),
           ('raw z (unadjusted)', NETS[0], 'all', '>=1 herb', 'all', B_MINPOS, 'best herb z, raw - 0.5'), ('union, size-matched null', NETS[0], 'all', '>=2 herbs', 'all', B_MINPOS, 'combination-null score - 0.5')]
    for k, (lab, net_, var, pop, st, mp, m) in enumerate(sel):
        r = d2[(d2.net == net_) & (d2.variant == var) & (d2.split == 'test') & (d2.population == pop) & (d2.stratum == st) & (d2.min_pos == mp) & (d2.measure == m)]
        if not len(r):
            continue
        r = r.iloc[0]
        y = len(sel) - 1 - k
        ax[1].plot([r.lo, r.hi], [y, y], color='0.2', lw=1.6)
        ax[1].plot([r.value], [y], 'o', color='0.1', ms=5)
        ax[1].text(max(r.hi, 0) + 0.01, y, f'{int(r.n_sids)} SIDs', va='center', fontsize=6, color='0.4')
    ax[1].axvline(0, color='0.6', lw=.8)
    ax[1].set_yticks(range(len(sel))); ax[1].set_yticklabels([x[0] for x in sel][::-1], fontsize=9)
    ax[1].set_xlabel('SID-mean AUC - 0.5 (95% bootstrap CI over SIDs and lineages)', fontsize=9)
    ax[1].set_title('B2: formulas ranked within each symptom, test', fontsize=10, loc='left')
    for a_ in ax:
        a_.spines[['top', 'right']].set_visible(False)
        a_.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(f'{OUT}/fig_bio_herb_level.png', dpi=200)
    progress('plots written: results/bio/fig_bio_herb_level.png (not committed)')


# <<< mol report >>>
# ---------------------------------------------------------------------- M1-M3 report blocks (README 9.8); the design block is declared before any test scoring, the results block is written from m1_*.tsv, m2.tsv, m3_*.tsv
def mol_design_md():
    ks = ', '.join(map(str, MOL_K))
    return f"""
### 9.8 분자 수렴과 적응증 전이: 표적이 비슷하고 약재를 공유하지 않는 처방끼리 같은 적응증을 갖는가 (M1~M3; added after the B1/B2 nulls (round 1))

**이유.** 상호작용망 근접성은 약재 고유 신호를 보이지 않았다(B1은 영가설, 겉보기 근접성은 증상 일반 효과). 그래서 근접성은 이 연구에서 쓸 수 있는 도구가 아니다. 증상 유전자 모듈 없이 약재 표적만으로 코퍼스에 직접 던질 수 있는 분자 질문이 따로 있고 포괄 범위도 훨씬 넓다(처방–약재 쌍의 약 66%가 HIT 표적을 가진다; 9.3절). **분자 수렴**: 약재를 하나도 공유하지 않지만 약재들의 표적이 비슷한 처방끼리 같은 적응증으로 기록되는가. 이는 문헌 분석의 주된 발견(약재를 공유하는 처방 사이의 적응증 전이)을 생물학에 잇는다. 약재가 다른데도 표적이 비슷한 처방 사이에 적응증이 전이되면, 전통의 적응증 지식이 약재 이름만이 아니라 분자 기전도 따라간다는 뜻이고, 같은 증상에 쓰인 서로 다른 약재가 같은 표적에 수렴한다는 네트워크 약리학의 "기능 등가" 주장을 처방 수천 개의 기록된 용도에 대어 시험하는 것이다. 전이가 없으면 적응증 전이는 약재 정체성과 문헌 전통의 문제이다. 두 답 모두 생물학적으로 의미가 있다. 아래는 test 채점 전에 선언한다(`results/bio/PROGRESS.txt`의 시각과 `git log` 순서).

**M1 (분자 적응증 전이, 약재를 공유하지 않는 처방 사이).**
- 표현: 처방의 표적 벡터 = 사상된 약재(HIT 표적이 상호작용망에 있는 약재 UID)의 표적 합집합(이진) 또는 표적을 가진 약재 수(개수 가중). 처방 조건: 서로 다른 약재 UID 2개 이상이고 KTKP 약재의 70% 이상이 사상됨(대상 처방). 표현은 train CV로 고른다.
- 이웃: 처방 f의 이웃 = 대상 train 처방 g 중 (i) f와 약재를 하나도 공유하지 않음(KTKP 약재 전부 기준, 약재 Jaccard 0), (ii) 다른 계통. 민감도: 속(`herb.tsv`의 학명 첫 단어)도 공유하지 않음. 이웃을 표적 코사인 유사도로 순위 매겨 상위 k개를 쓴다. 이웃이 {MOL_MINELIG}개 미만인 처방은 채점하지 않는다. 점수(f, e) = f의 상위 k 이웃에서 적응증 e의 유사도 가중 비율.
- 선택(train 전용): 표현 {{binary, count}} × k ∈ {{{ks}}}, train 계통을 반으로 나눈 CV {MOL_CVREP}회(한쪽 처방의 이웃은 다른 쪽에서만 뽑음). 기준은 후보 집합 (b)에서 처방별 AUC의 계통 평균이다. **기준 변경(test 채점 전, train만 본 뒤)**: 처음 생각은 CV AUC가 가장 큰 (표현, k)를 고르는 것이었는데, train CV에서 그 기준은 가장 큰 k(이웃 거의 전부)로 포화하고 그 k에서는 표적을 섞은 점수와 CV AUC 차이가 거의 없어(`m1_cv_config.tsv`) 유사도 가중이 작동하지 않는 영역을 고른다. 이 선택은 분자 신호를 가릴 수 없다. 그래서 1차 기준은 "실제 점수의 CV AUC − 표적을 섞은 점수의 CV AUC"(섞기 3개, 선택 전용 시드)가 가장 큰 (표현, k)로 하고, 섞은 점수 쪽은 같은 설정을 쓴다. AUC 기준 선택은 민감도로 함께 보인다. 두 선택 모두 train만 쓴다.
- 평가: test 대상 처방의 처방별 AUC, 후보 집합 (b)(처방 자신의 약재 단일 적응증이 닿는 적응증, 3단계 (b))와 전체 적응증, 계통 부트스트랩.
- **1차 영가설(섞기).** 약재 → 표적 집합 배정을 약재 표적 수 십분위 안에서 섞는다(표적 집합을 같은 십분위의 약재끼리 맞바꿈; 집합의 크기 분포와 표적 인기도, 처방의 약재 구성은 그대로이고 어느 약재가 어느 표적을 갖는지만 무너짐). 섞기 {MOL_NSHUF}개 × 시드 {len(SEEDS)}개(시드마다 다른 섞기). 선택된 (표현, k)는 섞기에서도 고정한다(선택이 섞기를 쓰므로). 통계량 = 실제 AUC − 섞기 평균 AUC(처방별 값의 계통 평균), CI는 계통 부트스트랩, 퍼짐은 섞기 사이.
- **주장 M1:** 후보 집합 (b)에서 실제 − 섞기 > 0(CI가 0을 빼고 부호가 모든 시드에서 같음). 전체 적응증은 보조.
- 함께 보고: AUC − 0.5; 조성 이웃(약재 Jaccard 상위 k, 약재를 공유하는 다른 계통 train 처방, 같은 점수; k는 train CV에서 AUC로 선택; 이웃 풀은 M1 대상 train 처방과 모든 train 처방 둘)과의 비교; 빈도(train 처방의 적응증 비율)와의 비교; k 격자 전체의 실제 − 섞기.

**M2 (문헌 모델에 대한 증분).** M1 점수(1차 선택 설정)를 3단계 모델 B, 후보 (b)의 특징 하나로 더한다. 로지스틱 회귀와 LightGBM, 시드 3개, train만으로 학습하고 특징이 있는 test 행(M1 대상 처방)만 채점한다. train 행의 점수는 3단계 라벨 통계와 같은 5-계통-묶음 바깥 접힘 참조에서 계산한다. 더하기 전후는 같은 행(특징이 있는 행)·같은 시드이다. **주장 M2:** 처방별 AUC 변화 > 0. CI와 특징이 있는 행의 몫(처방, 양성)을 함께 쓴다. 대조(주장 아님): 같은 설정에서 섞은 표적의 점수를 특징으로 더한 변화.

**M3 (약재 수준).** 표적 20개 이상이고 본초 적응증(`herb_ind.tsv` 질병 코드, 같은 약재 UID의 KTKP 약재 합집합) 3개 이상인 약재 UID의 쌍에서, 본초 적응증 Jaccard와 표적 Jaccard의 Spearman 연관. 층화 Mantel형 순열 검정: 표적 집합을 표적 수 십분위 안에서 약재끼리 순열({len(SEEDS)}시드 × {M3_NPERM}회). 쌍 집합: 모든 쌍, 다른 과(둘 다 과가 알려져 있고 과 키가 겹치지 않음)만, 같은 속·같은 과를 통제한 편상관(순위에서 두 지시변수를 회귀로 제거). 통계량 = 연관 − 순열 평균, CI는 약재 부트스트랩(약재 배수의 곱을 쌍 가중으로 쓴 순위 가중 상관), p는 양측 순열 p. **주장 M3:** 다른 과 쌍에서 양의 연관. 같은 분석을 처방에서 얻은 약재 적응증 프로필(train의 `herb_rate`, 약재 UID를 담은 train 처방 5개 이상; 가중 Jaccard)로 되풀이하고, 두 지식 출처가 같은 약재(둘 다 자격 있는 약재)에서 어느 쪽이 표적을 더 따르는지 차이로 쓴다. 민감도: L3 일치 본초 프로필, 같은 train 처방에 함께 든 적이 없는 쌍만.

**다중성.** 1차 주장 4개(M1 후보 (b), M2 로지스틱 회귀, M2 LightGBM, M3 다른 과 본초 연관)에 Holm을 건다. 나머지는 보조이며 보정하지 않는다. 판정 규칙은 7절과 같다(CI가 0을 빼고 부호가 모든 시드에서 같음).

**구현.** `bio_network.py`의 `m1` `m2` `m3` 단계. 표적 벡터는 {{밀집 float32, 표적 약 2000개}}라 처방 7,422개(대상) 사이 코사인은 한 번에 계산한다(비용은 `results/bio/cost.tsv`가 아니라 `PROGRESS.txt`에 시각으로 남긴다). 섞기 불변성(처방의 약재 수와 약재 표적 수 십분위 구성 보존), 이웃 자격(약재 비공유, 다른 계통), 자기 라벨 비의존, AUC 보조 함수는 `selftest`가 점검한다.
"""
def _c(v, lo, hi, level=False):
    f = '{:.4f}' if level else '{:+.4f}'
    return f.format(v) + ' [' + f.format(lo) + ', ' + f.format(hi) + ']'


def _m1r(a, variant, config, cand, measure):
    x = a[(a.variant == variant) & (a.config == config) & (a.cand_set == cand) & (a.measure == measure)]
    return x.iloc[0] if len(x) else None


M1_ROWS = (('실제 AUC', 'AUC real', True), ('실제 − 0.5', 'AUC real - 0.5', False), ('표적을 섞은 점수의 AUC(섞기 20개의 평균)', 'AUC shuffled targets (mean of the shuffles)', True),
           ('**실제 − 섞은 표적(1차)**', 'AUC real - AUC shuffled targets', False), ('빈도 기준선 AUC', 'AUC frequency baseline', True), ('실제 − 빈도', 'AUC real - frequency', False),
           ('조성 이웃 AUC(이웃 풀: M1 대상 train 처방)', 'AUC compositional neighbours (reference: M1 population)', True),
           ('조성 이웃 AUC(이웃 풀: 모든 train 처방)', 'AUC compositional neighbours (reference: any train formula)', True),
           ('조성 이웃(M1 대상 풀) − 빈도', 'compositional neighbours - frequency', False), ('실제 − 조성 이웃(M1 대상 풀)', 'AUC real - compositional neighbours', False))


def mol_results_md():
    a, cv, cov, spd, b, bc, hh, m3, pop = (tsv_(n) for n in ('m1_auc', 'm1_cv_config', 'm1_coverage', 'm1_null_spread', 'm2', 'm2_coverage', 'holm_mol', 'm3_herb', 'm_population'))
    if any(x is None for x in (a, cv, cov, spd, b, bc, hh, m3, pop)):
        return ''
    P, G = 'selected by gain', 'selected by AUC'
    ch = lambda v, c: cv[(cv.variant == v) & (cv[c])].iloc[0]
    hg, ha, gg, ga_ = ch('herb', 'chosen_by_gain'), ch('herb', 'chosen_by_auc'), ch('genus', 'chosen_by_gain'), ch('genus', 'chosen_by_auc')
    out = ['', '**M1~M3 결과 (test 채점은 한 번; added after the B1/B2 nulls (round 1)).** 값은 처방별 AUC(계통 평균) 또는 그 차이이고 CI는 계통 부트스트랩 95%이다. 시드는 섞기 시드이다.', '']
    p_ = {r.split: r for r in pop.itertuples()}
    cb, ca = (cov[(cov.variant == 'herb') & (cov.cand_set == s)].iloc[0] for s in ('b', 'all'))
    out += [f'**포괄 범위.** M1 대상 처방(서로 다른 약재 UID 2개 이상이고 KTKP 약재의 70% 이상이 사상됨)은 train {p_["train"].population:,}개(전체 {p_["train"].formulas:,}개의 {100*p_["train"].share:.1f}%)와 test {p_["test"].population:,}개({100*p_["test"].share:.1f}%)이다. 표적 벡터는 약재 UID {p_["train"].n_herb_uids_with_targets}개, 표적 {p_["train"].n_targets:,}개에서 만든다. test 대상 처방 가운데 후보 집합 (b)에 양성이 있어 AUC가 정의되는 처방은 {cb.scored_formulas}개(계통 {cb.lineages}개, 양성 {cb.positives}개), 전체 적응증에서는 {ca.scored_formulas}개(계통 {ca.lineages}개, 양성 {ca.positives:,}개)이다. 이웃 자격이 있는 train 처방 수는 중앙값 {cb.eligible_neighbours_median:,.0f}개(최소 {cb.eligible_neighbours_min})로 최소 요건 {MOL_MINELIG}개보다 크게 많다(속도 공유하지 않는 변형은 중앙값 {cov[(cov.variant == "genus") & (cov.cand_set == "b")].iloc[0].eligible_neighbours_median:,.0f}개).', '']
    out += [f'**선택(train만).** 약재를 공유하지 않는 이웃에서 1차 기준(train CV의 실제 − 섞은 표적 AUC)이 가장 큰 설정은 ({hg.representation}, k={hg.k})이다(CV AUC {hg.cv_auc_real:.4f}, 섞은 점수 {hg.cv_auc_shuffled:.4f}, 차이 {hg.gain:+.4f}). 민감도로 보이는 AUC 기준 선택은 ({ha.representation}, k={ha.k})이다(CV AUC {ha.cv_auc_real:.4f}, 섞은 점수 {ha.cv_auc_shuffled:.4f}, 차이 {ha.gain:+.4f}). 속도 공유하지 않는 변형은 gain 기준 ({gg.representation}, k={gg.k}; 차이 {gg.gain:+.4f}), AUC 기준 ({ga_.representation}, k={ga_.k}; 차이 {ga_.gain:+.4f})이다. 어느 설정에서도 train CV의 실제 − 섞은 표적 차이는 작아서(전체 격자 `m1_cv_config.tsv`), 선택된 설정은 신호의 증거가 아니라 격자에서 가장 큰 값일 뿐이다.', '']
    rows = []
    for lab, m, lvl in M1_ROWS:
        cells = []
        for cand in ('b', 'all'):
            r = _m1r(a, 'herb', P, cand, m)
            cells.append(_c(r.value, r.lo, r.hi, lvl) + (f' ({VERD.get(r.claim, r.claim)}; 부호가 같은 시드 {int(r.n_seeds_same_sign)}/{int(r.n_seeds)})' if lab.startswith('**') else ''))
        rows.append((lab, *cells))
    out += [f'**M1 (약재 비공유 이웃, 1차 설정 {hg.representation}, k={hg.k}).**', '', md_table(rows, ['측정', '후보 집합 (b)', '전체 적응증']), '']
    rows = []
    for v, c_, lab in (('herb', P, f'약재 비공유, gain 기준 ({hg.representation}, k={hg.k}; 1차)'), ('herb', G, f'약재 비공유, AUC 기준 ({ha.representation}, k={ha.k}; 민감도)'),
                       ('genus', P, f'약재·속 비공유, gain 기준 ({gg.representation}, k={gg.k}; 민감도)'), ('genus', G, f'약재·속 비공유, AUC 기준 ({ga_.representation}, k={ga_.k}; 민감도)')):
        cells = []
        for cand in ('b', 'all'):
            r0, r1 = (_m1r(a, v, c_, cand, m) for m in ('AUC real - AUC shuffled targets', 'AUC real'))
            cells.append(f'{_c(r0.value, r0.lo, r0.hi)} ({VERD.get(r0.claim, r0.claim)}; 시드 부호 {int(r0.n_seeds_same_sign)}/{int(r0.n_seeds)}); 실제 AUC {r1.value:.4f}')
        rows.append((lab, *cells))
    out += ['**M1 민감도: 실제 − 섞은 표적.**', '', md_table(rows, ['이웃·선택', '후보 집합 (b)', '전체 적응증']), '']
    g = a[(a.variant == 'herb') & a.config.str.startswith('grid') & (a.measure == 'AUC real - AUC shuffled targets') & (a.cand_set == 'b')]
    out += [f'k 격자 전체(후보 (b), 표현 2 × k {len(MOL_K)} = {len(g)}칸)에서 실제 − 섞은 표적은 {g.value.min():+.4f}~{g.value.max():+.4f}이고, CI가 0보다 위인 칸이 {int((g.lo > 0).sum())}개, 0보다 아래인 칸이 {int((g.hi < 0).sum())}개이다(`m1_auc.tsv`).', '']
    s_ = spd[(spd.variant == 'herb') & (spd.config == P) & (spd.cand_set == 'b')].groupby('seed').real_minus_shuffled.agg(['mean', 'std', 'min', 'max'])
    out += ['**섞기 사이 퍼짐(후보 (b), 1차 설정; 섞기마다 실제 − 그 섞기 하나의 AUC).**', '', md_table([(sd, f'{r["mean"]:+.4f}', f'{r["std"]:.4f}', f'{r["min"]:+.4f}', f'{r["max"]:+.4f}') for sd, r in s_.iterrows()], ['시드', f'섞기 {MOL_NSHUF}개의 평균', '섞기 사이 SD', '최소', '최대']), '']
    k0, k1 = (b[(b.learner == ln) & (b.metric == 'mf')] for ln in ('lr', 'lgb'))
    r0 = b.iloc[0]
    trb, teb = (bc[(bc.split == s) & (bc.rows == 'rows with the M1 feature')].iloc[0] for s in ('train', 'test'))
    tra, tea = (bc[(bc.split == s) & (bc.rows == 'all rows of set (b)')].iloc[0] for s in ('train', 'test'))
    rows = []
    for ln in ('lr', 'lgb'):
        x = lambda lab: b[(b.learner == ln) & (b.metric == 'mf') & (b.comparison == lab)].iloc[0]
        r_m, r_s, r_d = x('with M1 feature - without'), x('with shuffled-target feature - without'), x('with M1 feature - with shuffled-target feature')
        rows.append((VERD_L[ln], f'{r_m.reference:.4f}', f'{r_m.compared:.4f}', _c(r_m.value, r_m.lo, r_m.hi) + f' (p {r_m.p:.3f}; {VERD.get(r_m.claim, r_m.claim)}; 시드 부호 {int(r_m.n_seeds_same_sign)}/{int(r_m.n_seeds)})',
                     _c(r_s.value, r_s.lo, r_s.hi) + f' (p {r_s.p:.3f})', _c(r_d.value, r_d.lo, r_d.hi) + f' (p {r_d.p:.3f})', r_m.seed_values))
    out += [f'**M2 (3단계 모델 B, 후보 (b), M1 점수 = ({r0.representation}, k={r0.k}), 시드 3개, 특징이 있는 행에서 더하기 전후).** 특징이 있는 행은 train 행 {int(trb.n_rows):,}개({100*trb.share_rows:.1f}%; 양성 {int(trb.n_pos):,}개, {100*trb.share_pos:.1f}%; 처방 {int(trb.n_formulas):,}개)와 test 행 {int(teb.n_rows):,}개({100*teb.share_rows:.1f}%; 양성 {int(teb.n_pos)}개, {100*teb.share_pos:.1f}%; 처방 {int(teb.n_formulas):,}개, 계통 {int(teb.n_lineages)}개)이다. 처방별 AUC가 정의되는 test 처방은 {int(r0.n_test_formulas_valid)}개이다. 아래 열은 처방별 AUC의 변화이다.', '',
            md_table(rows, ['학습기', '없이', 'M1 특징 더함', '변화(M1 특징 − 없이; 1차)', '섞은 표적 특징을 더한 변화(대조)', 'M1 특징 − 섞은 표적 특징', '시드별(1차)']), '',
            'ROC AUC와 AP의 변화, 섞은 표적 대조의 모든 표는 `results/bio/m2.tsv`와 `summary.md`에 있다.', '']
    o = m3[m3.config == 'monograph, exact disease codes (primary)']
    pick = [('본초(정확 일치; 1차)', 'monograph, exact disease codes (primary)', ps) for ps in ('all pairs', 'cross-family pairs', 'all pairs, partial on same genus and same family')]
    pick += [('본초(L3 일치; 민감도)', 'monograph, L3 match (sensitivity)', 'cross-family pairs'), ('처방에서 얻은 약재 적응증 프로필(train)', 'formula-derived herb_rate (train)', 'cross-family pairs'),
             ('공통 약재: 본초', 'common herbs: monograph', 'cross-family pairs'), ('공통 약재: 처방 유래', 'common herbs: formula-derived', 'cross-family pairs'),
             ('공통 약재: 본초 − 처방 유래', 'common herbs: monograph minus formula-derived', 'cross-family pairs'), ('처방 유래, train에서 함께 든 적 없는 쌍(민감도)', 'formula-derived, pairs that never co-occur in a train formula (sensitivity)', 'cross-family pairs')]
    PS = {'all pairs': '모든 쌍', 'cross-family pairs': '다른 과 쌍', 'all pairs, partial on same genus and same family': '모든 쌍, 같은 속·과 통제'}
    rows = []
    for lab, c_, ps in pick:
        r = m3[(m3.config == c_) & (m3.pair_set == ps)].iloc[0]
        rows.append((lab, PS[ps], int(r.n_herbs), f'{int(r.n_pairs):,}', '' if pd.isna(r.rho) else f'{r.rho:+.4f}', '' if pd.isna(r.null_mean) else f'{r.null_mean:+.4f}', _c(r.excess, r.lo, r.hi), f'{r.p_two_sided:.3f}',
                     f'{VERD.get(r.claim, r.claim)}; 시드 부호 {int(r.n_seeds_same_sign)}/{int(r.n_seeds)}'))
    out += ['**M3 (약재 수준; 표적 Jaccard와 적응증 프로필 유사도의 Spearman 연관, 표적 수 십분위 안에서 표적 집합을 섞은 순열 평균에 대한 초과; 3시드 × 1000회).**', '',
            md_table(rows, ['적응증 프로필', '쌍 집합', '약재', '쌍', '연관', '순열 평균', '초과(연관 − 순열 평균)', 'p(양측)', '판정']), '',
            '전체 표(약재 수, 표적 수 중앙값, 쌍 수)는 `results/bio/m3_herb.tsv`와 `m3_herbs.tsv`에 있다.', '']
    KO = {'M1': 'M1 후보 (b): 실제 − 섞은 표적 AUC', 'M2 logistic regression': 'M2 로지스틱 회귀: M1 특징을 더한 처방별 AUC 변화', 'M2 LightGBM': 'M2 LightGBM: M1 특징을 더한 처방별 AUC 변화', 'M3': 'M3 다른 과 쌍 본초 연관: 순열 평균 초과'}
    rows = [(KO[r.claim.split(':')[0]], f'{r.effect:+.4f}', f'[{r.lo:+.4f}, {r.hi:+.4f}]', f'{r.p:.3f}', f'{r.holm_p:.3f}', f'{int(r.n_seeds_same_sign)}/{int(r.n_seeds)}', '예' if r.claim_holds else '아니오') for r in hh.itertuples()]
    out += ['**Holm (1차 주장 4개; `holm_mol.tsv`).** p는 계통(M1, M2) 또는 약재(M3) 부트스트랩의 양측 p이다. 주장은 Holm 보정 p < 0.05, CI가 0보다 위, 부호가 모든 시드에서 같음, 효과가 양일 때만 유지된다.', '',
            md_table(rows, ['주장', '효과', '95% CI', 'p', 'Holm p', '부호 같은 시드', '주장 유지']), '']
    held = hh[hh.claim_holds]
    m1r = hh[hh.claim.str.startswith('M1')].iloc[0]
    g_r = lambda m: _m1r(a, 'herb', P, 'b', m)
    sh0, sh1, d05, dd, fq, cp, rf, cpf = (g_r(m) for m in ('AUC real', 'AUC shuffled targets (mean of the shuffles)', 'AUC real - 0.5', 'AUC real - AUC shuffled targets', 'AUC frequency baseline',
                                                         'AUC compositional neighbours (reference: M1 population)', 'AUC real - frequency', 'compositional neighbours - frequency'))
    sens = [_m1r(a, v, c_, 'b', 'AUC real - AUC shuffled targets') for v, c_ in (('herb', G), ('genus', P), ('genus', G))]
    n_pos_sens = sum(int(r_.lo > 0) for r_ in sens) + int((g.lo > 0).sum())
    rd = [f'**읽기(M1~M3).** 1차 주장 4개 가운데 Holm 보정 뒤에도 유지되는 것은 {len(held)}개이다' + (': ' + ', '.join(KO[c_.split(':')[0]] for c_ in held.claim) + '.' if len(held) else '(M1, M2 둘, M3 모두 영가설을 기각하지 못했다).')]
    if not m1r.claim_holds:
        rd += [f'M1에서 실제 표적 점수의 AUC는 {sh0.value:.4f}이고 0.5와의 차이는 {_c(d05.value, d05.lo, d05.hi)}이지만, 약재→표적 배정만 섞은 점수의 AUC({sh1.value:.4f})와 구분되지 않는다(차이 {_c(dd.value, dd.lo, dd.hi)}, mdd80 {dd.mdd80:.4f}). 실제 표적의 유사도는 섞은 표적의 유사도보다 같은 적응증을 더 잘 예측하지 않는다. 0.5를 넘는 부분은 섞기가 보존하는 구조(처방의 약재 구성, 약재 표적 수, 표적 인기도)에서 나오고, 어느 약재가 어느 표적을 갖는가에서 나오지 않는다. 같은 후보 집합에서 빈도 기준선 AUC는 {fq.value:.4f}이고 약재를 공유하는 다른 계통 처방의 조성 이웃은 {cp.value:.4f}(빈도 대비 {_c(cpf.value, cpf.lo, cpf.hi)})이다. 약재를 공유하는 처방 사이의 전이는 빈도 기준선을 넘는 반면 표적을 통한 전이는 빈도 기준선에도 못 미친다(실제 − 빈도 {_c(rf.value, rf.lo, rf.hi)}). 속까지 비공유하는 이웃, AUC 기준 선택, k 격자 {len(g)}칸 가운데 실제 − 섞은 표적의 CI가 0보다 위인 것은 {n_pos_sens}개이다.']
    else:
        rd += [f'M1에서 실제 − 섞은 표적 AUC는 {_c(dd.value, dd.lo, dd.hi)}이다.']
    m2l = hh[hh.claim.str.startswith('M2')]
    dsh = b[(b.comparison == 'with M1 feature - with shuffled-target feature') & (b.metric == 'mf')]
    rd += ['M2에서 M1 점수를 3단계 모델에 특징으로 더한 처방별 AUC 변화는 ' + ', '.join(f'{VERD_L[r.claim.split(":")[0].replace("M2 ", "").replace("logistic regression", "lr").replace("LightGBM", "lgb")]} {_c(r.effect, r.lo, r.hi)}' for r in m2l.itertuples())
           + f'이다. 섞은 표적의 점수를 더한 대조와의 차이는 p {dsh.p.min():.3f}~{dsh.p.max():.3f}이다(특징이 있는 행은 test 행의 {100*teb.share_rows:.0f}%).']
    m3r = hh[hh.claim.str.startswith('M3')].iloc[0]
    mo, fo, df_ = (m3[(m3.config == c_) & (m3.pair_set == 'cross-family pairs')].iloc[0] for c_ in ('common herbs: monograph', 'common herbs: formula-derived', 'common herbs: monograph minus formula-derived'))
    rd += [f'M3에서 본초 적응증 유사도와 표적 유사도의 연관은 다른 과 쌍에서 순열 평균과 {_c(m3r.effect, m3r.lo, m3r.hi)}(p {m3r.p:.3f})만큼 다르다. 처방에서 얻은 프로필도 마찬가지이다(공통 약재 {int(fo.n_herbs)}개, 다른 과 쌍에서 본초 {_c(mo.excess, mo.lo, mo.hi)}, 처방 유래 {_c(fo.excess, fo.lo, fo.hi)}; 두 출처의 차이 {_c(df_.excess, df_.lo, df_.hi)}, p {df_.p_two_sided:.3f}).']
    rd += ['이 결과는 영가설을 기각하지 못한 것이다. 효과가 없다는 증명이 아니며 mdd80보다 작은 효과는 배제하지 못한다. 어떤 방향의 결과든 생물학적으로 의미가 있다는 처음의 전제(위 이유)에 따라 읽으면, 이 측정에서는 약재 정체성과 문헌 전통을 넘는 분자 수준의 적응증 전이가 확인되지 않았다.']
    lim = [f'- M1 대상 처방은 test의 {100*p_["test"].share:.0f}%뿐이다(약재 UID 2개 이상, 70% 이상 사상). 표적이 알려진 약재는 연구가 많이 된 약재로 치우쳐 있다(HIT 한 출처, 예측 표적).',
           '- 섞기 영가설은 같은 표적 수 십분위 안에서 표적 집합을 맞바꾼다. 십분위 안의 크기 차이와 약재 계열이 표적과 맺는 구조는 맞추지 않았다.',
           f'- 선택(표현, k)은 train 계통 반쪽 CV 3회이고 선택용 섞기는 3개이다. 후보 격자의 gain 차이는 작아서(가장 큰 {hg.gain:+.4f}) 선택은 잡음에 가깝고, 그래서 AUC 기준 선택과 격자 전체를 함께 보였다.',
           '- 1차 선택 기준은 train CV 결과를 본 뒤 test 채점 전에 바꿨다(위 선택 항목의 기준 변경). 바꾸기 전 기준(AUC)의 결과는 민감도로 함께 있다.',
           f'- M2는 M1 특징이 있는 행({100*teb.share_rows:.0f}%)에서만 비교한다. 이 부분집합은 약재의 70% 이상이 사상된 처방으로 한정된다.']
    out += [rd[0], '', *[y_ for x_ in rd[1:] for y_ in (x_, '')], '**M1~M3의 한계.**', '', *lim, '']
    return '\n'.join(out)


def mol_reading_md():
    """9.9: one plain-language paragraph over every predicted-target measure; numbers from the TSVs"""
    d1, d2, t4, a, hh, m3 = tsv_('b1_herb_auc'), tsv_('b2_symptom_auc'), tsv_('t4'), tsv_('m1_auc'), tsv_('holm_mol'), tsv_('m3_herb')
    if any(x is None for x in (d1, d2, t4, a, hh, m3)):
        return ''
    r1 = d1[(d1.z_source == NETS[0]) & (d1.positives == 'exact') & (d1.stratum == 'all') & (d1.measure == 'z - SID-generic z')].iloc[0]
    sp = 'test' if (d2.split == 'test').any() else 'train'
    r2 = d2[(d2.net == NETS[0]) & (d2.variant == 'all') & (d2.split == sp) & (d2.population == '>=1 herb') & (d2.stratum == 'all') & (d2.min_pos == B_MINPOS) & (d2.measure == 'best herb z, size-adjusted - 0.5')].iloc[0]
    t4l = {r.learner: r for r in t4[t4.metric == 'mf'].itertuples()}
    m1r = hh[hh.claim.str.startswith('M1')].iloc[0]
    m3r = hh[hh.claim.str.startswith('M3')].iloc[0]
    return f"""
### 9.9 예측 표적으로 잰 측정 전체가 보여주는 것 (added after the B1/B2 nulls (round 1))

이 절의 측정(B1, B2, T1~T4, M1, M3)은 같은 재료로 잰다. 약재 이름을 HIT의 예측 표적 목록에 사상하고, 그 표적을 상호작용망에서의 거리나 표적 집합의 닮은 정도로 바꾼 뒤 처방이나 증상의 문서화된 적응증과 견준다. 사전에 선언한 1차 대비 어디에서도 실제 약재–표적 배정이 대조(같은 표적 수 십분위 안에서 섞은 표적, 증상 일반 근접성, 같은 크기의 무작위 약재 조합)보다 문서화된 적응증을 더 잘 가려내지 못했다. 약재 수준 양성 대조 B1에서 근접성은 증상 일반 근접성과 {r1.value:+.4f} [{r1.lo:+.4f}, {r1.hi:+.4f}]만 달랐고, 증상마다 처방을 순위 매긴 B2는 AUC − 0.5가 {r2.value:+.4f} [{r2.lo:+.4f}, {r2.hi:+.4f}]였다. 근접성 점수를 3단계 모델에 더한 T4의 처방별 AUC 변화는 로지스틱 회귀 {t4l["lr"].value:+.4f}, LightGBM {t4l["lgb"].value:+.4f}이다. 약재가 겹치지 않는 처방 사이에서 표적이 비슷한지를 본 M1은 표적을 섞은 점수와 {m1r.effect:+.4f} [{m1r.lo:+.4f}, {m1r.hi:+.4f}]만 달랐고, 약재끼리 본초 적응증이 닮은 정도와 표적이 닮은 정도의 연관(M3)은 다른 과 쌍에서 순열 평균과 {m3r.effect:+.4f} [{m3r.lo:+.4f}, {m3r.hi:+.4f}]만 달랐다. 네트워크 약리학에 주는 뜻은 좁다. 서로 다른 약재가 같은 증상에 쓰이면서 같은 표적에 수렴한다거나 약재의 표적이 증상 모듈에 가까워서 효능을 설명한다는 주장을, 이 도구로 처방 수천 개의 기록된 용도에 대 보았을 때 뒷받침하는 신호가 나오지 않았다. 그러나 "그 주장이 틀렸다"로 읽을 수는 없다. 양성 대조 B1이 선언한 기준을 채우지 못했으므로, 이 도구가 약재 수준의 알려진 지식조차 증상 일반 근접성 너머로 검출하는지가 확인되지 않았다. 결과가 가리키는 것은 주석 도구의 해상도 한계, 곧 예측 표적이 한 출처에서 오고 연구가 많이 된 약재로 치우친다는 점, 상호작용망마다 거리가 다르다는 점, 증상 사상이 한 단어 증상에 치우친다는 점이다. 표적 근접성이나 표적 수렴으로 처방의 효능과 적응증을 설명하는 네트워크 약리학 주장을 이 도구의 값으로 뒷받침하려면 먼저 이 도구가 양성 대조를 통과해야 하고, 이 연구는 그 근거를 주지 못한다.
"""
# <<< /mol report >>>


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['base', 'map', 'prox', 'validate', 'combo', 'tests', 't4', 'b1', 'b2', 'm1', 'm2', 'm3', 'holm', 'report', 'plots', 'selftest'])
    a = ap.parse_args()
    globals()[f'stage_{a.stage}']()
