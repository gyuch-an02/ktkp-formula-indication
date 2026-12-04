#!/usr/bin/env python
"""Phylogenetic signal in documented indications (README section 12; added after the molecular nulls, round 1).
PH1 herb level: monograph-indication Jaccard of herb pairs by taxonomic relation (same plant / same genus / same family / different family) against a permutation null that shuffles taxonomy labels.
PH2 formula level: indication transfer between formulas that share no herb, through taxonomically similar herb composition (genus- or family-count vectors), against a shuffled-taxonomy null.
Taxonomy comes only from local files (KTKP herb table; WCVP names for a genus -> family fallback). No network, no LLM.
Stages: inputs tax | ph1 ph1book | ph2cv ph2 | report | selftest.   usage: python phylo_tests.py STAGE [STAGE ...]
The M1 neighbour machinery (bio_network.py mol_* functions) is copied here read-only."""
import os, sys, re, json, time, zipfile, pickle, datetime, collections
THREADS = int(os.environ.get('PHYLO_THREADS', 4))
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = str(THREADS)
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(f'{HERE}/../..')
TAB = f'{ROOT}/data/ktkp_api/tables'
WCVP_ZIP = f'{ROOT}/data/raw/wcvp_202601/wcvp_v15.zip'
OUT = f'{HERE}/results/phylo'
WORK = f'{OUT}/_work'
os.makedirs(WORK, exist_ok=True)
SEEDS = (0, 1, 2)
t00 = time.time()
# declared constants (README 12)
PH1_MIN_IND = 3            # herb needs >= 3 monograph exact disease codes (as M3)
PH1_MIN_TRAIN = 5          # formula-derived herb_rate profile: herb in >= 5 train formulas (as M3)
PH1_NPERM = 1000           # per seed; 3 seeds = 3,000 permutations
PH1_BOOT = 2000            # genus bootstrap draws
PH1_JDUP = 0.8             # sensitivity (i) of the duplicate-entry correction: pairs with J >= 0.8 are left out
PH2_K = (5, 10, 20, 50, 100, 200, 500, 1000, 2000)
PH2_CVREP = 3
PH2_NSHUF = 20             # test-scoring shuffles per seed
PH2_NSEL = 3               # selection-only shuffles
PH2_MINELIG = 20           # a query formula needs >= 20 eligible neighbours (herb-disjoint, other lineage)
PH2_MINRES, PH2_FRAC = 2, 0.7   # population: >= 2 taxon-resolved herbs and >= 70% of the formula's herbs resolved
SEED0 = 20261121
BOOT = 2000


def log(*a):
    print(f'[{time.time()-t00:6.0f}s]', *a, flush=True)


def progress(msg):
    with open(f'{OUT}/PROGRESS.txt', 'a') as f:
        f.write(f'{datetime.datetime.now():%H:%M} {msg}\n')
    log('PROGRESS', msg)


def _save(obj, name):
    with open(f'{WORK}/{name}.tmp', 'wb') as fh:
        pickle.dump(obj, fh, protocol=4)
    os.replace(f'{WORK}/{name}.tmp', f'{WORK}/{name}')


def _load(name):
    with open(f'{WORK}/{name}', 'rb') as fh:
        return pickle.load(fh)


def _inc(rows, ncol):
    r = np.repeat(np.arange(len(rows)), [len(x) for x in rows])
    c = np.concatenate([np.asarray(x, np.int64) for x in rows]) if len(rows) else np.zeros(0, np.int64)
    return sp.csr_matrix((np.ones(len(c), np.float32), (r, c)), shape=(len(rows), ncol))


# ====================================================================== inputs (formula x herb, labels; from step3_models, once)
def stage_inputs():
    sys.path.insert(0, HERE)
    os.environ.setdefault('STEP3_OUT', 'phylo/_s3')
    os.environ.setdefault('STEP3_THREADS', str(THREADS))
    import step3_models as s3
    AF = s3.AF
    nH = int(s3.nH)
    Mh = _inc([sorted(set(map(int, s3.herbs_of[p]))) for p in AF.preCd], nH)
    inp = dict(preCd=AF.preCd.values, split=np.asarray(s3.spl), fam=np.asarray(s3.fam_id), Y=np.asarray(s3.Y, bool), Cb=np.asarray(s3.C) >= 1, nV=int(s3.nV), nH=nH,
               herb_codes=s3.herb.medCd.values, dis_codes=s3.dis.disCd.values, Mh=Mh)
    assert inp['Y'].shape == (len(AF), inp['nV']) and inp['Cb'].shape == inp['Y'].shape
    _save(inp, 'inputs.pkl')
    log(f'inputs: formulas {len(AF)} train {(inp["split"]=="train").sum()} test {(inp["split"]=="test").sum()} lineages {len(np.unique(inp["fam"]))} herbs {nH} vocab {inp["nV"]}')


# ====================================================================== taxonomy (KTKP records, WCVP genus -> family fallback)
FAM_SYN = {'labiatae': 'lamiaceae', 'compositae': 'asteraceae', 'umbelliferae': 'apiaceae', 'leguminosae': 'fabaceae', 'papilionaceae': 'fabaceae', 'cruciferae': 'brassicaceae',
           'gramineae': 'poaceae', 'palmae': 'arecaceae', 'guttiferae': 'clusiaceae'}   # alternative family names conserved under the ICN: the same family
_STOP = {'sp', 'spp', 'species', 'var', 'subsp', 'ssp', 'f', 'forma', 'et', 'ex', 'and', 'or', 'in', 'cv', 'x', 'nov', 'aff', 'cf'}
_BIN = re.compile(r'^\s*([A-Z][a-z]+)\s+(?:[x×]\s*)?([a-z][a-z\-]+)\b')
_GEN = re.compile(r'^\s*([A-Z][a-z]+)\s+(?:sp|spp|species)\b')
_SEP = re.compile(r'\s*(?:;|/|\||,|\bor\b|\band\b|\bet\b(?=\s+[A-Z][a-z]+\s+[a-z]{3}))\s*')


def latin_families(s):
    """Latin family names of a KTKP famNm string ('-aceae' or the ICN alternative names), modern spelling; animal families (-idae) are not returned"""
    out = []
    for t in re.findall(r'[A-Za-z]+', s if isinstance(s, str) else ''):
        t = t.lower()
        t = FAM_SYN.get(t, t)
        if t.endswith('aceae'):
            out.append(t)
    return list(dict.fromkeys(out))


def animal_family(s):
    return any(t.lower().endswith('ae') and not t.lower().endswith('aceae') and t.lower() not in FAM_SYN for t in re.findall(r'[A-Za-z]+', s if isinstance(s, str) else ''))


def parse_sci(s):
    """-> (genus, binomial or '', n distinct binomials listed, n distinct genera listed). Synonym and authority text in parentheses is dropped; the first listed name is the herb's botanical origin"""
    if not isinstance(s, str):
        return '', '', 0, 0
    t = s
    for _ in range(3):
        t = re.sub(r'\([^()]*\)', ' ', t)
    segs = [x for x in _SEP.split(t) if x and x.strip()]
    bins = []
    for x in segs:
        m = _BIN.match(x)
        if m and m.group(2) not in _STOP:
            bins.append((m.group(1), f'{m.group(1)} {m.group(2)}'))
    if bins:
        return bins[0][0], bins[0][1], len(set(b[1] for b in bins)), len(set(b[0] for b in bins))
    m = _GEN.match(t)
    return (m.group(1), '', 1, 1) if m else ('', '', 0, 0)


def wcvp_genus_family():
    f = f'{WORK}/wcvp_genus_family.tsv'
    if os.path.exists(f):
        d = pd.read_csv(f, sep='\t')
        return dict(zip(d.genus, d.family))
    with zipfile.ZipFile(WCVP_ZIP) as z, z.open('wcvp_names.csv') as fh:
        d = pd.read_csv(fh, sep='|', usecols=['taxon_rank', 'taxon_status', 'family', 'genus'], dtype=str)
    d = d[(d.taxon_status == 'Accepted') & d.family.notna() & d.genus.notna()]
    g = d.groupby('genus').family.agg(lambda x: x.value_counts().index[0]).reset_index()
    g['family'] = g.family.str.lower()
    g.to_csv(f, sep='\t', index=False)
    return dict(zip(g.genus, g.family))


def stage_tax():
    h = pd.read_csv(f'{TAB}/herb.tsv', sep='\t')
    wg = wcvp_genus_family()
    p = [parse_sci(s) for s in h.scinNm]
    h['genus'], h['binomial'], h['n_binomials'], h['n_genera_listed'] = [x[0] for x in p], [x[1] for x in p], [x[2] for x in p], [x[3] for x in p]
    mixed = h.n_genera_listed.values > 1                                         # entry lists origins in more than one genus: genus ambiguous, left unresolved
    h.loc[mixed, ['genus', 'binomial']] = ''
    h['fam_latin'] = [latin_families(s) for s in h.famNm]
    h['animal'] = [animal_family(s) and not f for s, f in zip(h.famNm, h.fam_latin)]
    h['fam_own'] = [f[0] if len(f) == 1 else '' for f in h.fam_latin]
    h['fam_multi'] = [len(f) > 1 for f in h.fam_latin]
    # genus -> family from KTKP records of the genus (own records first); majority, ties resolved by WCVP, else the genus has no family
    gcount = collections.defaultdict(collections.Counter)
    for g, f in zip(h.genus, h.fam_own):
        if g and f:
            gcount[g][f] += 1
    gfam, gconf = {}, []
    for g, c in gcount.items():
        top = c.most_common()
        if len(top) > 1:
            gconf.append(dict(genus=g, families=';'.join(f'{f}:{n}' for f, n in top), wcvp=wg.get(g, '')))
        if len(top) == 1 or top[0][1] > top[1][1]:
            gfam[g] = top[0][0]
        elif wg.get(g) in dict(top):
            gfam[g] = wg[g]
    # kind and family of every herb
    kind, fam, src = [], [], []
    for r in h.itertuples():
        g = r.genus
        if mixed[r.Index]:
            k = 'mixed_origin'
        elif r.fam_own or r.fam_multi:
            k = 'plant_fungus'
        elif r.animal or not g:
            k = 'animal' if r.animal else 'mineral_other'
        elif g in gfam or g in wg:
            k = 'plant_fungus'
        else:
            k = 'mineral_other'
        f, s = '', 'none'
        if k == 'plant_fungus':
            if r.fam_own and g and g in gfam:
                f, s = gfam[g], 'ktkp record'              # the genus-level family (majority of the genus's KTKP records), so that a genus lies in one family
            elif r.fam_own:
                f, s = r.fam_own, 'ktkp record'
            elif g in gfam:
                f, s = gfam[g], 'ktkp genus'
            elif g in wg:
                f, s = wg[g], 'wcvp genus'
        kind.append(k), fam.append(f), src.append(s)
    h['kind'], h['family'], h['family_source'] = kind, fam, src
    h['family_wcvp'] = [wg.get(g, '') if g else '' for g in h.genus]
    h.loc[h.kind != 'plant_fungus', 'genus'] = ''
    h['species_key'] = np.where(h.binomial != '', h.binomial, np.where(h.genus != '', h.genus + ' sp.', ''))
    # genus must lie in one family: genus -> family of the plant herbs actually used
    gf = h[(h.genus != '') & (h.family != '')].groupby('genus').family.agg(lambda x: x.value_counts().index[0])
    h['family'] = [gf.get(g, f) if g else f for g, f in zip(h.genus, h.family)]
    cols = ['medCd', 'name', 'scinNm', 'famNm', 'kind', 'genus', 'binomial', 'species_key', 'family', 'family_source', 'family_wcvp', 'n_binomials', 'n_genera_listed', 'fam_multi', 'n_mono_ind', 'n_formulas']
    h[cols].to_csv(f'{OUT}/herb_taxonomy.tsv', sep='\t', index=False)
    pd.DataFrame(gconf).to_csv(f'{OUT}/genus_family_conflicts.tsv', sep='\t', index=False)
    pl = h[h.kind == 'plant_fungus']
    inf = _load('inputs.pkl')
    Mh = inf['Mh']
    nF_with = np.asarray(Mh.sum(1)).ravel()
    res = (h.kind.values == 'plant_fungus') & (h.genus.values != '') & (h.family.values != '')
    resh = Mh @ sp.csr_matrix(res.astype(np.float32)[:, None])
    nres = np.asarray(resh.todense()).ravel()
    ok_pop = (nres >= PH2_MINRES) & (nres >= PH2_FRAC * nF_with)
    rows = [('KTKP herbs', len(h)), ('animal products (Latin non-aceae family)', int((h.kind == 'animal').sum())), ('origins listed in more than one genus (left unresolved)', int((h.kind == 'mixed_origin').sum())), ('minerals and other (no plant binomial)', int((h.kind == 'mineral_other').sum())),
            ('plants and fungi', len(pl)), ('plants and fungi with a genus', int((pl.genus != '').sum())), ('plants and fungi with a species-level binomial', int((pl.binomial != '').sum())),
            ('plants and fungi with a family', int((pl.family != '').sum())), ('  family from the herb own KTKP record', int((pl.family_source == 'ktkp record').sum())),
            ('  family from another KTKP herb of the same genus', int((pl.family_source == 'ktkp genus').sum())), ('  family from the WCVP genus table', int((pl.family_source == 'wcvp genus').sum())),
            ('distinct genera', int(pl[pl.genus != ''].genus.nunique())), ('distinct species keys', int(pl[pl.species_key != ''].species_key.nunique())), ('distinct families', int(pl[pl.family != ''].family.nunique())),
            ('genera whose KTKP records name more than one family', len(gconf)), ('plant herbs whose KTKP family differs from the WCVP family of the genus (nomenclature or record differences)', int(((pl.family != '') & (pl.family_wcvp != '') & (pl.family != pl.family_wcvp)).sum())),
            ('herbs with a Latin famNm of two families', int(pl.fam_multi.sum())), ('herbs with >= 3 monograph indications (exact codes)', int((h.n_mono_ind >= 3).sum())),
            ('formulas', Mh.shape[0]), ('formulas with >= 1 herb', int((nF_with > 0).sum())), ('formulas in the PH2 population (>= 2 resolved herbs, >= 70% of herbs resolved)', int(ok_pop.sum())),
            ('  train', int((ok_pop & (inf['split'] == 'train')).sum())), ('  test', int((ok_pop & (inf['split'] == 'test')).sum())),
            ('formula-herb slots', int(Mh.sum())), ('  slots of resolved herbs', int(Mh.multiply(res.astype(np.float32)[None, :]).sum()))]
    pd.DataFrame(rows, columns=['item', 'n']).to_csv(f'{OUT}/taxonomy_coverage.tsv', sep='\t', index=False)
    log('taxonomy coverage\n' + '\n'.join(f'  {a}: {b}' for a, b in rows))



# ====================================================================== shared statistics (copied from bio_network.py / mol_compute: lineage bootstrap, per-formula AUC)
def lin_boot(vals, fam, W_seed):
    """per-lineage mean of per-formula values, then the mean over lineages; BOOT draws resample lineages (the step-3 'mf' estimator)"""
    ok = np.isfinite(vals)
    lin, inv = np.unique(fam[ok], return_inverse=True)
    m = np.bincount(inv, weights=vals[ok], minlength=len(lin)) / np.bincount(inv, minlength=len(lin))
    W = np.random.default_rng(W_seed).multinomial(len(lin), np.full(len(lin), 1.0 / len(lin)), size=BOOT).astype(np.float32)
    return float(m.mean()), (W @ m.astype(np.float32)) / len(lin), len(lin)


def contrast_p(vs, fam, W_seed):
    """vs: per-seed list of per-formula value vectors. seed-mean estimate, CI of the seed mean (draw-wise mean over seeds), two-sided bootstrap p, claim (CI excludes 0 and the sign holds in every seed)"""
    res = [lin_boot(v, fam, W_seed) for v in vs]
    pts = np.array([r[0] for r in res])
    dr = np.mean([r[1] for r in res], axis=0)
    lo, hi = np.percentile(dr, [2.5, 97.5])
    c = dict(value=float(pts.mean()), lo=float(lo), hi=float(hi), se=float(dr.std()), seed_values=';'.join(f'{x:+.4f}' for x in pts), n_seeds=len(pts),
             n_seeds_same_sign=int((np.sign(pts) == np.sign(pts.mean())).sum()), n_lineages=res[0][2])
    c['p'] = float(max(2 * min((dr <= 0).mean(), (dr >= 0).mean()), 1.0 / (len(dr) + 1)))
    ex = lo > 0 or hi < 0
    c['claim'] = ('supported' if c['n_seeds_same_sign'] == len(pts) else 'CI excludes 0, sign differs across seeds') if ex else 'not distinguishable from 0'
    return c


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


def holm(ps):
    o = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(run, 1.0)
    return adj


# ====================================================================== PH1: herb level
def ph1_prep():
    h = pd.read_csv(f'{OUT}/herb_taxonomy.tsv', sep='\t', dtype=str, keep_default_na=False)
    inf = _load('inputs.pkl')
    assert (h.medCd.values == inf['herb_codes']).all()
    dix, hix = {c: i for i, c in enumerate(inf['dis_codes'])}, {c: i for i, c in enumerate(inf['herb_codes'])}
    hi = pd.read_csv(f'{TAB}/herb_ind.tsv', sep='\t')
    per = collections.defaultdict(set)
    for m_, d_ in zip(hi.medCd, hi.disCd):
        if m_ in hix and d_ in dix:
            per[hix[m_]].add(dix[d_])
    nH, nD = len(h), len(dix)
    MI = _inc([sorted(per.get(i, ())) for i in range(nH)], nD)                        # herb x disease: exact monograph disease codes (M3 primary mapping)
    ipc = pd.read_csv(f'{HERE}/results/rules/dis_ipc.tsv', sep='\t', dtype=str, keep_default_na=False)
    mains = sorted({int(m) for s_ in ipc.ipc_raw for m in re.findall(r'A61P\s*(\d+)\s*/', s_)})
    D2G = np.zeros((nD, len(mains)), np.float32)
    for d_, s_ in zip(ipc.disCd, ipc.ipc_raw):
        for m in re.findall(r'A61P\s*(\d+)\s*/', s_):
            D2G[dix[d_], mains.index(int(m))] = 1
    MG = (MI @ sp.csr_matrix(D2G)).toarray() > 0                                      # herb x IPC main group
    tr = np.where(inf['split'] == 'train')[0]
    ntr = np.asarray(inf['Mh'][tr].sum(0)).ravel()
    HR = np.asarray(inf['Mh'][tr].T @ inf['Y'][tr].astype(np.float32)) / np.maximum(ntr, 1)[:, None]   # herb_rate: P(indication | train formula contains the herb)
    plant = ((h.kind == 'plant_fungus') & (h.genus != '') & (h.binomial != '') & (h.family != '')).values
    return dict(h=h, MI=MI, nI=np.asarray(MI.sum(1)).ravel(), MG=MG, HR=HR, ntr=ntr, plant=plant)


def jac_binary(X):
    X = sp.csr_matrix(X, dtype=np.float32)
    inter = (X @ X.T).toarray()
    n = np.asarray(X.sum(1)).ravel()
    u = n[:, None] + n[None, :] - inter
    with np.errstate(all='ignore'):
        return np.where(u > 0, inter / u, 0.0).astype(np.float32)


def cosine(R):
    R = R / np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-12)
    return (R @ R.T).astype(np.float32)


def ph1_labels(h, idx, fam_col):
    """integer labels of the herbs idx: species unit su, genus gi, family fi; ug: unit -> genus, gf: genus -> family (each unit lies in one genus, each genus in one family)"""
    return ph1_labels_arr(*(h[c].values[idx] for c in ('binomial', 'genus', fam_col)))


def ph1_labels_arr(spec, gen, fam):
    su, gi, fi = (pd.factorize(v)[0] for v in (spec, gen, fam))
    ug = np.zeros(su.max() + 1, int)
    ug[su] = gi
    assert (ug[su] == gi).all()
    gf = np.zeros(gi.max() + 1, int)
    gf[gi] = fi
    assert (gf[gi] == fi).all()
    return su, gi, fi, ug, gf


def ph1_agg(J, su, gi, ug, W=None):
    """sums and pair counts of J (diagonal excluded) aggregated to species units and genera, so that a label shuffle costs one pass over unit x unit and genus x genus matrices.
    W: optional boolean matrix of the pairs that count (default all off-diagonal pairs); the counts are then sums of W, not products of group sizes"""
    n = len(J)
    Wz = (np.ones((n, n)) - np.eye(n)) if W is None else (np.asarray(W, bool) & ~np.eye(n, dtype=bool)).astype(np.float64)
    Jz = J.astype(np.float64) * Wz
    nu, G = len(ug), int(gi.max()) + 1
    Um = sp.csr_matrix((np.ones(n), (np.arange(n), su)), shape=(n, nu))
    Sun = Um.T @ (Um.T @ Jz).T                                   # unit x unit sums (symmetric); the diagonal holds the within-unit pair sums
    Nun = Um.T @ (Um.T @ Wz).T                                   # unit x unit pair counts
    Gm = sp.csr_matrix((np.ones(nu), (np.arange(nu), ug)), shape=(nu, G))
    Sg = Gm.T @ (Gm.T @ Sun).T                                   # genus x genus sums; the diagonal holds the within-genus sums (same unit included)
    Ng = Gm.T @ (Gm.T @ Nun).T
    dS, dN = np.diag(Sun).copy(), np.diag(Nun).copy()
    Su, Nu = Sun.copy(), Nun.copy()
    np.fill_diagonal(Su, 0)
    np.fill_diagonal(Nu, 0)
    Sgo, Ngo = Sg.copy(), Ng.copy()
    np.fill_diagonal(Sgo, 0)
    np.fill_diagonal(Ngo, 0)
    s_su, n_su = np.bincount(ug, weights=dS, minlength=G), np.bincount(ug, weights=dN, minlength=G)
    return dict(Su=Su, Nu=Nu, Sg=Sgo, Ng=Ngo, s_su=s_su, n_su=n_su, s_sg=np.diag(Sg) - s_su, n_sg=np.diag(Ng) - n_su, ug=ug)


def m_genus(A, gl):
    """mean J and ordered pair count of 'same genus label, different species' for a genus label per species unit"""
    same = gl[:, None] == gl[None, :]
    return float(np.sum(A['Su'], where=same) / np.sum(A['Nu'], where=same)), float(np.sum(A['Nu'], where=same))


def m_family(A, fl):
    """mean J of 'same family label, different genus' and of 'different family label' for a family label per genus"""
    same = fl[:, None] == fl[None, :]
    return (float(np.sum(A['Sg'], where=same) / np.sum(A['Ng'], where=same)), float(np.sum(A['Ng'], where=same)),
            float(np.sum(A['Sg'], where=~same) / np.sum(A['Ng'], where=~same)), float(np.sum(A['Ng'], where=~same)))


def ph1_boot(A, gf, nboot, seed):
    """genus bootstrap of the four observed category means: genera resampled with replacement; within-genus pairs weigh m_g, pairs of distinct genera m_a m_b"""
    G = len(gf)
    off = ~np.eye(G, dtype=bool)
    Ff, Fd = (gf[:, None] == gf[None, :]) & off, gf[:, None] != gf[None, :]
    SF, NF, SD, ND = A['Sg'] * Ff, A['Ng'] * Ff, A['Sg'] * Fd, A['Ng'] * Fd
    rng = np.random.default_rng(seed)
    d = np.empty((nboot, 4))
    for b in range(nboot):
        m = rng.multinomial(G, np.full(G, 1.0 / G)).astype(float)
        d[b] = (m @ A['s_su'] / (m @ A['n_su']), m @ A['s_sg'] / (m @ A['n_sg']), m @ SF @ m / (m @ NF @ m), m @ SD @ m / (m @ ND @ m))
    return d


CATS = ('same plant (different part or processing)', 'same genus, different species', 'same family, different genus', 'different family')
KO = dict(zip(CATS, ('같은 식물(부위·포제 다름)', '같은 속·다른 종', '같은 과·다른 속', '다른 과')))


def ph1_shuffle(ug, gf, rng):
    """one permutation of the taxonomy: genus labels among species units, family labels among genera (group sizes kept; units of one species unit move together because the label is per species unit)"""
    return rng.permutation(ug), rng.permutation(gf)


def ph1_run(J, h, idx, fam_col, measure, herbset, tagid, claim_ids=('', '', ''), lab=None, W=None, extra=None):
    """lab: precomputed labels (drug units); W: pair mask; extra: columns added to every row (unit_def, variant, n_items, n_herbs)"""
    su, gi, fi, ug, gf = lab if lab is not None else ph1_labels(h, idx, fam_col)
    A = ph1_agg(J, su, gi, ug, W)
    o1, n1 = m_genus(A, ug)
    o2, n2, o3, n3 = m_family(A, gf)
    obs = [float(A['s_su'].sum() / A['n_su'].sum()), o1, o2, o3]
    npair = [int(A['n_su'].sum() // 2), int(n1 // 2), int(n2 // 2), int(n3 // 2)]
    nulls = []
    for sd in SEEDS:
        rng = np.random.default_rng(SEED0 + 100 * sd + tagid)
        v = np.empty((PH1_NPERM, 3))
        for p in range(PH1_NPERM):
            ugp, gfp = ph1_shuffle(ug, gf, rng)
            v[p, 0] = m_genus(A, ugp)[0]                                              # genus labels shuffled among species units (genus sizes kept)
            r = m_family(A, gfp)                                                      # family labels shuffled among genera (family sizes kept)
            v[p, 1], v[p, 2] = r[0], r[2]
        nulls.append(v)
    allnull = np.vstack(nulls)
    d = ph1_boot(A, gf, PH1_BOOT, SEED0 + 77 + tagid)
    rows = []
    for c in range(4):
        base = dict(measure=measure, herb_set=herbset, category=CATS[c], claim_id=(claim_ids[c - 1] if c else ''), n_herbs=len(idx), n_units=len(ug), n_genera=len(gf), n_families=int(fi.max()) + 1, n_pairs=npair[c], mean_J=obs[c], n_items=len(J), **(extra or {}))
        if c == 0:
            lo, hi = np.percentile(d[:, 0], [2.5, 97.5])
            rows.append(dict(**base, null_mean=np.nan, null_sd=np.nan, excess=np.nan, lo=np.nan, hi=np.nan, mean_J_lo=float(lo), mean_J_hi=float(hi), p_two_sided=np.nan, seed_values='', n_seeds_same_sign=-1,
                             claim='descriptive (same plant, not tested)', n_perm=0))
            continue
        nl = allnull[:, c - 1]
        nm_ = float(nl.mean())
        ex = obs[c] - nm_
        lo, hi = np.percentile(d[:, c] - nm_, [2.5, 97.5])
        pv = (1 + (np.abs(nl - nm_) >= abs(ex)).sum()) / (1 + len(nl))
        sv = np.array([obs[c] - nulls[k][:, c - 1].mean() for k in range(len(SEEDS))])
        nss = int((np.sign(sv) == np.sign(sv.mean())).sum())
        claim = ('supported' if nss == len(SEEDS) else 'CI excludes 0, sign differs across seeds') if (lo > 0 or hi < 0) else 'not distinguishable from 0'
        rows.append(dict(**base, null_mean=nm_, null_sd=float(nl.std()), excess=ex, lo=float(lo), hi=float(hi), mean_J_lo=np.nan, mean_J_hi=np.nan, p_two_sided=float(pv),
                         seed_values=';'.join(f'{x:+.5f}' for x in sv), n_seeds_same_sign=nss, claim=claim, n_perm=len(nl)))
    return rows


def ph1_units(h, MI, idx):
    """drug units of the herb entries idx (README 12.2, duplicate correction).
    1. herb entries of one genus with the same drug name (trailing variant letters A, B, C ... stripped) form one unit; the unit's monograph set is the union of its members' sets.
    2. within a genus, units with identical monograph sets form one unit.
    species groups: units that share a binomial are linked (connected components), so that no two units of different species groups share a binomial."""
    from scipy.sparse.csgraph import connected_components
    nm, gen, bino = (h[c].values[idx] for c in ('name', 'genus', 'binomial'))
    n = len(idx)
    key = np.array([re.sub(r'[A-Z]+$', '', s_) for s_ in nm], object)
    u1 = pd.factorize(np.array([g_ + '|' + k_ for g_, k_ in zip(gen, key)], object))[0]
    n1 = int(u1.max()) + 1
    Mi = MI[idx].tocsr()
    U1 = sp.csr_matrix((np.ones(n), (u1, np.arange(n))), shape=(n1, n))
    M1 = (U1 @ Mi).tocsr()
    M1.data[:] = 1
    M1.sort_indices()
    cnt1, nmem = np.bincount(u1), np.asarray(Mi.sum(1)).ravel()
    union_sz = np.asarray(M1.sum(1)).ravel()
    same_set = np.bincount(u1, weights=nmem) == cnt1 * union_sz                # every member has exactly the union set
    g1 = np.empty(n1, object)
    g1[u1] = gen
    k2 = np.array([g1[i] + '|' + ','.join(map(str, M1.indices[M1.indptr[i]:M1.indptr[i + 1]])) for i in range(n1)], object)
    c2 = pd.factorize(k2)[0]
    n2 = int(c2.max()) + 1
    unit = c2[u1]                                                              # herb entry -> drug unit
    C2 = sp.csr_matrix((np.ones(n1), (c2, np.arange(n1))), shape=(n2, n1))
    Mu = (C2 @ M1).tocsr()
    Mu.data[:] = 1
    Mu.sort_indices()
    b_ = pd.factorize(bino)[0]
    B = sp.csr_matrix((np.ones(n), (unit, b_)), shape=(n2, int(b_.max()) + 1))
    nbs = B.shape[1]
    adj = sp.bmat([[None, B], [B.T, None]]).tocsr()
    spg = pd.factorize(connected_components(adj, directed=False)[1][:n2])[0]    # species group of each unit
    ugen, ufam, ufw = (np.empty(n2, object) for _ in range(3))
    ugen[unit], ufam[unit], ufw[unit] = gen, h.family.values[idx], h.family_wcvp.values[idx]
    return dict(idx=idx, unit=unit, n1=n1, n2=n2, MIu=Mu, spg=spg, genus=ugen, family=ufam, family_wcvp=ufw, key=key, u1=u1, same_set=same_set, cnt1=cnt1,
                n_species_groups=int(spg.max()) + 1, n_binomials=nbs, multi_bino=int((np.asarray((B > 0).sum(1)).ravel() > 1).sum()), merged2=int((np.bincount(c2) > 1).sum()))


def ph1_diag(J, lab, unit_def):
    """descriptive: share of identical (J = 1) and near-identical (J >= 0.8) pairs and the mean J without the latter, by pair category"""
    su, gi, fi, ug, gf = lab
    rows = []
    for c, m in ((CATS[1], (gi[:, None] == gi[None, :]) & (su[:, None] != su[None, :])), (CATS[2], (fi[:, None] == fi[None, :]) & (gi[:, None] != gi[None, :])), (CATS[3], fi[:, None] != fi[None, :])):
        v = J[m]
        rows.append(dict(unit_def=unit_def, category=c, n_pairs=int(m.sum() // 2), frac_J_eq_1=float((v >= 1 - 1e-6).mean()), frac_J_ge_0_8=float((v >= PH1_JDUP).mean()),
                         mean_J=float(v.mean()), mean_J_without_J_ge_0_8=float(v[v < PH1_JDUP].mean())))
    return rows


UD0, UD1 = 'herb entries (inflated by duplicate entries)', 'drug units (duplicates collapsed)'


def stage_ph1():
    P = ph1_prep()
    h, MI, nI, plant = P['h'], P['MI'], P['nI'], P['plant']
    base = np.where(plant & (nI >= PH1_MIN_IND))[0]
    ig = np.where(plant & (nI >= PH1_MIN_IND) & (P['MG'].sum(1) > 0))[0]
    hr = np.where(plant & (P['ntr'] >= PH1_MIN_TRAIN) & (np.linalg.norm(P['HR'], axis=1) > 0))[0]
    wc = np.where(plant & (nI >= PH1_MIN_IND) & (h.family_wcvp.values != ''))[0]
    PRIM, HSET = 'monograph exact disease codes, Jaccard (primary)', 'herbs with >= 3 monograph indications'
    t0 = time.time()
    # ---- corrected rows: drug units (the claim rows PH1a, PH1b and their sensitivities; added after the PH1 results (duplicate multi-origin entries))
    rc, diag, summ = [], [], []
    U = ph1_units(h, MI, base)
    lab = ph1_labels_arr(U['spg'], U['genus'], U['family'])
    Ju = jac_binary(U['MIu'])
    ex = lambda v: dict(unit_def=UD1, variant=v)
    rc += ph1_run(Ju, h, base, 'family', PRIM, HSET + ', collapsed to drug units', 10, ('PH1a', 'PH1b', ''), lab=lab, extra=ex('primary (claim)'))
    progress(f'PH1 drug units {U["n2"]} from {len(base)} herb entries: primary done ({time.time()-t0:.0f}s)')
    rc += ph1_run(Ju, h, base, 'family', PRIM, HSET + f', collapsed; pairs with J >= {PH1_JDUP} left out', 11, lab=lab, W=Ju < PH1_JDUP, extra=ex(f'sensitivity (i): pairs with J >= {PH1_JDUP} left out'))
    progress(f'PH1 sensitivity (i) done ({time.time()-t0:.0f}s)')
    b2 = base[P['ntr'][base] >= 1]
    U2 = ph1_units(h, MI, b2)
    rc += ph1_run(jac_binary(U2['MIu']), h, b2, 'family', PRIM, 'herbs with >= 3 monograph indications and in >= 1 train formula, collapsed', 12, lab=ph1_labels_arr(U2['spg'], U2['genus'], U2['family']),
                  extra=ex('sensitivity (ii): herbs in >= 1 train formula'))
    progress(f'PH1 sensitivity (ii) done: {len(b2)} herb entries, {U2["n2"]} units ({time.time()-t0:.0f}s)')
    mg = np.zeros((U['n2'], P['MG'].shape[1]), bool)
    np.logical_or.at(mg, U['unit'], P['MG'][base])
    k = np.where(mg.sum(1) > 0)[0]
    rc += ph1_run(jac_binary(mg[k]), h, base[np.isin(U['unit'], k)], 'family', 'monograph IPC main groups (A61P), Jaccard (descriptive)', 'as primary, with >= 1 IPC main group, collapsed', 13,
                  lab=ph1_labels_arr(U['spg'][k], U['genus'][k], U['family'][k]), extra=ex('descriptive'))
    k = np.where(U['family_wcvp'] != '')[0]
    rc += ph1_run(Ju[np.ix_(k, k)], h, base[np.isin(U['unit'], k)], 'family_wcvp', 'monograph exact disease codes, Jaccard, WCVP family (sensitivity)', 'as primary, genus in the WCVP table, collapsed', 14,
                  lab=ph1_labels_arr(U['spg'][k], U['genus'][k], U['family_wcvp'][k]), extra=ex('sensitivity (WCVP family)'))
    progress(f'PH1 corrected descriptive rows done ({time.time()-t0:.0f}s)')
    # ---- original rows: herb entries (kept; inflated by duplicate entries, superseded by the rows above)
    J0 = jac_binary(MI[base])
    runs = [(PRIM, HSET, base, 'family', J0), ('monograph IPC main groups (A61P), Jaccard (descriptive)', 'as primary, with >= 1 IPC main group', ig, 'family', jac_binary(P['MG'][ig])),
            ('formula-derived herb_rate (train), cosine (descriptive)', 'herbs in >= 5 train formulas', hr, 'family', cosine(P['HR'][hr])),
            ('monograph exact disease codes, Jaccard, WCVP family (sensitivity)', 'as primary, genus in the WCVP table', wc, 'family_wcvp', jac_binary(MI[wc]))]
    ro = []
    for tagid, (measure, herbset, idx, fcol, J) in enumerate(runs):
        r_ = ph1_run(J, h, idx, fcol, measure, herbset, tagid, ('', '', ''))
        for r in r_:
            if tagid == 2:
                r.update(unit_def='herb entries (formula-derived profile; not recomputed on drug units, see ph1_units_summary.tsv)', variant='original (descriptive)')
            else:
                r.update(unit_def=UD0, variant='original (before the correction)')
                if r['n_perm'] > 0:
                    r['claim'] = f'inflated by duplicate entries (superseded; rule result before the correction: {r["claim"]})'
        ro += r_
        progress(f'PH1 original rows {measure[:44]}: {len(idx)} herb entries done ({time.time()-t0:.0f}s)')
    pd.DataFrame(rc + ro).to_csv(f'{OUT}/ph1_herb.tsv', sep='\t', index=False)
    # ---- duplicate diagnostic and unit counts
    diag = ph1_diag(J0, ph1_labels(h, base, 'family'), UD0) + ph1_diag(Ju, lab, UD1)
    pd.DataFrame(diag).to_csv(f'{OUT}/ph1_dup_diag.tsv', sep='\t', index=False)
    hk = pd.Series([re.sub(r'[A-Z]+$', '', s_) for s_ in h.name.values[hr]]) + '|' + pd.Series(h.genus.values[hr])
    dup_hr = int((hk.value_counts() * (hk.value_counts() - 1) // 2).sum())
    inf = _load('inputs.pkl')
    occ = np.asarray(inf['Mh'].sum(0)).ravel()
    allkey = pd.Series([re.sub(r'[A-Z]+$', '', s_) for s_ in h.name.values])
    gmax = pd.DataFrame(dict(k=allkey, o=occ)).groupby('k').o.agg(['sum', 'max', 'size'])
    nondom = int((gmax['sum'] - gmax['max'])[gmax['size'] > 1].sum())
    mono = int(U['same_set'].sum())
    summ = [('herb entries with >= 3 monograph indications (plants and fungi with genus, binomial and family)', len(base)),
            ('drug names after step 1 (same genus, same name, variant letters stripped) = step 1 units', U['n1']),
            ('  step 1 units with more than one herb entry', int((U['cnt1'] > 1).sum())),
            ('  of these, with members whose monograph sets differ (the unit takes the union)', int(((U['cnt1'] > 1) & ~U['same_set']).sum())),
            ('drug units after step 2 (identical monograph sets merged within a genus)', U['n2']),
            ('  drug units that merged more than one step 1 unit', U['merged2']),
            ('  drug units with more than one binomial', U['multi_bino']),
            ('binomials', U['n_binomials']), ('species groups (units linked by a shared binomial)', U['n_species_groups']),
            ('genera', int(lab[3].max()) + 1), ('families', int(lab[4].max()) + 1),
            ('sensitivity (ii): herb entries in >= 1 train formula', len(b2)), ('sensitivity (ii): drug units', U2['n2']),
            ('herb_rate set (>= 5 train formulas): herb entries', len(hr)), ('herb_rate set: pairs of herb entries with the same genus and drug name (not collapsed)', dup_hr),
            ('formula-herb occurrences (all herb codes)', int(occ.sum())), ('formula-herb occurrences of a non-dominant code of a drug name with several codes', nondom)]
    pd.DataFrame(summ, columns=['item', 'n']).to_csv(f'{OUT}/ph1_units_summary.tsv', sep='\t', index=False)
    nmz = h.name.values[base]
    pd.DataFrame(dict(medCd=h.medCd.values[base], name=nmz, genus=U['genus'][U['unit']], binomial=h.binomial.values[base], drug_unit=U['unit'], species_group=U['spg'][U['unit']],
                      n_mono_ind=nI[base].astype(int), n_train_formulas=P['ntr'][base].astype(int))).to_csv(f'{OUT}/ph1_units.tsv', sep='\t', index=False)
    progress(f'PH1 done: {len(rc) + len(ro)} rows (ph1_herb.tsv: {len(rc)} drug-unit rows, {len(ro)} original rows), ph1_dup_diag.tsv, ph1_units_summary.tsv, ph1_units.tsv')


def stage_ph1book():
    """descriptive diagnostic added after seeing PH1 (not a claim): the primary drug-unit pairs split by whether the two units' monographs come from a common book (mono_book_key of any member), observed mean Jaccard only"""
    P = ph1_prep()
    h, MI, nI, plant = P['h'], P['MI'], P['nI'], P['plant']
    idx = np.where(plant & (nI >= PH1_MIN_IND))[0]
    U = ph1_units(h, MI, idx)
    su, gi, fi, ug, gf = ph1_labels_arr(U['spg'], U['genus'], U['family'])
    bk = pd.read_csv(f'{TAB}/herb.tsv', sep='\t', usecols=['mono_book_key']).mono_book_key.fillna('').to_numpy(object)[idx]
    kn_h = bk != ''
    bi = pd.factorize(bk[kn_h])[0]
    Bm = sp.csr_matrix((np.ones(kn_h.sum()), (U['unit'][kn_h], bi)), shape=(U['n2'], int(bi.max()) + 1))
    known = np.asarray(Bm.sum(1)).ravel() > 0
    sb = ((Bm @ Bm.T).toarray() > 0)
    kn = known[:, None] & known[None, :]
    J = jac_binary(U['MIu'])
    I = np.eye(U['n2'], dtype=bool)
    cats = [(CATS[0], (su[:, None] == su[None, :]) & ~I), (CATS[1], (gi[:, None] == gi[None, :]) & (su[:, None] != su[None, :])),
            (CATS[2], (fi[:, None] == fi[None, :]) & (gi[:, None] != gi[None, :])), (CATS[3], fi[:, None] != fi[None, :])]
    rows = []
    for name, m in cats:
        for lab_, bm in (('same monograph book', sb), ('different monograph book', kn & ~sb)):
            mm = m & bm
            rows.append(dict(category=name, monograph_book=lab_, n_pairs=int(mm.sum() // 2), mean_J=float(J[mm].mean()) if mm.any() else np.nan))
    pd.DataFrame(rows).to_csv(f'{OUT}/ph1_book.tsv', sep='\t', index=False)
    progress(f'PH1 book diagnostic done on drug units (ph1_book.tsv; units with a known monograph book {int(known.sum())} of {U["n2"]})')


# ====================================================================== PH2: formula level, transfer through taxonomic relatives (M1 machinery, taxonomy in place of targets)
VARIANTS = {'genus': ('genus', 'herb'), 'family': ('family', 'herb'), 'family_gd': ('family', 'gd')}   # representation level, eligibility mask
VNAME = {'genus': 'PH2a 속 수 이웃', 'family': 'PH2b 과 수 이웃', 'family_gd': '과 수 이웃, 속 비공유 (민감도)'}


def ph2_inputs():
    inf = _load('inputs.pkl')
    h = pd.read_csv(f'{OUT}/herb_taxonomy.tsv', sep='\t', dtype=str, keep_default_na=False)
    assert (h.medCd.values == inf['herb_codes']).all()
    res = ((h.kind == 'plant_fungus') & (h.genus != '') & (h.family != '')).values
    Mh = inf['Mh'].tocsr()
    nh, nres = np.asarray(Mh.sum(1)).ravel(), np.asarray(Mh @ res.astype(np.float32)).ravel()
    hs = np.where(res)[0]
    su, gi, fi = (pd.factorize(h[c].values[hs])[0] for c in ('species_key', 'genus', 'family'))
    ug = np.zeros(su.max() + 1, int)
    ug[su] = gi
    assert (ug[su] == gi).all()
    gf = np.zeros(gi.max() + 1, int)
    gf[gi] = fi
    assert (gf[gi] == fi).all()
    hu, hg = np.full(len(h), -1), np.full(len(h), -1)
    hu[hs], hg[hs] = su, gi
    Hg = sp.csr_matrix((np.ones(len(hs), np.float32), (hs, gi)), shape=(len(h), len(gf)))
    P = dict(inf)
    P.update(Mh=Mh, hs=hs, hu=hu, hg=hg, ug=ug, gf=gf, pop=(nres >= PH2_MINRES) & (nres >= PH2_FRAC * nh), nh=nh, nres=nres, Gf=((Mh @ Hg) > 0).astype(np.float32).tocsr())
    return P


def labels(P, level, tag, j):
    """(unit -> genus, genus -> family) labels: real when tag is None, else shuffled as in PH1 (genus labels among species units; family labels among genera)"""
    if tag is None:
        return P['ug'], P['gf']
    rng = np.random.default_rng(SEED0 + 1000 * tag + j)
    return (rng.permutation(P['ug']), P['gf']) if level == 'genus' else (P['ug'], rng.permutation(P['gf']))


def rep_matrix(P, level, lab, rows):
    """L2-normalised count vector (genus or family) of the formulas `rows`: number of the formula's herbs in each taxon"""
    ug, gf = lab
    hs = P['hs']
    col = ug[P['hu'][hs]] if level == 'genus' else gf[P['hg'][hs]]
    Hm = sp.csr_matrix((np.ones(len(hs), np.float32), (hs, col)), shape=(len(P['hu']), int(col.max()) + 1))
    A = (P['Mh'][rows] @ Hm).toarray()
    return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)


def elig(P, Q, R):
    """static eligibility of reference formulas R for query formulas Q: herb = shares no KTKP herb and lies in another lineage; gd = in addition shares no genus; comp = shares >= 1 herb, other lineage; J = herb Jaccard"""
    Mh, Gf, fam, nh = P['Mh'], P['Gf'], P['fam'], P['nh']
    inter = (Mh[Q] @ Mh[R].T).toarray()
    diff = fam[Q][:, None] != fam[R][None, :]
    gsh = (Gf[Q] @ Gf[R].T).toarray()
    return dict(herb=(inter == 0) & diff, gd=(inter == 0) & diff & (gsh == 0), comp=(inter > 0) & diff, J=(inter / (nh[Q][:, None] + nh[R][None, :] - inter)).astype(np.float32))


def ph2_ctx(P, parts):
    sp_, pop = P['split'], P['pop']
    tr, te = np.where(pop & (sp_ == 'train'))[0], np.where(pop & (sp_ == 'test'))[0]
    c = dict(tr=tr, te=te, all=np.where(sp_ == 'train')[0])
    if 'tt' in parts:
        c['tt'], c['tt_all'] = elig(P, tr, tr), elig(P, tr, c['all'])
    if 'et' in parts:
        c['et'], c['et_all'] = elig(P, te, tr), elig(P, te, c['all'])
    return c


def topk_sorted(S, E, kmax):
    """per row the kmax most similar eligible columns, sorted by decreasing similarity; -inf marks missing"""
    Sm = np.where(E, S, -np.inf).astype(np.float32)
    kk = min(kmax, Sm.shape[1])
    idx = np.argpartition(-Sm, kk - 1, axis=1)[:, :kk]
    v = np.take_along_axis(Sm, idx, 1)
    o = np.argsort(-v, axis=1, kind='stable')
    return np.take_along_axis(idx, o, 1), np.take_along_axis(v, o, 1)


def knn_rate(idx, v, k, Yp):
    """similarity-weighted rate of every indication among the top-k neighbours (Yp: reference formulas x indications, CSR)"""
    vk, ik = v[:, :k], idx[:, :k]
    w = np.where(np.isfinite(vk), np.maximum(vk, 0), 0.0)
    Wk = sp.csr_matrix((w.ravel(), (np.repeat(np.arange(len(ik)), ik.shape[1]), ik.ravel())), shape=(len(ik), Yp.shape[0]))
    return (Wk @ Yp).toarray() / np.maximum(w.sum(1), 1e-12)[:, None]


def set_b_rows(P, rows):
    """candidate set (b) pairs of the formulas `rows`: (local query index, indication, label)"""
    qi = np.concatenate([np.full(int(P['Cb'][f].sum()), q) for q, f in enumerate(rows)])
    vi = np.concatenate([np.where(P['Cb'][f])[0] for f in rows])
    return qi, vi, P['Y'][rows[qi], vi]


def cv_curve(P, S, E, rows_q, Yp, ref_rows):
    """train lineage-half CV: queries of one half, neighbours from the other. -> per k the lineage-mean per-formula AUC over candidate set (b), averaged over PH2_CVREP splits"""
    fam = P['fam']
    lin_all = np.unique(fam[P['split'] == 'train'])
    qi, vi, yy = set_b_rows(P, rows_q)
    out = np.zeros((PH2_CVREP, len(PH2_K)))
    for r in range(PH2_CVREP):
        hl = np.random.default_rng(SEED0 + 7 * r).random(len(lin_all)) < 0.5
        qh, rh = hl[np.searchsorted(lin_all, fam[rows_q])], hl[np.searchsorted(lin_all, fam[ref_rows])]
        Ecv = E & (qh[:, None] != rh[None, :])
        nel = Ecv.sum(1)
        idx, v = topk_sorted(S, Ecv, max(PH2_K))
        for ki, k in enumerate(PH2_K):
            a = group_auc(knn_rate(idx, v, k, Yp)[qi, vi], qi, yy, len(rows_q))
            a[nel < PH2_MINELIG] = np.nan
            out[r, ki] = lin_mean(a, fam[rows_q])
    return out.mean(0)


def stage_ph2cv(which):
    """k on train: variant genus | family | family_gd by the largest gain of the real score over the shuffled-taxonomy score; comp_pop | comp_any (shared-herb neighbours) by the CV AUC"""
    P = ph2_inputs()
    ctx = ph2_ctx(P, ('tt',))
    tr, t0 = ctx['tr'], time.time()
    if which.startswith('comp'):
        ref = tr if which == 'comp_pop' else ctx['all']
        tt = ctx['tt'] if which == 'comp_pop' else ctx['tt_all']
        Yp = sp.csr_matrix(P['Y'][ref].astype(np.float32))
        J = tt['J'] + 1e-6 * np.random.default_rng(SEED0 + 31).random(tt['J'].shape).astype(np.float32)         # random tie-break among equal Jaccard
        c = cv_curve(P, J, tt['comp'], tr, Yp, ref)
        _save(dict(k=int(PH2_K[int(np.argmax(c))]), curve=c), f'cv_{which}.pkl')
        progress(f'PH2 train CV {which}: k = {PH2_K[int(np.argmax(c))]} ({time.time()-t0:.0f}s)')
        return
    level, ek = VARIANTS[which]
    Yp = sp.csr_matrix(P['Y'][tr].astype(np.float32))
    E = ctx['tt'][ek]

    def curve(lab):
        A = rep_matrix(P, level, lab, tr)
        return cv_curve(P, A @ A.T, E, tr, Yp, tr)
    real = curve(labels(P, level, None, 0))
    shs = [curve(labels(P, level, 7, j)) for j in range(PH2_NSEL)]
    nul = np.mean(shs, 0)
    gain = real - nul
    tab = pd.DataFrame(dict(variant=which, k=PH2_K, cv_auc_real=real, cv_auc_shuffled=nul, gain=gain, chosen_by_gain=(gain == gain.max()), chosen_by_auc=(real == real.max())))
    _save(dict(gain=int(PH2_K[int(np.argmax(gain))]), auc=int(PH2_K[int(np.argmax(real))]), tab=tab), f'cv_{which}.pkl')
    progress(f'PH2 train CV {which}: k by gain {PH2_K[int(np.argmax(gain))]}, by AUC {PH2_K[int(np.argmax(real))]} ({time.time()-t0:.0f}s)')


def ph2_profile(P, ctx, level, lab, ek, Yp, ks, cache={}):
    """per-formula AUC (candidate set (b), all indications) of the test population for each k; train formulas as reference"""
    tr, te = ctx['tr'], ctx['te']
    if 'rows' not in cache:
        cache['rows'] = set_b_rows(P, te)
    qi, vi, yy = cache['rows']
    A = rep_matrix(P, level, lab, np.concatenate([tr, te]))
    E = ctx['et'][ek]
    nel = E.sum(1)
    idx, v = topk_sorted(A[len(tr):] @ A[:len(tr)].T, E, max(ks))
    out = {}
    for k in ks:
        R = knn_rate(idx, v, k, Yp)
        ab, aa = group_auc(R[qi, vi], qi, yy, len(te)), dense_auc(R, P['Y'][te])
        ab[nel < PH2_MINELIG] = np.nan
        aa[nel < PH2_MINELIG] = np.nan
        out[k] = (ab, aa)
    return out


def ph2_ks(which):
    c = _load(f'cv_{which}.pkl')
    return sorted({c['gain'], c['auc']})


def stage_ph2null(which, seed):
    P = ph2_inputs()
    ctx = ph2_ctx(P, ('et',))
    level, ek = VARIANTS[which]
    Yp = sp.csr_matrix(P['Y'][ctx['tr']].astype(np.float32))
    ks, t0, out = ph2_ks(which), time.time(), {}
    for j in range(PH2_NSHUF):
        out[j] = ph2_profile(P, ctx, level, labels(P, level, seed, j), ek, Yp, ks)
    _save(out, f'null_{which}_{seed}.pkl')
    progress(f'PH2 {which} seed {seed}: {PH2_NSHUF} shuffles scored at k {ks} ({time.time()-t0:.0f}s)')


def test_auc(P, ctx, R, nel):
    te = ctx['te']
    qi, vi, yy = set_b_rows(P, te)
    ab, aa = group_auc(R[qi, vi], qi, yy, len(te)), dense_auc(R, P['Y'][te])
    ab[nel < PH2_MINELIG] = np.nan
    aa[nel < PH2_MINELIG] = np.nan
    return ab, aa


def stage_ph2real():
    P = ph2_inputs()
    ctx = ph2_ctx(P, ('et',))
    Yp = sp.csr_matrix(P['Y'][ctx['tr']].astype(np.float32))
    real, t0 = {}, time.time()
    for which, (level, ek) in VARIANTS.items():
        real[which] = ph2_profile(P, ctx, level, labels(P, level, None, 0), ek, Yp, list(PH2_K))
    comp = {}
    for which in ('comp_pop', 'comp_any'):
        k = _load(f'cv_{which}.pkl')['k']
        ref = ctx['tr'] if which == 'comp_pop' else ctx['all']
        et = ctx['et'] if which == 'comp_pop' else ctx['et_all']
        J = et['J'] + 1e-6 * np.random.default_rng(SEED0 + 31).random(et['J'].shape).astype(np.float32)
        idx, v = topk_sorted(J, et['comp'], k)
        comp[which] = (k, test_auc(P, ctx, knn_rate(idx, v, k, sp.csr_matrix(P['Y'][ref].astype(np.float32))), et['comp'].sum(1)))
    freq = P['Y'][ctx['all']].mean(0)
    fr = test_auc(P, ctx, np.tile(freq, (len(ctx['te']), 1)), np.full(len(ctx['te']), 10 ** 6))
    nel = {w: int(ctx['et'][ek].sum(1).min()) for w, (_, ek) in VARIANTS.items()}
    med = {w: float(np.median(ctx['et'][ek].sum(1))) for w, (_, ek) in VARIANTS.items()}
    _save(dict(real=real, comp=comp, freq=fr, te=ctx['te'], nel_min=nel, nel_med=med), 'real.pkl')
    progress(f'PH2 real scores done ({time.time()-t0:.0f}s)')


def stage_ph2():
    P = ph2_inputs()
    R_ = _load('real.pkl')
    te, fam = R_['te'], P['fam'][R_['te']]
    cvs = pd.concat([_load(f'cv_{w}.pkl')['tab'] for w in VARIANTS] + [pd.DataFrame(dict(variant=w, k=PH2_K, cv_auc_real=_load(f'cv_{w}.pkl')['curve'], cv_auc_shuffled=np.nan, gain=np.nan,
                     chosen_by_gain=False, chosen_by_auc=(np.array(PH2_K) == _load(f'cv_{w}.pkl')['k']))) for w in ('comp_pop', 'comp_any')])
    cvs.to_csv(f'{OUT}/ph2_cv_config.tsv', sep='\t', index=False)
    chosen = {w: dict(gain=_load(f'cv_{w}.pkl')['gain'], auc=_load(f'cv_{w}.pkl')['auc']) for w in VARIANTS}
    null = {(w, sd): _load(f'null_{w}_{sd}.pkl') for w in VARIANTS for sd in SEEDS}
    rows, spread, cov, grid = [], [], [], []
    for ci_, cand in enumerate(('b', 'all')):
        prim = np.ones(len(te), bool)
        for w in ('genus', 'family'):
            for k in chosen[w].values():
                prim &= np.isfinite(R_['real'][w][k][ci_])
        for w in ('comp_pop', 'comp_any'):
            prim &= np.isfinite(R_['comp'][w][1][ci_])
        prim &= np.isfinite(R_['freq'][ci_])
        for w in VARIANTS:
            valid = prim & (np.ones(len(te), bool) if w != 'family_gd' else np.isfinite(R_['real'][w][chosen[w]['gain']][ci_]) & np.isfinite(R_['real'][w][chosen[w]['auc']][ci_]))
            f_ = fam[valid]
            qi, vi, yy = set_b_rows(P, te[valid])
            npos = int(yy.sum()) if cand == 'b' else int(P['Y'][te[valid]].sum())
            cov.append(dict(variant=w, cand_set=cand, test_population=len(te), scored_formulas=int(valid.sum()), lineages=len(np.unique(f_)), positives=npos,
                            eligible_neighbours_median=R_['nel_med'][w], eligible_neighbours_min=R_['nel_min'][w]))
            for k in PH2_K:
                grid.append(dict(variant=w, cand_set=cand, k=k, auc_real=lin_mean(R_['real'][w][k][ci_][valid], f_), n_formulas=int(valid.sum())))
            fz, cp, ca = R_['freq'][ci_][valid], R_['comp']['comp_pop'][1][ci_][valid], R_['comp']['comp_any'][1][ci_][valid]
            for cname, k in (('selected by gain', chosen[w]['gain']), ('selected by AUC', chosen[w]['auc'])):
                r_ = R_['real'][w][k][ci_][valid]
                nul = {sd: np.mean([null[(w, sd)][j][k][ci_][valid] for j in range(PH2_NSHUF)], 0) for sd in SEEDS}
                meta = dict(variant=w, variant_name=VNAME[w], config=cname, k=k, cand_set=cand, n_formulas=int(valid.sum()), n_pos=npos)
                items = [('AUC real', [r_], 'level'), ('AUC real - 0.5', [r_ - .5], 'ref'), ('AUC shuffled taxonomy (mean of the shuffles)', [nul[sd] for sd in SEEDS], 'level'),
                         ('AUC real - AUC shuffled taxonomy', [r_ - nul[sd] for sd in SEEDS], 'claim'),
                         ('AUC frequency baseline', [fz], 'level'), ('AUC real - frequency', [r_ - fz], 'ref'),
                         ('AUC compositional neighbours (reference: PH2 population)', [cp], 'level'), ('AUC compositional neighbours (reference: any train formula)', [ca], 'level'),
                         ('compositional neighbours - frequency', [cp - fz], 'ref'), ('compositional neighbours (any) - frequency', [ca - fz], 'ref'), ('AUC real - compositional neighbours', [r_ - cp], 'ref')]
                for mname, vs, kind in items:
                    c = contrast_p(vs, f_, SEED0 + 7)
                    if kind == 'level':
                        c['claim'] = 'level, not tested'
                    rows.append(dict(**meta, measure=mname, **c))
                if cname == 'selected by gain':
                    for sd in SEEDS:
                        for j in range(PH2_NSHUF):
                            spread.append(dict(variant=w, cand_set=cand, seed=sd, shuffle=j, real_minus_shuffled=lin_mean(r_ - null[(w, sd)][j][k][ci_][valid], f_)))
    pd.DataFrame(rows).to_csv(f'{OUT}/ph2_auc.tsv', sep='\t', index=False)
    pd.DataFrame(spread).to_csv(f'{OUT}/ph2_null_spread.tsv', sep='\t', index=False)
    pd.DataFrame(cov).to_csv(f'{OUT}/ph2_coverage.tsv', sep='\t', index=False)
    pd.DataFrame(grid).to_csv(f'{OUT}/ph2_grid.tsv', sep='\t', index=False)
    progress(f'PH2 done: {len(rows)} rows (ph2_auc.tsv, ph2_null_spread.tsv, ph2_coverage.tsv, ph2_grid.tsv)')


# ====================================================================== selftest
def stage_selftest():
    lines = []

    def say(m):
        lines.append(m)
        log('selftest', m)
    # parsing
    assert parse_sci('Citrus unshiu Markovich')[:2] == ('Citrus', 'Citrus unshiu')
    assert parse_sci('Zanthoxylum bungeanum Maxim. (= Zanthoxylum coreanum Nakai)') == ('Zanthoxylum', 'Zanthoxylum bungeanum', 1, 1)
    assert parse_sci('Oryza sativa, Hordeum vulgare, Sorghum vulgare')[3] == 3 and parse_sci('Pinus spp.')[:2] == ('Pinus', '') and parse_sci('Cinnabar')[0] == ''
    assert latin_families('꿀풀과(脣形科 : Labiatae/Lamiaceae)') == ['lamiaceae'] and latin_families('산형과(傘形科: Apiaceae/Umbelliferae)') == ['apiaceae'] and latin_families('곰과(態科: Ursidae)') == []
    say('taxonomy parsing: binomial, synonym in parentheses dropped, mixed origin, bare genus, ICN alternative family names, animal family')
    # PH1 aggregation equals the brute-force pair means under a label shuffle
    rng = np.random.default_rng(1)
    n, nu, G, F = 60, 25, 10, 4
    su = np.concatenate([np.arange(nu), rng.integers(0, nu, n - nu)])
    ug = np.concatenate([np.arange(G), rng.integers(0, G, nu - G)])
    gf = np.concatenate([np.arange(F), rng.integers(0, F, G - F)])
    gi = ug[su]
    J = rng.random((n, n)).astype(np.float32)
    J = (J + J.T) / 2
    A = ph1_agg(J, su, gi, ug)
    gl, fl = rng.permutation(ug), rng.permutation(gf)
    hg_, hf_ = gl[su], fl[gi]
    I = np.eye(n, dtype=bool)
    brute = [J[(hg_[:, None] == hg_[None, :]) & (su[:, None] != su[None, :])].mean(), J[(hf_[:, None] == hf_[None, :]) & (gi[:, None] != gi[None, :])].mean(), J[(hf_[:, None] != hf_[None, :])].mean()]
    got = [m_genus(A, gl)[0], m_family(A, fl)[0], m_family(A, fl)[2]]
    assert np.allclose(brute, got, atol=1e-6), (brute, got)
    assert abs(A['s_su'].sum() / A['n_su'].sum() - J[(su[:, None] == su[None, :]) & ~I].mean()) < 1e-6
    say('PH1 unit/genus aggregation reproduces the herb-pair means (same plant, same genus, same family, different family) under a label shuffle')
    # PH1 pair mask (sensitivity i): masked aggregation equals the brute-force means
    W = J < 0.7
    A3 = ph1_agg(J, su, gi, ug, W)
    brute = [J[(hg_[:, None] == hg_[None, :]) & (su[:, None] != su[None, :]) & W].mean(), J[(hf_[:, None] == hf_[None, :]) & (gi[:, None] != gi[None, :]) & W].mean(), J[(hf_[:, None] != hf_[None, :]) & W].mean()]
    got = [m_genus(A3, gl)[0], m_family(A3, fl)[0], m_family(A3, fl)[2]]
    assert np.allclose(brute, got, atol=1e-6), (brute, got)
    say('PH1 aggregation with a pair mask (pairs with J >= threshold left out) reproduces the brute-force means over the remaining pairs')
    # drug units (duplicate correction)
    P1 = ph1_prep()
    h1, MI1 = P1['h'], P1['MI']
    idx1 = np.where(P1['plant'] & (P1['nI'] >= PH1_MIN_IND))[0]
    U = ph1_units(h1, MI1, idx1)
    gen1 = pd.Series(h1.genus.values[idx1])
    assert gen1.groupby(U['unit']).nunique().max() == 1 and pd.Series(U['genus']).groupby(U['spg']).nunique().max() == 1
    assert pd.Series(U['unit']).groupby(pd.Series(h1.genus.values[idx1]) + '|' + pd.Series(U['key'])).nunique().max() == 1
    assert pd.Series(U['spg'][U['unit']]).groupby(h1.binomial.values[idx1]).nunique().max() == 1
    say(f'drug units: no unit and no species group spans two genera; all herb entries of one genus with the same drug name lie in one unit; a binomial lies in one species group ({U["n2"]} units from {len(idx1)} herb entries)')
    mem = pd.Series(np.arange(len(idx1))).groupby(U['unit']).apply(list)
    Mu, seen = U['MIu'], set()
    for u in range(U['n2']):
        un = set()
        for i in mem[u]:
            un |= set(MI1[idx1[i]].indices)
        assert set(Mu.indices[Mu.indptr[u]:Mu.indptr[u + 1]]) == un
        k_ = (U['genus'][u], frozenset(un))
        assert k_ not in seen
        seen.add(k_)
    say('drug units: each unit has one monograph set (the union of its members\' sets, recomputed by brute force) and no two units of one genus have the same set')
    su_, gi_, fi_, ug_, gf_ = ph1_labels_arr(U['spg'], U['genus'], U['family'])
    rng2 = np.random.default_rng(3)
    for _ in range(5):
        a_, b_ = ph1_shuffle(ug_, gf_, rng2)
        assert sorted(np.bincount(a_)) == sorted(np.bincount(ug_)) and sorted(np.bincount(b_)) == sorted(np.bincount(gf_)) and (a_ != ug_).any() and (b_ != gf_).any()
        assert pd.Series(a_[su_]).groupby(su_).nunique().max() == 1
    say('drug units: the PH1 permutation keeps the number of species groups per genus and of genera per family, moves a species group as a whole (5 shuffles checked)')
    # shuffles preserve group sizes and never split a unit or a genus
    P = ph2_inputs()
    for lvl in ('genus', 'family'):
        for j in range(3):
            u2, g2 = labels(P, lvl, 5, j)
            assert sorted(np.bincount(u2)) == sorted(np.bincount(P['ug'])) and sorted(np.bincount(g2)) == sorted(np.bincount(P['gf']))
            assert (u2 != P['ug']).any() if lvl == 'genus' else (g2 != P['gf']).any()
            lab_h = u2[P['hu'][P['hs']]]                                              # herb -> shuffled genus: herbs of one species share it
            for u in np.unique(P['hu'][P['hs']])[:200]:
                assert len(set(lab_h[P['hu'][P['hs']] == u])) == 1
    sizes_ok = (np.bincount(labels(P, 'genus', 5, 0)[0]).max() == np.bincount(P['ug']).max())
    say(f'taxonomy shuffles keep the genus sizes (species per genus) and family sizes (genera per family), never split a species or a genus (checked 3 shuffles each, max genus {sizes_ok})')
    # neighbours share no herb, no lineage (and no genus for the sensitivity); score independent of the formula's own labels
    ctx = ph2_ctx(P, ('et',))
    tr, te = ctx['tr'], ctx['te']
    A_ = rep_matrix(P, 'family', labels(P, 'family', None, 0), np.concatenate([tr, te]))
    S = A_[len(tr):] @ A_[:len(tr)].T
    for ek in ('herb', 'gd'):
        idx, v = topk_sorted(S[:200], ctx['et'][ek][:200], 50)
        for q in range(200):
            nb = tr[idx[q][np.isfinite(v[q])]]
            assert len(nb) > 0
            assert (P['Mh'][te[q]] @ P['Mh'][nb].T).sum() == 0 and (P['fam'][nb] != P['fam'][te[q]]).all()
            if ek == 'gd':
                assert (P['Gf'][te[q]] @ P['Gf'][nb].T).sum() == 0
    say('neighbours of 200 test formulas (top 50, herb-disjoint and genus-disjoint masks) share no herb and no lineage with the query (and no genus for the sensitivity)')
    Q = tr[:2000][::100]
    E = elig(P, Q, tr)['herb']
    assert not E[np.arange(len(Q)), np.searchsorted(tr, Q)].any()
    A2 = rep_matrix(P, 'genus', labels(P, 'genus', None, 0), tr)
    idx, v = topk_sorted(A2[np.searchsorted(tr, Q)] @ A2.T, E, 100)
    Yp = sp.csr_matrix(P['Y'][tr].astype(np.float32))
    base = knn_rate(idx, v, 50, Yp)
    for q in range(len(Q)):
        Y2 = P['Y'][tr].copy()
        Y2[np.searchsorted(tr, Q[q])] = np.random.default_rng(q).random(Y2.shape[1]) < 0.3
        assert np.allclose(knn_rate(idx[q:q + 1], v[q:q + 1], 50, sp.csr_matrix(Y2.astype(np.float32)))[0], base[q])
    say(f'the score of {len(Q)} train formulas does not change when their own labels are randomised (a formula is never its own neighbour)')
    # AUC helper against brute force
    sc, y = rng.random(40), rng.random(40) < 0.4
    brute = np.mean([(a > b) + 0.5 * (a == b) for a in sc[y] for b in sc[~y]])
    assert abs(group_auc(sc, np.zeros(40, int), y, 1)[0] - brute) < 1e-9 and abs(dense_auc(sc[None, :], y[None, :])[0] - brute) < 1e-9
    assert np.allclose(holm(np.array([0.01, 0.04, 0.03, 0.5])), [0.04, 0.09, 0.09, 0.5])
    say('per-formula AUC (grouped and dense) equals the brute-force pair count; Holm adjustment on a known example')
    open(f'{OUT}/selftest.txt', 'w').write('\n'.join(lines) + f'\n{len(lines)}/{len(lines)} checks passed\n')
    progress(f'selftest {len(lines)}/{len(lines)}')


# ====================================================================== report: summary.md and README section 12 (every number from the TSVs; the declarations are fixed text)
B_, E_ = '<!-- phylo:begin -->', '<!-- phylo:end -->'


def declarations(reading=''):
    return f"""## 12. 계통 신호: 근연 약재의 적응증 (코드 `phylo_tests.py`, 작업 `phylo_run.sh`, 결과 `results/phylo/`; added after the molecular nulls (round 1))

### 12.0 이유

약재 표적 예측을 쓴 분자 시험은 모두 영가설이었다. 상호작용망 근접성(B1, B2, T1~T4)은 약재 고유 신호가 없었고, 약재 표적 유사도와 적응증 유사도의 연관(M3)도 없었다(순열 p 약 0.2). 문헌 분석의 주된 발견은 약재를 공유하는 처방 사이의 적응증 전이이다. 그래서 KTKP 자료로 답할 수 있는 다른 생물학 질문을 던진다. 기록된 약용이 식물 계통에 구조화되어 있는가. 민족식물학에서는 근연 식물이 생합성 경로와 이차대사산물을 공유하고, 약용 용도가 여러 문화에서 식물 계통수 위에 몰려 있다고 알려져 있다(Saslis-Lagoudakis 등, PNAS 2012; `manuscript/references.bib`의 `saslis2012`와 대조해 확인했다).

계통 보존이 관찰되면 두 가지가 따른다. (a) 전통의 지식이 임의가 아니라 유전하는 식물 화학과 일관된다. M3이 영가설이었으므로 예측 표적으로는 화학 연결을 보일 수 없고, 따라서 이 결과는 증명이 아니라 일관성이다. (b) 적응증 지식이 식물 근연종을 통해 전이될 수 있다. 희소 종의 대체와 계통을 이용한 생물탐사에 쓸모가 있다. 관찰되지 않으면 기록된 약용은 식물 계통이 아니라 약재 정체성과 문헌 전통이 조직한다.
{reading}
### 12.1 분류 (외부 접속과 LLM 없음; 선언)

- **기원 학명.** `herb.tsv`의 `scinNm`에서 괄호 안 이명과 저자 표기를 지우고 처음 나오는 이항명을 그 약재의 기원 종으로 한다. 약재 이름 `Citri Unshius Pericarpium` 같은 약전 라틴명은 쓰지 않는다. **속**은 이항명의 첫 낱말이다. `scinNm`이 둘 이상의 속을 나열하면(혼합 기원) 속을 정하지 않고 뺀다. 종 이하 등급(변종 등)은 이항명으로 묶는다. 이항명이 없고 속만 있으면(`Pinus spp.`) 속은 가지나 종 단위는 없다.
- **과.** 같은 약재 기록 `famNm`의 라틴어 `-aceae` 이름이다(`Labiatae` 등 ICN 보존 대체명은 `Lamiaceae` 등으로 같은 과). 기록에 없으면 KTKP의 같은 속 다른 약재 기록, 그것도 없으면 WCVP 2026-01의 속 → 과 표를 쓴다. 과를 추측하지 않는다. 속 하나는 과 하나에만 속하게 하여, 한 속의 KTKP 기록이 두 과로 갈리면 다수 기록의 과(동수면 WCVP)로 모은다(`genus_family_conflicts.tsv`). 민감도: 모든 속의 과를 WCVP 표(현행 분류)로 바꾼다.
- **포괄.** 광물과 동물 산물은 뺀다(동물은 `-idae` 등 동물 과 이름, 광물은 학명이 식물 이항명이 아님). 포괄은 `taxonomy_coverage.tsv`와 12.6절에 쓴다.
- **같은 식물 묶음.** 같은 이항명을 갖는 서로 다른 약재(부위 또는 포제가 다름. 예: 생지황과 숙지황)는 따로 쌍 범주를 이룬다. 1차 주장에서 뺀다.

### 12.2 PH1: 약재 수준 (선언, test와 무관한 monograph 자료만 쓴다)

- **약재 집합.** 식물·균류 약재 중 이항명, 속, 과가 모두 있고 monograph 질병 코드(정확 일치, M3 1차와 같은 사상) 3개 이상인 약재.
- **쌍 범주 4개.** 같은 식물(부위·포제 다름) / 같은 속·다른 종 / 같은 과·다른 속 / 다른 과.
- **통계량.** 범주별 약재 쌍의 monograph 적응증 Jaccard 평균. 영분포는 분류 라벨 순열 {len(SEEDS) * PH1_NPERM}회({len(SEEDS)} 시드 × {PH1_NPERM}회)이다. 속 라벨을 종 단위 사이에서 섞고(속마다 든 종 수 보존, 같은 종의 약재는 함께 이동), 과 라벨을 속 사이에서 섞는다(과마다 든 속 수 보존). 초과 = 관측 평균 − 순열 평균. p는 양측 순열 p, 즉 (1 + #{{|순열 − 순열 평균| ≥ |초과|}}) / (1 + 순열 수). CI는 속 복원추출 부트스트랩 {PH1_BOOT}회(같은 속 안의 쌍은 복제수 m_g, 서로 다른 속의 쌍은 m_a·m_b를 가중)이다.
- **주장 PH1a:** 같은 속·다른 종의 초과 > 0. **주장 PH1b:** 같은 과·다른 속의 초과 > 0.
- **기술용(주장 아님):** 같은 식물 범주의 평균과 CI, 다른 과 범주의 초과, IPC 주군(A61P) 수준 Jaccard, 처방에서 얻은 train `herb_rate` 프로필(5개 이상의 train 처방에 든 약재)의 코사인 유사도, WCVP 과를 쓴 민감도.

**PH1 교정: 중복 약재 항목 (added after the PH1 results (duplicate multi-origin entries); 교정 결과를 계산하기 전에 선언)**

KTKP는 하나의 약을 기원 종마다 별개 항목으로 싣는 경우가 많고(예: 갈근(葛根)B는 Pueraria lobata, 갈근(葛根)C는 Pueraria thomsonii. 감수(甘遂)A/B. 갈모위령선과 위령선A/D) 이들의 monograph는 대개 같다. 위 12.2의 PH1은 이런 쌍을 독립된 약재 쌍으로 세었으므로 같은 속·다른 종 범주가 부풀려졌을 수 있다(PH1 결과를 본 뒤 발견). 이 문제는 monograph 자료의 구조에서 생기며 처방 조성과는 거의 무관하다(처방에서 다수 코드 약명의 비주 코드가 쓰인 횟수를 12.7절에 보고한다). PH2와 처방 수준 분석은 바꾸지 않는다. 아래 교정을 결과를 계산하기 전에 선언한다.

- **약 단위.** 약재 집합은 12.2와 같다(monograph 질병 코드 3개 이상인 식물·균류 약재). 이 집합 안에서 (1) 같은 속에 속하고 한자 약명이 같은 약재를 한 단위로 묶는다(약명 끝의 변이 문자 A, B, C 등을 지운 이름이 같음. 한자 약명이 같아도 속이 다르면 서로 다른 식물이므로 묶지 않는다). 단위의 적응증 집합은 구성원 집합의 합집합이다(구성원 집합이 서로 다른 단위의 수를 보고한다). (2) 그 뒤 같은 속 안에서 적응증 집합이 완전히 같은 단위를 하나로 묶는다(다른 이름으로 같은 monograph가 실린 항목). 단위는 두 속에 걸치지 않는다.
- **종 묶음.** 한 단위가 여러 이항명을 가질 수 있으므로 같은 이항명을 공유하는 단위를 이어 한 종 묶음으로 한다(연결 성분). "같은 식물(부위·포제 다름)"은 같은 종 묶음의 서로 다른 단위 쌍이고 "같은 속·다른 종"은 같은 속의 서로 다른 종 묶음에 속한 단위 쌍이다.
- **재계산.** PH1a와 PH1b를 이 단위에서 같은 통계량(단위 쌍의 Jaccard 평균), 같은 순열 영가설과 같은 CI로 다시 계산한다. 순열은 {len(SEEDS) * PH1_NPERM}회({len(SEEDS)} 시드 × {PH1_NPERM}회)이고, 속 라벨을 종 묶음 사이에서(속마다 든 종 묶음 수 보존, 같은 종 묶음의 단위는 함께 이동), 과 라벨을 속 사이에서(과마다 든 속 수 보존) 섞는다. CI는 속 복원추출 부트스트랩 {PH1_BOOT}회이다. 교정한 PH1a, PH1b가 주장 행이다. 원래 약재 항목 단위의 행은 같은 표(`ph1_herb.tsv`)에 "중복 항목으로 부풀려짐"이라는 표지를 달아 남기고 주장에서 뺀다.
- **민감도(주장 아님).** (i) 교정한 단위에서 Jaccard가 {PH1_JDUP} 이상인 쌍을 평균과 순열 영분포 모두에서 추가로 뺀다(뺄 쌍은 단위의 적응증 집합으로 정해지며 섞기와 무관하다). (ii) 적어도 한 train 처방에 쓰인 약재만으로 단위를 만든다.
- **기술용(주장 아님).** IPC 주군 수준과 WCVP 과 수준의 교정판. `herb_rate` 코사인은 5개 이상의 train 처방에 든 약재만 쓰므로 단위 묶기를 적용하지 않고 원래 행을 남기며 그 집합 안의 같은 속·같은 약명 약재 쌍 수를 보고한다. 약재 항목 쌍과 단위 쌍에서 같은 속·다른 종, 같은 과·다른 속, 다른 과 범주의 J = 1, J ≥ {PH1_JDUP} 쌍 비율과 이들을 뺀 평균 J(`ph1_dup_diag.tsv`). monograph 책별 분해(기술용)도 단위 쌍으로 다시 계산한다.
- **판정.** 4개 주장의 Holm은 교정한 PH1a, PH1b와 바뀌지 않은 PH2a, PH2b에 건다. 판정 규칙은 12.4와 같다.

### 12.3 PH2: 처방 수준, 근연 약재를 통한 적응증 전이 (선언; M1의 틀에서 표적 대신 분류를 쓴다)

- **표현.** 처방 하나 = 속별 약재 수 벡터(PH2a) 또는 과별 약재 수 벡터(PH2b). 처방 조건: 분류가 정해진 약재가 2개 이상이고 처방 약재의 {int(PH2_FRAC * 100)}% 이상이 정해짐(대상 처방).
- **이웃.** 처방 f의 이웃 = 대상 train 처방 g 중 (i) f와 약재를 하나도 공유하지 않고(KTKP 약재 전부 기준), (ii) 다른 계통. 코사인 상위 k개. 이웃이 {PH2_MINELIG}개 미만인 처방은 채점하지 않는다. 점수(f, e) = 상위 k 이웃에서 적응증 e의 코사인 가중 비율. 민감도 하나를 더한다: 과 수준에서 속도 공유하지 않는 이웃(과 효과가 속 효과가 아닌지 가림).
- **k 선택(train 전용).** k ∈ {{{', '.join(map(str, PH2_K))}}}, train 계통을 반으로 나눈 CV {PH2_CVREP}회. 기준은 후보 집합 (b)의 처방별 AUC 계통 평균에서 "실제 점수 − 분류를 섞은 점수"(섞기 {PH2_NSEL}개, 선택 전용 시드)가 가장 큰 k이다. CV AUC가 가장 큰 k는 보조로 함께 채점한다.
- **영가설.** PH1과 같은 분류 섞기(PH2a는 속 라벨을 종 사이에서, PH2b는 과 라벨을 속 사이에서)를 같은 파이프라인에 넣는다. 섞기 {PH2_NSHUF}개 × 시드 {len(SEEDS)}개, 선택된 k에서 채점한다. 대상 처방, 이웃 자격(약재 비공유, 다른 계통)과 라벨은 섞기에서 바뀌지 않는다.
- **평가.** test 대상 처방의 처방별 AUC. 후보 집합 (b)(처방 자신의 약재 단일 적응증이 닿는 적응증, 3단계 (b))와 전체 적응증, 계통 부트스트랩. 통계량 = 실제 AUC − 섞기 평균 AUC.
- **주장 PH2a(속), PH2b(과):** 후보 집합 (b)에서 실제 − 섞기 > 0. 전체 적응증은 보조.
- **함께 보고:** AUC − 0.5, 빈도(train 처방의 적응증 비율) 기준선, 조성 이웃(약재 Jaccard 상위 k, 약재를 공유하는 다른 계통 train 처방; k는 train CV에서 AUC로 선택; 이웃 풀은 PH2 대상 train 처방과 모든 train 처방 둘)과의 비교, k 격자 전체의 실제 AUC.

### 12.4 다중성과 판정 (선언)

주장 4개(PH1a, PH1b, PH2a, PH2b)에 Holm을 건다. PH1a, PH1b는 12.2의 교정한 약 단위 행이다(양측 p: PH1은 순열 p, PH2는 계통 부트스트랩 p). 나머지는 보조이며 보정하지 않는다. 주장이 지지된다는 것은 효과가 양수이고, CI가 0을 빼고, 부호가 모든 시드에서 같고, Holm 보정 p가 0.05 미만임을 말한다. 판정 규칙을 결과를 본 뒤 바꾸지 않았다.

### 12.5 구현

`phylo_tests.py`의 `inputs tax ph1 ph1book ph2cv ph2null ph2real ph2 report selftest readme` 단계(`readme`는 `section12.md`를 `results/README.md`의 표지 사이에 넣는다). 분류표는 `herb_taxonomy.tsv`, 속-과 충돌은 `genus_family_conflicts.tsv`. M1의 이웃 도구(`bio_network.py`의 `mol_*`)를 읽기 전용으로 복사했다. 점검(`selftest.txt`): 분류 섞기가 집단 크기를 보존하고 종·속을 쪼개지 않음, 단위가 두 속에 걸치지 않음, 단위마다 적응증 집합이 하나(구성원 집합의 합집합이고 같은 속의 두 단위가 같은 집합을 갖지 않음), 쌍 마스크를 쓴 집계가 쌍 단위 계산과 같음, 이웃이 약재와 계통을 공유하지 않음, 점수가 처방 자신의 라벨에 의존하지 않음, 집계한 PH1 평균이 쌍 단위 계산과 같음, AUC 보조 함수.
"""


def _f(x, n=4, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return '-'
    return f'{x:+.{n}f}' if sign else f'{x:.{n}f}'


def _p(x):
    return '-' if x is None or not np.isfinite(x) else (f'{x:.4f}' if x >= 0.0001 else '<0.0001')


def ph1_table(d, with_claim):
    out = ['| 범주 | 쌍 | 평균 J | 순열 평균 | 초과 [95% CI] | p | 시드 부호 일치 | CI·시드 규칙 |', '|---|---|---|---|---|---|---|---|']
    for r in d.itertuples():
        if r.category == CATS[0]:
            out.append(f'| {KO[r.category]} | {r.n_pairs} | {_f(r.mean_J)} [{_f(r.mean_J_lo)}, {_f(r.mean_J_hi)}] | - | - | - | - | 기술 |')
        else:
            cid = f' **{r.claim_id}**' if with_claim and isinstance(r.claim_id, str) and r.claim_id else ''
            out.append(f'| {KO[r.category]}{cid} | {r.n_pairs} | {_f(r.mean_J)} | {_f(r.null_mean)} | {_f(r.excess, 4, True)} [{_f(r.lo, 4, True)}, {_f(r.hi, 4, True)}] | {_p(r.p_two_sided)} | {r.n_seeds_same_sign}/{len(SEEDS)} | {r.claim} |')
    return out


def holm_table():
    p1 = pd.read_csv(f'{OUT}/ph1_herb.tsv', sep='\t').fillna({'claim_id': ''})
    p2 = pd.read_csv(f'{OUT}/ph2_auc.tsv', sep='\t')
    rows = []
    for cid, desc in (('PH1a', '같은 속, 다른 종: monograph 적응증 Jaccard 초과'), ('PH1b', '같은 과, 다른 속: monograph 적응증 Jaccard 초과')):
        r = p1[(p1.claim_id == cid) & p1.measure.str.contains('primary')].iloc[0]
        rows.append(dict(claim=cid, description=desc, effect=r.excess, lo=r.lo, hi=r.hi, p=r.p_two_sided, seeds_same_sign=int(r.n_seeds_same_sign), n_seeds=len(SEEDS), rule_claim=r.claim))
    for cid, w, desc in (('PH2a', 'genus', '속 이웃: 후보 (b) AUC, 실제 - 섞은 분류'), ('PH2b', 'family', '과 이웃: 후보 (b) AUC, 실제 - 섞은 분류')):
        r = p2[(p2.variant == w) & (p2.cand_set == 'b') & (p2.config == 'selected by gain') & (p2.measure == 'AUC real - AUC shuffled taxonomy')].iloc[0]
        rows.append(dict(claim=cid, description=desc, effect=r.value, lo=r.lo, hi=r.hi, p=r.p, seeds_same_sign=int(r.n_seeds_same_sign), n_seeds=len(SEEDS), rule_claim=r.claim))
    d = pd.DataFrame(rows)
    d['holm_p'] = holm(d.p.values)
    d['supported'] = (d.effect > 0) & (d.rule_claim == 'supported') & (d.holm_p < 0.05)
    d.to_csv(f'{OUT}/holm_claims.tsv', sep='\t', index=False)
    return d


def _ci(r):
    return f'{_f(r.excess, 4, True)} [{_f(r.lo, 4, True)}, {_f(r.hi, 4, True)}]'


def _cl(p1, v, c):
    return p1[p1.variant.str.startswith(v) & p1.measure.str.contains('primary', regex=False) & (p1.category == c)].iloc[0]


def ph1_verdict(H):
    sup = {r.claim: r.supported for r in H.itertuples()}
    if sup['PH1a'] and sup['PH1b']:
        return '두 주장이 모두 지지된다: 중복 항목을 묶은 뒤에도 같은 속과 같은 과의 약재가 무작위 짝보다 더 비슷한 적응증을 갖는다'
    if sup['PH1a']:
        return 'PH1a만 지지된다: 같은 속에서는 무작위 짝보다 더 비슷한 적응증을 갖지만 같은 과(다른 속) 수준에서는 그렇지 않다'
    if sup['PH1b']:
        return 'PH1b만 지지된다: 같은 과(다른 속) 수준에서는 무작위 짝보다 더 비슷하지만 같은 속 수준에서는 그렇지 않다'
    return '두 주장 모두 지지되지 않는다: 중복 항목을 묶으면 같은 속이나 같은 과의 약재가 무작위 짝보다 더 비슷한 적응증을 갖는다는 증거가 없다'


def ph1_reading(p1, H, bk):
    hh = H.set_index('claim')
    og, of_ = _cl(p1, 'original', CATS[1]), _cl(p1, 'original', CATS[2])
    g1, f1 = _cl(p1, 'primary', CATS[1]), _cl(p1, 'primary', CATS[2])
    dg = pd.read_csv(f'{OUT}/ph1_dup_diag.tsv', sep='\t').set_index(['unit_def', 'category'])
    d0 = dg.loc[(UD0, CATS[1])]
    t = (f'약재 항목 단위로 센 원래 PH1 초과(같은 속·다른 종 {_ci(og)}, 같은 과·다른 속 {_ci(of_)})는 같은 약의 기원 종별 중복 항목을 독립 쌍으로 센 값이어서 주장에서 뺐다'
         f'(같은 속·다른 종 쌍의 J = 1 비율 {_f(d0.frac_J_eq_1)}, J ≥ {PH1_JDUP} 비율 {_f(d0.frac_J_ge_0_8)}, 이 쌍을 뺀 평균 J {_f(d0.mean_J_without_J_ge_0_8)}). '
         f'중복을 묶은 약 단위에서 PH1a(같은 속·다른 종; 평균 J {_f(g1.mean_J)}, 순열 평균 {_f(g1.null_mean)})는 {_ci(g1)}, Holm p {_p(hh.loc["PH1a"].holm_p)}이고 PH1b(같은 과·다른 속; 평균 J {_f(f1.mean_J)}, 순열 평균 {_f(f1.null_mean)})는 {_ci(f1)}, Holm p {_p(hh.loc["PH1b"].holm_p)}이다. {ph1_verdict(H)}. ')
    sg, sf, tg, tf = _cl(p1, 'sensitivity (i):', CATS[1]), _cl(p1, 'sensitivity (i):', CATS[2]), _cl(p1, 'sensitivity (ii)', CATS[1]), _cl(p1, 'sensitivity (ii)', CATS[2])
    t += (f'민감도(주장 아님, 보정하지 않음): J ≥ {PH1_JDUP}인 쌍을 추가로 빼면 PH1a {_ci(sg)}(p {_p(sg.p_two_sided)}), PH1b {_ci(sf)}(p {_p(sf.p_two_sided)}). '
          f'적어도 한 train 처방에 쓰인 약재만으로 단위를 만들면 PH1a {_ci(tg)}(p {_p(tg.p_two_sided)}), PH1b {_ci(tf)}(p {_p(tf.p_two_sided)}). ')
    if bk is not None:
        b_ = bk.set_index(['category', 'monograph_book'])
        sb, db, dd = b_.loc[(CATS[1], 'same monograph book')].mean_J, b_.loc[(CATS[1], 'different monograph book')].mean_J, b_.loc[(CATS[3], 'different monograph book')].mean_J
        t += (f'같은 속 단위 쌍을 monograph의 출처 책으로 나누면 공통의 책이 있는 쌍 {_f(sb)}, 공통의 책이 없는 쌍 {_f(db)}이고 다른 과 쌍 중 공통의 책이 없는 쌍은 {_f(dd)}이다(기술값, 검정하지 않음). '
              + ('공통의 책에서 함께 서술된 쌍이 책이 다른 쌍보다 더 비슷하므로 문헌 전통이 일부를 설명할 수 있다. ' if sb > db else '공통의 책에서 함께 서술된 쌍이 책이 다른 쌍보다 더 비슷하지는 않아 같은 책 서술이 속 수준 유사도를 만든다는 증거는 없다. ')
              + ('책이 다른 쌍도 다른 과 쌍보다 높다.' if db > dd else '책이 다른 쌍은 다른 과 쌍보다 높지 않다.'))
    t += ' 약재 표적 예측으로는 화학 연결을 보일 수 없었으므로(M3 영가설) 지지되는 PH1 주장이 있더라도 증명이 아니라 계통과의 일관성이다.'
    return t


def ph1_reading_short(p1, H):
    """one paragraph for 12.0, written after scoring"""
    hh = H.set_index('claim')
    g1, f1 = _cl(p1, 'primary', CATS[1]), _cl(p1, 'primary', CATS[2])
    form = [c for c in ('PH2a', 'PH2b') if hh.loc[c].supported]
    us = pd.read_csv(f'{OUT}/ph1_units_summary.tsv', sep='\t').set_index('item').n
    occ = f'처방-약재 출현 {us["formula-herb occurrences (all herb codes)"]}개 중 약명에 코드가 여럿인 약의 비주 코드가 쓰인 것 {us["formula-herb occurrences of a non-dominant code of a drug name with several codes"]}개'
    return ('\n**읽기(채점 뒤 쓴 문단; 숫자는 12.7, 12.9절 표).** 약재 항목 단위의 원래 PH1 초과는 같은 약의 기원 종별 중복 항목 때문에 부풀려졌다. 중복을 묶은 약 단위에서 '
            f'PH1a는 {_ci(g1)}(Holm p {_p(hh.loc["PH1a"].holm_p)}), PH1b는 {_ci(f1)}(Holm p {_p(hh.loc["PH1b"].holm_p)})이다. {ph1_verdict(H)}. '
            + (f'처방 수준 전이(PH2a, PH2b)는 둘 다 지지되지 않는다. 처방 수준의 분석은 이 교정에 영향을 받지 않는다({occ}, 12.7절).' if not form else f'처방 수준 전이는 {", ".join(form)}만 지지된다. 처방 수준의 분석은 이 교정에 영향을 받지 않는다({occ}, 12.7절).') + '\n')


def results_md():
    cov = pd.read_csv(f'{OUT}/taxonomy_coverage.tsv', sep='\t')
    p1 = pd.read_csv(f'{OUT}/ph1_herb.tsv', sep='\t').fillna({'claim_id': ''})
    p2 = pd.read_csv(f'{OUT}/ph2_auc.tsv', sep='\t')
    pc = pd.read_csv(f'{OUT}/ph2_coverage.tsv', sep='\t')
    cv = pd.read_csv(f'{OUT}/ph2_cv_config.tsv', sep='\t')
    gr = pd.read_csv(f'{OUT}/ph2_grid.tsv', sep='\t')
    sp_ = pd.read_csv(f'{OUT}/ph2_null_spread.tsv', sep='\t')
    H = holm_table()
    out = ['### 12.6 분류 포괄', '', '| 항목 | 수 |', '|---|---|'] + [f'| {r.item} | {r.n} |' for r in cov.itertuples()] + ['']
    has_u = 'unit_def' in p1.columns
    out += ['### 12.7 PH1 결과: 약재 쌍의 적응증 유사도', '']
    if has_u:
        us = pd.read_csv(f'{OUT}/ph1_units_summary.tsv', sep='\t')
        dg = pd.read_csv(f'{OUT}/ph1_dup_diag.tsv', sep='\t')
        out += ['**약 단위(중복 항목 교정; added after the PH1 results (duplicate multi-origin entries))**', '', '| 항목 | 수 |', '|---|---|'] + [f'| {r.item} | {r.n} |' for r in us.itertuples()] + ['']
        out += [f'**중복 진단(기술용)**: 쌍 범주별로 J = 1인 쌍과 J ≥ {PH1_JDUP}인 쌍의 비율, 그리고 J ≥ {PH1_JDUP}인 쌍을 뺀 평균 J.', '', f'| 단위 | 범주 | 쌍 | J = 1 | J ≥ {PH1_JDUP} | 평균 J | J ≥ {PH1_JDUP}을 뺀 평균 J |', '|---|---|---|---|---|---|---|']
        out += [f'| {r.unit_def} | {KO[r.category]} | {r.n_pairs} | {_f(r.frac_J_eq_1)} | {_f(r.frac_J_ge_0_8)} | {_f(r.mean_J)} | {_f(r.mean_J_without_J_ge_0_8)} |' for r in dg.itertuples()] + ['']
        out += ['교정한 약 단위 행이 주장 행이다(PH1a, PH1b). 약재 항목 단위의 원래 행은 "중복 항목으로 부풀려짐"이라는 표지를 달아 남겼고 주장이 아니다.', '']
    else:
        out += ['**교정 대기**: 아래 PH1 표는 같은 약의 기원 종별 중복 항목을 독립 쌍으로 센 교정 전 값이며 주장이 아니다. 교정(12.2절의 약 단위) 결과는 계산한 뒤 이 자리에 쓴다.', '']
    for key, d in p1.groupby(['unit_def', 'variant', 'measure'] if has_u else ['measure'], sort=False):
        m = key[-1]
        head = f'**{m}**' + (f'; {d.unit_def.iloc[0]}; {d.variant.iloc[0]}' if has_u else '')
        out += [head + f' ({d.herb_set.iloc[0]}; 약재 항목 {d.n_herbs.iloc[0]}개, 쌍을 세는 항목 {d.n_items.iloc[0] if has_u else d.n_herbs.iloc[0]}개, 종 단위 {d.n_units.iloc[0]}개, 속 {d.n_genera.iloc[0]}개, 과 {d.n_families.iloc[0]}개; 순열 {int(d.n_perm.max())}회)', ''] + ph1_table(d, has_u) + ['']
    out += ['p는 약재 집합을 고정한 라벨 순열의 p이고 CI는 속 부트스트랩이어서 서로 다른 불확실성을 잰다. 쌍이 압도적으로 많은 "다른 과" 범주에서는 순열 분포가 매우 좁아 p가 작아도 CI가 0을 포함할 수 있다. 주장의 판정에는 선언한 대로 p(Holm)와 CI·시드 규칙을 함께 쓴다.', '']
    if os.path.exists(f'{OUT}/ph1_book.tsv'):
        bk = pd.read_csv(f'{OUT}/ph1_book.tsv', sep='\t')
        out += ['**진단(PH1 결과를 본 뒤 더한 기술용 분해, 주장 아님)**: 1차 ' + ('약 단위' if has_u else '약재') + ' 쌍을 두 ' + ('단위' if has_u else '약재') + '의 monograph가 ' + ('공통의 책에서 왔는지(구성원 중 하나라도 같은 책)' if has_u else '같은 책에서 왔는지')
                + '로 나눈 평균 Jaccard(관측값만).', '', '| 범주 | 같은 책: 쌍, 평균 J | 다른 책: 쌍, 평균 J |', '|---|---|---|']
        for c in CATS:
            a, b = (bk[(bk.category == c) & (bk.monograph_book == k)].iloc[0] for k in ('same monograph book', 'different monograph book'))
            out.append(f'| {KO[c]} | {int(a.n_pairs)}, {_f(a.mean_J)} | {int(b.n_pairs)}, {_f(b.mean_J)} |')
        out.append('')
    out += ['### 12.8 PH2 결과: 약재를 공유하지 않는 처방 사이의 분류 기반 전이', '',
            'k는 train CV에서 정했다(`ph2_cv_config.tsv`): ' + '; '.join(f'{VNAME[w]} k = {int(cv[(cv.variant == w) & cv.chosen_by_gain].k.iloc[0])}(CV AUC로는 {int(cv[(cv.variant == w) & cv.chosen_by_auc].k.iloc[0])})' for w in VARIANTS)
            + '; 조성 이웃 k = ' + ', '.join(f'{int(cv[(cv.variant == w) & cv.chosen_by_auc].k.iloc[0])}' for w in ('comp_pop', 'comp_any')) + '.', '']
    for cand, title in (('b', '후보 집합 (b) (주장)'), ('all', '전체 적응증 (보조)')):
        c0 = pc[pc.cand_set == cand].iloc[0]
        out += [f'**{title}**: test 대상 처방 {int(c0.test_population)}개 중 채점 {int(c0.scored_formulas)}개, 계통 {int(c0.lineages)}개, 양성 {int(c0.positives)}개.', '',
                '| 이웃 | k | AUC 실제 | AUC 섞은 분류 | 실제 − 섞은 분류 [95% CI] | p | 시드 부호 | CI·시드 규칙 | 실제 − 빈도 | 실제 − 조성 이웃 |', '|---|---|---|---|---|---|---|---|---|---|']
        for w in VARIANTS:
            d = p2[(p2.variant == w) & (p2.cand_set == cand) & (p2.config == 'selected by gain')].set_index('measure')
            g = d.loc['AUC real - AUC shuffled taxonomy']
            out.append(f'| {VNAME[w]} | {int(g.k)} | {_f(d.loc["AUC real"].value)} | {_f(d.loc["AUC shuffled taxonomy (mean of the shuffles)"].value)} | {_f(g.value, 4, True)} [{_f(g.lo, 4, True)}, {_f(g.hi, 4, True)}] | {_p(g.p)} | {int(g.n_seeds_same_sign)}/{len(SEEDS)} | {g.claim} | {_f(d.loc["AUC real - frequency"].value, 4, True)} | {_f(d.loc["AUC real - compositional neighbours"].value, 4, True)} |')
        d = p2[(p2.variant == 'genus') & (p2.cand_set == cand) & (p2.config == 'selected by gain')].set_index('measure')
        out += ['', f'기준선(PH2a와 같은 채점 처방): 빈도 AUC {_f(d.loc["AUC frequency baseline"].value)}, 조성 이웃 AUC {_f(d.loc["AUC compositional neighbours (reference: PH2 population)"].value)}(풀: PH2 대상 train 처방), {_f(d.loc["AUC compositional neighbours (reference: any train formula)"].value)}(풀: 모든 train 처방).', '']
    out += ['CV AUC로 k를 고른 설정(보조)과 섞기 사이의 퍼짐은 `ph2_auc.tsv`, `ph2_null_spread.tsv`에 있다. 섞기 20개 × 시드 3개에서 "실제 − 섞은 분류"(후보 (b), 1차 선택)의 범위: '
            + '; '.join(f'{VNAME[w]} [{_f(sp_[(sp_.variant == w) & (sp_.cand_set == "b")].real_minus_shuffled.min(), 4, True)}, {_f(sp_[(sp_.variant == w) & (sp_.cand_set == "b")].real_minus_shuffled.max(), 4, True)}]' for w in VARIANTS) + '.', '']
    out += ['CI·시드 규칙은 CI가 0을 빼고 부호가 모든 시드에서 같다는 것만 뜻한다. 선언한 주장의 판정은 Holm 보정을 거친 아래 12.9절이 정한다.', '']
    out += ['### 12.9 주장과 Holm 보정', ''] + ([] if has_u else ['**교정 대기**: PH1a, PH1b 행은 중복 항목을 포함한 교정 전 값이며 교정한 약 단위 결과로 대체된다.', '']) + ['| 주장 | 내용 | 효과 [95% CI] | p | Holm p | 시드 부호 | 판정 |', '|---|---|---|---|---|---|---|']
    for r in H.itertuples():
        out.append(f'| {r.claim} | {r.description} | {_f(r.effect, 4, True)} [{_f(r.lo, 4, True)}, {_f(r.hi, 4, True)}] | {_p(r.p)} | {_p(r.holm_p)} | {r.seeds_same_sign}/{r.n_seeds} | {"지지됨" if r.supported else "지지되지 않음"} |')
    sup = {r.claim: r.supported for r in H.itertuples()}
    out += ['', '### 12.10 해석', '']
    form = [c for c in ('PH2a', 'PH2b') if sup[c]]
    if has_u:
        out.append(ph1_reading(p1, H, bk if os.path.exists(f'{OUT}/ph1_book.tsv') else None))
    else:
        out.append('PH1(약재 수준)의 해석은 교정한 결과를 계산한 뒤 쓴다(12.7절).')
    hh = H.set_index('claim')
    gd = p2[(p2.variant == 'family_gd') & (p2.cand_set == 'b') & (p2.config == 'selected by gain') & (p2.measure == 'AUC real - AUC shuffled taxonomy')].iloc[0]
    parts = []
    for c in ('PH2a', 'PH2b'):
        r = hh.loc[c]
        parts.append(f'{c}: 효과 {_f(r.effect, 4, True)} [{_f(r.lo, 4, True)}, {_f(r.hi, 4, True)}], Holm p {_p(r.holm_p)}' + (' (CI는 0을 빼고 시드 부호가 같으나 Holm 보정 p가 선언한 기준 0.05를 넘는다)' if (r.lo > 0 and r.seeds_same_sign == r.n_seeds and r.holm_p >= 0.05) else ''))
    if len(form) == 2:
        out.append(f'약재를 공유하지 않는 처방 사이에서도 분류가 비슷하면 적응증이 전이된다(PH2a, PH2b 지지). 지식은 식물 근연종을 통해 전이될 수 있어 희소 종 대체와 계통을 이용한 생물탐사에 쓸모가 있다.')
    else:
        out.append(('처방 수준의 전이 주장(PH2a, PH2b)은 둘 다 지지되지 않았다. ' if not form else f'처방 수준의 전이 주장은 {form[0]}만 지지되었다. ') + '지지되지 않은 것: ' + '; '.join(parts[i] for i, c in enumerate(('PH2a', 'PH2b')) if c not in form)
                   + f'. 보정하지 않은 민감도(과 수준, 속도 공유하지 않는 이웃, k = {int(gd.k)}): {_f(gd.value, 4, True)} [{_f(gd.lo, 4, True)}, {_f(gd.hi, 4, True)}], p {_p(gd.p)}. 분류 이웃의 AUC는 빈도 기준선과 조성 이웃(약재를 공유하는 처방)의 AUC보다 낮다(12.8절 표의 "실제 − 빈도", "실제 − 조성 이웃").')
    out += ['', '### 12.11 한계', '',
            '- 같은 문헌(본초서)에서 근연 약재의 monograph를 함께 서술하거나 서로 옮겨 적었다면 PH1의 속·과 초과는 식물 계통이 아니라 문헌 전통일 수 있다. 이 시험은 둘을 완전히 가르지 못한다(12.7절의 책별 분해는 기술용이다).',
            '- 분류는 KTKP 기록과 WCVP 속 표에서 규칙으로 얻었다. 기록의 과 이름이 현행 분류와 다른 경우가 있어 WCVP 과 민감도를 따로 두었으며, 학명 기록이 부정확한 약재는 오분류될 수 있다.',
            '- 처방에서 얻은 `herb_rate` 프로필의 유사도는 근연 약재가 같은 처방에 함께 들어가는 데서도 생길 수 있어 기술용이다.',
            '- 약 단위 묶기는 같은 속 안에서 한자 약명이 같거나 적응증 집합이 완전히 같은 약재를 하나로 센다. 적응증이 적게 기록된 서로 다른 종이 우연히 같은 집합을 갖는 경우도 묶이므로 이 교정은 보수적이다(PH1 초과를 줄이는 방향). 단위의 적응증 집합은 구성원 집합의 합집합이어서 구성원 집합이 서로 다른 단위에서는 한 항목의 기록을 넘는다.',
            '- 이 절은 약용의 분포가 계통과 일치하는지만 본다. 인과(어떤 화학이 어떤 적응증을 낳는지)는 시험하지 않는다.',
            '- 이 절의 모든 test 값은 한 번 채점한 것이며 선언한 판정 규칙을 결과를 본 뒤 바꾸지 않았다.']
    return '\n'.join(out) + '\n'


def stage_report():
    have = all(os.path.exists(f'{OUT}/{f}') for f in ('ph1_herb.tsv', 'ph2_auc.tsv'))
    cov = pd.read_csv(f'{OUT}/taxonomy_coverage.tsv', sep='\t')
    p1_ = pd.read_csv(f'{OUT}/ph1_herb.tsv', sep='\t') if have else None
    reading = ph1_reading_short(p1_.fillna({'claim_id': ''}), holm_table()) if have and 'unit_def' in p1_.columns else ''
    body = declarations(reading) + ('\n' + results_md() if have else '\n### 12.6 분류 포괄\n\n| 항목 | 수 |\n|---|---|\n' + '\n'.join(f'| {r.item} | {r.n} |' for r in cov.itertuples()) + '\n\n결과(12.7절 이후)는 채점 뒤 이 자리에 쓴다.\n')
    open(f'{OUT}/section12.md', 'w').write(body)
    if have:
        open(f'{OUT}/summary.md', 'w').write('# 계통 신호: 근연 약재의 적응증 (요약; 자세한 선언은 README 12절)\n\n' + results_md().replace('### ', '## '))
    progress(f'report written (section12.md{", summary.md" if have else ", declarations only"})')


def stage_readme():
    """put section12.md between the phylo markers of results/README.md (the shared README: only this section changes)"""
    rd = f'{HERE}/results/README.md'
    t = open(rd).read()
    a, b = t.index(B_), t.index(E_)
    open(rd, 'w').write(t[:a] + B_ + '\n' + open(f'{OUT}/section12.md').read() + t[b:])
    progress('README section 12 updated from section12.md')


STAGES = {'inputs': stage_inputs, 'tax': stage_tax, 'ph1': stage_ph1, 'ph1book': stage_ph1book, 'ph2cv': stage_ph2cv, 'ph2null': stage_ph2null, 'ph2real': stage_ph2real, 'ph2': stage_ph2, 'selftest': stage_selftest, 'report': stage_report, 'readme': stage_readme}

if __name__ == '__main__':
    st, args = sys.argv[1], sys.argv[2:]
    STAGES[st](*[int(a) if a.isdigit() else a for a in args])
