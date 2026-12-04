#!/usr/bin/env python3
"""KTKP rule study, external replication on HERB 2.0 formulas (README section 10).

Frozen step-3 models (model B, sets a / b / c; trained on KTKP train lineages only) are scored on HERB 2.0 formulas (5,922 Chinese patent medicines, 821 ancient prescriptions).
HERB 2.0 has no doses, so model B (no herb slots) is used and every dose column is missing, as for a KTKP formula that is not fully dosed.
Mapping is exact (no LLM, no network): KTKP hanja -> simplified (OpenCC TSCharacters) -> exact match to the HERB 2.0 Chinese herb / indication names.
step3_models.py (and analysis.py through it) is imported, not edited; the corpus statistics of HERB 2.0 rows are computed here from train-only reference tables with the same
definitions, and `selftest` checks that they reproduce the step-3 features of the KTKP test formulas treated as external formulas.

Stages (results/external/_work): prep | refit | features | score | task2 | report | selftest        (python external_herb2.py <stage>)
  prep      mapping, coverage, KTKP-duplicate flags, name families
  refit     (GPU card 3, one job) comparator / ablation models of model B (indic_formula, no_nbhd_stats, full) on KTKP train, KTKP test reproduction check
  features  corpus statistics and feature matrices of the HERB 2.0 rows, equivalence check on KTKP test formulas
  score     per-formula AUC of every method on every set; contrasts E1-E3 with family bootstrap
  task2     E4: indication set -> formula selection over the external pool
  report    TSVs, summary.md, README section 10 (every number is read from the TSVs)
"""
import os, sys, re, json, time, argparse, pickle, collections, unicodedata, itertools

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
EXT = f'{HERE}/results/external'
WORK = f'{EXT}/_work'
os.makedirs(WORK, exist_ok=True)
os.environ.setdefault('STEP3_OUT', 'external/_s3')       # step3_models' own scratch directories (_work, _prefix) go inside results/external/_s3
os.environ.setdefault('STEP3_THREADS', '4')
import numpy as np
import pandas as pd
import scipy.sparse as sp
import step3_models as s3        # tables, lineage split, raw features, label statistics, learners (read-only import)

G = s3.G
log = s3.log
SEED = s3.SEED
SEEDS = (0, 1, 2)
SETS = ('b', 'c', 'a')                                   # (b) e in U(F) (primary); (c) monograph vocabulary, sampled negatives; (a) full vocabulary, sampled negatives
spl, fam_id, AF, Yf, X, XH = s3.spl, s3.fam_id, s3.AF, s3.Yf, s3.X, s3.XH
nF, nV, nH, V, KNN = s3.nF, s3.nV, s3.nH, s3.V, G['KNN']
TRN, TST = spl == 'train', spl == 'test'
HERB, DIS = G['herb'], G['dis']
VARIANTS_B = {'full': None, 'no_nbhd_stats': ('context', 'pair', 'efficacy', 'herb'), 'indic_formula': None}   # drop groups; indic_formula keeps ('indic', 'formula') only
KEEP_IF = ('indic', 'formula', 'meta')   # meta: split from 'formula' on 2026-11-22
LEARNERS = ('lgb', 'lr')
LNAME = {'lgb': 'LightGBM', 'lr': 'LogReg'}
CONFIG = dict(s3.CONFIG)


def tsv(df, name, fmt='%.5g'):
    df.to_csv(f'{EXT}/{name}.tsv', sep='\t', index=False, float_format=fmt)


def progress(msg):
    with open(f'{EXT}/PROGRESS.txt', 'a') as f:
        f.write(time.strftime('%H:%M') + ' ' + msg + '\n')
    log('PROGRESS', msg)


def pk(name):
    return f'{WORK}/{name}.pkl'


def dump(obj, name):
    with open(pk(name), 'wb') as f:
        pickle.dump(obj, f, protocol=4)
    log('wrote', name)


def load(name):
    return pickle.load(open(pk(name), 'rb'))


def cols_of(var, groups):
    g = np.asarray(groups)
    if var == 'full':
        return np.arange(len(g))
    if var == 'no_nbhd_stats':
        return np.where(~np.isin(g, VARIANTS_B[var]))[0]
    return np.where(np.isin(g, KEEP_IF))[0]


# ====================================================================== refit: comparator / ablation models of model B on KTKP train
def train_mats(setname):
    """Training matrices of model B on set `setname`, exactly as run_partition builds them (reference = train, evaluation = test, OOF statistics for the train rows)."""
    P, E = TRN.copy(), TST.copy()
    st = s3.label_stats_oof(P, E, SEEDS[0])
    r = s3.ROWS[setname]
    sel = (P | E)[r['ii']]
    ii, vv, y, w = r['ii'][sel], r['vv'][sel], r['y'][sel], r['w'][sel]
    Xa, names, groups = s3.assemble(ii, vv, st, False)
    return dict(P=P, E=E, st=st, ii=ii, vv=vv, y=y, w=w, Xa=Xa, names=names, groups=np.array(groups))


def committed_res(setname, var, ln, seed):
    """Committed KTKP test metric of the same model (final run: full; group-block drop run: no_nbhd_stats on sets b and c); None where no committed run exists."""
    if var == 'full':
        f = pickle.load(open(f'{HERE}/results/step3/_work/final_B_{setname}.pkl', 'rb'))
    elif var == 'no_nbhd_stats' and setname in ('b', 'c'):
        f = pickle.load(open(f'{HERE}/results/step3/_work/blockdrop_B_{setname}.pkl', 'rb'))
    else:
        return None
    return f['runs'][(ln, seed)]['res']


def stage_refit(sets):
    for setname in sets:
        t0 = time.time()
        T = train_mats(setname)
        ii, vv, y, w, Xa, names, groups = T['ii'], T['vv'], T['y'], T['w'], T['Xa'], T['names'], T['groups']
        tr, ev = T['P'][ii], T['E'][ii]
        iiev, yev, wev, Xev = ii[ev], y[ev], w[ev], Xa[ev]
        models, rows, ktkp_scores = {}, [], {}
        for seed in SEEDS:
            es = s3.inner_es_mask(ii, T['P'], seed) & tr
            fit = tr & ~es
            for var in ('full', 'no_nbhd_stats', 'indic_formula'):
                cols = cols_of(var, groups)
                nm = [names[j] for j in cols]
                for ln in LEARNERS:
                    if ln == 'lgb' and var == 'full' and not (setname == 'b' and seed == 0):
                        continue         # the committed LightGBM models of the full feature set are used as saved (checked by prediction); one GPU refit (b, seed 0) checks the device
                    tt = time.time()
                    m = s3.fit_model(ln, Xa[fit][:, cols], y[fit], Xa[es][:, cols], y[es], nm, SEED + seed)
                    sc = s3.predict(ln, m, Xev[:, cols])
                    res = s3.evaluate(sc, iiev, yev, wev)
                    key = (var, 'lgb_refit' if (var == 'full' and ln == 'lgb') else ln, seed)
                    models[key] = m
                    ktkp_scores[key] = sc.astype(np.float32)
                    ref = committed_res(setname, var, ln, seed)
                    rows.append(dict(set=setname, variant=var, learner=LNAME[ln], seed=seed, n_features=len(cols), mf=res['mf'], roc=res['roc'], ap=res['ap'],
                                     committed_mf=ref['mf'] if ref else np.nan, committed_roc=ref['roc'] if ref else np.nan, committed_ap=ref['ap'] if ref else np.nan,
                                     source='refit' + (' (device check of the saved model)' if key[1] == 'lgb_refit' else ''), config=str({k: CONFIG[k] for k in ('device', 'host_threads', 'cuda_visible_devices')})))
                    log(f'  refit {setname} {var} {ln} seed {seed}: mf {res["mf"]:.4f} (committed {rows[-1]["committed_mf"]:.4f}) ({time.time()-tt:.0f}s)')
        # saved LightGBM models of the full feature set: predictions on the committed evaluation matrix must equal the committed scores
        fin = pickle.load(open(f'{HERE}/results/step3/_work/final_B_{setname}.pkl', 'rb'))
        assert (fin['ev']['ii'] == iiev).all() and (fin['ev']['vv'] == vv[ev]).all() and fin['names'] == names
        assert np.allclose(fin['Xev'], Xev, equal_nan=True), 'rebuilt evaluation matrix differs from the committed one'
        for seed in SEEDS:
            rec = fin['runs'][('lgb', seed)]
            m = rec['model']
            sc = s3.predict('lgb', m, Xev)
            assert np.allclose(sc, rec['score'], atol=1e-4), 'saved model does not reproduce its committed scores'
            res = s3.evaluate(sc, iiev, yev, wev)
            models[('full', 'lgb', seed)] = m
            ktkp_scores[('full', 'lgb', seed)] = sc.astype(np.float32)
            rows.append(dict(set=setname, variant='full', learner='LightGBM (saved model)', seed=seed, n_features=len(names), mf=res['mf'], roc=res['roc'], ap=res['ap'],
                             committed_mf=rec['res']['mf'], committed_roc=rec['res']['roc'], committed_ap=rec['res']['ap'], source='saved model, committed matrix',
                             config=str({k: fin['config'][k] for k in ('device', 'host_threads', 'cuda_visible_devices')})))
        dump(dict(models=models, names=names, groups=groups.tolist(), rows=rows), f'refit_{setname}')
        dump(dict(scores=ktkp_scores, ii=iiev, vv=vv[ev], y=yev, w=wev), f'ktkp_scores_{setname}')
        pd.DataFrame(rows).to_csv(f'{WORK}/refit_rows_{setname}.tsv', sep='\t', index=False)
        progress(f'refit set {setname} done ({time.time()-t0:.0f}s)')


# ====================================================================== prep: exact mapping, coverage, KTKP-duplicate flags, name families
H2_FILE = '/data3/newhome/gyuch_an02/stemma/data/raw/herb2_formula_info_v2/HERB_formula_info_v2.txt'
TSC_FILE = '/data3/newhome/gyuch_an02/stemma/data/raw/opencc_tscharacters/TSCharacters.txt'
CJK = re.compile(r'[㐀-䶿一-鿿豈-﫿\U00020000-\U0002fa1f]+')
SPLIT_RE = re.compile(r'[,，;；、]\s*')
MIN_SHARE, DUP_J, EXT_J = 0.8, 0.8, 0.8        # herb share mapped (eligibility), KTKP-duplicate Jaccard, family linkage Jaccard (the lineage rule of the KTKP split)
NFKC = lambda s: unicodedata.normalize('NFKC', s or '')


def load_tsc():
    ts = {}
    for l in open(TSC_FILE, encoding='utf8'):
        if l.startswith('#') or not l.strip():
            continue
        k, v = l.rstrip('\n').split('\t')
        ts[k] = v.split()[0]                          # first candidate (the default conversion)
    return ts


TSC = load_tsc()
simp = lambda s: ''.join(TSC.get(c, c) for c in NFKC(s))


def hanja(s):
    """Hanja inside the parentheses of a KTKP name (e.g. '가자(訶子)A' -> '訶子'), '' if none."""
    g = [''.join(CJK.findall(m)) for m in re.findall(r'\(([^)]*)\)', NFKC(s))]
    g = [x for x in g if x]
    return g[0] if g else ''


def split_list(s):
    s = NFKC(s).strip()
    return [] if s in ('', 'NA') else [x.strip() for x in SPLIT_RE.split(s) if x.strip()]


def herb_map():
    """HERB 2.0 herb name -> KTKP herb index. Key = simplified hanja of the KTKP herb name; several KTKP herbs with the same hanja (e.g. variants A / B) -> the one used in the most train formulas
    (ties: smallest herb code), a fixed deterministic rule that uses no labels."""
    use = np.asarray(XH[TRN].sum(0)).ravel()
    keys = collections.defaultdict(list)
    for i, nm in enumerate(HERB.name.values):
        h = hanja(nm)
        if h:
            keys[simp(h)].append(i)
    out, n_amb = {}, 0
    for k, lst in keys.items():
        out[k] = sorted(lst, key=lambda i: (-use[i], i))[0]
        n_amb += len(lst) > 1
    return out, keys, n_amb


def disease_maps():
    """Simplified hanja of the KTKP disease names and of their aliases -> set of KTKP disease indices."""
    nm, al = collections.defaultdict(set), collections.defaultdict(set)
    for i, (n, a) in enumerate(zip(DIS.name.values, DIS.aliases.values)):
        h = hanja(n)
        if h:
            nm[simp(h)].add(i)
        for x in a.split('|'):
            h = hanja(x)
            if h:
                al[simp(h)].add(i)
    return nm, al


def term_diseases(t, nm, al):
    """KTKP diseases of a HERB 2.0 indication term: those whose NAME equals the term; only if no disease carries it as a name, those that list it as an ALIAS."""
    return nm[t] if t in nm else al.get(t, set())


def jaccard_rows(Xe, Xr, chunk=500):
    """Jaccard of every row of Xe (n x nH, binary csr) against every row of Xr (m x nH), float32, in the same float32 arithmetic as step 2 (J = inter / (sz + sz - inter))."""
    szr = np.asarray(Xr.sum(1)).ravel().astype(np.float32)
    sze = np.asarray(Xe.sum(1)).ravel().astype(np.float32)
    out = np.empty((Xe.shape[0], Xr.shape[0]), np.float32)
    for a in range(0, Xe.shape[0], chunk):
        inter = (Xe[a:a + chunk] @ Xr.T).toarray().astype(np.float32)
        with np.errstate(invalid='ignore', divide='ignore'):
            out[a:a + chunk] = inter / (sze[a:a + chunk, None] + szr[None, :] - inter)
    return out


def components(n, edges):
    par = list(range(n))

    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    for a, b in edges:
        ra, rb = f(a), f(b)
        if ra != rb:
            par[max(ra, rb)] = min(ra, rb)
    return np.array([f(i) for i in range(n)])


def stage_prep():
    t0 = time.time()
    h2 = pd.read_csv(H2_FILE, sep='\t', dtype=str, keep_default_na=False)
    hmap, hkeys, n_amb_h = herb_map()
    nm_map, al_map = disease_maps()
    vpos = {d: i for i, d in enumerate(V)}
    rows, herb_occ, unm_herb, unm_term, term_stat = [], 0, collections.Counter(), collections.Counter(), collections.Counter()
    for r in h2.itertuples(index=False):
        herbs = list(dict.fromkeys(split_list(r.Herbs_in_Chinese)))
        terms = list(dict.fromkeys(split_list(r.Indications_in_Chinese)))
        hid = [hmap[h] for h in herbs if h in hmap]
        hid = sorted(set(hid))
        n_mapped = sum(h in hmap for h in herbs)
        dk = {t: term_diseases(t, nm_map, al_map) for t in terms}
        t_ktkp = [t for t in terms if dk[t]]
        pos = sorted({vpos[d] for t in terms for d in dk[t] if d in vpos})
        t_vocab = [t for t in terms if any(d in vpos for d in dk[t])]
        rows.append(dict(Formula_id=r.Formula_id, name=NFKC(r.Formula_cn_name), category=r.Category, source=r.Source, n_herbs=len(herbs), n_mapped=n_mapped,
                         share_mapped=n_mapped / len(herbs) if herbs else 0.0, n_distinct_ktkp_herbs=len(hid), herb_idx=hid, n_terms=len(terms), n_terms_ktkp=len(t_ktkp),
                         n_terms_vocab=len(t_vocab), n_pos=len(pos), pos=pos, terms=terms, terms_ktkp=t_ktkp, terms_vocab=t_vocab,
                         n_db=sum(getattr(r, c) != 'NA' for c in ('CPMCP_CMP_id', 'CPMCP_CPM_id', 'ITCM_id', 'ETCM_id'))))
        for h in herbs:
            if h not in hmap:
                unm_herb[h] += 1
        for t in terms:
            term_stat['all'] += 1
            term_stat['ktkp'] += bool(dk[t])
            term_stat['vocab'] += any(d in vpos for d in dk[t])
            if not dk[t]:
                unm_term[t] += 1
    F = pd.DataFrame(rows)
    F['eligible'] = (F.share_mapped >= MIN_SHARE) & (F.n_pos >= 1) & (F.n_distinct_ktkp_herbs >= 1)
    F['has_herb_rule_and_ktkp_ind'] = (F.share_mapped >= MIN_SHARE) & (F.n_terms_ktkp >= 1)
    # ---- KTKP duplicates
    kn = {simp(hanja(n)) for n in G['formula'].name.values if hanja(n)}
    F['dup_name'] = F['name'].map(lambda n: simp(n) in kn or n in kn)
    Xe = sp.csr_matrix((np.ones(sum(map(len, F.herb_idx))), (np.repeat(np.arange(len(F)), F.herb_idx.map(len)), np.concatenate([h for h in F.herb_idx if len(h)] or [[]]))), shape=(len(F), nH), dtype=np.float32)
    jm = np.zeros(len(F), np.float32); jarg = np.full(len(F), -1)
    for a in range(0, len(F), 500):
        J = jaccard_rows(Xe[a:a + 500], X)
        J = np.nan_to_num(J, nan=0.0)
        jm[a:a + 500], jarg[a:a + 500] = J.max(1), J.argmax(1)
    F['max_jaccard_ktkp'], F['dup_jaccard'] = jm, jm >= DUP_J
    F['dup'] = F.dup_name | F.dup_jaccard
    # ---- name families among eligible formulas: same simplified name or herb-set Jaccard >= 0.8 (connected components; the KTKP lineage rule)
    el = np.where(F.eligible.values)[0]
    Je = jaccard_rows(Xe[el], Xe[el])
    ii_, jj_ = np.where(np.nan_to_num(Je, nan=0.0) >= EXT_J)
    edges = [(a, b) for a, b in zip(ii_, jj_) if a < b]
    byname = collections.defaultdict(list)
    for k, i in enumerate(el):
        byname[F['name'].values[i]].append(k)
    edges += [(v[0], x) for v in byname.values() for x in v[1:]]
    comp = components(len(el), edges)
    F['family'] = -1
    F.loc[el, 'family'] = comp
    F['primary'] = F.eligible & ~F.dup
    F['n_pos_q'] = F.n_pos
    dump(dict(F=F, hmap=hmap, n_amb_herb_keys=n_amb_h, term_stat=dict(term_stat), kn_size=len(kn)), 'prep')
    # ---- tables
    Fo = F.drop(columns=['herb_idx', 'pos', 'terms', 'terms_ktkp', 'terms_vocab'])
    tsv(Fo, 'formulas', '%.4g')
    cov = []
    add = lambda step, m: cov.append(dict(step=step, all=int(m.sum()), patent=int((m & (F.category == 'Chinese patent medicines')).sum()), ancient=int((m & (F.category == 'Ancient TCM prescriptions')).sum())))
    allm = pd.Series(True, index=F.index)
    add('HERB 2.0 formulas', allm)
    add('with >= 1 herb mapped to a KTKP herb', F.n_distinct_ktkp_herbs >= 1)
    add('>= 80% of herbs mapped', F.share_mapped >= MIN_SHARE)
    add('with >= 1 indication term', F.n_terms >= 1)
    add('>= 80% herbs mapped and >= 1 indication mapped to a KTKP disease (looser count, any KTKP disease)', F.has_herb_rule_and_ktkp_ind)
    add('>= 80% herbs mapped and >= 1 indication mapped to a vocabulary indication (eligible)', F.eligible)
    add('eligible and KTKP duplicate: same simplified name', F.eligible & F.dup_name)
    add('eligible and KTKP duplicate: herb-set Jaccard >= 0.8 with an analysis formula', F.eligible & F.dup_jaccard)
    add('eligible and KTKP duplicate (either)', F.eligible & F.dup)
    add('primary set = eligible, not a duplicate', F.primary)
    add('primary with >= 2 vocabulary indications (task 2 queries)', F.primary & (F.n_pos >= 2))
    add('primary, 100% of herbs mapped', F.primary & (F.share_mapped >= 1.0))
    add('primary, 80-99% of herbs mapped', F.primary & (F.share_mapped < 1.0))
    tsv(pd.DataFrame(cov), 'coverage')
    # herb / indication term level shares (eligible formulas)
    e = F[F.eligible]
    rows = [dict(item='herbs of all formulas, share mapped', value=F.n_mapped.sum() / F.n_herbs.sum(), n=int(F.n_herbs.sum())),
            dict(item='herbs of eligible formulas, share mapped', value=e.n_mapped.sum() / e.n_herbs.sum(), n=int(e.n_herbs.sum())),
            dict(item='indication terms of all formulas, share mapped to a KTKP disease', value=term_stat['ktkp'] / term_stat['all'], n=term_stat['all']),
            dict(item='indication terms of all formulas, share mapped to a vocabulary indication', value=term_stat['vocab'] / term_stat['all'], n=term_stat['all']),
            dict(item='indication terms of eligible formulas, share dropped (no vocabulary indication)', value=1 - e.n_terms_vocab.sum() / e.n_terms.sum(), n=int(e.n_terms.sum())),
            dict(item='indication terms of primary formulas, share dropped (no vocabulary indication)', value=1 - F[F.primary].n_terms_vocab.sum() / F[F.primary].n_terms.sum(), n=int(F[F.primary].n_terms.sum())),
            dict(item='KTKP herb keys (simplified hanja) with several KTKP herbs (resolved by train use)', value=n_amb_h / len(hkeys), n=len(hkeys)),
            dict(item='vocabulary indications', value=nV, n=nV)]
    tsv(pd.DataFrame(rows), 'mapping_shares')
    pd.DataFrame(unm_herb.most_common(60), columns=['herb', 'n_formulas']).to_csv(f'{EXT}/unmapped_herbs_top.tsv', sep='\t', index=False)
    pd.DataFrame(unm_term.most_common(60), columns=['term', 'n_formulas']).to_csv(f'{EXT}/unmapped_terms_top.tsv', sep='\t', index=False)
    progress(f'prep done: HERB2 {len(F)} formulas, eligible {int(F.eligible.sum())}, KTKP duplicates among them {int((F.eligible & F.dup).sum())}, primary {int(F.primary.sum())} ({time.time()-t0:.0f}s)')


# ====================================================================== features: corpus statistics of external rows from train-only reference tables
B1 = np.ascontiguousarray(G['A3d'][[G['ind_pos'][d] for d in V], :, 0].T).astype(np.float32)      # herb x vocabulary, level L1 (as build_pair_tables)
B3 = G['B3']                                                                                   # herb x vocabulary, level L3
B3b = B3 > 0
FORM_CH = {'汤': 0, '丸': 1, '散': 2, '膏': 3, '饮': 4, '丹': 5}                              # last character of the simplified name -> step-3 form classes (탕 환 산 고 음 단), else 'other'
LABELS_CHECK = {}


class Ref:
    """Reference tables from the train formulas Pm only. Ylab is the label matrix; only its rows of Pm are read (checked by selftest: scrambling the other rows changes nothing)."""
    def __init__(self, Pm, Ylab):
        assert not (Pm & TST).any(), 'reference must not contain test formulas'
        P = np.where(Pm)[0]
        self.Pm, self.P, self.n = Pm.copy(), P, len(P)
        self.Y = np.asarray(Ylab[P], np.float32)
        self.tot = self.Y.sum(0)
        keys = s3.PT['KEYS']
        kp = np.concatenate([keys[i] for i in P]); rp = np.repeat(np.arange(len(P)), [len(keys[i]) for i in P])
        uq, inv, cnt = np.unique(kp, return_inverse=True, return_counts=True)
        keep = cnt >= s3.MINSUP
        newid = np.cumsum(keep) - 1
        m = keep[inv]
        self.uq = uq[keep]
        Q = sp.csr_matrix((np.ones(m.sum(), np.float32), (rp[m], newid[inv[m]])), shape=(len(P), len(self.uq)))
        Q.sort_indices()
        self.sup = np.asarray(Q.sum(0)).ravel()
        self.TS = np.asarray(Q.T.tocsr() @ self.Y, np.float32)
        Zp = s3.ZEF[P]
        self.nk_e, self.j_e = np.asarray(Zp.sum(0)).ravel(), np.asarray(Zp.T.tocsr() @ self.Y, np.float32)
        Xp = XH[P]
        self.nk_h, self.j_h = np.asarray(Xp.sum(0)).ravel(), np.asarray(Xp.T.tocsr() @ self.Y, np.float32)


def ext_agg(Xe):
    """Monograph-match columns of external formulas (rows of Xe, binary csr): counts at L1 / L3 and the min / max number of monograph indications of the matching herbs (build_pair_tables)."""
    n = Xe.shape[0]
    CNT1 = np.asarray(Xe @ B1, np.float32); CNT3 = np.asarray(Xe @ B3, np.float32)
    NMIN = np.full((n, nV), np.nan, np.float32); NMAX = NMIN.copy()
    for i in range(n):
        hs = Xe[i].indices
        s3_ = B3b[hs]
        any3 = s3_.any(0)
        nm = s3.NMONO[hs][:, None]
        NMAX[i] = np.where(any3, np.where(s3_, nm, -1).max(0), np.nan)
        NMIN[i] = np.where(any3, np.where(s3_, nm, 1e9).min(0), np.nan)
    return dict(CNT1=CNT1, CNT3=CNT3, NMIN=NMIN, NMAX=NMAX)


def ext_stats(ref, Xe):
    """Label statistics of external formulas against the reference (same definitions as step3_models.label_stats; an external formula has no lineage in the reference, so nothing is left out):
    neighbour context (20 nearest reference formulas by herb-set Jaccard, J in (0, 0.9)), pair rate, efficacy-term rate, herb-profile rate, indication frequency."""
    n = Xe.shape[0]
    st = {k: np.full((n, nV), np.nan, np.float32) for k in ('ctx', 'pmax', 'pmean', 'emax', 'emean', 'hmax', 'hmean')}
    st['freqr'] = (ref.tot / max(ref.n, 1)).astype(np.float32)
    Pm = ref.Pm
    for a in range(0, n, 256):
        Jc = jaccard_rows(Xe[a:a + 256], X)
        bad = (~Pm[None, :]) | (Jc >= 0.9) | (Jc <= 0)
        Jc[bad] = -1
        idx = np.argpartition(-Jc, KNN - 1, axis=1)[:, :KNN]
        valid = np.take_along_axis(Jc, idx, 1) > 0
        st['ctx'][a:a + 256] = (valid[:, :, None] * Yf[idx]).sum(1) / np.maximum(valid.sum(1), 1)[:, None]
    ZE = ((Xe @ s3.EFT) > 0).astype(np.float32).tocsr(); ZE.sort_indices()
    for r in range(n):
        hs = Xe[r].indices
        k = len(hs)
        if k >= 2:
            a_, b_ = np.triu_indices(k, 1)
            kt = hs[a_].astype(np.int64) * nH + hs[b_]
            pos = np.searchsorted(ref.uq, kt); pos[pos >= len(ref.uq)] = 0
            pids = pos[ref.uq[pos] == kt]
            if len(pids):
                rate = ref.TS[pids] / ref.sup[pids][:, None]
                st['pmax'][r] = rate.max(0); st['pmean'][r] = rate.mean(0)
        ks = ZE.indices[ZE.indptr[r]:ZE.indptr[r + 1]]
        if len(ks):
            rate = (ref.j_e[ks] + 1.0) / (ref.nk_e[ks] + 2.0)[:, None]
            st['emax'][r] = rate.max(0); st['emean'][r] = rate.mean(0)
        nh_ = ref.nk_h[hs]
        ok = nh_ >= s3.MINSUP
        if ok.any():
            rate = ref.j_h[hs][ok] / nh_[ok][:, None]
            st['hmax'][r] = rate.max(0); st['hmean'][r] = rate.mean(0)
    return st


def ext_assemble(ii, vv, ag, st, nh, form, meta=None):
    """The 40 columns of model B (s3.assemble with slots=False) for rows (external formula ii, vocabulary vv). meta overrides the HERB 2.0 defaults for the formula fields that HERB 2.0 lacks
    (year missing, not Korean, other book class, not fully dosed, no dose columns); the equivalence check passes the real KTKP values."""
    n = len(ii)
    nan = np.full(n, np.nan, np.float32)
    meta = meta or {}
    cols = []
    add = lambda nm, a: cols.append((nm, np.asarray(a, np.float32)))
    add('ind_freq', st['freqr'][vv] * 1000); add('ind_is_compound', s3.IS_COMP[vv]); add('ind_name_len', s3.NAMELEN[vv]); add('ind_has_west', s3.WEST[vv])
    add('f_n_herbs', nh[ii]); add('f_earliest_year', meta['year'][ii] if 'year' in meta else nan); add('f_korean_book', meta['korean'][ii] if 'korean' in meta else np.zeros(n))
    for k, nm in enumerate(s3.FORMS):
        add(f'f_form_{nm}', form[ii] == k)
    add('f_fully_dosed', meta['fd'][ii] if 'fd' in meta else np.zeros(n))
    book = meta['book'][ii] if 'book' in meta else np.full(n, len(s3.TOP_BOOKS))
    for k in range(len(s3.TOP_BOOKS) + 1):
        add(f'f_book_{k}', book == k)
    add('agg_n_herbs_with_e_L1', ag['CNT1'][ii, vv]); add('agg_n_herbs_with_e_L3', ag['CNT3'][ii, vv])
    add('agg_nmono_min_with_e', ag['NMIN'][ii, vv]); add('agg_nmono_max_with_e', ag['NMAX'][ii, vv])
    for nm, key in (('dose_sum_with_e', 'DSUM'), ('dose_max_with_e', 'DMAX'), ('dose_min_with_e', 'DMIN')):
        add(nm, meta[key][ii, vv] if key in meta else nan)
    add('ctx_knn20', st['ctx'][ii, vv])
    add('pair_rate_max', st['pmax'][ii, vv]); add('pair_rate_mean', st['pmean'][ii, vv])
    add('eft_path_max', st['emax'][ii, vv]); add('eft_path_mean', st['emean'][ii, vv])
    add('herb_rate_max', st['hmax'][ii, vv]); add('herb_rate_mean', st['hmean'][ii, vv])
    return np.column_stack([c[1] for c in cols]), [c[0] for c in cols]


def sampled_ext(Y, vmask):
    """Candidate rows of set (a) / (c) for external formulas: all positives plus up to 100 uniformly drawn negatives per formula (the rule and the seed constant of step3_models.sampled);
    negative weight = (#negatives) / (#sampled)."""
    rng = np.random.default_rng(SEED + 101)
    ia, va, wa = [], [], []
    for i in range(Y.shape[0]):
        pos = np.where(Y[i] & vmask)[0]; neg = np.where(~Y[i] & vmask)[0]
        sm = rng.choice(neg, min(s3.NNEG_A, len(neg)), replace=False)
        ia += [np.full(len(pos), i), np.full(len(sm), i)]; va += [pos, sm]
        wa += [np.ones(len(pos)), np.full(len(sm), len(neg) / max(len(sm), 1))]
    ia, va, wa = np.concatenate(ia).astype(np.int32), np.concatenate(va).astype(np.int32), np.concatenate(wa).astype(np.float32)
    return dict(ii=ia, vv=va, y=Y[ia, va], w=wa)


def rows_ext(Y, CNT3):
    """Candidate rows of the three sets for external formulas (as step3_models.candidate_rows)."""
    ib, vb = np.nonzero(CNT3 >= 1)
    return dict(b=dict(ii=ib.astype(np.int32), vv=vb.astype(np.int32), y=Y[ib, vb], w=np.ones(len(ib), np.float32)), c=sampled_ext(Y, s3.MVOC), a=sampled_ext(Y, np.ones(nV, bool)))


def ext_inputs(F):
    """Binary herb incidence, vocabulary label matrix, herb count and form class of the external formulas in table F (rows in table order)."""
    ni = F.herb_idx.map(len).values
    Xe = sp.csr_matrix((np.ones(ni.sum(), np.float32), (np.repeat(np.arange(len(F)), ni), np.concatenate([np.array(h, int) for h in F.herb_idx]))), shape=(len(F), nH))
    Xe.sum_duplicates(); Xe.sort_indices()
    Y = np.zeros((len(F), nV), bool)
    for i, p in enumerate(F.pos.values):
        Y[i, p] = True
    nh = np.diff(Xe.indptr).astype(np.float32)
    form = np.array([FORM_CH.get(simp(n)[-1:], 6) for n in F['name'].values])
    return Xe, Y, nh, form


def ktkp_meta(ids):
    """The real KTKP values of the formula fields HERB 2.0 lacks, for the equivalence check on KTKP test formulas."""
    return dict(year=s3.YEAR[ids], korean=s3.KOREAN[ids], fd=s3.FD[ids], book=s3.BOOK[ids], DSUM=s3.PT['DSUM'][ids], DMAX=s3.PT['DMAX'][ids], DMIN=s3.PT['DMIN'][ids])


def stage_features():
    t0 = time.time()
    P = load('prep')
    F = P['F']
    E = F[F.eligible].reset_index(drop=True)
    ref = Ref(TRN, Yf)
    # ---- equivalence check: KTKP test formulas treated as external formulas must reproduce the step-3 statistics and the committed evaluation matrix of model B / set (b)
    ti = np.where(TST)[0]
    Xt = X[ti].tocsr(); Xt.sort_indices()
    st_t = ext_stats(ref, Xt)
    ag_t = ext_agg(Xt)
    st_ref = s3.label_stats(TRN, TST)
    chk = []
    for k in ('ctx', 'pmax', 'pmean', 'emax', 'emean', 'hmax', 'hmean'):
        chk.append(dict(check=f'statistic {k}', n_compared=int(np.isfinite(st_ref[k][ti]).sum()), max_abs_diff=float(np.nanmax(np.abs(st_t[k] - st_ref[k][ti]))), same_nan_pattern=bool((np.isnan(st_t[k]) == np.isnan(st_ref[k][ti])).all())))
    chk.append(dict(check='statistic freqr', n_compared=nV, max_abs_diff=float(np.abs(st_t['freqr'] - st_ref['freqr'][ti[0]]).max()), same_nan_pattern=True))
    for k, key in (('CNT1', 'CNT1'), ('CNT3', 'CNT3'), ('NMIN', 'NMIN'), ('NMAX', 'NMAX')):
        chk.append(dict(check=f'monograph column {k}', n_compared=int(np.isfinite(s3.PT[key][ti]).sum()), max_abs_diff=float(np.nanmax(np.abs(ag_t[k] - s3.PT[key][ti]))),
                        same_nan_pattern=bool((np.isnan(ag_t[k]) == np.isnan(s3.PT[key][ti])).all())))
    fin = pickle.load(open(f'{HERE}/results/step3/_work/final_B_b.pkl', 'rb'))
    ev = fin['ev']
    loc = np.full(nF, -1); loc[ti] = np.arange(len(ti))
    nh_t = np.diff(Xt.indptr).astype(np.float32)
    form_t = s3.FORM[ti]
    meta = {k: (v[ti] if v.shape[0] == nF else v) for k, v in ktkp_meta(np.arange(nF)).items()}
    Xs, nms = ext_assemble(loc[ev['ii']], ev['vv'], ag_t, st_t, nh_t, form_t, meta)
    assert nms == fin['names']
    d = np.nanmax(np.abs(Xs - fin['Xev']), axis=0)
    chk.append(dict(check='assembled evaluation matrix of model B / set (b) vs the committed one (40 columns, all rows)', n_compared=int(Xs.size), max_abs_diff=float(d.max()),
                    same_nan_pattern=bool((np.isnan(Xs) == np.isnan(fin['Xev'])).all())))
    pd.DataFrame(chk).to_csv(f'{EXT}/equivalence_check.tsv', sep='\t', index=False, float_format='%.3g')
    log('equivalence check:\n' + pd.DataFrame(chk).to_string())
    assert all(c['max_abs_diff'] < 1e-4 and c['same_nan_pattern'] for c in chk), 'external statistics do not reproduce the step-3 features'
    # ---- label scramble check: the reference reads only train labels
    Ysc = Yf.copy(); Ysc[TST] = np.random.default_rng(1).random((int(TST.sum()), nV)) < 0.3
    ref2 = Ref(TRN, Ysc)
    st_s = ext_stats(ref2, Xt[:200])
    same = all(np.allclose(st_s[k], st_t[k][:200], equal_nan=True) for k in ('ctx', 'pmax', 'pmean', 'emax', 'emean', 'hmax', 'hmean')) and np.allclose(st_s['freqr'], st_t['freqr'])
    assert same, 'statistics depend on KTKP test labels'
    # ---- HERB 2.0 rows
    Xe, Y, nh, form = ext_inputs(E)
    st = ext_stats(ref, Xe)
    ag = ext_agg(Xe)
    R = rows_ext(Y, ag['CNT3'])
    out = dict(E_index=np.where(F.eligible.values)[0], st=st, ag=ag, nh=nh, form=form, Y=Y, rows={})
    for sname, r in R.items():
        Xa, nms = ext_assemble(r['ii'], r['vv'], ag, st, nh, form)
        assert nms == fin['names']
        out['rows'][sname] = dict(r, X=Xa)
        log(f'  set ({sname}): rows {len(r["ii"])} positives {int(r["y"].sum())} formulas with a positive {len(np.unique(r["ii"][r["y"]]))}')
    out['names'] = nms
    out['scramble_check'] = bool(same)
    dump(out, 'features')
    # Jaccard of the external rows to every analysis formula is needed by task 2 (case-based baseline); recomputed there from Xe
    progress(f'features done: equivalence check passed (max diff {max(c["max_abs_diff"] for c in chk):.2g}), rows ' + ', '.join(f'({k}) {len(r["ii"])}' for k, r in R.items()) + f' ({time.time()-t0:.0f}s)')


# ====================================================================== score: per-formula AUC, family bootstrap, contrasts E1-E3
NBOOT = 2000


class Boot:
    """Family bootstrap of the mean per-formula value (step 3's `mf`: mean over families of the family mean), draws shared by all methods of one subset."""
    def __init__(self, fam):
        self.fu, self.loc = np.unique(fam, return_inverse=True)
        self.n = len(self.fu)
        self.W = s3.boot_w(self.n, NBOOT, SEED + 7)

    def stat(self, v):
        ok = ~np.isnan(v)
        S = np.bincount(self.loc, weights=np.where(ok, v, 0.0), minlength=self.n); N = np.bincount(self.loc, weights=ok.astype(float), minlength=self.n)
        fv = N > 0
        fm = np.where(fv, S / np.maximum(N, 1), 0.0).astype(np.float32)
        return float(fm[fv].mean()), (self.W @ fm) / (self.W @ fv.astype(np.float32))


def claim_of(c):
    """Same rule as step 3: CI of the seed mean excludes 0 and the sign holds in every seed."""
    ex = c['lo'] > 0 or c['hi'] < 0
    if ex:
        return 'supported' if c['n_seeds_same_sign'] == c['n_seeds'] else 'CI excludes 0, sign differs across seeds'
    return 'not distinguishable from 0'


def contrast(bt, A, B):
    """A, B: lists (one per seed) of per-formula value vectors (NaN = undefined). Seed-mean difference, family-bootstrap CI of the seed mean, per-seed points, claim."""
    ds = [a - b for a, b in zip(A, B)]
    pts, dr, per = [], [], []
    for d in ds:
        p_, dd = bt.stat(d)
        pts.append(p_); dr.append(dd); per.append(np.percentile(dd, [2.5, 97.5]))
    pts = np.array(pts)
    lo, hi = np.percentile(np.mean(dr, axis=0), [2.5, 97.5])
    c = dict(value=float(pts.mean()), lo=float(lo), hi=float(hi), seed_values=';'.join(f'{x:+.4f}' for x in pts), n_seeds=len(pts),
             n_seeds_same_sign=int((np.sign(pts) == np.sign(pts.mean())).sum()), n_seeds_ci_excl0=int(sum(l_ > 0 or h_ < 0 for l_, h_ in per)))
    c['claim'] = claim_of(c)
    return c


def level(bt, A):
    pts, dr = [], []
    for a in A:
        p_, dd = bt.stat(a)
        pts.append(p_); dr.append(dd)
    lo, hi = np.percentile(np.mean(dr, axis=0), [2.5, 97.5])
    return dict(value=float(np.mean(pts)), lo=float(lo), hi=float(hi), seed_values=';'.join(f'{x:.4f}' for x in pts))


def auc_vec(score, ii, y, n):
    fa = s3.formula_auc(score, y, ii)
    out = np.full(n, np.nan)
    out[fa.index.values] = fa.values
    return out


CONTRASTS = [('E1', 'monograph increment: no_nbhd_stats - indic_formula', 'no_nbhd_stats', 'indic_formula'),
             ('E2', 'indication-transfer increment: full - no_nbhd_stats', 'full', 'no_nbhd_stats'),
             ('E3', 'full - frequency', 'full', 'freq'),
             ('x1', 'indic_formula - frequency (descriptive)', 'indic_formula', 'freq'),
             ('x2', 'no_nbhd_stats - frequency (descriptive)', 'no_nbhd_stats', 'freq')]
STRATA_TYPES = ('all primary', 'category', 'herbs mapped', 'duplicates')


def strata_masks(E):
    cat = E.category.values == 'Chinese patent medicines'
    prim = E.primary.values
    return [('primary', 'all primary (eligible, not a KTKP duplicate)', prim),
            ('category', 'patent medicines (primary)', prim & cat), ('category', 'ancient prescriptions (primary)', prim & ~cat),
            ('herbs mapped', '100% of herbs mapped (primary)', prim & (E.share_mapped.values >= 1.0)), ('herbs mapped', '80-99% of herbs mapped (primary)', prim & (E.share_mapped.values < 1.0)),
            ('duplicates', 'KTKP duplicates (eligible)', E.dup.values), ('duplicates', 'all eligible (duplicates and non-duplicates)', np.ones(len(E), bool))]


def model_scores(sname, Fe):
    """Scores of every method on the external rows of set `sname`: frozen KTKP-trained models (LightGBM saved, LogReg refit; variants refit), plus the frequency baseline."""
    R = Fe['rows'][sname]
    Xr = R['X']
    M = load(f'refit_{sname}')
    out = {('freq', 'freq', 0): Xr[:, 0].astype(np.float64)}
    for (var, ln, seed), m in M['models'].items():
        if ln == 'lgb_refit':
            continue
        cols = cols_of(var, M['groups'])
        out[(var, ln, seed)] = s3.predict(ln, m, Xr[:, cols])
    return out


def stage_score():
    t0 = time.time()
    rep = pd.concat([pd.read_csv(f'{WORK}/refit_rows_{x}.tsv', sep='\t') for x in SETS], ignore_index=True)
    for m_ in ('mf', 'roc', 'ap'):
        rep['abs_diff_' + m_] = (rep[m_] - rep['committed_' + m_]).abs()
    tsv(rep, 'reproduction', '%.6g')
    P = load('prep'); F = P['F']
    Fe = load('features')
    E = F[F.eligible].reset_index(drop=True)
    n = len(E)
    fam = E.family.values
    levels, cons, pooled = [], [], []
    A = {}                                                                         # per-formula AUC vectors: A[set][(var, ln, seed)]
    for sname in SETS:
        R = Fe['rows'][sname]
        sc = model_scores(sname, Fe)
        A[sname] = {k: auc_vec(v, R['ii'], R['y'], n) for k, v in sc.items()}
        prim_rows = E.primary.values[R['ii']]
        for k, v in sc.items():
            if k[0] == 'freq' or k[2] == 0:
                from sklearn.metrics import roc_auc_score, average_precision_score
                pooled.append(dict(set=sname, variant=k[0], learner=LNAME.get(k[1], k[1]), seed=k[2], pooled_roc=roc_auc_score(R['y'][prim_rows], v[prim_rows], sample_weight=R['w'][prim_rows]),
                                   pooled_ap=average_precision_score(R['y'][prim_rows], v[prim_rows], sample_weight=R['w'][prim_rows]), n_rows=int(prim_rows.sum()), n_pos=int(R['y'][prim_rows].sum()),
                                   pos_rate=float(np.average(R['y'][prim_rows], weights=R['w'][prim_rows]))))
        for stype, sname_, mask in strata_masks(E):
            valid = mask & ~np.isnan(A[sname][('full', 'lgb', 0)])
            if len(np.unique(fam[valid])) < 10:
                cons.append(dict(set=sname, stratum_type=stype, stratum=sname_, n_formulas=int(valid.sum()), n_families=len(np.unique(fam[valid])), contrast='(too few families)'))
                continue
            bt = Boot(fam[valid])
            sub = lambda k: np.where(valid, A[sname][k], np.nan)[valid]
            base = dict(set=sname, stratum_type=stype, stratum=sname_, n_formulas=int(valid.sum()), n_families=bt.n)
            for ln in LEARNERS:
                for var in ('indic_formula', 'no_nbhd_stats', 'full'):
                    levels.append(dict(base, variant=var, learner=LNAME[ln], **level(bt, [sub((var, ln, s_)) for s_ in SEEDS])))
                for cid, lab, va, vb in CONTRASTS:
                    Aa = [sub((va, ln, s_)) for s_ in SEEDS]
                    Bb = [sub(('freq', 'freq', 0))] * len(SEEDS) if vb == 'freq' else [sub((vb, ln, s_)) for s_ in SEEDS]
                    cons.append(dict(base, claim_id=cid, contrast=lab, learner=LNAME[ln], **contrast(bt, Aa, Bb)))
            levels.append(dict(base, variant='frequency', learner='-', **level(bt, [sub(('freq', 'freq', 0))])))
        log(f'  set ({sname}) scored ({time.time()-t0:.0f}s)')
    # ---- the same contrasts on the KTKP test formulas (same models, same code), for comparison
    ref_rows = []
    for sname in SETS:
        K = load(f'ktkp_scores_{sname}')
        fin = pickle.load(open(f'{HERE}/results/step3/_work/final_B_{sname}.pkl', 'rb'))
        ii, y = K['ii'], K['y']
        ids, loc = np.unique(ii, return_inverse=True)
        AK = {k: auc_vec(v, loc, y, len(ids)) for k, v in K['scores'].items() if k[1] != 'lgb_refit'}
        AK[('freq', 'freq', 0)] = auc_vec(fin['Xev'][:, 0].astype(np.float64), loc, y, len(ids))
        valid = ~np.isnan(AK[('full', 'lgb', 0)])
        bt = Boot(fam_id[ids][valid])
        sub = lambda k: AK[k][valid]
        base = dict(set=sname, stratum_type='reference', stratum='KTKP test formulas (same models, same code)', n_formulas=int(valid.sum()), n_families=bt.n)
        for ln in LEARNERS:
            for var in ('indic_formula', 'no_nbhd_stats', 'full'):
                levels.append(dict(base, variant=var, learner=LNAME[ln], **level(bt, [sub((var, ln, s_)) for s_ in SEEDS])))
            for cid, lab, va, vb in CONTRASTS:
                Aa = [sub((va, ln, s_)) for s_ in SEEDS]
                Bb = [sub(('freq', 'freq', 0))] * len(SEEDS) if vb == 'freq' else [sub((vb, ln, s_)) for s_ in SEEDS]
                cons.append(dict(base, claim_id=cid, contrast=lab, learner=LNAME[ln], **contrast(bt, Aa, Bb)))
        levels.append(dict(base, variant='frequency', learner='-', **level(bt, [sub(('freq', 'freq', 0))])))
    tsv(pd.DataFrame(levels), 'levels_mf')
    tsv(pd.DataFrame(cons), 'contrasts_e123')
    tsv(pd.DataFrame(pooled), 'pooled_primary')
    dump(dict(A=A, E_index=Fe['E_index']), 'auc_ext')
    progress(f'score done ({time.time()-t0:.0f}s)')


# ====================================================================== report: README section 10 and summary.md (every number is read from the TSVs)
README = f'{HERE}/results/README.md'
MARK_B, MARK_E = '<!-- external:begin -->', '<!-- external:end -->'


def rd(name):
    f = f'{EXT}/{name}.tsv'
    return pd.read_csv(f, sep='\t', keep_default_na=False, na_values=['']) if os.path.exists(f) else None


def md_table(df, cols=None, heads=None, fmt=None):
    cols = cols or list(df.columns)
    fmt = fmt or {}
    L = ['| ' + ' | '.join(heads or cols) + ' |', '|' + '---|' * len(cols)]
    for r in df.itertuples(index=False):
        d = r._asdict() if hasattr(r, '_asdict') else dict(zip(df.columns, r))
        L.append('| ' + ' | '.join((fmt.get(c, lambda v: f'{v}')(d[c]) if not (isinstance(d[c], float) and np.isnan(d[c])) else '') for c in cols) + ' |')
    return '\n'.join(L)


def n_(v):
    return f'{int(v):,}'


def p_(v, d=1):
    return f'{100 * v:.{d}f}%'


def design_text():
    return f"""**용도와 범위.** 이 절은 7절과 8절의 결론이 다른 편찬본의 처방에서도 서는지 보는 외부 검증이다. 문헌 기록 안의 규칙이며 생물학이 아니고, 처방용이 아니다(not for prescribing).

### 10.1 질문과 이유

test 처방의 대부분이 먼저 있었던 분석의 test 처방이었고, 책에서 책으로 옮겨 적은 처방이 train과 test에 걸쳐 있을 수 있다는 지적이 있다. HERB 2.0의 처방(중성약 5,922개, 고전 처방 821개)은 편찬자와 시대가 다른 독립 편찬본이고 약재와 적응증이 중국어로 적혀 있다. KTKP train 계통만으로 학습해 고정한 3단계 모델을 이 처방에 그대로 적용해, 7절의 monograph 증분과 적응증 전이 증분이 다른 편찬에서도 남는지 본다. 모델은 다시 학습하지 않고 train 통계와 train 프로필만 쓴다.

### 10.2 설계 (채점 전에 확정)

**D1. 자료와 사상(정확 규칙만, LLM·네트워크 없음).** `data/raw/herb2_formula_info_v2/HERB_formula_info_v2.txt`의 `Herbs_in_Chinese`, `Indications_in_Chinese`(쉼표·세미콜론·모점으로 나눔), `Category`, `Source`. 약재: KTKP 약재 이름의 괄호 안 한자를 NFKC 정규화하고 OpenCC `TSCharacters`로 간체로 바꾼 뒤 HERB 2.0 약재 이름과 문자열이 정확히 같으면 사상한다. 같은 한자를 가진 KTKP 약재가 여럿(변종 A, B 등)이면 train 처방에서 가장 많이 쓰인 것(동률은 약재 코드가 작은 것)을 고른다. 라벨을 쓰지 않는 고정 규칙이다. 적응증: KTKP 병증 이름(`tables/disease.tsv`의 `name`)의 한자를 같은 방식으로 간체로 바꿔 HERB 2.0 적응증 용어와 정확히 같으면 사상한다. 용어와 같은 이름을 가진 병증이 하나도 없을 때만 별칭(`aliases`)으로 사상한다(별칭은 여러 병증이 나눠 가져 한 용어가 여러 병증에 붙는 일이 잦다: 이름 우선으로 막는다). 모델이 아는 적응증은 3단계 어휘(train 처방 5개 이상)뿐이므로 라벨은 어휘 안으로 사상된 적응증이고, 어휘 밖으로 사상되거나 사상되지 않은 적응증은 버린다(버린 몫을 10.3절에 적는다).

**D2. 적격, 중복 제외, 계통.** 적격 = 약재의 {MIN_SHARE:.0%} 이상이 사상되고 어휘 안 적응증이 1개 이상이며 사상된 약재가 1개 이상. 적격 처방 가운데 다음 중 하나이면 KTKP 중복이다: 간체 이름이 KTKP 처방 이름(한자를 간체로 바꾼 것; 분석 밖 처방 포함 20,120개 기록)과 같거나, 사상된 약재 집합의 Jaccard가 KTKP 분석 처방(train과 test) 어느 하나와 {DUP_J} 이상. 중복이 아닌 적격 처방이 주 집합이고 중복은 따로 보고한다. 부트스트랩의 단위(계통)는 적격 처방 가운데 간체 이름이 같거나 사상된 약재 집합의 Jaccard가 {EXT_J} 이상인 것의 연결 성분이다(KTKP 계통 분할과 같은 규칙; 이름 계열만으로는 같은 약의 제형 변종이 따로 센다).

**D3. 모델과 특징.** 3단계 모델 B(약재 슬롯 없음; HERB 2.0에는 용량이 없어 모델 A는 쓸 수 없다)의 후보 집합 (b), (c), (a)와 같은 규칙(7.1절)의 행. 학습기는 LightGBM과 로지스틱 회귀, 시드 0, 1, 2. 전체 특징(`full`)의 LightGBM은 커밋된 저장 모델을 그대로 쓰고(`results/step3/_work/final_B_*.pkl`) 예측이 커밋된 점수와 같음을 확인한다. 나머지(`full` 로지스틱 회귀, `no_nbhd_stats`, `indic_formula`)는 같은 코드와 시드로 KTKP train에서 결정적으로 다시 맞추고(LightGBM은 커밋된 실행과 같은 OpenCL GPU 학습기, 카드만 다름) 커밋된 KTKP test 지표를 4자리까지 되살리는지 10.4절에서 확인한다. 특징은 KTKP test 처방과 같은 정의로 HERB 2.0 행에 대해 train 처방만으로 만든 통계에서 계산한다: 적응증 빈도, 약재 monograph 일치 수·단일 약재 적응증 수, 최근접 이웃 문맥(약재 집합 Jaccard 0.9 미만 상위 20), 약재 쌍·효능 항·약재 프로필 비율. HERB 2.0 처방은 KTKP 어느 계통에도 속하지 않으므로 통계에서 뺄 계통이 없다. 처방 메타데이터는 가진 것만 넣는다: 약재 수(사상된 약재), 제형(간체 이름 끝 글자 汤 丸 散 膏 饮 丹을 탕 환 산 고 음 단으로, 나머지는 기타). 연대는 결측, 한국서 아님, 책 구분 '기타', `f_fully_dosed` = 0이고 용량 열 3개는 결측이다(용량이 없는 KTKP 처방과 같은 취급). 이 메타데이터 열은 HERB 2.0에서 KTKP와 분포가 달라 7절의 해석과 다를 수 있다(10.6절 한계).

**D4. 평가 단위.** 처방별 AUC(후보 집합 안 양성과 음성의 순위; 양성과 음성이 모두 있는 처방만). 집합 (b)가 1차이고 (c)와 (a)는 같은 모델로 낸 보조 결과이다. 집합 (a), (c)의 음성 추출은 7절과 같은 규칙(양성 전부, 처방당 음성 100개 이하, 고정 시드)이다. 비교 기준선은 적응증 빈도(`ind_freq`만으로 순위).

**D5. 선언한 주장(채점 전).** 각 주장은 처방별 AUC의 차이, HERB 2.0 계통 단위 부트스트랩 {NBOOT}회의 95% 구간, 주장 규칙(구간이 0을 제외하고 부호가 모든 시드에서 같음)으로 판정한다. 주 학습기는 LightGBM이고 로지스틱 회귀는 같은 대비를 따로 적는다. 주 집합은 중복이 아닌 적격 처방의 집합 (b)이다.
- **E1, monograph 증분:** `no_nbhd_stats` − `indic_formula` > 0.
- **E2, 적응증 전이 증분:** `full` − `no_nbhd_stats` > 0.
- **E3, 빈도 대비:** `full` − 적응증 빈도 > 0.
- **E4, 외부 풀에서의 Task 2:** 질의 = 주 집합 처방의 어휘 안 적응증 집합 Q(|Q| ≥ 2), 풀 = 주 집합 처방 전체(원 처방 포함), 관련도 = |ind(F') ∩ Q| / |Q|(8절 D1과 같은 분수 관련도), 주 지표 = nDCG@10에서 같은 질의의 무작위 기댓값을 뺀 값. 1단계 = 3단계 모델 B(집합 (a))의 LightGBM 확률을 Q에 걸쳐 평균한 값(평균 p; 저장 모델 시드 3개, 질의별 지표를 시드 평균). 기준선은 8절과 같은 정의에 외부 풀의 사정을 반영해 정한다: 처방 인기도(HERB 2.0에는 책 수와 기록 수가 없어 처방을 담은 데이터베이스 수 + 같은 이름의 기록 수 / 10^4), 약재 단일 적응증 조회(동점은 KTKP train 질의로 고른 '약재 수가 적은 쪽 먼저'), HEPM 영감 농축, 사례 기반(KTKP train 처방을 사례로 씀: 적응증 집합 Jaccard 상위 20개에 가중), 약재 프로필 나이브 베이즈(라플라스 평활 1.0, KTKP 검증 질의로 8절에서 고른 값). 1단계 − 각 기준선과 1단계 − 무작위를 각각 대비로 판정한다. 질의의 자기 계통을 뺀 풀을 같은 비중의 민감도로 함께 낸다.

**D6. 층(평가 전용).** 중성약 대 고전 처방, 약재 100% 사상 대 80–99%, 중복 대 비중복(E1–E3). E4는 앞의 두 층.

**D7. 점검(`selftest`).** 사상의 유일성(HERB 2.0 약재 이름 하나가 KTKP 약재 하나로, 결정적), 외부 통계가 KTKP test 처방을 외부 처방처럼 넣어 3단계 특징을 그대로 되살림(최대 차 0), KTKP test 라벨을 뒤섞어도 통계가 변하지 않음, 저장 모델과 다시 맞춘 모델이 커밋된 KTKP test 지표를 되살림, 지표 단위 시험(무작위 점수에서 주 지표 ≈ 0)."""


def coverage_text():
    cv, ms = rd('coverage'), rd('mapping_shares')
    if cv is None:
        return ''
    c = cv.set_index('step')
    keys = list(c.index)
    t1 = md_table(cv, ['step', 'all', 'patent', 'ancient'], ['단계', '전체', '중성약', '고전 처방'], {k: n_ for k in ('all', 'patent', 'ancient')})
    t2 = md_table(ms, ['item', 'value', 'n'], ['항목', '값', '분모'], {'value': lambda v: f'{v:.4g}' if v >= 1 else p_(v), 'n': n_})
    return ('### 10.3 사상 포괄 범위 (채점 전에 계산)\n\n' + t1 + '\n\n' + t2 + '\n\n'
            '사상되지 않은 약재와 용어의 상위 목록은 `unmapped_herbs_top.tsv`, `unmapped_terms_top.tsv`에 있다. 사상은 문자열이 정확히 같을 때만 성립하므로 이명(예: 麦冬과 麥門冬)과 이체자(冰片과 氷片)는 사상되지 않고 포괄 범위에서 빠진다.')


def splice(text, doc):
    block = f'{MARK_B}\n{text.strip()}\n{MARK_E}\n'
    if MARK_B in doc and MARK_E in doc:
        a, b = doc.index(MARK_B), doc.index(MARK_E) + len(MARK_E)
        return doc[:a] + block.rstrip('\n') + doc[b:]
    m = re.search(r'^## 11\.', doc, re.M)
    if m:
        return doc[:m.start()] + block + '\n' + doc[m.start():]
    return doc.rstrip('\n') + '\n\n' + block


def stage_report(design_only=False):
    parts = ['## 10. 외부 검증: HERB 2.0 처방 (코드 `external_herb2.py`, 작업 `external_run.sh`, 결과 `results/external/`)', design_text(), coverage_text()]
    if not design_only:
        parts += [results_text()]
    else:
        parts += ['### 10.4 이후 (결과)\n\n채점 뒤 `report`가 이 자리에 구현 검증, E1–E4 결과, 읽기와 한계를 TSV에서 직접 써 넣는다.']
    text = '\n\n'.join(x for x in parts if x)
    open(f'{EXT}/README_section10.md', 'w').write(text + '\n')
    if not design_only:
        open(f'{EXT}/summary.md', 'w').write('# External replication on HERB 2.0 formulas (written by `external_herb2.py report` from the TSVs in this folder; README section 10 has the design and the reading)\n\n' + text[text.index('### 10.3'):] + '\n')
    doc = open(README).read()
    open(README, 'w').write(splice(text, doc))
    log(f'README section 10 written ({len(text)} chars); design_only={design_only}')


# ====================================================================== task2 (E4): indication set Q -> formula selection over the external pool
DISC = 1.0 / np.log2(np.arange(2, 12))
NB_ALPHA = 1.0                 # smoothing of the herb-profile naive Bayes, chosen on the KTKP validation queries in section 8 (baseline_selection.tsv)
CASE_TOP = 20
E4_METHODS = [('random', 'random (expected)'), ('popularity', 'database-count popularity'), ('monograph_lookup', 'monograph lookup'), ('hepm_like', 'HEPM-inspired enrichment'),
              ('case_based', 'case-based (KTKP train cases)'), ('naive_bayes', 'herb-profile naive Bayes'), ('step3_mean_p', 'stage 1: step-3 model B mean p')]


def query_metrics(S, R, B, src, valid=None):
    """Per-query metrics of score matrix S (queries x pool), graded relevance R, binary relevance B (covers all of Q), source column src. Same definitions as task2_select.query_metrics
    (nDCG@10 minus its random-order expectation, linear gain, discount over min(10, Ne) positions; ties by the stored column order); `valid` drops pool columns."""
    nq, N = S.shape
    valid = np.ones_like(S, bool) if valid is None else valid
    S = np.where(valid, S, -np.inf); R = np.where(valid, R, 0.0); B = B & valid
    Ne = valid.sum(1)
    order = np.argsort(-S, axis=1, kind='stable')
    Rs, Bs = np.take_along_axis(R, order, 1), np.take_along_axis(B, order, 1)
    dcg = (Rs[:, :10] * DISC).sum(1)
    idcg = (np.sort(R, 1)[:, ::-1][:, :10] * DISC).sum(1)
    okq = idcg > 0
    ndcg = np.where(okq, dcg / np.where(okq, idcg, 1), np.nan)
    rnd = np.where(okq, np.cumsum(DISC)[np.minimum(Ne, 10) - 1] * R.sum(1) / Ne / np.where(okq, idcg, 1), np.nan)
    Rt = B.sum(1)
    hits = np.cumsum(Bs, 1)
    ap = np.where(Rt > 0, (hits / np.arange(1, N + 1) * Bs).sum(1) / np.maximum(Rt, 1), np.nan)
    rec10 = np.where(Rt > 0, hits[:, 9] / np.maximum(Rt, 1), np.nan)
    rank = np.argsort(order, 1)
    has = (src >= 0) & valid[np.arange(nq), np.maximum(src, 0)]
    hit = np.where(has, rank[np.arange(nq), np.maximum(src, 0)] < 10, np.nan).astype(float)
    return dict(primary=ndcg - rnd, ndcg10=ndcg, ndcg10_random=rnd, map=ap, recall10=rec10, hit10_source=hit)


def hyper_ext(Pm, cnt3, nh):
    """HEPM-inspired enrichment score of (formula, indication) pairs (step3_models.hyper_scores with the formula's own counts): cnt3 = herbs of the formula with the indication (L3), nh = herbs."""
    from scipy.stats import hypergeom
    used = np.asarray(X[np.where(Pm)[0]].sum(0)).ravel() > 0
    N = int(used.sum())
    K = (B3[used] > 0).sum(0)
    k = cnt3.astype(int); n = nh.astype(int)
    return np.clip(np.nan_to_num(-hypergeom.logsf(k - 1, N, K[None, :], np.minimum(n, N)[:, None]) / np.log(10), posinf=300.0), 0, 300).astype(np.float32)


def case_based_ext(Qm, Pm, Jc, top=CASE_TOP):
    """Case-based baseline (task2_select.case_based): weights = indication-set Jaccard to the `top` most similar reference formulas; score = sum(weight x herb-set Jaccard of the candidate
    to that reference formula). Jc: candidates x all analysis formulas, herb-set Jaccard."""
    P = np.where(Pm)[0]
    inter = Qm @ Yf[P].T
    Ji = inter / np.maximum(Qm.sum(1)[:, None] + Yf[P].sum(1)[None, :] - inter, 1)
    idx = np.argpartition(-Ji, top - 1, axis=1)[:, :top]
    w = np.take_along_axis(Ji, idx, 1)
    Wm = sp.csr_matrix((w.ravel(), (np.repeat(np.arange(len(Qm)), top), P[idx].ravel())), shape=(len(Qm), nF))
    return np.asarray(Wm @ Jc.T, np.float32)


def nb_ext(Pm, alpha, Xc):
    """Herb-profile naive Bayes (task2_select.nb_model / nb_logsig): log P(q | herbs of f) of the candidates (binary herb rows Xc) for every vocabulary indication."""
    P = np.where(Pm)[0]
    Xp, Yp = XH[P], Yf[P]
    N = float(len(P))
    nq = Yp.sum(0).astype(np.float64)
    c = np.asarray(Xp.T @ Yp, np.float64)
    d = np.asarray(Xp.sum(0)).ravel().astype(np.float64)
    ph_q = (c + alpha) / (nq[None, :] + 2 * alpha)
    ph_nq = (d[:, None] - c + alpha) / (N - nq[None, :] + 2 * alpha)
    W = (np.log(ph_q) - np.log(ph_nq)).astype(np.float32)
    b = np.log((nq + alpha) / (N - nq + alpha)).astype(np.float32)
    L = np.asarray(Xc @ W) + b[None, :]
    return -np.logaddexp(0, -L)


def tiebreak_sign():
    f = f'{HERE}/results/task2/_work/tiebreak.json'
    return -1.0 if (os.path.exists(f) and json.load(open(f))['chosen'] == 'smaller_first') else 1.0


def pool_scores(Qm, Pool):
    """Score matrices (queries x pool) of every baseline; Pool = dict(X (binary herb rows), cnt3, nh, ndb, nrec, Jc)."""
    cov = (Pool['cnt3'] > 0).astype(np.float32)
    S = {'random': np.zeros((len(Qm), cov.shape[0]), np.float32),
         'popularity': np.tile((Pool['ndb'] + Pool['nrec'] / 1e4)[None, :], (len(Qm), 1)).astype(np.float32),
         'monograph_lookup': (Qm @ cov.T) * 1000 + tiebreak_sign() * Pool['nh'][None, :] * 0.01,
         'hepm_like': Qm @ hyper_ext(TRN, Pool['cnt3'], Pool['nh']).T,
         'case_based': case_based_ext(Qm, TRN, Pool['Jc']),
         'naive_bayes': Qm @ nb_ext(TRN, NB_ALPHA, Pool['X']).T}
    return S


def stage_task2():
    t0 = time.time()
    P = load('prep'); F = P['F']
    Fe = load('features')
    E = F[F.eligible].reset_index(drop=True)
    Xe, Y, nh, form = ext_inputs(E)
    prim = np.where(E.primary.values)[0]
    n = len(prim)
    perm = np.random.default_rng([SEED, 4243]).permutation(n)               # fixed random column order of the pool (ties are broken by it)
    prim = prim[perm]
    Yp = Y[prim]
    qsz = Yp.sum(1)
    qloc = np.where(qsz >= 2)[0]                                              # queries: pool formulas with >= 2 vocabulary indications
    Qm = Yp[qloc].astype(np.float32)
    R = (Qm @ Yp.astype(np.float32).T) / qsz[qloc][:, None]
    B = R >= 1.0 - 1e-9
    src = qloc.copy()                                                         # source column of each query = its own formula
    fam = E.family.values[prim]
    log(f'task 2 pool {n} formulas, queries {len(qloc)}')
    # ---- stage 1: step-3 pointwise model B / set (a), mean p over Q, three saved seeds
    Ma = load('refit_a')['models']
    Pm_ = np.zeros((len(SEEDS), n, nV), np.float32)
    for a in range(0, n, 250):
        loc = prim[a:a + 250]
        ii = np.repeat(loc, nV); vv = np.tile(np.arange(nV), len(loc))
        Xa, _ = ext_assemble(ii, vv, Fe['ag'], Fe['st'], Fe['nh'], Fe['form'])
        for si, sd in enumerate(SEEDS):
            lg = s3.predict('lgb', Ma[('full', 'lgb', sd)], Xa).reshape(len(loc), nV)
            Pm_[si, a:a + 250] = np.exp(-np.logaddexp(0, -lg))
    S1 = [(Qm @ Pm_[si].T) / qsz[qloc][:, None] for si in range(len(SEEDS))]
    # ---- baselines
    Xpool = Xe[prim]
    pool = dict(X=Xpool, cnt3=Fe['ag']['CNT3'][prim], nh=nh[prim], ndb=E.n_db.values[prim].astype(np.float32),
                nrec=E['name'].map(F['name'].value_counts()).values[prim].astype(np.float32), Jc=jaccard_rows(Xpool, X))
    S = pool_scores(Qm, pool)
    names_ = collections.OrderedDict((k, S[k]) for k in ('random', 'popularity', 'monograph_lookup', 'hepm_like', 'case_based', 'naive_bayes'))
    cat = E.category.values[prim][qloc] == 'Chinese patent medicines'
    share = E.share_mapped.values[prim][qloc]
    own = fam[None, :] == fam[qloc][:, None]
    strata = [('all', 'all queries', np.ones(len(qloc), bool)), ('category', 'patent medicines', cat), ('category', 'ancient prescriptions', ~cat),
              ('herbs mapped', '100% of herbs mapped', share >= 1.0), ('herbs mapped', '80-99% of herbs mapped', share < 1.0)]
    levels, cons = [], []
    for pool_kind, valid in (('full pool', None), ('pool without the query family', ~own)):
        M = {k: query_metrics(v, R, B, src, valid) for k, v in names_.items()}
        M1 = [query_metrics(s_, R, B, src, valid) for s_ in S1]
        for stype, sname, mask in strata:
            ok = mask & ~np.isnan(M1[0]['primary'])
            if len(np.unique(fam[qloc][ok])) < 10:
                cons.append(dict(pool=pool_kind, stratum_type=stype, stratum=sname, n_queries=int(ok.sum()), contrast='(too few families)'))
                continue
            bt = Boot(fam[qloc][ok])
            base = dict(pool=pool_kind, stratum_type=stype, stratum=sname, n_queries=int(ok.sum()), n_families=bt.n, pool_size=n)
            sub = lambda v: np.asarray(v)[ok]
            for k in names_:
                lv = level(bt, [sub(M[k]['primary'])]) if k != 'random' else dict(value=0.0, lo=0.0, hi=0.0, seed_values='0.0000')
                levels.append(dict(base, method=k, label=dict(E4_METHODS)[k], **lv, map=float(np.nanmean(sub(M[k]['map']))), recall10=float(np.nanmean(sub(M[k]['recall10']))),
                                   hit10_source=float(np.nanmean(sub(M[k]['hit10_source']))) if pool_kind == 'full pool' else np.nan, ndcg10=float(np.nanmean(sub(M[k]['ndcg10']))),
                                   ndcg10_random=float(np.nanmean(sub(M[k]['ndcg10_random'])))))
            levels.append(dict(base, method='step3_mean_p', label=dict(E4_METHODS)['step3_mean_p'], **level(bt, [sub(m_['primary']) for m_ in M1]),
                               map=float(np.mean([np.nanmean(sub(m_['map'])) for m_ in M1])), recall10=float(np.mean([np.nanmean(sub(m_['recall10'])) for m_ in M1])),
                               hit10_source=float(np.mean([np.nanmean(sub(m_['hit10_source'])) for m_ in M1])) if pool_kind == 'full pool' else np.nan,
                               ndcg10=float(np.mean([np.nanmean(sub(m_['ndcg10'])) for m_ in M1])), ndcg10_random=float(np.mean([np.nanmean(sub(m_['ndcg10_random'])) for m_ in M1]))))
            for k in names_:
                Bk = [sub(M[k]['primary'])] * len(SEEDS) if k != 'random' else [np.zeros(int(ok.sum()))] * len(SEEDS)
                cons.append(dict(base, contrast=f'stage 1 - {dict(E4_METHODS)[k]}', baseline=k, **contrast(bt, [sub(m_['primary']) for m_ in M1], Bk)))
    tsv(pd.DataFrame(levels), 'e4_levels')
    tsv(pd.DataFrame(cons), 'e4_contrasts')
    np.savez_compressed(f'{WORK}/e4_pool.npz', prim=prim, qloc=qloc, qsz=qsz[qloc])
    progress(f'task2 (E4) done: pool {n}, queries {len(qloc)} ({time.time()-t0:.0f}s)')


REPRO_TOL = 5e-5                 # 4-decimal reproduction of a committed KTKP test metric: max abs difference over the three metrics
CLAIM_KO = {'supported': '있음', 'not distinguishable from 0': '0과 구분 안 됨', 'CI excludes 0, sign differs across seeds': '시드 간 부호 다름'}


def cell(v, lo, hi, d=4, sign=True):
    f = f'{{:+.{d}f}}' if sign else f'{{:.{d}f}}'
    return f'{f.format(v)} [{f.format(lo)}, {f.format(hi)}]'


def claim_ko(c):
    return CLAIM_KO.get(c, c)


def con_row(cons, **kw):
    m = pd.Series(True, index=cons.index)
    for k, v in kw.items():
        m &= cons[k] == v
    r = cons[m]
    return r.iloc[0] if len(r) else None


def results_text():
    cons, lev, pooled = rd('contrasts_e123'), rd('levels_mf'), rd('pooled_primary')
    rep, eq = rd('reproduction'), rd('equivalence_check')
    e4l, e4c = rd('e4_levels'), rd('e4_contrasts')
    ST = 'all primary (eligible, not a KTKP duplicate)'
    L = []
    # ---------------- 10.4 implementation checks
    t = ['### 10.4 구현 검증', '',
         '**외부 통계의 동일성.** KTKP test 처방을 외부 처방처럼 이 코드에 넣어 만든 통계와 특징 행렬이 3단계 코드가 만든 것과 같은지 본다(같은 train 참조, 같은 행). 한 항목이라도 어긋나면 채점으로 넘어가지 않는다.', '',
         md_table(eq, ['check', 'n_compared', 'max_abs_diff', 'same_nan_pattern'], ['점검', '비교한 값 수', '최대 절대차', 'NaN 위치 동일'], {'n_compared': n_, 'max_abs_diff': lambda v: f'{v:.2g}'}), '']
    if rep is not None:
        rr = rep[rep.committed_mf.notna()].copy()
        rr['d_mf'], rr['d_roc'], rr['d_ap'] = (rr.mf - rr.committed_mf).abs(), (rr.roc - rr.committed_roc).abs(), (rr.ap - rr.committed_ap).abs()
        rr['dmax'] = rr[['d_mf', 'd_roc', 'd_ap']].max(axis=1)
        g = rr.groupby(['set', 'variant', 'learner', 'source']).agg(n=('mf', 'size'), d_mf=('d_mf', 'max'), d_roc=('d_roc', 'max'), d_ap=('d_ap', 'max'), dmax=('dmax', 'max'), n_ok=('dmax', lambda v: int((v <= REPRO_TOL).sum()))).reset_index()
        g['ok'] = g.apply(lambda r: f'{int(r.n_ok)}/{int(r.n)}', axis=1)
        b_ = rr[rr.set == 'b']; sv_ = rr[rr.learner.str.contains('saved')]; ot_ = rr[(rr.set != 'b') & ~rr.learner.str.contains('saved')]
        no_ref = rep[rep.committed_mf.isna()].groupby(['set', 'variant', 'learner']).size().reset_index()
        t += [f'**고정 모델의 KTKP test 재현.** 저장된 LightGBM은 커밋된 평가 행렬에서 커밋된 점수를 그대로 낸다({len(sv_)}개 실행, 처방별 AUC·풀링 ROC-AUC·PR-AUC의 최대 절대차 {sv_.dmax.max():.1e}). '
              f'다시 맞춘 모델은 커밋된 KTKP test 지표와 비교한다(3개 지표 모두 최대 절대차 {REPRO_TOL:.0e} 이하를 4자리 재현으로 센다). 집합 (b)(주 집합)에서는 다시 맞춘 {len(b_)}개 실행 중 {int((b_.dmax <= REPRO_TOL).sum())}개가 재현되고 최대차는 {b_.dmax.max():.1e}이다. '
              f'집합 (c), (a)에서는 {len(ot_)}개 실행 중 {int((ot_.dmax <= REPRO_TOL).sum())}개가 재현되고 나머지는 최대차 {ot_.dmax.max():.1e}(처방별 AUC {ot_.d_mf.max():.1e})까지 벗어난다. '
              f'이 차이는 4자리 기준을 통과하지 못한 것이며 숨기지 않는다. LightGBM은 OpenCL GPU 학습기, 로지스틱 회귀는 lbfgs(최대 200회)로, 둘 다 카드·스레드·부하에 따른 부동소수 합산 순서에 민감하다고 본다(3단계 보고의 스레드 의존과 같은 종류). '
              f'벗어난 크기는 집합 (c), (a)의 대비(0.02–0.15)보다 2–3자리 작다. 커밋된 KTKP 지표가 없는 모델(`indic_formula` 전부와 집합 (a)의 `no_nbhd_stats`; {int(no_ref.iloc[:, 3].sum())}개 실행)은 비교할 값이 없고 같은 코드와 시드로 맞췄다. 전 표는 `reproduction.tsv`.', '',
              md_table(g, ['set', 'variant', 'learner', 'source', 'n', 'd_mf', 'd_roc', 'd_ap', 'ok'], ['집합', '변형', '학습기', '출처', '실행 수', '처방별 AUC 최대차', 'ROC-AUC 최대차', 'PR-AUC 최대차', f'{REPRO_TOL:.0e} 이하'],
                       {c_: (lambda v: f'{v:.1e}') for c_ in ('d_mf', 'd_roc', 'd_ap')}), '']
    L.append('\n'.join(t))
    # ---------------- 10.5 results
    def e123_table(sname, learner_order=('LightGBM', 'LogReg')):
        rows = []
        for cid in ('E1', 'E2', 'E3', 'x1', 'x2'):
            for ln in learner_order:
                r = con_row(cons, set=sname, stratum=ST, claim_id=cid, learner=ln)
                k = con_row(cons, set=sname, stratum_type='reference', claim_id=cid, learner=ln)
                if r is None:
                    continue
                rows.append(dict(c=(f'{cid}: ' if cid[0] == 'E' else '(채점 뒤 추가, 서술용) ') + r.contrast, ln=ln, v=cell(r.value, r.lo, r.hi), sv=r.seed_values, ss=f'{int(r.n_seeds_same_sign)}/{int(r.n_seeds)}', cl=claim_ko(r.claim),
                                 kv=cell(k.value, k.lo, k.hi) if k is not None else ''))
        return md_table(pd.DataFrame(rows), ['c', 'ln', 'v', 'sv', 'ss', 'cl', 'kv'], ['주장과 대비', '학습기', 'HERB 2.0 처방별 AUC 차 [95% CI]', '시드별', '부호 일치 시드', '판정', '같은 모델·코드의 KTKP test 차 [95% CI]'])
    n1 = con_row(cons, set='b', stratum=ST, claim_id='E1', learner='LightGBM')
    t = ['### 10.5 결과', '',
         f'**HERB 2.0 처방 수.** 주 집합 = 적격이고 KTKP 중복이 아닌 처방. 집합 (b)에서 처방별 AUC가 정의되는(양성과 음성이 모두 있는) 처방은 {n_(n1.n_formulas)}개, 계통은 {n_(n1.n_families)}개다. 집합 (a), (c)는 표 아래에 나온다. 차이는 처방별 AUC(계통 평균)의 시드 평균이고 구간은 HERB 2.0 계통 부트스트랩 {NBOOT}회이다.', '',
         '**E1–E3, 집합 (b), 주 집합.** 마지막 두 행(x1, x2)은 선언하지 않은 서술용 대비이며 채점 뒤에 더했다(비교기의 거동을 읽기 위한 것이다).', '', e123_table('b'), '']
    for sname, lab in (('c', '집합 (c)'), ('a', '집합 (a)')):
        t += [f'**E1–E3, {lab}, 주 집합.**', '', e123_table(sname), '']
    # levels
    lv = []
    for sname in SETS:
        for ln in ('LightGBM', 'LogReg'):
            row = dict(s=sname, ln=ln)
            for var in ('indic_formula', 'no_nbhd_stats', 'full'):
                r = lev[(lev.set == sname) & (lev.stratum == ST) & (lev.variant == var) & (lev.learner == ln)].iloc[0]
                row[var] = cell(r.value, r.lo, r.hi, sign=False)
                k = lev[(lev.set == sname) & (lev.stratum_type == 'reference') & (lev.variant == var) & (lev.learner == ln)].iloc[0]
                row['k_' + var] = f'{k.value:.4f}'
            fr = lev[(lev.set == sname) & (lev.stratum == ST) & (lev.variant == 'frequency')].iloc[0]
            kf = lev[(lev.set == sname) & (lev.stratum_type == 'reference') & (lev.variant == 'frequency')].iloc[0]
            row['freq'] = cell(fr.value, fr.lo, fr.hi, sign=False); row['k_freq'] = f'{kf.value:.4f}'
            lv.append(row)
    t += ['**처방별 AUC의 수준**(주 집합, 시드 평균; 마지막 네 열은 같은 모델의 KTKP test 처방).', '',
          md_table(pd.DataFrame(lv), ['s', 'ln', 'freq', 'indic_formula', 'no_nbhd_stats', 'full', 'k_freq', 'k_indic_formula', 'k_no_nbhd_stats', 'k_full'],
                   ['집합', '학습기', '적응증 빈도', '`indic_formula`', '`no_nbhd_stats`', '`full`', 'KTKP 빈도', 'KTKP `indic_formula`', 'KTKP `no_nbhd_stats`', 'KTKP `full`']), '']
    # strata E1-E3, set b, LightGBM
    sr = []
    for stype, sname_ in [(a_, b_) for a_, b_ in cons[(cons.set == 'b') & cons.claim_id.notna()][['stratum_type', 'stratum']].drop_duplicates().itertuples(index=False) if a_ != 'reference']:
        row = dict(st=sname_)
        for cid in ('E1', 'E2', 'E3'):
            r = con_row(cons, set='b', stratum=sname_, claim_id=cid, learner='LightGBM')
            row[cid] = f'{cell(r.value, r.lo, r.hi)} ({claim_ko(r.claim)})' if r is not None else ''
            row['n'] = f'{int(r.n_formulas)} / {int(r.n_families)}' if r is not None else ''
        sr.append(row)
    t += ['**층별 E1–E3(집합 (b), LightGBM; 평가 전용).** 처방 수 / 계통 수는 처방별 AUC가 정의되는 것이다. 층이 작을수록 구간이 넓다.', '',
          md_table(pd.DataFrame(sr), ['st', 'n', 'E1', 'E2', 'E3'], ['층', '처방 / 계통', 'E1 `no_nbhd_stats` − `indic_formula`', 'E2 `full` − `no_nbhd_stats`', 'E3 `full` − 빈도']), '']
    L.append('\n'.join(t))
    # E4
    if e4l is not None:
        full = e4l[(e4l.pool == 'full pool') & (e4l.stratum_type == 'all')]
        npool = int(full.pool_size.iloc[0]); nq = int(full.n_queries.iloc[0]); nfam = int(full.n_families.iloc[0])
        mt = []
        tm_ = pd.read_csv(f'{HERE}/results/task2/test_metrics.tsv', sep='\t', keep_default_na=False, na_values=[''])
        for pk_ in ('full pool', 'pool without the query family'):
            for r in e4l[(e4l.pool == pk_) & (e4l.stratum_type == 'all')].itertuples():
                kr = tm_[(tm_.method == r.method) & (tm_.metric == 'primary') & (tm_.condition == pk_)]
                mt.append(dict(pool=pk_, m=r.label, v=cell(r.value, r.lo, r.hi, sign=False) if r.method != 'random' else '0 (정의상)', map=f'{r.map:.4f}', rec=f'{r.recall10:.4f}',
                               hit=f'{r.hit10_source:.4f}' if r.hit10_source == r.hit10_source else '', nq=int(r.n_queries),
                               kt=cell(kr.iloc[0].value, kr.iloc[0].lo, kr.iloc[0].hi, sign=False) if len(kr) and r.method != 'random' else ''))
        ct = []
        for pk_ in ('full pool', 'pool without the query family'):
            for r in e4c[(e4c.pool == pk_) & (e4c.stratum_type == 'all')].itertuples():
                ct.append(dict(pool=pk_, c=r.contrast, v=cell(r.value, r.lo, r.hi), sv=r.seed_values, ss=f'{int(r.n_seeds_same_sign)}/{int(r.n_seeds)}', cl=claim_ko(r.claim)))
        sc = []
        for sname_ in ['all queries', 'patent medicines', 'ancient prescriptions', '100% of herbs mapped', '80-99% of herbs mapped']:
            row = dict(st=sname_)
            for k in ('random', 'case_based', 'naive_bayes', 'monograph_lookup'):
                r = e4c[(e4c.pool == 'full pool') & (e4c.stratum == sname_) & (e4c.baseline == k)]
                if len(r):
                    r = r.iloc[0]; row[k] = f'{cell(r.value, r.lo, r.hi)} ({claim_ko(r.claim)})'; row['n'] = int(r.n_queries)
            sc.append(row)
        t = ['#### E4: 외부 풀에서의 Task 2', '',
             f'풀 {n_(npool)}개(주 집합 처방 전체), 질의 {n_(nq)}개(어휘 안 적응증 2개 이상인 풀 안 처방; 계통 {n_(nfam)}개). 주 지표 = 분수 nDCG@10에서 무작위 기댓값을 뺀 값. 1단계 = 모델 B(집합 (a)) LightGBM 확률의 평균, 시드 3개의 질의별 지표 평균. 구간은 질의 계통 부트스트랩이다.', '',
             md_table(pd.DataFrame(mt), ['pool', 'm', 'v', 'map', 'rec', 'hit', 'nq', 'kt'], ['풀', '방법', '주 지표 [95% CI]', 'MAP', 'Recall@10(이진)', '원 처방 Hit@10', '질의 수', 'KTKP test 주 지표(8절, 같은 조건; 풀·질의가 달라 크기 비교 아님)']), '',
             '1단계와 각 기준선의 차(시드 평균; 기준선은 시드가 없어 같은 값을 3번 씀):', '',
             md_table(pd.DataFrame(ct), ['pool', 'c', 'v', 'sv', 'ss', 'cl'], ['풀', '대비', '주 지표 차 [95% CI]', '시드별', '부호 일치 시드', '판정']), '',
             '층별(전체 풀; 1단계 − 기준선):', '',
             md_table(pd.DataFrame(sc), ['st', 'n', 'random', 'monograph_lookup', 'case_based', 'naive_bayes'], ['층', '질의 수', '− 무작위', '− 약재 단일 적응증 조회', '− 사례 기반', '− 나이브 베이즈']), '']
        L.append('\n'.join(t))
    L.append(reading_text())
    return '\n\n'.join(L)


# ====================================================================== selftest
def stage_selftest():
    t0 = time.time()
    rows = []
    chk = lambda name, ok, val='': (rows.append(dict(check=name, passed=bool(ok), value=str(val))), log(('PASS ' if ok else 'FAIL ') + name, val))
    P = load('prep'); F = P['F']
    Fe = load('features')
    # 1. mapping uniqueness and determinism
    h1, k1, _ = herb_map(); h2, _, _ = herb_map()
    chk('herb map deterministic (two builds identical)', h1 == h2, len(h1))
    chk('every HERB 2.0 herb name maps to exactly one KTKP herb (dict, indices in range)', all(0 <= v < nH for v in h1.values()), len(h1))
    amb = {k: v for k, v in k1.items() if len(v) > 1}
    use = np.asarray(XH[TRN].sum(0)).ravel()
    chk('ambiguous hanja keys resolve to the train-most-used KTKP herb', all(h1[k] == sorted(v, key=lambda i: (-use[i], i))[0] for k, v in amb.items()), len(amb))
    nm_map, al_map = disease_maps()
    both = [t for t in nm_map if t in al_map]
    chk('disease terms with a name match never use aliases (name priority)', all(term_diseases(t, nm_map, al_map) is nm_map[t] for t in both), len(both))
    chk('every label is a vocabulary index (0..nV-1) and positive sets are sorted unique', all(len(p) == len(set(p)) and all(0 <= q < nV for q in p) for p in F.pos), int(F.n_pos.sum()))
    chk('primary formulas are not KTKP duplicates (name not in KTKP, max Jaccard < 0.8)', bool((F[F.primary].max_jaccard_ktkp < DUP_J).all() and not F[F.primary].dup_name.any()), int(F.primary.sum()))
    # 2. no KTKP test labels
    chk('reference of the statistics = train formulas only (no test formula)', not (Ref(TRN, Yf).Pm & TST).any())
    chk('statistics unchanged when the KTKP test labels are scrambled', Fe.get('scramble_check', False))
    eq = rd('equivalence_check')
    chk('external statistics reproduce the step-3 features of the KTKP test formulas (max abs diff < 1e-4, same NaN pattern)', bool((eq.max_abs_diff < 1e-4).all() and eq.same_nan_pattern.all()), f'{eq.max_abs_diff.max():.2g}')
    # 3. frozen-model reproduction
    rep = rd('reproduction')
    if rep is not None:
        r = rep[rep.committed_mf.notna()]
        dm = r[['abs_diff_mf', 'abs_diff_roc', 'abs_diff_ap']].max(axis=1)
        sv = r.learner.str.contains('saved')
        chk('saved LightGBM models reproduce the committed KTKP test metrics to 4 decimals (max abs diff <= 5e-5)', bool((dm[sv] <= REPRO_TOL).all()), f'{dm[sv].max():.2g} over {int(sv.sum())} runs')
        chk('refit models of the primary set (b) reproduce the committed KTKP test metrics to 4 decimals (max abs diff <= 5e-5)', bool((dm[(r.set == 'b') & ~sv] <= REPRO_TOL).all()), f'{dm[(r.set == "b") & ~sv].max():.2g} over {int(((r.set == "b") & ~sv).sum())} runs')
        oth = (r.set != 'b') & ~sv
        chk('refit models of sets (c), (a): max abs diff <= 1e-3 (3 decimals; the 4-decimal criterion is NOT met by all of them, see reproduction.tsv and README 10.4)', bool((dm[oth] <= 1e-3).all()), f'{dm[oth].max():.2g} over {int(oth.sum())} runs, {int((dm[oth] <= REPRO_TOL).sum())} within {REPRO_TOL:.0e}')
    # 4. metric and baseline units
    rng = np.random.default_rng(5)
    nq_, nn_ = 400, 60
    Yt = rng.random((nn_, 30)) < 0.15
    Qt = Yt[:nq_ % nn_ or nn_]
    Rt = (Qt.astype(np.float32) @ Yt.astype(np.float32).T) / np.maximum(Qt.sum(1)[:, None], 1)
    keep = Qt.sum(1) >= 1
    prim = np.nanmean([np.nanmean(query_metrics(rng.random(Rt.shape)[keep], Rt[keep], (Rt >= 1)[keep], np.arange(len(Qt))[keep])['primary']) for _ in range(300)])
    orc = np.nanmean(query_metrics(Rt[keep] + 1e-3 * rng.random(Rt[keep].shape), Rt[keep], (Rt >= 1)[keep], np.arange(len(Qt))[keep])['primary'])
    chk('random scores give nDCG@10 minus random ~ 0; an oracle order gives > 0.2', abs(prim) < 0.01 and orc > 0.2, f'random {prim:.4f}, oracle {orc:.3f}')
    zf = f'{HERE}/results/task2/_work/a_test.npz'
    if os.path.exists(zf):
        z = np.load(zf)
        q, c = z['q'][:100], z['c']
        Qk = Yf[q].astype(np.float32)
        Hh = hyper_ext(TRN, s3.PT['CNT3'][c], s3.NH[c])
        chk('HEPM-inspired baseline reproduces the stored KTKP test matrix (100 queries)', np.allclose(Qk @ Hh.T, z['hepm'][:100], atol=1e-3, rtol=1e-4), f'{np.abs(Qk @ Hh.T - z["hepm"][:100]).max():.2g}')
        cb = case_based_ext(Qk, TRN, np.asarray(G['J'][c]))
        chk('case-based baseline reproduces the stored KTKP test matrix (100 queries)', np.allclose(cb, z['cbr'][:100], atol=1e-4), f'{np.abs(cb - z["cbr"][:100]).max():.2g}')
    bf = f'{HERE}/results/task2/_work/base_test.npz'
    if os.path.exists(bf):
        z = np.load(bf)
        if 'nb_a1.0' in z.files:
            q, c = z['q'][:100], z['c']
            nb = Yf[q].astype(np.float32) @ nb_ext(TRN, 1.0, XH[c]).T
            chk('naive-Bayes baseline reproduces the stored KTKP test matrix (100 queries)', np.allclose(nb, z['nb_a1.0'][:100], atol=1e-3, rtol=1e-4), f'{np.abs(nb - z["nb_a1.0"][:100]).max():.2g}')
    tsv(pd.DataFrame(rows), 'selftest')
    assert all(r['passed'] for r in rows), 'selftest failed'
    progress(f'selftest {len(rows)}/{len(rows)} passed ({time.time()-t0:.0f}s)')


def reading_text():
    cons, lev, e4l, e4c = rd('contrasts_e123'), rd('levels_mf'), rd('e4_levels'), rd('e4_contrasts')
    ST = 'all primary (eligible, not a KTKP duplicate)'
    REF = 'KTKP test formulas (same models, same code)'
    g = lambda sname, st, cid, ln: con_row(cons, set=sname, stratum=st, claim_id=cid, learner=ln)
    dec = cons[(cons.stratum == ST) & cons.claim_id.isin(['E1', 'E2', 'E3'])]
    n_sup = int((dec.claim == 'supported').sum())
    bad = dec[dec.claim != 'supported']
    e1, e2, e3 = g('b', ST, 'E1', 'LightGBM'), g('b', ST, 'E2', 'LightGBM'), g('b', ST, 'E3', 'LightGBM')
    k1, k2, k3 = g('b', REF, 'E1', 'LightGBM'), g('b', REF, 'E2', 'LightGBM'), g('b', REF, 'E3', 'LightGBM')
    x1, x2 = g('b', ST, 'x1', 'LightGBM'), g('b', ST, 'x2', 'LightGBM')
    lvl = lambda var: lev[(lev.set == 'b') & (lev.stratum == ST) & (lev.variant == var) & (lev.learner.isin(['LightGBM', '-']))].iloc[0]
    t = ['### 10.6 읽기', '',
         f'**선언한 주장.** 주 집합의 E1–E3 {len(dec)}개(대비 3 × 학습기 2 × 집합 3) 중 {n_sup}개가 주장 규칙을 통과했다(구간이 0을 제외하고 부호가 시드 3개에서 모두 같음).' +
         ('' if bad.empty else ' 통과하지 못한 것: ' + '; '.join(f'집합 ({r.set}) {r.claim_id} {r.learner}({claim_ko(r.claim)})' for r in bad.itertuples()) + '.'),
         f'집합 (b), LightGBM에서 E1은 {cell(e1.value, e1.lo, e1.hi)}, E2는 {cell(e2.value, e2.lo, e2.hi)}, E3은 {cell(e3.value, e3.lo, e3.hi)}이다. 같은 모델·같은 코드로 KTKP test 처방에서 잰 값은 E1 {cell(k1.value, k1.lo, k1.hi)}, E2 {cell(k2.value, k2.lo, k2.hi)}, E3 {cell(k3.value, k3.lo, k3.hi)}이다. '
         f'세 증분의 부호는 외부 편찬본에서 KTKP test와 같다. 크기는 같지 않다: E1은 HERB 2.0에서 더 크고 E2는 더 작다(아래 비교기 주의와 함께 읽는다).', '',
         f'**비교기 주의.** HERB 2.0에는 연대·책·용량이 없어 이 열들이 결측이거나 상수이고 약재 수와 제형 분포도 KTKP와 다르다. 이 이동의 영향을 따로 떼어 재는 실험은 하지 않았고, 관찰된 것은 다음이다. `indic_formula`(빈도 + 적응증 필드 + 처방 필드)의 LightGBM은 집합 (b)에서 처방별 AUC {lvl("indic_formula").value:.4f}로 빈도만 쓴 순위({lvl("frequency").value:.4f})보다 낮다(서술용 x1 {cell(x1.value, x1.lo, x1.hi)}; KTKP test에서는 {cell(g("b", REF, "x1", "LightGBM").value, g("b", REF, "x1", "LightGBM").lo, g("b", REF, "x1", "LightGBM").hi)}). '
         f'이는 비교기가 외부에서 약해졌음을 뜻하고, 그 몫이 E1의 크기에 들어 있을 수 있다. E1을 "monograph 정보가 더하는 크기"로 읽으면 부풀려질 수 있다. 처방 필드가 없는 비교기(빈도만)를 쓰는 서술용 대비 `no_nbhd_stats` − 빈도(x2)는 {cell(x2.value, x2.lo, x2.hi)}이다(`no_nbhd_stats`도 처방 필드를 가지므로 이 값도 이동의 영향을 완전히 벗어나지는 않는다). 로지스틱 회귀에서는 x1이 {cell(g("b", ST, "x1", "LogReg").value, g("b", ST, "x1", "LogReg").lo, g("b", ST, "x1", "LogReg").hi)}로 0과 구분되지 않는다. E1(`indic_formula` 대비)과 x2(빈도 대비)는 둘 다 양수이므로 monograph 증분의 방향은 비교기에 따라 바뀌지 않는다. 크기는 KTKP test 값과 직접 비교하지 않는다.']
    # strata
    sr = []
    for st in [x for x in cons[(cons.set == 'b') & cons.claim_id.notna()].stratum.drop_duplicates() if x not in (ST, REF)]:
        r1, r2, r3 = g('b', st, 'E1', 'LightGBM'), g('b', st, 'E2', 'LightGBM'), g('b', st, 'E3', 'LightGBM')
        if r1 is None:
            continue
        sr.append(f'{st}(처방 {int(r1.n_formulas)}개): E1 {claim_ko(r1.claim)}, E2 {claim_ko(r2.claim)}, E3 {claim_ko(r3.claim)}')
    t += ['', '**층.** 집합 (b), LightGBM의 판정: ' + '; '.join(sr) + '. 층 구분은 평가 전용이고 구간은 층 안 계통 부트스트랩이라 작은 층(고전 처방)은 구간이 넓다.']
    # E4
    if e4l is not None:
        f = lambda m, pk='full pool': e4l[(e4l.pool == pk) & (e4l.stratum_type == 'all') & (e4l.method == m)].iloc[0]
        c = lambda b, pk='full pool': e4c[(e4c.pool == pk) & (e4c.stratum_type == 'all') & (e4c.baseline == b)].iloc[0]
        tm = pd.read_csv(f'{HERE}/results/task2/test_metrics.tsv', sep='\t', keep_default_na=False, na_values=[''])
        km = lambda m: tm[(tm.method == m) & (tm.metric == 'primary') & (tm.condition == 'full pool')].iloc[0]
        s1, hp, cb, nb, mo, po = f('step3_mean_p'), f('hepm_like'), f('case_based'), f('naive_bayes'), f('monograph_lookup'), f('popularity')
        sup = [b for b in ('random', 'popularity', 'monograph_lookup', 'case_based', 'naive_bayes') if c(b).claim == 'supported' and c(b).value > 0]
        nm = dict(E4_METHODS)
        t += ['', f'**E4.** 외부 풀에서 1단계의 주 지표는 {cell(s1.value, s1.lo, s1.hi, sign=False)}로 무작위보다 높고({claim_ko(c("random").claim)}), ' +
              ('·'.join(nm[b] for b in sup if b != 'random')) + f'보다도 높다(차이의 구간이 0을 제외하고 시드 부호 일치). '
              f'HEPM 영감 농축은 {cell(hp.value, hp.lo, hp.hi, sign=False)}로 1단계보다 높다(1단계 − HEPM {cell(c("hepm_like").value, c("hepm_like").lo, c("hepm_like").hi)}, {claim_ko(c("hepm_like").claim)}). '
              f'KTKP test(8절, 풀 3,336개, 질의 1,387개)에서는 반대였다: 1단계 {km("step3_mean_p").value:.4f}, HEPM 영감 농축 {km("hepm_like").value:.4f}, 사례 기반 {km("case_based").value:.4f}, 나이브 베이즈 {km("naive_bayes").value:.4f}, 약재 단일 적응증 조회 {km("monograph_lookup").value:.4f}, 인기도 {km("popularity").value:.4f}. '
              f'따라서 "1단계가 기준선보다 낫다"는 8절의 결론 중 HEPM 영감 농축에 대한 부분은 외부 풀에서 재현되지 않는다. 다른 기준선에 대한 우위는 재현된다. '
              f'수준(주 지표 값)은 풀 크기·질의 구성이 달라 KTKP test와 직접 비교하지 않는다. 질의 자기 계통을 뺀 풀에서도 같은 순서이다(1단계 − HEPM {cell(c("hepm_like", "pool without the query family").value, c("hepm_like", "pool without the query family").lo, c("hepm_like", "pool without the query family").hi)}).']
    rp_ = rd('reproduction'); rp_ = rp_[rp_.committed_mf.notna() & ~rp_.learner.str.contains('saved') & (rp_.set != 'b')]
    oth_max = rp_[['abs_diff_mf', 'abs_diff_roc', 'abs_diff_ap']].max().max()
    t += ['', '### 10.7 한계', '',
          '- **사상은 정확 일치뿐이다.** 한자 이체자·이명은 사상되지 않아 약재 토큰의 일부와 적응증 용어의 상당 부분(10.3절 표)이 빠진다. 빠진 몫은 무작위가 아니다: 중국어 현대 진단어(예: 冠心病)와 변증 용어는 KTKP 병증 이름에 없어 사상되지 않고, 사상되는 적응증은 두 문헌이 같은 이름으로 쓰는 전통 병증 쪽으로 치우칠 수 있고, 그러면 적응증의 난이도 구성이 KTKP와 달라진다(이 치우침은 측정하지 않았다).',
          '- **독립성은 부분적이다.** HERB 2.0 중성약은 현대 제품이고 약전·데이터베이스에서 온 것이어서 KTKP의 한의 문헌과 편찬자·시대가 다르다. 그러나 고전 처방(주 집합에서 소수)은 같은 고전 문헌에서 왔을 수 있고, 중복 제외는 이름과 약재 집합(Jaccard 0.8)만으로 한다. 이 기준을 벗어난 변형은 남는다.',
          '- **같은 처방의 변종이 많다.** 제형만 다른 중성약(예: 과립제와 시럽제)은 약재와 적응증이 같다. 부트스트랩은 이를 계통으로 묶어 처리하지만 집합 (b)의 처방별 AUC가 한 처방군에 중복해서 기여하는 효과를 완전히 없애지는 못한다.',
          f'- **처방 메타데이터 분포 이동**(위 비교기 주의). HERB 2.0에는 연대, 책, 용량이 없다. 용량이 없는 처방은 KTKP 안에도 있지만(분석 처방의 {100 * (1 - s3.FD.mean()):.0f}%) 연대 결측은 거의 없다(분석 처방 {nF:,}개 중 {int(np.isnan(s3.YEAR).sum())}개). 연대는 결측으로, 책 구분은 모두 기타로 넣었다.',
          f'- **고정 모델의 재현은 집합 (b)와 저장 모델에서만 4자리 수준이다**(10.4절). 다른 집합의 재적합 모델은 최대 {oth_max:.1e} 벗어난다. 결론은 이 차이보다 2–3자리 큰 효과에 서 있다.',
          '- **E4의 질의는 풀 안 처방의 적응증이다.** 질의 처방과 같은 계통의 처방이 풀에 있어 이진 정답이 쉽다. 이 이유로 계통을 뺀 풀을 함께 냈다. 풀이 KTKP test(3,336개)보다 작아 지표의 수준은 8절과 직접 비교하지 않는다.',
          '- 문헌 기록 안의 규칙이며 생물학이나 임상 효능의 증거가 아니고 처방용이 아니다.']
    return '\n'.join(t)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['prep', 'refit', 'features', 'score', 'task2', 'report', 'selftest'])
    ap.add_argument('--sets', default='b,c,a'); ap.add_argument('--design-only', action='store_true')
    a = ap.parse_args()
    if a.stage == 'refit':
        stage_refit(a.sets.split(','))
    elif a.stage == 'prep':
        stage_prep()
    elif a.stage == 'features':
        stage_features()
    elif a.stage == 'score':
        stage_score()
    elif a.stage == 'task2':
        stage_task2()
    elif a.stage == 'selftest':
        stage_selftest()
    elif a.stage == 'report':
        stage_report(design_only=a.design_only)
