#!/usr/bin/env python3
"""Lineage split of the KTKP formulas.

A lineage is a connected component over name families. Two families are joined when ANY of
  (a) same base name (families are the nodes),
  (b) one name is "가감"/"가미" attached to the other name, at its start ('가미사물탕') or at its end, optionally followed by 방 ('사물탕가미방', '사물탕가감'),
  (c) some formula pair across the two families has herb-set Jaccard >= THR (THR = 0.8; 0.9 is the sensitivity definition).
(c) is applied to every pair of formulas on the full herb sets, with no size condition and no candidate prefilter (the full formula x formula intersection is
computed; Jaccard >= THR > 0 already implies a shared herb, so no prefilter is needed). The split is a deterministic 80/20 on a hash of the lineage's smallest family
name. The earlier analysis (commit 4c61c732) applied (c) only to formulas with >= 3 herbs, so formulas with 1-2 herbs were never linked: 951 cross-split pairs with
Jaccard >= 0.8 and 261 test formulas with an identical-herb-set train twin remained. That rule is kept only as the sensitivity variant "size3rule" (columns
lineage_size3rule / split_size3rule).

build_tables.py is the only writer of the split tables: it calls add_columns() and split_tables(). `python lineage_split.py` writes nothing but its checks:

    python lineage_split.py [checks] [--tables DIR] [--out DIR]   recompute the lineage and split columns from DIR/formula.tsv and
        DIR/formula_herb.tsv (default data/ktkp_api/tables), stop unless they equal the columns stored in DIR/formula.tsv, and write
        split_checks.tsv, split_size_stats.tsv, split_variants.tsv, giant_lineage.json into --out (default results/step3)
    python lineage_split.py curve [--tables DIR] [--out DIR]      the threshold curve and figure
Columns: lineage, split_lineage (Jaccard >= 0.8), lineage09, split_lineage09 (>= 0.9), lineage07, split_lineage07 (>= 0.7), lineage_size3rule, split_size3rule (0.8, pairs of formulas with >= 3 herbs only).
"""
import argparse, hashlib, json, os, re, sys
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pathlib import Path

SEED = 20261119
TABLES = str(Path(__file__).resolve().parents[2] / 'data' / 'ktkp_api' / 'tables')   # <repository>/data/ktkp_api/tables
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f'{HERE}/results/step3'


def herb_matrix(formula, formula_herb):
    herb_list = sorted(formula_herb.medCd.unique()); h_ix = {h: i for i, h in enumerate(herb_list)}
    pc_ix = {c: i for i, c in enumerate(formula.preCd)}
    Xf = sp.csr_matrix((np.ones(len(formula_herb), np.float32), (formula_herb.preCd.map(pc_ix).values, formula_herb.medCd.map(h_ix).values)),
                       shape=(len(formula), len(herb_list)))
    Xf.data[:] = 1
    return Xf


def herb_pairs(Xf, jmin):
    """All formula pairs (i < j) with herb-set Jaccard >= jmin on the full sets -> arrays i, j, jac (float64), minsz (the smaller herb count of the two)."""
    n = Xf.shape[0]
    sz = np.asarray(Xf.sum(1)).ravel()
    I, J, JC, MS = [], [], [], []
    for a in range(0, n, 1000):
        inter = (Xf[a:a + 1000] @ Xf.T).toarray()                            # float32, exact for integers this small
        union = np.maximum(sz[a:a + 1000, None] + sz[None, :] - inter, 1)
        jac = inter.astype(np.float64) / union
        ii, jj = np.nonzero(jac >= jmin - 1e-9)
        keep = (ii + a) < jj
        ii, jj = ii[keep], jj[keep]
        I.append(ii + a); J.append(jj); JC.append(jac[ii, jj]); MS.append(np.minimum(sz[ii + a], sz[jj]))
    return tuple(np.concatenate(x) for x in (I, J, JC, MS))


ATTACHED_END = re.compile(r'(가감|가미)[방方]?$')


def stems(name):
    """The names a family name with 가감/가미 attached is linked to: the name without a leading 가감/가미 and the name without a trailing
    가감/가미 (+ 방). A leading author token ('설씨 가미사물탕') is not handled: base_name() in build_tables.py defines no author tokens."""
    out = [name[2:]] if name[:2] in ('가감', '가미') else []
    m = ATTACHED_END.search(name)
    return out + [name[:m.start()]] if m else out


def lineages(formula, pairs, thr, min_size=1):
    """Lineage key (smallest family name of the component) per formula. min_size: only pairs whose smaller formula has at least that many herbs link (1 = every pair)."""
    fkey = np.array([b if b else f'#{c}' for b, c in zip(formula.base_name, formula.preCd)])       # nameless formulas stay alone
    fam_list, fam_ix = np.unique(fkey, return_inverse=True)
    par = np.arange(len(fam_list))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            par[max(ra, rb)] = min(ra, rb)

    fx = {f: i for i, f in enumerate(fam_list)}
    for f, i in fx.items():                                                  # (b) 가감X / 가미X / X가감(방) / X가미(방) + X
        for s in stems(f):
            if s in fx:
                union(i, fx[s])
    i_, j_, jc_, ms_ = pairs
    sel = (jc_ >= thr - 1e-9) & (ms_ >= min_size)
    for i, j in zip(i_[sel], j_[sel]):                                       # (c) herb-set Jaccard
        union(fam_ix[i], fam_ix[j])
    root = np.array([find(i) for i in range(len(fam_list))])
    return fam_list[root][fam_ix]


def split_of(key, salt=None):
    """Deterministic 80/20 on a hash of the lineage key; `salt` (added after review, round 1) re-hashes the same lineages for the repeated-split analysis (salt None = the split used everywhere else)."""
    return np.array(['test' if int(hashlib.sha1((f'{SEED}:{k}' if salt is None else f'{SEED}:{salt}:{k}').encode()).hexdigest()[:8], 16) / 2**32 < 0.2 else 'train' for k in key])


VARIANTS = (('', 0.8, 1, 'Jaccard >= 0.8, all pairs'), ('09', 0.9, 1, 'Jaccard >= 0.9, all pairs (sensitivity)'), ('07', 0.7, 1, 'Jaccard >= 0.7, all pairs (sensitivity)'), ('_size3rule', 0.8, 3, 'Jaccard >= 0.8, pairs of formulas with >= 3 herbs only (sensitivity)'))
COLS = {'': ('lineage', 'split_lineage'), '09': ('lineage09', 'split_lineage09'), '07': ('lineage07', 'split_lineage07'), '_size3rule': ('lineage_size3rule', 'split_size3rule')}


def add_columns(formula, formula_herb):
    """Adds the lineage / split columns to `formula` in place; returns the pair arrays (Jaccard >= 0.8) for the caller's checks."""
    pairs = herb_pairs(herb_matrix(formula, formula_herb), min(v[1] for v in VARIANTS))
    for tag, thr, ms, _ in VARIANTS:
        lc, sc = COLS[tag]
        lk = lineages(formula, pairs, thr, ms)
        formula[lc] = lk
        formula[sc] = split_of(lk)
    keep = pairs[2] >= 0.8 - 1e-9
    return tuple(a[keep] for a in pairs)


def split_tables(formula, out_dir):
    """split_lineage.tsv, split_lineage09.tsv, split_lineage_size3rule.tsv (lineage -> split) and the per-formula lineage table; returns the coverage entries."""
    cov = {}
    for tag, thr, ms, rule in VARIANTS:
        lc, sc = COLS[tag]
        lk, sp_ = formula[lc].values, formula[sc].values
        ls = pd.DataFrame({'lineage': lk, 'split': sp_}).drop_duplicates().sort_values('lineage')
        ls.to_csv(f'{out_dir}/split_{lc}.tsv', sep='\t', index=False)
        szl = pd.Series(lk).value_counts()
        cov['lineages' + tag] = dict(thr=thr, rule=rule, n_lineages=int(len(szl)), largest=int(szl.max()), n_singletons=int((szl == 1).sum()), test_lineages=int((ls.split == 'test').sum()),
                       test_formulas=int((sp_ == 'test').sum()))
    formula[['preCd', 'name', 'base_name', 'lineage', 'split_lineage', 'lineage09', 'split_lineage09', 'lineage07', 'split_lineage07', 'lineage_size3rule', 'split_size3rule',
             'split_family']].to_csv(f'{out_dir}/formula_lineage.tsv', sep='\t', index=False)
    return cov


def analysis_mask(formula):
    return ((formula.ind_known.astype(int) == 1) & (formula.n_ind.astype(int) > 0) & (formula.n_herbs_in_mat.astype(int) > 0)).values


def checks(formula, formula_herb, pairs, out_dir):
    """split_checks.tsv: per rule and scope (all formulas / analysis set): formulas and lineages per split, cross-split pairs with Jaccard >= 0.8 (from the pair table)
    and cross-split identical-herb-set twins (from a frozenset grouping, independent of the matrix product); for Jaccard >= 0.8 also the formulas that changed side
    relative to the size3rule split. Also a brute-force recount of the Jaccard >= 0.8 partners for a random sample of formulas with plain Python sets."""
    ana = analysis_mask(formula)
    hs = formula_herb.groupby('preCd').medCd.apply(frozenset).to_dict()
    sets = [hs.get(p, frozenset()) for p in formula.preCd]
    grp = {}
    for k, st in enumerate(sets):
        if st:
            grp.setdefault(st, []).append(k)
    i_, j_ = pairs[0], pairs[1]
    rows = []
    for rule, tag, thr in (('size3rule', '_size3rule', 0.8), ('lineage', '', 0.8), ('lineage', '09', 0.9)):
        lc, sc = COLS[tag]
        lk, sp_ = formula[lc].values, formula[sc].values
        base = formula['split_size3rule'].values
        for scope, m in (('all', np.ones(len(formula), bool)), ('analysis', ana)):
            both = m[i_] & m[j_]
            tw_cross = tw_test = 0
            for ks in grp.values():
                ka = [k for k in ks if m[k]]
                if len({sp_[k] for k in ka}) > 1:
                    tw_cross += 1; tw_test += sum(sp_[k] == 'test' for k in ka)
            vc = pd.Series(lk[m]).value_counts()
            rows.append(dict(rule=rule, jaccard=thr, scope=scope, formulas_train=int((m & (sp_ == 'train')).sum()), formulas_test=int((m & (sp_ == 'test')).sum()),
                             lineages_train=int(pd.Series(lk[m & (sp_ == 'train')]).nunique()), lineages_test=int(pd.Series(lk[m & (sp_ == 'test')]).nunique()),
                             largest_lineage=int(vc.max()), largest_share=float(vc.max() / m.sum()),
                             cross_pairs_j08=int((both & (sp_[i_] != sp_[j_])).sum()), cross_pairs_at_thr=int((both & (pairs[2] >= thr - 1e-9) & (sp_[i_] != sp_[j_])).sum()),
                             twin_groups_crossing=tw_cross, twin_test_formulas_with_train_twin=tw_test,
                             changed_side_vs_size3rule=int((m & (sp_ != base)).sum()) if thr == 0.8 else np.nan))
    # brute force: partners with Jaccard >= 0.8 for a random sample of formulas, plain sets, compared with the pair table and with the split
    rng = np.random.default_rng(SEED); samp = rng.choice(len(formula), 1000, replace=False)
    inv = {}
    for k, st in enumerate(sets):
        for h in st:
            inv.setdefault(h, []).append(k)
    sp2 = formula['split_lineage'].values
    nb = nmis = ncross = 0
    nbr = {}
    for a, b in zip(i_, j_):
        nbr.setdefault(a, set()).add(b); nbr.setdefault(b, set()).add(a)
    for k in samp:
        st = sets[k]
        if not st:
            continue
        cand = set().union(*(inv[h] for h in st)) - {k}
        part = {c for c in cand if len(st & sets[c]) / len(st | sets[c]) >= 0.8 - 1e-9}
        nb += len(part); nmis += int(part != nbr.get(k, set())); ncross += sum(sp2[c] != sp2[k] for c in part)
    rows.append(dict(rule='bruteforce_sample', jaccard=0.8, scope='sample1000', note=f'찾은 짝 {nb:,}쌍, 쌍 표와 다른 처방 {nmis}개, 가로지르는 짝 {ncross}쌍', cross_pairs_j08=ncross))
    pd.DataFrame(rows).to_csv(f'{out_dir}/split_checks.tsv', sep='\t', index=False, float_format='%.5g')
    assert nmis == 0 and ncross == 0, (nmis, ncross)


def size_stats(formula, out_dir):
    """split_size_stats.tsv: lineage-size distribution per split, the share of train formulas in lineages larger than the largest test lineage
    (the random lineage hash put every such lineage in train), and the test strata by lineage size used in the size-stratified evaluation (1, 2-5, 6-20, > 20 formulas)."""
    ana = analysis_mask(formula)
    rows = []
    for scope, m in (('all', np.ones(len(formula), bool)), ('analysis', ana)):
        g = pd.DataFrame({'l': formula.lineage.values[m], 's': formula.split_lineage.values[m]})
        sz = g.groupby('l').size(); sp_ = g.groupby('l').s.first()
        mt = int(sz[sp_ == 'test'].max())
        big = sz[sz > mt]
        for sp in ('train', 'test'):
            z = sz[sp_ == sp]; zf = np.repeat(z.values, z.values)        # size of the lineage a typical formula sits in
            r = dict(scope=scope, split=sp, n_lineages=len(z), n_formulas=int(z.sum()), largest=int(z.max()), top8=';'.join(str(x) for x in sorted(z, reverse=True)[:8]),
                     mean_size=float(z.mean()), size_biased_mean=float((z ** 2).sum() / z.sum()),
                     lineage_p50=float(np.percentile(z, 50)), lineage_p75=float(np.percentile(z, 75)), lineage_p90=float(np.percentile(z, 90)), lineage_p95=float(np.percentile(z, 95)),
                     lineage_p99=float(np.percentile(z, 99)), formula_p50=float(np.percentile(zf, 50)), formula_p75=float(np.percentile(zf, 75)), formula_p90=float(np.percentile(zf, 90)),
                     formula_p95=float(np.percentile(zf, 95)), formula_p99=float(np.percentile(zf, 99)), singleton_lineages=int((z == 1).sum()))
            if sp == 'train':
                r.update(largest_test_lineage=mt, n_lineages_larger_than_largest_test=len(big), formulas_in_them=int(big.sum()), share_of_train_formulas_in_them=float(big.sum() / z.sum()),
                         all_of_them_in_train=bool((sp_[big.index] == 'train').all()))
            else:
                for lab, lo, hi in (('1', 1, 1), ('2-5', 2, 5), ('6-20', 6, 20), ('>20', 21, 10 ** 9)):
                    k = (z >= lo) & (z <= hi)
                    r[f'test_size_{lab}_lineages'] = int(k.sum()); r[f'test_size_{lab}_formulas'] = int(z[k].sum())
            rows.append(r)
    pd.DataFrame(rows).to_csv(f'{out_dir}/split_size_stats.tsv', sep='\t', index=False, float_format='%.5g')


def variants(formula, formula_herb, pairs, out_dir):
    """split_variants.tsv (the variant table behind the decision to keep Jaccard >= 0.8 on all pairs) and giant_lineage.json (the mechanism of the largest lineage); also the fact
    that the size >= 3 condition alone reproduces the size3rule lineages (the candidate prefilter on herbs in <= 3,000 formulas used by the earlier analysis changed nothing)."""
    ana = analysis_mask(formula)
    sz = np.asarray(herb_matrix(formula, formula_herb).sum(1)).ravel()
    i_, j_, jc_, ms_ = pairs
    base = formula.split_size3rule.values
    rows = []
    hs = formula_herb.groupby('preCd').medCd.apply(frozenset).to_dict()
    grp = {}
    for k, p_ in enumerate(formula.preCd.values):
        if ana[k] and hs.get(p_):
            grp.setdefault(hs[p_], []).append(k)

    def add(rule, key):
        sp_ = split_of(key); vc = pd.Series(key).value_counts(); va = pd.Series(key[ana]).value_counts()
        cross = (sp_[i_] != sp_[j_]) & (jc_ >= 0.8 - 1e-9)
        twins = sum(sum(sp_[k] == 'test' for k in ks) for ks in grp.values() if len(ks) > 1 and len({sp_[k] for k in ks}) > 1)
        rows.append(dict(rule=rule, n_lineages=len(vc), largest_all=int(vc.max()), largest_share_all=float(vc.max() / len(formula)), largest_analysis=int(va.max()),
                         largest_share_analysis=float(va.max() / ana.sum()), test_formulas_analysis=int(((sp_ == 'test') & ana).sum()),
                         cross_pairs_j08_analysis=int((cross & ana[i_] & ana[j_]).sum()), twin_test_formulas_with_train_twin_analysis=int(twins),
                         changed_side_vs_size3rule_analysis=int(((sp_ != base) & ana).sum())))
        return key
    k3 = add('size >= 3 rule (earlier analysis)', formula.lineage_size3rule.values)
    # the earlier analysis also skipped candidate pairs that share no herb used in <= 3,000 formulas; recomputed here on the pair list
    dfh = formula_herb.groupby('medCd').preCd.nunique()
    low = set(dfh[dfh <= 3000].index)
    ok = np.array([bool(hs.get(formula.preCd.values[a], frozenset()) & hs.get(formula.preCd.values[b], frozenset()) & low) for a, b in zip(i_, j_)])
    kpre = lineages(formula, (i_[ok], j_[ok], jc_[ok], ms_[ok]), 0.8, 3)
    add('size >= 3 rule with the candidate prefilter (herbs in <= 3,000 formulas)', kpre)
    rows[-1]['identical_to_size3rule_lineages'] = bool((kpre == k3).all())
    for m in (2, 4):
        add(f'J >= 0.8 only when both sizes >= {m}', lineages(formula, pairs, 0.8, m))
    k2 = add('J >= 0.8, all pairs (primary)', formula.lineage.values)
    add('J >= 0.85, all pairs', lineages(formula, pairs, 0.85))
    add('J >= 0.9, all pairs', formula.lineage09.values)
    pd.DataFrame(rows).to_csv(f'{out_dir}/split_variants.tsv', sep='\t', index=False, float_format='%.5g')
    vc = pd.Series(k2).value_counts(); top = vc.index[0]; inn = k2[i_] == top
    json.dump(dict(giant_key=top, members=int(vc.iloc[0]), members_analysis=int(((k2 == top) & ana).sum()), members_fewer_than_3_herbs=int(((k2 == top) & (sz < 3)).sum()),
                   members_one_herb=int(((k2 == top) & (sz == 1)).sum()), members_two_herbs=int(((k2 == top) & (sz == 2)).sum()),
                   internal_pairs_j08=int(inn.sum()), internal_pairs_with_a_formula_under_3_herbs=int((inn & (ms_ < 3)).sum()),
                   n_base_name_families=int(formula.base_name.values[k2 == top].shape[0] and len(set(formula.base_name.values[k2 == top]))),
                   largest_identical_one_herb_group=int(pd.Series([tuple(sorted(x)) for x in formula_herb[formula_herb.preCd.isin(formula.preCd.values[(k2 == top) & (sz == 1)])].groupby('preCd').medCd.apply(list)]).value_counts().max())),
              open(f'{out_dir}/giant_lineage.json', 'w'), ensure_ascii=False, indent=1)


def curve(formula, formula_herb, out_dir):
    """Threshold curve (largest lineage, number of lineages, share spanning the name-family split) on formulas with >= 1 herb, Jaccard on all pairs."""
    Xf = herb_matrix(formula, formula_herb)
    has = np.asarray(Xf.sum(1)).ravel() > 0
    pairs = herb_pairs(Xf, 0.4)
    rows = []
    for th in np.round(np.arange(0.40, 1.001, 0.05), 2):
        r = dict(jaccard=th, n_formulas=int(has.sum()))
        lk = lineages(formula, pairs, th)[has]
        vc = pd.Series(lk).value_counts()
        mixed = pd.DataFrame({'l': lk, 's': formula.split_family.values[has]}).groupby('l').s.nunique()
        r.update({'n_lineages': len(vc), 'largest': int(vc.max()), 'share_largest': vc.max() / has.sum(), 'share_cross_old_split': float(vc[mixed.index[mixed > 1]].sum() / has.sum())})
        rows.append(r)
    cur = pd.DataFrame(rows)
    cur.to_csv(f'{out_dir}/lineage_threshold_curve.tsv', sep='\t', index=False, float_format='%.5g')
    return cur, int(has.sum())


def plot_curve(cur, n, out_png):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.linewidth': 0.6, 'lines.linewidth': 0.35})
    fig, a1 = plt.subplots(figsize=(7.2, 3.3)); a2 = a1.twinx()
    a1.plot(cur.jaccard, cur.n_lineages, 'o-', color='0.2', ms=3, lw=0.8, label='number of lineages (left axis)')
    a2.plot(cur.jaccard, cur.share_largest * 100, 's-', color='#D55E00', ms=3, lw=0.8, label='largest lineage, % of formulas')
    a2.plot(cur.jaccard, cur.share_cross_old_split * 100, '^-', color='#0072B2', ms=3, lw=0.8, label='formulas in lineages spanning the name-based split, %')
    a1.axvline(0.8, color='0.15', lw=0.7, ls='--')
    a1.set_xlabel(f'herb-set Jaccard threshold (all pairs of the {n:,} formulas with herbs, any size)'); a1.set_ylabel('number of lineages'); a2.set_ylabel('% of formulas')
    h1, l1 = a1.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a1.legend(h1 + h2, l1 + l2, frameon=False, fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=2)
    for a in (a1, a2):
        a.spines['top'].set_visible(False)
    fig.tight_layout(); fig.savefig(out_png, dpi=300)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Checks of the lineage split tables (writes only into --out).')
    ap.add_argument('mode', nargs='?', default='checks', choices=['checks', 'curve'])
    ap.add_argument('--tables', default=TABLES)
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    rd = lambda n: pd.read_csv(f'{a.tables}/{n}.tsv', sep='\t', dtype=str, keep_default_na=False)
    os.makedirs(a.out, exist_ok=True)
    formula, fh = rd('formula'), rd('formula_herb')
    if a.mode == 'curve':
        cur, n = curve(formula, fh, a.out)
        plot_curve(cur, n, f'{a.out}/fig_lineage_threshold_curve.png')
        print(cur.to_string(index=False)); sys.exit()
    stored = formula.copy()
    pairs = add_columns(formula, fh)
    cols = [c for tag in COLS for c in COLS[tag]]
    bad = [c for c in cols if not (formula[c].values == stored[c].values).all()]
    assert not bad, f'columns of {a.tables}/formula.tsv differ from a recomputation: {bad}'
    checks(formula, fh, pairs, a.out)
    size_stats(formula, a.out)
    variants(formula, fh, pairs, a.out)
    print(f'lineage and split columns reproduced; checks written to {a.out}')
