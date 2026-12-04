"""Step 1 of the simplified README 13 design: data adequacy.

Which indications and which (herb pair, indication) combinations have enough independent evidence to estimate an
additive model and a pairwise interaction?  Independent evidence is counted in distinct train lineages, because the
formulas of one lineage are near-duplicates (modifications of one root formula).  All counts use train rows only;
test rows are used only for the coverage shares.  Output: results/additivity/adequacy_*.tsv and a printed summary.
pair_terms() is also imported by core.py, which recounts the terms inside every CV fold.
"""
import pickle
import numpy as np
import pandas as pd
import scipy.sparse as sp

OUT = 'results/additivity'


def pair_terms(rows, Y, Mh, fam, ms=(3, 5, 10)):
    """Identifiable (herb pair, indication) terms counted on formula rows `rows` only (labels of other rows are not read):
    >= m distinct lineages in which a formula with the pair records the indication, >= m lineages with the pair in which no
    formula with the pair records it, >= m with herb A without herb B and >= m with B without A."""
    Mh = Mh.tocsr(); H = Mh.shape[1]; nE = Y.shape[1]
    ul, li = np.unique(fam[rows], return_inverse=True)
    pc, pl, pf = [], [], []
    for f, l in zip(rows, li):
        h = np.sort(Mh.indices[Mh.indptr[f]:Mh.indptr[f + 1]]); i, j = np.triu_indices(len(h), 1)
        c = h[i].astype(np.int64) * H + h[j]; pc.append(c); pl.append(np.full(len(c), l)); pf.append(np.full(len(c), f))
    pc, pl, pf = np.concatenate(pc), np.concatenate(pl), np.concatenate(pf)
    upair, pinv = np.unique(pc, return_inverse=True)
    plin = np.bincount(np.unique(pinv.astype(np.int64) * len(ul) + pl) // len(ul), minlength=len(upair))
    pos = {f: np.flatnonzero(Y[f]) for f in rows}
    rep = np.array([len(pos[f]) for f in pf])
    occ_pair = np.repeat(pinv, rep); occ_lin = np.repeat(pl, rep); occ_e = np.concatenate([pos[f] for f in pf])
    uk = np.unique((occ_pair.astype(np.int64) * nE + occ_e) * len(ul) + occ_lin)
    pe_key, pe_cnt = np.unique(uk // len(ul), return_counts=True)       # distinct positive lineages per (pair, e)
    pe_pair, pe_e = pe_key // nE, pe_key % nE
    neg_lin = plin[pe_pair] - pe_cnt
    cand = np.unique(pe_pair[(pe_cnt >= min(ms)) & (neg_lin >= min(ms))])
    Msub = Mh[rows].tocsc()

    def lin_with(a, b):  # distinct lineages with a formula containing herb a and not herb b
        fa = Msub.indices[Msub.indptr[a]:Msub.indptr[a + 1]]; fb = Msub.indices[Msub.indptr[b]:Msub.indptr[b + 1]]
        return len(np.unique(li[np.setdiff1d(fa, fb, assume_unique=True)]))
    only = {}
    for p in cand:
        a, b = divmod(int(upair[p]), H); only[p] = (lin_with(a, b), lin_with(b, a))
    a_only = np.array([only.get(p, (0, 0))[0] for p in pe_pair]); b_only = np.array([only.get(p, (0, 0))[1] for p in pe_pair])
    ok = {m: (pe_cnt >= m) & (neg_lin >= m) & (a_only >= m) & (b_only >= m) for m in ms}
    terms = {m: (upair[pe_pair[ok[m]]] // H, upair[pe_pair[ok[m]]] % H, pe_e[ok[m]]) for m in ms}   # herb a, herb b, indication
    return dict(upair=upair, plin=plin, pe_pair=pe_pair, pe_e=pe_e, pe_cnt=pe_cnt, neg_lin=neg_lin, a_only=a_only,
                b_only=b_only, ok=ok, terms=terms, n_lineages=len(ul))


if __name__ == '__main__':
    d = pickle.load(open(f'{OUT}/_work/inputs.pkl', 'rb'))
    n = d['nF_ktkp']; split = d['split'][:n]; fam = d['fam'][:n]
    tr = np.flatnonzero(split == 'train'); te = np.flatnonzero(split == 'test')
    Y = d['Y'][:n]; Mh = d['Mh'][:n].tocsr(); H = Mh.shape[1]; nE = Y.shape[1]
    herb, dis = d['herb_name'], d['dis_name']

    # ---- (a) indications: positive train formulas and distinct positive train lineages
    ul, li = np.unique(fam[tr], return_inverse=True)
    G = sp.csr_matrix((np.ones(len(tr)), (li, np.arange(len(tr)))), shape=(len(ul), len(tr)))
    pos_l = np.asarray(((G @ sp.csr_matrix(Y[tr].astype(np.float32))) > 0).sum(0)).ravel()
    te_pos = Y[te].sum(0); te_pos_tot = te_pos.sum()
    rows = []
    for L in (1, 2, 3, 5, 10, 20, 50, 100):
        k = pos_l >= L
        rows.append(dict(min_pos_lineages=L, indications=int(k.sum()),
                         share_test_positives=round(te_pos[k].sum() / te_pos_tot, 4), test_positives=int(te_pos[k].sum()),
                         share_test_formulas_with_a_covered_positive=round(float((Y[te][:, k].sum(1) > 0).mean()), 4)))
    ind_tab = pd.DataFrame(rows)
    ind_tab.to_csv(f'{OUT}/adequacy_indications.tsv', sep='\t', index=False)

    # ---- (b) herb pairs by distinct train lineages; (c) identifiable (pair, indication) terms
    P = pair_terms(tr, Y, Mh, fam)
    upair, plin, pe_pair, pe_e = P['upair'], P['plin'], P['pe_pair'], P['pe_e']
    pair_tab = pd.DataFrame([dict(min_lineages=m, pairs=int((plin >= m).sum())) for m in (1, 2, 3, 5, 10, 20, 50)])
    pair_tab.to_csv(f'{OUT}/adequacy_pairs.tsv', sep='\t', index=False)

    # test coverage of identifiable combinations
    pair_pos = {int(c): i for i, c in enumerate(upair)}

    def pairs_of(f):
        h = np.sort(Mh.indices[Mh.indptr[f]:Mh.indptr[f + 1]]); i, j = np.triu_indices(len(h), 1)
        return h[i].astype(np.int64) * H + h[j]
    te_pairs = {f: [pair_pos[c] for c in pairs_of(f) if int(c) in pair_pos] for f in te}
    rows, top = [], None
    for m in (3, 5, 10):
        ok = P['ok'][m]
        by_pair = {}
        for p, e in zip(pe_pair[ok], pe_e[ok]):
            by_pair.setdefault(int(p), []).append(int(e))
        cov_pos = cells = forms = 0
        for f in te:
            es = set()
            for p in te_pairs[f]:
                es.update(by_pair.get(p, ()))
            if es:
                forms += 1; cells += len(es); cov_pos += int(Y[f, list(es)].sum())
        rows.append(dict(min_lineages_each_cell=m, pair_indication_terms=int(ok.sum()), distinct_pairs=len(set(pe_pair[ok].tolist())),
                         indications_with_a_term=len(set(pe_e[ok].tolist())),
                         share_test_positives_with_an_applicable_term=round(cov_pos / te_pos_tot, 4),
                         test_positives_with_an_applicable_term=cov_pos,
                         share_test_formulas_with_an_applicable_term=round(forms / len(te), 4),
                         applicable_test_cells=cells))
        if m == 5:
            t = pd.DataFrame(dict(herb_a=[herb[int(upair[p]) // H] for p in pe_pair[ok]], herb_b=[herb[int(upair[p]) % H] for p in pe_pair[ok]],
                                  indication=dis[pe_e[ok]], pos_lineages=P['pe_cnt'][ok], neg_lineages=P['neg_lin'][ok],
                                  a_only_lineages=P['a_only'][ok], b_only_lineages=P['b_only'][ok]))
            top = t.sort_values('pos_lineages', ascending=False)
            top.to_csv(f'{OUT}/adequacy_pair_terms_m5.tsv', sep='\t', index=False)
    pi_tab = pd.DataFrame(rows)
    pi_tab.to_csv(f'{OUT}/adequacy_pair_indication.tsv', sep='\t', index=False)
    pickle.dump(dict(pos_lineages=pos_l, terms=P['terms'], pairs=(upair // H, upair % H, plin)), open(f'{OUT}/_work/adequacy.pkl', 'wb'))

    print(f'train formulas {len(tr)} in {len(ul)} lineages; test formulas {len(te)}; indications with >= 1 train positive {nE}')
    print(f'positives per formula {Y.sum(1).mean():.3f}; positive share of all (formula, indication) cells {Y.mean():.5f}')
    print('\n(a) indications by distinct positive train lineages\n' + ind_tab.to_string(index=False))
    print('\n(b) herb pairs by distinct train lineages\n' + pair_tab.to_string(index=False))
    print('\n(c) identifiable (pair, indication) terms: >= m lineages with pair and indication, >= m with pair without it, >= m with A without B and B without A\n' + pi_tab.to_string(index=False))
    print('\nlargest terms at m = 5\n' + top.head(12).to_string(index=False))
