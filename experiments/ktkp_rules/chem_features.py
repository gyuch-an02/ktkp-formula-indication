#!/usr/bin/env python3
"""Chemical-composition features (source C) from KTKP's own herb-compound links.

Inputs: data/ktkp_api/tables/herb_chem.tsv (herb -> compound links: the union of the links listed in the herb records and in the
compound records, chemMedCd; build_tables.py) and chem.tsv (molecular formula,
molecular weight and class of each compound), both written by build_tables.py. This module reads no structures (the Morgan fingerprints of the structure source C2 are
in struct_bits.py and simple_features.py); the bioactivity text is not used (a compound being present is not evidence of activity).

Herb-level features (herb_level), formula profiles (profiles) and formula-level summaries (formula_level) use no formula
label, so they are the same in every fold. The label-dependent compound features (compound rates, compound-set neighbour
vote) are fold-local statistics in step3_models.label_stats.

Structure source S (added 2026-11-22 night, PROTOCOL.md "구조 기반 화합물 정보원 설계"): herb_level(..., items=<herb_bits table of
struct_bits.py>) takes a herb's Morgan fingerprint bits (union over its PubChem-mapped compounds) as its items in place of its
compound records; every function below then runs unchanged on the bits. The molecular-formula descriptors and class shares are
attributes of compound records with no bit counterpart, so they are empty for S. Herbs without a mapped compound get empty rows,
like herbs without compound links.
"""
import re

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD

EMB_DIM = 16
DESC = ('mw_mean', 'mw_median', 'mw_max', 'c_mean', 'o_mean', 'o_per_c_mean', 'n_share', 'unsat_mean')


def parse_formula(f):
    """Element counts of a molecular formula such as 'C30H40O6'."""
    counts = {}
    for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', f):
        counts[el] = counts.get(el, 0) + (int(n) if n else 1)
    return counts


def unsaturation(c):
    """Degree of unsaturation (rings plus pi bonds): C - (H + halogens) / 2 + N / 2 + 1."""
    hal = sum(c.get(x, 0) for x in ('F', 'Cl', 'Br', 'I'))
    return c.get('C', 0) - (c.get('H', 0) + hal) / 2 + c.get('N', 0) / 2 + 1


def herb_level(medcds, tab, items=None):
    """Herb x compound matrix and herb-level descriptors, rows in the order of medcds (codes without links get empty rows).
    tab: the KTKP table directory (herb_chem.tsv, chem.tsv). items: herb x fingerprint-bit table (medCd, bit) used as the herbs'
    items instead of the compound records (source S); then desc and cls have no columns."""
    if items is None:
        links = pd.read_csv(f'{tab}/herb_chem.tsv', sep='\t', dtype=str, keep_default_na=False)
        chem = pd.read_csv(f'{tab}/chem.tsv', sep='\t', dtype=str, keep_default_na=False).set_index('chemCd')
        links = links[links.chemCd.isin(chem.index)]                 # 6 linked codes have no compound record (build_tables.py)
    else:
        links = pd.read_csv(items, sep='\t', dtype={'medCd': str, 'bit': np.int64}).rename(columns={'bit': 'chemCd'})
    codes = np.array(sorted(links.chemCd.unique()))
    col = {c: j for j, c in enumerate(codes)}
    row = {m: i for i, m in enumerate(medcds)}
    links = links[links.medCd.isin(row)]
    HC = sp.csr_matrix((np.ones(len(links), np.float32), (links.medCd.map(row), links.chemCd.map(col))),
                       shape=(len(medcds), len(codes)))
    HC.data[:] = 1                                                # duplicate links count once
    n = np.asarray(HC.sum(1)).ravel()
    if items is None:
        desc, cls, cls_names = descriptors(HC, n, codes, chem)
    else:
        desc, cls, cls_names = np.zeros((len(medcds), 0)), np.zeros((len(medcds), 0)), []
    idf = np.log((1 + HC.shape[0]) / (1 + np.asarray((HC > 0).sum(0)).ravel())) + 1
    emb = np.zeros((len(medcds), EMB_DIM))
    if n.any():
        W = sp.csr_matrix(HC.multiply(idf[None, :]))
        emb = TruncatedSVD(EMB_DIM, random_state=0).fit_transform(W)            # label-free embedding of the compound sets
        emb[n == 0] = np.nan
    return dict(HC=HC, codes=codes, n=n, has=n > 0, desc=desc, desc_names=list(DESC) if items is None else [], cls=cls,
                cls_names=cls_names, emb=emb)


def descriptors(HC, n, codes, chem):
    """Molecular-formula descriptors (means over the herb's compounds) and class shares of the herbs (rows of HC)."""
    el = [parse_formula(f) for f in chem.loc[codes, 'cformula']]
    comp = pd.DataFrame({'mw': chem.loc[codes, 'mweight'].astype(float).values,
                         'c': [e.get('C', 0) for e in el], 'o': [e.get('O', 0) for e in el],
                         'has_n': [e.get('N', 0) > 0 for e in el], 'unsat': [unsaturation(e) for e in el]})
    comp['o_per_c'] = comp.o / comp.c.clip(lower=1)
    desc = np.full((HC.shape[0], len(DESC)), np.nan)
    for i in np.flatnonzero(n):
        cc = comp.iloc[HC[i].indices]
        desc[i] = (cc.mw.mean(), cc.mw.median(), cc.mw.max(), cc.c.mean(), cc.o.mean(), cc.o_per_c.mean(), cc.has_n.mean(), cc.unsat.mean())
    classes = sorted(chem.clss.unique())
    K = sp.csr_matrix((np.ones(len(codes), np.float32), (np.arange(len(codes)), [classes.index(x) for x in chem.loc[codes, 'clss']])),
                      shape=(len(codes), len(classes)))
    cls = np.asarray((HC @ K).todense()) / np.maximum(n, 1)[:, None]          # share of the herb's compounds in each class
    return desc, cls, [f'cls_{c}' for c in classes]


def profiles(X, ch, weights=None):
    """Formula x compound profile: union of the herbs' compounds (X: formula x herb incidence), or with weights
    (formula x herb dose shares) the dose-weighted sum of the herbs' compound indicators."""
    P = (weights if weights is not None else X) @ ch['HC']
    if weights is None:
        P.data[:] = 1
    return sp.csr_matrix(P, dtype=np.float32)


def formula_level(X, ch, weights=None, prefix='chem_'):
    """Formula-level chemical summaries (no labels). X: formula x herb incidence (csr); weights: dose shares or None.
    Returns (array, names), names prefixed with prefix. Herbs without compounds are left out of the means; formulas with none get NaN."""
    X = sp.csr_matrix(X); has = ch['has'].astype(np.float32)
    nh = np.asarray(X.sum(1)).ravel()
    cov = (X @ has) / np.maximum(nh, 1)
    U = profiles(X, ch)
    cols = {f'{prefix}n_compounds': np.asarray(U.sum(1)).ravel(), f'{prefix}herb_coverage': cov}
    if weights is not None:
        cols[f'{prefix}dose_coverage'] = np.asarray(weights @ has).ravel()
    B = sp.csr_matrix(ch['HC'] > 0, dtype=np.float32)
    div = np.full(X.shape[0], np.nan)
    for i in range(X.shape[0]):                                   # mean pairwise Jaccard of the herbs' compound sets
        h = X[i].indices[ch['has'][X[i].indices]]
        if len(h) >= 2:
            S = (B[h] @ B[h].T).toarray(); d = np.diag(S)
            J = S / (d[:, None] + d[None, :] - S)
            div[i] = J[np.triu_indices(len(h), 1)].mean()
    cols[f'{prefix}pair_jaccard'] = div
    Wt = sp.csr_matrix(weights if weights is not None else X, dtype=np.float64)
    Wt = sp.csr_matrix(Wt.multiply(has[None, :]))
    tot = np.asarray(Wt.sum(1)).ravel()
    for name, M in (('desc', ch['desc']), ('cls', ch['cls']), ('emb', ch['emb'])):
        val = (Wt @ np.nan_to_num(M)) / np.where(tot > 0, tot, np.nan)[:, None]
        names = ch['desc_names'] if name == 'desc' else ch['cls_names'] if name == 'cls' else [f'emb{j}' for j in range(M.shape[1])]
        for j, nm in enumerate(names):
            cols[f'{prefix}{nm}'] = val[:, j]
    return np.column_stack(list(cols.values())).astype(np.float32), list(cols)
