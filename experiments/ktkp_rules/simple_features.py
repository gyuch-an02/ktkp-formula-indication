#!/usr/bin/env python3
"""Herb blocks, formula profiles and the small rules of the design in DESIGN.md (2026-11-23, sections 3, 4, 7).

A herb block is a matrix with one row per herb of step3_models (herb table order) and a mask `has` of the herbs that have it;
the rows of the other herbs are zero.
  H1  24 indicators of the herb entry: nature (5), taste (7), meridian (12), as step3_models.herb_props reads them.
  H2  efficacy-term indicators of the herb entry (herb_eft.tsv), keyed by the term's Hanja (the text inside the first
      parentheses of eftName; codes with the same key are one term), over the terms that some herb of the fitting formulas
      carries directly or as a part: a four-character term whose two two-character halves are both terms of the KTKP
      vocabulary (every herb of herb_eft.tsv) also marks its two halves (user decision 2026-11-24).
  H3  used-part indicators: field useTgt of the raw herb record data/ktkp_api/mat/<medCd>.xml, whole values, whitespace stripped
      and collapsed; a value joined by ' 및 ', ',' or '·' also marks each piece that is a value of some herb record (the joined
      value stays); over the values that some herb of the fitting formulas carries.
  H4  taxonomy indicators (GBIF, results/taxonomy_mapping/family_taxonomy.tsv; map_gbif.py): the accepted families of the herb's famNm
      (the normalised famNm itself when none was matched), 'order:' + each order and 'class:' + each class; same column rule.
  I   the herb entry's listed indications over the fold's indication vocabulary: rule 'code' = the same disease code (L1 of
      analysis_static.py), rule 'name' = the name-containment match with aliases (L3, analysis_static.py; sensitivity).
  R   co-used herbs: the distribution P(h' | h) = n(h, h') / sum over h'' != h of n(h, h''), n counting the reference formulas
      that contain both herbs, read at every h' of the fold's herb vocabulary (own column 0): a row sums to the share of h's
      co-use that falls on candidate herbs. Reference (fitting) formulas only, every herb of them is in the support; a herb in
      no reference formula has none.
  U   usage (group R): log of the share of all reference formulas (dosed or not) containing h; the median of h's dose share over
      the fully dosed reference formulas containing h; the share of those formulas in which h has the largest dose share (ties
      count as largest herb for every tied herb). Reference formulas only; a herb in no reference formula has none; a herb with
      no fully dosed reference formula has the log share and NaN in the two dose columns.
  C1  shares of the herb's KTKP compounds (herb_chem.tsv links with a chem.tsv record) in each compound class `clss`
      (chem_features.herb_level, unchanged).
  C2  for each of the 2,048 Morgan bits (radius 2; struct_bits.py), the share of the herb's PubChem-mapped compounds
      (results/structure_mapping/chem_structure.tsv, status matched_formula_ok) that set the bit.
Formula profile of a block: the dose-weighted mean of the vectors of the formula's herbs that have the block (dose shares
renormalised over those herbs, per column when some of them lack a value in that column: U's dose columns); NaN in every column
when none of its herbs has the block (in a column: none has a value there). Block coverage: the summed dose shares
of the formula's herbs that have the block.
"""
import re
import unicodedata
from pathlib import Path

import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import expit

import map_gbif
from outer_cv import auc_rows

HERE = Path(__file__).resolve().parent
NBITS, TOP = 2048, 10
TAXONOMY = HERE / 'results' / 'taxonomy_mapping' / 'family_taxonomy.tsv'    # map_gbif.py build


def indicators(values, herbs):
    """Herb x value indicators (values: one set of strings per herb) over the values that some herb in `herbs` carries."""
    cols = {v: j for j, v in enumerate(sorted(set().union(*(values[h] for h in herbs))))}
    M = np.zeros((len(values), len(cols)), np.float32)
    for h, vs in enumerate(values):
        M[h, [cols[v] for v in vs if v in cols]] = 1
    return M


def eft_key(name):
    """The key of an efficacy term: the Hanja inside the first parentheses of eftName (NFKC, spaces removed); a name without
    parentheses is keyed by its whole normalised text. KTKP codes with the same key are one term."""
    f = unicodedata.normalize('NFKC', name)
    m = re.search(r'\(([^()]*)\)', f)
    return ''.join((m.group(1) if m else f).split())


def efficacy_terms(s):
    """Efficacy terms (keys) of every herb of s.herb (herb_eft.tsv; empty set without a record). A term of exactly four characters
    whose two two-character halves are both keys of the vocabulary (every row of herb_eft.tsv) also gives the two halves; terms of
    other lengths, and four-character terms with a half outside the vocabulary, stay whole."""
    he = pd.read_csv(Path(s.G['T']) / 'herb_eft.tsv', sep='\t', dtype=str, keep_default_na=False)
    keys = he.eftName.map(eft_key)
    vocab = set(keys)
    row = {m: i for i, m in enumerate(s.herb.medCd)}
    out = [set() for _ in row]
    for m, k in zip(he.medCd, keys):
        if m in row:
            out[row[m]].add(k)
    for terms in out:
        terms |= {half for k in terms if len(k) == 4 and k[:2] in vocab and k[2:] in vocab for half in (k[:2], k[2:])}
    return out


JOINED = re.compile(r'\s*[,·]\s*|\s+및\s+')                       # joiners of the pieces of a used-part value: ' 및 ', ',' and '·'


def used_parts(s):
    """Used-part values of every herb (useTgt of data/ktkp_api/mat/<medCd>.xml; empty set without a record or field). A value made of
    pieces joined by ' 및 ', ',' or '·' is kept whole and also gives every piece that is itself a used-part value of some herb record
    (user decision 2026-11-24)."""
    norm = lambda x: ' '.join(x.split())
    out = []
    for m in s.herb.medCd:
        p = Path(s.G['T']).parent / 'mat' / f'{m}.xml'
        texts = [e.text or '' for e in ET.parse(p).getroot().iter('useTgt')] if p.exists() else []
        out.append({norm(t) for t in texts if norm(t)})
    vocab = set().union(*out)
    return [v | {q for x in v for q in JOINED.split(x) if q in vocab} for v in out]


def taxonomy_values(s, path=TAXONOMY):
    """H4 values of every herb of s.herb: the GBIF accepted families of its famNm ('|'-separated in the file's column family; when it is
    empty, the normalised famNm itself), 'order:' + each order and 'class:' + each class. The join key is map_gbif.norm(famNm) (NFKC,
    whitespace collapsed); a herb without a famNm has none. Stops when a famNm is not in the table (the table was built from another
    herb.tsv)."""
    tax = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False).set_index('famNm')
    out = []
    for f in s.herb.famNm:
        n = map_gbif.norm(f)
        if not n:
            out.append(set())
            continue
        if n not in tax.index:
            raise RuntimeError(f'famNm {n!r} is not in {path}: run map_gbif.py build')
        r = tax.loc[n]
        split = lambda v: {x for x in v.split('|') if x}
        out.append((split(r.family) or {n}) | {f'order:{o}' for o in split(r.order)} | {f'class:{c}' for c in split(r['class'])})
    return out


def herb_blocks(s, herbs):
    """The label-free blocks H1-H4, C1 and C2 of every herb: name -> (matrix, has). s: the step3_models module; herbs: the
    herbs of the fitting formulas (they define the H2-H4 columns)."""
    read = lambda p, **k: pd.read_csv(p, sep='\t', dtype=str, keep_default_na=False, **k)
    status = read(HERE / 'results' / 'structure_mapping' / 'chem_structure.tsv', usecols=['chemCd', 'status'])
    mapped = set(status.chemCd[status.status == 'matched_formula_ok']) & set(read(f'{s.G["T"]}/chem.tsv').chemCd)
    links = read(f'{s.G["T"]}/herb_chem.tsv')
    n_mapped = links[links.chemCd.isin(mapped)].drop_duplicates(['medCd', 'chemCd']).medCd.value_counts()
    bits = pd.read_csv(HERE / 'results' / 'structure_bits' / 'herb_bits.tsv.gz', sep='\t', dtype={'medCd': str})
    row = pd.Series(np.arange(s.nH), index=s.herb.medCd.to_numpy())
    bits = bits[bits.medCd.isin(row.index)]
    C2 = np.zeros((s.nH, NBITS), np.float32)
    C2[row[bits.medCd].to_numpy(), bits.bit.to_numpy()] = bits.n_compounds.to_numpy() / n_mapped[bits.medCd].to_numpy()
    H1 = s.HF.astype(np.float32)
    H2 = indicators(efficacy_terms(s), herbs)
    H3 = indicators(used_parts(s), herbs)
    H4 = indicators(taxonomy_values(s), herbs)
    return dict(H1=(H1, H1.any(1)), H2=(H2, H2.any(1)), H3=(H3, H3.any(1)), H4=(H4, H4.any(1)),
                C1=(s.CH['cls'].astype(np.float32), s.CH['has'].copy()), C2=(C2, C2.any(1)))


def documented(s):
    """Formula x indication incidence of every documented indication (columns: positions of s.IND, the first axis of s.A3d)."""
    sets = [{s.ind_pos[d] for d in s.G['ind_of'][p]} for p in s.AF.preCd]
    n = [len(x) for x in sets]
    return sp.csr_matrix((np.ones(sum(n), np.float32), np.concatenate([sorted(x) for x in sets]), np.r_[0, np.cumsum(n)]),
                         shape=(len(sets), len(s.ind_pos)))


def listed_all(s, rule):
    """Block I over every indication (columns as documented()): rule 'code' (L1) or 'name' (L3)."""
    L = (s.A3d[:, :, 0 if rule == 'code' else 2].T > 0).astype(np.float32)
    return L, L.any(1)


def listed(s, vocab, rule):
    """Block I over the fold vocabulary (indices into step3_models.V) with match rule 'code' (L1) or 'name' (L3)."""
    if rule == 'code':
        L = s.A3d[[s.ind_pos[d] for d in s.V[vocab]], :, 0].T
    else:
        L = s.B3[:, vocab]
    L = (L > 0).astype(np.float32)
    return L, L.any(1)


def co_use(X, ref, hv):
    """Block R from the reference formulas ref (X: formula x herb incidence, csr; hv: the fold's herb vocabulary): row h =
    P(h' | h) = n(h, h') / (co-uses of h with every other herb), columns the herbs hv, own column 0; a herb that is never
    co-used has a zero row."""
    Xr = sp.csr_matrix(X[ref])
    n = np.asarray(Xr.sum(0)).ravel()
    C = (Xr.T @ Xr).tocsr()                                         # co-use counts; the diagonal holds n
    total = np.asarray(C.sum(1)).ravel() - n
    R = np.asarray(C[:, hv].todense(), np.float32) / np.maximum(total, 1)[:, None].astype(np.float32)
    R[hv, np.arange(len(hv))] = 0
    return R, n > 0


def usage(X, W, ref, fd):
    """Block U from the reference formulas ref (X: formula x herb incidence, csr; W: dose shares, csr, rows of fully dosed
    formulas sum to 1; fd: fully dosed mask): log share over all reference formulas, median and lead share over the fully dosed
    ones (NaN for a herb without one)."""
    n = np.asarray(sp.csr_matrix(X[ref]).sum(0)).ravel()
    Wf = sp.csr_matrix(W[ref[fd[ref]]], dtype=np.float32)
    Wf.eliminate_zeros()
    top = np.repeat(Wf.max(1).toarray().ravel(), np.diff(Wf.indptr))
    lead = sp.csr_matrix(((Wf.data >= top).astype(np.float32), Wf.indices, Wf.indptr), shape=Wf.shape).tocsc()
    Wc = Wf.tocsc()
    m = np.diff(Wc.indptr)
    has, dosed = n > 0, m > 0
    assert not (dosed & ~has).any()                                 # a dose share belongs to a herb of the formula
    U = np.zeros((X.shape[1], 3), np.float32)
    U[has, 0] = np.log(n[has] / len(ref))
    U[has & ~dosed, 1:] = np.nan
    U[dosed, 1] = [np.median(Wc.data[Wc.indptr[j]:Wc.indptr[j + 1]]) for j in np.flatnonzero(dosed)]
    U[dosed, 2] = np.asarray(lead.sum(0)).ravel()[dosed] / m[dosed]
    return U, has


def pool(W, V, has):
    """Formula profiles: rows of W (formula x herb weights) applied to the herb vectors V of the herbs that have the block,
    renormalised over those herbs; in a column where some herb has NaN (U's dose columns) over the herbs with a value there."""
    Wc = sp.csr_matrix(W, dtype=np.float32)
    Wb = Wc @ sp.diags(has.astype(np.float32))
    tot = np.asarray(Wb.sum(1)).ravel()
    P = (np.asarray(Wb @ V, np.float32) / np.where(tot > 0, tot, np.nan)[:, None]).astype(np.float32)
    for j in np.flatnonzero(np.isnan(V).any(0)):
        Wj = Wc @ sp.diags((has & ~np.isnan(V[:, j])).astype(np.float32))
        den = np.asarray(Wj.sum(1)).ravel()
        P[:, j] = np.asarray(Wj @ np.nan_to_num(V[:, j])).ravel() / np.where(den > 0, den, np.nan)
    return P


def coverage(W, has):
    """Block coverage c_b(F): the summed dose shares (rows of W) of the formula's herbs that have the block."""
    return np.asarray(sp.csr_matrix(W, dtype=np.float32) @ has.astype(np.float32)).ravel()


MATCHED = ('H1', 'H2', 'H3', 'H4', 'R', 'C1', 'C2')     # the blocks that get a matching column match:<b>; U is not matched (DESIGN 5)


def centroids(Q, P, c):
    """Centroid mu_b(e) of every indication e (user decision 2026-11-24): the unweighted mean of the profiles P (reference formulas x
    columns; dense or sparse) of the reference formulas that document e (Q: reference formulas x indications, nonzero = documented) and
    have block coverage c > 0; a row of NaN for an indication without such a formula. float64. The composition block K (user decision
    2026-11-25) is passed with c all ones: every fully dosed reference formula counts and P is its dose shares over the candidate herbs."""
    keep = np.flatnonzero(np.asarray(c) > 0)
    A = sp.csr_matrix(Q[keep] > 0, dtype=np.float64)
    n = np.asarray(A.sum(0)).ravel()
    S = A.T @ (sp.csr_matrix(P, dtype=np.float64)[keep] if sp.issparse(P) else np.asarray(P, np.float64)[keep])
    return np.asarray(S.todense() if sp.issparse(S) else S) / np.where(n > 0, n, np.nan)[:, None]


def query_centroid(Q, mu):
    """nu_b(Q): for each row of Q (queries x indications of the fold vocabulary, nonzero = in the query) the mean of the centroids mu (indications
    x columns) of its indications that have one (rows of mu without NaN); a row of NaN for a query none of whose indications has one."""
    has = ~np.isnan(mu).any(1)
    A = sp.csr_matrix(Q[:, np.flatnonzero(has)] > 0, dtype=np.float64)
    n = np.asarray(A.sum(1)).ravel()
    return np.asarray(A @ np.asarray(mu, np.float64)[has]) / np.where(n > 0, n, np.nan)[:, None]


def unit(M):
    """Rows of M scaled to length 1 (float32) and a mask of the rows that have a direction: a row with a NaN or a zero norm is zeros
    in the matrix and False in the mask (its cosine is undefined)."""
    M = np.asarray(M, np.float64)
    norm = np.sqrt((M * M).sum(1))
    ok = np.isfinite(norm) & (norm > 0)
    U = np.zeros(M.shape, np.float32)
    U[ok] = M[ok] / norm[ok, None]
    return U, ok


def cosines(L, right):
    """Cosines of every row of L (rows x columns) with every row of the matrix whose unit rows `right` = unit(R) holds: rows x len(R),
    float32; NaN where either vector has a NaN or a zero norm."""
    Lu, lok = unit(L)
    Ru, rok = right
    S = Lu @ Ru.T
    S[~lok] = np.nan
    S[:, ~rok] = np.nan
    return S


def permutation(herbs, n, seed):
    """Index map of length n: the herbs `herbs` permuted among themselves with a fixed seed, every other index fixed.
    Applied as V[p], has[p]: herb h takes the vector of herb p[h]."""
    p = np.arange(n)
    herbs = np.sort(herbs)
    p[herbs] = herbs[np.random.default_rng(seed).permutation(len(herbs))]
    return p


def p_value(null, observed):
    """One-sided permutation p: (1 + #null >= observed) / (1 + #null)."""
    null = np.asarray(null)
    return (1 + int((null >= observed).sum())) / (1 + len(null))


def platt(score, y):
    """Platt scaling: maximum-likelihood logistic regression of the label on the score, by Newton's method with step halving
    until the gradient of the negative log-likelihood is ~0 (largest component <= 1e-10 per row); returns (slope, intercept)."""
    X = np.column_stack([np.asarray(score, np.float64).ravel(), np.ones(np.size(score))])
    y = np.asarray(y, np.float64).ravel()
    assert 0 < y.sum() < len(y), 'Platt scaling needs rows with and without a positive'
    nll = lambda w: np.sum(np.logaddexp(0, X @ w) - y * (X @ w))
    w = np.array([0.0, np.log(y.mean() / (1 - y.mean()))])
    f = nll(w)
    for _ in range(200):
        p = expit(X @ w)
        g = X.T @ (p - y)
        if np.abs(g).max() <= 1e-10 * len(y):
            return float(w[0]), float(w[1])
        step, t = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X, g), 1.0
        while nll(w - t * step) > f + 1e-12 * abs(f) and t > 1e-12:     # rounding near the optimum
            t /= 2
        w = w - t * step
        f = nll(w)
    raise RuntimeError(f'Platt scaling did not converge: gradient {g}')


def citl(z, y):
    """Calibration-in-the-large: the intercept a of the logistic regression of y on the logit z with z as offset and slope 1
    (maximum likelihood, Newton's method with step halving; a = 0 when the predicted probabilities sum to the positives)."""
    z, y = np.asarray(z, np.float64).ravel(), np.asarray(y, np.float64).ravel()
    assert 0 < y.sum() < len(y), 'calibration-in-the-large needs rows with and without a positive'
    nll = lambda a: np.sum(np.logaddexp(0, z + a) - y * (z + a))
    a = 0.0
    for _ in range(200):
        p = expit(z + a)
        g = np.sum(p - y)
        if abs(g) <= 1e-10 * len(y):
            return float(a)
        step, t = g / np.sum(p * (1 - p)), 1.0
        while nll(a - t * step) > nll(a) + 1e-12 * abs(nll(a)) and t > 1e-12:
            t /= 2
        a -= t * step
    raise RuntimeError(f'calibration-in-the-large did not converge: gradient {g}')


def label_auc(S, P, lin, M, chunk=256):
    """Label-AUC of one split (DESIGN 7, user decision 2026-12-02). For each candidate (column of S), the ROC AUC of the formulas'
    scores with the formulas that document it (P) against the others, ties counting half, each formula r weighted by M[b, lin[r]] for
    every row b of M (draws x lineages: a lineage-bootstrap draw gives each formula its lineage's multiplicity, so an integer weight is
    that many copies of the formula; a row of ones is the plain AUC). A candidate counts in row b only when its positives and its
    negatives both have weight there. Returns (macro, weighted), one value per row of M: the mean AUC over the counted candidates, and
    their mean weighted by each candidate's positive weight. S: formulas x candidates scores; P: documented (bool), same shape; lin:
    the lineage index (0 .. M.shape[1] - 1) of each formula.
    For a positive i of candidate j, D[i, l] = the negatives of j in lineage l scored below i plus half of those tied with it; then the
    weighted negatives below i in row b are D[i] . M[b], and the AUC of j is sum_i M[b, lin i] (D[i] . M[b]) / (W+ W-)."""
    S, P, lin, M = np.asarray(S), np.asarray(P, bool), np.asarray(lin), np.asarray(M, np.float64)
    n, L = len(lin), M.shape[1]
    D, plin, starts = [], [], []
    for j in np.flatnonzero(P.any(0)):
        pos, neg = P[:, j], ~P[:, j]
        o = np.argsort(S[neg, j], kind='stable')
        ns, nl = S[neg, j][o], lin[neg][o]                       # the negatives of j by score, with their lineage
        v = np.sort(S[pos, j])
        cut = lambda side: np.searchsorted(v, ns, side=side)    # per negative: how many positives score at most (right) / below (left) it
        below = lambda c: np.cumsum(np.bincount(c * L + nl, minlength=(len(v) + 1) * L).reshape(len(v) + 1, L), 0)[:len(v)]
        starts.append(sum(map(len, D)))
        D.append(0.5 * (below(cut('right')) + below(cut('left'))))     # strictly below the positive, plus half of the ties
        plin.append(lin[pos][np.argsort(S[pos, j], kind='stable')])
    if not D:
        return np.full(len(M), np.nan), np.full(len(M), np.nan)
    D, plin, starts = np.vstack(D), np.concatenate(plin), np.array(starts)
    nl_all = np.bincount(lin, minlength=L).astype(np.float64)           # formulas per lineage
    macro, weighted = np.empty(len(M)), np.empty(len(M))
    for a in range(0, len(M), chunk):
        Mb = M[a:a + chunk]
        wp = Mb[:, plin]                                                  # draws x positives: each positive's weight
        num = np.add.reduceat(wp * (Mb @ D.T), starts, axis=1)            # draws x candidates with a positive
        Wp = np.add.reduceat(wp, starts, axis=1)
        Wn = (Mb @ nl_all)[:, None] - Wp
        ok = (Wp > 0) & (Wn > 0)
        with np.errstate(invalid='ignore', divide='ignore'):
            auc = np.where(ok, num / (Wp * Wn), 0.0)
            macro[a:a + chunk] = auc.sum(1) / ok.sum(1)
            weighted[a:a + chunk] = (auc * Wp * ok).sum(1) / (Wp * ok).sum(1)
    return macro, weighted


def log_loss_bits(score, y, ab):
    """Log loss in bits of each entry after Platt scaling with ab = (slope, intercept)."""
    z = ab[0] * np.asarray(score, np.float64) + ab[1]
    return np.where(y, np.logaddexp(0, -z), np.logaddexp(0, z)) / np.log(2)


def ndcg_from_hits(rel, documented):
    """nDCG with binary gains of rows whose top-k hits are rel (rows x k, best first): the DCG over the ideal DCG of min(k,
    documented items); NaN when nothing is documented."""
    disc = 1 / np.log2(np.arange(2, rel.shape[1] + 2))
    ideal = np.concatenate(([np.nan], np.cumsum(disc)))[np.minimum(documented, rel.shape[1]).astype(int)]
    return rel @ disc / ideal


def rank_metrics(S, P, documented, tie, cutoffs=(TOP,)):
    """Per row of S (scores, rows x candidates) and P (documented candidates): nDCG@k with binary gains over the ideal DCG of
    min(k, `documented`) items (every documented item of the row, candidate or not, as Recall's denominator; 0 when no documented
    item is a candidate, NaN only when nothing is documented) and Recall@k = hits / `documented`, for every k of cutoffs (keys
    ndcg, recall for k = TOP, ndcg<k>, recall<k> otherwise); ROC AUC over the candidates (outer_cv.auc_rows; NaN without a
    positive or without a negative candidate). Ties in a fixed order: tie[j] is the key of candidate j."""
    order = np.lexsort((np.broadcast_to(tie, S.shape), -S), axis=1)
    out = {}
    for k in cutoffs:
        top = order[:, :k]
        rel = np.take_along_axis(P, top, 1)
        sfx = '' if k == TOP else str(k)
        out[f'ndcg{sfx}'], out[f'recall{sfx}'] = ndcg_from_hits(rel, documented), rel.sum(1) / documented
    out['auc'] = auc_rows(S, P, np.ones_like(P))
    return out
