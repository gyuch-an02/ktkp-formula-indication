#!/usr/bin/env python3
"""Case studies of DESIGN 12 (presentation questions of 2026-11-30; post hoc and descriptive, no fit, no test statistic). They read the Task 1
code-level cross-validation outputs of a run (results/simple_t1/_work/s<seed>_f<fold>: formulas.tsv.gz, positives.tsv.gz,
candidates.tsv.gz, top10.npz) and the tables (data/ktkp_api/tables), and write results/case_study/:
  12-1  hard_lineages.tsv     the lineages with >= MIN_FORMULAS evaluated CV formulas, their nDCG@10 (the report's summary: formula ->
                              (lineage, seed) mean -> seed mean) for B2, B3 and the full model, the five lowest of the full model marked
        relations.tsv         per group (each of the five, the five together, every CV formula) and per documented indication's vocabulary
                              status: its relation to the full model's top 10 (hit, name-related, same IPC class, catch-all class only, none)
        hard_formulas.tsv     per formula of the five lineages (CV seed 0): the documented indications with both values, the top 10 by name
  12-2  outside_union.tsv     every CV documented pair in the candidate vocabulary of all three seeds and outside the union of the formula's
                              herbs' listed indications, with its ranks (B1, B2, B3, full; per seed) and whether it is selected
        examples.tsv          the five examples (largest median rank gain of the full model over B2, one per lineage and indication)
        associations.tsv      per example, in the train formulas outside its lineage: P(e), P(e | h) per herb, the top pairs P(e | h, h')
  README.md                   the tables in Markdown
    python case_study.py [--run DIR] [--out DIR]
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

import provenance as pv
from ktkp_parse import name_matcher

HERE = Path(__file__).resolve().parent
TABLES = HERE.parents[1] / 'data' / 'ktkp_api' / 'tables'
FULL, SEEDS, FOLDS, TOP = 'B3+H+R+C', (0, 1, 2), (0, 1, 2, 3, 4), 10
RANKED = ('B1', 'B2', 'B3', FULL)
MIN_FORMULAS, N_HARD, N_EXAMPLES, MIN_PAIR, N_PAIRS, MINLEN = 10, 5, 5, 5, 3, 2   # DESIGN 12; MINLEN: the name rule's shorter name (DESIGN 5)
CATCH_ALL = {'A61P 43/00', 'A61P'}                    # IPC classes that alone do not count as the same class (DESIGN 12-1)
RELATIONS = ('hit', 'name-related', 'same IPC class', 'catch-all class only', 'none')


def read(path, **kw):
    return pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False, **kw)


def load_run(run):
    """Per CV split: the formulas table, the positives, the candidate list and the full model's top 10 as disease codes."""
    out = []
    for sd in SEEDS:
        for k in FOLDS:
            w = run / '_work' / f's{sd}_f{k}'
            f = pd.read_csv(w / 'formulas.tsv.gz', sep='\t', dtype={'formula': str, 'lineage': str})
            p = pd.read_csv(w / 'positives.tsv.gz', sep='\t', dtype={'formula': str, 'lineage': str, 'candidate': str})
            cand = pd.read_csv(w / 'candidates.tsv.gz', sep='\t', dtype={'candidate': str}).candidate.to_numpy()
            z = np.load(w / 'top10.npz')
            out.append(dict(seed=sd, fold=k, formulas=f.assign(seed=sd), positives=p.assign(seed=sd), cand=set(cand),
                            top={m: {F: list(t) for F, t in zip(f.formula, cand[z[m]])} for m in (FULL, 'B1')}))
    return out


def lineage_values(formulas, cols):
    """The report's summary per lineage: formula values -> (lineage, seed) mean -> seed mean; and the distinct formulas per lineage."""
    v = formulas.groupby(['lineage', 'seed'])[cols].mean().groupby('lineage').mean()
    return v.assign(formulas=formulas.groupby('lineage').formula.nunique())


def hard_lineages(values, col=f'ndcg_{FULL}', n=N_HARD, min_formulas=MIN_FORMULAS):
    """DESIGN 12-1: the n lineages with >= min_formulas formulas whose col is lowest (ties: lineage key order)."""
    v = values[values.formulas >= min_formulas].reset_index().sort_values([col, 'lineage'], kind='stable')
    return list(v.lineage[:n])


def ipc_sets(disease):
    return {c: set(v.split('|')) - {''} for c, v in zip(disease.disCd, disease.ipc)}


def name_related(disease, universe):
    """For every disease code: the codes of `universe` linked to it by the name rule of DESIGN 5 (names and aliases on both sides; hanja when
    both names have hanja, Hangul otherwise; containment with the shorter name >= MINLEN), itself excluded."""
    names = dict(zip(disease.disCd, disease.name))
    alias = {c: [a.strip() for a in s.split('|') if a.strip()] for c, s in zip(disease.disCd, disease.aliases)}
    pos = sorted(universe)
    match = name_matcher([(names[c], i) for i, c in enumerate(pos)] + [(a, i) for i, c in enumerate(pos) for a in alias[c]], MINLEN)
    return lambda d: {pos[i] for i in match([names[d]] + alias[d])} - {d}


def relation(d, top, in_vocab, related, ipc):
    """DESIGN 12-1: the relation of documented indication d to a top-10 list, the first that holds of: hit (d itself is in the list; in the
    vocabulary only), name-related (a candidate linked to d by the name rule), same IPC class (a candidate sharing an A61P subgroup other than
    the catch-all ones), catch-all class only (sharing only 43/00 or bare A61P), none."""
    if in_vocab and d in top:
        return 'hit'
    if related(d) & set(top):
        return 'name-related'
    shared = set().union(*(ipc[d] & ipc[c] for c in top)) if top else set()
    if shared - CATCH_ALL:
        return 'same IPC class'
    return 'catch-all class only' if shared else 'none'


def relation_rows(splits, documented, related, ipc):
    """One row per documented (formula, indication, seed) of the CV splits: lineage, in_vocab, relation to the full model's top 10 and, the
    reference of DESIGN 12-1, to B1's top 10 (the candidate frequency only: the same list for every formula)."""
    rows = []
    for s in splits:
        for F, lin in zip(s['formulas'].formula, s['formulas'].lineage):
            for d in documented.get(F, ()):
                iv = d in s['cand']
                rows.append((F, lin, s['seed'], d, iv, relation(d, s['top'][FULL][F], iv, related, ipc), relation(d, s['top']['B1'][F], iv, related, ipc)))
    return pd.DataFrame(rows, columns=['formula', 'lineage', 'seed', 'indication', 'in_vocab', 'relation', 'relation_B1'])


def relation_table(rel, groups):
    """Per named group of lineages (None: every lineage), vocabulary status and relation: the documented indications (formula, indication, seed)
    and their share in the group, for the full model's top 10 (pairs, share) and for B1's (pairs_B1, share_B1)."""
    out = []
    for name, lins in groups:
        g = rel if lins is None else rel[rel.lineage.isin(lins)]
        c, c1 = g.groupby(['in_vocab', 'relation']).size(), g.groupby(['in_vocab', 'relation_B1']).size()
        for iv, r in sorted(set(c.index) | set(c1.index), key=lambda x: (not x[0], RELATIONS.index(x[1]))):
            n, n1 = int(c.get((iv, r), 0)), int(c1.get((iv, r), 0))
            out.append(dict(group=name, in_vocab=iv, relation=r, pairs=n, share=n / len(g), pairs_B1=n1, share_B1=n1 / len(g),
                            lineages=g.lineage.nunique(), formulas=g.formula.nunique()))
    t = pd.DataFrame(out)
    t['o'] = t.relation.map(RELATIONS.index)
    return t.sort_values(['group', 'in_vocab', 'o'], ascending=[True, False, True], kind='stable').drop(columns='o')


def outside_union(splits, union):
    """DESIGN 12-2: the CV documented pairs in the candidate vocabulary of every seed (a positive row in every seed) and outside the union of
    the formula's herbs' listed indications; per pair the ranks of RANKED per seed, and selected = full model in the top 10 in every seed and
    B2 in none."""
    p = pd.concat([s['positives'] for s in splits], ignore_index=True)
    p = p[[d not in union.get(F, set()) for F, d in zip(p.formula, p.candidate)]]
    w = p.pivot_table(index=['formula', 'lineage', 'candidate'], columns='seed', values=[f'rank_{m}' for m in RANKED], aggfunc='first')
    w.columns = [f'{a}_s{b}' for a, b in w.columns]
    w = w.dropna().reset_index()                                  # in the vocabulary of every seed
    r = lambda m: w[[f'rank_{m}_s{sd}' for sd in SEEDS]]
    w['selected'] = (r(FULL) <= TOP).all(axis=1) & (r('B2') > TOP).all(axis=1)
    w['gain'] = np.median(r('B2').to_numpy() - r(FULL).to_numpy(), axis=1)
    return w


def examples(pairs, n=N_EXAMPLES):
    """DESIGN 12-2: the selected pairs by the median rank gain (B2 rank - full rank), largest first (ties: formula, candidate), one per lineage
    and per indication, n of them."""
    s = pairs[pairs.selected].sort_values(['gain', 'formula', 'candidate'], ascending=[False, True, True], kind='stable')
    out, lins, inds = [], set(), set()
    for r in s.itertuples():
        if r.lineage in lins or r.candidate in inds:
            continue
        out.append(r.Index)
        lins.add(r.lineage); inds.add(r.candidate)
        if len(out) == n:
            break
    return pairs.loc[out]


def associations(herbs_of, docs, ref, F, e, min_pair=MIN_PAIR, n_pairs=N_PAIRS):
    """DESIGN 12-2, in the reference formulas ref (the train formulas outside F's lineage): P(e); P(e | h) and n(h) per herb of F; the n_pairs
    pairs of F's herbs with >= min_pair reference formulas and the highest P(e | h, h') (ties: herb codes), with n(h, h'), P(e | h) and P(e | h')."""
    has_e = np.array([e in docs.get(p, ()) for p in ref])
    H = sorted(set(herbs_of[F]))
    inc = {h: np.array([h in herbs_of.get(p, ()) for p in ref]) for h in H}
    single = {h: (int(inc[h].sum()), has_e[inc[h]].mean() if inc[h].any() else np.nan) for h in H}
    pairs = []
    for a, b in itertools.combinations(H, 2):
        m = inc[a] & inc[b]
        if m.sum() >= min_pair:
            pairs.append((a, b, int(m.sum()), has_e[m].mean(), single[a][1], single[b][1]))
    pairs.sort(key=lambda x: (-x[3], x[0], x[1]))
    return has_e.mean(), single, pairs[:n_pairs]


def md(df):
    cols = list(df.columns)
    return '\n'.join(['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)] + ['| ' + ' | '.join(str(v) for v in r) + ' |' for r in df.itertuples(index=False)])


def main(run, out):
    out.mkdir(parents=True, exist_ok=True)
    splits = load_run(run)
    disease, fi, fh, hi = (read(TABLES / f'{n}.tsv') for n in ('disease', 'formula_ind', 'formula_herb', 'herb_ind'))
    formula, herb = read(TABLES / 'formula.tsv'), read(TABLES / 'herb.tsv')
    dname, fname, hname = dict(zip(disease.disCd, disease.name)), dict(zip(formula.preCd, formula.name)), dict(zip(herb.medCd, herb.name))
    documented = fi.groupby('preCd').disCd.apply(lambda s: sorted(set(s))).to_dict()
    ipc = ipc_sets(disease)
    universe = set().union(*(s['cand'] for s in splits))
    related = name_related(disease, universe)

    # ---- 12-1 hard lineages ----
    F = pd.concat([s['formulas'] for s in splits], ignore_index=True)
    vals = lineage_values(F, [f'ndcg_{m}' for m in ('B2', 'B3', FULL)])
    hard = hard_lineages(vals)
    rel = relation_rows(splits, documented, related, ipc)
    vocab = rel.groupby('lineage').in_vocab.mean()
    hl = vals[vals.formulas >= MIN_FORMULAS].reset_index().assign(in_vocab_share=lambda d: d.lineage.map(vocab), hard=lambda d: d.lineage.isin(hard))
    hl = hl.sort_values([f'ndcg_{FULL}', 'lineage'], kind='stable')
    hl.to_csv(out / 'hard_lineages.tsv', sep='\t', index=False)
    rt = relation_table(rel, [*((l, [l]) for l in hard), ('five hardest lineages', hard), ('every CV formula', None)])
    rt.to_csv(out / 'relations.tsv', sep='\t', index=False)
    s0 = rel[(rel.seed == 0) & rel.lineage.isin(hard)]
    tops = {F_: t for s in splits if s['seed'] == 0 for F_, t in s['top'][FULL].items()}
    hf = (s0.assign(item=lambda d: [f'{dname[x]} [{"in" if v else "out"}; {r}]' for x, v, r in zip(d.indication, d.in_vocab, d.relation)])
          .groupby(['lineage', 'formula']).item.apply('; '.join).reset_index())
    hf['name'] = hf.formula.map(fname)
    hf['top10'] = ['; '.join(dname[c] for c in tops[F_]) for F_ in hf.formula]
    hf = hf.assign(o=lambda d: d.lineage.map(hard.index)).sort_values(['o', 'formula']).drop(columns='o')[['lineage', 'formula', 'name', 'item', 'top10']]
    hf.to_csv(out / 'hard_formulas.tsv', sep='\t', index=False)

    # ---- 12-2 outside the union ----
    herbs_of = fh.groupby('preCd').medCd.apply(list).to_dict()
    listed = hi.groupby('medCd').disCd.apply(set).to_dict()
    union = {p: set().union(*(listed.get(h, set()) for h in hs)) for p, hs in herbs_of.items()}
    pairs = outside_union(splits, union)
    pairs.to_csv(out / 'outside_union.tsv', sep='\t', index=False)
    ex = examples(pairs)
    ex = ex.assign(name=ex.formula.map(fname), indication=ex.candidate.map(dname))
    ex.to_csv(out / 'examples.tsv', sep='\t', index=False)
    fa = formula[(formula.ind_known == '1') & (formula.n_ind.astype(int) > 0) & (formula.n_herbs_in_mat.astype(int) > 0)]
    assoc = []
    for r in ex.itertuples():
        ref = list(fa.preCd[(fa.split_lineage == 'train') & (fa.lineage != r.lineage)])
        pe, single, top = associations(herbs_of, documented, ref, r.formula, r.candidate)
        d = fh[fh.preCd == r.formula].assign(dose=lambda x: pd.to_numeric(x.dose_g, errors='coerce'))
        share = (d.dose / d.dose.sum()).round(3).tolist() if d.dose.notna().all() else [np.nan] * len(d)
        for h, sh in zip(d.medCd, share):
            n, ph = single.get(h, (0, np.nan))
            assoc.append(dict(formula=r.formula, indication=r.candidate, kind='herb', herbs=hname.get(h, h), dose_share=sh, n=n, p_e=ph, p_e_base=pe))
        for a, b, n, p, pa, pb in top:
            assoc.append(dict(formula=r.formula, indication=r.candidate, kind='pair', herbs=f'{hname.get(a, a)} + {hname.get(b, b)}', n=n, p_e=p,
                              p_e_first=pa, p_e_second=pb, p_e_base=pe))
    A = pd.DataFrame(assoc)
    A.to_csv(out / 'associations.tsv', sep='\t', index=False)

    # ---- README ----
    rankcols = {m: [f'rank_{m}_s{sd}' for sd in SEEDS] for m in RANKED}
    exs = ex.assign(**{f'rank {m} (s0/s1/s2)': ['/'.join(str(int(x)) for x in row) for row in ex[c].to_numpy()] for m, c in rankcols.items()})
    n_base, n_sel = len(pairs), int(pairs.selected.sum())
    lines = ['# Case studies (DESIGN 12; post hoc, descriptive)', '',
             f'Run: `{run}` (Task 1, code level, cross-validation seeds {", ".join(map(str, SEEDS))}). No model was fitted for these tables.', '',
             '## 12-1 Lineages that are hard to predict', '',
             f'Lineages with >= {MIN_FORMULAS} evaluated CV formulas: {len(hl)}. nDCG@10 per lineage as in the report (formula -> (lineage, seed) -> seed mean); '
             f'in_vocab_share: documented indications (formula, indication, seed) in the fold\'s candidate vocabulary. The {N_HARD} lowest of the full model:', '',
             md(hl[hl.hard][['lineage', 'formulas', 'ndcg_B2', 'ndcg_B3', f'ndcg_{FULL}', 'in_vocab_share']].round(4)), '',
             'Relation of each documented indication to the full model\'s top 10 (first that holds: hit, name-related by the name rule of DESIGN 5, '
             'same IPC A61P subgroup other than 43/00 and bare A61P, only those catch-all classes, none); share: of the group\'s documented indications '
             '(formula, indication, seed); pairs_B1, share_B1: the same for B1\'s top 10 (candidate frequency only, one list for every formula), the reference:', '',
             md(rt.assign(share=rt.share.round(3), share_B1=rt.share_B1.round(3))), '',
             'Formulas of the five lineages (CV seed 0): documented indications [in or out of the vocabulary; relation] and the full model\'s top 10: '
             '`hard_formulas.tsv`.', '',
             '## 12-2 Indications outside the union of the herbs\' listed indications that the full model ranks in the top 10', '',
             f'Documented CV pairs in the candidate vocabulary of all three seeds and outside the union: {n_base}. Of these, ranked in the top 10 by '
             f'{FULL} in every seed and by B2 in none: {n_sel} ({n_sel / n_base:.1%}).', '',
             f'Examples: the largest median rank gain over B2, one per lineage and indication:', '',
             md(exs[['formula', 'name', 'lineage', 'indication', *[f'rank {m} (s0/s1/s2)' for m in RANKED]]]), '',
             'Associations in the train formulas outside the example\'s lineage (`associations.tsv`): P(e) the share of those formulas documenting e; '
             'per herb of the formula P(e | h) and n(h); the top pairs of its herbs by P(e | h, h\') with >= '
             f'{MIN_PAIR} formulas, next to P(e | h) and P(e | h\'). These are co-occurrences in the literature records, not an interaction or synergy; '
             'pair-specific terms did not replicate across lineages in the aggregate analysis (results/additivity).', '']
    for r in ex.itertuples():
        a = A[(A.formula == r.formula) & (A.indication == r.candidate)]
        lines += [f'### {r.name} ({r.formula}) -> {r.indication}', '',
                  f'P(e) = {a.p_e_base.iloc[0]:.4f}', '',
                  md(a[a.kind == 'herb'][['herbs', 'dose_share', 'n', 'p_e']].round(4)), '',
                  md(a[a.kind == 'pair'][['herbs', 'n', 'p_e', 'p_e_first', 'p_e_second']].round(4)) if (a.kind == 'pair').any() else 'No pair with enough formulas.', '']
    (out / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (out / 'run.json').write_text(json.dumps(dict(run=str(run), stamp=pv.read(run / 'stamp.json')), indent=1))
    print('\n'.join(lines[:12]))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=str(pv.RESULTS / 'simple_t1'))
    ap.add_argument('--out', default=str(pv.RESULTS / 'case_study'))
    a = ap.parse_args()
    main(Path(a.run), Path(a.out))
