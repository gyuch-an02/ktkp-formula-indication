#!/usr/bin/env python3
"""Brute-force check of the source-C statistics and the dose-weighted herb rate in step3_models.label_stats.

References: the fitting lineages of seed 0, fold 0 (step3_models.cv_masks); targets: 40 random fully dosed formulas of the
held-out fold. Recomputed here with Python sets from herb_chem.tsv / chem.tsv and the formulas' herb lists:
1. compound rates: P(e | compound c) over reference formulas whose herbs list c, compounds in >= 5 references; max, mean and
   the mean weighted by the summed dose shares of the target's herbs that list c;
2. herb rates weighted by dose share (herb_rate_dose);
3. compound-set neighbour vote: the 20 references with the highest set cosine |A & B| / sqrt(|A| |B|), excluding the target's
   lineage, herb-set Jaccard >= 0.9 and similarity 0, and the herb-disjoint variant (no shared herb) (checked on targets
   without a tie at the 20th place);
4. formula-level summaries: number of compounds, share of herbs with compounds, mean pairwise compound Jaccard of the herbs.
Checks 1, 3 and 4 are repeated for the structure source S (added 2026-11-22 night), with each herb's fingerprint bits from
results/structure_bits/herb_bits.tsv.gz as its items in place of its compounds (the herb-disjoint vote exists only for C).
Run: python test_chem_stats.py   (about 3 min; exit code 1 on any failure)
"""
import collections
import csv
import gzip
import itertools
import math
import os
import sys

import numpy as np

os.environ.setdefault('STEP3_OUT', 'outer_cv/_selftest/chem_stats')
os.environ['KTKP_STRUCT'] = '1'          # also build the structure source S
import step3_models as s  # noqa: E402

ok = True


def check(name, cond, detail=''):
    global ok
    ok &= bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name + (f' ({detail})' if detail else ''))


tab = s.G['T']
known = {r['chemCd'] for r in csv.DictReader(open(f'{tab}/chem.tsv', encoding='utf-8'), delimiter='\t')}
comp_of_herb = collections.defaultdict(set)
for r in csv.DictReader(open(f'{tab}/herb_chem.tsv', encoding='utf-8'), delimiter='\t'):
    if r['chemCd'] in known:
        comp_of_herb[r['medCd']].add(r['chemCd'])
bits_of_herb = collections.defaultdict(set)
for r in csv.DictReader(gzip.open(f'{s.HERE}/results/structure_bits/herb_bits.tsv.gz', 'rt', encoding='utf-8'), delimiter='\t'):
    bits_of_herb[r['medCd']].add(int(r['bit']))
herbs = s.herb.medCd.to_numpy(str)
pre = s.AF.preCd.to_numpy(str)
H = [set(herbs[s.X[i].indices]) for i in range(s.nF)]
union = lambda items: [set().union(*(items[h] for h in hs)) if hs else set() for hs in H]
SOURCES = {'chem': (comp_of_herb, union(comp_of_herb), 'c', s.CHEM_SUM, s.CHEM_SUM_NAMES),
           'struct': (bits_of_herb, union(bits_of_herb), 's', s.STRUCT_SUM, s.STRUCT_SUM_NAMES)}
ind = [set(np.flatnonzero(s.Yf[i])) for i in range(s.nF)]
dose = [dict(zip(herbs[s.Wd[i].indices], s.Wd[i].data)) for i in range(s.nF)]

fold_of = s.cv_masks(0)
P, E = (fold_of >= 0) & (fold_of != 0), fold_of == 0
refs = np.flatnonzero(P)
rng = np.random.default_rng(7)
targets = rng.choice(np.flatnonzero(E & s.fd & (np.diff(s.ZC.indptr) > 0)), 100, replace=False)
Tm = np.zeros(s.nF, bool); Tm[targets] = True
st = s.label_stats(P, Tm)

# 1-2. rates
n_h, joint_h = collections.Counter(), collections.defaultdict(collections.Counter)
for r in refs:
    for h in H[r]:
        n_h[h] += 1; joint_h[h].update(ind[r])


def rates(items, n, joint):
    keep = sorted(k for k in items if n[k] >= s.MINSUP)
    R = np.zeros((len(keep), s.nV))
    for j, k in enumerate(keep):
        for v, cnt in joint[k].items():
            R[j, v] = cnt / n[k]
    return keep, R


err = collections.defaultdict(float)
for src, (items, CP, k, _, _) in SOURCES.items():
    n_c, joint_c = collections.Counter(), collections.defaultdict(collections.Counter)
    for r in refs:
        for c in CP[r]:
            n_c[c] += 1; joint_c[c].update(ind[r])
    for t in targets:
        keep, R = rates(CP[t], n_c, joint_c)
        w = np.array([sum(dose[t].get(h, 0.0) for h in H[t] if c in items[h]) for c in keep])
        if keep:
            err[f'{src}_rate_max'] = max(err[f'{src}_rate_max'], np.abs(R.max(0) - st[f'{k}max'][t]).max())
            err[f'{src}_rate_mean'] = max(err[f'{src}_rate_mean'], np.abs(R.mean(0) - st[f'{k}mean'][t]).max())
            err[f'{src}_rate_dose'] = max(err[f'{src}_rate_dose'], np.abs(w @ R / w.sum() - st[f'{k}wmean'][t]).max())
for t in targets:
    keep, R = rates(H[t], n_h, joint_h)
    w = np.array([dose[t][h] for h in keep])
    if keep:
        err['herb_rate_dose'] = max(err['herb_rate_dose'], np.abs(w @ R / w.sum() - st['hwmean'][t]).max())
for k in ('chem_rate_max', 'chem_rate_mean', 'chem_rate_dose', 'herb_rate_dose', 'struct_rate_max', 'struct_rate_mean', 'struct_rate_dose'):
    check(f'{k} equals the brute-force rate', err[k] < 1e-5, f'max |difference| {err[k]:.2g} over {len(targets)} targets x {s.nV} indications')

# 3. compound-set neighbour vote (and the herb-disjoint variant: references sharing no herb with the target); bit-set vote of S
for key, disjoint, CP in (('cknn', False, SOURCES['chem'][1]), ('cknn_dj', True, SOURCES['chem'][1]), ('sknn', False, SOURCES['struct'][1])):
    checked, worst = 0, 0.0
    for t in targets:
        if not CP[t]:
            continue
        sims = []
        for r in refs:
            jac = len(H[t] & H[r]) / len(H[t] | H[r])
            if not CP[r] or s.fam_id[r] == s.fam_id[t] or (jac > 0 if disjoint else jac >= 0.9):
                continue
            sim = len(CP[t] & CP[r]) / math.sqrt(len(CP[t]) * len(CP[r]))
            if sim > 0:
                sims.append((sim, r))
        sims.sort(key=lambda x: -x[0])
        if len(sims) > s.KNN and math.isclose(sims[s.KNN - 1][0], sims[s.KNN][0], rel_tol=1e-6):
            continue
        top = [r for _, r in sims[:s.KNN]]
        vote = np.array([sum(v in ind[r] for r in top) / max(len(top), 1) for v in range(s.nV)])
        worst = max(worst, np.abs(vote - st[key][t]).max())
        checked += 1
    what = 'bit-set (structure) neighbour vote' if key == 'sknn' else f'compound-set neighbour vote{" (herb-disjoint)" if disjoint else ""}'
    check(f'{what} equals the brute-force vote', checked >= 20 and worst < 1e-5,
          f'{checked} targets without a tie at place {s.KNN}, max |difference| {worst:.2g}')

# 4. formula-level summaries
for src, (items, CP, _, SUM, NAMES) in SOURCES.items():
    col = {n: j for j, n in enumerate(NAMES)}
    e1 = max(abs(len(CP[t]) - SUM[t, col[f'{src}_n_compounds']]) for t in targets)
    e2 = max(abs(sum(bool(items[h]) for h in H[t]) / len(H[t]) - SUM[t, col[f'{src}_herb_coverage']]) for t in targets)
    e3 = 0.0
    for t in targets:
        cov = sorted(h for h in H[t] if items[h])
        if len(cov) >= 2:
            jac = np.mean([len(items[a] & items[b]) / len(items[a] | items[b]) for a, b in itertools.combinations(cov, 2)])
            e3 = max(e3, abs(jac - SUM[t, col[f'{src}_pair_jaccard']]))
    what = 'compounds' if src == 'chem' else 'fingerprint bits'
    check(f'number of {what}' if src == 'chem' else 'number of fingerprint bits (struct_n_compounds)', e1 == 0, f'max |difference| {e1}')
    check(f'share of herbs with {what}', e2 < 1e-6, f'max |difference| {e2:.2g}')
    check(f'mean pairwise {"compound" if src == "chem" else "bit-set"} Jaccard of the herbs', e3 < 1e-5, f'max |difference| {e3:.2g}')
sys.exit(0 if ok else 1)
