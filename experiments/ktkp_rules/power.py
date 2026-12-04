"""Step 3b of the simplified README 13 design: power of the core comparison, from the planted runs of core_run.sh.

A run detects the planted pair effects on a metric when nested CV gives the pair terms weight (pair scale > 0) and the
95% CI of the test difference (model B - model A) lies above 0. Detection rates over replicates with Wilson 95% CIs,
per odds ratio and share of identifiable terms that carry the effect. Added positives are reported against the real
number of recorded (formula, indication) pairs, to show how far each scenario moves the corpus.
Output: results/additivity/power.tsv.
"""
import glob
import pickle
import numpy as np
import pandas as pd

OUT = 'results/additivity'
METRICS = [('AUC per formula', 'all test formulas'), ('AP per formula', 'all test formulas'),
           ('log-likelihood per formula', 'all test formulas'), ('AUC per indication', 'indications with pair terms')]


def wilson(k, n, z=1.96):
    c = (k + z * z / 2) / (n + z * z); h = z * np.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return c - h, c + h


d = pickle.load(open(f'{OUT}/_work/inputs.pkl', 'rb')); real_pos = int(d['Y'][:d['nF_ktkp']].sum())
R = pd.concat([pd.read_csv(f, sep='\t') for f in glob.glob(f'{OUT}/_work/power/core_*_plant*.tsv')], ignore_index=True)
rows = []
for (o, fr), g in R.groupby(['OR', 'frac']):
    first = g.drop_duplicates('rep'); nrep = len(first); used = first.pair_scale > 0
    base = dict(OR=o, share_of_terms=fr, replicates=nrep, planted_terms=int(first.planted_terms.median()),
                added_positives_median=int(first.flips.median()), added_share_of_real_positives=first.flips.median() / real_pos,
                cv_gives_pairs_weight=used.mean(), cv_weight_lo=wilson(used.sum(), nrep)[0], cv_weight_hi=wilson(used.sum(), nrep)[1])
    for met, sc in METRICS:
        x = g[(g.metric == met) & (g.scope == sc)].set_index('rep').loc[first.rep]
        det = (x.pair_scale.values > 0) & (x.lo.values > 0)
        lo, hi = wilson(det.sum(), nrep)
        rows.append(dict(base, metric=met, scope=sc, detection_rate=det.mean(), detection_lo=lo, detection_hi=hi,
                         mean_diff=x['diff'].mean(), sd_diff=x['diff'].std()))
P = pd.DataFrame(rows).sort_values(['metric', 'share_of_terms', 'OR'])
P.to_csv(f'{OUT}/power.tsv', sep='\t', index=False, float_format='%.4f')
print(f'real recorded (formula, indication) pairs: {real_pos}')
print(P[['metric', 'share_of_terms', 'OR', 'replicates', 'added_share_of_real_positives', 'cv_gives_pairs_weight', 'detection_rate',
         'detection_lo', 'detection_hi', 'mean_diff']].to_string(index=False, float_format='%.3f'))
