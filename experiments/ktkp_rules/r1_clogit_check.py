#!/usr/bin/env python3
"""Dose-rank conditional logit: rules_tests.CLogit (own implementation) against the standard implementation
R survival::clogit(method = "exact") on the same strata (results/rules/_work/r1_strata.pkl), for the
reported configuration (dose-rank coding, all books; train and test).

    python r1_clogit_check.py    -> results/rules/r1_clogit_check.tsv
"""
import pickle
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

import rules_tests as rt

OUT = Path(rt.OUT)
TERMS = rt.r1_term_names('rank')
R_FIT = '''
suppressMessages(library(survival))
a <- commandArgs(TRUE)
d <- read.delim(a[1])
f <- clogit(y ~ rank1 + rank2 + rank3 + log_popularity + log_n_mono_ind + strata(stratum), data = d, method = "exact")
write.table(data.frame(term = names(coef(f)), beta = unname(coef(f)), se = sqrt(diag(vcov(f)))), a[2],
            sep = "\\t", quote = FALSE, row.names = FALSE)
cat(R.version.string, "survival", as.character(packageVersion("survival")), "\\n")
'''


def main():
    P = pickle.load(open(OUT / '_work' / 'r1_strata.pkl', 'rb'))
    ref = pd.read_csv(OUT / 'r1_coef.tsv', sep='\t')
    ref = ref[(ref.variant == 'primary') & (ref.coding == 'rank') & (ref.scope == 'all')]
    rows = []
    for split in ('train', 'test'):
        Z, y, valid, keep = rt.r1_design(P, P['split'] == split, 'rank')
        beta = rt.CLogit(Z, y, valid).fit()
        s, j = np.nonzero(valid)
        data = pd.DataFrame(Z[s, j], columns=TERMS).assign(stratum=s, y=y[s, j].astype(int))
        src, res = OUT / '_work' / f'r1_clogit_{split}.tsv', OUT / '_work' / f'r1_clogit_{split}_R.tsv'
        data.to_csv(src, sep='\t', index=False)
        subprocess.run(['Rscript', '-e', R_FIT, str(src), str(res)], check=True)
        r = pd.read_csv(res, sep='\t').set_index('term').loc[TERMS]
        old = ref[ref.split == split].set_index('term').loc[TERMS]
        for k, t in enumerate(TERMS):
            rows.append(dict(split=split, term=t, strata=int(keep.sum()), rows=len(data), beta_reported=old.beta[t],
                             beta_refit=beta[k], beta_clogit=r.beta[t], abs_diff=abs(beta[k] - r.beta[t]),
                             or_reported=old.odds_ratio[t], or_clogit=np.exp(r.beta[t]), se_clogit=r.se[t]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'r1_clogit_check.tsv', sep='\t', index=False, float_format='%.8g')
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
