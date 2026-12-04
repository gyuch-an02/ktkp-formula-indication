#!/usr/bin/env python3
"""Compare every C5 point fit with R logistf on the same rows, design and offsets.

Run from experiments/ktkp_rules after the core comparison. Requires R logistf.
Writes results/additivity/replication_logistf_check.tsv and exits 1 on disagreement.
"""
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import replication as r


COEFS = ['gA', 'gB', 'beta']
ATOL = 1e-5
R_FIT = r'''
args <- commandArgs(TRUE)
d <- read.delim(args[1])
ids <- split(seq_len(nrow(d)), d$fit)
ctl <- logistf::logistf.control(maxit = 300, maxstep = 2, collapse = FALSE,
                               lconv = 1e-10, gconv = 1e-9, xconv = 1e-8)
out <- t(vapply(ids, function(i) {
    m <- logistf::logistf(y ~ 0 + a + b + a:b + offset(eta), d[i, ], pl = FALSE, control = ctl)
    c(coef(m)[c("a", "b", "a:b")], m$iter[["full"]])
}, numeric(4)))
write.table(data.frame(fit = as.integer(rownames(out)), gA = out[, 1], gB = out[, 2],
                       beta = out[, 3], iterations = out[, 4]), args[2],
            sep = "\t", quote = FALSE, row.names = FALSE)
cat(R.version.string, "logistf", as.character(packageVersion("logistf")))
'''


def main():
    metadata, blocks = [], []
    for t, (a, b, e) in enumerate(zip(r.ta, r.tb, r.tee)):
        fa, fb = r.herb_rows(a), r.herb_rows(b)
        for split, keep in [('train', r.is_tr), ('test', r.is_te)]:
            fa_split, fb_split = fa[keep[fa]], fb[keep[fb]]
            if split == 'test':
                info, _ = r.test_side(fa, fb, e, theta)
                if min(info[k] for k in r.INFO) < 3:
                    continue
            theta = r.fit_term(fa_split, fb_split, e)['theta']
            f, X = r.groups(fa_split, fb_split)
            blocks.append(pd.DataFrame(dict(fit=len(metadata), a=X[:, 0].astype(int),
                                            b=X[:, 1].astype(int), y=r.Y[f, e].astype(int),
                                            eta=r.off[f, r.col_te[e]])))
            metadata.append(dict(split=split, term=t, **dict(zip(COEFS, theta))))

    with TemporaryDirectory() as tmp:
        script, data, output = (Path(tmp) / name for name in ('check.R', 'data.tsv', 'fits.tsv'))
        script.write_text(R_FIT)
        pd.concat(blocks, ignore_index=True).to_csv(data, sep='\t', index=False)
        run = subprocess.run(['Rscript', '--vanilla', str(script), str(data), str(output)],
                             check=True, text=True, stdout=subprocess.PIPE)
        ref = pd.read_csv(output, sep='\t').set_index('fit')

    own = pd.DataFrame(metadata)
    assert ref.index.is_unique and ref.index.sort_values().equals(own.index), 'R returned different fits'
    error = (own[COEFS] - ref[COEFS]).abs()
    rows = []
    for split, fits in own.groupby('split', sort=False):
        for coef in COEFS:
            diff = error.loc[fits.index, coef]
            i = diff.fillna(np.inf).idxmax()
            rows.append(dict(split=split, coefficient=coef, fits=len(fits), max_abs_diff=diff[i],
                             above_tolerance=int((~diff.le(ATOL)).sum()), tolerance=ATOL,
                             unconverged_r=int((ref.loc[fits.index, 'iterations'] >= 300).sum()),
                             worst_term=own.at[i, 'term'], python_beta=own.at[i, coef],
                             r_beta=ref.at[i, coef], reference=run.stdout.strip()))
    summary = pd.DataFrame(rows)
    summary.to_csv(Path(r.OUT) / 'replication_logistf_check.tsv', sep='\t', index=False, float_format='%.9g')
    print(summary.to_string(index=False))
    return int(summary[['above_tolerance', 'unconverged_r']].to_numpy().any())


if __name__ == '__main__':
    raise SystemExit(main())
