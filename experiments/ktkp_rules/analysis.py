#!/usr/bin/env python3
"""KTKP rule study (earlier analysis): data survey (B), step 1 union coverage (C), step 2 binary classification (D).
Legacy script: the study pipeline (simple_run.py) imports only analysis_static.py (tables, match arrays, vocabulary, X/Wd/C/J, helpers),
which this script also imports. Step 2 and the survey here therefore use that module's vocabulary (indications with >= MIN_VOCAB TRAIN
formulas); a rerun differs in that from the outputs archived before 2026-11-23, which counted all formulas.
Reads data/ktkp_api/tables/*.tsv (built by build_tables.py); writes experiments/ktkp_rules/results/ (KTKP_RESULTS).
No network, no LLM. Fixed seeds; deterministic for a given set of tables.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = ['Noto Sans CJK KR', 'DejaVu Sans']   # Hangul labels
plt.rcParams['axes.unicode_minus'] = False
import analysis_static as _st
from analysis_static import *   # noqa: F401,F403  (tables, match arrays, vocabulary, step-2 helpers: one definition)

R = os.environ.get('KTKP_RESULTS', str(ROOT / 'experiments' / 'ktkp_rules' / 'results'))
os.makedirs(R, exist_ok=True)
LOG = open(f'{R}/run.log', 'w')


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + '\n'); LOG.flush()


LOG.write('\n'.join(_st.LOG_LINES) + '\n')
json.dump(cov_summary, open(f'{R}/coverage_summary.json', 'w'), ensure_ascii=False, indent=1)

# ================================================================ STEP 1
fy = AF.earliest_year.values
mono_key = herb.mono_key if 'mono_key' in herb else herb.mono_book_key
mkey, myear = herb.mono_book_key.values, herb.mono_year.values


def relation(fbooks, fyear, h):
    if mkey[h] == '':
        return 'no_monograph_source'
    if mkey[h] in fbooks:
        return 'same_book'
    if np.isnan(myear[h]) or np.isnan(fyear):
        return 'unknown_year'
    return 'monograph_earlier_or_same_year' if myear[h] <= fyear else 'monograph_later'


rows, sub_rows, emergent = [], [], collections.Counter()
emerg_app = collections.Counter()
uncov_pairs = []
for r in AF.itertuples():
    I = np.array([ind_pos[d] for d in ind_of[r.preCd]])
    Hs = np.array(sorted(set(herbs_of[r.preCd])))
    res = evalset(I, Hs, Hs, raw=True)
    cov = res['cov']
    row = dict(preCd=r.preCd, family=r.base_name, split=r.split, n_herbs=len(Hs), n_ind=len(I), usize=res['usize'],
               null_usize=res['null_usize'])
    for L in range(3):
        row[f'cov_L{L+1}'] = cov[:, L].mean(); row[f'null_L{L+1}'] = res['null_cov'][L]
        row[f'cnt_L{L+1}'] = int(cov[:, L].sum()); row[f'nullcnt_L{L+1}'] = res['null_cnt'][L]
        row[f'prec_L{L+1}'] = res['prec'][L]; row[f'nullprec_L{L+1}'] = res['null_prec'][L]
        row[f'covraw_L{L+1}'] = res['cov_raw'][:, L].mean() if L else cov[:, 0].mean()
        row[f'nullraw_L{L+1}'] = res['null_cov_raw'][L] if L else res['null_cov'][0]
    rows.append(row)
    for i, c in zip(I, cov[:, 2]):
        emerg_app[IND[i]] += 1
        if not c:
            emergent[IND[i]] += 1
    # subsets of herbs by monograph-source relation to the formula's own source books
    fb = set(r.books.split(';'))
    rel = collections.defaultdict(list)
    for h in Hs:
        rel[relation(fb, r.earliest_year, h)].append(h)
    for g, hh in rel.items():
        hh = np.array(hh)
        rs = evalset(I, hh, Hs)
        sub_rows.append(dict(preCd=r.preCd, family=r.base_name, split=r.split, group=g, k=len(hh), usize=rs['usize'],
                             **{f'cov_L{L+1}': rs['cov'][:, L].mean() for L in range(3)},
                             **{f'null_L{L+1}': rs['null_cov'][L] for L in range(3)}))
S1 = pd.DataFrame(rows)
SUB = pd.DataFrame(sub_rows)
S1.to_csv(f'{R}/step1_formula.tsv', sep='\t', index=False, float_format='%.4g')
log(f'[step1] per-formula done {len(S1)}  t={time.time()-t0:.0f}s')
AF = AF.merge(S1[['preCd']], on='preCd')  # keep order
for L in (1, 2, 3):
    S1[f'diff_L{L}'] = S1[f'cov_L{L}'] - S1[f'null_L{L}']
    S1[f'diffraw_L{L}'] = S1[f'covraw_L{L}'] - S1[f'nullraw_L{L}']
AF['fam_id'] = fam_id
S1['fam_id'] = fam_id
S1['n_herbs_bin'] = pd.cut(S1.n_herbs, [0, 1, 2, 3, 5, 8, 12, 99], labels=['1', '2', '3', '4-5', '6-8', '9-12', '13+'])
era_bins = [-1e9, 1400, 1600, 1800, 1900, 1e9]
S1['era'] = pd.cut(AF.earliest_year.values, era_bins, labels=['<1400', '1400-1599', '1600-1799', '1800-1899', '>=1900']).astype(object)
S1['era'] = S1.era.fillna('unknown')
S1['book_class'] = AF.book_class.values
S1['primary_book'] = AF.primary_book_name.values
S1['has_U'] = (S1.usize > 0)


def fam_boot_ci(df, cols, famcol='fam_id'):
    """Family bootstrap CI of the mean of each col over formulas (resample families)."""
    fams, inv = np.unique(df[famcol].values, return_inverse=True)
    W = boot_w(len(fams))
    S = np.zeros((len(fams), len(cols))); N = np.bincount(inv, minlength=len(fams)).astype(float)
    for j, c in enumerate(cols):
        S[:, j] = np.bincount(inv, weights=df[c].values, minlength=len(fams))
    m = (W @ S) / (W @ N)[:, None]
    return np.percentile(m, [2.5, 97.5], axis=0)


def s1_summary(df, label, ci=False):
    d = dict(group=label, n_formulas=len(df), n_families=df.fam_id.nunique(), mean_n_herbs=df.n_herbs.mean(),
             mean_n_ind=df.n_ind.mean(), usize_mean=df.usize.mean(), usize_median=df.usize.median(),
             share_usize0=(df.usize == 0).mean())
    for L in (1, 2, 3):
        d[f'cov_L{L}'] = df[f'cov_L{L}'].mean(); d[f'null_L{L}'] = df[f'null_L{L}'].mean(); d[f'diff_L{L}'] = df[f'diff_L{L}'].mean()
        d[f'micro_cov_L{L}'] = df[f'cnt_L{L}'].sum() / df.n_ind.sum()
        d[f'prec_L{L}'] = df[f'prec_L{L}'].mean(); d[f'nullprec_L{L}'] = df[f'nullprec_L{L}'].mean()
    if ci and len(df) > 0:
        lo_hi = fam_boot_ci(df, [f'diff_L{L}' for L in (1, 2, 3)])
        for j, L in enumerate((1, 2, 3)):
            d[f'diff_L{L}_lo'], d[f'diff_L{L}_hi'] = lo_hi[0, j], lo_hi[1, j]
    return d


tab = [s1_summary(S1, 'all', True), s1_summary(S1[AF.split.values == 'train'], 'train', True),
       s1_summary(S1[AF.split.values == 'test'], 'test', True), s1_summary(S1[S1.has_U], 'all (|U|>0 only)', True)]
S1a = pd.DataFrame(tab)
S1a.to_csv(f'{R}/step1_summary.tsv', sep='\t', index=False, float_format='%.4g')

strata = []
for col in ['n_herbs_bin', 'era', 'book_class', 'primary_book']:
    for v, g in S1.groupby(col, observed=True):
        if len(g) >= 20:
            strata.append(s1_summary(g, f'{col}={v}'))
for sp_ in ('train', 'test'):
    m = (AF.split.values == sp_)
    for col in ['n_herbs_bin', 'book_class']:
        for v, g in S1[m].groupby(col, observed=True):
            if len(g) >= 20:
                strata.append(s1_summary(g, f'[{sp_}] {col}={v}'))
S1s = pd.DataFrame(strata)
S1s.to_csv(f'{R}/step1_strata.tsv', sep='\t', index=False, float_format='%.4g')

# monograph-source relation strata (herb subsets)
for L in (1, 2, 3):
    SUB[f'diff_L{L}'] = SUB[f'cov_L{L}'] - SUB[f'null_L{L}']
rel_tab = []
for g, d in SUB.groupby('group'):
    rel_tab.append(dict(group=g, n_formulas=len(d), herbs=int(d.k.sum()), mean_k=d.k.mean(), usize_mean=d.usize.mean(),
                        **{f'cov_L{L}': d[f'cov_L{L}'].mean() for L in (1, 2, 3)},
                        **{f'null_L{L}': d[f'null_L{L}'].mean() for L in (1, 2, 3)},
                        **{f'diff_L{L}': d[f'diff_L{L}'].mean() for L in (1, 2, 3)}))
S1r = pd.DataFrame(rel_tab)
S1r.to_csv(f'{R}/step1_source_relation.tsv', sep='\t', index=False, float_format='%.4g')

# sensitivity: no minimum length for L2/L3 containment
sens = dict(minlen_2=[S1[f'diff_L{L}'].mean() for L in (2, 3)], minlen_1=[S1[f'diffraw_L{L}'].mean() for L in (2, 3)],
            cov_minlen_1=[S1[f'covraw_L{L}'].mean() for L in (2, 3)], nullcov_minlen_1=[S1[f'nullraw_L{L}'].mean() for L in (2, 3)])

# emergent indications (not covered by any herb at L3)
em = pd.DataFrame([(dname[d], dcore[d], emerg_app[d], emergent[d]) for d in emerg_app],
                  columns=['name', 'core', 'n_formula_pairs', 'n_uncovered_L3'])
em['uncovered_rate'] = em.n_uncovered_L3 / em.n_formula_pairs
em = em.sort_values('n_uncovered_L3', ascending=False)
em.head(300).to_csv(f'{R}/step1_emergent_top.tsv', sep='\t', index=False, float_format='%.4g')
tot_pairs = int(S1.n_ind.sum()); tot_unc = int(S1.n_ind.sum() - S1.cnt_L3.sum())
em['last'] = em.core.str[-1]
suf = em.groupby('last').agg(pairs=('n_formula_pairs', 'sum'), unc=('n_uncovered_L3', 'sum'))
suf['rate'] = suf.unc / suf.pairs
suf = suf[suf.pairs >= 100].sort_values('unc', ascending=False)
suf.head(25).to_csv(f'{R}/step1_emergent_by_last_syllable.tsv', sep='\t', float_format='%.4g')
emergent_info = dict(pairs=tot_pairs, uncovered_pairs_L3=tot_unc, share_micro=tot_unc / tot_pairs,
                     mean_per_formula=float(1 - S1.cov_L3.mean()),
                     share_formulas_with_any_emergent=float((S1.cnt_L3 < S1.n_ind).mean()),
                     share_formulas_fully_emergent=float((S1.cnt_L3 == 0).mean()))
log('[step1] summary')
log(S1a[['group', 'n_formulas', 'cov_L1', 'null_L1', 'cov_L2', 'null_L2', 'cov_L3', 'null_L3']].round(3).to_string())
log('[step1] emergent', emergent_info)
log(f'[step1] done t={time.time()-t0:.0f}s')
json.dump(dict(emergent=emergent_info, sensitivity=sens), open(f'{R}/step1_extra.json', 'w'), indent=1)


# ================================================================ STEP 2
# Step 2 (its vocabulary, labels, X/Wd/C/J and helpers come from analysis_static.py): binary classification of (formula F, indication e) pairs.
# Label: e is a documented indication of F (exact disease code). Candidate sets: (a) full vocabulary,
# (b) e in U(F) (some herb's monograph matches e at L3). Scores: (i) frequency, (ii) union count,
# (iii) dose-weighted union (fully dosed formulas only), (iv) neighbour context, (v1) (ii) then (i), (v2) (iv)+(ii) rank sum.
SC_ALL = ['i_freq', 'ii_union', 'iv_context', 'v1_union_then_freq', 'v2_context_plus_union']
SC_FD = ['i_freq', 'ii_union', 'iii_dose', 'iv_context', 'v1_union_then_freq', 'v2_context_plus_union']
met_rows, diff_rows = [], []


def evaluate(setting, Ti, S, Yt, Ct, subset, rows, scores, cand):
    """rows: boolean over targets; cand 'a' full vocabulary, 'b' only e with union count >= 1."""
    R_ = np.where(rows)[0]
    y = Yt[R_]
    msk = np.ones_like(y, bool) if cand == 'a' else (Ct[R_] >= 1)
    famloc_u, famloc = np.unique(fam_id[Ti[R_]], return_inverse=True)
    nfl = len(famloc_u)
    n_pairs = int(msk.sum()); n_pos = int((y & msk).sum())
    base = dict(setting=setting, targets=subset, cand=cand, n_formulas=len(R_), n_families=nfl, n_pairs=n_pairs,
                n_pos=n_pos, pos_rate=n_pos / max(n_pairs, 1))
    # rank-sum score within each formula's candidate set
    ranks = {}
    s_iv, s_ii = S['iv_context'][R_], S['ii_union'][R_]
    if 'v2_context_plus_union' in scores:
        if cand == 'a':
            v2 = pct_rank_rows(s_iv) + pct_rank_rows(s_ii)
        else:
            v2 = np.zeros_like(s_iv)
            for r_ in range(len(R_)):
                m_ = msk[r_]
                if m_.sum():
                    v2[r_, m_] = rankdata(s_iv[r_, m_]) / m_.sum() + rankdata(s_ii[r_, m_]) / m_.sum()
    famrow = famloc[:, None] * np.ones((1, nV), int)
    W = boot_w(nfl, NBOOT, SEED + 7)
    valid_f = (np.where(msk, y, False).sum(1) > 0) & (np.where(msk, ~y, False).sum(1) > 0)
    out = {}
    for sc in scores:
        v = v2 if sc == 'v2_context_plus_union' else S[sc][R_]
        # per-formula AUC
        auc_f = np.full(len(R_), np.nan)
        for r_ in np.where(valid_f)[0]:
            m_ = msk[r_]
            rk = rankdata(v[r_, m_])
            yy = y[r_, m_]
            npos = yy.sum(); nneg = len(yy) - npos
            auc_f[r_] = (rk[yy].sum() - npos * (npos + 1) / 2) / (npos * nneg)
        fs = np.bincount(famloc[valid_f], weights=auc_f[valid_f], minlength=nfl)
        fc = np.bincount(famloc[valid_f], minlength=nfl).astype(float)
        fv = fc > 0
        fmean = np.where(fv, fs / np.maximum(fc, 1), 0.0)
        pt_mf = fmean[fv].mean()
        bs_mf = (W @ fmean.astype(np.float32)) / (W @ fv.astype(np.float32))
        # pooled ROC/PR via family histograms
        vv, yy2, ff = v[msk], y[msk], famrow[msk]
        b, nb = bin_values(vv)
        Pm = np.bincount(ff[yy2] * nb + b[yy2], minlength=nfl * nb).reshape(nfl, nb).astype(np.float32)
        Nm = np.bincount(ff[~yy2] * nb + b[~yy2], minlength=nfl * nb).reshape(nfl, nb).astype(np.float32)
        roc0, ap0 = hist_metrics(Pm.sum(0, keepdims=True), Nm.sum(0, keepdims=True))
        rocB, apB = hist_metrics(W @ Pm, W @ Nm)
        out[sc] = dict(roc=roc0[0], ap=ap0[0], mf=pt_mf, rocB=rocB, apB=apB, mfB=bs_mf, nvalid=int(valid_f.sum()))
        if setting == 'all' and subset == 'all_targets' and cand == 'b' and sc in ('ii_union', 'i_freq') and len(vv) < 3e7:
            ex = roc_auc_score(yy2, vv), average_precision_score(yy2, vv)
            log(f'[step2] check hist vs exact sklearn ({sc}): ROC {roc0[0]:.5f} vs {ex[0]:.5f}  AP {ap0[0]:.5f} vs {ex[1]:.5f}')
        ci = lambda a: np.percentile(a, [2.5, 97.5])
        met_rows.append(dict(base, score=sc, n_valid_formulas=int(valid_f.sum()), pooled_roc=roc0[0], pooled_roc_lo=ci(rocB)[0],
                             pooled_roc_hi=ci(rocB)[1], pooled_pr=ap0[0], pooled_pr_lo=ci(apB)[0], pooled_pr_hi=ci(apB)[1],
                             mean_formula_auc=pt_mf, mean_formula_auc_lo=ci(bs_mf)[0], mean_formula_auc_hi=ci(bs_mf)[1]))
    comps = [(s, 'i_freq') for s in scores if s != 'i_freq'] + [('iv_context', 'ii_union')] + \
            ([('iii_dose', 'ii_union'), ('iv_context', 'iii_dose')] if 'iii_dose' in scores else [])
    for a_, b_ in comps:
        for met, pk, bk in (('pooled_roc', 'roc', 'rocB'), ('pooled_pr', 'ap', 'apB'), ('mean_formula_auc', 'mf', 'mfB')):
            d0 = out[a_][pk] - out[b_][pk]
            dB = out[a_][bk] - out[b_][bk]
            lo, hi = np.percentile(dB, [2.5, 97.5])
            diff_rows.append(dict(base, comparison=f'{a_} - {b_}', metric=met, diff=d0, lo=lo, hi=hi,
                                  excludes_0=bool(lo > 0 or hi < 0)))


for sname, tmask, pmask in (('all', np.ones(nF, bool), np.ones(nF, bool)),
                            ('train', (AF.split.values == 'train'), (AF.split.values == 'train')),
                            ('test', (AF.split.values == 'test'), (AF.split.values == 'train'))):
    Ti, nnb, S = scores_for(tmask, pmask)
    Yt, Ct = Y[Ti], C[Ti]
    fdt = fd[Ti]
    log(f'[step2] setting {sname}: targets {len(Ti)}  mean neighbours {nnb.mean():.1f}  fully dosed targets {int(fdt.sum())}  t={time.time()-t2:.0f}s')
    for cand in ('a', 'b'):
        evaluate(sname, Ti, S, Yt, Ct, 'all_targets', np.ones(len(Ti), bool), SC_ALL, cand)
        evaluate(sname, Ti, S, Yt, Ct, 'fully_dosed_targets', fdt, SC_FD, cand)
        log(f'[step2]   {sname} cand {cand} done  t={time.time()-t2:.0f}s')
M2 = pd.DataFrame(met_rows)
D2 = pd.DataFrame(diff_rows)
M2.to_csv(f'{R}/step2_metrics.tsv', sep='\t', index=False, float_format='%.4f')
D2.to_csv(f'{R}/step2_diffs.tsv', sep='\t', index=False, float_format='%.4f')
# carry-over: share of in-vocabulary positives that sit in U(F) (L3)
carry = float((Y & (C >= 1)).sum() / max(Y.sum(), 1))
step2_extra = dict(vocab=int(nV), carry_over_positive_share=carry, pos_rate_a=float(Y.mean()),
                   pos_rate_b=float((Y & (C >= 1)).sum() / max((C >= 1).sum(), 1)),
                   pairs_a=int(Y.size), pairs_b=int((C >= 1).sum()))
json.dump(step2_extra, open(f'{R}/step2_extra.json', 'w'), indent=1)
log('[step2] extra', step2_extra)
sel = M2[(M2.setting == 'all') & (M2.targets == 'all_targets')]
log(sel[['cand', 'score', 'pos_rate', 'pooled_roc', 'pooled_pr', 'mean_formula_auc']].round(4).to_string())
log(f'[step2] done t={time.time()-t2:.0f}s')

# ================================================================ SURVEY (B)
# Survey (B) (exec'd by analysis.py). Numbers and figures only.
ts = time.time()
survey = {}
summ = lambda s: dict(n=int(s.notna().sum()), mean=float(s.mean()), median=float(s.median()), p90=float(s.quantile(.9)),
                      max=float(s.max()), share_zero=float((s == 0).mean()))

# --- counts and distributions
detail = formula[formula.has_detail == 1]
survey['herbs_per_formula_all'] = summ(formula.n_herbs)
survey['herbs_per_formula_in_mat_all'] = summ(formula.n_herbs_in_mat)
survey['indications_per_formula_detail'] = summ(detail.n_ind)
survey['indications_per_formula_analysis'] = summ(AF.n_ind)
survey['monograph_ind_per_herb'] = summ(herb.n_mono_ind)
survey['monograph_ind_per_herb_nonzero'] = summ(herb.n_mono_ind[herb.n_mono_ind > 0])
survey['years_earliest'] = dict(n=int(formula.earliest_year.notna().sum()), missing=int(formula.earliest_year.isna().sum()),
                                min=float(formula.earliest_year.min()), max=float(formula.earliest_year.max()),
                                median=float(formula.earliest_year.median()),
                                year_src=formula.year_src.value_counts().to_dict())
books = formula.groupby('primary_book_name').agg(n=('preCd', 'size'), year=('year_primary', 'median'),
                                                 cls=('book_class', 'first'),
                                                 n_detail=('has_detail', 'sum'), n_analysis=('analysis', 'sum')).sort_values('n', ascending=False)
books.to_csv(f'{R}/survey_books.tsv', sep='\t', float_format='%.0f')
survey['n_primary_books'] = int(len(books))
survey['book_class_counts'] = formula.book_class.value_counts().to_dict()
survey['analysis_book_class_counts'] = AF.book_class.value_counts().to_dict()
# selection of the detail-fetched formulas by code range / book
survey['detail_code_range'] = cov_summary.get('detail_code_range')
survey['analysis_books_share'] = (AF.primary_book_name.value_counts() / len(AF)).head(8).round(4).to_dict()
survey['all_books_share'] = (formula.primary_book_name.value_counts() / len(formula)).head(8).round(4).to_dict()

# --- missing doses / indications
pairs_detail = fh[fh.preCd.isin(detail.preCd)]
survey['dose_kind_pairs_detail'] = pairs_detail.dose_kind.value_counts().to_dict()
survey['dose'] = dict(formulas_with_detail=len(detail), detail_with_preMed=int((detail.n_herbs > 0).sum()),
                      fully_dosed=int(formula.fully_dosed.sum()),
                      fully_dosed_share_of_detail_with_herbs=float(formula.fully_dosed.sum() / max((detail.n_herbs > 0).sum(), 1)),
                      no_dose_at_all_formulas_without_detail=int((formula.has_detail == 0).sum()),
                      analysis_fully_dosed=int(AF.fully_dosed.sum()))
survey['missing_indications'] = dict(
    detail_without_indication=int(((formula.has_detail == 1) & (formula.n_ind == 0)).sum()),
    no_detail_and_no_partial_ind=int(((formula.has_detail == 0) & (formula.n_ind == 0)).sum()),
    no_detail_partial_ind=int(((formula.has_detail == 0) & (formula.n_ind > 0)).sum()),
    herbs_without_monograph_ind=int((herb.n_mono_ind == 0).sum()),
    herbs_without_source_book=int((herb.mono_book_key == '').sum()),
    formulas_without_herbs=int((formula.n_herbs == 0).sum()),
    analysis_formulas_with_empty_U=int((S1.usize == 0).sum()),
    analysis_excluded_no_herb_in_mat=int(((formula.ind_known == 1) & (formula.n_ind > 0) & (formula.n_herbs_in_mat == 0)).sum()))

has_name = np.array([len(c) > 0 for c in dcore])
in_ind = np.zeros(nD, bool); in_ind[IND] = True
in_vocab = np.zeros(nD, bool); in_vocab[V] = True
in_hd = np.zeros(nD, bool); in_hd[HD] = True
name_len = np.array([len(c) for c in dcore])
survey['compound_names'] = {k: dict(n=int(m.sum()), compound=int((is_comp & m).sum()), single=int((~is_comp & m).sum()),
                                    compound_share=float((is_comp & m).sum() / max(m.sum(), 1)))
                            for k, m in [('all_diseases', has_name), ('formula_indications(analysis)', in_ind & has_name),
                                         ('vocabulary(>=5 formulas)', in_vocab & has_name), ('herb_monograph_diseases', in_hd & has_name)]}
# share of (formula, indication) pairs whose indication is compound
pair_comp = np.array([is_comp[d] for p in AF.preCd for d in ind_of[p]])
survey['compound_names']['formula_indication_pairs'] = dict(n=int(len(pair_comp)), compound_share=float(pair_comp.mean()))
survey['name_length_core'] = dict(zip(*[x.tolist() for x in np.unique(np.minimum(name_len[has_name], 8), return_counts=True)]))
ex = [(dname[d], comp_split[d][0], comp_split[d][1], int(cnt_all[d])) for d in np.where(is_comp)[0] if cnt_all[d] > 0]
ex = sorted(ex, key=lambda x: -x[3])[:60]
pd.DataFrame(ex, columns=['name', 'part1', 'part2', 'n_formulas']).to_csv(f'{R}/survey_compound_examples.tsv', sep='\t', index=False)

# --- same base name across books
fam = formula[formula.base_name != ''].groupby('base_name').agg(n=('preCd', 'size'), n_books=('primary_book', 'nunique'))
survey['families'] = dict(formulas=int((formula.base_name != '').sum()), families=int(len(fam)),
                          families_ge2=int((fam.n >= 2).sum()), families_ge2_books=int((fam.n_books >= 2).sum()),
                          formulas_in_families_ge2_books=int(fam[fam.n_books >= 2].n.sum()),
                          max_family_size=int(fam.n.max()), median_family_size=float(fam.n.median()),
                          size_hist={str(k): int(v) for k, v in fam.n.clip(upper=10).value_counts().sort_index().items()})
# within-family composition similarity, across vs within books
fsets = {p: frozenset(herbs_of[p]) for p in formula.preCd}
gb = formula[formula.base_name != ''].groupby('base_name')
jx, jw, ident_x, ident_w = [], [], 0, 0
g2 = np.random.default_rng(SEED)
for b, g in gb:
    if len(g) < 2:
        continue
    ids = g.preCd.values; bk = g.primary_book.values
    if len(ids) > 40:
        ids_i = g2.choice(len(ids), 40, replace=False); ids = ids[ids_i]; bk = bk[ids_i]
    for a in range(len(ids)):
        for c in range(a + 1, len(ids)):
            s1, s2 = fsets[ids[a]], fsets[ids[c]]
            if not s1 or not s2:
                continue
            j = len(s1 & s2) / len(s1 | s2)
            (jx if bk[a] != bk[c] else jw).append(j)
jx, jw = np.array(jx), np.array(jw)
survey['family_pair_jaccard'] = dict(
    across_books=dict(n=len(jx), mean=float(jx.mean()) if len(jx) else None, median=float(np.median(jx)) if len(jx) else None,
                      share_identical=float((jx == 1).mean()) if len(jx) else None, share_ge_0_9=float((jx >= .9).mean()) if len(jx) else None),
    within_book=dict(n=len(jw), mean=float(jw.mean()) if len(jw) else None, median=float(np.median(jw)) if len(jw) else None,
                     share_identical=float((jw == 1).mean()) if len(jw) else None, share_ge_0_9=float((jw >= .9).mean()) if len(jw) else None))
# indication overlap within family (analysis set)
af_ind = {p: frozenset(ind_of[p]) for p in AF.preCd}
ji = []
for b, g in AF.groupby('base_name'):
    ids = g.preCd.values[:30]
    for a in range(len(ids)):
        for c in range(a + 1, len(ids)):
            u = af_ind[ids[a]] | af_ind[ids[c]]
            ji.append(len(af_ind[ids[a]] & af_ind[ids[c]]) / len(u))
survey['family_pair_indication_jaccard'] = dict(n=len(ji), mean=float(np.mean(ji)) if ji else None, share_identical=float(np.mean(np.array(ji) == 1)) if ji else None)

# --- monograph source book vs formula source book (formula-herb pairs, all formulas with herbs in mat)
fb_sets = {p: set(b.split(';')) for p, b in zip(formula.preCd, formula.books)}
fy_map = dict(zip(formula.preCd, formula.earliest_year))
rel_counts = collections.Counter(); rel_by_book = collections.defaultdict(collections.Counter)
pb_map = dict(zip(formula.preCd, formula.primary_book_name))
frac_same = []
for p in formula.preCd:
    hs = sorted(set(herbs_of[p]))
    if not hs:
        continue
    s = 0
    for h in hs:
        r_ = relation(fb_sets[p], fy_map[p], h)
        rel_counts[r_] += 1; rel_by_book[pb_map[p]][r_] += 1
        s += r_ == 'same_book'
    frac_same.append(s / len(hs))
tot_ = sum(rel_counts.values())
survey['monograph_vs_formula_book'] = dict(pairs=tot_, **{k: dict(n=v, share=v / tot_) for k, v in rel_counts.items()})
survey['monograph_source_books'] = herb.groupby('mono_book_key').agg(n=('medCd', 'size'), year=('mono_year', 'median')).reset_index().to_dict('records')
survey['share_formulas_with_any_same_book_herb'] = float((np.array(frac_same) > 0).mean())
survey['mean_share_herbs_same_book'] = float(np.mean(frac_same))
rb = pd.DataFrame({b: dict(c) for b, c in rel_by_book.items()}).T.fillna(0).astype(int)
rb['total'] = rb.sum(1)
rb.sort_values('total', ascending=False).head(25).to_csv(f'{R}/survey_monograph_vs_formula_book.tsv', sep='\t')
survey['herb_popularity'] = dict(max=int(pop.max()), median=float(np.median(pop)), herbs_in_no_formula=int((pop == 0).sum()),
                                 top5=[(herb.name[i], int(pop[i])) for i in np.argsort(-pop)[:5]])
json.dump(survey, open(f'{R}/survey.json', 'w'), ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))

# --- survey figure (numbers only)
fig, ax = plt.subplots(3, 3, figsize=(16, 12))
def hist_panel(a, data, bins, xl, lab):
    a.hist(data, bins=bins, color='#4c78a8'); a.set_xlabel(xl); a.set_ylabel('count'); a.set_title(lab, fontsize=9)
    a.text(.97, .95, f'n={len(data)}\nmean={np.mean(data):.2f}\nmedian={np.median(data):.1f}', transform=a.transAxes, ha='right', va='top', fontsize=8)
hist_panel(ax[0, 0], formula.n_herbs.clip(upper=30), np.arange(0, 32), 'herbs per formula (capped 30)', 'all formulas')
hist_panel(ax[0, 1], detail.n_ind.clip(upper=15), np.arange(0, 17), 'indications per formula (capped 15)', 'formulas with detail record')
hist_panel(ax[0, 2], herb.n_mono_ind.clip(upper=40), np.arange(0, 42), 'monograph indications per herb (capped 40)', 'herbs')
bk_ = books.head(15)
ax[1, 0].barh(range(len(bk_)), bk_.n.values, color='#4c78a8'); ax[1, 0].set_yticks(range(len(bk_)))
ax[1, 0].set_yticklabels([f'{x} ({int(y) if y == y else "?"})' for x, y in zip(bk_.index, bk_.year)], fontsize=7); ax[1, 0].invert_yaxis()
for i, v in enumerate(bk_.n.values):
    ax[1, 0].text(v, i, f' {v}', va='center', fontsize=7)
ax[1, 0].set_xlabel('formulas per primary book (top 15)')
yrs = formula.earliest_year.dropna()
ax[1, 1].hist(yrs, bins=np.arange(1000, 2040, 20), color='#4c78a8'); ax[1, 1].set_xlabel('earliest source year (bins of 20 y)'); ax[1, 1].set_ylabel('count')
ax[1, 1].text(.03, .95, f'n={len(yrs)}  missing={formula.earliest_year.isna().sum()}', transform=ax[1, 1].transAxes, va='top', fontsize=8)
km = list(rel_counts.items())
ax[1, 2].bar(range(len(km)), [v for _, v in km], color='#4c78a8'); ax[1, 2].set_xticks(range(len(km)))
ax[1, 2].set_xticklabels([k.replace('_', '\n') for k, _ in km], fontsize=6)
for i, (_, v) in enumerate(km):
    ax[1, 2].text(i, v, f'{v}\n{v/tot_:.1%}', ha='center', va='bottom', fontsize=7)
ax[1, 2].set_ylabel('formula-herb pairs'); ax[1, 2].set_xlabel('monograph source book vs formula source book')
ds = pd.Series({'fully dosed': int(formula.fully_dosed.sum()), 'detail, partly/none dosed': int(((formula.has_detail == 1) & (formula.fully_dosed == 0)).sum()),
                'no detail record': int((formula.has_detail == 0).sum())})
ax[2, 0].bar(range(3), ds.values, color='#4c78a8'); ax[2, 0].set_xticks(range(3)); ax[2, 0].set_xticklabels(ds.index, fontsize=7)
for i, v in enumerate(ds.values):
    ax[2, 0].text(i, v, f'{v}\n{v/len(formula):.1%}', ha='center', va='bottom', fontsize=7)
ax[2, 0].set_ylabel('formulas'); ax[2, 0].set_xlabel('dose availability')
cn = survey['compound_names']
lab = ['all', 'formula\nindications', 'vocabulary', 'herb\nmonograph']
vals = [cn['all_diseases'], cn['formula_indications(analysis)'], cn['vocabulary(>=5 formulas)'], cn['herb_monograph_diseases']]
ax[2, 1].bar(np.arange(4) - .2, [v['single'] for v in vals], .4, label='single', color='#4c78a8')
ax[2, 1].bar(np.arange(4) + .2, [v['compound'] for v in vals], .4, label='compound', color='#f58518')
for i, v in enumerate(vals):
    ax[2, 1].text(i + .2, v['compound'], f"{v['compound_share']:.1%}", ha='center', va='bottom', fontsize=7)
ax[2, 1].set_xticks(range(4)); ax[2, 1].set_xticklabels(lab, fontsize=7); ax[2, 1].legend(fontsize=7); ax[2, 1].set_ylabel('disease names')
ax[2, 1].set_xlabel('compound (A+B) vs single names')
fs_ = fam.n.clip(upper=10).value_counts().sort_index()
ax[2, 2].bar(fs_.index, fs_.values, color='#4c78a8'); ax[2, 2].set_xlabel('formulas per base name (10 = 10 or more)'); ax[2, 2].set_ylabel('base names')
for i, v in zip(fs_.index, fs_.values):
    ax[2, 2].text(i, v, str(v), ha='center', va='bottom', fontsize=7)
plt.tight_layout(); plt.savefig(f'{R}/fig_survey.png', dpi=110); plt.close()
log(f'[survey] done t={time.time()-ts:.0f}s')

# ================================================================ DOSE-ROLE LENS (descriptive, not a model feature)
# Keum et al. 2021 grade rule on dose shares of fully dosed formulas: A = share, B = max share, C = SD of shares,
# Nmax = number of herbs holding the max. grade 1: A > B - C/Nmax; 2: A > B - 2C/Nmax; 3: A > B - 3C/Nmax; else 4.
# Deviation: when C == 0 (all shares equal) every herb is grade 1 (the strict inequality would make them all grade 4).
tl = time.time()
fd_rows = np.where(fd)[0]
hd_carry = Mp3d[:, :, 2]                                   # formula-indication (IND) x herb-disease: L3 match
hd_carry1 = Mp3d[:, :, 0]                                  # L1 (exact code)
ind_rows = [np.array([ind_pos[d] for d in ind_of[p]]) for p in AF.preCd]
K3 = np.zeros((nF, nHD), np.float32); K1 = np.zeros((nF, nHD), np.float32)
for i, I in enumerate(ind_rows):
    K3[i] = hd_carry[I].any(0); K1[i] = hd_carry1[I].any(0)
Fm_all = sp.csr_matrix((np.ones(nF), (fam_id, np.arange(nF))), shape=(nFam, nF))
tot3, tot1 = K3.sum(0), K1.sum(0)
fam3, fam1 = np.asarray(Fm_all @ K3), np.asarray(Fm_all @ K1)
famn = np.bincount(fam_id, minlength=nFam)
mono_of = collections.defaultdict(list)                    # herb idx -> herb-disease positions
for h, d in zip(hd_pairs.h.astype(int), hd_pairs.d.astype(int)):
    mono_of[h].append(hd_pos[d])
rows_g, trip = [], []
for i in fd_rows:
    sh = Wd[i]
    hs, a_ = sh.indices, sh.data.astype(float)
    B_ = a_.max(); C_ = a_.std(); Nmax = int(np.sum(np.isclose(a_, B_)))
    if C_ == 0:
        g_ = np.ones(len(a_), int)
    else:
        g_ = np.where(a_ > B_ - C_ / Nmax, 1, np.where(a_ > B_ - 2 * C_ / Nmax, 2, np.where(a_ > B_ - 3 * C_ / Nmax, 3, 4)))
    f_ = fam_id[i]
    for h, gr, a in zip(hs, g_, a_):
        rows_g.append((i, f_, h, gr, a, len(hs), len(mono_of[h]) > 0))
        if mono_of[h]:
            dd = np.array(mono_of[h])
            exp3 = (tot3[dd] - fam3[f_, dd]) / (nF - famn[f_])
            exp1 = (tot1[dd] - fam1[f_, dd]) / (nF - famn[f_])
            for d, c3, c1, e3, e1 in zip(dd, K3[i, dd], K1[i, dd], exp3, exp1):
                trip.append((i, f_, h, gr, d, c3, c1, e3, e1))
G = pd.DataFrame(rows_g, columns=['f', 'fam', 'h', 'grade', 'share', 'n_herbs', 'has_mono'])
TR = pd.DataFrame(trip, columns=['f', 'fam', 'h', 'grade', 'd', 'carried_L3', 'carried_L1', 'exp_L3', 'exp_L1'])
dg = pd.DataFrame({'herbs': G.groupby('grade').size(), 'herbs_with_monograph': G[G.has_mono].groupby('grade').size(),
                   'triples': TR.groupby('grade').size()}).reindex([1, 2, 3, 4]).fillna(0).astype(int)
dg['share_herbs'] = dg.herbs / dg.herbs.sum()
dg['mean_dose_share'] = G.groupby('grade').share.mean()
dg['mean_n_herbs_in_formula'] = G.groupby('grade').n_herbs.mean()
dg['share_triples'] = dg.triples / dg.triples.sum()
dg['n_formulas_all_equal_shares'] = [int((G.groupby('f').share.std(ddof=0).fillna(0) == 0).sum())] + [np.nan] * 3
# carry-over by grade with family bootstrap (resample families, same weights for all quantities)
W_ = boot_w(nFam, NBOOT, SEED + 11)
def fam_sums(sel, col):
    return np.bincount(TR.fam[sel], weights=(TR[col][sel] if isinstance(col, str) else col), minlength=nFam)
rep = []
for lvl, ccol, ecol in (('L3', 'carried_L3', 'exp_L3'), ('L1', 'carried_L1', 'exp_L1')):
    S_n, S_c, S_e = {}, {}, {}
    for g in (1, 2, 3, 4, 'all'):
        sel = (TR.grade == g) if g != 'all' else np.ones(len(TR), bool)
        S_n[g], S_c[g], S_e[g] = fam_sums(sel, np.ones(sel.sum())), fam_sums(sel, ccol), fam_sums(sel, ecol)
    def rate(g):
        return (W_ @ S_c[g].astype(np.float32)) / (W_ @ S_n[g].astype(np.float32))
    def lift(g):
        return (W_ @ S_c[g].astype(np.float32)) / (W_ @ S_e[g].astype(np.float32))
    for g in (1, 2, 3, 4, 'all'):
        r0, l0 = S_c[g].sum() / S_n[g].sum(), S_c[g].sum() / S_e[g].sum()
        rb, lb = np.percentile(rate(g), [2.5, 97.5]), np.percentile(lift(g), [2.5, 97.5])
        rep.append(dict(level=lvl, grade=g, triples=int(S_n[g].sum()), carry_rate=r0, carry_lo=rb[0], carry_hi=rb[1],
                        expected_rate=S_e[g].sum() / S_n[g].sum(), lift=l0, lift_lo=lb[0], lift_hi=lb[1]))
    for g in (2, 3, 4):
        d_r, d_l = rate(1) - rate(g), lift(1) - lift(g)
        rep.append(dict(level=lvl, grade=f'1 minus {g}', triples=np.nan,
                        carry_rate=S_c[1].sum() / S_n[1].sum() - S_c[g].sum() / S_n[g].sum(), carry_lo=np.percentile(d_r, 2.5), carry_hi=np.percentile(d_r, 97.5),
                        lift=S_c[1].sum() / S_e[1].sum() - S_c[g].sum() / S_e[g].sum(), lift_lo=np.percentile(d_l, 2.5), lift_hi=np.percentile(d_l, 97.5)))
DR = pd.DataFrame(rep)
dg.to_csv(f'{R}/dose_role_grades.tsv', sep='\t', float_format='%.4g')
DR.to_csv(f'{R}/dose_role_carryover.tsv', sep='\t', index=False, float_format='%.4g')
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].bar(dg.index, dg.share_herbs, color='#4c78a8')
for g, v, n in zip(dg.index, dg.share_herbs, dg.herbs):
    ax[0].text(g, v, f'{v:.3f}\nn={n}', ha='center', va='bottom', fontsize=7)
ax[0].set_xlabel('dose-role grade'); ax[0].set_ylabel('share of herbs in fully dosed formulas')
for k, (lvl, col) in enumerate((('L3', '#4c78a8'), ('L1', '#bab0ac'))):
    d = DR[(DR.level == lvl) & DR.grade.isin([1, 2, 3, 4])]
    ax[1].bar(np.arange(4) + (k - .5) * .38, d.carry_rate, .38, color=col, label=lvl, yerr=[d.carry_rate - d.carry_lo, d.carry_hi - d.carry_rate], capsize=2)
    ax[2].bar(np.arange(4) + (k - .5) * .38, d.lift, .38, color=col, label=lvl, yerr=[d.lift - d.lift_lo, d.lift_hi - d.lift], capsize=2)
    for j, (v, w) in enumerate(zip(d.carry_rate, d.lift)):
        ax[1].text(j + (k - .5) * .38, v, f'{v:.3f}', ha='center', va='bottom', fontsize=6)
        ax[2].text(j + (k - .5) * .38, w, f'{w:.2f}', ha='center', va='bottom', fontsize=6)
for a_ in ax[1:]:
    a_.set_xticks(range(4)); a_.set_xticklabels([1, 2, 3, 4]); a_.set_xlabel('dose-role grade'); a_.legend(fontsize=7)
ax[1].set_ylabel('P(herb monograph indication is a formula indication)'); ax[2].set_ylabel('lift over leave-family-out base rate'); ax[2].axhline(1, color='k', lw=.5)
plt.tight_layout(); plt.savefig(f'{R}/fig_dose_role.png', dpi=110); plt.close()
log(f'[dose-role] done t={time.time()-tl:.0f}s'); log(dg.round(3).to_string()); log(DR.round(4).to_string())

# ================================================================ FIGURES AND SUMMARY
# Figures for steps 1-2 and results/summary.md (exec'd by analysis.py). Plots carry numbers only.
def md(df, floatfmt='{:.3f}'):
    cols = list(df.columns)
    out = ['| ' + ' | '.join(map(str, cols)) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.iterrows():
        out.append('| ' + ' | '.join(floatfmt.format(v) if isinstance(v, (float, np.floating)) and np.isfinite(v)
                                     else ('' if isinstance(v, float) and not np.isfinite(v) else str(v)) for v in r.values) + ' |')
    return '\n'.join(out)


# ---- step 1 figure
fig, ax = plt.subplots(2, 3, figsize=(17, 9))
lv = ['L1', 'L2', 'L3']
a = ax[0, 0]
grp = ['all', 'train', 'test']
for gi, g in enumerate(grp):
    row = S1a[S1a.group == g].iloc[0]
    for li in range(3):
        x = li * 4 + gi
        a.bar(x - .0, row[f'cov_L{li+1}'], .4, color='#4c78a8', align='edge')
        a.bar(x + .4, row[f'null_L{li+1}'], .4, color='#bab0ac', align='edge')
        a.text(x + .2, row[f'cov_L{li+1}'], f"{row[f'cov_L{li+1}']:.3f}\n{row[f'null_L{li+1}']:.3f}", ha='center', va='bottom', fontsize=6)
a.set_xticks([li * 4 + 1.2 for li in range(3)]); a.set_xticklabels(lv); a.set_ylabel('coverage (blue real, grey null)')
a.set_xlabel('match level; bars: all / train / test')
def strat(a, col, order=None, xl=''):
    d = S1s[S1s.group.str.startswith(col + '=') & ~S1s.group.str.startswith('[')].copy()
    d['v'] = d.group.str.split('=', n=1).str[1]
    if order:
        d['o'] = d.v.map({k: i for i, k in enumerate(order)}); d = d.dropna(subset=['o']).sort_values('o')
    x = np.arange(len(d))
    for L, c in zip((1, 2, 3), ('#9ecae1', '#4c78a8', '#08306b')):
        a.plot(x, d[f'cov_L{L}'], '-o', color=c, label=f'L{L} real'); a.plot(x, d[f'null_L{L}'], '--', color=c, alpha=.6)
    for xi, (n, c3, n3) in enumerate(zip(d.n_formulas, d.cov_L3, d.null_L3)):
        a.text(xi, c3, f'{c3:.3f}\nn={n}', fontsize=6, ha='center', va='bottom')
    a.set_xticks(x); a.set_xticklabels(d.v, fontsize=7); a.set_xlabel(xl); a.set_ylabel('coverage (solid real, dashed null)')
    a.legend(fontsize=6)
strat(ax[0, 1], 'n_herbs_bin', ['1', '2', '3', '4-5', '6-8', '9-12', '13+'], 'herbs per formula')
strat(ax[0, 2], 'era', ['<1400', '1400-1599', '1600-1799', '1800-1899', '>=1900', 'unknown'], 'earliest source year')
strat(ax[1, 0], 'book_class', None, 'source book class')
a = ax[1, 1]
d = S1r.sort_values('group')
x = np.arange(len(d))
for L, c in zip((1, 2, 3), ('#9ecae1', '#4c78a8', '#08306b')):
    a.bar(x + (L - 2) * .27, d[f'diff_L{L}'], .27, color=c, label=f'L{L}')
for xi, (n, v) in enumerate(zip(d.n_formulas, d.diff_L3)):
    a.text(xi + .27, v, f'{v:.3f}\nn={n}', fontsize=6, ha='center', va='bottom')
a.set_xticks(x); a.set_xticklabels([g.replace('_', '\n') for g in d.group], fontsize=6); a.legend(fontsize=6)
a.set_ylabel('real - null coverage (mean over formulas)'); a.set_xlabel('herb subset by monograph source vs formula source')
a = ax[1, 2]
a.axis('off')
tx = [f"emergent (not covered by any herb at L3):", f"  micro share {emergent_info['share_micro']:.3f}", f"  per-formula mean {emergent_info['mean_per_formula']:.3f}",
      f"  formulas with >=1 emergent {emergent_info['share_formulas_with_any_emergent']:.3f}", f"  formulas all emergent {emergent_info['share_formulas_fully_emergent']:.3f}", '',
      'top emergent names (count, rate):'] + [f'  {r.name_}: {r.n_uncovered_L3}, {r.uncovered_rate:.2f}' for r in em.rename(columns={'name': 'name_'}).head(15).itertuples()]
a.text(0, 1, '\n'.join(tx), va='top', fontsize=8, family='Noto Sans Mono CJK KR')
plt.tight_layout(); plt.savefig(f'{R}/fig_step1.png', dpi=110); plt.close()

# ---- step 2 figure
names2 = {'i_freq': '(i)', 'ii_union': '(ii)', 'iii_dose': '(iii)', 'iv_context': '(iv)', 'v1_union_then_freq': '(v1)', 'v2_context_plus_union': '(v2)'}
fig, ax = plt.subplots(2, 3, figsize=(18, 9))
for ri, (setting, subset) in enumerate((('all', 'all_targets'), ('test', 'all_targets'))):
    for ci, (met, lab) in enumerate((('pooled_roc', 'pooled ROC-AUC'), ('pooled_pr', 'pooled PR-AUC'), ('mean_formula_auc', 'mean per-formula AUC'))):
        a = ax[ri, ci]
        for k, (cand, col) in enumerate((('a', '#4c78a8'), ('b', '#f58518'))):
            d = M2[(M2.setting == setting) & (M2.targets == subset) & (M2.cand == cand)]
            xs = np.arange(len(d)) + (k - .5) * .38
            a.bar(xs, d[met], .38, color=col, label=f'cand ({cand}); pos rate {d.pos_rate.iloc[0]:.4f}',
                  yerr=[d[met] - d[met + '_lo'], d[met + '_hi'] - d[met]], capsize=2)
            for xx, v in zip(xs, d[met]):
                a.text(xx, v, f'{v:.3f}', ha='center', va='bottom', fontsize=6, rotation=90)
        a.set_xticks(np.arange(len(d))); a.set_xticklabels([names2[s] for s in d.score]); a.set_ylabel(f'{lab} [{setting} targets]')
        if met != 'pooled_pr':
            a.axhline(.5, color='k', lw=.5)
        a.legend(fontsize=6)
plt.tight_layout(); plt.savefig(f'{R}/fig_step2.png', dpi=110); plt.close()

# ---- fully dosed subset figure (iii) vs (ii)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for ci, (met, lab) in enumerate((('pooled_roc', 'pooled ROC-AUC'), ('pooled_pr', 'pooled PR-AUC'), ('mean_formula_auc', 'mean per-formula AUC'))):
    a = ax[ci]
    for k, (setting, col) in enumerate((('all', '#4c78a8'), ('test', '#e45756'))):
        d = M2[(M2.setting == setting) & (M2.targets == 'fully_dosed_targets') & (M2.cand == 'b')]
        xs = np.arange(len(d)) + (k - .5) * .38
        a.bar(xs, d[met], .38, color=col, label=f'{setting}, cand (b)', yerr=[d[met] - d[met + '_lo'], d[met + '_hi'] - d[met]], capsize=2)
        for xx, v in zip(xs, d[met]):
            a.text(xx, v, f'{v:.3f}', ha='center', va='bottom', fontsize=6, rotation=90)
    a.set_xticks(np.arange(len(d))); a.set_xticklabels([names2[s] for s in d.score]); a.set_ylabel(f'{lab} [fully dosed targets]'); a.legend(fontsize=6)
plt.tight_layout(); plt.savefig(f'{R}/fig_step2_fully_dosed.png', dpi=110); plt.close()

# ---- summary.md (tables only; interpretation lives in README.md)
L_ = ['# Auto-generated tables (analysis.py)', '', f'Analysis set: {nF} formulas, {nFam} families (train {int((AF.split=="train").sum())}, test {int((AF.split=="test").sum())}).', '',
      '## Coverage of the data', '```', json.dumps(cov_summary, ensure_ascii=False, indent=1), '```', '',
      '## Step 1 summary (mean over formulas; diff = real - null; CI = family bootstrap)',
      md(S1a[['group', 'n_formulas', 'n_families', 'usize_mean', 'usize_median', 'cov_L1', 'null_L1', 'diff_L1', 'diff_L1_lo', 'diff_L1_hi',
              'cov_L2', 'null_L2', 'diff_L2', 'diff_L2_lo', 'diff_L2_hi', 'cov_L3', 'null_L3', 'diff_L3', 'diff_L3_lo', 'diff_L3_hi']], '{:.4f}'), '',
      '## Step 1 precision (share of U(F) that is a formula indication)',
      md(S1a[['group', 'prec_L1', 'nullprec_L1', 'prec_L2', 'nullprec_L2', 'prec_L3', 'nullprec_L3', 'micro_cov_L1', 'micro_cov_L2', 'micro_cov_L3']], '{:.4f}'), '',
      '## Step 1 strata', md(S1s[['group', 'n_formulas', 'usize_mean', 'cov_L1', 'null_L1', 'diff_L1', 'cov_L2', 'null_L2', 'diff_L2', 'cov_L3', 'null_L3', 'diff_L3']], '{:.4f}'), '',
      '## Step 1 herb subsets by monograph-source relation', md(S1r, '{:.4f}'), '',
      '## Step 1 emergent (top 30 names)', md(em.head(30)[['name', 'n_formula_pairs', 'n_uncovered_L3', 'uncovered_rate']], '{:.3f}'), '',
      '```', json.dumps(dict(emergent=emergent_info, sensitivity_minlen=sens, step2=step2_extra), indent=1), '```', '',
      '## Step 2 metrics (95% family-bootstrap CI)',
      md(M2[['setting', 'targets', 'cand', 'score', 'n_formulas', 'n_pairs', 'pos_rate', 'pooled_roc', 'pooled_roc_lo', 'pooled_roc_hi',
             'pooled_pr', 'pooled_pr_lo', 'pooled_pr_hi', 'mean_formula_auc', 'mean_formula_auc_lo', 'mean_formula_auc_hi', 'n_valid_formulas']], '{:.4f}'), '',
      '## Step 2 differences', md(D2[['setting', 'targets', 'cand', 'comparison', 'metric', 'diff', 'lo', 'hi', 'excludes_0']], '{:.4f}'), '',
      '## Dose-role lens: grade distribution', md(dg.reset_index(), '{:.4f}'), '',
      '## Dose-role lens: carry-over and lift by grade (family bootstrap CI)', md(DR, '{:.4f}'), '']
open(f'{R}/summary.md', 'w').write('\n'.join(L_))
log('[report] done')

log(f'[all done] t={time.time()-t0:.0f}s')
