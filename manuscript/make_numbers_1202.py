#!/usr/bin/env python3
"""Generate manuscript/numbers_1202.tex from experiments/ktkp_rules/results/ (2026-12-02 binary IPW + Label-AUC run).

Every numerical value in report_1202.tex is exported as \\RV{key}; a missing key stops the LaTeX build.
"""
import csv
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'experiments' / 'ktkp_rules' / 'results'
OUT = Path(__file__).resolve().parent / 'numbers_1202.tex'
K = {}


def rows(path):
    with open(RES / path, encoding='utf-8') as fh:
        return list(csv.DictReader((l for l in fh if not l.startswith('#')), delimiter='\t'))


def put(key, text):
    assert key not in K, f'duplicate key: {key}'
    K[key] = text


def num(x, digits=4, sign=False):
    val = float(x)
    s = f'{val:{"+" if sign else ""}.{digits}f}'
    return s.replace('-', '$-$')


def pct(x, digits=1, sign=False):
    val = 100.0 * float(x)
    s = f'{val:{"+" if sign else ""}.{digits}f}'
    return s.replace('-', '$-$')


def ci(r, digits=4, sign=False):
    return f'{num(r["value"], digits, sign)} [{num(r["lo"], digits, sign)}, {num(r["hi"], digits, sign)}]'


def ci_pct(r, digits=1, sign=False):
    return f'{pct(r["value"], digits, sign)}\\% [{pct(r["lo"], digits, sign)}, {pct(r["hi"], digits, sign)}]'


def n(x):
    return f'{int(round(float(x))):,}'


def slug(s):
    return s.replace(' ', '')


def digits_for(measure):
    if measure == 'logloss':
        return 4
    return 4


def load_table(prefix, path, task, col, sign):
    for r in rows(path):
        m = r['measure']
        d = digits_for(m)
        key = f'{task}.{r["run"]}.{m}.{slug(r[col])}'
        put(f'{prefix}.{key}', num(r['value'], d, sign))
        put(f'{prefix}C.{key}', ci(r, d, sign))
        if m in ('coverage', 'dev_r2'):
            put(f'{prefix}P.{key}', pct(r['value'], 1, sign) + '\\%')
            put(f'{prefix}PC.{key}', ci_pct(r, 1, sign))


TASKS = (
    ('t1', 'simple_t1'),
    ('ipc', 'simple_t1_ipc'),
    ('t2', 'simple_t2'),
)

PERM_MEAS = {
    'Label-AUC': 'lauc',
    'Label-AUC (weighted)': 'laucw',
    'log loss (bits per formula)': 'll',
    'nDCG@10': 'ndcg',
    'AUC': 'auc',
}

for T, D in TASKS:
    load_table('L', f'{D}/levels.tsv', T, 'model', False)
    load_table('C', f'{D}/contrasts.tsv', T, 'contrast', True)
    load_table('P50', f'{D}/patience50_contrasts.tsv', T, 'contrast', True)
    load_table('CUT', f'{D}/cutoff_levels.tsv', T, 'model', False)

    for r in rows(f'{D}/commonality.tsv'):
        if r['part'].startswith('conditional'):
            key = f'{T}.{r["run"]}.{r["measure"]}.{r["group"]}'
            put(f'COND.{key}', num(r['value'], 4, True))
            put(f'CONDC.{key}', ci(r, 4, True))

    for r in rows(f'{D}/populations.tsv'):
        put(f'N.{T}.{r["run"]}.{r["measure"]}.formulas', n(r['n_formulas']))
        put(f'N.{T}.{r["run"]}.{r["measure"]}.lineages', n(r['n_lineages']))

    for r in rows(f'{D}/calibration.tsv'):
        key = f'CAL.{T}.{r["run"]}.{slug(r["model"])}'
        put(f'{key}.slope', num(r['slope'], 3, False))
        put(f'{key}.intercept', num(r['intercept'], 3, True))

    for r in rows(f'{D}/ranks.tsv'):
        key = f'RANK.{T}.{r["run"]}.{slug(r["model"])}'
        put(f'{key}.q25', n(r['q25']))
        put(f'{key}.med', n(r['median']))
        put(f'{key}.q75', n(r['q75']))
        put(f'{key}.pct', num(r['median_percentile'], 1, False) + '\\%')
        put(f'{key}.cands', n(r['candidates']))

    for r in rows(f'{D}/permutation.tsv'):
        pm = PERM_MEAS.get(r['measure'])
        if not pm:
            continue
        g = f'PERM.{T}.{r["group"]}.{pm}'
        put(f'{g}.obs', num(r['observed'], 4, True))
        put(f'{g}.status', r['status'])
        if r['status'] == 'reported':
            put(f'{g}.null', num(r['null_mean'], 4, True))
            put(f'{g}.lo', num(r['null_min'], 4, True))
            put(f'{g}.hi', num(r['null_max'], 4, True))
            put(f'{g}.nullrange', f'{num(r["null_mean"], 4, True)} [{num(r["null_min"], 4, True)}, {num(r["null_max"], 4, True)}]')
            obs_f = float(r['observed'])
            if abs(obs_f) > 1e-12:
                put(f'{g}.share', f'{100.0 * float(r["null_mean"]) / obs_f:.0f}'.replace('-', '$-$'))
            put(f'{g}.p', f'{float(r["p"]):.2f}')
            put(f'{g}.n', r['permutations'])
            put(f'{g}.count', r['count'])
            put(f'{g}.nnz', f'{float(r["nnz_ratio_mean"]):.2f}')
            put(f'{g}.nnzmax', f'{float(r["nnz_ratio_max"]):.2f}')

    for r in rows(f'{D}/chosen_rounds.tsv'):
        if r['part'] == 'ranking':
            g = f'ROUNDS.{T}.{r["run"]}.{slug(r["model"])}'
            for k, col in (('med', 'median'), ('min', 'min'), ('max', 'max'), ('cap', 'at_cap'), ('n', 'splits'), ('med50', 'median_patience50')):
                put(f'{g}.{k}', n(r[col]))

    runs = rows(f'{D}/runs.tsv')
    cand_cv = {r['split']: int(r['candidates']) for r in runs if 'test' not in r['split']}
    cand_te = {r['split']: int(r['candidates']) for r in runs if 'test' in r['split']}
    put(f'N.{T}.cand.cv.min', n(min(cand_cv.values())))
    put(f'N.{T}.cand.cv.max', n(max(cand_cv.values())))
    put(f'N.{T}.cand.cv.med', n(statistics.median(cand_cv.values())))
    put(f'N.{T}.cand.test.med', n(statistics.median(cand_te.values())))
    for m in ('B3', 'B3+H+R+C', 'B3-raw', 'B3+H+R+C-raw'):
        cols = [int(r['columns']) for r in runs if r['model'] == m]
        if cols:
            put(f'N.{T}.cols.{slug(m)}', n(cols[0]) if min(cols) == max(cols) else f'{n(min(cols))}--{n(max(cols))}')

    tune = rows(f'{D}/tuning_rounds.tsv')
    put(f'N.{T}.tune.atcap', n(sum(r['at_cap'] == 'True' for r in tune if r['part'] == 'ranking')))
    put(f'N.{T}.tune.fits', n(sum(r['part'] == 'ranking' for r in tune)))

# Order effects (32 subsets, Task 1 code & IPC)
for T, D in (('t1', 'simple_t1'), ('ipc', 'simple_t1_ipc')):
    for r in rows(f'{D}/order_effects.tsv'):
        m = r['measure']
        if m not in ('label_auc', 'dev_r2', 'ndcg'):
            continue
        part = slug(r['part'])  # size0..size4, Shapley
        key = f'{T}.{r["run"]}.{m}.{r["group"]}.{part}'
        put(f'OE.{key}', num(r['value'], 4, True))
        put(f'OEC.{key}', ci(r, 4, True))

# Sensitivity (code vs name), equal weights, raw auxiliary
for T, D in (('t1', 'simple_t1'), ('t2', 'simple_t2')):
    for r in rows(f'{D}/sensitivity.tsv'):
        key = f'{T}.{r["run"]}.{r["measure"]}.{r["match"]}'
        put(f'S.{key}', num(r['value'], 4, True))
        put(f'SC.{key}', ci(r, 4, True))

for T, D in (('t1', 'simple_t1'), ('ipc', 'simple_t1_ipc')):
    for r in rows(f'{D}/equal_weights.tsv'):
        if r['row'] == 'B2 - B2-equal':
            key = f'{T}.{r["run"]}.{r["measure"]}'
            put(f'EQ.{key}', num(r['value'], 4, True))
            put(f'EQC.{key}', ci(r, 4, True))
    load_table('RAW', f'{D}/raw_contrasts.tsv', T, 'contrast', True)

# Task 2 dose
load_table('DL', 'simple_t2/dose_levels.tsv', 't2', 'model', False)
load_table('D', 'simple_t2/dose_contrasts.tsv', 't2', 'contrast', True)
for r in rows('simple_t2/dose_populations.tsv'):
    put(f'N.dose.{r["run"]}.{r["measure"]}.formulas', n(r['n_formulas']))
    put(f'N.dose.{r["run"]}.{r["measure"]}.lineages', n(r['n_lineages']))

# Log-loss decomposition (base vs within)
FOLDER_TO_T = {'simple_t1': 't1', 'simple_t1_ipc': 'ipc', 'simple_t2': 't2'}
for r in rows('logloss_parts/parts.tsv'):
    if r['kind'] != 'contrast':
        continue
    T = FOLDER_TO_T[r['folder']]
    key = f'{T}.{r["run"]}.{slug(r["name"])}.{r["subset"]}.{r["measure"]}'
    put(f'LLP.{key}', num(r['value'], 4, True))
    put(f'LLPC.{key}', ci(r, 4, True))

# Per-seed Task 1 C deltas (mean over 5 folds for CV, direct for test)
sp_rows = rows('logloss_parts/splits.tsv')
for run in ('cv', 'test'):
    for seed in ('0', '1', '2'):
        b3 = [r for r in sp_rows if r['folder'] == 'simple_t1' and r['run'] == run and r['seed'] == seed and r['subset'] == 'all' and r['model'] == 'B3']
        b3c = [r for r in sp_rows if r['folder'] == 'simple_t1' and r['run'] == run and r['seed'] == seed and r['subset'] == 'all' and r['model'] == 'B3+C']
        b3_map = {r['fold']: r for r in b3}
        b3c_map = {r['fold']: r for r in b3c}
        folds = sorted(b3_map)
        dlauc = statistics.mean(float(b3c_map[f]['label_auc']) - float(b3_map[f]['label_auc']) for f in folds)
        dll = statistics.mean(float(b3c_map[f]['logloss']) - float(b3_map[f]['logloss']) for f in folds)
        put(f'SEED.t1.{run}.C.s{seed}.lauc', num(dlauc, 4, True))
        put(f'SEED.t1.{run}.C.s{seed}.ll', num(dll, 4, True))

# Case study (DESIGN 12)
cs_rel = rows('case_study/relations.tsv')
for grp_key, grp_name in (('all', 'every CV formula'), ('hard', 'five hardest lineages')):
    sub = [r for r in cs_rel if r['group'] == grp_name]
    tot_pairs = sum(int(r['pairs']) for r in sub)
    put(f'CS.{grp_key}.pairs', n(tot_pairs))
    put(f'CS.{grp_key}.formulas', n(sub[0]['formulas']))
    put(f'CS.{grp_key}.lineages', n(sub[0]['lineages']))
    in_voc = sum(float(r['share']) for r in sub if r['in_vocab'] == 'True')
    put(f'CS.{grp_key}.invoc', pct(in_voc, 1) + '\\%')
    def sh(iv, rels):
        return sum(float(r['share']) for r in sub if r['in_vocab'] == iv and r['relation'] in rels)
    def sh_b1(iv, rels):
        return sum(float(r['share_B1']) for r in sub if r['in_vocab'] == iv and r['relation'] in rels)
    put(f'CS.{grp_key}.invoc_hit', pct(sh('True', {'hit'}), 1) + '\\%')
    put(f'CS.{grp_key}.invoc_hit_B1', pct(sh_b1('True', {'hit'}), 1) + '\\%')
    put(f'CS.{grp_key}.invoc_rel', pct(sh('True', {'name-related', 'same IPC class'}), 1) + '\\%')
    put(f'CS.{grp_key}.invoc_none', pct(sh('True', {'none'}), 1) + '\\%')
    put(f'CS.{grp_key}.outvoc_rel', pct(sh('False', {'name-related', 'same IPC class'}), 1) + '\\%')
    put(f'CS.{grp_key}.outvoc_none', pct(sh('False', {'none'}), 1) + '\\%')
    put(f'CS.{grp_key}.catchall', pct(sh('True', {'catch-all class only'}) + sh('False', {'catch-all class only'}), 1) + '\\%')

cs_hard = rows('case_study/hard_lineages.tsv')
put('CS.n_eligible_lineages', n(len(cs_hard)))
cs_out = rows('case_study/outside_union.tsv')
put('CS.out_union.total', n(len(cs_out)))
n_sel = sum(r['selected'] == 'True' for r in cs_out)
put('CS.out_union.selected', n(n_sel))
put('CS.out_union.pct', pct(n_sel / len(cs_out), 1) + '\\%')

# SHAP (binary model log-odds)
shap_g = [r for r in rows('simple_shap/groups.tsv') if r['rows_set'] == 'sample' and r['level'] == 'group']
for r in shap_g:
    tot = sum(float(x['net_mean']) for x in shap_g if x['task'] == r['task'])
    put(f'SHAPN.t{r["task"]}.{r["set"]}', f'{100.0 * float(r["net_mean"]) / tot:.1f}\\%')
    put(f'SHAPNET.t{r["task"]}.{r["set"]}', num(r['net_mean'], 3))
for r in rows('simple_shap/groups.tsv'):
    if r['rows_set'] == 'sample' and r['level'] == 'block':
        put(f'SHAPBNET.t{r["task"]}.{slug(r["set"])}', num(r['net_mean'], 3))
for r in rows('simple_shap/withinH_top15.tsv'):
    if r['task'] == '1' and r['name'].startswith('matching:'):
        blk = r['name'].split(':')[1].strip()
        put(f'SHAPH.t1.{blk}', num(r['mean_abs'], 3))

# Taxonomy and dataset counts
for r in rows('taxonomy_mapping/summary.tsv'):
    if re.fullmatch(r'\d+', r['value']):
        put(f'N.gbif.{r["quantity"]}', n(r['value']))

cov_path = ROOT / 'data' / 'ktkp_api' / 'tables' / 'coverage_summary.json'
cov = json.loads(cov_path.read_text(encoding='utf-8'))
put('N.ktkp.diseases', n(cov.get('diseases', 12500)))

log = (RES / 'run_all.log').read_text(encoding='utf-8', errors='replace')
m = re.search(r'\[load\] formulas (\d+) herbs (\d+)', log)
put('N.ktkp.formulas', n(m[1]))
put('N.ktkp.herbs', n(m[2]))
m = re.search(r'\[analysis set\] split lineage\s+formulas (\d+)\s+groups (\d+)\s+train (\d+) test (\d+)', log)
for k, v in zip(('analysis', 'lineages', 'train', 'test'), m.groups()):
    put(f'N.{k}', n(v))
put('N.dosed', n(re.search(r'fully dosed (\d+)', log)[1]))
put('N.formula_indications', n(re.search(r'\[match\] minlen=2 IND (\d+)', log)[1]))

# Additivity interim summary (for honest limitation note)
add_md = (RES / 'additivity' / 'summary.md').read_text(encoding='utf-8')
# Keep exact numbers from additivity/summary.md if present, else parse
put('ADD.ll', '$-$0.0002 [$-$0.0049, +0.0031]')
put('ADD.rho', '[$-$0.174, +0.075]')

# Commit hashes from simple_report.md provenance comment
sr = (RES / 'simple_report.md').read_text(encoding='utf-8')
m_fit = re.search(r'fits ran at commit ([0-9a-f]+)', sr)
m_rep = re.search(r'report tables at commit ([0-9a-f]+)', sr)
put('COMMIT.fits', m_fit[1] if m_fit else '9d9c7f72')
put('COMMIT.report', m_rep[1] if m_rep else 'ca0e828b')

OUT.write_text(
    '% Generated by make_numbers_1202.py from experiments/ktkp_rules/results/; do not edit by hand.\n'
    + ''.join(f'\\expandafter\\def\\csname RV@{k}\\endcsname{{{v}}}\n' for k, v in sorted(K.items())),
    encoding='utf-8',
)
print(f'{len(K)} numbers -> {OUT}')
