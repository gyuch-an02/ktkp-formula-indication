#!/usr/bin/env python3
"""Tests of run_all.sh (decisions D27, D28): the dry run lists every stage and command in order and the jobs of every split and model
(compared with simple_run's model lists), the permutation jobs equal the rule file, the tests gate the fits, a failed job or a differing
stamp stops the run, the environment is cleared, a non-empty output folder is refused, and the stamp check itself works. The
commands of the real run are replaced by a recording stub (no data, no fitting; about a minute).

    python test_run_all.py     (exit code 1 on any failure)
"""
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import provenance as pv
import simple_run as sr

HERE = Path(__file__).resolve().parent
DRIVER = HERE / 'run_all.sh'
checks = []


def check(name, ok):
    checks.append((name, bool(ok)))


tmp = Path(tempfile.mkdtemp(prefix='run_all_test_'))
STUB = tmp / 'stub.sh'
STUB.write_text('''#!/usr/bin/env bash
# records every call and writes the files the driver looks for after a stage; FAIL_ON: substring of a call that fails
echo "$*" >> "$REC"
env | grep -E '^(TASK2_NNEG|KTKP_SPLIT|KTKP_DRIVER|KTKP_RESULTS|STEP3_OUT|FAKE_UNSET_ME|STEP3_THREADS|CUDA_VISIBLE_DEVICES)=' | sort | tr '\\n' ' ' >> "$REC.env"; echo >> "$REC.env"
[ -n "${FAIL_ON:-}" ] && [[ "$*" == *"$FAIL_ON"* ]] && exit 1
x=; [[ "$*" == *"--ipc"* ]] && x=_ipc        # the IPC label level of Task 1 writes to simple_t1_ipc (DESIGN 6-4)
case "$*" in
  *"import provenance as p; print"*) echo "OUTER_CV_NNEG TASK2_NNEG FAKE_UNSET_ME" ;;
  *"pv.dirty()"*) [ -n "${DIRTY_OUT:-}" ] && echo "$DIRTY_OUT" ;;
  *"import sys, provenance"*) [ -n "${FAIL_STAMPS:-}" ] && [[ "$*" == *"$FAIL_STAMPS"* ]] && exit 1 ;;
  *"simple_run.py"*"--perm"*) w=$(echo "$*" | sed -E 's/.*--task ([12]) --fold ([0-4]) --perm ([IHRC]):([0-9]+)-([0-9]+).*/\\1 \\2 \\3 \\4 \\5/'); set -- $w
     mkdir -p "$RES/simple_t$1$x/_work/s0_f$2/perm"; for k in $(seq $4 $5); do echo '{"stamp": {}}' > "$RES/simple_t$1$x/_work/s0_f$2/perm/$3_$(printf %03d $k).json"; done ;;
  *"simple_run.py"*"--tune-select"*) t=$(echo "$*" | sed -E 's/.*--task ([12]).*/\\1/'); mkdir -p "$RES/simple_t$t$x"; echo '{"stamp": {}}' > "$RES/simple_t$t$x/tuning.json" ;;
  *"simple_run.py"*"--tune"*) t=$(echo "$*" | sed -E 's/.*--task ([12]).*/\\1/'); mkdir -p "$RES/simple_t$t$x/_work/tune"; echo '{"stamp": {}}' > "$RES/simple_t$t$x/_work/tune/x.json" ;;
  *"simple_run.py"*"--rounds"*) t=$(echo "$*" | sed -E 's/.*--task ([12]).*/\\1/'); mkdir -p "$RES/simple_t$t$x/_work/s0_f0/rounds"; echo '{"stamp": {}}' > "$RES/simple_t$t$x/_work/s0_f0/rounds/x_100.json" ;;
  *"simple_run.py"*) w=$(echo "$*" | sed -E 's/.*--task ([12]) --seed ([0-2]) --fold ([0-4]|test) --match (code|name).*/\\1 \\2 \\3 \\4/'); set -- $w
     d="$RES/simple_t$1$x"; [ "$4" = name ] && d="${d}_name"; mkdir -p "$d/_work/s$2_f$3"; echo '{"stamp": {}}' > "$d/_work/s$2_f$3/done.json" ;;
  *"simple_report.py --rule"*) for t in $([ -n "$x" ] && echo 1 || echo 1 2); do mkdir -p "$RES/simple_t$t$x"; printf 'task\\tgroup\\tstatistic\\tvalue\\tlo\\thi\\trun_permutations\\n' > "$RES/simple_t$t$x/permutation_rule.tsv"
       printf '%s\\tI\\tB2 - B1\\t0.1\\t0.0\\t0.2\\tTrue\\n%s\\tH\\tB3+H - B3\\t0.1\\t0.05\\t0.2\\t%s\\n%s\\tR\\tB3+R - B3\\t0.1\\t-0.1\\t0.2\\tFalse\\n' $t $t $([ $t = 1 ] && echo True || echo False) $t >> "$RES/simple_t$t$x/permutation_rule.tsv"; done ;;
  *"simple_report.py"*) for t in $([ -n "$x" ] && echo 1 || echo 1 2); do echo '{}' > "$RES/simple_t$t$x/stamp.json"; done ;;
  *"simple_shap.py --report"*) mkdir -p "$RES/simple_shap"; echo '{}' > "$RES/simple_shap/stamp.json" ;;
  *"simple_summary.py"*) echo x > "$RES/simple_report.md" ;;
esac
exit 0
''')
STUB.chmod(STUB.stat().st_mode | stat.S_IEXEC)
BASE_ENV = {k: v for k, v in os.environ.items() if not k.startswith(('KTKP_', 'STEP3_', 'TASK2_', 'OUTER_CV_'))}


def drive(*args, res=None, env=None, fake=True):
    res = res or tmp / f'res{len(checks)}'
    e = dict(BASE_ENV, RES=str(res), LOCK=str(tmp / 'inputs.lock'), **(env or {}))     # not the lock of the run that is running this test
    if fake:
        e.update(PY=str(STUB), CHEM=str(STUB), REC=str(res) + '.rec')
        Path(str(res) + '.rec').unlink(missing_ok=True)
    p = subprocess.run(['bash', str(DRIVER), *args], cwd=HERE, env=e, capture_output=True, text=True)
    rec = Path(str(res) + '.rec')
    return p, (rec.read_text().splitlines() if rec.exists() else []), res


# ---- dry run: stages, commands, jobs ----
p, _, res = drive('--dry-run', fake=False)
out = p.stdout.splitlines()
stages = [re.match(r'== stage \d+: (\w+)', l).group(1) for l in out if l.startswith('== stage')]
check('dry run: exit 0 and every stage of DESIGN 10 in order, nothing executed (no output folder created)',
      p.returncode == 0 and stages == 'manifest tables chemistry tests tune fits sensitivity rule perms report shap summary'.split()
      and not res.exists())
cmds = [l for l in out if l.startswith('+ [')]
text = '\n'.join(cmds)
check('dry run: raw manifest check, build_tables, map_pubchem build and struct_bits in the chemistry interpreter, before the tests',
      all(s in text for s in ('raw_manifest.py check', 'build_tables.py', 'lineage_split.py checks', 'map_pubchem.py build', 'struct_bits.py'))
      and text.index('raw_manifest.py check') < text.index('build_tables.py') < text.index('map_pubchem.py build') < text.index('struct_bits.py')
      < text.index('test_data_rules.py') and '.venv-chem' in [l for l in cmds if 'map_pubchem.py' in l][0])
check('dry run: map_gbif.py build (offline, block H4) in the chemistry stage after struct_bits.py and before the tests; map_gbif.py selftest in the test gate, before the first fit',
      text.index('struct_bits.py') < text.index('map_gbif.py build') < text.index('test_data_rules.py') and 'map_gbif.py fetch' not in text
      and 'map_gbif.py selftest' in text and text.index('test_data_rules.py') < text.index('map_gbif.py selftest') < text.index('simple_run.py'))
tests = re.findall(r'(test_\w+\.py)', text)
check('dry run: every test file is in the gate, all before the first fit (' + ', '.join(sorted(set(tests))) + ')',
      {'test_data_rules.py', 'test_build_chem.py', 'test_struct_bits.py', 'test_match_rule.py', 'test_simple_folds.py', 'test_simple_units.py',
       'test_simple_report.py', 'test_simple_shap.py', 'test_simple_summary.py', 'test_run_all.py', 'test_provenance.py'} <= set(tests)
      and text.rindex('test_run_all.py') < text.index('simple_run.py'))
tunes = [tuple(g or '' for g in re.search(r'simple_run.py --task (\d) --fold 0 --tune (\S+):(\d)( --ipc)?$', l).groups()) for l in cmds if re.search(r'--tune \S', l)]
selects = [tuple(g or '' for g in re.search(r'--task (\d) --fold 0 --tune-select( --ipc)?$', l).groups()) for l in cmds if '--tune-select' in l]
last_tune, first_fit = max(i for i, l in enumerate(cmds) if re.search(r'--tune \S', l)), min(i for i, l in enumerate(cmds) if 'simple_run.py' in l and '--model' in l)
check('dry run: the tune stage between the tests and the fits: one job per (task, model of the main match rule, configuration of simple_run.TUNE_GRID), the models '
      'being simple_run.models_of (no duplicates), Task 1 also at the IPC label level (--ipc, DESIGN 6-4), the most expensive first; then one tuning.tsv job per task '
      'and one for the IPC level, all before the first fit',
      sorted(tunes) == sorted([(str(t), m, str(k), '') for t in (1, 2) for m in sr.models_of(t) for k in range(len(sr.TUNE_GRID))]
                              + [('1', m, str(k), ' --ipc') for m in sr.models_of(1) for k in range(len(sr.TUNE_GRID))])
      and len(set(tunes)) == len(tunes) == 8 * (2 * len(sr.models_of(1)) + len(sr.models_of(2))) == 8 * 80
      and tunes[0][1] == 'B3+H+R+C-raw' and tunes[-1][1] == 'B1' and sorted(selects) == [('1', ''), ('1', ' --ipc'), ('2', '')]
      and text.rindex('test_run_all.py') < text.index('--tune ') and last_tune < cmds.index(next(l for l in cmds if '--tune-select' in l)) < first_fit
      and len(sr.TUNE_GRID) == 8 and sr.grid_indices(False) == tuple(range(8)))
fits = [re.search(r'simple_run.py --task (\d) --seed (\d) --fold (\w+) --match (\w+) --model (\S+)( --ipc)?', l) for l in cmds if 'simple_run.py' in l and '--model' in l]
fits = [tuple(g or '' for g in m.groups()) for m in fits]
want = {(str(t), str(s), str(f), 'code', m, '') for t in (1, 2) for s in range(3) for f in (*range(5), 'test') for m in sr.models_of(t)}
want |= {(str(t), str(s), str(f), 'name', m, '') for t in (1, 2) for s in range(3) for f in (*range(5), 'test') for m in ('B1', 'B2')}
want |= {('1', str(s), str(f), 'code', m, ' --ipc') for s in range(3) for f in (*range(5), 'test') for m in sr.models_of(1)}
check('dry run: one fit job per (task, seed, fold, match rule, model), the models being simple_run.models_of (no duplicates); Task 1 also at the IPC level, '
      'main match rule only, the same models (DESIGN 6-4)', set(fits) == want and len(fits) == len(want))
raw_ = ('B3-raw', 'B3+H+R+C-raw')
check('dry run: the two raw-structure models are tuned and fitted in Task 1 only (main match rule; every split), never in Task 2, the match-rule runs or the fixed-round refits',
      sorted(set(m for t, m, k, i_ in tunes if m in raw_)) == sorted(raw_) and all(t == '1' for t, m, k, i_ in tunes if m in raw_) and all(t == '1' and mr == 'code' for t, s_, f_, mr, m, i_ in fits if m in raw_)
      and sum(m in raw_ for t, s_, f_, mr, m, i_ in fits if not i_) == 2 * 3 * 6 and not any(m in raw_ for t, s_, f_, mr, m, i_ in fits if mr == 'name')
      and not any(re.search(r'--rounds \S*raw', l) or re.search(r'--perm \S*raw', l) for l in cmds)
      and set(sr.models_of(1)) - set(sr.models_of(2)) >= set(raw_) and set(sr.models_of(1, 'name')) == {'B1', 'B2'})
first = {m: min(i for i, f in enumerate(fits) if f[4] == m and f[3] == 'code') for m in ('B3+H+R+C', 'B3', 'B2', 'B1')}
check('dry run: the most expensive models first; the match-rule runs after all main fits',
      first['B3+H+R+C'] < first['B3'] < first['B2'] < first['B1'] and min(i for i, f in enumerate(fits) if f[3] == 'name') > max(i for i, f in enumerate(fits) if f[3] == 'code'))
split_jobs = [re.search(r'--task (\d) --seed (\d) --fold (\w+) --match (\w+)( --ipc)?$', l).groups() for l in cmds if '[split ' in l]
check('dry run: one assembly job per split and match rule (and per Task 1 split at the IPC level), after the last fit',
      len(split_jobs) == 2 * 18 * 2 + 18 and len(set(split_jobs)) == len(split_jobs) and max(i for i, l in enumerate(cmds) if 'simple_run.py' in l and '--model' in l) < min(i for i, l in enumerate(cmds) if '[split ' in l))
rounds = sorted(tuple(g or '' for g in re.search(r'--task (\d) --fold (\d) --rounds (\S+)( --ipc)?', l).groups()) for l in cmds if '--rounds' in l)
check('dry run: 100-round refits of B2, B3, B3+H+R+C on every CV fold of seed 0 for both tasks and the IPC level of Task 1; no separate curve stage (the learning curves are recorded inside the fits)',
      rounds == sorted([(str(t), str(f), f'{m}:100', '') for t in (1, 2) for f in range(5) for m in ('B2', 'B3', 'B3+H+R+C')]
                       + [('1', str(f), f'{m}:100', ' --ipc') for f in range(5) for m in ('B2', 'B3', 'B3+H+R+C')])
      and '--curve' not in text and 'curve_job' not in DRIVER.read_text() and '--curve' not in DRIVER.read_text())
first_line = lambda lines, rx, drop=None: next(i for i, l in enumerate(lines) if re.search(rx, l) and not (drop and re.search(drop, l)))
check('dry run: rule (both levels), then report (both levels), SHAP per fold with its report, summary, in that order',
      first_line(cmds, r' simple_report\.py --rule$') < first_line(cmds, r' simple_report\.py --rule --ipc$') < first_line(cmds, r' simple_report\.py$')
      < first_line(cmds, r' simple_report\.py --ipc$') < first_line(cmds, r' simple_shap\.py --task 1 --fold 0')
      < first_line(cmds, r' simple_shap\.py --report') < first_line(cmds, r' simple_summary\.py$')
      and len(re.findall(r' simple_shap\.py --task \d --fold \d', text)) == 15)
raw_shap = sorted(re.search(r'simple_shap\.py --task (\d) --fold (\d) --model (\S+)$', l).groups() for l in cmds if 'simple_shap.py --task' in l and '--model' in l)
check('dry run: SHAP of the auxiliary raw-structure model B3+H+R+C-raw per CV fold, Task 1 only (--model), next to the five SHAP jobs of each task for the full model B3+H+R+C',
      raw_shap == [('1', str(f), 'B3+H+R+C-raw') for f in range(5)]
      and sorted(re.search(r'simple_shap\.py --task (\d) --fold (\d)$', l).groups() for l in cmds if re.search(r'simple_shap\.py --task \d --fold \d$', l)) == sorted((str(t), str(f)) for t in (1, 2) for f in range(5)))
check('dry run: the stamp checks after the tune stage, the fits, the sensitivity stage, the report and SHAP (the permutations once the rule file exists)',
      [l.split()[2].rstrip(':') for l in out if l.startswith('+ [stamps]')] == ['tune', 'fits', 'sensitivity', 'report', 'shap'])

# ---- the permutation jobs equal the rule file ----
res = tmp / 'rule'
for d, t, flags in (('simple_t1', 1, dict(I=True, H=True, R=False, C=True)), ('simple_t2', 2, dict(I=True, H=False, R=False, C=False)),
                    ('simple_t1_ipc', 1, dict(I=True, H=False, R=True, C=False))):
    (res / d).mkdir(parents=True)
    (res / d / 'permutation_rule.tsv').write_text('task\tgroup\tstatistic\tvalue\tlo\thi\trun_permutations\n' + ''.join(
        f'{t}\t{g}\tx\t0\t0\t0\t{v}\n' for g, v in flags.items()))
p, _, _ = drive('--dry-run', res=res, fake=False)
perm = [tuple(g or '' for g in re.search(r'--task (\d) --fold (\d) --perm (\w):(\d+)-(\d+)( --ipc)?', l).groups()) for l in p.stdout.splitlines() if '--perm' in l]
ok = True
for t, ipc, groups in (('1', '', 'IHC'), ('2', '', 'I'), ('1', ' --ipc', 'IR')):
    for g in 'IHRC':
        for f in '01234':
            got = sorted((int(a), int(b)) for tt, ff, gg, a, b, ii in perm if (tt, ff, gg, ii) == (t, f, g, ipc))
            exp = [(a, a + 10) for a in range(1, 100, 11)] if g in groups else []
            ok = ok and got == exp
check('permutation jobs: exactly the groups the rule selects (I always, H, R, C where the rule says), per fold, 99 permutations in 9 jobs of 11, none for the others; '
      'the IPC level of Task 1 by its own rule file (--ipc)', ok and len(perm) == 5 * 9 * (3 + 1 + 2) and 'not empty' in p.stdout)
check('the permutation grid covers permutations 1..99 once', sorted(k for a in range(1, 100, 11) for k in range(a, a + 11)) == list(range(1, 100)))

# ---- a real run against the recording stub ----
env = dict(TASK2_NNEG='5', KTKP_SPLIT='knn', STEP3_OUT='x', FAKE_UNSET_ME='1')
real_log = HERE / 'results' / 'run_all.log'      # a main run that runs these tests has its own log there
headers = lambda path: sum(('run_all.sh run:' in l or 'run_all.sh smoke:' in l) for l in path.read_text().splitlines()) if path.exists() else 0
heads_before = headers(real_log)                  # a run writes its header line once, at its start
p, rec, res = drive('4', env=env)
log = (res / 'run_all.log').read_text() if (res / 'run_all.log').exists() else ''
check('stub run: exit 0, all stages done, one log with the stage lines', p.returncode == 0 and '== all stages done' in log and '== stage 12: summary' in log)
order = [(r'^raw_manifest', None), (r'^build_tables', None), (r'^-B map_pubchem', None), (r'^-B struct_bits', None), (r'^-B map_gbif.py build', None), (r'^test_data_rules', None),
         (r'--tune \S', None), (r'--tune-select', None), (r'--model', None), (r'--rounds', None), (r'^simple_report\.py --rule', None), (r'--perm', None), (r'^simple_report\.py$', None),
         (r'^simple_shap\.py --task', None), (r'^simple_shap\.py --report', None), (r'^simple_summary', None)]
at = [first_line(rec, rx) for rx, _ in order]
check('stub run: the stages ran in order (manifest, tables, chemistry, tests, tune, fits, sensitivity, rule, permutations, report, SHAP, summary)',
      at == sorted(at) and max(i for i, r in enumerate(rec) if r.startswith('test_')) < first_line(rec, r'--tune \S')
      and max(i for i, r in enumerate(rec) if '--tune' in r) < first_line(rec, r'--model'))
perms = [r for r in rec if '--perm' in r]
check('stub run: permutations only for the groups of the rule (task 1: I, H; task 2: I; the IPC level of task 1: I, H), 9 jobs of 11 per fold',
      {(re.search(r'--task (\d)', r).group(1), re.search(r'--perm (\w)', r).group(1), '--ipc' in r) for r in perms}
      == {('1', 'I', False), ('1', 'H', False), ('2', 'I', False), ('1', 'I', True), ('1', 'H', True)} and len(perms) == 5 * 9 * 5)
envs = [l for l in Path(str(res) + '.rec.env').read_text().splitlines() if l.strip()]
check('stub run: TASK2_NNEG, KTKP_SPLIT, STEP3_OUT and the variables the module list names are cleared; thread variables set',
      'TASK2_NNEG=5' in envs[0] and all('TASK2_NNEG' not in l and 'KTKP_SPLIT' not in l and 'STEP3_OUT' not in l and 'FAKE_UNSET_ME' not in l for l in envs[1:])
      and all('STEP3_THREADS=3' in l and 'CUDA_VISIBLE_DEVICES=' in l for l in envs[1:]))
check('stub run: every process gets KTKP_RESULTS = the output root RES (absolute), so a run can write outside the repository\'s results/',
      all(f'KTKP_RESULTS={res}' in l for l in envs[1:]) and (res / 'run_all.log').exists() and headers(real_log) == heads_before)
check('stub run: every process gets KTKP_DRIVER = this script, repository-relative (its sha256 goes into the stamps)',
      all('KTKP_DRIVER=experiments/ktkp_rules/run_all.sh' in l for l in envs[1:]))
check('stub run: the stamp checks ran after tune, fits, sensitivity, perms, report, shap', sum('import sys, provenance' in r for r in rec) == 6)

# the output-root override in a dry run: RES outside results/ is announced and used in every path, nothing is created there
rel = tmp / 'rel_root'
p, _, _ = drive('--dry-run', res=rel, fake=False)
check('dry run with RES outside results/: the output root is announced, the stamp checks and the rule file name it, nothing is created',
      p.returncode == 0 and f'output root: {rel} ' in p.stdout and f'the stamps of {rel}/simple_t1 {rel}/simple_t2 ' in p.stdout and not rel.exists())
p, _, _ = drive('--dry-run', res=Path('relative_root'), fake=False)
check('a relative RES is made absolute for the programs (they may run in another folder)', f'output root: {HERE / "relative_root"} ' in p.stdout and not (HERE / 'relative_root').exists())
check('dry run: the clean-tree check is announced before the first stage, and the driver asks provenance.dirty() (provenance.CODE), no git status of its own',
      p.stdout.index('[clean-tree] provenance.dirty()') < p.stdout.index('== stage 1') and 'git status' not in DRIVER.read_text())

# refuses to start when an output folder is not empty
res = tmp / 'dirty'
(res / 'simple_t2').mkdir(parents=True)
(res / 'simple_t2' / 'old.tsv').write_text('x')
p, rec, _ = drive('4', res=res)
check('a non-empty output folder: exit 3, a message naming it, no command run', p.returncode == 3 and 'refusing to start' in p.stderr
      and 'simple_t2' in p.stderr and not rec)
res = tmp / 'dirty2'
res.mkdir()
(res / 'simple_report.md').write_text('old')
p, rec, _ = drive('4', res=res)
check('an old simple_report.md or run_all.log is refused too', p.returncode == 3 and not rec)

# a main run needs a clean tree (provenance.CODE); a smoke run does not
p, rec, res = drive('4', env=dict(DIRTY_OUT=' M experiments/ktkp_rules/simple_run.py'))
check('a dirty tree: exit 3, the changed file named, nothing else run', p.returncode == 3 and 'refusing to start' in p.stderr and 'simple_run.py' in p.stderr
      and not any(r.startswith(('raw_manifest', 'build_tables')) for r in rec))
p, rec, res = drive('--smoke', '4', env=dict(DIRTY_OUT=' M experiments/ktkp_rules/simple_run.py'))
check('a smoke run starts on a dirty tree without asking provenance.dirty()', p.returncode == 0 and not any('pv.dirty()' in r for r in rec)
      and 'uncommitted changes in the code are allowed' in p.stdout)
p, rec, res = drive('4')
check('a clean tree: the check runs once, before the first stage', p.returncode == 0 and sum('pv.dirty()' in r for r in rec) == 1
      and [i for i, r in enumerate(rec) if 'pv.dirty()' in r][0] < [i for i, r in enumerate(rec) if r.startswith('raw_manifest')][0])

# the tests gate the fits
p, rec, res = drive('4', env=dict(FAIL_ON='test_data_rules.py'))
log = (res / 'run_all.log').read_text()
check('a failing test stops the run before any fit: exit 1, FAILED in the log, no simple_run.py call, no later stage',
      p.returncode == 1 and 'FAILED test data_rules' in log and not any(r.startswith('simple_') for r in rec)
      and 'stage 4: tests FAILED' in log)
# a failing fit stops the run
p, rec, res = drive('1', env=dict(FAIL_ON='--task 1 --seed 0 --fold 0 --match code --model B3+H+R+C'))
check('a failing fit job stops xargs at once (no later fit, no assembly, no report)',
      p.returncode == 1 and sum('--model' in r for r in rec) <= 3 and not any(('--match code' in r and '--model' not in r and r.startswith('simple_run')) for r in rec)
      and not any(r.startswith('simple_report') for r in rec))
# a failing tune job stops the run before the choice and before any fit
p, rec, res = drive('1', env=dict(FAIL_ON='--task 1 --fold 0 --tune B3+H+R+C-raw:0'))
check('a failing tune job stops xargs at once: no tuning.tsv job, no fit, no later stage',
      p.returncode == 1 and sum('--tune ' in r for r in rec) <= 3 and not any('--tune-select' in r or '--model' in r or r.startswith('simple_report') for r in rec))
# stamps that differ from the current code stop the run
p, rec, res = drive('4', env=dict(FAIL_STAMPS='smoke'))
check('stamps that differ from the current code after the tune stage stop the run before the fits',
      p.returncode == 1 and 'stamps tune: FAILED' in (res / 'run_all.log').read_text() and not any('--model' in r for r in rec))
p, rec, res = drive('4', env=dict(FAIL_STAMPS='done.json'))
check('stamps that differ from the current code after the fits stop the run before the sensitivity stage (the tune stamps passed)',
      p.returncode == 1 and 'stamps tune: identical' in (res / 'run_all.log').read_text() and 'stamps fits: FAILED' in (res / 'run_all.log').read_text()
      and not any('--rounds' in r for r in rec))
# N-CP-05: one run at a time (the inputs are rebuilt in place)
import fcntl
with open(tmp / 'inputs.lock', 'w') as held:
    fcntl.flock(held, fcntl.LOCK_EX)
    p, rec, res = drive('4')
    p_dry, _, _ = drive('--dry-run', fake=False)
check('lock: a run refuses to start while another holds the inputs lock (exit 3, nothing run, no output folder); a dry run takes no lock',
      p.returncode == 3 and 'another run holds' in p.stderr and not rec and not res.exists() and p_dry.returncode == 0)
p, rec, res = drive('4')
check('lock: once the first run has ended the next one starts (the lock is released with the process)', p.returncode == 0 and 'all stages done' in (res / 'run_all.log').read_text())
# smoke mode
p, rec, res = drive('--smoke', '4')
calls = [r for r in rec if r.startswith('simple_')]
fit_calls = [r for r in rec if r.startswith('simple_run.py') and '--model' in r]
log = (res / 'run_all.log').read_text()
grp = lambda rx, rows: {re.search(rx, r).groups() for r in rows if re.search(rx, r)}
check('smoke: every stage runs, on the smoke split set: the fits (both match rules) of CV seed 0 fold 0 of both tasks only, the fixed-round refits, '
      'permutations (2 per group) and SHAP of fold 0 only; the report, rule, SHAP report and summary are started with --smoke; the slow tests are left out',
      p.returncode == 0 and 'all stages done' in log and all('--smoke' in r for r in calls)
      and grp(r'--task (\d) --seed (\d) --fold (\w+)', fit_calls) == {('1', '0', '0'), ('2', '0', '0')}
      and grp(r'--match (\w+)', fit_calls) == {('code',), ('name',)} and any('--match name' in r for r in fit_calls)
      and grp(r'--task (\d) --fold (\w+) --rounds', rec) == {('1', '0'), ('2', '0')} and not any('--curve' in r for r in rec)
      and sorted((*re.search(r'--task (\d) --fold 0 --tune (\S+):(\d)', r).groups(), '--ipc' in r) for r in rec if re.search(r'--tune \S', r))
      == sorted([(str(t), m, str(k), False) for t in (1, 2) for m in sr.models_of(t) for k in sr.TUNE_SMOKE] + [('1', m, str(k), True) for m in sr.models_of(1) for k in sr.TUNE_SMOKE])
      and sum('--tune-select' in r for r in rec) == 3 and any(r == 'simple_report.py --rule --ipc --smoke' for r in rec) and any(r == 'simple_report.py --ipc --smoke' for r in rec)
      and grp(r'--fold (\w+) --perm \w:(\d+-\d+)', rec) == {('0', '1-2')}
      and grp(r'simple_shap\.py --task (\d) --fold (\w+)', rec) == {('1', '0'), ('2', '0')}
      and sum('simple_shap.py --task 1 --fold 0 --model B3+H+R+C-raw' in r for r in rec) == 1 and not any('--task 2' in r and '--model' in r and 'simple_shap' in r for r in rec)
      and any(r == 'simple_report.py --rule --smoke' for r in rec) and any(r == 'simple_report.py --smoke' for r in rec)
      and any(r == 'simple_shap.py --report --smoke' for r in rec) and any(r == 'simple_summary.py --smoke' for r in rec)
      and not any('test_simple_folds' in r or 'test_match_rule' in r for r in rec))
p, rec, res = drive('--bogus', fake=False)
check('an unknown option is refused (exit 2)', p.returncode == 2 and 'usage' in p.stderr)

# the stamp check itself (the python of check_stamps), with the real provenance module and stamp files
src = DRIVER.read_text()
code = src[src.index("-c 'import sys, provenance") + 4:src.index("' \"$MODE\" \"$label\"")]
cur = pv.current(3, smoke=True)
good, other_commit, bad = tmp / 'good.json', tmp / 'other_commit.json', tmp / 'bad.json'
pv.write(good, cur)
pv.write(other_commit, dict(cur, git_commit='older', design_sha256='x'))
pv.write(bad, dict(cur, python='0.0'))
dirty_stamp = tmp / 'dirty.json'
pv.write(dirty_stamp, dict(cur, git_clean=False))       # built here, whatever the real tree is (V02)
stale = tmp / 'stale.json'
first = next(iter(cur['code']))
pv.write(stale, dict(cur, code=dict(cur['code'], **{first: '0' * 64})))
(tmp / 'wrapped.json').write_text(json.dumps(dict(stamp=cur)))
none = tmp / 'none.json'
none.write_text('{"rounds": 3}')
run = lambda mode, *files: subprocess.run([sys.executable, '-c', code[1:-1] if code.startswith("'") else code, mode, 'x', *map(str, files)], cwd=HERE,
                                          capture_output=True, text=True)
r_ok, r_commit, r_bad, r_none = run('smoke', good, tmp / 'wrapped.json'), run('smoke', good, other_commit), run('smoke', good, bad), run('smoke', good, none)
msg = lambda r: r.stderr + r.stdout
check('stamp check: equal stamps (plain and wrapped in a result json) pass', r_ok.returncode == 0)
check('stamp check: another commit or design text alone passes (recorded, not compared)', r_commit.returncode == 0)
check('stamp check: a stamp that differs in a compared key fails and names the file', r_bad.returncode != 0 and 'bad.json' in msg(r_bad))
check('stamp check: an output with no stamp fails', r_none.returncode != 0 and 'none.json' in msg(r_none))
r_stale = run('smoke', stale, stale)
check('stamp check: identical stamps whose recorded code file has another sha256 now fail and name the file',
      r_stale.returncode != 0 and first in msg(r_stale) and 'no longer matches' in msg(r_stale))
r_dirty = run('run', dirty_stamp)
check('stamp check: a main run does not accept outputs of a dirty tree; a smoke run does',
      r_dirty.returncode != 0 and 'dirty tree' in msg(r_dirty) and run('smoke', dirty_stamp).returncode == 0)

# V07: the test stage writes nothing into the tracked results/: test_match_rule.py's table goes under the run's output root or a temp folder
mr = (HERE / 'test_match_rule.py').read_text()
check('test_match_rule.py writes under KTKP_RESULTS or a temporary folder, not into results/ of the code folder',
      "HERE / 'results'" not in mr and "os.environ['KTKP_RESULTS']" in mr and 'tempfile.mkdtemp' in mr)

fails = [n for n, ok in checks if not ok]
for n, ok in checks:
    print('PASS' if ok else 'FAIL', n)
print(f'{len(checks) - len(fails)} PASS, {len(fails)} FAIL')
sys.exit(1 if fails else 0)
