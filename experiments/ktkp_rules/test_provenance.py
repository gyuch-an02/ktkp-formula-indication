#!/usr/bin/env python3
"""Tests of provenance.py (decision D28 as refined: the stamp records the sha256 of every repository file the process loaded;
outputs are reused or accepted when all carry identical stamps and what they recorded equals the files and environment now; the
commit may differ). A temporary git repository stands in for the study; no data, no fitting (seconds).

    python test_provenance.py     (exit code 1 on any failure)
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

import provenance as pv

os.environ.pop('KTKP_DRIVER', None)       # set when run_all.sh runs this test; the checks below set it themselves
checks = []


def check(name, ok):
    checks.append((name, bool(ok)))


def stops(fn, *words):
    """True when fn raises RuntimeError whose message holds every word."""
    try:
        fn()
    except RuntimeError as e:
        return all(w in str(e) for w in words)
    return False


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    KR = 'experiments/ktkp_rules'
    git = lambda *a: subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', '-C', str(tmp), *a], check=True,
                                    capture_output=True, text=True).stdout
    (tmp / KR).mkdir(parents=True)
    (tmp / 'data').mkdir()
    for f, t in ((f'{KR}/simple_features.py', 'x = 1\n'), (f'{KR}/simple_run.py', 'y = 1\n'), (f'{KR}/simple_report.py', 'z = 1\n'),
                 (f'{KR}/DESIGN.md', 'design\n'), (f'{KR}/INTERFACE.md', 'interface\n'), ('data/t.tsv', 'a\tb\n')):
        (tmp / f).write_text(t)
    git('init', '-q')
    git('add', '-A')
    git('commit', '-q', '-m', 'x')
    lib = tmp / 'venv' / 'lib' / 'python3.13' / 'site-packages' / 'numpy-2.5.5.dist-info'
    lib.mkdir(parents=True)
    VENVS = dict(main=tmp / 'venv', chem=tmp / 'none')
    LOADED = [f'{KR}/simple_features.py', f'{KR}/simple_run.py']                    # what a fit process loaded (not simple_report.py)
    cur = lambda **k: pv.current(3, inputs=('data/t.tsv', 'data'), root=tmp, venvs=VENVS, code=LOADED, **k)
    stale = lambda s, threads=3: pv.stale(s, threads, tmp, VENVS)
    accepted = lambda stamps, **k: pv.require_accepted(stamps, 'fits', threads=3, root=tmp, venvs=VENVS, **k)
    a = cur()

    # ---- what a stamp records ----
    check('stamp: a clean tree is stamped with its commit, clean flag and the sha256 of each loaded code file',
          a['git_clean'] and a['git_commit'] == git('rev-parse', 'HEAD').strip() and a['threads'] == 3
          and a['code'] == {f: pv.sha256(tmp / f) for f in LOADED} and 'code_sha256' not in a)
    check('stamp: libraries as name==version, an absent venv is None', a['libraries'] == dict(main=['numpy==2.5.5'], chem=None))
    check('stamp: file and directory inputs are hashed, info is not compared',
          a['inputs']['data/t.tsv'] == pv.sha256(tmp / 'data' / 't.tsv') and a['inputs']['data'] != a['inputs']['data/t.tsv']
          and pv.diff(a, dict(cur(), info={})) == [] and pv.diff(a, None) == ['missing stamp'])
    check('stamp: nothing is stale right after stamping', stale(a) == [] and pv.same(a, cur(), tmp))
    pv.write(tmp / 'out' / 'stamp.json', a)
    (tmp / 'fit.json').write_text(json.dumps(dict(rounds=5, stamp=a)))
    check('stamp: write and read (stamp.json, or the stamp key of a result json); an absent file has none',
          pv.read(tmp / 'out' / 'stamp.json') == a and pv.read(tmp / 'fit.json') == a and pv.read(tmp / 'nothing.json') is None)

    # ---- the code a process loaded (sys.modules, KTKP_DRIVER) ----
    sys.path.insert(0, str(tmp / KR))
    (tmp / '.venv-chem' / 'lib' / 'site-packages').mkdir(parents=True)
    (tmp / '.venv-chem' / 'lib' / 'site-packages' / 'venvmod.py').write_text('v = 1\n')
    sys.path.insert(0, str(tmp / '.venv-chem' / 'lib' / 'site-packages'))
    import simple_features as tmp_mod
    import venvmod
    loaded = pv.code_files(tmp)
    check('code files: a module imported from the repository is listed (repository-relative), modules outside it and venv files are not',
          loaded == [f'{KR}/simple_features.py'] and tmp_mod.x == 1 and venvmod.v == 1)
    with mock.patch.dict(os.environ, KTKP_DRIVER=f'{KR}/run_all.sh'):
        check('code files: KTKP_DRIVER naming a missing file stops the run', stops(lambda: pv.code_files(tmp), 'KTKP_DRIVER'))
        (tmp / KR / 'run_all.sh').write_text('#!/bin/sh\n')
        check('code files: the driver script is listed when run_all.sh runs the process', pv.code_files(tmp) == [f'{KR}/run_all.sh', f'{KR}/simple_features.py'])
    (tmp / KR / 'run_all.sh').unlink()
    sys.path[:2] = []
    for m in ('simple_features', 'venvmod'):
        del sys.modules[m]
    seal = pv.seal(dict(a, code={}), tmp)
    check('seal: the stamp takes `code` again from the modules loaded now', seal['code'] == {} and pv.seal(a, tmp)['threads'] == 3)

    # ---- a main run refuses a dirty tree; a smoke run says not clean ----
    (tmp / KR / 'simple_run.py').write_text('y = 2\n')
    d1 = cur(smoke=True)
    check('stamp: a main run refuses an uncommitted change, a smoke run records not-clean with the hash of the edited file',
          stops(cur, 'uncommitted') and not d1['git_clean'] and d1['code'][f'{KR}/simple_run.py'] == pv.sha256(tmp / KR / 'simple_run.py')
          and 'simple_run.py' in pv.dirty(tmp))
    git('checkout', f'{KR}/simple_run.py')
    (tmp / KR / 'b.py').write_text('w = 1\n')
    check('stamp: an untracked code file makes the tree dirty', not cur(smoke=True)['git_clean'] and 'b.py' in pv.dirty(tmp))
    (tmp / KR / 'b.py').unlink()
    check('stamp: the clean tree has no dirty files', pv.dirty(tmp) == '')
    for f in (f'{KR}/results/x.tsv', f'{KR}/talk/y.py', 'data/new.tsv', f'{KR}/notes.txt'):
        (tmp / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp / f).write_text('1\n')
    check('dirty: exactly the paths of provenance.CODE count (top-level .py and .sh, DESIGN.md, INTERFACE.md); results/, talk/, data/ and other files do not',
          pv.dirty(tmp) == '' and cur()['git_clean'])
    for f in (f'{KR}/results/x.tsv', f'{KR}/talk/y.py', 'data/new.tsv', f'{KR}/notes.txt'):
        (tmp / f).unlink()
    for f in ('x.sh', 'DESIGN.md', 'INTERFACE.md'):
        keep = (tmp / KR / f).read_text() if (tmp / KR / f).exists() else None
        (tmp / KR / f).write_text('changed\n')
        check(f'dirty: a changed or new {f} in the code folder counts', f in pv.dirty(tmp) and stops(cur, f))
        (tmp / KR / f).write_text(keep) if keep is not None else (tmp / KR / f).unlink()

    # ---- D28 refined: which later changes keep the outputs accepted ----
    fits = {f'fit{i}.json': a for i in range(3)}
    check('accept: identical stamps that still match the files', accepted(fits) == a)
    (tmp / KR / 'simple_report.py').write_text('z = 2\n')                       # a report-only fix, committed
    git('commit', '-q', '-am', 'report only')
    b = cur()
    check('accept: a commit that edits only simple_report.py (not loaded by the fits) keeps the fits accepted and reusable',
          b['git_commit'] != a['git_commit'] and accepted(fits) == a and pv.same(a, b, tmp) and stale(a) == []
          and pv.diff(a, b) == [])
    (tmp / KR / 'DESIGN.md').write_text('design 2\n')
    git('commit', '-q', '-am', 'design text')
    check('accept: a changed design text is recorded, not compared', pv.same(a, cur(), tmp) and accepted(fits) == a
          and cur()['design_sha256'] != a['design_sha256'])
    (tmp / KR / 'simple_features.py').write_text('x = 2\n')                     # an edit to a file the fits loaded
    git('commit', '-q', '-am', 'features')
    c = cur()
    check('reject: an edit to a loaded file (simple_features.py) makes the fits stale and not reusable, and names the file',
          not pv.same(a, c, tmp) and stale(a) == [f'code {KR}/simple_features.py']
          and stops(lambda: accepted(fits), 'no longer matches', 'simple_features.py'))
    check('reject: the same edit, found by a process whose own stamp is later', not pv.same(a, c, tmp) and pv.same(c, cur(), tmp) and stale(c) == [])
    git('checkout', 'HEAD~1', '--', f'{KR}/simple_features.py')
    git('commit', '-q', '-am', 'features back')
    check('accept: the file back to what the fits recorded (a later commit) makes them accepted again', accepted(fits) == a)

    # ---- inputs, libraries, environment ----
    (tmp / 'data' / 't.tsv').write_text('a\tc\n')
    check('reject: a changed input table makes the fits stale and not reusable, and names it',
          not pv.same(a, cur(), tmp) and pv.diff(a, cur()) == ['inputs'] and 'inputs data/t.tsv' in stale(a)
          and stops(lambda: accepted(fits), 'inputs data/t.tsv'))
    (tmp / 'data' / 't.tsv').write_text('a\tb\n')
    (lib.parent / 'numpy-2.5.6.dist-info').mkdir()
    check('reject: another library list is a difference and stale', pv.diff(a, cur()) == ['libraries'] and stale(a) == ['libraries']
          and stops(lambda: accepted(fits), 'libraries'))
    (lib.parent / 'numpy-2.5.6.dist-info').rmdir()
    with mock.patch.dict(os.environ, OMP_NUM_THREADS=(os.environ.get('OMP_NUM_THREADS') or '') + '7'):   # restored on exit (V01)
        check('reject: another value of a recorded environment variable is stale', stale(a) == ['env_vars'] and pv.diff(a, cur()) == ['env_vars'])
    check('the test leaves the environment as it found it: a stamp taken after the change equals the first (V01)', stale(a) == [] and pv.diff(a, cur()) == [])
    check('reject: another thread count is stale', stale(a, threads=4) == ['threads'] and not pv.same(a, dict(a, threads=4), tmp))

    # ---- (i) all outputs a stage reads carry identical stamps ----
    other = dict(a, code=dict(a['code'], **{f'{KR}/simple_run.py': '0' * 64}))
    check('reject: two different code hashes among the fits, and the file is named',
          stops(lambda: accepted({'fit0.json': a, 'fit1.json': other}), 'differ', 'fit1.json', 'simple_run.py'))
    fewer = dict(a, code={f'{KR}/simple_run.py': a['code'][f'{KR}/simple_run.py']})
    check('reject: a fit that loaded another set of files', stops(lambda: accepted({'fit0.json': a, 'fit1.json': fewer}), 'differ', 'simple_features.py'))
    check('accept: stamps that differ in commit, design text or host only', accepted({'fit0.json': a, 'fit1.json': dict(a, git_commit='older', design_sha256='x', info={})}) == a)
    check('reject: a stamp that differs in a compared key (threads)', stops(lambda: accepted({'fit0.json': a, 'fit1.json': dict(a, threads=4)}), 'threads'))
    check('reject: an output with no stamp, and no outputs at all', stops(lambda: accepted({'fit0.json': a, 'fit1.json': None}), 'no provenance stamp', 'fit1.json')
          and stops(lambda: accepted({}), 'no provenance stamp'))
    old = {k: v for k, v in a.items() if k != 'code'} | dict(code_sha256=None)
    check('reject: a stamp of the earlier format (no code hashes)', not pv.same(old, a, tmp) and stops(lambda: accepted({'old.json': old}), 'code'))
    dirty = dict(a, git_clean=False)
    check('reject: outputs of a dirty tree (smoke) unless allowed; a clean run does not reuse them either',
          stops(lambda: accepted({'x.json': dirty}), 'dirty tree') and accepted({'x.json': dirty}, allow_dirty=True) == dirty and not pv.same(dirty, a, tmp))
    check('require_same: a stamp usable under the expected one passes, a stale or different one stops',
          pv.require_same(a, a, 'x', tmp) is None and stops(lambda: pv.require_same(other, a, 'x', tmp), 'differs')
          and stops(lambda: pv.require_same(None, a, 'x', tmp), 'x'))

    # ---- V06: a result json lists the sha256 of its data files; a replaced or removed file is detected ----
    (tmp / 'r').mkdir(exist_ok=True)
    (tmp / 'r' / 'd.tsv').write_text('1\n')
    (tmp / 'o').mkdir(exist_ok=True)
    (tmp / 'o' / 'model.txt').write_text('m\n')
    fh = pv.file_hashes(tmp / 'r', [tmp / 'r' / 'd.tsv', tmp / 'o' / 'model.txt'])
    (tmp / 'r' / 'x.json').write_text(json.dumps(dict(rounds=1, stamp=a, files=fh)))
    check('files: hashes are keyed by the path relative to the json\'s folder (a file elsewhere gets ..), and nothing is changed right after',
          fh == {'d.tsv': pv.sha256(tmp / 'r' / 'd.tsv'), '../o/model.txt': pv.sha256(tmp / 'o' / 'model.txt')} and pv.files_changed(tmp / 'r' / 'x.json') == []
          and pv.require_files(tmp / 'r' / 'x.json', 'x') is None and pv.read(tmp / 'r' / 'x.json') == a)
    (tmp / 'r' / 'd.tsv').write_text('2\n')
    (tmp / 'o' / 'model.txt').unlink()
    check('files: a replaced file and a removed file are named and stop the stage; a json with no file hashes is not accepted',
          pv.files_changed(tmp / 'r' / 'x.json') == ['../o/model.txt', 'd.tsv'] and stops(lambda: pv.require_files(tmp / 'r' / 'x.json', 'x'), 'd.tsv', 'x')
          and pv.files_changed(tmp / 'fit.json') == ['no file hashes recorded'])
    (tmp / 'r' / 'd.tsv').write_text('1\n')
    (tmp / 'o' / 'model.txt').write_text('m\n')

    # ---- N-CP-03: the process stamp of a later stage (report, SHAP, summary) against the fits' common stamp ----
    own = dict(a, inputs={}, code={f'{KR}/simple_report.py': pv.sha256(tmp / KR / 'simple_report.py')})
    prc = lambda o, **k: pv.require_process(o, a, 'the report process', tmp, **k)
    check('process stamp: the same environment with its own code files and no inputs is accepted',
          prc(own) == own and stops(lambda: prc(None), 'no process stamp') and stops(lambda: prc(dict(own, code={})), 'no process stamp'))
    check('process stamp: another thread count, library list or clean flag is a difference; a code file changed since it ran is named',
          stops(lambda: prc(dict(own, threads=4)), 'threads') and stops(lambda: prc(dict(own, libraries={})), 'libraries')
          and stops(lambda: prc(dict(own, code={f'{KR}/simple_report.py': '0' * 64})), 'changed since it ran', 'simple_report.py'))
    check('process stamp: a process of a dirty tree (a smoke run) is accepted only when allowed',
          stops(lambda: pv.require_process(dict(own, git_clean=False), dict(a, git_clean=False), 'p', tmp), 'dirty tree')
          and pv.require_process(dict(own, git_clean=False), dict(a, git_clean=False), 'p', tmp, allow_dirty=True)['git_clean'] is False)

    # ---- N-CP-04: a build stage stamps its outputs; the model stage refuses a missing or broken build stamp ----
    for f, t in (('b/a.tsv', 'x\n'), ('b/sub/c.tsv', 'y\n')):
        (tmp / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp / f).write_text(t)
    bs = pv.stamp_build(tmp / 'b', [tmp / 'data' / 't.tsv', 'data/t.tsv'], root=tmp)
    check('build stamp: stamp.json beside the outputs holds code, inputs (repository-relative), libraries, environment and the sha256 of every output '
          'file; no commit, host or design hash, so it is a function of code, inputs and libraries',
          pv.read(tmp / 'b' / 'stamp.json') == bs and bs['outputs'] == {'a.tsv': pv.sha256(tmp / 'b' / 'a.tsv'), 'sub/c.tsv': pv.sha256(tmp / 'b' / 'sub' / 'c.tsv')}
          and list(bs['inputs']) == ['data/t.tsv'] and not {'git_commit', 'info', 'design_sha256'} & set(bs) and {'code', 'libraries', 'env_vars'} <= set(bs)
          and pv.stamp_build(tmp / 'b', ['data/t.tsv'], root=tmp) == bs)
    check('build stamp: an intact folder has no problems',
          pv.build_problems(tmp / 'b') == [])
    (tmp / 'b' / 'a.tsv').write_text('x2\n')
    check('build stamp: an output that changed after the build is named; no stamp.json at all stops the model stage',
          pv.build_problems(tmp / 'b') == ['a.tsv (changed or gone)'] and pv.build_problems(tmp / 'none') == ['no stamp.json']
          and stops(lambda: pv.require_builds(tmp, ('b',)), 'a.tsv') and stops(lambda: pv.require_builds(tmp, ('none',)), 'no valid stamp'))
    (tmp / 'b' / 'a.tsv').write_text('x\n')
    check('build stamp: an intact build passes', pv.require_builds(tmp, ('b',)) is None)
    sub = pv.stamp_build(tmp / 'b', ['data/t.tsv'], ['a.tsv'], root=tmp)
    check('build stamp: outputs may be listed (a folder that holds other files)', list(sub['outputs']) == ['a.tsv'])

check('build stamps of the model stage: the taxonomy folder (map_gbif.py build) is a build the model stage requires, and its table and stamp.json are inputs of every fit\'s stamp, '
      'like the structure mapping and bits; the committed taxonomy build is intact',
      'experiments/ktkp_rules/results/taxonomy_mapping' in pv.BUILDS
      and {'experiments/ktkp_rules/results/taxonomy_mapping/family_taxonomy.tsv', 'experiments/ktkp_rules/results/taxonomy_mapping/stamp.json'} <= set(pv.MODEL_INPUTS)
      and pv.build_problems(pv.ROOT / 'experiments/ktkp_rules/results/taxonomy_mapping') == [])

# ---- V05: the venvs come from the environment or the running interpreter, not from the repository path ----
check('venvs: main is the running interpreter (sys.prefix) and chem the .venv-chem beside the repository unless the environment names them',
      pv.venvs({}) == dict(main=Path(sys.prefix), chem=pv.ROOT / '.venv-chem')
      and pv.venvs({'KTKP_VENV_MAIN': '/a/v', 'KTKP_VENV_CHEM': '/b/c'}) == dict(main=Path('/a/v'), chem=Path('/b/c')))
with tempfile.TemporaryDirectory() as t2:        # a checkout elsewhere with the same installed libraries reproduces the stamp's libraries
    t2 = Path(t2)
    for v in ('one', 'two'):
        (t2 / v / 'lib' / 'python3.13' / 'site-packages' / 'numpy-2.5.5.dist-info').mkdir(parents=True)
    check('venvs: the libraries of two venvs at different paths are the same list (no path enters the compared stamp)',
          pv.environment(3, dict(main=t2 / 'one', chem=t2 / 'none')) == pv.environment(3, dict(main=t2 / 'two', chem=t2 / 'none')))

# ---- a process that sets KTKP_SPLIT itself (simple_run.load) records the same environment as one that stamped before it ----
with mock.patch.dict(os.environ):
    os.environ.pop('KTKP_SPLIT', None)
    before = pv.environment(3, dict(main=Path('/nowhere'), chem=Path('/nowhere')))
    os.environ['KTKP_SPLIT'] = 'lineage'
    check('environment: KTKP_SPLIT unset and \'lineage\' are one record (the fits stamp before simple_run.load sets it, the report and SHAP after)',
          before == pv.environment(3, dict(main=Path('/nowhere'), chem=Path('/nowhere'))) and before['env_vars']['KTKP_SPLIT'] == 'lineage')

# ---- the output root (KTKP_RESULTS): where outputs go, nothing else changes ----
check('output root: results/ of the code folder by default; KTKP_RESULTS names another folder (relative paths from the current folder)',
      pv.results_root({}) == pv.KR / 'results' and pv.results_root({'KTKP_RESULTS': ''}) == pv.KR / 'results'
      and pv.results_root({'KTKP_RESULTS': '/some/where'}) == Path('/some/where') and pv.results_root({'KTKP_RESULTS': 'rel'}) == Path('rel').resolve())
check('output root: the stamp does not record it (a moved run is the same run) and it is not an environment variable that changes a fit',
      'KTKP_RESULTS' not in pv.ENV_RECORDED and 'KTKP_RESULTS' not in pv.ENV_UNSET)

# ---- the real repository: the module list of this very process ----
here = pv.code_files()
check('code files of this process: provenance.py and this test are in the list, repository-relative and sorted',
      'experiments/ktkp_rules/provenance.py' in here and 'experiments/ktkp_rules/test_provenance.py' in here and here == sorted(here)
      and not any('site-packages' in f or f.startswith('.venv') for f in here))

fails = [n for n, ok in checks if not ok]
for n, ok in checks:
    print('PASS' if ok else 'FAIL', n)
print(f'{len(checks) - len(fails)} PASS, {len(fails)} FAIL')
sys.exit(1 if fails else 0)
