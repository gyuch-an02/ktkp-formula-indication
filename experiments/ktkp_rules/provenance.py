#!/usr/bin/env python3
"""Provenance stamp of the pipeline (decision D28; audit findings C01, P05, P07).

One JSON object per process that says what produced an output:
  git_commit    git rev-parse HEAD; recorded, never compared (the code hashes say which code ran)
  git_clean     the code and spec paths (CODE) have no change and no untracked file; a main run refuses a dirty tree, a smoke
                run (smoke=True) may run dirty; outputs of a dirty tree are not reused by a clean one and a stage that reads
                them stops unless it is told to allow them
  code          {repository-relative path: sha256} of every repository file the process loaded: the modules in sys.modules
                whose files lie in the repository (not in a venv), and the driver script (KTKP_DRIVER) when run_all.sh runs it
  inputs        sha256 of each input file; a directory: the digest of its files (sorted relative path + sha256)
  libraries     installed distributions (name==version, as pip freeze lists them) of the main and the chemistry venv; the venv
                paths are not recorded in the compared part (info has them), so a checkout at another path reproduces (V05)
  python, threads
  env_vars      the environment variables the modules read (ENV_RECORDED) with their value, None when unset
  design_sha256 sha256 of DESIGN.md; recorded for the reader, never compared (no process reads the text)
  info          host and CPU model; informational, never compared

Rule (D28): an upstream output is reused or accepted only if (i) all outputs a stage reads carry identical stamps (diff: apart
from info, git_commit and design_sha256) and (ii) what they recorded equals what the current files and environment give (stale:
each recorded code and input hash against the file now, libraries, python, threads, environment variables). A commit that
changes none of the files a process loaded therefore does not invalidate its outputs; an edit to a loaded file does.

A result json also lists the sha256 of the data files it describes (`files`: file_hashes, files_changed, require_files; V06).
Use: stamp = provenance.current(threads); a process seals it once its imports are done (seal: the loaded modules grow while
step3_models loads) and writes it into an output (key `stamp`, or write(dir / 'stamp.json', stamp)); it reuses an existing
output only if same(read(path), stamp); a stage that reads outputs of other runs calls require_accepted({name: stamp}, ...).
The environment variables that change a fit (ENV_UNSET) must be unset: check_env() raises, current() and simple_run.load() call it.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

KR = Path(__file__).resolve().parent
ROOT = KR.parents[1]                                            # the repository
CODE = (':(glob)experiments/ktkp_rules/*.py', ':(glob)experiments/ktkp_rules/*.sh', 'experiments/ktkp_rules/DESIGN.md',
        'experiments/ktkp_rules/INTERFACE.md')                  # pathspecs a main run needs committed


def results_root(env=None):
    """Where the study writes its outputs: KR/results, or the folder KTKP_RESULTS names (run_all.sh exports its RES, so a smoke run
    can write outside the repository; a relative path is taken from the current folder). Outputs only: the inputs under results/
    (structure_mapping, structure_bits, taxonomy_mapping) are read from the repository, and the stamp does not record the root."""
    value = (os.environ if env is None else env).get('KTKP_RESULTS')
    return Path(value).resolve() if value else KR / 'results'


RESULTS = results_root()
MODEL_INPUTS = ('data/ktkp_api/tables', 'data/ktkp_api/mat', 'experiments/ktkp_rules/results/structure_mapping/chem_structure.tsv',
                'experiments/ktkp_rules/results/structure_mapping/stamp.json', 'experiments/ktkp_rules/results/structure_bits/herb_bits.tsv.gz',
                'experiments/ktkp_rules/results/structure_bits/stamp.json', 'experiments/ktkp_rules/results/taxonomy_mapping/family_taxonomy.tsv',
                'experiments/ktkp_rules/results/taxonomy_mapping/stamp.json')   # read by the model stage (simple_run); the stamp.json of the
                                                                            # build stages are inputs too (tables/stamp.json is inside the folder)
BUILDS = ('data/ktkp_api/tables', 'experiments/ktkp_rules/results/structure_mapping', 'experiments/ktkp_rules/results/structure_bits',
          'experiments/ktkp_rules/results/taxonomy_mapping')    # folders that build_tables.py, map_pubchem.py build, struct_bits.py and map_gbif.py build stamp


def venvs(env=None):
    """The two virtual environments whose installed libraries a stamp records (V05). main: KTKP_VENV_MAIN, else the interpreter that
    runs the process (sys.prefix); chem: KTKP_VENV_CHEM, else .venv-chem beside the repository's data folder. run_all.sh exports
    both (the venvs of its PY and CHEM), so a stage run by the chemistry interpreter records the same two lists as the others and a
    checkout at another path reproduces the stamp: only the library lists enter it, never a venv path (the paths go to info)."""
    env = os.environ if env is None else env
    return dict(main=Path(env.get('KTKP_VENV_MAIN') or sys.prefix), chem=Path(env.get('KTKP_VENV_CHEM') or ROOT / '.venv-chem'))


VENVS = venvs()
# modules read these and change the fits: they must be unset (check_env); KTKP_SPLIT may only be 'lineage'
ENV_UNSET = ('OUTER_CV_NNEG', 'OUTER_CV_MINSUP', 'OUTER_CV_FITFRAC', 'OUTER_CV_CANDFRAC', 'OUTER_CV_SMOKE', 'OUTER_CV_OUT',
             'OUTER_CV_ARMS', 'TASK2_NNEG', 'TASK2_MINSUP', 'TASK2_KNN', 'TASK2_FITFRAC', 'TASK2_CANDFRAC', 'TASK2_SMOKE',
             'TASK2_OUT', 'TASK2_ARMS', 'KTKP_TABLES', 'KTKP_KNN', 'KTKP_MIN_VOCAB', 'KTKP_STRUCT', 'KTKP_SPLIT_SALT',
             'KTKP_MONO_SOURCE', 'STEP3_README')
# set by the driver and recorded: threads and devices (STEP3_THREADS is what step3_models reads; the others cap its libraries)
ENV_RECORDED = ENV_UNSET + ('KTKP_SPLIT', 'STEP3_THREADS', 'STEP3_DEVICE', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                            'MKL_NUM_THREADS', 'OMP_WAIT_POLICY', 'CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER')


def check_env():
    """Raise if an environment variable that changes the fits is set (P07)."""
    bad = {k: os.environ[k] for k in ENV_UNSET if k in os.environ}
    if os.environ.get('KTKP_SPLIT', 'lineage') != 'lineage':
        bad['KTKP_SPLIT'] = os.environ['KTKP_SPLIT']
    if bad:
        raise RuntimeError(f'environment variables that change the fits are set: {bad}; unset them')


def sha256(path):
    """sha256 of a file; of a directory: of its files' relative paths and sha256 (sorted, recursive)."""
    path = Path(path)
    if path.is_dir():
        lines = [f'{p.relative_to(path)}\t{sha256(p)}\n' for p in sorted(path.rglob('*')) if p.is_file()]
        return hashlib.sha256(''.join(lines).encode()).hexdigest()
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def git(root, *args):
    return subprocess.run(['git', '--no-optional-locks', '-C', str(root), *args], capture_output=True, text=True, check=True).stdout


def libraries(venv):
    """name==version of the distributions installed in a venv (its dist-info folders); None when the venv is absent."""
    found = sorted(Path(venv).glob('lib/python*/site-packages/*.dist-info'))
    return [p.name[:-len('.dist-info')].replace('-', '==', 1) for p in found] or None


def code_files(root=ROOT):
    """Repository-relative paths of the files this process loaded from the repository: the modules in sys.modules whose files
    lie under root (not in a venv), and the driver script when run_all.sh runs the process (KTKP_DRIVER, relative to the
    repository). Raises when KTKP_DRIVER names a file that does not exist."""
    root = Path(root).resolve()
    found = set()
    for m in list(sys.modules.values()):
        f = getattr(m, '__file__', None)
        if not f or not Path(f).suffix == '.py':
            continue
        p = Path(f).resolve()
        if root in p.parents and p.is_file() and not any(x.startswith('.venv') or x == 'site-packages' for x in p.relative_to(root).parts):
            found.add(p.relative_to(root).as_posix())
    driver = os.environ.get('KTKP_DRIVER')
    if driver:
        if not (root / driver).is_file():
            raise RuntimeError(f'KTKP_DRIVER={driver}: no such file under {root}')
        found.add(driver)
    return sorted(found)


def environment(threads=None, venvs=VENVS):
    """The part of a stamp that describes the machine: libraries, python, threads, environment variables."""
    return dict(libraries={k: libraries(v) for k, v in venvs.items()}, python=platform.python_version(), threads=threads,
                env_vars={k: os.environ.get(k, 'lineage' if k == 'KTKP_SPLIT' else None) for k in ENV_RECORDED})
                # KTKP_SPLIT unset means 'lineage' (check_env allows nothing else): simple_run.load sets it, so a process that stamps itself
                # after its first Split (the report, SHAP) must record what a process that stamped itself before it (the fits) records


def dirty(root=ROOT):
    """git status of the code and spec paths (CODE): changed or untracked files; '' when the tree is clean."""
    return git(root, 'status', '--short', '--', *CODE).rstrip()


def current(threads=None, inputs=MODEL_INPUTS, smoke=False, root=ROOT, design='experiments/ktkp_rules/DESIGN.md', venvs=VENVS,
            code=None):
    """The stamp of this process. inputs: paths relative to root. code: repository-relative paths to hash (default: code_files,
    the files loaded so far; seal() again once the imports are done). Raises when the tree is dirty and not smoke, or when an
    unexpected environment variable is set."""
    check_env()
    root = Path(root)
    clean = not dirty(root)
    if not clean and not smoke:
        raise RuntimeError('the code or spec has uncommitted changes (a main run needs a clean tree; --smoke allows it):\n' + dirty(root))
    return dict(git_commit=git(root, 'rev-parse', 'HEAD').strip(), git_clean=clean, code=code_hashes(root, code),
                inputs={p: sha256(root / p) for p in inputs}, **environment(threads, venvs), design_sha256=sha256(root / design),
                info=dict(host=platform.node(), cpu=next((x.split(':', 1)[1].strip() for x in open('/proc/cpuinfo')
                                                          if x.startswith('model name')), ''), venvs={k: str(v) for k, v in venvs.items()}))


def code_hashes(root=ROOT, files=None):
    """{path: sha256} of the given repository-relative files (default: code_files)."""
    root = Path(root)
    return {f: sha256(root / f) for f in (code_files(root) if files is None else files)}


def seal(stamp, root=ROOT):
    """The stamp with `code` taken again from the modules loaded now: a process calls it once its imports are done (step3_models
    is imported when the first Split is built, after the stamp is made) and before it writes any output."""
    return dict(stamp, code=code_hashes(root))


def write(path, stamp):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stamp, indent=1, sort_keys=True))


def read(path):
    """The stamp of an output: the `stamp` key of a result json or the whole of a stamp.json; None when the file is absent."""
    path = Path(path)
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    return d.get('stamp', d) if isinstance(d, dict) else None


def file_hashes(base, paths):
    """{path relative to base (posix): sha256} of the data files a result json describes (V06). The json is written last: it marks
    them done and records what they held, under the key `files` beside `stamp`."""
    return {Path(os.path.relpath(p, base)).as_posix(): sha256(p) for p in paths}


def files_changed(path):
    """Files that the result json at `path` lists under `files` (paths relative to its folder) that are gone or have another sha256
    now; ['no file hashes recorded'] when it lists none (an output of the earlier format or one whose json was edited)."""
    path = Path(path)
    files = json.loads(path.read_text()).get('files')
    if not files:
        return ['no file hashes recorded']
    return sorted(f for f, h in files.items() if not (path.parent / f).is_file() or sha256(path.parent / f) != h)


def require_files(path, what):
    """Stop (raise) when a data file a result json describes was replaced or removed after the json was written (V06)."""
    bad = files_changed(path)
    if bad:
        raise RuntimeError(f'{what}: {path} records the sha256 of its data files and {bad[:3]} no longer match (replaced or removed after the run)')


def stamp_build(folder, inputs, outputs=None, root=ROOT):
    """Write folder/stamp.json for a build stage (N-CP-04, D28): build_tables.py, map_pubchem.py build, struct_bits.py. The stamp of
    `current` without what changes with every commit, host or design edit (IGNORED), so the file is a function of the code the stage
    loaded, its inputs (paths as given: absolute ones inside the repository are recorded relative to it), the libraries and the
    environment, plus `outputs`: {file relative to folder: sha256} of the files the stage wrote (default: every file of the folder
    but stamp.json). The model stage hashes this file as an input (MODEL_INPUTS), so the code that built the tables enters every
    fit's stamp. Call it once the outputs are written. A dirty tree is recorded (git_clean false), not refused: the driver's own
    check does that."""
    folder, root = Path(folder), Path(root)
    rel = lambda p: str(os.path.relpath(p, root)) if os.path.abspath(p).startswith(str(root.resolve()) + os.sep) else str(p)
    stamp = {k: v for k, v in current(None, inputs=[rel(os.path.abspath(p)) if Path(p).is_absolute() else p for p in inputs], smoke=True,
                                      root=root).items() if k not in IGNORED}
    files = [folder / f for f in outputs] if outputs is not None else [p for p in sorted(folder.rglob('*')) if p.is_file() and p.name != 'stamp.json']
    stamp['outputs'] = {p.relative_to(folder).as_posix(): sha256(p) for p in files}
    write(folder / 'stamp.json', stamp)
    return stamp


def build_problems(folder):
    """What a build stage's stamp.json says that the folder no longer gives: ['no stamp.json'] when it is absent, else the output
    files it lists that are gone or have another sha256 now."""
    folder = Path(folder)
    stamp = read(folder / 'stamp.json')
    if not stamp or 'outputs' not in stamp:
        return ['no stamp.json']
    return [f'{f} (changed or gone)' for f, h in stamp['outputs'].items() if not (folder / f).is_file() or sha256(folder / f) != h]


def require_builds(root=ROOT, builds=BUILDS):
    """Stop (raise) unless every build folder has its stamp.json and holds exactly the outputs it lists (N-CP-04)."""
    bad = {b: build_problems(Path(root) / b) for b in builds}
    bad = {b: p for b, p in bad.items() if p}
    if bad:
        raise RuntimeError(f'the build stages left no valid stamp (run build_tables.py, map_pubchem.py build, struct_bits.py, map_gbif.py build): {bad}')


IGNORED = ('info', 'git_commit', 'design_sha256')          # recorded, never compared


def diff(a, b):
    """(i) Keys in which two stamps differ (IGNORED aside); `code` differs when the loaded files or any hash differ; every key
    when one of the stamps is missing."""
    if not a or not b:
        return ['missing stamp']
    return sorted(k for k in {*a, *b} - set(IGNORED) if a.get(k) != b.get(k))


def changed(recorded, root=ROOT):
    """Paths of a recorded {path: sha256} whose file is gone or has another sha256 now."""
    root = Path(root)
    return sorted(p for p, h in (recorded or {}).items() if not (root / p).exists() or sha256(root / p) != h)


def same(found, now, root=ROOT):
    """May a process whose stamp is `now` reuse an output that carries the stamp `found`? Every key but `code` equals, and every
    file `found` recorded under `code` still has its recorded sha256 (the loaded files of `now` are not compared: they are
    incomplete before the process has imported everything). A stamp without code hashes (the earlier format) is not accepted."""
    return (not [k for k in diff(found, now) if k != 'code'] and bool(found.get('code')) and not changed(found['code'], root))


def stale(stamp, threads=None, root=ROOT, venvs=VENVS):
    """(ii) What a recorded stamp says that the current files and environment no longer give: the recorded code and input
    paths with another sha256 now (or none recorded), and libraries, python, threads, env_vars. [] when nothing differs."""
    bad = [f'code {p}' for p in changed(stamp.get('code'), root)] + [f'inputs {p}' for p in changed(stamp.get('inputs'), root)]
    now = environment(threads, venvs)
    return (bad if stamp.get('code') else ['code (none recorded)', *bad]) + [k for k in now if stamp.get(k) != now[k]]


def require_accepted(stamps, what, threads=None, root=ROOT, venvs=VENVS, allow_dirty=False):
    """The rule of D28 for a stage that reads outputs of other runs: stamps = {name: stamp} of every output it reads. Stops
    (raises) unless (i) none is missing and all are identical (diff), (ii) the common stamp is not stale (stale), and
    (iii) it was made on a clean tree, unless allow_dirty (smoke runs). Returns the common stamp."""
    missing = [n for n, s in stamps.items() if not s]
    if missing or not stamps:
        raise RuntimeError(f'{what}: no provenance stamp in {missing[:3] or "any output"}')
    groups = {}                                           # one entry per distinct compared stamp (there are thousands of outputs)
    for n, s in stamps.items():
        groups.setdefault(json.dumps({k: v for k, v in s.items() if k not in IGNORED}, sort_keys=True), (n, s))
    (first, ref), *others = groups.values()
    if others:
        n, s = others[0]
        files = sorted(p for p in {*s.get('code', {}), *ref.get('code', {})} if s.get('code', {}).get(p) != ref.get('code', {}).get(p))
        raise RuntimeError(f'{what}: the stamps of {n} and {first} differ in {diff(s, ref)}' + (f' (files: {files[:5]})' if files else ''))
    bad = stale(ref, threads, root, venvs)
    if bad:
        raise RuntimeError(f'{what}: the stamp of {first} no longer matches the current files and environment: {bad[:6]}')
    if not ref.get('git_clean') and not allow_dirty:
        raise RuntimeError(f'{what}: the outputs were made on a dirty tree (a smoke run); they are not accepted as results')
    return ref


def require_process(own, common, what, root=ROOT, allow_dirty=False):
    """The rule of D28 along the chain (N-CP-03): the process stamp `own` of a stage that read the run's outputs (the report, SHAP, the
    summary: made with inputs=() and its own loaded code files) against the common stamp of the fits. Stops (raise) unless it exists,
    equals the common stamp in every compared key but `code` and `inputs` (git_clean, libraries, python, threads, env_vars), every
    code file it recorded still has its recorded sha256 (an edit to simple_report.py after the report ran is found by the stages
    that follow), and it was made on a clean tree (unless allow_dirty, smoke runs)."""
    if not own or not own.get('code'):
        raise RuntimeError(f'{what}: no process stamp with code hashes')
    keys = [k for k in diff(own, common) if k not in ('code', 'inputs')]
    if keys:
        raise RuntimeError(f'{what}: its process stamp differs from the fits\' in {keys}')
    bad = changed(own['code'], root)
    if bad:
        raise RuntimeError(f'{what}: a code file it loaded has changed since it ran: {bad[:5]}')
    if not own.get('git_clean') and not allow_dirty:
        raise RuntimeError(f'{what}: it ran on a dirty tree (a smoke run); not accepted as a result')
    return own


def require_same(found, expected, what, root=ROOT):
    """Stop (raise) unless `found` may be used under the stamp `expected` (same: equal but for `code`, whose recorded files must
    be unchanged)."""
    if not same(found, expected, root):
        raise RuntimeError(f'{what}: provenance stamp differs from the expected one in {[k for k in diff(found, expected) if k != "code"]}'
                           f' or its recorded code files changed: {changed((found or {}).get("code"), root)[:5]}')
