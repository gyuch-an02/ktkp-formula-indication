#!/usr/bin/env python3
"""Tracked sha256 manifest of the raw inputs of the study (data/ktkp_api/MANIFEST.sha256; the raw files themselves are not in git).

Groups: ktkp = the files build_tables.py reads (list_pre/p*.xml, pre/P*.xml, mat/M*.xml, chem/*.xml, dis/D*.xml, list_dis/*.xml,
discd_api.txt; downloaded by experiments/ktkp_api/collect.py), pubchem = the PubChem cache map_pubchem.py build reads
(pubchem/name/*.json, pubchem/prop/*.json; filled by map_pubchem.py fetch), gbif = the GBIF cache map_gbif.py build reads
(gbif/family/*.json; filled by map_gbif.py fetch). build_tables.py checks the ktkp group, map_pubchem.py build the pubchem group
and map_gbif.py build the gbif group before reading anything; a missing, extra or changed file stops the run.

    python raw_manifest.py check [ktkp|pubchem|gbif]   exit 1 listing the first differences (default: every group)
    python raw_manifest.py write                  rewrite the manifest from the files on disk (after a new download only; review the diff)
"""
import hashlib
import sys
from fnmatch import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / 'data' / 'ktkp_api'
GROUPS = {'ktkp': ('list_pre/p*.xml', 'pre/P*.xml', 'mat/M*.xml', 'chem/*.xml', 'dis/D*.xml', 'list_dis/*.xml', 'discd_api.txt'),
          'pubchem': ('pubchem/name/*.json', 'pubchem/prop/*.json'),
          'gbif': ('gbif/family/*.json',)}
HEADER = ('# sha256 of every raw input file (sha256sum format, paths relative to data/ktkp_api; 2026-11-23).\n'
          '# ktkp group: files written 2026-11-19 .. 2026-11-21 by experiments/ktkp_api/collect.py (latest commit 2a263494; the first files\n'
          '# were written by earlier versions of it, see git log). pubchem group: cache of experiments/ktkp_rules/map_pubchem.py fetch.\n'
          '# gbif group (2026-11-24): cache of experiments/ktkp_rules/map_gbif.py fetch.\n'
          '# Check: python experiments/ktkp_rules/raw_manifest.py check\n')


def files(root, group):
    return sorted({str(p.relative_to(root)) for pat in GROUPS[group] for p in Path(root).glob(pat)})


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_manifest(manifest):
    return {rel: h for h, rel in (l.split('  ', 1) for l in Path(manifest).read_text(encoding='utf-8').splitlines() if l and not l.startswith('#'))}


def check(group, root=ROOT, manifest=None):
    """Stops (SystemExit) when a file of the group is missing from the disk, extra on the disk, or differs from the manifest."""
    manifest = Path(manifest or Path(root) / 'MANIFEST.sha256')
    if not manifest.exists():
        raise SystemExit(f'raw manifest {manifest} missing')
    want = {r: h for r, h in read_manifest(manifest).items() if any(fnmatch(r, pat) for pat in GROUPS[group])}
    have = files(root, group)
    problems = [f'missing on disk: {r}' for r in sorted(set(want) - set(have))] + [f'not in the manifest: {r}' for r in sorted(set(have) - set(want))]
    problems += [f'changed: {r}' for r in sorted(set(have) & set(want)) if sha256(Path(root) / r) != want[r]]
    if problems:
        raise SystemExit(f'raw inputs ({group}) differ from {manifest}: {len(problems)} problems, first: ' + '; '.join(problems[:5]))
    print(f'raw manifest ok ({group}: {len(have)} files)', flush=True)


def write(root=ROOT, manifest=None):
    manifest = Path(manifest or Path(root) / 'MANIFEST.sha256')
    lines = [f'{sha256(Path(root) / r)}  {r}' for g in GROUPS for r in files(root, g)]
    manifest.write_text(HEADER + '\n'.join(lines) + '\n', encoding='utf-8')
    print(f'wrote {manifest}: {len(lines)} files')


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'check'
    if cmd == 'write':
        write()
    elif cmd == 'check':
        for g in (sys.argv[2:] or GROUPS):
            check(g)
    else:
        raise SystemExit(__doc__)
