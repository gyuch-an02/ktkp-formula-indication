#!/usr/bin/env python3
"""Test of struct_bits.py (the numerator and the denominator of block C2): recount herb_bits.tsv.gz from the SMILES of
chem_structure.tsv and the herb -> compound links, and check what simple_features.herb_blocks divides: n_compounds of a (herb, bit)
cannot exceed the herb's number of mapped compounds (distinct compounds of herb_chem.tsv with a chem.tsv record and status
matched_formula_ok), and every bit of a herb with one mapped compound has n_compounds 1 (C2 = 1).
Needs RDKit (the chemistry interpreter):

    ../../.venv-chem/bin/python test_struct_bits.py [TABLES_DIR [MAPPING_DIR [HERB_BITS_FILE]]]    (exit code 1 on any failure; seconds)
"""
import csv
import gzip
import sys
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

HERE = Path(__file__).resolve().parent
tables = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / 'data' / 'ktkp_api' / 'tables'
mapping = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / 'results' / 'structure_mapping'
bits_file = Path(sys.argv[3]) if len(sys.argv) > 3 else HERE / 'results' / 'structure_bits' / 'herb_bits.tsv.gz'
RDLogger.DisableLog('rdApp.*')
read = lambda p: list(csv.DictReader(open(p, encoding='utf-8'), delimiter='\t'))
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

smiles = {r['chemCd']: r['connectivity_smiles'] for r in read(mapping / 'chem_structure.tsv') if r['status'] == 'matched_formula_ok'}
bits = {c: set(gen.GetFingerprint(Chem.MolFromSmiles(s)).GetOnBits()) for c, s in smiles.items()}
known = {r['chemCd'] for r in read(tables / 'chem.tsv')}
mapped = defaultdict(set)                                     # herb -> distinct mapped compounds
for r in read(tables / 'herb_chem.tsv'):
    if r['chemCd'] in known and r['chemCd'] in bits:
        mapped[r['medCd']].add(r['chemCd'])
want = {(m, b): n for m, cs in mapped.items() for b, n in Counter(b for c in cs for b in bits[c]).items()}
with gzip.open(bits_file, 'rt') as f:
    have = {(r['medCd'], int(r['bit'])): int(r['n_compounds']) for r in csv.DictReader(f, delimiter='\t')}
checks = [
    ('herb_bits equals a recount from the SMILES and the links', have == want),
    ('n_compounds of a (herb, bit) never exceeds the herb\'s mapped compounds', all(n <= len(mapped[m]) for (m, _), n in have.items())),
    ('a herb with one mapped compound has n_compounds 1 for every bit', all(n == 1 for (m, _), n in have.items() if len(mapped[m]) == 1)),
    ('per herb, the n_compounds over its bits add up to the on-bits of its mapped compounds',
     all(sum(n for (mm, _), n in have.items() if mm == m) == sum(len(bits[c]) for c in cs) for m, cs in list(mapped.items())[:300] if any(bits[c] for c in cs))),
]
import hashlib
import json
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
for folder, outs, code, inp in ((mapping, ['chem_structure.tsv', 'summary.tsv', 'spot_check.tsv'], 'map_pubchem.py', 'data/ktkp_api/MANIFEST.sha256'),
                                (bits_file.parent, [bits_file.name], 'struct_bits.py', 'experiments/ktkp_rules/results/structure_mapping/chem_structure.tsv')):
    st = json.load(open(folder / 'stamp.json'))                # N-CP-04: the stamp each build stage writes beside its outputs
    checks.append((f'{folder.name}/stamp.json: sha256 of each output, the code {code} loaded, {inp.rsplit("/", 1)[1]} among the inputs, the chemistry libraries',
                   sorted(st['outputs']) == sorted(outs) and all(sha(folder / f) == h for f, h in st['outputs'].items())
                   and f'experiments/ktkp_rules/{code}' in st['code'] and inp in st['inputs']
                   and st['libraries']['chem'] and any(x.startswith('rdkit==') for x in st['libraries']['chem'])))
for name, ok in checks:
    print('PASS' if ok else 'FAIL', name)
print(f'{len(have)} (herb, bit) rows, {len({m for m, _ in have})} herbs')
sys.exit(0 if all(ok for _, ok in checks) else 1)
