#!/usr/bin/env python3
"""Herb x fingerprint-bit table of the structure source S (PROTOCOL.md, 2026-11-22 night, "구조 기반 화합물 정보원 설계").

Each KTKP compound record with status matched_formula_ok in results/structure_mapping/chem_structure.tsv gets the RDKit Morgan
fingerprint of its connectivity SMILES (radius 2, 2048 bits, generator defaults). A herb's items are the union of the bits of its
mapped compounds (herb_chem.tsv, the union of both KTKP link directions, links to compounds with a chem.tsv record, distinct compounds, as in chem_features.herb_level);
n_compounds = number of the herb's mapped compounds with the bit set. Herbs without a mapped compound have no row.

Output: results/structure_bits/herb_bits.tsv.gz (medCd, bit, n_compounds; sorted; gzip mtime 0) and stamp.json beside it (provenance.stamp_build:
code hashes, inputs, libraries, sha256 of the output).
Run with the RDKit interpreter (a few seconds, non-interactive):
    ../../.venv-chem/bin/python struct_bits.py [--tables DIR] [--mapping DIR] [--out FILE]
  --tables  DIR with chem.tsv and herb_chem.tsv (default data/ktkp_api/tables)
  --mapping DIR with chem_structure.tsv (default results/structure_mapping; written by map_pubchem.py build)
  --out     the herb_bits file (default results/structure_bits/herb_bits.tsv.gz)
"""
import argparse
import csv
import gzip
import io
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description='Herb x fingerprint-bit table of the structure source S.')
ap.add_argument('--tables', default=str(HERE.parents[1] / 'data' / 'ktkp_api' / 'tables'))
ap.add_argument('--mapping', default=str(HERE / 'results' / 'structure_mapping'))
ap.add_argument('--out', default=str(HERE / 'results' / 'structure_bits' / 'herb_bits.tsv.gz'))
args = ap.parse_args()
TAB, OUT = Path(args.tables), Path(args.out)
RADIUS, NBITS = 2, 2048

RDLogger.DisableLog('rdApp.*')
read = lambda p: list(csv.DictReader(open(p, encoding='utf-8'), delimiter='\t'))
gen = rdFingerprintGenerator.GetMorganGenerator(radius=RADIUS, fpSize=NBITS)
bits, failed = {}, []
for r in read(Path(args.mapping) / 'chem_structure.tsv'):
    if r['status'] != 'matched_formula_ok':
        continue
    mol = Chem.MolFromSmiles(r['connectivity_smiles'])
    if mol is None:
        failed.append(r['chemCd'])
        continue
    bits[r['chemCd']] = list(gen.GetFingerprint(mol).GetOnBits())
known = {r['chemCd'] for r in read(TAB / 'chem.tsv')}
comp = defaultdict(set)
for r in read(TAB / 'herb_chem.tsv'):
    if r['chemCd'] in known:
        comp[r['medCd']].add(r['chemCd'])
buf = io.StringIO()
buf.write('medCd\tbit\tn_compounds\n')
nherb = 0
for m in sorted(comp):
    cnt = Counter(b for c in comp[m] if c in bits for b in bits[c])
    nherb += bool(cnt)
    for b in sorted(cnt):
        buf.write(f'{m}\t{b}\t{cnt[b]}\n')
OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, 'wb') as f, gzip.GzipFile(fileobj=f, mode='wb', mtime=0, filename='') as g:
    g.write(buf.getvalue().encode())
print(f'{len(bits)} compounds with a fingerprint, {len(failed)} SMILES not parsed {failed[:10]}; '
      f'{nherb} of {len(comp)} herbs with compounds have >= 1 bit; wrote {OUT}')
import provenance                                    # the stamp of this build (N-CP-04): code hashes, the tables and mapping it read, libraries, output hash
provenance.stamp_build(OUT.parent, [TAB / 'chem.tsv', TAB / 'herb_chem.tsv', TAB / 'stamp.json', Path(args.mapping) / 'chem_structure.tsv',
                                    Path(args.mapping) / 'stamp.json'], [OUT.name])
