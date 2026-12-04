#!/usr/bin/env bash
# One command: rebuild tables from the raw KTKP XML, run survey + step 1 + step 2 (primary lineage split), then step 3.
# Usage: bash experiments/ktkp_rules/run.sh      (no network, no LLM; steps 1-2 ~6 min, step 3 ~1-2 h)
set -euo pipefail
cd "$(dirname "$0")"
PY=/data3/newhome/gyuch_an02/stemma-ranking/.venv/bin/python
$PY build_tables.py > results/build_tables.log
$PY analysis.py                                            # primary: lineage split (Jaccard >= 0.8)
cp ../../data/ktkp_api/tables/split.tsv ../../data/ktkp_api/tables/split_lineage.tsv ../../data/ktkp_api/tables/split_lineage09.tsv ../../data/ktkp_api/tables/split_lineage_size3rule.tsv ../../data/ktkp_api/tables/formula_lineage.tsv results/
bash step3_run.sh
