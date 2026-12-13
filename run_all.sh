#!/usr/bin/env bash
# Steps 1-8 end to end.
#   ./run_all.sh                 full run on the configured documents
#   LIMIT=1 SPLIT=all ./run_all.sh   smoke run: 1 MAUD + 1 CUAD document (what CI runs)
# Stages marked [stub] in their output are placeholders until their phase (P1-P3) lands.
set -euo pipefail
cd "$(dirname "$0")"

LIMIT_ARG=${LIMIT:+--limit $LIMIT}
SPLIT=${SPLIT:-test}

[ -f data/raw/cuad/CUADv1.json ] && [ -d data/raw/maud/data ] || ./data/download.sh

rm -rf runs data/md data/trees data/ontology   # derived outputs, rebuilt below
python3 pipeline/select_docs.py $LIMIT_ARG     # 1  select documents, assign splits
python3 pipeline/build_questions.py            # 1b answerable / unanswerable / cross-doc sets
python3 pipeline/to_markdown.py                # 2  heading normaliser            (P1)
python3 pipeline/build_trees.py                # 3  PageIndex trees               (P1)
python3 pipeline/check_trees.py                # 3b tree integrity, navigability, spot check
python3 pipeline/induce_ontology.py            # 4  ontology + concept index      (P2)
python3 pipeline/retrieve.py                   # 6  ontology-guided retrieval     (P3)
python3 pipeline/baselines.py                  # 7  baselines                     (P4)
python3 pipeline/evaluate.py --split "$SPLIT"  # 8  metrics -> results/
