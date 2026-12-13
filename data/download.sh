#!/usr/bin/env bash
# Fetch the public datasets into data/raw/. Both are CC BY 4.0 (The Atticus Project).
#   CUAD: https://github.com/TheAtticusProject/cuad  (510 contracts, 41 clause categories)
#   MAUD: https://github.com/TheAtticusProject/maud  (152 merger agreements, 92 deal-point questions)
# Optional: LegalBench-RAG (https://github.com/zeroentropy-cc/legalbenchrag) is distributed via
# Dropbox; if you download it, unpack it to data/raw/legalbenchrag/ (corpus/ and benchmarks/).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p raw
cd raw

fetch() {  # fetch <repo> <dir>
  if [ ! -d "$2/.git" ]; then
    git clone --depth 1 "https://github.com/$1.git" "$2"
  fi
}

fetch TheAtticusProject/cuad cuad_repo
fetch TheAtticusProject/maud maud_repo

mkdir -p cuad maud
[ -f cuad/CUADv1.json ] || unzip -o -q cuad_repo/data.zip -d cuad
[ -d maud/data ] || unzip -o -q maud_repo/data.zip -d maud
cp cuad_repo/category_descriptions.csv cuad/ 2>/dev/null || true

echo "CUAD contracts: $(python3 -c 'import json;print(len(json.load(open("cuad/CUADv1.json"))["data"]))')"
echo "MAUD contracts: $(ls maud/data/contracts | wc -l)"
