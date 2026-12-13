"""Step 4 (P2, WP2.1): learn the ontology from the trees of the induce split.

STUB until P2: one concept mapped to every top-level node, so the query stages have a valid
ontology to read.
P2 replaces this with candidate matching, LLM adjudication, clustering and naming.

ontology.json: {"concepts": [{"concept_id", "name", "aliases", "parent", "prevalence"}]}
index.json:    {"<doc_id>": {"<concept_id>": ["<node_id>", ...]}}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ontopi.config import load_config  # noqa: E402


def main() -> None:
    cfg = load_config()
    trees, onto = cfg.p("trees"), cfg.p("ontology")
    concepts = [{"concept_id": "c0000", "name": "Agreement", "aliases": [], "parent": None,
                 "prevalence": 1.0}]
    index = {}
    for p in sorted(trees.glob("*.json")):
        tree = json.loads(p.read_text())
        index[p.stem] = {"c0000": [n["node_id"] for n in tree["nodes"] if n["parent"] is None]}
    (onto / "ontology.json").write_text(json.dumps({"concepts": concepts}, indent=1))
    (onto / "index.json").write_text(json.dumps(index, indent=1))
    print(f"induce_ontology [stub]: {len(concepts)} concept, {len(index)} documents indexed")


if __name__ == "__main__":
    main()
