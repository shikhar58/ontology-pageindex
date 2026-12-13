"""Step 3 (P1, WP1.1): build one PageIndex tree per document.

STUB for P0: writes a one-node tree per document in the schema later stages read, and makes one
gateway call per document so the cost log is exercised. P1 replaces this with open-source
PageIndex in markdown mode (`run_pageindex.py --md_path`), cached here unchanged.

Tree schema: {"doc_id", "nodes": [{"node_id", "title", "summary", "start", "end", "children"}]}
where start/end are character offsets into data/docs/<doc_id>.txt.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ontopi.config import load_config  # noqa: E402
from ontopi.llm import LLMGateway  # noqa: E402


def main() -> None:
    cfg = load_config()
    docs, trees = cfg.p("docs"), cfg.p("trees")
    llm = LLMGateway(cfg)
    manifest = json.loads((docs / "manifest.json").read_text())
    for m in manifest:
        text = (docs / f"{m['doc_id']}.txt").read_text(encoding="utf-8")
        summary = llm.complete(f"Summarise this contract in one sentence:\n\n{text[:4000]}",
                               stage="build_trees", max_tokens=100).text
        tree = {"doc_id": m["doc_id"], "nodes": [{"node_id": "0000", "title": m["source"],
                                                  "summary": summary, "start": 0, "end": len(text),
                                                  "children": []}]}
        (trees / f"{m['doc_id']}.json").write_text(json.dumps(tree, indent=1), encoding="utf-8")
    print(f"build_trees [stub]: {len(manifest)} trees -> {trees}")


if __name__ == "__main__":
    main()
