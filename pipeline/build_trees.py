"""Step 3 (P1, WP1.1): build one PageIndex tree per document.

Structure comes from open-source PageIndex's markdown mode (pageindex.page_index_md): it turns
`#` heading levels into a nested tree. Two things are added here:
  * character offsets into data/docs/<doc_id>.txt for every node, so retrieval can be scored
    against gold spans: `start`, `own_end` (end of the node's own text, before any child) and
    `end` (end of the whole subtree);
  * node summaries, generated the way PageIndex does it (short nodes keep their own text;
    longer ones get an LLM summary) but through our LLM gateway, so cost is logged and cached.
    With the offline `mock` provider, summaries fall back to the node's first 60 words.

Output data/trees/<doc_id>.json:
  {"doc_id", "n_chars", "structure": [nested nodes with "nodes" children],
   "nodes": [flat list in document order]}
  node = {"node_id", "title", "level", "parent", "start", "own_end", "end", "summary"}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pageindex.page_index_md import (  # noqa: E402
    build_tree_from_nodes, extract_node_text_content, extract_nodes_from_markdown)

from ontopi.config import load_config  # noqa: E402
from ontopi.llm import LLMGateway  # noqa: E402

SUMMARY_TOKEN_THRESHOLD = 200   # PageIndex default: shorter nodes are their own summary
SUMMARY_PROMPT = (
    "You are indexing a legal contract for navigation. Summarise what this section covers in "
    "one or two sentences, naming the obligations, rights or definitions it contains. "
    "Do not quote it.\n\nSection title: {title}\n\nSection text:\n{text}")


def _tokens(text: str) -> int:
    return len(text) // 4


def _flatten(structure: list[dict], parent: str | None, out: list[dict]) -> None:
    for n in structure:
        out.append({"node": n, "parent": parent})
        _flatten(n.get("nodes", []), n["node_id"], out)


def build_tree(doc_id: str, text: str, md: str, offsets: list[int], llm: LLMGateway) -> dict:
    node_list, md_lines = extract_nodes_from_markdown(md)
    with_text = extract_node_text_content(node_list, md_lines)
    structure = build_tree_from_nodes(with_text)

    flat: list[dict] = []
    _flatten(structure, None, flat)
    levels = {n["line_num"]: n["level"] for n in with_text}
    starts = [offsets[f["node"]["line_num"] - 1] for f in flat]
    nodes = []
    for i, f in enumerate(flat):
        n = f["node"]
        level = levels[n["line_num"]]
        own_end = starts[i + 1] if i + 1 < len(flat) else len(text)
        end = next((starts[j] for j in range(i + 1, len(flat))
                    if levels[flat[j]["node"]["line_num"]] <= level), len(text))
        own_text = text[starts[i]:own_end]
        if _tokens(own_text) < SUMMARY_TOKEN_THRESHOLD:
            summary = " ".join(own_text.split())
        elif llm.provider == "mock":
            summary = " ".join(own_text.split()[:60]) + " ..."
        else:
            summary = llm.complete(SUMMARY_PROMPT.format(title=n["title"], text=own_text[:12000]),
                                   stage="build_trees", max_tokens=150).text.strip()
        rec = {"node_id": n["node_id"], "title": n["title"], "level": level, "parent": f["parent"],
               "start": starts[i], "own_end": own_end, "end": end, "summary": summary}
        nodes.append(rec)
        n.update({k: rec[k] for k in ("start", "own_end", "end", "summary")})
        n.pop("text", None)
        n.pop("line_num", None)
    return {"doc_id": doc_id, "n_chars": len(text), "structure": structure, "nodes": nodes}


def main() -> None:
    cfg = load_config()
    docs, md_dir, trees = cfg.p("docs"), cfg.p("md"), cfg.p("trees")
    llm = LLMGateway(cfg)
    manifest = json.loads((docs / "manifest.json").read_text())
    total = 0
    for m in manifest:
        doc_id = m["doc_id"]
        text = (docs / f"{doc_id}.txt").read_text(encoding="utf-8")
        md = (md_dir / f"{doc_id}.md").read_text(encoding="utf-8")
        offsets = json.loads((md_dir / f"{doc_id}.offsets.json").read_text())
        tree = build_tree(doc_id, text, md, offsets, llm)
        total += len(tree["nodes"])
        (trees / f"{doc_id}.json").write_text(json.dumps(tree, indent=1), encoding="utf-8")
    print(f"build_trees: {len(manifest)} trees, {total} nodes -> {trees} (summaries: {llm.provider})")


if __name__ == "__main__":
    main()
