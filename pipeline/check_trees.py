"""Step 3b (P1): tree quality checks -> results/tree_quality.json, results/tree_spot_check.md

1. Integrity: every node has start <= own_end <= end, children sit inside their parent, and the
   top-level nodes tile the document.
2. Navigability against gold spans (answerable questions): for each gold span, the smallest
   node that fully contains it. A good tree puts gold spans in small nodes, so tree search can
   read a fraction of the contract. Reported: share of spans inside a node covering <= 10% of
   the document, and the median share of the document such a node covers.
3. Spot check: top-level section titles of 10 sampled documents, for a human to compare against
   the contract's own table of contents. Verdicts live in results/tree_spot_check_verdicts.json.
"""

from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ontopi.config import load_config  # noqa: E402
from ontopi.io import load_questions  # noqa: E402


def integrity(tree: dict) -> list[str]:
    errs = []
    nodes = {n["node_id"]: n for n in tree["nodes"]}
    for n in tree["nodes"]:
        if not n["start"] <= n["own_end"] <= n["end"]:
            errs.append(f"{n['node_id']}: bad offsets")
        p = nodes.get(n["parent"]) if n["parent"] else None
        if p and not (p["start"] <= n["start"] and n["end"] <= p["end"]):
            errs.append(f"{n['node_id']}: outside parent {p['node_id']}")
    tops = [n for n in tree["nodes"] if n["parent"] is None]
    if tops and (tops[0]["start"] != 0 or tops[-1]["end"] != tree["n_chars"]):
        errs.append("top-level nodes do not cover the document")
    for a, b in zip(tops, tops[1:]):
        if a["end"] != b["start"]:
            errs.append(f"gap/overlap between {a['node_id']} and {b['node_id']}")
    return errs


def smallest_container(tree: dict, start: int, end: int) -> dict | None:
    best = None
    for n in tree["nodes"]:
        if n["start"] <= start and end <= n["end"]:
            if best is None or n["end"] - n["start"] < best["end"] - best["start"]:
                best = n
    return best


def main() -> None:
    cfg = load_config()
    trees_dir, out = cfg.p("trees"), cfg.p("results")
    trees = {p.stem: json.loads(p.read_text()) for p in sorted(trees_dir.glob("*.json"))}

    bad = {d: e for d, t in trees.items() if (e := integrity(t))}

    shares: dict[str, list[float]] = {"maud": [], "cuad": []}
    uncontained = 0
    for q in load_questions(cfg.p("questions")):
        if q.qtype != "answerable":
            continue
        for s in q.gold_spans:
            t = trees.get(s.doc_id)
            if t is None:
                continue
            node = smallest_container(t, s.start, s.end)
            if node is None:
                uncontained += 1
                continue
            shares[q.corpus].append((node["end"] - node["start"]) / t["n_chars"])

    def summary(v: list[float]) -> dict:
        return {"spans": len(v), "share_in_node_le_10pct": round(sum(x <= 0.10 for x in v) / len(v), 3),
                "median_node_share_of_doc": round(statistics.median(v), 4)} if v else {}

    report = {
        "documents": len(trees),
        "nodes_total": sum(len(t["nodes"]) for t in trees.values()),
        "nodes_median_per_doc": statistics.median(len(t["nodes"]) for t in trees.values()),
        "integrity_errors": bad,
        "gold_spans_crossing_top_level_nodes": uncontained,
        "navigability": {k: summary(v) for k, v in shares.items()},
    }
    (out / "tree_quality.json").write_text(json.dumps(report, indent=1))

    rng = random.Random(cfg["seed"])
    ids = sorted(trees)
    sample = []
    for corpus in ("maud", "cuad"):
        pool = [d for d in ids if d.startswith(corpus)]
        sample += rng.sample(pool, min(5, len(pool)))
    vpath = out / "tree_spot_check_verdicts.json"
    verdicts = json.loads(vpath.read_text()) if vpath.exists() else {}
    lines = ["# Tree spot check", "",
             "Top-level sections found per sampled document. Compare against the contract's own "
             "table of contents or headings; verdicts in `tree_spot_check_verdicts.json`.", ""]
    for d in sample:
        tops = [n for n in trees[d]["nodes"] if n["level"] == 1]
        lines += [f"## {d} ({len(trees[d]['nodes'])} nodes)", "",
                  " | ".join(n["title"] for n in tops) or "(no level-1 sections)", "",
                  f"Verdict: {verdicts.get(d, 'not reviewed')}", ""]
    ok = sum(str(verdicts.get(d, "")).startswith("correct") for d in sample)
    lines.append(f"Reviewed {sum(d in verdicts for d in sample)} of {len(sample)}: {ok} correct.")
    (out / "tree_spot_check.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(report, indent=1)[:1500])


if __name__ == "__main__":
    main()
