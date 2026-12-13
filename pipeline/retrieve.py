"""Step 6 (P3): ontology-guided retrieval with abstention -> runs/ontology_pageindex.jsonl

STUB for P0: maps every question to the single stub concept, cites the matching root node and
asks the gateway once, so the run schema, logging and evaluation are exercised end to end.
P3 replaces this with the concept mapper, index jump with tree-search fallback, verifier, and the
absence posterior P(c in d | not found) = (1 - r_c) pi_c / ((1 - r_c) pi_c + 1 - pi_c).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ontopi.config import load_config  # noqa: E402
from ontopi.io import Span, load_questions  # noqa: E402
from ontopi.llm import LLMGateway  # noqa: E402
from ontopi.runs import Run, save_runs  # noqa: E402

METHOD = "ontology_pageindex"


def main() -> None:
    cfg = load_config()
    llm = LLMGateway(cfg)
    trees_dir, onto = cfg.p("trees"), cfg.p("ontology")
    index = json.loads((onto / "index.json").read_text())
    runs = []
    for q in load_questions(cfg.p("questions")):
        r = Run(qid=q.id, method=METHOD, answered=True)
        for doc_id in q.doc_ids:
            tree = json.loads((trees_dir / f"{doc_id}.json").read_text())
            nodes = {n["node_id"]: n for n in tree["nodes"]}
            for node_id in index.get(doc_id, {}).get("c0000", []):
                n = nodes[node_id]
                r.cited_spans.append(Span(doc_id, n["start"], n["end"]))
        res = llm.complete(f"Question: {q.question}\nAnswer from the cited sections.", stage=METHOD)
        r.answer, r.llm_calls = res.text, 1
        r.input_tokens, r.output_tokens, r.cost_usd = res.input_tokens, res.output_tokens, res.cost_usd
        if q.qtype == "cross_doc":
            r.docs = list(q.doc_ids)
        runs.append(r)
    path = save_runs(cfg.p("runs"), METHOD, runs)
    print(f"retrieve [stub]: {len(runs)} runs -> {path}")


if __name__ == "__main__":
    main()
