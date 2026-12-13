"""Step 8 (P4): score every runs/<method>.jsonl against the question sets.

Metrics (per method, per split):
  answerable    hit@1, hit@3   = a cited span among the top 1 / 3 overlaps a gold span
                char_recall@3  = share of gold characters covered by the top 3 cited spans
                char_precision@3 = share of cited characters that are gold
                abstain_rate   = answerable questions the method refused (lower is better)
  unanswerable  false_answer_rate = answered although the clause is absent (lower is better)
  cross_doc     precision, recall, F1 of predicted documents
  cost          LLM calls, tokens and USD per question (from the run records)

Writes results/metrics.json and results/metrics.md.
Usage: python pipeline/evaluate.py [--split test|tune|induce|all]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ontopi.config import load_config  # noqa: E402
from ontopi.io import Question, Span, load_questions  # noqa: E402
from ontopi.llm import usage_summary  # noqa: E402
from ontopi.runs import Run, load_runs  # noqa: E402


def _intervals(spans: list[Span]) -> dict[str, list[tuple[int, int]]]:
    out: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for s in spans:
        out[s.doc_id].append((s.start, s.end))
    merged = {}
    for d, iv in out.items():
        iv.sort()
        m = [list(iv[0])]
        for a, b in iv[1:]:
            if a <= m[-1][1]:
                m[-1][1] = max(m[-1][1], b)
            else:
                m.append([a, b])
        merged[d] = [tuple(x) for x in m]
    return merged


def _length(iv: dict[str, list[tuple[int, int]]]) -> int:
    return sum(b - a for v in iv.values() for a, b in v)


def _overlap(x: dict[str, list[tuple[int, int]]], y: dict[str, list[tuple[int, int]]]) -> int:
    total = 0
    for d in x.keys() & y.keys():
        for a, b in x[d]:
            for c, e in y[d]:
                total += max(0, min(b, e) - max(a, c))
    return total


def score(questions: list[Question], runs: dict[str, Run]) -> dict[str, float]:
    acc: dict[str, list[float]] = defaultdict(list)
    for q in questions:
        r = runs.get(q.id)
        if r is None:
            acc["missing"].append(1.0)
            continue
        acc["llm_calls"].append(r.llm_calls)
        acc["tokens"].append(r.input_tokens + r.output_tokens)
        acc["cost_usd"].append(r.cost_usd)
        if q.qtype == "answerable":
            acc["abstain_rate"].append(0.0 if r.answered else 1.0)
            gold = _intervals(q.gold_spans)
            for k in (1, 3):
                cited = _intervals(r.cited_spans[:k]) if r.answered else {}
                acc[f"hit@{k}"].append(1.0 if _overlap(gold, cited) > 0 else 0.0)
            cited3 = _intervals(r.cited_spans[:3]) if r.answered else {}
            ov = _overlap(gold, cited3)
            acc["char_recall@3"].append(ov / max(1, _length(gold)))
            acc["char_precision@3"].append(ov / _length(cited3) if _length(cited3) else 0.0)
        elif q.qtype == "unanswerable":
            acc["false_answer_rate"].append(1.0 if r.answered else 0.0)
        elif q.qtype == "cross_doc":
            pred, gold_docs = set(r.docs), set(q.gold_docs)
            tp = len(pred & gold_docs)
            p = tp / len(pred) if pred else 0.0
            rec = tp / len(gold_docs) if gold_docs else 0.0
            acc["cross_precision"].append(p)
            acc["cross_recall"].append(rec)
            acc["cross_f1"].append(2 * p * rec / (p + rec) if p + rec else 0.0)
    out = {k: round(sum(v) / len(v), 4) for k, v in acc.items() if k != "missing"}
    out["n_missing"] = len(acc["missing"])
    return out


ORDER = ["hit@1", "hit@3", "char_recall@3", "char_precision@3", "abstain_rate",
         "false_answer_rate", "cross_f1", "llm_calls", "tokens", "cost_usd", "n_missing"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    cfg = load_config()
    qs = [q for q in load_questions(cfg.p("questions")) if args.split in ("all", q.split)]
    results = {"split": args.split, "config_hash": cfg.hash, "n_questions": len(qs), "methods": {}}
    for path in sorted(cfg.p("runs").glob("*.jsonl")):
        runs = {r.qid: r for r in load_runs(path)}
        results["methods"][path.stem] = score(qs, runs)
    results["llm_usage_by_stage"] = usage_summary(cfg.p("logs") / "llm.jsonl")

    out = cfg.p("results")
    (out / "metrics.json").write_text(json.dumps(results, indent=1))
    lines = [f"# Results ({args.split} split, {len(qs)} questions, config {cfg.hash})", "",
             "| Method | " + " | ".join(ORDER) + " |", "|" + " --- |" * (len(ORDER) + 1)]
    for m, s in results["methods"].items():
        lines.append(f"| {m} | " + " | ".join(str(s.get(k, "")) for k in ORDER) + " |")
    (out / "metrics.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
