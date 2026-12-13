"""Unit tests for the shared library. Fast, offline, no dataset download needed."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import yaml

from ontopi.config import load_config
from ontopi.io import Question, Span
from ontopi.llm import LLMGateway, usage_summary
from ontopi.runs import Run
from ontopi.spans import locate, normalise

ROOT = Path(__file__).resolve().parent.parent


def tmp_config(tmp_path: Path):
    raw = yaml.safe_load((ROOT / "config.yaml").read_text())
    for k in raw["paths"]:
        raw["paths"][k] = str(tmp_path / k)
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(raw))
    return load_config(p)


# ---- spans --------------------------------------------------------------------------------
DOC = ("TABLE OF CONTENTS  Section 5.2 Termination   12\n\n"
       "Section 5.2   Termination.  Either party may terminate this Agreement upon\n"
       "thirty (30) days’ written notice to the other party for any reason whatsoever, "
       "and the Company shall pay all amounts then due.\n")


def test_locate_exact_ignores_whitespace_and_quotes():
    ex = "Either party may terminate this Agreement upon thirty (30) days' written notice"
    s, e = locate(ex, normalise(DOC))
    assert DOC[s:e].startswith("Either party") and DOC[s:e].endswith("notice")


def test_locate_skips_table_of_contents_hit():
    ex = ("Section 5.2 Termination. Either party may terminate this Agreement upon thirty (30) "
          "days' written notice to the other party for any reason whatsoever, and the Company "
          "shall pay all amounts then due.")
    s, _ = locate(ex, normalise(DOC))
    assert s > DOC.index("\n\n")  # the body, not the table of contents entry


def test_locate_tolerates_small_differences():
    # annotation drops one word ("whatsoever") inside a long excerpt
    ex = ("Section 5.2 Termination. Either party may terminate this Agreement upon thirty (30) "
          "days' written notice to the other party for any reason, and the Company shall pay "
          "all amounts then due.")
    s, e = locate(ex, normalise(DOC))
    assert DOC[s:e].startswith("Section 5.2") and DOC[s:e].endswith("then due.")


def test_locate_rejects_absent_text():
    assert locate("The Licensee shall maintain product liability insurance of $5,000,000.",
                  normalise(DOC)) is None


# ---- LLM gateway --------------------------------------------------------------------------
def test_gateway_caches_and_logs(tmp_path):
    cfg = tmp_config(tmp_path)
    llm = LLMGateway(cfg, provider="mock")
    a = llm.complete("hello world", stage="unit")
    b = llm.complete("hello world", stage="unit")
    assert not a.cache_hit and b.cache_hit and a.text == b.text
    rows = [json.loads(x) for x in (cfg.p("logs") / "llm.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and rows[0]["stage"] == "unit" and "text" not in rows[0]
    s = usage_summary(cfg.p("logs") / "llm.jsonl")["unit"]
    assert s["calls"] == 2 and s["cache_hits"] == 1


def test_gateway_cost_uses_pricing(tmp_path):
    cfg = tmp_config(tmp_path)
    llm = LLMGateway(cfg, provider="mock")
    llm.model = "claude-haiku-4-5"  # priced model, mock transport
    r = llm.complete("x" * 4000, stage="unit")
    assert r.cost_usd > 0


# ---- schemas ------------------------------------------------------------------------------
def test_question_roundtrip():
    q = Question(id="q1", corpus="cuad", qtype="answerable", split="test", category="Insurance",
                 question="?", doc_ids=["cuad_001"], gold_spans=[Span("cuad_001", 1, 5)])
    from dataclasses import asdict
    assert Question.from_dict(json.loads(json.dumps(asdict(q)))) == q


def test_evaluator_scores(tmp_path):
    import sys
    sys.path.insert(0, str(ROOT / "pipeline"))
    from evaluate import score
    qs = [Question("a", "cuad", "answerable", "test", "X", "?", ["d"], [Span("d", 10, 20)]),
          Question("u", "cuad", "unanswerable", "test", "Y", "?", ["d"]),
          Question("x", "cuad", "cross_doc", "test", "Z", "?", ["d", "e"], gold_docs=["d"])]
    runs = {"a": Run("a", "m", True, cited_spans=[Span("d", 0, 5), Span("d", 15, 30)]),
            "u": Run("u", "m", False),
            "x": Run("x", "m", True, docs=["d", "e"])}
    s = score(qs, runs)
    assert s["hit@1"] == 0.0 and s["hit@3"] == 1.0
    assert s["char_recall@3"] == 0.5 and s["false_answer_rate"] == 0.0
    assert abs(s["cross_f1"] - 2 / 3) < 1e-3
