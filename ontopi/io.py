"""Small JSONL helpers and the shared question schema."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator


@dataclass
class Span:
    doc_id: str
    start: int
    end: int


@dataclass
class Question:
    """One evaluation question. Schema is shared by every method and the evaluator.

    qtype: "answerable" | "unanswerable" | "cross_doc"
    doc_ids: the document(s) the question is asked about (one, or the candidate set for cross_doc)
    gold_spans: character spans in docs/<doc_id>.txt that answer it (empty when unanswerable)
    gold_docs: for cross_doc, the documents that do contain the clause
    """

    id: str
    corpus: str
    qtype: str
    split: str
    category: str
    question: str
    doc_ids: list[str]
    gold_spans: list[Span] = field(default_factory=list)
    gold_docs: list[str] = field(default_factory=list)
    gold_answer: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Question":
        d = dict(d)
        d["gold_spans"] = [Span(**s) for s in d.get("gold_spans", [])]
        return Question(**d)


def write_jsonl(path: Path, rows: Iterable[Any]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(asdict(r) if hasattr(r, "__dataclass_fields__") else r,
                               ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_questions(qdir: Path) -> list[Question]:
    out: list[Question] = []
    for p in sorted(qdir.glob("*.jsonl")):
        out += [Question.from_dict(d) for d in read_jsonl(p)]
    return out
