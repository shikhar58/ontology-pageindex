"""Run records: what every method writes for every question, and what the evaluator reads."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .io import Span, read_jsonl, write_jsonl


@dataclass
class Run:
    qid: str
    method: str
    answered: bool                    # False = the method abstained
    answer: str | None = None
    cited_spans: list[Span] = field(default_factory=list)  # ranked, best first
    docs: list[str] = field(default_factory=list)          # cross_doc: documents predicted to match
    abstain_posterior: float | None = None                 # P(concept present | not found)
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


def save_runs(runs_dir: Path, method: str, runs: list[Run]) -> Path:
    path = runs_dir / f"{method}.jsonl"
    write_jsonl(path, runs)
    return path


def load_runs(path: Path) -> list[Run]:
    out = []
    for d in read_jsonl(path):
        d["cited_spans"] = [Span(**s) for s in d.get("cited_spans", [])]
        out.append(Run(**d))
    return out
