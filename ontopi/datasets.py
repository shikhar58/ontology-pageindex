"""Readers for the raw CUAD and MAUD releases (as fetched by data/download.sh)."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

csv.field_size_limit(10**9)

# Lines that look like section headings: "ARTICLE IV", "Section 5.2", "12.", "3.1 Term", "EXHIBIT A"
HEADING_RE = re.compile(
    r"^\s*(article\s+[ivxlc\d]+|section\s+\d+(\.\d+)*|\d{1,2}(\.\d{1,2}){0,3}\.?\s+[A-Z][A-Za-z]"
    r"|exhibit\s+[a-z\d]+|schedule\s+[a-z\d]+)",
    re.IGNORECASE,
)


def count_headings(text: str) -> int:
    return sum(1 for line in text.splitlines() if len(line) < 200 and HEADING_RE.match(line))


@dataclass
class CuadClause:
    category: str
    question: str
    present: bool
    answers: list[tuple[int, str]]  # (answer_start, answer_text)


@dataclass
class CuadContract:
    doc_id: str
    title: str
    text: str
    clauses: dict[str, CuadClause] = field(default_factory=dict)


def _cuad_category(qid: str) -> str:
    return qid.split("__", 1)[1]


def load_cuad(raw: Path) -> list[CuadContract]:
    data = json.loads((raw / "cuad" / "CUADv1.json").read_text(encoding="utf-8"))
    out = []
    for i, doc in enumerate(data["data"]):
        para = doc["paragraphs"][0]
        c = CuadContract(doc_id=f"cuad_{i:03d}", title=doc["title"], text=para["context"])
        for qa in para["qas"]:
            cat = _cuad_category(qa["id"])
            c.clauses[cat] = CuadClause(
                category=cat, question=qa["question"], present=not qa["is_impossible"],
                answers=[(a["answer_start"], a["text"]) for a in qa["answers"]])
        out.append(c)
    return out


@dataclass
class MaudExcerpt:
    deal_point: str        # MAUD text_type, e.g. "MAE Definition"
    category: str          # MAUD category group, e.g. "Deal Protection and Related Provisions"
    text: str              # excerpt; may contain several pieces joined by "<omitted>"
    qas: list[dict] = field(default_factory=list)  # MAUD question / subquestion / answer triples

    @property
    def pieces(self) -> list[str]:
        return [p.strip() for p in self.text.split("<omitted>") if len(p.strip()) >= 15]


@dataclass
class MaudContract:
    doc_id: str
    contract_name: str
    text: str
    excerpts: list[MaudExcerpt] = field(default_factory=list)


def load_maud(raw: Path) -> list[MaudContract]:
    base = raw / "maud" / "data"
    rows = []
    for split in ("train", "dev", "test"):
        with open(base / f"MAUD_{split}.csv", encoding="utf-8") as f:
            rows += [r for r in csv.DictReader(f) if r["data_type"] == "main"]
    by_contract: dict[str, list[dict]] = {}
    for r in rows:
        by_contract.setdefault(r["contract_name"], []).append(r)
    out = []
    for name in sorted(by_contract, key=lambda s: int(s.split("_")[1])):
        text = (base / "contracts" / f"{name}.txt").read_text(encoding="utf-8-sig")
        c = MaudContract(doc_id=f"maud_{int(name.split('_')[1]):03d}", contract_name=name, text=text)
        by_excerpt: dict[tuple[str, str], MaudExcerpt] = {}
        for r in by_contract[name]:
            key = (r["text_type"], r["text"])
            ex = by_excerpt.setdefault(key, MaudExcerpt(deal_point=r["text_type"],
                                                        category=r["category"], text=r["text"]))
            qa = {"question": r["question"], "subquestion": r["subquestion"], "answer": r["answer"]}
            if qa not in ex.qas:
                ex.qas.append(qa)
        c.excerpts = list(by_excerpt.values())
        out.append(c)
    return out
