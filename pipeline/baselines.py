"""Step 7 (P4): baselines -> runs/<method>.jsonl

Implemented now: `bm25` — lexical retrieval over overlapping character chunks, top-3 cited, never
abstains, no LLM calls. It gives the evaluator a real, cheap reference from P0 onwards.
P4 adds: `vector_rag` (embeddings + reranker) and `pageindex` (vanilla tree search).
"""

from __future__ import annotations

import math
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ontopi.config import load_config  # noqa: E402
from ontopi.io import Span, load_questions  # noqa: E402
from ontopi.runs import Run, save_runs  # noqa: E402

TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("the of and to a in or any this that be by for is with as on such shall its which are "
           "does contain provision if so where what agreement contract".split())


def tokens(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP and len(t) > 1]


def chunks(text: str, size: int = 1000, overlap: int = 200) -> list[tuple[int, int]]:
    step = size - overlap
    return [(i, min(i + size, len(text))) for i in range(0, max(1, len(text) - overlap), step)]


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs = [Counter(d) for d in docs]
        self.lens = [len(d) for d in docs]
        self.avg = sum(self.lens) / max(1, len(self.lens))
        df = Counter(t for d in self.docs for t in d)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.k1, self.b = k1, b

    def score(self, query: list[str], i: int) -> float:
        d, s = self.docs[i], 0.0
        for t in query:
            if t in d:
                f = d[t]
                s += self.idf[t] * f * (self.k1 + 1) / (
                    f + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg))
        return s


def main() -> None:
    cfg = load_config()
    docs_dir = cfg.p("docs")
    cache: dict[str, tuple[list[tuple[int, int]], BM25]] = {}

    def index(doc_id: str):
        if doc_id not in cache:
            text = (docs_dir / f"{doc_id}.txt").read_text(encoding="utf-8")
            cs = chunks(text)
            cache[doc_id] = (cs, BM25([tokens(text[s:e]) for s, e in cs]))
        return cache[doc_id]

    runs = []
    for q in load_questions(cfg.p("questions")):
        qt = tokens(q.question)
        scored = []
        for doc_id in q.doc_ids:
            cs, bm = index(doc_id)
            scored += [(bm.score(qt, i), doc_id, s, e) for i, (s, e) in enumerate(cs)]
        scored.sort(reverse=True)
        r = Run(qid=q.id, method="bm25", answered=True,
                cited_spans=[Span(d, s, e) for _, d, s, e in scored[:3]])
        if q.qtype == "cross_doc":
            best: dict[str, float] = {}
            for sc, d, _, _ in scored:
                best[d] = max(best.get(d, 0.0), sc)
            top = max(best.values(), default=0.0)
            r.docs = sorted(d for d, sc in best.items() if top and sc >= 0.5 * top)
        runs.append(r)
    path = save_runs(cfg.p("runs"), "bm25", runs)
    print(f"baselines: bm25 {len(runs)} runs -> {path}")


if __name__ == "__main__":
    main()
