"""Step 1b: build the three question sets from expert labels.

questions/answerable.jsonl    MAUD deal-point excerpts + CUAD clause answers, with gold spans
questions/unanswerable.jsonl  CUAD clause categories labelled absent in that contract
questions/cross_doc.jsonl     "which of these contracts has clause X" over the CUAD test docs
questions/absence_audit.md    20 sampled unanswerable questions with a keyword check, for review

Gold spans index into data/docs/<doc_id>.txt. Run after select_docs.py.
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ontopi.config import load_config  # noqa: E402
from ontopi.datasets import load_cuad, load_maud  # noqa: E402
from ontopi.io import Question, Span, write_jsonl  # noqa: E402
from ontopi.spans import locate, normalise  # noqa: E402


def cuad_details(question: str) -> str:
    m = re.search(r"Details:\s*(.+)$", question)
    return m.group(1).strip().rstrip(".") if m else ""


def cuad_question(category: str, details: str) -> str:
    return (f'Does this contract contain a "{category}" provision ({details[0].lower() + details[1:]})?'
            f" If so, where?") if details else f'Does this contract contain a "{category}" provision?'


def main() -> None:
    cfg = load_config()
    qc = cfg["questions"]
    rng = random.Random(cfg["seed"])
    raw, docs_dir, qdir = cfg.p("raw"), cfg.p("docs"), cfg.p("questions")
    manifest = {m["doc_id"]: m for m in json.loads((docs_dir / "manifest.json").read_text())}
    excluded = set(qc["cuad_excluded_categories"])

    cuad_all = load_cuad(raw)
    cuad = [c for c in cuad_all if c.doc_id in manifest]
    maud = [c for c in load_maud(raw) if c.doc_id in manifest]

    # how common each clause is across all 510 CUAD contracts: only ask about absent clauses
    # that are common elsewhere, so "not in this contract" is a meaningful answer
    prevalence = Counter(cat for c in cuad_all for cat, cl in c.clauses.items() if cl.present)
    prevalence = {k: v / len(cuad_all) for k, v in prevalence.items()}
    details = {cat: cuad_details(cl.question) for cat, cl in cuad_all[0].clauses.items()}

    answerable: list[Question] = []
    unanswerable: list[Question] = []
    dropped_spans = 0

    # ---- MAUD answerable ---------------------------------------------------------------
    for c in maud:
        split = manifest[c.doc_id]["split"]
        doc = normalise(c.text)
        usable = []
        for ex in c.excerpts:
            spans = [s for s in (locate(p, doc) for p in ex.pieces) if s]
            total = sum(len(p) for p in ex.pieces)
            covered = sum(len(p) for p, s in zip(ex.pieces, (locate(p, doc) for p in ex.pieces)) if s)
            if spans and covered >= 0.5 * total:
                usable.append((ex, spans))
        by_point = {}
        for ex, spans in usable:  # one question per deal point per contract
            by_point.setdefault(ex.deal_point, (ex, spans))
        picks = rng.sample(sorted(by_point), min(qc["maud_answerable_per_doc"], len(by_point)))
        for dp in picks:
            ex, spans = by_point[dp]
            answerable.append(Question(
                id=f"{c.doc_id}__{re.sub(r'[^a-z0-9]+', '_', dp.lower()).strip('_')}",
                corpus="maud", qtype="answerable", split=split, category=dp,
                question=f'What does this merger agreement provide on "{dp}"?',
                doc_ids=[c.doc_id], gold_spans=[Span(c.doc_id, s, e) for s, e in spans],
                gold_answer=ex.qas[0]["answer"] if ex.qas else None,
                meta={"maud_category": ex.category, "maud_qas": ex.qas}))

    # ---- CUAD answerable and unanswerable ------------------------------------------------
    for c in cuad:
        split = manifest[c.doc_id]["split"]
        present, absent = [], []
        for cat, cl in sorted(c.clauses.items()):
            if cat in excluded:
                continue
            if cl.present:
                spans = []
                for start, text in cl.answers:
                    if c.text[start:start + len(text)] == text:
                        spans.append(Span(c.doc_id, start, start + len(text)))
                    else:
                        dropped_spans += 1
                if spans:
                    present.append((cat, cl, spans))
            elif prevalence.get(cat, 0) >= qc["cuad_unanswerable_min_prevalence"]:
                absent.append(cat)
        for cat, cl, spans in rng.sample(present, min(qc["cuad_answerable_per_doc"], len(present))):
            answerable.append(Question(
                id=f"{c.doc_id}__{re.sub(r'[^a-z0-9]+', '_', cat.lower()).strip('_')}",
                corpus="cuad", qtype="answerable", split=split, category=cat,
                question=cuad_question(cat, details.get(cat, "")), doc_ids=[c.doc_id],
                gold_spans=spans, gold_answer=" ... ".join(t for _, t in cl.answers),
                meta={"prevalence_all_cuad": round(prevalence.get(cat, 0), 3)}))
        for cat in rng.sample(absent, min(qc["cuad_unanswerable_per_doc"], len(absent))):
            unanswerable.append(Question(
                id=f"{c.doc_id}__absent__{re.sub(r'[^a-z0-9]+', '_', cat.lower()).strip('_')}",
                corpus="cuad", qtype="unanswerable", split=split, category=cat,
                question=cuad_question(cat, details.get(cat, "")), doc_ids=[c.doc_id],
                meta={"prevalence_all_cuad": round(prevalence[cat], 3)}))

    # ---- cross-document over the CUAD test documents -----------------------------------
    test_docs = [c for c in cuad if manifest[c.doc_id]["split"] == "test"]
    test_ids = [c.doc_id for c in test_docs]
    candidates = []
    for cat in sorted(details):
        if cat in excluded:
            continue
        pos = [c.doc_id for c in test_docs if c.clauses[cat].present]
        if 2 <= len(pos) <= len(test_docs) - 2:
            candidates.append((cat, pos))
    cross = [Question(
        id=f"cross__{re.sub(r'[^a-z0-9]+', '_', cat.lower()).strip('_')}", corpus="cuad",
        qtype="cross_doc", split="test", category=cat,
        question=f'Which of these contracts contain a "{cat}" provision?',
        doc_ids=test_ids, gold_docs=pos)
        for cat, pos in rng.sample(candidates, min(qc["cross_doc_questions"], len(candidates)))]

    n_a = write_jsonl(qdir / "answerable.jsonl", answerable)
    n_u = write_jsonl(qdir / "unanswerable.jsonl", unanswerable)
    n_x = write_jsonl(qdir / "cross_doc.jsonl", cross)
    write_audit(qdir / "absence_audit.md", rng.sample(unanswerable, min(20, len(unanswerable))),
                docs_dir)

    by = Counter((q.corpus, q.qtype, q.split) for q in answerable + unanswerable + cross)
    print(json.dumps({"answerable": n_a, "unanswerable": n_u, "cross_doc": n_x,
                      "cuad_answer_spans_dropped": dropped_spans,
                      "by_corpus_type_split": {"/".join(k): v for k, v in sorted(by.items())}},
                     indent=1))


KEYWORD_STOP = {"clause", "provision", "rights", "right", "party", "the", "and", "for", "with"}


def write_audit(path: Path, sample: list[Question], docs_dir: Path) -> None:
    """Keyword check per sampled absence label: hits do not prove a label wrong, but are where to look."""
    lines = ["# Absence-label audit", "",
             "20 sampled unanswerable questions. `hits` counts category keywords found in the "
             "contract; a high count is a prompt to read that contract, not proof the label is wrong.",
             "", "| Question id | Category | Keywords | Hits | First hit (context) | Reviewer verdict |",
             "| --- | --- | --- | --- | --- | --- |"]
    vpath = path.parent / "absence_audit_verdicts.json"
    verdicts = json.loads(vpath.read_text(encoding="utf-8")) if vpath.exists() else {}
    for q in sample:
        text = (docs_dir / f"{q.doc_ids[0]}.txt").read_text(encoding="utf-8")
        words = [w for w in re.findall(r"[a-z]{4,}", q.category.lower()) if w not in KEYWORD_STOP]
        hits, first = 0, ""
        for w in words:
            for m in re.finditer(rf"\b{re.escape(w)}", text, re.IGNORECASE):
                hits += 1
                if not first:
                    first = re.sub(r"\s+", " ", text[max(0, m.start() - 60):m.end() + 60]).replace("|", "/")
        lines.append(f"| {q.id} | {q.category} | {', '.join(words)} | {hits} | {first[:140]} | {verdicts.get(q.id, '')} |")
    done = [verdicts[q.id] for q in sample if q.id in verdicts]
    ok = sum(v.startswith("consistent") for v in done)
    lines += ["", f"Reviewed {len(done)} of {len(sample)}: {ok} consistent with the absence label, "
              f"{len(done) - ok} questionable."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
