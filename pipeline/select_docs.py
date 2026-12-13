"""Step 1: select documents and assign splits.

Picks `selection.maud_docs` MAUD merger agreements and `selection.cuad_docs` CUAD contracts that
have enough section structure to navigate, writes each as data/docs/<doc_id>.txt (all gold spans
index into these files), and records the split of every document in data/docs/manifest.json.

Usage: python pipeline/select_docs.py [--limit N]   (--limit shrinks both corpora, for smoke runs)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ontopi.config import load_config  # noqa: E402
from ontopi.datasets import count_headings, load_cuad, load_maud  # noqa: E402
from ontopi.spans import locate, normalise  # noqa: E402


def maud_located_excerpts(contract) -> int:
    """Excerpts whose located pieces cover at least half of the excerpt's characters."""
    doc = normalise(contract.text)
    n = 0
    for ex in contract.excerpts:
        total = sum(len(p) for p in ex.pieces)
        found = sum(len(p) for p in ex.pieces if locate(p, doc))
        if total and found >= 0.5 * total:
            n += 1
    return n


def assign_splits(ids: list[str], fractions: dict[str, float], rng: random.Random) -> dict[str, str]:
    ids = ids[:]
    rng.shuffle(ids)
    n = len(ids)
    n_induce = round(n * fractions["induce"])
    n_tune = round(n * fractions["tune"])
    out = {}
    for i, d in enumerate(ids):
        out[d] = "induce" if i < n_induce else "tune" if i < n_induce + n_tune else "test"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config()
    sel = cfg["selection"]
    rng = random.Random(cfg["seed"])
    raw, docs_dir = cfg.p("raw"), cfg.p("docs")
    n_maud = args.limit or sel["maud_docs"]
    n_cuad = args.limit or sel["cuad_docs"]

    # MAUD: every agreement is long and numbered; require enough excerpts found verbatim
    maud = load_maud(raw)
    maud_ok = []
    for c in maud:
        located = maud_located_excerpts(c)
        if located >= sel["maud_min_located_spans"]:
            maud_ok.append((c, located))
    maud_pick = rng.sample(maud_ok, min(n_maud, len(maud_ok)))

    # CUAD: many are short or flat text; require length and visible section structure
    cuad = load_cuad(raw)
    cuad_ok = [(c, count_headings(c.text)) for c in cuad if len(c.text) >= sel["cuad_min_chars"]]
    cuad_ok = [(c, h) for c, h in cuad_ok if h >= sel["cuad_min_headings"]]
    cuad_pick = rng.sample(cuad_ok, min(n_cuad, len(cuad_ok)))

    for stale in docs_dir.glob("*.txt"):  # selection is the source of truth for data/docs
        stale.unlink()
    manifest = []
    for corpus, picks in (("maud", maud_pick), ("cuad", cuad_pick)):
        splits = assign_splits([c.doc_id for c, _ in picks], cfg["splits"], rng)
        for c, score in sorted(picks, key=lambda x: x[0].doc_id):
            (docs_dir / f"{c.doc_id}.txt").write_text(c.text, encoding="utf-8")
            manifest.append({
                "doc_id": c.doc_id, "corpus": corpus, "split": splits[c.doc_id],
                "source": getattr(c, "contract_name", None) or c.title,
                "chars": len(c.text), "headings": count_headings(c.text),
                "located_excerpts" if corpus == "maud" else "heading_lines": score,
            })

    (docs_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    summary = {
        "maud_eligible": len(maud_ok), "maud_selected": len(maud_pick),
        "cuad_eligible": len(cuad_ok), "cuad_selected": len(cuad_pick),
        "splits": {s: sum(m["split"] == s for m in manifest) for s in ("induce", "tune", "test")},
    }
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
