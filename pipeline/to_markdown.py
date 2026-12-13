"""Step 2 (P1, WP1.1): normalise contract text to markdown with section headings.

For each document writes
  data/md/<doc_id>.md            markdown PageIndex reads (one `#` line inserted per heading)
  data/md/<doc_id>.offsets.json  character offset in data/docs/<doc_id>.txt of every md line
  data/md/headings_report.json   per-document heading counts by level, for quality checks
Heading detection: ontopi/headings.py.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ontopi.config import load_config  # noqa: E402
from ontopi.headings import detect_headings, to_markdown  # noqa: E402


def main() -> None:
    cfg = load_config()
    docs, md_dir = cfg.p("docs"), cfg.p("md")
    manifest = json.loads((docs / "manifest.json").read_text())
    report = {}
    for m in manifest:
        text = (docs / f"{m['doc_id']}.txt").read_text(encoding="utf-8")
        heads = detect_headings(text)
        md, offsets = to_markdown(text, heads)
        (md_dir / f"{m['doc_id']}.md").write_text(md, encoding="utf-8")
        (md_dir / f"{m['doc_id']}.offsets.json").write_text(json.dumps(offsets), encoding="utf-8")
        levels = Counter(h.level for h in heads)
        report[m["doc_id"]] = {"headings": len(heads), **{f"level_{k}": v for k, v in sorted(levels.items())}}
    (md_dir / "headings_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    few = [d for d, r in report.items() if r["headings"] < 10]
    print(f"to_markdown: {len(manifest)} documents -> {md_dir}; "
          f"median headings {sorted(r['headings'] for r in report.values())[len(report) // 2]}; "
          f"{len(few)} documents with < 10 headings: {few}")


if __name__ == "__main__":
    main()
