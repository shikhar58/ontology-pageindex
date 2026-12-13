"""Step 2 (P1, WP1.1): normalise contract text to markdown with section headings.

STUB for P0: wraps each document in a single section so later stages have valid input.
P1 replaces this with heading detection ("ARTICLE I", "Section 5.2", "1.1 ...", all-caps titles).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ontopi.config import load_config  # noqa: E402


def main() -> None:
    cfg = load_config()
    docs, md = cfg.p("docs"), cfg.p("md")
    manifest = json.loads((docs / "manifest.json").read_text())
    for m in manifest:
        text = (docs / f"{m['doc_id']}.txt").read_text(encoding="utf-8")
        (md / f"{m['doc_id']}.md").write_text(f"# {m['source']}\n\n{text}\n", encoding="utf-8")
    print(f"to_markdown [stub]: {len(manifest)} documents -> {md}")


if __name__ == "__main__":
    main()
