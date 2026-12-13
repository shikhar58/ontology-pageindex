"""Heading detection and markdown/tree construction on small synthetic contracts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ontopi.headings import detect_headings, split_lines, to_markdown

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

MERGER = """AGREEMENT AND PLAN OF MERGER

TABLE OF CONTENTS
ARTICLE I THE MERGER    1
Section 1.1 The Merger    1
ARTICLE II TERMINATION    5

RECITALS

WHEREAS, the parties wish to merge.

ARTICLE I

THE MERGER

Section 1.1   The Merger. Upon the terms and subject to the conditions set forth herein, Merger Sub shall merge.

Section 1.2   Closing. The closing shall take place as provided in Section 1.1 of this Agreement.

ARTICLE II

TERMINATION

Section 2.1   Termination. This Agreement may be terminated at any time prior to the Effective Time.   Section 2.2   Effect of Termination. In the event of termination, this Agreement shall be void.
"""

FRANCHISE = """FRANCHISE AGREEMENT

1.  GRANT OF FRANCHISE

1.01. We grant to You the right to operate a Center.

2.  TERM AND RENEWAL

2.01. The term of this Agreement shall be 10 years.

1. You will provide us with a copy of your articles of incorporation.

12        EXCUSABLE DELAY.

No party is liable for delay caused by events beyond its control.
"""


def titles(text):
    return [(h.level, h.title) for h in detect_headings(text)]


def test_articles_sections_and_toc():
    t = titles(MERGER)
    assert (1, "Recitals") in t
    assert (1, "Article 1 The Merger") in t and (1, "Article 2 Termination") in t
    assert (2, "Section 1.1 The Merger") in t and (2, "Section 1.2 Closing") in t
    # section glued onto the previous line is split out
    assert (2, "Section 2.2 Effect of Termination") in t
    # table of contents entries are not headings: each Article appears exactly once
    assert sum(1 for _, x in t if x.startswith("Article 1")) == 1


def test_numbered_top_level_and_list_restarts():
    t = titles(FRANCHISE)
    tops = [x for lvl, x in t if lvl == 1]
    assert tops == ["1. Grant Of Franchise", "2. Term And Renewal", "12. Excusable Delay"]
    # "1. You will provide ..." is a list item, not a new top-level section
    assert not any("You will provide" in x for _, x in t)


def test_markdown_offsets_map_back_to_text():
    heads = detect_headings(MERGER)
    md, offsets = to_markdown(MERGER, heads)
    lines = md.split("\n")
    assert len(lines) == len(offsets)
    segs = split_lines(MERGER)
    assert all(MERGER[a:a + len(s)] == s for a, s in segs)
    # every non-heading md line is the text at its offset
    for line, off in zip(lines, offsets):
        if not line.startswith("#") and line:
            assert MERGER[off:off + len(line)] == line


def test_tree_offsets_nest(tmp_path):
    from build_trees import build_tree

    class NoLLM:
        provider = "mock"

    md, offsets = to_markdown(MERGER, detect_headings(MERGER))
    tree = build_tree("d", MERGER, md, offsets, NoLLM())
    nodes = {n["node_id"]: n for n in tree["nodes"]}
    tops = [n for n in tree["nodes"] if n["parent"] is None]
    assert tops[0]["start"] == 0 and tops[-1]["end"] == len(MERGER)
    for n in tree["nodes"]:
        assert n["start"] <= n["own_end"] <= n["end"]
        if n["parent"]:
            p = nodes[n["parent"]]
            assert p["start"] <= n["start"] and n["end"] <= p["end"]
    closing = next(n for n in tree["nodes"] if n["title"] == "Section 1.2 Closing")
    assert MERGER[closing["start"]:closing["end"]].lstrip().startswith("Section 1.2")
    json.dumps(tree)  # serialisable
