"""Detect section headings in plain contract text and emit markdown for PageIndex.

PageIndex's markdown mode builds its tree purely from `#` heading levels, so tree quality is
decided here. Contracts converted from PDF carry their structure in numbering conventions:

    ARTICLE IV / Article 4 [TITLE on the same or next line]      level 1
    1. / 1  TITLE (integer numbering, when there are no ARTICLEs)  level 1
    Section 4.02 Title. / 4.02 Title. / 4.2 Title                   level 2 (or 1 if no ARTICLEs, see below)
    4.2.1 Title                                                     level 3
    EXHIBIT A / SCHEDULE 1 / ANNEX / APPENDIX                       level 1
    RECITALS / WITNESSETH / BACKGROUND                              level 1

Noise this has to survive: tables of contents (same headings, earlier, often with page numbers),
page numbers glued to line starts ("12   SECTION 2.02 ..."), cross-references that wrap onto a
new line ("Section 5.2 of this Agreement ..."), numbered lists inside sections that restart at 1,
and definitions ("1.1 "Affiliate" means ...") that are list items, not sections.

Approach: collect candidates with a numbering key, drop table-of-contents copies, then keep the
longest run of candidates whose keys increase through the document.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}


def roman_to_int(s: str) -> int | None:
    s = s.upper()
    if not s or any(ch not in ROMAN for ch in s):
        return None
    total = 0
    for i, ch in enumerate(s):
        v = ROMAN[ch]
        total += -v if i + 1 < len(s) and ROMAN[s[i + 1]] > v else v
    return total


def numeral(tok: str) -> int | None:
    tok = tok.strip().rstrip(".:")
    return int(tok) if tok.isdigit() else roman_to_int(tok)


@dataclass
class Heading:
    line: int                     # 0-based line index in the original text
    level: int
    key: tuple[int, ...]          # numbering key used for ordering; () for unnumbered
    kind: str                     # article | top | section | subsection | annex | named
    title: str


PAGE_PREFIX = re.compile(r"^\s*\d{1,3}\s{3,}(?=(?:SECTION|Section|ARTICLE|Article)\b)")
ARTICLE = re.compile(r"^\s*ARTICLE\s+([IVXLC]+|\d{1,2})\b\.?\s*(.*)$", re.IGNORECASE)
SECTION_WORD = re.compile(r"^\s*SECTION\s+(\d{1,2})(?:\.(\d{1,2}))?(?:\.(\d{1,2}))?\.?\s+(.*)$",
                          re.IGNORECASE)
DOTTED = re.compile(r"^\s*(\d{1,2})\.(\d{1,2})(?:\.(\d{1,2}))?\.?\s+(.*)$")
TOP = re.compile(r"^\s*(\d{1,2})\.?\s+(.*)$")
ANNEX = re.compile(r"^\s*(EXHIBIT|SCHEDULE|ANNEX|APPENDIX|ATTACHMENT)\s+([A-Z0-9][\w.\-]*)\s*(.*)$")
NAMED = re.compile(r"^\s*(RECITALS|WITNESSETH|BACKGROUND|PRELIMINARY STATEMENTS?)\s*[:.]?\s*$",
                   re.IGNORECASE)
MARKERS = re.compile(r"(?:ARTICLE\s+[IVXLC\d]+|Section\s+\d+\.\d+)\b", re.IGNORECASE)
TOC_LINE = re.compile(r"(table of contents|^\s*index\s*$)", re.IGNORECASE)
TRAILING_PAGE = re.compile(r"(\.{3,}|\s{2,})\s*([ivx]+|\d{1,3})\s*$", re.IGNORECASE)
CROSS_REF = re.compile(r"^(of|hereof|thereof|to|in|and|or|shall|above|below|herein|\(|,)",
                       re.IGNORECASE)
LOWER_WORDS = {"a", "an", "and", "as", "at", "by", "for", "in", "of", "on", "or", "the", "to",
               "with", "from", "into", "upon", "under", "its", "their", "no", "not", "other"}


def _is_caps(s: str) -> bool:
    letters = [c for c in s if c.isalpha()]
    return len(letters) >= 3 and sum(c.isupper() for c in letters) / len(letters) > 0.85


def _is_title_case(s: str) -> bool:
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z'\-]*", s)]
    if not words:
        return False
    sig = [w for w in words if w.lower() not in LOWER_WORDS]
    return bool(sig) and sum(w[0].isupper() for w in sig) / len(sig) >= 0.8


def _title_from(rest: str, max_words: int = 12) -> tuple[str, bool]:
    """Split "Title. Body..." -> ("Title", True). Falls back to the first words, flagged False."""
    rest = rest.strip()
    m = re.match(r"^(.{2,120}?)(?:\.\s|:\s|\.$|:$|\s{3,})", rest)
    if m:
        cand = m.group(1).strip()
        if len(cand.split()) <= max_words and (_is_title_case(cand) or _is_caps(cand)):
            return cand, True
    if (_is_caps(rest) or _is_title_case(rest)) and len(rest.split()) <= max_words \
            and not rest.endswith((",", ";")):
        return rest, True  # the whole remainder is a short title, e.g. "5. Term and Termination"
    words = rest.split()
    return " ".join(words[:8]) + (" ..." if len(words) > 8 else ""), False


def _prev_allows_heading(lines: list[str], i: int) -> bool:
    """A heading starts a block: previous non-empty line is blank-separated or ends a sentence."""
    if i == 0 or not lines[i - 1].strip():
        return True
    return lines[i - 1].rstrip().endswith((".", ":", ";", ")")) or _is_caps(lines[i - 1])


def _next_title_line(lines: list[str], i: int) -> tuple[str, int] | None:
    for j in range(i + 1, min(i + 8, len(lines))):
        s = re.split(r"\s{3,}", lines[j].strip())[0]  # "TITLE   Body text ..." -> "TITLE"
        if not s:
            continue
        if _is_caps(s) and len(s.split()) <= 12 and not ARTICLE.match(s):
            return s, j
        return None
    return None


# A heading glued mid-line after a run of spaces: "...MERGERS   Section 7.1  Conditions ..."
INLINE_SPLIT = re.compile(
    r"(?<=\s\s)(?=(?:ARTICLE\s+[IVXLC\d]+\b|Section\s+\d+\.\d+\b|SECTION\s+\d+\.\d+\b))"
    r"|(?<=\s\s\s)(?=\d{1,2}\.\d{1,2}(?:\.\d{1,2})?\.?\s+[A-Z])")


def split_lines(text: str) -> list[tuple[int, str]]:
    """Physical lines, further split where a heading marker follows a run of whitespace inside
    a line (PDF conversion often flattens several sections onto one line). Returns
    (start_offset, segment) pairs that tile the text exactly, newlines excluded."""
    out: list[tuple[int, str]] = []
    pos = 0
    for line in text.split("\n"):
        cuts = [0] + [m.start() for m in INLINE_SPLIT.finditer(line) if m.start() > 0] + [len(line)]
        for a, b in zip(cuts, cuts[1:]):
            out.append((pos + a, line[a:b]))
        if len(cuts) == 2 and not line:
            out.append((pos, ""))
        pos += len(line) + 1
    return out


def _candidates(lines: list[str]) -> list[Heading]:
    out: list[Heading] = []
    for i, raw in enumerate(lines):
        if not raw.strip():
            continue
        # PDF conversion often puts a whole section on one line: only its start can be a heading
        line = PAGE_PREFIX.sub("", raw[:400])
        if NAMED.match(line):
            out.append(Heading(i, 1, (), "named", line.strip().rstrip(":.").title()))
            continue
        m = ANNEX.match(line)
        if m and _prev_allows_heading(lines, i) and len(line.split()) <= 14:
            out.append(Heading(i, 1, (), "annex", f"{m.group(1).title()} {m.group(2)} {m.group(3)}".strip()))
            continue
        m = ARTICLE.match(line)
        if m:
            n = numeral(m.group(1))
            rest = re.split(r"\s+Section\s+\d|\s{3,}", m.group(2).strip())[0].strip()
            if n is None or (rest and not (_is_caps(rest) or _is_title_case(rest.split(".")[0]))):
                continue  # "Article III shall be deemed ..." is a reference, not a heading
            title = _title_from(rest)[0] if rest else ""
            if not title:
                nxt = _next_title_line(lines, i)
                title = nxt[0] if nxt else ""
            out.append(Heading(i, 1, (n,), "article", f"Article {n}" + (f" {title.title() if _is_caps(title) else title}" if title else "")))
            continue
        m = SECTION_WORD.match(line)
        if m and not CROSS_REF.match(m.group(4)) and _prev_allows_heading(lines, i):
            nums = tuple(int(g) for g in m.groups()[:3] if g)
            title, ok = _title_from(m.group(4))
            label = "Section " + line.split()[1].rstrip(".")
            out.append(Heading(i, 0, nums, "section", f"{label} {title}"))
            continue
        m = DOTTED.match(line)
        if m and _prev_allows_heading(lines, i):
            rest = m.group(4)
            if rest[:1] in "\"“'" or not rest[:1].isalpha() or CROSS_REF.match(rest):
                continue  # definition items and stray numbers stay inside their section
            nums = tuple(int(g) for g in m.groups()[:3] if g)
            title, _ = _title_from(rest)
            out.append(Heading(i, 0, nums, "section", f"{line.split()[0].rstrip('.')} {title}"))
            continue
        m = TOP.match(line)
        if m and _prev_allows_heading(lines, i):
            rest = m.group(2)
            title, ok = _title_from(rest, max_words=10)
            if ok and int(m.group(1)) > 0:
                out.append(Heading(i, 1, (int(m.group(1)),), "top", f"{m.group(1)}. {title.title() if _is_caps(title) else title}"))
    return out


def _drop_toc(lines: list[str], cands: list[Heading]) -> list[Heading]:
    """Remove table-of-contents entries: heading-like lines ending in a page number near the top.
    Copies without page numbers are left to `_longest_increasing`, which prefers the body."""
    toc_start = next((i for i, l in enumerate(lines[: len(lines) // 4]) if TOC_LINE.search(l)), None)
    kept = []
    for h in cands:
        line = lines[h.line]
        short = len(line.strip()) < 150
        if short and TRAILING_PAGE.search(line) and (toc_start is not None or h.line < len(lines) // 10):
            continue  # "Section 5.2  Termination ....... 41"
        marks = [m.start() for m in MARKERS.finditer(line)]
        if len(marks) >= 3 and (marks[-1] - marks[0]) / (len(marks) - 1) < 90:
            continue  # a whole table of contents flattened onto one line (headings close together)
        kept.append(h)
    return kept


def _longest_increasing(cands: list[Heading]) -> list[Heading]:
    """Keep the longest subsequence of numbered headings with strictly increasing keys.
    Ties go to later candidates, so a table of contents loses to the body it copies, and a
    numbered list in an exhibit loses to the main body. O(n^2) is fine at contract sizes."""
    numbered = [h for h in cands if h.key]
    n = len(numbered)
    if n == 0:
        return cands
    best = [1] * n
    prev = [-1] * n
    for i in range(n):
        for j in range(i):
            if numbered[j].key < numbered[i].key and best[j] + 1 >= best[i]:
                best[i], prev[i] = best[j] + 1, j
    k = max(range(n), key=lambda i: (best[i], i))
    keep = set()
    while k >= 0:
        keep.add(id(numbered[k]))
        k = prev[k]
    return [h for h in cands if not h.key or id(h) in keep]


def _infer_missing_articles(lines: list[str], cands: list[Heading]) -> list[Heading]:
    """PDF conversion sometimes glues an "ARTICLE II" line onto a neighbouring line. When the
    document uses Articles and sections jump to a new major number with no Article heading for
    it, recover the Article from the ALL-CAPS title line just above the first such section."""
    articles = {h.key[0] for h in cands if h.kind == "article"}
    if len(articles) < 2:
        return cands
    out, prev_major = [], None
    for h in cands:
        if h.kind == "article":
            prev_major = h.key[0]
        elif h.kind == "section" and len(h.key) >= 2 and h.key[0] != prev_major:
            major = h.key[0]
            if major not in articles:
                for j in range(h.line - 1, max(-1, h.line - 9), -1):
                    s = lines[j].strip()
                    if s and _is_caps(s) and len(s.split()) <= 12:
                        out.append(Heading(j, 1, (major,), "article", f"Article {major} {s.title()}"))
                        articles.add(major)
                        break
            prev_major = major
        out.append(h)
    return out


def detect_headings(text: str) -> list[Heading]:
    """Headings with `line` = index into split_lines(text)."""
    lines = [seg for _, seg in split_lines(text)]
    cands = _drop_toc(lines, _candidates(lines))
    # Articles and top-level integers are two alternative top levels; keep the scheme that the
    # document actually uses for its body, so list items "1. You will ..." do not compete.
    articles = [h for h in cands if h.kind == "article"]
    if len(articles) >= 2:
        cands = [h for h in cands if h.kind != "top"]
    cands = _longest_increasing(cands)
    cands = _infer_missing_articles(lines, cands)
    has_article = any(h.kind == "article" for h in cands)
    has_top = any(h.kind == "top" for h in cands)
    for h in cands:
        if h.kind == "section":
            depth = len(h.key)
            if has_article or has_top:
                h.level = max(2, depth)  # "Section 2" under an Article -> 2; "2.01" -> 2; "2.1.3" -> 3
            else:
                h.level = depth  # "Section 4" -> 1, "4.2" -> 2, "4.2.1" -> 3
    # Annexes and named blocks after the body are top level; they reset numbering context.
    return sorted(cands, key=lambda h: h.line)


def to_markdown(text: str, headings: list[Heading], preamble_title: str = "Preamble"
                ) -> tuple[str, list[int]]:
    """Insert a `#` heading line before each detected heading segment; copy every segment.

    Returns (markdown, offsets) where offsets[k] is the character offset in `text` at which
    markdown line k (0-based) starts, so tree nodes map back to gold spans.
    """
    segs = split_lines(text)
    by_line = {h.line: h for h in headings}
    md: list[str] = []
    offsets: list[int] = []
    if not headings or headings[0].line > 0:
        md.append(f"# {preamble_title}")
        offsets.append(0)
    for i, (start, seg) in enumerate(segs):
        h = by_line.get(i)
        if h:
            md.append("#" * h.level + " " + re.sub(r"\s+", " ", h.title).strip())
            offsets.append(start)
        # escape segments that would otherwise be read as markdown headings or code fences
        md.append(("\\" + seg) if re.match(r"^\s*(#|```|\*\*)", seg) else seg)
        offsets.append(start)
    return "\n".join(md), offsets
