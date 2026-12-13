"""Locate annotated excerpts inside raw contract text and return character offsets.

Annotations and contract text often differ in whitespace, curly vs straight quotes and dashes,
so matching runs on a normalised view (no whitespace, lower case, unified punctuation) with an
index map back to the original characters.
"""

from __future__ import annotations

from dataclasses import dataclass

_TR = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'",
                     "–": "-", "—": "-", " ": " ", "﻿": " "})


@dataclass
class NormText:
    norm: str
    idx: list[int]  # idx[k] = position in the original text of normalised character k


def normalise(text: str) -> NormText:
    t = text.translate(_TR)
    chars, idx = [], []
    for i, ch in enumerate(t):
        if not ch.isspace():
            chars.append(ch.lower())
            idx.append(i)
    return NormText("".join(chars), idx)


def _occurrences(hay: str, needle: str, limit: int = 8) -> list[int]:
    out, k = [], hay.find(needle)
    while k >= 0 and len(out) < limit:
        out.append(k)
        k = hay.find(needle, k + 1)
    return out


def locate(excerpt: str, doc: NormText, chunk: int = 30, min_cover: float = 0.5
           ) -> tuple[int, int] | None:
    """Return (start, end) offsets of `excerpt` in the original document text, or None.

    1. Exact match of the whole normalised excerpt.
    2. Otherwise cut the excerpt into `chunk`-character pieces and match them in order, trying
       each occurrence of the first matchable piece (the first hit is often the table of
       contents). Accept the best alignment if matched pieces cover >= `min_cover` of the
       excerpt and the span length is plausible.
    """
    e = normalise(excerpt).norm
    if len(e) < 15:
        return None
    k = doc.norm.find(e)
    if k >= 0:
        return doc.idx[k], doc.idx[k + len(e) - 1] + 1
    if len(e) < chunk:
        return None
    pieces = [e[i:i + chunk] for i in range(0, len(e) - chunk + 1, chunk)]
    tail_overlap = (chunk - len(e) % chunk) % chunk
    if tail_overlap:
        pieces.append(e[-chunk:])  # the tail, so the span reaches the excerpt's end
    best: tuple[int, int, int] | None = None  # (covered, start, end) in normalised coords
    for first, piece in enumerate(pieces[:3]):
        for s in _occurrences(doc.norm, piece):
            pos, covered, end = s + chunk, chunk, s + chunk
            rest = pieces[first + 1:]
            for j, p in enumerate(rest):
                is_tail = tail_overlap and j == len(rest) - 1
                from_ = pos - tail_overlap if is_tail else pos
                k = doc.norm.find(p, from_)
                if k >= 0 and k - from_ <= 4 * chunk:
                    covered += chunk - (tail_overlap if is_tail else 0)
                    pos = end = k + chunk
            covered = min(covered, len(e))
            if best is None or covered > best[0]:
                best = (covered, s, end)
    if best is None:
        return None
    covered, s, end = best
    if covered < min_cover * len(e) or not 0.5 * len(e) <= end - s <= 1.6 * len(e):
        return None
    return doc.idx[s], doc.idx[end - 1] + 1
