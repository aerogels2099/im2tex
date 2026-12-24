"""Whole-page transcriptions: plain text with $inline$ and $$display$$ LaTeX math, one written line per line.

    Every symmetric matrix is hermitian. For example $A = A^T$ when
    $$ A = \\begin{pmatrix} 1 & 2 \\\\ 2 & 3 \\end{pmatrix} $$
    [figure]

Headings, bullets and numbering are written as they appear, a drawing is a line "[figure]", crossed-out
writing is left out and a literal dollar sign is \\$. Scoring collapses all whitespace, so how the lines
are broken doesn't matter.
"""
import re
from collections import Counter

import numpy as np
from rapidfuzz.distance import Levenshtein

from im2tex.normalize import normalize, normalize_or_none

_DELIM = re.compile(r"(?<!\\)\$\$?")


class PageError(ValueError):
    pass


def split_page(text: str) -> list[tuple[str, str]]:
    """-> [(kind, content)] in order, kind "text", "inline" or "display". Raises PageError on an unclosed
    or mismatched $ / $$."""
    parts, pos, delim, start = [], 0, None, 0
    for m in _DELIM.finditer(text):
        if delim is None:
            parts.append(("text", text[pos:m.start()]))
            delim, start = m.group(), m.start()
        elif m.group() == delim:
            parts.append(("display" if delim == "$$" else "inline", text[pos:m.start()]))
            delim = None
        else:
            raise PageError(f"{m.group()} inside {delim}...{delim} at character {m.start()}")
        pos = m.end()
    if delim is not None:
        raise PageError(f"{delim} at character {start} is never closed")
    parts.append(("text", text[pos:]))
    return [(k, c) for k, c in parts if k != "text" or c.strip()]


def _parts(text: str, strict: bool) -> list[tuple[str, str]]:
    """Parts with whitespace collapsed and math normalized. Not strict (for predictions): a page that doesn't
    split is all text and math the normalizer rejects is kept as written."""
    try:
        parts = split_page(text)
    except PageError:
        if strict:
            raise
        parts = [("text", text)]
    out = []
    for kind, content in parts:
        if kind != "text":
            content = normalize(content) if strict else normalize_or_none(content) or content
        out.append((kind, " ".join(content.split())))
    return out


def _join(parts) -> str:
    return " ".join(c if k == "text" else f"$${c}$$" if k == "display" else f"${c}$" for k, c in parts)


def normalize_page(text: str, strict: bool = True) -> str:
    """One canonical line: whitespace collapsed, every formula through im2tex.normalize. Strict raises
    PageError / NormalizeError on a label that can't be read."""
    return _join(_parts(text, strict))


_MATRIX = re.compile(r"(?:\\left )?([(\[|]) \\begin\{matrix\} ((?:(?!\\begin|\\end).)*) \\end\{matrix\} (?:\\right )?([)\]|])")


def bracketed(formula: str) -> str:
    """A normalized formula with the brackets around a matrix made part of it, as tall as it is: "( \\begin{matrix} ..
    \\end{matrix} )", as the model writes, prints with small ones; "\\begin{pmatrix}" is the same writing."""
    kind = {"()": "p", "[]": "b", "||": "v"}
    return _MATRIX.sub(lambda m: f"\\begin{{{k}matrix}} {m[2]} \\end{{{k}matrix}}" if (k := kind.get(m[1] + m[3])) else m[0],
                       formula)


def line_label(line: str) -> str:
    """A page-format line -> the line format the model reads into: words as written, math as $ normalized $."""
    out = []
    for kind, content in split_page(line):
        out.append(" ".join(content.split()) if kind == "text" else f"$ {normalize(content)} $")
    return " ".join(p for p in out if p)


def comparable(text: str) -> str:
    """A reading or a written line as one line with math normalized, display math written inline."""
    return normalize_page(text, strict=False).replace("$$", "$")


# Characters each extra piece or line in a group costs (align). Low: a line found in two pieces must group with its
# written line rather than pair one piece with all of it.
GROUP = 2


def align(found: list[str], written: list[str]) -> list[tuple[int, int, int, int]]:
    """Order-preserving alignment of found lines (their readings) to written lines, by dynamic programming on edit
    distance -> steps (i, di, j, dj) covering both in order: found[i:i + di] go with written[j:j + dj], up to 3 found
    lines with up to 2 written ones, a step with di or dj 0 leaving lines unpaired."""
    a, b = [comparable(r) for r in found], [comparable(t) for t in written]
    inf = float("inf")
    cost = [[inf] * (len(b) + 1) for _ in range(len(a) + 1)]
    back = [[None] * (len(b) + 1) for _ in range(len(a) + 1)]
    cost[0][0] = 0
    for i in range(len(a) + 1):
        for j in range(len(b) + 1):
            if cost[i][j] == inf:
                continue
            for di in range(4):
                for dj in range(3):
                    if (di, dj) == (0, 0) or i + di > len(a) or j + dj > len(b):
                        continue
                    p, q = " ".join(a[i:i + di]), " ".join(b[j:j + dj])
                    c = Levenshtein.distance(p, q) + GROUP * (di + dj - 2) if di and dj else len(p) + len(q)
                    if cost[i][j] + c < cost[i + di][j + dj]:
                        cost[i + di][j + dj], back[i + di][j + dj] = cost[i][j] + c, (di, dj)
    steps, i, j = [], len(a), len(b)
    while i or j:
        di, dj = back[i][j]
        i, j = i - di, j - dj
        steps.append((i, di, j, dj))
    return steps[::-1]


_OPEN, _CLOSE = {"(", "[", "{", r"\{", r"\langle"}, {")", "]", "}", r"\}", r"\rangle"}


def _pieces(formula: str) -> list[str]:
    """A normalized formula cut at its commas outside brackets: "$r < 0, |r| = -r$" and "$r < 0$, $|r| = -r$" are
    the same writing, so they score the same."""
    pieces, depth, cur = [], 0, []
    for t in formula.split():
        depth += t in _OPEN or t.startswith(r"\left")
        depth -= t in _CLOSE or t.startswith(r"\right")
        if t == "," and depth == 0:
            pieces.append(" ".join(cur))
            cur = []
        else:
            cur.append(t)
    return [p for p in pieces + [" ".join(cur)] if p]


def page_metrics(preds: list[str], refs: list[str]) -> dict:
    """Mean normalized character edit distance of whole pages and the character error rate of their text
    (math left out), plus formula recall and precision over all pages: a formula counts as found when the
    same normalized formula appears on the predicted page. Formulas are compared in pieces cut at commas outside
    brackets (_pieces), so a list written as one formula or as several counts the same, and so does a matrix whose
    brackets are written apart from it (bracketed)."""
    page_edit, text_cer, found, n_ref, n_pred = [], [], 0, 0, 0
    for pred, ref in zip(preds, refs, strict=True):
        p, r = ([(k, c if k == "text" else bracketed(c)) for k, c in _parts(t, strict=False)] for t in (pred, ref))
        pj, rj = _join(p), _join(r)
        page_edit.append(Levenshtein.distance(pj, rj) / max(len(pj), len(rj), 1))
        pt, rt = (" ".join(c for k, c in x if k == "text") for x in (p, r))
        text_cer.append(Levenshtein.distance(pt, rt) / max(len(rt), 1))
        pf, rf = (Counter(s for k, c in x if k != "text" for s in _pieces(c)) for x in (p, r))
        found += sum((pf & rf).values())
        n_ref, n_pred = n_ref + sum(rf.values()), n_pred + sum(pf.values())
    return {"n": len(refs), "page_edit": float(np.mean(page_edit)), "text_cer": float(np.mean(text_cer)),
            "formulas": n_ref, "formula_recall": found / max(n_ref, 1), "formula_precision": found / max(n_pred, 1)}
