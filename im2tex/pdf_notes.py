"""Handwritten notes in a PDF, its ink vector strokes (OneNote's export) or its pages scans of paper (scan.py) ->
text with $...$ math, a page at a time, or Markdown, a note at a time.

OneNote prints a note's title and date at the top of its first page and a footer on every page. Its pages overlap:
the bottom of one page is drawn again at the top of the next, so a line near a page break is cut on one page or on
both. A note's lines are found a page at a time, then joined at the page breaks."""
import re
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pypdfium2.raw as pdfium_c
from PIL import Image
from rapidfuzz.distance import Levenshtein

from im2tex.ink import (PdfStroke, Table, column_order, find_drawings, find_tables, ink_lines, pdf_strokes,
                        render_ink)
from im2tex.page import PageError, align, bracketed, comparable, line_label, split_page
from im2tex.scan import Blob, drawn, page_blobs, render_blobs, scan_order, shifted

PAGE_SHIFT = 734.0  # pt from a page's top to the next one's in OneNote's export, when no shared strokes tell
DATE = re.compile(r"(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday), \w+ \d{1,2}, \d{4}")
FOOTER = 50.0  # pt: typed text this close to the page's bottom edge is the footer
ICON = 50.0  # pt: a picture smaller than this is an attachment's icon, with the file's name typed under it
ITEM = re.compile(r"\(?[a-z]{1,3}[.)]\s")  # b) / (c) / ii. starting a line: an item, not a wrapped sentence
LABEL = re.compile(r"(\d+[.)]|\(?[a-z]{1,3}\))( (\d+[.)]|\(?[a-z]{1,3}\)))*")  # 4. / b) / 3. a) before a formula
NUMBER = r"[1-9](?: \d)?"  # 1 to 99 as the model writes it, a token per digit
# A problem label the model read into the start of a formula, as tokens: "1 2 )" / "a )" / "i i )" (a ")" that
# nothing opened), or "1 4 ." before a non-digit or before digits and a letter ("14. 25x", not "1.81 =").
LEAD_LABEL = re.compile(rf"(?:{NUMBER} \)|(?:[a-z] ){{1,3}}\)|{NUMBER} \.(?= (?!\d)| (?:\d )+[a-zA-Z()]|$))(?: :)?")
RELATIONS = {"=", r"\equiv", r"\leq", r"\geq", "<", ">", r"\neq", r"\approx", r"\Rightarrow", r"\Leftrightarrow",
             r"\iff", r"\implies"}  # a step's relation: rows of a solution align at the first one
BINARY = {"+", "-", r"\pm", r"\times", r"\cdot", r"\rightarrow", r"\leftarrow", r"\to", r"\in", r"\notin",
          r"\subseteq", r"\subset", r"\wedge", r"\vee", r"\oplus", r"\cup", r"\cap"}
WORD = re.compile(r"\\[a-zA-Z]+")
NUMBER_CELL = re.compile(r"-?[\d.,]+|-?\\frac\{[\d.]+\}\{[\d.]+\}")  # a pmf's value or probability, as read
SIDE_GAP = 2.0  # letter heights: a gap this wide between two formulas on one row makes them two (_side_by_side)
DOUBT = r"\color{orange}"  # a formula on a line the runs read differently: to check against the page
CHECK = rf"${DOUBT}\text{{(?)}}$"  # after words to check: Markdown has no color outside math
FAR = 0.3  # edit distance past which a transcribed line's aligned reading may be of another line (its neighbor's)


@dataclass
class Line:
    text: str
    box: tuple  # x0, y0, x1, y1 in pt, y down
    unsure: bool = False  # the runs reading it read it differently (inference.combine): worth checking
    cells: frozenset = frozenset()  # a table's: the (row, column) of the cells that are unsure


def _union(boxes):
    b = np.array(boxes, dtype=float)
    return (*b[:, :2].min(0), *b[:, 2:].max(0))


def as_display(text: str) -> str:
    """A line read as math only -> $$...$$; otherwise as read."""
    try:
        parts = split_page(text)
    except PageError:
        return text
    if parts and all(k != "text" for k, _ in parts):
        return "$$" + " ".join(c.strip() for _, c in parts) + "$$"
    return text


def join_side_notes(lines: list[Line]) -> list[Line]:
    """A line read as a note in parentheses, like "(De Morgan's Law)" written to the right of a step, joins the
    line to its left on its row (the one it overlaps most in height); a display line it joins becomes inline."""
    out = list(lines)
    for k in range(len(out) - 1, -1, -1):
        note = out[k]
        if not note.text.lstrip().startswith("("):
            continue
        x0, y0, _, y1 = note.box
        hosts = [(min(y1, l.box[3]) - max(y0, l.box[1]), m) for m, l in enumerate(out)
                 if m != k and l.box[2] <= x0 + 1.0 and not l.text.lstrip().startswith(("(", "|"))]
        hosts = [(overlap, m) for overlap, m in hosts if overlap > 0.25 * (y1 - y0)]
        if not hosts:
            continue
        m = max(hosts)[1]
        host = out[m].text
        if host.startswith("$$") and host.endswith("$$"):
            host = "$" + host[2:-2] + "$"
        out[m] = Line(host + " " + note.text.strip(), _union([out[m].box, note.box]), out[m].unsure or note.unsure)
        del out[k]
    return out


def page_strokes(page) -> list[PdfStroke]:
    """The handwriting on a page: its vector ink, or, on a page that is a scan, the blobs of ink on it."""
    return pdf_strokes(page) or page_blobs(page)


def _image(strokes) -> Image.Image:
    if isinstance(strokes[0], Blob):
        return Image.fromarray(render_blobs(strokes)).convert("RGB")
    return Image.fromarray(render_ink([q for s in strokes for q in s.outlines], filled=True)).convert("RGB")


def _splits(text: str) -> bool:
    try:
        split_page(text)
    except PageError:
        return False
    return True


def _doubts(images, predict) -> list[tuple[str, bool]]:
    """Images' readings, and whether the runs reading them (inference.combine, check_with) read them differently."""
    return predict.doubts(images) if hasattr(predict, "doubts") else [(t, False) for t in predict(images)]


def _read(lines, predict) -> list[tuple[str, bool]]:
    """Lines of strokes, read together -> each one's reading, mended (_mend), and whether it is unsure."""
    images = [_image(strokes) for strokes in lines]
    return [_mend(im, text, unsure, predict) for im, (text, unsure) in zip(images, _doubts(images, predict))]


def _mend(image, text: str, unsure: bool, predict) -> tuple[str, bool]:
    """A line's reading, and whether it is unsure: the runs reading it read it differently, or it was mended in one
    of the two ways below. One with an unpaired $ ("$ e ) $ \\{ 0 1 \\} $", "$ F ( c ) = \\{ ...") would break its
    page's text and math, so of the readings with one $ taken out, or one added at an end, that split, the model's
    likeliest is kept. A line read as just two formulas with the word "a" between them ("$ x $ a $ y $") is one
    formula whose +, =, or other sign was read as a letter (all 3 such lines in the labelled notes), so it
    becomes one formula with the sign the model finds likeliest (it would keep its own reading if asked). An
    epsilon is written \\varepsilon, the shape a hand writes (MathWriting labels every handwritten one
    \\epsilon, so the model reads them so)."""
    text = text.strip()
    if not _splits(text):
        options = [(text[:m.start()] + text[m.end():]).strip() for m in re.finditer(r"(?<!\\)\$ ?", text)]
        options = [o for o in options + [text + " $", "$ " + text] if _splits(o)]
        text, unsure = predict.choose([image], options)[0] if options else text, True
    if two := re.fullmatch(r"\$ ([^$]+) \$ a \$ ([^$]+) \$", text):
        signs = ["+", "-", "=", r"\cdot", r"\approx"]
        text, unsure = predict.choose([image], [f"$ {two[1]} {s} {two[2]} $" for s in signs])[0], True
    return re.sub(r"\\epsilon(?![a-zA-Z])", r"\\varepsilon", text), unsure


def _line(strokes, reading: tuple[str, bool]) -> Line:
    """Strokes and their reading (_read) -> their Line, as a display formula if it is all math."""
    text, unsure = reading
    return Line(as_display(text), _union([s.box for s in strokes]), unsure)


def _height(strokes) -> float:
    """The letter height of some strokes, as ink measures it: their median height."""
    heights = [s.box[3] - s.box[1] for s in strokes if s.box[3] - s.box[1] > 1.0]
    return float(np.median(heights)) if heights else 5.0


def _row_image(cells: list[list[PdfStroke]], h: float) -> Image.Image:
    """A table row's cells redrawn side by side as one line, a comma drawn after each but the last: read so, its
    numbers have the context of a list (a lone 3 reads as a brace)."""
    outlines, blobs, x = [], [], 0.0
    base = float(np.median([max(s.box[3] for s in c) for c in cells]))
    for k, c in enumerate(cells):
        x0, x1 = min(s.box[0] for s in c), max(s.box[2] for s in c)
        outlines += [q + [x - x0, 0.0] for s in c for q in s.outlines]
        blobs += [shifted(s, x - x0) for s in c if isinstance(s, Blob)]
        x += x1 - x0
        if k < len(cells) - 1:
            cx, cy = x + 0.35 * h, base - 0.1 * h
            outlines.append(np.array([[cx, cy], [cx + 0.14 * h, cy], [cx - 0.05 * h, cy + 0.5 * h],
                                      [cx - 0.17 * h, cy + 0.5 * h]]))
            blobs += [drawn(outlines[-1], c[0])] if blobs else []
            x += 1.6 * h
    if blobs:
        return Image.fromarray(render_blobs(blobs)).convert("RGB")
    return Image.fromarray(render_ink(outlines, filled=True)).convert("RGB")


def _split_row(text: str, n: int) -> list[str] | None:
    """A row read as one line (_row_image) -> its n cells, split at the commas outside braces; None if it doesn't
    split into n."""
    try:
        parts = split_page(text)
    except PageError:
        return None
    cells, depth = [[]], 0
    for kind, c in parts:
        for t in c.replace(",", " , ").split() if kind == "text" else c.split():
            depth += t.count("{") - t.count("}")
            if t == "," and depth == 0:
                cells.append([])
            else:
                cells[-1].append((kind, t))
    if len(cells) != n or not all(cells):
        return None
    return [" ".join(t for _, t in c) if all(k == "text" for k, _ in c) else "$ " + " ".join(t for _, t in c) + " $"
            for c in cells]


def markdown_table(rows: list[list[str]]) -> str:
    """Rows of cell readings (the first the head) -> a Markdown table."""
    lines = ["| " + " | ".join(c.replace("|", "\\|") for c in row) + " |" for row in rows]
    return "\n".join(lines[:1] + ["|" + "---|" * len(rows[0])] + lines[1:])


def _two_problems(strokes, text: str, predict) -> list[Line] | None:
    """A line read with a problem's number partway along, after a formula ("1. $x$ 2. $y$": two problems written
    side by side, close enough to be found as one line) -> its two halves, split at one of its widest gaps (at
    least 1h; the widest may be inside a problem, after its number) where the right half then reads starting
    with a number; None if it isn't one."""
    try:
        parts = split_page(text)
    except PageError:
        return None
    if not any(k == "text" and LABEL.fullmatch(c.strip()) and any(m != "text" for m, _ in parts[:j])
               for j, (k, c) in enumerate(parts)):
        return None
    for halves in _cuts(strokes, 1.0, 4):
        found = [_line(half, r) for half, r in zip(halves, _read(halves, predict))]
        if LABEL.match(found[1].text.lstrip()):
            return found
    return None


def _cuts(strokes, at_least: float, n: int):
    """A line's strokes cut in two, left and right, at each of its n widest gaps of at least at_least letter
    heights, widest first."""
    order = sorted(strokes, key=lambda s: s.box[0])
    gaps, edge = [], order[0].box[2]
    for k, s in enumerate(order[1:], 1):
        gaps.append((s.box[0] - edge, k))
        edge = max(edge, s.box[2])
    for _, k in [g for g in sorted(gaps, reverse=True) if g[0] >= at_least * _height(strokes)][:n]:
        yield order[:k], order[k:]


def _formula(text: str) -> list[str] | None:
    """A reading that is one formula and nothing else -> its tokens; else None."""
    try:
        parts = split_page(text)
    except PageError:
        return None
    return parts[0][1].split() if len(parts) == 1 and parts[0][0] != "text" else None


def _outside_braces(tokens: list[str]) -> list[str]:
    """A formula's tokens that aren't in a fraction, a power, a limit or other braces."""
    out, depth = [], 0
    for t in tokens:
        depth += (t == "{") - (t == "}")
        if depth == 0 and t not in ("{", "}"):
            out.append(t)
    return out


def _relations(tokens: list[str]) -> int:
    """How many relations (=, <, \\equiv, ...) a formula has outside braces."""
    return sum(t in RELATIONS for t in _outside_braces(tokens))


def _side_by_side(strokes, text: str, predict) -> list[Line] | None:
    """Formulas written side by side on one row with a wide gap between (a step's substitutions, "u = sin x" and
    "du = cos x") read as one formula -> each on its own line: cut at the widest gaps of SIDE_GAP letter heights or
    more, kept where both sides then read as formulas with a relation of their own, the left not running on into
    the right (ending in a relation, an operator or a comma) and the right not going on from the left (starting
    with a relation). A comma outside braces makes the row one formula ("b = 12k + 5, k ∈ Z"; a cut can lose the
    comma at the end of the left side). None if it isn't such a row."""
    tokens = _formula(text)
    if not tokens or _relations(tokens) < 2 or "," in _outside_braces(tokens):
        return None
    for halves in _cuts(strokes, SIDE_GAP, 2):
        found = [_line(half, r) for half, r in zip(halves, _read(halves, predict))]
        left, right = (_formula(l.text) for l in found)
        if (left and right and _relations(left) and _relations(right)
                and left[-1] not in RELATIONS | BINARY | {","} and right[0] not in RELATIONS):
            return [line for l, half in zip(found, halves) for line in _side_by_side(half, l.text, predict) or [l]]
    return None


def _goes_on(text: str) -> bool:
    """A reading that starts with = or another relation: the next step of a chain."""
    try:
        parts = split_page(text)
    except PageError:
        return False
    tokens = parts[0][1].split() if parts and parts[0][0] != "text" else []
    return bool(tokens) and tokens[0] in RELATIONS


def read_lines(lines: list[list[PdfStroke]], predict) -> list[Line]:
    """Lines of strokes -> their readings, in reading order
    with columns of work side by side read one at a time (ink.column_order: a step written later under an
    earlier column joins it), side notes joined. A table is read a cell at a time into a Markdown table: in a
    truth table (most cells read T or F) each cell under the head is whichever of T and F the model finds
    likelier, a lone letter being easy to misread; in another (a pmf) each row's cells after its title are also
    read as one line (_row_image), and where that splits into as many cells, those readings are kept. A cell is
    unsure (Line.cells) as a line is, going by the reading or the choice that was kept. A problem
    label its first title starts with ("1. m") goes on a line before it. Two problems side by side found as one
    line are read as two (_two_problems), and so are formulas side by side with a wide gap (_side_by_side)."""
    out = []
    cells = lambda strokes: [c for row in strokes.rows for c in row if c] if isinstance(strokes, Table) else [strokes]
    readings = iter(_read([c for strokes in lines for c in cells(strokes)], predict))
    for strokes in lines:
        box = _union([s.box for s in strokes])
        if isinstance(strokes, Table):
            rows = [[next(readings) if c else ("", False) for c in row] for row in strokes.rows]
            unsure = {(r, j) for r, row in enumerate(rows) for j, (_, doubt) in enumerate(row) if doubt}
            rows = [[text for text, _ in row] for row in rows]

            def keep(r, j, text, doubt):
                rows[r][j] = text
                (unsure.add if doubt else unsure.discard)((r, j))

            body = [(r, j) for r in range(1, len(rows)) for j, c in enumerate(rows[r]) if strokes.rows[r][j]]
            if hasattr(predict, "choose") and sum(rows[r][j].strip("$ ") in ("T", "F") for r, j in body) >= 0.4 * len(body):
                images = [_image(strokes.rows[r][j]) for r, j in body]
                chosen = (predict.choose_doubts(images, ["T", "F"]) if hasattr(predict, "choose_doubts")
                          else [(v, False) for v in predict.choose(images, ["T", "F"])])
                for (r, j), (v, doubt) in zip(body, chosen):
                    keep(r, j, v, doubt)
            else:
                h = _height(strokes)
                for r, row in enumerate(strokes.rows):
                    values = [j for j, c in enumerate(row) if j and c]
                    if len(values) < 2:
                        continue
                    (read, doubt), = _doubts([_row_image([row[j] for j in values], h)], predict)
                    for j, v in zip(values, _split_row(read, len(values)) or []):
                        keep(r, j, v, doubt)
                values = [re.sub(r"[\s$]", "", c) for row in rows for c in row[1:] if c]
                if len(rows) == 2 and sum(bool(NUMBER_CELL.fullmatch(v)) for v in values) < 0.6 * len(values):
                    # two rows of something else that lined up: lines after all
                    whole = [[s for c in row for s in c] for row in strokes.rows]
                    out += [_line(row, r) for row, r in zip(whole, _read(whole, predict))]
                    continue
            m = LABEL.match(rows[0][0])
            if m and rows[0][0][m.end():m.end() + 1] in (" ", ""):
                out.append(Line(m.group(), box))
                rows[0][0] = rows[0][0][m.end():].strip()
            out.append(Line(markdown_table(rows), box, bool(unsure), frozenset(unsure)))
        else:
            line = _line(strokes, next(readings))
            out += _two_problems(strokes, line.text, predict) or _side_by_side(strokes, line.text, predict) or [line]
    h = _height([s for strokes in lines for s in strokes])
    if lines and isinstance(lines[0][0], Blob):  # not in writing order
        out = [out[k] for k in scan_order([l.box for l in out], h,
                                          {k for k, l in enumerate(out) if l.text.lstrip().startswith("(")})]
    out = [out[k] for k in column_order([l.box for l in out], h, {k for k, l in enumerate(out) if _goes_on(l.text)},
                                        {k for k, l in enumerate(out) if LABEL.match(l.text.lstrip())})]
    return join_side_notes(out)


def read_page(page, predict) -> list[Line]:
    """A page's lines of writing, read, in reading order, and its drawings (find_drawings), each a line "[figure]"
    where it sits. Lines cut by a page break are left out (read_note reads them whole)."""
    strokes = page_strokes(page)
    found = find_drawings(strokes, {i for idx, _ in find_tables(strokes) for i in idx})
    drawn = {i for idx, _ in found for i in idx}
    ink = [line for line in ink_lines([s for i, s in enumerate(strokes) if i not in drawn])
           if not any(s.clipped for s in line)]
    lines = read_lines(ink, predict)
    for _, box in sorted(found, key=lambda d: d[1][1], reverse=True):
        at = next((k for k, l in enumerate(lines) if l.box[1] >= box[1]), len(lines))
        lines.insert(at, Line("[figure]", box))
    return lines


def typed_lines(page) -> list[Line]:
    """The lines of the page's text layer (typed text: OneNote's title, date, footer, attachment names), y down."""
    tp = page.get_textpage()
    height = page.get_height()
    out, chars, boxes = [], [], []

    def flush():
        text = " ".join("".join(chars).split())
        if text and boxes:
            out.append(Line(text, _union(boxes)))
        chars.clear()
        boxes.clear()

    for i in range(tp.count_chars()):
        c = tp.get_text_range(i, 1)
        if c in ("\r", "\n"):
            flush()
            continue
        chars.append(c)
        left, bottom, right, top = tp.get_charbox(i)
        if right > left:
            boxes.append((left, height - top, right, height - bottom))
    flush()
    return out


def group_notes(pdf, pages: list[int]) -> list[list[int]]:
    """Page numbers -> the notes they belong to: a note starts on a page with a typed date (OneNote's first page
    of a note) or where the given pages skip one."""
    notes = []
    for n in pages:
        starts = DATE.search(pdf[n - 1].get_textpage().get_text_range())
        if not notes or starts or n != notes[-1][-1] + 1:
            notes.append([n])
        else:
            notes[-1].append(n)
    return notes


def _shifted(s: PdfStroke, dy: float) -> PdfStroke:
    return replace(s, outlines=[q + [0.0, dy] for q in s.outlines],
                   box=(s.box[0], s.box[1] + dy, s.box[2], s.box[3] + dy), clipped=False)


def _overlap(a: list[PdfStroke], b: list[PdfStroke]) -> tuple[float, dict]:
    """Strokes of page a drawn again on page b (the same outline, moved up the same distance) -> that distance and
    {index in b: index in a} of the copies; PAGE_SHIFT and none when fewer than 3 agree."""
    by_size = {}
    for j, t in enumerate(b):
        by_size.setdefault(sum(len(q) for q in t.outlines), []).append(j)
    found = {}
    for i, s in enumerate(a):
        pa = np.concatenate(s.outlines)
        for j in by_size.get(len(pa), []):
            d = np.concatenate(b[j].outlines) - pa
            if np.abs(d - d[0]).max() < 0.05 and abs(d[0][0]) < 0.05:
                found.setdefault(round(-float(d[0][1]), 1), {})[j] = i
    shift, copies = max(found.items(), key=lambda kv: len(kv[1]), default=(PAGE_SHIFT, {}))
    return (shift, copies) if len(copies) >= 3 else (PAGE_SHIFT, {})


def _rows_meet(a: list[PdfStroke], b: list[PdfStroke]) -> bool:
    (_, ay0, _, ay1), (_, by0, _, by1) = _union([s.box for s in a]), _union([s.box for s in b])
    return min(ay1, by1) > max(ay0, by0)


def note_lines(pages: list[list[PdfStroke]]) -> tuple[list[list[PdfStroke]], list[float]]:
    """A note's pages of strokes -> its lines of writing in reading order, in one frame (each page moved down below
    the last), and how far down each page went. Lines are found a page at a time (each page's own letter height),
    leaving out a page's copies of strokes from the page above, so a line drawn on both is read once. A line cut
    by a break reaches past it (its strokes are whole, only drawn clipped): the lines on either side that share
    rows with it are found again from their strokes together, which reads it whole."""
    out, offsets, offset, above = [], [], 0.0, []  # above: indices in out of the previous page's lines
    for k, strokes in enumerate(pages):
        copies = {}
        if k:
            if pages[k - 1] and isinstance(pages[k - 1][0], Blob):  # sheets of paper: nothing goes on across them
                shift = max(s.box[3] for s in pages[k - 1]) + 1.0
            else:
                shift, copies = _overlap(pages[k - 1], strokes)
            offset += shift
        offsets.append(offset)
        kept = [_shifted(s, offset) for i, s in enumerate(strokes) if i not in copies]
        lines = ink_lines(kept)
        old = [m for m in above if any(_rows_meet(out[m], l) for l in lines)]
        new = [l for l in lines if any(_rows_meet(out[m], l) for m in above)]
        if old:
            pooled = [s for m in old for s in out[m]] + [s for l in new for s in l]
            found = ink_lines(pooled)
            out = out[:old[0]] + found + [l for m, l in enumerate(out[old[0]:], old[0]) if m not in old]
            lines = [l for l in lines if not any(l is n for n in new)]
        above = list(range(len(out), len(out) + len(lines)))
        out += lines
    return out, offsets


def _escape(line: str) -> str:
    """Keep Markdown from reading a written line as a list item, heading or quote: "40. For" -> "40\\. For"."""
    m = re.match(r"(\d+)([.)])(\s|$)", line)
    if m:
        return m.group(1) + "\\" + line[len(m.group(1)):]
    if re.match(r"([-+*]|#+|>)(\s|$)", line):
        return "\\" + line
    return line


def _continues(prev: str, line: str) -> bool:
    """A sentence wrapped onto the next line: it goes on in lowercase, and neither line is a display formula or
    a picture."""
    return (not prev.startswith(("$$", "![", "#")) and not line.startswith("$$")
            and line[:1].islower() and not ITEM.match(line))


def latex(tokens: list[str]) -> str:
    """The model's LaTeX, one token per space-separated piece, -> source as a person writes it: x^2, \\frac{1}{2},
    \\int_0^1 2^x dx, spaces around relations and binary operators. An evaluation bar (| with limits, not closing
    an absolute value) becomes \\Big|, and a matrix's brackets are as tall as it is."""
    tokens = bracketed(" ".join(tokens)).split()
    toks, k, open_abs = [], 0, False
    while k < len(tokens):
        t, nxt = tokens[k], tokens[k + 1] if k + 1 < len(tokens) else ""
        if t == "|":
            if nxt not in ("_", "^"):
                open_abs = not open_abs
            elif open_abs:
                open_abs = False
            else:
                t = r"\Big|"
        if (t in ("^", "_") and nxt == "{" and k + 3 < len(tokens) and tokens[k + 3] == "}"
                and (len(tokens[k + 2]) == 1 and tokens[k + 2] not in "{}" or WORD.fullmatch(tokens[k + 2]))):
            toks.append(t + tokens[k + 2])  # x ^ { 2 } -> x^2
            k += 4
            continue
        toks.append(t)
        k += 1
    s = ""
    for k, t in enumerate(toks):
        prev = toks[k - 1] if k else None
        unary = t in ("-", "+") and (prev is None or prev in RELATIONS | BINARY | {"{", "(", "[", "&", ","})
        if t == "&":
            s = s.rstrip() + " &"
        elif t in RELATIONS and prev == "&":
            s += t + " "
        elif t in RELATIONS | BINARY and not unary:
            s = s.rstrip() + f" {t} "
        elif t == ",":
            s = s.rstrip() + ", "
        elif t == r"\\":
            s = s.rstrip() + r" \\ "
        elif t[:1].isalnum() and (re.search(r"\\[a-zA-Z]+$", s) or prev and prev[:1] in "^_" and len(prev) > 1):
            s += " " + t  # \ln 2, and \int_0^1 2^x rather than \int_0^12^x
        else:
            s += t
    return s.strip()


def _align_at(tokens: list[str]) -> int | None:
    """Where a display row aligns with the rest of its solution: its first relation outside any brackets (a row
    may also start with \\rightarrow, continuing the row above)."""
    depth = 0
    for i, t in enumerate(tokens):
        if t in ("{", "(", "[", r"\{"):
            depth += 1
        elif t in ("}", ")", "]", r"\}"):
            depth -= 1
        elif depth == 0 and (t in RELATIONS or i == 0 and t == r"\rightarrow"):
            return i
    return None


def _text(words: str) -> str:
    return "\\text{" + re.sub(r"([{}&%#_$])", r"\\\1", words) + "}"


def _doubt(source: str, unsure: bool) -> str:
    """A formula's source, colored to be checked if unsure: every cell of an aligned row, a cell ending a color."""
    return DOUBT + " " + source.replace("&", "&" + DOUBT + " ") if unsure else source


def _aligned(rows: list[tuple[list[str], int | None, str | None, bool]]) -> str:
    """Rows (tokens, where the row aligns or None, reason or None, unsure) -> one centered block aligned at the
    relations, reasons in a column of their own; one row without a reason as it is."""
    if len(rows) == 1 and not rows[0][2]:
        return "$$\n" + _doubt(latex(rows[0][0]), rows[0][3]) + "\n$$"
    out = []
    for t, i, reason, unsure in rows:
        line = _doubt(latex(t[:i] + ["&"] + t[i:] if i is not None else t + ["&"]), unsure)
        if reason:
            line += " && " + _text(reason)
        out.append(line)
    return "$$\n\\begin{aligned}\n" + " \\\\\n".join(out) + "\n\\end{aligned}\n$$"


def _steps(steps: list[tuple[str, list[str], str, bool]]) -> str:
    """A proof's steps (number or "", tokens, reason, unsure) -> one centered table: the numbers, the statements
    lined up on their left, the reasons in a column of their own."""
    rows = [(_text(n) + "\\quad " if n else "") + "& " + _doubt(latex(t), unsure) + " && " + _text(reason)
            for n, t, reason, unsure in steps]
    return "$$\n\\begin{aligned}\n" + " \\\\\n".join(rows) + "\n\\end{aligned}\n$$"


def _substitution(t: list[str]) -> bool:
    """A row like "u = \\cos x" or "du = -\\sin x": a substitution noted beside a solution's steps."""
    i = _align_at(t)
    return bool(i) and t[i] == "=" and re.fullmatch(r"d?[a-z]", "".join(t[:i])) is not None


def _display(rows: list[tuple[list[str], str | None, bool]]) -> str:
    """A solution's display rows (tokens, reason or None, unsure) -> centered blocks: the rows aligned at their
    first relation, a row without one joined to the "= ..." row under it as in typeset solutions ("expr &= a \\\\
    &= b") or else centered by itself (nothing goes on from it), reasons such as "(De Morgan's Law)" in a column of
    their own; rows with no relation at all are just centered, together. A substitution written between two steps
    of a chain ("du = -\\sin x" before "= -\\int ...") goes after the block, the chain unbroken. An unsure row is
    colored (DOUBT), and so is one it is joined to."""
    aside, kept = [], []
    for k, row in enumerate(rows):
        after = next((t for t, *_ in rows[k + 1:] if not _substitution(t)), None)
        (aside if kept and _substitution(row[0]) and after and after[0] == "=" else kept).append(row)
    if aside:
        return _display(kept) + "\n\n" + _display(aside)
    joined = []  # (tokens, where the row aligns or None, reason or None, unsure)
    for t, reason, unsure in rows:
        i = _align_at(t)
        if joined and joined[-1][1] is None and i == 0 and not (joined[-1][2] and reason):
            first, _, why, doubt = joined.pop()
            t, i, reason, unsure = first + t, len(first), reason or why, unsure or doubt
        joined.append((t, i, reason, unsure))
    if len(joined) > 1 and all(i is None and not reason for _, i, reason, _ in joined):
        return ("$$\n\\begin{gathered}\n" + " \\\\\n".join(_doubt(latex(t), unsure) for t, _, _, unsure in joined)
                + "\n\\end{gathered}\n$$")
    blocks, run = [], []
    for row in joined + [None]:
        if row is None or row[1] is None and not row[2]:
            if run:
                blocks.append(_aligned(run))
                run = []
            if row:
                blocks.append(_aligned([row]))
        else:
            run.append(row)
    return "\n\n".join(blocks)


def _inline(text: str, unsure: bool = False) -> str:
    """A written line with words: its math written compactly between $ signs (no space inside them), colored to be
    checked if unsure; without math to color, marked CHECK."""
    try:
        parts = split_page(text)
    except PageError:
        return text
    if unsure and all(k == "text" for k, _ in parts):
        return f"{text.rstrip()} {CHECK}".strip()
    return "".join(c if k == "text" else f"${_doubt(latex(c.split()), unsure)}$" if k == "inline"
                   else f"$${_doubt(latex(c.split()), unsure)}$$" for k, c in parts)


def _table(text: str, unsure: set) -> str:
    """A Markdown table (markdown_table) with its cells' math written compactly, those in unsure (row, column)
    marked to be checked."""
    lines = text.split("\n")
    for k, line in enumerate(lines):
        if k != 1:  # the rule under the head
            _, *cells, _ = re.split(r"(?<!\\)\|", line)
            r = max(k - 1, 0)
            lines[k] = "| " + " | ".join(_inline(c.strip(), (r, j) in unsure) for j, c in enumerate(cells)) + " |"
    return "\n".join(lines)


def _label_out(text: str) -> str:
    """A problem label the model read into the formula that starts a line ("$ a ) : Q ( 1 , 2 ) $", "4. $ 1 2 ) x $",
    "$$ 1 4 . 2 5 x ^ { 2 } $$" for "14. 25x^2") -> moved in front of it, as words: "a) $Q ( 1 , 2 )$". A label
    read "12," before a formula -> "12."."""
    text = re.sub(r"^(\d+),(?= \$)", r"\1.", text)
    try:
        parts = split_page(text)
    except PageError:
        return text
    i = next((j for j, (k, _) in enumerate(parts) if k != "text"), None)
    if i is None or i == 1 and not LABEL.fullmatch(parts[0][1].strip()):
        return text
    math, labels = " ".join(parts[i][1].split()), []
    while m := LEAD_LABEL.match(math):
        labels.append(m.group().replace(" ", "").removesuffix(":"))
        math = math[m.end():].strip()
    if not labels:
        return text
    d = "$$" if parts[i][0] == "display" else "$"
    start = text.index(d)
    head = [parts[0][1].strip()] if i == 1 else []
    body = [d + math + d] if math else []
    return " ".join(head + labels + body) + text[start + 2 * len(d) + len(parts[i][1]):]


def _kind(text: str):
    """A written line -> ("display", (tokens, reason)) for a formula alone or followed by a reason in parentheses,
    ("label", (label, tokens)) for a problem label alone or followed by a formula (tokens [] when alone),
    ("step", (label, tokens, reason)) for a numbered step of a proof ("2. $p \\vee q$ (premise a)"), or
    ("text", None)."""
    try:
        parts = [(k, c) for k, c in split_page(text) if k != "text" or c.strip()]
    except PageError:
        return "text", None
    reason = parts[-1][1].strip() if parts and parts[-1][0] == "text" and re.fullmatch(r"\(.*\)", parts[-1][1].strip()) else None
    if len(parts) == 1 and parts[0][0] != "text":
        return "display", (parts[0][1].split(), None)
    if len(parts) == 2 and parts[0][0] != "text" and reason:
        return "display", (parts[0][1].split(), reason)
    head = parts[0][1].strip() if parts and parts[0][0] == "text" else ""
    if len(parts) <= 2 and LABEL.fullmatch(head):
        return "label", (head, parts[1][1].split() if len(parts) == 2 else [])
    if len(parts) == 3 and LABEL.fullmatch(head) and parts[1][0] != "text" and reason:
        return "step", (head, parts[1][1].split(), reason)
    return "text", None


def _words(text: str, unsure: bool = False) -> str:
    """A written line of words, starting a paragraph: a problem label it starts with in bold like those above
    formulas ("**3.** No"), and kept from reading as a Markdown list item, heading or quote."""
    m = LABEL.match(text)
    if m and text[m.end():m.end() + 1] == " ":
        return f"**{m.group()}** " + _inline(text[m.end():].strip(), unsure)
    return _escape(_inline(text, unsure))


def to_markdown(title: str | None, date: str | None, lines: list[str], unsure=frozenset()) -> str:
    """A note -> Markdown laid out like a typeset solution: the title as a heading and the date under it; words
    left-aligned, each written line a paragraph of its own except that a wrapped sentence stays one; formulas
    displayed and centered, consecutive ones (one solution's steps) in one block aligned at their relations; a
    problem label in bold, before a formula on a line of its own above it; a proof's numbered steps with their
    reasons one table. The math of the lines numbered in unsure is colored (DOUBT), to be checked, words alone are
    marked CHECK; a table's cells are in it one by one, as (line, row, column)."""
    blocks = [f"# {title or date or 'Untitled'}"] + ([f"*{date}*"] if title and date else [])
    rows, steps, para, last = [], [], [], None  # pending display rows, proof steps, paragraph lines; para's last line

    def flush():
        if para:
            blocks.append("\n".join(para))
            para.clear()
        if rows:
            blocks.append(_display(rows))
            rows.clear()
        if steps:
            blocks.append(_steps(steps))
            steps.clear()

    for n, text in enumerate(lines):
        if text.startswith("|"):  # a table, already Markdown
            flush()
            blocks.append(_table(text, {u[1:] for u in unsure if isinstance(u, tuple) and u[0] == n}))
            continue
        doubt = n in unsure
        text = _label_out(text)
        kind, parts = _kind(text)
        if kind == "display" and steps and parts[1] and _align_at(parts[0]) is None:
            kind, parts = "step", ("", *parts)  # a proof's step without a number ("$\therefore \sim q$ (modus tollens)")
        if kind == "step":
            *problem, number = parts[0].split() or [""]  # "44) 1.": problem 44), step 1.
            if problem or not steps:
                flush()
            if problem:
                blocks.append(f"**{' '.join(problem)}**")
            steps.append((number, parts[1], parts[2], doubt))
        elif kind == "display":
            if para or steps or rows and _align_at(parts[0]) is None and _align_at(rows[-1][0]) == 0:
                flush()  # after words or a proof, or a new expression after a chain of = steps: a new solution
            rows.append((*parts, doubt))
        elif kind == "label":
            flush()
            blocks.append(f"**{parts[0]}**" + (f" {CHECK}" if doubt and not parts[1] else ""))
            if parts[1]:
                rows.append((parts[1], None, doubt))
        elif para and _continues(last, text):
            para.append(_inline(text, doubt))
            last = text
        else:
            flush()
            para.append(_words(text, doubt))
            last = text
    flush()
    return "\n\n".join(blocks) + "\n"


def _written(transcription: str) -> list[str]:
    """A page's transcription (page format) -> its lines as the reader writes them (line_label, a line all math
    displayed), a table's rows one line; [figure] / [table] left out, the note's pictures standing for drawings."""
    out, table = [], []
    for line in transcription.splitlines() + [""]:
        if line.lstrip().startswith("|"):
            table.append(line_label(line))
            continue
        if table:
            out.append("\n".join(table))
            table = []
        if line.strip() and line.strip() not in ("[figure]", "[table]"):
            out.append(as_display(line_label(line)))
    return out


def _shared_rows(a: str, b: str) -> int:
    """How many of table a's last rows table b starts with (the rows a page break cut both through)."""
    rows_a, rows_b = a.split("\n")[2:], b.split("\n")[2:]
    return max(k for k in range(min(len(rows_a), len(rows_b)) + 1) if rows_a[len(rows_a) - k:] == rows_b[:k])


def written_lines(found: list[Line], transcriptions: list[str]) -> list[Line]:
    """A note's lines as read (found, in reading order) -> its lines as transcribed, from its pages' transcriptions
    in order: aligned in order to the found lines (page.align), they take their places, a line not found going
    where the line before it is; a found line nothing is written for is left out (a stray mark). A line drawn where
    two pages overlap is transcribed on both: of two same lines at most two apart across a page break, the one
    further from its reading goes unless both were found, apart (two lines); two tables there sharing rows are one
    cut by the break, joined (a's head and rows, then b's past those they share)."""
    texts, page = [], []
    for p, transcription in enumerate(transcriptions):
        written = _written(transcription)
        texts += written
        page += [p] * len(written)
    at = [None] * len(texts)  # the found line each written one is aligned to
    for i, di, j, dj in align([l.text for l in found], texts):
        for t in range(dj if di else 0):
            at[j + t] = i + min(t, di - 1)
    far = [1.0 if m is None else Levenshtein.normalized_distance(comparable(found[m].text), comparable(t))
           for m, t in zip(at, texts)]
    keep = [True] * len(texts)
    for j in range(len(texts)):
        for k in (j + 1, j + 2):
            if k >= len(texts) or page[k] == page[j] or not (keep[j] and keep[k]):
                continue
            if texts[j].startswith("|") and texts[k].startswith("|"):
                if shared := _shared_rows(texts[j], texts[k]):  # one table cut by the break: joined at k
                    texts[k] = "\n".join(texts[j].split("\n") + texts[k].split("\n")[2 + shared:])
                    if far[j] < far[k]:
                        at[k] = at[j]
                    keep[j] = False
                continue
            if comparable(texts[j]) != comparable(texts[k]) or max(far[j], far[k]) <= FAR and at[j] != at[k]:
                continue
            keep[j if far[j] >= far[k] else k] = False
    boxes = [found[m].box if m is not None else None for m in at]
    out, box = [], next((b for b in boxes if b), (0.0, 0.0, 0.0, 0.0))
    for text, b, k in zip(texts, boxes, keep):
        box = b or box
        if k:
            out.append(Line(text, box))
    return out


def read_note(pdf, pages: list[int], predict, assets: Path, link: str,
              labels: dict[int, str] | None = None) -> tuple[str | None, str]:
    """A note's pages -> (title, Markdown). Printouts and other pictures are saved to `assets` as 1.png, 2.png, ...
    and linked as `link`/1.png where they sit, and so are drawings (find_drawings) with a picture they are drawn
    over; an attached file (its icon, its name typed under it) as a line naming it, the file not being in the PDF.
    With labels ({page number: transcription in the page format}) for every page of the note with writing, its
    lines are the transcribed ones, the reading only placing them (written_lines). Of a page that is a scan, only
    the writing and the drawings are taken: its picture is the page itself, its typed text a scanner's own reading."""
    strokes, drawings, scans = [], [], set()  # each page's strokes that are writing; its drawings' boxes
    for n in pages:
        ink = page_strokes(pdf[n - 1])
        if ink and isinstance(ink[0], Blob):
            scans.add(n)
        found = find_drawings(ink, {i for idx, _ in find_tables(ink) for i in idx})
        drawn = {i for idx, _ in found for i in idx}
        strokes.append([s for i, s in enumerate(ink) if i not in drawn])
        drawings.append([box for _, box in found])
    ink, offsets = note_lines(strokes)
    placed, head = [], []  # pictures and typed lines, placed by position; the first page's top typed lines

    def save(im, box, dy):
        assets.mkdir(parents=True, exist_ok=True)
        name = f"{sum(t.startswith('![') for t, _ in placed) + 1}.png"
        im.save(assets / name)
        placed.append((f"![]({link}/{name})", (box[0], box[1] + dy, box[2], box[3] + dy)))

    for k, (n, dy) in enumerate(zip(pages, offsets)):
        page = pdf[n - 1]
        icons = []
        for obj in page.get_objects(max_depth=5):
            if obj.type != pdfium_c.FPDF_PAGEOBJ_IMAGE or n in scans:
                continue
            left, bottom, right, top = obj.get_bounds()
            box = (left, page.get_height() - top, right, page.get_height() - bottom)
            if right - left < ICON and top - bottom < ICON:
                icons.append(box)
                continue
            under = [j for j, d in enumerate(drawings[k]) if d[0] < box[2] and box[0] < d[2] and d[1] < box[3] and box[1] < d[3]]
            if under:  # drawn over: saved with its drawing
                drawings[k][under[0]] = _union([drawings[k][under[0]], box])
            else:
                save(obj.get_bitmap(render=True).to_pil(), box, dy)
        for box in drawings[k]:
            x0, y0, x1, y1 = box[0] - 4, box[1] - 4, box[2] + 4, box[3] + 4
            save(page.render(scale=2).to_pil().crop((int(2 * x0), int(2 * y0), int(2 * x1), int(2 * y1))), box, dy)
        names = [[] for _ in icons]
        for t in typed_lines(page) if n not in scans else []:
            x0, y0, x1, _ = t.box
            if y0 > page.get_height() - FOOTER:
                continue
            under = [j for j, i in enumerate(icons) if i[0] - 30 <= x1 and x0 <= i[2] + 30 and 0 <= y0 - i[3] <= 40]
            if under:
                names[under[0]].append(t)  # an attachment's name, wrapped onto lines of its own
            elif k == 0 and (DATE.search(t.text) or y0 < 60):
                head.append(t)
            else:
                placed.append((t.text, (t.box[0], y0 + dy, t.box[2], t.box[3] + dy)))
        for (x0, y0, x1, y1), name in zip(icons, names):
            name = "".join(t.text for t in sorted(name, key=lambda t: t.box[1]))
            placed.append((f"*Attached file: {name}*" if name else "*Attached file*", (x0, y0 + dy, x1, y1 + dy)))
    date = next((t.text for t in head if DATE.search(t.text)), None)
    title = " ".join(t.text for t in sorted(head, key=lambda t: t.box[1]) if not DATE.search(t.text)) or None

    labelled = labels is not None and all(n in labels for n, s in zip(pages, strokes) if s)
    lines = read_lines(ink, getattr(predict, "unchecked", predict) if labelled else predict)  # labels are never unsure
    if labelled:
        lines = written_lines(lines, [labels[n] for n in pages if n in labels])
    for text, box in sorted(placed, key=lambda p: p[1][1], reverse=True):
        at = next((k for k, l in enumerate(lines) if l.box[1] >= box[1]), len(lines))
        lines.insert(at, Line(text, box))
    unsure = {k for k, l in enumerate(lines) if l.unsure} | {(k, *c) for k, l in enumerate(lines) for c in l.cells}
    return title, to_markdown(title, date, [l.text for l in lines], unsure)
