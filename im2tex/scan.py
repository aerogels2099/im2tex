"""Handwriting on a scanned page -> pen strokes for the line finder and the reader made for vector ink (ink.py,
pdf_notes.py). Ink is told from paper by how dark it is next to the paper around it; each connected blob of ink
stands for a stroke. A scan doesn't say in which order it was written, so the blobs are put in rows first
(find_rows), and the line finder starts from those instead of the writing order."""
from dataclasses import dataclass, replace

import numpy as np
import pypdfium2.raw as pdfium_c
from PIL import Image, ImageDraw
from scipy import ndimage

from im2tex.ink import PdfStroke

LONG_SIDE = 2400  # pixels a scan is shrunk to if larger: about 200 dpi for a letter page
PEN = 26  # pixels: marks thinner than this can be writing
FAINT, SURE = 0.3, 0.4  # ink: this much of the page's ink's darkness, where it touches some this dark
OFF, FAR, STACK = 4.0, 5.5, 1.5  # joining rows (find_rows), in letter heights
COLUMN_GAP = 0.3  # letter heights between two columns of lines (scan_order)
CHAR_PX = 32.0  # the median blob is drawn this large: a little more than a stroke in ink.render_ink, as strokes touch
THICK = 5.0  # a blob this many times thicker than the page's pen is a shadow or a dark border, not writing
SCAN = 0.8  # a picture covering this much of a page without ink is a scan of it, not a picture on it
BAR_W, TERM, LIMIT = 0.9, 0.8, 0.7  # a fraction's bar: this wide, its terms this close; an integral's limits this
RULES, SPAN, EVEN = 4, 0.5, 0.12  # ruled paper: this many lines this much of the page long, their gaps this even
MARGIN = 0.8  # on ruled paper a line down this much of the page is its margin
STRIP = 32  # pixels: a rule is followed across the page in steps this wide, so it may tilt or bend
TALL = 3.0  # a blob taller than this (an integral sign, a brace) is no term or limit itself
BRACKET, BENT = (3.0, 25.0), 0.015  # a matrix's bracket: this tall, its ends this far (of its height) left or right


@dataclass
class Blob(PdfStroke):
    """A stroke as a scan has it. outlines: the points of its edge."""
    pixels: np.ndarray = None  # 1 paper to 0 ink, only this blob's
    at: tuple = (0, 0)  # the pixels' top left corner on the page, in pixels
    scale: float = 1.0  # pt per pixel
    row: int = -1


def ink_darkness(gray: np.ndarray) -> np.ndarray:
    """A page (0 black to 255 white) -> how much darker than the paper around it each pixel is, 0 to 1. Paper is
    what is left when dark marks thinner than PEN are filled in, so a shadow or a dark border counts as paper."""
    h, w = gray.shape
    small = np.asarray(Image.fromarray(gray).resize((w // 2, h // 2), Image.BOX))
    paper = ndimage.gaussian_filter(ndimage.grey_closing(small, size=(PEN // 2, PEN // 2)).astype(np.float32), 4)
    paper = np.maximum(paper, 0.3 * np.median(paper))
    paper = np.asarray(Image.fromarray(paper).resize((w, h), Image.BILINEAR))
    return np.clip(1 - gray / paper, 0, 1)


def _long_lines(mask: np.ndarray, span: float) -> list[np.ndarray]:
    """Lines running at least span of the way across a page's ink: the row each one is in, at every column."""
    n = mask.shape[1] // STRIP
    near = ndimage.maximum_filter1d(mask, 3, axis=0)  # a tilted line leaves its row within a strip
    full = np.stack([near[:, max(k - 1, 0) * STRIP:(k + 2) * STRIP].mean(1) for k in range(n)], 1) > 0.75
    found = []  # each strip's flat pieces of ink: [top, bottom, taken]
    for k in range(n):
        edges = np.flatnonzero(np.diff(np.pad(full[:, k].astype(np.int8), 1)))
        found.append([[a, b - 1, False] for a, b in zip(edges[::2], edges[1::2]) if b - a <= PEN / 2])
    lines = []
    for k in range(n):
        for piece in found[k]:
            if piece[2]:
                continue
            xs, ys = [k], [(piece[0] + piece[1]) / 2]
            slope = lambda a, b: (ys[b] - ys[a]) / max(xs[b] - xs[a], 1)
            for j in range(k + 1, n):
                y = ys[-1] + slope(-min(len(xs), 9), -1) * (j - xs[-1])
                best = min((p for p in found[j] if not p[2] and p[0] - 3 <= y <= p[1] + 3),
                           key=lambda p: abs(p[0] + p[1] - 2 * y), default=None)
                if best:
                    best[2] = True
                    xs.append(j)
                    ys.append(np.clip((best[0] + best[1]) / 2, y - 1.5, y + 1.5))  # a bar beside it can widen it
            if len(xs) >= span * n:
                m = min(len(xs), 9) - 1
                ys = [ys[0] - slope(0, m) * (xs[0] + 1), *ys, ys[-1] + slope(-m - 1, -1) * (n + 1 - xs[-1])]
                at = (np.array([-1, *xs, n + 1]) + 0.5) * STRIP
                lines.append(np.interp(np.arange(mask.shape[1]), at, ys).round().astype(int))
    return lines


def _evenly(lines: list[np.ndarray]) -> bool:
    """Whether lines are as many and as evenly spaced as those printed on ruled paper (one may be missing)."""
    if len(lines) < RULES:
        return False
    gaps = np.diff(sorted(np.median(y) for y in lines))
    steps = gaps / np.median(gaps)
    return (np.abs(steps - np.round(steps)) <= EVEN).mean() >= 0.7


def _erase(dark: np.ndarray, mask: np.ndarray, lines: list[np.ndarray], pen: float) -> np.ndarray:
    """dark without the lines printed across it, but where the pen crosses, touches or follows them: there the ink is
    thicker than the line, or as dark as the pen (`pen`) where the line is lighter."""
    h, w = mask.shape
    rows, x_all = np.arange(h)[:, None], np.arange(w)
    top = np.maximum.accumulate(np.where(mask, -1, rows), 0) + 1  # of the ink above and below each pixel
    end = np.minimum.accumulate(np.where(mask, h, rows)[::-1], 0)[::-1]
    out = dark.copy()
    for line in lines:
        tries = np.stack([np.clip(line + d, 0, h - 1) for d in (0, -1, 1, -2, 2)])
        on = mask[tries, x_all]
        x, y = x_all[on.any(0)], tries[on.argmax(0), x_all][on.any(0)]
        a, b = top[y, x], end[y, x]
        level = dark[tries[:, x], x].max(0)
        thick, usual = (ndimage.median_filter(v, w // 2, mode="nearest") for v in (b - a, level))  # they vary
        written = (b - a > 1.5 * thick + 1) | (usual < 0.8 * pen) & (level > (usual + pen) / 2)
        written = ndimage.binary_opening(written, np.ones(3))  # a pen is wider than that
        along = ndimage.binary_opening(written, np.ones(PEN // 2))  # a fraction's bar on the line, in pieces
        written |= ndimage.binary_closing(np.pad(along, PEN), np.ones(PEN))[PEN:-PEN]
        for i, j, k in zip(x[~written], a[~written], b[~written]):
            if k - j <= PEN / 2:
                out[j:k, i] = 0
    return out


def _without_rules(dark: np.ndarray, ink: float) -> np.ndarray:
    """ink_darkness of a page on ruled or grid paper -> the same without the lines printed on it. Paper is ruled if
    long lines cross it evenly spaced; other pages, and a few long lines drawn by hand, are left as they are."""
    mask = dark > FAINT * ink
    across, down = _long_lines(mask, SPAN), _long_lines(mask.T, SPAN)
    ruled, grid = _evenly(across), _evenly(down)
    if ruled and not grid:
        down = _long_lines(mask.T, MARGIN)
    if not ruled and not grid:
        return dark
    across, down = across if ruled else [], down if ruled or grid else []
    rest = dark.copy()
    for lines, part in ((across, rest), (down, rest.T)):
        for line in lines:
            for d in range(-4, 5):
                part[np.clip(line + d, 0, len(part) - 1), np.arange(len(line))] = 0
    pen = np.percentile(rest[rest > FAINT * ink], 90) if (rest > FAINT * ink).any() else ink
    dark = _erase(dark, mask, across, pen)
    return _erase(dark.T, dark.T > FAINT * ink, down, pen).T


def find_blobs(gray: np.ndarray, scale: float) -> list[Blob]:
    """The connected blobs of ink on a page, specks, shadows, the lines of ruled paper and what the page's edge cuts (a
    dark border) left out.
    Writing on the other side showing through is faint all over, so it has no pixel dark enough."""
    dark = ink_darkness(gray)
    if not (dark > 0.25).any():
        return []
    ink = float(np.percentile(dark[dark > 0.25], 90))
    dark = _without_rules(dark, ink)
    if not (dark > 0.25).any():
        return []
    ink = float(np.percentile(dark[dark > 0.25], 90))
    labels, _ = ndimage.label(dark > FAINT * ink, np.ones((3, 3)))
    sure = np.unique(labels[dark > SURE * ink])
    out, thickness = [], []
    boxes = ndimage.find_objects(labels)
    for k in sure[sure > 0]:
        ys, xs = boxes[k - 1]
        mask = labels[ys, xs] == k
        if mask.sum() < 12:
            continue
        if ys.start == 0 or xs.start == 0 or ys.stop == gray.shape[0] or xs.stop == gray.shape[1]:
            continue
        edge = np.argwhere(mask & ~ndimage.binary_erosion(mask))[:, ::-1] + 0.5
        points = (edge + [xs.start, ys.start]) * scale
        pixels = np.where(mask, 1 - np.clip(dark[ys, xs] / ink, 0, 1), 1.0)
        box = tuple(v * scale for v in (xs.start, ys.start, xs.stop, ys.stop))
        out.append(Blob([points], box, False, pixels, (xs.start, ys.start), scale))
        thickness.append(ndimage.distance_transform_cdt(np.pad(mask, 1), "chessboard").max())
    pen = np.median(thickness) if out else 0
    return [b for b, t in zip(out, thickness) if t < THICK * pen]


def _brackets(blobs: list[Blob], b: np.ndarray, h: float) -> list[tuple[int, int]]:
    """Pairs of tall brackets, or of lines around a determinant, side by side and as tall: what is between them is
    a matrix. A bracket is told from its middle, which is left of its ends in ( and [, right of them in ) and ]."""
    w, t = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    side = {}  # 1 opens, -1 closes, 0 either
    for i in np.flatnonzero((t >= BRACKET[0] * h) & (t <= BRACKET[1] * h) & (w <= 0.4 * t)):
        ink = 1 - blobs[i].pixels
        rows = ink.sum(1)
        x = (ink * np.arange(ink.shape[1])).sum(1) / np.maximum(rows, 1e-6)
        x = np.interp(np.arange(len(x)), np.flatnonzero(rows > 0), x[rows > 0])
        n = max(len(x) // 12, 1)
        bend = ((x[:n].mean() + x[-n:].mean()) / 2 - x[len(x) // 3:-(len(x) // 3)].mean()) / len(x)
        side[i] = int(np.sign(bend)) if abs(bend) >= BENT and w[i] >= 0.08 * t[i] else 0  # (a leaning line)
    pairs, used = [], set()
    for i in sorted(side, key=lambda i: b[i, 0]):
        right = [j for j in side if b[j, 0] > b[i, 2] and side[j] <= 0 and j not in used
                 and min(b[i, 3], b[j, 3]) - max(b[i, 1], b[j, 1]) >= 0.7 * max(t[i], t[j])
                 and (side[i] or side[j] or b[j, 0] - b[i, 2] <= 3 * t[i])]  # (two integral signs are further apart)
        if side[i] >= 0 and i not in used and right:  # a line between ( and ) is a matrix's own
            j = min(right, key=lambda j: (side[i] > 0 and side[j] == 0, b[j, 0]))
            pairs.append((i, j))
            used |= {i, j}
    return pairs


def _units(blobs: list[Blob], b: np.ndarray, h: float) -> list[list[int]]:
    """Blobs and their boxes -> groups that belong together whatever row they are near: a matrix with its brackets,
    a fraction's bar with what is right above and below it, an integral sign or a sum with its limits."""
    root = list(range(len(b)))

    def find(k):
        while root[k] != k:
            k = root[k]
        return k

    w, t, x = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1], (b[:, 0] + b[:, 2]) / 2
    y, pairs = (b[:, 1] + b[:, 3]) / 2, _brackets(blobs, b, h)
    for i, j in pairs:
        top, bottom = min(b[i, 1], b[j, 1]), max(b[i, 3], b[j, 3])
        for k in np.flatnonzero((x >= b[i, 0]) & (x <= b[j, 2]) & (y >= top) & (y <= bottom)):
            root[find(k)] = find(i)
    paired = {i for p in pairs for i in p}
    flat = (w >= 0.5 * h) & (t <= 0.35 * w)
    for i in range(len(b)):
        bar, sign = flat[i] and w[i] >= BAR_W * h, t[i] >= 1.8 * h and w[i] <= 0.6 * t[i] and i not in paired
        if not bar and not sign:
            continue
        side, reach = (0.2, TERM) if bar else (0.6, LIMIT)
        over = (x >= b[i, 0] - side * h) & (x <= b[i, 2] + side * h) & ~flat & (t <= TALL * h)
        up = np.flatnonzero(over & (b[:, 3] <= b[i, 1] + 0.3 * h) & (b[i, 1] - b[:, 3] <= reach * h))
        down = np.flatnonzero(over & (b[:, 1] >= b[i, 3] - 0.3 * h) & (b[:, 1] - b[i, 3] <= reach * h))
        if len(up) and len(down):
            for j in (*up, *down):
                root[find(j)] = find(i)
    groups = {}
    for i in range(len(b)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _stacked(a: np.ndarray, b: np.ndarray) -> float:
    """How much of two groups' width (their units' boxes) lies one above the other: two rows of writing."""
    wide = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    apart = np.maximum(a[:, None, 1], b[None, :, 1]) - np.minimum(a[:, None, 3], b[None, :, 3])
    return float(np.where(apart > 0, np.clip(wide, 0, None), 0).sum())


def find_rows(blobs: list[Blob]) -> list[Blob]:
    """Blobs in an order to stand for the writing order: row by row, top to bottom, each left to right, with the row
    each is in. Units (_units) join into rows nearest first: how far apart they are across, and, counted OFF times,
    how far up or down (0 where one's height is within the other's). Two rows don't join where more than STACK
    of them would lie one above the other, so close lines stay apart and an exponent goes to its own line."""
    if not blobs:
        return []
    boxes = np.array([s.box for s in blobs])
    heights = boxes[:, 3] - boxes[:, 1]
    h = float(np.median(heights[heights > 1.0])) if (heights > 1.0).any() else 5.0
    units = _units(blobs, boxes, h)
    b = np.array([(*boxes[u, :2].min(0), *boxes[u, 2:].max(0)) for u in units])
    t, y = b[:, 3] - b[:, 1], (b[:, 1] + b[:, 3]) / 2
    across = np.maximum(b[:, None, 0], b[None, :, 0]) - np.minimum(b[:, None, 2], b[None, :, 2])
    off = np.abs(y[:, None] - y[None]) - np.abs(t[:, None] - t[None]) / 2
    far = (np.clip(across, 0, None) + OFF * np.clip(off, 0, None)) / h
    group = {k: [k] for k in range(len(b))}  # a row's number -> its units
    of = list(range(len(b)))
    pairs = np.argwhere(np.triu(far <= FAR, 1))
    for i, j in pairs[np.argsort(far[tuple(pairs.T)], kind="stable")]:
        p, q = of[i], of[j]
        if p == q or _stacked(b[group[p]], b[group[q]]) > STACK * h:
            continue
        for k in group[q]:
            of[k] = p
        group[p] += group.pop(q)
    rows = [[i for k in g for i in units[k]] for g in group.values()]
    out = []
    for n, r in enumerate(sorted(rows, key=lambda r: np.median(boxes[r, 1] + boxes[r, 3]))):
        for i in sorted(r, key=lambda i: boxes[i, 0]):
            blobs[i].row = n
            out.append(blobs[i])
    return out


def scan_order(boxes, h: float, notes=()) -> list[int]:
    """Lines' boxes -> their indices in reading order, going by place alone: down the page, and where lines side by
    side fall into columns of at least two (COLUMN_GAP letter heights of space between), one column at a time. Lines
    in `notes` (a step's reason in parentheses, right of it) make no column."""
    def split(idx, a, gap):  # runs of lines along x (0) or y (1) with more than gap between them
        runs, end = [], None
        for i in sorted(idx, key=lambda i: boxes[i][a]):
            if end is None or boxes[i][a] > end + gap:
                runs.append([])
                end = boxes[i][a + 2]
            runs[-1].append(i)
            end = max(end, boxes[i][a + 2])
        return runs

    def columns(idx):
        found = split([i for i in idx if i not in notes], 0, COLUMN_GAP * h)
        return found if len(found) > 1 and all(len(c) > 1 for c in found) else None

    def order(idx):
        out = []
        for block in split(idx, 1, 0.0):
            block = sorted(block, key=lambda i: boxes[i][1] + boxes[i][3])
            top = next((k for k in range(len(block)) if columns(block[k:])), len(block))  # lines above the columns
            out += block[:top]
            for c in columns(block[top:]) or []:
                out += order(c)
            out += [i for i in block[top:] if i in notes]
        return out

    return order(range(len(boxes)))


def page_scan(page):
    """The picture a pypdfium2 page is a scan in, as an image object; None if it isn't a scan."""
    width, height = page.get_size()
    for o in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE], max_depth=5):
        left, bottom, right, top = o.get_bounds()
        if (min(right, width) - max(left, 0)) * (min(top, height) - max(bottom, 0)) >= SCAN * width * height:
            return o
    return None


def page_blobs(page) -> list[Blob]:
    """The writing on a page that is a scan, as blobs in find_rows' order (boxes in pt, y down); [] if it isn't one.
    Only the scan itself is read, not what is drawn over it (a watermark, a header)."""
    scan = page_scan(page)
    if scan is None:
        return []
    left, _, right, top = scan.get_bounds()
    im = scan.get_bitmap(render=True, scale_to_original=True).to_pil().convert("L")
    im.thumbnail((LONG_SIDE, LONG_SIDE), Image.LANCZOS)
    scale = (right - left) / im.width
    x, y = left, page.get_height() - top
    blobs = find_rows(find_blobs(np.asarray(im), scale))
    for b in blobs:
        b.outlines = [q + [x, y] for q in b.outlines]
        b.box = (b.box[0] + x, b.box[1] + y, b.box[2] + x, b.box[3] + y)
    return blobs


def render_blobs(blobs: list[Blob], pad_px: int = 8, max_px: int = 2048) -> np.ndarray:
    """Blobs drawn black on white with nothing around them, at the size ink.render_ink draws strokes."""
    x0, y0 = (min(b.at[a] for b in blobs) for a in (0, 1))
    w = max(b.at[0] + b.pixels.shape[1] for b in blobs) - x0
    h = max(b.at[1] + b.pixels.shape[0] for b in blobs) - y0
    page = np.ones((h, w))
    for b in blobs:
        x, y = b.at[0] - x0, b.at[1] - y0
        part = page[y:y + b.pixels.shape[0], x:x + b.pixels.shape[1]]
        np.minimum(part, b.pixels, out=part)
    k = min(CHAR_PX / np.median([max(b.pixels.shape) for b in blobs]), (max_px - 2 * pad_px) / max(w, h))
    im = Image.fromarray((page * 255).astype(np.uint8)).resize((max(1, round(w * k)), max(1, round(h * k))), Image.LANCZOS)
    out = Image.new("L", (im.width + 2 * pad_px, im.height + 2 * pad_px), 255)
    out.paste(im, (pad_px, pad_px))
    return np.asarray(out)


def shifted(b: Blob, dx: float) -> Blob:
    """A blob moved right by dx pt, to be drawn there (its pixels only)."""
    return replace(b, at=(b.at[0] + round(dx / b.scale), b.at[1]))


def drawn(outline: np.ndarray, like: Blob) -> Blob:
    """A closed outline (pt) as a blob on the page `like` is from, to be drawn with it."""
    page = np.array(like.at) - np.array(like.box[:2]) / like.scale  # where the page's top left corner is, in pixels
    q = outline / like.scale + page
    x0, y0 = np.floor(q.min(0)).astype(int)
    x1, y1 = np.ceil(q.max(0)).astype(int)
    im = Image.new("L", (x1 - x0 + 1, y1 - y0 + 1), 255)
    ImageDraw.Draw(im).polygon([tuple(p) for p in q - [x0, y0]], fill=0)
    return Blob([outline], (*outline.min(0), *outline.max(0)), False, np.asarray(im) / 255.0, (int(x0), int(y0)), like.scale)
