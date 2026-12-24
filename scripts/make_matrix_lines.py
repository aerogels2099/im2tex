"""Practice lines with larger matrices, for the line recognizer: nearly all of MathWriting's handwritten matrices are 2x1
or 2x2. Those whose rows and columns can be told apart are cut into their cells and brackets, and up to 6 x 6 matrices
are put together from the cells of one to three of them, the brackets stretched to fit. A line is one to three matrices,
often with a name or a sign between ("$ A = ( \\begin{matrix} .. \\end{matrix} ) $"); some matrices skip rows or columns
with dots. Labels as MathWriting writes them, brackets apart. Writes <data>/matrix_lines/train/{refs.jsonl, images/}.
    python scripts/make_matrix_lines.py --n 20000
"""
import argparse
import json
import os
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

DATA = Path(os.environ.get("IM2TEX_DATA", Path.home() / "im2tex-data"))
WHOLE = re.compile(r"([(\[|]) \\begin\{matrix\} (.*?) \\end\{matrix\} ([)\]|])")
PX = 28  # the median letter's height a source is scaled to
MAX_W = 3000
SIGNS = ["=", "=", "=", r"\rightarrow", r"\sim", "+", "-", ""]
_cut = _symbols = _seed = None


def trim(a):
    """An array cropped to its ink; None without any."""
    ys, xs = np.flatnonzero((a < 128).any(1)), np.flatnonzero((a < 128).any(0))
    return a[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1] if len(ys) else None


def _spans(ink, n):
    """A profile of ink -> its n parts cut at the n - 1 widest gaps, if those are clearly wider than the others."""
    on = np.flatnonzero(ink)
    gaps = np.diff(on)
    if n == 1:
        return [(on[0], on[-1] + 1)]
    order = np.argsort(gaps)[::-1]
    if len(order) < n or gaps[order[n - 2]] < max(1.5 * gaps[order[n - 1]], 4):
        return None
    cuts = np.sort(order[:n - 1])
    return list(zip([on[0], *on[cuts + 1]], [*(on[cuts] + 1), on[-1] + 1]))


def cut(a, norm):
    """A handwritten matrix with nothing around it (grayscale array, normalized LaTeX) -> (its brackets' images and
    LaTeX, its cells [(image, LaTeX)]), at PX per letter; None if it can't be cut with confidence."""
    m = WHOLE.fullmatch(norm)
    cells = [row.strip().split(" & ") for row in m[2].split(r"\\")] if m else [[]]
    if not m or len({len(r) for r in cells}) > 1 or not all(c.strip() for r in cells for c in r) or r"\frac" in norm:
        return None
    labels, n = ndimage.label(a < 160, np.ones((3, 3)))
    boxes = ndimage.find_objects(labels)
    if n < 2 + len(cells) * len(cells[0]):
        return None
    left, right = min(range(n), key=lambda k: boxes[k][1].start), max(range(n), key=lambda k: boxes[k][1].stop)
    tall = lambda k: boxes[k][0].stop - boxes[k][0].start  # noqa: E731
    if left == right or min(tall(left), tall(right)) < 0.6 * a.shape[0]:
        return None
    alone = lambda k: np.where(labels == k + 1, a, 255).astype(np.uint8)  # noqa: E731
    inside = np.where((labels == left + 1) | (labels == right + 1), 255, a).astype(np.uint8)
    ink = np.isin(labels, [0, left + 1, right + 1], invert=True)
    rows, cols = _spans(ink.any(1), len(cells)), _spans(ink.any(0), len(cells[0]))
    if not rows or not cols:
        return None
    s = PX / np.median([max(tall(k), boxes[k][1].stop - boxes[k][1].start) for k in range(n) if k not in (left, right)])
    if not 0.4 <= s <= 2:
        return None

    def scaled(part):
        part = trim(part)
        return None if part is None else np.asarray(Image.fromarray(part).resize(
            [max(1, round(v * s)) for v in part.shape[::-1]], Image.LANCZOS))

    out = [(scaled(inside[y0:y1, x0:x1]), c.strip()) for (y0, y1), r in zip(rows, cells) for (x0, x1), c in zip(cols, r)]
    if any(im is None for im, _ in out):
        return None
    return (scaled(alone(left)), m[1], scaled(alone(right)), m[3]), out


def paste(canvas, a, x, y):
    part = canvas[y:y + a.shape[0], x:x + a.shape[1]]
    np.minimum(part, a[:part.shape[0], :part.shape[1]], out=part)


def dots(kind):
    im = Image.new("L", (PX + 4, PX + 4), 255)
    for k in range(3):
        t = 2 + k * (PX - 4) / 2
        x, y = (t, PX / 2) if kind == r"\cdots" else (PX / 2, t) if kind == r"\vdots" else (t, t)
        ImageDraw.Draw(im).ellipse((x, y, x + 3.5, y + 3.5), fill=0)
    return trim(np.asarray(im))


def matrix(rng, sources, shape):
    """A matrix of `shape` from the cells of `sources` -> (image, LaTeX)."""
    r, c = shape
    pool = [x for _, cells in sources for x in cells]
    grid = [[pool[rng.integers(len(pool))] for _ in range(c)] for _ in range(r)]
    if min(r, c) >= 3 and rng.random() < 0.25:  # a_11 .. a_1n
        i, j = int(rng.integers(1, r - 1)), int(rng.integers(1, c - 1))
        for k in range(r):
            grid[k][j] = (dots(r"\cdots"), r"\cdots")
        for k in range(c):
            grid[i][k] = (dots(r"\vdots"), r"\vdots")
        grid[i][j] = (dots(r"\ddots"), r"\ddots")
    widths = [max(row[j][0].shape[1] for row in grid) for j in range(c)]
    heights = [max(x[0].shape[0] for x in row) for row in grid]
    gx, gy = PX * rng.uniform(0.7, 2.5), PX * rng.uniform(0.35, 1.3)
    inner = np.full((round(sum(heights) + gy * (r + 1)), round(sum(widths) + gx * (c + 1))), 255, np.uint8)
    lean, y = rng.uniform(-0.3, 0.3) * PX, gy  # rows drift sideways as they are written
    for k, row in enumerate(grid):
        x = gx + max(lean, 0) * k / r - min(lean, 0) * (r - k) / r
        for j, (im, _) in enumerate(row):
            dx, dy = (widths[j] - im.shape[1]) / 2 + rng.normal(0, 0.12) * PX, (heights[k] - im.shape[0]) / 2 + rng.normal(0, 0.08) * PX
            paste(inner, im, int(max(x + dx, 0)), int(max(y + dy, 0)))
            x += widths[j] + gx
        y += heights[k] + gy
    (left, a, right, b), _ = sources[0]
    h = inner.shape[0]
    stretch = lambda im: np.asarray(Image.fromarray(im).resize(  # noqa: E731
        (max(2, round(im.shape[1] * min(h / im.shape[0], 1.6))), round(h * rng.uniform(0.92, 1.08))), Image.LANCZOS))
    left, right = stretch(left), stretch(right)
    out = join([left, inner, right], 0)
    body = r" \\ ".join(" & ".join(x[1] for x in row) for row in grid)
    return out, f"{a} \\begin{{matrix}} {body} \\end{{matrix}} {b}"


def join(parts, gap):
    """Images side by side, centered on one line, `gap` px apart."""
    h, w = max(p.shape[0] for p in parts), sum(p.shape[1] for p in parts) + gap * (len(parts) - 1)
    out, x = np.full((h, w), 255, np.uint8), 0
    for p in parts:
        paste(out, p, x, (h - p.shape[0]) // 2)
        x += p.shape[1] + gap
    return out


def symbol(rng, name):
    path = _symbols[name][rng.integers(len(_symbols[name]))]
    a = trim(np.asarray(Image.open(path).convert("L")))
    s = PX * rng.uniform(0.9, 1.3) / max(a.shape)
    return np.asarray(Image.fromarray(a).resize([max(1, round(v * s)) for v in a.shape[::-1]], Image.LANCZOS))


def make(i):
    """Row i, the same on every run -> (image, label)."""
    rng = np.random.default_rng([_seed, i])
    parts, words = [], []
    if rng.random() < 0.5:
        for t in (str(rng.choice(list("ABCDPQTXM"))), "="):
            parts.append(symbol(rng, t))
            words.append(t)
    count, r = int(rng.choice([1, 2, 3], p=[0.6, 0.28, 0.12])), int(rng.choice([2, 3, 4, 5, 6], p=[0.15, 0.35, 0.27, 0.13, 0.1]))
    sources = [_cut[k] for k in rng.integers(len(_cut), size=rng.integers(1, 4))]
    for k in range(count):
        c = int(rng.choice([1, 2, 3, 4, 5, 6], p=[0.2, 0.15, 0.3, 0.2, 0.1, 0.05]))
        im, label = matrix(rng, sources, (r, c))
        if k and sum(p.shape[1] for p in parts) + im.shape[1] > MAX_W:
            break
        if k and (sign := SIGNS[rng.integers(len(SIGNS))]):
            parts.append(symbol(rng, sign))
            words.append(sign)
        parts.append(im)
        words.append(label)
    return join(parts, round(PX * rng.uniform(0.3, 1.0))), f"$ {' '.join(words)} $"


def _init(cut_, symbols, seed):
    global _cut, _symbols, _seed
    _cut, _symbols, _seed = cut_, symbols, seed


def _source(row):
    return cut(np.asarray(Image.open(row[0]).convert("L")), row[1])


def _write(job):
    i, out = job
    a, label = make(i)
    row_id = f"matrix-{i:06d}"
    Image.fromarray(a).save(out / "images" / f"{row_id}.png")
    return {"id": row_id, "image": f"images/{row_id}.png", "ref": label, "norm": label}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    d = DATA / "mathwriting/prepared"
    refs = lambda s: [(str(d / s / r["image"]), r["norm"]) for r in map(json.loads, (d / s / "refs.jsonl").open(encoding="utf-8")) if r["norm"]]  # noqa: E731
    whole = [r for r in refs("train") if WHOLE.fullmatch(r[1])]
    symbols = {}
    for path, name in refs("symbols"):
        symbols.setdefault(name, []).append(path)
    with Pool(args.workers) as pool:
        found = [x for x in pool.map(_source, whole, chunksize=64) if x]
    print(f"{len(found)} of {len(whole)} handwritten matrices cut into {sum(len(c) for _, c in found)} cells")
    out = DATA / "matrix_lines/train"
    (out / "images").mkdir(parents=True, exist_ok=True)
    with Pool(args.workers, _init, (found, symbols, 0)) as pool:
        rows = pool.map(_write, [(i, out) for i in range(args.n)], chunksize=64)
    with (out / "refs.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"{len(rows)} lines -> {out}")
