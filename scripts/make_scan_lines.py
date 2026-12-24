"""Your own pages' training lines as a scan of paper has them: each page's ink is drawn on plain, ruled or grid paper,
a little tilted, unevenly lit and noisy, and its blobs are found and drawn again the way scanned notes are read
(im2tex/scan.py). The labels are the lines' own, from scripts/prepare_ink_pages.py, which runs first; only its training
split is used. Writes <data>/scan_pages/train/{refs.jsonl, images/}.
    python scripts/make_scan_lines.py notes.pdf [practice.pdf ...] [--copies 4]
The first PDF is the one given to prepare_ink_pages.py, the others those given to its --also.
"""
import argparse
import io
import json
import os
import re
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageDraw, ImageFilter

from im2tex.ink import Table, page_lines, render_ink
from im2tex.scan import find_blobs, render_blobs

DATA = Path(os.environ.get("IM2TEX_DATA", Path.home() / "im2tex-data"))
LETTER = 16, 34  # px: 23 to 30 on scans shrunk to scan.LONG_SIDE


def rules(shape, letter, rng):
    """How dark the lines printed on ruled or (one in four) grid paper are, 0 to 1, over a page: 2 to 4.5 letters (px)
    apart, a grid's 1.5 to 2.5, and 1 to 4 px wide."""
    h, w = shape
    grid, tilt, wide = rng.random() < 0.25, np.tan(np.radians(rng.uniform(-1, 1))), rng.uniform(1, 4)
    gap = letter * (rng.uniform(1.5, 2.5) if grid else rng.uniform(2, 4.5))
    y, x = np.mgrid[:h, :w].astype(np.float32)
    line = lambda v: np.clip(wide / 2 + 0.5 - np.abs((v + rng.uniform(0, gap)) % gap - gap / 2), 0, 1)  # noqa: E731
    dark = line(y + tilt * x)
    return np.maximum(dark, line(x - tilt * y)) if grid else dark


def scan(lines, size, rng):
    """Lines (each a list of closed outlines, pt) on a page of `size` -> the page as a gray scan, its letters as large
    as scans have them (LETTER px), and whose ink each of its pixels is (line number + 1, 0 none)."""
    letter = rng.uniform(*LETTER)
    k = letter / np.median([np.ptp(q[:, 1]) for q in sum(lines, []) if np.ptp(q[:, 1]) > 1])
    a, middle = np.radians(rng.uniform(-1.5, 1.5)), np.array(size) / 2
    turn = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    shape = tuple(round(v * k) for v in size)
    page, whose = Image.new("L", shape, 255), Image.new("I", shape, 0)
    pen = int(rng.integers(20, 100))
    for n, outlines in enumerate(lines):
        for q in outlines:
            if len(q) > 2:
                points = [tuple(p) for p in ((q - middle) @ turn + middle) * k]
                ImageDraw.Draw(page).polygon(points, fill=pen)
                ImageDraw.Draw(whose).polygon(points, fill=n + 1)
    g = np.asarray(page.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 1.1))), np.float32)
    h, w = g.shape
    if rng.random() < 0.5:
        g = g * (1 - rules((h, w), letter, rng) * rng.uniform(0.15, 0.6))
    light = 1 - rng.uniform(0, 0.35) * np.arange(w)[None] / w - rng.uniform(0, 0.35) * np.arange(h)[:, None] / h
    g = (g * light + rng.normal(0, rng.uniform(1, 7), g.shape)).clip(0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(g).save(buf, format="JPEG", quality=int(rng.integers(50, 95)))
    return np.asarray(Image.open(buf)), np.asarray(whose)


def line_blobs(blobs, whose, n):
    """Blobs -> those of each of the n lines; None for a line that lost ink or shares a blob with another. A leftover
    of the paper's own lines goes with the line it lies in, as when a scan is read."""
    ink, got = np.bincount(whose.ravel(), minlength=n + 1), np.zeros(n + 1)
    out, bad, stray = [[] for _ in range(n)], set(), []
    for b in blobs:
        y, x = np.nonzero(b.pixels < 1)
        count = np.bincount(whose[y + b.at[1], x + b.at[0]], minlength=n + 1)[1:]
        k = int(count.argmax())
        if not count[k]:
            stray.append(b)
            continue
        bad |= set(np.flatnonzero(count > 0.05 * count.sum())) if (count > 0.05 * count.sum()).sum() > 1 else set()
        got[1:] += count
        out[k].append(b)
    boxes = [(min(b.box[0] for b in o), min(b.box[1] for b in o), max(b.box[2] for b in o), max(b.box[3] for b in o))
             if o else (0, 0, 0, 0) for o in out]
    for b in stray:
        x, y = (b.box[0] + b.box[2]) / 2, (b.box[1] + b.box[3]) / 2
        for k, (x0, y0, x1, y1) in enumerate(boxes):
            if x0 <= x <= x1 and y0 <= y <= y1:
                out[k].append(b)
                break
    return [o if o and k not in bad and got[k + 1] >= 0.9 * ink[k + 1] else None for k, o in enumerate(out)]


def _page(job):
    pdf, n, labels, copies, source, out = job
    page = pdfium.PdfDocument(pdf)[n - 1]
    every = page_lines(page)
    lines = [line for line in every if not isinstance(line, Table)]
    order = lines + [line for line in every if isinstance(line, Table)]
    outlines = [[q for s in line for q in s.outlines] for line in order]
    drawn = [render_ink(q, filled=True) for q in outlines[:len(lines)]]
    rows, found, at = [], Counter(), {}  # at: each row's line, by its image, as the line finder may number them anew
    for r in labels:
        image = np.asarray(Image.open(source / r["image"]))
        at[r["id"]] = next((i for i, d in enumerate(drawn) if np.array_equal(d, image)), None)
    for c in range(copies):
        rng = np.random.default_rng([n, c, len(pdf.stem)])
        gray, whose = scan(outlines, page.get_size(), rng)
        parts = line_blobs(find_blobs(gray, 1.0), whose, len(order))
        for r in labels:
            i = at[r["id"]]
            if i is None or parts[i] is None:
                found["no longer found" if i is None else "ink lost or joined"] += 1
                continue
            row_id = f"{r['id']}_s{c}"
            Image.fromarray(render_blobs(parts[i])).save(out / "images" / f"{row_id}.png")
            rows.append({"id": row_id, "image": f"images/{row_id}.png", "ref": r["ref"], "norm": r["norm"]})
    found["kept"] = len(rows)
    return rows, found


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pdfs", type=Path, nargs="+")
    ap.add_argument("--lines", type=Path, default=DATA / "ink_pages/train", help="prepare_ink_pages.py's training split")
    ap.add_argument("--out", type=Path, default=DATA / "scan_pages/train")
    ap.add_argument("--copies", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    pdfs = {"" if k == 0 else p.stem + "_": p for k, p in enumerate(args.pdfs)}
    pages = {}
    for r in map(json.loads, (args.lines / "refs.jsonl").open(encoding="utf-8")):
        prefix, n = re.fullmatch(r"(.*?)p(\d+)_\d+", r["id"]).groups()
        pages.setdefault((prefix, int(n)), []).append(r)
    (args.out / "images").mkdir(parents=True, exist_ok=True)
    jobs = [(pdfs[prefix], n, labels, args.copies, args.lines, args.out) for (prefix, n), labels in pages.items()]
    with Pool(args.workers) as pool:
        done = pool.map(_page, jobs, chunksize=1)
    with (args.out / "refs.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for rows, _ in done for r in rows)
    print(f"{len(jobs)} pages, {args.copies} copies each: {dict(sum((c for _, c in done), Counter()))} -> {args.out}")
