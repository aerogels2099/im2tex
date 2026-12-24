"""Turn handwritten PDF pages with vector ink (OneNote's PDF export) and their page transcriptions into line
splits for training, in the common layout (train / validation: images/ + refs.jsonl).

Each page's lines are found from its strokes (im2tex.ink.page_lines), read with a trained run, and matched in
order to the transcription's lines by dynamic programming on edit distance; groups are allowed, so a line found
in two pieces doesn't shift the rest. Writing that jumps around the page is matched by its reading alone, by a run
that never trained on these pages (--fresh): one that did knows the labels it was given by heart, wrong ones too. A
found line matched to exactly one written line becomes a row, labeled in
the line format (words, and $ latex $ with the math normalized). Skipped: [figure] / [table] lines and table
rows (| a | b |), and pairs whose reading is too far from the label to be the same line. 10% of the pages (by a
hash of the page number) are the validation split, whole pages. Pages added with --also (another PDF with its
own transcriptions, e.g. practice pages) are training only, so the validation pages stay the same.
    python scripts/prepare_ink_pages.py notes.pdf <transcriptions dir> <out dir> [--also more.pdf <dir>] [--run run5]
Transcriptions: one file per page in the page format (im2tex/page.py), named ...p<page number>.txt.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from PIL import Image
from rapidfuzz.distance import Levenshtein

from im2tex.ink import Table, page_lines, render_ink
from im2tex.inference import load_predictor
from im2tex.page import align, comparable, line_label

MAX_CER = 0.6  # a pair read further than this from its label is taken to be mismatched
NEAR, CLEAR = 0.35, 0.07  # a reading this near a written line is likely of it, and this much nearer than another clearly


def match(reads: list[str], labels: list[str], fresh: list[str]) -> list[tuple[int, int]]:
    """Found lines (their readings, and those of a run that never saw their labels) and written lines -> 1:1 pairs
    (i, j). They pair in order (page.align, whose groups only cost rows) unless the fresh readings say otherwise: the
    line is clearly (CLEAR) nearer to another written line, or the written line to another found one. What is left, but
    the pieces of a line, pairs wherever it is, if each is the other's nearest and both readings together are near. A
    pair that neither reading is near to, or a found line that holds the next written line too, is dropped."""
    if not reads or not labels:
        return []
    a, b, c = ([comparable(t) for t in x] for x in (reads, labels, fresh))
    d, e = (np.array([[Levenshtein.normalized_distance(x, y) for y in b] for x in r]) for r in (c, a))
    pairs, pieces = {}, set()
    for i, di, j, dj in align(reads, labels):
        if di and dj and di + dj > 2:  # a line found in pieces, if they fit together better than any one alone
            whole = Levenshtein.normalized_distance(" ".join(c[i:i + di]), " ".join(b[j:j + dj]))
            pieces |= set(range(i, i + di)) if whole < d[i:i + di, j:j + dj].min() else set()
        elif di and dj and e[i, j] <= MAX_CER:
            other = d[:, j].argmin()  # the found line the written one is nearest to, if it is that one's nearest too
            nearest = min(d[i].min(), d[other, j] if d[other].argmin() == j else 1)
            if nearest > NEAR or d[i, j] <= nearest + CLEAR:
                pairs[i] = j
    rest, free = [i for i in range(len(a)) if i not in pairs and i not in pieces], [j for j in range(len(b)) if j not in pairs.values()]
    for i in rest:
        j = min(free, key=lambda j: d[i, j], default=None)
        if j is not None and i == min(rest, key=lambda k: d[k, j]) and d[i, j] <= NEAR and d[i, j] + e[i, j] <= 2 * NEAR:
            pairs[i] = j

    def joined(i, j):
        both = [f"{b[k]} {b[m]}" for k, m in ((j, j + 1), (j + 1, j), (j, j - 1), (j - 1, j)) if 0 <= min(k, m) and max(k, m) < len(b)]
        return len(c[i]) > 1.3 * len(b[j]) and any(
            Levenshtein.normalized_distance(c[i], t) < d[i, j] - 0.14 for t in both)

    return sorted((i, j) for i, j in pairs.items() if min(d[i, j], e[i, j]) <= NEAR and not joined(i, j))


def held_out(page: int) -> bool:
    return int(hashlib.md5(f"p{page}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < 0.1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("transcriptions", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--run", default="run5", help="trained run that reads the lines for matching")
    ap.add_argument("--fresh", default="run5", help="trained run that never saw these pages, to check the matches with")
    ap.add_argument("--also", nargs=2, action="append", type=Path, default=[], metavar=("PDF", "TRANSCRIPTIONS"),
                    help="more pages, training only; their rows are named after the PDF (practice_p001_00)")
    args = ap.parse_args()

    predict = load_predictor(args.run, lines=True)
    fresh = predict if args.fresh == args.run else load_predictor(args.fresh, lines=True)
    rows = {"train": [], "validation": []}
    sources = [(args.pdf, args.transcriptions, "")] + [(p, t, p.stem + "_") for p, t in args.also]
    for path, transcriptions, prefix in sources:
        pdf = pdfium.PdfDocument(path)
        for t in sorted(transcriptions.glob("*.txt")):
            n = int(re.search(r"p(\d+)$", t.stem).group(1))
            split = "validation" if not prefix and held_out(n) else "train"
            labels = [l for l in t.read_text(encoding="utf-8").splitlines() if l.strip()]
            lines = [line for line in page_lines(pdf[n - 1]) if not isinstance(line, Table)]  # tables aren't lines
            images =[Image.fromarray(render_ink([o for s in line for o in s.outlines], filled=True)) for line in lines]
            images_rgb = [im.convert("RGB") for im in images]
            reads = predict(images_rgb)
            kept = 0
            for i, j in match(reads, labels, reads if fresh is predict else fresh(images_rgb)):
                if labels[j].strip() in ("[figure]", "[table]") or labels[j].lstrip().startswith("|"):
                    continue  # a figure, or a table (written out as Markdown rows): not a line of writing
                label = line_label(labels[j])
                row_id = f"{prefix}p{n:03d}_{i:02d}"
                (args.out / split / "images").mkdir(parents=True, exist_ok=True)
                images[i].save(args.out / split / "images" / f"{row_id}.png")
                rows[split].append({"id": row_id, "image": f"images/{row_id}.png", "ref": label, "norm": label})
                kept += 1
            print(f"{prefix}page {n} ({split}): {len(lines)} lines found, {len(labels)} written, {kept} kept")
    for split, r in rows.items():
        (args.out / split).mkdir(parents=True, exist_ok=True)
        (args.out / split / "refs.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in r),
                                                    encoding="utf-8")
        print(f"{split}: {len(r)} lines -> {args.out / split}")
