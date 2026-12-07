"""Turn handwritten PDF pages with vector ink (OneNote's PDF export) and their page transcriptions into line
splits for training, in the common layout (train / validation: images/ + refs.jsonl).

Each page's lines are found from its strokes (im2tex.ink.page_lines), read with a trained run, and matched in
order to the transcription's lines by dynamic programming on edit distance; groups are allowed, so a line found
in two pieces doesn't shift the rest. A found line matched to exactly one written line becomes a row, labeled in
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

import pypdfium2 as pdfium
from PIL import Image
from rapidfuzz.distance import Levenshtein

from im2tex.ink import Table, page_lines, render_ink
from im2tex.inference import load_predictor
from im2tex.page import align, comparable, line_label

MAX_CER = 0.6  # a pair read further than this from its label is taken to be mismatched


def match(reads: list[str], labels: list[str]) -> list[tuple[int, int]]:
    """Order-preserving alignment of found lines (their readings) to written lines (page.align) -> its 1:1 pairs
    (i, j); groups only cost rows, never add a wrong one."""
    return [(i, j) for i, di, j, dj in align(reads, labels) if (di, dj) == (1, 1)]


def held_out(page: int) -> bool:
    return int(hashlib.md5(f"p{page}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < 0.1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("transcriptions", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--run", default="run5", help="trained run that reads the lines for matching")
    ap.add_argument("--also", nargs=2, action="append", type=Path, default=[], metavar=("PDF", "TRANSCRIPTIONS"),
                    help="more pages, training only; their rows are named after the PDF (practice_p001_00)")
    args = ap.parse_args()

    predict = load_predictor(args.run, lines=True)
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
            reads = [predict([im.convert("RGB")])[0] for im in images]
            kept = 0
            for i, j in match(reads, labels):
                if labels[j].strip() in ("[figure]", "[table]") or labels[j].lstrip().startswith("|"):
                    continue  # a figure, or a table (written out as Markdown rows): not a line of writing
                label = line_label(labels[j])
                if Levenshtein.normalized_distance(comparable(reads[i]), comparable(labels[j])) > MAX_CER:
                    continue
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
