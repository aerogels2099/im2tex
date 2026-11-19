"""Draw IAM-OnDB's handwritten English lines (pen strokes on a whiteboard, 221 writers) the way OneNote ink is
drawn, and write them in the common layout (iam_ondb/train: refs.jsonl and images/).

IAM's and GNHK's lines are scans and photos; these are pen strokes, as OneNote notes are. Each line is drawn with
an even pen PEN_PX wide, sized so the middle 90% of its points spans SPAN_PX: OneNote text lines drawn for reading
measure about 3 px of pen on 52 px of line. (render_ink sizes by the median stroke, which in cursive is a whole
word.) Labels are the corrected transcription (the CSR part of each form's text file), written back as written.

IAM-OnDB is free for non-commercial research (registration asked):
https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database . Unpack lineStrokes-all.tar.gz and
ascii-all.tar.gz into ~/im2tex-data/iam_ondb, giving lineStrokes/a01/a01-000/a01-000u-01.xml, ... and
ascii/a01/a01-000/a01-000u.txt. A form's text lines pair in order with its stroke files; forms whose counts
differ are skipped.
    python scripts/prepare_iam_ondb.py
"""
import json
import os
import xml.etree.ElementTree as ET
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from im2tex.ink import render_ink
from prepare_iam import detokenize

DATA = Path(os.environ.get("IM2TEX_DATA", Path.home() / "im2tex-data")) / "iam_ondb"
SPAN_PX, PEN_PX = 53.0, 2.7  # measured as drawn: 3.1 px of pen on 52 px of line


def read_strokes(path: Path) -> list[np.ndarray]:
    """A line's pen strokes as (n, 2) arrays of x, y (y down, as the whiteboard records it)."""
    root = ET.parse(path).getroot()
    strokes = [np.array([[float(p.get("x")), float(p.get("y"))] for p in s.iter("Point")]) for s in root.iter("Stroke")]
    return [s for s in strokes if len(s)]


def csr_lines(text: str) -> list[str]:
    """The lines of a form's corrected transcription (after "CSR:"), blank lines dropped."""
    return [line.strip() for line in text.partition("CSR:")[2].splitlines() if line.strip()]


def draw(strokes: list[np.ndarray]) -> np.ndarray:
    pts = np.concatenate(strokes)
    lo, hi = np.percentile(pts[:, 1], [5, 95])
    extents = [np.ptp(s, axis=0).max() for s in strokes if len(s) > 1]
    median = float(np.median(extents)) if extents else float(np.ptp(pts, axis=0).max())
    return render_ink(strokes, char_px=SPAN_PX * median / max(hi - lo, 1e-6), width_px=PEN_PX)


def convert(job):
    xml, png, text = job
    if not png.exists():
        Image.fromarray(draw(read_strokes(xml))).save(png)
    ref = detokenize(text)
    return {"id": xml.stem, "image": f"images/{xml.stem}.png", "ref": ref, "norm": ref or None}


def prepare(root: Path, out: Path):
    """Draws every line of root's forms into out; returns the rows and the number of forms skipped."""
    (out / "images").mkdir(parents=True, exist_ok=True)
    jobs, skipped = [], 0
    for txt in sorted((root / "ascii").glob("*/*/*.txt")):
        xmls = sorted((root / "lineStrokes" / txt.parent.relative_to(root / "ascii")).glob(f"{txt.stem}-*.xml"))
        lines = csr_lines(txt.read_text(encoding="latin-1"))
        if not xmls or len(lines) != len(xmls):
            skipped += 1
            continue
        jobs += [(x, out / "images" / f"{x.stem}.png", t) for x, t in zip(xmls, lines)]
    with Pool() as pool:
        rows = pool.map(convert, jobs, chunksize=64)
    with (out / "refs.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    return rows, skipped


if __name__ == "__main__":
    rows, skipped = prepare(DATA, DATA / "train")
    print(f"{len(rows)} lines, {sum(not r['norm'] for r in rows)} empty; {skipped} forms skipped -> {DATA / 'train'}")
