"""Read handwritten PDF pages into text with $...$ math, their ink vector strokes (OneNote's PDF export) or the pages
scans of paper (im2tex/scan.py): each line of writing is found, drawn like the training data and read; a line that is
all math becomes a display formula ($$...$$). Page by page, typed text and pasted pictures are not read and a drawing
is a line [figure]. With --markdown,
each note becomes a Markdown file: its typed title and date on top, its pages joined (lines cut by a page break
read whole), pictures such as printouts saved beside it where they sit. Each line is read by one run and checked
by others that read it too (inference.check_with); in the Markdown the math of a line any of them reads differently
is orange, to check. Runs joined by + read together (inference.combine), keeping the reading they find likeliest.
With --labels,
a note whose pages with writing are all transcribed (as for training: ...p<page number>.txt in the page format)
takes its lines from the transcriptions, the reading only placing them. A note already in the folder that would
change (fixed by hand, or read by another run) is kept, and the new one written beside it as "<note> (new).md".

    python scripts/read_pdf.py notes.pdf --pages 3 5-7 [--run run10] [--check run8 run9] [--beams 4] [--cpu] \
        [--jsonl pages.jsonl]
    python scripts/read_pdf.py notes.pdf --markdown notes/ [--pages 3-6] [--labels transcriptions/]
"""
import argparse
import json
import re
from pathlib import Path

import pypdfium2 as pdfium
import torch

from im2tex.gpu import cap_memory
from im2tex.inference import check_with, combine, load_predictor
from im2tex.pdf_notes import group_notes, read_note, read_page
from im2tex.scan import page_scan


def page_numbers(specs, count):
    """["3", "5-7"] -> [3, 5, 6, 7]; none given -> every page."""
    if not specs:
        return list(range(1, count + 1))
    out = []
    for s in specs:
        a, _, b = s.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def save_note(path: Path, text: str) -> Path:
    """Write a note, unless a different one is there already (it may have been fixed by hand): then the new one goes
    beside it. -> where it was written."""
    if path.exists() and path.read_text(encoding="utf-8") != text:
        path = path.with_name(f"{path.stem} (new).md")
    path.write_text(text, encoding="utf-8")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--pages", nargs="*", default=[], help="page numbers or ranges like 5-7 (default: all)")
    ap.add_argument("--run", default="run10",
                    help="training run whose best checkpoint to use, or runs joined by + to read with together")
    ap.add_argument("--check", nargs="*", default=["run8", "run9"],
                    help="runs that read each line too, only to mark it orange where they read it differently "
                         "(none: no marks but those of runs joined by +)")
    ap.add_argument("--beams", type=int, default=4, help="beam search width (1 = greedy, faster, less accurate)")
    ap.add_argument("--cpu", action="store_true", help="run on the CPU, e.g. while the GPU is training")
    ap.add_argument("--jsonl", type=Path, help="also write one {\"page\", \"text\"} row per page here")
    ap.add_argument("--markdown", type=Path, help="write one .md per note into this folder instead")
    ap.add_argument("--labels", type=Path, help="with --markdown: page transcriptions (...p<page>.txt) to write "
                                                "notes from where every page with writing has one")
    args = ap.parse_args()

    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    if device == "cuda":
        cap_memory()
    load = lambda run: load_predictor(run, device=device, beams=args.beams, lines=True)
    predict = combine(*map(load, args.run.split("+")))
    if args.check:
        predict = check_with(predict, *map(load, args.check))
    pdf = pdfium.PdfDocument(args.pdf)
    pages = page_numbers(args.pages, len(pdf))
    if args.markdown:
        args.markdown.mkdir(parents=True, exist_ok=True)
        labels = {int(re.search(r"p(\d+)$", f.stem).group(1)): f.read_text(encoding="utf-8")
                  for f in args.labels.glob("*.txt")} if args.labels else None
        written = set()
        for note in group_notes(pdf, pages):
            link = f"pictures/p{note[0]}"
            title, text = read_note(pdf, note, predict, args.markdown / link, link, labels)
            stem = re.sub(r'[\\/:*?"<>|]+', "-", title).strip() if title else f"page {note[0]}"
            if page_scan(pdf[note[0] - 1]):  # no typed title to tell one scanned PDF's note from another's
                stem = f"{args.pdf.stem} {stem}"
            if stem.lower() in written:  # Windows file names ignore case
                stem += f" (p{note[0]})"
            written.add(stem.lower())
            path = args.markdown / f"{stem}.md"
            saved = save_note(path, text)
            print(f"{saved}  (pages {note[0]}-{note[-1]})" + ("" if saved == path else f": {path.name} differs, kept"))
    else:
        rows = []
        for n in pages:
            text = "\n".join(line.text for line in read_page(pdf[n - 1], predict))
            print(f"=== page {n}" + ("" if text else " (no handwriting)"))
            if text:
                print(text)
            rows.append({"page": n, "text": text})
        if args.jsonl:
            args.jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
