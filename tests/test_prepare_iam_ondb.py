import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import prepare_iam_ondb as p  # noqa: E402


def _line_xml(path, strokes):
    sets = "".join("<Stroke>" + "".join(f'<Point x="{x}" y="{y}" time="0"/>' for x, y in s) + "</Stroke>" for s in strokes)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"<WhiteboardCaptureSession><StrokeSet>{sets}</StrokeSet></WhiteboardCaptureSession>")


def _word(x0, top=1000, height=300, letters=4):
    """A cursive word: one stroke zigzagging between the line's top and bottom."""
    return [(x0 + 60 * k, top + (height if k % 2 else 0)) for k in range(2 * letters)]


def test_csr_lines_takes_the_corrected_text():
    text = "OCR:\n\nA MOVE to stp Mr.\nGaitskell\n\nCSR:\n\nA MOVE to stop Mr.\n  Gaitskell from \n\n"
    assert p.csr_lines(text) == ["A MOVE to stop Mr.", "Gaitskell from"]


def test_forms_pair_their_lines_in_order_drawn_as_tall_as_onenote_lines(tmp_path):
    root = tmp_path / "iam_ondb"
    (root / "ascii/a01/a01-000").mkdir(parents=True)
    (root / "ascii/a01/a01-000/a01-000u.txt").write_text("OCR:\n\nx\n\nCSR:\n\nNobody 's here .\nsecond line\n")
    _line_xml(root / "lineStrokes/a01/a01-000/a01-000u-01.xml", [_word(0), _word(600), [(1300, 1250)]])
    _line_xml(root / "lineStrokes/a01/a01-000/a01-000u-02.xml", [_word(0, letters=8)])
    (root / "ascii/a01/a01-001").mkdir(parents=True)
    (root / "ascii/a01/a01-001/a01-001x.txt").write_text("CSR:\n\none\ntwo\n")  # two lines of text, one of strokes
    _line_xml(root / "lineStrokes/a01/a01-001/a01-001x-01.xml", [_word(0)])
    rows, skipped = p.prepare(root, root / "train")
    assert skipped == 1
    assert [(r["id"], r["norm"]) for r in rows] == [("a01-000u-01", "Nobody's here."), ("a01-000u-02", "second line")]
    assert json.loads((root / "train/refs.jsonl").read_text().splitlines()[0])["image"] == "images/a01-000u-01.png"
    ink = np.asarray(Image.open(root / "train/images/a01-000u-01.png")) < 128
    rows_with_ink = np.flatnonzero(ink.any(1))
    assert abs(rows_with_ink[-1] - rows_with_ink[0] - p.SPAN_PX) < 2 * p.PEN_PX  # sized by the line, not the strokes
