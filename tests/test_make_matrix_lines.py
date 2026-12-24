import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from make_matrix_lines import cut, matrix  # noqa: E402

SMALL = r"( \\begin{matrix} a & b \\\\ c & d \\end{matrix} )".replace("\\\\", "\\")


def _drawn(gap=60):
    im = Image.new("L", (220, 200), 255)
    d = ImageDraw.Draw(im)
    for x, side in ((10, 1), (200, -1)):
        d.line([(x + side * 12, 5), (x, 100), (x + side * 12, 195)], fill=0, width=4)
    for k in range(4):  # a to d: boxes 20 to 32 px wide
        x, y = 40 + (k % 2) * (30 + gap), 30 + (k // 2) * 90
        d.rectangle((x, y, x + 20 + 4 * k, y + 28), outline=0, width=4)
    return np.asarray(im)


def test_a_small_matrix_is_cut_into_its_brackets_and_cells():
    (left, a, right, b), cells = cut(_drawn(), SMALL)
    assert (a, b) == ("(", ")") and left.shape[0] > 100 and right.shape[0] > 100
    assert [label for _, label in cells] == ["a", "b", "c", "d"]
    widths = [im.shape[1] for im, _ in cells]
    assert widths == sorted(widths) and widths[0] < widths[-1]


def test_a_matrix_whose_label_has_another_shape_or_a_fraction_is_not_cut():
    assert cut(_drawn(), SMALL.replace(" & b", "")) is None
    assert cut(_drawn(), SMALL.replace("a", r"\frac { 1 } { 2 }")) is None
    assert cut(_drawn(), "A = " + SMALL) is None


def test_a_larger_matrix_has_the_label_of_its_cells():
    for seed in range(8):
        im, label = matrix(np.random.default_rng(seed), [cut(_drawn(), SMALL)], (4, 3))
        assert label.startswith(r"( \begin{matrix} ") and label.endswith(r" \end{matrix} )")
        rows = label.split("matrix}")[1].rsplit(r" \end", 1)[0].split(r" \\ ")
        assert len(rows) == 4 and all(len(r.split(" & ")) == 3 for r in rows)
        assert im.shape[0] > 4 * 28 and im.min() < 50
