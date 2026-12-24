import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from make_scan_lines import line_blobs, scan  # noqa: E402

from im2tex.scan import find_blobs  # noqa: E402


def _box(x, y, w=8, h=10):
    """A letter: a box drawn 2 pt wide, as one closed outline."""
    outer, inner = [(x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y)], [(2, 2), (2, h - 2), (w - 2, h - 2), (w - 2, 2), (2, 2)]
    return np.array(outer + [(x + a, y + b) for a, b in inner], float)


def test_each_line_gets_its_own_ink_back_from_a_scan_on_any_paper():
    lines = [[_box(60 + 14 * k, 100 + 40 * row) for k in range(5 + row)] for row in range(3)]
    for seed in range(6):
        gray, whose = scan(lines, (300, 400), np.random.default_rng(seed))
        parts = line_blobs(find_blobs(gray, 1.0), whose, 3)
        for part, n in zip(parts, (5, 6, 7)):  # (what is left of a ruled line may join two letters)
            assert part and len(part) <= n, seed
            wide = (max(b.box[2] for b in part) - min(b.box[0] for b in part)) / max(b.box[3] - b.box[1] for b in part)
            assert abs(wide - (14 * (n - 1) + 8) / 10) < 1.5, seed


def test_a_line_that_touches_another_or_lost_ink_is_left_out():
    lines = [[_box(60 + 14 * k, 100) for k in range(5)], [_box(60, 109)] + [_box(80 + 14 * k, 140) for k in range(4)],
             [_box(60 + 14 * k, 200) for k in range(5)]]
    gray, whose = scan(lines, (300, 400), np.random.default_rng(1))
    blobs = find_blobs(gray, 1.0)
    parts = line_blobs(blobs, whose, 3)
    assert parts[0] is None and parts[1] is None and len(parts[2]) == 5
    assert line_blobs([b for b in blobs if b is not parts[2][0]], whose, 3)[2] is None
