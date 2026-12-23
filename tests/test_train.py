import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from train import OWN, pick_lines, repeated  # noqa: E402


def test_repeat_shows_a_sources_rows_more_often_and_refuses_an_unknown_one():
    sources, keep = np.array(["iam", "gnhk", "iam", "gnhk"]), np.array([0, 1, 2])
    assert sorted(repeated(keep, sources, ["iam=3"])) == [0, 0, 0, 1, 2, 2, 2]
    with pytest.raises(ValueError, match="ink_page=50.*gnhk, iam"):
        repeated(keep, sources, ["ink_page=50"])


def test_all_of_the_users_own_lines_are_validated_on():
    sources = np.array(["iam_valid"] * 100 + [OWN] * 10)
    rows = np.delete(np.arange(110), 105)  # one is too long to train on
    picked = pick_lines(rows, sources, 20)
    assert set(range(100, 110)) - {105} <= set(picked) and 105 not in picked
    assert len(picked) == len(set(picked)) and 20 <= len(picked) <= 29
