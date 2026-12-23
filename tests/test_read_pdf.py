import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from read_pdf import page_numbers, save_note  # noqa: E402


def test_page_numbers():
    assert page_numbers(["3", "5-7"], 9) == [3, 5, 6, 7]
    assert page_numbers([], 2) == [1, 2]


def test_a_note_fixed_by_hand_is_not_overwritten(tmp_path):
    path = tmp_path / "Homework 0.md"
    assert save_note(path, "read") == path
    assert save_note(path, "read") == path
    path.write_text("fixed", encoding="utf-8")
    assert save_note(path, "read again").name == "Homework 0 (new).md"
    assert path.read_text(encoding="utf-8") == "fixed"
    assert (tmp_path / "Homework 0 (new).md").read_text(encoding="utf-8") == "read again"
