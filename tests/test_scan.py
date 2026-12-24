import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageDraw

from im2tex.ink import ink_lines
from im2tex.pdf_notes import _image, _row_image, read_note, read_page
from im2tex.scan import Blob, find_blobs, find_rows, page_blobs, scan_order


def _paper(w=1000, h=1300):
    """Unevenly lit, noisy gray paper with a black border down its right side."""
    a = np.linspace(230, 140, w)[None] * np.ones((h, 1)) + np.random.default_rng(0).normal(0, 4, (h, w))
    a[:, -60:-10] = 15
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def _word(d, x, y, n, s=40, fill=30):
    """n letters, each a box of s px, 20 px apart."""
    for k in range(n):
        d.rectangle((x + k * (s + 20), y, x + k * (s + 20) + s, y + s), outline=fill, width=5)


def test_ink_is_found_on_uneven_paper_without_borders_or_what_shows_through():
    page = _paper()
    d = ImageDraw.Draw(page)
    _word(d, 100, 100, 3)
    _word(d, 700, 100, 2, fill=20)  # in the dark part of the page
    _word(d, 100, 600, 3, fill=200)  # the other side's writing
    blobs = find_blobs(np.asarray(page), 0.5)
    assert sorted(round(b.box[0]) for b in blobs) == [50, 80, 110, 350, 380]
    assert all(abs(b.box[3] - b.box[1] - 20.5) < 1.5 for b in blobs)


def _ruled(page, tilt=0.0, grid=False, fill=110):
    """The page with lines 50 px apart printed on it, falling `tilt` px per px, and a margin or a grid."""
    d, (w, h) = ImageDraw.Draw(page), page.size
    for y in range(-50, h, 50):
        d.line((0, y, w, y + tilt * w), fill=fill, width=3)
    for x in range(75, w, 50) if grid else (75,):
        d.line((x, 0, x - tilt * h, h), fill=fill, width=3)
    return page


def test_lines_printed_on_the_paper_are_left_out_and_the_writing_over_them_kept_whole():
    def write(page):
        d = ImageDraw.Draw(page)
        _word(d, 110, 130, 8)  # the lines run through these letters
        d.rectangle((110, 299, 300, 304), fill=30)  # a fraction's bar on a line
        return page

    size = (1000, 1300)
    plain = [b.box for b in find_blobs(np.asarray(write(Image.new("L", size, 235))), 1.0)]
    assert len(plain) == 9
    for paper in (dict(), dict(tilt=0.02), dict(grid=True), dict(fill=30)):  # the last as dark as the pen
        blobs = find_blobs(np.asarray(write(_ruled(Image.new("L", size, 235), **paper))), 1.0)
        letters = [b for b in blobs if b.box[1] < 200]
        assert len(letters) == 8 and all(np.abs(np.subtract(b.box, p)).max() <= 6 for b, p in zip(letters, plain))
    bar = [b.box for b in find_blobs(np.asarray(write(_ruled(Image.new("L", size, 235)))), 1.0) if b.box[1] > 200]
    assert len(bar) == 1 and abs(bar[0][0] - 110) < 4 and abs(bar[0][2] - 301) < 4
    assert find_blobs(np.asarray(_ruled(Image.new("L", size, 235))), 1.0) == []  # nothing written


def test_a_few_long_lines_drawn_by_hand_are_kept():
    page = Image.new("L", (1000, 1300), 235)
    for y in (200, 300, 650):
        ImageDraw.Draw(page).line((100, y, 900, y + 6), fill=30, width=5)
    assert len(find_blobs(np.asarray(page), 1.0)) == 3


def test_a_fraction_and_an_exponent_stay_on_their_line_between_close_ones():
    page = Image.new("L", (1000, 700), 240)
    d = ImageDraw.Draw(page)
    _word(d, 100, 60, 8)
    _word(d, 100, 200, 2)  # a line with a fraction
    _word(d, 240, 150, 2)
    d.rectangle((230, 215, 350, 220), fill=30)
    _word(d, 240, 245, 2)
    _word(d, 380, 200, 2)
    d.rectangle((485, 180, 500, 196), outline=30, width=4)  # its exponent
    _word(d, 100, 330, 8)
    lines = ink_lines(find_rows(find_blobs(np.asarray(page), 0.5)))
    assert [len(l) for l in lines] == [8, 10, 8]


def test_a_matrix_stays_in_one_line_with_its_brackets_whatever_their_shape():
    def bracket(d, x, y0, y1, kind, side):  # side 1 opens, -1 closes
        if kind == "(":
            d.line([(x + side * 30 * (2 * k / 20 - 1) ** 2, y0 + (y1 - y0) * k / 20) for k in range(21)], fill=30, width=5)
        else:
            hook = 25 * side if kind == "[" else 0
            d.line([(x + hook, y0), (x, y0), (x, y1), (x + hook, y1)], fill=30, width=5)

    for kind in "([|":
        page = Image.new("L", (1000, 1000), 240)
        d = ImageDraw.Draw(page)
        _word(d, 100, 60, 10)
        for row in range(4):
            for col in range(4):
                d.rectangle((250 + 110 * col, 200 + 100 * row, 290 + 110 * col, 240 + 100 * row), outline=30, width=5)
        bracket(d, 200, 180, 560, kind, 1)
        bracket(d, 680, 190, 550, kind, -1)
        _word(d, 100, 350, 1)  # what it is equal to
        _word(d, 100, 620, 10)
        assert [len(l) for l in ink_lines(find_rows(find_blobs(np.asarray(page), 0.5)))] == [10, 19, 10], kind


def test_columns_are_read_one_at_a_time_and_a_step_with_its_reason():
    wide, a1, b1, a2, b2 = (0, 0, 300, 10), (0, 12, 100, 22), (150, 14, 250, 24), (0, 21, 100, 31), (150, 23, 250, 33)
    assert scan_order([wide, b2, b1, a1, a2], 10.0) == [0, 3, 4, 2, 1]
    assert scan_order([wide, b2, b1, a1, a2], 10.0, notes={1, 2}) == [0, 3, 2, 4, 1]
    assert scan_order([a1, (0, 60, 100, 70), (150, 60, 250, 70)], 10.0) == [0, 1, 2]


def _scan_pdf(pages, size=(612, 792)):
    pdf = pdfium.PdfDocument.new()
    for im in pages:
        page = pdf.new_page(*size)
        obj = pdfium.PdfImage.new(pdf)
        obj.set_bitmap(pdfium.PdfBitmap.from_pil(im.convert("RGB")))
        obj.set_matrix(pdfium.PdfMatrix().scale(*size))
        page.insert_obj(obj)
        page.gen_content()
    return pdf


def _page(*lines):
    page = Image.new("L", (1700, 2200), 235)
    d = ImageDraw.Draw(page)
    for y, n in lines:
        _word(d, 200, y, n)
    return page


def test_a_scanned_page_is_read_line_by_line_and_a_picture_on_a_page_is_not():
    pdf = _scan_pdf([_page((300, 2), (500, 5))])
    predict = lambda images: ["wide" if im.width > 200 else "short" for im in images]
    assert [l.text for l in read_page(pdf[0], predict)] == ["short", "wide"]
    boxes = [b.box for b in page_blobs(pdf[0])]
    assert abs(boxes[0][0] - 72) < 1 and abs(boxes[0][1] - 108) < 1  # 200 and 300 px of 1700 x 2200, in pt
    small = pdfium.PdfDocument.new()
    page = small.new_page(612, 792)
    obj = pdfium.PdfImage.new(small)
    obj.set_bitmap(pdfium.PdfBitmap.from_pil(_page((300, 2)).convert("RGB")))
    obj.set_matrix(pdfium.PdfMatrix().scale(300, 400))
    page.insert_obj(obj)
    page.gen_content()
    assert page_blobs(page) == [] and read_page(page, predict) == []


def test_scanned_pages_become_one_note_in_order_without_their_own_pictures(tmp_path):
    pdf = _scan_pdf([_page((300, 2), (2050, 5)), _page((60, 5), (500, 2))])
    predict = lambda images: ["wide" if im.width > 200 else "short" for im in images]
    title, text = read_note(pdf, [1, 2], predict, tmp_path / "pictures", "pictures")
    assert title is None and text.split("\n\n")[1:] == ["short\nwide\nwide\nshort\n"]
    assert not (tmp_path / "pictures").exists()


def test_blobs_are_drawn_alone_and_a_table_row_side_by_side():
    page = Image.new("L", (900, 400), 240)
    d = ImageDraw.Draw(page)
    _word(d, 100, 100, 1)
    _word(d, 700, 100, 1)
    _word(d, 100, 160, 5)
    blobs = find_rows(find_blobs(np.asarray(page), 0.5))
    top = [b for b in blobs if b.box[1] < 60]
    assert all(isinstance(b, Blob) for b in top) and len(top) == 2
    alone = np.asarray(_image(top[:1]).convert("L"))
    assert alone[:6].min() == 255 and alone[-6:].min() == 255  # nothing of the line under it
    row = _row_image([[b] for b in top], 20.0)
    assert row.width < _image(top).width / 2
