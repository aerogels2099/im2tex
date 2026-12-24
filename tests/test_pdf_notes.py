import ctypes

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image

from im2tex.ink import PdfStroke, Table
from im2tex.pdf_notes import (Line, _image, _read, _side_by_side, _split_row, _two_problems, group_notes,
                              join_side_notes, latex, markdown_table, note_lines, read_lines, read_note, read_page,
                              to_markdown, typed_lines, written_lines)


def test_a_note_in_parentheses_joins_the_line_on_its_row():
    lines = [Line("$$\\equiv x$$", (10, 10, 50, 20)), Line("$$= y$$", (10, 30, 40, 40)),
             Line("(De Morgan's Law)", (80, 8, 120, 17)), Line("(see above)", (10, 60, 50, 70))]
    assert join_side_notes(lines) == [Line("$\\equiv x$ (De Morgan's Law)", (10, 8, 120, 20)),
                                      Line("$$= y$$", (10, 30, 40, 40)), Line("(see above)", (10, 60, 50, 70))]


def test_markdown_keeps_written_lines_apart_and_problem_numbers_in_bold():
    lines = ["12. There exists an irrational number and", "a rational number whose product is rational",
             "15. b) True", "d) True", "$$x = 1$$", "so x is odd", "- 3 apples", "3 125", "2. $ x $ is odd"]
    assert to_markdown("5.3-4 Homework", "Thursday, September 11, 2025 4:04 PM", lines) == (
        "# 5.3-4 Homework\n\n*Thursday, September 11, 2025 4:04 PM*\n\n"
        "**12.** There exists an irrational number and\na rational number whose product is rational\n\n"
        "**15. b)** True\n\n**d)** True\n\n$$\nx = 1\n$$\n\nso x is odd\n\n\\- 3 apples\n\n3 125\n\n**2.** $x$ is odd\n")
    assert to_markdown(None, "Monday, December 15, 2025 1:31 AM", ["x"]) == "# Monday, December 15, 2025 1:31 AM\n\nx\n"


def test_latex_is_written_compactly():
    assert latex(r"\frac { 2 ^ { x } } { \ln 2 } | _ { 0 } ^ { 1 }".split()) == r"\frac{2^x}{\ln 2}\Big|_0^1"
    assert latex(r"\int _ { 0 } ^ { 1 } 2 ^ { x } d x".split()) == r"\int_0^1 2^x dx"
    assert latex(r"= - 3 x ^ { 2 } + 2 x , x \in \mathbb { R }".split()) == r"= -3x^2 + 2x, x \in \mathbb{R}"
    assert latex(r"| x | ^ { 2 } = x ^ { 1 0 }".split()) == r"|x|^2 = x^{10}"  # an absolute value keeps its bar
    assert (latex(r"| A | = | \begin{matrix} 1 & 2 \\ 3 & 4 \end{matrix} |".split())
            == r"|A| = \begin{vmatrix}1 &2 \\ 3 &4\end{vmatrix}")


def test_a_solution_is_one_centered_block_aligned_at_its_relations():
    lines = [r"4. $ \int _ { 0 } ^ { 1 } x d x $", r"$$= \frac { 1 } { 2 }$$", r"$$u = x ^ { 2 }$$",
             r"$ \equiv p $ (De Morgan's Law)", r"$$\int _ { 0 } ^ { 2 } x d x$$", "$$= 2$$",  # the next problem
             r"So the area is $ \frac { 1 } { 2 } $", "$$x + 1$$", "$$y$$"]
    assert to_markdown("T", None, lines) == (
        "# T\n\n**4.**\n\n"
        "$$\n\\begin{aligned}\n\\int_0^1 xdx &= \\frac{1}{2} \\\\\nu &= x^2 \\\\\n"
        "&\\equiv p && \\text{(De Morgan's Law)}\n\\end{aligned}\n$$\n\n"
        "$$\n\\int_0^2 xdx = 2\n$$\n\n"
        "So the area is $\\frac{1}{2}$\n\n$$\n\\begin{gathered}\nx + 1 \\\\\ny\n\\end{gathered}\n$$\n")


def test_a_first_row_without_a_relation_goes_on_the_row_of_its_first_step():
    lines = ["$$( 0 . 2 ) ( 0 . 3 ) + ( 0 . 1 ) ( 0 . 8 )$$", "$$= 0 . 0 6 + 0 . 0 8$$", "$$= 0 . 1 4$$"]
    assert to_markdown("T", None, lines) == (
        "# T\n\n$$\n\\begin{aligned}\n(0.2)(0.3) + (0.1)(0.8) &= 0.06 + 0.08 \\\\\n&= 0.14\n\\end{aligned}\n$$\n")
    lines = ["$$0 1 2 3$$", r"$$\ell$$", "$$E ( Y )$$", "$$= 2$$", "$$= 2 . 8$$"]  # rows nothing goes on from
    assert to_markdown("T", None, lines) == (
        "# T\n\n$$\n0123\n$$\n\n$$\n\\ell\n$$\n\n$$\n\\begin{aligned}\nE(Y) &= 2 \\\\\n&= 2.8\n\\end{aligned}\n$$\n")


def test_a_substitution_noted_between_steps_goes_after_them():
    lines = ["$$\\int f d x$$", "$$= \\int g d x$$", "$$d u = 2 x$$", "$$= \\int u d u$$"]
    assert to_markdown("T", None, lines) == (
        "# T\n\n$$\n\\begin{aligned}\n\\int fdx &= \\int gdx \\\\\n&= \\int udu\n\\end{aligned}\n$$\n\n$$\ndu = 2x\n$$\n")


def test_a_problem_label_read_into_the_math_is_taken_out():
    lines = ["4. $ a ) : Q ( - 2 , 1 ) $", "$$1 4 . 2 5 x ^ { 2 } = c ^ { 2 }$$", "$ c ) $ It was good",
             "$$1 . 8 1 = x$$", "$$1 2 )$$", "13, $ y = 4 9 $"]  # 14. then 25x^2; 1.81 a decimal; 13, for 13.
    assert to_markdown("T", None, lines) == (
        "# T\n\n**4. a)**\n\n$$\nQ(-2, 1)\n$$\n\n**14.**\n\n$$\n25x^2 = c^2\n$$\n\n**c)** It was good\n\n"
        "$$\n1.81 = x\n$$\n\n**12)**\n\n**13.**\n\n$$\ny = 49\n$$\n")


def test_a_proofs_numbered_steps_are_one_table():
    lines = [r"44) 1. $ r \vee s $ (premise b)", r"2. $ \sim q \vee s $ (premise d)", r"$ \therefore s $ (step 1)",
             "$$x = 1$$"]
    assert to_markdown("T", None, lines) == (
        "# T\n\n**44)**\n\n$$\n\\begin{aligned}\n\\text{1.}\\quad & r \\vee s && \\text{(premise b)} \\\\\n"
        "\\text{2.}\\quad & \\sim q \\vee s && \\text{(premise d)} \\\\\n& \\therefore s && \\text{(step 1)}\n"
        "\\end{aligned}\n$$\n\n$$\nx = 1\n$$\n")


def test_the_math_of_lines_the_runs_read_differently_is_colored_to_check():
    lines = [r"$$\int _ { 0 } ^ { 1 } x d x$$", r"$$= \frac { 1 } { 2 }$$", "$$= 3$$", "So $ x = 1 $ here",
             r"1. $ r \vee s $ (premise b)", "$$y$$"]
    assert to_markdown("T", None, lines, {1, 3, 4, 5}) == (  # the first row is joined to an unsure one
        "# T\n\n$$\n\\begin{aligned}\n\\color{orange} \\int_0^1 xdx &\\color{orange} = \\frac{1}{2} \\\\\n&= 3\n"
        "\\end{aligned}\n$$\n\nSo $\\color{orange} x = 1$ here\n\n"
        "$$\n\\begin{aligned}\n\\text{1.}\\quad & \\color{orange} r \\vee s && \\text{(premise b)}\n\\end{aligned}\n$$"
        "\n\n$$\n\\color{orange} y\n$$\n")


def test_a_table_row_read_as_one_line_splits_at_its_commas():
    assert _split_row(r"$ - 5 , - 4 , \frac { 1 } { 3 , 6 } $", 3) == [
        "$ - 5 $", "$ - 4 $", r"$ \frac { 1 } { 3 , 6 } $"]
    assert _split_row("11, 20, 51", 3) == ["11", "20", "51"]
    assert _split_row(r"$ \frac { 1 } { 3 6 } \frac { 2 } { 3 6 } $", 2) is None  # the comma wasn't read


def test_a_table_is_written_as_a_markdown_table():
    table = markdown_table([["3. $ p $", "$ p \\rightarrow q $"], ["T", "F"]])
    assert table == "| 3. $ p $ | $ p \\rightarrow q $ |\n|---|---|\n| T | F |"
    assert to_markdown("T", None, ["3.", markdown_table([["$ p $", "$ p \\rightarrow q $"], ["T", "F"]]), "so p"]) == (
        "# T\n\n**3.**\n\n| $p$ | $p \\rightarrow q$ |\n|---|---|\n| T | F |\n\nso p\n")


def _stroke(x, y, s):
    return PdfStroke([np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], float)], (x, y, x + s, y + s), False)


def test_two_problems_side_by_side_found_as_one_line_are_read_as_two():
    left, right = [_stroke(10, 100, 5), _stroke(20, 100, 6)], [_stroke(40, 100, 5)]
    reads = {_image(left).size: "1. $ x $", _image(right).size: "2. $ y $"}
    predict = lambda images: [reads.get(im.size, "") for im in images]
    halves = _two_problems(left + right, "1. $ x $ 2. $ y $", predict)
    assert [(line.text, line.box) for line in halves] == [("1. $ x $", (10, 100, 26, 106)),
                                                          ("2. $ y $", (40, 100, 45, 105))]
    assert _two_problems(left + right, "1. $ x $ and $ y $", predict) is None  # no second number: one line


def test_formulas_side_by_side_read_as_one_are_two():
    left, right = [_stroke(10, 100, 5), _stroke(18, 100, 5)], [_stroke(40, 100, 5), _stroke(47, 100, 5), _stroke(54, 100, 5)]

    def reading(a, b):
        reads = {_image(left).size: a, _image(right).size: b}
        return lambda images: [reads.get(im.size, "") for im in images]

    halves = _side_by_side(left + right, r"$$u = \sin x d u = \cos x$$", reading(r"$ u = \sin x $", r"$ d u = \cos x $"))
    assert [(line.text, line.box) for line in halves] == [(r"$$u = \sin x$$", (10, 100, 23, 105)),
                                                          (r"$$d u = \cos x$$", (40, 100, 59, 105))]
    # A chain's next step, formulas joined by a comma (even one the left side's reading loses) and a formula with
    # one relation stay one line.
    assert _side_by_side(left + right, "$$x = 2 = 5$$", reading("$ x = 2 $", "$ = 5 $")) is None
    assert _side_by_side(left + right, r"$$\forall x > 0 , \exists y > 0$$",
                         reading(r"$ \forall x > 0 $", r"$ \exists y > 0 $")) is None
    assert _side_by_side(left + right, "$$x + 1 = 2 y$$", reading("$ x + 1 $", "$ = 2 y $")) is None


def test_a_reading_with_an_unpaired_dollar_keeps_the_likeliest_mended_one():
    liked = {r"5. e ) $ \{ 0 1 \} $", r"$ F ( c ) = \{ 1 $"}  # the readings the model finds likeliest
    choose = lambda images, options: [max(options, key=lambda o: o in liked)]
    for read, mended in ((r"5. $ e ) $ \{ 0 1 \} $", r"5. e ) $ \{ 0 1 \} $"), (r"$ F ( c ) = \{ 1", r"$ F ( c ) = \{ 1 $")):
        predict = lambda images: [read]
        predict.choose = choose
        assert _read([[_stroke(10, 100, 5)]], predict)[0][0] == mended
    predict = lambda images: [r"costs \$ 5 and $ x $"]  # an escaped dollar is text: nothing to mend
    assert _read([[_stroke(10, 100, 5)]], predict)[0][0] == r"costs \$ 5 and $ x $"


def test_a_sign_read_as_the_word_a_between_two_formulas_can_be_one_formula_again():
    seen = []
    predict = lambda images: [r"$ x = 1 $ a $ 2 $"]
    predict.choose = lambda images, options: seen.extend(options) or [options[3]]
    assert _read([[_stroke(10, 100, 5)]], predict)[0][0] == r"$ x = 1 \cdot 2 $"
    assert seen == [r"$ x = 1 + 2 $", r"$ x = 1 - 2 $", r"$ x = 1 = 2 $", r"$ x = 1 \cdot 2 $", r"$ x = 1 \approx 2 $"]
    predict = lambda images: [r"a $ x $ a $ y $"]  # more than the two formulas and the a: left as read
    assert _read([[_stroke(10, 100, 5)]], predict)[0][0] == r"a $ x $ a $ y $"


def test_a_line_the_runs_read_differently_is_unsure():
    predict = lambda images: ["$ x $"]
    assert read_lines([[_stroke(10, 100, 5)]], predict) == [Line("$$x$$", (10, 100, 15, 105), False)]
    predict.doubts = lambda images: [("$ x $", True)]
    assert read_lines([[_stroke(10, 100, 5)]], predict) == [Line("$$x$$", (10, 100, 15, 105), True)]


def test_a_mended_reading_is_unsure():
    predict = lambda images: [r"$ F ( c ) = 1"]  # a $ missing
    predict.choose = lambda images, options: options[1:2]
    assert _read([[_stroke(10, 100, 5)]], predict)[0] == (r"$ F ( c ) = 1 $", True)
    predict = lambda images: ["$ x $ a $ 2 $"]  # a sign read as a word
    predict.choose = lambda images, options: options[:1]
    assert _read([[_stroke(10, 100, 5)]], predict)[0] == ("$ x + 2 $", True)


def _table(n, m):
    rows = [[[_stroke(20 * j, 20 * i, 5 + i + 0.1 * j)] for j in range(m)] for i in range(n)]
    return Table([s for row in rows for c in row for s in c], rows)


def test_a_tables_unsure_cells_are_its_own():
    table = _table(3, 3)
    odd = _image(table.rows[1][2]).tobytes()
    predict = lambda images: ["T"] * len(images)
    predict.doubts = lambda images: [("T", True) for _ in images]
    predict.choose = lambda images, options: ["T"] * len(images)
    predict.choose_doubts = lambda images, options: [("T", im.tobytes() == odd) for im in images]
    line, = read_lines([table], predict)  # a truth table: the head as read, the body by its choices
    assert line.unsure and {(r, j) for r, j in line.cells if r} >= {(1, 2)}
    assert {(0, 0), (0, 1), (0, 2)} <= line.cells
    del predict.doubts
    predict.choose_doubts = lambda images, options: [("T", False) for _ in images]
    line, = read_lines([table], predict)
    assert not line.unsure and not line.cells


def test_unsure_table_cells_and_words_are_marked_in_markdown():
    check = r"$\color{orange}\text{(?)}$"
    table = markdown_table([["$ | x | $", "q"], ["T", "$ 1 $"], ["F", "$ 2 $"]])
    assert to_markdown("T", None, [table, "So it holds", "3.", "4."], {(0, 0, 0), (0, 1, 0), (0, 2, 1), 1, 2}) == (
        "# T\n\n| $\\color{orange} \\|x\\|$ | q |\n|---|---|\n" + f"| T {check} | $1$ |\n"
        "| F | $\\color{orange} 2$ |\n\n" + f"So it holds {check}\n\n**3.** {check}\n\n**4.**\n")


def test_a_handwritten_epsilon_is_written_as_the_hand_writes_it():
    predict = lambda images: [r"$ \forall \epsilon > 0 , \epsilon _ { 1 } \in \epsilonx $"]
    assert _read([[_stroke(10, 100, 5)]], predict)[0][0] == r"$ \forall \varepsilon > 0 , \varepsilon _ { 1 } \in \epsilonx $"


def test_a_line_at_a_page_break_is_read_once_and_whole():
    a = [_stroke(10, 100, 5), _stroke(20, 100, 6), _stroke(30, 100, 5.5),  # a line
         _stroke(10, 785, 7), _stroke(22, 786, 6.5), _stroke(34, 785, 7.5)]  # a line at the bottom
    b = [_stroke(10, 51, 7), _stroke(22, 52, 6.5), _stroke(34, 51, 7.5),  # the same strokes, 734 pt up
         _stroke(46, 52, 8),  # the rest of that line, only on this page
         _stroke(10, 300, 6), _stroke(20, 300, 6.2), _stroke(30, 300, 5.8)]
    lines, offsets = note_lines([a, b])
    assert offsets == [0.0, 734.0]
    assert [[round(s.box[1]) for s in line] for line in lines] == [[100] * 3, [785, 786, 785, 786], [1034] * 3]
    lines, _ = note_lines([a, b[:3] + b[4:]])  # drawn whole on both pages: read once
    assert [len(line) for line in lines] == [3, 3, 3]


def _note_pdf(pages):
    """A PDF of 595 x 843 pt pages, each with typed lines (text, x, baseline y down), ink squares (x, y, size) or
    rectangles (x, y, width, height) and optionally pictures (x, y, size)."""
    pdf = pdfium.PdfDocument.new()
    for typed, squares, *pictures in pages:
        page = pdf.new_page(595, 843)
        for x, y, s in pictures[0] if pictures else []:
            img = pdfium.PdfImage.new(pdf)
            img.set_bitmap(pdfium.PdfBitmap.from_pil(Image.new("RGB", (8, 8), "gray")))
            img.set_matrix(pdfium.PdfMatrix().scale(s, s).translate(x, 843 - y - s))
            page.insert_obj(img)
        for text, x, y in typed:
            obj = pdfium_c.FPDFPageObj_NewTextObj(pdf.raw, b"Helvetica", 10.0)
            ws = (text + "\0").encode("utf-16-le")
            pdfium_c.FPDFText_SetText(obj, (ctypes.c_ushort * (len(ws) // 2)).from_buffer_copy(ws))
            pdfium_c.FPDFPageObj_Transform(obj, 1, 0, 0, 1, x, 843 - y)
            pdfium_c.FPDFPage_InsertObject(page.raw, obj)
        for x, y, s, *t in squares:
            t = t[0] if t else s
            obj = pdfium_c.FPDFPageObj_CreateNewPath(x, 843 - y)
            for px, py in ((x + s, 843 - y), (x + s, 843 - y - t), (x, 843 - y - t)):
                pdfium_c.FPDFPath_LineTo(obj, px, py)
            pdfium_c.FPDFPath_Close(obj)
            pdfium_c.FPDFPageObj_SetFillColor(obj, 0, 0, 0, 255)
            pdfium_c.FPDFPath_SetDrawMode(obj, pdfium_c.FPDF_FILLMODE_WINDING, 0)
            pdfium_c.FPDFPage_InsertObject(page.raw, obj)
        pdfium_c.FPDFPage_GenerateContent(page.raw)
    return pdf


def test_a_note_reads_its_title_and_date_and_leaves_out_footers(tmp_path):
    pdf = _note_pdf([
        ([("5.3-4 Homework", 73, 50), ("Thursday, September 11, 2025 4:04 PM", 72, 75), ("MA-UY 1124 Page 1", 250, 835),
          ("PS", 300, 432), ("1", 300, 444)],  # an attached file's name, wrapped under its icon
         [(100, 200, 8), (110, 200, 9)], [(300, 400, 24)]),
        ([("MA-UY 1124 Page 2", 250, 835)], [(100, 300, 7)]),
        ([("Homework 6", 73, 50), ("Tuesday, October 20, 2026 11:36 PM", 72, 75)], []),
    ])
    assert [t.text for t in typed_lines(pdf[0])] == ["5.3-4 Homework", "Thursday, September 11, 2025 4:04 PM",
                                                     "MA-UY 1124 Page 1", "PS", "1"]
    assert group_notes(pdf, [1, 2, 3]) == [[1, 2], [3]] and group_notes(pdf, [2, 3]) == [[2], [3]]
    reads = iter(["One", "Two"])  # the line on page 1, then page 2's
    title, text = read_note(pdf, [1, 2], lambda images: [next(reads) for _ in images], tmp_path, "pictures")
    assert title == "5.3-4 Homework"
    assert text == ("# 5.3-4 Homework\n\n*Thursday, September 11, 2025 4:04 PM*\n\nOne\n\n*Attached file: PS1*\n\n"
                    "Two\n")


def test_transcribed_lines_take_the_places_of_the_lines_found():
    found = [Line("$$x = 1$$", (10, 100, 50, 110)), Line(r"$$\int t r i c k$$", (10, 300, 50, 310)),  # a stray mark
             Line("$$y = 3$$", (10, 780, 50, 790)),  # where pages 1 and 2 overlap, so transcribed on both
             Line("$$z = 5$$", (10, 1000, 50, 1010))]
    pages = ["$$x = 1$$\n$$y = 2$$\n", "$$y = 2$$\n$$w=4$$\n$$z = 5$$\n[figure]\n"]
    lines = written_lines(found, pages)
    assert [l.text for l in lines] == ["$$x = 1$$", "$$y = 2$$", "$$w = 4$$", "$$z = 5$$"]
    assert lines[0].box == (10, 100, 50, 110) and lines[-1].box == (10, 1000, 50, 1010)
    lines = written_lines([found[0], found[2], found[3]], ["$$x = 1$$\n$$v = 0$$\n$$y = 2$$\n", "$$z = 5$$\n"])
    assert [l.box[1] for l in lines] == [100, 100, 780, 1000]  # v = 0 not found: where the line before it is


def test_the_same_writing_either_side_of_a_page_break_found_twice_is_two_lines_and_a_cut_table_is_joined():
    found = [Line("d ) True", (10, 700, 50, 710)), Line("d ) True", (10, 900, 50, 910)),
             Line("| $ p $ | $ q $ |\n|---|---|\n| T | T |\n| T | F |", (10, 1600, 50, 1700))]
    pages = ["d) True\n", "d) True\n| $p$ | $q$ |\n|---|---|\n| T | T |\n",  # the table's head at page 2's foot
             "| $p$ |  |\n|---|---|\n| T | T |\n| T | F |\n"]  # all its rows on page 3, its head cut
    assert [l.text for l in written_lines(found, pages)] == [
        "d) True", "d) True", "| $ p $ | $ q $ |\n|---|---|\n| T | T |\n| T | F |"]


def test_a_note_whose_written_pages_are_all_transcribed_takes_its_lines_from_them(tmp_path):
    pdf = _note_pdf([([("Notes", 73, 50), ("Thursday, September 11, 2025 4:04 PM", 72, 75)],
                      [(100, 200, 8), (110, 200, 9)]), ([], [(100, 300, 7)]), ([], [])])
    predict = lambda images: ["One"] * len(images)
    predict.unchecked = lambda images: checked.append(False) or ["One"] * len(images)
    checked = []  # the labels are the note's lines: no other run needs to check the readings
    _, text = read_note(pdf, [1, 2, 3], predict, tmp_path, "pictures", {1: "Uno\n", 2: "$$x^2$$\n"})
    assert checked == [False]
    assert text.endswith("PM*\n\nUno\n\n$$\nx^2\n$$\n")
    _, text = read_note(pdf, [1, 2, 3], predict, tmp_path, "pictures", {1: "Uno\n"})  # page 2 not transcribed: read
    assert text.endswith("PM*\n\nOne\n\nOne\n") and checked == [False]


def test_a_page_read_alone_has_its_drawings_as_figures():
    pdf = _note_pdf([([], [(100, 200, 8), (110, 200, 9), (120, 200, 7),  # a line of writing
                           (300, 400, 60, 1), (330, 370, 1, 60)])])  # under it, a level line across an upright one
    assert [line.text for line in read_page(pdf[0], lambda images: ["One"])] == ["One", "[figure]"]
