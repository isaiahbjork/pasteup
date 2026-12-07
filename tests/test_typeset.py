import numpy as np
import pytest

from pasteup.config import TextStyle
from pasteup.typeset import Overflow, flow_around, runs, set_block

BODY = TextStyle(font="Inter", size=40)
HEAD = TextStyle(font="Fraunces", size=120, weight=900, case="upper")


def test_block_wraps_within_the_column():
    b = set_block("a calmer barrier by morning, in three steps", BODY, x=60, y=200, width=500, max_lines=4)
    assert len(b.lines) >= 2
    assert all(ln.x >= 60 and ln.x + ln.width <= 560.5 for ln in b.lines)


def test_headline_shrinks_before_it_gives_up():
    b = set_block("tight, flaky skin?", HEAD, x=0, y=0, width=700, max_lines=2)
    assert b.size < 120 and len(b.lines) <= 2


def test_overflow_names_the_field():
    with pytest.raises(Overflow) as e:
        set_block("word " * 80, BODY, x=0, y=0, width=300, max_lines=2, field_name="slides.feature.body")
    assert e.value.field == "slides.feature.body"
    assert "room for 2" in e.value.message


def test_text_flows_around_a_photo():
    occ = np.zeros((1920, 1080), bool)
    occ[600:1500, 540:] = True  # a photo on the right half
    b = flow_around("word " * 60, BODY, x0=60, x1=1000, y0=500, y1=1600, occupied=occ, pad=30)
    for ln in b.lines:
        if 560 < ln.baseline < 1560:
            assert ln.x + ln.width <= 540 - 30 + 1


def test_bold_runs_keep_their_punctuation():
    assert runs("it is **bitter, not sweet**. done") == [
        ("it", False), ("is", False), ("bitter,", True), ("not", True), ("sweet.", True), ("done", False)
    ]


def test_the_next_line_clears_a_comma_and_the_underline():
    style = TextStyle(font="Fraunces", size=138, weight=900, case="upper", line_height=0.96, underline=True)
    b = set_block("tight, flaky skin? your jaw, again", style, x=0, y=0, width=900, max_lines=4)
    from pasteup.typeset import _line_bottom, cap_height

    for prev, nxt in zip(b.lines, b.lines[1:]):
        ink_bottom = prev.baseline + _line_bottom(style, b.size, prev)
        assert nxt.baseline - cap_height(style, b.size) > ink_bottom


def test_flowed_text_does_not_end_on_one_word():
    occ = np.zeros((1920, 1080), bool)
    for width in range(700, 1000, 20):  # whatever the measure, the last line holds more than one word
        b = flow_around("the boring step is the one that protects the rest of it, and it counts", BODY,
                        x0=60, x1=60 + width, y0=300, y1=1400, occupied=occ)
        assert len(b.lines) == 1 or len(b.lines[-1].words) > 1, width


def test_quotes_are_typographic():
    from pasteup.typeset import cased

    assert cased("it wasn't \"random\"", "upper") == "IT WASN’T “RANDOM”"
