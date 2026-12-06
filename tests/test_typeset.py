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
