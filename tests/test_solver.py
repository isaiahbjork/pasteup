import numpy as np
import pytest

from pasteup.analyze import analyze
from pasteup.collage import Frame, InfeasibleLayout, solve, verify
from pasteup.geometry import Item, Rect, top_left


def scene(cutout_factory):
    """A person cut by the bottom and left of their photo, hands cut by the right, two products."""
    face = [{"x": 0.35, "y": 0.15, "w": 0.3, "h": 0.22, "confidence": 0.9}]
    person = cutout_factory("person", (400, 520), "rect", (0, 60, 300, 520), (180, 120, 100), face)
    hands = cutout_factory("hands", (400, 400), "rect", (120, 140, 400, 400), (210, 170, 150))
    jar = cutout_factory("jar", (300, 300), "ellipse", (40, 60, 260, 260), (90, 140, 200))
    tube = cutout_factory("tube", (240, 520), "rect", (70, 30, 170, 500), (120, 180, 120))
    return [Item(c, analyze(c)) for c in (person, hands, jar, tube)]


FRAME = Frame(1080, 1920, [Rect(120, 260, 960, 700)], band_top=740)


def test_layout_hides_every_cut_and_keeps_the_type_clear(cutout_factory):
    items = scene(cutout_factory)
    lay = solve(items, FRAME, count=3, hero="person", seed=3, quick_iters=80, long_iters=500)
    assert lay.report.feasible, lay.notes
    by_id = {i.id: i for i in items}
    showing = [pt for pts in verify(lay, by_id, FRAME).values() for pt in pts if pt[2] is None]
    assert showing == []
    union = np.zeros((1920, 1080), bool)
    for p in lay.placements:
        a = np.asarray(by_id[p.id].sprite(p, 1.0))[:, :, 3] >= 128
        x, y = top_left(a.shape, p, 1.0)
        sx0, sy0 = max(0, -x), max(0, -y)
        sx1, sy1 = min(a.shape[1], 1080 - x), min(a.shape[0], 1920 - y)
        union[y + sy0 : y + sy1, x + sx0 : x + sx1] |= a[sy0:sy1, sx0:sx1]
    assert not union[260:700, 120:960].any()


def test_same_inputs_and_seed_give_the_same_layout(cutout_factory):
    a = solve(scene(cutout_factory), FRAME, count=3, seed=9, quick_iters=60, long_iters=200)
    b = solve(scene(cutout_factory), FRAME, count=3, seed=9, quick_iters=60, long_iters=200)
    assert a.to_dict() == b.to_dict()


def test_photos_cut_at_the_top_are_left_out_with_a_reason(cutout_factory):
    tops = [cutout_factory(f"top{i}", (300, 400), "rect", (50, 0, 250, 300)) for i in range(3)]
    items = [Item(c, analyze(c)) for c in tops]
    with pytest.raises(InfeasibleLayout, match="needs 3 photos"):
        solve(items, FRAME, count=3)


def test_a_photo_cut_on_both_sides_is_never_enlarged_past_the_cap(cutout_factory):
    from pasteup.collage import eligible
    from pasteup.slides import anchored

    wide = Item(cutout_factory("band", (500, 300), "rect", (0, 40, 500, 300)), analyze(cutout_factory("band", (500, 300), "rect", (0, 40, 500, 300))))
    ok, why = eligible(wide)
    assert not ok and "1.3x" in why  # it would have to span the 1080 px slide
    p, as_print = anchored(wide, 1080, 1920, top_limit=600, max_w=900)
    assert as_print and p.height <= wide.max_height + 0.5
