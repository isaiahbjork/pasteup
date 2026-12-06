import numpy as np
from PIL import Image

from pasteup.analyze import analyze, find_cuts, spectral_saliency, subject_bbox
from pasteup.cutout.keyed import key_background


def test_uncut_subject_has_no_cuts(cutout_factory):
    f = analyze(cutout_factory("jar"))
    assert f.cuts == []
    assert f.kind == "cutout"
    x0, y0, x1, y1 = f.bbox
    assert (x0, y0) == (80, 75) and abs(x1 - 320) <= 1 and abs(y1 - 425) <= 1


def test_subject_running_off_the_bottom_is_cut_there(cutout_factory):
    c = cutout_factory("person", shape="rect", box=(100, 120, 300, 500))
    f = analyze(c)
    assert f.cut_sides() == {"bottom"}
    (a, b), = f.cuts[0].segments
    assert a <= 1 and b >= 199  # the whole width of the subject, in crop coordinates


def test_a_hair_touching_the_edge_is_not_a_cut():
    alpha = np.zeros((500, 400), np.uint8)
    alpha[100:400, 100:300] = 255
    alpha[200:203, 0:100] = 255  # a 3 px wisp reaching the left edge
    assert find_cuts(alpha, subject_bbox(alpha)) == []


def test_two_sides_and_spans():
    alpha = np.zeros((500, 400), np.uint8)
    alpha[250:500, 0:200] = 255  # touches left (rows 250-499) and bottom (cols 0-199)
    cuts = {c.side: c for c in find_cuts(alpha, subject_bbox(alpha))}
    assert set(cuts) == {"left", "bottom"}
    assert cuts["left"].span == (0, 250)
    assert cuts["bottom"].span == (0, 200)


def test_a_person_whose_body_ends_inside_the_photo_gets_an_implied_bottom_cut(cutout_factory):
    face = [{"x": 0.35, "y": 0.2, "w": 0.3, "h": 0.2, "confidence": 0.9}]
    c = cutout_factory("towel", shape="rect", box=(100, 60, 300, 380), faces=face)
    f = analyze(c)
    assert f.focal_source == "face"
    assert [(x.side, x.implied) for x in f.cuts] == [("bottom", True)]


def test_saliency_is_normalised():
    rng = np.random.default_rng(0)
    img = (rng.random((120, 90, 3)) * 40).astype(np.uint8)
    img[40:60, 30:50] = 255
    s = spectral_saliency(img)
    assert s.min() >= 0 and abs(s.max() - 1) < 1e-6


def test_keyed_fallback_finds_a_subject_on_plain_paper():
    w, h = 300, 400
    yy, xx = np.mgrid[0:h, 0:w]
    bg = np.stack([200 + xx * 0.05, 190 + yy * 0.03, 180 + 0 * xx], axis=2)
    subject = ((xx - 150) / 70) ** 2 + ((yy - 220) / 120) ** 2 <= 1
    img = np.where(subject[..., None], np.array([40, 90, 160]), bg).astype(np.uint8)
    m = key_background(img)
    assert m is not None
    got = m >= 128
    iou = (got & subject).sum() / (got | subject).sum()
    assert iou > 0.9


def test_keyed_fallback_refuses_a_busy_scene():
    rng = np.random.default_rng(1)
    img = (rng.random((300, 300, 3)) * 255).astype(np.uint8)
    assert key_background(img) is None
