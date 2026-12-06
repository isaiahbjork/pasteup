import numpy as np
from PIL import Image
import pytest

from pasteup.analyze import analyze
from pasteup.geometry import Item, Placement, top_left


@pytest.mark.parametrize("angle", [0.0, 17.0, -9.0])
def test_point_transform_matches_the_rendered_sprite(cutout_factory, angle):
    c = cutout_factory("marker", shape="rect", box=(50, 50, 350, 450))
    rgb = np.asarray(c.rgb).copy()
    rgb[120:126, 260:266] = (0, 255, 0)  # a green dot at crop (210..216, 70..76)
    c.rgb = Image.fromarray(rgb)
    item = Item(c, analyze(c))
    p = Placement("marker", height=600, cx=500, cy=900, angle=angle, z=0)
    sprite = np.asarray(item.sprite(p, 1.0))
    x0, y0 = top_left(sprite.shape[:2], p, 1.0)
    g = (sprite[:, :, 1] > 200) & (sprite[:, :, 0] < 80) & (sprite[:, :, 3] > 200)
    ys, xs = np.nonzero(g)
    found = np.array([xs.mean() + x0, ys.mean() + y0])
    predicted = item.to_canvas(p, np.array([[213.0, 73.0]], np.float32))[0]
    assert np.abs(found - predicted).max() < 3.0


def test_masks_are_cached_per_height_and_angle(cutout_factory):
    c = cutout_factory("jar")
    item = Item(c, analyze(c))
    p = Placement("jar", 500, 300, 300, 4.0, 0)
    assert item.mask(p, 0.2) is item.mask(Placement("jar", 501, 10, 10, 4.0, 1), 0.2)
