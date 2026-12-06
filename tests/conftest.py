import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

os.environ["PASTEUP_NO_VISION"] = "1"  # hermetic: never call Apple Vision from tests

from pasteup.cutout import Cutout

ROOT = Path(__file__).resolve().parents[1]


def make_cutout(cid: str, size=(400, 500), shape="ellipse", box=None, color=(200, 60, 40), faces=None) -> Cutout:
    """A synthetic photo: a coloured shape on grey, with a matching alpha mask."""
    w, h = size
    alpha = Image.new("L", size, 0)
    d = ImageDraw.Draw(alpha)
    box = box or (w * 0.2, h * 0.15, w * 0.8, h * 0.85)
    if shape == "ellipse":
        d.ellipse(box, fill=255)
    else:
        d.rectangle(box, fill=255)
    rgb = Image.new("RGB", size, (128, 128, 128))
    rgb.paste(Image.new("RGB", size, color), (0, 0), alpha)
    return Cutout(cid, Path(f"{cid}.png"), rgb, np.asarray(alpha).copy(), "alpha", faces or [])


@pytest.fixture
def cutout_factory():
    return make_cutout
