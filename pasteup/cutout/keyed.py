"""Pure-numpy fallback cutout for photos shot on a plain background.

Fits a linear colour gradient to the border pixels (studio paper is rarely flat),
keys out everything close to it, keeps the main subject and fills its holes.
Returns None when the border isn't plain enough to trust; the caller then uses
the photo as a card instead of guessing.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

from ..raster import components, downscale

WORK = 384  # long side the mask is solved at


def key_background(rgb: np.ndarray) -> np.ndarray | None:
    full_h, full_w = rgb.shape[:2]
    small, _ = downscale(rgb, WORK)
    img = small.astype(np.float32)
    h, w = img.shape[:2]
    b = max(2, round(0.03 * min(h, w)))

    border = np.zeros((h, w), bool)
    border[:b], border[-b:], border[:, :b], border[:, -b:] = True, True, True, True
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    design = np.stack([np.ones(border.sum()), xx[border] / w, yy[border] / h], axis=1)
    coef, *_ = np.linalg.lstsq(design, img[border], rcond=None)
    model = coef[0] + (xx / w)[..., None] * coef[1] + (yy / h)[..., None] * coef[2]

    dist = np.sqrt(((img - model) ** 2).sum(axis=2))
    spread = float(np.median(dist[border]))
    if spread > 14.0:  # busy border: a scene, not a backdrop
        return None
    fg = dist > max(26.0, 5.0 * spread)

    labels, sizes = components(fg)
    if len(sizes) <= 1:
        return None
    biggest = int(np.argmax(sizes[1:])) + 1
    keep = np.isin(labels, [i for i, n in enumerate(sizes) if i and n >= 0.12 * sizes[biggest]])

    # holes: background regions that never reach the border belong to the subject
    bg_labels, _ = components(~keep)
    edge_ids = set(np.unique(np.concatenate([bg_labels[0], bg_labels[-1], bg_labels[:, 0], bg_labels[:, -1]])))
    holes = (~keep) & ~np.isin(bg_labels, list(edge_ids))
    keep |= holes

    frac = keep.mean()
    if not 0.03 <= frac <= 0.85:
        return None

    m = Image.fromarray((keep * 255).astype(np.uint8), "L").resize((full_w, full_h), Image.BILINEAR)
    return np.asarray(m.filter(ImageFilter.GaussianBlur(1.2))).copy()
