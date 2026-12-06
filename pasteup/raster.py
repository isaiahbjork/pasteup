"""Small numpy raster helpers (no SciPy): morphology, blur, connected components."""

from __future__ import annotations

from collections import deque

import numpy as np


def dilate(mask: np.ndarray, r: int) -> np.ndarray:
    """Grow a mask by a disc of radius r (max over the disc's offsets)."""
    if r <= 0:
        return mask.copy()
    h, w = mask.shape
    p = np.pad(mask, r, mode="constant")
    out = np.zeros_like(mask)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                out = np.maximum(out, p[r + dy : r + dy + h, r + dx : r + dx + w])
    return out


def erode(mask: np.ndarray, r: int) -> np.ndarray:
    """Shrink a boolean mask by a disc of radius r. Pixels outside the array count as empty."""
    return ~dilate(~mask.astype(bool), r)


def box_blur(a: np.ndarray, r: int) -> np.ndarray:
    """Separable box blur with edge padding; float32 output."""
    out = a.astype(np.float32)
    if r <= 0:
        return out
    k = 2 * r + 1
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r + 1, r)
        c = np.cumsum(np.pad(out, pad, mode="edge"), axis=axis)
        out = (c[k:] - c[:-k]) / k if axis == 0 else (c[:, k:] - c[:, :-k]) / k
    return out


def components(mask: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """4-connected labels (0 = background) and the pixel count of each label.

    Plain BFS; callers keep masks small (a few hundred pixels a side).
    """
    h, w = mask.shape
    labels = np.zeros((h, w), np.int32)
    sizes = [0]
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if labels[y0, x0]:
            continue
        label = len(sizes)
        labels[y0, x0] = label
        n, q = 0, deque([(y0, x0)])
        while q:
            y, x = q.popleft()
            n += 1
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not labels[ny, nx]:
                    labels[ny, nx] = label
                    q.append((ny, nx))
        sizes.append(n)
    return labels, sizes


def downscale(a: np.ndarray, long_side: int) -> tuple[np.ndarray, float]:
    """Area-average a 2D/3D array so its long side is at most `long_side`. Returns (array, scale)."""
    from PIL import Image

    h, w = a.shape[:2]
    s = min(1.0, long_side / max(h, w))
    if s == 1.0:
        return a, 1.0
    size = (max(1, round(w * s)), max(1, round(h * s)))
    im = Image.fromarray(a)
    return np.asarray(im.resize(size, Image.BOX)), s
