"""Placing a photo on the slide: one transform shared by the solver, the renderer and the debug view.

A placement is (height, cx, cy, angle, z). The photo's subject crop is scaled to
`height`, rotated by `angle` degrees counter-clockwise about its centre (PIL's
convention), and centred at (cx, cy). The solver works on masks rendered at a
fraction of full size with exactly the same transform, so what it measures is
what the renderer draws.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image

from .analyze import ALPHA_ON, Features
from .cutout import Cutout


@dataclass
class Placement:
    id: str
    height: float
    cx: float
    cy: float
    angle: float
    z: int

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: round(v, 2) if isinstance(v, float) else v for k, v in d.items()}


@dataclass
class Rect:
    x0: float
    y0: float
    x1: float
    y1: float

    def padded(self, p: float) -> Rect:
        return Rect(self.x0 - p, self.y0 - p, self.x1 + p, self.y1 + p)

    def to_list(self) -> list[float]:
        return [round(self.x0, 1), round(self.y0, 1), round(self.x1, 1), round(self.y1, 1)]


class Item:
    """One photo, cropped to its subject, with the points the constraints check."""

    def __init__(self, cut: Cutout, feat: Features, sample_step: float = 6.0):
        self.id = cut.id
        self.feat = feat
        self.kind = feat.kind
        x0, y0, x1, y1 = feat.bbox
        rgba = cut.rgba() if feat.kind == "cutout" else cut.rgb.convert("RGBA")
        self.rgba = rgba.crop(feat.bbox)
        # the same crop as a print: the photo's own pixels, or white behind a pre-cut PNG
        src = cut.rgb
        if cut.method == "alpha":
            src = Image.new("RGB", cut.size, (255, 255, 255))
            src.paste(cut.rgb, (0, 0), Image.fromarray(cut.alpha, "L"))
        self.print_rgb = src.crop(feat.bbox)
        if feat.kind == "cutout" and cut.method == "vision":
            # choke the soft edge a little: the faint outer fringe of a mask carries the
            # old background's colour, which shows as a grey halo on light paper
            a = np.asarray(self.rgba.getchannel("A")).astype(np.float32)
            self.rgba.putalpha(Image.fromarray(np.clip((a - 40) * (255 / 215), 0, 255).astype(np.uint8)))
        self.alpha = np.asarray(self.rgba)[:, :, 3]
        self.w, self.h = self.rgba.size
        self.max_height = 1.3 * self.h  # never enlarge a photo more than 1.3x its own pixels
        self.cut_points, self.cut_sides = self._cut_points(sample_step)
        codes = {"left": 0, "right": 1, "top": 2, "bottom": 3}
        self.cut_side_codes = np.array([codes[s] for s in self.cut_sides], dtype=np.int8)
        self.focal_points = self._focal_points()
        self._sprites: dict[tuple, tuple[np.ndarray, int]] = {}

    # --- points the constraints look at -------------------------------------------------
    def _cut_points(self, step: float) -> tuple[np.ndarray, list[str]]:
        pts, sides = [], []
        inset = 1.5  # sit just inside the subject, on the cut line itself
        for c in self.feat.cuts:
            for a, b in c.segments:
                n = max(2, int((b - a) / step) + 1)
                for t in np.linspace(a + 1, b - 1, n):
                    if c.side == "left":
                        p = (inset, t)
                    elif c.side == "right":
                        p = (self.w - inset, t)
                    elif c.side == "top":
                        p = (t, inset)
                    else:
                        p = (t, self.h - inset)
                    pts.append(p)
                    sides.append(c.side)
        return np.array(pts, dtype=np.float32).reshape(-1, 2), sides

    def _focal_points(self) -> np.ndarray:
        fx0, fy0, fx1, fy1 = self.feat.focal
        xs = np.linspace(fx0, fx1 - 1, 7)
        ys = np.linspace(fy0, fy1 - 1, 7)
        pts = [(x, y) for y in ys for x in xs if self.alpha[int(y), int(x)] >= ALPHA_ON]
        if not pts:
            pts = [((fx0 + fx1) / 2, (fy0 + fy1) / 2)]
        return np.array(pts, dtype=np.float32)

    # --- transforms -----------------------------------------------------------------------
    def scale(self, p: Placement) -> float:
        return p.height / self.h

    def to_canvas(self, p: Placement, pts: np.ndarray) -> np.ndarray:
        """Crop-pixel points to canvas coordinates under placement p."""
        s = self.scale(p)
        local = (pts - np.array([self.w / 2, self.h / 2], dtype=np.float32)) * s
        a = math.radians(p.angle)
        c, si = math.cos(a), math.sin(a)
        x = local[:, 0] * c + local[:, 1] * si
        y = -local[:, 0] * si + local[:, 1] * c
        return np.stack([x + p.cx, y + p.cy], axis=1)

    def sprite(self, p: Placement, factor: float, resample=Image.BILINEAR) -> Image.Image:
        """The transformed RGBA sprite at `factor` of canvas scale."""
        s = self.scale(p) * factor
        size = (max(1, round(self.w * s)), max(1, round(self.h * s)))
        im = self.rgba.resize(size, Image.LANCZOS if factor >= 0.5 else Image.BILINEAR)
        if abs(p.angle) > 0.01:
            im = im.rotate(p.angle, resample=Image.BICUBIC, expand=True)
        return im

    def mask(self, p: Placement, factor: float) -> np.ndarray:
        """Boolean subject mask at `factor` of canvas scale; cached per (height, angle)."""
        key = (round(p.height / 4) * 4, round(p.angle, 1), factor)
        hit = self._sprites.get(key)
        if hit is None:
            s = key[0] / self.h * factor
            size = (max(1, round(self.w * s)), max(1, round(self.h * s)))
            a = Image.fromarray(self.alpha, "L").resize(size, Image.BILINEAR)
            if abs(key[1]) > 0.01:
                a = a.rotate(key[1], resample=Image.BILINEAR, expand=True)
            m = np.asarray(a) >= ALPHA_ON
            hit = (m, int(m.sum()))
            if len(self._sprites) > 4000:
                self._sprites.clear()
            self._sprites[key] = hit
        return hit[0]


def top_left(mask_shape: tuple[int, int], p: Placement, factor: float) -> tuple[int, int]:
    mh, mw = mask_shape
    return round(p.cx * factor - mw / 2), round(p.cy * factor - mh / 2)


def paste_mask(canvas: np.ndarray, m: np.ndarray, x: int, y: int) -> np.ndarray:
    """Place a boolean sprite mask into a canvas-sized boolean array (clipped)."""
    H, W = canvas.shape
    mh, mw = m.shape
    sx0, sy0 = max(0, -x), max(0, -y)
    sx1, sy1 = min(mw, W - x), min(mh, H - y)
    out = np.zeros_like(canvas)
    if sx1 > sx0 and sy1 > sy0:
        out[y + sy0 : y + sy1, x + sx0 : x + sx1] = m[sy0:sy1, sx0:sx1]
    return out
