"""What the layout needs to know about each photo, measured from its pixels.

For every cutout:

- ``bbox``: the subject's tight box in the frame; everything else is cropped away.
- ``cuts``: the sides where the subject runs into the frame edge. A person cropped
  at the waist has a bottom cut: a perfectly straight edge that looks wrong in a
  collage unless it runs off the slide or sits behind another photo.
- ``focal``: the part that must stay visible (a face from Vision, else the most
  salient region by spectral residual saliency).
- ``tone``: mean lightness and chroma, which the solver turns into visual weight
  against the preset's paper colour.
- ``palette``: five dominant colours, for presets with an automatic accent.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from PIL import Image

from .cutout import Cutout
from .raster import box_blur, components, downscale

ALPHA_ON = 128  # alpha at or above this counts as subject
SIDES = ("left", "right", "top", "bottom")


@dataclass
class Cut:
    side: str
    segments: list[tuple[int, int]]  # runs along that side, in crop coordinates
    length: int  # pixels of subject touching the frame on that side
    implied: bool = False  # not cut by the frame, but treated as cut (see implied_bottom)

    @property
    def span(self) -> tuple[int, int]:
        return self.segments[0][0], self.segments[-1][1]


@dataclass
class Features:
    id: str
    method: str
    kind: str  # "cutout" or "card"
    frame: tuple[int, int]  # full photo size (w, h)
    bbox: tuple[int, int, int, int]  # subject box in the frame (x0, y0, x1, y1), exclusive
    fill: float  # subject pixels / bbox area
    debris: float  # share of the subject in small disconnected specks (a messy mask)
    cuts: list[Cut]
    focal: tuple[int, int, int, int]  # in crop coordinates
    focal_source: str  # "face", "saliency" or "center"
    lightness: float  # 0..1, alpha-weighted mean
    chroma: float  # 0..1
    palette: list[str] = field(default_factory=list)

    @property
    def crop_size(self) -> tuple[int, int]:
        x0, y0, x1, y1 = self.bbox
        return x1 - x0, y1 - y0

    @property
    def aspect(self) -> float:
        w, h = self.crop_size
        return h / max(1, w)

    def cut_sides(self) -> set[str]:
        return {c.side for c in self.cuts}

    def cut_label(self) -> str:
        """e.g. 'bottom, left' or 'bottom (implied)'; '-' when uncut."""
        parts = sorted(f"{c.side} (implied)" if c.implied else c.side for c in self.cuts)
        return ", ".join(parts) or "-"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["cut_sides"] = sorted(self.cut_sides())
        return d


def subject_bbox(alpha: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(alpha >= 24)
    if ys.size == 0:
        h, w = alpha.shape
        return 0, 0, w, h
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _runs(line: np.ndarray, min_run: int) -> list[tuple[int, int]]:
    segs, start = [], None
    for i, on in enumerate(np.append(line, False)):
        if on and start is None:
            start = i
        elif not on and start is not None:
            if i - start >= min_run:
                segs.append((start, i))
            start = None
    return segs


def find_cuts(alpha: np.ndarray, bbox: tuple[int, int, int, int], band: int = 2) -> list[Cut]:
    """Sides where the subject meets the photo's frame in a long straight run.

    A side counts as cut when the subject covers at least 3% of it (and 24 px),
    in runs of 1.5% of the side or longer, so a stray hair or a soft fringe
    doesn't count. Segments come back in crop coordinates.
    """
    h, w = alpha.shape
    x0, y0, _, _ = bbox
    lines = {
        "left": alpha[:, :band].max(axis=1),
        "right": alpha[:, w - band :].max(axis=1),
        "top": alpha[:band, :].max(axis=0),
        "bottom": alpha[h - band :, :].max(axis=0),
    }
    cuts = []
    for side in SIDES:
        line = lines[side] >= ALPHA_ON
        n = line.size
        segs = _runs(line, max(10, round(0.015 * n)))
        length = sum(b - a for a, b in segs)
        if segs and length >= max(24, 0.03 * n):
            off = y0 if side in ("left", "right") else x0
            cuts.append(Cut(side, [(a - off, b - off) for a, b in segs], int(length)))
    return cuts


def implied_bottom(crop_a: np.ndarray) -> Cut | None:
    """A person whose body ends inside the photo (behind a sink, a table, a crowd).

    The frame didn't cut them, but a torso that stops in mid-air reads as a
    mistake just the same, so the bottom of the subject is treated as a cut and
    has to run off the slide or sit under another photo.
    """
    h, w = crop_a.shape
    band = crop_a[int(h * 0.94) :]
    line = band.max(axis=0) >= ALPHA_ON
    segs = _runs(line, max(10, round(0.015 * w)))
    length = sum(b - a for a, b in segs)
    if length < 0.25 * w:
        return None
    return Cut("bottom", segs, int(length), implied=True)


def spectral_saliency(rgb: np.ndarray) -> np.ndarray:
    """Spectral residual saliency (Hou and Zhang, 2007) at 64 px; values 0..1."""
    small, _ = downscale(rgb, 64)
    g = small.astype(np.float32).mean(axis=2) if small.ndim == 3 else small.astype(np.float32)
    f = np.fft.fft2(g)
    log_amp = np.log(np.abs(f) + 1e-6)
    residual = log_amp - box_blur(log_amp, 1)
    sal = np.abs(np.fft.ifft2(np.exp(residual + 1j * np.angle(f)))) ** 2
    sal = box_blur(sal, 2)
    sal -= sal.min()
    return sal / (sal.max() + 1e-9)


def focal_region(cut: Cutout, bbox: tuple[int, int, int, int]) -> tuple[tuple[int, int, int, int], str]:
    x0, y0, x1, y1 = bbox
    fw, fh = cut.size
    faces = [f for f in cut.faces if f["w"] * f["h"] >= 0.004 and f.get("confidence", 1) >= 0.5]
    if faces:
        fx0 = min(f["x"] for f in faces) * fw
        fy0 = min(f["y"] for f in faces) * fh
        fx1 = max(f["x"] + f["w"] for f in faces) * fw
        fy1 = max(f["y"] + f["h"] for f in faces) * fh
        box = (int(max(fx0, x0)) - x0, int(max(fy0, y0)) - y0, int(min(fx1, x1)) - x0, int(min(fy1, y1)) - y0)
        if box[2] > box[0] and box[3] > box[1]:
            return box, "face"

    crop_rgb = np.asarray(cut.rgb)[y0:y1, x0:x1]
    crop_a = cut.alpha[y0:y1, x0:x1]
    sal = spectral_saliency(crop_rgb)
    sh, sw = sal.shape
    a_small = np.asarray(Image.fromarray(crop_a).resize((sw, sh), Image.BILINEAR)) / 255.0
    if a_small.sum() <= 0:
        cw, ch = x1 - x0, y1 - y0
        return (cw // 4, ch // 4, 3 * cw // 4, 3 * ch // 4), "center"
    # saliency alone fires on small high-contrast details (a rim, a highlight); a
    # centre prior on the subject's own mass keeps the region on the product itself
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    my, mx = (a_small * yy).sum() / a_small.sum(), (a_small * xx).sum() / a_small.sum()
    prior = np.exp(-(((xx - mx) / (0.3 * sw)) ** 2 + ((yy - my) / (0.3 * sh)) ** 2) / 2)
    s = (0.6 * sal + 0.4 * prior) * a_small
    hot = s >= 0.55 * s.max()
    labels, sizes = components(hot)
    best = max(range(1, len(sizes)), key=lambda i: float(s[labels == i].sum()))
    ys, xs = np.nonzero(labels == best)
    sy, sx = (y1 - y0) / sh, (x1 - x0) / sw
    box = [xs.min() * sx, ys.min() * sy, (xs.max() + 1) * sx, (ys.max() + 1) * sy]
    # at least 30% of the subject in each direction, grown around the hot spot
    for lo, hi, full in ((0, 2, x1 - x0), (1, 3, y1 - y0)):
        need = 0.3 * full - (box[hi] - box[lo])
        if need > 0:
            box[lo] = max(0.0, box[lo] - need / 2)
            box[hi] = min(float(full), box[hi] + need / 2)
    return tuple(int(v) for v in box), "saliency"


def palette(rgb: np.ndarray, alpha: np.ndarray, k: int = 5) -> list[str]:
    """Dominant colours by a few rounds of k-means, seeded by lightness quantiles."""
    small, _ = downscale(rgb, 96)
    a_small = np.asarray(Image.fromarray(alpha).resize((small.shape[1], small.shape[0]), Image.BILINEAR))
    px = small.reshape(-1, 3)[a_small.reshape(-1) >= ALPHA_ON].astype(np.float32)
    if len(px) < k:
        return []
    order = np.argsort(px.mean(axis=1))
    centers = px[order[np.linspace(0, len(px) - 1, k).astype(int)]].copy()
    for _ in range(12):
        d = ((px[:, None, :] - centers[None]) ** 2).sum(axis=2)
        lab = d.argmin(axis=1)
        for j in range(k):
            if (lab == j).any():
                centers[j] = px[lab == j].mean(axis=0)
    counts = np.bincount(lab, minlength=k)
    return ["#%02x%02x%02x" % tuple(int(v) for v in centers[j]) for j in np.argsort(-counts)]


def analyze(cut: Cutout) -> Features:
    alpha = cut.alpha
    bbox = subject_bbox(alpha)
    x0, y0, x1, y1 = bbox
    crop_a = alpha[y0:y1, x0:x1]
    fill = float((crop_a >= ALPHA_ON).mean())

    small_a, _ = downscale(crop_a, 128)
    _, sizes = components(small_a >= ALPHA_ON)
    total_on = max(1, sum(sizes[1:]))
    debris = sum(n for n in sizes[1:] if n < 0.03 * total_on) / total_on

    # a sparse or speckled mask reads as a mistake in a collage; use the photo whole
    messy = fill < 0.3 or debris > 0.08
    kind = "card" if cut.method == "card" or messy else "cutout"
    if kind == "card":
        w, h = cut.size
        bbox, cuts = (0, 0, w, h), []
        x0, y0, x1, y1 = bbox
        crop_a = np.full((h, w), 255, np.uint8)
    else:
        cuts = find_cuts(alpha, bbox)
    focal, source = focal_region(cut, bbox)
    if kind == "cutout" and source == "face" and "bottom" not in {c.side for c in cuts}:
        implied = implied_bottom(crop_a)
        if implied is not None:
            cuts.append(implied)

    rgb = np.asarray(cut.rgb)[y0:y1, x0:x1].astype(np.float32) / 255.0
    wgt = crop_a.astype(np.float32) / 255.0
    total = float(wgt.sum()) + 1e-6
    mx, mn = rgb.max(axis=2), rgb.min(axis=2)
    lightness = float(((mx + mn) / 2 * wgt).sum() / total)
    chroma = float(((mx - mn) * wgt).sum() / total)

    return Features(
        id=cut.id,
        method=cut.method,
        kind=kind,
        frame=cut.size,
        bbox=bbox,
        fill=round(fill, 4),
        debris=round(float(debris), 4),
        cuts=cuts,
        focal=focal,
        focal_source=source,
        lightness=round(lightness, 4),
        chroma=round(chroma, 4),
        palette=palette(np.asarray(cut.rgb), alpha),
    )
