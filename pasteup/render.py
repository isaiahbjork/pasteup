"""Drawing: paper, colours, and photos as cutouts (shadow, sticker outline) or prints (border, tape)."""

from __future__ import annotations

import colorsys
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .config import Preset
from .geometry import Item, Placement


def hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def lightness(h: str) -> float:
    r, g, b = (v / 255 for v in hex_rgb(h))
    return (max(r, g, b) + min(r, g, b)) / 2


def mix(a: str, b: str, t: float) -> str:
    ra, rb = hex_rgb(a), hex_rgb(b)
    return "#%02x%02x%02x" % tuple(round(x + (y - x) * t) for x, y in zip(ra, rb))


def contrast(a: str, b: str) -> float:
    def lum(h):
        c = [v / 255 for v in hex_rgb(h)]
        c = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]

    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def pick_accent(palettes: list[list[str]], paper: str, min_contrast: float = 4.5) -> str:
    """The most colourful palette colour that still reads as text on the paper. The accent
    sets small labels and the call to action too, so it has to meet 4.5:1, not the 3:1
    that large display type gets away with."""
    best, best_score = None, -1.0
    for rank_p, pal in enumerate(palettes):
        for rank_c, c in enumerate(pal):
            r, g, b = (v / 255 for v in hex_rgb(c))
            h, l, s = colorsys.rgb_to_hls(r, g, b)
            col = c
            # nudge lightness toward readable before judging
            for _ in range(10):
                if contrast(col, paper) >= min_contrast:
                    break
                l = l - 0.08 if lightness(paper) > 0.5 else l + 0.08
                col = "#%02x%02x%02x" % tuple(round(v * 255) for v in colorsys.hls_to_rgb(h, max(0, min(1, l)), s))
            if contrast(col, paper) < min_contrast:
                continue
            score = s * (1 - abs(l - 0.45)) - 0.04 * rank_c - 0.02 * rank_p
            if s > 0.2 and score > best_score:
                best, best_score = col, score
    if best is None:
        return "#b0413e" if lightness(paper) > 0.5 else "#e8b26a"
    return best


class Colors:
    """Resolves colour names in styles ('ink', 'accent', ...) to hex."""

    def __init__(self, preset: Preset, palettes: list[list[str]]):
        c = preset.colors
        self.paper = preset.canvas.paper
        self.ink = c.ink
        self.muted = c.muted
        self.accent = pick_accent(palettes, self.paper) if c.accent == "auto" else c.accent
        self.tint = mix(self.accent, self.paper, 0.84) if c.tint == "auto" else c.tint

    def __call__(self, name: str) -> str:
        return getattr(self, name) if name in ("paper", "ink", "muted", "accent", "tint") else name

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("paper", "ink", "muted", "accent", "tint")}


def paper(preset: Preset, seed: int) -> Image.Image:
    cv = preset.canvas
    im = Image.new("RGB", (cv.width, cv.height), hex_rgb(cv.paper))
    if cv.fibers > 0:
        rng = random.Random(seed)
        layer = Image.new("L", im.size, 0)
        d = ImageDraw.Draw(layer)
        for _ in range(int(900 * cv.fibers)):
            x, y = rng.uniform(0, cv.width), rng.uniform(0, cv.height)
            ln, ang = rng.uniform(8, 40), rng.uniform(0, np.pi)
            d.line((x, y, x + ln * np.cos(ang), y + ln * np.sin(ang)), fill=rng.randint(20, 60), width=1)
        dark = Image.new("RGB", im.size, tuple(max(0, v - 40) for v in hex_rgb(cv.paper)))
        im = Image.composite(dark, im, layer.filter(ImageFilter.GaussianBlur(0.6)))
    return im


def grain(im: Image.Image, amount: float, seed: int) -> Image.Image:
    if amount <= 0:
        return im
    rng = np.random.default_rng(seed)
    a = np.asarray(im).astype(np.int16)
    noise = rng.normal(0, 9 * amount, a.shape[:2]).astype(np.int16)[..., None]
    return Image.fromarray(np.clip(a + noise, 0, 255).astype(np.uint8))


def composite(canvas: Image.Image, sprite: Image.Image, x: int, y: int) -> None:
    """alpha_composite that accepts sprites hanging off any edge."""
    W, H = canvas.size
    sx0, sy0 = max(0, -x), max(0, -y)
    sx1, sy1 = min(sprite.width, W - x), min(sprite.height, H - y)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    canvas.alpha_composite(sprite.crop((sx0, sy0, sx1, sy1)), (x + sx0, y + sy0))


def _padded(item: Item, pad: int) -> Image.Image:
    out = Image.new("RGBA", (item.w + 2 * pad, item.h + 2 * pad), (0, 0, 0, 0))
    out.paste(item.rgba, (pad, pad))
    return out


def dressed(item: Item, p: Placement, preset: Preset, as_card: bool, seed: int = 0) -> Image.Image:
    """The photo with its outline or print border, scaled and rotated, without the shadow.

    The extra border is padding around the crop, so the sprite's centre is the
    crop's centre and the placement means the same thing as in the solver.
    """
    s = p.height / item.h
    ph = preset.photo
    if as_card:
        # a print is the rectangular photo, opaque, in a white border if the preset has one
        b = max(1, round(ph.card_border / s)) if ph.card_border else 0
        base = Image.new("RGBA", (item.w + 2 * b, item.h + 2 * b), (255, 255, 255, 255))
        base.paste(item.print_rgb, (b, b))
        if ph.tape:
            base = _tape(base, s, seed)
    elif ph.outline:
        r = max(1, round(ph.outline / s))
        base = _padded(item, r)
        a = base.getchannel("A")
        grown = a.filter(ImageFilter.GaussianBlur(r * 0.55)).point(lambda v: 255 if v > 8 else 0)
        grown = grown.filter(ImageFilter.GaussianBlur(max(1, r * 0.12)))
        g = np.asarray(grown).copy()
        # no outline along a cut: that edge is meant to vanish off the slide or under a photo
        for side in item.feat.cut_sides():
            if side == "left":
                g[:, : r + 2] = np.asarray(a)[:, : r + 2]
            elif side == "right":
                g[:, -(r + 2) :] = np.asarray(a)[:, -(r + 2) :]
            elif side == "top":
                g[: r + 2] = np.asarray(a)[: r + 2]
            else:
                g[-(r + 2) :] = np.asarray(a)[-(r + 2) :]
        sticker = Image.new("RGBA", base.size, hex_rgb(ph.outline_color) + (0,))
        sticker.putalpha(Image.fromarray(g))
        sticker.alpha_composite(base)
        base = sticker
    else:
        base = item.rgba
    w, h = base.size
    im = base.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    if abs(p.angle) > 0.01:
        im = im.rotate(p.angle, resample=Image.BICUBIC, expand=True)
    return im


def _tape(card: Image.Image, s: float, seed: int) -> Image.Image:
    rng = random.Random(seed)
    w, h = card.size
    tw, th = round(150 / s), 2 * round(22 / s)  # even, so the card stays centred
    out = Image.new("RGBA", (w, h + th), (0, 0, 0, 0))
    out.paste(card, (0, th // 2))
    for fx in (0.16, 0.84):
        strip = Image.new("RGBA", (tw, th), (246, 240, 222, 205))
        strip = strip.rotate(rng.choice((-1, 1)) * rng.uniform(6, 14), expand=True, resample=Image.BICUBIC)
        out.alpha_composite(strip, (int(w * fx - strip.width / 2), 0))
    return out


def draw_photo(canvas: Image.Image, item: Item, p: Placement, preset: Preset, as_card: bool = False, seed: int = 0) -> None:
    im = dressed(item, p, preset, as_card, seed)
    ph = preset.photo
    x, y = round(p.cx - im.width / 2), round(p.cy - im.height / 2)
    if ph.shadow_opacity > 0:
        blur = ph.shadow_blur
        pad = int(blur * 2) + 4
        a = Image.new("L", (im.width + 2 * pad, im.height + 2 * pad), 0)
        a.paste(im.getchannel("A"), (pad, pad))
        a = a.filter(ImageFilter.GaussianBlur(blur)).point(lambda v: int(v * ph.shadow_opacity))
        shadow = Image.new("RGBA", a.size, (0, 0, 0, 0))
        shadow.putalpha(a)
        composite(canvas, shadow, x - pad + ph.shadow_offset[0], y - pad + ph.shadow_offset[1])
    composite(canvas, im, x, y)
