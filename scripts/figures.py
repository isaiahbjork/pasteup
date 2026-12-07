"""README figures from the sample data: what analysis sees, how the search moves, the debug view.

    python scripts/figures.py SITE_DIR   (a built site, for the debug cover)
"""

import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pasteup.collage import Frame, Weights, anneal, evaluate, verify  # noqa: E402
from pasteup.config import load_preset  # noqa: E402
from pasteup.deck import load_photos  # noqa: E402
from pasteup.geometry import Rect  # noqa: E402
from pasteup.render import draw_photo, paper  # noqa: E402

MONO = str(ROOT / "pasteup" / "fonts" / "JetBrainsMono.ttf")
RED, GREEN, AMBER = (226, 40, 40), (24, 160, 88), (245, 166, 35)


def f(size):
    return ImageFont.truetype(MONO, size)


def analysis_figure():
    picks = [("glass-spf", "gel-mask-iced-latte"), ("glass-spf", "eye-patches-bath"), ("glass-night", "three-step-vanity"), ("glass-night", "phone-do-not-disturb")]
    tiles = []
    cache = {}
    for brand, pid in picks:
        ph = cache.setdefault(brand, load_photos(ROOT / "samples" / brand / "images", use_vision=False))
        cut, feat = ph.cutouts[pid], ph.features[pid]
        w, h = cut.size
        s = 460 / max(w, h)
        src = cut.rgb
        if cut.method == "alpha":  # a pre-cut PNG: show it on white, not on whatever sits under its alpha
            src = Image.new("RGB", cut.size, (255, 255, 255))
            src.paste(cut.rgb, (0, 0), Image.fromarray(cut.alpha))
        im = src.resize((round(w * s), round(h * s)), Image.LANCZOS).convert("RGBA")
        a = Image.fromarray(cut.alpha).resize(im.size, Image.BILINEAR)
        dim = Image.new("RGBA", im.size, (255, 255, 255, 170))
        dim.putalpha(Image.fromarray(255 - np.asarray(a)).point(lambda v: int(v * 0.72)))
        im.alpha_composite(dim)
        d = ImageDraw.Draw(im)
        x0, y0 = feat.bbox[:2]
        for c in feat.cuts:
            for a_, b_ in c.segments:
                col = (60, 120, 240) if c.implied else RED
                if c.side in ("left", "right"):
                    x = 3 if c.side == "left" else im.width - 4
                    d.line((x, (a_ + y0) * s, x, (b_ + y0) * s), fill=col, width=8)
                else:
                    y = im.height - 4 if c.side == "bottom" else 3
                    if c.implied:
                        y = (feat.bbox[3]) * s - 4
                    d.line(((a_ + x0) * s, y, (b_ + x0) * s, y), fill=col, width=8)
        fx0, fy0, fx1, fy1 = feat.focal
        d.rectangle(((fx0 + x0) * s, (fy0 + y0) * s, (fx1 + x0) * s, (fy1 + y0) * s), outline=AMBER, width=4)
        label = f"{pid}\ncut: {feat.cut_label()}\nfocal: {feat.focal_source}"
        tiles.append((im, label))
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    cols = [max(im.width, round(probe.multiline_textbbox((0, 0), label, font=f(17), spacing=6)[2])) for im, label in tiles]
    W = sum(cols) + 36 * (len(tiles) + 1)
    H = max(t.height for t, _ in tiles) + 110
    out = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(out)
    x = 36
    for (im, label), cw in zip(tiles, cols):
        out.paste(im, (x, 20), im)
        d.multiline_text((x, 20 + im.height + 12), label, font=f(17), fill=(40, 40, 40), spacing=6)
        x += cw + 36
    out.save(ROOT / "docs" / "analysis.jpg", quality=86)


def search_figure():
    preset = load_preset("editorial")
    ph = load_photos(ROOT / "samples" / "glass-spf" / "images", use_vision=False)
    hero = "towel-turban-juice"
    group = [ph.items[i] for i in ("gel-mask-iced-latte", hero, "sheet-mask-peel")]
    frame = Frame(1080, 1920, [Rect(90, 250, 990, 800)], band_top=830)
    w = Weights(tilt_target=preset.collage.tilt)
    from pasteup.geometry import Placement

    # a naive start: three photos in a row, every cut edge on show
    s0 = [Placement(it.id, 560, 200 + i * 340, 1330, 0.0, i) for i, it in enumerate(group)]
    stages = [("start: three in a row", s0)]
    s1, _ = anneal(s0, ph.items, frame, w, hero, random.Random(5), 120)
    stages.append(("after 120 steps", s1))
    s2, _ = anneal(s1, ph.items, frame, w, hero, random.Random(6), 1400, t0=0.6)
    stages.append(("after 1,520 steps", s2))
    panels = []
    for title, st in stages:
        rep = evaluate(st, ph.items, frame, w, hero)
        im = paper(preset, 1).convert("RGBA")
        for p in sorted(st, key=lambda q: q.z):
            draw_photo(im, ph.items[p.id], p, preset)
        d = ImageDraw.Draw(im)
        r = frame.keep_out[0]
        d.rectangle((r.x0, r.y0, r.x1, r.y1), outline=(47, 107, 255), width=6)
        d.text((r.x0 + 20, r.y0 + 20), "type goes here", font=f(44), fill=(47, 107, 255))
        from pasteup.collage import Layout
        status = verify(Layout(st, rep, [], 0), ph.items, frame)
        for pts in status.values():
            for x, y, by in pts:
                x, y = min(max(x, 9), 1071), min(max(y, 9), 1911)
                d.ellipse((x - 9, y - 9, x + 9, y + 9), fill=GREEN if by else RED)
        im = im.convert("RGB").resize((360, 640), Image.LANCZOS)
        showing = sum(1 for pts in status.values() for p in pts if p[2] is None)
        panels.append((im, f"{title}\nenergy {rep.total:.3f}\ncut points showing: {showing}"))
    W = 3 * 360 + 4 * 24
    out = Image.new("RGB", (W, 640 + 110), (255, 255, 255))
    d = ImageDraw.Draw(out)
    for i, (im, label) in enumerate(panels):
        x = 24 + i * (360 + 24)
        out.paste(im, (x, 16))
        d.multiline_text((x, 16 + 640 + 12), label, font=f(16), fill=(40, 40, 40), spacing=6)
    out.save(ROOT / "docs" / "search.jpg", quality=86)


def debug_figure(site: Path):
    im = Image.open(site / "decks" / "glass-spf" / "debug" / "01-cover.png").convert("RGB")
    im.resize((1093, 1280), Image.LANCZOS).save(ROOT / "docs" / "debug-cover.jpg", quality=86)


if __name__ == "__main__":
    analysis_figure()
    search_figure()
    debug_figure(Path(sys.argv[1]))
    print("docs/analysis.jpg docs/search.jpg docs/debug-cover.jpg")
