"""The debug view: each slide with the constraints drawn on it, and a panel saying why.

- Hatched bands: where TikTok draws its own UI; type never goes there.
- Blue boxes: set type (solid) and the keep-out the collage must stay clear of (dashed).
- Coloured outlines: each photo's subject, numbered back to front.
- Dots on cut edges: green when hidden (off the slide, or under the photo named), red when showing.
- Amber boxes: faces and focal regions, which must stay visible.
- Crosshair: the visual-weight centre against the slide's centre line.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .collage import F, verify, weight_density
from .config import FONT_DIR
from .geometry import paste_mask, top_left
from .raster import dilate
from .render import hex_rgb, lightness

PANEL = 680
PALETTE = ["#e4572e", "#2e86ab", "#7b2cbf", "#3bb273", "#f4a259", "#d1495b"]
BLUE = (47, 107, 255)
GREEN = (24, 160, 88)
RED = (226, 40, 40)
AMBER = (245, 166, 35)
MAGENTA = (214, 51, 132)


def _mono(size: int) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(FONT_DIR / "JetBrainsMono.ttf"), size)
    try:
        f.set_variation_by_axes([500])
    except OSError:
        pass
    return f


def _dashed(d: ImageDraw.ImageDraw, xy, fill, width=3, dash=14):
    x0, y0, x1, y1 = xy
    for x in np.arange(x0, x1, dash * 2):
        d.line((x, y0, min(x + dash, x1), y0), fill=fill, width=width)
        d.line((x, y1, min(x + dash, x1), y1), fill=fill, width=width)
    for y in np.arange(y0, y1, dash * 2):
        d.line((x0, y, x0, min(y + dash, y1)), fill=fill, width=width)
        d.line((x1, y, x1, min(y + dash, y1)), fill=fill, width=width)


def _hatch(layer: Image.Image, box, color=(120, 120, 120, 70)):
    x0, y0, x1, y1 = [int(v) for v in box]
    d = ImageDraw.Draw(layer)
    d.rectangle(box, fill=(128, 128, 128, 40))
    for k in range(x0 - (y1 - y0), x1, 22):
        d.line((k, y1, k + (y1 - y0), y0), fill=color, width=2)
    # clip the hatch back to the box
    mask = Image.new("L", layer.size, 0)
    ImageDraw.Draw(mask).rectangle(box, fill=255)
    return mask


def overlay(slide, ctx) -> Image.Image:
    W, H = ctx.W, ctx.H
    S = ctx.preset.safe
    dark = lightness(ctx.colors.paper) < 0.5
    base = slide.image.convert("RGBA")
    veil = Image.new("RGBA", base.size, (0, 0, 0, 90) if dark else (255, 255, 255, 110))
    base.alpha_composite(veil)

    # TikTok UI zones
    ui = Image.new("RGBA", base.size, (0, 0, 0, 0))
    for box in [(0, 0, W, S.top), (0, S.bottom, W, H), (S.rail_x, S.rail_top, W, S.bottom)]:
        layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
        mask = _hatch(layer, box)
        ui = Image.composite(layer, ui, mask)
    base.alpha_composite(ui)
    d = ImageDraw.Draw(base)
    small, mid = _mono(22), _mono(26)
    d.text((16, S.top - 34), "TikTok UI (tabs)", font=small, fill=(90, 90, 90))
    d.text((16, S.bottom + 10), "TikTok UI (caption, sound, dots)", font=small, fill=(90, 90, 90))
    d.text((S.rail_x + 8, S.rail_top + 8), "buttons", font=small, fill=(90, 90, 90))

    # type
    for name, b in slide.blocks:
        if not b.lines:
            continue
        r = b.ink
        d.rectangle((r.x0, r.y0, r.x1, r.y1), outline=BLUE, width=2)
        d.text((r.x0 + 2, r.y0 - 24), f"{name} {b.size}px", font=small, fill=BLUE)
    if slide.frame is not None:
        for r in slide.frame.keep_out:
            _dashed(d, (r.x0, r.y0, r.x1, r.y1), BLUE, width=2)
        y = slide.frame.band_top
        for x in range(0, W, 28):
            d.line((x, y, x + 14, y), fill=MAGENTA, width=3)
        d.text((16, y + 6), "collage band starts", font=small, fill=MAGENTA)
    if slide.band is not None:
        pid, r = slide.band
        d.rectangle((r.x0 + 2, r.y0, r.x1 - 3, r.y1 - 3), outline=PALETTE[0], width=4)
        d.text((r.x0 + 12, r.y0 + 10), f"{pid}: full-bleed band, cropped on its focal point", font=mid, fill=PALETTE[0])

    # photos, back to front
    photos = sorted(slide.photos, key=lambda p: p.placement.z)
    for n, ph in enumerate(photos, 1):
        col = hex_rgb(PALETTE[(n - 1) % len(PALETTE)])
        sprite = ph.item.sprite(ph.placement, 1.0) if not ph.as_card else None
        a = (np.asarray(sprite.getchannel("A")) >= 128) if sprite is not None else ph.item.mask(ph.placement, 1.0)
        x, y = top_left(a.shape, ph.placement, 1.0)
        canvas = paste_mask(np.zeros((H, W), bool), a, x, y)
        edge = dilate(canvas.astype(np.uint8), 2).astype(bool) & ~canvas
        e = Image.fromarray((edge * 255).astype(np.uint8))
        base.paste(Image.new("RGBA", base.size, col + (255,)), (0, 0), e)
        fx0, fy0, fx1, fy1 = ph.item.feat.focal
        corners = ph.item.to_canvas(ph.placement, np.array([[fx0, fy0], [fx1, fy0], [fx1, fy1], [fx0, fy1]], np.float32))
        d.polygon([tuple(c) for c in corners], outline=AMBER, width=4)
        tag = "face" if ph.item.feat.focal_source == "face" else "focal"
        d.text(tuple(corners[0] + np.array([4, 4])), tag, font=small, fill=AMBER)
        cxy = (min(max(ph.placement.cx, 40), W - 300), min(max(ph.placement.cy, S.top + 20), H - 60))
        label = f"{n} {ph.item.id}" + (" (print)" if ph.as_card else "")
        tw = d.textlength(label, font=mid)
        d.rounded_rectangle((cxy[0] - 8, cxy[1] - 6, cxy[0] + tw + 10, cxy[1] + 32), radius=8, fill=col + (230,))
        d.text(cxy, label, font=mid, fill=(255, 255, 255))

    # cut points, checked at full size
    status = {}
    if slide.layout is not None:
        status = verify(slide.layout, ctx.items, slide.frame)
    elif slide.photos:
        from .collage import Frame, Layout, Report

        lay = Layout([p.placement for p in slide.photos], Report({}, {}, 0, True), [], 0)
        status = verify(lay, {p.item.id: p.item for p in slide.photos}, Frame(W, H, [], 0))
    for pid, pts in status.items():
        for cx, cy, by in pts:
            if by == "off the slide":
                # pin it to the edge it ran off, so the reader sees where the cut went
                px, py = min(max(cx, 7), W - 8), min(max(cy, 7), H - 8)
                d.ellipse((px - 5, py - 5, px + 5, py + 5), fill=GREEN)
            elif 0 <= cx < W and 0 <= cy < H:
                c = GREEN if by else RED
                d.ellipse((cx - 6, cy - 6, cx + 6, cy + 6), fill=c, outline=(255, 255, 255), width=2)

    # weight centre
    centre = None
    if slide.layout is not None:
        centre = weight_centre(slide, ctx)
        for y in range(int(slide.frame.band_top), H, 30):
            d.line((W / 2, y, W / 2, y + 14), fill=(110, 110, 110), width=2)
        cx, cy = centre
        d.ellipse((cx - 22, cy - 22, cx + 22, cy + 22), outline=MAGENTA, width=4)
        d.line((cx - 34, cy, cx + 34, cy), fill=MAGENTA, width=3)
        d.line((cx, cy - 34, cx, cy + 34), fill=MAGENTA, width=3)

    return _with_panel(base.convert("RGB"), slide, ctx, status, centre)


def weight_centre(slide, ctx) -> tuple[float, float]:
    frame, layout = slide.frame, slide.layout
    Hs, Ws = round(frame.height * F), round(frame.width * F)
    above = np.zeros((Hs, Ws), bool)
    mass = mx = my = 0.0
    for p in sorted(layout.placements, key=lambda q: -q.z):
        it = ctx.items[p.id]
        m = it.mask(p, F)
        x, y = top_left(m.shape, p, F)
        on = paste_mask(above, m, x, y)
        vis = on & ~above
        dens = weight_density(it, frame.paper_lightness)
        ys, xs = np.nonzero(vis)
        mass += dens * len(xs)
        mx += dens * xs.sum()
        my += dens * ys.sum()
        above |= on
    if not mass:
        return frame.width / 2, frame.height / 2
    return (mx / mass + 0.5) / F, (my / mass + 0.5) / F


def _with_panel(img: Image.Image, slide, ctx, status, centre) -> Image.Image:
    W, H = img.size
    out = Image.new("RGB", (W + PANEL, H), (20, 20, 20))
    out.paste(img, (0, 0))
    d = ImageDraw.Draw(out)
    big, mid, small = _mono(40), _mono(30), _mono(26)
    x, y = W + 32, 40
    d.text((x, y), slide.kind.upper(), font=big, fill=(255, 255, 255))
    y += 60

    def line(text, color=(210, 210, 210), font=mid, step=42):
        nonlocal y
        d.text((x, y), text, font=font, fill=color)
        y += step

    def check(ok: bool, text: str):
        line(("ok   " if ok else "FAIL ") + text, (110, 220, 150) if ok else (255, 110, 110))

    showing = sum(1 for pts in status.values() for p in pts if p[2] is None)
    total = sum(len(pts) for pts in status.values())
    if slide.layout is not None:
        rep = slide.layout.report
        line("hard constraints", (150, 150, 150), small, 38)
        check(showing == 0, f"cut edges hidden  {total - showing}/{total}")
        check(rep.violations.get("type", 0) == 0, "type clear of photos")
        check(all(i.focal_hidden <= 0.1 for i in rep.items), "faces / focal visible")
        check(all(i.visible >= 0.35 for i in rep.items), "every photo 35%+ visible")
        y += 16
        line("energy (lower is better)", (150, 150, 150), small, 32)
        top = max(rep.energy.values()) or 1
        for k, v in sorted(rep.energy.items(), key=lambda kv: -kv[1]):
            d.text((x, y), f"{k:<10}{v:8.4f}", font=small, fill=(220, 220, 220))
            d.rectangle((x + 390, y + 8, x + 390 + int(200 * v / top), y + 24), fill=(214, 51, 132))
            y += 34
        if centre:
            line(f"weight centre x = {centre[0] / W:.3f} of width", (200, 200, 200), small, 30)
        y += 16
        line("stack, back to front", (150, 150, 150), small, 32)
        for n, p in enumerate(slide.layout.ordered(), 1):
            it = ctx.items[p.id]
            cuts = it.feat.cut_label().replace("-", "no cuts") if it.feat.cuts else "no cuts"
            line(f"{n} {p.id[:36]}", (230, 230, 230), small, 28)
            line(f"   h{p.height:.0f} angle {p.angle:+.0f}  {cuts}", (160, 160, 160), small, 30)
        y += 16
        line("search", (150, 150, 150), small, 32)
        for note in slide.layout.notes[-6:]:
            for chunk in _wrap(note, 40):
                line(chunk, (170, 170, 170), small, 32)
    else:
        line("type", (150, 150, 150), small, 32)
        for name, b in slide.blocks:
            if b.lines:
                line(f"{name[:18]:<18} {b.size}px x{len(b.lines)}", (220, 220, 220), small, 30)
        if slide.photos:
            y += 16
            line("photos", (150, 150, 150), small, 32)
            for ph in slide.photos:
                cuts = ph.item.feat.cut_label() if ph.item.feat.cuts else "no cuts"
                line(f"{ph.item.id[:38]}", (230, 230, 230), small, 28)
                line(f"   {'print' if ph.as_card else 'cutout'}, {cuts}", (160, 160, 160), small, 30)
            if total:
                y += 8
                check(showing == 0, f"cut edges hidden  {total - showing}/{total}")
    return out


def _wrap(text: str, n: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > n:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    if cur:
        lines.append(cur)
    return lines
