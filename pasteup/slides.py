"""Slide layouts. Each one sets its type first (so a too-long line fails before any
drawing), places its photos, then draws.

- cover:   the hook over a solved collage (collage.py).
- feature: one photo anchored to the corner its cuts point at; the body wraps around its outline.
- steps:   up to three products in a row, numbered, with a label and a note each.
- band:    three points over a full-bleed photo band, cropped around its focal point.
- note:    the screenshot line, a tinted summary box, a product sticker on its corner.
- close:   the brand, a line, the call to action, the product to end on.

Type stays inside the preset's safe area (clear of TikTok's tabs, caption and
button rail). Photos may run under those overlays; type never does.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .collage import Frame, Layout, Weights, solve
from .config import Brief, Preset, TextStyle
from .cutout import Cutout
from .geometry import Item, Placement, Rect, top_left
from .plan import DeckCopy
from .render import Colors, composite, draw_photo, dressed, grain, hex_rgb, lightness, paper
from .typeset import Block, Overflow, cap_height, draw_block, flow_around, plain, set_block


@dataclass
class PlacedPhoto:
    item: Item
    placement: Placement
    as_card: bool


@dataclass
class Slide:
    kind: str
    blocks: list[tuple[str, Block]]
    photos: list[PlacedPhoto] = field(default_factory=list)
    image: Image.Image | None = None
    layout: Layout | None = None
    frame: Frame | None = None
    band: tuple[str, Rect] | None = None  # full-bleed photo band: (photo id, where)

    def text(self) -> str:
        return " / ".join(plain(b.text()) for _, b in self.blocks if b.lines)


@dataclass
class Context:
    preset: Preset
    brief: Brief
    copy: DeckCopy
    cutouts: dict[str, Cutout]
    items: dict[str, Item]
    colors: Colors
    seed: int

    @property
    def W(self) -> int:
        return self.preset.canvas.width

    @property
    def H(self) -> int:
        return self.preset.canvas.height


def _scaled(style: TextStyle, k: float, **kw) -> TextStyle:
    return replace(style, size=max(10, round(style.size * k)), **kw)


def _draw_blocks(im: Image.Image, ctx: Context, blocks: list[tuple[str, Block]]) -> None:
    for _, b in blocks:
        draw_block(im, b, ctx.colors(b.style.color), ctx.colors(b.style.bold_color))


def _finish(ctx: Context, im: Image.Image, slide_seed: int) -> Image.Image:
    return grain(im.convert("RGB"), ctx.preset.canvas.grain, slide_seed)


def _uses_card(item: Item) -> bool:
    return item.kind == "card" or "top" in item.feat.cut_sides()


# ---------------------------------------------------------------- cover
def cover(ctx: Context, draw: bool = True) -> Slide:
    c, t, S = ctx.copy.slides["cover"], ctx.preset.type, ctx.preset.safe
    width = S.right - S.left
    kick = set_block(c["kicker"], t.kicker, x=S.left, y=S.top + 36, width=width, align="center", max_lines=1, field_name="slides.cover.kicker")
    head = set_block(c["headline"], t.headline, x=S.left, y=kick.bottom + 22, width=width, align="center", max_lines=3, field_name="slides.cover.headline")
    dek = set_block(c["dek"], t.dek, x=S.left + 50, y=head.bottom + 34, width=width - 100, align="center", max_lines=2, field_name="slides.cover.dek")
    blocks = [("kicker", kick), ("headline", head), ("dek", dek)]
    if not draw:
        return Slide("cover", blocks)

    ph = ctx.preset.photo
    pad = 24 + ph.outline + 0.5 * ph.shadow_blur
    frame = Frame(
        ctx.W, ctx.H, [b.ink.padded(pad) for _, b in blocks],
        band_top=dek.bottom + ctx.preset.collage.type_gap, paper_lightness=lightness(ctx.colors.paper),
    )
    hero = ctx.copy.hero or ctx.brief.hero or None
    inner = frozenset(_inner_photos(ctx.copy))
    layout = solve(
        list(ctx.items.values()), frame, count=ctx.preset.collage.count, hero=hero, seed=ctx.seed,
        weights=Weights(tilt_target=ctx.preset.collage.tilt), avoid=inner,
    )
    im = paper(ctx.preset, ctx.seed).convert("RGBA")
    photos = []
    for p in layout.ordered():
        draw_photo(im, ctx.items[p.id], p, ctx.preset, False, ctx.seed)
        photos.append(PlacedPhoto(ctx.items[p.id], p, False))
    _draw_blocks(im, ctx, blocks)
    return Slide("cover", blocks, photos, _finish(ctx, im, ctx.seed), layout, frame)


def _inner_photos(copy: DeckCopy) -> list[str]:
    out = []
    for kind, fields_ in copy.slides.items():
        if kind == "cover":
            continue
        if "image" in fields_:
            out.append(fields_["image"])
        for st in fields_.get("steps", []):
            out.append(st["image"])
    return out


# ---------------------------------------------------------------- feature
def anchored(item: Item, W: int, H: int, top_limit: float, max_w: float) -> tuple[Placement, bool]:
    """Place one photo so its cuts run off the slide: a bottom cut sits on the bottom edge,
    a right cut on the right edge. Photos with cuts aren't tilted (a tilt lifts a corner
    of the cut back into view). Uncut photos float, slightly tilted. A photo that would
    have to be enlarged past 1.3x to do that is shown whole, as a print."""
    sides = item.feat.cut_sides()
    asp = item.feat.aspect

    def as_print() -> tuple[Placement, bool]:
        h = min(0.5 * H, H - top_limit - 150, 0.82 * W * asp, item.max_height)
        return Placement(item.id, h, W / 2 + 30, H - 0.5 * h - 150, -3.0, 0), True

    if _uses_card(item):
        return as_print()
    if {"left", "right"} <= sides:
        h = (W + 8) * asp
        if H + 4 - h < top_limit or h > item.max_height:
            return as_print()
        return Placement(item.id, h, W / 2, H + 4 - h / 2, 0.0, 0), False
    h = min(0.64 * H, H - top_limit, max_w * asp, item.max_height)
    w = h / asp
    angle = 0.0 if sides else -4.0
    cy = H + 4 - h / 2 if "bottom" in sides else H - 90 - h / 2
    if "left" in sides:
        cx = w / 2 - 4
    elif "right" in sides:
        cx = W - w / 2 + 4
    else:
        cx = W - w / 2 - 36
    return Placement(item.id, h, cx, cy, angle, 0), False


def _occupied(ctx: Context, photos: list[PlacedPhoto]) -> np.ndarray:
    occ = np.zeros((ctx.H, ctx.W), bool)
    for ph in photos:
        sp = dressed(ph.item, ph.placement, ctx.preset, ph.as_card)
        a = np.asarray(sp.getchannel("A")) >= 40
        x, y = round(ph.placement.cx - sp.width / 2), round(ph.placement.cy - sp.height / 2)
        sx0, sy0 = max(0, -x), max(0, -y)
        sx1, sy1 = min(a.shape[1], ctx.W - x), min(a.shape[0], ctx.H - y)
        if sx1 > sx0 and sy1 > sy0:
            occ[y + sy0 : y + sy1, x + sx0 : x + sx1] |= a[sy0:sy1, sx0:sx1]
    S = ctx.preset.safe
    occ[S.rail_top :, S.rail_x :] = True  # the button rail
    return occ


def _indented(b: Block) -> int:
    """Lines that start right of the block's left edge (pushed in by a photo's outline)."""
    left = min((ln.x for ln in b.lines), default=0.0)
    return sum(1 for ln in b.lines if ln.x > left + 4)


def _below(b: Block, gap: float = 0.5) -> float:
    """The y for the next block of the same style: one line down plus a paragraph gap
    of `gap` x the size, from the last baseline (not from the ink, which varies)."""
    last = b.lines[-1].baseline
    return last + b.size * b.style.line_height + gap * b.size - cap_height(b.style, b.size)


def feature(ctx: Context, draw: bool = True) -> Slide:
    c, t, S = ctx.copy.slides["feature"], ctx.preset.type, ctx.preset.safe
    item = ctx.items[c["image"]]
    title = set_block(c["headline"], t.title, x=S.left, y=S.top + 20, width=S.right - S.left, max_lines=3, field_name="slides.feature.headline")
    p, card = anchored(item, ctx.W, ctx.H, title.bottom + 70, 0.8 * ctx.W)
    photos = [PlacedPhoto(item, p, card)]
    occ = _occupied(ctx, photos)

    photo_top = p.cy - 0.5 * p.height
    side = "left" if p.cx < 0.4 * ctx.W else "right" if p.cx > 0.6 * ctx.W else None

    def text(y0: float, measure: float = 1.0) -> tuple[Block, Block]:
        head = set_block(c["headline"], t.title, x=S.left, y=y0, width=S.right - S.left, max_lines=3, field_name="slides.feature.headline")
        span = (S.right - S.left) * measure
        x0, x1 = (S.right - span, S.right) if side == "left" else (S.left, S.left + span)
        body = flow_around(
            c["body"], t.body, x0=x0, x1=x1, y0=head.bottom + 48, y1=S.bottom, occupied=occ,
            pad=34, min_width=360, field_name="slides.feature.body", max_scale=1.35,
        )
        return head, body

    measure = 1.0
    title, body = text(S.top + 20)
    if side and body.bottom < photo_top:
        # a short body over a photo at one side leaves a hole beside the photo: narrow
        # the measure on the other side, but only if that brings the text down alongside it
        for m in (0.84, 0.72, 0.64):
            try:
                t2, b2 = text(S.top + 20, m)
            except Overflow:
                break
            if b2.bottom >= photo_top + 0.2 * p.height:
                measure, title, body = m, t2, b2
                break
    # still a gap between the type and the photo: move the type down so the space
    # above it and the space below it read as one composition, unless that pushes
    # lines into the photo's margin and indents them
    slack = photo_top - 90 - body.bottom
    if slack > 120:
        t2, b2 = text(S.top + 20 + 0.45 * slack, measure)
        if _indented(b2) <= _indented(body):
            title, body = t2, b2
    blocks = [("headline", title), ("body", body)]
    if not draw:
        return Slide("feature", blocks, photos)
    im = paper(ctx.preset, ctx.seed + 1).convert("RGBA")
    draw_photo(im, item, p, ctx.preset, card, ctx.seed)
    _draw_blocks(im, ctx, blocks)
    return Slide("feature", blocks, photos, _finish(ctx, im, ctx.seed + 1))


# ---------------------------------------------------------------- steps
def steps(ctx: Context, draw: bool = True) -> Slide:
    c, t, S = ctx.copy.slides["steps"], ctx.preset.type, ctx.preset.safe
    title = set_block(c["headline"], t.title, x=S.left, y=S.top + 20, width=S.right - S.left, max_lines=3, field_name="slides.steps.headline")
    items = c["steps"]
    n = len(items)
    gap = 30
    col = (S.rail_x - S.left - gap * (n - 1)) / n
    note_style = _scaled(t.body, 0.84, line_height=1.3)
    num_style = _scaled(t.number, 0.86)

    def text_column(i: int, y: float) -> list[tuple[str, Block]]:
        x = S.left + i * (col + gap)
        num = set_block(f"{i + 1:02d}", num_style, x=x, y=y, width=col, max_lines=1, field_name=f"slides.steps.steps[{i}].number")
        lab = set_block(items[i]["label"], t.label, x=x, y=num.bottom + 20, width=col, max_lines=2, field_name=f"slides.steps.steps[{i}].label")
        note = set_block(items[i]["note"], note_style, x=x, y=lab.bottom + 16, width=col, max_lines=5, field_name=f"slides.steps.steps[{i}].note")
        return [(f"number {i + 1}", num), (f"label {i + 1}", lab), (f"note {i + 1}", note)]

    probe = [text_column(i, 0) for i in range(n)]
    text_h = max(col_blocks[-1][1].bottom for col_blocks in probe)
    avail = S.bottom - title.bottom - 80
    photo_h = min(700, avail - text_h - 56)
    if photo_h < 260:
        raise Overflow("slides.steps", f"the step notes leave {int(photo_h)}px for the photos; shorten the notes")
    sized = []
    for st in items:
        it = ctx.items[st["image"]]
        card = _uses_card(it) or bool(it.feat.cut_sides())
        h = min(photo_h, 1.4 * col * it.feat.aspect, it.max_height)
        sized.append((it, card, h))
    row_h = max(h for _, _, h in sized)
    group_h = row_h + 56 + text_h
    top = title.bottom + 80 + max(0.0, (avail - group_h) * 0.42)
    text_y = top + row_h + 56
    blocks = [("headline", title)] + [b for i in range(n) for b in text_column(i, text_y)]

    photos = []
    for i, (it, card, h) in enumerate(sized):
        cx = S.left + i * (col + gap) + col / 2
        angle = (-3.0 if i % 2 == 0 else 3.0) if not card else (-2.0 if i % 2 else 2.0)
        photos.append(PlacedPhoto(it, Placement(it.id, h, cx, top + row_h - h / 2, angle, i), card))
    if not draw:
        return Slide("steps", blocks, photos)
    im = paper(ctx.preset, ctx.seed + 2).convert("RGBA")
    for ph in photos:
        draw_photo(im, ph.item, ph.placement, ctx.preset, ph.as_card, ctx.seed + ph.placement.z)
    _draw_blocks(im, ctx, blocks)
    return Slide("steps", blocks, photos, _finish(ctx, im, ctx.seed + 2))


# ---------------------------------------------------------------- band
def focal_crop(cut: Cutout, item: Item, box: tuple[int, int], paper: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    """Scale the whole photo to fill `box`, centred on the focal region as far as the frame allows.
    A photo that came cut out (no background of its own) is set on the paper first."""
    tw, th = box
    iw, ih = cut.size
    s = max(tw / iw, th / ih)
    fx0, fy0, fx1, fy1 = item.feat.focal
    bx, by = item.feat.bbox[:2]
    fcx, fcy = (bx + (fx0 + fx1) / 2) * s, (by + (fy0 + fy1) / 2) * s
    src = cut.rgb
    if cut.method == "alpha":
        src = Image.new("RGB", cut.size, paper)
        src.paste(cut.rgb, (0, 0), Image.fromarray(cut.alpha, "L"))
    im = src.resize((max(tw, round(iw * s)), max(th, round(ih * s))), Image.LANCZOS)
    x = int(min(max(0, fcx - tw / 2), im.width - tw))
    y = int(min(max(0, fcy - th * 0.45), im.height - th))
    return im.crop((x, y, x + tw, y + th))


def band(ctx: Context, draw: bool = True) -> Slide:
    c, t, S = ctx.copy.slides["band"], ctx.preset.type, ctx.preset.safe
    title = set_block(c["headline"], t.title, x=S.left, y=S.top + 20, width=S.right - S.left, max_lines=3, field_name="slides.band.headline")
    num_style = _scaled(t.number, 0.56)
    point_style = _scaled(t.body, 1.1, color="ink", line_height=1.28)
    blocks: list[tuple[str, Block]] = [("headline", title)]
    y = title.bottom + 56
    for i, pt in enumerate(c["points"]):
        num = set_block(f"{i + 1:02d}", num_style, x=S.left, y=y, width=90, max_lines=1, field_name=f"slides.band.points[{i}].number")
        txt = set_block(pt, point_style, x=S.left + 104, y=y + 2, width=S.rail_x - S.left - 104, max_lines=3, field_name=f"slides.band.points[{i}]")
        blocks += [(f"number {i + 1}", num), (f"point {i + 1}", txt)]
        y = max(num.bottom, txt.bottom) + 34
    band_top = round(y + 30)
    if band_top > 0.64 * ctx.H:
        raise Overflow("slides.band.points", f"the points run to y={band_top}; the photo band needs the bottom 36% of the slide")
    rect = Rect(0, band_top, ctx.W, ctx.H)
    if not draw:
        return Slide("band", blocks, band=(c["image"], rect))
    im = paper(ctx.preset, ctx.seed + 3).convert("RGBA")
    pid = c["image"]
    photo = focal_crop(ctx.cutouts[pid], ctx.items[pid], (ctx.W, ctx.H - band_top), hex_rgb(ctx.colors.paper)).convert("RGBA")
    edge = ctx.preset.photo.band_edge
    im.alpha_composite(photo, (0, band_top))
    d = ImageDraw.Draw(im)
    if edge == "rule":
        d.rectangle((0, band_top - 6, ctx.W, band_top), fill=hex_rgb(ctx.colors.ink))
    elif edge == "torn":
        _torn_edge(im, band_top, ctx)
    _draw_blocks(im, ctx, blocks)
    return Slide("band", blocks, band=(pid, rect), image=_finish(ctx, im, ctx.seed + 3))


def _torn_edge(im: Image.Image, y: int, ctx: Context) -> None:
    rng = np.random.default_rng(ctx.seed)
    xs = np.arange(0, ctx.W + 12, 12)
    ys = y + 10 + np.cumsum(rng.normal(0, 3.2, xs.size)).clip(-14, 14)
    poly = [(0, y - 30)] + [(float(x), float(v)) for x, v in zip(xs, ys)] + [(ctx.W, y - 30)]
    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.polygon(poly, fill=hex_rgb(ctx.colors.paper) + (255,))
    shadow = layer.getchannel("A").filter(ImageFilter.GaussianBlur(5)).point(lambda v: int(v * 0.25))
    sh = Image.new("RGBA", im.size, (0, 0, 0, 0))
    sh.putalpha(shadow)
    im.alpha_composite(sh, (0, 4))
    im.alpha_composite(layer)


# ---------------------------------------------------------------- note
def note(ctx: Context, draw: bool = True) -> Slide:
    c, t, S = ctx.copy.slides["note"], ctx.preset.type, ctx.preset.safe
    width = S.right - S.left
    box_x0, box_x1 = S.left, S.rail_x
    pad = 52
    line_style = _scaled(t.body, 1.22, color="ink", line_height=1.28)

    def build(y0: float) -> tuple[list[tuple[str, Block]], Rect]:
        title = set_block(c["headline"], t.title, x=S.left, y=y0, width=width, align="center", max_lines=4, field_name="slides.note.headline")
        sub = set_block(c["sub"], _scaled(t.kicker, 0.8), x=S.left, y=title.bottom + 34, width=width, align="center", max_lines=1, field_name="slides.note.sub")
        by = sub.bottom + 60
        lab = set_block(c["label"], _scaled(t.label, 1.15), x=box_x0 + pad, y=by + pad, width=box_x1 - box_x0 - 2 * pad, max_lines=1, field_name="slides.note.label")
        out = [("headline", title), ("sub", sub), ("label", lab)]
        y = lab.bottom + 26
        for i, ln in enumerate(c["lines"]):
            b = set_block(ln, line_style, x=box_x0 + pad, y=y, width=box_x1 - box_x0 - 2 * pad, max_lines=3, field_name=f"slides.note.lines[{i}]")
            out.append((f"line {i + 1}", b))
            y = _below(b, 0.55)
        return out, Rect(box_x0, by, box_x1, out[-1][1].bottom + pad)

    blocks, box = build(0)
    height = box.y1
    y0 = S.top + max(30, (S.bottom - S.top - height - 260) * 0.4)
    blocks, box = build(y0)

    photos = []
    it = ctx.items.get(c.get("image", ""))
    if it is not None:
        card = _uses_card(it) or bool(it.feat.cut_sides())
        h = min(460, it.max_height)
        p = Placement(it.id, h, box.x1 - 40, box.y1 + 120, 8.0, 1)
        text_boxes = [b.ink.padded(16) for n, b in blocks if n.startswith(("line", "label"))]
        for _ in range(40):
            if not _hits(ctx, PlacedPhoto(it, p, card), text_boxes):
                break
            p = replace(p, cy=p.cy + 20)
        photos.append(PlacedPhoto(it, p, card))
    if not draw:
        return Slide("note", blocks, photos)
    im = paper(ctx.preset, ctx.seed + 4).convert("RGBA")
    d = ImageDraw.Draw(im)
    tint = hex_rgb(ctx.colors.tint)
    outline = hex_rgb(ctx.colors.muted) if lightness(ctx.colors.paper) < 0.5 else None
    d.rounded_rectangle((box.x0, box.y0, box.x1, box.y1), radius=34, fill=tint, outline=outline, width=2 if outline else 0)
    for ph in photos:
        draw_photo(im, ph.item, ph.placement, ctx.preset, ph.as_card, ctx.seed)
    _draw_blocks(im, ctx, blocks)
    return Slide("note", blocks, photos, _finish(ctx, im, ctx.seed + 4))


def _hits(ctx: Context, ph: PlacedPhoto, rects: list[Rect]) -> bool:
    sp = dressed(ph.item, ph.placement, ctx.preset, ph.as_card)
    a = np.asarray(sp.getchannel("A")) >= 40
    x, y = round(ph.placement.cx - sp.width / 2), round(ph.placement.cy - sp.height / 2)
    for r in rects:
        x0, y0 = int(max(r.x0 - x, 0)), int(max(r.y0 - y, 0))
        x1, y1 = int(min(r.x1 - x, a.shape[1])), int(min(r.y1 - y, a.shape[0]))
        if x1 > x0 and y1 > y0 and a[y0:y1, x0:x1].any():
            return True
    return False


# ---------------------------------------------------------------- close
def close(ctx: Context, draw: bool = True) -> Slide:
    c, t, S = ctx.copy.slides["close"], ctx.preset.type, ctx.preset.safe
    width = S.right - S.left
    cta_style = _scaled(t.label, max(1.0, 44 / t.label.size), color="accent", underline=True)
    it = ctx.items[c["image"]]

    def build(y0: float) -> list[tuple[str, Block]]:
        brand = set_block(ctx.brief.brand, t.headline, x=S.left, y=y0, width=width, align="center", max_lines=2, field_name="brief.brand")
        head = set_block(c["headline"], _scaled(t.title, 0.62), x=S.left + 40, y=brand.bottom + 64, width=width - 80, align="center", max_lines=3, field_name="slides.close.headline")
        line = set_block(c["line"], t.dek, x=S.left + 60, y=head.bottom + 30, width=width - 120, align="center", max_lines=3, field_name="slides.close.line")
        cta = set_block(c["cta"], cta_style, x=S.left, y=line.bottom + 56, width=width, align="center", max_lines=2, field_name="slides.close.cta")
        return [("brand", brand), ("headline", head), ("line", line), ("cta", cta)]

    blocks = build(S.top + 90)
    text_h = blocks[-1][1].bottom - (S.top + 90)
    uncut = not _uses_card(it) and not it.feat.cut_sides()
    if uncut:
        # the type and the product as one group, centred in the slide above the caption zone
        h = min(0.5 * ctx.H, 0.78 * ctx.W * it.feat.aspect, it.max_height, S.bottom + 260 - (S.top + 90) - text_h - 90)
        slack = (S.bottom + 260 - (S.top + 90)) - (text_h + 90 + h)
        blocks = build(S.top + 90 + max(0.0, slack * 0.45))
        top = blocks[-1][1].bottom + 90
        p, card = Placement(it.id, h, ctx.W / 2, top + h / 2, 3.0, 0), False
    else:
        p, card = anchored(it, ctx.W, ctx.H, blocks[-1][1].bottom + 90, 0.8 * ctx.W)
    photos = [PlacedPhoto(it, p, card)]
    if not draw:
        return Slide("close", blocks, photos)
    im = paper(ctx.preset, ctx.seed + 5).convert("RGBA")
    draw_photo(im, it, p, ctx.preset, card, ctx.seed)
    _draw_blocks(im, ctx, blocks)
    return Slide("close", blocks, photos, _finish(ctx, im, ctx.seed + 5))


LAYOUTS = {"cover": cover, "feature": feature, "steps": steps, "band": band, "note": note, "close": close}


def check_fit(ctx: Context) -> list[str]:
    """Set every slide's type without drawing; return what doesn't fit."""
    problems = []
    for kind in ctx.preset.slides:
        try:
            LAYOUTS[kind](ctx, draw=False)
        except Overflow as o:
            problems.append(f"{o.field}: {o.message}")
    return problems


def photo_box(ph: PlacedPhoto, ctx: Context) -> tuple[np.ndarray, int, int]:
    sp = dressed(ph.item, ph.placement, ctx.preset, ph.as_card)
    a = np.asarray(sp.getchannel("A")) >= 40
    x, y = top_left(a.shape, ph.placement, 1.0)
    return a, x, y
