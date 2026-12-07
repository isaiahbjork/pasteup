"""Setting type: fonts with variable axes, fitting text to a box, and wrapping it around a photo.

Text that doesn't fit is an error naming the field and how much room there was,
never a silently cut sentence. The copy step sends those errors back to the
model to shorten (see writer/__init__.py).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .config import FONT_DIR, FONTS, TextStyle
from .geometry import Rect


class Overflow(Exception):
    def __init__(self, field_name: str, message: str):
        super().__init__(f"{field_name}: {message}")
        self.field = field_name
        self.message = message


AXIS_NAMES = {"wght": "weight", "opsz": "optical size", "soft": "softness", "wonk": "wonky"}


@lru_cache(maxsize=256)
def _font(name: str, size: int, weight: int, opsz: float, soft: float) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(FONT_DIR / FONTS[name]), size)
    try:
        axes = f.get_variation_axes()
    except OSError:
        return f  # a static font
    want = {"weight": weight, "optical size": opsz or size, "softness": soft, "wonky": 0}
    values = []
    for ax in axes:
        nm = ax["name"].decode() if isinstance(ax["name"], bytes) else str(ax["name"])
        v = want.get(nm.lower(), ax["default"])
        values.append(max(ax["minimum"], min(ax["maximum"], v)))
    f.set_variation_by_axes(values)
    return f


def font(style: TextStyle, size: int | None = None, bold: bool = False) -> ImageFont.FreeTypeFont:
    return _font(style.font, int(size or style.size), style.bold_weight if bold else style.weight, style.opsz, style.soft)


def cased(text: str, case: str) -> str:
    if case == "upper":
        text = text.upper()
    elif case == "lower":
        text = text.lower()
    elif case == "title":
        text = " ".join(w[:1].upper() + w[1:] for w in text.split(" "))
    return curly(text)


def curly(text: str) -> str:
    """Typewriter quotes to typographer's: don't -> don’t, "this" -> “this”."""
    text = re.sub(r"(^|\s)'(\d)", "\\1\u2019\\2", text)  # the ’90s
    text = re.sub(r"(^|[\s(\[])'", "\\1\u2018", text)
    text = text.replace("'", "\u2019")
    text = re.sub(r'(^|[\s(\[])"', "\\1\u201c", text)
    return text.replace('"', "\u201d")


def runs(text: str) -> list[tuple[str, bool]]:
    """Words with a bold flag; **double asterisks** mark bold.

    Punctuation right after a bold run ("**not sweet**.") stays on that word,
    so it doesn't get a space of its own.
    """
    out: list[tuple[str, bool]] = []
    for i, part in enumerate(re.split(r"\*\*", text)):
        glued = bool(part) and not part[0].isspace()
        for j, w in enumerate(part.split()):
            if j == 0 and glued and out and re.fullmatch(r"[.,;:!?)\u2019\u201d'\"]+", w):
                out[-1] = (out[-1][0] + w, out[-1][1])
            else:
                out.append((w, i % 2 == 1))
    return out


def plain(text: str) -> str:
    return re.sub(r"\*\*", "", text)


@dataclass
class Line:
    words: list[tuple[str, bool]]
    x: float
    baseline: float
    width: float


@dataclass
class Block:
    style: TextStyle
    size: int
    lines: list[Line]
    align: str
    ink: Rect = field(default_factory=lambda: Rect(0, 0, 0, 0))

    @property
    def bottom(self) -> float:
        return self.ink.y1

    def text(self) -> str:
        return " ".join(" ".join(w for w, _ in ln.words) for ln in self.lines)


def _word_width(style: TextStyle, size: int, word: str, bold: bool) -> float:
    f = font(style, size, bold)
    if style.tracking:
        return sum(f.getlength(c) for c in word) + style.tracking * size * max(0, len(word) - 1)
    return f.getlength(word)


def _line_width(style: TextStyle, size: int, words: list[tuple[str, bool]]) -> float:
    space = font(style, size).getlength(" ") + style.tracking * size
    return sum(_word_width(style, size, w, b) for w, b in words) + space * max(0, len(words) - 1)


def cap_height(style: TextStyle, size: int) -> float:
    f = font(style, size)
    return -f.getbbox("H", anchor="ls")[1]


def _ink(style: TextStyle, size: int, lines: list[Line]) -> Rect:
    x0 = y0 = float("inf")
    x1 = y1 = float("-inf")
    for ln in lines:
        txt = " ".join(w for w, _ in ln.words)
        bb = font(style, size).getbbox(txt or " ", anchor="ls")
        x0, x1 = min(x0, ln.x), max(x1, ln.x + ln.width)
        y0, y1 = min(y0, ln.baseline + bb[1]), max(y1, ln.baseline + max(bb[3], 0))
        if style.underline:
            y1 = max(y1, ln.baseline + 0.16 * size)
    return Rect(x0, y0, x1, y1)


def _greedy(words, style, size, width) -> list[list[tuple[str, bool]]]:
    lines, cur = [], []
    for w in words:
        trial = cur + [w]
        if cur and _line_width(style, size, trial) > width:
            lines.append(cur)
            cur = [w]
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


def _balanced(words, style, size, width, even: bool) -> list[list[tuple[str, bool]]]:
    """Keep the greedy line count, then narrow the measure.

    even=True (centred type): narrow until one more step would add a line, so the
    lines come out close in length. even=False (left-aligned text): narrow only as
    far as needed to stop the last line being a lone word or a stub under a third
    of the column, so a paragraph keeps its full measure.
    """
    best = _greedy(words, style, size, width)
    if len(best) < 2:
        return best

    def orphan(lines) -> bool:
        return len(lines[-1]) == 1 or _line_width(style, size, lines[-1]) < width / 3

    if not even and not orphan(best):
        return best
    w = width
    while w > width * 0.55:
        w -= 8
        trial = _greedy(words, style, size, w)
        if len(trial) > len(best):
            break
        best = trial
        if not even and not orphan(best):
            break
    return best


def set_block(
    text: str,
    style: TextStyle,
    *,
    x: float,
    y: float,
    width: float,
    align: str = "left",
    max_lines: int = 3,
    min_scale: float = 0.72,
    field_name: str = "text",
    balance: bool = True,
) -> Block:
    """Fit `text` into `width` and at most `max_lines`, shrinking the size down to min_scale."""
    text = cased(text.strip(), style.case)
    words = runs(text)
    if not words:
        return Block(style, style.size, [], align, Rect(x, y, x, y))
    size = style.size
    floor = max(10, int(style.size * min_scale))
    while True:
        too_wide = any(_word_width(style, size, w, b) > width for w, b in words)
        wrapped = _balanced(words, style, size, width, align == "center") if balance else _greedy(words, style, size, width)
        if not too_wide and len(wrapped) <= max_lines:
            break
        if size <= floor:
            raise Overflow(
                field_name,
                f"{len(wrapped)} lines at {size}px in a {int(width)}px column, room for {max_lines} "
                f"({len(plain(text))} characters; about {_capacity(style, floor, width, max_lines)} fit)",
            )
        size -= 2
    lh = size * style.line_height
    cap = cap_height(style, size)
    baseline = y + cap
    lines = []
    for i, ln in enumerate(wrapped):
        lw = _line_width(style, size, ln)
        lx = x if align == "left" else x + (width - lw) / 2 if align == "center" else x + width - lw
        if lines:
            # tight leading is a look, not a collision: the next line's caps start below
            # the previous line's lowest ink (a comma's tail, the underline) plus a gap
            prev = lines[-1]
            floor_y = prev.baseline + _line_bottom(style, size, prev) + 0.08 * size + cap
            baseline = max(prev.baseline + lh, floor_y)
        lines.append(Line(ln, lx, baseline, lw))
    return Block(style, size, lines, align, _ink(style, size, lines))


def _line_bottom(style: TextStyle, size: int, ln: Line) -> float:
    """How far below the baseline this line's ink reaches, underline included."""
    txt = " ".join(w for w, _ in ln.words) or " "
    desc = max(0.0, float(font(style, size).getbbox(txt, anchor="ls")[3]))
    if style.underline:
        return max(desc, _underline_y(size) + _underline_t(size))
    return desc


def _underline_y(size: int) -> float:
    return round(size * 0.1)


def _underline_t(size: int) -> int:
    return max(3, round(size * 0.055))


def _capacity(style: TextStyle, size: int, width: float, lines: int) -> int:
    per_char = font(style, size).getlength("abcdefghijklmnopqrstuvwxyz ") / 27
    return int(width / per_char * lines * 0.92)


def flow_around(
    text: str,
    style: TextStyle,
    *,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    occupied: np.ndarray,
    pad: int = 36,
    min_width: float = 260,
    field_name: str = "body",
    min_scale: float = 0.8,
    max_scale: float = 1.0,
    _orphans: bool = True,
) -> Block:
    """Set text line by line in the free space between x0 and x1, around `occupied` pixels.

    For each line the occupied columns across the line's height (grown by `pad`)
    split [x0, x1] into free intervals; the line goes in the leftmost interval at
    least `min_width` wide. Rows with no such interval are skipped. Sizes run from
    max_scale down to min_scale of the style's size; the largest that fits wins,
    so a short body grows into the room it has instead of leaving it empty. A last
    line holding one word is fixed by narrowing the measure a little at that size.
    """
    text = cased(text.strip(), style.case)
    words = runs(text)
    size = int(style.size * max_scale)
    floor = max(10, int(style.size * min_scale))
    occ_cols_cache: dict[tuple[int, int], np.ndarray] = {}
    while True:
        lh = size * style.line_height
        cap = cap_height(style, size)
        f = font(style, size)
        desc = f.getbbox("gjpqy", anchor="ls")[3]
        lines, rest, y = [], list(words), y0
        while rest and y + cap + desc <= y1:
            ya, yb = int(max(0, y - pad)), int(min(occupied.shape[0], y + cap + desc + pad))
            key = (ya, yb)
            if key not in occ_cols_cache:
                occ_cols_cache[key] = occupied[ya:yb].any(axis=0) if yb > ya else np.zeros(occupied.shape[1], bool)
            cols = occ_cols_cache[key]
            span = _free_interval(cols, x0, x1, pad, min_width)
            if span is None:
                y += lh / 2
                continue
            a, b = span
            cur = []
            while rest and (not cur or _line_width(style, size, cur + [rest[0]]) <= b - a):
                if not cur and _word_width(style, size, *rest[0]) > b - a:
                    break
                cur.append(rest.pop(0))
            if not cur:
                y += lh / 2
                continue
            lines.append(Line(cur, a, y + cap, _line_width(style, size, cur)))
            y += lh
        if not rest:  # starting from max_scale, the first size that fits is the largest
            if len(lines) > 1 and len(lines[-1].words) == 1 and x1 - x0 > 2 * min_width and _orphans:
                # one word alone on the last line: try a slightly narrower measure at this size
                for cut in range(8, int(0.2 * (x1 - x0)), 8):
                    try:
                        alt = flow_around(text, style, x0=x0, x1=x1 - cut, y0=y0, y1=y1, occupied=occupied, pad=pad,
                                          min_width=min_width, field_name=field_name, min_scale=size / style.size,
                                          max_scale=size / style.size, _orphans=False)
                    except Overflow:
                        break
                    if len(alt.lines[-1].words) > 1:
                        return alt
            return Block(style, size, lines, "left", _ink(style, size, lines) if lines else Rect(x0, y0, x0, y0))
        if size <= floor:
            left = " ".join(w for w, _ in rest)
            raise Overflow(field_name, f"{len(rest)} words didn't fit around the photo at {size}px (left over: '{left[:60]}')")
        size -= 2


def _free_interval(cols: np.ndarray, x0: float, x1: float, pad: int, min_width: float) -> tuple[float, float] | None:
    a, b = int(x0), int(x1)
    seg = cols[a:b]
    start = None
    for i, occ in enumerate(np.append(seg, True)):
        if not occ and start is None:
            start = i
        elif occ and start is not None:
            lo, hi = a + start, a + i
            if start > 0:
                lo += pad
            if i < len(seg):
                hi -= pad
            if hi - lo >= min_width:
                return float(lo), float(hi)
            start = None
    return None


def _underline(im: Image.Image, ln: Line, st: TextStyle, size: int, color) -> None:
    """An underline that breaks around descenders (a comma's tail, a g), as print does."""
    t = _underline_t(size)
    y0 = int(ln.baseline + _underline_y(size))
    gap = max(3, round(size * 0.04))
    x0, x1 = int(ln.x), int(ln.x + ln.width)
    band = Image.new("L", (x1 - x0 + 2 * gap, t + 2 * gap), 0)
    d = ImageDraw.Draw(band)
    x = ln.x - x0 + gap
    space = font(st, size).getlength(" ") + st.tracking * size
    for w, b in ln.words:
        d.text((x, ln.baseline - y0 + gap), w, font=font(st, size, b), fill=255, anchor="ls")
        x += _word_width(st, size, w, b) + space
    ink = band.filter(ImageFilter.MaxFilter(2 * gap + 1)).crop((gap, gap, gap + x1 - x0, gap + t))
    bar = Image.new("L", (x1 - x0, t), 255)
    bar.paste(0, (0, 0), ink)
    layer = Image.new("RGBA", (x1 - x0, t), color)
    layer.putalpha(bar)
    im.alpha_composite(layer, (x0, y0)) if im.mode == "RGBA" else im.paste(layer, (x0, y0), layer)


def draw_block(im: Image.Image, block: Block, color, bold_color=None) -> None:
    d = ImageDraw.Draw(im)
    st, size = block.style, block.size
    bold_color = bold_color or color
    space = font(st, size).getlength(" ") + st.tracking * size
    for ln in block.lines:
        x = ln.x
        for w, b in ln.words:
            f = font(st, size, b)
            fill = bold_color if b else color
            if st.tracking:
                for c in w:
                    d.text((x, ln.baseline), c, font=f, fill=fill, anchor="ls")
                    x += f.getlength(c) + st.tracking * size
                x -= st.tracking * size
            else:
                d.text((x, ln.baseline), w, font=f, fill=fill, anchor="ls")
                x += f.getlength(w)
            x += space
        if st.underline:
            _underline(im, ln, st, size, color)
