"""Presets (the look) and briefs (what the deck is about), loaded from TOML into typed objects.

Every field has a default, so a preset only states what it changes. Unknown keys
are errors, not silently ignored: a typo in a preset should fail loudly.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_type_hints

from .images import InputError

PRESET_DIR = Path(__file__).with_name("presets")
FONT_DIR = Path(__file__).with_name("fonts")

FONTS = {
    "Fraunces": "Fraunces.ttf",
    "Fraunces Italic": "Fraunces-Italic.ttf",
    "Inter": "Inter.ttf",
    "Instrument Serif": "InstrumentSerif-Regular.ttf",
    "Instrument Serif Italic": "InstrumentSerif-Italic.ttf",
    "Anton": "Anton-Regular.ttf",
    "JetBrains Mono": "JetBrainsMono.ttf",
    "Caveat": "Caveat.ttf",
    "Permanent Marker": "PermanentMarker-Regular.ttf",
}

SLIDE_TYPES = ("cover", "feature", "steps", "band", "note", "close")


@dataclass
class TextStyle:
    font: str = "Inter"
    size: int = 40
    weight: int = 400
    color: str = "ink"  # a hex colour, or "ink", "muted", "accent", "paper"
    case: str = "as-is"  # "as-is", "upper", "lower", "title"
    tracking: float = 0.0  # extra space between letters, in ems
    line_height: float = 1.12
    underline: bool = False
    opsz: float = 0.0  # optical size axis, where the font has one (0 = match the size)
    soft: float = 0.0  # Fraunces' softness axis
    bold_weight: int = 650  # for **bold** runs in body text
    bold_color: str = "ink"


@dataclass
class Canvas:
    width: int = 1080
    height: int = 1920
    paper: str = "#ffffff"
    grain: float = 0.0  # 0..1 film grain over the whole slide
    fibers: float = 0.0  # 0..1 paper fibres, for a printed look


@dataclass
class SafeArea:
    """Where type may go on TikTok's 1080x1920 photo mode, clear of its overlays."""

    top: int = 220  # status bar, Following / For You tabs
    bottom: int = 1480  # caption, sound and the dots
    left: int = 64
    right: int = 1016
    rail_x: int = 920  # like / comment / share column, from rail_top down
    rail_top: int = 980


@dataclass
class Colors:
    ink: str = "#111111"
    muted: str = "#5a5a5a"
    accent: str = "auto"  # "auto" picks a colour from the photos
    tint: str = "auto"  # the note box; "auto" is a pale tint of the accent


@dataclass
class Photo:
    shadow_blur: float = 18.0
    shadow_opacity: float = 0.22
    shadow_offset: tuple[int, int] = (0, 12)
    outline: int = 0  # die-cut sticker outline, px
    outline_color: str = "#ffffff"
    card_border: int = 16  # white border on photos used whole
    tape: bool = False  # tape strips on cards
    band_edge: str = "rule"  # top edge of a full-bleed photo band: "rule", "torn" or "none"


@dataclass
class Collage:
    count: int = 3
    tilt: float = 2.0  # preferred |angle| in degrees
    type_gap: int = 40  # gap between the type and the top of the collage


@dataclass
class Typography:
    kicker: TextStyle = field(default_factory=lambda: TextStyle(font="Caveat", size=96, weight=600, color="accent", case="lower"))
    headline: TextStyle = field(default_factory=lambda: TextStyle(font="Fraunces", size=128, weight=900, case="upper", line_height=0.98, underline=True))
    dek: TextStyle = field(default_factory=lambda: TextStyle(font="Instrument Serif", size=58, color="muted", line_height=1.1))
    title: TextStyle = field(default_factory=lambda: TextStyle(font="Fraunces", size=92, weight=800, line_height=1.0))
    body: TextStyle = field(default_factory=lambda: TextStyle(font="Inter", size=42, weight=400, color="muted", line_height=1.34))
    label: TextStyle = field(default_factory=lambda: TextStyle(font="Inter", size=30, weight=700, case="upper", tracking=0.08))
    number: TextStyle = field(default_factory=lambda: TextStyle(font="Fraunces", size=84, weight=300, color="accent"))


@dataclass
class Preset:
    name: str = "custom"
    description: str = ""
    canvas: Canvas = field(default_factory=Canvas)
    safe: SafeArea = field(default_factory=SafeArea)
    colors: Colors = field(default_factory=Colors)
    photo: Photo = field(default_factory=Photo)
    collage: Collage = field(default_factory=Collage)
    type: Typography = field(default_factory=Typography)
    slides: list[str] = field(default_factory=lambda: list(SLIDE_TYPES))


@dataclass
class Brief:
    brand: str
    topic: str
    audience: str = ""
    voice: str = "plain, specific, warm; short sentences; no hype words"
    cta: str = ""
    must_mention: list[str] = field(default_factory=list)
    avoid: list[str] = field(default_factory=list)
    preset: str = "editorial"
    seed: int = 1
    hero: str = ""  # optional: the photo the cover should be built around


def _build(cls, data: dict[str, Any], where: str):
    if not isinstance(data, dict):
        raise InputError(f"{where}: expected a table, got {type(data).__name__}")
    hints = get_type_hints(cls)
    names = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:
        raise InputError(f"{where}: unknown key(s) {', '.join(unknown)}; allowed: {', '.join(sorted(names))}")
    kwargs = {}
    for key, value in data.items():
        t = hints[key]
        if is_dataclass(t):
            kwargs[key] = _build(t, value, f"{where}.{key}")
        elif t is tuple[int, int]:
            if not (isinstance(value, list) and len(value) == 2):
                raise InputError(f"{where}.{key}: expected [x, y]")
            kwargs[key] = (int(value[0]), int(value[1]))
        elif t is float and isinstance(value, int):
            kwargs[key] = float(value)
        else:
            base = getattr(t, "__origin__", t)
            if base in (int, float, str, bool, list) and not isinstance(value, base):
                raise InputError(f"{where}.{key}: expected {base.__name__}, got {value!r}")
            kwargs[key] = value
    return cls(**kwargs)


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_preset(name_or_path: str) -> Preset:
    path = Path(name_or_path)
    if not path.suffix:
        path = PRESET_DIR / f"{name_or_path}.toml"
    if not path.exists():
        names = ", ".join(sorted(p.stem for p in PRESET_DIR.glob("*.toml")))
        raise InputError(f"no preset {name_or_path!r}; built in: {names}, or pass a path to a .toml file")
    data = tomllib.loads(path.read_text())
    if "extends" in data:
        parent = tomllib.loads((PRESET_DIR / f"{data.pop('extends')}.toml").read_text())
        data = _merge(parent, data)
    preset = _build(Preset, data, path.name)
    for style_name in [f.name for f in fields(Typography)]:
        style = getattr(preset.type, style_name)
        if style.font not in FONTS:
            raise InputError(f"{path.name}: type.{style_name}.font {style.font!r} isn't bundled; one of {', '.join(FONTS)}")
    bad = [s for s in preset.slides if s not in SLIDE_TYPES]
    if bad or preset.slides[:1] != ["cover"]:
        raise InputError(f"{path.name}: slides must start with cover and use only {', '.join(SLIDE_TYPES)}")
    return preset


def load_brief(path: Path) -> Brief:
    path = Path(path)
    if not path.exists():
        raise InputError(f"no brief at {path}")
    data = tomllib.loads(path.read_text())
    for key in ("brand", "topic"):
        if not str(data.get(key, "")).strip():
            raise InputError(f"{path.name}: '{key}' is required")
    return _build(Brief, data, path.name)


def preset_names() -> list[str]:
    return sorted(p.stem for p in PRESET_DIR.glob("*.toml"))
