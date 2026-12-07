"""photos + brief -> cutouts -> analysis -> copy -> layouts -> 1080x1920 PNGs and manifest.json"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from . import __version__, cutout, debug
from .analyze import Features, analyze
from .config import Brief, Preset, load_brief, load_preset
from .geometry import Item
from .collage import eligible
from .images import InputError, file_digest, image_id, list_images
from .plan import DeckCopy
from .render import Colors
from .slides import LAYOUTS, Context, Slide, check_fit
from .writer import write


@dataclass
class Photos:
    cutouts: dict[str, cutout.Cutout]
    features: dict[str, Features]
    items: dict[str, Item]
    paths: dict[str, Path]


def load_photos(folder: Path, use_vision: bool = True) -> Photos:
    masks = cutout.mask_dir(folder)
    cuts, feats, items, paths = {}, {}, {}, {}
    for p in list_images(folder):
        c = cutout.load(p, masks, use_vision=use_vision)
        f = analyze(c)
        cuts[c.id], feats[c.id], items[c.id], paths[c.id] = c, f, Item(c, f), p
    return Photos(cuts, feats, items, paths)


def _context(preset: Preset, brief: Brief, copy: DeckCopy, ph: Photos, seed: int) -> Context:
    hero = copy.hero if copy.hero in ph.features else next(iter(ph.features))
    order = [hero] + [i for i in ph.features if i != hero]
    colors = Colors(preset, [ph.features[i].palette for i in order])
    return Context(preset, brief, copy, ph.cutouts, ph.items, colors, seed)


def make(
    images: Path,
    brief_path: Path,
    out: Path,
    provider,
    *,
    preset_name: str | None = None,
    seed: int | None = None,
    with_debug: bool = True,
    use_vision: bool = True,
    log=print,
) -> dict:
    t0 = time.time()
    brief = load_brief(brief_path)
    preset = load_preset(preset_name or brief.preset)
    seed = brief.seed if seed is None else seed
    ph = load_photos(images, use_vision)
    log(f"{len(ph.items)} photos: " + ", ".join(f"{i} ({f.method}{', cut ' + '/'.join(sorted(f.cut_sides())) if f.cuts else ''})" for i, f in ph.features.items()))

    # before any paid call: can these photos make a cover at all?
    heroes = [i for i, it in ph.items.items() if eligible(it, preset.canvas.width)[0]]
    if len(heroes) < preset.collage.count:
        reasons = "; ".join(f"{i}: {eligible(it, preset.canvas.width)[1]}" for i, it in ph.items.items() if i not in heroes)
        raise InputError(
            f"the {preset.name} cover needs {preset.collage.count} photos it can cut out cleanly; "
            f"{len(heroes)} of {len(ph.items)} qualify ({', '.join(heroes) or 'none'})"
            + (f". Left out: {reasons}" if reasons else ". Add more photos.")
        )

    photos = [(pid, str(path)) for pid, path in ph.paths.items()]
    full = [pid for pid, c in ph.cutouts.items() if c.method != "alpha"]  # photos with their own background
    fits = lambda c: check_fit(_context(preset, brief, c, ph, seed))
    copy, responses = write(brief, preset.slides, photos, provider, fits, hero_ids=heroes, full_ids=full)
    log(f"copy: {copy.source['provider']} {copy.source['model']}, {copy.source['requests']} request(s)" + (", one repair turn" if copy.source["repaired"] else ""))

    ctx = _context(preset, brief, copy, ph, seed)
    out = Path(out)
    (out / "debug").mkdir(parents=True, exist_ok=True)
    slides: list[Slide] = []
    entries = []
    for n, kind in enumerate(preset.slides, 1):
        s = LAYOUTS[kind](ctx)
        slides.append(s)
        name = f"{n:02d}-{kind}.png"
        s.image.save(out / name, optimize=True)
        if with_debug:
            debug.overlay(s, ctx).save(out / "debug" / name, optimize=True)
        used = [p.item.id for p in s.photos] + ([s.band[0]] if s.band else [])
        alts = [copy.image(u).alt for u in used if copy.image(u)]
        entries.append({
            "index": n, "kind": kind, "file": name, "debug": f"debug/{name}" if with_debug else None,
            "text": s.text(), "photos": used,
            "alt": s.text().rstrip(".") + (". Photos: " + " ".join(a.rstrip(".") + "." for a in alts) if alts else ""),
        })
        log(f"  {name}" + (f"  collage: {', '.join(p.id for p in s.layout.ordered())}, {'all constraints met' if s.layout.report.feasible else 'NOT all constraints met'}" if s.layout else ""))

    cover = next(s for s in slides if s.kind == "cover")
    sheet(out, [s.image for s in slides])
    manifest = {
        "tool": f"pasteup {__version__}",
        "brand": brief.brand,
        "topic": brief.topic,
        "preset": preset.name,
        "seed": seed,
        "size": [preset.canvas.width, preset.canvas.height],
        "slides": entries,
        "caption": copy.caption,
        "hashtags": copy.hashtags,
        "copy": copy.source,
        "colors": ctx.colors.to_dict(),
        "cover": {
            "frame": {"band_top": round(cover.frame.band_top, 1), "keep_out": [r.to_list() for r in cover.frame.keep_out]},
            **cover.layout.to_dict(),
        },
        "photos": [
            {**ph.features[i].to_dict(), "file": ph.paths[i].name, "sha256": file_digest(ph.paths[i]),
             **({"subject": copy.image(i).subject, "model_kind": copy.image(i).kind, "alt": copy.image(i).alt} if copy.image(i) else {})}
            for i in ph.features
        ],
        "seconds": round(time.time() - t0, 1),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    return manifest


def sheet(out: Path, images: list[Image.Image], thumb_w: int = 360) -> None:
    th = round(thumb_w * images[0].height / images[0].width)
    gap = 12
    im = Image.new("RGB", (len(images) * (thumb_w + gap) + gap, th + 2 * gap), (24, 24, 24))
    for i, s in enumerate(images):
        im.paste(s.resize((thumb_w, th), Image.LANCZOS), (gap + i * (thumb_w + gap), gap))
    im.save(out / "sheet.jpg", quality=88)


__all__ = ["make", "load_photos", "image_id"]
