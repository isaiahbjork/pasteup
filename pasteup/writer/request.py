"""The request the copy model gets: one system prompt, the photos, the brief, a JSON schema."""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass, field

from PIL import Image

from ..config import Brief
from ..images import file_digest
from ..plan import SLIDES, ImageRef, Repeat, Text

THUMB = 640  # long side of the photos the model sees
THUMB_QUALITY = 80

SYSTEM = """You write copy for TikTok photo-mode slideshows in an editorial style: a collage cover, then a few slides people read in two or three seconds each and save for later.

How to write it:
- Each slide carries one idea. Short, concrete sentences in the brand's voice. Say the specific thing, not a category of thing.
- The cover hook makes someone stop. The kicker is a casual aside, the headline is the hook (it is set very large), the dek earns the swipe.
- Use only facts the brief gives you. Don't invent prices, ingredients, statistics, results, reviews or claims.
- No hashtags or emoji in slide text. Hashtags go in the hashtags list only.
- Look at every photo. Describe what is really in it, and choose photos for slides by what they show.
- Stay inside the word ranges; the layout sets type at fixed sizes and long text will not fit."""


@dataclass
class Photo:
    id: str
    path: str
    source_sha256: str
    jpeg: bytes


@dataclass
class Request:
    system: str
    text: str
    photos: list[Photo]
    schema: dict
    history: list[dict] = field(default_factory=list)  # [{"role": "assistant"|"user", "content": str}]

    def digest(self) -> dict[str, str]:
        """Per-part fingerprints, so a replay that no longer matches can say what changed."""

        def h(s: str) -> str:
            return hashlib.sha256(s.encode()).hexdigest()[:16]

        return {
            "system": h(self.system),
            "text": h(self.text),
            "schema": h(json.dumps(self.schema, sort_keys=True)),
            "history": h(json.dumps(self.history, sort_keys=True)),
            **{f"photo:{p.id}": p.source_sha256[:16] + f"@{THUMB}q{THUMB_QUALITY}" for p in self.photos},
        }


def thumbnail(path: str) -> bytes:
    im = Image.open(path).convert("RGB")
    im.thumbnail((THUMB, THUMB), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=THUMB_QUALITY)
    return buf.getvalue()


def _describe(name: str, spec) -> list[str]:
    out = []
    for k, v in spec.items():
        if isinstance(v, Text):
            out.append(f"  - {k}: {v.about} ({v.words[0]}-{v.words[1]} words)")
        elif isinstance(v, ImageRef):
            out.append(f"  - {k}: photo id; {v.about}")
        elif isinstance(v, Repeat):
            if isinstance(v.item, Text):
                out.append(f"  - {k}: exactly {v.count}, each {v.item.about} ({v.item.words[0]}-{v.item.words[1]} words)")
            else:
                inner = "; ".join(
                    f"{ik}: " + (f"{iv.about} ({iv.words[0]}-{iv.words[1]} words)" if isinstance(iv, Text) else f"photo id, {iv.about}")
                    for ik, iv in v.item.items()
                )
                out.append(f"  - {k}: exactly {v.count} items, each with {inner}")
    return [f"- {name}:"] + out


def build(
    brief: Brief, slides: list[str], photos: list[tuple[str, str]], hero_ids: list[str] | None = None, full_ids: list[str] | None = None
) -> Request:
    """photos: (id, path) pairs in a stable order; hero_ids: the photos that can carry the cover;
    full_ids: the photos with their own background (see plan.schema)."""
    lines = [
        f"Brand: {brief.brand}",
        f"Topic: {brief.topic}",
    ]
    if brief.audience:
        lines.append(f"Audience: {brief.audience}")
    lines.append(f"Voice: {brief.voice}")
    if brief.cta:
        lines.append(f"Call to action: {brief.cta}")
    if brief.must_mention:
        lines.append("Mention: " + "; ".join(brief.must_mention))
    if brief.avoid:
        lines.append("Never use these words or phrases: " + "; ".join(brief.avoid))
    lines += [
        "",
        "Photos, by id, in the order attached: " + ", ".join(pid for pid, _ in photos),
        "",
        "Slides, in order, and what each one holds:",
    ]
    for s in slides:
        lines += _describe(s, SLIDES[s])
    lines += [
        "",
        "Never put the same photo twice on one slide or on two slides in a row, and keep the hero for the cover only.",
        "Also: one entry per photo (what is in it, its kind, alt text); the hero photo for the cover collage, "
        "preferably a person or a striking product shown whole; a caption; 3 to 6 hashtags.",
        "Answer with the JSON object only.",
    ]
    reqs = [Photo(pid, str(path), file_digest(path), thumbnail(path)) for pid, path in photos]
    from ..plan import schema

    return Request(SYSTEM, "\n".join(lines), reqs, schema(slides, [pid for pid, _ in photos], hero_ids, full_ids))


def repair_message(problems: list[str]) -> str:
    return (
        "Some of that doesn't work in the layout:\n"
        + "\n".join(f"- {p}" for p in problems)
        + "\nReturn the whole JSON object again. Fix only these fields (shorter, where they don't fit); keep everything else the same."
    )
