"""What the model writes for each slide type, the JSON schema it writes to, and the checks after.

Word limits are guidance for the model; whether text really fits is measured by
the typesetter against the preset's fonts, and anything that doesn't fit goes
back to the model with the exact field and room (see writer/__init__.py).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Text:
    words: tuple[int, int]
    about: str


@dataclass(frozen=True)
class ImageRef:
    about: str
    kinds: tuple[str, ...] = ()  # preferred photo kinds, a hint only
    full: bool = False  # cropped edge to edge, so it needs a photo with its own background


@dataclass(frozen=True)
class Repeat:
    count: int
    item: dict


SLIDES: dict[str, dict] = {
    "cover": {
        "kicker": Text((2, 4), "small handwritten-style line above the hook"),
        "headline": Text((2, 5), "the hook, set huge; makes someone stop scrolling"),
        "dek": Text((6, 14), "one line under the hook that earns the swipe"),
    },
    "feature": {
        "image": ImageRef("a photo with a person or hands in it", ("person", "hands")),
        "headline": Text((4, 10), "the first idea, as a headline"),
        "body": Text((30, 58), "the idea explained; put one key phrase in **double asterisks**"),
    },
    "steps": {
        "headline": Text((3, 8), "headline for the three products shown, in the order they're used"),
        "steps": Repeat(
            3,
            {
                "image": ImageRef("the product photo for this step", ("product",)),
                "label": Text((1, 3), "what the pictured product is or does; the label sits under its photo"),
                "note": Text((4, 10), "how it's used in this step, concretely"),
            },
        ),
    },
    "band": {
        "image": ImageRef("a photo that shows the setting or the result", ("scene", "person", "texture"), full=True),
        "headline": Text((4, 10), "a headline for three short points"),
        "points": Repeat(3, Text((4, 12), "one concrete point")),
    },
    "note": {
        "headline": Text((5, 12), "the line people screenshot"),
        "sub": Text((3, 7), "small handwritten-style aside"),
        "label": Text((1, 2), "label for the box, like 'tl;dr' or 'remember'"),
        "lines": Repeat(2, Text((6, 12), "one line of the summary")),
        "image": ImageRef("a small product photo to sit on the box", ("product",)),
    },
    "close": {
        "image": ImageRef("the product to end on", ("product",)),
        "headline": Text((3, 8), "closing line"),
        "line": Text((6, 16), "what to do next, without hype"),
        "cta": Text((2, 6), "the call to action itself"),
    },
}

KINDS = ("person", "hands", "product", "scene", "texture")

# Seen in real answers: a sentence ends, then junk is stuck on without a space
# ("...the gear you own.the", "...required.PLACEHOLDER", "...you already own.,'", a
# zero-width space). Anything after the final stop other than closing quotes counts.
GLUED = re.compile(r"[a-z0-9)][.!?](?!['\"\u2019\u201d)\]]*$)(?![A-Za-z]{1,2}\.$)(\S+)$")  # "4 p.m." is fine
PLACEHOLDER = re.compile(r"\b(PLACEHOLDER|TODO|TBD|lorem ipsum)\b", re.I)


@dataclass
class ImageNote:
    id: str
    subject: str
    kind: str
    alt: str


@dataclass
class DeckCopy:
    images: list[ImageNote]
    hero: str
    slides: dict[str, dict]
    caption: str
    hashtags: list[str]
    source: dict = field(default_factory=dict)  # provider, model, recording, usage

    def image(self, image_id: str) -> ImageNote | None:
        return next((i for i in self.images if i.id == image_id), None)

    def to_dict(self) -> dict:
        return asdict(self)


def _schema_for(spec, image_ids: list[str], full_ids: list[str] | None = None) -> dict:
    if isinstance(spec, Text):
        lo, hi = spec.words
        return {"type": "string", "description": f"{spec.about} ({lo}-{hi} words)"}
    if isinstance(spec, ImageRef):
        return {"type": "string", "enum": (full_ids or image_ids) if spec.full else image_ids, "description": spec.about}
    if isinstance(spec, Repeat):
        inner = _schema_for(spec.item, image_ids, full_ids) if not isinstance(spec.item, dict) else _object(spec.item, image_ids, full_ids)
        return {"type": "array", "items": inner, "description": f"exactly {spec.count} items"}
    return _object(spec, image_ids, full_ids)


def _object(fields_: dict, image_ids: list[str], full_ids: list[str] | None = None) -> dict:
    return {
        "type": "object",
        "properties": {k: _schema_for(v, image_ids, full_ids) for k, v in fields_.items()},
        "required": list(fields_),
        "additionalProperties": False,
    }


def schema(slides: list[str], image_ids: list[str], hero_ids: list[str] | None = None, full_ids: list[str] | None = None) -> dict:
    """JSON schema for the model's whole answer, for the slides this preset uses.

    `hero_ids`: the photos that can carry the cover collage (see collage.eligible);
    the model only chooses among those. `full_ids`: photos with their own background
    (not cut out beforehand), for slots that crop a photo edge to edge; when there
    are none, any photo goes and is set on the paper."""
    return {
        "type": "object",
        "properties": {
            "images": {
                "type": "array",
                "description": "one entry per photo, in the order given",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string", "enum": image_ids},
                        "subject": {"type": "string", "description": "what is in the photo, plainly (5-15 words)"},
                        "kind": {"type": "string", "enum": list(KINDS)},
                        "alt": {"type": "string", "description": "alt text for someone who can't see it (8-20 words)"},
                    },
                    "required": ["id", "subject", "kind", "alt"],
                    "additionalProperties": False,
                },
            },
            "hero": {"type": "string", "enum": hero_ids or image_ids, "description": "the photo the cover collage is built around"},
            "slides": _object({k: SLIDES[k] for k in slides}, image_ids, full_ids),
            "caption": {"type": "string", "description": "the post caption (100-220 characters), no hashtags in it"},
            "hashtags": {"type": "array", "items": {"type": "string"}, "description": "3 to 6 hashtags without the #"},
        },
        "required": ["images", "hero", "slides", "caption", "hashtags"],
        "additionalProperties": False,
    }


def _check(value, spec, path: str, image_ids: set[str], errors: list[str], full_ids: set[str] = frozenset()) -> None:
    if isinstance(spec, Text):
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{path}: expected text")
            return
        stray = re.findall(r"[{}\[\]<>]", value)
        if stray:
            errors.append(f"{path}: contains stray {''.join(sorted(set(stray)))} characters")
        glued = GLUED.search(value)
        if glued:
            errors.append(f"{path}: has {glued.group(1)!r} glued on after the last full stop; end the text at its last word")
        if PLACEHOLDER.search(value):
            errors.append(f"{path}: contains a placeholder word")
        n = len(value.replace("**", "").split())
        lo, hi = spec.words
        if n > hi * 1.5 or n < max(1, lo // 2):
            errors.append(f"{path}: {n} words, asked for {lo}-{hi}")
    elif isinstance(spec, ImageRef):
        if value not in image_ids:
            errors.append(f"{path}: {value!r} is not one of the photo ids")
        elif spec.full and full_ids and value not in full_ids:
            errors.append(
                f"{path}: {value} is a cut-out with no background of its own, and this slot crops a photo "
                f"edge to edge; choose one of {', '.join(sorted(full_ids))}"
            )
    elif isinstance(spec, Repeat):
        if not isinstance(value, list) or len(value) != spec.count:
            errors.append(f"{path}: expected exactly {spec.count} items")
            return
        for i, v in enumerate(value):
            _check(v, spec.item, f"{path}[{i}]", image_ids, errors, full_ids)
    elif isinstance(spec, dict):
        if not isinstance(value, dict):
            errors.append(f"{path}: expected an object")
            return
        for k, sub in spec.items():
            if k not in value:
                errors.append(f"{path}.{k}: missing")
            else:
                _check(value[k], sub, f"{path}.{k}", image_ids, errors, full_ids)


STOPWORDS = {"a", "an", "the", "of", "in", "on", "to", "with", "and", "or", "for", "your", "my"}


def _norm(text: str) -> str:
    return " " + re.sub(r"[^a-z0-9]+", " ", text.replace("**", "").lower()).strip() + " "


def _strings(v) -> list[str]:
    if isinstance(v, str):
        return [v]
    if isinstance(v, list):
        return [s for x in v for s in _strings(x)]
    if isinstance(v, dict):
        return [s for k, x in v.items() if k != "image" for s in _strings(x)]
    return []


def _brief_checks(data: dict, slides: list[str], must: list[str], avoid: list[str]) -> list[str]:
    errors = []
    texts = {f"slides.{k}": " ".join(_strings(data["slides"][k])) for k in slides}
    texts["caption"] = str(data.get("caption", ""))
    everything = _norm(" ".join(texts.values()))
    words = set(everything.split())
    for phrase in must:
        # every content word of the phrase somewhere in the deck: "a scale" is met by
        # "weigh it on a kitchen scale", "SPF 40" by "SPF 40 fluid"
        need = [w for w in _norm(phrase).split() if w not in STOPWORDS]
        missing = [w for w in need if w not in words]
        if missing:
            errors.append(f"the brief says to mention '{phrase}', and no slide or the caption does ('{' '.join(missing)}' is missing)")
    for phrase in avoid:
        hits = [where for where, t in texts.items() if _norm(phrase) in _norm(t)]
        if hits:
            errors.append(f"{hits[0]}: uses '{phrase}', which the brief says never to use")
    return errors


def _repeats(data: dict, slides: list[str], n_photos: int, full_ids: list[str] | None = None) -> list[str]:
    """The same photo twice on one slide, or on two slides in a row, or the cover's
    hero again inside. A product can come back later in the deck (a step, then the
    close); back to back it reads as a mistake. Skipped when there are too few photos."""
    if n_photos < 4:
        return []
    errors = []
    prev: tuple[str, set[str]] | None = None
    for k in slides:
        if k == "cover":
            continue
        f = data["slides"][k]
        slots = ([(f"slides.{k}.image", f["image"])] if "image" in f else []) + [
            (f"slides.{k}.steps[{i}].image", st.get("image")) for i, st in enumerate(f.get("steps", []))
        ]
        here: set[str] = set()
        for path, pid in slots:
            only_choice = k == "band" and full_ids and set(full_ids) <= {pid}  # nothing else could go there
            if pid == data.get("hero") and n_photos >= 8 and not only_choice:
                errors.append(f"{path}: {pid} is the cover's hero; keep it for the cover and use a different photo here")
            elif pid in here:
                errors.append(f"{path}: {pid} is already on this slide; use a different photo")
            elif prev and pid in prev[1]:
                errors.append(f"{path}: {pid} is also on the {prev[0]} slide just before; use a different photo")
            here.add(pid)
        prev = (k, here)
    return errors


def validate(
    data: dict,
    slides: list[str],
    image_ids: list[str],
    *,
    must: list[str] = (),
    avoid: list[str] = (),
    hero_ids: list[str] | None = None,
    full_ids: list[str] | None = None,
) -> tuple[DeckCopy | None, list[str]]:
    """Turn the model's JSON into DeckCopy, or say exactly what is wrong with it."""
    errors: list[str] = []
    ids = set(image_ids)
    if not isinstance(data, dict):
        return None, ["the answer is not a JSON object"]
    imgs = data.get("images") or []
    seen = {i.get("id") for i in imgs if isinstance(i, dict)}
    missing = [i for i in image_ids if i not in seen]
    if missing:
        errors.append(f"images: no entry for {', '.join(missing)}")
    heroes = set(hero_ids or image_ids)
    if data.get("hero") not in heroes:
        errors.append(f"hero: {data.get('hero')!r} can't carry the cover; choose one of {', '.join(sorted(heroes))}")
    sl = data.get("slides") or {}
    for k in slides:
        if k not in sl:
            errors.append(f"slides.{k}: missing")
        else:
            _check(sl[k], SLIDES[k], f"slides.{k}", ids, errors, set(full_ids or ()))
    tags = data.get("hashtags")
    if not isinstance(tags, list) or not 3 <= len(tags) <= 6:
        errors.append(f"hashtags: expected 3 to 6, got {len(tags) if isinstance(tags, list) else 'none'}")
    if not str(data.get("caption", "")).strip():
        errors.append("caption: missing")
    if not errors:
        errors += _repeats(data, slides, len(image_ids), full_ids)
        errors += _brief_checks(data, slides, list(must), list(avoid))
    if errors:
        return None, errors
    notes = [
        ImageNote(i["id"], i.get("subject", ""), i.get("kind", "scene") if i.get("kind") in KINDS else "scene", i.get("alt", ""))
        for i in imgs
        if isinstance(i, dict) and i.get("id") in ids
    ]
    clean_tags = [t.lstrip("#").strip() for t in tags if str(t).strip()]
    return DeckCopy(notes, data["hero"], {k: sl[k] for k in slides}, data["caption"].strip(), clean_tags), []
