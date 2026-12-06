"""A deterministic stand-in for the copy model, for tests and offline runs.

It is not an LLM. It reads the request, sorts photos by what the analysis says
(faces, cuts, cards) and fills the slide fields from templates, so the whole
pipeline runs with no key and no recording. Its copy is placeholder-grade and
every manifest it produces says "test model".
"""

from __future__ import annotations

import json
import re

from ..analyze import Features
from .providers import Response
from .request import Request


class TestModel:
    __test__ = False  # not a pytest class
    name = "test-model"

    def __init__(self, features: dict[str, Features], overflow_first: tuple[str, ...] = ()):
        self.features = features
        self.overflow_first = overflow_first  # fields to make too long on the first answer, to test repair
        self.calls = 0

    def _kind(self, pid: str) -> str:
        f = self.features[pid]
        if f.focal_source == "face":
            return "person"
        if f.kind == "card":
            return "scene"
        if f.cut_sides():
            return "hands"
        return "product"

    def complete(self, req: Request) -> Response:
        self.calls += 1
        brand = re.search(r"^Brand: (.+)$", req.text, re.M).group(1)
        topic = re.search(r"^Topic: (.+)$", req.text, re.M).group(1)
        ids = [p.id for p in req.photos]
        kinds = {i: self._kind(i) for i in ids}
        people = [i for i in ids if kinds[i] in ("person", "hands")] or ids
        products = [i for i in ids if kinds[i] == "product"] or ids
        scenes = [i for i in ids if kinds[i] in ("scene", "person")] or ids
        words = topic.rstrip(".").split()
        label = lambda pid: pid.replace("-", " ")
        slides_wanted = list(req.schema["properties"]["slides"]["properties"])
        all_slides = {
            "cover": {"kicker": "a quick one", "headline": " ".join(words[:4]), "dek": f"what {brand} would tell a friend, in six slides"},
            "feature": {
                "image": people[0],
                "headline": "Start with the part you already do",
                "body": "Most of it is habit, not product. Keep the routine short enough that you will do it on a tired Tuesday, and **change one thing at a time** so you can tell what helped and what didn't.",
            },
            "steps": {
                "headline": "Three things, in this order",
                "steps": [{"image": products[i % len(products)], "label": label(products[i % len(products)]), "note": "what it does, in one short line"} for i in range(3)],
            },
            "band": {
                "image": scenes[0],
                "headline": "Three small rules that hold up",
                "points": ["Do the same thing every day for two weeks", "Change one step at a time", "Stop when it starts to feel like work"],
            },
            "note": {"headline": "Keep it short enough to keep doing it", "sub": "save this one", "label": "tl;dr", "lines": ["Three steps, the same order, every day", "Give it two weeks before you judge"], "image": products[-1]},
            "close": {"image": products[0], "headline": f"That's the {brand} way", "line": "Everything on these slides is in one small kit", "cta": "Link in bio"},
        }
        slides = {k: all_slides[k] for k in slides_wanted}
        if self.calls == 1:
            for path in self.overflow_first:
                sk, fk = path.split(".")
                slides[sk][fk] = (slides[sk][fk] + " ") * 6
        data = {
            "images": [{"id": i, "subject": label(i), "kind": kinds[i], "alt": f"Photo: {label(i)}"} for i in ids],
            "hero": people[0] if kinds[people[0]] == "person" else products[0],
            "slides": slides,
            "caption": f"{topic}. Save it for later.",
            "hashtags": [re.sub(r"\W", "", brand.lower()), "routine", "howto"],
        }
        return Response(json.dumps(data), "test-model", {"input_tokens": 0, "output_tokens": 0}, "end_turn", 0.0)
