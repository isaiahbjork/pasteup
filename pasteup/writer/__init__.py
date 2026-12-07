"""The copy step: ask the model once, check its answer against the plan and the
layout, and if something is wrong or doesn't fit, send the exact problems back
once. A second failure is an error, never silently trimmed text.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Callable

from ..config import Brief
from ..plan import DeckCopy, validate
from .cassette import Recorder, Replay, ReplayMismatch
from .providers import Anthropic, CopyError, OpenRouter, Response, parse_json
from .request import build, repair_message
from .testmodel import TestModel

__all__ = ["write", "Anthropic", "OpenRouter", "Replay", "Recorder", "TestModel", "CopyError", "ReplayMismatch"]


def write(
    brief: Brief,
    slides: list[str],
    photos: list[tuple[str, str]],
    provider,
    fits: Callable[[DeckCopy], list[str]],
    hero_ids: list[str] | None = None,
    full_ids: list[str] | None = None,
) -> tuple[DeckCopy, list[Response]]:
    ids = [pid for pid, _ in photos]
    req = build(brief, slides, photos, hero_ids, full_ids)
    responses = []

    def check(text: str) -> tuple[DeckCopy | None, list[str]]:
        try:
            data = parse_json(text)
        except CopyError as exc:
            return None, [str(exc)]
        return validate(data, slides, ids, must=brief.must_mention, avoid=brief.avoid, hero_ids=hero_ids, full_ids=full_ids)

    def ask(r):
        resp = provider.complete(r)
        responses.append(resp)
        return resp

    resp = ask(req)
    copy, problems = check(resp.text)
    if copy is not None:
        problems = fits(copy)
    if problems:
        history = [{"role": "assistant", "content": resp.text}, {"role": "user", "content": repair_message(problems)}]
        resp = ask(replace(req, history=history))
        copy, errors = check(resp.text)
        if copy is None:
            raise CopyError("the model's second answer still has problems:\n" + "\n".join(errors))
        still = fits(copy)
        if still:
            raise CopyError("after one round of shortening, this still doesn't fit:\n" + "\n".join(still))
    copy.source = {
        "provider": provider.name,
        "model": responses[-1].model,
        "requests": len(responses),
        "input_tokens": sum(r.usage.get("input_tokens") or 0 for r in responses),
        "output_tokens": sum(r.usage.get("output_tokens") or 0 for r in responses),
        # None when a model without a known price answered (e.g. a server-side fallback)
        "cost_usd": round(sum(r.cost_usd for r in responses), 5) if all(r.cost_usd is not None for r in responses) else None,
        "repaired": len(responses) > 1,
    }
    return copy, responses
