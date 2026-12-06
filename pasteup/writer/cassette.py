"""Recorded runs: save each model exchange to JSON, and replay it later with no key.

A recording keeps the response text, token usage and cost, and a fingerprint of
each part of the request (system prompt, brief text, schema, each photo). It never
holds the API key, request headers or the photos themselves. On replay the request
is rebuilt and compared part by part, so a mismatch says exactly what changed.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .providers import CopyError, Response
from .request import Request


class ReplayMismatch(CopyError):
    pass


def _what_changed(old: dict, new: dict) -> str:
    names = {"system": "the system prompt", "text": "the brief or the slide list", "schema": "the JSON schema (slides or photo ids)", "history": "the repair turn"}
    diffs = []
    for k in sorted(set(old) | set(new)):
        if old.get(k) != new.get(k):
            if k.startswith("photo:"):
                pid = k.split(":", 1)[1]
                diffs.append(f"photo {pid} was {'added' if k not in old else 'removed' if k not in new else 'changed'}")
            else:
                diffs.append(f"{names.get(k, k)} changed")
    return "; ".join(diffs)


class Recorder:
    """Wraps a live provider and keeps every exchange."""

    def __init__(self, inner, path: Path):
        self.inner, self.path = inner, Path(path)
        self.name = f"{inner.name} (recording)"
        self.exchanges: list[dict] = []

    def complete(self, req: Request) -> Response:
        resp = self.inner.complete(req)
        self.exchanges.append({"request": req.digest(), "response": asdict(resp)})
        return resp

    def save(self, meta: dict) -> None:
        cost = sum((e["response"].get("cost_usd") or 0) for e in self.exchanges)
        data = {
            "format": 1,
            "provider": self.inner.name,
            "recorded_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            **meta,
            "totals": {
                "requests": len(self.exchanges),
                "input_tokens": sum(e["response"]["usage"].get("input_tokens") or 0 for e in self.exchanges),
                "output_tokens": sum(e["response"]["usage"].get("output_tokens") or 0 for e in self.exchanges),
                "cost_usd": round(cost, 5),
            },
            "exchanges": self.exchanges,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")


class Replay:
    """Serves a recording's responses in order, checking each request still matches."""

    name = "replay"

    def __init__(self, path: Path):
        self.path = Path(path)
        if not self.path.exists():
            raise CopyError(f"no recording at {self.path}; make one with --copy anthropic --record {self.path}")
        self.data = json.loads(self.path.read_text())
        self.i = 0

    def complete(self, req: Request) -> Response:
        ex = self.data["exchanges"]
        if self.i >= len(ex):
            raise ReplayMismatch(f"{self.path.name} has {len(ex)} exchange(s); this run asked for more")
        rec = ex[self.i]
        now = req.digest()
        if rec["request"] != now:
            raise ReplayMismatch(f"{self.path.name}, exchange {self.i + 1}: {_what_changed(rec['request'], now)}. Record again to update it.")
        self.i += 1
        return Response(**rec["response"])
