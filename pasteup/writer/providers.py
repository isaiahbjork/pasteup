"""Copy models: Claude through the Anthropic SDK, any OpenRouter model over HTTP, and a test double."""

from __future__ import annotations

import base64
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from .request import Request

# $ per million tokens (input, output), first-party API prices
PRICES = {
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-opus-5-5": (4.00, 20.00),
}


class CopyError(Exception):
    """The copy step failed in a way a person needs to act on."""


@dataclass
class Response:
    text: str
    model: str
    usage: dict = field(default_factory=dict)
    stop_reason: str = ""
    cost_usd: float | None = None


def parse_json(text: str) -> dict:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    start, end = t.find("{"), t.rfind("}")
    if start < 0 or end <= start:
        raise CopyError(f"the model didn't return a JSON object: {text[:200]!r}")
    try:
        return json.loads(t[start : end + 1])
    except json.JSONDecodeError as exc:
        raise CopyError(f"the model's JSON doesn't parse ({exc}): {text[:200]!r}") from exc


class Anthropic:
    """Claude through the official SDK (pip install 'pasteup[anthropic]'), key from ANTHROPIC_API_KEY."""

    name = "anthropic"

    def __init__(self, model: str = "claude-sonnet-5-5", effort: str = "medium", max_tokens: int = 12000):
        try:
            import anthropic
        except ImportError as exc:
            raise CopyError("the Anthropic SDK isn't installed: pip install 'pasteup[anthropic]'") from exc
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise CopyError("ANTHROPIC_API_KEY is not set (see .env.example); use --copy replay to run from a recording")
        self._sdk = anthropic
        self.client = anthropic.Anthropic()
        self.model, self.effort, self.max_tokens = model, effort, max_tokens

    def complete(self, req: Request) -> Response:
        content: list[dict] = []
        for p in req.photos:
            content.append({"type": "text", "text": f"Photo id: {p.id}"})
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(p.jpeg).decode()}})
        content.append({"type": "text", "text": req.text})
        messages = [{"role": "user", "content": content}] + [dict(m) for m in req.history]
        try:
            msg = self.client.beta.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=req.system,
                messages=messages,
                output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": req.schema}},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",  # on a policy decline, the API retries on a fallback model in the same call
            )
        except self._sdk.AuthenticationError as exc:
            raise CopyError("the Anthropic API rejected the key (401)") from exc
        except self._sdk.RateLimitError as exc:
            raise CopyError("rate limited by the Anthropic API; try again in a minute") from exc
        except self._sdk.APIStatusError as exc:
            raise CopyError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
        except self._sdk.APIConnectionError as exc:
            raise CopyError("couldn't reach the Anthropic API") from exc
        if msg.stop_reason == "refusal":
            raise CopyError("the model declined to write this deck")
        if msg.stop_reason == "max_tokens":
            raise CopyError(f"the answer hit max_tokens ({self.max_tokens})")
        text = next((b.text for b in msg.content if b.type == "text"), "")
        u = msg.usage
        usage = {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens}
        price = PRICES.get(msg.model)
        cost = (u.input_tokens * price[0] + u.output_tokens * price[1]) / 1e6 if price else None
        return Response(text, msg.model, usage, msg.stop_reason or "", cost)


class OpenRouter:
    """Any OpenRouter model that takes images and a JSON schema; key from OPENROUTER_API_KEY."""

    name = "openrouter"
    URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self, model: str, max_tokens: int = 12000, opener=urllib.request.urlopen):
        self.key = os.environ.get("OPENROUTER_API_KEY")
        if not self.key:
            raise CopyError("OPENROUTER_API_KEY is not set (see .env.example)")
        if not model:
            raise CopyError("--model is required with --copy openrouter, e.g. anthropic/claude-sonnet-5.5")
        self.model, self.max_tokens, self._open = model, max_tokens, opener

    def payload(self, req: Request) -> dict:
        content: list[dict] = []
        for p in req.photos:
            content.append({"type": "text", "text": f"Photo id: {p.id}"})
            content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(p.jpeg).decode()}})
        content.append({"type": "text", "text": req.text})
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "system", "content": req.system}, {"role": "user", "content": content}] + list(req.history),
            "response_format": {"type": "json_schema", "json_schema": {"name": "slideshow", "strict": True, "schema": req.schema}},
            "usage": {"include": True},
        }

    def complete(self, req: Request) -> Response:
        body = json.dumps(self.payload(req)).encode()
        http = urllib.request.Request(
            self.URL, data=body, method="POST",
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json", "X-Title": "pasteup"},
        )
        try:
            with self._open(http, timeout=180) as resp:
                raw = json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:300]
            raise CopyError(f"OpenRouter returned HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise CopyError(f"couldn't reach OpenRouter: {exc.reason}") from exc
        if "error" in raw:
            raise CopyError(f"OpenRouter error: {raw['error']}")
        choice = (raw.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        text = msg.get("content") or ""
        if isinstance(text, list):
            text = "".join(part.get("text", "") for part in text if isinstance(part, dict))
        u = raw.get("usage") or {}
        usage = {"input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens")}
        return Response(text, raw.get("model", self.model), usage, choice.get("finish_reason", ""), u.get("cost"))
