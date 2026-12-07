import io
import json
from dataclasses import replace
from pathlib import Path

import pytest

from pasteup.analyze import analyze
from pasteup.config import Brief
from pasteup.plan import schema, validate
from pasteup.writer import OpenRouter, Recorder, Replay, ReplayMismatch, TestModel, write
from pasteup.writer.providers import CopyError, parse_json

SLIDES = ["cover", "feature", "steps", "band", "note", "close"]


@pytest.fixture
def photos(tmp_path, cutout_factory):
    out, feats = [], {}
    face = [{"x": 0.35, "y": 0.2, "w": 0.3, "h": 0.2, "confidence": 0.9}]
    for cid, kw in [("person", {"faces": face}), ("jar", {}), ("tube", {"shape": "rect"})]:
        c = cutout_factory(cid, **kw)
        p = tmp_path / f"{cid}.png"
        c.rgba().save(p)
        out.append((cid, str(p)))
        feats[cid] = analyze(c)
    return out, feats


BRIEF = Brief(brand="Dew Theory", topic="A three-step barrier routine")


def good_answer(ids):
    s = {
        "cover": {"kicker": "a quick one", "headline": "tight, flaky skin?", "dek": "three steps for a calmer barrier by morning"},
        "feature": {"image": ids[0], "headline": "heating season is hard on skin", "body": " ".join(["word"] * 40)},
        "steps": {"headline": "the three steps", "steps": [{"image": ids[1], "label": "cleanse", "note": "a gentle wash that leaves skin soft"}] * 3},
        "band": {"image": ids[0], "headline": "mornings are simpler than nights", "points": ["do the three steps first", "finish with SPF", "then get on with your day"]},
        "note": {"headline": "cleanse, serum, cream, repeat every day", "sub": "that's the whole thing", "label": "tl;dr", "lines": ["three products in that order every night", "SPF in the morning and nothing else"], "image": ids[1]},
        "close": {"image": ids[1], "headline": "keep it short", "line": "start with the three steps tonight and see how it feels", "cta": "linked in bio"},
    }
    return {
        "images": [{"id": i, "subject": "a thing", "kind": "product", "alt": "a thing on a table"} for i in ids],
        "hero": ids[0], "slides": s, "caption": "a short caption", "hashtags": ["skincare", "routine", "dryskin"],
    }


def test_schema_lists_the_photo_ids_and_slides():
    sc = schema(SLIDES, ["a", "b"])
    assert sc["properties"]["hero"]["enum"] == ["a", "b"]
    assert list(sc["properties"]["slides"]["properties"]) == SLIDES
    assert sc["properties"]["slides"]["properties"]["feature"]["properties"]["image"]["enum"] == ["a", "b"]


def test_validate_accepts_a_good_answer():
    copy, errors = validate(good_answer(["a", "b"]), SLIDES, ["a", "b"])
    assert errors == [] and copy.hero == "a"


@pytest.mark.parametrize(
    "path, value, message",
    [
        (("feature", "image"), "nope", "is not one of the photo ids"),
        (("cover", "dek"), "with the gear you own.the", "glued on after the last full stop"),
        (("feature", "body"), "no new gear required.PLACEHOLDER", "placeholder"),
        (("cover", "headline"), "calm and simple}", "stray"),
    ],
)
def test_validate_names_what_is_wrong(path, value, message):
    data = good_answer(["a", "b"])
    data["slides"][path[0]][path[1]] = value
    copy, errors = validate(data, SLIDES, ["a", "b"])
    assert copy is None
    assert any(f"slides.{path[0]}.{path[1]}" in e and message in e for e in errors), errors


def test_abbreviations_are_not_glued_text():
    data = good_answer(["a", "b"])
    data["slides"]["cover"]["dek"] = "the slump that hits around 4 p.m."
    assert validate(data, SLIDES, ["a", "b"])[1] == []


def test_band_needs_a_photo_with_its_own_background():
    ids = ["cutout", "scene"]
    sc = schema(SLIDES, ids, full_ids=["scene"])
    assert sc["properties"]["slides"]["properties"]["band"]["properties"]["image"]["enum"] == ["scene"]
    assert sc["properties"]["slides"]["properties"]["feature"]["properties"]["image"]["enum"] == ids
    data = good_answer(ids)  # puts the cut-out on the band
    copy, errors = validate(data, SLIDES, ids, full_ids=["scene"])
    assert copy is None and any("slides.band.image" in e and "no background of its own" in e for e in errors), errors


def test_repeats_back_to_back_and_the_hero_are_flagged_but_a_later_return_is_not():
    ids = [f"p{i}" for i in range(8)]
    data = good_answer(ids)
    s = data["slides"]
    s["feature"]["image"], s["band"]["image"] = "p1", "p2"
    s["steps"]["steps"] = [{"image": f"p{i}", "label": "step", "note": "a short note on the step"} for i in (3, 4, 5)]
    s["note"]["image"], s["close"]["image"] = "p6", "p3"  # p3 comes back three slides later: fine
    assert validate(data, SLIDES, ids)[1] == []
    s["note"]["image"] = "p2"  # right after the band
    s["close"]["image"] = "p0"  # the cover's hero
    errors = validate(data, SLIDES, ids)[1]
    assert any("slides.note.image" in e and "just before" in e for e in errors), errors
    assert any("slides.close.image" in e and "cover's hero" in e for e in errors), errors


def test_the_brief_is_checked_must_mention_and_avoid():
    data = good_answer(["a", "b"])
    copy, errors = validate(data, SLIDES, ["a", "b"], must=["a scale", "SPF"], avoid=["three steps"])
    assert copy is None
    assert any("'a scale'" in e and "'scale' is missing" in e for e in errors), errors
    assert not any("'SPF'" in e for e in errors)  # "SPF in the morning" is in the note
    assert any(e.startswith("slides.cover: uses 'three steps'") for e in errors), errors


def test_the_hero_is_chosen_only_from_photos_that_can_carry_the_cover():
    sc = schema(SLIDES, ["a", "b", "c"], hero_ids=["b", "c"])
    assert sc["properties"]["hero"]["enum"] == ["b", "c"]
    copy, errors = validate(good_answer(["a", "b", "c"]), SLIDES, ["a", "b", "c"], hero_ids=["b", "c"])
    assert copy is None and any(e.startswith("hero: 'a' can't carry the cover") for e in errors), errors


def test_too_few_cover_photos_stops_before_any_model_call(tmp_path, cutout_factory):
    from pasteup.deck import make
    from pasteup.images import InputError

    for i in range(2):
        cutout_factory(f"p{i}").rgba().save(tmp_path / f"p{i}.png")
    (tmp_path / "brief.toml").write_text('brand = "B"\ntopic = "t"\n')

    class Never:
        name = "never"

        def complete(self, req):
            raise AssertionError("the model was called")

    with pytest.raises(InputError, match="needs 3 photos"):
        make(tmp_path, tmp_path / "brief.toml", tmp_path / "out", Never(), use_vision=False, log=lambda *_: None)


class Capture:
    """Wraps a provider and keeps the requests it was sent."""

    def __init__(self, inner):
        self.inner, self.name, self.requests = inner, inner.name, []

    def complete(self, req):
        self.requests.append(req)
        return self.inner.complete(req)


def test_text_that_does_not_fit_goes_back_once_with_the_reason(photos):
    ph, feats = photos
    model = Capture(TestModel(feats))
    verdicts = iter([["slides.feature.body: 6 words didn't fit around the photo at 33px"], []])
    copy, responses = write(BRIEF, SLIDES, ph, model, lambda c: next(verdicts))
    assert len(responses) == 2 and copy.source["repaired"] is True
    repair = model.requests[1].history[-1]["content"]
    assert "slides.feature.body: 6 words didn't fit" in repair


def test_an_answer_far_over_the_word_limits_is_sent_back(photos):
    ph, feats = photos
    model = TestModel(feats, overflow_first=("feature.body",))
    copy, _ = write(BRIEF, SLIDES, ph, model, lambda c: [])
    assert model.calls == 2
    assert len(copy.slides["feature"]["body"].split()) < 60


def test_still_not_fitting_after_one_repair_is_an_error(photos):
    ph, feats = photos
    with pytest.raises(CopyError, match="still doesn't fit"):
        write(BRIEF, SLIDES, ph, TestModel(feats), lambda c: ["slides.cover.headline: too long"])


def test_replay_reproduces_a_recording_and_says_what_changed(photos, tmp_path):
    ph, feats = photos
    rec = Recorder(TestModel(feats), tmp_path / "rec.json")
    first, _ = write(BRIEF, SLIDES, ph, rec, lambda c: [])
    rec.save({"model": "test-model"})
    again, _ = write(BRIEF, SLIDES, ph, Replay(tmp_path / "rec.json"), lambda c: [])
    assert again.slides == first.slides
    with pytest.raises(ReplayMismatch, match="the brief or the slide list changed"):
        write(replace(BRIEF, topic="something else"), SLIDES, ph, Replay(tmp_path / "rec.json"), lambda c: [])


def test_openrouter_request_and_response(photos, monkeypatch):
    ph, _ = photos
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    sent = {}

    class FakeResponse(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def opener(req, timeout):
        sent["body"] = json.loads(req.data)
        sent["auth"] = req.headers["Authorization"]
        body = {
            "model": "anthropic/claude-sonnet-5.5",
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(good_answer([p for p, _ in ph]))}}],
            "usage": {"prompt_tokens": 1200, "completion_tokens": 900, "cost": 0.0123},
        }
        return FakeResponse(json.dumps(body).encode())

    model = OpenRouter("anthropic/claude-sonnet-5.5", opener=opener)
    copy, responses = write(BRIEF, SLIDES, ph, model, lambda c: [])
    assert sent["auth"] == "Bearer test-key"
    assert sent["body"]["response_format"]["type"] == "json_schema"
    images = [p for p in sent["body"]["messages"][1]["content"] if p["type"] == "image_url"]
    assert len(images) == 3 and images[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert copy.source["cost_usd"] == 0.0123


def test_anthropic_adapter_sends_the_schema_and_handles_refusal(photos, monkeypatch):
    pytest.importorskip("anthropic")
    from types import SimpleNamespace

    from pasteup.writer import Anthropic

    ph, _ = photos
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    calls = []

    def create(**kw):
        calls.append(kw)
        text = json.dumps(good_answer([p for p, _ in ph]))
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)], model="claude-sonnet-5-5", stop_reason=kw.get("_stop", "end_turn"),
            usage=SimpleNamespace(input_tokens=8000, output_tokens=1600),
        )

    model = Anthropic()
    model.client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    copy, responses = write(BRIEF, SLIDES, ph, model, lambda c: [])
    kw = calls[0]
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert sum(1 for c in kw["messages"][0]["content"] if c["type"] == "image") == 3
    assert responses[0].cost_usd == pytest.approx((8000 * 2 + 1600 * 10) / 1e6)

    def refuse(**kw):
        return SimpleNamespace(content=[], model="claude-sonnet-5-5", stop_reason="refusal", usage=SimpleNamespace(input_tokens=1, output_tokens=0))

    model.client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=refuse)))
    with pytest.raises(CopyError, match="declined"):
        write(BRIEF, SLIDES, ph, model, lambda c: [])


def test_parse_json_tolerates_fences_but_not_garbage():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(CopyError):
        parse_json("no json here")
