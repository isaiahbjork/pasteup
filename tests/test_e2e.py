"""End to end: a sample deck from its photos, cached masks and recorded Claude run, with no key."""

import json
import re

from PIL import Image

from conftest import ROOT
from pasteup.cli import main
from pasteup.deck import make
from pasteup.writer import Replay


def test_sample_deck_replays_from_its_recording(tmp_path):
    s = ROOT / "samples" / "glass-spf"
    m = make(s / "images", s / "brief.toml", tmp_path, Replay(s / "recording.json"), use_vision=False, log=lambda *_: None)
    names = [e["file"] for e in m["slides"]]
    assert names == ["01-cover.png", "02-feature.png", "03-steps.png", "04-band.png", "05-note.png", "06-close.png"]
    for n in names:
        assert Image.open(tmp_path / n).size == (1080, 1920)
        assert (tmp_path / "debug" / n).exists()
    assert m["copy"]["provider"] == "replay" and m["copy"]["model"] == "claude-sonnet-5-5"
    assert m["cover"]["report"]["feasible"] is True
    assert 3 <= len(m["hashtags"]) <= 6 and m["caption"]
    assert json.loads((tmp_path / "manifest.json").read_text())["slides"][0]["alt"]

    again = make(s / "images", s / "brief.toml", tmp_path / "again", Replay(s / "recording.json"), with_debug=False, use_vision=False, log=lambda *_: None)
    assert again["cover"]["placements"] == m["cover"]["placements"]


def test_recordings_hold_no_credentials():
    for rec in (ROOT / "samples").glob("*/recording.json"):
        text = rec.read_text()
        assert not re.search(r"sk-ant|x-api-key|authorization|bearer", text, re.I), rec


def test_analyze_command(capsys):
    assert main(["analyze", str(ROOT / "samples" / "glass-night" / "images"), "--no-vision"]) == 0
    out = capsys.readouterr().out
    assert "silk-pyjamas-bed" in out and "bottom, right" in out
    assert "no: cut by the top of its frame" in out  # balm-emulsify-closeup can't go on the cover


def test_errors_are_one_readable_line(capsys, tmp_path):
    assert main(["make", str(tmp_path), "--brief", str(tmp_path / "missing.toml"), "--out", str(tmp_path / "o")]) == 2
    assert "pasteup:" in capsys.readouterr().err
