"""pasteup make | analyze | presets"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .collage import InfeasibleLayout
from .config import load_preset, preset_names
from .images import InputError
from .writer import Anthropic, CopyError, OpenRouter, Recorder, Replay, TestModel


def _load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def cmd_make(a: argparse.Namespace) -> int:
    from .deck import load_photos, make

    brief = Path(a.brief)
    recording = Path(a.recording) if a.recording else brief.with_name("recording.json")
    if a.copy == "replay":
        provider = Replay(recording)
    elif a.copy == "test":
        provider = TestModel(load_photos(Path(a.images), not a.no_vision).features)
    elif a.copy == "anthropic":
        provider = Anthropic(model=a.model or "claude-sonnet-5-5")
    else:
        provider = OpenRouter(model=a.model)
    if a.record:
        provider = Recorder(provider, Path(a.record))

    manifest = make(Path(a.images), brief, Path(a.out), provider, preset_name=a.preset, seed=a.seed, with_debug=not a.no_debug, use_vision=not a.no_vision)
    if a.record:
        provider.save({"model": manifest["copy"]["model"], "brief": brief.name, "preset": manifest["preset"]})
        c = manifest["copy"]
        cost = f"${c['cost_usd']:.4f}" if c["cost_usd"] is not None else "cost unknown (no price for the model that answered)"
        print(f"recorded {c['requests']} request(s) to {a.record}: {c['input_tokens']} in / {c['output_tokens']} out tokens, {cost}")
    print(f"wrote {len(manifest['slides'])} slides, manifest.json and sheet.jpg to {a.out} in {manifest['seconds']}s")
    return 0


def cmd_analyze(a: argparse.Namespace) -> int:
    from .collage import eligible
    from .deck import load_photos

    ph = load_photos(Path(a.images), not a.no_vision)
    idw = max(len("photo"), *(len(p) for p in ph.features)) + 2
    cw = max(len("cuts"), *(len(f.cut_label()) for f in ph.features.values())) + 2
    print(f"{'photo':<{idw}}{'mask':<8}{'cuts':<{cw}}{'focal':<10}{'aspect':>7}  cover")
    for pid, f in ph.features.items():
        ok, why = eligible(ph.items[pid])
        print(f"{pid:<{idw}}{f.method:<8}{f.cut_label():<{cw}}{f.focal_source:<10}{f.aspect:7.2f}  {'yes' if ok else 'no: ' + why}")
    return 0


def cmd_presets(a: argparse.Namespace) -> int:
    for n in preset_names():
        p = load_preset(n)
        print(f"{n:<11} {p.description}")
    return 0


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    ap = argparse.ArgumentParser(prog="pasteup", description="Editorial TikTok slideshows from a folder of photos.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("make", help="make a slideshow: PNGs, debug views and manifest.json")
    m.add_argument("images", help="folder of photos (masks are cached in its masks/ subfolder)")
    m.add_argument("--brief", required=True, help="brief .toml: brand, topic, voice, ...")
    m.add_argument("--out", required=True, help="output folder")
    m.add_argument("--preset", help=f"look: {', '.join(preset_names())}, or a path to a .toml (default: the brief's)")
    m.add_argument("--copy", choices=["replay", "test", "anthropic", "openrouter"], default="replay",
                   help="replay a recorded run (default), the offline test model, or a live model")
    m.add_argument("--recording", help="recording to replay (default: recording.json next to the brief)")
    m.add_argument("--record", help="save this run's model exchanges to a recording")
    m.add_argument("--model", help="model id (anthropic: claude-sonnet-5-5 by default; openrouter: required)")
    m.add_argument("--seed", type=int, help="layout seed (default: the brief's)")
    m.add_argument("--no-debug", action="store_true", help="skip the debug views")
    m.add_argument("--no-vision", action="store_true", help="don't use Apple Vision for new cutouts")
    m.set_defaults(fn=cmd_make)

    an = sub.add_parser("analyze", help="what pasteup sees in each photo: cutout, cuts, focal point")
    an.add_argument("images")
    an.add_argument("--no-vision", action="store_true")
    an.set_defaults(fn=cmd_analyze)

    pr = sub.add_parser("presets", help="list the built-in looks")
    pr.set_defaults(fn=cmd_presets)

    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except (InputError, CopyError, InfeasibleLayout) as exc:
        print(f"pasteup: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
