"""Apple Vision subject lifting through a small Swift helper, compiled on first use."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

SOURCE = Path(__file__).with_name("vision.swift")


def _binary() -> Path:
    tag = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:12]
    cache = Path(os.environ.get("PASTEUP_CACHE", Path.home() / ".cache" / "pasteup"))
    return cache / "bin" / f"pasteup-vision-{tag}"


def available() -> bool:
    if os.environ.get("PASTEUP_NO_VISION"):
        return False
    if platform.system() != "Darwin":
        return False
    return _binary().exists() or shutil.which("swiftc") is not None


def _compile() -> Path:
    out = _binary()
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    subprocess.run(["swiftc", "-O", "-o", str(tmp), str(SOURCE)], check=True, capture_output=True)
    tmp.replace(out)
    return out


def _run(path: Path) -> tuple[Image.Image | None, list[dict]] | None:
    """(mask or None when there's no subject, faces), or None when the helper can't run here."""
    try:
        binary = _compile()
    except (subprocess.CalledProcessError, OSError) as exc:
        detail = getattr(exc, "stderr", b"") or b""
        print(f"pasteup: couldn't build the Vision helper ({detail.decode(errors='replace').strip()[:200] or exc}); "
              "using the fallback cutout", file=sys.stderr)
        return None
    with tempfile.TemporaryDirectory(prefix="pasteup-") as tmp:
        mask, faces = Path(tmp) / "mask.png", Path(tmp) / "faces.json"
        try:
            proc = subprocess.run(
                [str(binary), str(path), str(mask), str(faces)], capture_output=True, text=True, timeout=120
            )
        except subprocess.TimeoutExpired:
            print(f"pasteup: Vision took over 2 minutes on {path}; using the fallback cutout", file=sys.stderr)
            return None
        if proc.returncode not in (0, 3):
            raise RuntimeError(f"Vision failed on {path}: {proc.stderr.strip()}")
        face_list = json.loads(faces.read_text())["faces"] if faces.exists() else []
        faces_rounded = [{k: round(v, 4) for k, v in f.items()} for f in face_list]
        m = Image.open(mask).convert("L") if proc.returncode == 0 and mask.exists() else None
        if m is not None:
            m.load()
        return m, faces_rounded


def lift(path: Path, size: tuple[int, int]) -> tuple[np.ndarray, list[dict]] | None:
    """(full-frame alpha, faces) or None when Vision finds no subject or can't run here."""
    out = _run(path)
    if out is None or out[0] is None:
        return None
    m, faces = out
    if m.size != size:
        m = m.resize(size, Image.BILINEAR)
    return np.asarray(m).copy(), faces


def faces(path: Path) -> list[dict] | None:
    """Face boxes only, for a photo that brings its own transparency; None when Vision can't run."""
    out = _run(path)
    return None if out is None else out[1]
