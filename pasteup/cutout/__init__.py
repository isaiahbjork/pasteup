"""Subject cutouts: a full-frame alpha mask for every photo.

Order of preference, per photo:

1. ``alpha``:  the file already has transparency (a PNG cut out elsewhere).
2. ``cached``: a mask saved earlier in ``<images>/masks/`` (samples ship these).
3. ``vision``: Apple Vision's subject lifting, on macOS 14+ with the Swift toolchain.
4. ``keyed``:  a numpy fallback that keys out a plain studio background.
5. ``card``:   no usable subject; the whole photo is used as a rectangular print.

The mask is always the size of the full frame, never cropped to the subject,
because the layout needs to know where the subject runs into the frame edge.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from ..images import file_digest, image_id, open_image
from . import keyed, vision

METHODS = ("alpha", "cached", "vision", "keyed", "card")


@dataclass
class Cutout:
    id: str
    path: Path
    rgb: Image.Image
    alpha: np.ndarray  # uint8, full frame
    method: str  # how the mask was made: alpha, vision, keyed or card
    faces: list[dict] = field(default_factory=list)  # normalised, top-left origin

    @property
    def size(self) -> tuple[int, int]:
        return self.rgb.size

    def rgba(self) -> Image.Image:
        im = self.rgb.convert("RGBA")
        im.putalpha(Image.fromarray(self.alpha, "L"))
        return im


def mask_dir(images_dir: Path) -> Path:
    return Path(images_dir) / "masks"


def _real_alpha(im: Image.Image) -> np.ndarray | None:
    if im.mode not in ("RGBA", "LA") and "transparency" not in im.info:
        return None
    a = np.asarray(im.convert("RGBA"))[:, :, 3]
    if (a < 250).mean() < 0.01:
        return None
    return a


def load(path: Path, masks: Path, *, use_vision: bool = True) -> Cutout:
    """Return the cutout for one photo, making and caching the mask if needed."""
    path = Path(path)
    im = open_image(path)
    rgb = im.convert("RGB")
    pid = image_id(path)

    mask_png, meta_json = masks / f"{pid}.png", masks / f"{pid}.json"
    digest = file_digest(path)

    a = _real_alpha(im)
    if a is not None:
        return Cutout(pid, path, rgb, a, "alpha", _faces_only(path, meta_json, digest, use_vision))
    if mask_png.exists() and meta_json.exists():
        meta = json.loads(meta_json.read_text())
        if meta.get("source_sha256") == digest:
            m = Image.open(mask_png).convert("L")
            if m.size != rgb.size:
                m = m.resize(rgb.size, Image.BILINEAR)
            return Cutout(pid, path, rgb, np.asarray(m), meta["method"], meta.get("faces", []))

    method, alpha, faces = None, None, []
    if use_vision and vision.available():
        result = vision.lift(path, rgb.size)
        if result is not None:
            alpha, faces = result
            method = "vision"
    if alpha is None:
        alpha = keyed.key_background(np.asarray(rgb))
        method = "keyed" if alpha is not None else "card"
        if alpha is None:
            alpha = np.full((rgb.height, rgb.width), 255, np.uint8)

    masks.mkdir(parents=True, exist_ok=True)
    Image.fromarray(alpha, "L").save(mask_png, optimize=True)
    meta_json.write_text(
        json.dumps({"method": method, "faces": faces, "source_sha256": digest}, indent=1) + "\n"
    )
    return Cutout(pid, path, rgb, alpha, method, faces)


def _faces_only(path: Path, meta_json: Path, digest: str, use_vision: bool) -> list[dict]:
    """A photo with its own alpha still needs its faces (they set the focal region);
    they're cached beside the masks like any other result."""
    if meta_json.exists():
        meta = json.loads(meta_json.read_text())
        if meta.get("source_sha256") == digest:
            return meta.get("faces", [])
    if not (use_vision and vision.available()):
        return []
    found = vision.faces(path)
    if found is None:
        return []
    meta_json.parent.mkdir(parents=True, exist_ok=True)
    meta_json.write_text(json.dumps({"method": "alpha", "faces": found, "source_sha256": digest}, indent=1) + "\n")
    return found


def as_card(cut: Cutout) -> Cutout:
    """The same photo used whole, as a rectangular print."""
    full = np.full_like(cut.alpha, 255)
    return Cutout(cut.id, cut.path, cut.rgb, full, "card", cut.faces)
