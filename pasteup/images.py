"""Finding and loading the input photos."""

from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image, ImageOps

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


class InputError(Exception):
    """Something about the inputs a person can fix: a path, a file, a setting."""


def list_images(folder: Path) -> list[Path]:
    """Image files directly inside `folder`, sorted by name. Subfolders are ignored."""
    folder = Path(folder)
    if not folder.is_dir():
        raise InputError(f"{folder} is not a folder of images")
    paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not paths:
        raise InputError(f"no .jpg, .png or .webp files in {folder}")
    return paths


def image_id(path: Path) -> str:
    """The id the copy model and the manifest use for a photo: its file stem."""
    return Path(path).stem


def open_image(path: Path) -> Image.Image:
    """Open with EXIF orientation applied, so pixels match what a person sees."""
    try:
        im = Image.open(path)
        im.load()
    except (OSError, ValueError) as exc:
        raise InputError(f"cannot read {path}: {exc}") from exc
    return ImageOps.exif_transpose(im)


def file_digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
