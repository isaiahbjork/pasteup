"""docs/slides.gif: the three sample decks flipping, side by side.

    python scripts/gif.py SITE_DIR   (a built site: SITE_DIR/decks/<name>/0N-*.png)
Needs ffmpeg on PATH.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DECKS = [("glass-spf", "editorial"), ("glass-breakouts", "scrapbook"), ("glass-night", "noir")]
PW, PH, GAP, M, LABEL = 280, 498, 34, 40, 46
HOLD, SWIPE, FPS = 13, 4, 10


def rounded(im: Image.Image, r: int) -> Image.Image:
    mask = Image.new("L", im.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, im.width - 1, im.height - 1), radius=r, fill=255)
    out = im.convert("RGBA")
    out.putalpha(mask)
    return out


def ease(t: float) -> float:
    return 1 - (1 - t) ** 3


def main(site: Path) -> None:
    slides = []
    for name, _ in DECKS:
        files = sorted((site / "decks" / name).glob("0*.png"))
        slides.append([Image.open(f).convert("RGB").resize((PW, PH), Image.LANCZOS) for f in files])
    n = len(slides[0])
    W = M * 2 + PW * 3 + GAP * 2
    H = M + PH + LABEL
    f = ImageFont.truetype(str(ROOT / "pasteup" / "fonts" / "JetBrainsMono.ttf"), 15)
    frames = []
    for k in range(n):
        for step in range(HOLD + SWIPE):
            im = Image.new("RGB", (W, H), (17, 17, 17))
            d = ImageDraw.Draw(im)
            for j, deck in enumerate(slides):
                x0 = M + j * (PW + GAP)
                panel = Image.new("RGB", (PW, PH))
                if step < HOLD:
                    panel.paste(deck[k], (0, 0))
                else:
                    t = ease((step - HOLD + 1) / SWIPE)
                    off = round(t * PW)
                    panel.paste(deck[k], (-off, 0))
                    panel.paste(deck[(k + 1) % n], (PW - off, 0))
                im.paste(rounded(panel, 16), (x0, M // 2), rounded(panel, 16))
                label = f"{DECKS[j][1]}  {k + 1 if step < HOLD else (k + 1) % n + 1}/{n}"
                tw = d.textlength(label, font=f)
                d.text((x0 + (PW - tw) / 2, M // 2 + PH + 14), label, font=f, fill=(150, 150, 150))
            frames.append(im)
    with tempfile.TemporaryDirectory() as tmp:
        for i, fr in enumerate(frames):
            fr.save(f"{tmp}/f{i:03d}.png")
        out = ROOT / "docs" / "slides.gif"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{tmp}/f%03d.png",
             "-vf", "split[a][b];[a]palettegen=max_colors=200:stats_mode=diff[p];[b][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle",
             str(out)],
            check=True,
        )
    print(out, round(out.stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
