"""Compose docs/og.png (1200x630 link card) from three rendered covers and the signature.

    python scripts/og.py SITE_DIR SIGNATURE_PNG   (a built site: SITE_DIR/decks/<name>/01-cover.png)
"""

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FONT = ROOT / "pasteup" / "fonts" / "Inter.ttf"


def font(size, weight):
    f = ImageFont.truetype(str(FONT), size)
    f.set_variation_by_axes([min(32, max(14, size)), weight])
    return f


def main(decks: Path, signature: Path) -> None:
    W, H = 1200, 630
    im = Image.new("RGBA", (W, H), (17, 17, 17, 255))
    covers = [decks / "decks" / n / "01-cover.png" for n in ("glass-spf", "glass-breakouts", "glass-night")]
    ch = 560
    cw = round(ch * 1080 / 1920)
    spots = [(560, 44, -6), (760, 30, 0), (958, 50, 6)]
    for path, (x, y, ang) in zip(covers, spots):
        c = Image.open(path).convert("RGBA").resize((cw, ch), Image.LANCZOS)
        mask = Image.new("L", c.size, 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, cw, ch), radius=18, fill=255)
        c.putalpha(mask)
        c = c.rotate(ang, expand=True, resample=Image.BICUBIC)
        sh = Image.new("RGBA", (c.width + 80, c.height + 80), (0, 0, 0, 0))
        sh.putalpha(Image.new("L", sh.size, 0))
        a = Image.new("L", sh.size, 0)
        a.paste(c.getchannel("A"), (40, 52))
        sh.putalpha(a.filter(ImageFilter.GaussianBlur(18)).point(lambda v: int(v * 0.6)))
        im.alpha_composite(sh, (x - 40 - cw // 2 + 40, y - 40))
        im.alpha_composite(c, (x - cw // 2 + 40, y))
    d = ImageDraw.Draw(im)
    d.text((56, 70), "PASTEUP", font=font(16, 500), fill=(237, 237, 237, 140))
    title = ["Editorial TikTok", "slideshows from a", "folder of photos."]
    y = 104
    for line in title:
        d.text((54, y), line, font=font(50, 600), fill=(237, 237, 237, 255))
        y += 58
    body = ["A constraint solver lays out the", "collage from the photos; Claude", "writes the copy and the layout", "checks it fits."]
    y += 22
    for line in body:
        d.text((56, y), line, font=font(21, 400), fill=(237, 237, 237, 165))
        y += 30
    sig = Image.open(signature).convert("RGBA")
    sig = sig.resize((round(sig.width * 56 / sig.height), 56), Image.LANCZOS)
    im.alpha_composite(sig, (54, H - 56 - 50))
    d.rectangle((56, H - 132, 96, H - 129), fill=(236, 92, 19, 255))
    im.convert("RGB").save(ROOT / "docs" / "og.png", optimize=True)
    print("docs/og.png")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
