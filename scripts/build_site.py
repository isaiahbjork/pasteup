"""Build the GitHub Pages gallery: render each sample deck from its recording, then write index.html.

    python scripts/build_site.py _site

Every slide on the site is made by `pasteup make` during the build, from the
sample photos, their cached masks and the recorded Claude run. No API key.
"""

from __future__ import annotations

import html
import json
import shutil
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pasteup.config import load_preset  # noqa: E402
from pasteup.deck import make  # noqa: E402
from pasteup.writer import Replay  # noqa: E402

SITE_URL = "https://isaiahbjork.github.io/pasteup/"
REPO = "https://github.com/isaiahbjork/pasteup"
SAMPLES = {  # sample folder: short title for the gallery
    "glass-spf": "The step you skip",
    "glass-breakouts": "Chin breakouts run late",
    "glass-night": "Phone down first",
}
TITLE = "pasteup: editorial TikTok slideshows from a folder of photos"
DESCRIPTION = (
    "Three Glass skincare slideshows made by pasteup. The cover collage is solved from the photos themselves, "
    "the copy was written by Claude and checked against the layout."
)
NOTES = {
    "glass-night": "In the first answer the cover line ran on into a repeated, unspaced loop (24 words for a 6 to 14 word line), the feature body ended in a stray “{}”, and the call to action ran to 11 words. All three went back in one repair turn; the second answer is the one on the slides.",
}

esc = html.escape


def jpeg(src: Path, dst: Path, width: int) -> None:
    im = Image.open(src).convert("RGB")
    im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    im.save(dst, "JPEG", quality=84, optimize=True, progressive=True)


def render(out: Path) -> list[dict]:
    decks = []
    for name, title in SAMPLES.items():
        s = ROOT / "samples" / name
        d = out / "decks" / name
        m = make(s / "images", s / "brief.toml", d, Replay(s / "recording.json"), use_vision=False, log=lambda *_: None)
        (d / "web").mkdir(exist_ok=True)
        for e in m["slides"]:
            stem = Path(e["file"]).stem
            jpeg(d / e["file"], d / "web" / f"{stem}.jpg", 720)
            jpeg(d / "debug" / e["file"], d / "web" / f"{stem}-debug.jpg", 1093)
        rec = json.loads((s / "recording.json").read_text())
        decks.append({"name": name, "title": title, "manifest": m, "recording": rec, "preset": load_preset(m["preset"])})
        print(f"{name}: {len(m['slides'])} slides, {m['seconds']}s")
    return decks


def deck_html(dk: dict, i: int) -> str:
    m, rec, preset = dk["manifest"], dk["recording"], dk["preset"]
    name = dk["name"]
    t = rec["totals"]
    slides = m["slides"]
    imgs = "".join(
        f'<img src="decks/{name}/web/{Path(e["file"]).stem}.jpg" data-debug="decks/{name}/web/{Path(e["file"]).stem}-debug.jpg" '
        f'alt="{esc(e["alt"])}" loading="{"eager" if i == 0 and n == 0 else "lazy"}"{" class=on" if n == 0 else ""}>'
        for n, e in enumerate(slides)
    )
    thumbs = "".join(
        f'<button aria-label="Slide {e["index"]}: {esc(e["kind"])}"{" class=on" if n == 0 else ""}>'
        f'<img src="decks/{name}/web/{Path(e["file"]).stem}.jpg" alt="" loading="lazy"></button>'
        for n, e in enumerate(slides)
    )
    cover = m["cover"]
    stack = "".join(
        f"<li><span>{esc(p['id'])}</span><span class=mono>{p['height']:.0f}px &middot; {p['angle']:+.0f}&deg;</span></li>"
        for p in cover["placements"]
    )
    rep = cover["report"]
    cuts_total = sum(it["cut_points"] for it in rep["items"])
    cuts_show = sum(it["cuts_showing"] for it in rep["items"])
    tags = " ".join(f"#{esc(h)}" for h in m["hashtags"])
    cut_text = f"{cuts_total - cuts_show} of {cuts_total} cut-edge points hidden" if cuts_total else "no photo in this group was cut by its frame"
    note = f'<p class="note">{esc(NOTES[name])}</p>' if name in NOTES else ""
    return f"""
<section class="deck" id="{name}">
  <div class="viewer" data-deck="{name}">
    <div class="frame"><div class="stage">{imgs}</div>
      <button class="nav prev" aria-label="Previous slide">&larr;</button><button class="nav next" aria-label="Next slide">&rarr;</button>
      <div class="count mono"><span class="n">1</span> / {len(slides)}</div>
    </div>
    <div class="thumbs">{thumbs}</div>
  </div>
  <div class="meta">
    <div class="eyebrow mono">{esc(m["brand"])} &middot; {esc(preset.name)} preset</div>
    <h2>{esc(dk["title"])}</h2>
    <p class="topic">{esc(m["topic"])}</p>
    <p class="muted">{esc(preset.description)}</p>
    <label class="toggle"><input type="checkbox" class="dbg"> <span>Debug view: constraints, cut edges, focal regions, the solver's report</span></label>
    <dl>
      <dt>Caption</dt><dd>{esc(m["caption"])}<br><span class="tags">{tags}</span></dd>
      <dt>Copy</dt><dd>Written by <span class="mono">{esc(rec["model"])}</span> on {esc(rec["recorded_at"][:10])}: {t["requests"]} request{"s" if t["requests"] > 1 else ""}, {t["input_tokens"]:,} input and {t["output_tokens"]:,} output tokens, ${t["cost_usd"]:.3f}. Replayed here from <a href="{REPO}/blob/main/samples/{name}/recording.json">recording.json</a>.</dd>
      <dt>Cover collage</dt><dd>{"All hard constraints met" if rep["feasible"] else "Not every constraint met"}: {cut_text}, type clear, faces and focal regions visible. Back to front:<ol class="stack">{stack}</ol></dd>
    </dl>
    {note}
    <p class="files"><a href="decks/{name}/manifest.json">manifest.json</a> &middot; <a href="decks/{name}/{slides[0]["file"]}">full-size PNGs</a> &middot; <a href="{REPO}/tree/main/samples/{name}">photos and brief</a></p>
  </div>
</section>"""


def page(decks: list[dict], signature_svg: str) -> str:
    total = sum(d["recording"]["totals"]["cost_usd"] for d in decks)
    body = "".join(deck_html(d, i) for i, d in enumerate(decks))
    nav = " ".join(f'<a href="#{d["name"]}">{esc(d["title"])}</a>' for d in decks)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(TITLE)}</title>
<meta name="description" content="{esc(DESCRIPTION)}">
<meta property="og:type" content="website"><meta property="og:site_name" content="pasteup">
<meta property="og:title" content="{esc(TITLE)}"><meta property="og:description" content="{esc(DESCRIPTION)}">
<meta property="og:url" content="{SITE_URL}"><meta property="og:image" content="{SITE_URL}og.png">
<meta property="og:image:width" content="1200"><meta property="og:image:height" content="630">
<meta property="og:image:alt" content="Three Glass skincare slideshow covers made by pasteup, in the editorial, scrapbook and noir presets. Signed Isaiah Bjorklund.">
<meta name="twitter:card" content="summary_large_image"><meta name="twitter:title" content="{esc(TITLE)}">
<meta name="twitter:description" content="{esc(DESCRIPTION)}"><meta name="twitter:image" content="{SITE_URL}og.png">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='7' fill='%23111'/%3E%3Crect x='8' y='6' width='12' height='20' rx='2' fill='%23ec5c13' transform='rotate(-8 14 16)'/%3E%3Crect x='13' y='8' width='12' height='18' rx='2' fill='%23ededed' transform='rotate(6 19 17)'/%3E%3C/svg%3E">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600&family=Geist+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>{CSS}</style></head>
<body>
<header>
  <div>
    <div class="brand mono">pasteup</div>
    <h1>Editorial TikTok slideshows from a folder of photos.</h1>
    <p class="lede">The cover collage is laid out by a constraint solver from the photos themselves: where each subject was cropped by its frame, where its face is, how heavy it reads. The copy is written by Claude and checked against the layout before anything is drawn. The photos are Glass's own (a skincare app): cut-outs from its posted TikTok slideshows, its app screens, product renders and video stills. These three decks were rendered from them by this site's build, from recorded runs (${total:.2f} of model time in all), with no API key.</p>
  </div>
  <div class="links"><a class="btn primary" href="{REPO}">Code on GitHub</a><a class="btn" href="{REPO}#how-the-collage-is-solved">How the collage is solved</a></div>
</header>
<nav class="jump mono">{nav} <a href="#posted">As posted</a></nav>
<main>{body}
<section class="posted" id="posted">
  <div class="eyebrow mono">Where the photos came from</div>
  <h2>Glass covers as they were posted</h2>
  <p class="muted">Before pasteup, these were laid out by a hand-tuned script for Glass's TikTok account. The photos in the decks above are the cut-outs from covers like these; pasteup solved new layouts for them from scratch.</p>
  <img src="posted.jpg" alt="Four Glass slideshow covers as posted on TikTok: the iridescent glass masthead, a script kicker, an underlined serif headline, and face-mask selfies cut out along the bottom" loading="lazy">
</section>
</main>
<footer>
  <p>The code is MIT licensed. The example photos and slides on this page are not: they come from Glass's own marketing, are shown only to show what the tool does, and the products, brands and people in them belong to their owners (see <a href="{REPO}/blob/main/NOTICE">NOTICE</a>). Fonts are OFL or Apache licensed and ship with the tool.</p>
  <a class="sig" href="https://isaiahbjork.com" aria-label="Built by Isaiah Bjorklund">{signature_svg}</a>
</footer>
<script>{JS}</script>
</body></html>"""


CSS = """:root{--bg:#111;--panel:#161616;--line:#262626;--line2:#2f2f2f;--text:#ededed;--muted:rgba(237,237,237,.64);--soft:rgba(237,237,237,.42);--accent:#ec5c13;--sans:'Geist',ui-sans-serif,system-ui,sans-serif;--mono:'Geist Mono',ui-monospace,Menlo,monospace}
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%;scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 var(--sans);-webkit-font-smoothing:antialiased}
a{color:inherit;text-underline-offset:3px;text-decoration-color:rgba(237,237,237,.35)}a:hover{text-decoration-color:var(--accent)}
.mono{font-family:var(--mono)}
header{max-width:1180px;margin:0 auto;padding:56px 24px 24px;display:flex;flex-wrap:wrap;gap:24px 48px;align-items:flex-end;justify-content:space-between}
.brand{font-size:12px;letter-spacing:.14em;text-transform:uppercase;color:var(--soft)}
h1{font-weight:600;font-size:clamp(30px,4.4vw,50px);line-height:1.03;letter-spacing:-.035em;margin:12px 0 14px;max-width:760px}
.lede{color:var(--muted);max-width:680px;margin:0}
.links{display:flex;gap:10px;flex-wrap:wrap}
.btn{display:inline-flex;align-items:center;height:40px;padding:0 16px;border-radius:9px;border:1px solid var(--line2);background:var(--panel);text-decoration:none;font-weight:500;font-size:14px}
.btn.primary{background:var(--accent);border-color:var(--accent);color:#fff7f2}.btn:hover{border-color:#4a4a4a}.btn.primary:hover{background:#f07832}
.jump{max-width:1180px;margin:0 auto;padding:0 24px 8px;display:flex;gap:22px;font-size:13px;color:var(--soft)}
.jump a{text-decoration:none}.jump a:hover{color:var(--text)}
main{max-width:1180px;margin:0 auto;padding:0 24px}
.deck{display:grid;grid-template-columns:minmax(0,430px) minmax(0,1fr);gap:56px;padding:56px 0;border-top:1px solid var(--line)}
.deck:first-child{border-top:0}
.viewer{min-width:0}
.frame{position:relative;aspect-ratio:9/16;border-radius:22px;overflow:hidden;background:#000;box-shadow:0 30px 80px rgba(0,0,0,.45),0 0 0 1px #262626}
.deck.debug{grid-template-columns:minmax(0,640px) minmax(0,1fr)}.deck.debug .frame{aspect-ratio:1640/1920}
.stage img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;opacity:0;transition:opacity .25s ease}
.deck.debug .stage img{object-fit:contain;background:#141414}
.stage img.on{opacity:1}
.nav{position:absolute;top:50%;transform:translateY(-50%);width:40px;height:40px;border-radius:50%;border:0;background:rgba(17,17,17,.55);color:#fff;font-size:18px;cursor:pointer;backdrop-filter:blur(6px)}
.nav.prev{left:10px}.nav.next{right:10px}.nav:hover{background:rgba(17,17,17,.8)}
.count{position:absolute;right:12px;bottom:12px;font-size:12px;padding:4px 8px;border-radius:6px;background:rgba(17,17,17,.6);color:#fff}
.thumbs{display:grid;grid-template-columns:repeat(6,1fr);gap:6px;margin-top:12px}
.thumbs button{padding:0;border:1px solid var(--line2);border-radius:6px;overflow:hidden;background:none;cursor:pointer;opacity:.55;aspect-ratio:9/16}
.thumbs button.on{opacity:1;border-color:var(--accent)}.thumbs img{width:100%;height:100%;object-fit:cover;display:block}
.meta{min-width:0;padding-top:8px}
.eyebrow{font-size:12px;letter-spacing:.12em;text-transform:uppercase;color:var(--accent)}
h2{font-size:32px;letter-spacing:-.03em;line-height:1.1;margin:8px 0 6px;font-weight:600}
.topic{font-size:17px;margin:0 0 6px}.muted{color:var(--muted);margin:0 0 18px}
.toggle{display:flex;gap:10px;align-items:flex-start;padding:12px 14px;border:1px solid var(--line2);border-radius:10px;background:var(--panel);cursor:pointer;margin-bottom:22px;font-size:14px}
.toggle input{accent-color:var(--accent);margin-top:3px}
dl{margin:0;display:grid;grid-template-columns:120px 1fr;gap:14px 18px;font-size:14px}
dt{color:var(--soft);font-family:var(--mono);font-size:12px;text-transform:uppercase;letter-spacing:.08em;padding-top:2px}
dd{margin:0;color:var(--muted)}.tags{color:var(--text);font-family:var(--mono);font-size:12.5px}
.stack{margin:8px 0 0;padding-left:20px}.stack li{margin:2px 0}.stack li span:first-child{color:var(--text);margin-right:10px}.stack .mono{font-size:12px;color:var(--soft)}
.note{margin:22px 0 0;padding:12px 14px;border-left:2px solid var(--accent);background:var(--panel);color:var(--muted);font-size:14px}
.files{margin-top:22px;font-size:13px;color:var(--soft)}
.posted{padding:56px 0;border-top:1px solid var(--line)}.posted .muted{max-width:680px}.posted img{width:100%;height:auto;border-radius:14px;display:block;box-shadow:0 0 0 1px #262626}
footer{max-width:1180px;margin:0 auto;padding:40px 24px 64px;border-top:1px solid var(--line);display:flex;gap:32px;justify-content:space-between;align-items:center;flex-wrap:wrap}
footer p{color:var(--soft);font-size:13px;max-width:640px;margin:0}
.sig svg{height:44px;width:auto;display:block;opacity:.9}
@media (max-width:860px){.deck{grid-template-columns:1fr;gap:28px;padding:40px 0}.viewer{max-width:420px}dl{grid-template-columns:1fr;gap:4px}dt{padding-top:10px}}
"""

JS = """document.querySelectorAll('.deck').forEach(deck => {
  const imgs = [...deck.querySelectorAll('.stage img')], thumbs = [...deck.querySelectorAll('.thumbs button')];
  const n = deck.querySelector('.count .n'); let i = 0;
  const show = k => { i = (k + imgs.length) % imgs.length; imgs.forEach((im, j) => im.classList.toggle('on', j === i)); thumbs.forEach((t, j) => t.classList.toggle('on', j === i)); n.textContent = i + 1; };
  deck.querySelector('.prev').onclick = () => show(i - 1);
  deck.querySelector('.next').onclick = () => show(i + 1);
  thumbs.forEach((t, j) => t.onclick = () => show(j));
  const frame = deck.querySelector('.frame'); let x0 = null;
  frame.addEventListener('touchstart', e => x0 = e.touches[0].clientX, {passive: true});
  frame.addEventListener('touchend', e => { if (x0 === null) return; const dx = e.changedTouches[0].clientX - x0; if (Math.abs(dx) > 40) show(i + (dx < 0 ? 1 : -1)); x0 = null; });
  frame.tabIndex = 0; frame.addEventListener('keydown', e => { if (e.key === 'ArrowRight') show(i + 1); if (e.key === 'ArrowLeft') show(i - 1); });
  deck.querySelector('.dbg').onchange = e => {
    deck.classList.toggle('debug', e.target.checked);
    imgs.forEach(im => { const a = im.getAttribute('src'), b = im.dataset.debug; im.src = b; im.dataset.debug = a; });
  };
});"""


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "_site")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    decks = render(out)
    sig = (ROOT / "docs" / "signature.svg").read_text()
    (out / "index.html").write_text(page(decks, sig))
    shutil.copy(ROOT / "docs" / "og.png", out / "og.png")
    jpeg(ROOT / "docs" / "posted.jpg", out / "posted.jpg", 1600)
    (out / ".nojekyll").write_text("")
    print(f"site written to {out}")


if __name__ == "__main__":
    main()
