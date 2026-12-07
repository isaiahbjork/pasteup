# pasteup

Editorial TikTok slideshows from a folder of photos: a collage cover laid out by a constraint solver, copy written by Claude and checked against the layout.

Put product and lifestyle photos in a folder and write a short brief. pasteup cuts each subject out (Apple Vision on a Mac), measures where the photo's frame cropped it, where its face or focal point is and how heavy it reads, writes the copy, solves the cover collage around the type, and renders six 1080x1920 PNGs with a `manifest.json` holding the caption, hashtags, slide order and alt text. The look is a preset, so the same kind of photos can come out as a white magazine page, a kraft-paper scrapbook or a black gallery wall.

**[Open the gallery](https://isaiahbjork.github.io/pasteup/)** (three decks, with a debug view of every slide) · [How the collage is solved](#how-the-collage-is-solved) · [Recorded runs](#recorded-runs)

![Three six-slide Glass decks flipping side by side: a skincare SPF deck in the editorial preset, a chin-breakout deck in the scrapbook preset, a night-routine deck in the noir preset](docs/slides.gif)

The three sample decks use the photos from slideshows that Glass, the author's skincare app, posted on TikTok. CI renders them with `pasteup make` from those photos, their cached cutouts and recorded Claude runs, with no API key. The copy on the slides is what `claude-sonnet-5-5` wrote; the three runs cost $0.16 together.

## Quickstart

Python 3.11+. No key needed: the samples ship with their cutouts and recorded runs.

```bash
git clone https://github.com/isaiahbjork/pasteup && cd pasteup
pip install -e .
pasteup make samples/glass-night/images --brief samples/glass-night/brief.toml --out out/night
```

`out/night/` then holds `01-cover.png` to `06-close.png`, `debug/` (the same slides with the constraints drawn on them), `sheet.jpg` and `manifest.json`. That run replays `samples/glass-night/recording.json`; `--copy test` uses a template stand-in instead, which needs no recording either.

With your own photos and a key:

```bash
pip install -e '.[anthropic]'
export ANTHROPIC_API_KEY=sk-ant-...          # or put it in .env
pasteup analyze my-photos/                   # what it sees in each photo, and why one can't go on the cover
pasteup make my-photos --brief brief.toml --copy anthropic --out out/mine
```

The photos are yours to bring: shoot them, export them from a shoot, or generate and edit them with whatever tool you like. pasteup never fetches images. Plain JPEGs are cut out by Vision; PNGs that are already cut out keep their own transparency. A brief is a few lines of TOML:

```toml
brand = "Glass"
topic = "Chin breakouts aren't random: the spot you see today started three to seven days ago"
audience = "women 18 to 30 with breakouts along the chin and jaw who keep blaming whatever they did last night"
voice = "lowercase, calm, specific; like a friend explaining it over iced coffee; short lines; no medical claims, no shame"
cta = "log a quick daily note in Glass and the pattern shows up, free on the App Store"
must_mention = ["three to seven days", "stress", "sleep", "a quick daily note"]
avoid = ["holy grail", "obsessed", "game changer", "cure", "detox"]
preset = "scrapbook"
seed = 8
```

`--copy openrouter --model anthropic/claude-sonnet-5.5` (with `OPENROUTER_API_KEY`) uses any OpenRouter model that accepts images and a JSON schema. `--record FILE` saves a live run so it can be replayed later.

## Where the samples come from

![Four Glass covers as they were posted: the iridescent glass masthead, a script kicker, an underlined serif headline, and face-mask selfies cut out along the bottom edge](docs/posted.jpg)

Glass posted editorial slideshows like these, laid out by a hand-tuned script that only knew one template. pasteup is that pipeline rebuilt so the layout is worked out from the photos instead: the sample folders hold the cut-outs from those posted covers, the app's screens in a phone, its product renders, and stills from its night-routine creative, and every layout in the gallery was solved fresh from them.

The code is MIT licensed. The sample photos and the slides made from them are not; see [NOTICE](NOTICE).

## Why it's built this way

- **The layout is solved, not templated.** A template puts photo 1 at the left and photo 2 at the right; it can't know that photo 2 was cropped at its right edge and will show a hard line in the middle of the slide. A small search over five numbers per photo, with constraints measured in pixels, can.
- **Masks at full frame size.** Where a subject meets the edge of its photo is the most important fact about it. Cropping the mask to the subject, as most cutout tools do, throws that away.
- **Text is checked before anything is drawn.** The model's answer is validated and set at the preset's real type sizes; problems go back to the model once with exact messages. Nothing is trimmed to fit.
- **Recorded runs.** CI, the tests and the gallery replay real Claude answers, fingerprinted against the request, so the demo is the real output and a change to the prompt shows up as a failed replay, not a silent drift.
- **Two runtime dependencies.** Pillow and NumPy. Vision ships with macOS; there's no model download and no GPU.

## How the collage is solved

### 1. What each photo is

![Four sample photos with their cutouts. The gel-mask portrait was cut by its frame at the bottom and left; the bath portrait has an implied bottom cut where the water hides her body; the vanity portrait has an implied bottom cut where the counter hides her; the phone and hand were cut at the left. Faces and focal regions are boxed.](docs/analysis.jpg)

Apple Vision's subject lifting (`VNGenerateForegroundInstanceMaskRequest`, the model behind Photos' "lift subject") gives a soft mask for each photo, at the photo's full frame size, because **a subject that runs into the edge of its photo ends in a straight cut**, and a straight cut floating in the middle of a collage is what makes cutouts look pasted on.

- **Cuts** (red). A side counts as cut when the subject covers at least 3% of it (and 24 px), in runs of at least 1.5% of the side, so a stray hair or a soft fringe doesn't count.
- **Implied cuts** (blue). A person whose body ends inside the photo, behind a counter or under bathwater, wasn't cut by the frame, but a torso stopping in mid-air reads the same. When Vision finds a face and the subject is wide at the bottom of its box, the bottom is treated as cut.
- **Focal region** (amber). Faces from Vision's face detector, which also runs on photos that bring their own transparency. Without a face, spectral residual saliency (Hou and Zhang, 2007) over the subject, blended with a centre prior so a bright rim doesn't win.
- **Weight and palette.** Mean lightness and chroma of the subject's pixels (a white jar is light on white paper and heavy on black), and five dominant colours for presets with an automatic accent.

A photo cut by the top of its frame can't go on the cover, because the type sits above the collage and nothing could hide that edge. `pasteup analyze` prints all of this per photo, with the reason when one is left out:

```
photo                   mask    cuts                      focal      aspect  cover
balm-emulsify-closeup   vision  bottom, left, right, top  saliency     1.78  no: cut by the top of its frame; the type sits above the collage, so that edge can't be hidden
silk-pyjamas-bed        vision  bottom, right             face         1.93  yes
```

### 2. The problem

Each photo on the cover gets five variables: its height, its centre `(cx, cy)`, an angle and a place in the stack. Every candidate layout is measured on subject masks rendered at 1/5 scale with exactly the transform the renderer uses (a test checks that a marked pixel lands where the transform predicts, at three angles).

Hard constraints. A layout that breaks one never beats a layout that doesn't:

| Constraint | Measured as |
|---|---|
| Every cut is hidden | Each sample point on a cut lies off the slide (within 3 px of the edge counts) or under a photo higher in the stack, eroded by one solver pixel so a cut "under" an edge doesn't count |
| The type is clear | No subject pixel inside the cover's type boxes, padded by the preset's outline and shadow |
| Faces stay visible | At most 10% of each focal region's points off the slide or covered |
| Nothing is buried | Each photo keeps at least 35% of its own area visible |
| No upscaling | No photo drawn taller than 1.3x its own pixels |

Among layouts that pass, the solver minimises an energy: the weight centre on the slide's centre line, the collage's skyline reaching up to the type, at least 62% of the band under the type filled, neighbours overlapping by 4 to 35%, the hero biggest and on top, uncut photos on the slide, not every photo a face, angles near the preset's tilt, tops that don't line up.

<details><summary>The energy, term by term</summary>

$$E = w_b\left(\bar{x}_w - \tfrac{1}{2}\right)^2 + w_g\,\overline{\left(s_c - y_0\right)^+} + w_c\left(0.62 - c\right)^+ + w_o\,O + w_h\,(1.1\,h_{\max} - h_{\text{hero}})^+ + w_s\,S + w_v\,(f-1)^+ + w_t\sum\left(\frac{|\theta|-\theta^*}{12}\right)^2 + w_r\,R$$

| Term | What it wants |
|---|---|
| balance | the centre of visual weight ($\bar{x}_w$: visible area times contrast with the paper) on the slide's centre line |
| gap | the collage's skyline $s_c$ reaching up to the type ($y_0$), with no strip of empty paper in between |
| coverage | at least 62% of the band under the type filled |
| overlap $O$ | neighbours overlapping between 4% and 35% of the smaller one: touching, not burying |
| hierarchy | the hero (the model's pick) the biggest photo, and on top |
| off-slide $S$ | uncut photos kept on the slide; photos with a cut may run off on that side |
| variety | not every photo in the group a face ($f$ = faces) |
| tilt, rhythm | angles near the preset's target $\theta^*$ (editorial 1.5°, scrapbook 5°, noir 0°); neighbours whose tops don't line up |

Hard constraints enter the same sum as penalties weighted by 20. The cut penalty includes each showing point's distance from the slide edge its cut faces, so a photo drifting toward the right edge is already improving before its cut is fully off. Without that slope the search sits on a plateau: a raw count of showing points doesn't change until a whole edge crosses.

</details>

### 3. The search

![Three stages of the search on Glass photos: three cut-outs in a row with 174 cut points showing; after 120 steps, 157; after 1,520 steps the hero is big and in front, every cut is off the slide or under a photo, and the energy has fallen from 104.6 to 0.9](docs/search.jpg)

1. Rank the eligible photos (the hero, faces, colour, a full mask). Photos the copy already put on an inner slide are left out, unless the rest can't make a clean cover.
2. For every group of 3 (or the preset's count) that includes the hero, start each photo against the edge its cuts point at (a left cut hangs off the left edge, a bottom cut sits on the bottom), then anneal for 160 steps. Moves: shift, scale, rotate by a degree or two, swap two photos in the stack.
3. Anneal the best three groups for 1,100 more steps and keep the best.
4. If a cut still shows, slide an uncut photo over it as a cover plate and anneal again. If nothing works, render the closest layout and say which photo's cut or focal region is the problem, in the manifest and the debug panel.

Every random choice is seeded from the photo ids and the brief's seed, so the same inputs give the same layout; a test checks it. The layout found at 1/5 scale is checked again at full size, point by point, and that check is what the debug view draws. A whole deck takes 10 to 25 seconds on an M-series Mac.

### 4. The debug view

[![The Glass SPF cover in the debug view: TikTok's UI zones hatched, type boxes in blue, each photo outlined and numbered back to front, cut points in green along the bottom and right edges, face boxes in amber, the weight centre against the centre line, and a panel listing the constraints, the energy terms and what the search did](docs/debug-cover.jpg)](https://isaiahbjork.github.io/pasteup/#glass-spf)

Every slide gets one in `debug/`. Hatched bands are where TikTok draws its tabs, caption and button rail in photo mode: type never goes there, photos may. The panel shows each hard constraint, the energy terms largest first, the stack with each photo's height, angle and cuts, and what the search did.

## The copy

```mermaid
flowchart LR
  B[brief.toml] --> Q
  P[photos<br/>640 px JPEGs] --> Q
  S[preset's slide list] --> Q[request<br/>system prompt, brief,<br/>JSON schema from the plan]
  Q --> M[Claude or an<br/>OpenRouter model]
  M --> V{valid?<br/>photo ids, word ranges,<br/>brief rules, repeats,<br/>stray or glued-on text}
  V -->|yes| F{fits?<br/>every field set at the<br/>preset's real type sizes}
  V -->|no| R[one repair turn<br/>with the exact problems]
  F -->|no| R
  R --> M
  F -->|yes| L[layouts and render]
```

The model sees every photo and the brief, and answers to a JSON schema built from the slide plan: a line about each photo (what's in it, its kind, alt text), the hero for the cover, the text of each slide, the photo for each inner slide, a caption and hashtags. The schema only offers photos that can do the job: the hero comes from the photos that can go on the cover, and the full-bleed band from photos with a background of their own. Structured outputs keep the shape right; pasteup checks the rest.

- **Validation** checks photo ids, word ranges, `must_mention` and `avoid` from the brief, the same photo twice on a slide or on two slides in a row, the hero coming back inside, and text that real answers got wrong: a stray brace (`...the one that counts.}`), a placeholder word, and words glued on after the last full stop (`...before you touch your face.pm`). The brace and the glued-on text both turned up in live runs while the samples were made (the second is in glass-night's recording); "4 p.m." is not flagged.
- **Fit** sets every field in its actual box at the preset's sizes. Headlines may shrink to 72% of their size and body text to 80%; body text wraps around the photo's outline. Whatever still doesn't fit is reported as, for example, `slides.feature.body: 6 words didn't fit around the photo at 33px`.
- **One repair turn** sends those messages back with the model's own answer. If the second answer still fails, `make` stops with the list. It never trims a sentence to make it fit.

### Recorded runs

Each sample has one real run, recorded on 2026-12-07 (UTC) with `claude-sonnet-5-5` (effort `medium`, structured outputs) and replayed by CI and the gallery:

| Deck | Preset | Photos | Requests | Input tokens | Output tokens | Cost |
|---|---|---:|---:|---:|---:|---:|
| [glass-spf](samples/glass-spf/recording.json): skipping SPF undoes the serums | editorial | 14 | 1 | 10,637 | 1,956 | $0.041 |
| [glass-breakouts](samples/glass-breakouts/recording.json): chin breakouts run three to seven days late | scrapbook | 12 | 1 | 9,434 | 1,754 | $0.036 |
| [glass-night](samples/glass-night/recording.json): the night routine starts with the phone | noir | 13 | 2 | 20,713 | 3,795 | $0.079 |

glass-night took two requests. The first answer ended the cover line with `before you touch your face.pm` and gave the close an 11-word call to action where the schema asks for 2 to 6; the repair turn named both, and the second answer is the one on the slides. Both exchanges are in the recording.

A recording keeps each response with its usage and cost, and a fingerprint of each part of the request: the system prompt, the brief text, the schema, the repair turn, and each photo (the source file's SHA-256, so a different Pillow version doesn't break replays). It holds no key and no headers; a test checks. When a replayed request no longer matches, the error says what changed: `recording.json, exchange 1: the brief or the slide list changed; photo robe-touch-face was changed. Record again to update it.`

## Presets

A preset is a TOML file; every key has a default, unknown keys are errors.

| Preset | Look |
|---|---|
| `editorial` | White paper, Fraunces Black headline underlined under a Caveat kicker, Instrument Serif dek, Inter body, soft shadows, an ink rule over photo bands |
| `scrapbook` | Kraft paper with fibres and grain, die-cut white sticker outlines, taped prints, Anton headline under a Permanent Marker kicker, a torn edge over photo bands |
| `noir` | Near-black paper, Instrument Serif headline, JetBrains Mono labels, deep gallery shadows, no rules |

```toml
# pasteup/presets/scrapbook.toml (excerpt)
[photo]
outline = 16          # die-cut outline in px; skipped along cut edges, which have to vanish
tape = true
band_edge = "torn"

[collage]
count = 4             # photos on the cover
tilt = 5.0            # preferred |angle|

[type.headline]
font = "Anton"
size = 168
case = "upper"
```

A new look for a client is a new file: `pasteup make ... --preset ./client.toml`. The accent colour is picked from the photos unless the preset sets one. Fonts are bundled (OFL, and Apache 2.0 for Permanent Marker); variable axes such as weight and optical size are set per style.

## Slides

| Slide | Layout |
|---|---|
| cover | kicker, headline and dek in the safe area at the top; the solved collage below |
| feature | one photo anchored to the corner its cuts point at; the headline, and the body wrapped around the photo's outline, its measure narrowed beside a photo at one side so the text runs down alongside it |
| steps | three photos in a row, numbered, each with a label and a note, centred in the space left |
| band | a headline and three numbered points over a full-bleed photo band, cropped on its focal point |
| note | the screenshot line, a tinted box with a two-line summary, a product sticker on its corner |
| close | the brand, a line, the call to action, and the product to end on, centred as one group |

Type stays inside TikTok's photo-mode safe area for 1080x1920: clear of the top tabs (220 px), the caption and sound (from y = 1480) and the button rail (x > 920 from y = 980). These are estimates, not a published spec: check a draft in the app, and change `[safe]` in the preset if they're off.

## manifest.json

```json
{
  "brand": "Glass",
  "preset": "noir",
  "seed": 4,
  "size": [1080, 1920],
  "slides": [
    {"index": 1, "kind": "cover", "file": "01-cover.png", "debug": "debug/01-cover.png",
     "text": "BEFORE THE SKINCARE / phone down first / the night routine starts a few minutes before you touch your face.",
     "photos": ["body-oil-robe", "steamy-mirror-towel", "three-step-vanity"], "alt": "... Photos: A woman wrapped in a dark red towel ..."}
  ],
  "caption": "the night routine starts before the skincare. phone down, three steps, a clean pillowcase, then sleep. build yours in Glass, free on the App Store.",
  "hashtags": ["nightroutine", "skincareroutine", "cleansingbalm", "donotdisturb", "eveningwinddown"],
  "copy": {"provider": "replay", "model": "claude-sonnet-5-5", "requests": 2, "input_tokens": 20713, "output_tokens": 3795, "cost_usd": 0.07938, "repaired": true},
  "cover": {"frame": {...}, "placements": [...], "report": {"feasible": true, "energy": {...}, "violations": {...}}, "notes": [...]},
  "photos": [{"id": "body-oil-robe", "method": "vision", "cut_sides": ["bottom", "left", "right"], "focal_source": "face", ...}]
}
```

Posting is up to you: pasteup only makes the files. The manifest has what a scheduler or a person needs: slide order, caption, hashtags and alt text.

## Architecture

```mermaid
flowchart LR
  I[photos] --> C[cutout<br/>file alpha, cached mask,<br/>Apple Vision, keyed, print]
  C --> A[analyze<br/>cuts, focal, weight, palette]
  A --> W[writer<br/>request, model, validate,<br/>fit, repair, record/replay]
  T[brief.toml] --> W
  P[preset.toml] --> W
  A --> S[collage solver<br/>constraints, energy,<br/>anneal, cover plate]
  W --> L[slide layouts<br/>typeset, contour wrap]
  S --> L
  P --> L
  L --> R[render<br/>paper, shadows, outlines,<br/>prints, grain]
  R --> O[PNGs, debug views,<br/>manifest.json]
```

| Module | Does |
|---|---|
| [`cutout/`](pasteup/cutout) | One full-frame mask per photo: the file's own alpha, a cached mask, Apple Vision through a 58-line Swift helper compiled on first use, a numpy keyer for plain studio backgrounds, or the whole photo as a print |
| [`analyze.py`](pasteup/analyze.py) | Cuts, implied cuts, focal region, lightness, chroma, palette |
| [`geometry.py`](pasteup/geometry.py) | The one transform (height, centre, angle) shared by the solver, the renderer and the debug view |
| [`collage.py`](pasteup/collage.py) | Constraints, energy, annealing, the cover plate repair, the full-size check |
| [`plan.py`](pasteup/plan.py), [`writer/`](pasteup/writer) | The slide fields and their schema, validation, the request, Anthropic and OpenRouter providers, recordings and replay, the test model |
| [`typeset.py`](pasteup/typeset.py) | Fonts with variable axes, fitting text to a box, wrapping it around a photo, leading that clears descenders and underlines |
| [`slides.py`](pasteup/slides.py), [`render.py`](pasteup/render.py), [`debug.py`](pasteup/debug.py) | The six layouts, drawing, the debug view |

Runtime dependencies are Pillow and NumPy; the Anthropic SDK is an optional extra.

## Tests

`pytest`: 40 tests, about 30 seconds, no key. They cover cut detection and the implied bottom cut on synthetic masks, the transform against a rendered marker pixel, the solver (every cut hidden at full size, the type clear, the same layout for the same seed, a clear error when no photo can go on the cover), typesetting and overflow messages, every validation rule and the repair turn, record and replay, both providers against stubs and fixtures, and one deck end to end from its recording. CI runs them on Linux, where Vision isn't available, then builds a deck from its recording and one with the test model.

## Limits

- **Cutouts need a Mac for new photos.** Apple Vision runs on macOS 14 and later. Elsewhere, pasteup uses masks already cached next to the photos (the samples ship theirs), photos that already have transparency, the keyed fallback (plain studio backgrounds only), or the photo whole as a print.
- **Small photos make quieter slides.** Nothing is drawn larger than 1.3x its own pixels, so a 400 px cut-out stays small. Several sample cut-outs were taken from posted 1080x1350 covers and are 370 to 950 px tall, which is why some slides leave more paper than others.
- **Occlusion inside a photo is only handled for people.** A product half-hidden behind a cup ends in an edge pasteup can't see.
- **Six fixed slide types.** The cover is solved; the inner slides are rule-based layouts that place photos by their cuts and wrap text around them. A preset chooses which slides and in what order, not new layouts.
- **The safe area is an estimate.** The margins are a judgment of where TikTok's photo mode draws its overlays at 1080x1920, not a published spec; check a draft in the app.
- **The sample copy is one run per deck.** Three recorded decks show the pipeline end to end with a real model. They don't measure copy quality across briefs; review a deck before it goes out.
- **The OpenRouter provider is tested against response fixtures**, not run live.
- **Generation only.** No image fetching, no posting, no scheduling, no account handling.

## License and credits

The code is MIT licensed. The sample photos in `samples/`, the slides rendered from them (in `docs/` and the gallery) and the posted Glass covers are not covered by that license; they're included to show the tool working on real material, and the brands, products and people in them belong to their owners. See [NOTICE](NOTICE).

Fonts are Fraunces, Inter, Instrument Serif, Anton, JetBrains Mono and Caveat (SIL Open Font License) and Permanent Marker (Apache 2.0); their licenses are in [`pasteup/fonts/licenses/`](pasteup/fonts/licenses).

Built by [Isaiah Bjorklund](https://isaiahbjork.com).
