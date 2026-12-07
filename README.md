# pasteup

Editorial TikTok slideshows from a folder of photos: a collage cover laid out by a constraint solver, copy written by Claude and checked against the layout.

Give it product and lifestyle photos and a short brief. It cuts each subject out (Apple Vision on a Mac), measures where the photo's frame cropped it, where its face or focal point is and how heavy it reads, writes the copy, solves the cover collage around the type, and renders six 1080x1920 PNGs with a `manifest.json` holding the caption, hashtags, slide order and alt text. The look is a preset, so the same photos can come out as a white magazine page, a kraft-paper scrapbook or a black gallery wall.

**[Open the gallery](https://isaiahbjork.github.io/pasteup/)** (three decks, with a debug view of every slide) · [How the collage is solved](#how-the-collage-is-solved) · [Recorded runs](#recorded-runs)

![Three six-slide decks flipping side by side: a skincare routine in the editorial preset, a pour-over guide in the scrapbook preset, a sparkling tonic in the noir preset](docs/slides.gif)

The gallery is built by CI: `pasteup make` renders all three decks from the sample photos, their cached cutouts and recorded Claude runs, with no API key. The copy on those slides is what `claude-sonnet-5-5` wrote; the three runs cost $0.14 together.

## Quickstart

Python 3.11+. No key needed: the samples ship with their cutouts and recorded runs.

```bash
git clone https://github.com/isaiahbjork/pasteup && cd pasteup
pip install -e .
pasteup make samples/tangent/images --brief samples/tangent/brief.toml --out out/tangent
```

`out/tangent/` then holds `01-cover.png` to `06-close.png`, `debug/` (the same slides with the constraints drawn on them), `sheet.jpg` and `manifest.json`. That run replays `samples/tangent/recording.json`; `--copy test` uses a template stand-in instead, which needs no recording either.

With your own photos and a key:

```bash
pip install -e '.[anthropic]'
export ANTHROPIC_API_KEY=sk-ant-...          # or put it in .env
pasteup analyze my-photos/                   # what it sees in each photo, and why one can't go on the cover
pasteup make my-photos --brief brief.toml --copy anthropic --out out/mine
```

A brief is a few lines of TOML:

```toml
brand = "Hearthwood Coffee"
topic = "Better pour-over at home without buying more gear"
audience = "people who own a dripper and a kettle and still make flat, bitter coffee"
voice = "warm, practical, a little dry; like the person behind the counter at a small roaster"
cta = "the Ethiopia Guji is this month's roast, link in bio"
must_mention = ["grind size", "a scale", "water just off the boil", "fresh beans"]
avoid = ["elevate", "journey", "game changer", "artisanal"]
preset = "scrapbook"
seed = 11
```

`--copy openrouter --model anthropic/claude-sonnet-5.5` (with `OPENROUTER_API_KEY`) uses any OpenRouter model that accepts images and a JSON schema. `--record FILE` saves a live run so it can be replayed later.

## How the collage is solved

### 1. What each photo is

![Four sample photos with their cutouts: the photo's frame cut the SPF portrait at the bottom and left, the rooftop toast at the left and right, the pour-over at the right and top; the towel portrait has an implied bottom cut where the sink hides her body. Faces and focal regions are boxed.](docs/analysis.jpg)

Apple Vision's subject lifting (`VNGenerateForegroundInstanceMaskRequest`, the model behind Photos' "lift subject") gives a soft mask for each photo. pasteup asks for it at the photo's full frame size rather than cropped to the subject, because the frame matters: **a subject that runs into the edge of its photo ends in a straight cut**, and a straight cut floating in the middle of a collage is the thing that makes cutouts look pasted on.

- **Cuts** (red). A side counts as cut when the subject covers at least 3% of it (and 24 px), in runs of at least 1.5% of the side, so a stray hair or a soft fringe doesn't count. The runs are kept as segments in the subject's own coordinates.
- **Implied cuts** (blue). A person whose body ends inside the photo, behind a sink or a table, wasn't cut by the frame, but a torso stopping in mid-air reads the same. When Vision finds a face and the subject is wide at the bottom of its box, the bottom is treated as cut.
- **Focal region** (amber). Faces from Vision's face detector. Without a face, spectral residual saliency (Hou and Zhang, 2007) over the subject, blended with a centre prior on the subject's own mass so a bright rim or highlight doesn't win, grown to at least 30% of the subject.
- **Weight and palette.** Mean lightness and chroma of the subject's pixels (its visual weight depends on the paper it lands on: a white jar is light on white paper and heavy on black), and five dominant colours by k-means for presets with an automatic accent.

A photo cut by the top of its frame can't go on the cover, because the type sits above the collage and nothing could hide that edge. Neither can a photo whose mask is sparse or speckled; it's used whole, as a print, on the inner slides. `pasteup analyze` prints all of this per photo, with the reason when one is left out.

### 2. The problem

Each photo on the cover gets five variables: its height, the centre `(cx, cy)`, an angle and a place in the stack. The search measures every candidate layout on subject masks rendered at 1/5 scale with exactly the transform the renderer uses (a test checks a marked pixel lands where the transform predicts at three angles).

Hard constraints. A layout that breaks one never beats a layout that doesn't:

| Constraint | Measured as |
|---|---|
| Every cut is hidden | Each sample point on a cut lies off the slide (within 3 px of the edge counts) or under a photo higher in the stack, eroded by one solver pixel so a cut "under" an edge doesn't count as hidden |
| The type is clear | No subject pixel inside the cover's type boxes, padded by the preset's outline and shadow |
| Faces stay visible | At most 10% of each focal region's points off the slide or covered |
| Nothing is buried | Each photo keeps at least 35% of its own area visible |
| No upscaling | Every move caps a photo's height at 1.3x its own pixels |

Among layouts that pass, the solver minimises an energy:

$$E = w_b\left(\bar{x}_w - \tfrac{1}{2}\right)^2 + w_g\,\overline{\left(s_c - y_0\right)^+} + w_c\left(0.62 - c\right)^+ + w_o\,O + w_h\,(1.1\,h_{\max} - h_{\text{hero}})^+ + w_s\,S + w_v\,(f-1)^+ + w_t\sum\left(\frac{|\theta|-\theta^*}{12}\right)^2 + w_r\,R$$

| Term | What it wants |
|---|---|
| balance | the centre of visual weight ($\bar{x}_w$: visible area times contrast with the paper) on the slide's centre line |
| gap | the collage's skyline $s_c$ reaching up to the type ($y_0$), with no strip of empty paper in between |
| coverage | at least 62% of the band under the type filled |
| overlap $O$ | neighbours overlapping between 4% and 35% of the smaller one: touching, not burying |
| hierarchy | the hero (the model's pick if it's eligible) the biggest photo, and on top |
| off-slide $S$ | uncut photos kept on the slide; photos with a cut may run off on that side |
| variety | not every photo in the group a face ($f$ = faces) |
| tilt, rhythm | angles near the preset's target $\theta^*$ (editorial 1.5°, scrapbook 5°, noir 0°); neighbours whose tops don't line up |

Hard constraints enter the same sum as penalties weighted by 20, and the cut penalty includes each showing point's distance from the slide edge its cut faces, so a photo drifting toward the right edge is already improving before its cut is fully off. Without that slope the search sits on a plateau: a raw count of showing points doesn't change until a whole edge crosses.

### 3. The search

![Three stages of the search on the Dew Theory photos: three photos in a row with 393 cut points showing; after 120 steps the hands have moved to the right edge and 249 points show; after 1,520 steps every cut is off the slide and the energy has fallen from 179.6 to 0.11](docs/search.jpg)

1. Rank the eligible photos (the hero, faces, colour, a full mask) and take the top seven.
2. For every group of 3 (or the preset's count) that includes the hero, start each photo against the edge its cuts point at (a left cut hangs off the left edge, a bottom cut sits on the bottom), then anneal for 160 steps. Moves: shift, scale, rotate by a degree or two, swap two photos in the stack.
3. Anneal the best three groups for 1,100 more steps and keep the best.
4. If a cut still shows, slide an uncut photo over it as a cover plate and anneal again. If nothing works, render the closest layout and say which photo's cut or focal region is the problem, in the manifest and the debug panel.

Every random choice is seeded from the photo ids and the brief's seed, so the same inputs give the same layout; a test checks it. On an M-series Mac a cover takes 6 to 10 seconds of the 15 to 30 a whole deck takes. The layout found at 1/5 scale is then checked at full size, point by point, and that check is what the debug view draws.

### 4. The debug view

[![The Dew Theory cover in the debug view: TikTok's UI zones hatched, type boxes and their keep-out in blue, each photo outlined and numbered back to front, cut points in green along the slide edges, face and focal boxes in amber, the weight centre against the centre line, and a panel listing the constraints, the energy terms and the search notes](docs/debug-cover.jpg)](https://isaiahbjork.github.io/pasteup/#dew-theory)

Every slide gets one in `debug/`. Hatched bands are where TikTok draws its tabs, caption and button rail in photo mode: type never goes there, photos may. The panel shows each hard constraint, the energy terms largest first, the stack with each photo's height, angle and cuts, and what the search did (which photos it left out and why).

## The copy

```mermaid
flowchart LR
  B[brief.toml] --> Q
  P[photos<br/>640 px JPEGs] --> Q
  S[preset's slide list] --> Q[request<br/>system prompt, brief,<br/>JSON schema from the plan]
  Q --> M[Claude or an<br/>OpenRouter model]
  M --> V{valid?<br/>photo ids, word ranges,<br/>stray or glued-on text}
  V -->|yes| F{fits?<br/>every field set at the<br/>preset's real type sizes}
  V -->|no| R[one repair turn<br/>with the exact problems]
  F -->|no| R
  R --> M
  F -->|yes| L[layouts and render]
```

The model sees every photo and the brief, and answers to a JSON schema built from the slide plan: a line about each photo (what's in it, its kind, alt text), the hero for the cover, the text of each slide, the photo for each inner slide, a caption and hashtags. Structured outputs keep the shape right; pasteup checks the rest.

- **Validation** checks photo ids, word ranges, and text that real answers got wrong: a stray brace, a placeholder word, and words glued on after the last full stop (`...the gear you own.the`, `...no new gear required.PLACEHOLDER`). Those last two came from the first live runs.
- **Fit** sets every field in its actual box at the preset's sizes. Headlines may shrink to 72% of their size and body text to 80%; body text wraps around the photo's outline (on each line, the free interval between the photo's pixels, padded by 34 px). Whatever still doesn't fit is reported as, for example, `slides.feature.body: 6 words didn't fit around the photo at 33px`.
- **One repair turn** sends those messages back with the model's own answer. If the second answer still fails, `make` stops with the list. It never trims a sentence to make it fit.

### Recorded runs

Each sample has one real run, recorded on 2026-12-06 with `claude-sonnet-5-5` (effort `medium`, structured outputs) and replayed by CI and the gallery:

| Deck | Preset | Requests | Input tokens | Output tokens | Cost |
|---|---|---:|---:|---:|---:|
| [Dew Theory](samples/dew-theory/recording.json): a barrier routine for heating season | editorial | 1 | 8,613 | 1,664 | $0.034 |
| [Hearthwood Coffee](samples/hearthwood/recording.json): better pour-over, no new gear | scrapbook | 1 | 9,479 | 1,934 | $0.038 |
| [Tangent](samples/tangent/recording.json): the 4 pm swap | noir | 2 | 18,827 | 3,396 | $0.072 |

Tangent took two requests. The first answer ended the cover's dek with `afternoon.The swap.]`; validation caught the glued-on text, the repair turn named it, and the second answer is the one on the slides. Both exchanges are in the recording.

A recording keeps each response with its usage and cost, and a fingerprint of each part of the request: the system prompt, the brief text, the schema, the repair turn, and each photo (the source file's SHA-256, not the re-encoded JPEG, so a different Pillow version doesn't break replays). It holds no key and no headers; a test checks. When a replayed request no longer matches, the error says what changed: `recording.json, exchange 1: the brief or the slide list changed; photo bar-table was changed. Record again to update it.`

To record a new deck: `pasteup make PHOTOS --brief BRIEF --copy anthropic --record PATH`. About $0.03 to $0.07 per six-slide deck at the prices above.

## Presets

A preset is a TOML file; every key has a default, unknown keys are errors.

| Preset | Look |
|---|---|
| `editorial` | White paper, Fraunces Black headline under a Caveat kicker, Instrument Serif dek, Inter body, soft shadows, an ink rule over photo bands |
| `scrapbook` | Kraft paper with fibres and grain, die-cut white sticker outlines, taped prints, Anton headline under a Permanent Marker kicker, a torn edge over photo bands |
| `noir` | Near-black paper, Instrument Serif headline, JetBrains Mono labels, deep gallery shadows, no rules |

```toml
# pasteup/presets/scrapbook.toml (excerpt)
[canvas]
paper = "#ece2d0"
grain = 0.35
fibers = 0.5

[photo]
outline = 16          # die-cut outline in px; skipped along cut edges, which have to vanish
card_border = 22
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

A new look for a client is a new file: `pasteup make ... --preset ./client.toml`. The accent colour is picked from the photos unless the preset sets one: a saturated palette colour, hero photo first, nudged in lightness until it reaches 3:1 contrast with the paper. Fonts are bundled (OFL, and Apache 2.0 for Permanent Marker); variable axes such as weight, optical size and Fraunces' softness are set per style.

## Slides

| Slide | Layout |
|---|---|
| cover | kicker, headline and dek in the safe area at the top; the solved collage below |
| feature | one photo anchored to the corner its cuts point at, untilted if it has cuts (a tilt lifts a corner of the cut back into view); the headline, and the body wrapped around the photo's outline |
| steps | three photos in a row, numbered, each with a label and a note, centred in the space left |
| band | a headline and three numbered points over a full-bleed photo band, cropped on its focal point |
| note | the screenshot line, a tinted box with a two-line summary, a product sticker on its corner, moved down until it clears the text |
| close | the brand, a line, the call to action, and the product to end on |

Type stays inside TikTok's photo-mode safe area for 1080x1920: clear of the top tabs (220 px), the caption and sound (from y = 1480) and the button rail (x > 920 from y = 980). These are estimates, not a published spec: check a draft in the app, and change `[safe]` in the preset if they're off.

## manifest.json

```json
{
  "brand": "Tangent",
  "preset": "noir",
  "seed": 5,
  "size": [1080, 1920],
  "slides": [
    {"index": 1, "kind": "cover", "file": "01-cover.png", "debug": "debug/01-cover.png",
     "text": "AROUND 4 PM / Skip coffee number three / A bitter, bright sparkling tonic for the long part of the afternoon",
     "photos": ["lime-ginger", "blood-orange-yuzu", "rooftop-cheers"],
     "alt": "AROUND 4 PM / Skip coffee number three / A bitter, bright sparkling tonic for the long part of the afternoon. Photos: A Tangent Lime Ginger can on a pale green backdrop, with a cut lime and a knob of ginger beside it. ..."}
  ],
  "caption": "The 4 pm swap: a bitter, bright sparkling tonic instead of a third coffee. Four flavours, none of them sweet. The four-flavour box is linked in bio.",
  "hashtags": ["tangent", "sparklingtonic", "4pmswap", "afternoonreset", "bitternotsweet"],
  "copy": {"provider": "replay", "model": "claude-sonnet-5-5", "requests": 2, "input_tokens": 18827, "output_tokens": 3396, "cost_usd": 0.07161, "repaired": true},
  "cover": {"frame": {"band_top": 730.9, "keep_out": [[...]]}, "placements": [...], "report": {"feasible": true, "energy": {...}, "violations": {...}}, "notes": [...]},
  "photos": [{"id": "rooftop-cheers", "cut_sides": ["left", "right"], "focal_source": "saliency",
              "subject": "Two hands clink Lime Ginger and Blood Orange Yuzu cans on a rooftop", "alt": "...", ...}]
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
| [`typeset.py`](pasteup/typeset.py) | Fonts with variable axes, fitting text to a box, wrapping it around a photo |
| [`slides.py`](pasteup/slides.py), [`render.py`](pasteup/render.py), [`debug.py`](pasteup/debug.py) | The six layouts, drawing, the debug view |

Runtime dependencies are Pillow and NumPy; the Anthropic SDK is an optional extra. No OpenCV, no SciPy, no ML model download: Vision ships with macOS.

## Tests

`pytest`: 37 tests, about 35 seconds. Cut detection on synthetic masks (a wisp touching the edge isn't a cut; spans are right), the implied bottom cut, the keyed fallback on plain and busy backgrounds, the transform against a rendered marker pixel at three angles, the solver on synthetic photos (every cut hidden at full size, the type box clear, the same layout for the same seed, a clear error when no photo can go on the cover), typesetting (shrink, overflow messages, wrapping around an occupied region), the copy step (schema, each validation message, the repair turn and what it says, a second failure, record then replay, a replay naming what changed, the OpenRouter request and response, the Anthropic adapter with a stub client, a refusal), and end to end: a sample deck from its recording, twice, with identical cover placements. CI runs the tests on Linux, where Vision isn't available, then builds the gallery the same way.

## Limits

- **Cutouts need a Mac for new photos.** Apple Vision runs on macOS 14 and later. Elsewhere, pasteup uses masks already cached next to the photos (the samples ship theirs), photos that already have transparency, the keyed fallback (plain studio backgrounds only), or the photo whole as a print.
- **Occlusion inside a photo is only handled for people.** A subject hidden behind something inside its photo ends in an edge pasteup can't see. People get the implied bottom cut; a product half-hidden behind a cup does not.
- **Six fixed slide types.** The cover is solved; the inner slides are rule-based layouts that place photos by their cuts and wrap text around them. A preset chooses which slides and in what order, not new layouts.
- **The safe area is an estimate.** The margins are a judgment of where TikTok's photo mode draws its overlays at 1080x1920, not a published spec or a measurement; check a draft in the app.
- **The sample copy is one run per deck.** Three recorded decks show the pipeline works end to end with a real model. They don't measure copy quality across briefs; review a deck before it goes out.
- **The OpenRouter provider is tested against response fixtures**, not run live: there was no key to run it with.
- **Generation only.** No posting, no scheduling, no account handling.

## Sample data and credits

The sample brands (Dew Theory, Hearthwood Coffee, Tangent) are the author's own showcase stores, and their photos were generated for those stores in Google Flow. The people in them aren't real. Fonts are Fraunces, Inter, Instrument Serif, Anton, JetBrains Mono and Caveat (SIL Open Font License) and Permanent Marker (Apache 2.0); their licenses are in [`pasteup/fonts/licenses/`](pasteup/fonts/licenses).

MIT license. Built by [Isaiah Bjorklund](https://isaiahbjork.com).
