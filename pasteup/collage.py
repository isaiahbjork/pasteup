"""The collage solver: where each photo goes on the cover, and in what order.

The layout is a search over (height, cx, cy, angle, z) for 3 to 5 photos. Hard
constraints decide what is allowed; an energy decides what looks best among the
allowed layouts. Both are measured on subject masks rendered at 1/5 scale, and
the winner is checked again at full size.

Hard constraints (a layout that breaks one is never chosen over one that doesn't):

- Every cut edge is hidden: each sample point on a frame cut is off the slide or
  under a photo that sits higher in the stack.
- The type is clear: no subject pixel inside the cover's type boxes.
- Faces and focal regions stay visible: at most 10% of their points hidden.
- Nothing is buried: each photo keeps at least 35% of its area visible.
- No upscaling: no photo drawn taller than 1.3x its own pixels.

Energy (lower is better), weights in `Weights`:

- balance:   visual weight (area x contrast with the paper) centred left-right.
- gap:       the collage's skyline reaches up to the type, with no empty paper between.
- coverage:  the band under the type is mostly filled.
- overlap:   neighbours touch (a collage, not a row of stickers) without burying each other.
- hierarchy: the hero photo is the biggest and sits on top.
- offslide:  photos stay on the slide (a product bleeding off the bottom loses its label);
             photos with a cut are allowed to run off on that side.
- variety:   not every photo in the group is a face.
- tilt, rhythm: tilts near the preset's target, and neighbours whose tops don't line up.

Search: score every candidate trio (or quartet) briefly, anneal the best three
for longer, then repair: if a cut is still showing, slide in a cover plate (an
uncut photo over the cut); if that fails, report which photo and which side.
Everything is seeded, so the same photos, text and seed give the same layout.
"""

from __future__ import annotations

import itertools
import math
import random
import zlib
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from .geometry import Item, Placement, Rect, paste_mask, top_left
from .raster import erode

F = 0.2  # solver resolution: 1080x1920 becomes 216x384
PENALTY = 20.0


@dataclass
class Frame:
    width: int
    height: int
    keep_out: list[Rect]  # the cover's type, already padded
    band_top: float  # where the collage band starts (just under the type)
    paper_lightness: float = 1.0
    bleed: float = 3.0  # a cut this close to the slide edge counts as off the slide


@dataclass
class Weights:
    balance: float = 4.0
    gap: float = 1.6
    coverage: float = 1.2
    overlap: float = 1.0
    hierarchy: float = 1.0
    tilt: float = 0.4
    rhythm: float = 0.3
    offslide: float = 1.2
    variety: float = 1.0
    tilt_target: float = 2.0  # preferred |angle| in degrees; a preset setting, not a weight


@dataclass
class ItemReport:
    id: str
    visible: float  # share of the photo's area visible on the slide
    focal_hidden: float
    cut_points: int
    cuts_showing: int


@dataclass
class Report:
    energy: dict[str, float]
    violations: dict[str, float]
    total: float
    feasible: bool
    items: list[ItemReport] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "feasible": self.feasible,
            "total": round(self.total, 5),
            "energy": {k: round(v, 5) for k, v in self.energy.items()},
            "violations": {k: round(v, 5) for k, v in self.violations.items()},
            "items": [asdict(i) | {"visible": round(i.visible, 3), "focal_hidden": round(i.focal_hidden, 3)} for i in self.items],
        }


@dataclass
class Layout:
    placements: list[Placement]
    report: Report
    notes: list[str]
    seed: int

    def ordered(self) -> list[Placement]:
        """Back to front."""
        return sorted(self.placements, key=lambda p: p.z)

    def to_dict(self) -> dict:
        return {
            "seed": self.seed,
            "placements": [p.to_dict() for p in self.ordered()],
            "report": self.report.to_dict(),
            "notes": self.notes,
        }


class InfeasibleLayout(Exception):
    pass


def weight_density(item: Item, paper_lightness: float) -> float:
    """How heavy a photo reads on this paper: contrast in lightness plus colour."""
    f = item.feat
    return float(np.clip(0.25 + 0.8 * abs(f.lightness - paper_lightness) + 0.9 * f.chroma, 0.25, 1.6))


def _pixels(pts: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = shape
    px = np.floor(pts[:, 0] * F).astype(int)
    py = np.floor(pts[:, 1] * F).astype(int)
    on = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    return np.clip(px, 0, w - 1), np.clip(py, 0, h - 1), on


def evaluate(state: list[Placement], items: dict[str, Item], frame: Frame, weights: Weights, hero: str | None) -> Report:
    H, W = round(frame.height * F), round(frame.width * F)
    above = np.zeros((H, W), bool)
    above_core = above  # eroded by one solver pixel, so a cut "under" an edge isn't counted as hidden
    placed: dict[str, np.ndarray] = {}
    reports: list[ItemReport] = []
    cuts_showing = cuts_total = 0
    focal_pen = buried_pen = offslide = cut_distance = 0.0
    xs = np.arange(W)
    mass = mass_x = 0.0

    for p in sorted(state, key=lambda q: -q.z):  # top of the stack first
        it = items[p.id]
        m = it.mask(p, F)
        x, y = top_left(m.shape, p, F)
        on_canvas = paste_mask(above, m, x, y)
        area = max(1, int(m.sum()))
        vis = on_canvas & ~above
        vis_frac = float(vis.sum()) / area
        buried_pen += max(0.0, 0.35 - vis_frac)
        off = 1.0 - float(on_canvas.sum()) / area
        offslide += off * (0.35 if it.feat.cuts else 1.0)

        d = weight_density(it, frame.paper_lightness)
        col = vis.sum(axis=0)
        mass += d * float(col.sum())
        mass_x += d * float(col @ xs)

        n_show = 0
        if len(it.cut_points):
            pts = it.to_canvas(p, it.cut_points)
            b = frame.bleed
            inside = (pts[:, 0] > b) & (pts[:, 0] < frame.width - b) & (pts[:, 1] > b) & (pts[:, 1] < frame.height - b)
            px, py, _ = _pixels(pts, (H, W))
            showing = inside & ~above_core[py, px]
            n_show = int(showing.sum())
            cuts_showing += n_show
            cuts_total += len(pts)
            if n_show:
                # how far each showing point is from the slide edge its cut faces: a slope
                # for the search to follow, where a bare count would be flat until the edge
                far = np.select(
                    [it.cut_side_codes == 0, it.cut_side_codes == 1, it.cut_side_codes == 2],
                    [pts[:, 0] / frame.width, 1 - pts[:, 0] / frame.width, pts[:, 1] / frame.height],
                    1 - pts[:, 1] / frame.height,
                )
                cut_distance += float(far[showing].sum())

        fp = it.to_canvas(p, it.focal_points)
        px, py, on = _pixels(fp, (H, W))
        focal_hidden = 1.0 - float((on & ~above[py, px]).mean())
        focal_pen += max(0.0, focal_hidden - 0.10)

        reports.append(ItemReport(p.id, vis_frac, focal_hidden, len(it.cut_points), n_show))
        placed[p.id] = on_canvas
        above = above | on_canvas
        above_core = erode(above, 1)

    union = above
    text_hit = 0.0
    for r in frame.keep_out:
        x0, y0 = max(0, int(r.x0 * F)), max(0, int(r.y0 * F))
        x1, y1 = min(W, math.ceil(r.x1 * F)), min(H, math.ceil(r.y1 * F))
        if x1 > x0 and y1 > y0:
            text_hit += float(union[y0:y1, x0:x1].mean())
    outside = sum(1.0 for p in state if not (0 <= p.cx <= frame.width and 0 <= p.cy <= frame.height * 1.25))
    upscale = sum(max(0.0, p.height / items[p.id].max_height - 1.0) for p in state)

    violations = {
        "cuts": (cuts_showing / max(1, cuts_total)) + 0.02 * cuts_showing + 2.0 * cut_distance / max(1, cuts_total),
        "type": 10.0 * text_hit,
        "focal": focal_pen,
        "buried": buried_pen,
        "outside": outside,
        "upscale": 10.0 * upscale,
    }

    band = round(frame.band_top * F)
    c0, c1 = round(0.08 * W), round(0.92 * W)
    cols = union[:, c0:c1]
    has = cols.any(axis=0)
    sky = np.where(has, cols.argmax(axis=0), H)
    gap = float(np.clip(sky - band, 0, None).mean()) / H
    coverage = float(union[band:].mean()) if band < H else 0.0

    by_x = sorted(state, key=lambda q: q.cx)
    overlap = rhythm = 0.0
    for a, b in zip(by_x, by_x[1:]):
        ma, mb = placed[a.id], placed[b.id]
        o = float((ma & mb).sum()) / max(1.0, min(ma.sum(), mb.sum()))
        overlap += (max(0.0, 0.04 - o) / 0.04) ** 2 * 0.15 + max(0.0, o - 0.35) ** 2 * 4.0
        ta = a.cy - a.height / 2
        tb = b.cy - b.height / 2
        if abs(ta - tb) < 0.03 * frame.height:
            rhythm += 1.0

    hierarchy = 0.0
    if hero and hero in items:
        hp = next(p for p in state if p.id == hero)
        others = [p for p in state if p.id != hero]
        if others:
            biggest = max(o.height for o in others)
            hierarchy += max(0.0, 1.1 * biggest - hp.height) / frame.height
            hierarchy += 0.04 * sum(1 for o in others if o.z > hp.z)

    faces = sum(1 for p in state if items[p.id].feat.focal_source == "face")
    centre_x = (mass_x / mass) / W if mass else 0.5
    energy = {
        "balance": weights.balance * (centre_x - 0.5) ** 2,
        "gap": weights.gap * gap,
        "coverage": weights.coverage * max(0.0, 0.62 - coverage),
        "overlap": weights.overlap * overlap,
        "hierarchy": weights.hierarchy * hierarchy,
        "offslide": weights.offslide * offslide / len(state),
        "variety": weights.variety * 0.2 * max(0, faces - 1),
        "tilt": weights.tilt * sum(((abs(p.angle) - weights.tilt_target) / 12.0) ** 2 for p in state) / len(state),
        "rhythm": weights.rhythm * 0.05 * rhythm,
    }
    v_total = sum(violations.values())
    feasible = cuts_showing == 0 and text_hit == 0 and focal_pen == 0 and buried_pen == 0 and outside == 0 and upscale == 0
    total = sum(energy.values()) + PENALTY * v_total
    return Report(energy, violations, total, feasible, reports)


def _better(a: Report, b: Report) -> bool:
    if a.feasible != b.feasible:
        return a.feasible
    return a.total < b.total


def _propose(state: list[Placement], rng: random.Random, T: float, frame: Frame, items: dict[str, Item]) -> list[Placement]:
    s = list(state)
    i = rng.randrange(len(s))
    p = s[i]
    r = rng.random()
    if r < 0.33:
        p = replace(p, cx=min(1.2 * frame.width, max(-0.2 * frame.width, p.cx + rng.gauss(0, 70 * T + 6))))
    elif r < 0.58:
        p = replace(p, cy=min(1.3 * frame.height, max(frame.band_top, p.cy + rng.gauss(0, 60 * T + 5))))
    elif r < 0.8:
        h = p.height * math.exp(rng.gauss(0, 0.09 * T + 0.01))
        p = replace(p, height=min(0.74 * frame.height, items[p.id].max_height, max(0.18 * frame.height, h)))
    elif r < 0.92:
        p = replace(p, angle=max(-10.0, min(10.0, p.angle + rng.choice((-2.0, -1.0, 1.0, 2.0)))))
    else:
        j = rng.randrange(len(s))
        if j != i:
            s[j] = replace(s[j], z=p.z)
            p = replace(p, z=state[j].z)
    s[i] = p
    return s


def anneal(state, items, frame, weights, hero, rng, iters, t0=1.0, t1=0.02):
    cur = state
    cur_r = evaluate(cur, items, frame, weights, hero)
    best, best_r = cur, cur_r
    for k in range(iters):
        T = t0 * (t1 / t0) ** (k / max(1, iters - 1))
        cand = _propose(cur, rng, T, frame, items)
        r = evaluate(cand, items, frame, weights, hero)
        d = r.total - cur_r.total
        if d < 0 or rng.random() < math.exp(-d / (0.04 * T)):
            cur, cur_r = cand, r
            if _better(r, best_r):
                best, best_r = cand, r
    return best, best_r


def side_preference(it: Item) -> int:
    s = it.feat.cut_sides()
    return (-1 if "left" in s else 0) + (1 if "right" in s else 0)


def eligible(it: Item, width: int = 1080) -> tuple[bool, str]:
    """Can this photo go in the cover collage at all?"""
    sides = it.feat.cut_sides()
    if it.kind != "cutout":
        return False, "no clean subject cutout"
    if "top" in sides:
        return False, "cut by the top of its frame; the type sits above the collage, so that edge can't be hidden"
    if not 0.45 <= it.feat.aspect <= 2.8:
        return False, f"aspect {it.feat.aspect:.2f} is too extreme for the collage"
    if {"left", "right"} <= sides:
        need = (width + 8) * it.feat.aspect / it.h
        if need > 1.3:
            return False, f"cut on both sides, so it must span the slide, which would mean enlarging it {need:.2f}x (the cap is 1.3x)"
    return True, ""


def _rank(it: Item, hero: str | None) -> float:
    f = it.feat
    return (2.0 if it.id == hero else 0.0) + (0.6 if f.focal_source == "face" else 0.0) + 0.5 * f.chroma + 0.3 * f.fill


def initial_state(group: list[Item], frame: Frame, hero: str | None, rng: random.Random) -> list[Placement]:
    W, Hc = frame.width, frame.height
    band_h = Hc - frame.band_top
    neutral = sorted([g for g in group if side_preference(g) == 0], key=lambda g: g.id != hero)
    left = [g for g in group if side_preference(g) < 0]
    right = [g for g in group if side_preference(g) > 0]
    # hero in the middle of the neutral ones
    mid = neutral[1:][: len(neutral[1:]) // 2] + neutral[:1] + neutral[1:][len(neutral[1:]) // 2 :]
    order = left + mid + right
    n = len(order)
    out = []
    for i, it in enumerate(order):
        is_hero = it.id == hero or (hero is None and i == n // 2)
        h = min(0.66 * Hc, it.max_height, max(0.22 * Hc, (0.78 if is_hero else 0.6) * band_h))
        w = h / it.feat.aspect
        sides = it.feat.cut_sides()
        if {"left", "right"} <= sides:
            h = min(it.max_height, max(h, 1.12 * W * it.feat.aspect))
            w = h / it.feat.aspect
            cx = W / 2
        elif "left" in sides:
            cx = 0.38 * w
        elif "right" in sides:
            cx = W - 0.38 * w
        else:
            cx = W * (i + 0.5) / n
        cy = Hc - 0.42 * h
        z = n - abs(i - (n - 1) / 2) * 2 + (2 if is_hero else 0)
        if {"left", "right"} <= sides:
            z = -1
        out.append(Placement(it.id, h, cx, cy, rng.choice((-4.0, -2.0, 2.0, 4.0)), int(round(z))))
    zs = sorted(out, key=lambda p: (p.z, p.id))
    return [replace(p, z=rank) for rank, p in enumerate(zs)]


def solve(
    items: list[Item],
    frame: Frame,
    *,
    count: int = 3,
    hero: str | None = None,
    seed: int = 0,
    weights: Weights | None = None,
    quick_iters: int = 160,
    long_iters: int = 1100,
    avoid: frozenset[str] = frozenset(),
) -> Layout:
    """Find the cover layout. `avoid`: photos already on the inner slides, left out when the rest suffice."""
    weights = weights or Weights()
    by_id = {it.id: it for it in items}
    notes: list[str] = []

    pool = []
    for it in items:
        ok, why = eligible(it, frame.width)
        if ok:
            pool.append(it)
        else:
            notes.append(f"{it.id}: left out of the cover, {why}")
    if len(pool) < count:
        raise InfeasibleLayout(
            f"the cover needs {count} photos with clean cutouts, found {len(pool)}: "
            + ", ".join(it.id for it in pool)
        )
    if hero and hero not in {it.id for it in pool}:
        notes.append(f"hero {hero} is not eligible for the cover; choosing one from the photos")
        hero = None
    ranked = sorted(pool, key=lambda it: (-_rank(it, hero), it.id))
    hero = hero or ranked[0].id
    head = by_id[hero]
    others = [it for it in ranked if it.id != hero]
    fresh = [it for it in others if it.id not in avoid]

    def search(rest: list[Item]) -> tuple[Report, int, list[Placement]]:
        """Every group of `count` with the hero from `rest` (at most six photos), annealed."""
        trials = []
        for combo in itertools.combinations(rest, count - 1):
            group = [head, *combo]
            key = zlib.crc32(("|".join(sorted(g.id for g in group)) + f"#{seed}").encode())
            rng = random.Random(key)
            start = initial_state(group, frame, hero, rng)
            best, rep = anneal(start, by_id, frame, weights, hero, rng, quick_iters)
            trials.append((rep.feasible, -rep.total, key, best, rep))
        trials.sort(key=lambda t: (not t[0], -t[1], t[2]))
        notes.append(f"scored {len(trials)} groups of {count} around hero {hero}")
        finals = []
        for feasible, neg, key, state, rep in trials[:3]:
            rng = random.Random(key ^ 0x9E3779B9)
            best, r = anneal(state, by_id, frame, weights, hero, rng, long_iters, t0=0.6)
            finals.append((r, key, best))
        finals.sort(key=lambda t: (not t[0].feasible, t[0].total, t[1]))
        return finals[0]

    used = [it for it in others if it.id in avoid]
    if len(fresh) >= count - 1 and used:
        # photos already on the inner slides come in only when the rest can't make a clean
        # cover, and then one at a time, so the cover repeats as little of the deck as it can
        notes.append(f"first without the {len(used)} photo(s) already used inside the deck")
        rep, key, state = search(fresh[:6])
        for k in range(1, min(len(used), 2) + 1):
            if rep.feasible:
                break
            notes.append(f"no clean cover yet; adding {used[k - 1].id} from inside the deck")
            r2, k2, s2 = search(fresh[: max(count - 1, 6 - k)] + used[:k])
            if _better(r2, rep):
                rep, key, state = r2, k2, s2
        if not rep.feasible:
            notes.append("still no clean cover; searching every photo")
            r2, k2, s2 = search(others[:6])
            if _better(r2, rep):
                rep, key, state = r2, k2, s2
    else:
        rep, key, state = search(others[:6])

    if not rep.feasible and rep.violations["cuts"] > 0:
        state, rep = _cover_plate(state, rep, pool, by_id, frame, weights, hero, key, notes, long_iters)

    if not rep.feasible:
        notes.append("no layout met every constraint; this is the closest one: " + describe(rep))
    return Layout(state, rep, notes, seed)


def _cover_plate(state, rep, pool, by_id, frame, weights, hero, key, notes, iters):
    """Slide an uncut photo over a cut that is still showing."""
    used = {p.id for p in state}
    victims = [r for r in rep.items if r.cuts_showing]
    plates = [it for it in pool if it.id not in used and not it.feat.cuts]
    victim = victims[0]
    vp = next(p for p in state if p.id == victim.id)
    pts = by_id[victim.id].to_canvas(vp, by_id[victim.id].cut_points)
    target = pts.mean(axis=0)
    best_state, best_rep = state, rep
    for plate in plates[:3]:
        top = max(p.z for p in state)
        new = [replace(p, z=p.z) for p in state]
        h = 0.3 * frame.height
        h = min(h, plate.max_height)
        new.append(Placement(plate.id, h, float(target[0]), float(max(frame.band_top + h / 2, target[1])), 3.0, top + 1))
        rng = random.Random(key ^ zlib.crc32(plate.id.encode()))
        s2, r2 = anneal(new, by_id, frame, weights, hero, rng, iters // 2, t0=0.5)
        if _better(r2, best_rep):
            best_state, best_rep = s2, r2
        if r2.feasible:
            notes.append(f"{victim.id}'s cut edge was still showing; {plate.id} now covers it")
            break
    return best_state, best_rep


def describe(rep: Report) -> str:
    parts = []
    for r in rep.items:
        if r.cuts_showing:
            parts.append(f"{r.cuts_showing} of {r.cut_points} cut points of {r.id} showing")
        if r.focal_hidden > 0.1:
            parts.append(f"{r.focal_hidden:.0%} of {r.id}'s focal region hidden")
        if r.visible < 0.35:
            parts.append(f"{r.id} only {r.visible:.0%} visible")
    if rep.violations.get("type", 0) > 0:
        parts.append("a photo touches the type")
    return "; ".join(parts) or "constraints met"


def verify(layout: Layout, items: dict[str, Item], frame: Frame) -> dict[str, list[tuple[float, float, str | None]]]:
    """Full-size check of every cut point: (x, y, what hides it) where None means it shows."""
    order = layout.ordered()
    full = {}
    for p in order:
        it = items[p.id]
        sprite = it.sprite(p, 1.0)
        a = np.asarray(sprite)[:, :, 3] >= 128
        x, y = top_left(a.shape, p, 1.0)
        full[p.id] = (a, x, y)
    out: dict[str, list] = {}
    for i, p in enumerate(order):
        it = items[p.id]
        res = []
        for cx, cy in it.to_canvas(p, it.cut_points):
            b = frame.bleed
            if not (b < cx < frame.width - b and b < cy < frame.height - b):
                res.append((float(cx), float(cy), "off the slide"))
                continue
            hidden_by = None
            for q in order[i + 1 :]:
                a, x, y = full[q.id]
                lx, ly = int(cx) - x, int(cy) - y
                if 0 <= ly < a.shape[0] and 0 <= lx < a.shape[1] and a[ly, lx]:
                    hidden_by = q.id
                    break
            res.append((float(cx), float(cy), hidden_by))
        out[p.id] = res
    return out
