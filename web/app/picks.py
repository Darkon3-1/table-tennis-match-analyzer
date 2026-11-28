"""The "which one is you?" and look-alike screens (match.html, _pick.html): one picture per person with that person's
own Me / Not me / Opponent / Not sure choice, so a choice can't land on the wrong row or be two things at once.

  GET /matches/{mid}/pick/{gallery|cand}/{n}.jpg   person #n cut out of gallery.jpg / cand.jpg (owner only)

The pictures are cut from the composite on request and never stored, so deleting the composite (app/housekeeping.py,
video retention) removes them too. Where each person sits in the composite: the "tile" [x, y, w, h] that
pipeline/select_player.py records, or, for runs made before it did, found from the black gaps between the pictures.
The form posts one radio group per track (t<track id> = me / notme / opp; anything else = not sure); the old
me / notme / opp list fields still work (tests and older pages post them).
"""
import json, re
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response

router = APIRouter()
KINDS = {"gallery": ("gallery.json", "gallery.jpg"), "cand": ("similar.json", "cand.jpg")}
# composite layout from pipeline/select_player.py: (label band, picture height, gap below each row)
LAYOUT = {"gallery": (34, 260, 6), "cand": (28, 170, 6)}
CHOICES = ("me", "notme", "opp")


def setup(tpl):
    """Called once from main: the pick screens ask pick_tiles(m, kind) whether per-person pictures exist."""
    tpl.env.globals["pick_tiles"] = lambda m, kind: tiles(m, kind) is not None


async def _per_track(request: Request):
    f = await request.form()       # Starlette caches the parsed form, so the handler's Form() lists still work
    return {int(k[1:]): v for k, v in f.items() if re.fullmatch(r"t\d{1,9}", k) and v in CHOICES}


PER_TRACK = Depends(_per_track)


def merge(me, notme, opp, per):
    """The old list fields plus the per-person radios, as (me, notme, opp) lists. A person is never two things:
    'me' wins over everything (a wrong 'me' is caught on the confirm screen; a wrong 'not me' loses the player)."""
    pick = lambda c: {t for t, v in per.items() if v == c}
    me = set(me) | pick("me")
    return sorted(me), sorted((set(notme) | pick("notme")) - me), sorted((set(opp) | pick("opp")) - me)


def expand(m, ids):
    """Track ids chosen on the picture screen -> every track piece of those people: a card made of several pieces
    (pipeline/select_player.py people_groups, "tids") stands for all of them. Old screens map each id to itself."""
    ids = set(ids)
    try:
        cards = json.loads((Path(m["run_dir"]) / "gallery.json").read_text())
    except (OSError, ValueError, KeyError, TypeError):
        return sorted(ids)
    for c in cards:
        if c.get("tid") in ids:
            ids |= set(c.get("tids") or [])
    return sorted(ids)


def tiles(m, kind):
    """{n: (x, y, w, h)} of each person in the composite, or None (no composite, or its layout isn't recognised:
    the screen then shows the composite once with the choices below it)."""
    run = Path(m["run_dir"]) if m.get("run_dir") else None
    if not run or kind not in KINDS:
        return None
    info, img = run / KINDS[kind][0], run / KINDS[kind][1]
    try:
        return _tiles(str(info), str(img), kind, info.stat().st_mtime_ns, img.stat().st_mtime_ns)
    except OSError:
        return None


@lru_cache(maxsize=64)
def _tiles(info, img, kind, *_mtimes):
    try:
        people = json.loads(Path(info).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not people:
        return None
    if all(isinstance(p.get("tile"), list) and len(p["tile"]) == 4 for p in people):
        return {p["n"]: tuple(int(v) for v in p["tile"]) for p in people}
    try:
        return _scan(_read(img), kind, [p["n"] for p in people])
    except Exception:
        return None                    # an unexpected picture never breaks the page


def _read(img):
    import cv2, numpy as np
    return cv2.imdecode(np.fromfile(img, np.uint8), cv2.IMREAD_COLOR)   # fromfile: non-ASCII Windows paths


def _scan(im, kind, ns):
    """Older runs: rows have a fixed height; inside a row the pictures are separated by black columns (6 px between
    gallery pictures, 3 px between the start / middle / end shots of one look-alike and >= 11 px between look-alikes)."""
    import numpy as np
    band, pic, gap = LAYOUT[kind]
    pitch = band + pic + gap
    if im is None or im.shape[0] % pitch:
        return None
    out, ns = {}, list(ns)
    for r in range(im.shape[0] // pitch):
        y = r * pitch
        lit = (im[y + band:y + band + pic].max(axis=2) > 48).mean(axis=0) > 0.05   # a column with some picture in it
        runs, x = [], 0
        while x < len(lit):
            if lit[x]:
                x1 = x
                while x1 < len(lit) and lit[x1]:
                    x1 += 1
                if runs and x - runs[-1][1] <= 4:
                    runs[-1][1] = x1           # a narrow dark strip inside one picture or a look-alike's 3 px gaps
                else:
                    runs.append([x, x1])
                x = x1
            else:
                x += 1
        for x0, x1 in runs:
            if not ns:
                return None
            out[ns.pop(0)] = (x0, y, x1 - x0, band + pic)
    return out if not ns else None


@router.get("/matches/{mid}/pick/{kind}/{n}.jpg")
def tile_jpeg(request: Request, mid: int, kind: str, n: int):
    from . import main             # lazy: main imports this module while it is still loading
    m = main.own_match(main.need_user(request), mid)
    rect = (tiles(m, kind) or {}).get(n)
    if rect is None:
        raise HTTPException(404)
    import cv2
    im = _read(str(Path(m["run_dir"]) / KINDS[kind][1]))
    if im is None:
        raise HTTPException(404)
    x, y, w, h = rect
    ok, buf = cv2.imencode(".jpg", im[y:y + h, x:x + w], [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise HTTPException(404)
    return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=300"})
