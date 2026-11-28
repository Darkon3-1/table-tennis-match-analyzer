"""How the camera sees the player, per moment, from the pose keypoints.

In a match the players change ends after every game, so a fixed camera sees a player from in front in one game and
from behind in the next (and side-on for a camera at the side of the table). Everything that depends on the view --
forehand vs backhand from the pose, which arm the camera can see, camera tips -- is decided per moment or per
stretch with these, never once for the whole video.

frame_view(kp)        "front" (face seen: both eyes, nose between the shoulders), "back" (no face, shoulders wide),
                      "side" (shoulders overlap), "diag" (in between), or None (too little of the body seen)
stretches(ts, views)  [{"t0", "t1", "view"}]: the main view per stretch, smoothed over ~10 s so single frames and a
                      turn of the head don't split them; a new stretch starts where the main view changes for good
"""
import numpy as np

MINC = 0.35


def frame_view(kp):
    k = np.asarray(kp, float)
    if min(k[5][2], k[6][2], k[11][2], k[12][2]) < 0.4:
        return None
    sw = abs(k[5][0] - k[6][0])
    tl = abs((k[5][1] + k[6][1]) / 2 - (k[11][1] + k[12][1]) / 2)
    if tl <= 1:
        return None
    r = sw / tl
    face = k[0][2] >= 0.5 and min(k[1][2], k[2][2]) >= 0.5
    if face and abs(k[0][0] - (k[5][0] + k[6][0]) / 2) < 0.35 * max(sw, 1.0) and r >= 0.35:
        return "front"
    if r < 0.35:
        return "side"
    if k[0][2] < MINC and max(k[1][2], k[2][2]) < MINC:
        return "back"
    return "diag"


def stretches(ts, views, window=10.0, min_len=15.0):
    """Main view per stretch. Front and back are what a change of ends swaps; side and diagonal frames count for
    whichever of the two they sit between, unless a stretch has hardly any front or back frames."""
    pts = [(float(t), v) for t, v in zip(ts, views) if v]
    if not pts:
        return []
    t0, t1 = pts[0][0], pts[-1][0]
    edges = np.arange(t0, t1 + window, window)
    raw = []
    for a in edges:
        vs = [v for t, v in pts if a <= t < a + window]
        if not vs:
            continue
        n = {x: vs.count(x) for x in ("front", "back", "side", "diag")}
        if n["front"] + n["back"] >= 0.25 * len(vs):
            main = "front" if n["front"] >= n["back"] else "back"
        else:
            main = "side" if n["side"] >= n["diag"] else "diag"
        raw.append([a, min(a + window, t1), main])
    out = []
    for a, b, v in raw:
        if out and out[-1][2] == v:
            out[-1][1] = b
        else:
            out.append([a, b, v])
    # a short stretch between two of the same view is a moment, not a change of ends: merge it
    i = 1
    while i < len(out) - 1:
        if out[i][1] - out[i][0] < min_len and out[i - 1][2] == out[i + 1][2]:
            out[i - 1][1] = out[i + 1][1]; del out[i:i + 2]
        else:
            i += 1
    # a short stretch at the start or the end is a moment too (match 2: 19 Nov 2026: the last 2 s read "diagonal" as
    # he turned, and the report said the view changed - the camera never moved): it joins its neighbour
    if len(out) > 1 and out[-1][1] - out[-1][0] < min_len:
        out[-2][1] = out[-1][1]; out.pop()
    if len(out) > 1 and out[0][1] - out[0][0] < min_len:
        out[1][0] = out[0][0]; out.pop(0)
    return [{"t0": round(a, 1), "t1": round(b, 1), "view": v} for a, b, v in out]


def view_at(sts, t):
    for s in sts:
        if s["t0"] - 0.5 <= t <= s["t1"] + 0.5:
            return s["view"]
    return min(sts, key=lambda s: min(abs(t - s["t0"]), abs(t - s["t1"])))["view"] if sts else None


NAMES = {"front": "from in front", "back": "from behind", "side": "side-on", "diag": "diagonally"}


def mmss(t):
    return f"{int(t // 60)}:{int(t % 60):02d}"


def describe(sts):
    """'from in front 0:00-4:10, from behind 4:10-8:20, ...' (the views in time order)."""
    return ", ".join(f"{NAMES.get(s['view'], s['view'])} {mmss(s['t0'])}-{mmss(s['t1'])}" for s in sts)
