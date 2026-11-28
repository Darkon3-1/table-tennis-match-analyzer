"""Which of the opponent's stroke candidates are real hits.

python opp_check.py <run_dir> [--hand right] [--model M.onnx]

The opponent's candidates (strokes_opp.json) are fast hand movements from pose alone: no AI check looks at them.
Match 2, 19 Nov 2026 (all 50 candidates checked frame by frame): only 21 were hits. The rest were the opponent
waiting at the edge of the picture with only a hand and racket in view while the player served (21), handling the
ball (picking it up, throwing it across), the follow-through after a hit, and the tracking jumping to someone at the
side of the court.

Per candidate, from t - BALL_PRE to t + BALL_POST (the trained ball model on a square around the racket hand):
  ball_near / near_fast  frames with the ball within reach of the racket hand / of those, the ball moving at least
                         FAST_H picture heights a second (a ball lying on the floor or held in the hand doesn't)
  in_crop / crop_fast    the same anywhere in the square
  body       how visible the opponent's head and shoulders are (0-1): a hand alone at the frame edge is not someone
             playing a stroke
  size       the person's height against the opponent's usual height: the tracking jumping to someone further away
             (a spectator, a player at the side) shows as a much smaller person
  speed      the hand's peak speed (strokes.py)
A candidate is a hit when
  - the video saw the ball held in the free hand before it (tosses_opp.json, pipeline/tosses.py): a serve, whose toss
    often leaves the square; or
  - the ball comes to the racket (ball_near >= 1); or
  - the opponent is in view (body, size) and a moving ball is around (crop_fast >= 1: a ball lying by a seated or
    walking player doesn't count), or they swing at full speed (SWING_MIN-SWING_MAX: the far ball is often too small
    and fast to be seen; faster than SWING_MAX is the tracking jumping between people).
Checked frame by frame (22 Nov 2026): match 2, 19 Nov (opponent at the frame edge, all 50 candidates): 18 of 21 hits
kept, 22 of 29 others dropped (left: ball handling with the ball in the hand, 1 toss misread); Person 12 vs Person 13
(match 10, opponent in full view at the far end, the 21 candidates an earlier version dropped): all 7 hits kept, 10
of 14 others dropped. Tried and not used: requiring the ball at the racket to move fast (lost slow push receives, kept
thrown balls) and a "follow-through" rule (no player hit between two opponent hits: it dropped real hits whenever
the player's own stroke had been missed).

Writes <run_dir>/opp_check.json {"version", "checked", "strokes": [{"t", "hit", "why", "ball_near", "near_fast",
"in_crop", "crop_fast", "body", "size", "speed"}]} and marks the dropped ones in classes_opp.json ("is_stroke": false,
"not_stroke_why"), which the report's opponent counts, the serve step (points.py) and the AI context read.
"""
import argparse, math, sys
from pathlib import Path

import numpy as np

import cvcommon as cc

BALL_PRE, BALL_POST = 0.25, 0.3
BODY_MIN = 0.6           # head and shoulders keypoints at least this confident somewhere around the candidate
SIZE_MIN = 0.5           # the person at least this share of the opponent's median height
FAST_H = 0.4             # picture heights per second: a ball in play (a held or lying ball moves far less)
SWING_MIN, SWING_MAX = 3.0, 10.0   # hand peak speed (body heights / s) of a full swing; above it the tracking jumped
MIN_CONF = 0.3


def body_visible(dense, t):
    best = 0.0
    for k in range(len(dense.t)):
        if abs(dense.t[k] - t) <= 0.25:
            kp = dense.kp[k]
            best = max(best, float(min(kp[0:5, 2].max(), kp[5:7, 2].max())))
    return round(best, 2)


def hand_point(dense, k, hand):
    """The racket wrist, else the other wrist, else the middle of the box."""
    wj, oj = (cc.RWR, cc.LWR) if hand == "right" else (cc.LWR, cc.RWR)
    kp, box = dense.kp[k], dense.box[k]
    for j in (wj, oj):
        if kp[j, 2] >= cc.MINC:
            return kp[j, :2]
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


def ball_counts(pts, H):
    """pts: [(t, x, y, near the hand)] of the best ball per frame -> (near, near_fast, in_crop, crop_fast)."""
    fast = [False] * len(pts)
    for i in range(1, len(pts)):
        (ta, xa, ya, _), (tb, xb, yb, _) = pts[i - 1], pts[i]
        if 0 < tb - ta <= 0.07 and math.hypot(xb - xa, yb - ya) / (tb - ta) >= FAST_H * H:
            fast[i - 1] = fast[i] = True
    return (sum(1 for p in pts if p[3]), sum(1 for p, q in zip(pts, fast) if p[3] and q), len(pts), sum(fast))


def verdicts(feats, serves=()):
    """feats: [{"t", "near_fast", "crop_fast", "body", "size", "speed"}] -> the same with "hit" and "why". serves:
    candidate times the video saw a serve before (tosses_opp.json)."""
    out = []
    serves = {round(s, 2) for s in serves}
    for f in feats:
        f = dict(f)
        in_view = f["body"] >= BODY_MIN and (f.get("size") or 0) >= SIZE_MIN
        if round(f["t"], 2) in serves:
            f.update(hit=True, why="a serve: the ball was held in the free hand before it")
        elif f.get("near_fast") is None:                   # not measured (no pose / unreadable): kept, as before
            f.update(hit=True, why="not checked")
        elif f["ball_near"] >= 1:       # not near_fast: a slow push receive moved too little, a thrown ball enough
            f.update(hit=True, why="the ball comes to the racket")
        elif in_view and f["crop_fast"] >= 1:
            f.update(hit=True, why="in view with the ball in play around them")
        elif in_view and SWING_MIN <= (f.get("speed") or 0) <= SWING_MAX:
            f.update(hit=True, why="a full swing in view (the ball not seen)")
        elif not in_view:
            f.update(hit=False, why="only part of the opponent in the picture (or someone else) and no ball at the racket")
        else:
            f.update(hit=False, why="no ball in play at the racket and no full swing (waiting, walking, picking up the ball)")
        out.append(f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--hand", default="right"); ap.add_argument("--model", default=None)
    a = ap.parse_args()
    run = Path(a.run)
    cands = sorted(s["t"] for s in (cc.load_json(run / "strokes_opp.json", []) or []))
    out_path = run / "opp_check.json"
    model = a.model
    if model is None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        try:
            from app.worker import active_ball_model
            model = active_ball_model()
        except Exception:
            model = None
    if not cands or not (run / "dense_opp.jsonl").exists() or not model or not Path(str(model)).exists():
        cc.write_json(out_path, {"version": 1, "checked": 0, "strokes": []})
        print("opp_check: nothing to check (no opponent strokes, pose or ball model)"); return
    from ball_model import ModelDetector
    det = ModelDetector(str(model), "auto")
    m = cc.meta(run); W, H = m["W"], m["H"]
    dense = cc.Dense(run, "dense_opp.jsonl")
    med_h = float(np.median(dense.box[:, 3] - dense.box[:, 1])) if len(dense.t) else 0.0
    speed = {round(s["t"], 3): s.get("peak_speed") for s in (cc.load_json(run / "strokes_opp.json", []) or [])}
    feats = []
    for t in cands:
        f = {"t": round(t, 3), "ball_near": None, "near_fast": None, "in_crop": None, "crop_fast": None,
             "body": body_visible(dense, t), "size": None, "speed": speed.get(round(t, 3))}
        k = dense.near(t, 0.15)
        if k is not None:
            box = dense.box[k]; bh = float(box[3] - box[1])
            f["size"] = round(bh / med_h, 2) if med_h else None
            w = hand_point(dense, k, a.hand)
            reach = max(0.55 * bh, 0.12 * H)
            side = 1.6 * reach
            x0, y0 = max(0, w[0] - side), max(0, w[1] - side)
            crop = (int(x0), int(y0), int(min(W, w[0] + side) - x0), int(min(H, w[1] + side) - y0))
            pts = []
            try:
                for tt, im in cc.frames(m["video"], max(0, t - BALL_PRE), t + BALL_POST, fps=None, crop=crop, W=W, H=H):
                    bs = [(sc, bx + crop[0], by + crop[1]) for bx, by, bw, bhh, sc in det.boxes(im) if sc >= MIN_CONF]
                    if bs:
                        sc, x, y = max(bs)
                        pts.append((tt, x, y, math.hypot(x - w[0], y - w[1]) <= reach))
                near, near_fast, in_crop, crop_fast = ball_counts(pts, H)
                f.update(ball_near=near, near_fast=near_fast, in_crop=in_crop, crop_fast=crop_fast)
            except Exception as e:                       # an unreadable stretch: the candidate stays as it was
                print(f"(opp_check at {t:.2f}: {e})", flush=True)
        feats.append(f)
    tosses = [x["t"] for x in (cc.load_json(run / "tosses_opp.json", {}) or {}).get("serves", [])]
    res = verdicts(feats, tosses)
    cc.write_json(out_path, {"version": 1, "checked": len(res), "strokes": res}, indent=1)
    drop = {round(r["t"], 2): r["why"] for r in res if not r["hit"]}
    cls = cc.load_json(run / "classes_opp.json", None)
    if cls:
        for c in cls:
            why = drop.get(round(c["t"], 2))
            if why:
                c["is_stroke"] = False; c["not_stroke_why"] = why
            else:
                c.pop("not_stroke_why", None)
                if c.get("is_stroke") is False:
                    c.pop("is_stroke")
        cc.write_json(run / "classes_opp.json", cls, indent=1)
    print(f"opp_check: {len(res) - len(drop)} of {len(res)} opponent strokes are hits; {len(drop)} dropped")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
