"""Serves from the video: the ball held in the free hand, or tossed from it, just before a stroke.

python tosses.py <run_dir> [--who player|opponent] [--hand right] [--model M.onnx]

Before a serve the server stands with the ball on the open free hand, then tosses it; in a rally the ball is never
held at the hand. Per stroke candidate that starts after a pause (no candidate in the PAUSE_S before it), the
trained ball model looks at a crop around the person's upper body and the space above it, from PRE_S before the
stroke to POST_S before it:
  - held: the ball stays within HOLD_NEAR body heights of the free wrist for at least HOLD_S;
  - tossed: a ball track rises at least RISE_MIN body heights near-vertically (sideways drift under RISE_DRIFT of
    the rise), starting within RISE_WRIST body heights of the free wrist.
Measured on the Nov 2026 labels (eval/toss_probe.py + eval/toss_rules.py, 20 matches): see the constants.

Writes <run_dir>/tosses<_opp>.json: {"version": 1, "who", "checked": n, "serves": [{"t": stroke time, "held_s",
"rise", "why"}]}. Read by app/analyze.py (the AI check's hint and the serve labels) and pipeline/points.py.
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np

import cvcommon as cc

PRE_S, POST_S = 2.0, 0.15
PAUSE_S = 0.9            # a candidate this soon after another is mid-swing or mid-rally: not checked
OTHER_S = 1.2            # the other player hit this soon before: a rally stroke, not a serve (not checked)
# Nov 2026 labels (20 matches, eval/toss_tune.py): the ball held at the free wrist for >= 0.25 s was seen before 45% of
# serves and 5% of rally strokes / 9% of the moments the opponent served. A rising ball (the toss itself) added one
# serve in 91 but most of the false ones (rally balls rising after the bounce), so it is off (USE_RISE).
MIN_CONF = 0.12
HOLD_NEAR, HOLD_S, HOLD_GAP = 0.15, 0.25, 0.12
USE_RISE = False
RISE_MIN, RISE_DRIFT, RISE_N, RISE_WRIST = 0.1, 0.4, 4, 0.35


def wrist_track(dense, t0, t1, j):
    out = []
    for tt in np.arange(t0, t1, 0.05):
        k = dense.near(tt, 0.06)
        if k is not None and dense.kp[k, j, 2] >= cc.MINC:
            out.append((float(tt), float(dense.kp[k, j, 0]), float(dense.kp[k, j, 1])))
    return out


def wrist_at(wr, t):
    if not wr:
        return None
    k = min(range(len(wr)), key=lambda i: abs(wr[i][0] - t))
    return wr[k][1:] if abs(wr[k][0] - t) <= 0.08 else None


def held_s(dets, wr, bh):
    """Longest stretch the ball stays at the free wrist (in the hand, moving with it)."""
    best, start, last = 0.0, None, None
    for t, x, y, sc in sorted(dets):
        w = wrist_at(wr, t)
        if w is not None and math.hypot(x - w[0], y - w[1]) <= HOLD_NEAR * bh:
            if start is None or t - last > HOLD_GAP:
                start = t
            last = t; best = max(best, last - start)
    return best


def tracks_of(dets, bh):
    tracks = []
    for d in sorted(dets):
        best = None
        for tr in tracks:
            p = tr[-1]
            if 0 < d[0] - p[0] <= 0.12 and math.hypot(d[1] - p[1], d[2] - p[2]) <= 0.35 * bh:
                if best is None or math.hypot(d[1] - p[1], d[2] - p[2]) < math.hypot(d[1] - best[-1][1], d[2] - best[-1][2]):
                    best = tr
        if best is not None:
            best.append(d)
        else:
            tracks.append([d])
    return [t for t in tracks if len(t) >= 3]


def best_rise(dets, wr, bh):
    """(rise in body heights, drift, points) of the best near-vertical rise from the free hand, or None."""
    best = None
    for tr in tracks_of(dets, bh):
        ys = np.array([p[2] for p in tr]); ip = int(np.argmin(ys))
        if ip == 0:
            continue
        i0 = int(np.argmax(ys[:ip + 1])); rise = ys[i0] - ys[ip]
        if rise <= 0:
            continue
        drift = abs(tr[ip][1] - tr[i0][1]) / rise
        w = wrist_at(wr, tr[i0][0])
        if w is None or math.hypot(tr[i0][1] - w[0], tr[i0][2] - w[1]) > RISE_WRIST * bh:
            continue
        f = (rise / bh, drift, ip - i0 + 1)
        if f[0] >= RISE_MIN and f[1] <= RISE_DRIFT and f[2] >= RISE_N and (best is None or f[0] > best[0]):
            best = f
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--who", default="player", choices=["player", "opponent"])
    ap.add_argument("--hand", default="right"); ap.add_argument("--model", default=None)
    a = ap.parse_args()
    run = Path(a.run)
    sfx = "_opp" if a.who == "opponent" else ""
    out_path = run / f"tosses{sfx}.json"
    strokes = sorted(s["t"] for s in (cc.load_json(run / f"strokes{sfx}.json", []) or []))
    other = sorted(s["t"] for s in (cc.load_json(run / f"strokes{'' if sfx else '_opp'}.json", []) or []))
    dense_file = run / f"dense{sfx}.jsonl"
    model = a.model
    if model is None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        try:
            from app.worker import active_ball_model
            model = active_ball_model()
        except Exception:
            model = None
    if not strokes or not dense_file.exists() or not model or not Path(str(model)).exists():
        cc.write_json(out_path, {"version": 1, "who": a.who, "checked": 0, "serves": []})
        print("tosses: nothing to check (no strokes, pose or ball model)"); return
    from ball_model import ModelDetector
    det = ModelDetector(str(model), "auto", conf=min(0.2, MIN_CONF))
    m = cc.meta(run); W, H = m["W"], m["H"]
    dense = cc.Dense(run, f"dense{sfx}.jsonl")
    j = cc.LWR if a.hand == "right" else cc.RWR
    serves, checked = [], 0
    for i, t in enumerate(strokes):
        if i > 0 and t - strokes[i - 1] < PAUSE_S:
            continue
        if any(t - OTHER_S < o < t - 0.2 for o in other):
            continue                                    # the other player just hit: a return, not a serve
        k = dense.near(t - 0.5, 0.6)
        if k is None:
            continue
        checked += 1
        x0, y0, x1, y1 = dense.box[k]; bh = float(y1 - y0)
        cx0, cy0 = max(0, x0 - 0.7 * bh), max(0, y0 - 0.9 * bh)
        crop = (int(cx0), int(cy0), int(min(W, x1 + 0.7 * bh) - cx0), int(min(H, y0 + 0.75 * bh) - cy0))
        dets = []
        try:
            for tt, im in cc.frames(m["video"], max(0, t - PRE_S), t - POST_S, fps=None, crop=crop, W=W, H=H):
                dets += [(tt, bx + crop[0], by + crop[1], sc) for bx, by, bw, bhh, sc in det.boxes(im) if sc >= MIN_CONF]
        except Exception as e:
            print(f"(tosses at {t:.2f}: {e})", flush=True)
            continue
        wr = wrist_track(dense, t - PRE_S, t, j)
        h = held_s(dets, wr, bh); r = best_rise(dets, wr, bh) if USE_RISE else None
        why = []
        if h >= HOLD_S:
            why.append(f"ball held in the free hand for {h:.2f} s")
        if r is not None:
            why.append(f"ball tossed {r[0]:.2f} body heights from the free hand")
        if why:
            serves.append({"t": round(t, 3), "held_s": round(h, 2), "rise": None if r is None else round(r[0], 3),
                           "why": why})
    cc.write_json(out_path, {"version": 1, "who": a.who, "checked": checked, "serves": serves}, indent=1)
    print(f"tosses ({a.who}): {len(serves)} serve(s) seen in the video, {checked} stroke starts checked")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
