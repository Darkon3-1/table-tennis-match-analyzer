"""The contact frame of each stroke: when the ball meets the racket.

python contact.py <run_dir> [--hand right] [--model M.onnx]

A stroke's own time (strokes.py) is when the racket wrist moves fastest, which comes 0-3 frames before the ball
meets the racket (match 2, 19 Nov 2026, checked frame by frame at 60 fps: +0, +2, +3, +2 frames). Per stroke the
trained ball model looks at a square around the racket hand from CONTACT_PRE s before to CONTACT_POST s after that
time; where the ball is seen arriving and leaving, contact is where its path turns (the incoming and outgoing
directions meet), near the racket hand. Strokes where the ball isn't seen get the video's typical offset (median of
the measured ones, else DEFAULT_OFFSET_S).

Per stroke it also counts the ball around the racket hand from BALL_WIN s before to BALL_WIN s after ("ball": near,
near_fast, in_crop, crop_fast as in opp_check.py): with no ball in play there and no hit by the opponent just
before, the "stroke" is a practice swing between points (pipeline/rally_context.py).

Writes <run_dir>/contact.json: {"version": 1, "offset_s", "measured", "strokes": [{"t", "contact_t", "from": "ball" |
"offset", "conf", "ball"}]}. Read by stroke_frames.py (the sheets' contact frame), the viewer's Contact button and
rally_context.py.
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np

import cvcommon as cc

CONTACT_PRE, CONTACT_POST = 0.12, 0.18
DEFAULT_OFFSET_S = 0.033     # about 1 frame at 30 fps, 2 at 60 fps: the typical lag when no ball is seen
MAX_OFFSET_S = 0.12          # a measured contact further than this from the stroke's time is another touch
MIN_TURN_DEG = 50            # the ball's direction must change at least this much at the racket
BALL_WIN = 0.35              # the ball counts: this long either side of the stroke


def ball_points(dets_by_t, wrist, reach):
    """One ball per frame (the most confident within reach of the racket hand), in time order."""
    pts = []
    for t, dets in sorted(dets_by_t.items()):
        near = [d for d in dets if math.hypot(d[0] - wrist[0], d[1] - wrist[1]) <= reach]
        if near:
            x, y, sc = max(near, key=lambda d: d[2])
            pts.append((t, x, y, sc))
    return pts


def turn(pts, wrist, reach):
    """(contact time, confidence) where the ball's direction turns near the hand, or None."""
    best = None
    for i in range(1, len(pts) - 1):
        a, b, c = pts[i - 1], pts[i], pts[i + 1]
        v1 = np.array([b[1] - a[1], b[2] - a[2]]) / max(1e-3, b[0] - a[0])
        v2 = np.array([c[1] - b[1], c[2] - b[2]]) / max(1e-3, c[0] - b[0])
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6:
            continue
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(v1 @ v2) / (n1 * n2)))))
        if ang < MIN_TURN_DEG:
            continue
        d = math.hypot(b[1] - wrist[0], b[2] - wrist[1]) / reach
        score = ang / 180.0 * (1.0 - 0.5 * d) * min(1.0, (len(pts) - 1) / 4)
        if best is None or score > best[1]:
            best = (meeting_time(pts, i), score)
    return best


def meeting_time(pts, i):
    """The moment the incoming and the outgoing paths meet, around the turn at pts[i]. At contact the racket hides
    the ball, so the turn's frame is the last one before or the first one after the hit; continuing both straight
    paths places the hit between them (match 2: 19 Nov: the turn's frame was 1 frame off either way)."""
    def fit(ps):                                    # position = p0 + v * (t - ps[-1].t), least squares
        ts = np.array([p[0] for p in ps]); xy = np.array([[p[1], p[2]] for p in ps])
        if len(ps) < 2:
            return None
        A = np.vstack([np.ones_like(ts), ts]).T
        sol, *_ = np.linalg.lstsq(A, xy, rcond=None)
        return sol                                  # rows: intercept, velocity
    inc, out = fit(pts[max(0, i - 2):i + 1]), fit(pts[i:i + 3])
    t0, t1 = pts[max(0, i - 1)][0], pts[min(len(pts) - 1, i + 1)][0]
    if inc is None or out is None:
        return pts[i][0]
    # |inc(t) - out(t)|^2 is a quadratic in t: its minimum, kept between the neighbouring frames
    dp, dv = inc[0] - out[0], inc[1] - out[1]
    den = float(dv @ dv)
    tm = pts[i][0] if den < 1e-9 else -float(dp @ dv) / den
    return float(min(max(tm, t0), t1))


def racket_point(dense, t, wj, ej):
    """Where the racket face roughly is at t: the forearm (elbow -> wrist) continued by 0.8 of its length."""
    k = dense.near(t, 0.03)
    if k is None or dense.kp[k, wj, 2] < cc.MINC or dense.kp[k, ej, 2] < cc.MINC:
        return None
    w, e = dense.kp[k, wj, :2], dense.kp[k, ej, :2]
    return w + 0.8 * (w - e)


def closest_to_racket(pts, tc, dense, wj, ej, frame_s):
    """Within a frame and a half of the path's turn, the frame where the ball is nearest the racket face: the turn
    alone lands a frame early or late (the ball is on the racket in one frame and already leaving in the next)."""
    best = None
    for t, x, y, sc in pts:
        if abs(t - tc) > 1.6 * frame_s:
            continue
        r = racket_point(dense, t, wj, ej)
        if r is None:
            return tc
        d = math.hypot(x - r[0], y - r[1])
        if best is None or d < best[1]:
            best = (t, d)
    return best[0] if best else tc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--hand", default="right"); ap.add_argument("--model", default=None)
    a = ap.parse_args()
    run = Path(a.run)
    strokes = cc.load_json(run / "strokes.json", []) or []
    if not strokes:
        cc.write_json(run / "contact.json", {"version": 1, "offset_s": DEFAULT_OFFSET_S, "measured": 0, "strokes": []})
        print("no strokes"); return
    m = cc.meta(run); W, H = m["W"], m["H"]
    dense = cc.Dense(run)
    model = a.model
    if model is None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        try:
            from app.worker import active_ball_model
            model = active_ball_model()
        except Exception:
            model = None
    det = None
    if model and Path(str(model)).exists():
        from ball_model import ModelDetector
        det = ModelDetector(str(model), "auto")
    wj = cc.RWR if a.hand == "right" else cc.LWR
    out, measured = [], []
    for s in strokes:
        t = float(s["t"]); rec = {"t": t, "contact_t": None, "from": "offset", "conf": 0.0}
        k = dense.near(t, 0.1)
        if det is not None and k is not None and dense.kp[k, wj, 2] >= cc.MINC:
            bh = float(dense.box[k, 3] - dense.box[k, 1]); w = dense.kp[k, wj, :2]
            reach = 0.55 * bh                              # forearm + racket from the wrist
            side = 1.3 * reach
            x0, y0 = max(0, w[0] - side), max(0, w[1] - side)
            crop = (int(x0), int(y0), int(min(W, w[0] + side) - x0), int(min(H, w[1] + side) - y0))
            dets, best = {}, []
            try:
                # start a whole number of frames before the contact window, so its frames (and contact) stay the same
                fr = float(m.get("fps") or 30)
                t0 = max(0.0, t - CONTACT_PRE) - math.ceil((BALL_WIN - CONTACT_PRE) * fr) / fr
                if t0 < 0:
                    t0 = max(0.0, t - CONTACT_PRE)
                for tt, im in cc.frames(m["video"], t0, t + BALL_WIN, fps=None, crop=crop, W=W, H=H):
                    bs = [(bx + crop[0], by + crop[1], sc) for bx, by, bw, bhh, sc in det.boxes(im) if sc >= 0.3]
                    if bs:
                        x, y, sc = max(bs, key=lambda b: b[2])
                        best.append((tt, x, y, math.hypot(x - w[0], y - w[1]) <= reach))
                    if t - CONTACT_PRE <= tt <= t + CONTACT_POST:
                        dets[round(tt, 4)] = bs
                import opp_check
                near, near_fast, in_crop, crop_fast = opp_check.ball_counts(best, H)
                rec["ball"] = {"near": near, "near_fast": near_fast, "in_crop": in_crop, "crop_fast": crop_fast}
            except Exception as e:                         # an unreadable stretch: this stroke keeps the offset
                print(f"(contact at {t:.2f}: {e})", flush=True)
            pts = ball_points(dets, w, reach)
            r = turn(pts, w, reach)
            if r is not None and abs(r[0] - t) <= MAX_OFFSET_S:
                ej = cc.REL if a.hand == "right" else cc.LEL
                tc = closest_to_racket(pts, r[0], dense, wj, ej, 1.0 / float(m.get("fps") or 30))
                rec.update({"contact_t": round(tc, 4), "from": "ball", "conf": round(r[1], 2)})
                measured.append(tc - t)
        out.append(rec)
    offset = float(np.median(measured)) if len(measured) >= 5 else DEFAULT_OFFSET_S
    offset = min(max(offset, 0.0), 0.08)
    for rec in out:
        if rec["contact_t"] is None:
            rec["contact_t"] = round(rec["t"] + offset, 4)
    cc.write_json(run / "contact.json", {"version": 1, "offset_s": round(offset, 4), "measured": len(measured),
                                         "strokes": out}, indent=1)
    print(f"contact: measured from the ball for {len(measured)} of {len(out)} strokes; the rest +{offset * 1000:.0f} ms")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
