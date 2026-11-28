"""Racket region, orientation and path relative to the ball at contact, per stroke (classical CV).

python racket.py <run_dir> [--hand right] [--video V]

For each stroke (strokes.json; contact time from ball_features.json when found) a few frames around contact are
cropped around the racket-hand wrist. The racket is the red rubber blob (or, failing that, a dark rubber blob) next
to the hand, beyond the wrist along the forearm; its ellipse gives the orientation. Its motion (blob centre, else
the wrist) through contact plus the ball (ball_features.json) give the path label:
  under    racket moving forward and flat/down, below the ball centre, ball leaving slowly or rising (push/chop)
  over     racket moving steeply upward (brushing up the back of the ball: loop/topspin)
  through  racket moving mostly forward (drive, block, flat hit)
  unknown  not enough evidence (racket not found and no ball) - common, and said honestly.
Writes <run_dir>/racket.json (schema in README.md).
"""
import argparse, math, sys
from pathlib import Path

import cv2
import numpy as np

import cvcommon as cc

RED = [((0, 120, 70), (8, 255, 255)), ((168, 120, 70), (180, 255, 255))]


def racket_blob(img, wrist, elbow, bh, ox, oy, kp=None):
    """Best racket-coloured blob near the wrist in a crop (offset ox, oy). Returns dict in original px or None.
    The player's own body (torso = shirt, racket arm) is masked out first: a red shirt is not a red rubber."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red = np.zeros(img.shape[:2], np.uint8)
    for lo, hi in RED:
        red |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    dark = ((hsv[..., 2] < 55) & (hsv[..., 1] < 110)).astype(np.uint8) * 255
    if kp is not None:
        body = np.zeros(img.shape[:2], np.uint8)
        ok = kp[:, 2] >= cc.MINC
        off = np.array([ox, oy])
        if all(ok[[5, 6, 11, 12]]):
            torso = (kp[[5, 6, 12, 11], :2] - off).astype(np.int32)
            cv2.fillConvexPoly(body, cv2.convexHull(torso), 255)
            body = cv2.dilate(body, np.ones((int(0.04 * bh) | 1, int(0.04 * bh) | 1), np.uint8))
        for a, b in ((5, 7), (6, 8), (7, 9), (8, 10)):
            if ok[a] and ok[b]:
                cv2.line(body, tuple((kp[a, :2] - off).astype(int)), tuple((kp[b, :2] - off).astype(int)), 255,
                         max(3, int(0.05 * bh)))
        head = [kp[j, :2] - off for j in (0, 1, 2, 3, 4) if ok[j]]
        if head:
            cv2.circle(body, tuple(np.mean(head, 0).astype(int)), int(0.09 * bh), 255, -1)   # face and hair
        red &= ~body
        dark &= ~body
    w = np.array(wrist) - [ox, oy]
    fore = (np.array(wrist) - np.array(elbow)) if elbow is not None else np.zeros(2)
    fl = np.linalg.norm(fore)
    expect = w + (fore / fl * 0.09 * bh if fl > 1 else 0)   # racket centre ~ 15 cm beyond the wrist
    area_exp = math.pi * (0.045 * bh) ** 2                    # ~ 15 cm blade
    best = None
    for colour, m in (("red", red), ("dark", dark)):
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        for i in range(1, n):
            a = st[i, cv2.CC_STAT_AREA]
            if not (0.2 * area_exp <= a <= 3.0 * area_exp):
                continue
            c = cen[i]
            dw = np.linalg.norm(c - w) / bh
            if dw > 0.22 or (fl > 1 and np.dot(c - w, fore / fl) < -0.02 * bh):
                continue                  # the racket is beyond the hand, not back along the forearm
            ys, xs = np.nonzero(lab[st[i, 1]:st[i, 1] + st[i, 3], st[i, 0]:st[i, 0] + st[i, 2]] == i)
            pts = np.stack([xs + st[i, 0], ys + st[i, 1]], 1).astype(np.float32)
            if len(pts) < 6:
                continue
            (ex, ey), (ma, mi), ang = cv2.fitEllipse(pts)
            score = (1.0 if colour == "red" else 0.6) * math.exp(-np.linalg.norm(c - expect) / (0.1 * bh)) \
                * math.exp(-abs(math.log(a / area_exp)))
            if best is None or score > best["score"]:
                best = {"x": float(c[0] + ox), "y": float(c[1] + oy), "colour": colour, "area": int(a),
                        "ellipse": {"angle_deg": round(float(ang), 1), "major_px": round(float(max(ma, mi)), 1),
                                    "minor_px": round(float(min(ma, mi)), 1)}, "score": round(float(score), 3)}
    return best


def label(evidence):
    """Path label from the evidence numbers; honest 'unknown' when they don't support a call."""
    rise = evidence.get("racket_rise")           # -1..1: upward share of the racket's motion through contact
    below = evidence.get("racket_below_ball_bh")  # + = racket centre below the ball (body heights)
    out_v = evidence.get("ball_out_vertical")
    out_sp = evidence.get("ball_out_speed_m_s")
    n = sum(v is not None for v in (rise, below, out_v, out_sp))
    if rise is None or n < 2:
        return "unknown", 0.0
    if rise > 0.55:
        return "over", round(min(0.6, 0.3 + 0.1 * n), 2)
    if rise < 0.25 and (below is not None and below > 0.02) and (out_v in ("rising", "level", None)) \
            and (out_sp is None or out_sp < 6):
        return "under", round(min(0.55, 0.25 + 0.1 * n), 2)
    if -0.35 <= rise <= 0.55 and (out_sp is None or out_sp >= 4 or out_v == "dropping"):
        return "through", round(min(0.55, 0.2 + 0.1 * n), 2)
    return "unknown", 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--hand", default=None); ap.add_argument("--video", default=None)
    a = ap.parse_args()
    run = Path(a.run)
    m = cc.meta(run)
    video = a.video or m["video"]
    hand = a.hand or (cc.load_json(run / "settings.json", {}) or {}).get("hand", "right")
    W_, E_ = (cc.RWR, cc.REL) if hand == "right" else (cc.LWR, cc.LEL)
    strokes = cc.load_json(run / "strokes.json", []) or []
    feats = {round(r["t"], 3): r for r in (cc.load_json(run / "ball_features.json", {}) or {}).get("strokes", [])}
    dense = cc.Dense(run)
    fps = float(m["fps"])
    out = []
    for s in strokes:
        f = feats.get(round(s["t"], 3)) or {}
        con = f.get("contact")
        tc = con["t"] if con else s["t"]
        rec = {"t": s["t"], "contact_t": tc, "racket": None, "path": "unknown", "conf": 0.0, "evidence": {}}
        k = dense.near(tc, 0.1)
        if k is None:
            out.append(rec)
            continue
        bh = float(dense.box[k, 3] - dense.box[k, 1])
        # crop around the wrist over contact +-0.1 s
        ws = [dense.wrist(tc + o, hand, 0.05) for o in (-0.1, 0.0, 0.1)]
        ws = [w for w in ws if w is not None]
        if not ws:
            out.append(rec)
            continue
        cx, cy = np.mean(ws, 0)
        R = 0.35 * bh
        x0, y0 = int(max(0, cx - R)), int(max(0, cy - R))
        x1, y1 = int(min(m["W"], cx + R)), int(min(m["H"], cy + R))
        blobs = []
        for t, img in cc.frames(video, max(0, tc - 0.1), tc + 0.1 + 0.5 / fps, None, 1.0, (x0, y0, x1 - x0, y1 - y0),
                                m["W"], m["H"]):
            w = dense.wrist(t, hand, 0.05); e = dense.point(t, E_, 0.05)
            if w is None:
                continue
            kk = dense.near(t, 0.05)
            b = racket_blob(img, w, e, bh, x0, y0, dense.kp[kk] if kk is not None else None)
            if b:
                b["t"] = t
                blobs.append(b)
        ev = {}
        at = min(blobs, key=lambda b: abs(b["t"] - tc)) if blobs else None
        if at and abs(at["t"] - tc) <= 0.05:
            rec["racket"] = {"x": round(at["x"], 1), "y": round(at["y"], 1), "colour": at["colour"],
                             "box": [round(at["x"] - 0.06 * bh), round(at["y"] - 0.06 * bh),
                                     round(at["x"] + 0.06 * bh), round(at["y"] + 0.06 * bh)],
                             "ellipse": at["ellipse"], "frames_found": len(blobs)}
        # racket motion through contact: blob centres if found in >=3 frames, else the wrist
        if len(blobs) >= 3:
            v = cc.fit_velocity([(b["t"], b["x"], b["y"]) for b in blobs]); src = "racket blob"
        else:
            pts = [(tc + o, *dense.wrist(tc + o, hand, 0.04)) for o in (-0.1, -0.067, -0.033, 0, 0.033, 0.067, 0.1)
                   if dense.wrist(tc + o, hand, 0.04) is not None]
            v = cc.fit_velocity(pts); src = "wrist"
        if v is not None and np.linalg.norm(v) > 0:
            ev["racket_speed_bh_s"] = round(float(np.linalg.norm(v) / bh), 2)
            ev["racket_rise"] = round(float(-v[1] / np.linalg.norm(v)), 2)
            ev["racket_motion_from"] = src
        if con and rec["racket"]:
            ev["racket_below_ball_bh"] = round((rec["racket"]["y"] - con["y"]) / bh, 3)
        o = f.get("outgoing") or {}
        if o:
            ev["ball_out_vertical"] = o.get("vertical")
            ev["ball_out_speed_m_s"] = o.get("speed_m_s")
        if rec["racket"]:
            ev["face_angle_deg"] = rec["racket"]["ellipse"]["angle_deg"]
            ev["face_open_ratio"] = round(rec["racket"]["ellipse"]["minor_px"] / max(1, rec["racket"]["ellipse"]["major_px"]), 2)
        rec["evidence"] = ev
        rec["path"], rec["conf"] = label(ev)
        out.append(rec)
    cc.write_json(run / "racket.json", {"version": 1, "hand": hand, "strokes": out}, indent=1)
    n = sum(1 for r in out if r["racket"])
    print(f"racket: found at contact in {n}/{len(out)} strokes; paths: "
          + ", ".join(f"{p} {sum(1 for r in out if r['path'] == p)}" for p in ("under", "through", "over", "unknown")))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
