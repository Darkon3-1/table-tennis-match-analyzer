"""Pass 4: find strokes from the dense pose and measure posture and arm angles at each one.

python strokes.py <run_dir> [--hand right] [--min-speed 2.5] [--min-gap 0.6]

Reads <run_dir>/dense.jsonl. Writes <run_dir>/strokes.json:
  [{"t": contact estimate, "peak_speed": body-heights/s, "measures": {...}, "ready": {...}}]
Measurements (degrees unless noted; image y grows downward):
  thigh_deg      angle of hip->knee from vertical (0 = standing straight, larger = more knee/hip bend)
  trunk_deg      angle of hip-mid->shoulder-mid from vertical (0 = upright, larger = leaning forward)
  elbow_deg      shoulder-elbow-wrist angle of the racket arm (180 = locked straight)
  wrist_h        racket wrist height relative to shoulder (0) and hip (1), so <0 = above the shoulder
  free_wrist_h   same for the free hand
taken at contact-0.3 s (backswing), contact, contact+0.25 s (finish). "ready" = posture 0.6-1.0 s before
contact (thigh and trunk angle), for ready-position rules. Keypoints with confidence < 0.35 are ignored.
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np

import views

KP = {"ls": 5, "rs": 6, "le": 7, "re": 8, "lw": 9, "rw": 10, "lh": 11, "rh": 12, "lk": 13, "rk": 14}
MINC = 0.35
RALLY_GAP = 2.5            # s without a stroke before one = a rally start (serve or receive); app/matchinfo.py


def pt(kp, name):
    x, y, c = kp[KP[name]]
    return np.array([x, y]) if c >= MINC else None


def mid(a, b):
    if a is None and b is None:
        return None
    if a is None:
        return b
    if b is None:
        return a
    return (a + b) / 2


def angle_from_vertical(top, bottom):
    if top is None or bottom is None:
        return None
    v = top - bottom
    return round(math.degrees(math.atan2(abs(v[0]), -v[1])), 1)


def joint_angle(a, b, c):
    if a is None or b is None or c is None:
        return None
    u, v = a - b, c - b
    cosv = float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))
    return round(math.degrees(math.acos(max(-1, min(1, cosv)))), 1)


def measures(kp, hand):
    s, e, w = ("rs", "re", "rw") if hand == "right" else ("ls", "le", "lw")
    fs, fw = ("ls", "lw") if hand == "right" else ("rs", "rw")
    sh = mid(pt(kp, "ls"), pt(kp, "rs")); hp = mid(pt(kp, "lh"), pt(kp, "rh"))
    kn = mid(pt(kp, "lk"), pt(kp, "rk"))
    out = {"thigh_deg": angle_from_vertical(hp, kn) if kn is not None and hp is not None else None,
           "trunk_deg": angle_from_vertical(sh, hp),
           "elbow_deg": joint_angle(pt(kp, s), pt(kp, e), pt(kp, w))}
    if sh is not None and hp is not None and abs(hp[1] - sh[1]) > 1:
        for name, key in ((w, "wrist_h"), (fw, "free_wrist_h")):
            p = pt(kp, name)
            out[key] = round(float((p[1] - sh[1]) / (hp[1] - sh[1])), 2) if p is not None else None
    # thigh angle: hip above knee; use the vector knee->hip
    if out["thigh_deg"] is not None:
        out["thigh_deg"] = angle_from_vertical(hp, kn)
    return out

def _suffix(s):
    """--suffix: '' (the player, default) or e.g. '_opp' (the opponent): letters/underscore only."""
    import re
    if not re.fullmatch(r"(_[a-z]{1,10})?", s or ""):
        raise SystemExit("--suffix must be empty or like _opp")
    return s or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--hand", default="right")
    ap.add_argument("--min-speed", type=float, default=2.5); ap.add_argument("--min-gap", type=float, default=0.6)
    ap.add_argument("--rally-speed", type=float, default=None,
                    help="a lower speed floor for swings within --rally-window s of a confident stroke (e.g. 0.9)")
    ap.add_argument("--rally-window", type=float, default=3.0)
    ap.add_argument("--debug", default="", help="t0,t1: print the speed peaks in that window and their filters")
    ap.add_argument("--back-speed", type=float, default=None, help="a lower --min-speed for moments the camera sees "
                                                                   "the player from behind (default: the same)")
    ap.add_argument("--suffix", default="", help="'_opp': the opponent (dense_opp.jsonl -> strokes_opp.json)")
    ap.add_argument("--extra", default=None, help="JSON list of contact times found another way (the ball being hit at "
                                                 "the player's racket hand: strokes_ball.py); added where no stroke is")
    a = ap.parse_args()
    run = Path(a.run)
    sfx = _suffix(a.suffix)
    rows = []
    for l in (run / f"dense{sfx}.jsonl").open(encoding="utf-8"):
        try:
            r = json.loads(l)
        except ValueError:
            continue                      # a half-written line from an interrupted run
        if "kp" in r and "t" in r:
            rows.append(r)
    if len(rows) < 3:
        json.dump([], open(run / f"strokes{sfx}.json", "w"))
        print(f"0 candidate strokes from {len(rows)} pose frames (the player was not found often enough)")
        return
    rows.sort(key=lambda r: r["t"])
    t = np.array([r["t"] for r in rows])
    kp = np.array([r["kp"] for r in rows])
    hgt = np.array([r["box"][3] - r["box"][1] for r in rows])
    wi = KP["rw"] if a.hand == "right" else KP["lw"]
    ei = KP["re"] if a.hand == "right" else KP["le"]
    # racket-hand position: wrist, else elbow (the racket arm is often hidden behind the body)
    wok, eok = kp[:, wi, 2] >= MINC, kp[:, ei, 2] >= MINC
    pos = np.where(wok[:, None], kp[:, wi, :2], kp[:, ei, :2])
    ok = wok | eok
    seg = np.array([r.get("seg", 0) for r in rows])

    def median3(xy, valid):
        """3-frame median per coordinate over consecutive valid frames: removes single-frame keypoint flicker
        (a jump out and straight back) but leaves monotonic swing motion unchanged."""
        out = xy.copy()
        for i in range(1, len(t) - 1):
            if valid[i - 1] and valid[i] and valid[i + 1] and t[i + 1] - t[i - 1] < 0.2 and seg[i - 1] == seg[i + 1]:
                out[i] = np.median(xy[i - 1:i + 2], axis=0)
        return out
    wp, ep = median3(kp[:, wi, :2], wok), median3(kp[:, ei, :2], eok)
    # speed between consecutive frames from ONE keypoint seen in both frames (wrist if possible, else elbow):
    # switching wrist <-> elbow between frames would jump a forearm length and fake a speed peak
    speed = np.zeros(len(t))
    for i in range(1, len(t)):
        dt = t[i] - t[i - 1]
        if not 0 < dt < 0.1:
            continue
        if wok[i] and wok[i - 1]:
            d = wp[i] - wp[i - 1]
        elif eok[i] and eok[i - 1]:
            d = ep[i] - ep[i - 1]
        else:
            continue
        speed[i] = np.linalg.norm(d) / dt / max(1.0, hgt[i])
    sm = np.convolve(speed, np.ones(3) / 3, mode="same")
    seg_lo = {s: t[seg == s].min() for s in set(seg)}; seg_hi = {s: t[seg == s].max() for s in set(seg)}
    t_end = t.max()

    # wing cue: racket hand in front of (+) or behind (-) the shoulder line, along the facing direction,
    # in body heights. Facing = side of the nose relative to the shoulders. Forehand backswings go behind
    # the body; backhand backswings stay in front of it.
    def end_on(j):
        """Filmed from the player's front or back (pipeline/views.py): matches change ends, so this flips between
        games. 'In front of / behind the body' then points towards / away from the camera, which a 2-D picture
        can't show, so the forward cue below means nothing; the side of the body does."""
        return views.frame_view(kp[j]) in ("front", "back")

    def side_one(j):
        k = kp[j]
        if not ok[j] or min(k[5][2], k[6][2], k[11][2], k[12][2]) < 0.4:
            return None
        tl = abs((k[5][1] + k[6][1]) / 2 - (k[11][1] + k[12][1]) / 2)
        rs, ls = (k[6], k[5]) if a.hand == "right" else (k[5], k[6])
        sw = float(np.hypot(rs[0] - ls[0], rs[1] - ls[1]))
        if tl <= 1 or sw < 0.25 * tl:      # shoulders (nearly) overlapping: the body's sides can't be told apart
            return None
        u = np.array([rs[0] - ls[0], rs[1] - ls[1]]) / sw
        mid = np.array([(rs[0] + ls[0]) / 2, (rs[1] + ls[1]) / 2])
        return float((pos[j] - mid) @ u / sw)

    def side(ti, half=0.1):
        """How far the racket hand is out on the racket-arm side, in shoulder widths from the middle of the
        shoulders (forehand contact > ~0.6, backhand across the body <= 0), the median over +-half s: at the
        contact frame itself a player turning side-on hides the shoulder line, a frame or two before or after shows
        it. The keypoints are the player's own left and right, so this holds from either end of the table."""
        vals = [v for j in np.where(np.abs(t - ti) <= half)[0] for v in [side_one(j)] if v is not None]
        return round(float(np.median(vals)), 2) if vals else None

    def fwd(ti):
        j = int(np.argmin(abs(t - ti)))
        if abs(t[j] - ti) > 0.06 or not ok[j] or end_on(j):
            return None
        k = kp[j]
        sh = [k[5], k[6]]; sh = [p for p in sh if p[2] >= MINC]
        if not sh or k[0][2] < MINC:
            return None
        sx = np.mean([p[0] for p in sh]); face = np.sign(k[0][0] - sx) or 1.0
        return round(float((pos[j][0] - sx) * face / max(1.0, hgt[j])), 2)

    def take_back(i):
        """A fast racket movement that goes clearly backward AND down (hand from in front of the body to behind/low)
        is the backswing or recovery between strokes, not a stroke: every stroke moves the hand forward."""
        fb, ff = fwd(t[i] - 0.3), fwd(t[i] + 0.25)
        ja, jb = int(np.argmin(abs(t - (t[i] - 0.3)))), int(np.argmin(abs(t - (t[i] + 0.25))))
        if fb is None or ff is None or not (ok[ja] and ok[jb]):
            return False
        rise = (pos[ja][1] - pos[jb][1]) / max(1.0, hgt[i])
        return ff - fb < -0.15 and rise < 0

    def edge_ok(i):
        """Ignore peaks within 0.3 s of a tracking gap (keypoint artefacts), but not at the very end of the video:
        a stroke there is real, only its finish is cut off."""
        if t[i] - seg_lo[seg[i]] <= 0.3:
            return False
        left = seg_hi[seg[i]] - t[i]
        return left > 0.3 or (seg_hi[seg[i]] >= t_end - 1e-6 and left > 0.12)
    def floor(i):
        """The speed a peak needs. Seen from behind, the swing goes away from the camera and little of it shows in the
        picture (feature plan 4.5: match 4 game 2, 4.6 strokes/min from behind against 13 in other games), so a back
        view may use a lower floor (--back-speed)."""
        if a.back_speed is not None and a.back_speed < a.min_speed and views.frame_view(kp[i]) == "back":
            return a.back_speed
        return a.min_speed
    if a.debug:                               # --debug t0,t1: every local speed peak there and what removes it
        d0, d1 = (float(x) for x in a.debug.split(","))
        for i in range(1, len(t) - 1):
            if d0 <= t[i] <= d1 and sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] > 0.5:
                print(f"peak {t[i]:.2f} speed {sm[i]:.2f} floor {floor(i):.2f} edge_ok {edge_ok(i)} "
                      f"take_back {take_back(i)} seg {seg[i]}")
    peaks = [i for i in range(1, len(t) - 1)
             if sm[i] >= floor(i) and sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1] and edge_ok(i) and not take_back(i)]
    # one stroke per swing: keep the strongest peak within --min-gap (backswing + forward swing -> one). A bigger gap
    # is NOT the fix for double counts (serve toss + contact, a follow-through 0.6 s later): in fast exchanges real
    # strokes come 0.7-0.8 s apart (Nov 2026 labels), and 0.85 s lost 10% of them. Needs the serve / follow-through
    # to be recognised instead (feature plan 4.6).
    strokes = []
    for i in sorted(peaks, key=lambda j: -sm[j]):
        if all(abs(t[i] - t[k]) >= a.min_gap for k in strokes):
            strokes.append(i)
    found_by = {i: "pose" for i in strokes}
    if a.rally_speed is not None and a.rally_speed < a.min_speed:
        # inside a rally, a slower swing is a stroke too (pushes, blocks, short strokes over the table and the far
        # player move the wrist little in the picture): a peak above --rally-speed counts when a confident stroke of
        # the player comes within --rally-window s. Nov 2026 labels: recall in followed time 0.68 -> 0.75, for ~50%
        # more candidates (all checked by the AI, which rejects the ones that aren't strokes)
        strong = [float(t[k]) for k in strokes]
        low = [i for i in range(1, len(t) - 1)
               if a.rally_speed <= sm[i] < floor(i) and sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1] and edge_ok(i)
               and not take_back(i)]
        sel = []                                   # one peak per swing among the slower ones too
        for i in sorted(low, key=lambda j: -sm[j]):
            if all(abs(t[i] - t[k]) >= a.min_gap for k in strokes + sel):
                sel.append(i)
        sel.sort(key=lambda j: t[j])
        # a soft rally has no fast stroke at all (match 3, 314-318 s: four strokes at 1.05-1.39): a run of at least 3
        # slower swings with a rally rhythm (0.8-2.2 s apart) counts as well
        rhythm = set()
        run_ = [sel[0]] if sel else []
        for j in sel[1:] + [None]:
            if j is not None and 0.8 <= t[j] - t[run_[-1]] <= 2.2:
                run_.append(j); continue
            if len(run_) >= 3:
                rhythm |= set(run_)
            run_ = [j] if j is not None else []
        for i in sel:
            if i in rhythm or any(0.5 < abs(t[i] - st) <= a.rally_window for st in strong):
                strokes.append(i); found_by[i] = "pose (in a rally)"
    if a.extra and Path(a.extra).exists():
        # quiet strokes (blocks, pushes, a swing towards the camera) move the wrist too little in the picture to pass
        # min-speed; where the ball was seen being hit at the racket hand, that moment is a stroke too
        for te in json.loads(Path(a.extra).read_text()):
            i = int(np.argmin(abs(t - te)))
            if abs(t[i] - te) <= 0.06 and all(abs(t[i] - t[k]) >= a.min_gap * 0.75 for k in strokes):
                strokes.append(i); found_by[i] = "ball"
    strokes.sort()

    # Tried (Nov 2026) and reverted: at a rally start, moving the contact to the forward-swing peak 0.3-0.9 s after
    # the first swing (a serve's backswing wins the min-gap contest; match 21 938.37 is the backswing, contact ~938.9).
    # On the labelled windows it moved receives onto their follow-through too: recall 0.63 -> 0.56. A serve's contact
    # needs the ball or the toss (feature plan 4.1/4.7), not the pose alone.
    def view_near(ti):
        """How the camera saw the player around this stroke (most common frame view within 0.5 s)."""
        vs = [views.frame_view(kp[j]) for j in range(len(t)) if abs(t[j] - ti) <= 0.5]
        vs = [v for v in vs if v]
        return max(set(vs), key=vs.count) if vs else None

    def at(ti):
        j = int(np.argmin(abs(t - ti)))
        return measures(kp[j], a.hand) if abs(t[j] - ti) < 0.06 else None

    def swing(tc, offs):
        """Median hand side over a few moments (each the median of +-0.05 s): 'pre' over -0.4..-0.2 s (the
        backswing), 'post' over 0..+0.2 s (contact and the start of the finish), 'finish' over +0.2..+0.3 s."""
        v = [x for x in (side(tc + o, 0.05) for o in offs) if x is not None]
        return round(float(np.median(v)), 2) if v else None

    boxes = np.array([r["box"] for r in rows], float)

    def body_move(tc):
        """How far the player's feet (bottom middle of the box) move from tc-0.5 to tc+0.5 s, in body heights: walking
        between points, not a stroke. Nov 2026 labels: over 0.5 for 22% of the non-strokes the reviews saw (and of
        the AI's rejections), 6% of real strokes - a hint for the AI check, not a filter."""
        ja, jb = int(np.argmin(abs(t - (tc - 0.5)))), int(np.argmin(abs(t - (tc + 0.5))))
        if abs(t[ja] - (tc - 0.5)) > 0.1 or abs(t[jb] - (tc + 0.5)) > 0.1 or seg[ja] != seg[jb]:
            return None
        pa = np.array([(boxes[ja][0] + boxes[ja][2]) / 2, boxes[ja][3]])
        pb = np.array([(boxes[jb][0] + boxes[jb][2]) / 2, boxes[jb][3]])
        return round(float(np.linalg.norm(pb - pa) / max(1.0, hgt[ja])), 2)

    out = []
    prev_t = None
    for i in strokes:
        tc = float(t[i])
        pause = round(tc - prev_t, 2) if prev_t is not None else None
        prev_t = tc
        ready = [measures(kp[j], a.hand) for j in range(len(t)) if tc - 1.0 <= t[j] <= tc - 0.6]
        def med(key):
            v = [r[key] for r in ready if r.get(key) is not None]
            return round(float(np.median(v)), 1) if v else None
        # racket-hand path from backswing (-0.3 s) to finish (+0.25 s), in body heights:
        # loops travel far and rise a lot; pushes are slow and flat (benchmark medians: loop 0.70/+0.50,
        # drive 0.33/+0.21, push 0.28/+0.08)
        ja, jb = int(np.argmin(abs(t - (tc - 0.3)))), int(np.argmin(abs(t - (tc + 0.25))))
        travel = rise = None
        if ok[ja] and ok[jb] and abs(t[ja] - (tc - 0.3)) < 0.06 and abs(t[jb] - (tc + 0.25)) < 0.06:
            travel = round(float(np.linalg.norm(pos[jb] - pos[ja]) / max(1.0, hgt[i])), 2)
            rise = round(float((pos[ja][1] - pos[jb][1]) / max(1.0, hgt[i])), 2)
        out.append({"t": round(tc, 3), "peak_speed": round(float(sm[i]), 2), "found_by": found_by.get(i, "pose"),
                    "hand_travel": travel, "hand_rise": rise,
                    "hand_fwd": {"backswing": fwd(tc - 0.3), "contact": fwd(tc), "finish": fwd(tc + 0.25)},
                    # pre -> post is the swing's direction across the body (classify_code.swing_cue): a forehand
                    # starts out on the racket side, a backhand (and a backhand serve) starts across the body and
                    # opens out to the racket side. Read at the contact alone, the hand side mixes the two up: a
                    # forehand's finish crosses the body, a backhand's opens out (Nov 2026: 45 of 52 checked sides
                    # wrong in the code, mostly from this)
                    "hand_side": {"backswing": side(tc - 0.3), "contact": side(tc),
                                  "pre": swing(tc, (-0.4, -0.3, -0.2)), "post": swing(tc, (0.0, 0.1, 0.2)),
                                  "finish": swing(tc, (0.2, 0.3))},
                    "view": view_near(tc),
                    # seconds since the previous candidate (None: the first): a pause of RALLY_GAP or more makes
                    # this the first swing of a rally, i.e. a serve or a receive
                    "pause_s": pause, "rally_start": pause is None or pause >= RALLY_GAP,
                    "body_move": body_move(tc),
                    "measures": {"backswing": at(tc - 0.3), "contact": at(tc), "finish": at(tc + 0.25)},
                    "ready": {"thigh_deg": med("thigh_deg"), "trunk_deg": med("trunk_deg"), "n": len(ready)}})
    json.dump(out, open(run / f"strokes{sfx}.json", "w"), indent=1)
    print(f"{len(out)} candidate strokes from {len(rows)} pose frames")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
