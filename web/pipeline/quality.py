"""Footage quality check (local, no AI): what this camera set-up lets the analysis judge, with tips.

python quality.py <run_dir> [--hand right]
Reads detect_meta.json, player.jsonl (4 fps player boxes + keypoints), detections.jsonl (other people).
Writes <run_dir>/quality.json. Rules of thumb follow the rulebook's review_method (visibility requirements).
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

import views

# COCO keypoints: 5/6 shoulders, 7/8 elbows, 9/10 wrists, 11/12 hips, 13/14 knees, 15/16 ankles, 0 nose
L, R = {"sh": 5, "el": 7, "wr": 9, "an": 15}, {"sh": 6, "el": 8, "wr": 10, "an": 16}


def iou_cover(a, b):
    """Share of box a covered by box b."""
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))


def followed_ranges(ts, gap=8.0, min_len=5.0):
    """Stretches of the video where the player was followed: sample times merged across gaps up to `gap` s."""
    out = []
    for t in sorted(ts):
        if out and t - out[-1][1] <= gap:
            out[-1][1] = t
        else:
            out.append([t, t])
    return [(a_, b_) for a_, b_ in out if b_ - a_ >= min_len]


def fmt_min(sec):
    return f"{sec / 60:.0f} min" if sec >= 90 else f"{sec:.0f} s"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--hand", default="right")
    a = ap.parse_args()
    run = Path(a.run)
    meta = json.load(open(run / "detect_meta.json"))
    player = [json.loads(l) for l in open(run / "player.jsonl", encoding="utf-8")]
    others = {}
    for line in open(run / "detections.jsonl", encoding="utf-8"):
        r = json.loads(line)
        others.setdefault(r["t"], []).append(r["box"])
    sampled = len(others) or 1
    W, H, fps = meta["W"], meta["H"], meta["fps"]
    rk, fk = (R, L) if a.hand == "right" else (L, R)
    if not player:
        q = {"ok": False, "summary": "The player was not found in the video.", "tips": ["Check the selection."]}
        json.dump(q, open(run / "quality.json", "w"), indent=1)
        print("ERROR: " + q["summary"] + " Go back and choose the pictures of you again.", flush=True)
        sys.exit(2)                       # stop here with a clear message instead of failing later in dense/strokes
    kp = np.array([p["kp"] for p in player]); boxes = np.array([p["box"] for p in player])
    hgt = boxes[:, 3] - boxes[:, 1]
    size = float(np.median(hgt) / H)
    coverage = len(player) / sampled
    # view from shoulder width relative to torso length
    sw = abs(kp[:, 5, 0] - kp[:, 6, 0]); tl = abs((kp[:, 5, 1] + kp[:, 6, 1]) / 2 - (kp[:, 11, 1] + kp[:, 12, 1]) / 2)
    good = (np.min(kp[:, [5, 6, 11, 12], 2], axis=1) > 0.4) & (tl > 1)
    ratio = float(np.median(sw[good] / tl[good])) if good.any() else None
    nose = float(np.median(kp[good, 0, 2])) if good.any() else 0
    view = "unknown" if ratio is None else "S" if ratio < 0.35 else "D" if ratio < 0.6 else ("F" if nose > 0.5 else "B")
    # which side faces the camera: facing image-left shows the player's LEFT side (whichever side of the table the
    # camera is on), so a right-hander facing left has the racket arm on the far side. Keypoint confidence alone is
    # not reliable for this (the model reports confident joints for a hidden arm).
    facing_left = float(np.mean(kp[good, 0, 0] < (kp[good, 5, 0] + kp[good, 6, 0]) / 2)) if good.any() else 0.5
    left_visible = facing_left >= 0.5
    # filmed from in front (the opponent's end, or diagonally in front): both eyes seen and the nose between the
    # shoulders. The racket arm then swings out towards the camera and is in view, whichever way the head turns;
    # the left/right side reasoning above only holds for side-on and from-behind filming (benchmark: a camera at
    # the opponent's end 0.48, a side/behind camera 0.06-0.14)
    gk = kp[good]
    swg = np.maximum(1.0, np.abs(gk[:, 6, 0] - gk[:, 5, 0]))
    facing_cam = float(np.mean((np.minimum(gk[:, 1, 2], gk[:, 2, 2]) > 0.5) &
                               (np.abs(gk[:, 0, 0] - (gk[:, 5, 0] + gk[:, 6, 0]) / 2) < 0.35 * swg))) if good.any() else 0.0
    racket_far = view in ("S", "D") and facing_cam < 0.3 and (left_visible if a.hand == "right" else not left_visible)
    # feet: the model also "predicts" hidden ankles. Visible only if ankles are confident, the body is full height
    # (box >= 3 torso lengths) and the box extends below the ankles (benchmark: full view 3.3-3.5 and +6-8%;
    # behind a barrier 2.7 with the box ending above the predicted ankle).
    torso = np.maximum(1.0, tl)
    ank_y = np.max(kp[:, [15, 16], 1], axis=1)
    feet_ok = (np.min(kp[:, [15, 16], 2], axis=1) >= 0.8) & (hgt / torso >= 3.0) & (boxes[:, 3] >= ank_y)
    feet = float(np.mean(feet_ok[good])) if good.any() else 0.0
    occl = 0
    for p in player:
        if any(iou_cover(p["box"], b) > 0.3 for b in others.get(p["t"], []) if b != p["box"]):
            occl += 1
    occlusion = occl / len(player)

    def lvl(ok, mid):
        return "good" if ok else "limited" if mid else "not judgeable"
    cats = {
        "Stroke type (forehand / backhand, push / drive / loop)": lvl(size >= 0.2 and not racket_far, size >= 0.1),
        "Arm and racket (elbow, contact point, follow-through)": lvl(size >= 0.25 and not racket_far, size >= 0.12),
        "Racket face angle": lvl(view == "S" and size >= 0.3 and fps >= 50 and not racket_far, view in ("S", "D") and size >= 0.15),
        "Contact timing (rising / peak / falling)": lvl(view == "S" and fps >= 50, view in ("S", "D") and fps >= 25),
        "Posture: knee bend, waiting position, balance": lvl(view in ("S", "D") and size >= 0.15, size >= 0.1),
        "Footwork and stance width": lvl(feet >= 0.5 and size >= 0.15, feet >= 0.3),
        # side views show the arm nearest the camera: the free arm is in view exactly when the racket arm is not
        "Free arm": lvl(racket_far or view in ("F", "B"), True),
    }
    weight = {"good": 1.0, "limited": 0.6, "not judgeable": 0.0}
    judgeable = coverage * (1 - 0.7 * occlusion) * float(np.mean([weight[v] for v in list(cats.values())[:3]]))
    # per stretch: players change ends, so the camera may see the racket arm in one game and not in the next
    fv = [views.frame_view(p_["kp"]) for p_ in player]
    sts = views.stretches([p_["t"] for p_ in player], fv)
    hidden = []
    for st_ in sts:
        if st_["view"] not in ("side", "diag"):
            continue
        sel = [i for i, p_ in enumerate(player) if st_["t0"] <= p_["t"] <= st_["t1"] and good[i]]
        if not sel:
            continue
        fl = float(np.mean([kp[i, 0, 0] < (kp[i, 5, 0] + kp[i, 6, 0]) / 2 for i in sel]))
        if (fl >= 0.5) == (a.hand == "right"):
            hidden.append(st_)
    hidden_time = sum(x["t1"] - x["t0"] for x in hidden)
    total_time = max(1e-6, sum(x["t1"] - x["t0"] for x in sts)) if sts else 1e-6
    tips = []
    if hidden and hidden_time >= 0.25 * total_time and len(sts) > 1:
        tips.append("At " + ", ".join(views.mmss(x["t0"]) + "-" + views.mmss(x["t1"]) for x in hidden) +
                    " the camera saw you from your free-arm side, so your racket arm was hidden for many forehands. "
                    "Players change ends: a camera at the side of the table, on your racket-arm side for the "
                    "games that matter most, or one at each end, keeps the arm in view.")
    elif racket_far:
        tips.append("Put the camera on your racket-arm side: from this side your racket arm is hidden behind your body "
                    "for many forehands.")
    if feet < 0.3:
        tips.append("Your feet are not visible (often a barrier in the way): raise the camera above the barriers or "
                    "place it inside them.")
    if size < 0.2:
        tips.append(f"You fill only about {size:.0%} of the picture height: move the camera closer so you fill at least a "
                    "third of it.")
    if fps < 50:
        tips.append(f"The video is {fps:.0f} fps: use 60 fps (or more) so contacts and timing can be judged.")
    # 'coverage' is how much of the video the analysis FOLLOWED the player, not how much they were in view: in the
    # Nov 2026 test players were in view ~90% of the time while the app followed them 16-55% (mostly a lost end of
    # the table after changing ends). So the tip says what was analysed and how to add the rest, not "move the camera".
    followed = followed_ranges([p_["t"] for p_ in player])
    dur = float(meta.get("duration") or (max(others) if others else 0))
    if coverage < 0.7:
        tips.append(f"The analysis followed you for about {fmt_min(sum(b_ - a_ for a_, b_ in followed))} of "
                    f"{fmt_min(dur)} ({', '.join(views.mmss(a_) + '-' + views.mmss(b_) for a_, b_ in followed[:6])}"
                    f"{', ...' if len(followed) > 6 else ''}). Everything else in this report comes from those parts. "
                    "If you were in view at other times (often after changing ends), add more pictures of yourself "
                    "on the match page so those parts are analysed too.")
    if occlusion > 0.15:
        tips.append(f"Someone blocks you in about {occlusion:.0%} of the frames: move the camera so nobody walks or "
                    "stands between it and you.")
    if view in ("F", "B"):
        tips.append("A side-on camera (level with your end line, about 3 m to your racket side, at table height) "
                    "shows most technique; front or back views hide depth and racket angle.")
    # the followed time against the video's length, as the report's coverage line says it (the sampled 'coverage'
    # read 95% where 172 of 175 s were followed: two different numbers in one report)
    fol_share = min(1.0, sum(b_ - a_ for a_, b_ in followed) / dur) if dur else coverage
    q = {"ok": True, "fps": round(fps, 1), "resolution": f"{W}x{H}", "coverage": round(coverage, 2),
         "followed_ranges": [[round(a_, 1), round(b_, 1)] for a_, b_ in followed],
         "followed_s": round(sum(b_ - a_ for a_, b_ in followed), 1), "duration_s": round(dur, 1),
         "player_size": round(size, 2), "view": view, "shoulder_torso_ratio": None if ratio is None else round(ratio, 2),
         "racket_arm_far_side": bool(racket_far), "facing_camera_share": round(facing_cam, 2), "view_stretches": sts, "facing_left_share": round(facing_left, 2), "feet_visible": round(feet, 2), "occluded": round(occlusion, 2),
         "categories": cats, "judgeable_estimate": round(judgeable, 2), "tips": tips,
         "summary": (f"About {judgeable:.0%} of your strokes should be judgeable for technique. "
                     f"Camera: {'side-on' if view == 'S' else 'diagonal' if view == 'D' else 'facing you' if view == 'F' else 'from behind' if view == 'B' else 'unknown'}, "
                     f"{fps:.0f} fps; the analysis followed you for {fol_share:.0%} of the video, at about {size:.0%} "
                     "of the picture height.")}
    json.dump(q, open(run / "quality.json", "w"), indent=1)
    print(q["summary"])
    for t in tips:
        print(" -", t)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
