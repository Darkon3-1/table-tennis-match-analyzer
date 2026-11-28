"""Pass 5b: rule-based stroke classification from pose features (no AI). Ambiguous strokes are flagged
for the AI with the 4-frame sheet.

python classify_code.py <run_dir> [--eval <dryrun_work_dir>] [--suffix _opp]

Writes <run_dir>/classes.json: [{"t", "side", "family", "conf", "needs_ai", "why"}].
--suffix _opp classifies the opponent's strokes (strokes_opp.json -> classes_opp.json), from pose only.
Push vs drive: when racket.json (racket path) and ball_features.json (contact height) both measured the stroke with
at least medium confidence (>= 0.5), "under" + contact below chest -> push and "through"/"over" at chest height ->
drive; otherwise the pose logic below decides (the files are optional; the opponent never uses them).
Thresholds come from the benchmark video (medians per dry-run class, side view from the free-arm side);
they must be re-checked against the owner's gold-standard labels and other camera angles.
"""
import argparse, json, sys
from collections import Counter
from pathlib import Path

import numpy as np

MIN_CONF = 0.5             # 'medium' or better (app/vision.py uses the same levels)
LOW_SHARE = 0.62           # contact below this share of body height (ankles to head) = below the chest
CHEST = (0.62, 0.85)       # chest to shoulder height
LOW_CM = 25.0              # or, when measured from the table itself, at most this far above the table top


def measured(run):
    """{round(t, 3): (path, path conf, share of height, cm above table or None, height conf)} for the player's strokes
    from racket.json + ball_features.json (either may be missing)."""
    def load(name):
        try:
            return json.loads((run / name).read_text(encoding="utf-8")).get("strokes", [])
        except (OSError, ValueError, AttributeError):
            return []
    rk = {round(r["t"], 3): r for r in load("racket.json")}
    out = {}
    for b in load("ball_features.json"):
        k = round(b["t"], 3)
        h = b.get("contact_height") or {}
        r = rk.get(k) or {}
        cm = h.get("cm_above_table") if (h.get("method") or "").startswith("table edge") else None
        out[k] = (r.get("path"), r.get("conf") or 0.0, h.get("share_of_height"), cm, h.get("conf") or 0.0)
    for k, r in rk.items():
        out.setdefault(k, (r.get("path"), r.get("conf") or 0.0, None, None, 0.0))
    return out


def ball_says(meas):
    """('push' | 'drive' | None, note): only when the racket path AND the contact height are measured with at least
    medium confidence and fit one of the two clear patterns."""
    if not meas:
        return None, ""
    path, pc, share, cm, hc = meas
    if path in (None, "unknown") or pc < MIN_CONF or hc < MIN_CONF or (share is None and cm is None):
        return None, ""
    note = f"measured racket path {path} ({pc:.2f}), contact " +         (f"{cm:.0f} cm above the table" if cm is not None else f"at {share:.2f} of height") + f" ({hc:.2f})"
    low = cm <= LOW_CM if cm is not None else share < LOW_SHARE
    if path == "under" and low:
        return "push", note
    if path in ("through", "over") and share is not None and CHEST[0] <= share <= CHEST[1]:
        return "drive", note
    return None, note


WALK = 0.5                 # feet moving more than this (body heights in 1 s around the stroke): maybe walking
SWING_FH_PRE = 1.0         # racket hand this far out on the racket side in the backswing (shoulder widths) = forehand
SWING_BH_PRE = 0.5         # backswing at most this far out, then
SWING_OPEN = 0.5           # opening out at least this much towards the racket side = backhand
SWING_CROSS = -0.6         # from at least 0.6 out, crossing back at least this much = forehand


def swing_cue(p):
    """('FH' | 'BH', strong, text) from the racket hand's path across the body, or None. strokes.py gives the hand
    side (shoulder widths from the middle of the shoulders, + = out on the racket-arm side, from the player's own
    left/right keypoints, so the same from either end of the table and whether the camera sees the front or the back)
    over the backswing ('pre', -0.4..-0.2 s) and contact ('post', 0..+0.2 s). A forehand is taken back on the racket
    side and swings forward and across; a backhand (and a backhand serve) starts across the body and opens out. The
    contact-time side alone mixes them up: a forehand's finish crosses the body (matches 18, 21: far-end forehands
    read as backhands) and a backhand serve ends out on the racket side (matches 10, 13: read as forehands)."""
    hs = p.get("hand_side") or {}
    pre, post = hs.get("pre"), hs.get("post")
    if pre is not None and pre >= SWING_FH_PRE:
        return "FH", pre >= SWING_FH_PRE + 0.3, f"pre={pre} (backswing out on the racket side)"
    if pre is None or post is None:
        return None
    d = round(post - pre, 2)
    if pre <= SWING_BH_PRE and d >= SWING_OPEN:
        return "BH", d >= 1.0, f"pre={pre} post={post} (opens out from across the body)"
    fin = hs.get("finish")
    # ... and stays across in the finish: a hand that dips across and comes straight back is no clear swing
    if pre >= 0.6 and d <= SWING_CROSS and (fin is None or fin - pre <= SWING_CROSS):
        return "FH", d <= -1.0, f"pre={pre} post={post} (crosses the body from the racket side)"
    return None


def classify(p, meas=None):
    f = p.get("hand_fwd") or {}
    fb, fc = f.get("backswing"), f.get("contact")
    sp, tr, ri = p["peak_speed"], p.get("hand_travel"), p.get("hand_rise")
    wh = (p["measures"].get("contact") or {}).get("wrist_h")
    why = []
    # side, from two cues: (1) forward: the racket hand behind the shoulder line in the backswing = forehand, in
    # front = backhand (only from side-on and diagonal angles; None end-on); (2) body side: the racket hand out on
    # the racket-arm side at contact = forehand, across the body = backhand (front, back and diagonal angles; the
    # same from either end of the table). A strong cue beats a weak one; a real disagreement is left to the AI.
    def fwd_cue():
        # same strengths as before this was combined: a clear backswing (FH <= -0.15, BH >= 0.08) is a strong cue
        if fb is not None and fb <= -0.08:
            return "FH", fb <= -0.15
        if fb is not None and fb >= 0.04:
            return "BH", fb >= 0.08
        if fb is None and fc is not None and (fc >= 0.3 or fc <= 0.0):
            return ("BH" if fc >= 0.3 else "FH"), False
        return None

    def body_cue():
        hs = (p.get("hand_side") or {}).get("contact")
        if hs is None:
            return None
        why.append(f"hand_side={hs}" + (f" ({p['view']})" if p.get("view") else ""))
        if hs >= 0.6:
            return "FH", hs >= 1.0
        if hs <= 0.0:
            return "BH", hs <= -0.2
        return None
    fc_, bc_, sw_ = fwd_cue(), body_cue(), swing_cue(p)
    if sw_:
        # the swing's direction across the body decides when it is clear (Nov 2026 checked strokes: 35 of 52 right
        # against 7 of 52 for the cues below; frames checked by eye for matches 9, 10, 11, 13, 18)
        side = sw_[0]
        others = [c for c in (fc_, bc_) if c]
        sconf = "high" if sw_[1] and all(c[0] == side for c in others) else "medium"
        why.append(f"swing {sw_[2]}")
    elif fc_ and bc_ and fc_[0] != bc_[0] and p.get("view") in ("front", "back", "diag") and bc_[1]:
        # filmed from in front, behind or diagonally the forward cue mixes "in front of the body" with "towards the
        # camera": a clear body-side reading wins (checked by eye: 1:08.23 and 1:15.73 were forehands, forward said BH)
        side, sconf = bc_[0], "medium"
        why.append("body side wins over the forward cue at this camera angle")
    elif fc_ and bc_:
        if fc_[0] == bc_[0]:
            side, sconf = fc_[0], "high" if (fc_[1] or bc_[1]) else "medium"
        elif bc_[1] and not fc_[1]:
            side, sconf = bc_[0], "medium"
        elif fc_[1] and not bc_[1]:
            side, sconf = fc_[0], "medium"
        else:
            side, sconf = "unclear", "low"
            why.append("forward and body-side cues disagree")
    elif fc_ or bc_:
        cue = fc_ or bc_                   # one cue alone: as sure as it is (strong -> high, as before; else medium)
        side, sconf = cue[0], "high" if cue[1] else "medium"
    else:
        side, sconf = "unclear", "low"
    why.append(f"fwd_backswing={fb}")
    mb, mf = (p["measures"].get("backswing") or {}), (p["measures"].get("finish") or {})
    if (mb.get("thigh_deg") or 0) - (mf.get("thigh_deg") or 99) >= 15 and \
            (mb.get("trunk_deg") or 0) - (mf.get("trunk_deg") or 99) >= 12 and abs(ri or 0) < 0.15:
        why.append("maybe not a stroke: the body straightens up while the hand barely rises (picking up the ball?)")
    if (p.get("body_move") or 0) > WALK:
        why.append(f"maybe not a stroke: the player moves {p['body_move']} body heights in 1 s (walking?)")
    if tr is None or ri is None:
        return side, "unclear", "low", True, why + ["hand path not measured"]
    if tr < 0.08:
        return side, "block", "medium" if sconf != "low" else "low", sconf == "low", why + [f"travel={tr}"]
    if side == "FH":
        fam = "loop" if ri >= 0.55 and sp >= 6.5 else "topspin (drive or loop)"
        b, note = ball_says(meas)
        if b == "push" and fam != "loop":           # racket under the ball, met low: a forehand push
            return side, "push", "medium" if sconf != "low" else "low", sconf == "low", why + [note + " -> push"]
        return side, fam, "medium" if sconf != "low" else "low", sconf == "low", why + [f"speed={sp} rise={ri}"]
    if side == "BH":
        votes = [sp < 2.8, ri < 0.15, wh is not None and wh > 0.32]
        n = sum(votes)
        if n >= 2:
            fam, fconf = "push", "medium" if n == 3 else "low"
            # a slow, flat backhand met high (racket wrist in the upper half between shoulder and hip) is as often a
            # gentle drive (beginners, children) as a push. What decides it is the racket going under the ball
            # (push) or through/over it (drive), which pose can't see, so the AI checks the frames
            if wh is not None and wh < 0.45:
                fconf = "low"
        else:
            fam, fconf = "drive", "medium" if n == 0 else "low"
        if tr < 0.22 and sp >= 2.5 and ri >= 0.1:
            fam, fconf = "flick", "low"
        b, note = ball_says(meas)
        if b and fam in ("push", "drive"):          # racket path + contact height settle push vs drive
            if b != fam:
                why.append(f"pose said {fam}")
            fam, fconf = b, "medium"
            why.append(note + f" -> {b}")
        conf = "low" if "low" in (sconf, fconf) else "medium"
        return side, fam, conf, conf == "low", why + [f"speed={sp} rise={ri} wrist_h={wh} votes_push={n}"]
    return side, "unclear", "low", True, why


def serve_guess(p, o):
    """The first swing after a pause (strokes.py rally_start) is a serve or a receive; pose alone can't tell them
    apart (Nov 2026 labels: rally starts hold 70 of 93 checked serves, but in the labelled windows about half of them
    are receives or pre-serve ball handling). So it is labelled "serve" with LOW confidence: never judged as a serve
    or a drive on the code's word alone, always checked by the AI, which is told it is a rally start. The rally
    stroke the code saw is kept in "stroke_guess" for the AI and for a run without AI."""
    if not p.get("rally_start"):
        return {"rally_start": False}
    pause = p.get("pause_s")
    why = o["why"] + ("; " if o["why"] else "") + (f"first swing after a {pause:.1f} s pause: a serve or a receive"
                                                   if pause is not None else "first swing seen: a serve or a receive")
    return {"family": "serve", "conf": "low", "needs_ai": True, "why": why, "rally_start": True,
            "pause_s": pause, "stroke_guess": f"{o['side']} {o['family']} ({o['conf']})"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--eval")
    ap.add_argument("--suffix", default="", help="'_opp': the opponent (strokes_opp.json -> classes_opp.json)")
    a = ap.parse_args()
    run = Path(a.run)
    import re
    if not re.fullmatch(r"(_[a-z]{1,10})?", a.suffix):
        raise SystemExit("--suffix must be empty or like _opp")
    P = json.load(open(run / f"strokes{a.suffix}.json"))
    M = measured(run) if not a.suffix else {}          # ball/racket measurements exist for the player only
    out = []
    for p in P:
        side, fam, conf, needs, why = classify(p, M.get(round(p["t"], 3)))
        o = {"t": p["t"], "side": side, "family": fam, "conf": conf, "needs_ai": needs, "why": "; ".join(why)}
        sw = swing_cue(p)
        if sw and sw[0] == side:
            # the side came from the swing's direction: analyze.py keeps a strong one against an unsure AI side
            o["side_cue"] = {"by": "swing", "strong": bool(sw[1])}
        if not a.suffix:
            o.update(serve_guess(p, o))
        out.append(o)
    json.dump(out, open(run / f"classes{a.suffix}.json", "w"), indent=1)
    if M:
        print(f"racket/contact measurements used for {sum(1 for o in out if 'measured racket' in o['why'] and '->' in o['why'])} strokes")
    c = Counter((o["side"], o["family"]) for o in out)
    print(f"{len(out)} strokes; needs AI: {sum(o['needs_ai'] for o in out)}")
    print(c.most_common())
    if a.eval:
        lab = {}
        for g in ("fh", "bh_rally", "short", "unclear", "serve"):
            fp = Path(a.eval) / f"stage2_{g}.json"
            for s in json.load(open(fp, encoding="utf-8"))["strokes"]:
                if s.get("family") in ("push", "drive", "loop", "flick", "block") and s.get("side") in ("FH", "BH") \
                        and s.get("class_conf") in ("medium", "high"):
                    lab[s["t"]] = (s["side"], s["family"])
        pt = np.array([o["t"] for o in out])
        n = side_ok = fam_ok = conf_n = conf_ok = 0
        for t, (side, fam) in lab.items():
            j = int(np.argmin(abs(pt - t)))
            if abs(pt[j] - t) > 0.35:
                continue
            o = out[j]; n += 1
            s_ok = o["side"] == side
            f_ok = o["family"] == fam or (side == "FH" and fam in ("drive", "loop") and o["family"].startswith("topspin"))
            side_ok += s_ok; fam_ok += s_ok and f_ok
            if not o["needs_ai"]:
                conf_n += 1; conf_ok += s_ok and f_ok
        print(f"vs dry run (medium/high labels): side {side_ok}/{n}, side+type {fam_ok}/{n}; "
              f"of the {conf_n} not sent to AI: {conf_ok} right")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
