"""Technique checks computed in code, per stroke and per rule, with "not assessable from this camera" as an outcome.

import technique_checks; technique_checks.run_checks(run_dir, level="intermediate", hand="right")
python technique_checks.py <run_dir> [--level intermediate] [--hand right]      (prints the summary)

The rulebook judging is done by the vision AI on a few frames per stroke. Research (Nov 2026): vision AIs judge
movement quality little above chance and lean towards "correct"; 2-D pose angles are off by 15-29 deg at the knee
and 29-37 deg at the elbow, worst when a limb points at the camera. So the measurable rules are checked here, with
broad thresholds by LEVEL (never age), and every check first asks whether this camera can show it:

  RPS-01  standing tall between shots   ready thigh AND trunk angle < TALL_DEG[level] from vertical
          not assessable: seen from the front (every stance looks tall), legs not measured, a serve or the moment
          before one (the serve stance is upright by design), fewer than 3 ready frames
  BHD-03  backhand drive with a locked arm   elbow >= LOCKED_DEG at contact
          not assessable: elbow not measured, the upper arm or forearm foreshortened (projected length under
          FORESHORTEN of the player's usual length: the arm points at the camera and the angle is meaningless)
  BRR-12  free arm hanging low   free hand at hip height or lower at contact (forehand strokes only: on the
          backhand a hand near the waist is correct)
          not assessable: free hand not seen at contact
  FHD-01  arm-only forehand (no trunk turn)   shoulder line hardly changes between backswing and contact
          (|change of shoulder width / torso length| < TURN_MIN)  -- provisional, never shown as an issue alone
          not assessable: seen side-on (a trunk turn hardly changes the projected shoulder width), shoulders or
          hips not seen in both frames

Per rule: assessed / issue / not-assessable counts with the reasons, and a verdict: "issue" (share >= ISSUE_SHARE
of at least MIN_ASSESSED strokes), "ok" (share <= OK_SHARE), "mixed", or "not assessable" (fewer than MIN_ASSESSED
assessable, with the main reason). Writes <run_dir>/technique_checks.json.
"""
import argparse, json, math, sys
from collections import Counter
from pathlib import Path

import numpy as np

import cvcommon as cc

TALL_DEG = {"starter": 8, "beginner": 8, "improver": 9, "intermediate": 10, "advanced": 12, "expert": 12}
LOCKED_DEG = 160
FREE_LOW = 0.95                 # free_wrist_h: 0 = shoulder, 1 = hip
FORESHORTEN = 0.7
TURN_MIN = 0.04                  # Nov 2026: AI-flagged arm-only strokes 0.03, the rest 0.08 (0.12 flagged 62% of them)
MIN_ASSESSED, ISSUE_SHARE, OK_SHARE = 3, 0.4, 0.15
POSTURE_VIEWS = ("side", "diag", "back")
TITLES = {"RPS-01": "Standing tall between shots", "BHD-03": "Backhand drive with a locked arm",
          "BRR-12": "Free arm hanging low", "FHD-01": "Arm-only forehand (little trunk turn)"}
PROVISIONAL = {"FHD-01"}


def _seg(kp, a, b):
    if kp[a, 2] < cc.MINC or kp[b, 2] < cc.MINC:
        return None
    return float(np.hypot(*(kp[a, :2] - kp[b, :2])))


def _usual(dense, a, b):
    """The player's usual projected length of a limb segment (90th percentile over the match: the limb side-on)."""
    v = [x for x in (_seg(dense.kp[k], a, b) for k in range(0, len(dense.t), 3)) if x]
    return float(np.percentile(v, 90)) if len(v) >= 20 else None


def _shoulder_ratio(dense, t):
    k = dense.near(t, 0.05)
    if k is None:
        return None
    kp = dense.kp[k]
    sw = _seg(kp, 5, 6)
    if sw is None or min(kp[11, 2], kp[12, 2]) < cc.MINC:
        return None
    torso = float(np.hypot(*((kp[5, :2] + kp[6, :2]) / 2 - (kp[11, :2] + kp[12, :2]) / 2)))
    return sw / torso if torso > 1 else None


def check_stroke(s, c, info, dense, usual, level, hand):
    """[(rule, verdict 'ok' | 'issue' | 'na', value, why)] for one stroke (s = strokes.json row, c = its class,
    info = rally_context entry)."""
    out = []
    fam, side = str(c.get("family") or ""), c.get("side")
    serve = "serve" in fam or bool(info and info.get("first_ball"))
    view = s.get("view")
    # RPS-01: standing tall between shots
    r = s.get("ready") or {}
    if serve:
        out.append(("RPS-01", "na", None, "a serve or the moment before one"))
    elif view not in POSTURE_VIEWS:
        out.append(("RPS-01", "na", None, "seen from the front: every stance looks tall from there"))
    elif r.get("n", 0) < 3 or r.get("thigh_deg") is None or r.get("trunk_deg") is None:
        out.append(("RPS-01", "na", None, "legs or trunk not seen before the stroke"))
    else:
        tall = r["thigh_deg"] < TALL_DEG.get(level, 10) and r["trunk_deg"] < TALL_DEG.get(level, 10)
        out.append(("RPS-01", "issue" if tall else "ok", round(max(r["thigh_deg"], r["trunk_deg"]), 1),
                    f"thigh {r['thigh_deg']:.0f} deg, trunk {r['trunk_deg']:.0f} deg from vertical"))
    m = (s.get("measures") or {}).get("contact") or {}
    # BHD-03: locked backhand arm (backhand drives)
    if side == "BH" and fam == "drive":
        el = m.get("elbow_deg")
        k = dense.near(s["t"], 0.05) if dense is not None else None
        sh, elb, wr = (6, 8, 10) if hand == "right" else (5, 7, 9)
        short = None
        if k is not None and usual:
            up, fo = _seg(dense.kp[k], sh, elb), _seg(dense.kp[k], elb, wr)
            if up and usual.get("upper") and up < FORESHORTEN * usual["upper"]:
                short = "upper arm"
            elif fo and usual.get("fore") and fo < FORESHORTEN * usual["fore"]:
                short = "forearm"
        if el is None:
            out.append(("BHD-03", "na", None, "elbow not seen at contact"))
        elif short:
            out.append(("BHD-03", "na", None, f"the {short} points at the camera, so the elbow angle can't be read"))
        else:
            out.append(("BHD-03", "issue" if el >= LOCKED_DEG else "ok", round(el), f"elbow {el:.0f} deg at contact"))
    # BRR-12: free arm hanging low (forehands; on the backhand a hand near the waist is correct)
    if side == "FH" and not serve:
        fw = m.get("free_wrist_h")
        if fw is None:
            out.append(("BRR-12", "na", None, "free hand not seen at contact"))
        else:
            out.append(("BRR-12", "issue" if fw >= FREE_LOW else "ok", round(fw, 2),
                        "free hand at hip height or lower" if fw >= FREE_LOW else "free hand up"))
    # FHD-01: arm-only forehand drive / loop (provisional)
    if side == "FH" and fam in ("drive", "loop", "topspin (drive or loop)") and dense is not None:
        if view == "side":
            out.append(("FHD-01", "na", None, "seen side-on: a trunk turn hardly shows from there"))
        else:
            a, b = _shoulder_ratio(dense, s["t"] - 0.3), _shoulder_ratio(dense, s["t"])
            if a is None or b is None:
                out.append(("FHD-01", "na", None, "shoulders or hips not seen at backswing and contact"))
            else:
                d = abs(b - a)
                out.append(("FHD-01", "issue" if d < TURN_MIN else "ok", round(d, 2),
                            f"shoulder line changed {d:.2f} torso lengths from backswing to contact"))
    return out


def run_checks(run, level="intermediate", hand="right", write=True):
    run = Path(run)
    level = (level or "intermediate").lower()
    strokes = cc.kept_strokes(run)
    final = cc.load_json(run / "classes_final.json") or cc.load_json(run / "classes.json", []) or []
    C = {round(c["t"], 2): c for c in final}
    try:
        import rally_context
        ctx = rally_context.context(run)
    except Exception:
        ctx = {}
    dense = cc.Dense(run) if (run / "dense.jsonl").exists() else None
    sh, elb, wr = (6, 8, 10) if hand == "right" else (5, 7, 9)
    usual = {"upper": _usual(dense, sh, elb), "fore": _usual(dense, elb, wr)} if dense is not None else None
    per, agg = [], {}
    for s in strokes:
        k = round(s["t"], 2)
        info = ctx.get(k) if ctx else None
        if info is not None and (info.get("no_ball") or info.get("judge") == "not_stroke"):
            continue                                   # practice swings / moments the judge said held no stroke
        res = check_stroke(s, C.get(k, {}), info, dense, usual, level, hand)
        if res:
            per.append({"t": s["t"], "results": [{"rule": r, "verdict": v, "value": val, "why": w} for r, v, val, w in res]})
        for r, v, val, w in res:
            a = agg.setdefault(r, {"assessed": 0, "issue": 0, "na": 0, "reasons": Counter(), "issue_times": [],
                                   "values": []})
            if v == "na":
                a["na"] += 1; a["reasons"][w] += 1
            else:
                a["assessed"] += 1
                if val is not None:
                    a["values"].append(val)
                if v == "issue":
                    a["issue"] += 1; a["issue_times"].append(s["t"])
    checks = {}
    for r, a in agg.items():
        share = a["issue"] / a["assessed"] if a["assessed"] else None
        if a["assessed"] < MIN_ASSESSED:
            verdict = "not assessable"
        elif share >= ISSUE_SHARE:
            verdict = "issue"
        elif share <= OK_SHARE:
            verdict = "ok"
        else:
            verdict = "mixed"
        main = a["reasons"].most_common(1)[0][0] if a["reasons"] else None
        checks[r] = {"title": TITLES[r], "verdict": verdict, "assessed": a["assessed"], "issue": a["issue"],
                     "not_assessable": a["na"], "share": round(share, 2) if share is not None else None,
                     "median_value": round(float(np.median(a["values"])), 2) if a["values"] else None,
                     "main_reason": main, "reasons": dict(a["reasons"].most_common()),
                     "examples": a["issue_times"][:8], "provisional": r in PROVISIONAL}
    out = {"version": 1, "level": level, "thresholds": {"tall_deg": TALL_DEG.get(level, 10), "locked_deg": LOCKED_DEG,
                                                         "free_low": FREE_LOW, "foreshorten": FORESHORTEN,
                                                         "turn_min": TURN_MIN},
           "checks": checks, "strokes": per}
    if write:
        cc.write_json(run / "technique_checks.json", out, indent=1)
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--level", default="intermediate"); ap.add_argument("--hand", default="right")
    a = ap.parse_args()
    res = run_checks(a.run, a.level, a.hand, write=False)
    for r, c in res["checks"].items():
        print(f"{r} {c['title']}: {c['verdict']} - {c['issue']}/{c['assessed']} assessed, {c['not_assessable']} not "
              f"assessable ({c['main_reason']}){' [provisional]' if c['provisional'] else ''}")
