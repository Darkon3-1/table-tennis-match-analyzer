"""Where each of the player's strokes sits in play: a rally stroke, or the first ball of a point (a serve, the
pre-serve routine, a ball knocked back between points), and from which camera view it was seen.

The report (app/report.py) and the posture statistics (summary.py) use this so that findings about RALLY strokes and
the ready position between shots rest only on rally strokes. Nov 2026 test (20 matches): "upright ready position"
(RPS-01) was the top issue in 8 of 20 reports, built mostly on serve stances, bouncing the ball before serving and
walking between points; of the report-cited strokes the reviewers could check, only 41% were real rally strokes.

context(run) -> {round(t, 2): {"t", "confirmed", "by", "side", "family", "view", "end", "first_ball": [reasons],
                               "gap_s"}}
- confirmed: the AI check (or the player) kept it as a stroke. Without an AI check (classes_final.json missing)
  every stroke counts as confirmed, as before.
- first_ball: why this looks like the first ball of a point rather than a rally stroke; empty for a rally stroke:
  "serve"      classified as a serve (class family; plan 4.1 makes this the main signal);
  "ai_note"    the AI check's note says serve / toss;
  "serves"     serves.json has the player serving at this moment;
  "rally_start" the first hit of an automatic rally is this stroke of the player's;
  "pause"      nobody hit the ball for PAUSE_S before it (the player's previous stroke was PAUSE_S or more earlier
               and no opponent hit within OPP_S): between points, so the "ready" stance is the serve or receive
               stance, not a ready position between shots. A stroke less than CHAIN_S after such a first ball, with no
               opponent hit between, is flagged too (bounce the ball, then serve).
  Measured on the AI-confirmed strokes the labels cover in the 20 test matches (eval/labels): these flag 84% of the
  serves (96/114) and 76% of the pre-serve routines / walking the AI kept (42/55), and 25% of the real rally strokes
  (32/130: mostly strokes after one the app missed). A report needs few, sure examples, so losing a quarter of the
  rally strokes is the cheaper error.
- view / end: the camera view of that stroke (strokes.json, per moment: players change ends); end is "front" or
  "back" (which end of the table, as the camera sees it) when the view tells, else None.
"""
import json, re
from bisect import bisect_left
from pathlib import Path

PAUSE_S = 2.2      # rally strokes of one player follow each other within ~1.0-2.0 s
OPP_S = 2.0        # an opponent hit this close before the stroke makes it a return (receive), not a first ball
CHAIN_S = 1.0      # a "stroke" this soon after a first ball, with no opponent hit between, is the same routine (the
                   # bounce before the serve and then the serve): no rally return comes back that fast. Labels: 1.0 s
                   # catches 7 more serves of 114 for 7 more rally strokes of 130; 1.3 s cost 22 rally strokes
OPP_FROM = ("strokes", "ball")
NOTE_RE = re.compile(r"\bserv(e|es|ing)\b|\btoss", re.I)
NOT_SERVE_RE = re.compile(r"receiv|return|after (the|a|his|her) serve", re.I)
# views from which the knee bend / trunk lean of the ready position can be read. From in front the thigh and trunk
# point at the camera and look vertical: 55% of ready positions read "tall" in front views vs 15-23% in side,
# diagonal and back views (Nov 2026 test, 1,360 strokes; 46% even inside rallies). The rulebook agrees: RPS-01
# "F shows head height but hides lean".
POSTURE_VIEWS = ("side", "diag", "back")


def _load(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _before(sorted_ts, t, within, gap=0.25):
    """True when some time in sorted_ts lies in [t - within, t - gap]."""
    i = bisect_left(sorted_ts, t - within)
    return i < len(sorted_ts) and sorted_ts[i] <= t - gap


def is_posture_rule(rid):
    """Rules about the stance / height between shots: judged from the 'ready' window before the stroke."""
    return rid.startswith("RPS-") or rid in ("BRR-05", "BRR-G2")


PRACTICE_OPP_S = 1.6     # no hit or serve by the opponent in this long before, and no moving ball at the racket:
                         # a practice swing between points


def _practice_swing(t, ball, c, opp_times):
    """A swing with no ball in play around the racket (contact.json: no moving ball in the frames +-0.35 s) and no
    hit or serve by the opponent just before it (opp_check.py hits, serves.json, tosses_opp.json): practising the
    stroke between points. match 2, 19 Nov 2026 (checked frame by frame 22 Nov): 1:37.68 and 2:41.48, which the report
    had judged as an arm-only drive and an upright loop. Only when the opponent was followed (their hits are known)
    and never for a serve (the toss ball moves slowly)."""
    if not ball or not opp_times or "serve" in str(c.get("family", "")):
        return False
    if ball.get("crop_fast", 0) > 0:
        return False
    return not any(t - PRACTICE_OPP_S <= o < t for o in opp_times)


def context(run):
    run = Path(run)
    strokes = _load(run / "strokes.json", []) or []
    final = _load(run / "classes_final.json")
    classes = final or _load(run / "classes.json", []) or []
    cls = {round(c["t"], 2): c for c in classes}
    kept = sorted(s["t"] for s in strokes if (cls.get(round(s["t"], 2)) or {}).get("is_stroke") is not False)
    import cvcommon as cc
    judge = cc.judge_flags(run)
    balls = {round(x["t"], 2): x["ball"] for x in (_load(run / "contact.json", {}) or {}).get("strokes", []) if x.get("ball")}
    opp_cls = _load(run / "classes_opp.json", []) or []
    opp_times = sorted([o["t"] for o in opp_cls if o.get("is_stroke") is not False]
                       + [s.get("serve_t", s["t"]) for s in (_load(run / "serves.json", {}) or {}).get("serves", [])
                          if s.get("server") == "opponent"]
                       + [x["t"] for x in (_load(run / "tosses_opp.json", {}) or {}).get("serves", [])]) if opp_cls else []
    opp = [c["t"] for c in opp_cls if c.get("is_stroke") is not False] if "strokes" in OPP_FROM else []
    ra = _load(run / "rallies_auto.json", {}) or {}
    starts = set()
    for r in ra.get("rallies", []) or []:
        hl = r.get("hit_list") or []
        if hl:
            if hl[0].get("by") == "player":
                starts.add(round(hl[0]["t"], 2))
        if "ball" in OPP_FROM:
            opp += [h["t"] for h in hl if h.get("by") == "opponent"]
    opp = sorted(opp)
    sv = _load(run / "serves.json", {}) or {}
    served = {round(s["t"], 2) for s in sv.get("serves", []) or [] if s.get("server") == "player"}
    out = {}
    prev = None
    for s in sorted(strokes, key=lambda x: x["t"]):
        t = s["t"]; k = round(t, 2)
        c = cls.get(k) or {}
        if final is None:
            confirmed = c.get("is_stroke") is not False
        else:
            confirmed = c.get("is_stroke") is not False and c.get("by") in ("ai", "player")
        why = []
        if "serve" in str(c.get("family", "")):
            why.append("serve")
        note = " ".join(str(x) for x in ((c.get("ai_answer") or {}).get("note"), c.get("note"),
                                         (c.get("checked") or {}).get("ai")) if x)
        if NOTE_RE.search(note) and not NOT_SERVE_RE.search(note):
            why.append("ai_note")
        if k in served:
            why.append("serves")
        if k in starts:
            why.append("rally_start")
        i = bisect_left(kept, t - 0.3)
        gap = round(t - kept[i - 1], 2) if i > 0 and kept[i - 1] < t - 0.3 else None
        if (gap is None or gap >= PAUSE_S) and not _before(opp, t, OPP_S):
            why.append("pause")
        elif (prev and "pause" in prev["first_ball"] and gap is not None and gap < CHAIN_S
              and not _before(opp, t, gap, gap=0.0)):
            why.append("pause")
        v = s.get("view")
        out[k] = {"t": t, "confirmed": confirmed, "by": c.get("by"), "side": c.get("side"),
                  "family": c.get("family"), "view": v, "end": v if v in ("front", "back") else None,
                  "first_ball": why, "gap_s": gap, "judge": judge.get(k),
                  "no_ball": _practice_swing(t, balls.get(k), c, opp_times)}
        if confirmed:
            prev = out[k]
    return out


def rally_stroke(info):
    """A confirmed stroke inside a rally (not a serve or other first ball of a point)."""
    return bool(info) and info["confirmed"] and not info["first_ball"]


def posture_ok(info):
    """A rally stroke whose ready position this camera view can show (knee bend, trunk lean)."""
    return rally_stroke(info) and info.get("view") in POSTURE_VIEWS
