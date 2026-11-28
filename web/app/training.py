"""Training sessions (drills, not matches): what a session counts as reps, and the session report computed in code
(no AI): number of reps, consistency of the key measurements over the reps, improvement within the session (first
third vs last third, with a minimum-sample rule) and the best and worst reps.

A match row is a training session when matches.kind = 'training'; matches.drill holds the drill focus (DRILLS).
The pipeline is the same as for a match; the AI step still judges the strokes as usual.

Measurements per rep come from pipeline/strokes.py (strokes.json):
  elbow   racket-arm elbow angle at contact (degrees, 180 = straight arm)
  knee    thigh angle from vertical at contact (degrees, 0 = standing straight, larger = more knee/hip bend)
  rise    racket-hand rise from backswing to finish, in % of body height (hand_rise x 100)
  finish  racket-hand height at the finish: 0 = hip level, 100 = shoulder level, above 100 = above the shoulder
          ((1 - finish wrist_h) x 100)
  contact ball contact height in % of the player's height (ankles 0, top of the head 100), from ball tracking
          (app/vision.py, ball_features.json); only strokes measured with at least medium confidence, and the
          measurement is shown only when some reps have it
Thresholds are provisional, like the other measurement thresholds of the app.
"""
import json, statistics
from html import escape
from pathlib import Path

DRILLS = [("fh_topspin", "Forehand topspin (drive or loop)"), ("bh_drive", "Backhand drive / topspin"),
          ("push", "Push (forehand or backhand)"), ("block", "Block"), ("flick", "Flick"), ("serve", "Serve"),
          ("footwork", "Footwork (every stroke counts)"), ("free", "Free play (every stroke counts)")]
DRILL_LABEL = dict(DRILLS)
SHORT = {"fh_topspin": "Forehand topspin", "bh_drive": "Backhand drive", "push": "Push", "block": "Block",
         "flick": "Flick", "serve": "Serve", "footwork": "Footwork", "free": "Free play"}
MIN_PER_THIRD = 4          # a first-vs-last-third comparison needs at least this many measured reps in each third
DELTA_FAULTS = 0.15        # same step as progress.DELTA: change in the share of AI-judged reps with a fault
# key, label, unit, "tight" spread (sd) for "very consistent", change needed to call a level different, words up/down
MEASURES = [
    ("elbow", "Elbow angle at contact", "°", 6, 8, ("a straighter arm", "a more bent arm")),
    ("knee", "Knee bend at contact", "°", 4, 5, ("more knee bend", "standing taller")),
    ("rise", "Hand rise through the stroke", "%", 6, 8, ("a more upward swing", "a flatter swing")),
    ("finish", "Finish height", "", 8, 10, ("a higher finish", "a lower finish")),
    ("contact", "Contact height (ball tracking)", "%", 3, 4, ("contact higher on the body", "contact lower on the body")),
]
EXPLAIN = {"elbow": "180° = straight arm", "knee": "angle of the thigh from vertical; 0° = standing straight",
           "rise": "how far the racket hand rises from backswing to finish, in % of body height",
           "finish": "racket hand at the finish: 0 = hip level, 100 = shoulder level",
           "contact": "where the ball met the racket, in % of body height (ankles 0, head 100), when ball tracking measured it"}


def clean_kind(kind, drill):
    """Validated (kind, drill) from a form: ('match', None) or ('training', <drill key>)."""
    kind = (kind or "match").strip().lower()
    if kind == "match":
        return "match", None
    if kind != "training":
        raise ValueError("choose Match or Training session")
    drill = (drill or "").strip()
    if drill not in DRILL_LABEL:
        raise ValueError("choose the drill focus of the training session")
    return "training", drill


def is_training(m):
    return bool(m) and (m.get("kind") if hasattr(m, "get") else None) == "training"


def label(drill):
    return DRILL_LABEL.get(drill or "", "Training")


def short(drill):
    return SHORT.get(drill or "", "Training")


# ---------------------------------------------------------------- strokes and their types
def group(side, fam):
    """Stroke type used to count reps and to find comparable strokes ('FH topspin' covers drive and loop)."""
    side, fam = side or "unclear", fam or "unclear"
    if side not in ("FH", "BH"):
        return "Unclear"
    if fam in ("drive", "loop", "topspin (drive or loop)"):
        return "FH topspin" if side == "FH" else "BH drive"
    if fam == "unclear":
        return f"{side} (type unclear)"
    return f"{side} {fam}"


def is_rep(drill, side, fam):
    if drill in ("footwork", "free"):
        return True
    g = group(side, fam)
    if drill == "fh_topspin":
        return g == "FH topspin"
    if drill == "bh_drive":
        return g == "BH drive"
    return side in ("FH", "BH") and fam == drill        # push, block, flick, serve: either side


def stroke_types(m):
    """{round(t, 2): (side, family)} of the match's strokes: the final classes (after the AI's classification, if it
    ran) with the player's corrections on top; strokes marked not a stroke / not me are left out."""
    from . import matchinfo
    run = Path(m["run_dir"])
    p = run / "classes_final.json"
    if not p.exists():
        p = run / "classes.json"
    cls = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
    skip, fixes = matchinfo.excluded_times(m["id"]), matchinfo.type_fixes(m["id"])
    out = {}
    for c in cls:
        k = round(c["t"], 2)
        if k in skip:
            continue
        side, fam = c.get("side") or "unclear", c.get("family") or "unclear"
        if k in fixes:
            side, fam = fixes[k].split(" ", 1)
        elif not c.get("is_stroke", True):
            continue
        out[k] = (side, fam)
    return out


def strokes(m):
    """The match's strokes (strokes.json rows) that still count, with 'side', 'family', 'group' added."""
    from . import matchinfo
    run = Path(m["run_dir"])
    if not (run / "strokes.json").exists():
        return []
    types, skip = stroke_types(m), matchinfo.excluded_times(m["id"])
    has_classes = (run / "classes_final.json").exists() or (run / "classes.json").exists()
    try:                                   # contact height from ball tracking, when measured confidently
        from .vision import contact_shares
        shares = contact_shares(run)
    except Exception:
        shares = {}
    out = []
    for s in json.loads((run / "strokes.json").read_text(encoding="utf-8")):
        k = round(s["t"], 2)
        if k in skip or (has_classes and k not in types):
            continue
        side, fam = types.get(k, ("unclear", "unclear"))
        out.append(dict(s, side=side, family=fam, group=group(side, fam), contact_share=shares.get(k)))
    return sorted(out, key=lambda s: s["t"])


def ai_by_stroke(m):
    """{round(t, 2): {"faults": {rule: status}, "good": [rules], "judged": True}} from the AI step's judgements (both
    the stroke-type pass and the fundamentals pass); strokes and findings the player rejected are left out."""
    from . import matchinfo
    p = Path(m["run_dir"]) / "ai_results.json"
    if not p.exists():
        return {}
    res = json.loads(p.read_text(encoding="utf-8"))
    skip, wrong = matchinfo.excluded_times(m["id"]), matchinfo.wrong_findings(m["id"])
    out = {}
    for j in res.get("judged", []):
        k = round(j["t"], 2)
        if k in skip:
            continue
        e = out.setdefault(k, {"faults": {}, "good": [], "judged": True})
        for f in j.get("faults", []):
            if f.get("rule") and f["rule"] not in wrong:
                st = f.get("status", "possible")
                if e["faults"].get(f["rule"]) != "fault":
                    e["faults"][f["rule"]] = st
        for g in j.get("good", []):
            if g.get("rule") and g["rule"] not in e["good"]:
                e["good"].append(g["rule"])
    return out


def values(s):
    """The four key measurements of one stroke (None when not measured)."""
    mc, mf = (s.get("measures") or {}).get("contact") or {}, (s.get("measures") or {}).get("finish") or {}
    rise, fin = s.get("hand_rise"), mf.get("wrist_h")
    return {"elbow": mc.get("elbow_deg"), "knee": mc.get("thigh_deg"),
            "rise": round(rise * 100, 1) if rise is not None else None,
            "finish": round((1 - fin) * 100, 1) if fin is not None else None,
            "contact": round(s["contact_share"] * 100, 1) if s.get("contact_share") is not None else None}


# ---------------------------------------------------------------- the session report
def _sd(v):
    return statistics.stdev(v) if len(v) >= 2 else 0.0


def _spread_label(sd, tight):
    return "very consistent" if sd <= tight else "fairly consistent" if sd <= 2 * tight else "varies a lot"


def _better(key, drill, before):
    """'up' / 'down' when one direction is known to be better for this measurement and drill, else None."""
    if key == "knee" and before is not None and before < 35:
        return "up"                 # more knee bend (rulebook: thigh < 10 deg from vertical is standing too tall)
    if key == "elbow" and drill == "bh_drive" and before is not None and before >= 150:
        return "down"               # a locked elbow at contact on backhand drives (>= 160 deg) is a rulebook fault
    return None


def _fmt(key, v):
    if v is None:
        return "–"
    return f"{v:.0f}°" if key in ("elbow", "knee") else f"{v:+.0f}%" if key == "rise" else \
        f"{v:.0f}%" if key == "contact" else f"{v:.0f}"


def thirds(n):
    """Index ranges of the first and last third of n reps (equal sizes)."""
    k = n // 3
    return (0, k), (n - k, n)


def compare_thirds(key, tight, delta, words, drill, first, last):
    """Plain-language verdict for one measurement: first third vs last third (values lists)."""
    if len(first) < MIN_PER_THIRD or len(last) < MIN_PER_THIRD:
        return {"ok": False, "text": f"not enough measured reps (needs {MIN_PER_THIRD} in the first and in the last "
                                     f"third; has {len(first)} and {len(last)})", "verdict": "not enough to judge"}
    a, b = statistics.median(first), statistics.median(last)
    sa, sb = _sd(first), _sd(last)
    d = b - a
    pref = _better(key, drill, a)
    if abs(d) < delta:
        level, lv = "about the same", 0
    else:
        level, lv = f"{words[0] if d > 0 else words[1]} by the end", (1 if d > 0 else -1)
    good = None
    if lv and pref:
        good = (lv > 0) == (pref == "up")
        level += " (better)" if good else " (worse)"
    if sb <= 0.75 * sa and sa - sb >= tight / 2:
        spread, st = "steadier", 1
    elif sb >= 1.33 * sa and sb - sa >= tight / 2:
        spread, st = "less steady", -1
    else:
        spread, st = "similar spread", 0
    if good is True or (good is None and not lv and st > 0):
        verdict = "improved"
    elif good is False or (good is None and not lv and st < 0):
        verdict = "worse"
    elif lv and good is None:
        verdict = "changed"
    else:
        verdict = "unchanged"
    return {"ok": True, "first": a, "last": b, "sd_first": sa, "sd_last": sb, "level": level, "spread": spread,
            "verdict": verdict, "text": f"{level}; {spread} (±{sa:.0f} → ±{sb:.0f})"}


def chart(points, key, first_rng, last_rng, first_med=None, last_med=None, w=320, h=120):
    """Small SVG chart of one measurement over the session: one dot per rep (x = time), the median of the first third
    (blue) and of the last third (orange) as short lines. points: [(t, value, tag)], tag 'best' / 'worst' / ''."""
    pts = [(t, v, tag) for t, v, tag in points if v is not None]
    if len(pts) < 2:
        return ""
    L, R, T, B = 34, 8, 8, 18
    t0, t1 = points[0][0], points[-1][0]
    lo, hi = min(v for _, v, _ in pts), max(v for _, v, _ in pts)
    pad = max(2.0, (hi - lo) * 0.15)
    lo, hi = lo - pad, hi + pad
    X = lambda t: L + (t - t0) / max(1e-6, t1 - t0) * (w - L - R)
    Y = lambda v: T + (hi - v) / max(1e-6, hi - lo) * (h - T - B)
    unit = "°" if key in ("elbow", "knee") else ""
    out = [f'<svg class="mini" viewBox="0 0 {w} {h}" role="img" aria-label="{escape(dict((m[0], m[1]) for m in MEASURES)[key])}'
           f' per rep over the session">']
    if first_rng[1] > first_rng[0] and last_rng[1] > last_rng[0]:
        fa, fb = points[first_rng[0]][0], points[first_rng[1] - 1][0]
        la, lb = points[last_rng[0]][0], points[last_rng[1] - 1][0]
        out.append(f'<rect x="{X(fa) - 4:.1f}" y="{T}" width="{X(fb) - X(fa) + 8:.1f}" height="{h - T - B}" fill="#3b82f6" fill-opacity=".07"/>')
        out.append(f'<rect x="{X(la) - 4:.1f}" y="{T}" width="{X(lb) - X(la) + 8:.1f}" height="{h - T - B}" fill="#ff7a1a" fill-opacity=".07"/>')
        if first_med is not None:
            out.append(f'<line x1="{X(fa) - 4:.1f}" x2="{X(fb) + 4:.1f}" y1="{Y(first_med):.1f}" y2="{Y(first_med):.1f}" '
                       f'stroke="#8ab8ff" stroke-width="2.5" stroke-dasharray="5 3"/>')
        if last_med is not None:
            out.append(f'<line x1="{X(la) - 4:.1f}" x2="{X(lb) + 4:.1f}" y1="{Y(last_med):.1f}" y2="{Y(last_med):.1f}" '
                       f'stroke="#ff9a4d" stroke-width="2.5" stroke-dasharray="5 3"/>')
    for g in (hi - pad, lo + pad):
        out.append(f'<text x="{L - 5}" y="{Y(g) + 4:.1f}" text-anchor="end" font-size="11" fill="#9aa8c0">{g:.0f}{unit}</text>')
    out.append(f'<line x1="{L}" x2="{w - R}" y1="{h - B}" y2="{h - B}" stroke="#22304a"/>')
    out.append(f'<text x="{L}" y="{h - 4}" font-size="11" fill="#9aa8c0">start</text>'
               f'<text x="{w - R}" y="{h - 4}" font-size="11" fill="#9aa8c0" text-anchor="end">end</text>')
    for t, v, tag in pts:
        col = {"best": "#2fd27a", "worst": "#ff6b5e"}.get(tag, "#c9d6ee")
        out.append(f'<circle cx="{X(t):.1f}" cy="{Y(v):.1f}" r="{4 if tag else 3}" fill="{col}">'
                   f'<title>{int(t // 60)}:{t % 60:05.2f}: {_fmt(key, v)}</title></circle>')
    out.append("</svg>")
    return "".join(out)


def session(m):
    """Everything the training report shows, computed in code from the stored files (no AI call)."""
    from .report import RULES
    drill = m.get("drill") or "free"
    S = strokes(m)
    ai = ai_by_stroke(m)
    reps, others = [], {}
    for s in S:
        if is_rep(drill, s["side"], s["family"]):
            k = round(s["t"], 2)
            a = ai.get(k)
            reps.append({"t": s["t"], "k": k, "group": s["group"], "vals": values(s), "ai": a,
                         "faults": [(r, st, RULES.get(r, {}).get("title", r)) for r, st in (a or {}).get("faults", {}).items()],
                         "good": [RULES.get(r, {}).get("title", r) for r in (a or {}).get("good", [])]})
        else:
            o = others.setdefault(s["group"], {"group": s["group"], "n": 0, "times": []})
            o["n"] += 1
            o["times"].append(round(s["t"], 2))
    n = len(reps)
    fr, lr = thirds(n)
    # best and worst reps: by the AI's judgement when it judged at least two reps, else by how typical the movement is
    meds = {}
    for key, *_ in MEASURES:
        v = [r["vals"][key] for r in reps if r["vals"][key] is not None]
        meds[key] = statistics.median(v) if v else None
    tight = {key: tg for key, _, _, tg, _, _ in MEASURES}
    for r in reps:
        dev = [abs(r["vals"][k] - meds[k]) / tight[k] for k in meds if r["vals"][k] is not None and meds[k] is not None]
        r["dev"] = round(sum(dev) / len(dev), 2) if dev else None
        r["fault_score"] = sum(1 if st == "fault" else 0.5 for _, st, _ in r["faults"])
    judged = [r for r in reps if r["ai"]]
    if len(judged) >= 2:
        basis = "ai"
        order = sorted(judged, key=lambda r: (r["fault_score"], -len(r["good"]), r["dev"] if r["dev"] is not None else 99))
        best = [r for r in order if r["fault_score"] == 0][:3] or order[:1]
        worst = [r for r in sorted(judged, key=lambda r: (-r["fault_score"], len(r["good"])))
                 if r["fault_score"] > 0 and r not in best][:3]
    else:
        basis = "typical"
        withdev = sorted((r for r in reps if r["dev"] is not None), key=lambda r: r["dev"])
        best = withdev[:3]
        worst = [r for r in reversed(withdev) if r not in best][:3]
    for r in reps:
        r["tag"] = "best" if r in best else "worst" if r in worst else ""
    # consistency and first-vs-last third, per measurement
    measures = []
    ball_reps = sum(1 for r in reps if r["vals"]["contact"] is not None)
    for key, name, unit, tg, delta, words in MEASURES:
        v = [r["vals"][key] for r in reps if r["vals"][key] is not None]
        if key == "contact" and not v:
            continue                       # ball tracking didn't measure any rep: leave the measurement out
        first = [r["vals"][key] for r in reps[fr[0]:fr[1]] if r["vals"][key] is not None]
        last = [r["vals"][key] for r in reps[lr[0]:lr[1]] if r["vals"][key] is not None]
        cmp = compare_thirds(key, tg, delta, words, drill, first, last)
        sd = _sd(v)
        measures.append({"key": key, "name": name, "unit": unit, "explain": EXPLAIN[key], "n": len(v),
                         "median": statistics.median(v) if v else None, "sd": sd,
                         "median_txt": _fmt(key, statistics.median(v)) if v else "–",
                         "spread_txt": (f"±{sd:.0f}{'°' if key in ('elbow', 'knee') else ''}") if len(v) >= 2 else "–",
                         "spread": _spread_label(sd, tg) if len(v) >= 3 else "too few reps to say",
                         "cmp": cmp,
                         "chart": chart([(r["t"], r["vals"][key], r["tag"]) for r in reps], key, fr, lr,
                                        cmp.get("first"), cmp.get("last"))})
    # AI faults, first vs last third (same minimum-sample rule)
    fj = [r for r in reps[fr[0]:fr[1]] if r["ai"]]
    lj = [r for r in reps[lr[0]:lr[1]] if r["ai"]]
    if len(fj) >= MIN_PER_THIRD and len(lj) >= MIN_PER_THIRD:
        sf = sum(1 for r in fj if r["faults"]) / len(fj)
        sl = sum(1 for r in lj if r["faults"]) / len(lj)
        d = sl - sf
        v = "improved" if d <= -DELTA_FAULTS else "worse" if d >= DELTA_FAULTS else "unchanged"
        ai_thirds = {"ok": True, "first": (sum(1 for r in fj if r["faults"]), len(fj)),
                     "last": (sum(1 for r in lj if r["faults"]), len(lj)), "verdict": v,
                     "text": {"improved": "fewer reps with a fault at the end", "worse": "more reps with a fault at the end",
                              "unchanged": "about the same share of reps with a fault"}[v]}
    else:
        ai_thirds = {"ok": False, "text": f"needs at least {MIN_PER_THIRD} AI-judged reps in the first and in the last "
                                          f"third (has {len(fj)} and {len(lj)})"}
    enough = n >= 3 * MIN_PER_THIRD
    counted = [x["cmp"]["verdict"] for x in measures if x["cmp"]["ok"]] + ([ai_thirds["verdict"]] if ai_thirds["ok"] else [])
    summary = None
    if counted:
        parts = [f"{counted.count(v)} {w}" for v, w in (("improved", "improved"), ("worse", "got worse"),
                                                           ("changed", "changed (no better or worse for this drill)"),
                                                           ("unchanged", "stayed about the same")) if counted.count(v)]
        summary = "By the end of the session: " + ", ".join(parts) + "."
    times = [r["t"] for r in reps]
    return {"drill": drill, "label": label(drill), "reps": reps, "n": n,
            "others": sorted(others.values(), key=lambda o: -o["n"]), "n_others": sum(o["n"] for o in others.values()),
            "duration": (times[-1] - times[0]) if len(times) >= 2 else 0, "measures": measures,
            "ai_thirds": ai_thirds, "enough": enough, "min_reps": 3 * MIN_PER_THIRD, "per_third": n // 3,
            "first_rng": fr, "last_rng": lr, "summary": summary, "best": best, "worst": worst, "basis": basis,
            "judged": len(judged), "clean": sum(1 for r in judged if not r["faults"]), "ball_reps": ball_reps}


def ai_note(m):
    """What the report model is told about a training session (it then writes no score or tactics)."""
    return (f"This video is a TRAINING SESSION (drill focus: {label(m.get('drill'))}), not a match: there is no score, "
            "opponent or rallies to report. Write the summary about the drill; tactics: say they don't apply.")
