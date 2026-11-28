"""Profile facts the video suggests (plan 5.3, bug A7): shown on the report page for the user to confirm, never
applied silently. Nov 2026 test: Person 20 was "adult" but is a youth (match 21), Person 15's rubber colours were unknown
although black FH / red BH is visible (match 13), Person 12 mostly serves backhand (match 10); nothing learned or asked.

What is suggested, and how sure it has to be (each was checked on the 20 test matches, all right-handed players):
- handedness: the wrist that moves fastest in the player's confirmed strokes (dense pose). At least MIN_HAND strokes
  and HAND_SHARE of them one way. Two right-handers read mostly "left" (matches 7 and 15: 75% and 79%, mirrored
  keypoints), so the bar is high; it suggested nothing wrong on the 20.
- main serve: the side of the strokes recognised as serves. At least MIN_SERVES and SERVE_SHARE one side. Serves are
  rarely recognised before plan 4.1 (match 10: 5 "FH" serves recognised, the player's 14 real serves were backhand),
  so today this mostly stays quiet.
- rubber colours: the racket finder only knows "red" vs "dark" and was inconsistent (match 13: 12 of 13 front-view
  forehands read "red" for a black forehand rubber), so the colours are ASKED for when unknown, never guessed.
- youth / adult: not guessed. The player's standing height against the opponent's at the same depth was 0.85-0.92 for
  adults and 0.89 for the youth in match 21, so the video can't tell. The report shows what it assumed instead.
Decisions are kept per match in run/profile_decisions.json; "No" hides a suggestion for that match.
"""
import json, time
from pathlib import Path

MIN_HAND, HAND_SHARE = 30, 0.8
MIN_SERVES, SERVE_SHARE = 8, 0.75
FIELDS = {"handedness": ("right", "left"), "main_serve": ("forehand", "backhand")}
LABELS = {"handedness": "Playing hand", "main_serve": "Main serve", "rubbers": "Rubber colours"}


def _rows(p):
    out = []
    try:
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    except OSError:
        pass
    return out


def racket_hand(run, ctx):
    """'left' / 'right' / None: which wrist is fastest around the player's confirmed strokes."""
    import numpy as np
    D = _rows(Path(run) / "dense.jsonl")
    if not D:
        return None, 0, 0
    T = np.array([d["t"] for d in D])
    left = right = 0
    for i in ctx.values():
        if not i["confirmed"]:
            continue
        sel = np.where(np.abs(T - i["t"]) <= 0.4)[0]
        if len(sel) < 4:
            continue
        k = np.array([D[j]["kp"] for j in sel], float)
        torso = float(np.median(np.abs((k[:, 5, 1] + k[:, 6, 1]) / 2 - (k[:, 11, 1] + k[:, 12, 1]) / 2))) + 1e-6

        def speed(w):
            p = k[k[:, w, 2] > 0.3][:, w, :2]
            return float(np.max(np.linalg.norm(np.diff(p, axis=0), axis=1))) / torso if len(p) >= 3 else 0.0
        lv, rv = speed(9), speed(10)
        if lv > 1.3 * rv:
            left += 1
        elif rv > 1.3 * lv:
            right += 1
    n = left + right
    if n >= MIN_HAND and max(left, right) >= HAND_SHARE * n:
        return ("left" if left > right else "right"), max(left, right), n
    return None, max(left, right), n


def main_serve(ctx):
    sides = [i["side"] for i in ctx.values() if i["confirmed"] and "serve" in str(i.get("family") or "")
             and i.get("side") in ("FH", "BH")]
    if len(sides) >= MIN_SERVES:
        for s in ("FH", "BH"):
            if sides.count(s) >= SERVE_SHARE * len(sides):
                return {"FH": "forehand", "BH": "backhand"}[s], sides.count(s), len(sides)
    return None, 0, len(sides)


def suggest(m, prof, run_dir):
    """Suggestions for the match's player, computed once when the report is written (stored in report.json)."""
    import sys
    from . import config
    if str(config.PIPELINE) not in sys.path:
        sys.path.insert(0, str(config.PIPELINE))
    import rally_context
    ctx = rally_context.context(run_dir)
    out = []
    hand, k, n = racket_hand(run_dir, ctx)
    if hand and hand != (prof.get("handedness") or "right"):
        out.append({"field": "handedness", "value": hand, "kind": "suggest",
                    "why": f"the {hand} wrist made the stroke in {k} of {n} strokes"})
    ms, k, n = main_serve(ctx)
    if ms and ms != prof.get("main_serve"):
        out.append({"field": "main_serve", "value": ms, "kind": "suggest",
                    "why": f"{k} of the {n} strokes recognised as serves were {ms} serves"})
    if not prof.get("fh_rubber") or not prof.get("bh_rubber"):
        out.append({"field": "rubbers", "value": None, "kind": "ask",
                    "why": "the colours help tell forehands from backhands when the camera faces the player"})
    for s in out:
        s["label"] = LABELS[s["field"]]
    return out


def _decisions_path(m):
    return Path(m["run_dir"]) / "profile_decisions.json"


def decisions(m):
    try:
        return json.loads(_decisions_path(m).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def pending(m, rep, prof):
    """The report's suggestions still worth showing: not answered for this match and not already in the profile."""
    done = decisions(m)
    out = []
    for s in (rep or {}).get("profile_suggestions") or []:
        f = s.get("field")
        if f in done:
            continue
        if f == "rubbers" and prof.get("fh_rubber") and prof.get("bh_rubber"):
            continue
        if f in FIELDS and prof.get(f) == s.get("value"):
            continue
        out.append(s)
    return out


def decide(m, prof, field, action, form):
    """Record the user's answer; on "yes" change ONLY that profile field (validated). Returns the fields saved."""
    from . import players
    if field not in ("handedness", "main_serve", "rubbers") or action not in ("accept", "dismiss"):
        raise ValueError("unknown suggestion")
    saved = {}
    if action == "accept":
        if field == "rubbers":
            fh, bh = str(form.get("fh_rubber") or ""), str(form.get("bh_rubber") or "")
            if fh not in players.COLOURS or bh not in players.COLOURS:
                raise ValueError("choose a colour")
            saved = {k: v for k, v in (("fh_rubber", fh), ("bh_rubber", bh)) if v}
        else:
            v = str(form.get("value") or "")
            if v not in FIELDS[field]:
                raise ValueError("unknown value")
            saved = {field: v}
        if saved:
            players.save(prof, saved)
    d = decisions(m)
    d[field] = {"action": action, "saved": saved, "at": time.time()}
    p = _decisions_path(m)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1), encoding="utf-8")
    tmp.replace(p)
    return saved
