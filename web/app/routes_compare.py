"""Comparisons (owner only; code-only, no AI):

  GET /compare?a=<mid>&b=<mid>[&all=1]                   two matches side by side: strokes judged, top issues and
                                                          seen-once findings (shared / only in one), focus and issue
                                                          shares and measurements with the progress verdicts
  GET /compare/strokes?a=<mid>&ta=<t>&b=<mid>&tb=<t>[&all=1]
                                                          two stroke clips in synced players; b/tb default to the
                                                          player's best example of the same stroke type

Both sides must be the user's own matches (main.own_match), of the same player unless all=1 ("any of my players").
Registers the template helpers compare_choices(m) (report / training pages) and player_matches(uid, player).
"""
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse

from . import db, players, progress, training
from . import main as _main            # imported by main.py at its end, so its helpers already exist

router = APIRouter()
DATA_STATUS = ("measured", "analysed", "reported")
VIEWS = {"S": "side-on", "D": "diagonal", "F": "facing", "B": "from behind"}


def _date(ts):
    import datetime
    return datetime.datetime.fromtimestamp(ts).strftime("%d %b %Y").lstrip("0")


def player_matches(uid, player=None):
    """The user's matches with measurements (newest first), of one player (a players row) or of all their players."""
    rows = db.all_(f"SELECT * FROM matches WHERE user_id = ? AND status IN ({','.join('?' * len(DATA_STATUS))}) "
                   "ORDER BY created DESC", uid, *DATA_STATUS)
    out = []
    for m in rows:
        p = players.for_match(m)
        if player is None or p["id"] == player["id"]:
            out.append(dict(m, date=_date(m["created"]), player_name=p["name"], player_id=p["id"]))
    return out


def compare_choices(m):
    """Other matches of the same player to compare a match with: earlier ones first (newest first), then later ones."""
    ms = [x for x in player_matches(m["user_id"], players.for_match(m)) if x["id"] != m["id"]
          and not x.get("dry_run")]                      # dry runs are tests: never offered as the baseline
    return [x for x in ms if x["created"] < m["created"]] + [x for x in ms if x["created"] >= m["created"]]


def match_home(m):
    """Where a compare page's back link goes for a match: its report (or training session page) when there is one."""
    if training.is_training(m) and m["status"] in DATA_STATUS:
        return f"/matches/{m['id']}/training"
    return f"/matches/{m['id']}/report" if m["status"] == "reported" else f"/matches/{m['id']}"


def back_list(*ms):
    """The compared matches for the back links, each once (the page you came from is one of them)."""
    out = []
    for m in ms:
        if m and m["id"] not in {x["id"] for x in out}:
            out.append(m)
    return out


_main.tpl.env.globals.update(compare_choices=compare_choices, player_matches=player_matches, match_home=match_home)


def _json(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _side(m):
    run = Path(m["run_dir"])
    r = _json(run / "report.json")
    agg = None
    if (run / "ai_results.json").exists() and (run / "measurements.json").exists():
        try:
            from .report import aggregate
            agg = aggregate(run, m["id"])
        except Exception:
            agg = None
    p = players.for_match(m)
    return {"m": m, "date": _date(m["created"]), "player": p["name"], "player_id": p["id"], "report": r, "agg": agg,
            "meas": _json(run / "measurements.json") or {}, "training": training.is_training(m),
            "drill": training.label(m.get("drill")) if training.is_training(m) else None,
            "url": f"/matches/{m['id']}/{'training' if training.is_training(m) else 'report'}"}


def _verdict(now, before):
    v = progress._verdict(now, before)
    return "not enough to judge" if v == "first measurement" else v


MEAS = [("Upright when waiting", "ready_posture", "share_tall", "judged", "waiting positions standing tall"),
        ("Free arm low", "free_arm", "share_low", "judged", "strokes with the free hand at hip height or lower"),
        ("Backhand elbow straight at contact", "backhand_drive_arm", "share_locked_at_contact", "strokes",
         "backhand drives with the elbow at 160° or more at contact")]


def compare(ma, mb):
    """Side-by-side data for two matches (A = the earlier one)."""
    from .report import RULES
    A, B = _side(ma), _side(mb)
    # strokes judged per type
    ca, cb = (A["agg"] or {}).get("counts", {}), (B["agg"] or {}).get("counts", {})
    types = sorted({t for t in list(ca) + list(cb) if t != "fundamentals"})
    judged = [{"type": t, "a": ca.get(t), "b": cb.get(t)} for t in types]
    # top issues and seen-once findings: shared / only in A / only in B
    ta = {i["rule"]: i["title"] for i in (A["report"] or {}).get("top_issues", [])}
    tb = {i["rule"]: i["title"] for i in (B["report"] or {}).get("top_issues", [])}
    fa = {f["rule"]: f["title"] for f in (A["agg"] or {}).get("seen_few", [])}
    fb = {f["rule"]: f["title"] for f in (B["agg"] or {}).get("seen_few", [])}

    def split(x, y, other_x, other_y, word):
        return {"shared": [(r, x[r]) for r in x if r in y],
                "only_a": [(r, x[r], f"{word} in B" if r in other_y else "") for r in x if r not in y],
                "only_b": [(r, y[r], f"{word} in A" if r in other_x else "") for r in y if r not in x]}
    issues = split(ta, tb, fa, fb, "seen once or twice")
    few = split(fa, fb, ta, tb, "a top issue")
    # issue shares (focus items of the later match's player + the top issues of both), with the progress verdicts
    from .progress import _active_focus
    focus = {f["rule"] for f in _active_focus(mb)}
    rules = list(dict.fromkeys(sorted(focus) + list(ta) + list(tb)))
    shares = []
    for rule in rules:
        a = progress.rule_metric(ma["run_dir"], rule, ma["id"])
        b = progress.rule_metric(mb["run_dir"], rule, mb["id"])
        if (not a or a.get("share") is None) and (not b or b.get("share") is None):
            continue                                 # not judged in either match
        shares.append({"rule": rule, "title": RULES.get(rule, {}).get("title") or ta.get(rule) or tb.get(rule) or rule,
                       "focus": rule in focus,
                       "a": a, "b": b, "verdict": _verdict(b, a)})
    # measurements (shares; lower is better), same rule: at least 5 judged and a change of 15 points
    meas = []
    for name, sec, key, nkey, what in MEAS:
        xa, xb = A["meas"].get(sec) or {}, B["meas"].get(sec) or {}
        a = {"share": xa.get(key), "judged": xa.get(nkey) or 0} if xa.get(key) is not None else None
        b = {"share": xb.get(key), "judged": xb.get(nkey) or 0} if xb.get(key) is not None else None
        if not a and not b:
            continue
        row = {"name": name, "what": what, "a": a, "b": b, "verdict": _verdict(b, a)}
        if sec == "backhand_drive_arm":
            row["extra"] = (xa.get("median_elbow_contact"), xb.get("median_elbow_contact"))
        meas.append(row)
    views = (A["meas"].get("camera_view", {}).get("view"), B["meas"].get("camera_view", {}).get("view"))
    tr = None
    if A["training"] and B["training"]:
        sa, sb = training.session(ma), training.session(mb)
        tr = {"a": sa, "b": sb, "same_drill": sa["drill"] == sb["drill"],
              "rows": [{"name": x["name"], "a": x, "b": y} for x, y in zip(sa["measures"], sb["measures"])]}
    return {"A": A, "B": B, "judged": judged, "issues": issues, "few": few, "shares": shares, "meas": meas,
            "views": [VIEWS.get(v, "–") for v in views], "same_view": views[0] == views[1],
            "mixed": A["training"] != B["training"], "players_differ": A["player_id"] != B["player_id"],
            "training": tr}


def _owned(u, raw):
    """One of the user's matches with measurements, or None (raw is the query value)."""
    try:
        mid = int(raw)
    except (TypeError, ValueError):
        return None
    m = _main.own_match(u, mid)                      # 404 for anyone else's match
    if m["user_id"] != u["id"]:
        raise HTTPException(404)                     # comparisons are of the user's own matches only (admins too)
    if m["status"] not in DATA_STATUS:
        raise HTTPException(404, "this match has no measurements yet")
    return m


@router.get("/compare", response_class=HTMLResponse)
def compare_page(request: Request):
    u = _main.need_user(request)
    q = request.query_params
    ma, mb = _owned(u, q.get("a")), _owned(u, q.get("b"))
    any_player = q.get("all") == "1"
    ref = mb or ma
    pl = players.for_match(ref) if ref else players.pick(u["id"], q.get("player"))
    note = None
    if ma and mb and ma["id"] == mb["id"]:
        note, ma = "Pick two different matches.", None
    if ma and mb and players.for_match(ma)["id"] != players.for_match(mb)["id"] and not any_player:
        note = (f"These are matches of two different players ({players.for_match(ma)['name']} and "
                f"{players.for_match(mb)['name']}). Tick “Any of my players” to compare them anyway.")
        ma = None
    data = None
    if ma and mb:
        if ma["created"] > mb["created"]:
            ma, mb = mb, ma                          # A is always the earlier one
        data = compare(ma, mb)
    choices = player_matches(u["id"], None if any_player else pl)
    return _main.tpl.TemplateResponse(request, "compare.html", {
        "u": u, "d": data, "choices": choices, "sel_a": ma["id"] if ma else (q.get("a") or ""),
        "sel_b": mb["id"] if mb else (q.get("b") or ""), "any_player": any_player, "pl": pl, "note": note,
        "players": players.list_for(u["id"]),
        "back_ms": back_list(ma, mb, _owned(u, q.get("b")), _owned(u, q.get("a")))})


# ---------------------------------------------------------------- strokes side by side
def stroke_list(m):
    """The match's strokes for a picker: [{"k": time, "label": type, "group": type group}]."""
    out = []
    for s in training.strokes(m):
        k = round(s["t"], 2)
        out.append({"k": k, "group": s["group"],
                    "label": f"{int(k // 60)}:{k % 60:05.2f} · {s['group']}"})
    return out


def _judgement(m, k):
    a = training.ai_by_stroke(m).get(k)
    if not a:
        return None
    from .report import RULES
    return {"faults": [RULES.get(r, {}).get("title", r) + ("" if st == "fault" else " (possible)")
                       for r, st in a["faults"].items()],
            "good": [RULES.get(r, {}).get("title", r) for r in a["good"]]}


def best_example(ms, grp, exclude=None):
    """The best example of stroke type `grp` among matches `ms`: a stroke the AI judged with no faults and the most
    good-form markers (then fewest faults, then the newest match). Falls back to the newest stroke of that type the AI
    didn't judge. Returns (match, time, why) or (None, None, None)."""
    judged, plain = [], []
    for m in ms:
        ai = training.ai_by_stroke(m)
        for s in training.strokes(m):
            k = round(s["t"], 2)
            if s["group"] != grp or (m["id"], k) == exclude:
                continue
            a = ai.get(k)
            if a:
                nf = sum(1 if st == "fault" else 0.5 for st in a["faults"].values())
                judged.append(((nf, -len(a["good"]), -m["created"], k), m, k, nf, len(a["good"])))
            else:
                plain.append(((-m["created"], k), m, k))
    if judged:
        _, m, k, nf, ng = min(judged, key=lambda x: x[0])
        why = (f"no faults and {ng} good-form point{'s' if ng != 1 else ''}" if nf == 0 else
               f"the fewest faults the AI found ({nf:g})")
        return m, k, f"Suggested: the best example of {grp} — {why}."
    if plain:
        _, m, k = min(plain, key=lambda x: x[0])
        return m, k, f"Suggested: another {grp} (the AI hasn't judged any {grp} without the one on the left)."
    return None, None, None


def _pick_t(m, raw, items):
    try:
        k = round(float(raw), 2)
    except (TypeError, ValueError):
        return None
    if k not in {i["k"] for i in items} or k not in _main._allowed_times(m, "owner"):
        raise HTTPException(404)
    return k


@router.get("/compare/strokes", response_class=HTMLResponse)
def compare_strokes(request: Request):
    u = _main.need_user(request)
    q = request.query_params
    any_player = q.get("all") == "1"
    ma = _owned(u, q.get("a"))
    pl = players.for_match(ma) if ma else players.pick(u["id"], q.get("player"))
    choices = player_matches(u["id"], None if any_player else pl)
    if not ma:
        ma = next((x for x in choices if stroke_list(x)), None)
        if not ma:
            return _main.tpl.TemplateResponse(request, "compare_strokes.html", {"u": u, "empty": True, "pl": pl,
                                                                                "back_ms": []})
    la = stroke_list(ma)
    ta = _pick_t(ma, q.get("ta"), la)
    if ta is None:
        jj = training.ai_by_stroke(ma)
        ta = next((i["k"] for i in la if i["k"] in jj), la[0]["k"] if la else None)
    if ta is None:
        raise HTTPException(404, "this match has no strokes")
    grp = next(i["group"] for i in la if i["k"] == ta)
    mb, note, why = _owned(u, q.get("b")), None, None
    if mb and players.for_match(mb)["id"] != pl["id"] and not any_player:
        note, mb = "That match is of another player: tick “Any of my players” to compare across players.", None
    pool = choices if any_player else [x for x in choices if x["player_id"] == pl["id"]]
    if mb:
        lb = stroke_list(mb)
        tb = _pick_t(mb, q.get("tb"), lb)
        if tb is None:
            m2, tb, why = best_example([mb], grp, exclude=(ma["id"], ta))
            if tb is None:
                tb = next((i["k"] for i in lb if (mb["id"], i["k"]) != (ma["id"], ta)), lb[0]["k"] if lb else None)
                why = None
    else:
        mb, tb, why = best_example(pool, grp, exclude=(ma["id"], ta))
        if mb is None:
            mb, tb = ma, next((i["k"] for i in la if i["k"] != ta), ta)
            why = f"No other {grp} yet: pick any stroke on the right."
        lb = stroke_list(mb)
    if tb is None:
        raise HTTPException(404, "that match has no strokes")
    side = lambda m, k, items: {"m": m, "k": k, "date": _date(m["created"]), "player": players.for_match(m)["name"],
                                "label": next((i["group"] for i in items if i["k"] == k), ""), "strokes": items,
                                "ai": _judgement(m, k), "training": training.is_training(m)}
    return _main.tpl.TemplateResponse(request, "compare_strokes.html", {
        "u": u, "empty": False, "A": side(ma, ta, la), "B": side(mb, tb, lb), "why": why, "note": note,
        "choices": choices, "any_player": any_player, "pl": pl, "back_ms": back_list(ma, mb)})
