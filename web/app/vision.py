"""Ball, table and racket results (pipeline/table.py, ball.py, ball_features.py, racket.py, rallies_auto.py,
serves.py) and the opponent's strokes (player_opp.jsonl -> classes_opp.json), as the pages and the AI steps use them.

This module only READS the run folder's JSON files (schemas in pipeline/README.md), so whatever produces them can be
swapped: e.g. a ball detection model instead of the classical ball.py (TT_BALL_CMD, see worker.cmd_for) only has to
write ball.jsonl + ball_tracks.json in the same format. Every measured value carries a confidence level
(high >= 0.7, medium >= 0.5, low below) and is shown as "not detected" rather than guessed.

The opponent is a third party: only counts and patterns are shown, and only counts ever go to the AI.
"""
import json, statistics
from pathlib import Path

from . import db

BALL_STEPS = ["table", "ball", "strokes_ball", "ball_features", "racket"]   # before 'classify' (racket path + height)
LATE_STEPS = ["rallies_auto", "serves"]                         # after 'frames'
OPP_STEPS = ["opp_follow", "opp_dense", "opp_strokes", "opp_classify", "opp_tosses", "opp_check"]   # check reads the tosses
# 'purity' (pipeline/purity.py, splitting tracks that switch person) only improves the picture screen: without it the
# screen shows whole tracks as before
OPTIONAL = frozenset(BALL_STEPS + LATE_STEPS + OPP_STEPS + ["purity", "contact", "tosses"])   # never block the AI step or the report
RERUN = BALL_STEPS + ["classify", "summary"] + LATE_STEPS       # "Run ball tracking" on an existing match (quiet jobs)
COLOURS = ("auto", "orange", "white")
LABELS = {"table": "Finding the table", "ball": "Tracking the ball", "strokes_ball": "Finding quiet strokes from the ball",
          "ball_features": "Measuring contact height and ball direction", "racket": "Measuring the racket path",
          "contact": "Finding the moment of contact", "tosses": "Looking for your serves (ball toss)",
          "opp_check": "Checking the opponent's strokes against the ball", "opp_tosses": "Looking for the opponent's serves (ball toss)", "rallies_auto": "Finding the points (rallies)", "serves": "Finding serves and receives",
          "opp_follow": "Following the opponent", "opp_dense": "Measuring the opponent's body position",
          "opp_strokes": "Finding the opponent's strokes", "opp_classify": "Sorting the opponent's strokes"}
OUTPUT = {"table": "table.json", "ball": "ball_tracks.json", "strokes_ball": "strokes_ball.json",
          "ball_features": "ball_features.json", "racket": "racket.json",
          "rallies_auto": "rallies_auto.json", "serves": "serves.json", "opp_follow": "player_opp.jsonl",
          "opp_dense": "dense_opp.jsonl", "opp_strokes": "strokes_opp.json", "opp_classify": "classes_opp.json",
          "opp_check": "opp_check.json"}
SHOW_CM = 0.5          # cm above the table only from the table itself (homography) and at least medium confidence
RULE_CM = 16


def level(conf):
    """'high' / 'medium' / 'low' for a 0-1 confidence; None when nothing was measured."""
    try:
        c = float(conf)
    except (TypeError, ValueError):
        return None
    return "high" if c >= 0.7 else "medium" if c >= 0.5 else "low" if c > 0 else None


def confident(conf):
    return level(conf) in ("high", "medium")


def body_level(share):
    """Where on the body a contact at this share of the body height (ankles = 0, top of the head = 1) is."""
    if share is None:
        return None
    for lim, name in ((0.40, "thigh"), (0.55, "hip"), (0.62, "waist"), (0.78, "chest"), (0.88, "shoulder")):
        if share < lim:
            return name
    return "head"


def _load(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _run(m):
    return Path(m["run_dir"]) if m and m.get("run_dir") else None


def key(t):
    return f"{float(t):.2f}"


def ts(t):
    t = float(t)
    return f"{int(t // 60)}:{t % 60:05.2f}"


# ---------------------------------------------------------------- per stroke (strokes page, AI hints, training)
def per_stroke(run):
    """{'%.2f' stroke time: {"contact", "height", "path", "ball_out"}} from ball_features.json + racket.json.
    height = {"share", "pct", "body", "cm" (only when measured from the table with >= medium confidence), "conf",
    "level"}; path = {"label": under|through|over|unknown, "conf", "level"}; ball_out = {"vertical", "conf", "level"}.
    Missing files or strokes give an empty dict / None values ("not detected")."""
    run = Path(run)
    bf = (_load(run / "ball_features.json", {}) or {}).get("strokes", [])
    rk = (_load(run / "racket.json", {}) or {}).get("strokes", [])
    out = {}
    for b in bf:
        h = b.get("contact_height") or {}
        hc = h.get("conf") or 0.0
        share = h.get("share_of_height")
        height = None
        if b.get("contact") and share is not None:
            cm = h.get("cm_above_table")
            show_cm = cm is not None and (h.get("method") or "").startswith("table edge") and hc >= SHOW_CM
            height = {"share": share, "pct": round(share * 100), "body": body_level(share),
                      "cm": round(cm) if show_cm else None, "conf": hc, "level": level(hc) or "low",
                      "method": h.get("method")}
        o = b.get("outgoing") or {}
        ball_out = ({"vertical": o["vertical"], "conf": o.get("conf") or 0.0, "level": level(o.get("conf")) or "low"}
                    if o.get("vertical") in ("rising", "dropping", "level") else None)
        out[key(b["t"])] = {"contact": bool(b.get("contact")), "height": height, "ball_out": ball_out, "path": None}
    for r in rk:
        e = out.setdefault(key(r["t"]), {"contact": False, "height": None, "ball_out": None, "path": None})
        p = r.get("path") or "unknown"
        e["path"] = {"label": p, "conf": r.get("conf") or 0.0,
                     "level": (level(r.get("conf")) or "low") if p != "unknown" else None}
    return out


def has_ball_data(run):
    run = Path(run)
    return (run / "ball_features.json").exists() or (run / "racket.json").exists()


def hint_text(v):
    """The measurement hint for one stroke as the AI sees it: only values with at least medium confidence."""
    if not v:
        return None
    parts = []
    h = v.get("height")
    if h and confident(h["conf"]):
        parts.append(f"contact at about {h['pct']}% of the player's body height ({h['body']} level)"
                     + (f", about {h['cm']} cm above the table top" if h.get("cm") is not None else ""))
    p = v.get("path")
    if p and p["label"] != "unknown" and confident(p["conf"]):
        parts.append(f"racket path {p['label']} the ball ({p['level']} confidence)")
    if not parts:
        return None
    return "measured from the video by classical computer vision, may be wrong (trust the frames when they disagree): " \
        + "; ".join(parts)


def ai_hints(run):
    """{round(t, 2): hint} for the player's strokes with a confident measurement (analyze.py). Never the opponent."""
    out = {}
    for k, v in per_stroke(run).items():
        h = hint_text(v)
        if h:
            out[round(float(k), 2)] = h
    return out


def contact_shares(run):
    """{round(t, 2): share of body height at contact} for strokes measured with at least medium confidence."""
    return {round(float(k), 2): v["height"]["share"] for k, v in per_stroke(run).items()
            if v.get("height") and confident(v["height"]["conf"])}


# ---------------------------------------------------------------- step results in plain language
def _jsonl_count(path):
    n = found = 0
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                n += 1
                found += r.get("x") is not None
    except OSError:
        return None
    return n, found


def step_result(step, run):
    """One short plain-language line for a finished extra step, from its output file ('not detected' when empty)."""
    run = Path(run)
    try:
        if step == "table":
            t = _load(run / "table.json")
            if t is None:
                return "no result file"
            shots = [s for s in t.get("shots") or [] if s.get("polygon")]
            if not shots:
                return "table not detected"
            mn = shots[t["main"]] if isinstance(t.get("main"), int) and t["main"] < len(shots) else shots[0]
            return (f"table found ({mn.get('corners_visible', 0)} corners in view, net "
                    f"{'seen' if (mn.get('net') or {}).get('from') == 'image' else 'estimated' if mn.get('net') else 'not seen'})")
        if step == "strokes_ball":
            st = _load(run / "strokes.json") or []
            added = sum(1 for s in st if s.get("found_by") == "ball")
            return (f"{added} quiet stroke{'s' if added != 1 else ''} added where the ball was hit at your racket hand"
                    if added else "no strokes added (the ones found from your movement already cover the ball's hits)")
        if step == "ball":
            bt = _load(run / "ball_tracks.json")
            if bt is None:
                return "no result file"
            n, found = bt.get("frames") or 0, bt.get("frames_with_ball") or 0
            if not n:
                return "no frames searched (no strokes to search around)"
            if not found:
                return f"ball not detected in {n} frames searched"
            return f"ball found in {found} of {n} frames searched ({round(100 * found / n)}%)"
        if step == "ball_features":
            bf = (_load(run / "ball_features.json", {}) or {}).get("strokes", [])
            n = sum(1 for b in bf if b.get("contact"))
            return f"ball contact found on {n} of {len(bf)} strokes" if n else "ball contact not detected"
        if step == "racket":
            rk = (_load(run / "racket.json", {}) or {}).get("strokes", [])
            n = sum(1 for r in rk if r.get("path") not in (None, "unknown"))
            return f"racket path measured on {n} of {len(rk)} strokes" if n else "racket path not detected"
        if step == "rallies_auto":
            ra = (_load(run / "rallies_auto.json", {}) or {}).get("rallies", [])
            if ra and split_rallies(run):
                return f"{len(ra)} rall{'y' if len(ra) == 1 else 'ies'}, some split from your strokes"
            return f"{len(ra)} rall{'y' if len(ra) == 1 else 'ies'} found from both players' strokes" if ra else "no rallies detected"
        if step == "serves":
            sv = (_load(run / "serves.json", {}) or {}).get("serves", [])
            if not sv:
                return "no serves detected"
            tosses = sum(1 for s in sv if s.get("toss"))
            n = f"{len(sv)} serve{'s' if len(sv) != 1 else ''}"
            return f"{n}, toss height measured on {tosses}" if tosses else f"{n}, toss not seen"
        if step == "opp_follow":
            n = 0
            if (run / "player_opp.jsonl").exists():
                with open(run / "player_opp.jsonl", encoding="utf-8") as f:
                    n = sum(1 for line in f if line.strip())
            return f"opponent found in {n} sampled frames" if n else "opponent not found"
        if step == "opp_dense":
            n = 0
            if (run / "dense_opp.jsonl").exists():
                with open(run / "dense_opp.jsonl", encoding="utf-8") as f:
                    n = sum(1 for line in f if line.strip())
            return f"body position measured in {n} frames" if n else "opponent's body position not measured"
        if step == "opp_strokes":
            s = _load(run / "strokes_opp.json", [])
            return f"{len(s)} stroke{'s' if len(s) != 1 else ''} found" if s else "no strokes found"
        if step == "opp_classify":
            c = _load(run / "classes_opp.json", [])
            return f"{len(c)} stroke{'s' if len(c) != 1 else ''} sorted" if c else "nothing to sort"
        if step == "opp_check":
            c = (_load(run / "opp_check.json", {}) or {}).get("strokes", [])
            n = sum(1 for x in c if x.get("hit"))
            return f"{n} of {len(c)} were hits (the ball at the racket)" if c else "nothing to check"
    except Exception:
        return ""
    return ""


# ---------------------------------------------------------------- the match page card
def _jobs(mid):
    last = {}
    for j in db.all_("SELECT id, step, status, quiet FROM jobs WHERE match_id = ? ORDER BY id", mid):
        last[j["step"]] = j
    return last


def match_card(m):
    """What the match page's 'Ball, table and racket' card shows."""
    run = _run(m)
    jobs = _jobs(m["id"])
    steps = []
    for s in BALL_STEPS + LATE_STEPS + (OPP_STEPS if _opp_tracks(m) else []):
        j = jobs.get(s)
        st = j["status"] if j else ("done" if run and (run / OUTPUT[s]).exists() else None)
        steps.append({"step": s, "label": LABELS[s], "status": st or "not run",
                      "result": step_result(s, run) if st == "done" and run else
                      "didn't work for this video (the rest of the analysis carries on without it)" if st == "skipped" else
                      "waiting" if st in ("queued", "blocked", "waiting") else "in progress" if st == "running" else
                      "not run yet"})
    busy = any(j["status"] in ("queued", "running") for j in jobs.values())
    measured = bool(run and (run / "strokes.json").exists() and (run / "measurements.json").exists())
    ran = any(s["status"] in ("done", "skipped") for s in steps)
    ok = sum(1 for s in steps if s["status"] == "done")
    return {"steps": steps, "busy": busy, "ran": ran, "ok": ok, "can_run": measured and not busy and not m.get("video_deleted"),
            "colour": m.get("ball_colour") or "auto", "serves": serve_receive(m) if ran else None,
            "rallies_split": split_rallies(run) if run else 0,
            "opp": opponent(m), "gallery": _load(run / "gallery.json") if run else None,
            "mine": json.loads(m.get("player_tracks") or "[]"),
            "reclassified": bool(jobs.get("classify") and jobs["classify"].get("quiet") and jobs["classify"]["status"] == "done"
                                 and not busy and m.get("status") in ("analysed", "reported"))}   # only once the steps finished


# ---------------------------------------------------------------- classes and types
def _types(m, suffix=""):
    """{round(t, 2): 'BH drive'} from the AI's final classes (player) or the code classes, with the player's fixes."""
    run = _run(m)
    if not run:
        return {}
    p = run / f"classes_final{suffix}.json"
    p = p if p.exists() else run / f"classes{suffix}.json"
    out = {}
    for c in _load(p, []) or []:
        if c.get("is_stroke", True) is False:
            continue
        side, fam = c.get("side") or "unclear", c.get("family") or "unclear"
        out[round(c["t"], 2)] = f"{side} {fam}" if side != "unclear" else (fam if fam != "unclear" else "unclear")
    if not suffix:
        from . import matchinfo
        out.update(matchinfo.type_fixes(m["id"]))
        for t in matchinfo.excluded_times(m["id"]):
            out.pop(t, None)
    return out


def _nearest(types, t, tol=0.45):
    best = None
    for k, v in types.items():
        d = abs(k - t)
        if d <= tol and (best is None or d < best[0]):
            best = (d, k, v)
    return (best[1], best[2]) if best else (None, None)


def _ball_coverage(run):
    bt = _load(run / "ball_tracks.json") if run else None
    if not bt or not bt.get("frames"):
        return None
    return round(100 * (bt.get("frames_with_ball") or 0) / bt["frames"])


# ---------------------------------------------------------------- serve and receive
def serve_receive(m):
    """Detected serves (who served, toss height and the 16 cm flag when measured) and receives (first stroke after
    the other side's serve, with its type), plus a plain reason when nothing was detected."""
    run = _run(m)
    out = {"ran": False, "serves": [], "unlikely": [], "n_you": 0, "n_opp": 0, "tosses": 0, "short_tosses": 0,
           "receives": [], "why": None}
    if not run or not (run / "serves.json").exists():
        st = _jobs(m["id"]).get("serves")
        out["why"] = ("serve detection didn't work for this video" if st and st["status"] == "skipped" else
                      "ball tracking hasn't run for this match yet")
        return out
    out["ran"] = True
    sv = (_load(run / "serves.json", {}) or {}).get("serves", [])
    mine, theirs = _types(m), _types(m, "_opp")
    from . import matchinfo
    checks = matchinfo.serve_checks(m["id"])      # the player's own answers win over the detection
    for s in sv:
        server = "you" if s.get("server") == "player" else "opponent" if s.get("server") == "opponent" else None
        toss = s.get("toss") or {}
        legal = s.get("legal_toss") or {}
        rec = s.get("receive") or {}
        e = {"t": s["t"], "ts": ts(s["t"]), "server": server, "level": level(s.get("conf")) or "low",
             "toss_cm": toss.get("height_cm"), "toss_level": level(toss.get("conf")) if toss else None,
             "legal": legal.get("ok") if legal else None, "legal_level": level(legal.get("conf")) if legal else None,
             "receive": None, "serve_type": None, "clip_t": None, "likely": s.get("likely", True),
             "not_likely_why": s.get("not_likely_why"), "checked": checks.get(round(s["t"], 2)),
             "detected": server}
        if e["checked"] == "not_serve":
            e["likely"], e["not_likely_why"] = False, "you marked it: not a serve"
        elif e["checked"] in ("player", "opponent"):
            e["likely"] = True
            e["server"] = server = "you" if e["checked"] == "player" else "opponent"
        if server == "you":
            k, typ = _nearest(mine, s["t"])
            e["serve_type"], e["clip_t"] = typ, k
        elif server == "opponent":
            e["serve_type"] = _nearest(theirs, s["t"])[1]
        if rec.get("t") is not None:
            by = "you" if rec.get("by") == "player" else "opponent"
            k, typ = _nearest(mine if by == "you" else theirs, rec["t"])
            e["receive"] = {"t": rec["t"], "ts": ts(rec["t"]), "by": by, "type": typ, "clip_t": k if by == "you" else None}
        if not e["likely"]:                  # the ball passed back / bounced before a serve (serves.py): shown apart
            out["unlikely"].append(e)
            continue
        if e["receive"] and e["receive"]["by"] == "you":
            out["receives"].append(e["receive"])
        out["n_you"] += server == "you"
        out["n_opp"] += server == "opponent"
        if e["toss_cm"] is not None:
            out["tosses"] += 1
            out["short_tosses"] += e["legal"] is False
        out["serves"].append(e)
    if not sv:
        ra = (_load(run / "rallies_auto.json", {}) or {}).get("rallies", [])
        cov = _ball_coverage(run)
        out["why"] = ("no rallies were found" + (f"; the ball was tracked in only {cov}% of the frames searched"
                                                                if cov is not None else "") if not ra else
                      "no rally started with a clear first hit")
    elif not out["tosses"]:
        out["why"] = "the ball was not tracked near the toss, so toss height couldn't be measured"
    rt = {}
    for r in out["receives"]:
        rt[r["type"] or "type not measured"] = rt.get(r["type"] or "type not measured", 0) + 1
    out["receive_types"] = sorted(rt.items(), key=lambda kv: -kv[1])
    return out


# ---------------------------------------------------------------- rallies from the ball
def split_rallies(run):
    """How many ball rallies pipeline/rallies_auto.py didn't believe (too long: usually balls from other tables) and
    split from the player's strokes instead; 0 for older files."""
    ra = _load(run / "rallies_auto.json", {}) or {}
    return int(ra.get("implausible") or 0) if str(ra.get("source", "")).startswith("strokes") else 0


def auto_rallies(m):
    """Rallies from rallies_auto.json for the Rallies page, or None when it has none (the page then groups the
    player's strokes). The suggested outcome is never counted: only an outcome the player confirmed is."""
    run = _run(m)
    data = (_load(run / "rallies_auto.json", {}) or {}) if run else {}
    ra = data.get("rallies", [])
    if not ra:
        return None
    from_hits = data.get("source") == "hits"      # version 2: both players' strokes (pipeline/points.py), not the ball
    from . import matchinfo
    skip = matchinfo.excluded_times(m["id"])
    strokes = sorted(s["t"] for s in (_load(run / "strokes.json", []) or []) if round(s["t"], 2) not in skip)
    types = _types(m)
    conf = {round(r["t0"], 3): r for r in db.all_("SELECT * FROM rally_auto_outcomes WHERE match_id = ?", m["id"])}
    out = []
    for i, r in enumerate(ra):
        mine = [t for t in strokes if r["t0"] - 0.5 <= t <= r["t1"] + 0.5]
        last = mine[-1] if mine else None
        c = next((v for k, v in conf.items() if abs(k - r["t0"]) < 0.05), None)
        sugg = r.get("outcome") if r.get("outcome") in ("won", "lost") else None
        out.append({"idx": i, "t0": round(r["t0"], 3), "start": r["t0"], "end": r["t1"], "strokes": len(mine),
                    "hits": r.get("hits") or 0, "first": mine[0] if mine else None, "last": last,
                    "last_type": (types.get(round(last, 2)) if last is not None else None) or "?",
                    "last_hitter": {"player": "you", "opponent": "opponent"}.get(r.get("last_hitter")),
                    "outcome": c["outcome"] if c else None, "suggested": sugg,
                    "suggested_level": level(r.get("conf")) if sugg else None, "reason": r.get("reason"),
                    "method": "ball", "from_hits": from_hits, "split": r.get("source") == "strokes"})
    return out


def confirm_rally(m, t0, outcome, uid):
    """Store (or clear) the player's outcome for the ball rally starting at t0 (with what was suggested)."""
    ra = auto_rallies(m) or []
    r = next((x for x in ra if abs(x["t0"] - t0) < 0.05), None)
    if r is None:
        raise ValueError("unknown rally")
    db.run("DELETE FROM rally_auto_outcomes WHERE match_id = ? AND ABS(t0 - ?) < 0.05", m["id"], r["t0"])
    if outcome in ("won", "lost"):
        db.run("""INSERT INTO rally_auto_outcomes (match_id, t0, t1, outcome, suggested, suggested_conf, user_id, created)
                  VALUES (?, ?, ?, ?, ?, ?, ?, ?)""", m["id"], r["t0"], r["end"], outcome, r["suggested"],
               r["suggested_level"], uid, db.now())
    return r


# ---------------------------------------------------------------- the opponent (counts and patterns only)
def _opp_tracks(m):
    try:
        return [int(x) for x in json.loads(m.get("opp_tracks") or "[]")]
    except (ValueError, TypeError):
        return []


def opp_hand(m):
    from . import matchinfo
    return "left" if "left-handed" in matchinfo.info(m["id"])["tags"] else "right"


EDGE_MAX = 0.5          # the opponent's box touches the frame edge in more than this share of their strokes


def _edge_share(run, times):
    """Share of the opponent's strokes in which their box touches the left, right or bottom edge of the picture."""
    if not times or not (run / "dense_opp.jsonl").exists():
        return None
    meta = _load(run / "detect_meta.json", {}) or {}
    W, H = meta.get("W"), meta.get("H")
    if not W or not H:
        return None
    rows = []
    with open(run / "dense_opp.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if "box" in r and "t" in r:
                    rows.append((r["t"], r["box"]))
    if not rows:
        return None
    rows.sort()
    import bisect
    ts = [r[0] for r in rows]
    hits = n = 0
    for t in times:
        i = bisect.bisect_left(ts, t)
        near = [rows[j] for j in (i - 1, i) if 0 <= j < len(rows) and abs(rows[j][0] - t) <= 0.2]
        if not near:
            continue
        x0, y0, x1, y1 = min(near, key=lambda r: abs(r[0] - t))[1]
        n += 1
        hits += x0 <= 0.01 * W or x1 >= 0.99 * W or y1 >= 0.99 * H
    return hits / n if n else None


def opponent(m):
    """Stroke counts by type, forehand/backhand share and typical serve of the opponent the player marked."""
    tracks = _opp_tracks(m)
    run = _run(m)
    out = {"marked": bool(tracks), "tracks": tracks, "ran": False, "n": 0, "by_type": [], "fh_share": None,
           "unclear": 0, "serve": None, "why": None}
    if not tracks:
        out["why"] = "no opponent marked"
        return out
    if not run or not (run / "classes_opp.json").exists():
        st = _jobs(m["id"]).get("opp_classify") or _jobs(m["id"]).get("opp_follow")
        out["why"] = ("following the opponent didn't work for this video" if st and st["status"] == "skipped" else
                      "the opponent's strokes haven't been measured yet")
        return out
    out["ran"] = True
    cls = _load(run / "classes_opp.json", []) or []
    out["dropped"] = sum(1 for c in cls if c.get("is_stroke") is False)   # opp_check.py: not hits
    cls = [c for c in cls if c.get("is_stroke") is not False]
    out["n"] = len(cls)
    if not cls:
        out["why"] = "no strokes of the opponent were found (they may be too small or hidden in the picture)"
        return out
    counts = {}
    fh = bh = 0
    for c in cls:
        side, fam = c.get("side") or "unclear", c.get("family") or "unclear"
        name = f"{side} {fam}" if side != "unclear" else (f"{fam} (side unclear)" if fam != "unclear" else "unclear")
        counts[name] = counts.get(name, 0) + 1
        fh += side == "FH"
        bh += side == "BH"
        out["unclear"] += side == "unclear"
    out["by_type"] = sorted(counts.items(), key=lambda kv: -kv[1])
    out["fh"], out["bh"] = fh, bh
    out["fh_share"] = round(100 * fh / (fh + bh)) if fh + bh else None
    edge = _edge_share(run, [c["t"] for c in cls])
    if edge is not None and edge > EDGE_MAX:
        # cut off by the frame edge (match 2, 19 Nov: the opponent stood at the left edge, mostly out of the picture,
        # back to the camera): checked frame by frame, the pose sides were right on 6 of 16 hits, wrong on 4 and
        # unclear on 6. Forehand / backhand and the stroke type are not shown rather than shown wrong.
        out.update(side_hidden=True, fh_share=None, by_type=[], unclear=0,
                   side_why=f"the opponent was at the edge of the picture (partly outside it) in {round(100 * edge)}% "
                            "of their strokes, so forehand / backhand and the stroke type can't be told from this camera")
    sr = serve_receive(m)
    opp_serves = [s for s in sr["serves"] if s["server"] == "opponent"]
    if opp_serves:
        sides = {}
        for s in opp_serves:
            t = s["serve_type"] or "type not measured"
            sides[t] = sides.get(t, 0) + 1
        cms = [s["toss_cm"] for s in opp_serves if s["toss_cm"] is not None]
        out["serve"] = {"n": len(opp_serves), "types": [] if out.get("side_hidden") else
                        sorted(sides.items(), key=lambda kv: -kv[1]),
                        "toss_cm": round(statistics.median(cms)) if cms else None}
    return out


def ai_counts(m):
    """What the report AI may know about serves, receives and the opponent: counts only, marked low confidence.
    Never the opponent's name, notes, pictures or technique."""
    sr = serve_receive(m)
    op = opponent(m)
    out = {"confidence": "low",
           "note": "counts from classical ball tracking and pose (the ball is often lost): hints, not facts; "
                   "do not build findings on them"}
    if sr["ran"]:
        out["serves_detected"] = {"by_player": sr["n_you"], "by_opponent": sr["n_opp"],
                                  "tosses_measured": sr["tosses"], "tosses_under_16_cm": sr["short_tosses"]}
        out["player_receives_by_type"] = dict(sr["receive_types"])
    if op["ran"] and op["n"]:
        out["opponent_stroke_counts"] = dict(op["by_type"])
        if op["fh_share"] is not None:
            out["opponent_forehand_share_pct"] = op["fh_share"]
    return out if len(out) > 2 else None


# ---------------------------------------------------------------- scouting notes (per match, never sent to the AI)
def _norm(name):
    return " ".join((name or "").lower().split())


def scouting(m):
    """This match's scouting note and the notes from the player's earlier matches against the same opponent name."""
    from . import matchinfo
    me = db.one("SELECT text, updated FROM scouting_notes WHERE match_id = ?", m["id"])
    name = _norm(matchinfo.info(m["id"])["opponent"])
    earlier = []
    if name:
        rows = db.all_("""SELECT s.match_id, s.text, s.updated, mt.title, mt.created, i.opponent FROM scouting_notes s
                          JOIN matches mt ON mt.id = s.match_id JOIN match_info i ON i.match_id = s.match_id
                          WHERE mt.user_id = ? AND s.match_id != ? AND mt.created < ? AND TRIM(s.text) != ''
                          ORDER BY mt.created DESC""", m["user_id"], m["id"], m["created"])
        import datetime
        for r in rows:
            if _norm(r["opponent"]) == name:
                earlier.append(dict(r, date=datetime.datetime.fromtimestamp(r["created"]).strftime("%d %b %Y").lstrip("0")))
    return {"text": (me or {}).get("text") or "", "opponent": matchinfo.info(m["id"])["opponent"], "earlier": earlier[:5]}


def save_scouting(m, uid, text):
    text = (text or "").strip()[:2000]
    db.run("""INSERT INTO scouting_notes (match_id, user_id, text, updated) VALUES (?, ?, ?, ?)
              ON CONFLICT(match_id) DO UPDATE SET text = excluded.text, user_id = excluded.user_id,
              updated = excluded.updated""", m["id"], uid, text, db.now())


# ---------------------------------------------------------------- viewer overlay
def viewer_overlay(run, g):
    """Ball positions and the table outline mapped into the clip's pixels with the clip geometry g
    (routes_viewer.clip_geometry: the same crop and scale as the skeleton). None values when not available."""
    run = Path(run)
    mapx = lambda x: round((x - g["x0"]) * g["sx"], 1)
    mapy = lambda y: round((y - g["y0"]) * g["sy"], 1)
    t0, t1 = g["start"] - 0.05, g["start"] + g["duration"] + 0.05
    pts, searched = [], 0
    if (run / "ball.jsonl").exists():
        with open(run / "ball.jsonl", encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if not (t0 <= r.get("t", -1) <= t1):
                    continue
                searched += 1
                if r.get("x") is not None:
                    pts.append({"c": round(r["t"] - g["start"], 3), "x": mapx(r["x"]), "y": mapy(r["y"]),
                                "r": round((r.get("r") or 4) * g["sx"], 1), "conf": r.get("conf")})
    table = None
    tj = _load(run / "table.json")
    if tj:
        mid = g["start"] + g["duration"] / 2
        best = None
        for s in tj.get("shots") or []:
            if not s.get("polygon"):
                continue
            d = 0 if s["t0"] - 0.05 <= mid <= s["t1"] + 0.05 else min(abs(mid - s["t0"]), abs(mid - s["t1"]))
            if best is None or d < best[0]:
                best = (d, s)
        if best and best[0] < 1.0:
            s = best[1]
            net = (s.get("net") or {}).get("line")
            table = {"polygon": [[mapx(x), mapy(y)] for x, y in s["polygon"]],
                     "net": [[mapx(x), mapy(y)] for x, y in net] if net else None,
                     "net_from": (s.get("net") or {}).get("from"), "level": level(s.get("conf")) or "low"}
    return {"ran": (run / "ball.jsonl").exists(), "searched": searched, "points": pts, "table": table,
            "w": g["w"], "h": g["h"], "start": round(g["start"], 3)}
