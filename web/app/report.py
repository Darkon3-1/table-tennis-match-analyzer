"""Report step (worker step "report"): aggregate AI judgements + measurements in code, rank candidates, then one
text-only call to the report model writes the report. Writes run/report.json.

The aggregation decides what is eligible (minimum counts, confidence ceilings); the model only writes and ranks.
"""
import csv, json, re, sys
from collections import defaultdict
from pathlib import Path

from . import ai, config, db
from .analyze import _camera_text, _profile_text

RULES = json.loads((config.ROOT / "judge_sheets" / "rules.json").read_text(encoding="utf-8"))
MIN_COUNT = 3            # a pattern needs at least 3 judged instances ...
MIN_SHARE = 0.25         # ... and at least a quarter of the judged strokes of that type
CONF_W = {"high": 1.0, "medium": 0.7, "low": 0.4}


def _support(rule):
    m = re.search(r"(\d+) coach", rule.get("fields", {}).get("Support", ""))
    return int(m.group(1)) if m else 1


def _video_titles():
    p = config.ROOT.parent / "video_index.csv"
    if not p.exists():
        return {}
    return {r["video_id"]: (r["channel"], r["title"]) for r in csv.DictReader(open(p, encoding="utf-8"))}


def stroke_context(run_dir):
    """Per stroke: AI-confirmed or not, first ball of a point (serve, pre-serve routine) or rally stroke, camera view
    (pipeline/rally_context.py). {} when it can't be worked out: then nothing is filtered, as before."""
    if not (Path(run_dir) / "detect_meta.json").exists():
        return {}                                # no video analysis behind these results (e.g. test fixtures)
    try:
        if str(config.PIPELINE) not in sys.path:
            sys.path.insert(0, str(config.PIPELINE))
        import rally_context
        return rally_context.context(run_dir)
    except Exception as e:                       # never lose a report over the context
        print(f"(note: stroke context left out: {e})")
        return {}


SERVE_RE = re.compile(r"\bserv(e|es|ing)\b|\btoss", re.I)
RETURN_RE = re.compile(r"receiv|return", re.I)


def judge_saw_serve(res):
    """Times of strokes judged as rally strokes whose judgement (evidence, not-judgeable notes or the per-type
    pattern notes) says they look like a serve or a toss. Nov 2026 test: these notes pointed at 43 labelled serves and
    7 pre-serve moments against 5 real rally strokes; the patterns at 18 serves + 3 non-strokes against 1."""
    out = set()
    for j in res.get("judged", []):
        if "serve" in j.get("type", ""):
            continue
        txt = " ".join([str(f.get("evidence", "")) for f in j.get("faults", []) + j.get("good", [])]
                       + [str(x) for x in j.get("not_judgeable", [])])
        if SERVE_RE.search(txt) and not RETURN_RE.search(txt):
            out.add(j["t"])
    for typ, notes in (res.get("patterns") or {}).items():
        if "serve" in typ:
            continue
        for n in notes if isinstance(notes, list) else [notes]:
            for sent in re.split(r"(?<=[.;])\s+", str(n)):
                if SERVE_RE.search(sent) and not RETURN_RE.search(sent):
                    out |= {float(x) for x in re.findall(r"\b\d+\.\d+\b", sent)}
    return out


def _usable(j, rid, ctx, rally_only=True):
    """Why judgement j may not support rule rid, or None when it may. Nov 2026 test: report priorities rested on
    serves, pre-serve routines, walking and strokes the AI never answered for; front-view ready positions read
    "upright" in 55% of strokes against 15-23% from other views (a 2-D effect)."""
    if not ctx:
        return None
    info = ctx.get(round(j["t"], 2))
    if info is None or not info["confirmed"]:
        return "not_confirmed"                   # rejected by the AI check, or never answered by it
    if info.get("no_ball"):
        return "practice_swing"                  # no ball in play and no opponent hit before it (rally_context.py)
    flag = info.get("judge")                     # cvcommon.judge_flags: no technique was judged in this answer
    if flag == "not_stroke":
        return "judge_not_stroke"                # "pre-serve, not a stroke", "toss only": the frames held no stroke
    if flag == "not_serve" and "serve" in j["type"]:
        return "judge_not_serve"                 # judged against the serve sheet, but the judge saw another stroke
    if "serve" in j["type"]:
        return None                              # judged against the serve sheet: serve evidence, never rally evidence
    if rally_only and info["first_ball"]:
        return "first_ball"                      # a serve or the routine before it, judged as a rally stroke
    import rally_context
    if rally_context.is_posture_rule(rid) and info.get("view") is not None \
            and info["view"] not in rally_context.POSTURE_VIEWS:
        return "posture_view"                    # this view can't show knee bend or trunk lean
    return None


def aggregate(run_dir, match_id=None):
    res = json.loads((run_dir / "ai_results.json").read_text())
    wrong = {}
    rally_only = True
    if match_id is not None:   # the player's corrections: drop strokes that are not theirs / not strokes
        from . import matchinfo
        skip = matchinfo.excluded_times(match_id)
        res["judged"] = [j for j in res["judged"] if round(j["t"], 2) not in skip]
        wrong = matchinfo.wrong_findings(match_id)
        mk = db.one("SELECT kind FROM matches WHERE id = ?", match_id) or {}
        rally_only = mk.get("kind") != "training"     # a drill session has no serves or points: no "first balls"
    meas = json.loads((run_dir / "measurements.json").read_text())
    ctx = stroke_context(run_dir)
    for t in judge_saw_serve(res):               # the judge itself said "this is a serve" for a rally-type stroke
        if round(t, 2) in ctx and "judge_note" not in ctx[round(t, 2)]["first_ball"]:
            ctx[round(t, 2)]["first_ball"].append("judge_note")
    per_type = defaultdict(int)
    hits = defaultdict(lambda: {"fault": 0, "possible": 0, "times": [], "evidence": [], "ev_t": [], "conf": [],
                                "types": set()})
    good = defaultdict(lambda: {"n": 0, "times": [], "evidence": []})
    limits = defaultdict(int)
    left_out = defaultdict(set)                  # reason -> judged stroke times left out of the findings
    for j in res["judged"]:
        why = _usable(j, "", ctx, rally_only)
        if why:
            left_out[why].add(j["t"])
            continue
        per_type[j["type"]] += 1
        for f in j.get("faults", []):
            why = _usable(j, f["rule"], ctx, rally_only)
            if why:
                left_out[why].add(j["t"])
                continue
            h = hits[f["rule"]]
            if j["t"] in h["times"]:
                continue   # one stroke counts once per rule (it can be judged in a type pass and the fundamentals pass)
            h[f.get("status", "possible")] += 1; h["times"].append(j["t"])
            h["conf"].append(f.get("confidence", "low")); h["types"].add(j["type"])
            if len(h["evidence"]) < 4:
                h["evidence"].append(f.get("evidence", "")); h["ev_t"].append(j["t"])
        for g in j.get("good", []):
            if _usable(j, g["rule"], ctx, rally_only):
                continue
            gg = good[g["rule"]]
            if j["t"] in gg["times"]:
                continue
            gg["n"] += 1; gg["times"].append(j["t"])
            if len(gg["evidence"]) < 2:
                gg["evidence"].append(g.get("evidence", ""))
        for x in j.get("not_judgeable", []):
            limits[x.strip().lower()[:60]] += 1

    def judged_for(rid, types):
        """The judged strokes of these types that could have shown rule rid (same filters as the hits)."""
        return {j["t"] for j in res["judged"] if j["type"] in types and not _usable(j, rid, ctx, rally_only)}

    def ends(times):
        """Which end of the table (as the camera saw it) the strokes were played from: {front: n, back: n}."""
        c = defaultdict(int)
        for t in times:
            e = (ctx.get(round(t, 2)) or {}).get("end")
            if e:
                c[e] += 1
        return dict(c)

    cands, few = [], []
    for rid, h in hits.items():
        if rid not in RULES:
            continue      # unknown id from the model: ignored, never reported
        if rid in wrong:
            continue      # the player marked this finding as wrong for this match
        n = h["fault"] + h["possible"]
        jt = judged_for(rid, h["types"])
        judged = len(jt)
        share = n / max(1, judged)
        if n < MIN_COUNT or share < MIN_SHARE:
            # below the pattern threshold: kept as "seen once or twice", shown as such, never as an issue
            few.append({"rule": rid, "title": RULES[rid]["title"], "count": n, "judged": judged,
                        "types": sorted(h["types"]), "times": sorted(h["times"])[:6],
                        "evidence": [{"t": t, "text": e} for t, e in sorted(zip(h["ev_t"], h["evidence"]))[:3] if e],
                        "confidence": "low" if not h["fault"] else max(h["conf"], key=lambda c: CONF_W.get(c, 0))})
            continue
        conf = max(h["conf"], key=lambda c: CONF_W.get(c, 0)) if h["fault"] else "low"
        r = RULES[rid]
        status = "finding" if h["fault"] >= MIN_COUNT else "possible issue"
        # ideally seen at both ends: a fault seen only from one end, while the other end gave enough judged strokes
        # without it, may be how that camera view shows the stroke -> at most a possible issue
        e_hit, e_judged = ends(h["times"]), ends(jt)
        one_end = None
        if len(e_hit) == 1:
            other = "back" if "front" in e_hit else "front"
            if e_judged.get(other, 0) >= MIN_COUNT:
                one_end, status = next(iter(e_hit)), "possible issue"
        cands.append({"rule": rid, "title": r["title"], "count": n, "fault": h["fault"], "possible": h["possible"],
                      "judged": judged, "share": round(share, 2), "times": sorted(h["times"])[:12],
                      "evidence": h["evidence"], "confidence": conf,
                      "status": status, "ends": e_hit, "one_end_only": one_end,
                      "serve_rule": all("serve" in t for t in h["types"]),
                      "why_it_matters": r["fields"].get("Why it matters", ""), "cause": r["fields"].get("Cause", ""),
                      "cues": r["fields"].get("Cues", ""), "drills": r["fields"].get("Drills", ""),
                      "confidence_ceiling": r["fields"].get("Confidence ceiling", ""), "support": r["fields"].get("Support", ""),
                      "score": round(share * CONF_W.get(conf, 0.4) * min(1.0, 0.5 + 0.1 * _support(r))
                                     * (0.7 if one_end else 1.0), 3)})
    cands.sort(key=lambda c: -c["score"])
    goods = sorted(({"rule": k, "title": RULES.get(k, {}).get("title", k), "count": v["n"], "times": v["times"][:6],
                     "evidence": v["evidence"]} for k, v in good.items() if k in RULES and v["n"] >= 2),
                   key=lambda g: -g["count"])
    few.sort(key=lambda f: (-f["count"], f["times"][0] if f["times"] else 0))
    used = {j["t"] for j in res["judged"] if not _usable(j, "", ctx, rally_only)}
    lo = {k: len(v - used) if k != "posture_view" else len(v) for k, v in left_out.items()}
    return {"candidates": cands[:12], "seen_few": few[:8], "judged_strokes": len(used),
            "good_form": goods[:8], "measurements": meas,
            "counts": dict(per_type), "patterns": res.get("patterns", {}),
            "limits": [k for k, v in sorted(limits.items(), key=lambda kv: -kv[1])[:8]],
            "styles": [], "player_marked_wrong": wrong,
            "left_out": {k: v for k, v in lo.items() if v},
            "play_facts": play_facts(res, ctx, used, run_dir, match_id)}


def play_facts(res, ctx, used, run_dir=None, match_id=None):
    """Counts the serve / receive / backhand sections rest on (code, not the model). Nov 2026 test: reports almost
    never said anything on serve, receive or the backhand, and when they did it came from mislabelled strokes.
    Serves recognised = the player's serves in serves.json when it exists (one per point): counting every
    serve-labelled moment also counted the ball being bounced before the serve (match 2: 19 Nov: 22 for about 12)."""
    conf = [i for i in ctx.values() if i["confirmed"]]
    serves = [i for i in conf if "serve" in str(i.get("family") or "")]
    sv = None
    if run_dir is not None and (Path(run_dir) / "serves.json").exists():
        try:
            from . import matchinfo
            sv = [s for s in matchinfo.checked_serves(match_id, json.loads((Path(run_dir) / "serves.json").read_text())
                                                      .get("serves", []))
                  if s.get("server") == "player" and s.get("likely", True)]
        except (OSError, ValueError):
            sv = None
    if sv is not None:
        by_t = {round(i["t"], 2): i for i in conf}
        serves = [by_t.get(round(s.get("serve_t", s["t"]), 2)) or {"side": None} for s in sv]
    sides = defaultdict(int)
    for i in serves:
        sides[i.get("side") or "?"] += 1
    judged_types = defaultdict(set)
    for j in res["judged"]:
        if j["t"] in used:
            judged_types[j["type"]].add(j["t"])
    bh_rally = [i for i in conf if i.get("side") == "BH" and not i["first_ball"] and "serve" not in str(i.get("family"))]
    return {"serves_recognised": len(serves), "serves_by_side": dict(sides),
            "serves_judged": sum(len(v) for k, v in judged_types.items() if "serve" in k),
            "first_balls": sum(1 for i in conf if i["first_ball"]),
            "backhand_rally_strokes": len(bh_rally),
            "backhand_judged": sum(len(v) for k, v in judged_types.items() if k.startswith("BH") and "serve" not in k),
            "forehand_judged": sum(len(v) for k, v in judged_types.items() if k.startswith("FH") and "serve" not in k)}


PLAIN_LEVELS = ("starter", "beginner", "improver")   # plain words: no joint angles (Nov 2026 test, match 7:
# "thighs 4-7 deg, trunk 4-12 deg from vertical" in a junior improver's report). Keyed on LEVEL, never on age: an
# intermediate junior gets the same technical report as an adult.
DEG_RE = re.compile(r"(?:about |around |roughly |~)?\d+(?:[.,]\d+)?(?:\s*(?:-|\u2013|to)\s*\d+(?:[.,]\d+)?)?"
                    r"\s*(?:\u00b0|\u00ba|degrees?\b|deg\b)", re.I)


def plain_words(text):
    """Text without joint degrees: a bracket that holds one goes, then a sentence that holds one (if others remain),
    else just the number."""
    if not isinstance(text, str) or not DEG_RE.search(text):
        return text
    t = re.sub(r"\s*\([^()]*\)", lambda mo: "" if DEG_RE.search(mo.group(0)) else mo.group(0), text)
    if DEG_RE.search(t):
        sents = re.split(r"(?<=[.!?;])\s+", t)
        keep = [x for x in sents if not DEG_RE.search(x)]
        t = " ".join(keep) if keep else re.sub(r"(?:\s+(?:at|of|to|near|by|about|around))?\s*" + DEG_RE.pattern, "",
                                                t, flags=re.I)
    return re.sub(r"\s+([,.;:])", r"\1", re.sub(r"\s{2,}", " ", t)).strip()


def _walk(x, fn, skip=()):
    if isinstance(x, dict):
        return {k: (v if k in skip else _walk(v, fn, skip)) for k, v in x.items()}
    if isinstance(x, list):
        return [_walk(v, fn, skip) for v in x]
    return fn(x)


def _no_degree_keys(x):
    """Measurements without angle values (keys with deg / elbow / threshold): shares and counts stay."""
    if isinstance(x, dict):
        return {k: _no_degree_keys(v) for k, v in x.items()
                if not re.search(r"deg|elbow|threshold", k) or k == "backhand_drive_arm"}
    if isinstance(x, list):
        return [_no_degree_keys(v) for v in x]
    return x


def play_sections(model, agg):
    """Serve, receive and backhand: the model's text where the evidence exists, a code-written line where it doesn't
    (so a section never rests on nothing). Nov 2026 test: reports almost never covered these, and when they did the
    "backhands" were mostly serves or mirrored forehands."""
    model = model if isinstance(model, dict) else {}
    f = agg.get("play_facts") or {}
    hints = agg.get("ball_hints") or {}
    out = {}
    sv, bh = f.get("serves_judged", 0), f.get("backhand_judged", 0)
    if sv or f.get("serves_recognised", 0) >= 3:
        out["serve"] = str(model.get("serve") or "")[:600] or (
            f"{f.get('serves_recognised', 0)} serves were recognised and {sv} judged; see the findings above.")
    else:
        out["serve"] = ("Serves were not judged in this video: too few strokes were recognised as serves "
                        f"({f.get('serves_recognised', 0)}). Serves and the moments before them were kept out of the "
                        "stroke findings.")
    if hints.get("player_receives_by_type") and model.get("receive"):
        out["receive"] = str(model["receive"])[:600]
    else:
        out["receive"] = "Receives could not be picked out reliably in this video, so they are not judged."
    if bh:
        out["backhand"] = str(model.get("backhand") or "")[:600] or (
            f"{bh} backhand rally stroke{'s were' if bh != 1 else ' was'} judged; see the findings above.")
    else:
        out["backhand"] = (f"No backhand rally strokes were judged ({f.get('backhand_rally_strokes', 0)} found in "
                           "rallies), so there is nothing to say about the backhand yet.")
    return out


STEP_WORDS = {"ball_features": "contact height and ball speed", "serves": "serves and tosses",
              "rallies_auto": "rallies and who won them", "ball": "ball tracking", "table": "the table position",
              "racket": "the racket path", "strokes_ball": "quiet strokes found from the ball",
              "opp_follow": "the opponent", "opp_strokes": "the opponent's strokes"}


def _mmss(t):
    return f"{int(t // 60)}:{int(t % 60):02d}"


def coverage_facts(m, run_dir, agg):
    """What this report is based on, from the files (not the model), for the report's coverage line and the model:
    the parts of the video where the player was followed, confirmed / rejected strokes, the opponent, and the
    measurements that couldn't be made (a skipped step). Nov 2026 test: reports presented 30-55% of a match as the
    whole match and never said a step had failed."""
    q = (agg.get("footage") or {})
    ranges = q.get("followed_ranges") or []
    followed_s, dur = q.get("followed_s"), q.get("duration_s")
    try:
        final = json.loads((run_dir / "classes_final.json").read_text())
    except (OSError, ValueError):
        final = []
    try:
        n_opp = sum(1 for _ in open(run_dir / "player_opp.jsonl", encoding="utf-8"))
    except OSError:
        n_opp = 0
    steps = db.all_("SELECT step, status FROM jobs WHERE match_id = ? AND status IN ('skipped', 'failed')", m["id"])         if m.get("id") is not None else []
    missing = sorted({STEP_WORDS.get(s["step"], s["step"]) for s in steps})
    if not m.get("opp_tracks") or m.get("opp_tracks") == "[]":
        missing.append("the opponent (not marked)")
    elif not n_opp:
        missing.append("the opponent (not found)")
    out = {"followed_ranges": ranges, "followed_s": followed_s, "duration_s": dur,
           "strokes_found": len(final), "strokes_rejected": sum(1 for c in final if c.get("is_stroke") is False),
           "strokes_judged": agg.get("judged_strokes"), "not_measured": missing}
    parts = []
    if followed_s is not None and dur:
        span = (lambda x: f"{x / 60:.0f} min" if x >= 90 else f"{x:.0f} s")
        parts.append(f"This report is based on the parts of the video where you were followed: about "
                     f"{span(followed_s)} of {span(dur)}"
                     + (f" ({', '.join(_mmss(a) + '-' + _mmss(b) for a, b in ranges[:5])}{', ...' if len(ranges) > 5 else ''})"
                        if ranges and followed_s < 0.9 * dur else "") + ".")
    if final:
        nr = out["strokes_rejected"]
        parts.append(f"{out['strokes_found'] - nr} strokes were confirmed and {out['strokes_judged'] or 0} judged"
                     + (f"; {nr} movement{' that was not a stroke was' if nr == 1 else 's that were not strokes were'} "
                        "left out." if nr else "."))
    lo = agg.get("left_out") or {}
    out["left_out"] = lo
    if lo.get("first_ball"):
        n = lo["first_ball"]
        parts.append(f"{n} judged stroke{' that looked like a serve or the moment before one was' if n == 1 else 's that looked like serves or the moments before them were'} "
                     "kept out of the rally-stroke findings.")
    if lo.get("practice_swing"):
        n = lo["practice_swing"]
        parts.append(f"{n} swing{' was a practice swing' if n == 1 else 's were practice swings'} between points "
                     "(no ball in play, no hit by the opponent just before) and "
                     f"{'was' if n == 1 else 'were'} not judged.")
    nj = (lo.get("judge_not_stroke") or 0) + (lo.get("judge_not_serve") or 0)
    if nj:
        parts.append(f"In {nj} judged clip{'' if nj == 1 else 's'} the AI saw only the moment before a serve (the toss "
                     "or a bounce) or a different stroke from the one it was asked about, so "
                     f"{'it was' if nj == 1 else 'they were'} not counted as judged.")
    if missing:
        parts.append("Not measured in this video: " + ", ".join(missing) + ".")
    out["text"] = " ".join(parts)
    return out


def sources_for(rule_ids, titles):
    out = {}
    for rid in rule_ids:
        r = RULES.get(rid, {})
        srcs = []
        for vid, ts in r.get("cites", [])[:3]:
            ch, title = titles.get(vid, ("", ""))
            m, s = ts.split("-")[0].split(":")
            srcs.append({"channel": ch, "title": title, "time": ts,
                         "url": f"https://www.youtube.com/watch?v={vid}&t={int(m) * 60 + int(s)}s"})
        out[rid] = srcs
    return out


def measured_checks(run_dir, level, hand):
    """Per rule: the code's own check of the measurable rules (pipeline/technique_checks.py), with "not assessable
    from this camera" when the view can't show it. {} when it can't be worked out (no pose, test fixtures)."""
    if not (Path(run_dir) / "dense.jsonl").exists():
        return {}
    try:
        if str(config.PIPELINE) not in sys.path:
            sys.path.insert(0, str(config.PIPELINE))
        import technique_checks
        res = technique_checks.run_checks(run_dir, level, hand)
    except Exception as e:                       # never lose a report over a measurement
        print(f"(note: measured checks left out: {e})")
        return {}
    out = {}
    for rule, c in res["checks"].items():
        out[rule] = {k: c[k] for k in ("title", "verdict", "assessed", "issue", "not_assessable", "share",
                                        "main_reason", "examples", "provisional")}
        if level not in PLAIN_LEVELS:
            out[rule]["median_value"] = c["median_value"]
    return out


def run(match_id, complete=None):
    complete = complete or ai.complete
    m = db.one("SELECT * FROM matches WHERE id = ?", match_id)
    from .players import for_match
    prof = for_match(m)                         # the match's player (not necessarily the account holder)
    run_dir = Path(m["run_dir"])
    agg = aggregate(run_dir, match_id)
    from . import matchinfo, progress
    agg["score"] = matchinfo.score_summary(m)
    if m.get("kind") == "training":            # a drill session: no score, opponent or tactics (app/training.py)
        from .training import ai_note
        agg["score"], agg["session"] = None, ai_note(m)
    qp = run_dir / "quality.json"
    agg["footage"] = json.loads(qp.read_text()) if qp.exists() else None
    if m.get("kind") != "training":            # serve/receive + opponent COUNTS only, low confidence (app/vision.py)
        try:
            from .vision import ai_counts
            bh = ai_counts(m)
            if bh:
                agg["ball_hints"] = bh
        except Exception as e:
            print(f"(note: ball tracking hints left out: {e})")
    agg["focus_check"] = progress.focus_check(m)     # the player's focus items vs the previous match
    agg["coverage"] = coverage_facts(m, run_dir, agg)
    level = prof.get("level") or "intermediate"
    measured = measured_checks(run_dir, level, prof.get("handedness") or "right")
    if measured:
        agg["measured_checks"] = measured
    meas_full = agg["measurements"]
    if level in PLAIN_LEVELS:                  # nothing to quote: no joint degrees reach the model at these levels
        agg = _walk(agg, plain_words)
        agg["measurements"] = _no_degree_keys(agg["measurements"])
    # one camera view for every step and page (plan 5.6): summary.py copies the footage check's view
    view = agg["measurements"].get("camera_view", {}).get("view") or (agg["footage"] or {}).get("view") or "S"
    instr = (config.PIPELINE / "prompts" / "report.md").read_text(encoding="utf-8") \
        .replace("{profile}", _profile_text(prof)).replace("{camera}", _camera_text(view, agg["measurements"].get("camera_view", {}).get("stretches")))
    usage = []
    text = complete(m["user_id"], "report", instr, [ai.text_part(json.dumps(agg, ensure_ascii=False))], log=usage,
                    match_id=m["id"])
    mt = re.search(r"\{.*\}", text, re.S)
    if not mt:
        raise ai.AIError("report model did not return JSON")
    rep = json.loads(mt.group(0))
    # guard rails: only rules that the aggregation made eligible; times only from the evidence
    eligible = {c["rule"]: c for c in agg["candidates"]}
    good_ok = {g["rule"] for g in agg["good_form"]}
    rep["top_issues"] = [i for i in rep.get("top_issues", []) if i.get("rule") in eligible][:3]
    for i in rep["top_issues"]:
        c = eligible[i["rule"]]
        i["times"] = [t for t in i.get("times", []) if t in c["times"]][:6] or c["times"][:6]
        if c["status"] == "possible issue":
            i["status"] = "possible issue"
        if CONF_W.get(i.get("confidence"), 0) > CONF_W.get(c["confidence"], 0):
            i["confidence"] = c["confidence"]   # never above what the evidence supports
    rep["other_findings"] = [o for o in rep.get("other_findings", []) if o.get("rule") in eligible
                             and o["rule"] not in {i["rule"] for i in rep["top_issues"]}]
    for i in rep["top_issues"] + rep["other_findings"]:   # the measurement says otherwise: never more than possible
        mc = (measured or {}).get(i.get("rule"))
        if mc and mc["verdict"] in ("ok", "not assessable") and not mc.get("provisional"):
            i["status"], i["confidence"] = "possible issue", "low"
            i["measured"] = mc["verdict"]
    rep["strengths"] = [s for s in rep.get("strengths", []) if s.get("rule") in good_ok]
    known_t = {t for c in agg["candidates"] for t in c["times"]} | {t for g in agg["good_form"] for t in g["times"]}
    for x in rep["other_findings"] + rep["strengths"]:   # model output is data: keep only known numeric times
        x["times"] = [t for t in (x.get("times") or []) if isinstance(t, (int, float)) and t in known_t][:6]
    checks = {}
    issue_rules = {i["rule"] for i in rep["top_issues"]} | {o["rule"] for o in rep["other_findings"]}
    plan, dropped = [], 0
    for item in rep.get("practice_plan") or []:
        r_ = item.get("rule") if isinstance(item, dict) else None
        # every drill trains a reported issue: never a strength (Nov 2026 test, match 12: the only drill practised the
        # report's own strength), never a filming tip. An answer without a rule is kept only when there are issues.
        if r_ in issue_rules or (r_ is None and isinstance(item, dict) and issue_rules):
            plan.append(item)
        else:
            dropped += 1
    rep["practice_plan"] = plan
    if dropped:
        checks["plan_items_dropped"] = dropped
    rep["sections"] = play_sections(rep.get("sections"), agg)
    if level in PLAIN_LEVELS:                  # safety net: no joint degrees in plain-words reports
        before = json.dumps(rep, ensure_ascii=False)
        rep = _walk(rep, plain_words, skip=("times", "rule", "sources"))
        n = len(DEG_RE.findall(before)) - len(DEG_RE.findall(json.dumps(rep, ensure_ascii=False)))
        if n:
            checks["degrees_removed"] = n
    rep["sources"] = sources_for([i["rule"] for i in rep["top_issues"]] + [o["rule"] for o in rep["other_findings"]],
                                 _video_titles())
    rep["focus_check"] = agg["focus_check"]
    rep["footage"] = agg["footage"]
    rep["coverage"] = agg["coverage"]          # written by code, not the model: what this report is based on
    rep["measured_checks"] = measured or {}    # pipeline/technique_checks.py, by level: written by code
    rep["meta"] = {"view": view, "judged": agg["counts"], "judged_strokes": agg["judged_strokes"],
                   "measurements": meas_full,
                   "rulebook": "v1.0", "usage": usage[0]["usage"] if usage else None, "dry_run": bool(m["dry_run"]),
                   "kind": m.get("kind") or "match",      # a match summary is not shown as a training summary
                   "level": level, "level_check": checks, "left_out": agg.get("left_out") or {},
                   "play_facts": agg.get("play_facts")}
    try:                                       # facts the video suggests for the profile: shown, never applied
        from . import profile_facts
        rep["profile_suggestions"] = profile_facts.suggest(m, prof, run_dir)
    except Exception as e:
        print(f"(note: profile suggestions left out: {e})")
    tmp = run_dir / "report.json.tmp"           # UTF-8 always (Windows' default code page broke on "°")
    tmp.write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(run_dir / "report.json")
    try:
        progress.snapshot(m)      # history (skipped for dry runs); a problem here must not lose a finished report
    except Exception as e:
        print(f"(note: progress history not updated: {e})")
    return rep


if __name__ == "__main__":
    run(int(sys.argv[1]))
    print("report written")
