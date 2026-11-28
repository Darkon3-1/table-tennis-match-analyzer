"""AI analysis step (worker step "ai"): classify the strokes the code classifier was unsure about, then judge a
sample of each stroke type against view-filtered judge sheets. Writes run/ai_results.json and run/ai_usage.json.

Token control: strokes are sent in batches (one call per batch, frames + measurements, judge sheet once per call);
each stroke type is judged on at most MAX_PER_TYPE strokes spread evenly over the match.
"""
import json, re, subprocess, sys
from pathlib import Path

from . import ai, config, db

MAX_PER_TYPE = 16
BATCH = 8
FILES = {  # (side, family) -> rulebook files (judge sheets)
    ("BH", "drive"): ["backhand_drive"], ("BH", "push"): ["backhand_push"], ("BH", "flick"): ["backhand_flick"],
    ("BH", "block"): ["backhand_block"], ("BH", "loop"): ["backhand_loop"], ("FH", "drive"): ["forehand_drive"],
    ("FH", "loop"): ["forehand_loop"], ("FH", "topspin (drive or loop)"): ["forehand_drive", "forehand_loop"],
    ("FH", "push"): ["forehand_push"], ("FH", "flick"): ["forehand_flick"], ("FH", "block"): ["forehand_block"],
    ("FH", "serve"): ["serves"], ("BH", "serve"): ["serves"],
}
PROMPTS = config.PIPELINE / "prompts"


TABLE_CM = 76
LEVELS = [("starter", "Starter (first months)"), ("beginner", "Beginner"), ("improver", "Improver"),
          ("intermediate", "Intermediate (club)"), ("advanced", "Advanced (league / tournament)"),
          ("elite", "Elite (national level)")]
# what each level means (shown on the profile page) and how the feedback is pitched for it
LEVEL_INFO = {
    "starter": ("Learning the grip, the ready position and simple forehand and backhand hits; rallies of a few balls.",
                "Plain words, one or two basics at a time; a slow or gentle stroke is never called a fault."),
    "beginner": ("Can keep a rally going on both sides and serve legally; learning the push and a first topspin.",
                 "Plain, encouraging words; at most two priorities, fundamentals first."),
    "improver": ("Rallies consistently with push, drive and block, and serves with some spin; starting to loop and "
                 "play practice matches.",
                 "Clear language: the fundamentals plus the main technique point for each stroke, with simple drills."),
    "intermediate": ("Regular club player: loops against backspin, varies serves and receive, plays club or league "
                     "matches.",
                     "Full technical feedback on every stroke, the same at any age."),
    "advanced": ("Competes in leagues and tournaments: strong topspin rallies on both wings, planned serve and third "
                 "ball, good footwork.",
                 "Full technical feedback including refinements (timing, spin variation, footwork patterns, tactics)."),
    "elite": ("National-level competitor or full-time training.",
              "Full technical feedback; only small, specific refinements are worth reporting."),
}


def _profile_text(prof):
    """The player as the AI steps see them. Level sets how the feedback is pitched (an intermediate junior gets the
    same feedback as an adult); age group and height only describe the body, e.g. where the table top sits on it."""
    junior = prof.get("age_group") == "junior"
    text = (f"{'junior (child or teenager)' if junior else 'adult'}, {prof.get('handedness') or 'right'}-handed, "
            f"{prof.get('grip') or 'shakehand'} grip, inverted rubber, {prof.get('level') or 'intermediate'}; "
            f"forehand rubber {prof.get('fh_rubber') or 'unknown colour'}, "
            f"backhand rubber {prof.get('bh_rubber') or 'unknown colour'}"
            + (f"; main serve {prof['main_serve']}" if prof.get("main_serve") else ""))
    h = prof.get("height_cm")
    if h:
        share = TABLE_CM / h
        level = "chest" if share >= 0.55 else "waist" if share >= 0.47 else "hip"
        text += (f"; {h} cm tall, so the table top is at about {round(share * 100)}% of their height ({level} level): "
                 f"judge contact height relative to the table and the player's own body")
    elif junior:
        text += "; height not given: the table top may sit higher on the body than for an adult"
    lv = prof.get("level") or "intermediate"
    if lv in LEVEL_INFO:
        text += f"; level means: {LEVEL_INFO[lv][0]} Feedback for this level: {LEVEL_INFO[lv][1]}"
    if (prof.get("level") or "intermediate") in ("starter", "beginner"):
        text += "; at this level slower, smaller or gentler strokes are normal and not faults in themselves"
    return text


def _camera_text(view, stretches=None):
    names = {"S": "side-on", "D": "diagonal", "F": "facing the player", "B": "from behind the player"}
    text = f"view {view} ({names.get(view, 'unknown')}), estimated from pose; 60 fps or as recorded"
    if stretches and len({x["view"] for x in stretches}) > 1:
        sys.path.insert(0, str(config.PIPELINE))
        import views
        text += ("; the players change ends, so the view changes: " + views.describe(stretches) +
                 ". Each stroke says how the camera saw the player for it; read the pictures with that view")
    return text


def _sheet(files, view):
    r = subprocess.run([sys.executable, str(config.PIPELINE / "judge_sheets.py"), "sheet", ",".join(files),
                        "--view", view if view in "SDFBH" else "S"], capture_output=True, text=True, encoding="utf-8")
    return r.stdout


def _reply_t(r):
    """A stroke time from the model's reply, rounded to the stroke keys: tolerates "t=717.1" / ":717.1" noise (match 6
    of the Nov 2026 test crashed the whole AI step on one malformed time); -1 when there is no number."""
    v = r.get("t", -1)
    if isinstance(v, (int, float)):
        return round(float(v), 2)
    m = re.search(r"-?\d+(?:\.\d+)?", str(v))
    return round(float(m.group()), 2) if m else -1.0


STRIKE_AFTER_SERVE_S = 1.1  # the player's own next stroke this soon after a "serve": that one is the strike
TOSS_TO_STRIKE_S = 1.2   # the AI saw the toss ("pre_serve") on a candidate: the player's next stroke this soon is the serve
# a toss the AI saw only makes a serve when the opponent then hits (the receive) this long after it. Without that, the
# rule turned ball handling, bouncing and setting up into serves: on the owner's serve checks of match 2 and the labelled league
# windows it was right 1 time in 17 (Nov 2026); with it, 1 of 2. The video's own toss (tosses.py) needs no receive:
# gated, it lost 6 real serves whose receive the opponent tracking missed
RECEIVE_S = (0.4, 2.0)


def _opp_times(run_dir):
    try:
        return sorted(c["t"] for c in json.loads((run_dir / "classes_opp.json").read_text())
                      if c.get("is_stroke") is not False)
    except (OSError, ValueError, KeyError):
        return []


def video_tosses(run_dir):
    """{stroke time (2 dp): reason} from tosses.json (pipeline/tosses.py): the ball held in the free hand or tossed from
    it just before the stroke."""
    try:
        d = json.loads((Path(run_dir) / "tosses.json").read_text())
    except (OSError, ValueError):
        return {}
    return {round(x["t"], 2): " and ".join(x.get("why") or ["a toss"]) for x in d.get("serves", [])}


def serve_after_toss(classes, opp=(), video=None):
    """The strike after a toss is the serve. The AI often sees the toss on one candidate (pre_serve, not a stroke)
    and the strike on the next, where the toss is already over and the strike looks like a drive or a push (match 2,     19 Nov 2026: serves at 65 s and 132 s). A kept stroke within TOSS_TO_STRIKE_S after an AI "pre_serve", with no
    opponent stroke in between, becomes the serve. Returns how many were changed."""
    cs = sorted(classes, key=lambda c: c["t"])
    n = 0
    received = lambda t: any(t + RECEIVE_S[0] <= o <= t + RECEIVE_S[1] for o in opp)
    for c in cs:                        # the video saw the ball held / tossed before it: the serve
        if video and round(c["t"], 2) in video and c.get("is_stroke") is not False and c.get("by") != "player"                 and "serve" not in str(c.get("family")):
            c["family"], c["serve_from"] = "serve", "seen in the video: " + video[round(c["t"], 2)]
            n += 1
    pre = lambda c: (c.get("ai_answer") or {}).get("what") == "pre_serve" and c.get("by") != "player"
    for i, c in enumerate(cs):
        if not pre(c):
            continue
        nxt = [d for d in cs[i + 1:] if d["t"] - c["t"] <= TOSS_TO_STRIKE_S]
        strike = next((d for d in nxt if d.get("is_stroke") is not False and d.get("by") != "player"), None)
        if strike is not None:
            if not any(c["t"] < o < strike["t"] for o in opp) and "serve" not in str(strike.get("family"))                     and received(strike["t"]):
                strike["family"] = "serve"
                strike["serve_from"] = f"strike after the toss seen at {c['t']:.2f} s"
                n += 1
        elif not any(pre(d) for d in nxt) and not any(c["t"] < o < c["t"] + 0.5 for o in opp) and received(c["t"]):
            # the last toss of the sequence and no stroke after it: the strike came within the stroke finder's
            # min-gap of the toss and was merged into this candidate (match 2: 63-66 s, 132 s): it is the serve
            c["is_stroke"], c["family"] = True, "serve"
            c["serve_from"] = "toss seen; the strike was not a separate candidate"
            n += 1
    # a "serve" the AI saw at the start of a point, with a stroke of the player's own under STRIKE_AFTER_SERVE_S later
    # (no opponent stroke between: the player can't hit again before the receive): the two are one serve, toss and
    # strike (Nov 2026 labels, p2 copies: the labelled serve was the first of the two 8 times, the second 14 times)
    for i, c in enumerate(cs):
        if "serve" not in str(c.get("family")) or c.get("is_stroke") is False or c.get("by") == "player"                 or c.get("serve_from"):
            continue
        prev = next((x for x in reversed(cs[:i]) if x.get("is_stroke") is not False), None)
        if prev is not None and c["t"] - prev["t"] < 2.0:
            continue                    # not the start of a point: a rally stroke the AI took for a serve
        d = next((x for x in cs[i + 1:] if x.get("is_stroke") is not False), None)
        if d is not None and d["t"] - c["t"] < STRIKE_AFTER_SERVE_S and d.get("by") != "player"                 and not any(c["t"] < o < d["t"] for o in opp):
            # one of the two is the toss and the other the strike: which one can't be told from the sheets (the AI's
            # notes read the same), so both are the serve, and the second never counts as a rally stroke
            d["family"], d["serve_from"] = "serve", f"same serve as the stroke at {c['t']:.2f} s (toss and strike)"
            n += 1
    # a "serve" in the middle of a rally: the player hit under 1.5 s before and the opponent hit in between. That is a
    # rally stroke (match 2: 19 Nov: 50.2 / 50.6 s in a point the opponent served); its side stays, the type falls back
    # to the code's reading
    for i, c in enumerate(cs):
        if "serve" not in str(c.get("family")) or c.get("is_stroke") is False or c.get("by") == "player":
            continue
        prev = next((x for x in reversed(cs[:i]) if x.get("is_stroke") is not False), None)
        if prev is not None and c["t"] - prev["t"] < 1.5 and any(prev["t"] < o < c["t"] for o in opp)                 and not str(c.get("serve_from", "")).startswith(("same serve", "seen in the video")):
            code = str((c.get("checked") or {}).get("code") or c.get("stroke_guess") or "")
            fam = code.split(" (")[0].split(" ", 1)[1] if " " in code.split(" (")[0] else ""
            c["family"] = fam if fam and "serve" not in fam else "unclear"
            c["serve_from"] = "not a serve: mid-rally (the opponent hit just before)"
            n += 1
    return n


def _json_array(text):
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        raise ai.AIError("model did not return a JSON array")
    return json.loads(m.group(0))


def _even(items, n):
    if len(items) <= n:
        return items
    idx = [round(i * (len(items) - 1) / (n - 1)) for i in range(n)]
    return [items[i] for i in sorted(set(idx))]


REFRESH_STEPS = ("rallies_auto", "serves", "summary")


def _parts_for(parts, batch, c):
    """The two message parts (text + sheet image) of stroke c in a batch request built as
    [header, (text, image) per stroke...]."""
    i = batch.index(c)
    return parts[1 + 2 * i: 3 + 2 * i]


def _cached(run_dir, complete, uid):
    """complete() with a reply cache in run/ai_batches: when the step fails half way (an AI service error) and is
    retried, calls that already succeeded are not paid for again (Nov 2026 test: a retry redid 6 calls, 46k tokens).
    Keyed on the step, model, instructions and the exact content sent. The cache is removed when the step finishes,
    so 'Re-analyse' always asks afresh. Re-used calls are listed in ai_usage.json with their original usage."""
    import hashlib
    d = run_dir / "ai_batches"

    def call(user_id, step, instructions, parts, log=None, match_id=None):
        try:
            model = ai.model_for(uid, step)
        except Exception:
            model = ""
        key = hashlib.sha256(json.dumps([step, model, instructions, parts], sort_keys=True,
                                        ensure_ascii=False).encode("utf-8")).hexdigest()[:24]
        f = d / f"{step}_{key}.json"
        if f.exists():
            try:
                hit = json.loads(f.read_text(encoding="utf-8"))
                if log is not None:
                    log.append({"step": step, "usage": hit.get("usage"), "reused": True})
                return hit["text"]
            except (OSError, ValueError, KeyError):
                pass
        mine = []
        text = complete(user_id, step, instructions, parts, log=mine, match_id=match_id)
        if log is not None:
            log.extend(mine)
        d.mkdir(exist_ok=True)
        f.write_text(json.dumps({"text": text, "usage": mine[-1]["usage"] if mine else None}), encoding="utf-8")
        return text

    def done():
        import shutil
        shutil.rmtree(d, ignore_errors=True)
    call.done = done
    return call


def _refresh_after_check(m, prof):
    """Re-run the steps that count strokes (rallies, serves, measurements) now that the AI check has said which
    'strokes' were really walking, picking up the ball and so on: they ran before it, and the judging and the report
    read their output. A failure keeps the earlier file (these steps are optional) and is printed for the log."""
    import subprocess
    from . import config, worker
    for step in REFRESH_STEPS:
        try:
            p = subprocess.run(worker.cmd_for(step, m, prof), cwd=str(config.PIPELINE), capture_output=True,
                               text=True, encoding="utf-8", errors="replace", timeout=900)
            last = ((p.stdout or "").strip().splitlines() or [""])[-1]
            print(f"refreshed {step}: {last[:160]}" if p.returncode == 0 else
                  f"refresh of {step} failed (exit {p.returncode}); the earlier result is kept", flush=True)
        except Exception as e:                      # never lose the AI check over an optional step
            print(f"refresh of {step} skipped: {e}", flush=True)


NOT_STROKE = {"pre_serve", "follow_through", "ball_handling", "walking", "other_person", "practice_swing"}


def _classify_text(c, s, hand="right"):
    """The per-stroke text of a classify request (it must start with "t=<time>"): the code's guess, the evidence it
    rests on, the serve context and the neighbouring candidate, and how the camera mirrors the player."""
    why = [w for w in str(c.get("why", "")).split("; ") if w]
    if c.get("rally_start"):
        # the code's rally-stroke reading, not "serve": a rally start only says serve OR receive, and the guess is
        # shown first and mostly agreed with (Nov 2026), so "serve" there would turn receives into serves
        guess = (f"{c.get('stroke_guess') or (c['side'] + ' ' + c['family'])}; first swing after "
                 + (f"a {c['pause_s']:.1f} s pause" if c.get("pause_s") is not None else "the player was first seen")
                 + ": a SERVE or a RECEIVE - look for the ball on the open free hand and the toss")
    else:
        guess = f"{c['side']} {c['family']} ({c['conf']})"
    text = f"t={c['t']} code guess: {guess}"
    text += "".join(f"; {w}" for w in why if w.startswith("maybe"))
    sw = next((w for w in why if w.startswith("swing ")), None)
    if sw:
        text += f"; racket hand path across the body, measured from the pose: {sw[6:]}"
    pause = c.get("pause_s")
    if pause is not None and pause < 0.9:
        # 237 pairs of candidates under 0.8 s apart in the Nov 2026 test: a follow-through, a recovery or the toss
        # before the serve counted again. Each sheet was judged alone, so both halves were accepted (146 pairs)
        text += (f"; the previous candidate was only {pause:.2f} s earlier: if this is the end or the recovery of "
                 f"that swing, or the toss before a serve, it is not a separate stroke")
    view = s.get("view")
    if view in ("front", "back"):
        # the 1:08.23 class of error: from in front the player's right hand is on the image left (Nov 2026: the AI
        # turned far-end forehands into backhands, matches 17, 18, 21)
        right = hand != "left"
        img = ("LEFT" if right else "RIGHT") if view == "front" else ("RIGHT" if right else "LEFT")
        text += (f"; the camera sees the player from {'in front (mirror image)' if view == 'front' else 'behind'}: "
                 f"their racket hand ({'right' if right else 'left'}) is on the IMAGE {img}")
    return text + "; measurements: " + json.dumps({k: s.get(k) for k in ("peak_speed", "measures")})


def _apply_classify(c, r):
    """Apply one AI classify answer r to the code's class c (in place). Every answer is stored in c["ai_answer"].
    - is_stroke false, or a "what" naming a non-stroke (pre-serve routine, follow-through, ...) -> rejected; an
      "is_stroke: true" with what = "follow_through" used to be kept (feature plan 4.6);
    - a serve is kept as a serve even when the AI is unsure: it used to be dropped for the code's drive label and then
      judged with drive rules (Nov 2026: serves labelled 31%). At a rally start an unsure serve counts as medium (two
      weak signs that agree), so it is judged with the serve rules;
    - the side: a clear swing-direction reading of the code (side_cue strong) is not overturned by a medium or low AI side
      (Nov 2026: the AI turned all 4 far-end forehands of match 17 into backhands; 0 of 52 checked sides right after
      the AI). The AI's side is kept in side_disputed;
    - otherwise the AI's labels are taken when the code was unsure or the AI is not."""
    c["by"] = "ai"                                  # every answered stroke is marked, whatever the answer
    c["ai_answer"] = {k: r.get(k) for k in ("is_stroke", "what", "side", "family", "class_conf", "note")}
    code = (c["side"], c["family"], c["conf"])
    ai_conf = r.get("class_conf") if r.get("class_conf") in ("high", "medium", "low") else "low"
    what = str(r.get("what") or "").strip().lower()
    fam = r.get("family", c["family"])
    if r.get("is_stroke") is False or what in NOT_STROKE:
        c.update({"is_stroke": False, "note": r.get("note", "") or what})
    else:
        if fam == "serve" or what == "serve":
            c.update({"family": "serve", "is_stroke": True,
                      "conf": "medium" if ai_conf == "low" and c.get("rally_start") else ai_conf})
            if r.get("side") in ("FH", "BH"):
                c["side"] = r["side"]
        elif c["needs_ai"] or ai_conf != "low":
            c.update({"side": r.get("side", c["side"]), "family": fam, "conf": ai_conf, "is_stroke": True})
        # (an unsure AI answer leaves a confident code result as it was)
        sure_swing = bool((c.get("side_cue") or {}).get("strong")) and code[0] in ("FH", "BH")
        if sure_swing and r.get("side") in ("FH", "BH") and r["side"] != code[0] and ai_conf != "high":
            c["side"], c["side_disputed"] = code[0], r["side"]
    if (c["side"], c["family"]) != code[:2] or c.get("is_stroke") is False or c.get("side_disputed"):
        c["checked"] = {"code": f"{code[0]} {code[1]} ({code[2]})", "ai": r.get("note", "")}


def run(match_id, complete=None, classify_only=False):
    complete = complete or ai.complete
    m = db.one("SELECT * FROM matches WHERE id = ?", match_id)
    uid = m["user_id"]
    complete = _cached(Path(m["run_dir"]), complete, uid)
    from .players import for_match
    prof = for_match(m)                         # the match's player (not necessarily the account holder)
    run_dir = Path(m["run_dir"])
    meas = json.loads((run_dir / "measurements.json").read_text())
    view = meas.get("camera_view", {}).get("view", "S")
    strokes = {s["t"]: s for s in json.loads((run_dir / "judge_input.json").read_text())}
    classes = json.loads((run_dir / "classes.json").read_text())
    from . import matchinfo                       # the player's corrections override the classifier
    skip, fixes = matchinfo.excluded_times(match_id), matchinfo.type_fixes(match_id)
    for c in classes:
        k = round(c["t"], 2)
        if k in skip:
            c["is_stroke"], c["needs_ai"] = False, False
        elif k in fixes:
            c["side"], c["family"] = fixes[k].split(" ", 1)
            c["conf"], c["needs_ai"], c["by"] = "high", False, "player"
    usage, out = [], {"view": view, "classified": [], "judged": [], "patterns": {}}
    profile, camera = _profile_text(prof), _camera_text(view, meas.get("camera_view", {}).get("stretches"))
    # ball/racket measurements (app/vision.py): per stroke, only values with at least medium confidence, labelled
    # "measured, may be wrong"; the player's strokes only (nothing about the opponent goes to the AI here)
    from . import vision
    try:
        hints = vision.ai_hints(run_dir)
    except Exception:
        hints = {}
    vt = video_tosses(run_dir)                  # pipeline/tosses.py: the ball held / tossed just before the stroke
    hint = lambda t: ((" | " + hints[round(t, 2)]) if round(t, 2) in hints else "") +         (f" | camera saw the player {strokes[t]['view']}" if t in strokes and strokes[t].get("view") else "") +         (f" | seen in the video just before this stroke: {vt[round(t, 2)]} - most likely a serve"
         if round(t, 2) in vt else "")

    # 1. AI check of EVERY stroke (fast tier): is it a stroke at all, which side, which type. The code is often sure
    #    and still wrong -- a ball pick-up or a walk counted as a stroke, a forehand read as a backhand from a front-on
    #    camera -- so its confident strokes are checked too; the player's own corrections are not
    unsure = [c for c in classes if c["t"] in strokes and c.get("by") != "player" and c.get("is_stroke", True)]
    instr = (PROMPTS / "classify.md").read_text(encoding="utf-8").replace("{profile}", profile).replace("{camera}", camera)
    hand = prof.get("handedness") or "right"
    # the 5-frame check sheet from 0.9 s before contact (pipeline/stroke_frames.py) shows the toss before a serve and
    # whether a new forward swing starts; older runs only have the 4-frame judging sheet
    csheet = lambda t: strokes[t].get("check_sheet") or strokes[t]["sheet"]
    nfr = lambda b: "5-frame" if all(strokes[c["t"]].get("check_sheet") for c in b) else "frame"
    for i in range(0, len(unsure), BATCH):
        batch = unsure[i:i + BATCH]
        parts = [ai.text_part(f"Strokes in this batch (one {nfr(batch)} sheet each, in order): " +
                              ", ".join(f"t={c['t']}" for c in batch))]
        for c in batch:
            parts += [ai.text_part(_classify_text(c, strokes[c["t"]], hand) + hint(c["t"])),
                      ai.image_part(csheet(c["t"]))]
        res = _json_array(complete(uid, "classify", instr, parts, log=usage, match_id=match_id))
        by_t = {_reply_t(r): r for r in res if isinstance(r, dict)}
        missing = [c for c in batch if round(c["t"], 2) not in by_t]
        if missing and len(missing) < len(batch):
            # the reply skipped some strokes: ask once more for just those (they used to keep the code's guess
            # unchecked, with nothing recorded - 205 strokes in the Nov 2026 test)
            keep = {round(c["t"], 2) for c in missing}
            again = [ai.text_part(f"Strokes in this batch (one {nfr(missing)} sheet each, in order): " +
                                  ", ".join(f"t={c['t']}" for c in missing))] +                 [q for c in missing for q in _parts_for(parts, batch, c)]
            try:
                res2 = _json_array(complete(uid, "classify", instr, again, log=usage, match_id=match_id))
                by_t.update({_reply_t(r): r for r in res2 if isinstance(r, dict) and _reply_t(r) in keep})
            except ai.AIError as e:
                print(f"(re-asking {len(missing)} strokes failed: {e})", flush=True)
        for c in batch:
            r = by_t.get(round(c["t"], 2), {})
            if not r:
                c["ai_answer"] = None                   # the AI never answered for this stroke: shown as unchecked
            if r:
                _apply_classify(c, r)
            out["classified"].append(c)
    serve_after_toss(classes, _opp_times(run_dir), vt)
    (run_dir / "classes_final.json").write_text(json.dumps(classes, indent=1), encoding="utf-8")
    _refresh_after_check(m, prof)               # rallies, serves and the summary again, without the rejected strokes
    if classify_only:                           # evaluation (eval/ai_replay.py --classify-only): no judging
        return {"calls": len(usage), "input_tokens": sum((u["usage"] or {}).get("input_tokens", 0) for u in usage)}

    # 2. judging per stroke type, against view-filtered judge sheets (judging tier). Only strokes that ARE what they are
    #    judged as: rally strokes for the rally-stroke sheets (a serve or the routine before it judged as a drive gave
    #    false drive faults - Nov 2026 test) and serves for the serve sheet; a stroke whose side the AI disputes
    #    (side_disputed) waits until it is settled. pipeline/rally_context.py says which strokes are rally strokes.
    try:
        sys.path.insert(0, str(config.PIPELINE))
        import rally_context
        ctx = rally_context.context(run_dir) if (run_dir / "detect_meta.json").exists() else {}
    except Exception as e:                      # never lose the AI step over this filter
        print(f"(rally context unavailable: {e})", flush=True)
        ctx = {}
    info = lambda c: ctx.get(round(c["t"], 2))
    groups = {}
    for c in classes:
        if c.get("is_stroke", True) and c["t"] in strokes and (c["side"], c["family"]) in FILES and c["conf"] != "low":
            serve = "serve" in str(c["family"])
            if ctx and not serve and not rally_context.rally_stroke(info(c)):
                continue
            if c.get("side_disputed") and not serve:
                continue
            groups.setdefault((c["side"], c["family"]), []).append(c)
    base = (PROMPTS / "judge.md").read_text(encoding="utf-8").replace("{profile}", profile).replace("{camera}", camera)
    for key, cs in groups.items():
        sheet = _sheet(FILES[key], view)
        instr = base.replace("{judge_sheet}", sheet)
        cs = _even(sorted(cs, key=lambda c: c["t"]), MAX_PER_TYPE)
        for i in range(0, len(cs), BATCH):
            batch = cs[i:i + BATCH]
            parts = [ai.text_part(f"Stroke type: {key[0]} {key[1]}. {len(batch)} strokes follow.")]
            for c in batch:
                s = strokes[c["t"]]
                parts += [ai.text_part(f"t={c['t']}: " + json.dumps({k: s.get(k) for k in
                                       ("peak_speed", "measures", "ready")}) + hint(c["t"])), ai.image_part(s["sheet"])]
            res = _json_array(complete(uid, "judge", instr, parts, log=usage, match_id=match_id))
            for r in res:
                if "patterns" in r:
                    out["patterns"].setdefault(f"{key[0]} {key[1]}", []).append(r["patterns"])
                else:
                    r["type"] = f"{key[0]} {key[1]}"
                    out["judged"].append(r)
    # 3. fundamentals (ready position, balance, free arm, recovery) on a sample spread over the whole match,
    #    with the measured ready-posture angles; judged against the fundamentals rule files
    # ...only rally strokes seen from a view that can show the ready position (from in front, 55% of ready positions
    # read "tall" against 15-23% in other views; serve stances aren't ready positions between shots)
    real = [c for c in classes if c.get("is_stroke", True) and c["t"] in strokes and "serve" not in str(c["family"])
            and (not ctx or rally_context.posture_ok(info(c)))]
    sample = _even(sorted(real, key=lambda c: c["t"]), MAX_PER_TYPE)
    if sample:
        instr = base.replace("{judge_sheet}", _sheet(["ready_position_and_stance", "balance_rotation_recovery"], view)) + \
            "\n\nThis batch mixes stroke types: judge ONLY the fundamentals rules above (posture between shots via the" \
            " 'ready' angles, balance, free arm, recovery), not stroke technique."
        for i in range(0, len(sample), BATCH):
            batch = sample[i:i + BATCH]
            parts = [ai.text_part(f"Fundamentals check. {len(batch)} strokes follow.")]
            for c in batch:
                s = strokes[c["t"]]
                parts += [ai.text_part(f"t={c['t']} ({c['side']} {c['family']}): " +
                                       json.dumps({k: s.get(k) for k in ("measures", "ready")})), ai.image_part(s["sheet"])]
            res = _json_array(complete(uid, "judge", instr, parts, log=usage, match_id=match_id))
            for r in res:
                if "patterns" in r:
                    out["patterns"].setdefault("fundamentals", []).append(r["patterns"])
                else:
                    r["type"] = "fundamentals"
                    out["judged"].append(r)
    (run_dir / "ai_results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    tot = {"calls": len(usage), "input_tokens": sum((u["usage"] or {}).get("input_tokens", 0) for u in usage),
           "output_tokens": sum((u["usage"] or {}).get("output_tokens", 0) for u in usage)}
    (run_dir / "ai_usage.json").write_text(json.dumps({"total": tot, "calls": usage}, indent=1), encoding="utf-8")
    complete.done()
    return tot


if __name__ == "__main__":
    print(run(int(sys.argv[1])))
