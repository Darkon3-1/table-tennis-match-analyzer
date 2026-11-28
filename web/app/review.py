"""The review queue (admin page /admin/review, app/routes_review.py): every stroke candidate of the training videos
(eval/corpus.py) and of the labelled test matches, with what the analysis thinks it is, for a person to approve or
correct. The answers are EVALUATION and TRAINING data only: they never change a match, its report or its statistics
(they are not corrections; app/matchinfo.py never reads them).

Items (review_items): one per candidate moment of one person (the followed player "A" or the opponent "B"):
  src/key   "corpus"/<cid> (data/corpus/<cid>/run) or "match"/<id> (the eval copy data/eval_runs/p2/<id>/run when
            there is one - it holds the AI answers - else data/matches/<id>/run)
  prop      what the analysis says: event, side, type, toss, the AI's answer and the rule signals behind it
  prio      queue order: the AI, the code and the rules disagree -> higher; RANDOM_SHARE of the items get a random
            priority instead (bucket "random") so the checked set stays a fair sample
  split     "test" (never trained on: eval/splits.json) or "train"
Labels (review_labels): the person's verdict ("approved" = the proposal is right, "corrected", "unsure", "skipped")
and the full label {event, who, side, type, toss, spin, contact_t, note}.
"""
import hashlib, json
from pathlib import Path

from . import config, db

WEB = config.ROOT
CORPUS = config.DATA / "corpus"
SPLITS = WEB / "eval" / "splits.json"
RANDOM_SHARE = 0.2

EVENTS = {                                   # key: (button text, help)
    "stroke": ("Rally stroke", "hits the ball during a rally (including the receive)"),
    "serve": ("Serve", "the serve's strike (racket meets the ball)"),
    "toss": ("Ball toss only", "the toss before a serve, before the racket hits the ball"),
    "bounce": ("Ball handling", "bouncing, catching, picking up or throwing the ball back"),
    "practice": ("Practice swing", "a swing without a ball (shadow stroke, warm-up between points)"),
    "follow": ("Same stroke again", "the follow-through or recovery of the stroke just before: one stroke counted twice"),
    "moving": ("Between points", "walking, towelling, getting ready: no stroke"),
    "other_person": ("Someone else", "the box is on another person, not this player"),
    "unclear": ("Can't tell", "not visible enough to say"),
}
STROKE_EVENTS = ("stroke", "serve")
SIDES = {"FH": "Forehand", "BH": "Backhand", "?": "Can't tell"}
TYPES = ["drive", "loop", "push", "block", "flick", "chop", "smash", "lob", "counter", "other"]
TOSSES = {"ok": "Toss 16 cm or more", "low": "Toss too low", "none": "No real toss / hidden", "?": "Can't tell"}
SPINS = {"back": "Backspin", "top": "Topspin", "side": "Sidespin", "none": "No spin", "?": "Can't tell"}
VERDICTS = ("approved", "corrected", "unsure", "skipped")

_AI_EVENT = {"stroke": "stroke", "serve": "serve", "pre_serve": "toss", "ball_handling": "bounce",
             "practice_swing": "practice", "follow_through": "follow", "walking": "moving", "other_person": "other_person",
             "other": "unclear", "unclear": "unclear"}
_TYPE = {"topspin (drive or loop)": "drive", "drive": "drive", "loop": "loop", "push": "push", "block": "block",
         "flick": "flick", "chop": "chop", "smash": "smash", "lob": "lob", "counter": "counter"}


def _json(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def run_dir(src, key):
    if src == "corpus":
        return CORPUS / key / "run"
    copy = config.DATA / "eval_runs" / "p2" / str(key) / "run"
    return copy if (copy / "classes_final.json").exists() else config.DATA / "matches" / str(key) / "run"


def splits():
    s = _json(SPLITS, {}) or {}
    return {"test_matches": [int(x) for x in s.get("test_matches", [])], "test_corpus_share": float(s.get("test_corpus_share", 0.15)),
            "test_corpus": set(s.get("test_corpus", []))}


def split_for(src, key):
    s = splits()
    if src == "match":
        return "test" if int(key) in s["test_matches"] else "train"
    # a training video with a test-match player is always test (eval/splits.json test_corpus: the videos' own ids)
    if key in s["test_corpus"]:
        return "test"
    h = int(hashlib.sha1(f"split|{key}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < s["test_corpus_share"] else "train"


def _stable_rand(*parts):
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def _type_of(fam):
    f = str(fam or "").lower()
    return "serve" if "serve" in f else _TYPE.get(f, "")


def _proposal_player(c, tosses, serves, opp_t, hand_toss):
    """What the analysis says about one of the player's candidates, and how unsure it is (0-1)."""
    a = c.get("ai_answer") or {}
    what = str(a.get("what") or "").lower()
    kept = c.get("is_stroke") is not False
    fam = str(c.get("family") or "")
    if kept:
        event = "serve" if "serve" in fam else "stroke"
    else:
        event = _AI_EVENT.get(what, "moving") if what not in ("stroke", "serve") else "unclear"
    side = c.get("side") if c.get("side") in ("FH", "BH") else "?"
    k = round(c["t"], 2)
    toss = tosses.get(k)
    srow = min(serves, key=lambda s: abs(s["t"] - c["t"])) if serves else None
    srow = srow if srow and abs(srow["t"] - c["t"]) < 0.4 else None
    nxt = min((o - c["t"] for o in opp_t if o > c["t"]), default=None)
    flags, score = [], 0.15
    if not a:
        flags.append("the AI never checked it"); score += 0.35
    elif str(a.get("class_conf") or "low") == "low":
        flags.append("the AI was unsure"); score += 0.25
    if a and what in ("stroke", "serve") and not kept or a and what not in ("stroke", "serve") and kept:
        flags.append("the AI and the final answer differ"); score += 0.3
    if c.get("side_disputed"):
        flags.append(f"the AI said {c['side_disputed']}, the swing direction {side}"); score += 0.35
    if (c.get("checked") or {}).get("code"):
        code = c["checked"]["code"]
        if code.split(" ")[0] in ("FH", "BH") and code.split(" ")[0] != side and kept:
            flags.append(f"the code first said {code}"); score += 0.15
    if toss and event not in ("serve", "toss"):
        flags.append("a toss was seen just before"); score += 0.3
    if event == "serve" and not toss and not srow:
        flags.append("called a serve, but no toss and no serve row"); score += 0.25
    if c.get("serve_from"):
        flags.append("serve rule: " + str(c["serve_from"])); score += 0.2
    if srow and srow.get("likely") is False:
        flags.append("serve row set apart: " + str(srow.get("not_likely_why") or "")); score += 0.2
    prop = {"event": event, "side": side if event in STROKE_EVENTS else "",
            "type": (_type_of(fam) if event == "stroke" else ""), "toss": ("ok" if toss else "") if event == "serve" else "",
            "ai": {k2: a.get(k2) for k2 in ("what", "side", "family", "class_conf", "note")} if a else None,
            "code": (c.get("checked") or {}).get("code") or f"{c.get('side', '')} {c.get('family', '')} ({c.get('conf', '')})",
            "toss_seen": toss, "serve_row": ({"server": srow.get("server"), "likely": srow.get("likely", True),
                                              "toss_cm": (srow.get("toss") or {}).get("height_cm") if isinstance(srow.get("toss"), dict) else None}
                                             if srow else None),
            "opp_next_s": round(nxt, 2) if nxt is not None else None, "flags": flags}
    return prop, min(1.0, score)


def _proposal_opp(c, tosses, checks, serves, my_t):
    kept = c.get("is_stroke") is not False
    k = round(c["t"], 2)
    chk = checks.get(k)
    toss = tosses.get(k)
    srow = next((s for s in serves if s.get("server") == "opponent" and abs(s["t"] - c["t"]) < 0.4), None)
    fam = str(c.get("family") or "")
    event = "serve" if (kept and ("serve" in fam or toss or srow)) else "stroke" if kept else "unclear"
    if chk and chk.get("hit") is False:
        event = "unclear"
    nxt = min((o - c["t"] for o in my_t if o > c["t"]), default=None)
    flags, score = ["code only (the AI does not check the opponent)"], 0.4
    if chk:
        flags.append(("ball check: hit" if chk.get("hit") else "ball check: no hit") + (f" ({chk.get('why')})" if chk.get("why") else ""))
        score += 0.2 if chk.get("hit") is False else 0.0
    if toss:
        flags.append("a toss was seen just before")
    side = c.get("side") if c.get("side") in ("FH", "BH") else "?"
    prop = {"event": event, "side": side if event in STROKE_EVENTS else "",
            "type": _type_of(fam) if event == "stroke" else "", "toss": ("ok" if toss else "") if event == "serve" else "",
            "ai": None, "code": f"{c.get('side', '')} {fam} ({c.get('conf', '')})", "toss_seen": toss,
            "serve_row": {"server": "opponent", "likely": srow.get("likely", True)} if srow else None,
            "opp_next_s": round(nxt, 2) if nxt is not None else None, "flags": flags}
    return prop, min(1.0, score)


def items_for_run(src, key):
    run = run_dir(src, key)
    final = _json(run / "classes_final.json") or _json(run / "classes.json") or []
    opp = _json(run / "classes_opp.json") or []
    if not final and not opp:
        return []
    tosses = {round(x["t"], 2): " and ".join(x.get("why") or ["toss"]) for x in (_json(run / "tosses.json", {}) or {}).get("serves", [])}
    tosses_o = {round(x["t"], 2): " and ".join(x.get("why") or ["toss"]) for x in (_json(run / "tosses_opp.json", {}) or {}).get("serves", [])}
    checks = {round(x["t"], 2): x for x in (_json(run / "opp_check.json", {}) or {}).get("strokes", [])}
    serves = (_json(run / "serves.json", {}) or {}).get("serves", [])
    opp_t = sorted(c["t"] for c in opp if c.get("is_stroke") is not False)
    my_t = sorted(c["t"] for c in final if c.get("is_stroke") is not False)
    out = []
    for who, cands in (("A", final), ("B", opp)):
        last = -9.0
        for c in sorted(cands, key=lambda c: c["t"]):
            if c["t"] - last < 0.15:                  # the same moment twice
                continue
            last = c["t"]
            prop, score = (_proposal_player(c, tosses, serves, opp_t, None) if who == "A"
                           else _proposal_opp(c, tosses_o, checks, serves, my_t))
            rnd = _stable_rand(src, key, who, round(c["t"], 2))
            bucket = "random" if _stable_rand("bucket", src, key, who, round(c["t"], 2)) < RANDOM_SHARE else "focus"
            out.append({"src": src, "key": str(key), "t": round(float(c["t"]), 3), "who": who, "prop": prop,
                        "prio": rnd if bucket == "random" else score + 0.01 * rnd, "bucket": bucket,
                        "split": split_for(src, key)})
    return out


def sources():
    """Every finished run: corpus videos that were analysed, and the labelled test matches 3-22."""
    out = []
    ix = _json(CORPUS / "index.json", []) or []
    for x in ix:
        i = _json(CORPUS / x["cid"] / "info.json", {}) or {}
        if i.get("state") in ("analysed", "checked"):
            out.append(("corpus", x["cid"]))
    for lab in sorted((WEB / "eval" / "labels").glob("match_*.json")):
        mid = lab.stem.split("_")[1]
        if (run_dir("match", mid) / "classes_final.json").exists():
            out.append(("match", mid))
    return out


def build_items(only=None):
    """Add the items of every source that has none yet, or refresh the proposals of a source (only=(src, key)):
    labelled items keep their labels (matched on time within 0.05 s), new candidates are added."""
    added = refreshed = 0
    for src, key in ([only] if only else sources()):
        have = {(r["who"], round(r["t"], 2)): r["id"] for r in
                db.all_("SELECT id, who, t FROM review_items WHERE src = ? AND key = ?", src, str(key))}
        if have and not only:
            continue
        t = db.now()
        with db.conn() as c:
            for it in items_for_run(src, key):
                k = (it["who"], round(it["t"], 2))
                if k in have:
                    c.execute("UPDATE review_items SET prop = ?, prio = ?, bucket = ?, split = ? WHERE id = ?",
                              (json.dumps(it["prop"]), it["prio"], it["bucket"], it["split"], have[k]))
                    refreshed += 1
                else:
                    c.execute("INSERT INTO review_items (src, key, t, who, prop, prio, bucket, split, origin, created) "
                              "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'auto', ?)",
                              (it["src"], it["key"], it["t"], it["who"], json.dumps(it["prop"]), it["prio"], it["bucket"], it["split"], t))
                    added += 1
    return f"{added} items added, {refreshed} refreshed"


def title(src, key):
    """What the pages call a source: never a video, match or player name (training data is not tied to a person)."""
    if src == "corpus":
        i = _json(CORPUS / key / "info.json", {}) or {}
        return f"Training video #{i.get('n', '?')}"
    return f"Test match {key}"


def video_of(src, key):
    meta = _json(run_dir(src, key) / "detect_meta.json", {}) or {}
    return meta.get("video"), meta


def clean_label(f):
    """A posted label -> the stored label, or None when it is not valid."""
    ev = f.get("event")
    if ev not in EVENTS:
        return None
    lab = {"event": ev, "who": f.get("who") if f.get("who") in ("A", "B") else None}
    if ev in STROKE_EVENTS:
        lab["side"] = f.get("side") if f.get("side") in SIDES else "?"
        if ev == "stroke":
            lab["type"] = f.get("type") if f.get("type") in TYPES else ""
        else:
            lab["toss"] = f.get("toss") if f.get("toss") in TOSSES else "?"
            lab["spin"] = f.get("spin") if f.get("spin") in SPINS else ""
    try:
        ct = float(f.get("contact_t")) if f.get("contact_t") not in (None, "") else None
    except (TypeError, ValueError):
        ct = None
    if ct is not None and ct == ct and abs(ct) < 1e6:
        lab["contact_t"] = round(ct, 3)
    note = str(f.get("note") or "").strip()[:300]
    if note:
        lab["note"] = note
    return lab


def from_prop(prop, who):
    lab = {"event": prop["event"], "who": who}
    if prop["event"] in STROKE_EVENTS:
        lab["side"] = prop.get("side") or "?"
        if prop["event"] == "stroke":
            lab["type"] = prop.get("type") or ""
        else:
            lab["toss"] = prop.get("toss") or "?"
    return lab


def export(path=None):
    """Every checked item as JSON (eval/labels/review_labels.json): what training and scoring read."""
    rows = db.all_("SELECT i.*, l.verdict, l.label, l.updated AS checked FROM review_items i JOIN review_labels l "
                   "ON l.item_id = i.id WHERE l.verdict IN ('approved', 'corrected') ORDER BY i.src, i.key, i.t")
    out = [{"src": r["src"], "key": r["key"], "t": r["t"], "who": r["who"], "split": r["split"], "origin": r["origin"],
            "verdict": r["verdict"], "label": json.loads(r["label"]), "proposal": json.loads(r["prop"])} for r in rows]
    p = Path(path or WEB / "eval" / "labels" / "review_labels.json")
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"exported": db.now(), "n": len(out), "items": out}, indent=1), encoding="utf-8")
    tmp.replace(p)
    return p, len(out)
