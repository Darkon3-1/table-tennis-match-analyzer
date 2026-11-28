"""Score, opponent, rallies (from the ball when rallies_auto.json found any, else strokes grouped by gaps) with
won/lost, and the player's corrections."""
import json
from pathlib import Path

from . import db

RALLY_GAP = 2.5            # seconds without a stroke of the player ends a rally
OPP_TAGS = ["left-handed", "penhold", "long pips", "short pips", "anti-spin", "chopper / defender", "blocker",
            "looper / attacker", "junior", "much stronger", "much weaker"]
CORR_KINDS = {"not_stroke", "not_me", "type", "finding_wrong", "serve_check"}
SERVE_CHECKS = ("player", "opponent", "not_serve")    # the player's answer for a serve row (report: Serve and receive)


def info(match_id):
    r = db.one("SELECT * FROM match_info WHERE match_id = ?", match_id)
    if not r:
        return {"opponent": "", "tags": [], "games": [], "notes": ""}
    return {"opponent": r["opponent"] or "", "tags": json.loads(r["tags"] or "[]"),
            "games": json.loads(r["games"] or "[]"), "notes": r["notes"] or ""}


def save_info(match_id, opponent, tags, games, notes):
    db.run("""INSERT INTO match_info (match_id, opponent, tags, games, notes) VALUES (?, ?, ?, ?, ?)
              ON CONFLICT(match_id) DO UPDATE SET opponent = excluded.opponent, tags = excluded.tags,
              games = excluded.games, notes = excluded.notes""",
           match_id, opponent[:80], json.dumps([t for t in tags if t in OPP_TAGS]), json.dumps(games), notes[:1000])


def parse_games(text):
    """'11-8, 9-11, 11-6' -> [[11, 8], [9, 11], [11, 6]] (my score first). Raises ValueError on nonsense."""
    games = []
    for part in [p.strip() for p in text.replace(";", ",").split(",") if p.strip()]:
        a, b = [int(x) for x in part.replace(":", "-").split("-")]
        if not (0 <= a <= 99 and 0 <= b <= 99) or max(a, b) < 11 and (a, b) != (0, 0):
            raise ValueError(part)
        games.append([a, b])
    if len(games) > 7:
        raise ValueError("too many games")
    return games


def corrections(match_id):
    return db.all_("SELECT * FROM corrections WHERE match_id = ? ORDER BY created", match_id)


def excluded_times(match_id):
    """Stroke times the player marked as not a stroke / not them."""
    return {round(c["t"], 2) for c in corrections(match_id) if c["kind"] in ("not_stroke", "not_me") and c["t"] is not None}


def type_fixes(match_id):
    return {round(c["t"], 2): c["value"] for c in corrections(match_id) if c["kind"] == "type" and c["t"] is not None}


def serve_checks(match_id):
    """{serve row time (2 dp): "player" | "opponent" | "not_serve"}: the player's own check of the serve table."""
    return {round(c["t"], 2): c["value"] for c in corrections(match_id) if c["kind"] == "serve_check" and c["t"] is not None}


def checked_serves(match_id, serves):
    """serves.json rows with the player's own checks applied: "not_serve" -> likely False, a server -> that server
    and likely True. Used wherever serves are counted (report facts, the PDF cover, the serve table)."""
    checks = serve_checks(match_id) if match_id is not None else {}
    out = []
    for s in serves:
        c = checks.get(round(s["t"], 2))
        if c == "not_serve":
            s = dict(s, likely=False, not_likely_why="you marked it: not a serve", checked=c)
        elif c in ("player", "opponent"):
            s = dict(s, likely=True, server=c, checked=c)
        out.append(s)
    return out


def wrong_findings(match_id):
    return {c["rule"]: c["value"] for c in corrections(match_id) if c["kind"] == "finding_wrong"}


def rallies(match):
    """The match's rallies, each with 'method': 'ball' (rallies_auto.json: start/end, hits, last hitter and a suggested
    outcome the player confirms, app/vision.py) or 'strokes' (the player's strokes grouped by gaps > RALLY_GAP)."""
    from . import vision
    auto = vision.auto_rallies(match)
    if auto:
        return auto
    run = Path(match["run_dir"])
    if not (run / "strokes.json").exists():
        return []
    cls_path = run / "classes_final.json" if (run / "classes_final.json").exists() else run / "classes.json"
    cls = {round(c["t"], 2): c for c in json.loads(cls_path.read_text())} if cls_path.exists() else {}
    skip = excluded_times(match["id"])
    fixes = type_fixes(match["id"])
    ts = [s["t"] for s in json.loads((run / "strokes.json").read_text())
          if round(s["t"], 2) not in skip and cls.get(round(s["t"], 2), {}).get("is_stroke", True)]
    out, cur = [], []
    for t in sorted(ts):
        if cur and t - cur[-1] > RALLY_GAP:
            out.append(cur); cur = []
        cur.append(t)
    if cur:
        out.append(cur)
    outcomes = {r["idx"]: r["outcome"] for r in db.all_("SELECT * FROM rally_outcomes WHERE match_id = ?", match["id"])}
    res = []
    for i, r in enumerate(out):
        last = round(r[-1], 2)
        c = cls.get(last, {})
        res.append({"idx": i, "start": r[0], "end": r[-1], "strokes": len(r), "first": r[0], "last": r[-1],
                    "last_type": fixes.get(last) or f"{c.get('side', '?')} {c.get('family', '?')}",
                    "outcome": outcomes.get(i), "method": "strokes"})
    return res


def score_summary(match):
    inf = info(match["id"])
    rs = rallies(match)
    won = sum(1 for r in rs if r["outcome"] == "won"); lost = sum(1 for r in rs if r["outcome"] == "lost")
    lost_last = {}
    for r in rs:
        if r["outcome"] == "lost":
            lost_last[r["last_type"]] = lost_last.get(r["last_type"], 0) + 1
    games = inf["games"]
    # the opponent's name is a third party's personal data and adds nothing to the analysis: it is never sent
    # to the AI (only the style tags are); the player's own notes are, as the notes field says
    return {"opponent_style": inf["tags"], "games": games,
            "games_won": sum(1 for a, b in games if a > b), "games_lost": sum(1 for a, b in games if b > a),
            "rallies_detected": len(rs), "rallies_marked": won + lost, "points_won": won, "points_lost": lost,
            "my_last_stroke_in_lost_rallies": lost_last, "notes": inf["notes"],
            "caveat": ("rallies come from both players' strokes (only outcomes the player confirmed are counted); "
                       if rs and rs[0].get("from_hits") else
                       "rallies come from ball tracking (only outcomes the player confirmed are counted); "
                       if rs and rs[0].get("method") == "ball" else
                       "rallies are grouped from the player's strokes (gap > 2.5 s); ") +
                      ("some were split from the player's strokes because ball play from another table was mixed in; "
                       if any(r.get("split") for r in rs) else "") +
                      "the player's last stroke is not necessarily the losing shot"}
