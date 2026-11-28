"""Progress over time: per-match snapshots of how often each rule was seen, and the focus-list check
(improved / unchanged / worse versus the previous match). Dry runs are never recorded.

Metric per rule and match: share of the judged strokes of the rule's stroke type(s) in which the rule was flagged
(fault or possible). Lower is better. Measured metrics (pose) are kept alongside for the rules they support.
"""
import json
from pathlib import Path

from . import db
from .analyze import FILES
from .report import RULES

MIN_JUDGED = 5        # fewer judged strokes than this: "not enough to judge"
DELTA = 0.15          # change in share needed to call it improved / worse
MAX_FOCUS = 3
MEASURED = {          # rule -> (measurements key, value key, judged key, label)
    "RPS-01": ("ready_posture", "share_tall", "judged", "waiting positions standing tall"),
    "BHD-03": ("backhand_drive_arm", "share_locked_at_contact", "strokes", "backhand drives with the elbow >= 160 deg at contact"),
    "BHD-06": ("backhand_drive_arm", "share_locked_at_contact", "strokes", "backhand drives with the elbow >= 160 deg at contact"),
    "BRR-12": ("free_arm", "share_low", "judged", "strokes with the free hand at hip height or lower"),
}
FUNDAMENTAL_FILES = {"ready_position_and_stance", "balance_rotation_recovery", "footwork", "spin_reading_and_timing",
                     "grip_and_equipment", "mental_and_practice"}


def _types_for(rule):
    f = RULES.get(rule, {}).get("file")
    if f in FUNDAMENTAL_FILES:
        return {"fundamentals"}
    return {f"{side} {fam}" for (side, fam), files in FILES.items() if f in files}


def rule_metric(run_dir, rule, match_id=None):
    p = Path(run_dir) / "ai_results.json"
    if not p.exists():
        return None
    res = json.loads(p.read_text())
    if match_id is not None:
        from . import matchinfo
        if rule in matchinfo.wrong_findings(match_id):
            return None                      # the player rejected this finding for this match
        skip = matchinfo.excluded_times(match_id)
        res["judged"] = [j for j in res["judged"] if round(j["t"], 2) not in skip]
    types = _types_for(rule)
    judged = {j["t"] for j in res["judged"] if j["type"] in types}
    hits = sorted({j["t"] for j in res["judged"] if j["type"] in types
                   and any(f.get("rule") == rule for f in j.get("faults", []))})
    out = {"judged": len(judged), "hits": len(hits), "share": round(len(hits) / len(judged), 2) if judged else None,
           "times": hits[:6]}
    mp = Path(run_dir) / "measurements.json"
    if rule in MEASURED and mp.exists():
        sec, key, nkey, label = MEASURED[rule]
        mm = json.loads(mp.read_text()).get(sec, {})
        if mm.get(key) is not None:
            out["measured"] = {"share": mm[key], "n": mm.get(nkey), "label": label}
    return out


def _active_focus(match):
    """Active focus items of the match's player."""
    from .players import for_match, where
    cond, args = where("player_id", for_match(match))
    return db.all_(f"SELECT * FROM focus_items WHERE user_id = ? AND status = 'active' AND {cond} ORDER BY created",
                   match["user_id"], *args)


def _rules_of_interest(match, run_dir):
    rules = {f["rule"] for f in _active_focus(match)}
    rp = Path(run_dir) / "report.json"
    if rp.exists():
        r = json.loads(rp.read_text(encoding="utf-8"))
        rules |= {i["rule"] for i in r.get("top_issues", []) + r.get("other_findings", [])}
    return rules | set(MEASURED)


def snapshot(match):
    """Store this match's metrics (not for dry runs)."""
    if match["dry_run"]:
        return None
    run_dir = Path(match["run_dir"])
    data = {"rules": {}, "measurements": {}}
    for rule in _rules_of_interest(match, run_dir):
        mtr = rule_metric(run_dir, rule, match["id"])
        if mtr:
            data["rules"][rule] = mtr
    mp = run_dir / "measurements.json"
    if mp.exists():
        m = json.loads(mp.read_text())
        # sections can be missing (no backhand drives, or angles left out for a plain-words level)
        data["measurements"] = {"share_tall": (m.get("ready_posture") or {}).get("share_tall"),
                                "bh_elbow_contact": (m.get("backhand_drive_arm") or {}).get("median_elbow_contact"),
                                "free_arm_low": (m.get("free_arm") or {}).get("share_low"),
                                "view": (m.get("camera_view") or {}).get("view")}
    from .players import for_match
    db.run("""INSERT INTO snapshots (match_id, user_id, created, data, player_id) VALUES (?, ?, ?, ?, ?)
              ON CONFLICT(match_id) DO UPDATE SET data = excluded.data, player_id = excluded.player_id""",
           match["id"], match["user_id"], match["created"], json.dumps(data), for_match(match)["id"])
    return data


def previous(user_id, match):
    """Latest earlier snapshot of the same player (by match date), with its match title. Matches are compared with
    matches and training sessions with training sessions (never mixed)."""
    from .players import for_match, where
    cond, args = where("s.player_id", for_match(match))
    kind = match.get("kind") or "match"
    return db.one(f"""SELECT s.*, m.title FROM snapshots s JOIN matches m ON m.id = s.match_id
                     WHERE s.user_id = ? AND s.match_id != ? AND m.created < ? AND {cond}
                     AND COALESCE(m.kind, 'match') = ? ORDER BY m.created DESC LIMIT 1""",
                  user_id, match["id"], match["created"], *args, kind)


def _verdict(now, before):
    if not now or now.get("share") is None or now["judged"] < MIN_JUDGED:
        return "not enough to judge"
    if not before or before.get("share") is None or before["judged"] < MIN_JUDGED:
        return "first measurement"
    d = now["share"] - before["share"]
    return "improved" if d <= -DELTA else "worse" if d >= DELTA else "unchanged"


def focus_check(match):
    items = _active_focus(match)                      # the focus list of the match's player
    if not items:
        return []
    prev = previous(match["user_id"], match)
    prev_rules = json.loads(prev["data"])["rules"] if prev else {}
    out = []
    for it in items:
        now = rule_metric(match["run_dir"], it["rule"], match["id"])
        before = prev_rules.get(it["rule"])
        out.append({"rule": it["rule"], "title": RULES.get(it["rule"], {}).get("title", it["rule"]), "note": it["note"],
                    "now": now, "before": before, "before_match": prev["title"] if prev else None,
                    "verdict": _verdict(now, before)})
    return out


def history(user_id, player=None):
    """Snapshots of the user's matches in date order; only one player's when `player` (a players row) is given."""
    cond, args = ("1", [])
    if player:
        from .players import where
        cond, args = where("s.player_id", player)
    rows = db.all_(f"""SELECT s.match_id, s.data, m.title, m.created, m.kind, m.drill FROM snapshots s JOIN matches m ON m.id = s.match_id
                      WHERE s.user_id = ? AND {cond} ORDER BY m.created""", user_id, *args)
    for r in rows:
        r["data"] = json.loads(r["data"])
    return rows


def sparkline(values, w=140, h=36):
    """Inline SVG polyline for a series of shares (0-1, lower is better); None = gap."""
    pts = [(i, v) for i, v in enumerate(values) if v is not None]
    if len(pts) < 2:
        return ""
    n = max(1, len(values) - 1)
    coords = " ".join(f"{4 + i * (w - 8) / n:.1f},{4 + v * (h - 8):.1f}" for i, v in pts)
    last = pts[-1]
    return (f'<svg class="spark" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="trend">'
            f'<polyline fill="none" stroke="currentColor" stroke-width="2" points="{coords}"/>'
            f'<circle cx="{4 + last[0] * (w - 8) / n:.1f}" cy="{4 + last[1] * (h - 8):.1f}" r="3" fill="currentColor"/></svg>')


def chart(values, labels, w=640, h=170):
    """Larger SVG line chart of a share series (0-1, lower is better) with gridlines, one point per match and the
    latest value. Green when the issue got rarer since the first match, orange otherwise. Labels are escaped."""
    from html import escape
    pts = [(i, v) for i, v in enumerate(values) if v is not None]
    if len(pts) < 2:
        return ""
    L, R, T, B = 40, 56, 10, 22
    n = max(1, len(values) - 1)
    X = lambda i: L + i * (w - L - R) / n
    Y = lambda v: T + (1 - v) * (h - T - B)
    col = "#2fd27a" if pts[-1][1] < pts[0][1] else "#ff7a1a"
    grid = "".join(f'<line x1="{L}" x2="{w - R}" y1="{Y(g):.1f}" y2="{Y(g):.1f}" stroke="#22304a"/>'
                   f'<text x="{L - 6}" y="{Y(g) + 4:.1f}" text-anchor="end" font-size="11" fill="#9aa8c0">{int(g * 100)}%</text>'
                   for g in (0, .5, 1))
    path = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in pts)
    area = f"{X(pts[0][0]):.1f},{Y(0):.1f} {path} {X(pts[-1][0]):.1f},{Y(0):.1f}"
    dots = "".join(f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="3.5" fill="#080d18" stroke="{col}" stroke-width="2">'
                   f'<title>{escape(str(labels[i]))}: {round(v * 100)}%</title></circle>' for i, v in pts)
    li, lv = pts[-1]
    return (f'<svg class="chart" viewBox="0 0 {w} {h}" aria-hidden="true">{grid}'
            f'<polygon points="{area}" fill="{col}" fill-opacity=".10"/>'
            f'<polyline points="{path}" fill="none" stroke="{col}" stroke-width="2.5" stroke-linejoin="round"/>{dots}'
            f'<text x="{X(li) + 8:.1f}" y="{Y(lv) + 4:.1f}" font-size="13" font-weight="700" fill="{col}">{round(lv * 100)}%</text></svg>')
