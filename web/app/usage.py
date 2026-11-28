"""Token usage summaries from the ai_usage table (one row per AI call)."""
import json, time
from pathlib import Path

from . import db

STEP_NAMES = {"classify": "Classify strokes", "judge": "Judge against the rules", "report": "Report and summary",
              "chat": "Chat"}


def _sum(where, *args):
    r = db.one(f"""SELECT COUNT(*) AS calls, COALESCE(SUM(input_tokens), 0) AS input, COALESCE(SUM(cached_tokens), 0) AS cached,
                   COALESCE(SUM(output_tokens), 0) AS output, COALESCE(SUM(reasoning_tokens), 0) AS reasoning
                   FROM ai_usage WHERE {where}""", *args)
    r["total"] = r["input"] + r["output"]
    return r


def for_user(user_id, now=None):
    now = now or time.time()
    periods = [(label, _sum("user_id = ? AND created >= ?", user_id, now - days * 86400) if days else
                _sum("user_id = ?", user_id)) for label, days in (("Last 7 days", 7), ("Last 30 days", 30), ("All time", 0))]
    by_step = db.all_("""SELECT step, COUNT(*) AS calls, SUM(input_tokens) AS input, SUM(output_tokens) AS output
                         FROM ai_usage WHERE user_id = ? GROUP BY step ORDER BY SUM(input_tokens + output_tokens) DESC""", user_id)
    by_model = db.all_("""SELECT COALESCE(model, 'unknown') AS model, COUNT(*) AS calls, SUM(input_tokens) AS input,
                          SUM(output_tokens) AS output FROM ai_usage WHERE user_id = ? GROUP BY model
                          ORDER BY SUM(input_tokens + output_tokens) DESC""", user_id)
    by_match = db.all_("""SELECT u.match_id, m.title, m.dry_run, COUNT(*) AS calls, SUM(u.input_tokens) AS input,
                          SUM(u.output_tokens) AS output, MAX(u.created) AS last FROM ai_usage u
                          JOIN matches m ON m.id = u.match_id WHERE u.user_id = ?
                          GROUP BY u.match_id ORDER BY last DESC LIMIT 20""", user_id)
    for r in by_step + by_model + by_match:
        r["total"] = (r["input"] or 0) + (r["output"] or 0)
    for r in by_step:
        r["name"] = STEP_NAMES.get(r["step"], r["step"])
    for r in by_model:
        r["name"] = model_name(r["model"])
    deleted = _sum("user_id = ? AND match_id IS NULL AND step != 'chat'", user_id)
    return {"deleted": deleted,"periods": periods, "by_step": by_step, "by_model": by_model, "by_match": by_match,
            "any": periods[-1][1]["calls"] > 0}


def for_match(match_id):
    t = _sum("match_id = ?", match_id)
    steps = db.all_("""SELECT step, COALESCE(model, 'unknown') AS model, COUNT(*) AS calls, SUM(input_tokens) AS input,
                       SUM(cached_tokens) AS cached, SUM(output_tokens) AS output FROM ai_usage WHERE match_id = ?
                       GROUP BY step, model ORDER BY MIN(created)""", match_id)
    for r in steps:
        r["name"] = STEP_NAMES.get(r["step"], r["step"]); r["total"] = r["input"] + r["output"]
        r["model_name"] = model_name(r["model"])
    if not t["calls"]:
        return None
    last = db.one("SELECT MAX(created) AS c FROM jobs WHERE match_id = ? AND step = 'ai'", match_id)
    latest = _sum("match_id = ? AND created >= ? AND step != 'chat'", match_id, last["c"]) if last and last["c"] else None
    if latest and (not latest["calls"] or latest["total"] == t["total"]):
        latest = None                                   # only one analysis so far: the totals say it all
    return {"total": t, "steps": steps, "latest": latest}


def backfill():
    """Load usage that was recorded before the ai_usage table existed (run/ai_usage.json, report meta). Once per match."""
    for m in db.all_("SELECT id, user_id, run_dir, created FROM matches WHERE run_dir != ''"):
        if db.one("SELECT 1 AS x FROM ai_usage WHERE match_id = ?", m["id"]):
            continue
        run = Path(m["run_dir"])
        try:
            if (run / "ai_usage.json").exists():
                for c in json.loads((run / "ai_usage.json").read_text(encoding="utf-8")).get("calls", []):
                    _insert_old(m, c.get("step") or "judge", c.get("usage"))
            if (run / "report.json").exists():
                raw = (run / "report.json").read_bytes()
                try:
                    rep = json.loads(raw.decode("utf-8"))
                except UnicodeDecodeError:
                    rep = json.loads(raw.decode("cp1252"))          # written before the UTF-8 fix
                if (rep.get("meta") or {}).get("usage"):
                    _insert_old(m, "report", rep["meta"]["usage"])
        except (OSError, ValueError):
            continue


def detach_orphans():
    """Usage rows of matches deleted before delete_match detached them."""
    db.run("UPDATE ai_usage SET match_id = NULL WHERE match_id IS NOT NULL AND match_id NOT IN (SELECT id FROM matches)")


def model_name(model_id):
    """'gpt-6.1-terra' -> 'GPT-6.1 Terra' (the API key list has no display names; plan names follow this pattern)."""
    if not model_id or model_id == "unknown":
        return "unknown"
    parts = model_id.split("-")
    out = []
    for p in parts:
        out.append(p.upper() if p.lower() == "gpt" else p if p[:1].isdigit() else p.capitalize())
    return (out[0] + "-" + out[1] + " " + " ".join(out[2:])).strip() if len(out) > 2 and out[0] == "GPT" else " ".join(out)


def fill_models():
    """Rows loaded by backfill() have no model. Fill them from the user's saved model choices (what the analysis ran
    with, as long as the choices weren't changed in between); rows stay 'unknown' when nothing is saved."""
    for c in db.all_("SELECT user_id, models FROM ai_connections WHERE models IS NOT NULL"):
        try:
            chosen = json.loads(c["models"])
        except ValueError:
            continue
        for step, model in chosen.items():
            db.run("UPDATE ai_usage SET model = ? WHERE user_id = ? AND step = ? AND model IS NULL", model, c["user_id"], step)


def _insert_old(m, step, usage):
    from .ai import record_usage
    record_usage(m["user_id"], m["id"], step, None, usage, created=m["created"])
