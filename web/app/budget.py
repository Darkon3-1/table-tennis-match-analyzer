"""AI cost estimate and the monthly token limit.

Estimate: once a match is measured, the strokes the AI step will look at are known (the same selection
app/analyze.py makes: the uncertain strokes for classify, at most MAX_PER_TYPE per stroke type, and the fundamentals
sample; each stroke counted once). Tokens = strokes x tokens per stroke + one report. Both rates come from this account's own
history (median over its past analyses: the AI rows of the latest analysis run of each match, divided by that
match's stroke count; the latest report call), else the built-in defaults below.

Limit: per user, in tokens per calendar month (input + output, as the Usage section counts them), empty = none.
The worker checks it before an 'ai' step: if this month's usage + the estimate would go over, the step waits
(job 'waiting', match WAITING) until the player presses "Run anyway this time", raises the limit, or a new month
starts. Chats stop once the month's usage has reached the limit.
"""
import datetime, json, statistics, time
from pathlib import Path

from . import db

WAITING = "waiting: monthly limit"
DEFAULT_PER_STROKE = 8000          # tokens per stroke picture (frames + instructions share), no history yet
DEFAULT_REPORT = 4000              # one text-only report call
HISTORY = 20                       # past analyses considered
OVERRIDE_DAYS = 7                  # a "Run anyway" press is used by the next AI step of that match within this time
# tables (db.SCHEMA): user_prefs (ai_month_limit, email_notify), ai_overrides (one "Run anyway" per waiting job)


# ---------------------------------------------------------------- the month and the limit
def month_start(now=None):
    d = datetime.datetime.fromtimestamp(now or time.time())
    return datetime.datetime(d.year, d.month, 1).timestamp()


def month_used(user_id, now=None):
    r = db.one("""SELECT COALESCE(SUM(input_tokens + output_tokens), 0) AS t FROM ai_usage
                  WHERE user_id = ? AND created >= ?""", user_id, month_start(now))
    return int(r["t"] or 0)


def get_limit(user_id):
    r = db.one("SELECT ai_month_limit FROM user_prefs WHERE user_id = ?", user_id)
    return int(r["ai_month_limit"]) if r and r["ai_month_limit"] else None


def set_limit(user_id, limit):
    db.run("INSERT OR IGNORE INTO user_prefs (user_id) VALUES (?)", user_id)
    db.run("UPDATE user_prefs SET ai_month_limit = ? WHERE user_id = ?", limit, user_id)


def parse_limit(text):
    """'500000', '500,000', '500k', '1.5M' -> int; '' -> None. Raises ValueError for anything else."""
    s = (text or "").strip().lower().replace(",", "").replace(" ", "").replace("_", "")
    s = s.removesuffix("tokens")
    if not s:
        return None
    mult = 1
    if s[-1:] in ("k", "m"):
        mult, s = (1000 if s[-1] == "k" else 1_000_000), s[:-1]
    n = int(round(float(s) * mult))
    if n < 1000 or n > 10 ** 11:
        raise ValueError("limit out of range")
    return n


def state(user_id, extra=0, now=None):
    """This month's usage against the limit; extra = tokens about to be used (an estimate)."""
    used, limit = month_used(user_id, now), get_limit(user_id)
    st = {"used": used, "limit": limit, "left": None, "pct": 0, "reached": False, "over": False,
          "month": datetime.datetime.fromtimestamp(now or time.time()).strftime("%B")}
    if limit:
        st["left"] = max(0, limit - used)
        st["pct"] = min(100, round(100 * used / limit))
        st["reached"] = used >= limit
        st["over"] = used + (extra or 0) > limit
    return st


# ---------------------------------------------------------------- the estimate
def strokes_for_ai(run_dir, match_id):
    """How many strokes the AI step looks at for this match (each counted once, whether it is classified, judged
    for its type and/or in the fundamentals sample), or None before the match is measured."""
    run = Path(run_dir or "")
    try:
        strokes = {s["t"] for s in json.loads((run / "judge_input.json").read_text())}
        classes = json.loads((run / "classes.json").read_text())
    except (OSError, ValueError, KeyError, TypeError):
        return None
    from . import matchinfo
    from .analyze import FILES, MAX_PER_TYPE, _even
    skip, fixes = matchinfo.excluded_times(match_id), matchinfo.type_fixes(match_id)
    unsure, real, groups = set(), [], {}
    for c in classes:
        k = round(c.get("t", -1), 2)
        if c.get("t") not in strokes or k in skip or c.get("is_stroke", True) is False:
            continue
        side, fam, needs, conf = c.get("side"), c.get("family"), bool(c.get("needs_ai")), c.get("conf")
        if k in fixes:
            (side, fam), needs, conf = fixes[k].split(" ", 1), False, "high"
        if needs:
            unsure.add(c["t"])
        real.append(c["t"])
        if (side, fam) in FILES and (needs or conf != "low"):
            groups.setdefault((side, fam), []).append(c["t"])
    seen = set(unsure) | set(_even(sorted(real), MAX_PER_TYPE))
    for ts in groups.values():
        seen |= set(_even(sorted(ts), MAX_PER_TYPE))
    return len(seen)


_cache = {}


def _past(m):
    """(AI tokens of the latest analysis run, report tokens of the latest report, strokes) for one past match."""
    last = db.one("SELECT MAX(created) AS c FROM jobs WHERE match_id = ? AND step = 'ai'", m["id"])["c"]
    rows = db.one("""SELECT COUNT(*) AS n, COALESCE(SUM(input_tokens + output_tokens), 0) AS t FROM ai_usage
                     WHERE match_id = ? AND step IN ('classify', 'judge') AND created >= ?""", m["id"], last or 0)
    if not rows["n"]:              # usage loaded from before the jobs existed: count all of it
        rows = db.one("""SELECT COUNT(*) AS n, COALESCE(SUM(input_tokens + output_tokens), 0) AS t FROM ai_usage
                         WHERE match_id = ? AND step IN ('classify', 'judge')""", m["id"])
    rep = db.one("""SELECT input_tokens + output_tokens AS t FROM ai_usage WHERE match_id = ? AND step = 'report'
                    ORDER BY created DESC LIMIT 1""", m["id"])
    run = Path(m["run_dir"] or "")
    key = (m["id"], last, rows["n"], rows["t"], rep and rep["t"],
           *[(run / f).stat().st_mtime if (run / f).exists() else 0 for f in ("classes.json", "judge_input.json")],
           db.one("SELECT COUNT(*) AS n FROM corrections WHERE match_id = ?", m["id"])["n"])
    if key not in _cache:
        _cache[key] = (rows["t"] if rows["n"] else None, rep["t"] if rep else None, strokes_for_ai(run, m["id"]))
    return _cache[key]


def rates(user_id):
    """{"per_stroke", "report", "matches", "source": "history" | "default"} from this account's past analyses."""
    per, reps = [], []
    for m in db.all_("""SELECT m.id, m.run_dir FROM matches m WHERE m.user_id = ? AND EXISTS (
                          SELECT 1 FROM ai_usage u WHERE u.match_id = m.id AND u.step IN ('judge', 'report'))
                        ORDER BY m.created DESC LIMIT ?""", user_id, HISTORY):
        try:
            ai_t, rep_t, n = _past(m)
        except (OSError, ValueError):
            continue
        if ai_t and n:
            per.append(ai_t / n)
        if rep_t:
            reps.append(rep_t)
    return {"per_stroke": round(statistics.median(per)) if per else DEFAULT_PER_STROKE,
            "report": round(statistics.median(reps)) if reps else DEFAULT_REPORT,
            "matches": len(per), "source": "history" if per else "default"}


def approx(n):
    """40213 -> '40k', 1234567 -> '1.2M' (an estimate, so rounded)."""
    n = int(n or 0)
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M"
    if n >= 10_000:
        return f"{round(n / 1000)}k"
    if n >= 1000:
        return f"{n / 1000:.1f}k".replace(".0k", "k")
    return str(n)


def estimate(m, report_only=False):
    """Tokens the AI step + report will use for this match (None before it is measured)."""
    if not isinstance(m, dict) or "run_dir" not in m or "user_id" not in m:
        m = db.one("SELECT * FROM matches WHERE id = ?", m["id"] if isinstance(m, dict) else m)
        if not m:
            return None
    n = strokes_for_ai(m["run_dir"], m["id"])
    if n is None:
        return None
    r = rates(m["user_id"])
    tokens = r["report"] if report_only else n * r["per_stroke"] + r["report"]
    c = db.one("SELECT kind FROM ai_connections WHERE user_id = ?", m["user_id"])
    account = {"chatgpt_plan": "ChatGPT plan", "api_key": "API key"}.get(c["kind"] if c else "", "AI account")
    st = state(m["user_id"], tokens)
    return {"tokens": tokens, "approx": approx(tokens), "strokes": n, "account": account, "rates": r, **{
            "over": st["over"], "limit": st["limit"], "used": st["used"], "left": st["left"],
            "left_approx": approx(st["left"]) if st["left"] is not None else None}}


# ---------------------------------------------------------------- holding an AI step
def _over(m):
    if not get_limit(m["user_id"]):
        return False, None
    est = estimate(m)
    return state(m["user_id"], est["tokens"] if est else 0)["over"], est


def hold(job, m, notify=True):
    """Called before an 'ai' step starts. True = it must not run now (over the monthly limit, no override): the job
    waits and the match shows the choice. A 'Run anyway' press for this job is used up here."""
    try:
        o = db.one("SELECT * FROM ai_overrides WHERE match_id = ? AND job_id = ?", m["id"], job["id"])
        if o:
            db.run("DELETE FROM ai_overrides WHERE match_id = ? AND job_id = ?", m["id"], job["id"])
            if time.time() - o["created"] < OVERRIDE_DAYS * 86400:
                return False
        over, est = _over(m)
    except Exception as e:             # a broken estimate must never stop an analysis
        print("budget check skipped:", type(e).__name__, e, flush=True)
        return False
    if not over:
        return False
    with db.conn() as c:
        c.execute("UPDATE jobs SET status = 'waiting', worker = NULL, progress = NULL, updated = ? WHERE id = ?",
                  (db.now(), job["id"]))
        c.execute("UPDATE matches SET status = ? WHERE id = ?", (WAITING, m["id"]))
    if notify:
        from . import notify as _n
        _n.notify(m["user_id"], "ai_limit",
                  f"“{m['title']}” is waiting: analysing it (about {est['approx'] if est else '?'} tokens) would go over "
                  f"your monthly AI limit.", f"/matches/{m['id']}#budget")
    return True


def gate(job_id):
    """After a page queued an 'ai' job (Analyse with AI, Re-analyse, Retry): over the limit, it waits at once and the
    match page shows the choice, instead of the worker finding out later."""
    j = db.one("SELECT * FROM jobs WHERE id = ?", job_id)
    if not j or j["step"] != "ai" or j["status"] != "queued":
        return False
    m = db.one("SELECT * FROM matches WHERE id = ?", j["match_id"])
    return bool(m) and hold(j, m, notify=False)


def run_anyway(m):
    """'Run anyway this time': the waiting AI step runs once regardless of the limit."""
    j = db.one("SELECT * FROM jobs WHERE match_id = ? AND step = 'ai' AND status = 'waiting' ORDER BY id DESC LIMIT 1",
               m["id"])
    if not j:
        return False
    with db.conn() as c:
        c.execute("INSERT OR REPLACE INTO ai_overrides (match_id, job_id, user_id, created) VALUES (?, ?, ?, ?)",
                  (m["id"], j["id"], m["user_id"], db.now()))
        c.execute("UPDATE jobs SET status = 'queued', updated = ? WHERE id = ?", (db.now(), j["id"]))
        c.execute("UPDATE matches SET status = 'processing' WHERE id = ? AND status = ?", (m["id"], WAITING))
    return True


def release_waiting(user_id=None):
    """Waiting AI steps that fit now (limit raised or removed, a new month) go back in the queue. Never raises."""
    n = 0
    try:
        q = "SELECT * FROM matches WHERE status = ?" + (" AND user_id = ?" if user_id else "")
        for m in db.all_(q, WAITING, *([user_id] if user_id else [])):
            if _over(m)[0]:
                continue
            with db.conn() as c:
                c.execute("UPDATE jobs SET status = 'queued', updated = ? WHERE match_id = ? AND step = 'ai' "
                          "AND status = 'waiting'", (db.now(), m["id"]))
                c.execute("UPDATE matches SET status = 'processing' WHERE id = ? AND status = ?", (m["id"], WAITING))
            n += 1
    except Exception as e:
        print("releasing waiting AI steps failed:", type(e).__name__, e, flush=True)
    return n


# ---------------------------------------------------------------- chat
LIMIT_MSG = ("This month's AI limit is reached ({used} of {limit} tokens), so the chat is paused. "
             "Change the limit on the AI page, or wait until next month.")


def check_chat(user_id):
    """Chats count towards the month too; once the limit is reached they are refused (ai.AIError)."""
    st = state(user_id)
    if st["reached"]:
        from .ai import AIError
        raise AIError(LIMIT_MSG.format(used=approx(st["used"]), limit=approx(st["limit"])))
