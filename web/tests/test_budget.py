"""AI cost estimate and monthly limit: estimate from the account's history (latest run per match, median) and the
built-in default, the limit setting on the AI page, this month's usage, the worker holding an over-limit AI step
(+ 'Run anyway this time'), Analyse / Re-analyse / Retry respecting the same check, release when the limit is raised
or a new month starts, and chats refused at the limit.

python tests/test_budget.py <scratch_dir>      (fresh folder; no video or model needed)
"""
import json, os, sys
from pathlib import Path

scratch = Path(sys.argv[1]); scratch.mkdir(parents=True, exist_ok=True)
os.environ["TT_DATA"] = str(scratch / "data")
os.environ["TT_SESSION_SECRET"] = "test"
os.environ.update(TT_TESTING="1", TT_ALLOWED_HOSTS="testserver,mypc.tailnet.ts.net", TT_KEY_FILE=str(scratch / "secret.key"))
os.environ.update(TT_SMTP_HOST="", TT_SMTP_FROM="")      # never a real mail server from web/.env in tests
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient
from app import ai, budget, chat, db, main, worker
from app.report import RULES

c = TestClient(main.app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 50000))
assert c.post("/login/dev", follow_redirects=False).status_code == 303
uid = db.one("SELECT id FROM users ORDER BY id LIMIT 1")["id"]
OK_CMD = [sys.executable, "-c", "print('fine')"]
FAIL_CMD = [sys.executable, "-c", "import sys; print('boom'); sys.exit(1)"]
main.ai.model_options = lambda user_id, client=None: [{"id": "m", "name": "M", "desc": ""}]   # no network
RULE = next(iter(RULES))


def make_run(name, n=10, unsure=0):
    """A measured match's files: n forehand drives (the first `unsure` ones uncertain)."""
    run = scratch / "runs" / name
    run.mkdir(parents=True, exist_ok=True)
    ts = [round(1 + i * 1.5, 2) for i in range(n)]
    (run / "classes.json").write_text(json.dumps([{"t": t, "side": "FH", "family": "drive", "conf": "low" if i < unsure else "high",
                                                   "needs_ai": i < unsure} for i, t in enumerate(ts)]))
    (run / "judge_input.json").write_text(json.dumps([{"t": t} for t in ts]))
    (run / "report.json").write_text(json.dumps({"summary": "s", "top_issues": [{"rule": RULE, "title": "Test finding",
                                                 "status": "pattern", "confidence": "medium", "frequency": "3 of 10",
                                                 "times": []}]}), encoding="utf-8")
    return run


def new_match(name, status="measured", steps=(), n=10):
    t = db.now()
    mid = db.run("INSERT INTO matches (user_id, title, video_path, run_dir, status, created) VALUES (?, ?, '', ?, ?, ?)",
                 uid, name, str(make_run(name, n)), status, t)
    for s in steps:
        db.run("INSERT INTO jobs (match_id, step, created, updated) VALUES (?, ?, ?, ?)", mid, s, t, t)
    return mid


def jobs(mid):
    return [(j["step"], j["status"]) for j in db.all_("SELECT step, status FROM jobs WHERE match_id = ? ORDER BY id", mid)]


def status(mid):
    return db.one("SELECT status FROM matches WHERE id = ?", mid)["status"]


def drain():
    while (j := worker.next_job()):
        worker.run_job(j)


def usage(mid, step, tokens, created):
    db.run("INSERT INTO ai_usage (user_id, match_id, step, model, input_tokens, output_tokens, created) VALUES (?, ?, ?, 'm', ?, 0, ?)",
           uid, mid, step, tokens, created)


# ---------------------------------------------------------------- 1. estimate: default, then from history
assert budget.parse_limit("500k") == 500_000 and budget.parse_limit("1.5M") == 1_500_000
assert budget.parse_limit("200,000") == 200_000 and budget.parse_limit(" ") is None
for bad in ("abc", "12", "-5k"):
    try:
        budget.parse_limit(bad); raise AssertionError(bad)
    except ValueError:
        pass
a = new_match("A")
assert budget.strokes_for_ai(make_run("A"), a) == 10
e = budget.estimate(db.one("SELECT * FROM matches WHERE id = ?", a))
assert e["rates"]["source"] == "default" and e["tokens"] == 10 * budget.DEFAULT_PER_STROKE + budget.DEFAULT_REPORT, e
assert budget.approx(84000) == "84k" and budget.approx(1_250_000) == "1.2M" and budget.approx(8000) == "8k"
page = c.get(f"/matches/{a}").text
assert "Analysing will use about" in page and "84k" in page, "estimate next to Analyse with AI"

# three past analyses: 5k, 7k, 6k tokens per stroke in their LATEST run; reports 3k, 5k, 4k (latest call each)
t0 = db.now() - 5 * 86400
for i, (per, rep) in enumerate(((5000, 3000), (7000, 5000), (6000, 4000))):
    p = new_match(f"P{i}", status="reported")
    usage(p, "judge", 999_999, t0 - 1000)              # an earlier run of the same match: not counted
    usage(p, "report", 99_999, t0 - 900)               # an earlier report: not counted
    db.run("INSERT INTO jobs (match_id, step, status, created, updated) VALUES (?, 'ai', 'done', ?, ?)", p, t0, t0)
    usage(p, "classify", per * 2, t0 + 10)
    usage(p, "judge", per * 8, t0 + 20)
    usage(p, "report", rep, t0 + 30)
    usage(p, "chat", 77_777, t0 + 40)                  # chats are not part of an analysis
r = budget.rates(uid)
assert r == {"per_stroke": 6000, "report": 4000, "matches": 3, "source": "history"}, r
e = budget.estimate(a)
assert e["tokens"] == 10 * 6000 + 4000 and e["approx"] == "64k", e
assert "64k" in c.get(f"/matches/{a}").text and "from your past analyses" in c.get(f"/matches/{a}").text
print("estimate (default and from history): ok")

# ---------------------------------------------------------------- 2. the limit setting and this month's usage
db.run("INSERT INTO ai_connections (user_id, kind, secret_enc, expires, created, models) VALUES (?, 'api_key', 'x', 0, 0, ?)",
       uid, json.dumps({"classify": "m", "judge": "m", "report": "m", "chat": "m"}))
assert worker.ai_ready(uid)
db.run("DELETE FROM ai_usage WHERE created >= ?", budget.month_start())    # history above may fall in this month
usage(None, "judge", 10 ** 9, budget.month_start() - 60)                  # last month: not counted
usage(None, "judge", 90_000, db.now() - 60)
assert budget.month_used(uid) == 90_000
assert "Monthly limit" in c.get("/settings/ai").text
r = c.post("/settings/ai/limit", data={"limit": "abc"}, follow_redirects=False)
assert "limit=bad" in r.headers["location"] and budget.get_limit(uid) is None
assert "at least 1,000" in c.get("/settings/ai?limit=bad").text
assert c.post("/settings/ai/limit", data={"limit": "150k"}, follow_redirects=False).status_code == 303
assert budget.get_limit(uid) == 150_000
page = c.get("/settings/ai").text
assert 'role="progressbar"' in page and 'aria-valuenow="60"' in page and "150k" in page, "usage bar: 90k of 150k"
page = c.get(f"/matches/{a}").text
assert "you&#39;ll be asked first" in page or "you'll be asked first" in page, "estimate 64k > 60k left"
print("limit setting + month usage: ok")

# ---------------------------------------------------------------- 3. the worker holds an over-limit AI step
worker.cmd_for = lambda step, m, prof: OK_CMD
w = new_match("W", status="processing", steps=["summary"])
drain()
assert jobs(w) == [("summary", "done"), ("ai", "waiting")], jobs(w)
assert status(w) == budget.WAITING and budget.month_used(uid) == 90_000
n = db.one("SELECT * FROM notifications WHERE user_id = ? AND kind = 'ai_limit'", uid)
assert n and "W" in n["text"] and n["url"] == f"/matches/{w}#budget", n
assert worker.next_job() is None, "a waiting step is not picked up again"
page = c.get(f"/matches/{w}").text
assert "Run anyway this time" in page and "/settings/ai#limit" in page and "Change the limit" in page
assert f"/matches/{w}/ai-limit/run" in c.get("/settings/ai").text, "the AI page's list offers the choice too"
# Re-analyse while waiting just shows the choice (no second job)
assert c.post(f"/matches/{w}/rerun/analysis", follow_redirects=False).headers["location"] == f"/matches/{w}#budget"
assert jobs(w) == [("summary", "done"), ("ai", "waiting")]
# 'Run anyway this time': runs once, chains into the report; the override is used up
assert c.post(f"/matches/{w}/ai-limit/run", follow_redirects=False).status_code == 303
assert status(w) == "processing" and jobs(w)[-1] == ("ai", "queued")
drain()
assert jobs(w) == [("summary", "done"), ("ai", "done"), ("report", "done")], jobs(w)
assert status(w) == "reported" and not db.all_("SELECT * FROM ai_overrides")
print("worker holds over-limit AI step + run anyway: ok")

# ---------------------------------------------------------------- 4. Re-analyse / Analyse / Retry respect the limit
assert c.post(f"/matches/{w}/rerun/analysis", follow_redirects=False).status_code == 303
assert status(w) == budget.WAITING and jobs(w)[-1] == ("ai", "waiting"), jobs(w)
assert c.post(f"/matches/{a}/rerun/analysis", follow_redirects=False).status_code == 303      # Analyse with AI
assert status(a) == budget.WAITING and jobs(a) == [("ai", "waiting")]
assert not db.one("SELECT 1 AS x FROM notifications WHERE kind = 'ai_limit' AND url = ?", f"/matches/{a}#budget"), \
    "the player pressed the button: the page shows the choice, no notification needed"
# Retry of a failed AI step
f = new_match("F", status="failed: ai")
db.run("INSERT INTO jobs (match_id, step, status, created, updated) VALUES (?, 'ai', 'failed', ?, ?)", f, db.now(), db.now())
assert c.post(f"/matches/{f}/retry", follow_redirects=False).status_code == 303
assert status(f) == budget.WAITING and jobs(f) == [("ai", "waiting")]
# raising the limit releases what fits now
assert c.post("/settings/ai/limit", data={"limit": "1M"}, follow_redirects=False).status_code == 303
assert status(w) == "processing" and status(a) == "processing" and status(f) == "processing"
assert jobs(f) == [("ai", "queued")]
drain()
assert status(w) == status(a) == status(f) == "reported"
# a new month releases it too (the worker calls release_waiting every few minutes)
c.post("/settings/ai/limit", data={"limit": "100k"})
assert c.post(f"/matches/{f}/rerun/analysis").status_code == 200 and status(f) == budget.WAITING
db.run("UPDATE ai_usage SET created = ? WHERE created >= ?", budget.month_start() - 120, budget.month_start())
assert budget.month_used(uid) == 0 and budget.release_waiting() == 1 and status(f) == "processing"
drain()
assert status(f) == "reported"
# no limit: nothing is ever held
c.post("/settings/ai/limit", data={"limit": ""})
assert budget.get_limit(uid) is None
c.post(f"/matches/{f}/rerun/analysis"); assert jobs(f)[-1] == ("ai", "queued")
drain()
print("re-analyse / analyse / retry + release: ok")

# ---------------------------------------------------------------- 5. chats count and stop at the limit
calls = []
fake = lambda *a, **k: calls.append(1) or "answer"
m = db.one("SELECT * FROM matches WHERE id = ?", a)
assert chat.ask(m, uid, RULE, "why?", complete=fake) == "answer" and calls == [1]
c.post("/settings/ai/limit", data={"limit": "50k"})
usage(None, "chat", 60_000, db.now())
try:
    chat.ask(m, uid, RULE, "again?", complete=fake)
    raise AssertionError("chat over the limit must be refused")
except ai.AIError as e:
    assert "AI limit" in str(e)
assert calls == [1], "no AI call once the limit is reached"
r = c.post(f"/matches/{a}/chat", data={"rule": RULE, "q": "hello"}, follow_redirects=False)
assert r.status_code == 303
page = c.get(r.headers["location"]).text
assert "This month&#39;s AI limit is reached" in page or "This month's AI limit is reached" in page
assert 'href="/settings/ai#limit"' in page, "chat refusal links to the limit"
assert 'aria-valuenow="100"' in c.get("/settings/ai").text and "limit reached" in c.get("/settings/ai").text
print("chat refused at the limit: ok")
print("all budget tests passed")
