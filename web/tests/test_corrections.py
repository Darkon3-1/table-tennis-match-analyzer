"""Score entry, rallies, corrections (strokes and findings), re-runs, print/PDF view, benchmark export.

python tests/test_corrections.py <m2_scratch_dir>      (after test_report.py)
"""
import json, os, sys
from pathlib import Path

scratch = Path(sys.argv[1])
os.environ["TT_DATA"] = str(scratch / "data"); os.environ["TT_SESSION_SECRET"] = "test"
os.environ.update(TT_TESTING="1", TT_ALLOWED_HOSTS="testserver,mypc.tailnet.ts.net", TT_KEY_FILE=str(scratch / "secret.key"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastapi.testclient import TestClient
from app import analyze, db, main, matchinfo, progress, report

m = db.one("SELECT * FROM matches WHERE title = 'flow test' ORDER BY id DESC LIMIT 1")
mid = m["id"]
db.run("DELETE FROM corrections"); db.run("DELETE FROM rally_outcomes"); db.run("DELETE FROM rally_auto_outcomes")
db.run("DELETE FROM match_info")
c = TestClient(main.app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 50000)); c.post("/login/dev")
F = {"x-requested-with": "fetch"}

# score and opponent
r = c.post(f"/matches/{mid}/info", data={"games": "11-8, banana"}, follow_redirects=False)
assert "#score" in r.headers["location"] and "games look wrong" in c.get(f"/matches/{mid}").text
c.post(f"/matches/{mid}/info", data={"games": "11-8, 9-11, 12-10", "opponent": "Sam", "tags": ["left-handed", "evil-tag"],
                                     "notes": "windy hall"})
inf = matchinfo.info(mid)
assert inf["games"] == [[11, 8], [9, 11], [12, 10]] and inf["tags"] == ["left-handed"], inf
assert "Score and opponent" in c.get(f"/matches/{mid}").text

# rallies won / lost
rs = matchinfo.rallies(m)
assert rs, "rallies (found from both players' strokes, or grouped from the player's)"
assert c.get(f"/matches/{mid}/rallies").status_code == 200
if rs[0]["method"] == "ball":          # rallies_auto.json: confirmed by start time (app/routes_vision.py)
    c.post(f"/matches/{mid}/rally-auto", data={"t0": str(rs[0]["t0"]), "outcome": "won"}, headers=F)
    if len(rs) > 1:
        c.post(f"/matches/{mid}/rally-auto", data={"t0": str(rs[1]["t0"]), "outcome": "lost"}, headers=F)
    assert c.post(f"/matches/{mid}/rally-auto", data={"t0": str(rs[0]["t0"]), "outcome": "maybe"}, headers=F).status_code == 400
else:
    c.post(f"/matches/{mid}/rallies/0", data={"outcome": "won"}, headers=F)
    if len(rs) > 1:
        c.post(f"/matches/{mid}/rallies/1", data={"outcome": "lost"}, headers=F)
    assert c.post(f"/matches/{mid}/rallies/0", data={"outcome": "maybe"}, headers=F).status_code == 400
sc = matchinfo.score_summary(m)
print("score:", {k: sc[k] for k in ("games_won", "games_lost", "rallies_detected", "points_won", "points_lost")})
assert sc["games_won"] == 2 and sc["points_won"] == 1

# stroke corrections
strokes = json.loads((Path(m["run_dir"]) / "strokes.json").read_text())
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import rally_context  # noqa: E402
ctx = rally_context.context(Path(m["run_dir"]))
# only strokes inside a rally are judged (app/analyze.py): the type fix goes on one, not on a first ball of a point
t0 = strokes[0]["t"]
t1 = next(s_["t"] for s_ in strokes[2:] if ctx.get(round(s_["t"], 2)) and not ctx[round(s_["t"], 2)]["first_ball"])
assert c.post(f"/matches/{mid}/correct", data={"kind": "not_stroke", "t": t0}, headers=F).status_code == 200
assert c.post(f"/matches/{mid}/correct", data={"kind": "type", "t": t1, "value": "FH loop"}, headers=F).status_code == 200
assert c.post(f"/matches/{mid}/correct", data={"kind": "type", "t": t1, "value": "FH nonsense"}, headers=F).status_code == 400
assert c.post(f"/matches/{mid}/correct", data={"kind": "hack", "t": t1}, headers=F).status_code == 400
assert c.post(f"/matches/{mid}/correct", data={"kind": "not_me", "t": 1.234}, headers=F).status_code == 400
assert round(t0, 2) in matchinfo.excluded_times(mid) and matchinfo.type_fixes(mid)[round(t1, 2)] == "FH loop"
assert "your correction" in c.get(f"/matches/{mid}/strokes").text

# the AI step respects corrections (fake model)
seen = []


def fake_ai(uid, step, instr, parts, log=None, history=None, **kw):
    import re
    ts = [float(x) for p in parts if p["type"] == "input_text" for x in re.findall(r"^t=([\d.]+)", p["text"])]
    seen.append((step, ts, parts[0]["text"]))
    if step == "classify":
        return json.dumps([{"t": t, "is_stroke": True, "side": "BH", "family": "push", "class_conf": "medium"} for t in ts])
    if step == "report":
        return json.dumps({"summary": "s", "top_issues": [], "strengths": [], "other_findings": [], "repeated_mistakes": [],
                           "coach_disagreements": [], "tactics": "t", "practice_plan": [], "film_next": "", "limitations": []})
    return json.dumps([{"t": t, "faults": [{"rule": "BHP-01", "status": "fault", "confidence": "medium", "evidence": "e"}],
                        "good": [], "not_judgeable": []} for t in ts] + [{"patterns": "p"}])


analyze.run(mid, complete=fake_ai)
judged_ts = {round(t, 2) for step, ts, _ in seen if step == "judge" for t in ts}
assert round(t0, 2) not in judged_ts, "a stroke marked 'not a stroke' is never judged"
assert any("FH loop" in head for step, _, head in seen if step == "judge"), "type fixes are used for judging"

# finding marked wrong: dropped from the report and from progress
assert c.post(f"/matches/{mid}/correct", data={"kind": "finding_wrong", "rule": "NOPE-1"}).status_code == 400
c.post(f"/matches/{mid}/correct", data={"kind": "finding_wrong", "rule": "BHP-01", "value": "deliberate"})
agg = report.aggregate(Path(m["run_dir"]), mid)
assert all(x["rule"] != "BHP-01" for x in agg["candidates"]) and agg["player_marked_wrong"] == {"BHP-01": "deliberate"}
assert progress.rule_metric(m["run_dir"], "BHP-01", mid) is None
report.run(mid, complete=fake_ai)
last_report_input = json.loads([h for s_, _, h in seen if s_ == "report"][-1])
assert last_report_input["score"]["games_won"] == 2 and "BHP-01" in last_report_input["player_marked_wrong"]
c.post(f"/matches/{mid}/correct", data={"kind": "finding_wrong", "rule": "BHP-01", "value": "__undo__"})
assert "BHP-01" not in matchinfo.wrong_findings(mid)

# re-runs need an AI connection; then queue a job
db.run("UPDATE matches SET status = 'reported' WHERE id = ?", mid)
db.run("DELETE FROM ai_connections"); db.run("DELETE FROM jobs WHERE status = 'queued'")
r = c.post(f"/matches/{mid}/rerun/report", follow_redirects=False)
assert r.headers["location"] == "/settings/ai", "no AI connected: send the player to the AI page"
db.run("INSERT INTO ai_connections (user_id, kind, secret_enc, expires, created) VALUES (?, 'api_key', 'x', 0, 0)", m["user_id"])
r = c.post(f"/matches/{mid}/rerun/report", follow_redirects=False)
assert r.headers["location"] == "/settings/ai" and not db.one("SELECT 1 AS x FROM jobs WHERE match_id = ? AND status = 'queued'", mid),     "connected but no models chosen: no doomed job, back to the AI page"
db.run("UPDATE ai_connections SET models = ? WHERE user_id = ?", json.dumps({"classify": "m", "judge": "m", "report": "m"}), m["user_id"])
assert c.post(f"/matches/{mid}/rerun/report", follow_redirects=False).headers["location"] == f"/matches/{mid}"
assert db.one("SELECT step FROM jobs WHERE match_id = ? AND status = 'queued'", mid)["step"] == "report"
assert c.post(f"/matches/{mid}/rerun/everything").status_code == 400
db.run("DELETE FROM jobs WHERE status = 'queued'"); db.run("DELETE FROM ai_connections")

# print / PDF view and benchmark export
r = c.get(f"/matches/{mid}/print"); assert r.status_code == 200 and "Save as PDF" in r.text and "window.print" in r.text
assert "11-8, 9-11, 12-10" in r.text
b = c.get("/admin/benchmark.json").json()
assert any(x["kind"] == "type" for x in b["corrections"]) and (b["rally_outcomes"] or b["rally_auto_outcomes"])
db.run("DELETE FROM corrections"); db.run("DELETE FROM rally_outcomes"); db.run("DELETE FROM rally_auto_outcomes")
db.run("DELETE FROM match_info")
db.run("UPDATE matches SET status = 'measured' WHERE id = ?", mid)   # leave the shared test match as other tests expect
print("corrections test passed")
