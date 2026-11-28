"""Progress + focus list: snapshots per (non-dry-run) match, focus check vs the previous match, limits, page.

python tests/test_progress.py <m2_scratch_dir>     (after test_report.py)
"""
import json, os, shutil, sys
from pathlib import Path

scratch = Path(sys.argv[1])
os.environ["TT_DATA"] = str(scratch / "data"); os.environ["TT_SESSION_SECRET"] = "test"
os.environ.update(TT_TESTING="1", TT_ALLOWED_HOSTS="testserver,mypc.tailnet.ts.net", TT_KEY_FILE=str(scratch / "secret.key"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastapi.testclient import TestClient
from app import db, main, progress, report

base = db.one("SELECT * FROM matches WHERE title = 'flow test' ORDER BY id DESC LIMIT 1")
uid = base["user_id"]
db.run("DELETE FROM focus_items"); db.run("DELETE FROM snapshots")
c = TestClient(main.app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 50000)); c.post("/login/dev")
RULE = "BHP-01"

# focus list: add, limit of 3, unknown rule
assert c.post("/focus/add", data={"rule": RULE, "note": "step in"}, follow_redirects=False).status_code == 303
c.post("/focus/add", data={"rule": RULE})   # duplicate is ignored
for r in ("RPS-01", "BHD-03"):
    c.post("/focus/add", data={"rule": r})
assert c.post("/focus/add", data={"rule": "FHL-01"}).status_code == 409, "max 3 active focus items"
assert c.post("/focus/add", data={"rule": "NOPE-1"}).status_code == 400
assert c.post("/focus/add", data={"rule": "FHL-01", "back": "//evil.example"}).status_code == 409
assert len(db.all_("SELECT * FROM focus_items WHERE status = 'active'")) == 3


def clone(title, created, hit_n, dry=0):
    mid = db.run("INSERT INTO matches (user_id, title, video_path, run_dir, status, dry_run, player_tracks, created) "
                 "VALUES (?, ?, ?, '', 'reported', ?, ?, ?)", uid, title, base["video_path"], dry, base["player_tracks"], created)
    run = Path(base["run_dir"]).parent.parent / str(mid) / "run"
    if run.exists():
        shutil.rmtree(run)
    shutil.copytree(base["run_dir"], run, ignore=shutil.ignore_patterns("clips"))
    db.run("UPDATE matches SET run_dir = ? WHERE id = ?", str(run), mid)
    res = json.loads((run / "ai_results.json").read_text())
    k = 0
    for j in res["judged"]:   # RULE flagged in the first hit_n strokes of its type only
        if j["type"] in progress._types_for(RULE):
            j["faults"] = [{"rule": RULE, "status": "fault", "confidence": "medium", "evidence": "x"}] if k < hit_n else []
            k += 1
    (run / "ai_results.json").write_text(json.dumps(res))
    return db.one("SELECT * FROM matches WHERE id = ?", mid)


def fake(uid_, step, instr, parts, log=None, history=None, **kw):
    agg = json.loads(parts[0]["text"])
    fake.last = agg
    return json.dumps({"summary": "s", "top_issues": [], "strengths": [], "other_findings": [], "repeated_mistakes": [],
                       "coach_disagreements": [], "tactics": "t", "practice_plan": [], "film_next": "", "limitations": []})


a = clone("Match A", base["created"] + 100, hit_n=99)
ra = report.run(a["id"], complete=fake)
fa = {f["rule"]: f for f in ra["focus_check"]}
print("A:", {k: (v["verdict"], v["now"] and v["now"]["share"]) for k, v in fa.items()})
assert fa[RULE]["verdict"] == "first measurement" and fa[RULE]["now"]["share"] == 1.0 and fa[RULE]["now"]["judged"] >= progress.MIN_JUDGED
assert any(f["rule"] == RULE for f in fake.last["focus_check"]), "focus check goes to the report model"
assert db.one("SELECT 1 AS x FROM snapshots WHERE match_id = ?", a["id"])

b = clone("Match B", base["created"] + 200, hit_n=0)
rb = report.run(b["id"], complete=fake)
fb = {f["rule"]: f for f in rb["focus_check"]}
print("B:", {k: (v["verdict"], v["now"] and v["now"]["share"], v["before"] and v["before"]["share"]) for k, v in fb.items()})
assert fb[RULE]["verdict"] == "improved" and fb[RULE]["before_match"] == "Match A"

d = clone("Dry", base["created"] + 300, hit_n=13, dry=1)
report.run(d["id"], complete=fake)
assert not db.one("SELECT 1 AS x FROM snapshots WHERE match_id = ?", d["id"]), "dry runs never enter the history"

r = c.get("/progress"); assert r.status_code == 200 and "Match A" in r.text and "Match B" in r.text and "<svg" in r.text
assert ">Dry</a>" not in r.text, "dry run must not appear in the history table"
r = c.get(f"/matches/{b['id']}/report"); assert "Focus check" in r.text and "improved" in r.text
fid = db.one("SELECT id FROM focus_items WHERE rule = ?", RULE)["id"]
c.post(f"/focus/{fid}/done"); assert db.one("SELECT status FROM focus_items WHERE id = ?", fid)["status"] == "achieved"
assert c.post("/focus/add", data={"rule": "FHL-01"}, follow_redirects=False).status_code == 303, "slot freed"
c.post(f"/focus/{fid}/remove"); assert not db.one("SELECT 1 AS x FROM focus_items WHERE id = ?", fid)
print("progress test passed")
