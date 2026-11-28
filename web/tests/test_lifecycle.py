"""Profile, drill planner (+ .ics), video retention and delete-match, on copies of the flow-test match.

python tests/test_lifecycle.py <m2_scratch_dir>       (after the other m2 tests)
"""
import json, os, shutil, stat, sys, time
from pathlib import Path

scratch = Path(sys.argv[1])
os.environ["TT_DATA"] = str(scratch / "data"); os.environ["TT_SESSION_SECRET"] = "test"
os.environ.update(TT_TESTING="1", TT_ALLOWED_HOSTS="testserver,mypc.tailnet.ts.net", TT_KEY_FILE=str(scratch / "secret.key"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastapi.testclient import TestClient
from app import config, db, housekeeping, main, planner

base = db.one("SELECT * FROM matches WHERE title = 'flow test' ORDER BY id DESC LIMIT 1")
uid = base["user_id"]
c = TestClient(main.app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 50000)); c.post("/login/dev")
F = {"x-requested-with": "fetch"}


def clone(title, created):
    mid = db.run("INSERT INTO matches (user_id, title, video_path, run_dir, status, dry_run, player_tracks, created) "
                 "VALUES (?, ?, '', '', 'reported', 0, ?, ?)", uid, title, base["player_tracks"], created)
    mdir = config.DATA / "matches" / str(mid)
    shutil.copytree(base["run_dir"], mdir / "run", ignore=shutil.ignore_patterns("clips"))
    video = mdir / "video.mkv"; shutil.copy(base["video_path"], video); os.chmod(video, stat.S_IREAD)
    db.run("UPDATE matches SET video_path = ?, run_dir = ? WHERE id = ?", str(video), str(mdir / "run"), mid)
    meta = json.loads((mdir / "run" / "detect_meta.json").read_text()); meta["video"] = str(video)
    (mdir / "run" / "detect_meta.json").write_text(json.dumps(meta))   # the copy points at its own video
    rep = {"summary": "s", "top_issues": [], "practice_plan": [
        {"days": "Mon/Wed/Fri", "focus": "Step in", "drill": "Short serve, step in, push", "reps": "3x20", "good_rep": "right foot under"},
        {"days": "daily", "focus": "Ready", "drill": "Shadow loaded stance", "reps": "2 min", "good_rep": "low"}],
        "film_next": "Side-on clip, racket-arm side", "limitations": []}
    (mdir / "run" / "report.json").write_text(json.dumps(rep))
    return db.one("SELECT * FROM matches WHERE id = ?", mid)


# profile
r = c.post("/settings/profile", data={"handedness": "left", "grip": "hacker", "fh_rubber": "green", "bh_rubber": "black",
                                      "level": "intermediate", "keep_days": "30"}, follow_redirects=False)
p = db.one("SELECT * FROM profiles WHERE user_id = ?", uid)
assert p["handedness"] == "left" and p["grip"] == "shakehand" and p["fh_rubber"] == "green" and p["keep_days"] == 30
c.post("/settings/profile", data={"handedness": "right", "keep_days": ""})
assert db.one("SELECT keep_days FROM profiles WHERE user_id = ?", uid)["keep_days"] is None
assert c.get("/settings/profile").status_code == 200

# drill planner
m1 = clone("Plan match", time.time())
db.run("DELETE FROM plan_items")
assert c.post(f"/matches/{m1['id']}/plan", follow_redirects=False).status_code == 303
items = db.all_("SELECT * FROM plan_items WHERE user_id = ?", uid)
print("planned sessions:", len(items), "(3/week + daily over 2 weeks + film)")
assert len(items) == 6 + 14 + 1, len(items)
assert any(i["kind"] == "film" for i in items)
r = c.get("/plan"); assert r.status_code == 200 and "Shadow loaded stance" in r.text
first = items[0]["id"]
assert c.post(f"/plan/{first}/done", headers=F).json()["ok"] and db.one("SELECT done FROM plan_items WHERE id = ?", first)["done"] == 1
c.post(f"/plan/{first}/note", data={"note": "felt good"})
assert db.one("SELECT note FROM plan_items WHERE id = ?", first)["note"] == "felt good"
ics = c.get("/plan.ics"); assert ics.headers["content-type"].startswith("text/calendar")
assert ics.text.count("BEGIN:VEVENT") == len(items) - 1 and "DTSTART;VALUE=DATE:" in ics.text, "done sessions are not exported"
c.post(f"/matches/{m1['id']}/plan")   # re-adding replaces the unfinished sessions, keeps the done one
assert len(db.all_("SELECT * FROM plan_items WHERE user_id = ?", uid)) == len(items) and \
    db.one("SELECT done FROM plan_items WHERE id = ?", first)["done"] == 1
c.post(f"/plan/{first}/delete"); assert not db.one("SELECT 1 AS x FROM plan_items WHERE id = ?", first)
assert c.post("/plan/999999/done").status_code == 404

# retention: an old match loses its uploaded video, keeps the analysis
old = clone("Old match", time.time() - 40 * 86400)
db.run("UPDATE profiles SET keep_days = 30 WHERE user_id = ?", uid)
t = json.loads((Path(old["run_dir"]) / "strokes.json").read_text())[0]["t"]
assert c.get(f"/matches/{old['id']}/clip", params={"t": t}).status_code == 200   # cut + cached before deletion
assert housekeeping.enforce_retention() >= 1
old = db.one("SELECT * FROM matches WHERE id = ?", old["id"])
assert old["video_deleted"] == 1 and not Path(old["video_path"]).exists() and (Path(old["run_dir"]) / "report.json").exists()
assert c.get(f"/matches/{old['id']}/clip", params={"t": t}).status_code == 200, "cached clips still play"
t2 = json.loads((Path(old["run_dir"]) / "strokes.json").read_text())[-1]["t"]
assert c.get(f"/matches/{old['id']}/clip", params={"t": t2}).status_code == 410
assert db.one("SELECT video_deleted FROM matches WHERE id = ?", m1["id"])["video_deleted"] == 0, "recent match kept"
db.run("UPDATE profiles SET keep_days = NULL WHERE user_id = ?", uid)

# delete match
mdir = Path(m1["run_dir"]).parent
assert "type delete to confirm" in c.post(f"/matches/{m1['id']}/delete", data={"confirm": "nope"}).text
jid = db.run("INSERT INTO jobs (match_id, step, status, created, updated) VALUES (?, 'dense', 'running', 0, 0)", m1["id"])
assert "still running" in c.post(f"/matches/{m1['id']}/delete", data={"confirm": "delete"}).text
db.run("DELETE FROM jobs WHERE id = ?", jid)
db.run("INSERT INTO chats (match_id, user_id, rule, updated) VALUES (?, ?, 'BHP-01', 0)", m1["id"], uid)
assert c.post(f"/matches/{m1['id']}/delete", data={"confirm": "Delete"}, follow_redirects=False).headers["location"] == "/"
assert not mdir.exists() and not db.one("SELECT 1 AS x FROM matches WHERE id = ?", m1["id"])
assert not db.one("SELECT 1 AS x FROM chats WHERE match_id = ?", m1["id"])
assert db.all_("SELECT * FROM plan_items WHERE user_id = ? AND match_id IS NULL", uid), "the training plan is kept"
assert Path(base["video_path"]).exists(), "other matches untouched"
housekeeping.delete_match(old["id"])
print("lifecycle test passed")
