"""Players under one login: startup migration (existing user -> default player, rows linked), upload with "Who's
playing" (and refusing another user's player), the match's player profile in the AI prompts, per-player progress /
focus / plan, the Players pages and the delete-player rule.

python tests/test_players.py <m2_scratch_dir>     (after the other m2 tests)
"""
import json, os, shutil, sqlite3, stat, sys, time
from pathlib import Path

scratch = Path(sys.argv[1])
os.environ["TT_DATA"] = str(scratch / "data"); os.environ["TT_SESSION_SECRET"] = "test"
os.environ.update(TT_TESTING="1", TT_ALLOWED_HOSTS="testserver,mypc.tailnet.ts.net", TT_KEY_FILE=str(scratch / "secret.key"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastapi.testclient import TestClient
from app import config, db, housekeeping, main, players, planner, progress, report, worker
from app.analyze import _profile_text

base = db.one("SELECT * FROM matches WHERE title = 'flow test' ORDER BY id DESC LIMIT 1")
uid = base["user_id"]
c = TestClient(main.app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 50000)); c.post("/login/dev")

# ---------------------------------------------------------------- 1. migration of a database from before players
real_db = db.DB_PATH
legacy = scratch / "legacy_players.db"
legacy.unlink(missing_ok=True)
db.DB_PATH = legacy
try:
    with db.conn() as k:                   # the tables as they were (no player_id columns, no players rows)
        k.executescript(db.SCHEMA)
        for sql in db.MIGRATIONS:
            if "player_id" not in sql:
                try:
                    k.execute(sql)
                except sqlite3.OperationalError:
                    pass
    assert "player_id" not in [r["name"] for r in db.all_("PRAGMA table_info(matches)")]
    u1 = db.run("INSERT INTO users (email, name, role, created) VALUES ('dad@x.example', 'the owner', 'admin', 0)")
    u2 = db.run("INSERT INTO users (email, role, created) VALUES ('anon@x.example', 'player', 0)")   # no name
    db.run("INSERT INTO profiles (user_id, handedness, grip, level, age_group, height_cm, appearance) "
           "VALUES (?, 'left', 'penhold', 'advanced', 'adult', 181, '[0.1, 0.2]')", u1)
    m_old = db.run("INSERT INTO matches (user_id, title, video_path, run_dir, created) VALUES (?, 'old', '', '', 0)", u1)
    db.run("INSERT INTO focus_items (user_id, rule, created) VALUES (?, 'RPS-01', 0)", u1)
    db.run("INSERT INTO plan_items (user_id, match_id, day, drill, created) VALUES (?, ?, '2026-11-20', 'd', 0)", u1, m_old)
    db.run("INSERT INTO snapshots (match_id, user_id, created, data) VALUES (?, ?, 0, '{}')", m_old, u1)
    db.init()
    db.init()                              # idempotent: running again changes nothing
    pl = db.all_("SELECT * FROM players ORDER BY owner_user_id")
    assert len(pl) == 2 and all(p["is_self"] for p in pl), pl
    me = pl[0]
    assert (me["owner_user_id"], me["name"], me["handedness"], me["grip"], me["level"], me["height_cm"], me["appearance"]) == \
        (u1, "the owner", "left", "penhold", "advanced", 181, "[0.1, 0.2]"), me
    assert pl[1]["name"] == "Me", "a user without a name gets a player called Me"
    for t in ("matches", "focus_items", "plan_items", "snapshots"):
        assert {r["player_id"] for r in db.all_(f"SELECT player_id FROM {t}")} == {me["id"]}, t
    assert db.one("SELECT keep_days FROM profiles WHERE user_id = ?", u1) is not None, "profiles kept (keep_days lives there)"
finally:
    db.DB_PATH = real_db
legacy.unlink(missing_ok=True)
for suffix in ("-wal", "-shm"):
    Path(str(legacy) + suffix).unlink(missing_ok=True)
# the test database itself was migrated when the app started: every match of the user has a player
me = players.ensure_self(uid)
assert not db.all_("SELECT id FROM matches WHERE player_id IS NULL AND id = ?", base["id"])
assert players.for_match(db.one("SELECT * FROM matches WHERE id = ?", base["id"]))["id"] == me["id"]
print("migration: ok")

# ---------------------------------------------------------------- 2. players pages: add, edit, rename
for left in db.all_("SELECT id FROM matches WHERE user_id = ? AND title IN ('Who test', 'Emma league match', "
                    "'the owner league match', 'Emma''s league match', 'the owner''s league match')", uid):
    housekeeping.delete_match(left["id"])                                      # left over from an interrupted run
db.run("DELETE FROM players WHERE owner_user_id = ? AND is_self = 0", uid)       # a clean slate on re-runs
r = c.post("/players/add", data={"name": "  Émma   Rose "}, follow_redirects=False)
assert r.status_code == 303 and "?new=1" in r.headers["location"]
emma = db.one("SELECT * FROM players WHERE owner_user_id = ? AND name = 'Émma Rose'", uid)
assert emma and not emma["is_self"]
assert c.post("/players/add", data={"name": "   "}, follow_redirects=False).status_code == 303
assert db.one("SELECT COUNT(*) AS n FROM players WHERE owner_user_id = ?", uid)["n"] == 2, "an empty name adds nobody"
r = c.post(f"/players/{emma['id']}", data={"name": "Emma", "handedness": "left", "grip": "shakehand", "level": "beginner",
                                            "age_group": "junior", "height_cm": "125", "fh_rubber": "red", "bh_rubber": "black"},
           follow_redirects=False)
assert r.status_code == 303
emma = db.one("SELECT * FROM players WHERE id = ?", emma["id"])
assert (emma["name"], emma["handedness"], emma["level"], emma["age_group"], emma["height_cm"]) == ("Emma", "left", "beginner", "junior", 125)
prof_before = db.one("SELECT * FROM profiles WHERE user_id = ?", uid)
c.post(f"/players/{emma['id']}", data={"name": "Emma", "level": "nonsense", "height_cm": "9999", "age_group": "junior",
                                        "handedness": "left"})
emma = db.one("SELECT * FROM players WHERE id = ?", emma["id"])
assert emma["level"] == "intermediate" and emma["height_cm"] is None, "invalid values fall back to the defaults"
c.post(f"/players/{emma['id']}", data={"name": "Emma", "handedness": "left", "level": "beginner", "age_group": "junior",
                                        "height_cm": "125"})
assert db.one("SELECT * FROM profiles WHERE user_id = ?", uid) == prof_before, "another player never changes the account profile"
r = c.get("/players"); assert r.status_code == 200 and "Emma" in r.text and "Add a player" in r.text and "Video retention" in r.text
r = c.get(f"/players/{emma['id']}"); assert r.status_code == 200 and "What the levels mean" in r.text and 'value="Emma"' in r.text
assert c.get("/settings/profile", follow_redirects=False).headers["location"] == "/players"
# the account holder's own player is mirrored into profiles (the old profile route still works too)
c.post(f"/players/{me['id']}", data={"name": me["name"], "handedness": "right", "level": "advanced", "age_group": "adult"})
assert db.one("SELECT level FROM profiles WHERE user_id = ?", uid)["level"] == "advanced"
c.post("/players/retention", data={"keep_days": "45"})
assert db.one("SELECT keep_days FROM profiles WHERE user_id = ?", uid)["keep_days"] == 45
c.post("/players/retention", data={"keep_days": ""})
assert db.one("SELECT keep_days FROM profiles WHERE user_id = ?", uid)["keep_days"] is None
# someone else's players are invisible
other = db.one("SELECT id FROM users WHERE email = 'other-parent@x.example'") or \
    {"id": db.run("INSERT INTO users (email, name, role, created) VALUES ('other-parent@x.example', 'Other', 'player', 0)")}
theirs = players.ensure_self(other["id"])
assert c.get(f"/players/{theirs['id']}").status_code == 404
assert c.post(f"/players/{theirs['id']}", data={"name": "hijack"}).status_code == 404
assert c.post(f"/players/{theirs['id']}/delete").status_code == 404
assert db.one("SELECT name FROM players WHERE id = ?", theirs["id"])["name"] == "Other"
print("players pages: ok")

# ---------------------------------------------------------------- 3. upload with "Who's playing"
r = c.get("/"); assert r.status_code == 200 and 'id="player"' in r.text and "Add a player" in r.text and ">Emma</option>" in r.text


def upload(**extra):
    data = os.urandom(1000)
    s = c.post("/api/uploads", data={"filename": f"who_{time.time_ns()}.mp4", "size": len(data)}).json()
    assert c.put(f"/api/uploads/{s['id']}?offset=0", content=data).json()["received"] == len(data)
    return c.post(f"/api/uploads/{s['id']}/complete", data={"title": "Who test", "dry_run": 1, **extra})


r = upload(player_id=str(emma["id"])); assert r.status_code == 200, r.text
m_up = db.one("SELECT * FROM matches WHERE id = ?", r.json()["match"])
assert m_up["player_id"] == emma["id"]
r = upload(player_id=str(theirs["id"])); assert r.status_code == 400, "another user's player is refused"
r = upload(player_id="abc"); assert r.status_code == 400
r = upload(); assert r.status_code == 200
m_def = db.one("SELECT * FROM matches WHERE id = ?", r.json()["match"])
assert m_def["player_id"] == me["id"], "without a choice the user's own player plays"
for mm in (m_up, m_def):
    housekeeping.delete_match(mm["id"])
print("upload: ok")


# ---------------------------------------------------------------- 4. the match's player profile reaches the AI
def clone(title, created, player_id, drill):
    mid = db.run("INSERT INTO matches (user_id, title, video_path, run_dir, status, dry_run, player_tracks, created, player_id) "
                 "VALUES (?, ?, '', '', 'reported', 0, ?, ?, ?)", uid, title, base["player_tracks"], created, player_id)
    mdir = config.DATA / "matches" / str(mid)
    shutil.copytree(base["run_dir"], mdir / "run", ignore=shutil.ignore_patterns("clips"))
    video = mdir / "video.mkv"; shutil.copy(base["video_path"], video); os.chmod(video, stat.S_IREAD)
    db.run("UPDATE matches SET video_path = ?, run_dir = ? WHERE id = ?", str(video), str(mdir / "run"), mid)
    rep = {"summary": "s", "top_issues": [], "practice_plan": [{"days": "Mon", "focus": "f", "drill": drill, "reps": "1"}],
           "film_next": "", "limitations": []}
    (mdir / "run" / "report.json").write_text(json.dumps(rep))
    return db.one("SELECT * FROM matches WHERE id = ?", mid)


me = db.one("SELECT * FROM players WHERE id = ?", me["id"])
m_e = clone("Emma league match", time.time(), emma["id"], "Emma drill")
m_d = clone("the owner league match", time.time() - 60, None, "the owner drill")   # no player_id: the user's own player
pe = players.for_match(m_e)
assert pe["id"] == emma["id"] and players.for_match(m_d)["id"] == me["id"]
text = _profile_text(pe)
assert text.startswith("junior") and "left-handed" in text and "beginner" in text and "125 cm" in text, text
assert "--hand" in (cmd := worker.cmd_for("strokes", m_e, pe)) and cmd[cmd.index("--hand") + 1] == "left"
assert worker.cmd_for("quality", m_d, players.for_match(m_d))[-1] == "right"
seen = {}


def fake(uid_, step, instructions, parts, log=None, history=None, **kw):
    seen[step] = instructions
    return json.dumps({"summary": "x", "top_issues": [], "strengths": [], "other_findings": [], "practice_plan": [],
                       "film_next": "", "limitations": []})


report.run(m_e["id"], complete=fake)
assert "junior (child or teenager), left-handed" in seen["report"] and "125 cm" in seen["report"], "report uses the match's player"
report.run(m_d["id"], complete=fake)
assert "adult, right-handed" in seen["report"] and "advanced" in seen["report"] and "125 cm" not in seen["report"]
print("profiles in prompts: ok")

# ---------------------------------------------------------------- 5. per-player progress, focus list, plan
db.run("DELETE FROM focus_items WHERE user_id = ?", uid)
assert c.post("/focus/add", data={"rule": "RPS-01", "player": str(emma["id"])}, follow_redirects=False).headers["location"] \
    == f"/progress?player={emma['id']}"
c.post("/focus/add", data={"rule": "BHP-01"})                                       # the user's own focus list
assert db.one("SELECT player_id FROM focus_items WHERE rule = 'RPS-01'")["player_id"] == emma["id"]
assert db.one("SELECT player_id FROM focus_items WHERE rule = 'BHP-01'")["player_id"] == me["id"]
for r_ in ("FHL-01", "BHD-03"):
    c.post("/focus/add", data={"rule": r_, "player": str(emma["id"])})
assert c.post("/focus/add", data={"rule": "RPS-03", "player": str(emma["id"])}).status_code == 409, "3 per player"
assert c.post("/focus/add", data={"rule": "RPS-03"}, follow_redirects=False).status_code == 303, "the other list has room"
c.post("/focus/add", data={"rule": "RPS-02", "player": str(theirs["id"])})        # someone else's player -> own list
assert db.one("SELECT player_id FROM focus_items WHERE rule = 'RPS-02'")["player_id"] == me["id"]
fc = progress.focus_check(m_e)
assert {f["rule"] for f in fc} == {"RPS-01", "FHL-01", "BHD-03"}, "the focus check uses the match's player's list"
assert {f["rule"] for f in progress.focus_check(m_d)} == {"BHP-01", "RPS-03", "RPS-02"}
assert db.one("SELECT player_id FROM snapshots WHERE match_id = ?", m_e["id"])["player_id"] == emma["id"]
assert [h["match_id"] for h in progress.history(uid, emma)] == [m_e["id"]]
assert m_e["id"] not in [h["match_id"] for h in progress.history(uid, me)] and m_d["id"] in [h["match_id"] for h in progress.history(uid, me)]
assert progress.previous(uid, m_e) is None, "Emma's previous match is never one of the owner's"
r = c.get(f"/progress?player={emma['id']}")
assert r.status_code == 200 and "Emma's focus list" in r.text and "Emma league match" in r.text and "the owner league match" not in r.text
assert 'aria-current="page">Emma<' in r.text, "player switcher"
r = c.get("/progress"); assert "the owner league match" in r.text and "Emma league match" not in r.text
assert c.get(f"/progress?player={theirs['id']}").status_code == 200   # falls back to the user's own player
db.run("DELETE FROM plan_items WHERE user_id = ?", uid)
for mm, drill in ((m_e, "Emma drill"), (m_d, "the owner drill")):             # report.run above rewrote the reports
    (Path(mm["run_dir"]) / "report.json").write_text(json.dumps({"summary": "s", "top_issues": [], "practice_plan": [
        {"days": "Mon", "focus": "f", "drill": drill, "reps": "1"}], "film_next": "", "limitations": [],
        "meta": {"view": "S", "rulebook": "v1.0"}}))
assert c.post(f"/matches/{m_e['id']}/plan", follow_redirects=False).headers["location"].endswith(f"player={emma['id']}")
c.post(f"/matches/{m_d['id']}/plan")
assert {r_["player_id"] for r_ in db.all_("SELECT player_id FROM plan_items WHERE drill = 'Emma drill'")} == {emma["id"]}
r = c.get(f"/plan?player={emma['id']}"); assert "Emma drill" in r.text and "the owner drill" not in r.text and "Emma's practice plan" in r.text
r = c.get("/plan"); assert "the owner drill" in r.text and "Emma drill" not in r.text
ics = c.get(f"/plan.ics?player={emma['id']}").text; assert "Emma drill" in ics and "the owner drill" not in ics
pid_e = db.one("SELECT id FROM plan_items WHERE drill = 'Emma drill' LIMIT 1")["id"]
assert c.post(f"/plan/{pid_e}/done", follow_redirects=False).headers["location"].startswith(f"/plan?player={emma['id']}#d")
print("per-player progress / plan: ok")

# ---------------------------------------------------------------- 6. pages show who is playing
r = c.get("/"); assert '<span class="who">Emma</span>' in r.text, "player name on the match cards"
r = c.get(f"/?player={emma['id']}"); assert "Emma league match" in r.text and "the owner league match" not in r.text
r = c.get(f"/matches/{m_e['id']}"); assert "Player: Emma" in r.text and "Change player" in r.text
r = c.get(f"/matches/{m_e['id']}/report"); assert r.status_code == 200 and "Player: Emma" in r.text
assert "<h1>Emma</h1>" in c.get(f"/matches/{m_e['id']}/print").text, "the PDF cover is named after the match's player"
pr = c.get(f"/matches/{base['id']}/print").text                  # the owner's PDF: every judged stroke, with links
assert "Stroke by stroke" in pr and "/view?t=" in pr and "opt-log" in pr
assert f"/matches/{base['id']}/interactive" in pr, "the PDF page links to the interactive version"
assert players.still_label(pe) == "Emma" and players.still_label(me) == "you"
assert players.still_label({"is_self": 0, "name": "Zoë-Anne Maximiliana"}) == "Zoe-Anne"
assert players.personalise("About 50% of your strokes; you are in view 80% of the time.", pe) == \
    "About 50% of Emma's strokes; Emma is in view 80% of the time."
assert players.personalise("your strokes", me) == "your strokes"
# moving a match to another player moves its snapshot and plan sessions too
assert c.post(f"/matches/{m_d['id']}/player", data={"player_id": str(theirs["id"])}).status_code == 400
c.post(f"/matches/{m_d['id']}/player", data={"player_id": str(emma["id"])})
assert db.one("SELECT player_id FROM snapshots WHERE match_id = ?", m_d["id"])["player_id"] == emma["id"]
assert {r_["player_id"] for r_ in db.all_("SELECT player_id FROM plan_items WHERE match_id = ?", m_d["id"])} == {emma["id"]}
print("pages: ok")

# ---------------------------------------------------------------- 7. delete a player only without matches
r = c.post(f"/players/{emma['id']}/delete", follow_redirects=False)
assert r.status_code == 303 and r.headers["location"].endswith("#delete")
assert db.one("SELECT 1 AS x FROM players WHERE id = ?", emma["id"]), "a player with matches is kept"
assert "has 2 matches" in c.get(f"/players/{emma['id']}").text
assert c.post(f"/players/{me['id']}/delete", follow_redirects=False).status_code == 303
assert db.one("SELECT 1 AS x FROM players WHERE id = ?", me["id"]), "the user's own player is never deleted"
for mm in (m_e, m_d):
    housekeeping.delete_match(mm["id"])
r = c.post(f"/players/{emma['id']}/delete", follow_redirects=False)
assert r.headers["location"].startswith("/players"), r.headers["location"]
assert not db.one("SELECT 1 AS x FROM players WHERE id = ?", emma["id"])
assert not db.all_("SELECT 1 AS x FROM focus_items WHERE player_id = ?", emma["id"])
assert Path(base["video_path"]).exists(), "other matches untouched"
db.run("DELETE FROM focus_items WHERE user_id = ?", uid); db.run("DELETE FROM plan_items WHERE user_id = ?", uid)
print("players test passed")
