"""Ball / table / racket integration (app/vision.py, app/routes_vision.py): the new worker steps never block (failed
= 'skipped', quiet re-runs keep the match status), step order incl. the opponent, swappable ball detector, strokes page
fields with confidence, classify_code push vs drive, viewer overlay mapping, rallies from the ball (suggestion ->
confirm), serve and receive, opponent marking + report section + scouting notes, AI hints (only confident player
measurements; opponent only as counts), training contact height, upload ball colour, access control.

python tests/test_vision_app.py <scratch_dir>      (fresh scratch folder; synthetic run folders, no video)
"""
import json, os, sys, time
from pathlib import Path

scratch = Path(sys.argv[1])
os.environ["TT_DATA"] = str(scratch / "data"); os.environ["TT_SESSION_SECRET"] = "test"
os.environ.update(TT_TESTING="1", TT_ALLOWED_HOSTS="testserver,mypc.tailnet.ts.net", TT_KEY_FILE=str(scratch / "secret.key"))
WEB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WEB))
from fastapi.testclient import TestClient
from app import analyze, db, main, matchinfo, players, report, training, vision, worker
from tt_fixtures import W, client_as, make_match, stroke, user

c = TestClient(main.app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 50000)); c.post("/login/dev")
uid = db.one("SELECT id FROM users WHERE email = 'admin@localhost'")["id"]
me = players.ensure_self(uid)
other = client_as(user("other@example.com"))
coach_id = user("coach@example.com", "coach")
coach = client_as(coach_id)
now = time.time()


def run_of(m):
    return Path(m["run_dir"])


def bf(t, share=None, hconf=0.0, cm=None, method="ankles = floor, table 76 cm; share: ankles to top of head",
       out=None, oconf=0.56, contact=True):
    return {"t": t, "contact": {"t": t, "x": 200.0, "y": 150.0, "conf": 0.8, "how": "event"} if contact else None,
            "contact_height": {"cm_above_table": cm, "share_of_height": share, "method": method, "conf": hconf}
            if contact else None, "incoming": None,
            "outgoing": {"vertical": out, "conf": oconf, "dir_deg": 10, "n": 3} if out else None,
            "net_clearance": None, "landing": {"opponent_half": "unknown", "bounce": None, "conf": 0.0}, "scale": None}


def rk(t, path, conf):
    return {"t": t, "contact_t": t, "racket": None, "path": path, "conf": conf, "evidence": {}}


def drain(mid, limit=20):
    """Run this match's queued jobs with the real worker code (subprocesses), in order."""
    done = []
    for _ in range(limit):
        j = worker.claim_job("test:1")
        if not j:
            break
        assert j["match_id"] == mid, f"unexpected job of match {j['match_id']}"
        worker.run_job(j)
        done.append((j["step"], db.one("SELECT status FROM jobs WHERE id = ?", j["id"])["status"]))
    return done


# ---------------------------------------------------------------- 1. worker: extra steps never block
m1 = make_match(uid, "Vision rerun", now - 9000, [stroke(10.0, "BH", "drive", faults=["BHD-03"]),
                                                   stroke(12.0, "BH", "drive", faults=["BHD-03"]),
                                                   stroke(14.0, "FH", "topspin (drive or loop)")],
                player_id=me["id"], top=[("BHD-03", "Elbow")])
nf0 = db.one("SELECT COUNT(*) AS n FROM notifications WHERE kind = 'failed'")["n"]
r = c.post(f"/matches/{m1['id']}/vision/rerun")
assert r.status_code == 200 and "Ball tracking: needs the measurements first" not in r.text, r.text[-500:]
jobs = db.all_("SELECT step, quiet FROM jobs WHERE match_id = ? ORDER BY id", m1["id"])
assert [j["step"] for j in jobs] == vision.RERUN and all(j["quiet"] for j in jobs), jobs
assert "Ball tracking: wait" in c.post(f"/matches/{m1['id']}/vision/rerun").text, "no second run while one is queued"
res = dict(drain(m1["id"]))
print("re-run results:", res)
# no detect_meta.json / video in this synthetic run: the video steps can't run and are skipped, the rest carry on
assert res["table"] == "skipped" and res["ball"] == "skipped" and res["racket"] == "skipped", res
assert res["ball_features"] == "done" and res["classify"] == "done" and res["rallies_auto"] == "done" and res["serves"] == "done", res
m1 = db.one("SELECT * FROM matches WHERE id = ?", m1["id"])
assert m1["status"] == "reported", "a quiet re-run leaves a finished match's status alone"
assert db.one("SELECT COUNT(*) AS n FROM notifications WHERE kind = 'failed'")["n"] == nf0, "no 'step failed' notification"
assert db.one("SELECT log FROM jobs WHERE match_id = ? AND step = 'table'", m1["id"])["log"], "the log of a skipped step is kept"
page = c.get(f"/matches/{m1['id']}").text
assert "Ball, table and racket" in page and "didn&#39;t work for this video" in page and "ball contact not detected" in page, page[:200]
assert "Run ball tracking again" in page and 'id="ballc"' in page
assert c.get(f"/api/matches/{m1['id']}/status").json()["jobs"], "status API lists the steps"
st = {j["step"]: j for j in c.get(f"/api/matches/{m1['id']}/status").json()["jobs"]}
assert st["ball_features"]["detail"] == "ball contact not detected" and st["table"]["status"] == "skipped", st
assert "not needed for the rest" in st["table"]["state"]

# a later step (the AI) is runnable behind a skipped one; a failed NON-optional step still blocks
jid = db.run("INSERT INTO jobs (match_id, step, created, updated) VALUES (?, 'ai', ?, ?)", m1["id"], now, now)
j = worker.claim_job("test:1"); assert j and j["id"] == jid, "the AI step is not blocked by skipped steps"
db.run("UPDATE jobs SET status = 'done' WHERE id = ?", jid)
m_bad = make_match(uid, "No strokes", now - 8900, [stroke(10.0)], player_id=me["id"], status="processing")
(run_of(m_bad) / "strokes.json").unlink()
for s in ("classify", "frames"):
    db.run("INSERT INTO jobs (match_id, step, created, updated) VALUES (?, ?, ?, ?)", m_bad["id"], s, now, now)
assert dict(drain(m_bad["id"])) == {"classify": "failed"}
assert db.one("SELECT status FROM matches WHERE id = ?", m_bad["id"])["status"] == "failed: classify"
assert db.one("SELECT status FROM jobs WHERE match_id = ? AND step = 'frames'", m_bad["id"])["status"] == "blocked"
db.run("DELETE FROM jobs WHERE match_id = ?", m_bad["id"])

# a failing extra step in the first run: skipped, the next step runs, the match does not fail
m2 = make_match(uid, "First run", now - 8800, [stroke(10.0)], player_id=me["id"], status="processing")
for s in ("table", "ball_features", "summary"):
    db.run("INSERT INTO jobs (match_id, step, created, updated) VALUES (?, ?, ?, ?)", m2["id"], s, now, now)
res = dict(drain(m2["id"], limit=2))
assert res == {"table": "skipped", "ball_features": "done"}, res
assert not db.one("SELECT status FROM matches WHERE id = ?", m2["id"])["status"].startswith("failed")
db.run("DELETE FROM jobs WHERE match_id = ?", m2["id"])

# commands: ball colour, windows for long videos, the swappable detector, the opponent's steps
W(run_of(m1) / "detect_meta.json", {"video": "v.mp4", "W": 1920, "H": 1080, "fps": 30, "duration": 600})
db.run("UPDATE matches SET ball_colour = 'white', opp_tracks = '[5]', player_tracks = '[1]' WHERE id = ?", m1["id"])
mm = db.one("SELECT * FROM matches WHERE id = ?", m1["id"])
cmd = worker.cmd_for("ball", mm, {"handedness": "left"})
assert cmd[2:] == [mm["run_dir"], "--windows", "strokes", "--ball", "white", "--hand", "left"], cmd
os.environ["TT_BALL_CMD"] = '{python} "{pipeline}\\my_detector.py" {run} --colour {colour}'
cmd = worker.cmd_for("ball", mm, {})
assert cmd[0] == sys.executable and cmd[1].endswith("my_detector.py") and cmd[2:] == [mm["run_dir"], "--colour", "white"], cmd
del os.environ["TT_BALL_CMD"]
cmd = worker.cmd_for("opp_follow", mm, {})
assert "--suffix" in cmd and cmd[cmd.index("--tracks") + 1] == "5" and cmd[cmd.index("--exclude") + 1] == "1", cmd
matchinfo.save_info(mm["id"], "Zed", ["left-handed"], [], "")
cmd = worker.cmd_for("opp_strokes", mm, {"handedness": "right"})
assert cmd[cmd.index("--hand") + 1] == "left" and cmd[-2:] == ["--suffix", "_opp"], "opponent's hand from the style tags"
assert worker.cmd_for("ball_features", mm, {"height_cm": 152})[-2:] == ["--player-height-cm", "152"]
matchinfo.save_info(mm["id"], "", [], [], "")
db.run("UPDATE matches SET opp_tracks = NULL WHERE id = ?", m1["id"])
print("worker: ok")

# ---------------------------------------------------------------- 2. classify_code: push vs drive from racket + height
sys.path.insert(0, str(WEB / "pipeline"))
import classify_code as cc_mod
bh = {"t": 1.0, "peak_speed": 2.0, "hand_travel": 0.3, "hand_rise": 0.05,
      "hand_fwd": {"backswing": 0.1, "contact": 0.3, "finish": 0.3}, "measures": {"contact": {"wrist_h": 0.5}}}
assert cc_mod.classify(bh)[1] == "push", "pose alone: slow flat backhand = push"
assert cc_mod.classify(bh, ("through", 0.55, 0.72, None, 0.63))[1:3] == ("drive", "medium"), "through at chest -> drive"
assert cc_mod.classify(bh, ("through", 0.40, 0.72, None, 0.63))[1] == "push", "low-confidence path: pose logic"
assert cc_mod.classify(bh, ("through", 0.55, 0.72, None, 0.35))[1] == "push", "low-confidence height: pose logic"
drv = dict(bh, peak_speed=4.0, hand_rise=0.3, measures={"contact": {"wrist_h": 0.2}})
assert cc_mod.classify(drv)[1] == "drive"
assert cc_mod.classify(drv, ("under", 0.6, 0.55, None, 0.6))[1] == "push", "under + below the chest -> push"
assert cc_mod.classify(drv, ("under", 0.6, 0.75, None, 0.6))[1] == "drive", "under but at chest height: pose logic"
fh = dict(bh, peak_speed=3.0, hand_rise=0.1, hand_fwd={"backswing": -0.2, "contact": 0.0, "finish": 0.1})
assert cc_mod.classify(fh)[1] == "topspin (drive or loop)"
assert cc_mod.classify(fh, ("under", 0.6, 0.5, None, 0.6))[1] == "push"
print("classify_code: ok")

# ---------------------------------------------------------------- 3. strokes page: contact height, racket path, ball after
ms = make_match(uid, "Strokes fields", now - 8000, [stroke(10.0, "BH", "drive"), stroke(12.0, "BH", "drive"),
                                                     stroke(14.0, "FH"), stroke(16.0, "FH")], player_id=me["id"])
R = run_of(ms)
W(R / "ball_features.json", {"version": 1, "hand": "right", "strokes": [
    bf(10.0, 0.72, 0.63, cm=97.0, out="rising"),                                    # ball-size scale: cm not shown
    bf(12.0, 0.55, 0.62, cm=21.4, method="table edge near the player; share: ankles to top of head"),   # cm shown
    bf(14.0, 0.80, 0.30), bf(16.0, contact=False)]})
W(R / "racket.json", {"version": 1, "hand": "right", "strokes": [rk(10.0, "through", 0.55), rk(12.0, "under", 0.72),
                                                                 rk(14.0, "over", 0.40), rk(16.0, "unknown", 0.0)]})
p = c.get(f"/matches/{ms['id']}/strokes").text
assert "Ball and racket" in p and "72% of height (chest)" in p and "97 cm" not in p, "cm only from the table itself"
assert "55% of height (waist), 21 cm above the table" in p and 'class="mc high">high<span class="mc-x"> confidence' in p
assert "through the ball" in p and 'class="mc medium"' in p and "over the ball" in p and 'class="mc low"' in p
assert "rising" in p and p.count('class="mc none"') >= 3, "missing values say 'not detected'"
v = vision.per_stroke(R)
assert v["16.00"]["height"] is None and v["16.00"]["path"]["level"] is None
m0 = make_match(uid, "No ball yet", now - 7900, [stroke(10.0)], player_id=me["id"])
p0 = c.get(f"/matches/{m0['id']}/strokes")
assert p0.status_code == 200 and "Ball tracking hasn't run" in p0.text
print("strokes page: ok")

# ---------------------------------------------------------------- 4. viewer overlay: same mapping as the skeleton
W(R / "detect_meta.json", {"video": "v.mp4", "W": 1920, "H": 1080, "fps": 30, "duration": 30})
with open(R / "dense.jsonl", "w", encoding="utf-8") as f:
    for i in range(60):
        t = 9.0 + i / 30
        f.write(json.dumps({"t": round(t, 3), "box": [100, 100, 300, 500], "conf": 0.9,
                            "kp": [[200.0 + i, 150.0, 0.9]] + [[150.0, 300.0, 0.9]] * 16}) + "\n")
with open(R / "ball.jsonl", "w", encoding="utf-8") as f:
    for i in range(60):
        t = round(9.0 + i / 30, 3)
        f.write(json.dumps({"t": t, "x": 200.0 + i if i % 2 == 0 else None, "y": 150.0 if i % 2 == 0 else None,
                            "r": 5.0 if i % 2 == 0 else None, "conf": 0.8 if i % 2 == 0 else 0.0}) + "\n")
W(R / "table.json", {"shots": [{"t0": 0, "t1": 30, "polygon": [[50, 400], [900, 400], [800, 300], [100, 300]],
                                "net": {"line": [[100, 350], [850, 350]], "from": "geometry"}, "conf": 0.8}], "main": 0})
pose = c.get(f"/matches/{ms['id']}/viewer/pose?t=10.0").json()
ball = c.get(f"/matches/{ms['id']}/viewer/ball?t=10.0").json()
assert ball["ran"] and ball["points"] and ball["table"]["polygon"] and ball["table"]["net"], ball
pf = {round(f["c"], 3): f["k"][0] for f in pose["frames"]}
bp = ball["points"][3]
assert abs(pf[round(bp["c"], 3)][0] - bp["x"]) < 0.11 and abs(pf[round(bp["c"], 3)][1] - bp["y"]) < 0.11, "same mapping as the skeleton"
assert ball["searched"] >= len(ball["points"]) and (ball["w"], ball["h"]) == (pose["w"], pose["h"])
vw = c.get(f"/matches/{ms['id']}/view?t=10.0").text
assert 'id="balls"' in vw and "Ball + table" in vw
assert "viewer/ball" in (WEB / "app" / "static" / "viewer.js").read_text(encoding="utf-8")
print("viewer overlay: ok")

# ---------------------------------------------------------------- 5. rallies from the ball: suggestion -> confirm
p = c.get(f"/matches/{ms['id']}/rallies").text
assert "Grouped from your strokes" in p and "Suggested" not in p, "fallback without rallies_auto.json"
W(R / "rallies_auto.json", {"version": 1, "gap_s": 1.5, "rallies": [
    {"t0": 9.2, "t1": 12.6, "hits": 4, "hit_list": [], "ball_points": 30, "last_hitter": "player", "outcome": "won",
     "conf": 0.45, "reason": "your ball bounced on the other half and was not returned"},
    {"t0": 13.5, "t1": 16.4, "hits": 2, "hit_list": [], "ball_points": 12, "last_hitter": "opponent",
     "outcome": "unknown", "conf": 0.1, "reason": "ball lost right after the opponent's hit"}]})
p = c.get(f"/matches/{ms['id']}/rallies").text
assert "Found from the ball" in p and "Suggested: <b class=\"won\">won</b>" in p and "your ball bounced" in p, p[p.find("<h1"):][:1500]
assert "No suggestion: ball lost right after" in p and "Won (suggested, not confirmed yet)" in p and 'data-t0="9.2"' in p
assert "last hit: opponent" in p and "low confidence" in p
ss = matchinfo.score_summary(ms)
assert ss["rallies_detected"] == 2 and ss["points_won"] == 0 and "ball tracking" in ss["caveat"], "a suggestion is never counted"
r = c.post(f"/matches/{ms['id']}/rally-auto", data={"t0": "9.2", "outcome": "won"}, headers={"x-requested-with": "fetch"})
assert r.json() == {"ok": True}
assert matchinfo.score_summary(ms)["points_won"] == 1
assert "you confirmed it" in c.get(f"/matches/{ms['id']}/rallies").text
c.post(f"/matches/{ms['id']}/rally-auto", data={"t0": "9.2", "outcome": "lost"})
row = db.one("SELECT * FROM rally_auto_outcomes WHERE match_id = ?", ms["id"])
assert row["outcome"] == "lost" and row["suggested"] == "won" and row["suggested_conf"] == "low", row
assert "you changed it" in c.get(f"/matches/{ms['id']}/rallies").text
assert matchinfo.score_summary(ms)["points_lost"] == 1
c.post(f"/matches/{ms['id']}/rally-auto", data={"t0": "13.5", "outcome": "won"})
c.post(f"/matches/{ms['id']}/rally-auto", data={"t0": "13.5", "outcome": "clear"})
assert matchinfo.score_summary(ms)["points_won"] == 0
assert c.post(f"/matches/{ms['id']}/rally-auto", data={"t0": "50", "outcome": "won"}).status_code == 404
assert c.post(f"/matches/{ms['id']}/rally-auto", data={"t0": "9.2", "outcome": "maybe"}).status_code == 400
assert "rally_auto_outcomes" in c.get("/admin/benchmark.json").json()
# ball rallies that were implausible (other tables' balls) and split from the player's strokes: said so honestly
keep = (R / "rallies_auto.json").read_text(encoding="utf-8")
W(R / "rallies_auto.json", {"version": 1, "gap_s": 1.5, "implausible": 1, "source": "strokes (ball rallies implausible)",
                            "rallies": [{"t0": 9.0, "t1": 13.0, "hits": 2, "hit_list": [], "ball_points": 40,
                                         "last_hitter": None, "outcome": "unknown", "conf": 0.0, "source": "strokes",
                                         "reason": "split from your strokes: the ball tracking ran several points together"}]})
p = c.get(f"/matches/{ms['id']}/rallies").text
assert "from your strokes · 2 strokes of yours" in p and "ball play from another table" in p, p[p.find("<h1"):][:1500]
assert "No suggestion: split from your strokes" in p
mp = c.get(f"/matches/{ms['id']}").text
assert 'id="rally-split"' in mp and "split into rallies from your strokes" in mp
assert "another table" in matchinfo.score_summary(ms)["caveat"]
assert vision.step_result("rallies_auto", R) == "1 rally, some split from your strokes"
(R / "rallies_auto.json").write_text(keep, encoding="utf-8")
assert 'id="rally-split"' not in c.get(f"/matches/{ms['id']}").text and "another table" not in matchinfo.score_summary(ms)["caveat"]
print("rallies: ok")

# ---------------------------------------------------------------- 6. serve and receive
p = c.get(f"/matches/{ms['id']}/report").text
assert 'id="serves"' in p and "Not detected." in p and "Ball tracking hasn" in p, "nothing run yet: said plainly"
W(R / "serves.json", {"version": 1, "rule_cm": 16, "serves": [
    {"rally_t0": 9.2, "t": 10.0, "server": "player", "conf": 0.65,
     "toss": {"height_cm": 11.2, "conf": 0.55, "near_free_hand": True, "vertical": True}, "legal_toss": {"ok": False, "rule_cm": 16, "conf": 0.5},
     "receive": {"t": 10.8, "by": "opponent"}},
    {"rally_t0": 13.5, "t": 13.6, "server": "opponent", "conf": 0.25, "toss": None, "legal_toss": None,
     "receive": {"t": 14.0, "by": "player"}}]})
W(R / "classes_opp.json", [{"t": 10.8, "side": "FH", "family": "topspin (drive or loop)", "conf": "medium", "needs_ai": False},
                           {"t": 13.6, "side": "BH", "family": "push", "conf": "low", "needs_ai": True},
                           {"t": 15.0, "side": "FH", "family": "block", "conf": "medium", "needs_ai": False},
                           {"t": 17.0, "side": "unclear", "family": "unclear", "conf": "low", "needs_ai": True}])
sr = vision.serve_receive(ms)
assert sr["n_you"] == 1 and sr["n_opp"] == 1 and sr["tosses"] == 1 and sr["short_tosses"] == 1, sr
assert sr["receives"][0]["type"] == "FH topspin (drive or loop)" and sr["receives"][0]["clip_t"] == 14.0, sr["receives"]
p = c.get(f"/matches/{ms['id']}/report").text
assert "11 cm" in p and "under 16 cm" in p
assert "opponent: FH topspin (drive or loop)" in p and "Your receives:</b> FH topspin (drive or loop) ×1" in p
assert 'data-v="v-serves"' in p and 'id="v-serves"' in p
mp = c.get(f"/matches/{ms['id']}").text
assert "2 serves detected: 1 by you, 1 by the opponent; toss height measured on 1" in mp, mp[mp.find("Serve and receive"):][:400]
W(R / "serves.json", {"version": 1, "rule_cm": 16, "serves": [
    {"rally_t0": 9.2, "t": 10.0, "server": "player", "conf": 0.25, "toss": None, "legal_toss": None, "receive": None}]})
assert "ball was not tracked near the toss" in c.get(f"/matches/{ms['id']}/report").text
W(R / "serves.json", {"version": 1, "rule_cm": 16, "serves": []})
W(R / "ball_tracks.json", {"frames": 200, "frames_with_ball": 38, "tracks": []})
os.rename(R / "rallies_auto.json", R / "rallies_auto.bak")
W(R / "rallies_auto.json", {"rallies": []})
assert "o rallies were found; the ball was tracked in only 19% of the frames searched" in \
    c.get(f"/matches/{ms['id']}/report").text
os.replace(R / "rallies_auto.bak", R / "rallies_auto.json")
W(R / "serves.json", {"version": 1, "rule_cm": 16, "serves": [
    {"rally_t0": 9.2, "t": 10.0, "server": "player", "conf": 0.65,
     "toss": {"height_cm": 11.2, "conf": 0.55}, "legal_toss": {"ok": False, "rule_cm": 16, "conf": 0.5},
     "receive": {"t": 10.8, "by": "opponent"}},
    {"rally_t0": 13.5, "t": 13.6, "server": "opponent", "conf": 0.25, "toss": None, "legal_toss": None,
     "receive": {"t": 14.0, "by": "player"}}]})
print("serve and receive: ok")

# ---------------------------------------------------------------- 7. opponent: marking, report section, scouting notes
mg = make_match(uid, "Pick me", now - 7000, [stroke(10.0)], player_id=me["id"], status="awaiting_selection")
db.run("UPDATE matches SET player_tracks = NULL WHERE id = ?", mg["id"])
gal = [{"n": i, "tid": i, "frames": 20, "first": 0.0, "last": 20.0} for i in (1, 2, 3, 4)]
W(run_of(mg) / "gallery.json", gal)
p = c.get(f"/matches/{mg['id']}").text
# one radio group per person (exactly one of me / not me / opponent / not sure); no gallery.jpg here -> no pictures
assert 'name="t2" value="opp"' in p and 'name="t2" value="me"' in p and 'name="t2" value="notme"' in p, p
assert 'name="t2" value="" checked' in p and 'type="checkbox"' not in p[p.find("Which one is"):p.find("Continue")]
assert "/pick/gallery/" not in p and c.get(f"/matches/{mg['id']}/pick/gallery/1.jpg").status_code == 404
from app import picks
assert picks.merge([], [], [], {1: "me", 2: "opp", 3: "notme"}) == ([1], [3], [2])
assert picks.merge([1], [1, 5], [1, 2], {5: "me", 6: "x"}) == ([1, 5], [], [2]), "'me' wins over 'not me' and opponent"
assert c.post(f"/matches/{mg['id']}/select", data={"t1": "notme", "t2": ""}).status_code == 400, "no 'me' chosen"
# the per-person radios (the page) and the old list fields (older clients) together; 'me' wins any overlap
r = c.post(f"/matches/{mg['id']}/select", data={"t1": "me", "t4": "notme", "t2": "opp", "t3": "opp", "notme": ["1"],
                                                "t9x": "me", "t5": "bogus"})
assert r.status_code == 200, r.status_code
mg = db.one("SELECT * FROM matches WHERE id = ?", mg["id"])
assert json.loads(mg["opp_tracks"]) == [2, 3] and json.loads(mg["excluded_tracks"]) == [2, 3, 4] and json.loads(mg["player_tracks"]) == [1], mg
db.run("UPDATE matches SET status = 'awaiting_selection', player_tracks = NULL, excluded_tracks = NULL, opp_tracks = NULL "
       "WHERE id = ?", mg["id"])
db.run("DELETE FROM jobs WHERE match_id = ?", mg["id"])
r = c.post(f"/matches/{mg['id']}/select", data={"me": ["1"], "notme": ["4"], "opp": ["2", "3", "1"]})
mg = db.one("SELECT * FROM matches WHERE id = ?", mg["id"])
assert json.loads(mg["opp_tracks"]) == [2, 3] and json.loads(mg["excluded_tracks"]) == [2, 3, 4] and json.loads(mg["player_tracks"]) == [1], mg
db.run("UPDATE matches SET status = 'awaiting_confirm' WHERE id = ?", mg["id"]); W(run_of(mg) / "similar.json", [{"n": 1, "tid": 7, "first": 0, "last": 5}])
p = c.get(f"/matches/{mg['id']}").text
assert 'name="t7" value="opp"' in p, "confirm grid has the opponent choice too"
# per-person pictures cut from the composite: a cand.jpg with two look-alikes (start / middle / end strips)
import cv2, numpy as np
W(run_of(mg) / "similar.json", [{"n": 1, "tid": 7, "first": 0, "last": 5}, {"n": 2, "tid": 8, "first": 1, "last": 6}])
comp = np.zeros((204, 600, 3), np.uint8)
for x0 in (0, 300):
    for k in range(3):
        comp[28:198, x0 + k * 83:x0 + k * 83 + 80] = 160
cv2.imwrite(str(run_of(mg) / "cand.jpg"), comp)
p = c.get(f"/matches/{mg['id']}").text
assert "/pick/cand/1.jpg" in p and "/pick/cand/2.jpg" in p and "file/cand.jpg" not in p, "a picture per person"
im = cv2.imdecode(np.frombuffer(c.get(f"/matches/{mg['id']}/pick/cand/2.jpg").content, np.uint8), cv2.IMREAD_COLOR)
assert im.shape[:2] == (198, 246), im.shape
assert c.get(f"/matches/{mg['id']}/pick/cand/3.jpg").status_code == 404
assert other.get(f"/matches/{mg['id']}/pick/cand/1.jpg").status_code == 404, "owner only"
W(run_of(mg) / "similar.json", [{"n": 1, "tid": 7, "first": 0, "last": 5, "tile": [0, 0, 100, 198]}])   # recorded rect
assert c.get(f"/matches/{mg['id']}/pick/cand/1.jpg").status_code == 200
W(run_of(mg) / "similar.json", [{"n": 1, "tid": 7, "first": 0, "last": 5}])
(run_of(mg) / "cand.jpg").unlink()
db.run("DELETE FROM jobs WHERE match_id = ?", mg["id"])
c.post(f"/matches/{mg['id']}/confirm", data={"opp": ["7"]})
steps = [j["step"] for j in db.all_("SELECT step FROM jobs WHERE match_id = ? ORDER BY id", mg["id"])]
assert steps == main.steps_after_confirm(True), steps
assert steps.index("racket") < steps.index("classify") < steps.index("opp_follow") < steps.index("rallies_auto") < steps.index("summary"), steps
assert json.loads(db.one("SELECT opp_tracks FROM matches WHERE id = ?", mg["id"])["opp_tracks"]) == [2, 3, 7]
db.run("DELETE FROM jobs WHERE match_id = ?", mg["id"])
# without an opponent no opponent steps are queued
mn = make_match(uid, "No opp", now - 6900, [stroke(10.0)], player_id=me["id"], status="awaiting_confirm")
c.post(f"/matches/{mn['id']}/confirm", data={})
assert [j["step"] for j in db.all_("SELECT step FROM jobs WHERE match_id = ? ORDER BY id", mn["id"])] == main.STEPS_AFTER_CONFIRM
db.run("DELETE FROM jobs WHERE match_id = ?", mn["id"])

# marking the opponent on a finished match (the match page card)
W(R / "gallery.json", gal)
p = c.get(f"/matches/{ms['id']}").text
assert 'id="opponent"' in p and 'name="opp" value="2"' in p and 'name="opp" value="1"' not in p, "own pictures not offered"
assert c.post(f"/matches/{ms['id']}/opponent", data={"opp": ["99"]}).status_code == 400
os.rename(R / "classes_opp.json", R / "classes_opp.keep")
r = c.post(f"/matches/{ms['id']}/opponent", data={"opp": ["2", "1"]})
assert r.status_code == 200
msx = db.one("SELECT * FROM matches WHERE id = ?", ms["id"])
assert json.loads(msx["opp_tracks"]) == [2]
oj = db.all_("SELECT step, quiet FROM jobs WHERE match_id = ? ORDER BY id", ms["id"])
assert [j["step"] for j in oj] == vision.OPP_STEPS and all(j["quiet"] for j in oj), oj
assert "opponent&#39;s strokes haven&#39;t been measured yet" in c.get(f"/matches/{ms['id']}").text
db.run("DELETE FROM jobs WHERE match_id = ?", ms["id"])
os.rename(R / "classes_opp.keep", R / "classes_opp.json")
op = vision.opponent(msx)
assert op["n"] == 4 and op["fh"] == 2 and op["bh"] == 1 and op["fh_share"] == 67 and op["serve"]["n"] == 1, op
matchinfo.save_info(ms["id"], "Zed Opponent", [], [[11, 8]], "")
p = c.get(f"/matches/{ms['id']}/report").text
assert "Opponent: Zed Opponent" in p and "Strokes by type" in p and "67%" in p and "FH block" in p
assert "Typical serve:</b> BH push ×1" in p and "Scouting notes" in p
r = c.post(f"/matches/{ms['id']}/scouting", data={"text": "Loops every long serve; weak on short backhand."})
assert r.status_code == 200 and "Loops every long serve" in r.text
assert c.post(f"/matches/{ms['id']}/scouting", data={"text": "x" * 2001}).status_code == 400
later = make_match(uid, "Rematch", now - 100, [stroke(10.0)], player_id=me["id"])
matchinfo.save_info(later["id"], "  zed   OPPONENT ", [], [], "")
p = c.get(f"/matches/{later['id']}/report").text
assert "Earlier notes on" in p and "Loops every long serve" in p and "No opponent marked" in p
other_name = make_match(uid, "Another", now - 50, [stroke(10.0)], player_id=me["id"])
matchinfo.save_info(other_name["id"], "Someone else", [], [], "")
assert "Loops every long serve" not in c.get(f"/matches/{other_name['id']}/report").text
earlier = make_match(uid, "Before", now - 99999, [stroke(10.0)], player_id=me["id"])
matchinfo.save_info(earlier["id"], "Zed Opponent", [], [], "")
assert "Loops every long serve" not in c.get(f"/matches/{earlier['id']}/report").text, "only on LATER matches"
print("opponent + scouting notes: ok")

# ---------------------------------------------------------------- 8. AI hints: confident player measurements only
import cv2, numpy as np
(R / "frames").mkdir(exist_ok=True)
ji = []
for t in (10.0, 12.0, 14.0, 16.0):
    sheet = R / "frames" / f"s_{t:.2f}.jpg"
    cv2.imwrite(str(sheet), np.zeros((8, 8, 3), np.uint8))
    ji.append({"t": t, "sheet": str(sheet), "peak_speed": 3.0, "measures": {"contact": {"elbow_deg": 120}}, "ready": {}})
W(R / "judge_input.json", ji)
sent = []


def fake(uid_, step, instructions, parts, log=None, **kw):
    sent.append((step, instructions, [p.get("text", "") for p in parts if p["type"] == "input_text"]))
    if step == "report":
        return json.dumps({"summary": "s", "top_issues": [], "strengths": [], "other_findings": [], "practice_plan": [],
                           "limitations": [], "tactics": "t"})
    return "[]"


# this test checks what reaches the AI from hand-written rally/serve files; the real step would rebuild them from the
# (synthetic) pose and ball data after the AI check (tested in test_analyze.py and by eval/replay.py)
analyze.REFRESH_STEPS = ()
analyze.run(ms["id"], complete=fake)
texts = [t for s, _, ts in sent if s in ("classify", "judge") for t in ts]
t10 = next(t for t in texts if t.startswith("t=10.0"))
t12 = next(t for t in texts if t.startswith("t=12.0"))
assert "measured from the video by classical computer vision, may be wrong" in t10 and "72% of the player's body height (chest level)" in t10, t10
assert "racket path through the ball (medium confidence)" in t10 and "cm above the table" not in t10
assert "about 21 cm above the table top" in t12 and "racket path under the ball (high confidence)" in t12, t12
t14 = next(t for t in texts if t.startswith("t=14.0"))
assert "measured from the video" not in t14, "low confidence values are not sent"
assert not any("opponent" in t.lower() or "zed" in t.lower() for t in texts), "nothing about the opponent in the AI step"
sent.clear()
report.run(ms["id"], complete=fake)
(_, instr, ts), = [x for x in sent if x[0] == "report"]
agg = json.loads(ts[0])
bh_ = agg["ball_hints"]
assert bh_["confidence"] == "low" and bh_["serves_detected"] == {"by_player": 1, "by_opponent": 1, "tosses_measured": 1,
                                                                 "tosses_under_16_cm": 1}, bh_
assert bh_["opponent_stroke_counts"]["FH block"] == 1 and bh_["opponent_forehand_share_pct"] == 67
assert "Zed" not in ts[0] and "Loops every long serve" not in ts[0], "no opponent name or scouting notes to the AI"
assert "classes_opp" not in ts[0] and "10.8" not in json.dumps(bh_), "counts only, no opponent stroke times"
assert '"ball_hints"' in instr
print("AI hints: ok")

# ---------------------------------------------------------------- 9. training: contact height when measured
reps = [stroke(20 + 2 * i, "FH", "topspin (drive or loop)") for i in range(6)]
tr = make_match(uid, "FH drill", now - 3000, reps, kind="training", drill="fh_topspin", player_id=me["id"])
s0 = training.session(tr)
assert "contact" not in [x["key"] for x in s0["measures"]] and s0["ball_reps"] == 0
W(run_of(tr) / "ball_features.json", {"strokes": [bf(20 + 2 * i, 0.6 + 0.01 * i, 0.6) for i in range(5)] + [bf(30.0, 0.9, 0.2)]})
s1 = training.session(tr)
cm = next(x for x in s1["measures"] if x["key"] == "contact")
assert s1["ball_reps"] == 5 and cm["n"] == 5 and cm["median_txt"] == "62%", cm
p = c.get(f"/matches/{tr['id']}/training").text
assert "Contact height (ball tracking)" in p and "5/6" in p
print("training: ok")

# ---------------------------------------------------------------- 10. ball colour on upload and on the match page
def upload(name, **form):
    s = c.post("/api/uploads", data={"filename": name, "size": 10}).json()
    assert c.put(f"/api/uploads/{s['id']}?offset=0", content=b"0123456789").status_code == 200
    return c.post(f"/api/uploads/{s['id']}/complete", data={"title": "", "dry_run": 0, "player_id": str(me["id"]), **form})


home = c.get("/").text
assert 'id="ball"' in home and 'data-ball="auto"' in home
assert "ball:" in (WEB / "app" / "static" / "upload.js").read_text(encoding="utf-8")
u1 = upload("IMG_1.MOV", ball="white").json()["match"]
assert db.one("SELECT ball_colour FROM matches WHERE id = ?", u1)["ball_colour"] == "white"
assert db.one("SELECT ball_colour FROM players WHERE id = ?", me["id"])["ball_colour"] == "white"
assert 'data-ball="white"' in c.get("/").text, "the player's last choice is the default"
u2 = upload("IMG_2.MOV").json()["match"]
assert db.one("SELECT ball_colour FROM matches WHERE id = ?", u2)["ball_colour"] == "white"
u3 = upload("IMG_3.MOV", ball="purple").json()["match"]
assert db.one("SELECT ball_colour FROM matches WHERE id = ?", u3)["ball_colour"] == "white"
db.run("DELETE FROM jobs WHERE match_id IN (?, ?, ?)", u1, u2, u3)
assert c.post(f"/matches/{ms['id']}/ball", data={"ball": "orange"}).status_code == 200
assert db.one("SELECT ball_colour FROM matches WHERE id = ?", ms["id"])["ball_colour"] == "orange"
assert db.one("SELECT ball_colour FROM players WHERE id = ?", me["id"])["ball_colour"] == "orange"
assert c.post(f"/matches/{ms['id']}/ball", data={"ball": "green"}).status_code == 400
print("ball colour: ok")

# ---------------------------------------------------------------- 11. access control
mid = ms["id"]
for url, data in ((f"/matches/{mid}/ball", {"ball": "white"}), (f"/matches/{mid}/vision/rerun", {}),
                  (f"/matches/{mid}/opponent", {"opp": ["2"]}), (f"/matches/{mid}/rally-auto", {"t0": "9.2", "outcome": "won"}),
                  (f"/matches/{mid}/scouting", {"text": "x"})):
    assert other.post(url, data=data).status_code == 404, url
    assert coach.post(url, data=data).status_code == 404, url
    anon = TestClient(main.app, base_url="http://127.0.0.1:8765")
    r = anon.post(url, data=data, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/login", url
    assert c.post(url, data=data, headers={"origin": "https://evil.example"}).status_code == 403, url
assert other.get(f"/matches/{mid}/viewer/ball?t=10.0").status_code == 404
assert other.get(f"/matches/{mid}/rallies").status_code == 404
db.run("INSERT INTO shares (match_id, coach_id, created, blur) VALUES (?, ?, ?, 0)", mid, coach_id, now)
rep = json.loads((R / "report.json").read_text(encoding="utf-8"))
rep["top_issues"] = [{"rule": "BHD-03", "title": "Elbow", "times": [10.0], "confidence": "medium", "status": "finding"}]
W(R / "report.json", rep)
assert coach.get(f"/matches/{mid}/viewer/ball?t=10.0").status_code == 200, "coach: cited stroke"
assert coach.get(f"/matches/{mid}/viewer/ball?t=12.0").status_code == 404, "coach: only cited strokes"
cr = coach.get(f"/matches/{mid}/report")
assert "Loops every long serve" not in cr.text and "Scouting notes" not in cr.text, "scouting notes stay with the player"
assert db.one("SELECT text FROM scouting_notes WHERE match_id = ?", mid)["text"].startswith("Loops")
print("access control: ok")

# ---------------------------------------------------------------- 12. delete match removes the new rows
from app import housekeeping
housekeeping.delete_match(mid)
assert not db.one("SELECT 1 AS x FROM rally_auto_outcomes WHERE match_id = ?", mid)
assert not db.one("SELECT 1 AS x FROM scouting_notes WHERE match_id = ?", mid)
print("vision app test passed")
