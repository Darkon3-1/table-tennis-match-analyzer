"""Training sessions: upload as a training session with a drill focus, the training report (reps, others, consistency,
first-vs-last third with the minimum-sample rule, best and worst reps), no score/tactics, the report and match pages,
home card tag, progress toggle (training never mixed in silently), focus check never across kinds, access control.

python tests/test_training.py <scratch_dir>      (fresh scratch folder; builds its own synthetic matches)
"""
import json, os, sys, time
from pathlib import Path

scratch = Path(sys.argv[1])
os.environ["TT_DATA"] = str(scratch / "data"); os.environ["TT_SESSION_SECRET"] = "test"
os.environ.update(TT_TESTING="1", TT_ALLOWED_HOSTS="testserver,mypc.tailnet.ts.net", TT_KEY_FILE=str(scratch / "secret.key"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastapi.testclient import TestClient
from app import db, main, players, progress, report, training
from tt_fixtures import client_as, make_match, stroke, user

c = TestClient(main.app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 50000)); c.post("/login/dev")
uid = db.one("SELECT id FROM users WHERE email = 'admin@localhost'")["id"]
me = players.ensure_self(uid)
other = client_as(user("other@example.com"))

# ---------------------------------------------------------------- 1. upload as a training session
def upload(name, **form):
    s = c.post("/api/uploads", data={"filename": name, "size": 10}).json()
    assert c.put(f"/api/uploads/{s['id']}?offset=0", content=b"0123456789").status_code == 200
    return c.post(f"/api/uploads/{s['id']}/complete", data={"title": "", "dry_run": 0, "player_id": str(me["id"]), **form})

r = upload("IMG_0001.MOV", kind="training", drill="fh_topspin"); assert r.status_code == 200, r.text
up = db.one("SELECT * FROM matches WHERE id = ?", r.json()["match"])
assert (up["kind"], up["drill"]) == ("training", "fh_topspin") and up["title"].startswith("Training on"), up
assert upload("IMG_0002.MOV", kind="training", drill="juggling").status_code == 400, "unknown drill refused"
assert upload("IMG_0003.MOV", kind="tournament").status_code == 400, "unknown kind refused"
r = upload("IMG_0004.MOV"); m0 = db.one("SELECT * FROM matches WHERE id = ?", r.json()["match"])
assert (m0["kind"], m0["drill"], m0["title"][:8]) == ("match", None, "Match on"), "a plain upload is a match"
home = c.get("/").text
assert 'name="kind" value="training"' in home and 'id="drill"' in home and "Forehand topspin (drive or loop)" in home
assert "kind:" in Path(main.APP_DIR / "static" / "upload.js").read_text(), "upload.js sends the kind"
print("upload: ok")

# ---------------------------------------------------------------- 2. the training report
now = time.time()
reps = []
for i in range(15):              # 15 forehand topspins: knee bend grows, elbow steadies, faults vanish after the first third
    early, late = i < 5, i >= 10
    reps.append(stroke(10 + 2 * i, knee=[10, 12, 9, 11, 10][i] if early else (25 + (i % 2)) if late else 18,
                       elbow=[100, 140, 120, 160, 110][i] if early else 120 + (i % 3) if late else 125,
                       rise=0.30, finish=None if early else 0.1,
                       faults=["FHD-19"] + (["FHD-09"] if i == 1 else []) if early else [],
                       good=["FHD-G1", "FHD-G7"] if i in (11, 13) else (["FHD-G1"] if late else [])))
others = [stroke(11 + 4 * k, side="BH", family="push", judged=False) for k in range(3)]
tr = make_match(uid, "FH drill", now - 3600, sorted(reps + others, key=lambda s: s["t"]), kind="training", drill="fh_topspin",
                player_id=me["id"], top=[("FHD-19", "Upright or rising")])
s = training.session(tr)
assert s["n"] == 15 and s["n_others"] == 3 and s["others"][0]["group"] == "BH push", s["others"]
assert s["enough"] and s["per_third"] == 5
M = {x["key"]: x for x in s["measures"]}
assert M["knee"]["cmp"]["verdict"] == "improved" and "more knee bend by the end (better)" in M["knee"]["cmp"]["level"], M["knee"]["cmp"]
assert M["elbow"]["cmp"]["spread"] == "steadier" and M["elbow"]["cmp"]["verdict"] == "improved", M["elbow"]["cmp"]
assert M["rise"]["cmp"]["verdict"] == "unchanged" and M["rise"]["spread"] == "very consistent"
assert not M["finish"]["cmp"]["ok"] and "needs 4" in M["finish"]["cmp"]["text"], "finish not measured in the first third"
assert s["ai_thirds"]["ok"] and s["ai_thirds"]["first"] == (5, 5) and s["ai_thirds"]["last"] == (0, 5) and s["ai_thirds"]["verdict"] == "improved"
assert s["basis"] == "ai" and all(not r["faults"] for r in s["best"]) and {r["t"] for r in s["best"][:2]} == {32, 36}, \
    "best = no faults and the most good-form markers"
assert s["worst"] and s["worst"][0]["t"] == 12 and all(r["faults"] for r in s["worst"]), "worst = the most faults"
assert M["knee"]["chart"].startswith("<svg") and M["knee"]["chart"].count("<circle") == 15
assert "improved" in s["summary"]
page = c.get(f"/matches/{tr['id']}/training")
assert page.status_code == 200, page.text[:500]
t = page.text
for x in ("Training session", "Drill: Forehand topspin (drive or loop)", "Improvement within the session", "more knee bend by the end",
          "Consistency", "Best reps", "Worst reps", "Other strokes in this session", "BH push", "AI findings", "Upright or rising",
          f"/compare/strokes?a={tr['id']}&amp;ta=", "Give to coach", f"/matches/{tr['id']}/still?t=", "svg class=\"mini\""):
    assert x in t, x
for x in ("Tactics", "Attack the backhand", "Score and opponent", "Mark rallies"):
    assert x not in t, f"no {x} on a training report"
r = c.get(f"/matches/{tr['id']}/report", follow_redirects=False)
assert r.status_code == 303 and r.headers["location"] == f"/matches/{tr['id']}/training"
mp = c.get(f"/matches/{tr['id']}").text
assert "Open the session report" in mp and 'id="score"' not in mp and "Training session · Forehand topspin" in mp
db.run("UPDATE matches SET status = 'measured' WHERE id = ?", m0["id"])
assert 'id="score"' in c.get(f"/matches/{m0['id']}").text, "a match keeps its score form"
print("training report: ok")

# ---------------------------------------------------------------- 3. minimum-sample rule
short = make_match(uid, "Short drill", now - 7200, [stroke(5 + i, side="BH", family="drive", faults=["BHD-03"] if i < 2 else [])
                                                  for i in range(7)], kind="training", drill="bh_drive", player_id=me["id"])
s2 = training.session(short)
assert s2["n"] == 7 and not s2["enough"] and not any(x["cmp"]["ok"] for x in s2["measures"]) and not s2["ai_thirds"]["ok"]
t = c.get(f"/matches/{short['id']}/training").text
assert "Not enough reps to compare the start and the end of the session" in t and "this session has 7" in t
none = make_match(uid, "Push drill", now - 9000, [stroke(5 + i, judged=False) for i in range(4)], kind="training", drill="push",
                  player_id=me["id"], status="measured")
s3 = training.session(none)
assert s3["n"] == 0 and s3["n_others"] == 4 and s3["basis"] == "typical"
assert "hasn't run yet" in c.get(f"/matches/{none['id']}/training").text or "No recurring" in c.get(f"/matches/{none['id']}/training").text
print("minimum sample: ok")

# ---------------------------------------------------------------- 4. home, progress toggle, focus check never across kinds
home = c.get("/").text
assert "Training · Forehand topspin" in home and f'/matches/{tr["id"]}/training"' in home and f"/compare?b={tr['id']}" in home
mA = make_match(uid, "League A", now - 5 * 86400, [stroke(5 + i, faults=["FHD-19"]) for i in range(6)], player_id=me["id"],
                top=[("FHD-19", "Upright")])
mB = make_match(uid, "League B", now - 600, [stroke(5 + i) for i in range(6)], player_id=me["id"])
for x in (mA, tr, mB):
    progress.snapshot(x)
assert progress.previous(uid, mB)["match_id"] == mA["id"], "a match is checked against the previous MATCH, not a training session"
tr2 = make_match(uid, "FH drill 2", now - 300, reps, kind="training", drill="fh_topspin", player_id=me["id"])
assert progress.previous(uid, tr2)["match_id"] == tr["id"], "a training session against the previous training session"
p = c.get("/progress").text
assert ">FH drill</a>" not in p and "1 training session is left out" in p and ">League A</a>" in p
p = c.get(f"/progress?player={me['id']}&training=1").text
assert ">FH drill</a>" in p and "Training · Forehand topspin" in p and "Training sessions are included" in p
print("progress toggle: ok")

# ---------------------------------------------------------------- 5. the report step is told it is a training session
seen = {}
def fake(uid_, step, instr, parts, log=None, match_id=None):
    seen["text"] = json.dumps(parts)
    return json.dumps({"summary": "s", "top_issues": [], "strengths": [], "other_findings": [], "tactics": "n/a"})
report.run(tr["id"], complete=fake)
agg = json.loads(json.loads(seen["text"])[0]["text"])
assert "TRAINING SESSION" in agg["session"] and agg["score"] is None
report.run(mA["id"], complete=fake)
assert "session" not in json.loads(json.loads(seen["text"])[0]["text"])
print("report step: ok")

# ---------------------------------------------------------------- 6. kind changes and access control
assert other.get(f"/matches/{tr['id']}/training").status_code == 404
assert other.post(f"/matches/{tr['id']}/kind", data={"kind": "match"}).status_code == 404
r = c.post(f"/matches/{short['id']}/kind", data={"kind": "training", "drill": "nope", "back": f"/matches/{short['id']}/training"},
           follow_redirects=False)
assert r.status_code == 303 and db.one("SELECT drill FROM matches WHERE id = ?", short["id"])["drill"] == "bh_drive"
c.post(f"/matches/{short['id']}/kind", data={"kind": "training", "drill": "free", "back": "//evil.example/x"})
assert db.one("SELECT drill FROM matches WHERE id = ?", short["id"])["drill"] == "free"
assert training.session(db.one("SELECT * FROM matches WHERE id = ?", short["id"]))["n"] == 7, "free play: every stroke is a rep"
r = c.post(f"/matches/{short['id']}/kind", data={"kind": "match"}, follow_redirects=False)
assert db.one("SELECT kind, drill FROM matches WHERE id = ?", short["id"]) == {"kind": "match", "drill": None}
assert c.get(f"/matches/{short['id']}/training", follow_redirects=False).headers["location"] == f"/matches/{short['id']}/report"
print("kind and access: ok")
print("training: all ok")
