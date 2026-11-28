"""Report rules of plan 5.1-5.3/5.6 (Nov 2026 test), with a fake model on a synthetic analysed match:
- findings rest only on AI-confirmed rally strokes: serves, pre-serve moments (first ball after a pause) and strokes
  the AI never answered for are left out; ready-position rules are not taken from front-view strokes;
- a practice drill must train a reported issue (never a strength); no joint degrees for plain-words levels;
- serve / receive / backhand sections are always present and code-written when there is no evidence;
- profile suggestions are shown, and only "Yes" changes the profile (only that field);
- summary.py copies the footage check's camera view (one view for every step).

python tests/test_report_rules.py <scratch_dir>      (fresh scratch data; nothing outside it is written)
"""
import json, os, subprocess, sys
from pathlib import Path

scratch = Path(sys.argv[1])
os.environ["TT_DATA"] = str(scratch / "data"); os.environ["TT_SESSION_SECRET"] = "test"
os.environ.update(TT_TESTING="1", TT_ALLOWED_HOSTS="testserver", TT_KEY_FILE=str(scratch / "secret.key"))
WEB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WEB)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from app import config, db, main, players, profile_facts, report   # noqa: E402
from tt_fixtures import client_as, user                              # noqa: E402

uid = user("rules@example.com", role="admin")
me = players.ensure_self(uid)
players.save(me, {"level": "improver", "handedness": "right"})
mid = db.run("""INSERT INTO matches (user_id, title, video_path, run_dir, status, created, player_id, player_tracks)
                VALUES (?, 'rules', '', '', 'reported', ?, ?, '[1]')""", uid, db.now(), me["id"])
run = config.DATA / "matches" / str(mid) / "run"
run.mkdir(parents=True, exist_ok=True)
db.run("UPDATE matches SET run_dir = ? WHERE id = ?", str(run), mid)
W = lambda name, x: (run / name).write_text(json.dumps(x), encoding="utf-8")

# a rally every ~10 s: a serve-like first ball (after a pause), then rally strokes 1.5 s apart.
# Rally strokes are seen from the side, except the rally at 40 s (front view).
S, C, J = [], [], []
for r0 in (10, 20, 30, 40, 50):
    for k in range(4):
        t = r0 + 1.5 * k
        view = "front" if r0 == 40 else "side"
        S.append({"t": t, "view": view, "ready": {"thigh_deg": 5, "trunk_deg": 5, "n": 5},
                  "measures": {"contact": {"elbow_deg": 120}, "finish": None}})
        C.append({"t": t, "side": "FH", "family": "drive", "conf": "medium", "is_stroke": True, "by": "ai"})
        J.append({"t": t, "type": "FH drive", "faults": [{"rule": "FHD-19", "status": "fault", "confidence": "medium",
                                                           "evidence": "trunk 4-7° from vertical; rises"}],
                  "good": [{"rule": "FHD-G1", "evidence": "ok"}], "not_judgeable": []})
        J.append({"t": t, "type": "fundamentals", "faults": [{"rule": "RPS-01", "status": "fault",
                                                               "confidence": "medium", "evidence": "tall"}],
                  "good": [], "not_judgeable": []})
C[5]["by"] = None; C[5].pop("is_stroke")          # one stroke the AI never answered for
W("strokes.json", S); W("classes.json", C); W("classes_final.json", C)
W("ai_results.json", {"view": "S", "classified": [], "judged": J, "patterns": {}})
W("detect_meta.json", {"W": 1920, "H": 1080, "fps": 60, "video": ""})
W("quality.json", {"ok": True, "view": "D", "shoulder_torso_ratio": 0.58, "view_stretches": [], "summary": "x", "tips": []})
W("measurements.json", {"camera_view": {"view": "D"}, "ready_posture": {"judged": 20, "median_thigh_deg": 5.0}})

agg = report.aggregate(run, mid)
cand = {c["rule"]: c for c in agg["candidates"]}
first = {10.0, 20.0, 30.0, 40.0, 50.0}
for c in agg["candidates"] + agg["good_form"]:
    assert not first & set(c["times"]), f"{c['rule']} cites a first ball: {c['times']}"
    assert 17.5 not in c["times"], "a stroke the AI never answered for is not evidence"
assert "RPS-01" in cand and not {41.5, 43.0, 44.5} & set(cand["RPS-01"]["times"]), "no posture from front views"
assert {41.5, 43.0} <= set(cand["FHD-19"]["times"]), "front views still count for stroke rules"
assert agg["left_out"]["first_ball"] == 5 and agg["left_out"]["not_confirmed"] == 1, agg["left_out"]
print("aggregate:", {k: (c["count"], c["judged"]) for k, c in cand.items()}, agg["left_out"])


def fake(uid_, step, instructions, parts, log=None, **kw):
    assert "°" not in parts[0]["text"], "no joint degrees reach the model for an improver"
    return json.dumps({
        "summary": "Your trunk is 4-7° from vertical. Keep going.", "tactics": "n/a",
        "top_issues": [{"rule": "FHD-19", "title": "t", "times": [11.5], "evidence": "rises (about 170 degrees)",
                        "why": "w", "fix": "f", "drills": [], "confidence": "medium", "status": "finding"}],
        "strengths": [{"rule": "FHD-G1", "title": "good", "evidence": "e", "times": [11.5]}],
        "other_findings": [], "repeated_mistakes": [], "coach_disagreements": [],
        "sections": {"serve": "Your serve is great.", "backhand": "invented backhand text"},
        "practice_plan": [{"rule": "FHD-19", "days": "Mon", "focus": "stay low", "drill": "d", "reps": "1"},
                          {"rule": "FHD-G1", "days": "Wed", "focus": "the strength", "drill": "d", "reps": "1"},
                          {"rule": "film", "days": "Fri", "focus": "film from the side", "drill": "d", "reps": "1"}],
        "film_next": "", "limitations": []})


rep = report.run(mid, complete=fake)
assert [p["rule"] for p in rep["practice_plan"]] == ["FHD-19"], "drills only for reported issues"
assert "°" not in json.dumps(rep["summary"]) and "degrees" not in rep["top_issues"][0]["evidence"]
assert rep["meta"]["level_check"]["degrees_removed"] >= 2 and rep["meta"]["level_check"]["plan_items_dropped"] == 2
assert rep["sections"]["serve"].startswith("Serves were not judged"), "no serve evidence: code-written line"
assert rep["sections"]["backhand"].startswith("No backhand rally strokes"), "no backhand evidence: code-written line"
assert "kept out of the rally-stroke findings" in rep["coverage"]["text"]
assert any(s["field"] == "rubbers" for s in rep["profile_suggestions"])
print("report:", rep["sections"], rep["meta"]["level_check"])

# an intermediate keeps the numbers (level, not age)
players.save(me, {"level": "intermediate", "age_group": "junior"})
seen = {}


def fake2(uid_, step, instructions, parts, log=None, **kw):
    seen["input"] = parts[0]["text"]
    return json.dumps({"summary": "Trunk 4-7° from vertical.", "top_issues": [], "strengths": [],
                       "other_findings": [], "practice_plan": [], "limitations": []})


rep2 = report.run(mid, complete=fake2)
assert "°" in rep2["summary"] and "°" in seen["input"], "an intermediate junior gets the technical report"

# profile suggestions: shown on the page; No hides; Yes changes only that field
rep["profile_suggestions"].append({"field": "main_serve", "value": "backhand", "kind": "suggest", "label": "Main serve",
                                   "why": "9 of the 10 strokes recognised as serves were backhand serves"})
(run / "report.json").write_text(json.dumps(rep), encoding="utf-8")
c = client_as(uid)
page = c.get(f"/matches/{mid}/report").text
assert "Check your profile" in page and "Main serve: backhand?" in page and "Serve, receive and backhand" in page
before = dict(players.for_match(db.one("SELECT * FROM matches WHERE id = ?", mid)))
r = c.post(f"/matches/{mid}/profile-suggestion", data={"field": "main_serve", "action": "accept", "value": "backhand"},
           follow_redirects=False)
assert r.status_code == 303
after = dict(players.for_match(db.one("SELECT * FROM matches WHERE id = ?", mid)))
assert after["main_serve"] == "backhand" and {k: v for k, v in after.items() if k != "main_serve"} == \
    {k: v for k, v in before.items() if k != "main_serve"}, "only the confirmed field changes"
c.post(f"/matches/{mid}/profile-suggestion", data={"field": "rubbers", "action": "dismiss"})
assert players.for_match(db.one("SELECT * FROM matches WHERE id = ?", mid))["fh_rubber"] is None, "No changes nothing"
page = c.get(f"/matches/{mid}/report").text
assert "Check your profile" not in page, "answered suggestions are not asked again for this match"
assert c.post(f"/matches/{mid}/profile-suggestion", data={"field": "level", "action": "accept", "value": "elite"},
              follow_redirects=False).status_code == 303
assert players.for_match(db.one("SELECT * FROM matches WHERE id = ?", mid))["level"] == "intermediate", \
    "only the suggested fields can be changed this way"

# one camera view: summary.py takes the footage check's view
qv = json.loads((run / "quality.json").read_text())
sys.path.insert(0, str(config.PIPELINE))
import summary                                                        # noqa: E402
assert summary.camera_view(run)["view"] == qv["view"] == "D"
print("report rules test passed")
