"""Give-to-coach: sharing, coach access limits, blurred media for coaches, feedback shown to the player, unshare.

python tests/test_coach.py <m2_scratch_dir>       (after test_report.py)
"""
import base64, json, os, sys
from pathlib import Path

scratch = Path(sys.argv[1])
os.environ["TT_DATA"] = str(scratch / "data"); os.environ["TT_SESSION_SECRET"] = "test"
os.environ.update(TT_TESTING="1", TT_ALLOWED_HOSTS="testserver,mypc.tailnet.ts.net", TT_KEY_FILE=str(scratch / "secret.key"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import itsdangerous
from fastapi.testclient import TestClient
from app import db, main


def client_as(uid):
    """A test client whose (signed) session belongs to user uid, as SessionMiddleware would issue it."""
    c = TestClient(main.app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 50100 + uid))
    data = base64.b64encode(json.dumps({"uid": uid}).encode())
    c.cookies.set("tt_session", itsdangerous.TimestampSigner("test").sign(data).decode())
    return c


m = db.one("SELECT * FROM matches WHERE title = 'flow test' ORDER BY id DESC LIMIT 1")
mid = m["id"]
assert (Path(m["run_dir"]) / "report.json").exists(), "run test_report.py first"
owner = client_as(m["user_id"])
for email, role in (("coach@example.com", "coach"), ("friend@example.com", "player")):
    owner.post("/admin/invite", data={"email": email, "role": role})
coach_id = db.one("SELECT id FROM users WHERE email = 'coach@example.com'")["id"]
friend_id = db.one("SELECT id FROM users WHERE email = 'friend@example.com'")["id"]
db.run("DELETE FROM shares"); db.run("DELETE FROM coach_feedback")
coach = client_as(coach_id)
rep = json.loads((Path(m["run_dir"]) / "report.json").read_text())
rule = rep["top_issues"][0]["rule"]; t = rep["top_issues"][0]["times"][0]

# before sharing: nothing visible to the coach
for url in (f"/coach/matches/{mid}", f"/matches/{mid}/report", f"/matches/{mid}/clip?t={t}", f"/matches/{mid}/still?t={t}",
            f"/matches/{mid}/strip?t={t}", f"/matches/{mid}/print"):
    assert coach.get(url, follow_redirects=False).status_code == 404, url
assert "No coach" not in owner.get(f"/matches/{mid}/report").text
assert owner.post(f"/matches/{mid}/share", data={"coach_id": friend_id}).status_code == 400, "only coaches"
assert owner.post(f"/matches/{mid}/share", data={"coach_id": coach_id}, follow_redirects=False).status_code == 303

# after sharing: review page, no owner actions; blur only if the player asks for it
r = coach.get("/coach"); assert r.status_code == 200 and m["title"] in r.text
assert coach.get(f"/matches/{mid}/report", follow_redirects=False).headers["location"] == f"/coach/matches/{mid}"
r = coach.get(f"/coach/matches/{mid}"); assert r.status_code == 200 and "Problem areas" in r.text and rule in r.text
clips_dir = Path(m["run_dir"]) / "clips"
for f in clips_dir.glob(f"*{t:.2f}*"):
    f.unlink()
r = coach.get(f"/matches/{mid}/clip", params={"t": t}); assert r.status_code == 200
assert coach.get(f"/matches/{mid}/still", params={"t": t}).headers["content-type"] == "image/jpeg"
assert not (clips_dir / f"c_{t:.2f}_b.mp4").exists() and (clips_dir / f"still_{t:.2f}_m.jpg").exists(),     "shared without blur: the coach gets the original clip"
assert "others blurred" not in owner.get(f"/matches/{mid}/report").text
# the player re-shares with "blur everyone except me": the same coach now gets blurred media only
owner.post(f"/matches/{mid}/share", data={"coach_id": coach_id, "blur": 1})
assert "others blurred" in owner.get(f"/matches/{mid}/report").text
r = coach.get(f"/matches/{mid}/clip", params={"t": t}); assert r.status_code == 200
assert (clips_dir / f"c_{t:.2f}_b.mp4").exists(), "blurred share: coach clip must be the blurred version"
assert coach.get(f"/matches/{mid}/still", params={"t": t}).status_code == 200 and (clips_dir / f"still_{t:.2f}_b_m.jpg").exists()
assert "other people in clips are blurred" in coach.get(f"/coach/matches/{mid}").text
r = coach.get(f"/matches/{mid}/strip", params={"t": t})          # the PDF's frame-by-frame strip: blurred for this coach
assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg" and (clips_dir / f"strip_{t:.2f}_b.jpg").exists()
pr = coach.get(f"/matches/{mid}/print").text                      # a coach's PDF: no stroke list, serve table or notes
assert pr.count("<h1>") == 1 and "Stroke by stroke" not in pr and "Serve and receive</h2>" not in pr
assert "Frame by frame" in pr
# "watch any moment" is the owner's only: a coach gets just the strokes the report cites
assert coach.get(f"/matches/{mid}/moment", params={"t": t, "span": 3}).status_code == 404
assert coach.get(f"/matches/{mid}/watch", params={"t": t}).status_code == 404
r = owner.get(f"/matches/{mid}/moment", params={"t": t, "span": 3})
assert r.status_code == 200 and r.headers["content-type"] == "video/mp4"
assert owner.get(f"/matches/{mid}/moment", params={"t": t, "span": 30}).status_code == 400


def interactive_file(cl):
    """Build the interactive report (background thread) as this client and return the downloaded file's text."""
    import re, time
    assert cl.post(f"/matches/{mid}/interactive", follow_redirects=False).status_code == 303
    for _ in range(300):
        st = cl.get(f"/matches/{mid}/interactive/status").json()
        if st["state"] in ("done", "failed"):
            break
        time.sleep(0.5)
    assert st["state"] == "done", st
    r = cl.get(f"/matches/{mid}/interactive/file")
    assert r.status_code == 200 and "attachment" in r.headers["content-disposition"]
    html = r.text
    assert 'src="/matches/' not in html, "every picture is inside the file"
    data = json.loads(re.search(r'<script id="clip-data" type="application/json">(.*?)</script>', html, re.S).group(1))
    return html, data


html, data = interactive_file(coach)                              # a coach's file: only the cited strokes, blurred
cited = {f"{float(x):.2f}" for k in ("top_issues", "other_findings", "strengths") for i in rep.get(k, []) for x in i.get("times", [])}
assert data["clips"] and set(data["clips"]) <= cited and "Stroke by stroke" not in html
assert base64.b64decode(data["clips"][f"{t:.2f}"]) == (clips_dir / f"c_{t:.2f}_b.mp4").read_bytes(), "the blurred clip"
assert coach.get(f"/matches/{mid}/interactive").status_code == 200
assert coach.get(f"/matches/{mid}/strokes", follow_redirects=False).status_code == 404, "unblurred stroke list is owner-only"
assert coach.get(f"/matches/{mid}/file/s_{t:.2f}.jpg").status_code == 404, "unblurred frame sheets are owner-only"
assert coach.post(f"/matches/{mid}/share", data={"coach_id": coach_id}).status_code == 404
assert coach.post(f"/matches/{mid}/select", data={"me": 1}).status_code == 404

# feedback, shown on the player's report
assert coach.post(f"/coach/matches/{mid}/feedback", data={"rule": rule, "verdict": "confirm", "comment": "Yes, step in more."},
                  follow_redirects=False).status_code == 303
coach.post(f"/coach/matches/{mid}/feedback", data={"rule": "_overall", "comment": "Good match overall."})
assert coach.post(f"/coach/matches/{mid}/feedback", data={"rule": "x'; DROP", "verdict": "confirm"}).status_code == 400
assert coach.post(f"/coach/matches/{mid}/feedback", data={"rule": rule, "verdict": "maybe"}).status_code == 400
r = owner.get(f"/matches/{mid}/report").text
assert "Yes, step in more." in r and "confirms this" in r and "Good match overall." in r
assert "verdict" in coach.get(f"/coach/matches/{mid}").text

# unshare: access gone at once
owner.post(f"/matches/{mid}/unshare", data={"coach_id": coach_id})
assert coach.get(f"/coach/matches/{mid}").status_code == 404
assert coach.get(f"/matches/{mid}/clip", params={"t": t}).status_code == 404
# a coach with no matches of their own starts on "Shared with me"; no player is made for them just by visiting
db.run("DELETE FROM players WHERE owner_user_id = ?", coach_id)
assert coach.get("/", follow_redirects=False).headers["location"] == "/coach"
assert not db.one("SELECT id FROM players WHERE owner_user_id = ?", coach_id)
assert coach.get("/?own=1").status_code == 200 and "Upload a video of yourself" in coach.get("/coach").text
# home-page thumbnails: a plain still (no cropped player outline), cached apart from the outlined one
assert owner.get(f"/matches/{mid}/still", params={"t": t, "plain": 1}).status_code == 200
assert (clips_dir / f"still_{t:.2f}_p.jpg").exists()
assert f"still?t={t}&amp;plain=1" in owner.get("/").text or "plain=1" in owner.get("/").text
# dry runs are never offered as the "earlier session" to compare with
from app.routes_compare import compare_choices
db.run("UPDATE matches SET dry_run = 1 WHERE id = ?", mid)
other = db.one("SELECT * FROM matches WHERE id != ? AND user_id = ? LIMIT 1", mid, m["user_id"])
if other:
    assert mid not in [x["id"] for x in compare_choices(other)]
db.run("UPDATE matches SET dry_run = 0 WHERE id = ?", mid)
print("coach test passed")
