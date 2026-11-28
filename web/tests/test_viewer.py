"""Stroke viewer: pose mapped into the clip, drawings / comments / voice notes with their access rules, pages that link
into the viewer, and delete-match clean-up.

python tests/test_viewer.py <m2_scratch_dir>       (after test_report.py / test_coach.py)
"""
import base64, json, os, shutil, stat, subprocess, sys
from pathlib import Path

scratch = Path(sys.argv[1])
os.environ["TT_DATA"] = str(scratch / "data"); os.environ["TT_SESSION_SECRET"] = "test"
os.environ.update(TT_TESTING="1", TT_ALLOWED_HOSTS="testserver,mypc.tailnet.ts.net", TT_KEY_FILE=str(scratch / "secret.key"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import itsdangerous
from fastapi.testclient import TestClient
from app import config, db, housekeeping, main


def client_as(uid):
    """A test client whose (signed) session belongs to user uid, as SessionMiddleware would issue it."""
    c = TestClient(main.app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 50200 + uid))
    data = base64.b64encode(json.dumps({"uid": uid}).encode())
    c.cookies.set("tt_session", itsdangerous.TimestampSigner("test").sign(data).decode())
    return c


m = db.one("SELECT * FROM matches WHERE title = 'flow test' ORDER BY id DESC LIMIT 1")
mid, run = m["id"], Path(m["run_dir"])
assert (run / "report.json").exists(), "run test_report.py first"
owner = client_as(m["user_id"])
for email in ("coach@example.com", "coach2@example.com"):
    owner.post("/admin/invite", data={"email": email, "role": "coach"})
coach_id = db.one("SELECT id FROM users WHERE email = 'coach@example.com'")["id"]
coach2_id = db.one("SELECT id FROM users WHERE email = 'coach2@example.com'")["id"]
coach, coach2 = client_as(coach_id), client_as(coach2_id)
db.run("DELETE FROM viewer_notes WHERE match_id = ?", mid); db.run("DELETE FROM shares WHERE match_id = ?", mid)
shutil.rmtree(config.DATA / "matches" / str(mid) / "notes", ignore_errors=True)

rep_text = (run / "report.json").read_text(encoding="utf-8")
rep = json.loads(rep_text)
strokes = [s["t"] for s in json.loads((run / "strokes.json").read_text())]
if not any(i.get("times") for i in rep.get("top_issues", [])):
    # a later test (corrections) rewrites this report without findings: cite some strokes for this test, restore at exit
    import atexit
    atexit.register(lambda: (run / "report.json").write_text(rep_text, encoding="utf-8"))
    rep["top_issues"] = [{"rule": "RPS-01", "title": "Standing up between shots", "status": "issue", "confidence": "high",
                          "times": strokes[:3], "evidence": "e", "why": "w", "fix": "f"}]
    (run / "report.json").write_text(json.dumps(rep), encoding="utf-8")
t = rep["top_issues"][0]["times"][0]
cited = {round(float(x), 2) for i in rep.get("top_issues", []) + rep.get("other_findings", []) + rep.get("strengths", [])
         for x in i.get("times", [])}
uncited = next((s for s in strokes if round(s, 2) not in cited), None)
J = {"content-type": "application/json"}

# ---------------------------------------------------------------- pose endpoint: keypoints mapped into the clip frame
p = owner.get(f"/matches/{mid}/viewer/pose", params={"t": t}); assert p.status_code == 200, p.text
p = p.json()
assert p["h"] == 540 and p["w"] > 0 and p["fps"] > 0 and abs(p["start"] - max(0, t - 1.2)) < 1e-6
from app.routes_viewer import contact_time            # contact.json / the ball's hit / the stroke's time + typical lag
assert abs(p["contact"] - round(contact_time(m["run_dir"], t) - p["start"], 3)) < 1e-6, "contact in clip seconds"
assert 0 <= p["contact"] - (t - p["start"]) <= 0.15, "contact is at or just after the stroke's time (the wrist peaks early)"
assert len(p["frames"]) >= 30, "about 30 pose frames per second"
assert all(-0.15 <= f["c"] <= 2.15 for f in p["frames"]) and all(len(f["k"]) == 17 for f in p["frames"])
# head, arms and hips (0-12) must be inside the frame; feet hidden behind barriers are guessed by the pose model below
# the player's box, so clip() (box-based crop) may leave them out
pts = [(x, y) for f in p["frames"] for x, y, c in f["k"][:13] if c >= 0.3]
inside = sum(1 for x, y in pts if -2 <= x <= p["w"] + 2 and -2 <= y <= p["h"] + 2)
assert pts and inside / len(pts) >= 0.97, f"keypoints outside the clip frame: {inside}/{len(pts)}"
# the clip itself has exactly the frame size the endpoint reports, and the keypoints span the player (not a corner)
assert owner.get(f"/matches/{mid}/clip", params={"t": t}).status_code == 200
import cv2
cap = cv2.VideoCapture(str(run / "clips" / f"c_{t:.2f}.mp4"))
assert (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) == (p["w"], p["h"])
cap.release()
p2 = owner.get(f"/matches/{mid}/viewer/pose", params={"t": t}).json()
assert (p2["w"], p2["h"]) == (p["w"], p["h"])
ys = sorted(y for x, y in pts)
assert ys[-1] - ys[0] > 0.4 * p["h"], "the skeleton should be most of the clip's height (crop padded 0.3 x player height)"
# the same mapping as clips.clip(): a dense box maps inside the frame with the padding on top
from app.routes_viewer import clip_geometry
g = clip_geometry(m["run_dir"], t)
for row in g["rows"]:
    if abs(row["t"] - t) <= 0.8:     # boxes inside the clip window map inside the frame (the crop is their padded union)
        bx = [(row["box"][0] - g["x0"]) * g["sx"], (row["box"][1] - g["y0"]) * g["sy"],
              (row["box"][2] - g["x0"]) * g["sx"], (row["box"][3] - g["y0"]) * g["sy"]]
        assert -1 <= bx[0] < bx[2] <= p["w"] + 1 and -1 <= bx[1] < bx[3] <= p["h"] + 1, bx
assert owner.get(f"/matches/{mid}/viewer/pose", params={"t": 99999}).status_code == 404
assert owner.get(f"/matches/{mid}/view", params={"t": t}).status_code == 200

# ---------------------------------------------------------------- pages link into the viewer
r = owner.get(f"/matches/{mid}/report").text
assert f"/matches/{mid}/view?t=" in r and "Open in viewer" in r
assert f"/matches/{mid}/view?t=" in owner.get(f"/matches/{mid}/strokes").text

# ---------------------------------------------------------------- annotations
at = round(p["start"] + 1.2, 3)
draw = {"kind": "drawing", "t": t, "at": at, "text": "Elbow <script>alert(1)</script>",
        "shapes": [{"type": "angle", "color": "#ff7a1a", "pts": [[.3, .3], [.5, .5], [.7, .35]]},
                   {"type": "pen", "color": "#3b82f6", "pts": [[.1, .1], [.2, .2], [.3, .25]]},
                   {"type": "circle", "color": "#2fd27a", "pts": [[.5, .5], [.6, .5]]},
                   {"type": "line", "color": "#ffffff", "pts": [[0, 1], [1, 0]]}]}
r = owner.post(f"/matches/{mid}/viewer/notes", json=draw); assert r.status_code == 200, r.text
n_owner = r.json(); assert n_owner["kind"] == "drawing" and len(n_owner["shapes"]) == 4 and n_owner["can_delete"]
bad = [dict(draw, shapes=[{"type": "pen", "color": "red", "pts": [[.1, .1], [.2, .2]]}]),           # colour not offered
       dict(draw, shapes=[{"type": "line", "color": "#ff7a1a", "pts": [[.1, .1], [1.5, .2]]}]),      # outside 0-1
       dict(draw, shapes=[{"type": "angle", "color": "#ff7a1a", "pts": [[.1, .1], [.2, .2]]}]),      # angle needs 3
       dict(draw, shapes=[{"type": "rect", "color": "#ff7a1a", "pts": [[.1, .1], [.2, .2]]}]),
       dict(draw, shapes=[]), dict(draw, at=t + 5), dict(draw, at="x"), dict(draw, text="x" * 1001),
       {"kind": "comment", "t": t, "at": at, "text": "  "}, {"kind": "voice", "t": t, "at": at}]
for b in bad:
    assert owner.post(f"/matches/{mid}/viewer/notes", json=b).status_code == 400, b
assert owner.post(f"/matches/{mid}/viewer/notes", content=json.dumps(draw),
                  headers={"content-type": "text/plain"}).status_code == 415, "JSON only (no cross-site form posts)"
assert owner.post(f"/matches/{mid}/viewer/notes", json=draw, headers={"origin": "https://evil.example"}).status_code == 403
assert owner.post(f"/matches/{mid}/viewer/notes", json=dict(draw, t=12345.6)).status_code == 404, "not a stroke"
r = owner.get(f"/matches/{mid}/report").text
assert "Notes and drawings (1)" in r and "&lt;script&gt;" in r and "<script>alert(1)" not in r, "escaped on the report"

# not shared yet: the coach sees and saves nothing
for url in (f"/matches/{mid}/view", f"/matches/{mid}/viewer/pose", f"/matches/{mid}/viewer/notes"):
    assert coach.get(url, params={"t": t}, follow_redirects=False).status_code == 404, url
assert coach.post(f"/matches/{mid}/viewer/notes", json={"kind": "comment", "t": t, "at": at, "text": "hi"}).status_code == 404
assert coach.get(f"/matches/{mid}/viewer/notes/{n_owner['id']}/audio").status_code == 404

# shared (blurred): viewer, pose (the player's skeleton only), notes
owner.post(f"/matches/{mid}/share", data={"coach_id": coach_id, "blur": 1})
r = coach.get(f"/matches/{mid}/view", params={"t": t}); assert r.status_code == 200 and "blurred" in r.text
assert coach.get(f"/matches/{mid}/viewer/pose", params={"t": t}).json()["frames"] == p["frames"]
assert "Open in viewer" in coach.get(f"/coach/matches/{mid}").text
if uncited is not None:          # coaches only get the stroke times cited in the report, as with clips
    assert coach.get(f"/matches/{mid}/view", params={"t": uncited}).status_code == 404
    assert coach.post(f"/matches/{mid}/viewer/notes", json={"kind": "comment", "t": uncited, "at": max(0, uncited - 1),
                                                           "text": "x"}).status_code == 404
notes = coach.get(f"/matches/{mid}/viewer/notes", params={"t": t}).json()["notes"]
assert [n["id"] for n in notes] == [n_owner["id"]] and not notes[0]["can_delete"]
r = coach.post(f"/matches/{mid}/viewer/notes", json={"kind": "comment", "t": t, "at": at - 0.3, "text": "Lower the knees"})
assert r.status_code == 200 and r.json()["role"] == "coach"
n_coach = r.json()
r = coach.post(f"/matches/{mid}/viewer/notes", json=dict(draw, text="coach drawing")); n_coach2 = r.json()
assert coach.post(f"/matches/{mid}/viewer/notes/{n_owner['id']}/delete").status_code == 403, "author or owner only"
assert "Lower the knees" in owner.get(f"/matches/{mid}/report").text
assert len(owner.get(f"/matches/{mid}/viewer/notes", params={"t": t}).json()["notes"]) == 3
# a second coach: nothing until shared, then never the first coach's notes
assert coach2.get(f"/matches/{mid}/viewer/notes", params={"t": t}).status_code == 404
owner.post(f"/matches/{mid}/share", data={"coach_id": coach2_id})
seen = {n["id"] for n in coach2.get(f"/matches/{mid}/viewer/notes", params={"t": t}).json()["notes"]}
assert seen == {n_owner["id"]}, seen
assert coach2.post(f"/matches/{mid}/viewer/notes/{n_coach['id']}/delete").status_code == 404
# deleting: the author, or the owner
assert coach.post(f"/matches/{mid}/viewer/notes/{n_coach2['id']}/delete").status_code == 200
assert owner.post(f"/matches/{mid}/viewer/notes/{n_coach['id']}/delete").status_code == 200
assert not db.one("SELECT 1 AS x FROM viewer_notes WHERE id IN (?, ?)", n_coach["id"], n_coach2["id"])

# ---------------------------------------------------------------- voice notes
notes_dir = config.DATA / "matches" / str(mid) / "notes"
webm = b"\x1a\x45\xdf\xa3" + b"\x00" * 2000
V = lambda c, body, ctype="audio/webm", **q: c.post(f"/matches/{mid}/viewer/voice", content=body, headers={"content-type": ctype},
                                                     params={"t": t, "at": at, "dur": 4.0, **q})
r = V(owner, webm); assert r.status_code == 200, r.text
n_voice = r.json(); assert n_voice["kind"] == "voice" and n_voice["audio"]
files = list(notes_dir.iterdir()); assert len(files) == 1 and files[0].suffix == ".webm"
assert files[0].resolve().is_relative_to(config.DATA.resolve())
a = owner.get(n_voice["audio"]); assert a.status_code == 200 and a.headers["content-type"].startswith("audio/webm") and a.content == webm
assert coach.get(n_voice["audio"]).status_code == 200, "shared coach can listen"
r = V(coach, b"OggS" + b"\x00" * 500, "audio/ogg;codecs=opus"); assert r.status_code == 200, r.text
n_cvoice = r.json()
assert coach2.get(n_cvoice["audio"]).status_code == 404, "other coaches don't get it"
assert V(owner, webm, "text/plain").status_code == 415
assert V(owner, webm, "video/mp4").status_code == 415
assert V(owner, b"<html>" + b"\x00" * 500).status_code == 415, "content must really be audio"
assert V(owner, b"OggS" + b"\x00" * 500, "audio/webm").status_code == 415
assert V(owner, b"\x1a\x45\xdf\xa3" + b"\x00" * (2 * 1024 * 1024 + 10)).status_code == 413, "2 MB cap"
assert V(owner, webm, dur=61).status_code == 400 and V(owner, webm, dur=0).status_code == 400
assert V(owner, webm, at=t + 10).status_code == 400
assert owner.post(f"/matches/{mid}/viewer/voice", content=webm, params={"t": t, "at": at, "dur": 4},
                  headers={"content-type": "audio/webm", "origin": "https://evil.example"}).status_code == 403
# a real recording longer than 60 s is refused even if the browser claims less (ffprobe)
long_ogg = scratch / "long_voice.ogg"
if not long_ogg.exists():
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=65", "-c:a", "libopus",
                    "-b:a", "8k", str(long_ogg)], check=True)
before = len(list(notes_dir.iterdir()))
assert V(owner, long_ogg.read_bytes(), "audio/ogg", dur=50).status_code == 400
assert len(list(notes_dir.iterdir())) == before, "a refused upload leaves no file"
# unshare: the coach's access to notes and audio ends
owner.post(f"/matches/{mid}/unshare", data={"coach_id": coach_id})
assert coach.get(n_cvoice["audio"]).status_code == 404 and coach.get(f"/matches/{mid}/viewer/notes", params={"t": t}).status_code == 404
# deleting a voice note removes its file
owner.post(f"/matches/{mid}/viewer/notes/{n_cvoice['id']}/delete")
assert len(list(notes_dir.iterdir())) == before - 1
db.run("DELETE FROM shares WHERE match_id = ?", mid)

# ---------------------------------------------------------------- delete match removes notes and voice files
cid = db.run("INSERT INTO matches (user_id, title, video_path, run_dir, status, dry_run, player_tracks, created) "
             "VALUES (?, 'viewer clone', '', '', 'reported', 0, ?, ?)", m["user_id"], m["player_tracks"], db.now())
cdir = config.DATA / "matches" / str(cid)
shutil.rmtree(cdir, ignore_errors=True)
shutil.copytree(run, cdir / "run", ignore=shutil.ignore_patterns("clips"))
db.run("UPDATE matches SET video_path = ?, run_dir = ? WHERE id = ?", str(cdir / "video.mkv"), str(cdir / "run"), cid)
assert owner.post(f"/matches/{cid}/viewer/notes", json=draw).status_code == 200
assert owner.post(f"/matches/{cid}/viewer/voice", content=webm, headers={"content-type": "audio/webm"},
                  params={"t": t, "at": at, "dur": 3}).status_code == 200
assert any((cdir / "notes").iterdir())
assert housekeeping.delete_match(cid)
assert not db.one("SELECT 1 AS x FROM viewer_notes WHERE match_id = ?", cid) and not cdir.exists()
assert db.one("SELECT 1 AS x FROM viewer_notes WHERE match_id = ?", mid), "other matches' notes stay"
print("viewer test passed")
