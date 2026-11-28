"""M1 smoke test: dev login, chunked + resumed upload, match creation, access control, worker steps.

python tests/test_m1.py <scratch_dir>     (from web/; uses a synthetic video, never a real match)
"""
import os, subprocess, sys
from pathlib import Path

scratch = Path(sys.argv[1]); scratch.mkdir(parents=True, exist_ok=True)
os.environ["TT_DATA"] = str(scratch / "data")
os.environ["TT_SESSION_SECRET"] = "test"
os.environ.update(TT_TESTING="1", TT_ALLOWED_HOSTS="testserver,mypc.tailnet.ts.net", TT_KEY_FILE=str(scratch / "secret.key"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient
from app import db, main, worker

vid = scratch / "synthetic.mp4"
if not vid.exists():
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=3:size=640x360:rate=30",
                    "-pix_fmt", "yuv420p", str(vid)], check=True)
data = vid.read_bytes()

c = TestClient(main.app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 50000))
assert c.get("/", follow_redirects=False).status_code == 303, "anonymous user must be redirected to login"
assert c.post("/login/dev", follow_redirects=False).status_code == 303
assert TestClient(main.app).get("/camera").status_code == 200, "camera guide is public"
assert c.get("/").status_code == 200

# chunked upload with an interruption: send the first half, start again, the server says where to resume
s = c.post("/api/uploads", data={"filename": "synthetic.mp4", "size": len(data)}).json()
half = len(data) // 2
assert c.put(f"/api/uploads/{s['id']}?offset=0", content=data[:half]).json()["received"] == half
s2 = c.post("/api/uploads", data={"filename": "synthetic.mp4", "size": len(data)}).json()
assert s2["id"] == s["id"] and s2["received"] == half, "re-selecting the same file must resume"
r = c.put(f"/api/uploads/{s['id']}?offset=0", content=data[:half])
assert r.status_code == 409 and r.json()["received"] == half, "wrong offset must be refused with the resume point"
assert c.put(f"/api/uploads/{s['id']}?offset={half}", content=data[half:]).json()["received"] == len(data)
done = c.post(f"/api/uploads/{s['id']}/complete", data={"title": "Synthetic test", "dry_run": 1}).json()
mid = done["match"]
m = db.one("SELECT * FROM matches WHERE id = ?", mid)
assert Path(m["video_path"]).read_bytes() == data, "stored video must equal the upload"
assert c.get(f"/matches/{mid}").status_code == 200
assert c.get(f"/matches/{mid}/file/..%2Fapp.db").status_code == 404, "only whitelisted files may be served"

# another user cannot see the match
db.run("INSERT INTO users (email, role, created) VALUES ('other@x', 'player', ?)", db.now())
other = db.one("SELECT id FROM users WHERE email = 'other@x'")["id"]
c2 = TestClient(main.app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 50001))
c2.post("/login/dev")
with c2:
    pass
# simulate the other user's session by direct check of the ownership helper
try:
    main.own_match(db.one("SELECT * FROM users WHERE id = ?", other), mid)
    raise AssertionError("other user could access the match")
except Exception as e:
    assert getattr(e, "status_code", None) == 404

# non-localhost dev login is refused
c3 = TestClient(main.app, base_url="http://127.0.0.1:8765", client=("192.168.1.50", 50002))
assert c3.post("/login/dev", follow_redirects=False).status_code == 403

# worker: the steps before the picture screen (main.STEPS_BEFORE_SELECT) on the synthetic video (no people -> empty
# gallery, still succeeds)
for _ in range(len(main.STEPS_BEFORE_SELECT)):
    j = worker.next_job()
    assert j, "expected a queued job"
    worker.run_job(j)
    print(j["step"], db.one("SELECT status FROM jobs WHERE id = ?", j["id"])["status"])
st = c.get(f"/api/matches/{mid}/status").json()
print("match status:", st["status"])
assert all(x["status"] == "done" for x in st["jobs"]), st
# invitations: admin invites, revokes; a revoked user's session stops working at once
assert c.get("/admin").status_code == 200
assert c.post("/admin/invite", data={"email": "coach@example.com", "role": "coach"}, follow_redirects=False).status_code == 303
cu = db.one("SELECT * FROM users WHERE email = 'coach@example.com'")
assert cu and cu["role"] == "coach" and cu["invited"] == 1
assert c.post("/admin/invite", data={"email": "not-an-email", "role": "coach"}).status_code == 400
assert c.post("/admin/revoke", data={"uid": cu["id"]}, follow_redirects=False).status_code == 303
assert db.one("SELECT invited FROM users WHERE id = ?", cu["id"])["invited"] == 0
assert main.user(type("R", (), {"session": {"uid": cu["id"]}})()) is None, "revoked user must lose access"
assert c.get("/auth/google").status_code == 404, "Google sign-in route must be off until configured"
print("M1 smoke test passed")
