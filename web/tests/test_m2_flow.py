"""M2 integration test on a real clip: upload -> detect -> gallery -> pick -> confirm grid -> full measurement.

python tests/test_m2_flow.py <scratch_dir> <source_video> <start_s> <dur_s> <ref_run> <ref_track_ids>
The clip is cut into <scratch_dir> (stream copy; the source is only read). The "user" picks the gallery
track that best matches the reference signature from <ref_run> (a run where the player was confirmed).
"""
import json, os, subprocess, sys
from pathlib import Path

scratch, src, start, dur, ref_run, ref_ids = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6]
scratch.mkdir(parents=True, exist_ok=True)
os.environ["TT_DATA"] = str(scratch / "data"); os.environ["TT_SESSION_SECRET"] = "test"
os.environ.update(TT_TESTING="1", TT_ALLOWED_HOSTS="testserver,mypc.tailnet.ts.net", TT_KEY_FILE=str(scratch / "secret.key"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from fastapi.testclient import TestClient
from app import db, main, worker

clip = scratch / "clip.mkv"
if not clip.exists():
    subprocess.run(["ffmpeg", "-v", "error", "-ss", start, "-t", dur, "-i", src, "-c", "copy", str(clip)], check=True)
data = clip.read_bytes()
c = TestClient(main.app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 50000))
c.post("/login/dev")
s = c.post("/api/uploads", data={"filename": "clip.mkv", "size": len(data)}).json()
off = 0
while off < len(data):
    off = c.put(f"/api/uploads/{s['id']}?offset={off}", content=data[off:off + s["chunk"]]).json()["received"]
mid = c.post(f"/api/uploads/{s['id']}/complete", data={"title": "flow test", "dry_run": 1}).json()["match"]


def drain():
    while (j := worker.next_job()):
        worker.run_job(j)
        print(f"  {j['step']}: {db.one('SELECT status FROM jobs WHERE id = ?', j['id'])['status']}", flush=True)


drain()
m = db.one("SELECT * FROM matches WHERE id = ?", mid)
assert m["status"] == "awaiting_selection", m["status"]
gal = json.loads((Path(m["run_dir"]) / "gallery.json").read_text())
ref_rows = [json.loads(l) for l in open(Path(ref_run) / "detections.jsonl", encoding="utf-8")]
ids = {int(x) for x in ref_ids.split(",")}
ref = np.mean([r["sig"] for r in ref_rows if r["tid"] in ids], 0); ref /= np.linalg.norm(ref)
sigs = worker._track_sigs(m["run_dir"])
best = max(gal, key=lambda g: float(sigs[g["tid"]] @ ref / np.linalg.norm(sigs[g["tid"]])))
print("picked gallery #", best["n"], "track", best["tid"])
assert c.post(f"/matches/{mid}/select", data={"me": best["tid"]}, follow_redirects=False).status_code == 303
assert c.post(f"/matches/{mid}/select", data={"me": best["tid"]}).status_code == 409, "second selection refused"
drain()
m = db.one("SELECT * FROM matches WHERE id = ?", mid)
assert m["status"] == "awaiting_confirm", m["status"]
assert c.get(f"/matches/{mid}").status_code == 200
assert c.get(f"/matches/{mid}/file/cand.jpg").status_code in (200, 404)
assert c.post(f"/matches/{mid}/confirm", follow_redirects=False).status_code == 303
drain()
m = db.one("SELECT * FROM matches WHERE id = ?", mid)
print("final status:", m["status"])
assert m["status"] == "measured", m["status"]
run = Path(m["run_dir"])
classes = json.loads((run / "classes.json").read_text())
print(f"{len(classes)} strokes classified;", sum(1 for x in run.glob('frames/s_*.jpg')), "stroke sheets")
assert db.one("SELECT appearance FROM profiles WHERE user_id = ?", m["user_id"])["appearance"] is None, \
    "dry run must not save the appearance profile"
r = c.get(f"/matches/{mid}/strokes"); assert r.status_code == 200 and "measurements" in r.text
t0 = classes[0]["t"]
r = c.get(f"/matches/{mid}/clip", params={"t": t0}); assert r.status_code == 200 and r.headers["content-type"] == "video/mp4"
assert c.get(f"/matches/{mid}/clip", params={"t": 1.234}).status_code == 404, "clips only at detected strokes"
assert c.get(f"/matches/{mid}/file/s_{t0:.2f}.jpg").status_code == 200
q = json.loads((run / "quality.json").read_text())
print("footage check:", q["summary"]); print("  tips:", q["tips"])
assert q["ok"] and q["view"] in ("S", "D", "F", "B") and 0 <= q["judgeable_estimate"] <= 1
assert "Footage check" in c.get(f"/matches/{mid}").text
assert c.get("/camera").status_code == 200 and "racket-arm side" in c.get("/camera").text
print("M2 flow test passed")
