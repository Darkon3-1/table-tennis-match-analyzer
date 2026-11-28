"""Worker reliability: retry after a failure, a crashing job doesn't stop the worker, AI step only queued when
models are chosen, atomic job claim, single-instance lock, resume of half-written JSONL files, and no fake
stroke peaks from wrist/elbow switching.

python tests/test_reliability.py <scratch_dir>      (fresh folder; no video or model needed)
"""
import json, os, subprocess, sys, threading
from pathlib import Path

scratch = Path(sys.argv[1]); scratch.mkdir(parents=True, exist_ok=True)
os.environ["TT_DATA"] = str(scratch / "data")
os.environ["TT_SESSION_SECRET"] = "test"
os.environ.update(TT_TESTING="1", TT_ALLOWED_HOSTS="testserver,mypc.tailnet.ts.net", TT_KEY_FILE=str(scratch / "secret.key"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient
from app import config, db, main, worker

c = TestClient(main.app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 50000))
assert c.post("/login/dev", follow_redirects=False).status_code == 303
uid = db.one("SELECT id FROM users ORDER BY id LIMIT 1")["id"]
OK_CMD = [sys.executable, "-c", "print('fine')"]
FAIL_CMD = [sys.executable, "-c", "import sys; print('boom: usage limit reached'); sys.exit(1)"]
orig_cmd_for = worker.cmd_for


def new_match(steps, status="processing"):
    t = db.now()
    mid = db.run("INSERT INTO matches (user_id, title, video_path, run_dir, status, created) VALUES (?, 'rel', '', ?, ?, ?)",
                 uid, str(scratch / "run"), status, t)
    for s in steps:
        db.run("INSERT INTO jobs (match_id, step, created, updated) VALUES (?, ?, ?, ?)", mid, s, t, t)
    return mid


def jobs(mid):
    return [(j["step"], j["status"]) for j in db.all_("SELECT step, status FROM jobs WHERE match_id = ? ORDER BY id", mid)]


def drain():
    while (j := worker.next_job()):
        worker.run_job(j)


# 1. a failed step blocks the steps behind it (they stop looking busy), is shown with its log, and Retry resumes it
mid = new_match(["classify", "frames", "summary"])
worker.cmd_for = lambda step, m, prof: FAIL_CMD if step == "frames" else OK_CMD
drain()
assert jobs(mid) == [("classify", "done"), ("frames", "failed"), ("summary", "blocked")], jobs(mid)
assert db.one("SELECT status FROM matches WHERE id = ?", mid)["status"] == "failed: frames"
assert worker.next_job() is None, "nothing runnable while the match is failed"
page = c.get(f"/matches/{mid}").text
assert f"/matches/{mid}/retry" in page and "boom: usage limit reached" in page
worker.cmd_for = lambda step, m, prof: OK_CMD
assert c.post(f"/matches/{mid}/retry", follow_redirects=False).status_code == 303
assert jobs(mid) == [("classify", "done"), ("frames", "queued"), ("summary", "queued")]
assert db.one("SELECT status FROM matches WHERE id = ?", mid)["status"] == "processing"
drain()
assert jobs(mid) == [("classify", "done"), ("frames", "done"), ("summary", "done")], jobs(mid)
# 2. no AI models chosen: the match stops at 'measured' (no doomed ai job); with models, ai is queued
assert db.one("SELECT status FROM matches WHERE id = ?", mid)["status"] == "measured"
db.run("INSERT INTO ai_connections (user_id, kind, secret_enc, expires, created) VALUES (?, 'api_key', 'x', 0, 0)", uid)
mid2 = new_match(["summary"])
drain()
assert jobs(mid2) == [("summary", "done")] and not worker.ai_ready(uid)
db.run("UPDATE ai_connections SET models = ? WHERE user_id = ?",
       json.dumps({"classify": "m", "judge": "m", "report": "m"}), uid)
assert worker.ai_ready(uid)
mid3 = new_match(["summary"])
worker.cmd_for = lambda step, m, prof: FAIL_CMD if step == "ai" else OK_CMD
drain()
assert jobs(mid3) == [("summary", "done"), ("ai", "failed")], jobs(mid3)
# ... a failed ai step can be retried from the report page's "Re-analyse" too, and then chains into the report
worker.cmd_for = lambda step, m, prof: OK_CMD
assert c.post(f"/matches/{mid3}/rerun/analysis", follow_redirects=False).status_code == 303
drain()
assert jobs(mid3) == [("summary", "done"), ("ai", "done"), ("report", "done")], jobs(mid3)
assert db.one("SELECT status FROM matches WHERE id = ?", mid3)["status"] == "reported"
print("retry after failure: ok")

# 3. a job that crashes the worker code (missing program, broken cmd) is marked failed; the loop carries on
mid4 = new_match(["detect", "gallery"])
worker.cmd_for = lambda step, m, prof: ["no-such-program-xyz"]
j = worker.next_job(); worker.run_job(j)          # must not raise
row = db.one("SELECT status, log FROM jobs WHERE id = ?", j["id"])
assert row["status"] == "failed" and "worker error" in row["log"], row
assert jobs(mid4) == [("detect", "failed"), ("gallery", "blocked")]
worker.cmd_for = orig_cmd_for
print("crashing job contained: ok")

# 4. atomic claim: many workers racing for one job -> exactly one gets it
mid5 = new_match(["strokes"])
got, barrier = [], threading.Barrier(6)


def racer(i):
    barrier.wait()
    j = worker.claim_job(f"test:{i}")
    if j:
        got.append(j)


ts = [threading.Thread(target=racer, args=(i,)) for i in range(6)]
[t.start() for t in ts]; [t.join() for t in ts]
assert len(got) == 1, got
assert worker.claim_job("test:late") is None
r = db.one("SELECT status, worker FROM jobs WHERE id = ?", got[0]["id"])
assert r["status"] == "running" and r["worker"] == got[0]["worker"]
# a running job with a fresh heartbeat on another host is left alone; a stale one is re-queued
db.run("UPDATE jobs SET worker = 'otherhost:1', updated = ? WHERE id = ?", db.now(), got[0]["id"])
worker.requeue_orphans()
assert db.one("SELECT status FROM jobs WHERE id = ?", got[0]["id"])["status"] == "running"
db.run("UPDATE jobs SET updated = ? WHERE id = ?", db.now() - 3600, got[0]["id"])
worker.requeue_orphans()
assert db.one("SELECT status FROM jobs WHERE id = ?", got[0]["id"])["status"] == "queued"
db.run("DELETE FROM jobs WHERE match_id = ?", mid5)
# one worker per machine
lk = worker.single_instance_lock(scratch / "worker.lock")
assert lk is not None and worker.single_instance_lock(scratch / "worker.lock") is None
lk.close()
print("atomic claim: ok")

# 5. JSONL resume: half-written last line, partial last frame, track ids not reused, unfinished dense segments
sys.path.insert(0, str(config.PIPELINE))
import detect, dense

d = scratch / "resume"; d.mkdir(exist_ok=True)
det = d / "detections.jsonl"
rows = [{"t": 0.0, "tid": 1}, {"t": 0.0, "tid": 2}, {"t": 0.25, "tid": 7}, {"t": 0.5, "tid": 1}]
det.write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"t": 0.5, "tid": 2, "box": [1, 2', encoding="utf-8")
t_resume, off = detect.resume_point(det)
assert t_resume == 0.5 and off == 8, (t_resume, off)
kept = [json.loads(l) for l in det.read_text(encoding="utf-8").splitlines()]
assert [r["t"] for r in kept] == [0.0, 0.0, 0.25] and det.read_text().endswith("\n")

out, marker = d / "dense.jsonl", d / "dense_done.json"
key = {"segs": [[0, 1], [2, 3]], "fps": 30, "imgsz": 480}
out.write_text(json.dumps({"seg": 0, "t": 0.1}) + "\n" + json.dumps({"seg": 1, "t": 2.1}) + "\n" + '{"seg": 1, "t"',
               encoding="utf-8")
marker.write_text(json.dumps({"key": key, "done": [0]}))
assert dense.resume_state(out, marker, key) == {0}
assert [json.loads(l)["seg"] for l in out.read_text().splitlines()] == [0], "only the finished segment is kept"
assert dense.resume_state(out, marker, dict(key, fps=60)) == set() and out.read_text() == "", "settings changed"
print("jsonl resume: ok")

# 6. strokes: a still player whose wrist confidence flickers around the threshold gives no fake strokes,
#    while a real fast swing is still found
def kp_frame(wx, wy, wc, ex, ey):
    k = [[500, 300, 0.9]] * 17
    k = [list(p) for p in k]
    k[5], k[6] = [480, 300, 0.9], [520, 300, 0.9]
    k[11], k[12], k[13], k[14] = [485, 450, 0.9], [515, 450, 0.9], [485, 550, 0.9], [515, 550, 0.9]
    k[8] = [ex, ey, 0.9]; k[10] = [wx, wy, wc]
    return k


sd = scratch / "strokes"; sd.mkdir(exist_ok=True)
lines = []
for i in range(120):                     # 4 s at 30 fps, standing still; wrist 60 px from the elbow
    t = round(i / 30, 3)
    wc = 0.5 if (i // 2) % 2 else 0.2    # wrist confidence flickers around 0.35
    lines.append({"seg": 0, "t": t, "box": [400, 250, 600, 650], "conf": 0.9, "kp": kp_frame(600, 380, wc, 540, 380)})
(sd / "dense.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
cmd = [sys.executable, str(config.PIPELINE / "strokes.py"), str(sd), "--min-speed", "1.5"]
subprocess.run(cmd, check=True, capture_output=True)
assert json.loads((sd / "strokes.json").read_text()) == [], "flicker must not make strokes"
for i in range(50, 56):                  # a real swing: the wrist travels 0.9 body heights in 0.2 s
    x = 600 - 60 * (i - 50)
    lines[i]["kp"] = kp_frame(x, 380, 0.9, 540 - 20 * (i - 50), 380)
for i in range(56, 120):
    lines[i]["kp"] = kp_frame(240, 380, 0.9, 420, 380)
(sd / "dense.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
subprocess.run(cmd, check=True, capture_output=True)
st = json.loads((sd / "strokes.json").read_text())
assert len(st) == 1 and 1.6 < st[0]["t"] < 1.9, st
print("stroke peaks: ok")
print("reliability: all ok")

# portrait phone video: stored sideways with a rotation flag; sizes must be the upright ones (2026-11-18 iPhone bug)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
import detect as _detect
src, rot = scratch / "rot_src.mp4", scratch / "rot90.mp4"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=duration=1:size=320x240:rate=30",
                "-pix_fmt", "yuv420p", str(src)], check=True)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-display_rotation", "90", "-i", str(src), "-c", "copy", str(rot)], check=True)
assert _detect.probe(src)[:2] == (320, 240) and _detect.probe(rot)[:2] == (240, 320), (_detect.probe(src), _detect.probe(rot))
print("portrait video sizes: ok")
