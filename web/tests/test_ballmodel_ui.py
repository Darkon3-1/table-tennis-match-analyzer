"""Ball tracking model pages (app/routes_ballmodel.py): training-data counts from labels.jsonl (read incrementally),
the review page and its saves (JSON and plain form), undo, the evaluation-set mode, the frame image route (inside
data/ballmodel only), admin only, programs started only from this computer (subprocess.Popen is replaced: nothing
real is started), training status / evaluation / use-it switch.

python tests/test_ballmodel_ui.py <scratch_dir>      (fresh, synthetic data only)
"""
import json, os, shutil, sys, time
from pathlib import Path

scratch = Path(sys.argv[1]); shutil.rmtree(scratch, ignore_errors=True); scratch.mkdir(parents=True)
os.environ["TT_DATA"] = str(scratch / "data"); os.environ["TT_SESSION_SECRET"] = "test"
os.environ.update(TT_TESTING="1", TT_ALLOWED_HOSTS="testserver,mypc.tailnet.ts.net", TT_KEY_FILE=str(scratch / "secret.key"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2, numpy as np
from fastapi.testclient import TestClient
from app import config, db, main, routes_ballmodel as bm
from tt_fixtures import client_as, user

BM = config.DATA / "ballmodel"
bm.LOGS = scratch / "logs"                       # never the real web/logs


def jpeg(p, x, y):
    p.parent.mkdir(parents=True, exist_ok=True)
    im = np.full((72, 128, 3), 90, np.uint8)
    cv2.circle(im, (x, y), 3, (255, 255, 255), -1)
    assert cv2.imwrite(str(p), im)


def row(name, key, source, t, balls, maybe=(), neg=False):
    return {"key": key, "video": f"C:\\v\\{key}.mp4", "source": source, "t": t, "W": 128, "H": 72,
            "img": f"frames/{key}/{name}", "negative": neg, "balls": balls, "maybe": [list(m) for m in maybe]}


jpeg(BM / "auto/frames/k1/00001.000.jpg", 40, 30); jpeg(BM / "auto/frames/k1/00002.000.jpg", 60, 30)
jpeg(BM / "club/frames/c1/00003.000.jpg", 80, 40)
A = [row("00001.000.jpg", "k1", "tutorial", 1.0, [{"x": 40, "y": 30, "w": 6, "h": 6, "conf": 0.6, "how": "det"}], maybe=[(100, 20, 5, 5)]),
     row("00002.000.jpg", "k1", "tutorial", 2.0, [{"x": 60, "y": 30, "w": 6, "h": 6, "conf": 0.0, "how": "interp"}])]
C = [row("00003.000.jpg", "c1", "club", 3.0, [], neg=True)]
(BM / "auto/labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in A), encoding="utf-8")
(BM / "club/labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in C), encoding="utf-8")
(BM / "auto/done.txt").write_text("k1\nk0\n", encoding="utf-8")
(config.DATA / "outside.jpg").write_bytes((BM / "auto/frames/k1/00001.000.jpg").read_bytes())

c = TestClient(main.app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 50000)); c.post("/login/dev")
uid = db.one("SELECT id FROM users WHERE email = 'admin@localhost'")["id"]
player = client_as(user("player@example.com"))

# ---------------------------------------------------------------- 1. overview counts
assert 'href="/admin/ballmodel"' in c.get("/admin").text, "People page links to the ball model page"
r = c.get("/admin/ballmodel"); assert r.status_code == 200, r.text
d = bm.data_summary()
assert (d["frames"], d["ball"], d["neg"], d["how"]["det"], d["how"]["interp"]) == (3, 2, 1, 1, 1), d
assert d["by"]["tutorial"]["ball"] == 2 and d["by"]["club"]["neg"] == 1 and d["looked_at"]["auto"] == 2, d
assert "Labelling in progress" in r.text, "labels.jsonl just written"
for s in ("auto", "club"):
    os.utime(BM / s / "labels.jsonl", (time.time() - 600, time.time() - 600))
r = c.get("/admin/ballmodel")
assert "Not labelling right now" in r.text and "Privacy" not in r.text and "stay on this computer" in r.text
assert "No model trained yet" in r.text and "Not checked yet" in r.text and "Only 0 frames in the evaluation set" in r.text
# incremental read: a half-written line waits; the completed line is picked up
with open(BM / "auto/labels.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(row("00009.000.jpg", "k1", "tutorial", 9.0, [{"x": 5, "y": 5, "w": 6, "h": 6, "how": "still"}]))[:40])
assert len(bm.rows("auto")) == 2
with open(BM / "auto/labels.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(row("00009.000.jpg", "k1", "tutorial", 9.0, [{"x": 5, "y": 5, "w": 6, "h": 6, "how": "still"}]))[40:] + "\n")
assert len(bm.rows("auto")) == 3 and bm.data_summary()["how"]["still"] == 1
(BM / "auto/labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in A), encoding="utf-8")   # rewritten: read again
assert len(bm.rows("auto")) == 2
print("overview: ok")

# ---------------------------------------------------------------- 2. review page and saves
r = c.get("/admin/ballmodel/review"); assert r.status_code == 200
items = json.loads(r.text.split('id="bmr-items">')[1].split("</script>")[0])
assert [i["img"] for i in items][0] == "auto/frames/k1/00002.000.jpg", "filled-in gaps (interp) first"
assert len(items) == 3 and "0 of 3 checked" in r.text and 'name="act" value="ok"' in r.text
r = c.get("/admin/ballmodel/review?src=tutorial&how=det")
assert "0 of 1 checked" in r.text and "auto/frames/k1/00001.000.jpg" in r.text
r = c.post("/admin/ballmodel/review", json={"img": "auto/frames/k1/00002.000.jpg", "status": "confirmed", "eval": 1,
                                             "balls": [[61.04, 29.96, 6, 6], [500, 5, 6, 6], ["x", 1, 2, 3]], "exclude": []})
assert r.status_code == 200, r.text
j = r.json(); assert j["checked"] == 1 and j["total"] == 3 and "auto/frames/k1/00002.000.jpg" not in [i["img"] for i in j["items"]], j
rv = db.one("SELECT * FROM ball_reviews WHERE img = 'auto/frames/k1/00002.000.jpg'")
assert (rv["status"], json.loads(rv["balls"]), rv["eval"], rv["user_id"]) == ("confirmed", [[61.0, 30.0, 6.0, 6.0]], 1, uid), rv
r = c.post("/admin/ballmodel/review", data={"img": "auto/frames/k1/00001.000.jpg", "act": "skip", "eval": "1", "how": "det",
                                            "balls": "[[40, 30, 6, 6]]"}, follow_redirects=False)
assert r.status_code == 303 and r.headers["location"] == "/admin/ballmodel/review?how=det", r.headers
rv = db.one("SELECT * FROM ball_reviews WHERE img = 'auto/frames/k1/00001.000.jpg'")
assert (rv["status"], rv["balls"], rv["eval"]) == ("skip", None, 0), rv
r = c.post("/admin/ballmodel/review", data={"img": "club/frames/c1/00003.000.jpg", "act": "none", "eval": "1",
                                            "balls": "[[1, 2, 3, 4]]"}, follow_redirects=False)
assert r.status_code == 303
rv = db.one("SELECT * FROM ball_reviews WHERE img = 'club/frames/c1/00003.000.jpg'")
assert (rv["status"], rv["balls"], rv["eval"]) == ("confirmed", "[]", 1), rv
assert c.post("/admin/ballmodel/review", json={"img": "auto/frames/k1/nope.jpg", "status": "confirmed", "balls": []}).status_code == 404
assert c.post("/admin/ballmodel/review", json={"img": "auto/frames/k1/00001.000.jpg", "status": "maybe"}).status_code == 400
assert "3 of 3 checked" in c.get("/admin/ballmodel/review").text and "All frames here are checked" in c.get("/admin/ballmodel/review").text
d = bm.data_summary(); assert (d["confirmed"], d["skipped"], d["eval"], d["eval_club"]) == (2, 1, 2, 1), d
r = c.post("/admin/ballmodel/review/undo", json={"img": "club/frames/c1/00003.000.jpg"}); assert r.status_code == 200
assert db.one("SELECT 1 AS x FROM ball_reviews WHERE img = 'club/frames/c1/00003.000.jpg'") is None
r = c.get("/admin/ballmodel/review?mode=eval")
assert "Build the evaluation set" in r.text and "0 of 1 checked" in r.text and 'id="bmr-evalbox" checked' in r.text
assert json.loads(r.text.split('id="bmr-items">')[1].split("</script>")[0])[0]["img"] == "club/frames/c1/00003.000.jpg"
assert c.post("/admin/ballmodel/review", json={"img": "club/frames/c1/00003.000.jpg", "status": "skip"},
              headers={"origin": "https://evil.example"}).status_code == 403, "cross-site save refused"
print("review: ok")

# ---------------------------------------------------------------- 3. frame images: inside data/ballmodel only, JPEG only
r = c.get("/admin/ballmodel/img/auto/frames/k1/00001.000.jpg")
assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg" and r.content[:2] == b"\xff\xd8"
for bad in ("../app.db", "%2e%2e/app.db", "%2e%2e/outside.jpg", "auto/%2e%2e/%2e%2e/outside.jpg", "..%5Coutside.jpg",
            "auto%5C..%5C..%5Coutside.jpg", "auto/frames/k1/..%5C..%5C..%5C..%5Coutside.jpg", "C:/Windows/win.ini",
            "C:%5CWindows%5Cwin.ini", "%2Fetc%2Fpasswd", "/" + str(config.DATA / "outside.jpg").replace("\\", "/"),
            "auto/labels.jsonl", "auto/frames/k1/missing.jpg"):
    r = c.get("/admin/ballmodel/img/" + bad)
    assert r.status_code == 404 and r.headers.get("content-type") != "image/jpeg", (bad, r.status_code)
print("images: ok")

# ---------------------------------------------------------------- 4. admins only; programs only from this computer
for path in ("/admin/ballmodel", "/admin/ballmodel/review", "/admin/ballmodel/img/auto/frames/k1/00001.000.jpg"):
    assert player.get(path).status_code == 404, path
assert player.post("/admin/ballmodel/review", json={"img": "club/frames/c1/00003.000.jpg", "status": "skip"}).status_code == 404
for path in ("/admin/ballmodel/train", "/admin/ballmodel/evaluate", "/admin/ballmodel/use", "/admin/ballmodel/club/1"):
    assert player.post(path).status_code == 404, path

started = []


class FakePopen:
    def __init__(self, args, **kw):
        started.append((args, kw)); self.pid = os.getpid()     # a pid that is alive: the "program" keeps running


bm.subprocess.Popen = FakePopen
remote = TestClient(main.app, base_url="https://mypc.tailnet.ts.net", client=("100.64.0.9", 50011))
remote.cookies.set("tt_session", c.cookies.get("tt_session"))
assert remote.get("/admin/ballmodel").status_code == 200 and "only work in a" in remote.get("/admin/ballmodel").text
for path in ("/admin/ballmodel/train", "/admin/ballmodel/train/stop", "/admin/ballmodel/evaluate", "/admin/ballmodel/use",
             "/admin/ballmodel/club/1"):
    assert remote.post(path, data={"on": "1"}).status_code == 403, path
assert c.post("/admin/ballmodel/train", headers={"x-forwarded-for": "1.2.3.4"}).status_code == 403, "through a proxy"
assert remote.post("/admin/ballmodel/review", json={"img": "club/frames/c1/00003.000.jpg", "status": "skip"}).status_code == 200, \
    "checking frames works from a phone"
db.run("DELETE FROM ball_reviews WHERE img = 'club/frames/c1/00003.000.jpg'")
assert not started and not (BM / "train" / "stop").exists() and not (BM / "active.json").exists()
print("access: ok")

# ---------------------------------------------------------------- 5. club footage
vid = scratch / "videos" / "match one.mp4"; vid.parent.mkdir(parents=True); vid.write_bytes(b"not really a video")
mid = db.run("INSERT INTO matches (user_id, title, video_path, run_dir, created) VALUES (?, 'Club night', ?, '', ?)", uid, str(vid), time.time())
gone = db.run("INSERT INTO matches (user_id, title, video_path, run_dir, created, video_deleted) VALUES (?, 'Old one', ?, '', ?, 1)",
              uid, str(vid), time.time())
other = db.run("INSERT INTO matches (user_id, title, video_path, run_dir, created) VALUES (?, 'Not mine', ?, '', ?)",
               user("player@example.com"), str(vid), time.time())
r = c.get("/admin/ballmodel")
assert "Club night" in r.text and f'/admin/ballmodel/club/{mid}"' in r.text and "Old one" not in r.text and "Not mine" not in r.text
assert c.post(f"/admin/ballmodel/club/{gone}").status_code == 404 and c.post(f"/admin/ballmodel/club/{other}").status_code == 404
r = c.post(f"/admin/ballmodel/club/{mid}", follow_redirects=False); assert r.status_code == 303, r.text
args, kw = started[-1]
assert args[-7:] == [str(BM / "club"), "--videos-from", str(vid), "--windows", "20", "--candidates", "40"], args
assert args[-8].endswith("autolabel.py") and Path(kw["cwd"]) == config.ROOT and kw["stdin"] is bm.subprocess.DEVNULL
if sys.platform == "win32":
    assert kw["creationflags"] == 0x08 | 0x200 | 0x08000000, kw["creationflags"]
assert (bm.LOGS / "autolabel_club.log").exists()
r = c.get("/admin/ballmodel"); assert "Adding frames" in r.text and "Labelling in progress" in r.text
n = len(started); c.post(f"/admin/ballmodel/club/{mid}"); assert len(started) == n, "one match at a time"
key = __import__("hashlib").sha1(str(vid.resolve()).encode()).hexdigest()[:12]
(BM / "club/done.txt").write_text(key + "\n", encoding="utf-8")
(BM / "ui_procs.json").unlink()                                     # the labeller has finished
assert "Added &middot; 0 frames with the ball" in c.get("/admin/ballmodel").text
print("club footage: ok")

# ---------------------------------------------------------------- 6. training, evaluation, use it
assert "Start training" in c.get("/admin/ballmodel").text
r = c.post("/admin/ballmodel/train", follow_redirects=False); assert r.status_code == 303
args, kw = started[-1]; assert args[-2].endswith("train.py") and args[-1] == str(BM), args
assert (bm.LOGS / "ball_train.log").exists()
assert "Starting" in c.get("/admin/ballmodel").text
n = len(started); c.post("/admin/ballmodel/train"); assert len(started) == n, "already started"
(BM / "ui_procs.json").unlink()
T = BM / "train"; T.mkdir(parents=True, exist_ok=True)
def status(**kw):
    (T / "status.json").write_text(json.dumps(dict({"state": "training", "epoch": 3, "epochs": 10, "started": time.time() - 3600,
                                                    "updated": time.time(), "message": "loss 0.42", "model": None,
                                                    "metrics": {}}, **kw)), encoding="utf-8")
status()
r = c.get("/admin/ballmodel")
assert "round 3 of 10" in r.text and "width:30%" in r.text and "loss 0.42" in r.text and "Stop training" in r.text
r = c.post("/admin/ballmodel/train"); assert len(started) == n and "Training is already running" in r.text
status(updated=time.time() - 3600)
r = c.get("/admin/ballmodel"); assert "Not responding" in r.text and "60 minutes" in r.text and "Train again" in r.text
c.post("/admin/ballmodel/train/stop"); assert (T / "stop").exists()
c.post("/admin/ballmodel/train"); assert len(started) == n + 1 and not (T / "stop").exists(), "a stale run can be restarted"
(BM / "ui_procs.json").unlink()
# use it: refused without a model file
r = c.post("/admin/ballmodel/use", data={"on": "1"}); assert "no trained model yet" in r.text and not (BM / "active.json").exists()
model = T / "ball.onnx"; model.write_bytes(b"onnx")
status(state="done", epoch=10, model=str(model))
r = c.get("/admin/ballmodel"); assert "Finished" in r.text and 'role="switch" aria-checked="false"' in r.text
c.post("/admin/ballmodel/use", data={"on": "1"})
a = json.loads((BM / "active.json").read_text()); assert a["on"] is True and a["model"] == str(model) and a["since"] > 0
assert "The trained model finds the ball" in c.get("/admin/ballmodel").text
c.post("/admin/ballmodel/use", data={"on": "0"}); assert json.loads((BM / "active.json").read_text())["on"] is False
# evaluation
r = c.post("/admin/ballmodel/evaluate", follow_redirects=False); assert r.status_code == 303
assert started[-1][0][-2].endswith("evaluate.py") and (bm.LOGS / "ball_eval.log").exists()
assert "Checking" in c.get("/admin/ballmodel").text
(BM / "ui_procs.json").unlink()
(BM / "eval.json").write_text(json.dumps({"when": time.time(), "n_frames": 52, "n_balls": 47, "model_path": str(model),
    "classical": {"precision": 0.61, "recall": 0.38, "f1": 0.47, "ms_per_frame": 4.2},
    "model": {"precision": 0.93, "recall": 0.88, "f1": 0.9, "ms_per_frame": 31.0}}), encoding="utf-8")
r = c.get("/admin/ballmodel")
assert "Found the ball" in r.text and "38%" in r.text and "88%" in r.text and "39%" in r.text and "7%" in r.text and "31 ms" in r.text, r.text
print("training / evaluation / use: ok")

# a newer model that checked WORSE: switching back on keeps the chosen one, the page says so, and the newer model is
# only used when asked for explicitly; the round count never reads "16 of 15"
good = T / "good.onnx"; good.write_bytes(b"onnx"); newer = T / "newer.onnx"; newer.write_bytes(b"onnx")
for mp, rec, play in ((good, 0.8, 0.79), (newer, 0.72, 0.73)):
    (BM / f"eval_{mp.stem}.json").write_text(json.dumps({"model_path": str(mp), "model": {"recall": rec, "recall_in_play": play,
                                                         "found": 80, "false_alarms": 10}}), encoding="utf-8")
(BM / "active.json").write_text(json.dumps({"on": True, "model": str(good), "since": time.time()}), encoding="utf-8")
status(state="done", epoch=16, epochs=15, model=str(newer))
r = c.get("/admin/ballmodel").text
assert "In use: <b>good</b>" in r and "Newer: <b>newer</b>" in r and "did not do better" in r and "Use the newer model anyway" in r
assert "round 15 of 15" in r and "16 of 15" not in r
c.post("/admin/ballmodel/use", data={"on": "0"}); c.post("/admin/ballmodel/use", data={"on": "1"})
assert json.loads((BM / "active.json").read_text())["model"] == str(good), "switching back on keeps the chosen model"
c.post("/admin/ballmodel/use", data={"on": "1", "newest": "1"})
assert json.loads((BM / "active.json").read_text())["model"] == str(newer)
print("model choice: ok")
print("ball model UI test passed")
