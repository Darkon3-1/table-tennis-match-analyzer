"""Ball detector training pieces (no real training, no GPU): ballmodel/train.py dataset building (scale to the
model's ball size, crops, labels inside the crop, reviews win over auto labels, evaluation and 'skip' frames and
unchecked pool frames left out, room fixtures and wrongly coloured 'balls' blurred out), ballmodel/evaluate.py
scoring, the worker switching ball.py to the trained model (active.json), and pipeline/ball_model.py's tiling,
merging and colour.

python tests/test_ballmodel.py <scratch_dir>      (fresh, synthetic data only)
"""
import json, math, os, shutil, sqlite3, sys, time
from pathlib import Path

scratch = Path(sys.argv[1]); shutil.rmtree(scratch, ignore_errors=True); scratch.mkdir(parents=True)
os.environ["TT_DATA"] = str(scratch / "data"); os.environ["TT_SESSION_SECRET"] = "test"
os.environ.update(TT_TESTING="1", TT_KEY_FILE=str(scratch / "secret.key"))
WEB = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(WEB), str(WEB / "ballmodel"), str(WEB / "pipeline")]
import cv2, numpy as np
from app import config, db, worker
import train, evaluate
import ball_model

BM = config.DATA / "ballmodel"
db.init() if hasattr(db, "init") else None
from fastapi.testclient import TestClient
from app import main
TestClient(main.app)                                    # creates the schema (ball_reviews included)


def frame(path, balls, colour=(235, 235, 235), size=(720, 1280)):
    im = np.zeros(size + (3,), np.uint8) + 60
    for x, y, r in balls:
        cv2.circle(im, (x, y), r, colour, -1)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), im)


# --- dataset: 2 videos, a sign at a fixed spot in every moment, a green racket, a reviewed frame, eval, skip, pool
rows = []
for v in range(2):
    key = f"vid{v}"
    for m in range(6):                                  # 6 separate moments (> 3 s apart)
        t = 10.0 * m
        img = f"frames/{key}/{t:09.3f}.jpg"
        balls = [(300 + 40 * m, 400, 7)]                # the real ball moves around
        frame(BM / "auto" / img, balls + [(1000, 100, 9)])                     # + the wall sign, always there
        rows.append({"key": key, "video": f"C:/v{v}.mp4", "source": "tutorial", "t": t, "W": 1280, "H": 720,
                     "img": img, "negative": False, "maybe": [[50, 50, 12, 12]],
                     "balls": [{"x": 300 + 40 * m, "y": 400, "w": 14, "h": 14, "conf": 0.6, "how": "det"},
                               {"x": 1000, "y": 100, "w": 18, "h": 18, "conf": 0.3, "how": "det"}]})
# a green racket the teacher called a ball
g = "frames/vid0/0099.000.jpg"
frame(BM / "auto" / g, [(600, 300, 8)]); im = cv2.imread(str(BM / "auto" / g)); cv2.circle(im, (200, 200), 12, (40, 200, 40), -1)
cv2.imwrite(str(BM / "auto" / g), im)
rows.append({"key": "vid0", "video": "C:/v0.mp4", "source": "tutorial", "t": 99.0, "W": 1280, "H": 720, "img": g,
             "negative": False, "maybe": [], "balls": [{"x": 600, "y": 300, "w": 16, "h": 16, "conf": 0.5, "how": "det"},
                                                      {"x": 200, "y": 200, "w": 24, "h": 24, "conf": 0.4, "how": "det"}]})
(BM / "auto" / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n{half a line")
# club: a pool frame (unchecked), an eval frame, a skipped frame, a reviewed frame
club = []
for i, name in enumerate(("pool", "eval", "skip", "rev")):
    img = f"frames/c/{name}.jpg"; frame(BM / "club" / img, [(640, 360, 6)])
    club.append({"key": "c", "video": "C:/club.mp4", "source": "club", "t": 100.0 * i, "W": 1280, "H": 720, "img": img,
                 "negative": False, "pool": name == "pool", "maybe": [],
                 "balls": [{"x": 900, "y": 500, "w": 12, "h": 12, "conf": 0.3, "how": "det"}]})
(BM / "club" / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in club) + "\n")
con = sqlite3.connect(config.DATA / "app.db")
for img, st, balls, ev in (("club/frames/c/eval.jpg", "confirmed", [[640, 360, 12, 12]], 1),
                           ("club/frames/c/skip.jpg", "skip", None, 0),
                           ("club/frames/c/rev.jpg", "confirmed", [[640, 360, 12, 12]], 0)):
    con.execute("INSERT INTO ball_reviews (img, status, balls, eval, user_id, updated) VALUES (?, ?, ?, ?, 1, ?)",
                (img, st, json.dumps(balls) if balls is not None else None, ev, time.time()))
con.commit(); con.close()

got = {r[2]: (r[3], r[5]) for r in train.frames_from(BM)}
assert "club/frames/c/eval.jpg" not in got and "club/frames/c/skip.jpg" not in got, "eval and skipped frames never train"
assert "club/frames/c/pool.jpg" not in got, "random pool frames only once checked"
assert got["club/frames/c/rev.jpg"] == ([[640, 360, 12, 12]], True), "a review replaces the auto boxes"
fx = train.fixtures(train.frames_from(BM))
assert any(abs(x - 1000) < 5 and abs(y - 100) < 5 for x, y, _ in fx["vid0"]), fx
assert not any(abs(x - 300) < 60 and abs(y - 400) < 5 for x, y, _ in fx["vid0"]), "a moving ball is not a fixture"
img = cv2.imread(str(BM / "auto" / g))
assert train.ball_coloured(img, (600, 300, 16, 16)) and not train.ball_coloured(img, (200, 200, 24, 24))
orange = np.zeros((40, 40, 3), np.uint8); cv2.circle(orange, (20, 20), 8, (0, 128, 255), -1)
assert train.ball_coloured(orange, (20, 20, 16, 16)), "orange balls are balls"

yaml, n, n_rev = train.build(BM, max_frames=100)
assert n_rev == 1 and n["dropped_fixture"] >= 10 and n["dropped_colour"] == 1, n
labels = list((BM / "train" / "dataset" / "labels").rglob("*.txt"))
assert labels and n["train"] + n["val"] == len(labels)
for f in labels:
    for line in f.read_text().splitlines():
        c, x, y, w, h = map(float, line.split())
        assert c == 0 and 0 <= x <= 1 and 0 <= y <= 1 and 0 < w < 0.2 and 0 < h < 0.2, (f.name, line)
        # the ball was scaled to ~BALL_PX (with jitter 0.75-1.35)
        assert 0.7 * train.BALL_PX <= w * train.CROP <= 1.4 * train.BALL_PX + 4, (f.name, w * train.CROP)
ims = list((BM / "train" / "dataset" / "images").rglob("*.jpg"))
assert all(cv2.imread(str(p)).shape[:2] == (train.CROP, train.CROP) for p in ims)
# the cap keeps club + reviewed frames and spreads the rest over videos
rnd = __import__("random").Random(0)
capped = train.cap(train.frames_from(BM), 6, rnd)
assert len(capped) == 6 and sum(1 for x in capped if x[0] == "club") == 1 and {x[1]["key"] for x in capped} >= {"vid0", "vid1"}
print("dataset: ok")

# --- evaluate.score: found / false alarm / missed
rows_e = [{"t": 1.0, "H": 720, "truth": [[100, 100, 12, 12]]}, {"t": 2.0, "H": 720, "truth": [[300, 300, 12, 12]]},
          {"t": 3.0, "H": 720, "truth": []}, {"t": 4.0, "H": 720, "truth": [[500, 500, 12, 12]]}]
pred = [{"t": 1.0, "x": 104, "y": 98}, {"t": 2.0, "x": 600, "y": 300}, {"t": 3.0, "x": 50, "y": 50}, {"t": 4.0, "x": None, "y": None}]
rows_e[0]["held"] = True                                # a ball in a hand: counted apart as not in play
s = evaluate.score(rows_e, pred, 60)
assert s == {"found": 1, "alarms": 2, "with_ball": 3, "tracked": 3, "in_play": 2, "found_in_play": 0}, s
sm = evaluate.summary(s, 1.0, 100)
assert sm["recall"] == round(1 / 3, 3) and sm["precision"] == round(1 / 3, 3) and sm["ms_per_frame"] == 10.0
assert sm["recall_in_play"] == 0.0 and sm["in_play"] == 2
print("evaluate: ok")

# --- worker: the trained model only when switched on and its file exists
(BM).mkdir(parents=True, exist_ok=True)
assert worker.active_ball_model() is None
model = BM / "models" / "ball-x.onnx"; model.parent.mkdir(exist_ok=True); model.write_bytes(b"x")
(BM / "active.json").write_text(json.dumps({"on": False, "model": str(model)}))
assert worker.active_ball_model() is None
(BM / "active.json").write_text(json.dumps({"on": True, "model": str(model)}))
assert worker.active_ball_model() == str(model)
run = scratch / "run"; run.mkdir(); (run / "detect_meta.json").write_text(json.dumps({"duration": 30}))
cmd = worker._ball_cmd({}, {}, str(run), "v.mp4", "auto", "right")
assert cmd[-6:] == ["--detector", "model", "--model", str(model), "--fps", "30"], cmd
(BM / "active.json").write_text(json.dumps({"on": True, "model": str(BM / "models" / "gone.onnx")}))
assert "--detector" not in worker._ball_cmd({}, {}, str(run), "v.mp4", "auto", "right"), "a missing model falls back"
print("worker: ok")

# --- ball_model: tiles cover the frame, boxes merged across tile seams, racket-sized boxes dropped, colour
class Fake(ball_model.ModelDetector):
    def __init__(self):
        self.size, self.conf, self.mode, self.ball_px = 320, 0.2, "auto", 14.0
        self.calls = []

    def _run(self, tile, top=50):
        self.calls.append(tile.shape)
        # a ball wherever the tile has a bright pixel
        ys, xs = np.nonzero(tile[..., 0] > 200)
        if not len(xs):
            return np.zeros((0, 5), np.float32)
        return np.array([[xs.mean(), ys.mean(), 14, 14, 0.9]], np.float32)

f = Fake()
img = np.zeros((500, 900, 3), np.uint8); cv2.circle(img, (290, 150), 6, (255, 255, 255), -1)   # on a tile seam
b = f.boxes(img)
assert len(b) == 1 and abs(b[0][0] - 290) < 2 and abs(b[0][1] - 150) < 2, b
assert len(f.calls) >= 6 and all(c == (320, 320, 3) for c in f.calls), f.calls
hsv = cv2.cvtColor(np.full((10, 10, 3), (0, 128, 255), np.uint8), cv2.COLOR_BGR2HSV)
assert f.colour(hsv, 5, 5) == "orange"
hsv = cv2.cvtColor(np.full((10, 10, 3), (235, 235, 235), np.uint8), cv2.COLOR_BGR2HSV)
assert f.colour(hsv, 5, 5) == "white"
print("ball_model: ok")

# --- model mode tracking: confident detections that don't fly (a ball held for a serve) become a 'held' chain;
# a lone confident blip and anything already part of a flight do not
import ball
D = 14.0
c = lambda x, y, conf: (x, y, 7.0, conf, "white", 14.0, conf >= 0.5, (0.0, 0.0))
dets = [(i / 60, [c(100 + 0.5 * i, 200, 0.8), c(400 + 30 * i, 300, 0.9)] + ([c(700, 50, 0.9)] if i == 3 else []))
        for i in range(8)]
flight = {i / 60: [(400 + 30 * i, 300)] for i in range(8)}          # the fast ball is a flight already
ch = ball.held_chains(dets, D, lambda t: flight.get(t, []))
assert len(ch) == 1 and len(ch[0]) == 8 and all(abs(q[1] - 100) < 5 and q[2] == 200 for q in ch[0]), ch
assert not ball.held_chains([(t, [c(x, y, 0.3) for x, y, *_ in cs]) for t, cs in dets], D, lambda t: []),     "unsure detections never make a held chain"
print("held balls: ok")

# --- physics: two pieces of one parabola with a blurred gap are joined (no event at the join) and the gap filled;
# a piece that turns sharply (a hit) is not joined
g = 600.0                                                            # px/s^2 in the picture
fl = lambda t: (100 + 400 * t, 300 - 200 * t + 0.5 * g * t * t)
pt = lambda t: (round(t, 4),) + fl(t) + (6.0, 0.8, "white", True, (0.0, 0.0))
a_ = [pt(i / 60) for i in range(0, 8)]; b_ = [pt(i / 60) for i in range(14, 22)]        # 6 frames missing
hit = [(round(i / 60, 4), 100 + 400 * (21 / 60) - 300 * (i / 60 - 21 / 60), 300.0, 6.0, 0.8, "white", True, (0.0, 0.0))
       for i in range(30, 38)]
m_ = ball.merge_smooth([a_, b_, hit], 12.0)
assert len(m_) == 2 and len(m_[0]) == 16, [len(x) for x in m_]
times = [round(i / 60, 4) for i in range(0, 40)]
f_ = ball.fill_gaps(m_[0], times)
assert [q[0] for q in f_] == [round(i / 60, 4) for i in range(8, 14)], f_
assert all(math.hypot(q[1] - fl(q[0])[0], q[2] - fl(q[0])[1]) < 2.0 for q in f_), "filled on the parabola"
assert not ball.fill_gaps(m_[0], [0.5, 0.9]), "never past the ends"
print("physics: ok")
# --- quiet strokes from the ball (strokes_ball.py + strokes.py --extra) and the ball step's activity windows
import subprocess
qr = scratch / "quiet"; qr.mkdir()
(qr / "detect_meta.json").write_text(json.dumps({"W": 1280, "H": 720, "fps": 30, "duration": 6, "video": "x.mp4"}))
with open(qr / "dense.jsonl", "w") as f:
    for i in range(180):                                  # 6 s at 30 fps, standing; the racket wrist sways slowly,
        t = i / 30                                        # with one fast swing at 4.0 s (found from the pose)
        kp = np.zeros((17, 3)); kp[:, 2] = 0.9
        for j, (x, y) in {0: (640, 220), 1: (630, 210), 2: (650, 210), 5: (600, 280), 6: (680, 280), 11: (610, 400),
                          12: (670, 400), 13: (610, 480), 14: (670, 480), 7: (590, 340), 8: (690, 340), 9: (590, 380)}.items():
            kp[j, :2] = (x, y)
        wx = 720 + 25 * math.sin(2 * math.pi * 0.8 * t) + (180 * math.exp(-((t - 4.0) / 0.06) ** 2))
        kp[10, :2] = (wx, 380)
        f.write(json.dumps({"t": round(t, 4), "kp": kp.tolist(), "box": [580, 200, 700, 560]}) + chr(10))
(qr / "ball_tracks.json").write_text(json.dumps({"tracks": [{"events": [
    {"t": 1.5, "x": 740, "y": 382, "kind": "hit"},          # at the racket hand: a quiet stroke
    {"t": 2.6, "x": 300, "y": 300, "kind": "hit"},          # far from the player: the opponent's hit
    {"t": 4.0, "x": 900, "y": 380, "kind": "hit"},          # the fast swing, already a stroke
    {"t": 3.0, "x": 735, "y": 385, "kind": "bounce"}]}]}))  # a bounce is not a hit
P = str(WEB / "pipeline")
subprocess.run([sys.executable, P + "/strokes.py", str(qr), "--min-speed", "1.5"], check=True, capture_output=True)
base = json.loads((qr / "strokes.json").read_text())
assert len(base) == 1 and abs(base[0]["t"] - 4.0) < 0.15, base
r = subprocess.run([sys.executable, P + "/strokes_ball.py", str(qr), "--min-speed", "1.5"], capture_output=True, text=True)
assert r.returncode == 0, r.stderr
st = json.loads((qr / "strokes.json").read_text())
assert len(st) == 2 and abs(st[0]["t"] - 1.5) < 0.05 and st[0]["found_by"] == "ball" and st[1]["found_by"] == "pose", st
assert st[0]["measures"]["contact"] is not None, "a stroke found from the ball gets the same measurements"
assert json.loads((qr / "strokes_ball.json").read_text()) == [1.5, 4.0]
act = ball.windows_from_activity(qr, 0, 6)
assert any(a <= 4.0 <= b for a, b in act) and sum(b - a for a, b in act) < 4, act
print("quiet strokes from the ball: ok")
# --- camera check (quality.py): no "racket arm hidden" tip when the camera faces the player (opponent's end)
def player_run(name, front):
    d = scratch / name; d.mkdir()
    (d / "detect_meta.json").write_text(json.dumps({"W": 1280, "H": 720, "fps": 60, "duration": 10}))
    with open(d / "player.jsonl", "w") as f:
        for i in range(40):
            kp = np.zeros((17, 3)); kp[:, 2] = 0.9
            if front:   # both eyes, nose between the shoulders, shoulders fairly wide (diagonal view from the front)
                pts = {0: (634, 220), 1: (626, 212), 2: (642, 212), 5: (605, 280), 6: (665, 280), 11: (612, 400), 12: (660, 400)}
            else:       # side-on, facing image-left, the far eye hidden: a right-hander's racket arm away from the camera
                pts = {0: (600, 220), 1: (606, 212), 2: (612, 212), 5: (620, 280), 6: (668, 280), 11: (625, 400), 12: (660, 400)}
                kp[2, 2] = 0.2
            for j, (x, y) in pts.items():
                kp[j, :2] = (x, y)
            for j, y in ((13, 480), (14, 480), (15, 560), (16, 560)):
                kp[j, :2] = (630, y)
            f.write(json.dumps({"t": i / 4, "kp": kp.tolist(), "box": [590, 200, 690, 570]}) + chr(10))
    (d / "detections.jsonl").write_text("".join(json.dumps({"t": i / 4, "box": [590, 200, 690, 570]}) + chr(10) for i in range(40)))
    subprocess.run([sys.executable, str(WEB / "pipeline" / "quality.py"), str(d), "--hand", "right"], capture_output=True)
    return json.loads((d / "quality.json").read_text())
qf, qs = player_run("q_front", True), player_run("q_side", False)
assert qf["facing_camera_share"] >= 0.9 and not qf["racket_arm_far_side"] and not any("racket-arm side" in t for t in qf["tips"]), qf
assert qs["facing_camera_share"] < 0.3 and qs["racket_arm_far_side"] and any("racket-arm side" in t for t in qs["tips"]), qs
print("camera tip: ok")
print("ball model training pieces: all ok")
