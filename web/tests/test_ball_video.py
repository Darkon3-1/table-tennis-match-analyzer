"""Whole-video ball pieces of plan rows 3.4-3.8 (Nov 2026), on synthetic data only:
the size gate floor and the colour test (ball_model.py), the size sanity check, fixed spots pooled over a camera
set-up, held balls that need a hand, two-spot "flights", play stretches from the scan, bounces from the shape of a
flight, the model's crop, and the worker's ball command.

python tests/test_ball_video.py <scratch_dir>
"""
import json, math, os, sys
from pathlib import Path

import cv2
import numpy as np

scratch = Path(sys.argv[1]); scratch.mkdir(parents=True, exist_ok=True)
WEB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WEB / "pipeline"))
import ball, ball_model                                  # noqa: E402


def cand(x, y, conf=0.8, r=5.0, col="orange"):
    return (float(x), float(y), r, conf, col, 2 * r, conf >= 0.5, (0.0, 0.0), None)


# --- 3.6 colour: pale orange on a white wall is orange; a dark door lock and a white ball are not
assert ball_model.colour_of(7, 104, 170, 13) == "orange", "pale orange ball on a white wall (match 11)"
assert ball_model.colour_of(10, 166, 228, 22) == "orange"
assert ball_model.colour_of(15, 53, 68, 21) == "white", "door lock: dark"
assert ball_model.colour_of(14, 80, 255, 130) == "white", "cream ball against a saturated background (match 8)"
assert ball_model.colour_of(0, 0, 240, 5) == "white"
assert ball_model.colour_of(176, 120, 200, 10) == "orange", "hue wraps at 180"
print("colour: ok")


# --- 3.4 the size gate never assumes a ball smaller than the model's training size
class Fake(ball_model.ModelDetector):
    def __init__(self):
        self.size, self.conf, self.mode, self.ball_px, self.frames = 320, 0.2, "auto", 14.0, 1

    def boxes(self, img):
        return [(100.0, 100.0, 16.0, 16.0, 0.8), (200.0, 100.0, 90.0, 60.0, 0.6)]     # a ball, a racket


img = np.full((300, 300, 3), 200, np.uint8)
cs = Fake().candidates(ball.Detector("auto", 14), img, img, 3.2)     # a wrong table said "3 px"
assert len(cs) == 1 and abs(cs[0][0] - 100) < 1 and len(cs[0]) == 9, cs
print("size gate: ok")


# --- 3.4 expected size: a homography that disagrees with the player's size by more than 2x is not used
class Dense:
    def __init__(self, h):
        self.h = h

    def height(self, t, tol=0.2):
        return self.h


tab = {"shots": [{"t0": 0, "t1": 100, "polygon": [[0, 0], [10, 0], [10, 10]], "scale_from": "homography",
                  "px_per_cm": 0.5, "conf": 0.9}]}
assert abs(ball.expected_ball_px(tab, Dense(400), 5) - 4 * 400 / 165) < 0.01, "towel homography (2 px) ignored"
tab["shots"][0]["px_per_cm"] = 2.5
assert abs(ball.expected_ball_px(tab, Dense(400), 5) - 10.0) < 0.01, "an agreeing homography is used"
assert abs(ball.expected_ball_px(tab, Dense(None), 5) - 10.0) < 0.01, "a sure table without a player"
print("expected size: ok")

# --- 3.5 fixed spots over a whole camera set-up: a door lock seen in 40% of frames is one; a flying ball, a ball
# held at a different place each serve, and a lock in another camera set-up are not
rng = np.random.default_rng(3)
frames = []
for i in range(400):
    t = i * 0.25
    cs = []
    if i % 5 < 2:
        cs.append(cand(88 + rng.normal(0, 0.3), 337 + rng.normal(0, 0.3), 0.89))     # the lock, 40% of frames
    cs.append(cand(300 + 37 * (i % 9), 200 + 11 * (i % 7)))                         # a ball in play
    if i % 40 < 6:
        cs.append(cand(500 + 3 * (i // 40) * 7, 400 + (i % 40), 0.7))               # held for a serve, moving
    frames.append((t, cs))
two = {"shots": [{"t0": 0, "t1": 100, "polygon": [[0, 0], [1, 0], [1, 1]]},
                 {"t0": 100, "t1": 200, "polygon": [[0, 0], [1, 0], [1, 1]]}]}
fx = ball.fixture_map(frames, 10.0, two)
spots = [(x, y) for su, ss in fx.items() for x, y, _ in ss]
assert len(spots) == 1 and math.hypot(spots[0][0] - 88, spots[0][1] - 337) < 3 and 0 in fx, fx
fixed = ball.at_fixture(fx, two, 10.0)
assert fixed(5.0, (90, 336)) and not fixed(5.0, (300, 200)) and not fixed(150.0, (88, 337)), "per set-up"
assert abs(ball.measured_ball_px(frames, fixed) - 10.0) < 0.01
print("fixed spots: ok")

# --- 3.5 held balls: kept with a hand or when travelling; never at a fixed spot or still in nobody's hand
D = 10.0
still = [(i / 30, [cand(400, 300, 0.8)]) for i in range(12)]
slow = [(i / 30, [cand(400 + 0.5 * i, 300, 0.8)]) for i in range(12)]
assert not ball.held_chains(still, D, lambda t: [], lambda t, p: False, lambda t, p: False), "still, no hand"
assert len(ball.held_chains(slow, D, lambda t: [], lambda t, p: True, lambda t, p: False)) == 1, "in a hand"
assert not ball.held_chains(slow, D, lambda t: [], lambda t, p: True, lambda t, p: True), "at a fixed spot"
toss = [(i / 30, [cand(400, 300 - 4 * i, 0.8)]) for i in range(12)]
assert len(ball.held_chains(toss, D, lambda t: [], lambda t, p: False, lambda t, p: False)) == 1, "a toss travels"
print("held balls: ok")

# --- 3.5 two fixed things detected in turn are not a flight
alt = [(i / 30, 463.0 if i % 2 else 405.0, 290.0 if i % 2 else 444.0, 5.0, 0.8, "white", True, (0.0, 0.0))
       for i in range(8)]
assert not ball.moving(alt, D)[0]
fly = [(i / 30, 100.0 + 30 * i, 300.0 - 5 * i, 5.0, 0.8, "white", True, (0.0, 0.0)) for i in range(8)]
assert ball.moving(fly, D)[0]
print("two-spot flights: ok")

# --- 3.7 play stretches from the scan: live (moving, not fixed) detections; a fixed lock alone is no play
scan = []
for i in range(200):
    t = 100 + i * 0.25
    cs = [cand(88, 337, 0.9)]
    if 20 <= i < 40 or 120 <= i < 130:
        cs.append(cand(300 + 60 * (i % 5), 250 + 20 * (i % 3), 0.7))
    scan.append((t, cs))
fx2 = {-1: [(88.0, 337.0, 1.0)]}
st, n = ball.play_stretches(scan, D, ball.at_fixture(fx2, None, D), t0=100, t1=150)
assert len(st) == 2 and n == 30, (st, n)
assert abs(st[0][0] - (105 - 1.5)) < 0.01 and abs(st[0][1] - (109.75 + 1.0)) < 0.01, st
print("play stretches: ok")

# --- 3.8 bounces from the flight's shape: falling, a bounce at 0.30 s (with 2 frames lost to blur), rising
g = 900.0


def y_at(t):
    return 200 + 0.5 * g * t * t if t <= 0.3 else 240.5 - 230 * (t - 0.3) + 0.5 * g * (t - 0.3) ** 2


pts = [(round(i / 30, 4), 300 + 200 * i / 30, y_at(i / 30), 5.0) for i in range(0, 19) if i not in (9, 10)]
b = ball.trajectory_bounces(pts, D)
assert len(b) == 1 and abs(b[0][0] - 0.3) <= 0.04 and b[0][4][1] < 0 < b[0][3][1], b
one = [(round(i / 30, 4), 300 + 200 * i / 30, 200 + 0.5 * g * (i / 30) ** 2 - 150 * i / 30, 5.0) for i in range(19)]
assert not ball.trajectory_bounces(one, D), "one parabola: no bounce"
print("trajectory bounces: ok")

# --- 3.7 the model's crop: one tile instead of two for a 720p play area at 1.54x; never when it saves nothing
assert ball.model_crop((297, 66, 804, 487), 1280, 720, 1.54)[2] * 1.54 <= 1280
assert ball.model_crop((100, 66, 1100, 487), 1280, 720, 1.54) == (0, 0, 1280, 720)
assert ball.table_sure({"shots": [{"t0": 0, "t1": 9, "polygon": [[0, 0]], "conf": 0.8, "corners_visible": 4}]}, 1, 2)
assert not ball.table_sure({"shots": [{"t0": 0, "t1": 9, "polygon": [[0, 0]], "conf": 0.4, "corners_visible": 4}]}, 1, 2)
print("crop: ok")

# --- worker: the trained model on a long video searches the whole video's play
os.environ["TT_DATA"] = str(scratch / "data"); os.environ.setdefault("TT_SESSION_SECRET", "test")
os.environ.update(TT_TESTING="1", TT_KEY_FILE=str(scratch / "secret.key"))
sys.path.insert(0, str(WEB))
from app import config, worker                         # noqa: E402
bm = config.DATA / "ballmodel"; (bm / "models").mkdir(parents=True, exist_ok=True)
model = bm / "models" / "m.onnx"; model.write_bytes(b"x")
(bm / "active.json").write_text(json.dumps({"on": True, "model": str(model)}))
run = scratch / "run"; run.mkdir(exist_ok=True)
(run / "detect_meta.json").write_text(json.dumps({"duration": 600}))
cmd = worker._ball_cmd({}, {}, str(run), "v.mp4", "auto", "right")
assert cmd[cmd.index("--windows") + 1] == "rally" and cmd[-6:-4] == ["--detector", "model"], cmd
(run / "detect_meta.json").write_text(json.dumps({"duration": 60}))
assert worker._ball_cmd({}, {}, str(run), "v.mp4", "auto", "right")[4] == "all"
(bm / "active.json").write_text(json.dumps({"on": False, "model": str(model)}))
(run / "detect_meta.json").write_text(json.dumps({"duration": 600}))
assert worker._ball_cmd({}, {}, str(run), "v.mp4", "auto", "right")[4] == "strokes", "classical: around the strokes"
print("worker: ok")
print("ball whole-video pieces: all ok")
