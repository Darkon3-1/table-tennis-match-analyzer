"""Ball / table groundwork test on a synthetic clip: an orange ball bouncing twice on a blue table.

python tests/test_ball.py <scratch_dir>     (from web/; draws its own video with OpenCV + ffmpeg, never a real match)
Checks table.py (polygon), ball.py (detections, one trajectory, the bounces) and that ball_features.py,
racket.py, rallies_auto.py and serves.py run on a run folder without pose data.
"""
import json, math, subprocess, sys
from pathlib import Path

import cv2
import numpy as np

scratch = Path(sys.argv[1]); scratch.mkdir(parents=True, exist_ok=True)
PIPE = Path(__file__).resolve().parent.parent / "pipeline"
run = scratch / "run"; run.mkdir(exist_ok=True)
W, H, FPS, N = 640, 360, 30, 54
TABLE = (100, 200, 540, 300)            # x0, y0, x1, y1 of the table top


def ball_at(i):
    """Ball centre at frame i: moves right at 330 px/s, falls with 'gravity', bounces on the table top (y = 262)."""
    t = i / FPS
    x = 110 + 330 * t
    g, y0, vy0, floor = 1400.0, 120.0, 0.0, 262.0
    tb = []
    while True:                          # piecewise parabolas with 0.75 restitution
        a = 0.5 * g; b = vy0; c = y0 - floor
        disc = b * b - 4 * a * c
        tt = (-b + math.sqrt(disc)) / (2 * a)
        if t <= tt or len(tb) > 5:
            return x, y0 + vy0 * t + 0.5 * g * t * t, tb
        t -= tt
        vy0 = -0.75 * (vy0 + g * tt)
        y0 = floor
        tb.append(tt + (sum(tb) if tb else 0))


rng = np.random.default_rng(1)
bg = np.full((H, W, 3), 128, np.uint8)
bg = cv2.add(bg, rng.integers(0, 25, (H, W, 3), dtype=np.uint8))
x0, y0, x1, y1 = TABLE
cv2.rectangle(bg, (x0, y0), (x1, y1), (190, 110, 30), -1)          # blue top (BGR)
cv2.rectangle(bg, (x0, y0), (x1, y1), (245, 245, 245), 2)          # white edge lines
cv2.line(bg, (x0, (y0 + y1) // 2), (x1, (y0 + y1) // 2), (235, 235, 235), 1)   # centre line
cv2.rectangle(bg, (300, 330), (330, 352), (0, 140, 255), -1)       # a static orange box: must be ignored
vid = scratch / "synthetic_ball.mp4"
truth = []
enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                        "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(vid)],
                       stdin=subprocess.PIPE)
for i in range(N):
    im = bg.copy()
    bx, by, _ = ball_at(i)
    truth.append((i / FPS, bx, by))
    cv2.circle(im, (int(round(bx)), int(round(by))), 5, (0, 128, 255), -1, cv2.LINE_AA)
    enc.stdin.write(im.tobytes())
enc.stdin.close(); assert enc.wait() == 0
bounces_true = ball_at(N - 1)[2]
json.dump({"video": str(vid), "W": W, "H": H, "fps": FPS, "duration": N / FPS}, open(run / "detect_meta.json", "w"))
json.dump([], open(run / "strokes.json", "w"))


def step(*args):
    r = subprocess.run([sys.executable, str(PIPE / args[0]), str(run), *args[1:]], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    assert r.returncode == 0, f"{args[0]} failed:\n{r.stdout}\n{r.stderr[-2000:]}"
    return r.stdout.strip()


print(step("table.py"))
tb = json.load(open(run / "table.json", encoding="utf-8"))
assert len(tb["shots"]) == 1, tb["shots"]
sh = tb["shots"][0]
P = np.array(sh["polygon"])
corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
err = max(min(np.linalg.norm(P - c, axis=1)) for c in corners)
assert len(P) == 4 and err < 8, f"table polygon {P.tolist()} (corner error {err:.1f} px)"
assert sh["centre_line"] and sh["conf"] >= 0.5, sh

print(step("ball.py", "--ball-px", "10"))
rows = [json.loads(l) for l in open(run / "ball.jsonl", encoding="utf-8")]
tr = json.load(open(run / "ball_tracks.json", encoding="utf-8"))
found = errs = 0
for r in rows:
    tt, bx, by = min(truth, key=lambda q: abs(q[0] - r["t"]))
    if r["x"] is not None:
        found += 1
        errs = max(errs, math.hypot(r["x"] - bx, r["y"] - by))
assert found >= 0.8 * len(rows), f"ball found in only {found}/{len(rows)} frames"
assert errs < 4, f"ball position off by {errs:.1f} px"
assert tr["colour"] == "orange", tr["colour"]
assert all(abs(p[1] - 315) > 20 or abs(p[2] - 341) > 15 for t in tr["tracks"] for p in t["points"]), \
    "the static orange box was taken for the ball"
bounces = [e for t in tr["tracks"] for e in t["bounces"]]
seen = [tb_ for tb_ in bounces_true if tb_ < (N - 3) / FPS]
for b in seen:
    assert any(abs(e["t"] - b) <= 0.07 and e["on_table"] for e in bounces), \
        f"bounce at {b:.3f} s not found: {[(e['t'], e['kind']) for t in tr['tracks'] for e in t['events']]}"
assert len(bounces) <= len(seen) + 1, f"extra bounces: {bounces}"

for mod in ("ball_features.py", "racket.py", "rallies_auto.py", "serves.py"):
    print(step(mod))
ra = json.load(open(run / "rallies_auto.json", encoding="utf-8"))
assert ra["rallies"] and all(r["outcome"] in ("unknown", "won", "lost") for r in ra["rallies"]), ra

# rallies are points built from the player's strokes (pipeline/points.py, version 2), not from ball tracks alone:
# a ball "seen" all 60 s (other tables) no longer makes one 60 s rally; the strokes' 5 bursts make 5 points
run = scratch / "run_split"; run.mkdir(exist_ok=True)
pts = [[round(0.1 * i, 2), 300.0 + (i % 40) * 5, 200.0, 4.0] for i in range(601)]
json.dump({"frames": 1800, "frames_with_ball": 601, "tracks": [{"id": 0, "t0": 0.0, "t1": 60.0, "n": len(pts),
                                                                "points": pts, "events": []}]},
          open(run / "ball_tracks.json", "w"))
bursts = [3.0, 14.0, 26.0, 37.5, 49.0]
json.dump([{"t": round(b + 1.4 * k, 2)} for b in bursts for k in range(4)], open(run / "strokes.json", "w"))
print(step("rallies_auto.py"))
rs = json.load(open(run / "rallies_auto.json", encoding="utf-8"))["rallies"]
assert len(rs) == len(bursts), rs
assert all(a["t1"] < b["t0"] for a, b in zip(rs, rs[1:])), "points never overlap"
print(step("serves.py"))         # one serve per point at most, and no crash
sv = json.load(open(run / "serves.json", encoding="utf-8"))["serves"]
assert len(sv) <= len(bursts), sv
print("rallies from the player's strokes: ok")
print(f"ok: table corners within {err:.1f} px, ball in {found}/{len(rows)} frames (max error {errs:.1f} px), "
      f"{len(bounces)} bounce(s) found of {len(seen)}")
