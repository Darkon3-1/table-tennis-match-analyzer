"""Points, servers and serves from both players' strokes (pipeline/points.py, rallies_auto.py, serves.py).

python tests/test_points.py <scratch_dir>     (from web/; synthetic run folders only, no video, no AI)
Checks: points from both players' confirmed strokes (an AI-rejected stroke is not a hit), the server from who hit
first when both are followed, the receiver's pass-back before a serve kept out of the point, the serve/receive pose
score, an even case giving server null, the toss from one ball track at the free hand (a static spot's jitter is not a
toss), and the ball-only fallback without any strokes.
"""
import json, subprocess, sys
from pathlib import Path

import numpy as np

scratch = Path(sys.argv[1]); scratch.mkdir(parents=True, exist_ok=True)
WEB = Path(__file__).resolve().parent.parent
PIPE = WEB / "pipeline"
sys.path.insert(0, str(PIPE))
import points  # noqa: E402

LWR, RWR = 9, 10


def pose(t, x0=300.0, free_up=0.0, racket_dx=0.0):
    """A standing person (box height 300 px) at x0; the free (left) wrist raised by free_up body heights."""
    kp = np.zeros((17, 3)); kp[:, 2] = 0.9
    kp[:, 0] = x0; kp[:, 1] = np.linspace(110, 390, 17)
    kp[5] = [x0 - 30, 160, 0.9]; kp[6] = [x0 + 30, 160, 0.9]         # shoulders
    kp[11] = [x0 - 20, 260, 0.9]; kp[12] = [x0 + 20, 260, 0.9]       # hips
    kp[15] = [x0 - 35, 390, 0.9]; kp[16] = [x0 + 35, 390, 0.9]       # ankles: a ready stance
    kp[LWR] = [x0 - 40, 250 - 300 * free_up, 0.9]
    kp[RWR] = [x0 + 40 + racket_dx, 250, 0.9]
    return {"seg": 0, "t": round(t, 3), "box": [x0 - 60, 100, x0 + 60, 400], "conf": 0.9, "kp": kp.tolist()}


def W(p, obj):
    p.write_text(json.dumps(obj), encoding="utf-8")


def jsonl(p, rows):
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def step(run, *args):
    r = subprocess.run([sys.executable, str(PIPE / args[0]), str(run), *args[1:]], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", cwd=str(PIPE))
    assert r.returncode == 0, f"{args[0]} failed:\n{r.stdout}\n{r.stderr[-2000:]}"
    return r.stdout.strip()


# ---- run 1: both players followed for 60 s
run = scratch / "run_both"; run.mkdir(exist_ok=True)
W(run / "detect_meta.json", {"W": 1280, "H": 720, "fps": 30, "duration": 60})
mine = [5.0, 6.9, 16.4, 18.2, 24.0, 40.0]               # 24.0 = picking up the ball (AI-rejected)
opp = [5.9, 7.8, 13.0, 15.5, 17.3]                       # 13.0 = passing the ball back before the serve at 15.5
W(run / "strokes.json", [{"t": t, "peak_speed": 2.0} for t in mine])
W(run / "classes_final.json", [{"t": t, "side": "FH", "family": "drive", "is_stroke": t != 24.0, "by": "ai"}
                               for t in mine])
W(run / "strokes_opp.json", [{"t": t, "peak_speed": 2.0} for t in opp])
ts = np.arange(0, 60, 1 / 30)
jsonl(run / "dense.jsonl", [pose(t) for t in ts])
jsonl(run / "dense_opp.jsonl", [pose(t, x0=900) for t in ts])
W(run / "dense_done.json", {"key": {"segs": [[0, 60]]}, "done": [0]})
W(run / "dense_done_opp.json", {"key": {"segs": [[0, 60]]}, "done": [0]})

res = points.build(run)
pts = res["points"]
starts = [round(p["t0"], 2) for p in pts]
assert 5.0 in starts and 15.5 in starts and 13.0 in starts, starts
assert not any(h["t"] == 24.0 for p in pts for h in p["hit_list"]), "an AI-rejected stroke became a hit"
p1 = next(p for p in pts if p["t0"] == 5.0)
assert [h["by"] for h in p1["hit_list"]] == ["player", "opponent", "player", "opponent"], p1["hit_list"]
assert p1["p_player"] > 0.6 and p1["serve_t"] == 5.0 and p1["receive"]["t"] == 5.9, p1
p2 = next(p for p in pts if p["t0"] == 15.5)
assert p2["server"] == "opponent" and p2["serve_t"] == 15.5 and p2["receive"] == {"t": 16.4, "by": "player"}, p2
print(step(run, "rallies_auto.py"))
ra = json.loads((run / "rallies_auto.json").read_text(encoding="utf-8"))
assert ra["version"] == 2 and ra["source"] == "hits" and ra["opp_followed"], ra
r1 = next(r for r in ra["rallies"] if r["t0"] == 5.0)
assert r1["hits"] == 4 and r1["last_hitter"] == "opponent" and r1["server"] == "player", r1
print(step(run, "serves.py"))
sv = json.loads((run / "serves.json").read_text(encoding="utf-8"))["serves"]
s1 = next(s for s in sv if s["t"] == 5.0)
s2 = next(s for s in sv if s["t"] == 15.5)
assert s1["server"] == "player" and s2["server"] == "opponent" and s1["conf"] > 0.3, (s1, s2)
assert s1["toss"] is None and s1["legal_toss"] is None, "no ball, no toss"

# ---- serve or receive from the pose (only the player followed)
f_serve = {"free_rise": 0.4, "peak_speed": 3.0, "racket_moving": 0.5, "walk": 0.6, "stance": 0.2}
f_recv = {"free_rise": 0.02, "peak_speed": 1.5, "racket_moving": 0.05, "walk": 0.05, "stance": 0.45}
assert points.serve_score(f_serve) > 1.0 and points.serve_score(f_recv) < -1.0
assert points.serve_score(None) == 0.0
d = points._dense(run / "dense.jsonl")
f = points.pose_features(d, {"t": 30.0, "peak_speed": 2.0})
assert f and f["free_rise"] < 0.01 and f["walk"] < 0.01, f      # a still person: no toss, no walk

# ---- run 2: only the player followed, a toss with the free hand before 10.0, a still wait before 20.0
run = scratch / "run_one"; run.mkdir(exist_ok=True)
W(run / "detect_meta.json", {"W": 1280, "H": 720, "fps": 30, "duration": 30})
W(run / "strokes.json", [{"t": 10.0, "peak_speed": 3.0}, {"t": 20.0, "peak_speed": 1.5}])
rows = []
for t in np.arange(0, 30, 1 / 30):
    up = 0.35 * max(0.0, 1 - abs(t - 9.6) / 0.4) if 9.0 <= t <= 10.0 else 0.0     # free hand up and down
    dx = 40 * np.sin(t * 12) if 8.0 <= t <= 9.4 else 0.0                         # racket hand busy before serving
    rows.append(pose(t, free_up=up, racket_dx=dx))
jsonl(run / "dense.jsonl", rows)
W(run / "dense_done.json", {"key": {"segs": [[0, 30]]}, "done": [0]})
# the ball: tossed straight up from the free hand (x 260, y 250) at 9.3-9.7 s, and a static spot jittering 0.5 px
toss = [[round(9.3 + i / 30, 4), 260.0, 250.0 - 12 * i + 0.5 * i * i, 4.0] for i in range(20)]
static = [[round(8.6 + i / 30, 4), 262.0, 252.0 + 0.5 * (i % 2), 4.0] for i in range(40)]
W(run / "ball_tracks.json", {"frames": 900, "frames_with_ball": 58, "tracks": [
    {"id": 1, "t0": 9.3, "t1": 9.9, "n": len(toss), "points": toss, "events": []},
    {"id": 2, "t0": 8.6, "t1": 9.9, "n": len(static), "points": static, "events": []}]})
pts = points.build(run, use_alternation=False)["points"]
assert len(pts) == 2 and pts[0]["llr"] > 0.5 and pts[1]["llr"] < -0.5, [(p["t0"], p["llr"], p["why"]) for p in pts]
assert pts[1]["serve_t_estimated"] and abs(pts[1]["serve_t"] - (20.0 - points.RECEIVE_DELAY_S)) < 1e-6, pts[1]
print(step(run, "rallies_auto.py"))
print(step(run, "serves.py", "--player-height-cm", "170"))
sv = json.loads((run / "serves.json").read_text(encoding="utf-8"))["serves"]
assert sv[0]["server"] == "player" and sv[0]["toss"], sv[0]
tz = sv[0]["toss"]
assert tz["vertical"] and tz["scale_from"] == "your height" and 25 < tz["height_cm"] < 60, tz   # ~80 px / 300 px * 170
assert sv[0]["legal_toss"] and sv[0]["legal_toss"]["ok"], sv[0]
assert sv[1]["server"] == "opponent" and sv[1]["t_estimated"] and sv[1]["toss"] is None, sv[1]
step(run, "serves.py")                   # no table and no height: the toss is seen but "couldn't measure"
sv = json.loads((run / "serves.json").read_text(encoding="utf-8"))["serves"]
assert sv[0]["toss"]["height_cm"] is None and sv[0]["legal_toss"] is None, sv[0]

# ---- even evidence: server null, not a guess
pts_even = [{"t0": 0.0, "t1": 1.0, "llr": 0.0}]
assert abs(points.decode(pts_even)[0] - 0.5) < 1e-6

# ---- no strokes at all: the old ball-only rallies, no serves
run = scratch / "run_ball"; run.mkdir(exist_ok=True)
W(run / "detect_meta.json", {"W": 640, "H": 360, "fps": 30, "duration": 12})
W(run / "strokes.json", [])
pts_b = [[round(0.1 * i, 2), 300.0 + i, 200.0, 4.0] for i in range(60)]
W(run / "ball_tracks.json", {"frames": 360, "frames_with_ball": 60, "tracks": [
    {"id": 0, "t0": 0.0, "t1": 6.0, "n": 60, "points": pts_b, "events": []}]})
print(step(run, "rallies_auto.py"))
ra = json.loads((run / "rallies_auto.json").read_text(encoding="utf-8"))
assert ra["source"] == "ball" and len(ra["rallies"]) == 1 and ra["rallies"][0]["outcome"] == "unknown", ra
print(step(run, "serves.py"))
assert json.loads((run / "serves.json").read_text(encoding="utf-8"))["serves"] == []
print("ok: points from both players, servers, pass-back kept out, pose score, toss from one track, ball fallback")
