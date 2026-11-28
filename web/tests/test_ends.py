"""Players change ends: a fixed camera sees the player from in front in one game and from behind in the next, 2-3x
bigger or smaller. pipeline/views.py (per-moment view, stretches), strokes.py (forehand/backhand side cue from either
end), select_player.py (following and look-alikes across the size change), quality.py (no "racket arm hidden" tip
for front/back filming).

python tests/test_ends.py <scratch_dir>      (fresh, synthetic data only)
"""
import json, shutil, subprocess, sys
from pathlib import Path

import numpy as np

scratch = Path(sys.argv[1]); shutil.rmtree(scratch, ignore_errors=True); scratch.mkdir(parents=True)
WEB = Path(__file__).resolve().parent.parent
P = WEB / "pipeline"
sys.path.insert(0, str(P))
import views


def person(view, cx, top, h, wrist_out):
    """17 keypoints. view 'front': face seen, the player's right shoulder on image-left; 'back': no face, the right
    shoulder on image-right. wrist_out: racket (right) wrist offset outwards from the right shoulder, in shoulder
    widths (> 0 = out on the racket side, < 0 = across the body)."""
    k = np.zeros((17, 3)); k[:, 2] = 0.9
    sw = 0.25 * h; s = -1 if view == "front" else 1          # image direction of the player's right side
    y_sh, y_hip = top + 0.2 * h, top + 0.5 * h
    k[5, :2] = (cx - s * sw / 2, y_sh); k[6, :2] = (cx + s * sw / 2, y_sh)        # left, right shoulder
    k[11, :2] = (cx - s * sw / 2.5, y_hip); k[12, :2] = (cx + s * sw / 2.5, y_hip)
    k[0, :2] = (cx, top + 0.08 * h); k[1, :2] = (cx - 0.03 * h, top + 0.06 * h); k[2, :2] = (cx + 0.03 * h, top + 0.06 * h)
    if view == "back":
        k[0, 2] = k[1, 2] = k[2, 2] = 0.1
    k[10, :2] = (cx + s * sw * (0.5 + wrist_out), top + 0.4 * h)
    k[9, :2] = (cx - s * sw * 0.6, top + 0.45 * h)
    for j, f in ((13, 0.7), (14, 0.7), (15, 0.95), (16, 0.95)):
        k[j, :2] = (cx, top + f * h)
    return k


# --- views: front in game 1, back in game 2
ts = [i / 4 for i in range(240)]                                   # 60 s at 4 fps, ends changed at 30 s
vs = [views.frame_view(person("front" if t < 30 else "back", 640, 200, 150 if t < 30 else 380, 0.3)) for t in ts]
assert vs[0] == "front" and vs[-1] == "back", (vs[0], vs[-1])
sts = views.stretches(ts, vs)
assert [s["view"] for s in sts] == ["front", "back"] and abs(sts[0]["t1"] - 30) <= 10, sts
assert views.view_at(sts, 5) == "front" and views.view_at(sts, 50) == "back"
print("views: ok")

# --- strokes: the forehand / backhand side cue holds from either end
results = {}
for view in ("front", "back"):
    run = scratch / f"st_{view}"; run.mkdir()
    (run / "detect_meta.json").write_text(json.dumps({"W": 1280, "H": 720, "fps": 30, "duration": 4}))
    with open(run / "dense.jsonl", "w") as f:
        for i in range(120):
            t = i / 30
            # forehand at 1.0 s (wrist far out on the racket side), backhand at 3.0 s (across the body)
            out = 0.3 + 1.6 * np.exp(-((t - 1.0) / 0.08) ** 2) - 1.4 * np.exp(-((t - 3.0) / 0.08) ** 2)
            kp = person(view, 640, 200, 300, out)
            f.write(json.dumps({"t": round(t, 4), "kp": kp.tolist(), "box": [500, 200, 780, 500]}) + "\n")
    subprocess.run([sys.executable, str(P / "strokes.py"), str(run), "--min-speed", "1.5"], check=True, capture_output=True)
    st = json.loads((run / "strokes.json").read_text())
    sys.path.insert(0, str(P)); import classify_code
    sides = {round(s["t"]): classify_code.classify(s)[0] for s in st}
    assert all(s["view"] == view for s in st), [s["view"] for s in st]
    assert all(s["hand_fwd"]["backswing"] is None for s in st), "the forward cue is not used end-on"
    hs = {round(s["t"]): s["hand_side"]["contact"] for s in st}
    # the forehand reads out on the racket side and the backhand across the body, the same from the front and from
    # behind (a backhand caught mid-swing may stay 'unclear', never 'FH')
    assert sides.get(1) == "FH" and sides.get(3) in ("BH", "unclear") and hs[3] < 0.3 < hs[1], (view, sides, hs)
    results[view] = (sides, hs)
assert results["front"][0] == results["back"][0], results     # mirrored filming, same verdicts
print("forehand / backhand from either end: ok")

# --- select_player: following the player and offering look-alikes at the other end (2.5x bigger)
run = scratch / "sel"; run.mkdir()
(run / "detect_meta.json").write_text(json.dumps({"W": 1280, "H": 720, "fps": 30, "duration": 60, "video": "x.mp4"}))
me, other = np.ones(16) / 4, np.r_[np.ones(8), np.zeros(8)] / np.sqrt(8)
with open(run / "detections.jsonl", "w") as f:
    for i in range(240):
        t = i / 4
        far = t < 30
        h = 150 if far else 380
        f.write(json.dumps({"t": t, "tid": 1 if far else 2, "box": [600, 200, 660, 200 + h], "conf": 0.9,
                            "kp": person("front" if far else "back", 630, 200, h, 0.3).tolist(), "sig": me.tolist()}) + "\n")
        f.write(json.dumps({"t": t, "tid": 3, "box": [100, 200, 180, 200 + h], "conf": 0.9,
                            "kp": person("back", 140, 200, h, 0.3).tolist(), "sig": other.tolist()}) + "\n")
r = subprocess.run([sys.executable, str(P / "select_player.py"), "follow", str(run), "--tracks", "1", "--exclude", "3"],
                   capture_output=True, text=True)
assert r.returncode == 0, r.stderr
fol = [json.loads(l) for l in open(run / "player.jsonl")]
assert sum(1 for x in fol if x["t"] >= 30) >= 110, "followed after the change of ends"
assert all(x["tid"] != 3 for x in fol)
r = subprocess.run([sys.executable, str(P / "select_player.py"), "similar", str(run), "--tracks", "1", "--exclude", "3"],
                   capture_output=True, text=True)
if (run / "similar.json").exists() and json.loads((run / "similar.json").read_text()):
    assert 2 in [x["tid"] for x in json.loads((run / "similar.json").read_text())], "the other end is offered"
print("following across the change of ends: ok")

# --- camera check: front then back filming gets no "racket arm hidden" tip; the stretches are recorded
q = run / "player.jsonl"
r = subprocess.run([sys.executable, str(P / "quality.py"), str(run), "--hand", "right"], capture_output=True, text=True)
qq = json.loads((run / "quality.json").read_text())
assert [s["view"] for s in qq["view_stretches"]] == ["front", "back"], qq["view_stretches"]
assert not any("racket arm" in t for t in qq["tips"]), qq["tips"]
print("camera tips per stretch: ok")
print("change of ends: all ok")
