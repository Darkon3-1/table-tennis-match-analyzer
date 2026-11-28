"""Labels of balls in play from club footage, found by the trained detector + tracking (self-training).

python ballmodel/selftrain.py <data/ballmodel> --video V --model M.onnx [--fps 30] [--every 3]

The teacher (YOLO11m) rarely marks a fast, blurred ball in flight, so the first model never learned those. Here the
whole ball step (pipeline/ball.py --detector model: detections, physics joining of broken flights, gap filling)
runs over the video -- except the 3 s around every evaluation frame, which stay unseen -- and the confident flights
become labels: points the model saw ("track") and the blurred frames between them on the flight's parabola
("fill", only gaps of <= 3 frames). Every `every`-th point of a flight is kept (neighbours are near-copies).
Writes frames + rows into <dir>/club (labels.jsonl format of autolabel.py, how = "track" / "fill").
Videos are only read.
"""
import argparse, bisect, hashlib, json, math, os, shutil, sqlite3, subprocess, sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
WEB = HERE.parent
sys.path.insert(0, str(WEB / "pipeline")); sys.path.insert(0, str(HERE))
import cvcommon as cc                                   # noqa: E402
import autolabel                                        # noqa: E402

MIN_SCORE, MIN_POINTS = 0.6, 8


def eval_times(d, key):
    db = Path(os.environ.get("TT_DATA", WEB / "data")) / "app.db"
    if not db.exists():
        return []
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        ev = {r[0] for r in c.execute("SELECT img FROM ball_reviews WHERE eval = 1")}
    except sqlite3.OperationalError:
        ev = set()
    c.close()
    out = []
    for st in ("auto", "club"):
        f = d / st / "labels.jsonl"
        if f.exists():
            for line in open(f, encoding="utf-8"):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r["key"] == key and f"{st}/{r['img']}" in ev:
                    out.append(r["t"])
    return sorted(out)


def windows(dur, avoid, gap=3.0, size=20.0):
    """The video minus +-gap s around each evaluation frame, cut into pieces of <= size s (>= 1 s)."""
    cuts = sorted((max(0.0, t - gap), min(dur, t + gap)) for t in avoid)
    free, t = [], 0.0
    for c0, c1 in cuts:
        if c0 > t:
            free.append((t, c0))
        t = max(t, c1)
    if t < dur:
        free.append((t, dur))
    out = []
    for f0, f1 in free:
        while f1 - f0 >= 1.0:
            out.append((round(f0, 3), round(min(f1, f0 + size), 3)))
            f0 += size
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir"); ap.add_argument("--video", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--fps", type=float, default=30.0); ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--table", default=None, help="table.json to copy (else table.py runs)")
    ap.add_argument("--windows", type=int, default=0, help="only this many stretches, spread over the video (0 = all)")
    ap.add_argument("--win-secs", type=float, default=20.0)
    a = ap.parse_args()
    d = Path(a.dir).resolve(); video = Path(a.video).resolve()
    key = hashlib.sha1(str(video).encode()).hexdigest()[:12]
    tv = d / "test_videos.json"                          # whole test videos: never labelled for training
    if tv.exists() and key in {v["key"] for v in json.loads(tv.read_text(encoding="utf-8"))["videos"]}:
        print("skipped: this is one of the test videos (never trained on)"); return
    W, H, dur = autolabel.probe(video)
    run = d / "selftrain_runs" / key
    shutil.rmtree(run, ignore_errors=True); run.mkdir(parents=True)
    (run / "detect_meta.json").write_text(json.dumps({"W": W, "H": H, "fps": cc.probe_fps(video), "duration": dur,
                                                      "video": str(video)}))
    if a.table and Path(a.table).exists():
        shutil.copy2(a.table, run / "table.json")
    else:
        subprocess.run([sys.executable, str(WEB / "pipeline" / "table.py"), str(run)], capture_output=True)
    avoid = eval_times(d, key)
    wins = windows(dur, avoid, size=a.win_secs)
    if a.windows and len(wins) > a.windows:                   # spread evenly over the whole match
        step = len(wins) / a.windows
        wins = [wins[int(i * step)] for i in range(a.windows)]
    total = n = nl = 0
    out = d / "club"; (out / "frames" / key).mkdir(parents=True, exist_ok=True)
    from ball_model import ModelDetector
    mdet = ModelDetector(a.model)                         # other ball-like things in a saved picture: blurred out
    vfps = cc.probe_fps(video)
    for (w0, w1) in wins:
        p = subprocess.run([sys.executable, str(WEB / "pipeline" / "ball.py"), str(run), "--start", str(w0),
                            "--end", str(w1), "--fps", str(a.fps), "--detector", "model", "--model", a.model],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if p.returncode:
            print(f"ball.py failed in {w0:.0f}-{w1:.0f} s: {p.stderr[-300:]}", flush=True)
            continue
        bt = json.loads((run / "ball_tracks.json").read_text())
        rows = []
        for tr in bt["tracks"]:
            if tr["score"] < MIN_SCORE or tr["n"] < MIN_POINTS:
                continue
            pts = [(q, "track") for q in tr["points"]]
            obs = sorted(q[0] for q in tr["points"])
            for q in tr.get("filled", []):
                k = bisect.bisect_left(obs, q[0])
                if 0 < k < len(obs) and obs[k] - obs[k - 1] <= 3.5 / a.fps:
                    pts.append((q, "fill"))
            pts.sort(key=lambda x: x[0][0])
            for q, how in pts[::a.every]:
                rows.append((q, how, tr["score"]))
        total += len(bt["tracks"])
        by_t = {}
        for q, how, sc in rows:
            by_t.setdefault(round(q[0], 4), []).append((q, how, sc))
        # the pictures come from the SAME decode as ball.py's (same start and rate): a separate seek lands a few
        # frames off, and a fast ball's label would then sit beside the ball
        rate = min(vfps, a.fps)
        with open(out / "labels.jsonl", "a", encoding="utf-8") as f:
            for t, im in cc.frames(video, w0, w1, fps=None if rate >= vfps - 0.5 else rate, W=W, H=H):
                items = by_t.get(round(t, 4))
                if not items:
                    continue
                name = f"{t:09.3f}_st.jpg"
                cv2.imwrite(str(out / "frames" / key / name), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
                balls = [{"x": q[1], "y": q[2], "w": round(2 * q[3], 1), "h": round(2 * q[3], 1),
                          "conf": round(sc, 2), "how": how} for q, how, sc in items]
                size = max(4.0, float(np.median([2 * q[3] for q, _, _ in items])))
                scl = float(np.clip(mdet.ball_px / size, 0.15, 2.5))
                small = cv2.resize(im, None, fx=scl, fy=scl, interpolation=cv2.INTER_AREA if scl < 1 else cv2.INTER_LINEAR)
                maybe = [[round(x / scl, 1), round(y / scl, 1), round(bw / scl, 1), round(bh / scl, 1)]
                         for x, y, bw, bh, _ in mdet.boxes(small)
                         if all(math.hypot(x / scl - b["x"], y / scl - b["y"]) > 1.5 * size for b in balls)]
                f.write(json.dumps({"key": key, "video": str(video), "source": "club", "t": round(t, 4), "W": W, "H": H,
                                    "img": f"frames/{key}/{name}", "negative": False, "balls": balls,
                                    "maybe": maybe}) + "\n")
                n += 1; nl += len(balls)
        print(f"{w0:.0f}-{w1:.0f} s: {len(bt['tracks'])} flights; {n} frames with {nl} labels so far", flush=True)
    print(f"self-training: {n} frames with {nl} ball labels from {total} flights "
          f"(left out {len(avoid)} evaluation moments +-3 s)", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
