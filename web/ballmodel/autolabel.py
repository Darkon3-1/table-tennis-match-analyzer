"""Auto-label ball positions for training a table-tennis ball detector (teacher: the generic YOLO11m, class 'sports
ball', on the GPU via DirectML).

python ballmodel/autolabel.py <out_dir> --videos-from tutorials|club|<file or folder> [--windows 3] [--secs 2]
                              [--limit N] [--workers 1]

Per video: a few short windows at seeded random places (not the first/last 8 %, which are intros); a quick probe of
5 frames skips windows with no ball-sized detection (talking to the camera). In a kept window every frame at 30 fps
goes through the teacher; detections are filtered (round, ball-sized: rackets are 4-6x bigger), linked into tracks
over neighbouring frames, and short gaps in a moving track are filled where frame differencing shows a moving blob at
the interpolated spot (blurred fast balls, which the teacher misses: exactly what the student should learn).
Labels kept: linked detections (moving or lying still), interpolated points that passed the motion check, and single
confident detections (>= 0.5). One frame in three of a track is saved (neighbours are near-duplicates).

Writes <out_dir>/frames/<video_key>/<t>.jpg and appends rows to <out_dir>/labels.jsonl:
{"key","video","source","t","W","H","img","balls":[{"x","y","w","h","conf","how":"det"|"interp"|"still"}],
 "maybe": [[x,y,w,h]] (faint or repeated ball-like spots: blurred out for training), "negative": bool}
Videos are only read (ffmpeg decode); nothing about them is changed. Re-running skips videos already in done.txt.
"""
import argparse, hashlib, json, math, os, random, sys, time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
WEB = HERE.parent
sys.path.insert(0, str(WEB / "pipeline"))
import cvcommon as cc                                    # noqa: E402

PROJECT = WEB.parent
TEACHER = WEB / "models" / "yolo11m-1280.onnx"
RATE = 30.0                                              # every video resampled to 30 fps: same frame spacing


def teacher():
    import onnxruntime as ort
    import accel
    from ultralytics import YOLO
    ort.InferenceSession = accel._DmlSession            # DirectML first (AMD GPU), CPU fallback
    return YOLO(str(TEACHER), task="detect")


def detect(model, im, conf=0.05):
    """Teacher boxes. Frames up to ~2200 px go through in full-resolution 1280 tiles: squeezed into one 1280 input,
    a phone video's ball (1080 x 1920 portrait) shrinks to ~6 px and the teacher misses it. Bigger frames (4K)
    are squeezed: their ball is big enough."""
    h0, w0 = im.shape[:2]
    S = 1280
    if max(h0, w0) <= S or max(h0, w0) > 2200:
        tiles = [(0, 0, im)]
    else:
        xs = [0] if w0 <= S else [0, w0 - S]
        ys = [0] if h0 <= S else [0, h0 - S]
        tiles = [(x, y, im[y:y + S, x:x + S]) for y in ys for x in xs]
    out = []
    for x0, y0, t in tiles:
        r = model.predict(t, imgsz=S, classes=[32], conf=conf, verbose=False)[0]
        for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
            x, y = x0 + (b[0] + b[2]) / 2, y0 + (b[1] + b[3]) / 2
            if any(abs(x - o["x"]) < 4 and abs(y - o["y"]) < 4 for o in out):
                continue                                  # seen in both overlapping tiles
            out.append({"x": x, "y": y, "w": b[2] - b[0], "h": b[3] - b[1], "conf": round(c, 3)})
    return out


def ball_like(d, H):
    """Round and ball-sized. A ball is ~0.6-3.5 % of the picture height in usable footage (closer = a close-up
    where the ball is still under ~6 %); rackets and the like are 4-6x a ball."""
    s = max(d["w"], d["h"])
    ar = d["w"] / max(d["h"], 1e-3)
    return 0.004 * H <= s <= 0.06 * H and 0.55 <= ar <= 1.8


def size_gate(dets, H):
    """Per window: the typical ball size from the confident detections; drop boxes far off it (white round objects
    in the room, a racket's rounded edge)."""
    sz = [max(d["w"], d["h"]) for fr in dets for d in fr if d["conf"] >= 0.35]
    if len(sz) < 3:
        return dets
    med = float(np.median(sz))
    return [[d for d in fr if 0.5 * med <= max(d["w"], d["h"]) <= 1.8 * med] for fr in dets]


def link(dets, max_gap=3):
    """Greedy tracks over consecutive frames: a detection joins a track whose last point (<= max_gap frames back)
    is within reach (4 ball sizes + room for speed). Returns tracks as lists of (frame index, det)."""
    tracks, open_ = [], []
    for i, fr in enumerate(dets):
        used = set()
        for tr in sorted(open_, key=lambda t: -len(t)):
            j, last = tr[-1]
            if i - j > max_gap:
                continue
            s = max(last["w"], last["h"])
            vx = vy = 0.0
            if len(tr) >= 2:
                j0, p0 = tr[-2]
                vx, vy = (last["x"] - p0["x"]) / (j - j0), (last["y"] - p0["y"]) / (j - j0)
            px, py = last["x"] + vx * (i - j), last["y"] + vy * (i - j)
            reach = 4 * s + 0.5 * math.hypot(vx, vy) * (i - j)
            best = None
            for k, d in enumerate(fr):
                if k in used:
                    continue
                dist = math.hypot(d["x"] - px, d["y"] - py)
                if dist <= reach and (best is None or dist < best[0]):
                    best = (dist, k)
            if best:
                used.add(best[1]); tr.append((i, fr[best[1]]))
        for k, d in enumerate(fr):
            if k not in used:
                t = [(i, d)]; tracks.append(t); open_.append(t)
        open_ = [t for t in open_ if i - t[-1][0] <= max_gap]
    return tracks


def moving_blob(prev, cur, nxt, x, y, s):
    """Is there something moving at (x, y) in `cur` (differs from both neighbours) about the ball's size?"""
    h, w = cur.shape[:2]
    r = int(max(6, 2.5 * s))
    x0, y0, x1, y1 = max(0, int(x) - r), max(0, int(y) - r), min(w, int(x) + r), min(h, int(y) + r)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return False
    c, p, n = (cv2.cvtColor(a[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.int16) for a in (cur, prev, nxt))
    m = (np.minimum(np.abs(c - p), np.abs(c - n)) > 20).astype(np.uint8)
    return m.sum() >= 0.25 * (s * s)


def label_window(model, video, t0, t1, W, H):
    ims, ts = [], []
    for t, im in cc.frames(video, t0, t1, fps=RATE, W=W, H=H):
        ims.append(im.copy()); ts.append(t)
    raw = [[d for d in detect(model, im) if ball_like(d, H)] for im in ims]
    dets = size_gate([[d for d in fr if d["conf"] >= 0.15] for fr in raw], H)
    maybe = [[d for d in fr if d["conf"] < 0.15] for fr in raw]   # blurred out at training time, not "background"
    labels = [[] for _ in ims]
    for tr in link(dets):
        span = math.hypot(tr[-1][1]["x"] - tr[0][1]["x"], tr[-1][1]["y"] - tr[0][1]["y"])
        s = float(np.median([max(d["w"], d["h"]) for _, d in tr]))
        if len(tr) == 1:
            if tr[0][1]["conf"] >= 0.5:
                labels[tr[0][0]].append(dict(tr[0][1], how="det"))
            continue
        still = span < s and len(tr) >= 4
        if still:                                         # a ball lying still: two frames are plenty
            for i, d in (tr[0], tr[len(tr) // 2]):
                labels[i].append(dict(d, how="still"))
            for i, d in tr[1:]:
                if i != tr[len(tr) // 2][0]:
                    maybe[i].append(d)
            continue
        for i, d in tr:
            labels[i].append(dict(d, how="det"))
        for (i, a), (j, b) in zip(tr, tr[1:]):           # fill short gaps where the motion check agrees
            for k in range(i + 1, j):
                f = (k - i) / (j - i)
                x, y = a["x"] + f * (b["x"] - a["x"]), a["y"] + f * (b["y"] - a["y"])
                if 0 < k < len(ims) - 1 and moving_blob(ims[k - 1], ims[k], ims[k + 1], x, y, s):
                    labels[k].append({"x": x, "y": y, "w": (a["w"] + b["w"]) / 2, "h": (a["h"] + b["h"]) / 2,
                                      "conf": 0.0, "how": "interp"})
        for end, step in ((tr[-1], 1), (tr[0], -1)):     # past the ends: constant velocity while motion agrees
            (i, a), (j, b) = (tr[-2], tr[-1]) if step == 1 else (tr[1], tr[0])
            vx, vy = (b["x"] - a["x"]) / (j - i), (b["y"] - a["y"]) / (j - i)
            k, x, y = end[0], end[1]["x"], end[1]["y"]
            for _ in range(4):
                k += step; x += vx * step; y += vy * step
                if not (0 < k < len(ims) - 1) or labels[k] or not (0 <= x < W and 0 <= y < H):
                    break
                if not moving_blob(ims[k - 1], ims[k], ims[k + 1], x, y, s):
                    break
                # checked by eye: about half of these sit beside the ball (a toss or a hit changes the speed), so
                # they are only blurred out for training, never used as a label
                maybe[k].append({"x": x, "y": y, "w": end[1]["w"], "h": end[1]["h"], "conf": 0.0})
    for i in range(len(ims)):                             # a maybe that is a label after all is not a maybe
        maybe[i] = [m for m in maybe[i] if all(math.hypot(m["x"] - l["x"], m["y"] - l["y"]) > max(l["w"], l["h"])
                                               for l in labels[i])]
    return ims, ts, labels, maybe


def windows_for(key, dur, n, secs):
    rnd = random.Random(int(hashlib.sha1(key.encode()).hexdigest()[:8], 16))
    lo, hi = 0.08 * dur, 0.92 * dur - secs
    if hi <= lo:
        return [(0.0, min(dur, secs))] if dur > 1 else []
    starts = sorted(rnd.uniform(lo, hi) for _ in range(n))
    out = []
    for s in starts:
        if not out or s >= out[-1][1]:
            out.append((s, s + secs))
    return out


def probe(video):
    import subprocess
    o = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=width,height:stream_side_data=rotation:format=duration", "-of", "json",
                                   str(video)], capture_output=True, text=True).stdout or "{}")
    s = (o.get("streams") or [{}])[0]
    W, H = s.get("width"), s.get("height")
    rot = 0
    for sd in s.get("side_data_list", []) or []:
        if "rotation" in sd:                              # later empty entries must not reset it (phone videos)
            rot = int(float(sd["rotation"]))
    if abs(rot) in (90, 270):
        W, H = H, W
    return W, H, float((o.get("format") or {}).get("duration") or 0)


def list_videos(spec):
    if spec == "tutorials":
        return [("tutorial", p) for p in sorted((PROJECT / "videos").glob("*/*")) if p.suffix.lower() in (".mp4", ".mkv", ".webm")]
    if spec == "club":
        return [("club", p) for p in sorted((PROJECT / "matches").glob("*")) if p.suffix.lower() in (".mp4", ".mkv", ".mov", ".webm")]
    p = Path(spec)
    if p.is_dir():
        return [("club", q) for q in sorted(p.glob("*")) if q.suffix.lower() in (".mp4", ".mkv", ".mov", ".webm")]
    return [("club", p)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--videos-from", default="tutorials")
    ap.add_argument("--windows", type=int, default=3); ap.add_argument("--secs", type=float, default=2.0)
    ap.add_argument("--candidates", type=int, default=10, help="windows probed per video (the ones with play kept)")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--shard", default="0/1", help="i/n: this process takes every n-th video")
    a = ap.parse_args()
    out = Path(a.out); (out / "frames").mkdir(parents=True, exist_ok=True)
    done_f = out / "done.txt"
    done = set(done_f.read_text(encoding="utf-8").splitlines()) if done_f.exists() else set()
    si, sn = (int(x) for x in a.shard.split("/"))
    vids = [v for k, v in enumerate(list_videos(a.videos_from)) if k % sn == si]
    if a.limit:
        vids = vids[:a.limit]
    tv = out.parent / "test_videos.json"                # whole videos kept for testing: never labelled for training
    test_keys = {v["key"] for v in json.loads(tv.read_text(encoding="utf-8"))["videos"]} if tv.exists() else set()
    model = teacher()
    t_start, n_lab, n_neg = time.time(), 0, 0
    for vi, (source, video) in enumerate(vids):
        key = hashlib.sha1(str(video.resolve()).encode()).hexdigest()[:12]
        if key in done or (key in test_keys and out.name != "test"):
            continue
        W, H, dur = probe(video)
        if not W or not dur:
            continue
        rows, moving_w, still_w = [], [], []
        for (w0, w1) in windows_for(key, dur, a.candidates, a.secs):
            probe_ims = [im for _, im in cc.frames(video, w0, w1, fps=4.0 / max(a.secs, 0.1), W=W, H=H)][:8]
            pd = [[d for d in detect(model, im, conf=0.2) if ball_like(d, H)] for im in probe_ims]
            if not any(pd):
                if probe_ims and random.random() < 0.08:     # a few no-ball frames as negatives
                    rows.append((w0, probe_ims[len(probe_ims) // 2], [], [], True))
                continue
            # moving = a confident ball that isn't at the same spot in (nearly) every probe frame
            mov = any(d["conf"] >= 0.25 and sum(any(math.hypot(d["x"] - e["x"], d["y"] - e["y"]) < max(d["w"], d["h"])
                                                    for e in fr) for fr in pd) < len(pd) - 1
                      for fr0 in pd for d in fr0)
            (moving_w if mov else still_w).append((w0, w1))
        for (w0, w1) in moving_w[:a.windows] + still_w[:max(0, min(1, a.windows - len(moving_w)))]:
            ims, ts, labels, maybe = label_window(model, video, w0, w1, W, H)
            for k in range(0, len(ims), a.every):
                # the labelled frame nearest to every 3rd frame (keeps spacing, prefers frames with a ball)
                cand = [j for j in range(k, min(k + a.every, len(ims))) if labels[j]]
                if cand:
                    j = cand[0]
                    rows.append((ts[j], ims[j], labels[j], maybe[j], False))
        vdir = out / "frames" / key
        vdir.mkdir(exist_ok=True)
        with open(out / "labels.jsonl", "a", encoding="utf-8") as f:
            for t, im, balls, mb, neg in rows:
                name = f"{t:09.3f}.jpg"
                cv2.imwrite(str(vdir / name), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
                f.write(json.dumps({"key": key, "video": str(video), "source": source, "t": round(t, 3), "W": W,
                                    "H": H, "img": f"frames/{key}/{name}", "negative": neg,
                                    "balls": [{k: (round(v, 1) if isinstance(v, float) else v) for k, v in b.items()}
                                              for b in balls],
                                    "maybe": [[round(m["x"], 1), round(m["y"], 1), round(m["w"], 1), round(m["h"], 1)]
                                              for m in mb]}) + "\n")
                n_lab += 0 if neg else 1; n_neg += 1 if neg else 0
        with open(done_f, "a", encoding="utf-8") as f:
            f.write(key + "\n")
        el = time.time() - t_start
        print(f"[{vi + 1}/{len(vids)}] {video.parent.name}/{video.name[:40]}: {sum(1 for r in rows if not r[4])} "
              f"frames with a ball (total {n_lab} + {n_neg} without; {el / 60:.0f} min)", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
