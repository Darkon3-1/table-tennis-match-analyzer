"""Pass 3: dense pose (default 30 fps) on a crop around the selected player, only while they are in view.

python dense.py <run_dir> [--fps 30] [--gap 1.5] [--imgsz 480] [--model ../models/yolo11m-pose.pt]

Reads <run_dir>/player.jsonl (from select_player.py follow) and detect_meta.json; writes
<run_dir>/dense.jsonl: {"t", "box", "conf", "kp": [[x, y, c] x17]} in original video pixels.
Resumable per segment: a segment counts as done only once it is fully written and listed in
<run_dir>/dense_done.json; rows of unfinished segments (and a half-written last line) are dropped on resume.
"""
import argparse, json, os, subprocess, sys, tempfile, time
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["YOLO_OFFLINE"] = "true"

import numpy as np
import cv2
from ultralytics import YOLO

import accel


def segments(player, gap):
    ts = [p["t"] for p in player]
    segs, s, prev = [], ts[0], ts[0]
    for t in ts[1:]:
        if t - prev > gap:
            segs.append((s, prev)); s = t
        prev = t
    segs.append((s, prev))
    return [(max(0, a - 0.5), b + 0.5) for a, b in segs]


def box_at(player, t):
    """Linear interpolation of the 4 fps player box at time t."""
    ts = np.array([p["t"] for p in player])
    i = np.searchsorted(ts, t)
    if i <= 0:
        return np.array(player[0]["box"])
    if i >= len(ts):
        return np.array(player[-1]["box"])
    a, b = player[i - 1], player[i]
    w = (t - a["t"]) / max(1e-6, b["t"] - a["t"])
    return (1 - w) * np.array(a["box"]) + w * np.array(b["box"])


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1]); x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def _write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def resume_state(out, marker, key):
    """Segments finished by an earlier run (same player track and settings). Keeps only their rows in dense.jsonl
    (rewritten via a temp file + os.replace), so a segment cut short by a crash is redone from its start."""
    done = set()
    if marker.exists():
        try:
            m = json.loads(marker.read_text(encoding="utf-8"))
            if m.get("key") == key:
                done = set(m.get("done", []))
        except (ValueError, OSError):
            pass
    if not out.exists():
        return done
    tmp = out.with_suffix(".jsonl.tmp")
    with open(out, "rb") as src, open(tmp, "wb") as dst:
        for raw in src:
            if not raw.endswith(b"\n"):
                break                                   # half-written last line
            try:
                seg = json.loads(raw).get("seg")
            except ValueError:
                continue
            if seg in done:
                dst.write(raw)
        dst.flush(); os.fsync(dst.fileno())
    os.replace(tmp, out)
    return done

def _suffix(s):
    """--suffix: '' (the player, default) or e.g. '_opp' (the opponent): letters/underscore only."""
    import re
    if not re.fullmatch(r"(_[a-z]{1,10})?", s or ""):
        raise SystemExit("--suffix must be empty or like _opp")
    return s or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--fps", type=float, default=30); ap.add_argument("--gap", type=float, default=1.5)
    ap.add_argument("--imgsz", type=int, default=480)
    ap.add_argument("--model", default=None, help="default: GPU ONNX model if present, else the .pt (CPU)")
    ap.add_argument("--suffix", default="", help="'_opp': the opponent (player_opp.jsonl -> dense_opp.jsonl)")
    a = ap.parse_args()
    run = Path(a.run)
    sfx = _suffix(a.suffix)
    meta = json.load(open(run / "detect_meta.json"))
    player = [json.loads(l) for l in (run / f"player{sfx}.jsonl").open(encoding="utf-8") if l.strip()]
    if not player:
        print("ERROR: the selected " + ("opponent" if sfx else "player") + " was not found in any frame; go back and "
              "choose the pictures again", flush=True)
        sys.exit(2)
    segs = segments(player, a.gap)
    out = run / f"dense{sfx}.jsonl"
    marker = run / f"dense_done{sfx}.json"
    key = {"segs": [[round(x, 3), round(y, 3)] for x, y in segs], "fps": a.fps, "imgsz": a.imgsz}
    done = resume_state(out, marker, key)
    models = Path(__file__).resolve().parent.parent / "models"
    if a.model is None:
        onnx = models / f"yolo11m-pose-{a.imgsz}.onnx"
        a.model = str(onnx if onnx.exists() else models / "yolo11m-pose.pt")
    model = accel.load(a.model) if a.model.endswith(".onnx") else YOLO(a.model)
    W, H = meta["W"], meta["H"]
    pw = 1920; ph = int(round(H * pw / W / 2) * 2); sc = W / pw
    print(f"{len(segs)} segments, {sum(b - a for a, b in segs):.0f} s of video", flush=True)
    t0, nfr = time.time(), 0
    with out.open("a", encoding="utf-8") as f:
        for si, (s0, s1) in enumerate(segs):
            if si in done:
                continue
            cmd = ["ffmpeg", "-v", "error", "-ss", f"{s0:.3f}", "-to", f"{s1:.3f}", "-protocol_whitelist", "file,pipe",
                   "-i", meta["video"], "-an",
                   "-vf", f"fps={a.fps},scale={pw}:{ph}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
            with tempfile.TemporaryFile() as err:       # a file, not a pipe: a chatty decoder can't block ffmpeg
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err)
                try:
                    n = _segment(proc, a, player, model, pw, ph, sc, s0, si, f)
                except BaseException:
                    proc.kill(); proc.wait()
                    raise
                rc = proc.wait()
                if rc != 0:
                    err.seek(0)
                    print(f"ERROR: ffmpeg failed on segment {si + 1} (exit {rc}): "
                          f"{err.read().decode('utf-8', 'replace').strip()[-800:]}", flush=True)
                    sys.exit(3)
            f.flush(); os.fsync(f.fileno())
            done.add(si)
            _write_json(marker, {"key": key, "done": sorted(done)})   # only now does the segment count as done
            nfr += n
            print(f"segment {si + 1}/{len(segs)} {s0:.1f}-{s1:.1f}s done; {nfr} frames, "
                  f"{(time.time() - t0) / max(1, nfr):.2f} s/frame", flush=True)


def _segment(proc, a, player, model, pw, ph, sc, s0, si, f):
    """Pose for every frame of one segment; returns the number of rows written."""
    n = nfr = 0
    while True:
        buf = proc.stdout.read(pw * ph * 3)
        if len(buf) < pw * ph * 3:
            break
        img = np.frombuffer(buf, np.uint8).reshape(ph, pw, 3)
        t = round(s0 + n / a.fps, 3); n += 1
        if n % 300 == 0:
            print(f"  segment {si + 1}: t={t:.1f}s", flush=True)   # progress line: keeps the worker's heartbeat fresh
        bx = box_at(player, t) / sc
        hgt = bx[3] - bx[1]; pad = 0.35 * hgt
        x0, y0 = int(max(0, bx[0] - pad)), int(max(0, bx[1] - pad))
        x1, y1 = int(min(pw, bx[2] + pad)), int(min(ph, bx[3] + pad))
        crop = img[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        r = model.predict(crop, imgsz=a.imgsz, conf=0.2, classes=[0], verbose=False)[0]
        if r.boxes is None or not len(r.boxes):
            continue
        exp = [bx[0] - x0, bx[1] - y0, bx[2] - x0, bx[3] - y0]
        k = int(np.argmax([iou(b, exp) for b in r.boxes.xyxy.tolist()]))
        b = np.array(r.boxes.xyxy.tolist()[k]); kp = r.keypoints.data.cpu().numpy()[k].copy()
        b[[0, 2]] += x0; b[[1, 3]] += y0; kp[:, 0] += x0; kp[:, 1] += y0
        b *= sc; kp[:, :2] *= sc
        f.write(json.dumps({"seg": si, "t": t, "box": b.round(1).tolist(),
                            "conf": round(float(r.boxes.conf[k]), 3), "kp": kp.round(1).tolist()}) + "\n")
        nfr += 1
    return nfr


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
