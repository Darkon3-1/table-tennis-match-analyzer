"""Pass 1: detect and track every person at a low frame rate, with pose and an appearance signature.

python detect.py <video> <out_dir> [--fps 4] [--width 1920] [--imgsz 1280] [--model ../models/yolo11m-pose.pt]
                 [--start s] [--end s]

Writes <out_dir>/detections.jsonl (one line per person per sampled frame):
  {"t": s, "tid": track id, "box": [x0,y0,x1,y1], "conf": c, "kp": [[x,y,c] x17], "sig": [...]}
in ORIGINAL video pixel coordinates, plus <out_dir>/detect_meta.json. Resumable: re-running drops a
half-written last line, redoes the last written frame and continues from there, with new track ids offset past the
old ones (a new tracker process restarts ids at 1). The input video is only read, never modified.
"""
import argparse, json, os, subprocess, sys, tempfile, time
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "false"   # never let Ultralytics pip-install anything on its own
os.environ["YOLO_OFFLINE"] = "true"        # no update checks or analytics calls

import cv2
import numpy as np
from ultralytics import YOLO

import accel


def probe(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate,avg_frame_rate,duration:stream_side_data=rotation:"
                          "stream_tags=rotate:format=duration", "-of", "json",
                          "-protocol_whitelist", "file,pipe", "-i", str(video)],
                         capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    s = j["streams"][0]

    def rate(v):
        try:
            num, den = str(v).split("/")
            return float(num) / float(den) if float(den) else 0.0
        except ValueError:
            return 0.0
    fps = rate(s.get("r_frame_rate")) or rate(s.get("avg_frame_rate")) or 30.0
    dur = j.get("format", {}).get("duration") or s.get("duration")
    W, H = int(s["width"]), int(s["height"])
    # phones store portrait video sideways with a rotation flag; ffmpeg and OpenCV turn it upright when decoding,
    # so every size and coordinate here must be in the upright frame too
    rot = 0
    for sd in s.get("side_data_list") or []:
        if "rotation" in sd:
            rot = int(float(sd["rotation"]))
    rot = rot or int(float((s.get("tags") or {}).get("rotate", 0) or 0))
    if abs(rot) % 180 == 90:
        W, H = H, W
    return W, H, fps, float(dur)


def resume_point(det_path):
    """Make an interrupted detections.jsonl safe to append to. Drops a half-written last line and every row of the
    last written frame (it may hold only some of the people), rewriting via a temp file + os.replace. Returns
    (time to restart from or None, track-id offset): track ids restart at 1 in a new process, so new ids are shifted
    past every old one to avoid two people sharing an id."""
    if not det_path.exists():
        return None, 0
    last_t, max_tid = None, -1
    with open(det_path, "rb") as f:
        for raw in f:
            if not raw.endswith(b"\n"):
                break
            try:
                r = json.loads(raw)
            except ValueError:
                break
            last_t = r["t"] if last_t is None else max(last_t, r["t"])
            max_tid = max(max_tid, r["tid"])
    tmp = det_path.with_suffix(".jsonl.tmp")
    with open(det_path, "rb") as f, open(tmp, "wb") as out:
        for raw in f:
            if not raw.endswith(b"\n"):
                break
            try:
                r = json.loads(raw)
            except ValueError:
                break
            if r["t"] < last_t:
                out.write(raw)
        out.flush(); os.fsync(out.fileno())
    os.replace(tmp, det_path)
    return last_t, max_tid + 1


def signature(img, kp, box):
    """Clothing colour signature: HSV histograms of the torso and of the hips-to-knees region."""
    h, w = img.shape[:2]
    def region(ya, yb, xa, xb):
        ya, yb = int(max(0, min(ya, yb))), int(min(h, max(ya, yb)))
        xa, xb = int(max(0, min(xa, xb))), int(min(w, max(xa, xb)))
        if yb - ya < 4 or xb - xa < 4:
            return np.zeros(24, np.float32)
        hsv = cv2.cvtColor(img[ya:yb, xa:xb], cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [4, 3, 2], [0, 180, 0, 256, 0, 256]).flatten()
        return hist / (hist.sum() + 1e-6)
    x0, y0, x1, y1 = box
    sh = kp[[5, 6]]; hp = kp[[11, 12]]; kn = kp[[13, 14]]
    if sh[:, 2].min() > 0.3 and hp[:, 2].min() > 0.3:
        torso = region(sh[:, 1].mean(), hp[:, 1].mean(), min(sh[:, 0].min(), hp[:, 0].min()),
                       max(sh[:, 0].max(), hp[:, 0].max()))
        legs = region(hp[:, 1].mean(), kn[:, 1].mean() if kn[:, 2].min() > 0.3 else hp[:, 1].mean() + (y1 - y0) * 0.2,
                      x0, x1)
    else:  # fall back to box fractions
        torso = region(y0 + 0.2 * (y1 - y0), y0 + 0.5 * (y1 - y0), x0, x1)
        legs = region(y0 + 0.5 * (y1 - y0), y0 + 0.7 * (y1 - y0), x0, x1)
    return np.concatenate([torso, legs]).round(4).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("out")
    ap.add_argument("--fps", type=float, default=4); ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--model", default=None, help="default: GPU ONNX model if present, else the .pt (CPU)")
    ap.add_argument("--tracker", default="bytetrack.yaml", help="bytetrack.yaml or trackers/botsort_reid.yaml")
    ap.add_argument("--start", type=float, default=0); ap.add_argument("--end", type=float, default=None)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    W, H, vfps, dur = probe(a.video)
    end = a.end or dur
    w = min(a.width, W) // 2 * 2; h = int(round(H * w / W / 2) * 2); scale = W / w   # never upscale (portrait)
    det_path = out / "detections.jsonl"
    resume_t, tid_off = resume_point(det_path)
    start = max(a.start, resume_t) if resume_t is not None else a.start
    if resume_t is not None:
        print(f"resuming at t={start:.1f}s (track ids continue from {tid_off})", flush=True)
    models = Path(__file__).resolve().parent.parent / "models"
    if a.model is None:
        onnx = models / f"yolo11m-pose-{a.imgsz}.onnx"
        a.model = str(onnx if onnx.exists() else models / "yolo11m-pose.pt")
    model = accel.load(a.model) if a.model.endswith(".onnx") else YOLO(a.model)
    json.dump({"video": str(a.video), "W": W, "H": H, "fps": vfps, "duration": dur, "sample_fps": a.fps,
               "proc_width": w, "imgsz": a.imgsz, "tracker": a.tracker, "model": Path(a.model).name}, open(out / "detect_meta.json", "w"))
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-protocol_whitelist", "file,pipe",
           "-i", str(a.video), "-an",
           "-vf", f"fps={a.fps},scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    err = tempfile.TemporaryFile()          # a file, not a pipe: a chatty decoder can't block ffmpeg
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err)
    n, t0 = 0, time.time()
    try:
        n = _frames(proc, model, a, w, h, scale, start, det_path, tid_off, t0)
    except BaseException:
        proc.kill(); proc.wait()
        raise
    rc = proc.wait()
    if rc != 0:
        err.seek(0)
        print(f"ERROR: ffmpeg could not read the video (exit {rc}): "
              f"{err.read().decode('utf-8', 'replace').strip()[-800:]}", flush=True)
        sys.exit(3)
    if n == 0 and resume_t is None:
        print("ERROR: no frames could be decoded from the video", flush=True)
        sys.exit(3)
    print(f"done: {n} frames in {time.time() - t0:.0f} s", flush=True)


def _frames(proc, model, a, w, h, scale, start, det_path, tid_off, t0):
    n = 0
    with det_path.open("a", encoding="utf-8") as f:
        while True:
            buf = proc.stdout.read(w * h * 3)
            if len(buf) < w * h * 3:
                break
            img = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            t = round(start + n / a.fps, 3)
            r = model.track(img, persist=True, tracker=a.tracker, imgsz=a.imgsz, conf=0.25,
                            classes=[0], verbose=False)[0]
            if r.boxes is not None and len(r.boxes):
                ids = r.boxes.id.int().tolist() if r.boxes.id is not None else [-1] * len(r.boxes)
                kps = r.keypoints.data.cpu().numpy()
                for box, conf, tid, kp in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), ids, kps):
                    tid = tid + tid_off if tid >= 0 else tid
                    sig = signature(img, kp, box)
                    kp_o = kp.copy(); kp_o[:, :2] *= scale
                    f.write(json.dumps({"t": t, "tid": tid, "box": [round(v * scale, 1) for v in box],
                                        "conf": round(conf, 3), "kp": kp_o.round(1).tolist(), "sig": sig}) + "\n")
            n += 1
            if n % 100 == 0:
                f.flush()
                el = time.time() - t0
                print(f"t={t:.1f}s  {n} frames  {el / n:.2f} s/frame", flush=True)
    return n


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
