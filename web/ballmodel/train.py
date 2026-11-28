"""Train the table-tennis ball detector (YOLO11s, one class) on this computer's processor.

python ballmodel/train.py <data/ballmodel> [--epochs 40] [--max-frames 6000] [--base models/yolo11s.pt] [--build-only]

1. Build a dataset from <dir>/auto and <dir>/club (labels.jsonl + frames, written by autolabel.py), with the
   reviews from the app's ball_reviews table (a confirmed frame uses the reviewer's boxes; 'skip' frames and the
   evaluation set are left out; unreviewed frames use the auto labels).
   Every frame is rescaled so the ball is about BALL_PX pixels across (with some jitter): the model sees one ball
   size whatever the camera, and ball.py feeds it frames at the same scale. Crops of CROP px around the balls (and a
   few without), 'maybe' spots (faint or uncertain ball-like things) blurred out so they are neither ball nor
   background. Validation = about 8 % of the videos (whole videos, so near-duplicate frames don't leak).
2. Train with ultralytics on the CPU; progress in <dir>/train/status.json (read by the app's Ball tracking model
   page); a file <dir>/train/stop ends it after the current batch, keeping the best weights so far.
3. Export the best weights to ONNX (fixed EXPORT x EXPORT input, run on the GPU through DirectML by ball.py) as
   <dir>/models/ball-<date>.onnx (+ .pt).
"""
import argparse, hashlib, json, math, os, random, shutil, sqlite3, sys, time
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_OFFLINE", "true")

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
WEB = HERE.parent
BALL_PX = 14.0          # ball diameter the model is trained for (and fed with)
CROP = 320              # training crop size
EXPORT = 1280           # ONNX input size (tiles ball.py feeds the model): 1280 needs 2 tiles for a 1080p-scale
                        # frame vs 6 at 960 -- 72 vs 151 ms per frame on the RX 6750 XT


GPU_PY = WEB / ".venv-rocm" / "Scripts" / "python.exe"   # AMD's PyTorch for the graphics card (ROCm), kept apart
GPU_ENV = {"MIOPEN_FIND_MODE": "FAST",                     # the default tuning search hung on this chip
           "MIOPEN_LOG_LEVEL": "1"}


def find_gpu():
    """Index of the graphics card to train on in the GPU environment, or None (no environment, no card, or it
    fails a tiny test). The processor's built-in graphics shows up as a device too and can't run the training."""
    if not GPU_PY.exists():
        return None
    probe = ("import torch\n"
             "if torch.cuda.is_available():\n"
             "    for i in range(torch.cuda.device_count()):\n"
             "        if torch.cuda.get_device_name(i) != 'AMD Radeon(TM) Graphics':\n"
             "            print(i); break\n")
    import subprocess
    env = dict(os.environ, **GPU_ENV)
    try:
        out = subprocess.run([str(GPU_PY), "-c", probe], capture_output=True, text=True, timeout=180, env=env).stdout.split()
        if not out:
            return None
        idx = out[0]
        test = ("import torch\nx = torch.randn(2, 3, 64, 64, device='cuda')\n"
                "c = torch.nn.Conv2d(3, 8, 3).cuda()\nc(x).mean().backward()\ntorch.cuda.synchronize()\nprint('ok')\n")
        ok = subprocess.run([str(GPU_PY), "-c", test], capture_output=True, text=True, timeout=300,
                            env=dict(env, HIP_VISIBLE_DEVICES=idx)).stdout.strip().endswith("ok")
        return idx if ok else None
    except (OSError, subprocess.SubprocessError):
        return None


def cpu_nms_on_gpu():
    """AMD's torchvision has no GPU kernel for box de-duplication on this chip (gfx1031): run that one small step
    on the processor (validation only)."""
    import torchvision
    nms = torchvision.ops.nms

    def cpu_nms(boxes, scores, iou):
        return nms(boxes.cpu(), scores.cpu(), iou).to(boxes.device)
    torchvision.ops.nms = cpu_nms
    torchvision.ops.boxes.nms = cpu_nms


class Status:
    def __init__(self, d):
        self.p = d / "train" / "status.json"; self.p.parent.mkdir(parents=True, exist_ok=True)
        self.s = {"state": "building", "epoch": 0, "epochs": 0, "started": time.time(), "updated": time.time(),
                  "message": "", "model": None, "metrics": {}}

    def set(self, **kw):
        self.s.update(kw, updated=time.time())
        tmp = self.p.with_suffix(".tmp"); tmp.write_text(json.dumps(self.s, indent=1)); tmp.replace(self.p)


def reviews(d):
    db = Path(os.environ.get("TT_DATA", WEB / "data")) / "app.db"
    if not db.exists():
        return {}
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return {r[0]: {"status": r[1], "balls": json.loads(r[2] or "[]"), "eval": bool(r[3])}
                for r in c.execute("SELECT img, status, balls, eval FROM ball_reviews")}
    except sqlite3.OperationalError:          # table not there yet (no review made)
        return {}
    finally:
        c.close()


EVAL_GAP_S = 3.0          # training frames this close to an evaluation frame of the same video are left out


def frames_from(d):
    """All usable frames: (set, row, truth boxes [[x,y,w,h]], maybe boxes, reviewed). Frames within EVAL_GAP_S
    of an evaluation frame (same video) are left out too: neighbouring frames are near-copies, and training on them
    would flatter the comparison."""
    rev = reviews(d)
    tv = d / "test_videos.json"                          # whole test videos: never trained on
    test_keys = {v["key"] for v in json.loads(tv.read_text(encoding="utf-8"))["videos"]} if tv.exists() else set()
    evals = {}
    for st in ("auto", "club"):
        f = d / st / "labels.jsonl"
        if f.exists():
            for line in open(f, encoding="utf-8"):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                rv = rev.get(f"{st}/{r['img']}")
                if rv and rv["eval"]:
                    evals.setdefault(r["key"], []).append(r["t"])
    out = []
    for st in ("auto", "club"):
        f = d / st / "labels.jsonl"
        if not f.exists():
            continue
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue                       # a half-written last line (labelling still running)
            img = f"{st}/{r['img']}"
            if not (d / img).exists():
                continue
            rv = rev.get(img)
            if rv and (rv["eval"] or rv["status"] == "skip"):
                continue
            if r["key"] in test_keys:
                continue
            if r.get("pool") and not rv:      # random frames for the evaluation set: only once someone checked them
                continue
            if any(abs(r["t"] - te) < EVAL_GAP_S for te in evals.get(r["key"], ())):
                continue
            if rv:
                boxes, maybe = [list(b) for b in rv["balls"]], []
            else:
                boxes = [[b["x"], b["y"], b["w"], b["h"]] for b in r["balls"]]
                maybe = r.get("maybe", [])
            out.append((st, r, img, boxes, maybe, bool(rv)))
    return out


def blur_out(im, boxes):
    for x, y, w, h in boxes:
        r = int(max(w, h) * 0.9 + 3)
        x0, y0, x1, y1 = max(0, int(x) - r), max(0, int(y) - r), min(im.shape[1], int(x) + r), min(im.shape[0], int(y) + r)
        if x1 - x0 > 2 and y1 - y0 > 2:
            im[y0:y1, x0:x1] = cv2.GaussianBlur(im[y0:y1, x0:x1], (0, 0), max(2.0, r / 2))
    return im


def cap(rows, max_frames, rnd):
    """At most max_frames: club footage and reviewed frames always; tutorial frames spread evenly over the videos
    (neighbouring frames of one clip are near-duplicates, many videos teach more than many frames)."""
    keep = [x for x in rows if x[0] == "club" or x[5]]
    rest = [x for x in rows if not (x[0] == "club" or x[5])]
    room = max_frames - len(keep)
    if room >= len(rest):
        return rows
    by = {}
    for x in rest:
        by.setdefault(x[1]["key"], []).append(x)
    quota = max(1, room // max(1, len(by)))
    picked = []
    for v in by.values():
        picked += v[::max(1, math.ceil(len(v) / quota))][:quota]
    rnd.shuffle(picked)
    if len(picked) < room:                              # the quota rounded down: top up from the rest
        ids = {id(x) for x in picked}
        left = [x for x in rest if id(x) not in ids]
        rnd.shuffle(left)
        picked += left[:room - len(picked)]
    return keep + picked[:room]


def fixtures(rows):
    """Per video, auto boxes that sit at the same spot at many separate moments: on a fixed camera that is part
    of the room (checked by eye: a round wall sign was 'found' in most club frames), not a ball. Returns
    {key: [(x, y, size)]}."""
    out = {}
    by = {}
    for st, r, img, boxes, maybe, reviewed in rows:
        if not reviewed:
            by.setdefault(r["key"], []).append((r["t"], boxes))
    for key, items in by.items():
        items.sort()
        moments, last = [], None                       # moments = groups of frames less than 3 s apart
        for t, boxes in items:
            if last is None or t - last > 3.0:
                moments.append([])
            moments[-1].append(boxes); last = t
        if len(moments) < 5:
            continue
        spots = []
        for m in moments:
            seen = []
            for boxes in m:
                for x, y, w, h in boxes:
                    if not any(abs(x - a) < 0.6 * max(w, h) and abs(y - b) < 0.6 * max(w, h) for a, b, _ in seen):
                        seen.append((x, y, max(w, h)))
            spots.append(seen)
        found = []
        for i, seen in enumerate(spots):
            for x, y, sz in seen:
                if any(abs(x - a) < 0.6 * sz and abs(y - b) < 0.6 * sz for a, b, _ in found):
                    continue
                n = sum(any(abs(x - a) < 0.6 * sz and abs(y - b) < 0.6 * sz for a, b, _ in s2) for s2 in spots)
                # 40 %: the wall sign was at 67 % of moments, a neighbour's racket 44 %, but a server's ball in
                # hand (same spot every serve) 31 % -- that one is a real ball
                if n >= 4 and n >= 0.4 * len(spots):
                    found.append((x, y, sz))
        if found:
            out[key] = found
    return out


def ball_coloured(im, box):
    """A table tennis ball is white or orange; green, red or blue round things (rackets, signs) are not."""
    x, y, w, h = box
    r = max(1, int(min(w, h) * 0.25))
    patch = im[max(0, int(y) - r):int(y) + r + 1, max(0, int(x) - r):int(x) + r + 1]
    if patch.size == 0:
        return True
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    hue, sat = float(np.median(hsv[:, 0])), float(np.median(hsv[:, 1]))
    return sat < 90 or 6 <= hue <= 25


STEP_S = 1 / 30           # three-frame model: frames this far before / after the labelled one


def motion_stack(r, colour_im):
    """The labelled frame with the frames STEP_S before and after, as three grey channels (B = before, G = the
    frame, R = after): the three-frame model sees movement. Decoded from the video at 30 fps around t; the decoded
    frame that matches the saved picture is taken as the middle (seeking can land a frame off). None if the video
    can't be read or nothing matches."""
    sys.path.insert(0, str(WEB / "pipeline"))
    import cvcommon as cc
    try:
        fr = [im.copy() for _, im in cc.frames(r["video"], max(0.0, r["t"] - 2 * STEP_S), r["t"] + 2.5 * STEP_S,
                                               fps=1 / STEP_S, W=r["W"], H=r["H"])]
    except Exception:
        return None
    if len(fr) < 3:
        return None
    small = lambda im: cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (160, 90)).astype(np.int16)
    ref = small(colour_im)
    diffs = [float(np.mean(np.abs(small(f) - ref))) for f in fr]
    i = int(np.argmin(diffs[1:-1])) + 1                  # needs a frame on each side
    if diffs[i] > 12:
        return None
    g = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in (fr[i - 1], fr[i], fr[i + 1])]
    return np.dstack(g)


def build_one(task):
    """One frame -> 1 or 2 training crops (+ label files). Run in a worker process."""
    d, ds, st, r, img, boxes, maybe, reviewed, fx, typ, frames = task
    rnd = random.Random(f"{img}")
    sp = "val" if int(hashlib.sha1(r["key"].encode()).hexdigest()[:4], 16) % 100 < 8 else "train"
    im = cv2.imread(str(d / img))
    n = {"train": 0, "val": 0, "balls": 0, "empty": 0, "dropped_fixture": 0, "dropped_colour": 0, "no_motion": 0}
    if im is None:
        return n
    if not reviewed:                  # auto labels: drop room fixtures and wrongly coloured 'balls' (blurred out)
        keep = []
        for b in boxes:
            if any(abs(b[0] - a) < 0.6 * sz and abs(b[1] - c) < 0.6 * sz for a, c, sz in fx):
                maybe = maybe + [b]; n["dropped_fixture"] += 1
            elif not ball_coloured(im, b):
                maybe = maybe + [b]; n["dropped_colour"] += 1
            else:
                keep.append(b)
        boxes = keep
    if frames == 3:
        im = motion_stack(r, im)
        if im is None:
            n["no_motion"] += 1
            return n
    size = float(np.median([max(b[2], b[3]) for b in boxes])) if boxes else (typ or 0.015 * im.shape[0])
    s = float(np.clip(BALL_PX / max(size, 1.0) * rnd.uniform(0.75, 1.35), 0.15, 2.5))
    im = blur_out(im, maybe)
    im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    bx = [[x * s, y * s, w * s, h * s] for x, y, w, h in boxes]
    H, W = im.shape[:2]
    crops = []
    if bx:
        x, y = rnd.choice(bx)[:2]
        crops.append((int(np.clip(x - rnd.uniform(0.15, 0.85) * CROP, 0, max(0, W - CROP))),
                      int(np.clip(y - rnd.uniform(0.15, 0.85) * CROP, 0, max(0, H - CROP)))))
    if not bx or rnd.random() < 0.25:                          # a crop without a ball, if one fits
        for _ in range(10):
            cx, cy = rnd.randint(0, max(0, W - CROP)), rnd.randint(0, max(0, H - CROP))
            if all(not (cx - 2 * b[2] <= b[0] <= cx + CROP + 2 * b[2] and cy - 2 * b[3] <= b[1] <= cy + CROP + 2 * b[3]) for b in bx):
                crops.append((cx, cy)); break
    for k, (cx, cy) in enumerate(crops):
        c = np.zeros((CROP, CROP, 3), np.uint8) + 114
        part = im[cy:cy + CROP, cx:cx + CROP]
        c[:part.shape[0], :part.shape[1]] = part
        lines = []
        for x, y, w, h in bx:
            x, y = x - cx, y - cy
            if 0 <= x < part.shape[1] and 0 <= y < part.shape[0]:
                w, h = max(w, 4.0), max(h, 4.0)
                lines.append(f"0 {x / CROP:.6f} {y / CROP:.6f} {min(w, CROP) / CROP:.6f} {min(h, CROP) / CROP:.6f}")
        name = f"{st}_{r['key']}_{r['t']:09.3f}_{k}".replace(".", "_")
        if frames == 3:               # lossless: JPEG mixes the channels' detail and blurs exactly the movement
            cv2.imwrite(str(ds / "images" / sp / f"{name}.png"), c)
        else:
            cv2.imwrite(str(ds / "images" / sp / f"{name}.jpg"), c, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (ds / "labels" / sp / f"{name}.txt").write_text("\n".join(lines))
        n[sp] += 1; n["balls"] += len(lines); n["empty"] += 0 if lines else 1
    return n


def build(d, seed=0, max_frames=6000, frames=1, workers=None):
    rnd = random.Random(seed)
    ds = d / "train" / ("dataset3" if frames == 3 else "dataset")
    shutil.rmtree(ds, ignore_errors=True)
    for sp in ("train", "val"):
        (ds / "images" / sp).mkdir(parents=True); (ds / "labels" / sp).mkdir(parents=True)
    rows = cap(frames_from(d), max_frames, rnd)
    fix = fixtures(rows)
    typical = {}                                                   # per video: typical ball size (for negatives)
    for _, r, _, boxes, _, _ in rows:
        for b in boxes:
            typical.setdefault(r["key"], []).append(max(b[2], b[3]))
    typical = {k: float(np.median(v)) for k, v in typical.items()}
    tasks = [(d, ds, st, r, img, boxes, maybe, reviewed, fix.get(r["key"], []), typical.get(r["key"]), frames)
             for st, r, img, boxes, maybe, reviewed in rows]
    n = {"train": 0, "val": 0, "balls": 0, "empty": 0, "dropped_fixture": 0, "dropped_colour": 0, "no_motion": 0}
    workers = workers or (min(6, os.cpu_count() or 2) if frames == 3 else 1)
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            for x in pool.imap_unordered(build_one, tasks, chunksize=8):
                for k in n:
                    n[k] += x[k]
    else:
        for t in tasks:
            x = build_one(t)
            for k in n:
                n[k] += x[k]
    (ds / "data.yaml").write_text(f"path: {ds.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: ball\n")
    return ds / "data.yaml", n, sum(1 for x in rows if x[5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir"); ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--imgsz", type=int, default=CROP)
    ap.add_argument("--base", default=str(WEB / "models" / "yolo11s.pt")); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--build-only", action="store_true"); ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--max-frames", type=int, default=6000, help="frames used (about 7 minutes per 1000 per round)")
    ap.add_argument("--frames", type=int, default=1, choices=[1, 3],
                    help="3 = the three-frame (motion) model: the frames 1/30 s before and after as extra channels")
    ap.add_argument("--no-check", action="store_true", help="skip the comparison on the evaluation frames at the end")
    ap.add_argument("--device", default="auto", help="auto = the graphics card when it works, else cpu; or cpu / gpu")
    a = ap.parse_args()
    if a.device == "auto" and not a.build_only and Path(sys.executable).resolve() != GPU_PY.resolve():
        idx = find_gpu()           # run this same training in the GPU environment and wait for it (the app watches
        if idx is not None:        # this process and status.json)
            import subprocess
            env = dict(os.environ, **GPU_ENV, HIP_VISIBLE_DEVICES=idx, TT_MAIN_PYTHON=sys.executable)
            print(f"training on the graphics card (device {idx})", flush=True)
            sys.exit(subprocess.run([str(GPU_PY), "-u", __file__, *sys.argv[1:], "--device", "gpu"], env=env).returncode)
        print("graphics card not available: training on the processor", flush=True)
    gpu = a.device == "gpu"
    d = Path(a.dir).resolve()
    stop = d / "train" / "stop"
    stop.unlink(missing_ok=True)
    st = Status(d)
    try:
        st.set(state="building", message="Preparing the training pictures")
        yaml, n, n_rev = build(d, max_frames=a.max_frames, frames=a.frames)
        st.set(message=f"{n['train']} training and {n['val']} check pictures ({n['balls']} balls, {n_rev} frames you "
                       f"reviewed)", data=n)
        print(st.s["message"], flush=True)
        if a.build_only:
            st.set(state="stopped", message=st.s["message"] + "; built only"); return
        if stop.exists():
            st.set(state="stopped", message="Stopped before training"); return
        from ultralytics import YOLO
        if gpu:
            cpu_nms_on_gpu()
        model = YOLO(a.base)
        run_dir = d / "train" / "runs"
        run_name = "ball3" if a.frames == 3 else "ball"

        def on_batch(tr):
            if stop.exists():
                tr.stop = True

        def on_epoch(tr):
            m = {k.split("/")[-1].replace("(B)", ""): round(float(v), 4) for k, v in (tr.metrics or {}).items()}
            st.set(state="training", epoch=tr.epoch + 1, epochs=tr.epochs, metrics=m,
                   message=f"Round {tr.epoch + 1} of {tr.epochs}: finds {m.get('recall', 0) * 100:.0f}% of the balls "
                           f"in the check pictures, {m.get('precision', 0) * 100:.0f}% of its finds are balls")
            print(st.s["message"], flush=True)
            if stop.exists():
                tr.stop = True

        model.add_callback("on_train_batch_end", on_batch)
        model.add_callback("on_fit_epoch_end", on_epoch)
        st.set(state="training", epochs=a.epochs, message="Training started on the " +
               ("graphics card" if gpu else "processor") + " (the first round takes longest)", device="gpu" if gpu else "cpu")
        colour = dict(hsv_h=0.02, hsv_s=0.5, hsv_v=0.4) if a.frames == 1 else \
            dict(hsv_h=0.0, hsv_s=0.0, hsv_v=0.0)      # the channels are 3 moments, not colours: don't mix them
        model.train(data=str(yaml), imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, device=0 if gpu else "cpu",
                    amp=False,                        # mixed precision isn't checked on this card; full precision
                    workers=min(6, os.cpu_count() or 2), project=str(run_dir), name=run_name, exist_ok=True,
                    patience=15, cos_lr=True, close_mosaic=10, fraction=a.fraction, plots=False, verbose=False,
                    # small objects: no zooming out (scale), no rotation; colour and flips are fine
                    scale=0.2, translate=0.1, degrees=0.0, mosaic=0.5, mixup=0.0, fliplr=0.5, flipud=0.0, **colour)
        best = run_dir / run_name / "weights" / "best.pt"
        if not best.exists():
            best = run_dir / run_name / "weights" / "last.pt"
        if not best.exists():
            raise RuntimeError("training stopped before the first round finished: no model saved")
        st.set(state="exporting", message="Saving the model for the graphics card")
        out = d / "models"; out.mkdir(exist_ok=True)
        name = ("ball3-" if a.frames == 3 else "ball-") + time.strftime("%Y%m%d-%H%M")
        shutil.copy2(best, out / f"{name}.pt")
        # fully convolutional: trained on CROP crops, run on EXPORT-sized tiles (fewer GPU calls per frame)
        onnx = YOLO(str(out / f"{name}.pt")).export(format="onnx", imgsz=EXPORT, dynamic=False, simplify=False)
        Path(onnx).replace(out / f"{name}.onnx")
        (out / f"{name}.json").write_text(json.dumps({"ball_px": BALL_PX, "input": EXPORT, "crop": CROP, "data": n,
                                                     "frames": a.frames, "step_s": STEP_S,
                                                     "metrics": st.s.get("metrics"), "base": Path(a.base).name}))
        early = stop.exists()
        st.set(state="exporting", model=str(out / f"{name}.onnx"),
               message="Checking it against the old tracker on the evaluation frames")
        import subprocess                               # the comparison is ready on the page when training ends
        # the check runs in the main environment (onnxruntime with DirectML), not the GPU training one
        main_py = os.environ.get("TT_MAIN_PYTHON") or sys.executable
        ev = subprocess.run([main_py, str(HERE / "evaluate.py"), str(d), "--model", str(out / f"{name}.onnx")]
                            if not a.no_check else [main_py, "-c", "print('check skipped')"],
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
        note = "" if ev.returncode == 0 else " (the comparison failed: see logs; run it from the page)"
        st.set(state="stopped" if early else "done", model=str(out / f"{name}.onnx"),
               message=("Stopped early; " if early else "") + f"model saved as {name}{note}")
        print(st.s["message"], ev.stdout[-600:], ev.stderr[-600:], flush=True)
    except Exception as e:
        st.set(state="failed", message=f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
