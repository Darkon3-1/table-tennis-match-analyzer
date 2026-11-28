"""BlurBall / WASB (ONNX, models/blurball) against the current ball model on the hand-checked evaluation frames.

python ballmodel/eval_blurball.py [--size 512x288,768x432] [--models blurball,wasb,current]

For every checked frame (ballmodel/evaluate.py eval_frames: the Ball tracking model page's evaluation set, never
trained on): the frames +-0.15 s are decoded at the native rate, the checked picture is matched to the decoded frame
that looks most like it, and
  - blurball / wasb get that frame with the previous and next distinct frames (duplicates skipped), the whole picture
    resized to the model size, ImageNet-normalised; the middle heatmap -> sigmoid -> blobs (threshold) -> the
    highest-scoring blob, mapped back to the frame;
  - current = the active trained model (ball_model.ModelDetector) on the same frame, its most confident box.
A detection is found when within max(1.5 ball sizes, 1% of the picture height) of a checked ball (as evaluate.py).
Reports recall / precision / F1, recall on balls in play (not "held"), recall among the top-3 blobs, ms per frame.
Read-only: writes only ballmodel/eval_blurball.json.
"""
import argparse, json, math, sys, time
from pathlib import Path

import cv2
import numpy as np

WEB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEB / "ballmodel")); sys.path.insert(0, str(WEB / "pipeline")); sys.path.insert(0, str(WEB))
import cvcommon as cc  # noqa: E402
import evaluate as E  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)


def blobs(hm, thr):
    """(x, y, score) of each blob above thr in a sigmoid heatmap, best first."""
    m = (hm > thr).astype(np.uint8)
    n, lab = cv2.connectedComponents(m)
    out = []
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        w = hm[ys, xs]
        out.append((float((xs * w).sum() / w.sum()), float((ys * w).sum() / w.sum()), float(w.sum())))
    return sorted(out, key=lambda b: -b[2])


def prep(frames, size):
    w, h = size
    chans = []
    for f in frames:
        im = cv2.cvtColor(cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        chans.append(((im - MEAN) / STD).transpose(2, 0, 1))
    return np.concatenate(chans, 0)[None]


def triple(row, d):
    """The checked frame and its previous / next distinct frames, from the video at the native rate."""
    ref = cv2.imread(str(d / row["img_key"]))
    if ref is None:
        return None
    small = lambda im: cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (192, 108)).astype(np.int16)
    r = small(ref)
    fr = [im for _, im in cc.frames(row["video"], max(0.0, row["t"] - 0.15), row["t"] + 0.15, fps=None,
                                    W=row["W"], H=row["H"])]
    if len(fr) < 3:
        return None
    sm = [small(im) for im in fr]
    k = int(np.argmin([np.mean(np.abs(g - r)) for g in sm]))
    same = lambda a, b: np.mean(np.abs(sm[a] - sm[b])) < 0.3
    p = k - 1
    while p > 0 and same(p, k):
        p -= 1
    n = k + 1
    while n < len(fr) - 1 and same(n, k):
        n += 1
    if p < 0 or n >= len(fr):
        return None
    return fr[p], fr[k], fr[n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="512x288,768x432"); ap.add_argument("--models", default="blurball,wasb,current")
    ap.add_argument("--thr", type=float, default=0.5)
    a = ap.parse_args()
    d = WEB / "data" / "ballmodel"
    rows = E.eval_frames(d)
    sizes = [tuple(int(v) for v in s.split("x")) for s in a.size.split(",")]
    import onnxruntime as ort
    sess = {n: ort.InferenceSession(str(WEB / "models" / "blurball" / f"{n}.onnx"), providers=["CPUExecutionProvider"])
            for n in a.models.split(",") if n in ("blurball", "wasb")}
    cur = None
    if "current" in a.models:
        from app.worker import active_ball_model
        from ball_model import ModelDetector
        cur = ModelDetector(str(active_ball_model()), "auto")
    arms = [f"{n}@{w}x{h}" for n in sess for w, h in sizes] + (["current"] if cur else [])
    st = {k: {"found": 0, "alarm": 0, "with": 0, "play": 0, "found_play": 0, "top3": 0, "ms": 0.0, "n": 0} for k in arms}
    for i, row in enumerate(rows):
        tr = triple(row, d)
        if tr is None:
            continue
        W, H = row["W"], row["H"]
        tol = lambda b: max(1.5 * max(b[2], b[3]), 0.01 * H)
        hit = lambda x, y: any(math.hypot(x - b[0], y - b[1]) <= tol(b) for b in row["truth"])
        preds = {}
        for n, s in sess.items():
            for w, h in sizes:
                t0 = time.time()
                out = s.run(None, {"frames": prep(tr, (w, h))})[0][0, 1]
                hm = 1 / (1 + np.exp(-out))
                bl = [(x * W / w, y * H / h, sc) for x, y, sc in blobs(hm, a.thr)]
                preds[f"{n}@{w}x{h}"] = (bl, (time.time() - t0) * 1000)
        if cur is not None:
            t0 = time.time()
            bs = sorted(cur.boxes(tr[1]), key=lambda b: -b[4])
            preds["current"] = ([(b[0], b[1], b[4]) for b in bs if b[4] >= 0.3], (time.time() - t0) * 1000)
        for k, (bl, ms) in preds.items():
            s = st[k]; s["ms"] += ms; s["n"] += 1
            if row["truth"]:
                s["with"] += 1; s["play"] += 0 if row.get("held") else 1
                s["top3"] += any(hit(x, y) for x, y, _ in bl[:3])
            if not bl:
                continue
            x, y, _ = bl[0]
            if hit(x, y):
                s["found"] += 1; s["found_play"] += 0 if row.get("held") else 1
            else:
                s["alarm"] += 1
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(rows)} frames", flush=True)
    res = {}
    for k, s in st.items():
        rec = s["found"] / max(1, s["with"]); prec = s["found"] / max(1, s["found"] + s["alarm"])
        res[k] = {"recall": round(rec, 3), "precision": round(prec, 3), "f1": round(2 * rec * prec / max(1e-9, rec + prec), 3),
                  "recall_in_play": round(s["found_play"] / max(1, s["play"]), 3), "recall_top3": round(s["top3"] / max(1, s["with"]), 3),
                  "frames": s["n"], "with_ball": s["with"], "ms_per_frame": round(s["ms"] / max(1, s["n"]), 1)}
        print(f"{k:22} recall {res[k]['recall']:.3f}  precision {res[k]['precision']:.3f}  F1 {res[k]['f1']:.3f}  "
              f"in play {res[k]['recall_in_play']:.3f}  top-3 {res[k]['recall_top3']:.3f}  {res[k]['ms_per_frame']} ms  ({s['n']} frames)")
    (WEB / "ballmodel" / "eval_blurball.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
