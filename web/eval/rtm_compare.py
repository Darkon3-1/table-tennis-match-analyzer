"""RTMPose-m (rtmlib, ONNX on CPU) against the current YOLO pose, on the same frames and person boxes (read-only on the
match data: works in data/eval_runs/rtm/<id>/run copies).

python eval/rtm_compare.py --matches 10,13,19

Per match: copy the p2 eval run (no clips / frames); for every dense.jsonl row (30 fps, the player's box) decode the
frame and run RTMPose-m with that box; write the copy's dense.jsonl with RTMPose keypoints (same t / box / conf); run
strokes.py on both (the worker's options) and score:
  candidates / candidate recall   pose stroke candidates within 0.35 s of a labelled real stroke (stroke windows)
  edge joints                     confident joints (>= 0.35) within 1% of the picture edge
  jitter                          median frame-to-frame wrist movement / box height while the box hardly moves
Writes eval/rtm_compare.json.
"""
import argparse, json, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np

WEB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEB / "pipeline"))
import cvcommon as cc  # noqa: E402

MODEL = next((WEB / "models" / "rtmpose").rglob("end2end.onnx"))
STROKE_OPTS = ["--min-speed", "1.5", "--rally-speed", "0.7", "--rally-window", "6"]


def copy_run(mid):
    src = WEB / "data" / "eval_runs" / "p2" / str(mid) / "run"
    dst = WEB / "data" / "eval_runs" / "rtm" / str(mid) / "run"
    if not dst.exists():
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("clips", "frames", "exports", "*.mp4"))
    return src, dst


def rtm_dense(run, out):
    from rtmlib import RTMPose
    pose = RTMPose(onnx_model=str(MODEL), model_input_size=(192, 256), backend="onnxruntime", device="cpu")
    rows = [json.loads(l) for l in open(run / "dense.jsonl", encoding="utf-8") if l.strip()]
    m = cc.meta(run)
    by_seg = {}
    for r in rows:
        by_seg.setdefault(r.get("seg", 0), []).append(r)
    t0 = time.time(); n = 0
    with open(out, "w", encoding="utf-8") as f:
        for seg, rs in sorted(by_seg.items()):
            ts = np.array([r["t"] for r in rs]); i = 0
            for t, im in cc.frames(m["video"], rs[0]["t"] - 0.02, rs[-1]["t"] + 0.05, fps=30, W=m["W"], H=m["H"]):
                while i < len(rs) and rs[i]["t"] < t - 0.02:
                    i += 1
                if i >= len(rs):
                    break
                if abs(rs[i]["t"] - t) > 0.02:
                    continue
                r = rs[i]
                kps, sc = pose(im, bboxes=[r["box"]])
                kp = [[round(float(x), 1), round(float(y), 1), round(float(min(1.0, s)), 3)] for (x, y), s in zip(kps[0], sc[0])]
                f.write(json.dumps({**r, "kp": kp}) + "\n"); n += 1; i += 1
    return n, time.time() - t0, len(rows)


def quality(run, W, H):
    rows = [json.loads(l) for l in open(run / "dense.jsonl", encoding="utf-8") if l.strip()]
    edge = conf = 0; jit = []
    prev = None
    for r in rows:
        kp = np.array(r["kp"]); ok = kp[:, 2] >= cc.MINC
        conf += ok.sum()
        edge += (ok & ((kp[:, 0] < 0.01 * W) | (kp[:, 0] > 0.99 * W) | (kp[:, 1] > 0.99 * H))).sum()
        if prev is not None and abs(r["t"] - prev["t"]) < 0.05:
            b, pb = np.array(r["box"]), np.array(prev["box"]); bh = b[3] - b[1]
            if np.abs(b - pb).max() < 0.02 * bh:
                for j in (9, 10):
                    if kp[j, 2] >= cc.MINC and prev["kp"][j][2] >= cc.MINC:
                        jit.append(np.hypot(kp[j, 0] - prev["kp"][j][0], kp[j, 1] - prev["kp"][j][1]) / bh)
        prev = r
    return {"edge_share": round(edge / max(1, conf), 4), "confident_per_frame": round(conf / max(1, len(rows)), 2),
            "wrist_jitter": round(float(np.median(jit)), 4) if jit else None}


def recall(run, mid):
    L = json.loads((WEB / "eval" / "labels" / f"match_{mid}.json").read_text(encoding="utf-8"))
    S = sorted(s["t"] for s in json.loads((run / "strokes.json").read_text()))
    real = [t for w in L.get("stroke_windows", []) for t in (w.get("real_times") or [])]
    win = [(w["t0"], w["t1"]) for w in L.get("stroke_windows", [])]
    found = sum(1 for t in real if any(abs(s - t) <= 0.35 for s in S))
    inside = sum(1 for s in S if any(a - 0.5 <= s <= b + 0.5 for a, b in win))
    return {"candidates": len(S), "in_windows": inside, "real": len(real), "found": found,
            "recall": round(found / max(1, len(real)), 3)}


def strokes(run, hand="right"):
    subprocess.run([sys.executable, str(WEB / "pipeline" / "strokes.py"), str(run), "--hand", hand] + STROKE_OPTS,
                   cwd=str(WEB / "pipeline"), capture_output=True, text=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--matches", default="10,13,19")
    a = ap.parse_args()
    res = {}
    for mid in [int(x) for x in a.matches.split(",")]:
        src, dst = copy_run(mid)
        m = cc.meta(src)
        n, secs, total = rtm_dense(src, dst / "dense.jsonl")
        print(f"match {mid}: RTMPose on {n}/{total} rows in {secs:.0f} s ({1000 * secs / max(1, n):.0f} ms/frame)", flush=True)
        strokes(dst)
        yolo_q, rtm_q = quality(src, m["W"], m["H"]), quality(dst, m["W"], m["H"])
        yolo_r, rtm_r = recall(src, mid), recall(dst, mid)
        res[mid] = {"yolo": {**yolo_q, **yolo_r}, "rtmpose": {**rtm_q, **rtm_r}, "ms_per_frame": round(1000 * secs / max(1, n))}
        for k in ("yolo", "rtmpose"):
            print(f"   {k:8} {res[mid][k]}", flush=True)
    (WEB / "eval" / "rtm_compare.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
