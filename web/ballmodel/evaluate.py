"""How well does ball tracking find the ball: the classical detector against the trained model, on the frames
someone checked by hand (the evaluation set on the Ball tracking model page; never trained on).

python ballmodel/evaluate.py <data/ballmodel> [--model path.onnx] [--pad 1.0]

For each video with evaluation frames, the whole ball step (pipeline/ball.py: detection + tracking) runs on short
windows around those frames, once per detector, in scratch run folders under <dir>/eval_runs (the match's own
files are copied there, never written). Per evaluation frame the tracked ball (ball.jsonl: at most one per frame)
is compared with the hand-checked balls:
  found      = a tracked ball within 1.5 ball sizes of a checked ball,
  false alarm= a tracked ball where no checked ball is.
recall = found / frames with a ball; precision = found / tracked balls; recall_in_play leaves out frames tagged
"held" in <dir>/eval_tags.json (ball in a hand or on the floor). A video that isn't an app match gets its table
found first (table.py), so the search area is the real one. Writes <dir>/eval.json.
"""
import argparse, json, math, shutil, sqlite3, subprocess, sys, time, os
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEB = HERE.parent
sys.path.insert(0, str(WEB / "pipeline"))
import cvcommon as cc                                   # noqa: E402
import numpy as np                                      # noqa: E402

COPY = ("dense.jsonl", "detections.jsonl", "player.jsonl", "table.json", "settings.json")


def data_dir():
    return Path(os.environ.get("TT_DATA", WEB / "data"))


def eval_frames(d):
    db = data_dir() / "app.db"
    if not db.exists():
        return []
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rev = {r[0]: json.loads(r[1] or "[]") for r in
               c.execute("SELECT img, balls FROM ball_reviews WHERE eval = 1 AND status = 'confirmed'")}
        runs = {str(Path(r[0]).resolve()).lower(): r[1] for r in c.execute("SELECT video_path, run_dir FROM matches")
                if r[0]}
    except sqlite3.OperationalError:
        return []
    finally:
        c.close()
    out = []
    tf = d / "eval_tags.json"                          # {img: "held"}: the checked ball is in a hand / on the floor
    tags = json.loads(tf.read_text(encoding="utf-8")) if tf.exists() else {}
    for st in ("auto", "club", "test"):
        f = d / st / "labels.jsonl"
        if not f.exists():
            continue
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            img = f"{st}/{r['img']}"
            if img in rev:
                out.append(dict(r, img_key=img, truth=rev[img], held=tags.get(img) == "held",
                                run=runs.get(str(Path(r["video"]).resolve()).lower())))
    return out


def table_for(video, rows, work):
    """A video that isn't one of the app's matches has no table.json: find the table once (pipeline/table.py), so
    both detectors search the same area as in a real analysis (the table and the players, not the next tables)."""
    work.mkdir(parents=True, exist_ok=True)
    if not (work / "table.json").exists():
        r0 = rows[0]
        (work / "detect_meta.json").write_text(json.dumps({"W": r0["W"], "H": r0["H"], "fps": cc.probe_fps(video),
                                                           "duration": max(r["t"] for r in rows) + 2, "video": video}))
        subprocess.run([sys.executable, str(WEB / "pipeline" / "table.py"), str(work)], capture_output=True)
    return work / "table.json" if (work / "table.json").exists() else None


def run_ball(video, rows, work, detector, model, pad, table=None):
    work.mkdir(parents=True, exist_ok=True)
    r0 = rows[0]
    if r0.get("run") and Path(r0["run"]).exists():
        for n in COPY:
            if (Path(r0["run"]) / n).exists():
                shutil.copy2(Path(r0["run"]) / n, work / n)
        meta = json.loads((Path(r0["run"]) / "detect_meta.json").read_text())
    else:
        meta = {"W": r0["W"], "H": r0["H"], "fps": cc.probe_fps(video), "duration": max(r["t"] for r in rows) + pad + 1}
        if table:
            shutil.copy2(table, work / "table.json")
    meta["video"] = video
    (work / "detect_meta.json").write_text(json.dumps(meta))
    (work / "strokes.json").write_text(json.dumps([{"t": r["t"]} for r in sorted(rows, key=lambda r: r["t"])]))
    cmd = [sys.executable, str(WEB / "pipeline" / "ball.py"), str(work), "--windows", "strokes", "--pad", str(pad)]
    if detector == "model":
        cmd += ["--detector", "model", "--model", str(model)]
    t = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode:
        raise RuntimeError(f"ball.py ({detector}) failed: {p.stderr[-400:]}")
    tracks = json.loads((work / "ball_tracks.json").read_text())
    return cc.load_jsonl(work / "ball.jsonl"), tracks, time.time() - t, float(meta["fps"])


def align(video, rows, d, tracks, fps_native):
    """Each checked frame's time on ball.py's own frame clock. The checked pictures were decoded separately
    (different seek point and frame rate), which lands a few frames off -- 50+ px for a fast ball. The windows
    ball.py searched are decoded again exactly as it does (same start, native rate) and every checked picture is
    matched to the decoded frame that looks most like it (+-0.2 s). Sets r["t_al"]."""
    import cv2, numpy as np
    small = lambda im: cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (192, 108)).astype(np.int16)
    refs = []
    for r in rows:
        im = cv2.imread(str(d / r["img_key"]))
        refs.append(small(im) if im is not None else None)
    W, H = rows[0]["W"], rows[0]["H"]
    rate = tracks.get("fps") or fps_native
    for w0, w1 in tracks.get("windows", []):
        want = [i for i, r in enumerate(rows) if w0 - 0.01 <= r["t"] <= w1 + 0.01 and refs[i] is not None]
        if not want:
            continue
        fr = [(t, small(im)) for t, im in cc.frames(video, w0, w1, fps=None if rate >= fps_native - 0.5 else rate,
                                                    W=W, H=H)]
        for i in want:
            cand = [(float(np.mean(np.abs(g - refs[i]))), t) for t, g in fr if abs(t - rows[i]["t"]) <= 0.2]
            if cand:
                rows[i]["t_al"] = min(cand)[1]


def score(rows, pred, fps):
    pts = sorted(pred, key=lambda r: r["t"])
    ts = [r["t"] for r in pts]
    import bisect
    found = alarms = with_ball = tracked = play = found_play = 0
    for r in rows:
        t = r.get("t_al", r["t"])                       # the matched frame on ball.py's clock (see align)
        k = bisect.bisect_left(ts, t)
        near = [pts[j] for j in (k - 1, k) if 0 <= j < len(pts) and abs(pts[j]["t"] - t) <= 0.6 / max(fps, 1)]
        p = min(near, key=lambda q: abs(q["t"] - t)) if near else None
        if r["truth"]:
            with_ball += 1
            play += 0 if r.get("held") else 1
        if p is None or p.get("x") is None:
            continue
        tracked += 1
        tol = lambda b: max(1.5 * max(b[2], b[3]), 0.01 * r["H"])
        if any(math.hypot(p["x"] - b[0], p["y"] - b[1]) <= tol(b) for b in r["truth"]):
            found += 1
            found_play += 0 if r.get("held") else 1
        else:
            alarms += 1
    return {"found": found, "alarms": alarms, "with_ball": with_ball, "tracked": tracked,
            "in_play": play, "found_in_play": found_play}


def summary(s, secs, frames):
    rec = s["found"] / s["with_ball"] if s["with_ball"] else None
    prec = s["found"] / s["tracked"] if s["tracked"] else None
    f1 = 2 * rec * prec / (rec + prec) if rec and prec else 0.0
    rp = s["found_in_play"] / s["in_play"] if s.get("in_play") else None
    return {"recall": round(rec, 3) if rec is not None else None, "precision": round(prec, 3) if prec is not None else None,
            "recall_in_play": round(rp, 3) if rp is not None else None, "in_play": s.get("in_play"),
            "found_in_play": s.get("found_in_play"),
            "f1": round(f1, 3), "found": s["found"], "false_alarms": s["alarms"], "with_ball": s["with_ball"],
            "ms_per_frame": round(1000 * secs / max(frames, 1), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir"); ap.add_argument("--model", default=None); ap.add_argument("--pad", type=float, default=1.0)
    ap.add_argument("--unseen-only", action="store_true", help="only the whole test videos (quick check; eval.json kept)")
    ap.add_argument("--out", default="eval.json")
    a = ap.parse_args()
    d = Path(a.dir).resolve()
    model = a.model
    if not model:
        st = d / "train" / "status.json"
        model = json.loads(st.read_text()).get("model") if st.exists() else None
    rows = eval_frames(d)
    if a.unseen_only:
        rows = [r for r in rows if r.get("img_key", "").startswith("test/")]
    if not rows:
        (d / "eval.json").write_text(json.dumps({"when": time.time(), "n_frames": 0, "message":
                                                 "No evaluation frames yet: mark some on the review page."}))
        print("no evaluation frames"); return
    by = {}
    for r in rows:
        by.setdefault(r["video"], []).append(r)
    dets = ["classical"] + (["model"] if model and Path(model).exists() else [])
    tot = {k: {"found": 0, "alarms": 0, "with_ball": 0, "tracked": 0, "in_play": 0, "found_in_play": 0} for k in dets}
    unseen = {k: {"found": 0, "alarms": 0, "with_ball": 0, "tracked": 0, "in_play": 0, "found_in_play": 0} for k in dets}
    secs = {k: 0.0 for k in dets}; frames = {k: 0 for k in dets}
    per_video = []
    runs_dir = d / ("eval_runs_unseen" if a.unseen_only else "eval_runs")
    shutil.rmtree(runs_dir, ignore_errors=True)
    for i, (video, rs) in enumerate(by.items()):
        pv = {"video": Path(video).name, "frames": len(rs)}
        tbl = None if rs[0].get("run") else table_for(video, rs, runs_dir / f"v{i}" / "table")
        pv["table"] = bool(tbl)
        for n, k in enumerate(dets):
            pred, tracks, el, fps = run_ball(video, rs, runs_dir / f"v{i}" / k, k, model, a.pad, tbl)
            if n == 0:                                   # both detectors search the same windows
                align(video, rs, d, tracks, cc.probe_fps(video))
                pv["aligned"] = sum(1 for r in rs if "t_al" in r)
                pv["shift_frames"] = round(float(np.median([abs(r["t_al"] - r["t"]) * fps for r in rs if "t_al" in r]
                                                           or [0])), 1)
            s = score(rs, pred, fps)
            for x in s:
                tot[k][x] += s[x]
                if rs[0].get("img_key", "").startswith("test/"):     # whole videos never trained on
                    unseen[k][x] += s[x]
            secs[k] += float(tracks.get("secs") or el); frames[k] += int(tracks.get("frames") or len(pred))
            pv[k] = s
        pv["unseen"] = rs[0].get("img_key", "").startswith("test/")
        per_video.append(pv)
        print(f"[{i + 1}/{len(by)}] {Path(video).name[:50]}: " +
              "; ".join(f"{k} found {pv[k]['found']}/{pv[k]['with_ball']}, {pv[k]['alarms']} false" for k in dets), flush=True)
    out = {"when": time.time(), "n_frames": len(rows), "n_balls": sum(len(r["truth"]) for r in rows),
           "model_path": model if "model" in dets else None, "per_video": per_video}
    for k in dets:
        out[k] = summary(tot[k], secs[k], frames[k])
        if unseen[k]["with_ball"] or unseen[k]["tracked"]:
            out[k]["unseen"] = summary(unseen[k], secs[k], frames[k])
    tmp = d / (a.out + ".tmp"); tmp.write_text(json.dumps(out, indent=1)); tmp.replace(d / a.out)
    if out.get("model_path") and not a.unseen_only:      # per model, for the page's "in use" / "newer" lines
        (d / f"eval_{Path(out['model_path']).stem}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in dets}))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
