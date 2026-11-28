"""Can the ball model see the toss? Ball detections around the server in the 1.6 s before labelled serves, against
the same window before the player's labelled rally strokes and while the opponent serves.

python eval/toss_probe.py --tag p2 [--matches 3-22] [--out eval/cache/toss_probe.json]

Per window: the trained ball model (app's active model) on every frame of a crop around the player's upper body and
the space above it; detections linked into short tracks; the strongest near-vertical rise is reported (rise in body
heights, sideways drift, number of points, start distance from the free wrist).
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np

WEB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEB)); sys.path.insert(0, str(WEB / "pipeline")); sys.path.insert(0, str(WEB / "eval"))
import cvcommon as cc  # noqa: E402
from replay import matches  # noqa: E402

PRE, POST = 2.0, 0.15
MIN_CONF = 0.3


def tracks_of(dets, bh):
    """Link (t, x, y, score) detections into tracks: next point within 0.12 s and 0.35 body heights."""
    dets = sorted(dets)
    tracks = []
    for d in dets:
        best = None
        for tr in tracks:
            p = tr[-1]
            if 0 < d[0] - p[0] <= 0.12 and math.hypot(d[1] - p[1], d[2] - p[2]) <= 0.35 * bh:
                if best is None or math.hypot(d[1] - p[1], d[2] - p[2]) < math.hypot(d[1] - best[-1][1], d[2] - best[-1][2]):
                    best = tr
        if best is not None:
            best.append(d)
        else:
            tracks.append([d])
    return [t for t in tracks if len(t) >= 3]


def rise_features(tracks, bh, wrist):
    """The best rise: (rise/bh, drift/rise, n points, start-to-wrist/bh, t_peak)."""
    best = None
    for tr in tracks:
        ys = np.array([p[2] for p in tr]); ip = int(np.argmin(ys))          # the peak (smallest y)
        if ip == 0:
            continue
        i0 = int(np.argmax(ys[:ip + 1]))                                     # lowest point before the peak
        rise = ys[i0] - ys[ip]
        if rise <= 0:
            continue
        drift = abs(tr[ip][1] - tr[i0][1]) / rise
        dw = (math.hypot(tr[i0][1] - wrist[0], tr[i0][2] - wrist[1]) / bh) if wrist is not None else None
        f = {"rise": round(rise / bh, 3), "drift": round(drift, 2), "n": ip - i0 + 1, "wrist_d": None if dw is None else round(dw, 2),
             "t_peak": round(tr[ip][0], 3), "t_start": round(tr[i0][0], 3)}
        if best is None or f["rise"] > best["rise"]:
            best = f
    return best


def probe(run, video, t, det, dense, hand, W, H):
    k = dense.near(t - 0.5, 0.6)
    if k is None:
        return None
    x0, y0, x1, y1 = dense.box[k]; bh = float(y1 - y0)
    cx0, cy0 = max(0, x0 - 0.7 * bh), max(0, y0 - 0.9 * bh)
    cx1, cy1 = min(W, x1 + 0.7 * bh), min(H, y0 + 0.75 * bh)
    crop = (int(cx0), int(cy0), int(cx1 - cx0), int(cy1 - cy0))
    dets = []
    for tt, im in cc.frames(video, max(0, t - PRE), t + POST, fps=None, crop=crop, W=W, H=H):
        for bx, by, bw, bhh, sc in det.boxes(im):
            if sc >= MIN_CONF:
                dets.append((tt, bx + crop[0], by + crop[1], sc))
    j = cc.LWR if hand == "right" else cc.RWR
    kw = dense.near(t - 0.6, 0.5)
    wrist = dense.kp[kw, j, :2] if kw is not None and dense.kp[kw, j, 2] >= cc.MINC else None
    f = rise_features(tracks_of(dets, bh), bh, wrist)
    wr = []                                          # the free wrist over the window (for the "ball held" cue)
    for tt in np.arange(t - PRE, t + POST, 0.05):
        kk = dense.near(tt, 0.06)
        if kk is not None and dense.kp[kk, j, 2] >= cc.MINC:
            wr.append([round(float(tt), 3), round(float(dense.kp[kk, j, 0]), 1), round(float(dense.kp[kk, j, 1]), 1)])
    return {"t": t, "n_dets": len(dets), "best": f, "bh": round(bh, 1),
            "dets": [[round(a, 3), round(b, 1), round(c, 1), round(d, 2)] for a, b, c, d in dets], "wrist": wr}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="p2"); ap.add_argument("--matches", default="3-22")
    ap.add_argument("--out", default=str(WEB / "eval" / "cache" / "toss_probe.json"))
    ap.add_argument("--neg-per-match", type=int, default=6)
    ap.add_argument("--min-conf", type=float, default=0.3)
    a = ap.parse_args()
    global MIN_CONF
    MIN_CONF = a.min_conf
    from app import worker
    from ball_model import ModelDetector
    det = ModelDetector(str(worker.active_ball_model()), "auto", conf=min(0.2, MIN_CONF))
    out = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {}
    for mid in matches(a.matches):
        if str(mid) in out:
            continue
        run = WEB / "data" / "eval_runs" / a.tag / str(mid) / "run"
        m = cc.meta(run); W, H = m["W"], m["H"]
        L = json.loads((WEB / "eval" / "labels" / f"match_{mid}.json").read_text(encoding="utf-8"))
        dense = cc.Dense(run)
        serves = [x["t"] for x in L.get("serve_truth", []) if x.get("is_serve")]
        serves += [x["t"] for x in L.get("serves", []) if x.get("server") == "player" and all(abs(x["t"] - s) > 1 for s in serves)]
        opp_serves = [x["t"] for x in L.get("serves", []) if x.get("server") == "opponent"]
        rally = [t for w in L.get("stroke_windows", []) for t in (w.get("real_times") or [])
                 if all(abs(t - s) > 2.0 for s in serves + opp_serves + list(w.get("serve_times") or []))]
        rally = rally[:: max(1, len(rally) // a.neg_per_match)][:a.neg_per_match]
        res = {"serve": [], "opp_serve": [], "rally": []}
        for kind, ts in (("serve", serves), ("opp_serve", opp_serves[:a.neg_per_match]), ("rally", rally)):
            for t in ts:
                r = probe(run, m["video"], t, det, dense, "right", W, H)
                if r:
                    res[kind].append(r)
        out[str(mid)] = res
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out))
        print(f"match {mid}: serves {len(res['serve'])}, opponent serves {len(res['opp_serve'])}, rally {len(res['rally'])}",
              flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
