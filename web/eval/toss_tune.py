"""Tune pipeline/tosses.py thresholds on eval/cache/toss_probe_lc.json (raw detections down to 0.12 confidence)."""
import json, math, sys
sys.path.insert(0, "pipeline")
import tosses as T

def score(r, conf, near, hold, rise_min, drift, n, wd):
    T.HOLD_NEAR, T.HOLD_S, T.RISE_MIN, T.RISE_DRIFT, T.RISE_N, T.RISE_WRIST = near, hold, rise_min, drift, n, wd
    ds = [tuple(d) for d in r["dets"] if d[3] >= conf and d[0] <= r["t"] - 0.15]
    wr = [tuple(w) for w in r["wrist"]]
    return T.held_s(ds, wr, r["bh"]) >= hold or T.best_rise(ds, wr, r["bh"]) is not None

if __name__ == "__main__":
    d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "eval/cache/toss_probe_lc.json"))
    print("matches", len(d))
    cfgs = [(c, near, hold, rm, dr, n, wd) for c in (0.12, 0.2, 0.3) for near in (0.15, 0.2) for hold in (0.25, 0.35)
            for rm, dr, n, wd in ((0.08, 0.5, 4, 0.4), (0.1, 0.4, 4, 0.35))]
    for cfg in cfgs:
        res = {}
        for kind in ("serve", "opp_serve", "rally"):
            rs = [r for m in d.values() for r in m[kind]]
            res[kind] = f"{sum(score(r, *cfg) for r in rs)}/{len(rs)}"
        print(cfg, res)
