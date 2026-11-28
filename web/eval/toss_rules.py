"""Score serve cues on eval/cache/toss_probe.json (raw ball detections + free wrist per window)."""
import json, math, sys
import numpy as np

def wrist_at(wr, t):
    if not wr: return None
    k = min(range(len(wr)), key=lambda i: abs(wr[i][0] - t))
    return wr[k][1:] if abs(wr[k][0] - t) <= 0.08 else None

def hold(r, t_end_before=0.15, hold_s=0.3, still=0.06, near=0.35, conf=0.3):
    """Longest stretch (s) the ball sits still near the free wrist before contact - 0.15 s."""
    bh = r["bh"]; t = r["t"]
    ds = sorted(d for d in r["dets"] if d[3] >= conf and d[0] <= t - t_end_before)
    pts = []
    for d in ds:
        w = wrist_at(r["wrist"], d[0])
        if w is not None and math.hypot(d[1] - w[0], d[2] - w[1]) <= near * bh:
            pts.append(d)
    best = 0.0; i = 0
    for j in range(len(pts)):
        while i < j and (math.hypot(pts[j][1] - pts[i][1], pts[j][2] - pts[i][2]) > still * bh or pts[j][0] - pts[i][0] > 3):
            i += 1
        best = max(best, pts[j][0] - pts[i][0])
    return best

if __name__ == "__main__":
    d = json.load(open("eval/cache/toss_probe.json"))
    print("matches", len(d))
    for hs in (0.2, 0.3, 0.4, 0.6):
        for near in (0.35, 0.5):
            res = {}
            for kind in ("serve", "opp_serve", "rally"):
                rs = [r for m in d.values() for r in m[kind] if "dets" in r]
                res[kind] = f"{sum(hold(r, near=near) >= hs for r in rs)}/{len(rs)}"
            print(f"held >= {hs}s near {near}", res)
