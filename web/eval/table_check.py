"""Table check against the table outlines marked by eye (eval/table_truth_corners.json, 40 set-ups in 20 matches).

python eval/table_check.py --tag p1 [--iou 0.5]

For each marked set-up: the app's table outline at the marked still's time, and its overlap (IoU) with the true
outline. A match counts as right when set-ups covering most of its marked time (by duration) have IoU >= --iou.
"""
import argparse, json
from pathlib import Path

import cv2
import numpy as np

WEB = Path(__file__).resolve().parents[1]


def poly_iou(a, b, W, H):
    sc = 1000.0 / max(W, H)
    ma, mb = np.zeros((int(H * sc) + 2, int(W * sc) + 2), np.uint8), np.zeros((int(H * sc) + 2, int(W * sc) + 2), np.uint8)
    cv2.fillPoly(ma, [(np.array(a, np.float32) * sc).astype(np.int32)], 1)
    cv2.fillPoly(mb, [(np.array(b, np.float32) * sc).astype(np.int32)], 1)
    u = np.logical_or(ma, mb).sum()
    return float(np.logical_and(ma, mb).sum() / u) if u else 0.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="p1"); ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--file", default="table.json", help="table file name in each run folder")
    a = ap.parse_args()
    truth = json.loads((WEB / "eval" / "table_truth_corners.json").read_text())
    right, per = [], {}
    for mid, setups in sorted(truth.items(), key=lambda kv: int(kv[0])):
        f = WEB / "data" / "eval_runs" / a.tag / mid / "run" / a.file
        if not f.exists():
            print(f"  match {mid}: no {a.file}"); continue
        tb = json.loads(f.read_text())
        W, H = tb["W"], tb["H"]
        good = tot = 0.0; ious = []
        for s in setups:
            dur = max(1.0, s["t1"] - s["t0"]); tot += dur
            sh = next((x for x in tb.get("shots", []) if x["t0"] - 1 <= s["t"] <= x["t1"] + 1), None)
            v = poly_iou(sh["polygon"], s["corners"], W, H) if sh else 0.0
            ious.append(round(v, 2))
            good += dur * (v >= a.iou)
        per[mid] = ious
        if good >= 0.5 * tot:
            right.append(int(mid))
    wrong = sorted(int(m) for m in truth if int(m) not in right)
    print(f"table right {len(right)}/{len(truth)} (IoU >= {a.iou}); wrong: {wrong}")
    for mid in wrong:
        print(f"  match {mid}: IoU per marked set-up {per[str(mid)]}")


if __name__ == "__main__":
    main()
