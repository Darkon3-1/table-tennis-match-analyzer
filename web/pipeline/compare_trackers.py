"""Compare two detection runs (e.g. ByteTrack vs BoT-SORT+ReID) on how cleanly they keep one player's identity.

python compare_trackers.py <run_a> <run_b> --ref-run <run> --me 1,2,3 --other 7,8
  --ref-run/--me/--other: a run whose track ids were confirmed by hand (me = the player, other = a similar-
  looking neighbour) to build two clothing references. Signatures are comparable across runs (same function).
For each run: tracks that belong mostly to the player (mean signature closer to "me", plausible size),
how many such tracks, their median length, and the share of their frames that look like the neighbour
(identity swaps inside a track).
"""
import argparse, json
from collections import defaultdict

import numpy as np


def load(run):
    return [json.loads(l) for l in open(f"{run}/detections.jsonl", encoding="utf-8")]


def unit(v):
    v = np.asarray(v, np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs=2); ap.add_argument("--ref-run", required=True)
ap.add_argument("--me", required=True); ap.add_argument("--other", required=True)
a = ap.parse_args()
ref_rows = load(a.ref_run)
me = {int(x) for x in a.me.split(",")}; oth = {int(x) for x in a.other.split(",")}
pos = unit(np.mean([r["sig"] for r in ref_rows if r["tid"] in me], 0))
neg = unit(np.mean([r["sig"] for r in ref_rows if r["tid"] in oth], 0))
h_me = np.median([r["box"][3] - r["box"][1] for r in ref_rows if r["tid"] in me])

for run in a.runs:
    by = defaultdict(list)
    for r in load(run):
        if r["tid"] >= 0:
            by[r["tid"]].append(r)
    mine, frames, swaps = [], 0, 0
    for tid, rs in by.items():
        if len(rs) < 4:
            continue
        sig = unit(np.mean([r["sig"] for r in rs], 0))
        h = np.median([r["box"][3] - r["box"][1] for r in rs])
        if sig @ pos > sig @ neg and 0.6 * h_me < h < 1.6 * h_me and sig @ pos > 0.93:
            mine.append(len(rs)); frames += len(rs)
            swaps += sum(1 for r in rs if unit(r["sig"]) @ neg > unit(r["sig"]) @ pos)
    print(f"{run.split('/')[-1]:>10}: {len(mine)} player tracks, median length {np.median(mine):.0f} frames, "
          f"{frames} frames, frames looking like the neighbour inside them: {swaps} ({swaps / max(1, frames):.1%})")
