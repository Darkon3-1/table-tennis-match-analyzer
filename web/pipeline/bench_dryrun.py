"""Benchmark the pipeline against the AI-only dry run of the same video.

python bench_dryrun.py <run_dir> <dryrun_work_dir>

<dryrun_work_dir> holds stage1_*.json and stage2_*.json from the dry run. Compares:
1. stroke detection: dry-run strokes confirmed in stage 2 vs pipeline candidates (match within 0.35 s);
2. RPS-01 (tall while waiting): ready-posture angles at the dry run's "tall" times vs its "loaded" times;
3. BHD-06b/09 (locked arm at the finish): elbow angle at the finish of the dry run's backhand drives.
Prints a summary and writes <run_dir>/bench.json.
"""
import json, sys
from pathlib import Path

import numpy as np

run, dr = Path(sys.argv[1]), Path(sys.argv[2])
P = json.load(open(run / "strokes.json"))
pt = np.array([p["t"] for p in P])

# dry-run strokes, keeping only those stage 2 did not reject
reject = set()
for g in ("serve", "fh", "bh_rally", "short", "unclear"):
    f = dr / f"stage2_{g}.json"
    if f.exists():
        for s in json.load(open(f, encoding="utf-8"))["strokes"]:
            fam = str(s.get("family", "")) + str(s.get("classification", "")) + str(s.get("notes", ""))
            if "not_a_stroke" in fam or "not P1" in fam or "no contact" in fam:
                reject.add(round(s["t"], 2))
D = []
for c in "ABCD":
    for s in json.load(open(dr / f"stage1_{c}.json", encoding="utf-8"))["strokes"]:
        if s["visibility"] != "occluded" and round(s["t"], 2) not in reject:
            D.append(s)
dt_ = np.array([s["t"] for s in D])


def nearest(x, arr):
    if not len(arr):
        return None, 9e9
    j = int(np.argmin(abs(arr - x)))
    return j, abs(arr[j] - x)


hit = [s for s in D if nearest(s["t"], pt)[1] <= 0.35]
extra = [p for p in P if nearest(p["t"], dt_)[1] > 0.35]
res = {"dryrun_strokes": len(D), "pipeline_candidates": len(P), "matched": len(hit),
       "recall": round(len(hit) / max(1, len(D)), 3), "pipeline_unmatched": len(extra)}
by_vis = {}
for s in D:
    v = s["visibility"]; by_vis.setdefault(v, [0, 0]); by_vis[v][1] += 1
    by_vis[v][0] += nearest(s["t"], pt)[1] <= 0.35
res["recall_by_visibility"] = {k: f"{a}/{b}" for k, (a, b) in by_vis.items()}


def ready_near(t):
    j, d = nearest(t + 0.8, pt)   # dry-run check frame ~0.8 s before the stroke
    return P[j]["ready"] if j is not None and d < 1.2 else None


tall_t = [122.9, 198.1, 204.1, 215.1, 225.75, 293.4, 304.0, 319.1, 326.4, 585.9, 607.9, 655.0]
loaded_t = [615.0, 690.65, 713.55, 740.65, 623.15]
res["RPS01_tall"] = [ready_near(t) for t in tall_t]
res["RPS01_loaded"] = [ready_near(t) for t in loaded_t]
bh_t = [51.75, 53.25, 77.5, 79.0, 80.0, 113.5, 218.5, 228.0, 332.75, 419.0, 615.25, 623.4, 690.9, 692.2,
        702.2, 713.7, 723.5, 727.15, 740.8, 741.9]
fin = []
for t in bh_t:
    j, d = nearest(t, pt)
    if d <= 0.35:
        m = P[j]["measures"]
        fin.append({"t": t, "elbow_contact": (m["contact"] or {}).get("elbow_deg"),
                    "elbow_finish": (m["finish"] or {}).get("elbow_deg"),
                    "wrist_h_finish": (m["finish"] or {}).get("wrist_h")})
res["BHD_finish"] = fin


def summ(rows, key):
    v = [r[key] for r in rows if r and r.get(key) is not None]
    return f"median {np.median(v):.1f} (n={len(v)})" if v else "n=0"


print(json.dumps({k: v for k, v in res.items() if not k.startswith(("RPS01", "BHD"))}, indent=1))
print("RPS-01 tall times   thigh", summ(res["RPS01_tall"], "thigh_deg"), "| trunk", summ(res["RPS01_tall"], "trunk_deg"))
print("RPS-01 loaded times thigh", summ(res["RPS01_loaded"], "thigh_deg"), "| trunk", summ(res["RPS01_loaded"], "trunk_deg"))
print("BH drive elbow at contact", summ(fin, "elbow_contact"), "| at finish", summ(fin, "elbow_finish"),
      "| wrist height at finish", summ(fin, "wrist_h_finish"))
json.dump(res, open(run / "bench.json", "w"), indent=1)
