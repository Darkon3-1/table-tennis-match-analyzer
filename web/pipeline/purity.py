"""Pass 1b: split tracks where they switch from one person to another, before anyone picks from them.

python purity.py <run_dir> [--threshold 0.75] [--dry]

The tracker (4 samples a second) regularly carries one track id from a player to a seated spectator, the umpire or
the other player (Nov 2026 test: wrong picks in 16 of 20 matches came from such tracks). This step embeds every
detection of the longer tracks with the re-identification model (pipeline/reid.py, OSNet), compares the mean of the
8 samples before each point with the 8 after, and cuts the track at clear dips (a local minimum below --threshold).
Each later piece gets a new track id; "parent" keeps the original id.

Writes detections.jsonl in place (the original is kept as detections_presplit.jsonl) and reid_emb.npz (t, tid,
emb) for the later steps (gallery grouping, look-alikes). --dry only reports the cuts.
"""
import argparse, json, shutil, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import reid

WIN = 8              # samples each side of a candidate cut (2 s at 4 samples a second)
MIN_SAMPLES = 8      # tracks shorter than this are not embedded


def unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


def cuts_for(E, threshold, win=WIN):
    """Indices where the track switches person: local minima of before/after similarity below threshold, at least
    `win` samples apart."""
    n = len(E)
    if n < 2 * win:
        return []
    sims = np.full(n, 1.0)
    for i in range(win, n - win + 1):
        sims[i] = float(unit(E[i - win:i].mean(0)) @ unit(E[i:i + win].mean(0)))
    out = []
    for i in range(win, n - win + 1):
        lo, hi = max(win, i - win // 2), min(n - win, i + win // 2)
        if sims[i] < threshold and sims[i] <= sims[lo:hi + 1].min() + 1e-9:
            if not out or i - out[-1] >= win:
                out.append(i)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--threshold", type=float, default=0.75)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    run = Path(a.run)
    if not reid.MODEL.exists():
        print("re-identification model not installed: tracks left as they are"); return
    src = run / "detections_presplit.jsonl"
    if not src.exists():
        src = run / "detections.jsonl"
    rows = [json.loads(l) for l in open(src, encoding="utf-8")]
    meta = json.load(open(run / "detect_meta.json"))
    by = defaultdict(list)
    for i, r in enumerate(rows):
        if r["tid"] >= 0:
            by[r["tid"]].append(i)
    todo = [i for t, ix in by.items() if len(ix) >= MIN_SAMPLES for i in ix]
    got = reid.embed_stream(meta["video"], [(rows[i]["t"], rows[i]["box"]) for i in todo],
                            sample_fps=meta.get("sample_fps", 4))
    emb = {todo[k]: e for k, e in got.items()}
    next_id = max([r["tid"] for r in rows] + [0]) + 1
    n_cut, report = 0, []
    for tid, ix in sorted(by.items()):
        ix = [i for i in ix if i in emb]
        if len(ix) < 2 * WIN:
            continue
        cuts = cuts_for(np.array([emb[i] for i in ix]), a.threshold)
        if not cuts:
            continue
        bounds = [0] + cuts + [len(ix)]
        report.append((tid, [round(rows[ix[c]]["t"], 2) for c in cuts]))
        for p in range(1, len(bounds) - 1):
            for i in ix[bounds[p]:bounds[p + 1]]:
                rows[i]["parent"] = tid
                rows[i]["tid"] = next_id
            next_id += 1; n_cut += 1
        # samples of the track that weren't embedded (unreadable frames) follow the piece they fall into in time
        last_t = [rows[ix[b]]["t"] for b in bounds[1:-1]]
        for i in by[tid]:
            if i not in emb and rows[i]["tid"] == tid:
                k = sum(1 for t in last_t if rows[i]["t"] >= t)
                if k:
                    rows[i]["parent"] = tid
                    rows[i]["tid"] = rows[ix[bounds[k]]]["tid"]
    for tid, ts in report:
        print(f"track {tid}: cut at {', '.join(f'{t:.2f}' for t in ts)} s")
    print(f"{n_cut} cut(s) in {len(report)} of {sum(1 for ix in by.values() if len(ix) >= 2 * WIN)} long tracks; "
          f"{len(emb)} detections embedded")
    if a.dry:
        return
    if not (run / "detections_presplit.jsonl").exists():
        shutil.copyfile(run / "detections.jsonl", run / "detections_presplit.jsonl")
    tmp = run / "detections.jsonl.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.replace(run / "detections.jsonl")
    keys = sorted(emb)
    np.savez_compressed(run / "reid_emb.npz", t=np.array([rows[i]["t"] for i in keys], np.float32),
                        tid=np.array([rows[i]["tid"] for i in keys], np.int32),
                        box=np.array([rows[i]["box"] for i in keys], np.float32),
                        emb=np.array([emb[i] for i in keys], np.float16))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
