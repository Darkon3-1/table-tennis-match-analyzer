"""Is the receiver set (still and crouched) just before a serve row? Probe on the owner's serve checks of match 2 and the league
serve labels (read-only).

python eval/ready_cue.py

Per serve row, for the receiver (the side that didn't serve) and the server, over [t - WIN, t]:
  move    how far the box centre moved, in box heights (low = standing still)
  height  box height against the person's median standing height over the match (crouched = below 1)
  seen    share of the window in which that person was followed
"""
import json, sys
from pathlib import Path

import numpy as np

WEB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEB / "pipeline")); sys.path.insert(0, str(WEB))
import points  # noqa: E402

WIN = 1.0


def person(dense, t0, t1, med_h):
    k = [i for i in range(len(dense.t)) if t0 <= dense.t[i] <= t1]
    if len(k) < 5 or not med_h:
        return None
    b = dense.box[k]; c = np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2]; h = b[:, 3] - b[:, 1]
    path = float(np.sum(np.hypot(*np.diff(c, axis=0).T)) / np.median(h))
    return {"move": round(path, 2), "height": round(float(np.median(h) / med_h), 2),
            "seen": round(len(k) / max(1, (t1 - t0) * 30), 2)}


def feats(run, t, server):
    out = {}
    for who, f in (("player", "dense.jsonl"), ("opponent", "dense_opp.jsonl")):
        d = points._dense(run / f)
        if not len(d.t):
            out[who] = None; continue
        med_h = float(np.median(d.box[:, 3] - d.box[:, 1]))
        out[who] = person(d, t - WIN, t, med_h)
    rec = "opponent" if server == "player" else "player"
    return {"server": out.get(server), "receiver": out.get(rec)}


def main():
    sys.path.insert(0, str(WEB))
    from app import main as _m, matchinfo  # noqa: F401
    rows = []
    run = WEB / "data" / "matches" / "2" / "run"
    sv = json.loads((run / "serves.json").read_text())["serves"]
    truth = json.loads((WEB / "eval" / "labels" / "match_2_serves.json").read_text())    # the owner's checklist (eval only)
    for x in truth["serves"]:
        rows.append(("match2", True, x["t"], x["server"], feats(run, x["t"], x["server"])))
    for t in truth["not_serves"]:
        s = min(sv, key=lambda r: abs(r["t"] - t))
        server = s.get("server") or "player"
        rows.append(("match2", False, t, server, feats(run, t, server)))
    for mid in range(3, 23):
        lab = WEB / "eval" / "labels" / f"match_{mid}.json"; run = WEB / "data" / "matches" / str(mid) / "run"
        if not lab.exists():
            continue
        for x in json.loads(lab.read_text(encoding="utf-8")).get("serves", []):
            rows.append((f"m{mid}", True, x["t"], x["server"], feats(run, x["t"], x["server"])))
    def show(label, sel):
        for side in ("receiver", "server"):
            v = [r[4][side] for r in sel if r[4][side] and r[4][side]["seen"] >= 0.5]
            if not v:
                print(f"  {label:22} {side:8}: not followed"); continue
            mv = np.array([x["move"] for x in v]); ht = np.array([x["height"] for x in v])
            print(f"  {label:22} {side:8}: n={len(v):3d}  move median {np.median(mv):.2f} (p75 {np.percentile(mv, 75):.2f})"
                  f"  height median {np.median(ht):.2f} (p25 {np.percentile(ht, 25):.2f})")
    show("the match 2 player real serves", [r for r in rows if r[0] == "match2" and r[1]])
    show("the match 2 player NOT serves", [r for r in rows if r[0] == "match2" and not r[1]])
    show("league labelled serves", [r for r in rows if r[0] != "match2"])
    print("\nMatch 2 rows (real?, t, server, receiver, server-side):")
    for r in rows:
        if r[0] == "match2":
            print("  ", r[1], round(r[2], 2), r[3], r[4]["receiver"], r[4]["server"])
    json.dump([{"src": r[0], "real": r[1], "t": r[2], "server": r[3], **r[4]} for r in rows],
              open(WEB / "eval" / "ready_cue.json", "w"), indent=1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
