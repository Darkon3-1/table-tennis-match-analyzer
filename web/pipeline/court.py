"""The two players at this table (feature plan 2.6): extend the player's (or opponent's) followed frames with the
unchosen track pieces of people who play at the same table and look like them.

Used by select_player.py follow --court. Needs table.json (one table per camera set-up, pipeline/table.py) and
reid_emb.npz (re-identification embeddings, pipeline/purity.py); without them it does nothing.

A piece is added when ALL of these hold (each one stops a kind of mistake seen in the Nov 2026 test, where adding
pieces by appearance alone took in seated men in black and players at the next tables - right in 9 of 24 crops):
  - it is at THIS table: feet within about a body height of the table outline for most of its samples, and it moves
    (seated spectators and players at other tables don't qualify);
  - it is never seen at the same moment as the followed person somewhere else (one person can't be in two places);
  - it looks more like the followed person than like the other player (OSNet prototypes, both ends of the table);
  - its similarity to the followed person is clearly high.
"""
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

NEAR_H = 1.0          # feet within this many body heights of the table outline
AT_SHARE = 0.6        # ...for at least this share of the piece's samples
MIN_SIM = 0.74        # OSNet similarity to the followed person (the player's own far-end pieces scored 0.72-0.79;
                      # the one wrong piece that passed in the test, 0.746, was 31 of 1,927 added samples)
MARGIN = 0.06         # ...and this much more than to the other player
MOVE = 0.15           # sideways movement (std of the box centre) in body heights: spectators 0.06-0.11, a player at
                      # the far end 0.19 (match 15)


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


def _proto(es):
    es = np.array(es)
    for _ in range(2):                       # majority: robust to a missed identity switch
        sims = es @ _unit(es.mean(0))
        keep = sims >= np.quantile(sims, 0.3)
        if keep.sum() >= 3:
            es = es[keep]
    return _unit(es.mean(0))


def _iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    return i / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def load_table(run):
    try:
        t = json.loads((Path(run) / "table.json").read_text())
    except (OSError, ValueError):
        return []
    return [(s["t0"], s["t1"], np.array(s["polygon"], np.float32)) for s in t.get("shots", [])
            if s.get("polygon") and len(s["polygon"]) >= 3 and s.get("conf", 0) >= 0.4]


def at_table(shots, t, box):
    for t0, t1, poly in shots:
        if t0 - 1.5 <= t <= t1 + 1.5:
            h = box[3] - box[1]
            feet = ((box[0] + box[2]) / 2, box[3])
            d = -cv2.pointPolygonTest(poly.reshape(-1, 1, 2), (float(feet[0]), float(feet[1])), True)
            return d < NEAR_H * h
    return None                                   # no table known at this moment


def extend(run, rows, followed, seeds, others, opponent=()):
    """New rows to add to the followed person: [{"t","box","kp","sim","how":"court","tid"}].
    rows: detections; followed: the current output rows (t, box, tid); seeds: the person's chosen pieces;
    others: pieces known to be other people (rejected people); opponent: the other player's pieces (required)."""
    run = Path(run)
    shots = load_table(run)
    npz = run / "reid_emb.npz"
    if not shots or not npz.exists():
        return [], "no table or no appearance data: nothing added"
    z = np.load(npz)
    emb = defaultdict(list)
    for tid, e in zip(z["tid"], z["emb"].astype(np.float32)):
        emb[int(tid)].append(e)
    by = defaultdict(list)
    for r in rows:
        if r["tid"] >= 0:
            by[r["tid"]].append(r)
    fol_tids = {o.get("tid") for o in followed} | set(seeds)
    mine = [e for t in fol_tids if t in emb for e in emb[t]]
    if len(mine) < 8:
        return [], "too little of the person seen to compare with"
    P = _proto(mine)
    at = {round(o["t"], 3): o["box"] for o in followed}

    def apart(tid):                               # seen at the same moment as the person, elsewhere
        return sum(1 for r in by.get(tid, []) if round(r["t"], 3) in at and _iou(at[round(r["t"], 3)], r["box"]) < 0.3) >= 2
    # compare only with people who are provably someone else (a rejected track can be partly the person: match 13)
    opp = [t for t in opponent if len(emb.get(t, [])) >= 8]
    other = [_proto(emb[t]) for t in opp] + [_proto(emb[t]) for t in others if len(emb.get(t, [])) >= 8 and apart(t)]
    if not opp:
        # without the other player to compare with, the model can't tell the two players apart (match 16, no
        # opponent marked: the opponent's own piece scored 0.96 against the player and was added)
        return [], "the other player isn't known (mark the opponent): nothing added"
    add = []
    for tid, rs in by.items():
        if tid in fol_tids or tid in others or tid in opponent or len(emb.get(tid, [])) < 8 or len(rs) < 8:
            continue
        flags = [at_table(shots, r["t"], r["box"]) for r in rs]
        known = [f for f in flags if f is not None]
        if not known or sum(known) < AT_SHARE * len(known):
            continue
        cx = [(r["box"][0] + r["box"][2]) / 2 for r in rs]; h = np.median([r["box"][3] - r["box"][1] for r in rs])
        if np.std(cx) < MOVE * h:
            continue                              # doesn't move: a spectator or the umpire
        if apart(tid):
            continue                              # seen at the same moment as the person elsewhere
        q = _proto(emb[tid])
        sp = float(q @ P)
        so = max((float(q @ o) for o in other), default=0.0)
        if sp < MIN_SIM or sp - so < MARGIN:
            continue
        for r in rs:
            if round(r["t"], 3) not in at:
                add.append({"t": r["t"], "box": r["box"], "kp": r["kp"], "sim": round(sp, 3), "how": "court",
                            "tid": tid})
    return add, f"{len({a['tid'] for a in add})} piece(s) at the table added ({len(add)} samples)"
