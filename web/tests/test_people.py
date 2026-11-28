"""Splitting tracks that switch person (pipeline/purity.py) and the picture screen made of people
(select_player.people_groups, app/picks.expand), on synthetic embeddings - no video, no model.

python tests/test_people.py <scratch_dir>
"""
import json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

scratch = Path(sys.argv[1]); scratch.mkdir(parents=True, exist_ok=True)
WEB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WEB / "pipeline")); sys.path.insert(0, str(WEB))
import purity, select_player
from app import picks

rng = np.random.default_rng(1)


def person(seed, n):
    """n noisy unit embeddings around one person's direction."""
    c = np.random.default_rng(seed).normal(size=512)
    e = c + rng.normal(scale=0.6, size=(n, 512)) * np.linalg.norm(c) / np.sqrt(512)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


# 1. a track that is person A for 40 samples, then person B for 30, is cut once, at the switch
E = np.vstack([person(1, 40), person(2, 30)])
cuts = purity.cuts_for(E, 0.75)
assert len(cuts) == 1 and abs(cuts[0] - 40) <= 2, cuts
assert purity.cuts_for(person(1, 60), 0.75) == [], "one person: no cut"
print("cut at the switch: ok")

# 2. grouping: pieces 1 and 2 are the same person at different times -> one card; piece 3 looks like them but is
#    seen AT THE SAME TIME as piece 1 elsewhere in the picture -> never merged; piece 4 is someone else
run = scratch / "run"; run.mkdir(exist_ok=True)
rows, emb_t, emb_tid, emb_box, emb = [], [], [], [], []
def add(tid, t0, n, x, who, standing=True, moving=True):
    es = person(who, n)
    for k in range(n):
        t = t0 + k * 0.25
        cx = x + (40 * np.sin(k) if moving else 0)
        box = [cx - 30, 100, cx + 30, 100 + (200 if standing else 80)]
        rows.append({"t": t, "tid": tid, "box": box, "conf": 0.9, "sig": [1.0] * 48})
        emb_t.append(t); emb_tid.append(tid); emb_box.append(box); emb.append(es[k])
add(1, 0.0, 40, 300, who=7)
add(2, 20.0, 40, 900, who=7)
add(3, 0.0, 40, 1200, who=7)          # same look as 1, but at the same moments in another place
add(4, 0.0, 40, 600, who=9, moving=False, standing=False)   # a seated spectator
np.savez(run / "reid_emb.npz", t=np.array(emb_t, np.float32), tid=np.array(emb_tid, np.int32),
         box=np.array(emb_box, np.float32), emb=np.array(emb, np.float16))
by = defaultdict(list)
for r in rows:
    by[r["tid"]].append(r)
groups = select_player.people_groups(run, by)
sets = [set(g["tids"]) for g in groups]
assert any({1, 2} <= s_ for s_ in sets), sets
assert not any({1, 3} <= s_ or {2, 3} <= s_ and {1} <= s_ for s_ in sets), "a person can't be in two places"
assert groups[-1]["tids"] == [4], "the seated spectator ranks last"
print("grouping into people: ok", sets)

# 3. a choice on a card applies to all of that person's pieces
cards = [{"n": 1, "tid": 1, "tids": [1, 2]}, {"n": 2, "tid": 3, "tids": [3]}]
(run / "gallery.json").write_text(json.dumps(cards))
assert picks.expand({"run_dir": str(run)}, [1]) == [1, 2]
assert picks.expand({"run_dir": str(run)}, [3, 99]) == [3, 99]
assert picks.expand({"run_dir": str(scratch / "nothing")}, [5]) == [5]

# 4. the two players at this table (pipeline/court.py): a piece at THIS table that moves, isn't seen at the same
#    moment as the player and looks like him is added; a seated look-alike, a look-alike at another table and someone
#    seen at the same moment are not; without the opponent nothing is added
import court
crun = scratch / "court"; crun.mkdir(exist_ok=True)
(crun / "table.json").write_text(json.dumps({"shots": [{"t0": 0, "t1": 100, "conf": 0.9,
                                                        "polygon": [[400, 400], [800, 400], [800, 500], [400, 500]]}]}))
rows, E = [], []
def piece(tid, t0, n, x, y, who, move=True, h=200):
    es = person(who, n)
    for k in range(n):
        cx = x + (60 * np.sin(k) if move else 0)
        r = {"t": round(t0 + k * 0.25, 2), "tid": tid, "box": [cx - 40, y - h, cx + 40, y], "kp": [[0, 0, 0]] * 17}
        rows.append(r); E.append((r, es[k]))
piece(1, 0, 40, 350, 520, who=7)                 # the player (seed), near end of the table
piece(2, 30, 40, 850, 480, who=7)                # the player later, far end: should be added
piece(3, 30, 40, 900, 520, who=7, move=False)    # a seated look-alike next to the table: no
piece(4, 30, 40, 1500, 900, who=7)               # a look-alike at another table: no
piece(5, 0, 40, 800, 480, who=7)                 # a look-alike seen at the same moments as the player: no
piece(6, 0, 40, 850, 470, who=11)                # the opponent
np.savez(crun / "reid_emb.npz", t=np.array([r["t"] for r, _ in E], np.float32), tid=np.array([r["tid"] for r, _ in E], np.int32),
         box=np.array([r["box"] for r, _ in E], np.float32), emb=np.array([e for _, e in E], np.float16))
followed = [dict(r) for r in rows if r["tid"] == 1]
add, msg = court.extend(crun, rows, followed, {1}, set(), [6])
assert {a_["tid"] for a_ in add} == {2}, (msg, {a_["tid"] for a_ in add})
add, msg = court.extend(crun, rows, followed, {1}, set(), [])
assert not add and "opponent" in msg, msg
print("two players at this table: ok")
print("people test passed")
