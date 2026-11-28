"""How well the picture screen offers the player (feature plan 2.2/2.3).

python eval/people.py --tag p2 [--matches 3-22]

Truth: the frames where the real (hand-checked) analysis follows the player, data/matches/<id>/run/player.jsonl.
For the picture screen in data/eval_runs/<tag>/<id>/run (gallery.json, cards with "tids") and, for comparison, the
original one: the card holding most of the player's frames - its rank, how much of the player it covers (recall)
and how much of the card is the player (purity) - and the recall of the best two cards (the player is often two
groups: near end and far end).
"""
import argparse, json, statistics, sys
from collections import defaultdict
from pathlib import Path

WEB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEB / "eval"))
from replay import matches  # noqa: E402


def key(r):
    return (round(r["t"], 2), tuple(round(v) for v in r["box"]))


def evaluate(run, truth_keys):
    tid_of, frames = {}, defaultdict(int)
    for line in open(run / "detections.jsonl", encoding="utf-8"):
        r = json.loads(line)
        tid_of[key(r)] = r["tid"]; frames[r["tid"]] += 1
    truth_tid = defaultdict(int)
    for k in truth_keys:
        if k in tid_of:
            truth_tid[tid_of[k]] += 1
    tot = sum(truth_tid.values()) or 1
    cards = json.loads((run / "gallery.json").read_text())
    rows = []
    for c in cards:
        tids = c.get("tids") or [c["tid"]]
        hit = sum(truth_tid[t] for t in tids); size = sum(frames[t] for t in tids)
        rows.append((hit, c["n"], size))
    rows.sort(reverse=True)
    if not rows or not rows[0][0]:
        return {"rank": None, "recall": 0.0, "purity": None, "recall_top2": 0.0}
    hit, n, size = rows[0]
    return {"rank": n, "recall": round(hit / tot, 2), "purity": round(hit / size, 2),
            "recall_top2": round(sum(r[0] for r in rows[:2]) / tot, 2), "cards_with_player": sum(1 for r in rows if r[0] > 0.1 * hit)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="p2"); ap.add_argument("--matches", default="3-22")
    a = ap.parse_args()
    out = {}
    print("match  old: rank recall purity top2 | new: rank recall purity top2")
    for mid in matches(a.matches):
        truth = [key(json.loads(l)) for l in open(WEB / "data" / "matches" / str(mid) / "run" / "player.jsonl")]
        old = evaluate(WEB / "data" / "matches" / str(mid) / "run", truth)
        new = evaluate(WEB / "data" / "eval_runs" / a.tag / str(mid) / "run", truth)
        out[mid] = {"old": old, "new": new}
        f = lambda d: f"{d['rank']!s:>4} {d['recall']:>5} {d['purity']!s:>5} {d['recall_top2']:>5}"
        print(f"{mid:>5}  {f(old)} | {f(new)}")
    for side in ("old", "new"):
        print(side, "median recall", statistics.median(v[side]["recall"] for v in out.values()),
              "top2", statistics.median(v[side]["recall_top2"] for v in out.values()))


if __name__ == "__main__":
    main()
