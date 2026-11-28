"""Simulate the NEW picking flow on a copy (feature plan 2.3/2.6): an attentive user marks every picture-screen card
(person) that the hand labels show to be the player as "Me", the opponent's cards as "Opponent", the rest
"Not me" when clearly someone else; then follow (with --reid, --court) runs as the worker would.

python eval/simpick.py --tag p2 --matches 13-22 [--dry]

Card truth: at the labelled times (visibility_claude), a card piece whose box overlaps the labelled player box
(IoU >= 0.5) is a player hit, one that overlaps the opponent box an opponent hit, any other piece box an other hit.
A card is "Me" with >= 2 player hits and player hits >= 2/3 of its labelled hits ("2 people?" cards a user would
judge mostly by their pictures). Writes picks.json in the run and player.jsonl (follow) there.
"""
import argparse, json, subprocess, sys
from collections import defaultdict
from pathlib import Path

WEB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEB / "eval"))
from replay import matches  # noqa: E402


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    return i / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def picks_for(run, labels):
    L = json.loads(Path(labels).read_text(encoding="utf-8"))
    # only every other labelled moment decides the picks; score with --holdout uses the others (no peeking)
    vis = [v for i, v in enumerate(L.get("visibility_claude") or []) if v.get("player") != "unsure" and i % 2 == 0]
    at = defaultdict(list)
    for line in open(run / "detections.jsonl", encoding="utf-8"):
        r = json.loads(line)
        at[round(r["t"], 2)].append(r)
    hits = defaultdict(lambda: [0, 0, 0])          # tid -> [player, opponent, other]
    for v in vis:
        for r in at.get(round(v["t"], 2), []):
            if v.get("player_box") and iou(r["box"], v["player_box"]) >= 0.5:
                hits[r["tid"]][0] += 1
            elif v.get("opp_box") and iou(r["box"], v["opp_box"]) >= 0.5:
                hits[r["tid"]][1] += 1
            else:
                hits[r["tid"]][2] += 1
    cards = json.loads((run / "gallery.json").read_text())
    me, opp, notme = set(), set(), set()
    for c in cards:
        tids = c.get("tids") or [c["tid"]]
        p, o, x = (sum(hits[t][i] for t in tids) for i in range(3))
        n = p + o + x
        if p >= 2 and p >= 2 / 3 * n:
            me |= set(tids)
        elif o >= 2 and o >= 2 / 3 * n:
            opp |= set(tids)
        elif n >= 2 and p == 0 and o == 0:
            notme |= set(tids)
    return sorted(me), sorted(opp), sorted(notme - me - opp)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="p2"); ap.add_argument("--matches", default="13-22")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--opponent", action="store_true", help="follow the opponent from the saved picks.json (player_opp.jsonl)")
    a = ap.parse_args()
    if a.opponent:
        for mid in matches(a.matches):
            run = WEB / "data" / "eval_runs" / a.tag / str(mid) / "run"
            pk = json.loads((run / "picks.json").read_text())
            if not pk["opp"]:
                print(f"match {mid}: no opponent"); continue
            P = str(WEB / "pipeline" / "select_player.py")
            cmd = [sys.executable, P, "follow", str(run), "--tracks", ",".join(map(str, pk["opp"])), "--min-sim", "1.01",
                   "--suffix", "_opp", "--exclude", ",".join(map(str, pk["me"])), "--reid", "--court",
                   "--other", ",".join(map(str, pk["me"]))]
            p = subprocess.run(cmd, cwd=str(WEB / "pipeline"), capture_output=True, text=True, encoding="utf-8", errors="replace")
            print(f"match {mid}: " + " | ".join(l for l in (p.stdout or p.stderr).strip().splitlines()[-2:]), flush=True)
        return
    for mid in matches(a.matches):
        run = WEB / "data" / "eval_runs" / a.tag / str(mid) / "run"
        lab = WEB / "eval" / "labels" / f"match_{mid}.json"
        me, opp, notme = picks_for(run, lab)
        (run / "picks.json").write_text(json.dumps({"me": me, "opp": opp, "notme": notme}), encoding="utf-8")
        print(f"match {mid}: me {len(me)} pieces, opponent {len(opp)}, not me {len(notme)}", flush=True)
        if a.dry or not me:
            continue
        P = str(WEB / "pipeline" / "select_player.py")
        excl = sorted(set(notme) | set(opp))
        cmd = [sys.executable, P, "follow", str(run), "--tracks", ",".join(map(str, me)), "--min-sim", "1.01",
               "--exclude", ",".join(map(str, excl)) or "-1", "--reid"]
        if opp:
            cmd += ["--court", "--other", ",".join(map(str, opp))]
        p = subprocess.run(cmd, cwd=str(WEB / "pipeline"), capture_output=True, text=True, encoding="utf-8", errors="replace")
        print("   " + " | ".join(l for l in (p.stdout or p.stderr).strip().splitlines()[-3:]), flush=True)


if __name__ == "__main__":
    main()
