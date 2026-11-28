"""A first guess at the two players for training videos (eval/corpus.py), for a person to confirm on the review
page's pick screen: the two people who spend the most time standing and moving at the table.

python autopick.py <run_dir>            writes <run_dir>/picks.json {"me": [...], "opp": [...], "exclude": [...], "auto": true}

Needs detections.jsonl, reid_emb.npz (purity.py) and table.json (table.py, run without --me/--opp). People are the
appearance groups of select_player.people_groups (track pieces of one person, never two pieces seen apart at the same
moment). Each person scores the samples where they stand at the table (court.at_table: feet within a body height of
the table outline) while moving sideways; the best two are the players. Which of the two is "me" is arbitrary for
training data: the one nearer the camera at the first moment both are seen.

A guess only: right in 13 of the 20 labelled matches (Nov 2026), so the corpus waits for the person's confirmation.
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import court  # noqa: E402
import select_player as sp  # noqa: E402



def pick(run):
    run = Path(run)
    rows, _meta = sp.load(run)
    by = defaultdict(list)
    for r in rows:
        if r["tid"] >= 0:
            by[r["tid"]].append(r)
    groups = sp.people_groups(run, by)
    if not groups:                                  # no appearance embeddings: tracks stand in for people
        groups = [{"tid": t, "tids": [t], "rows": sorted(rs, key=lambda r: r["t"])} for t, rs in by.items()]
    shots = court.load_table(run)
    scored = []
    for g in groups:
        rs = g["rows"]
        if len(rs) < 20:
            continue
        hw = [(r["box"][3] - r["box"][1]) / max(1.0, r["box"][2] - r["box"][0]) for r in rs]
        at = [court.at_table(shots, r["t"], r["box"]) if shots else True for r in rs]
        n_at = sum(1 for a, s in zip(at, hw) if a and s >= 1.4)
        h = float(np.median([r["box"][3] - r["box"][1] for r in rs]))
        cx = np.array([(r["box"][0] + r["box"][2]) / 2 for r in rs])
        moving = float(np.std(cx)) > court.MOVE * h
        scored.append((n_at * (1.0 if moving else 0.3), g))
    scored.sort(key=lambda x: -x[0])
    # a guess for the person to confirm (corpus pick screen): tested on the 20 labelled matches the best two people
    # were the two players in 13; a club hall has players at the next tables, and one player can split into two
    # appearance groups (requiring the two to be seen together made it worse: 9 of 20)
    if len(scored) < 2 or scored[1][0] <= 0:
        return None, scored
    a, b = scored[0][1], scored[1][1]
    # nearer the camera = taller box, at the first moments both are seen
    ta = {round(r["t"], 2): r["box"] for r in a["rows"]}
    both = [(r["box"], ta[round(r["t"], 2)]) for r in b["rows"] if round(r["t"], 2) in ta][:40]
    if both and np.median([(bb[3] - bb[1]) - (aa[3] - aa[1]) for bb, aa in both]) > 0:
        a, b = b, a
    others = [t for _, g in scored[:12] if g is not a and g is not b for t in g["tids"]]
    return {"me": sorted(a["tids"]), "opp": sorted(b["tids"]), "exclude": sorted(others), "auto": True,
            "scores": [round(s, 1) for s, _ in scored[:4]]}, scored


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    a = ap.parse_args()
    res, scored = pick(a.run)
    if res is None:
        print(f"could not tell the two players apart (people scored: {[round(s, 1) for s, _ in scored[:4]]})")
        sys.exit(2)
    (Path(a.run) / "picks.json").write_text(json.dumps(res, indent=1))
    print(f"players: me {res['me']} opp {res['opp']}; {len(res['exclude'])} other pieces; scores {res['scores']}")


if __name__ == "__main__":
    main()
