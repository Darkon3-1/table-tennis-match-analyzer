"""Strokes the pose missed, found from the ball: wherever the ball is hit (turns sharply) right at the player's
racket hand. Runs after ball.py.

python strokes_ball.py <run_dir> [--hand right] [--min-speed 1.5] [--reach 0.3] [other strokes.py options]

Quiet strokes -- blocks, short pushes, and swings that go towards the camera when the player faces it -- move the
wrist too little in the picture for strokes.py's speed threshold. Here every ball event (ball_tracks.json, kind
"hit" or "turn") within --reach body heights of the player's racket wrist (or elbow) becomes a contact time, and
strokes.py runs again with them (--extra), so those strokes get the same measurements as the others. Events next to
an existing stroke change nothing. Options this script doesn't know (--rally-speed ...) go to strokes.py unchanged:
the re-run must find the same strokes as the strokes step (without them it dropped the slower rally strokes, 503 -> 294
candidates in match 6 of the Nov 2026 test). Writes strokes_ball.json (the times used) and rewrites strokes.json.
"""
import argparse, json, math, subprocess, sys
from pathlib import Path

import numpy as np

import cvcommon as cc

HERE = Path(__file__).resolve().parent


def hits_at_hand(run, hand, reach):
    bt = cc.load_json(run / "ball_tracks.json", {}) or {}
    dense = cc.Dense(run)
    out = []
    for tr in bt.get("tracks", []):
        for e in tr.get("events", []):
            if e.get("kind") not in ("hit", "turn"):
                continue
            k = dense.near(e["t"], 0.05)
            if k is None:
                continue
            h = float(dense.box[k, 3] - dense.box[k, 1])
            w = dense.wrist(e["t"], hand, 0.05)
            if w is None or h <= 0:
                continue
            if math.hypot(e["x"] - w[0], e["y"] - w[1]) <= reach * h:
                out.append(round(float(e["t"]), 3))
    return sorted(set(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--hand", default="right")
    ap.add_argument("--min-speed", default="1.5"); ap.add_argument("--reach", type=float, default=0.3)
    a, rest = ap.parse_known_args()
    run = Path(a.run)
    before = cc.load_json(run / "strokes.json", []) or []
    times = hits_at_hand(run, a.hand, a.reach)
    (run / "strokes_ball.json").write_text(json.dumps(times))
    p = subprocess.run([sys.executable, str(HERE / "strokes.py"), str(run), "--min-speed", str(a.min_speed),
                        "--hand", a.hand, "--extra", str(run / "strokes_ball.json")] + rest, capture_output=True, text=True)
    if p.returncode:
        sys.stderr.write(p.stderr); sys.exit(p.returncode)
    after = cc.load_json(run / "strokes.json", []) or []
    added = sum(1 for s in after if s.get("found_by") == "ball")
    print(f"{len(times)} ball hits at the racket hand; {added} stroke{'s' if added != 1 else ''} added "
          f"({len(before)} -> {len(after)})")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
