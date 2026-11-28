"""Serve-from-video cues (pipeline/tosses.py) on synthetic detections: no video, no model.

python tests/test_tosses.py <scratch_dir>
"""
import sys
from pathlib import Path

PIPE = Path(__file__).resolve().parent.parent / "pipeline"
sys.path.insert(0, str(PIPE))
import tosses as T  # noqa: E402

bh = 400.0
wrist = [(10.0 + i * 0.05, 300.0 + i * 0.5, 500.0) for i in range(40)]          # the free hand, nearly still
# the ball on the open palm for 0.5 s (moving with the hand), at 30 fps, a few pixels off the wrist
held = [(10.2 + i / 30, 304.0 + (10.2 + i / 30 - 10.0) * 10, 492.0, 0.4) for i in range(15)]
assert T.held_s(held, wrist, bh) >= T.HOLD_S, "a ball resting in the free hand is held"

# a rally ball flying past the hand: near the wrist for one or two frames only
passing = [(10.2 + i / 30, 150.0 + 25 * i, 470.0 + i, 0.6) for i in range(12)]
assert T.held_s(passing, wrist, bh) < T.HOLD_S, "a ball flying past is not held"

# a ball lying still far from the hand (on the table, a spot on the wall): not held
lying = [(10.2 + i / 30, 900.0, 700.0, 0.8) for i in range(30)]
assert T.held_s(lying, wrist, bh) == 0.0, "a still ball away from the hand is not held"

# with gaps in the detections (the hand covers the ball) the hold continues across short gaps only
gappy = [d for k, d in enumerate(held) if k % 3 != 1]
assert T.held_s(gappy, wrist, bh) >= T.HOLD_S, "short gaps don't break a hold"
print("tosses test passed")
