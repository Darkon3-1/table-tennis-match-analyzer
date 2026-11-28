"""Which opponent stroke candidates are hits (pipeline/opp_check.py), on made-up measurements: no video, no model.

python tests/test_opp_check.py <scratch_dir>
"""
import sys
from pathlib import Path

PIPE = Path(__file__).resolve().parent.parent / "pipeline"
sys.path.insert(0, str(PIPE))
import opp_check as O  # noqa: E402


def f(t, near=0, crop=0, crop_fast=0, body=1.0, size=1.0, speed=2.0):
    return {"t": t, "ball_near": near, "near_fast": 0, "in_crop": crop, "crop_fast": crop_fast, "body": body,
            "size": size, "speed": speed}


cases = [
    (f(1.0, near=6, crop=8), True, "the ball comes to the racket"),
    (f(2.0, body=0.1, size=0.2, speed=4.0), False, "a hand at the frame edge, no ball: waiting"),
    (f(3.0, crop=5, crop_fast=0), False, "a ball lying by a player in view: not in play"),
    (f(4.0, crop=5, crop_fast=2), True, "in view with the ball in play"),
    (f(5.0, speed=4.2), True, "a full swing in view, the far ball not seen"),
    (f(6.0, speed=1.6), False, "in view, slow hand, no ball: waiting or walking"),
    (f(7.0, speed=18.0), False, "a jump of the tracking to someone else, not a swing"),
    (f(8.0, size=0.3, speed=4.5), False, "a much smaller person: the tracking is on someone else"),
    (f(9.0, body=0.0, size=0.2), True, "a serve seen in the video (toss), even with no ball at the racket"),
    ({"t": 10.0, "ball_near": None, "near_fast": None, "in_crop": None, "crop_fast": None, "body": 0.0, "size": None,
      "speed": 2.0}, True, "not measured: kept as before"),
]
res = O.verdicts([c[0] for c in cases], serves=[9.0])
for (feat, want, what), r in zip(cases, res):
    assert r["hit"] is want, f"{what}: got {r['hit']} ({r['why']})"
    assert r["why"], "every verdict says why"

# the ball counts: a ball moving across the square is fast, one lying still is not
H = 1080
moving = [(0.0 + i / 60, 100 + 20 * i, 500, i in (3, 4)) for i in range(8)]       # 1200 px/s, near the hand twice
still = [(0.0 + i / 60, 300, 700, True) for i in range(8)]
assert O.ball_counts(moving, H) == (2, 2, 8, 8)
assert O.ball_counts(still, H) == (8, 0, 8, 0)
print("opp_check test passed")
