"""Contact timing (pipeline/contact.py) on synthetic ball paths: no video, no model.

python tests/test_contact.py <scratch_dir>
"""
import sys
from pathlib import Path

PIPE = Path(__file__).resolve().parent.parent / "pipeline"
sys.path.insert(0, str(PIPE))
import contact as C  # noqa: E402

fps = 60.0
wrist = (500.0, 400.0); reach = 100.0
# the ball comes in from the left at 6 px/frame, meets the racket at frame 10, leaves faster up and to the left
pts = []
for i in range(0, 18):
    t = 50.0 + i / fps
    if i <= 10:
        x, y = 440 + 6 * i, 420 - 1 * i
    else:
        x, y = 500 - 14 * (i - 10), 410 - 5 * (i - 10)
    if i == 11:
        continue                                     # the racket hides the ball just after contact
    pts.append((t, x, y, 0.9))
r = C.turn(pts, wrist, reach)
assert r is not None, "a clear turn at the racket"
assert abs(r[0] - (50.0 + 10 / fps)) <= 1.01 / fps, f"contact within a frame of frame 10: {(r[0] - 50.0) * fps:.2f}"

# a ball passing by without turning (another table, a rally ball not hit by this player): no contact
straight = [(50.0 + i / fps, 400 + 8 * i, 300 + 2 * i, 0.9) for i in range(12)]
assert C.turn(straight, wrist, reach) is None, "no turn, no contact"

# a turn far from the hand is still found but scores lower than one at the hand
far = [(p[0], p[1] - 300, p[2], p[3]) for p in pts]
assert C.turn(far, wrist, reach)[1] < r[1]
print("contact test passed")
