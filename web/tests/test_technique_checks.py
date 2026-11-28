"""Code technique checks (pipeline/technique_checks.py) on made-up strokes: verdicts and "not assessable" reasons.

python tests/test_technique_checks.py <scratch_dir>
"""
import sys
from pathlib import Path

import numpy as np

PIPE = Path(__file__).resolve().parent.parent / "pipeline"
sys.path.insert(0, str(PIPE))
import technique_checks as T  # noqa: E402


class FakeDense:
    """One frame of pose; kp[k] = (17, 3)."""
    def __init__(self, kp):
        self.t = np.array([10.0]); self.kp = np.array([kp])

    def near(self, t, tol):
        return 0 if abs(t - 10.0) <= tol + 0.4 else None


def stroke(view="diag", thigh=4.0, trunk=3.0, n=8, elbow=None, free_h=None):
    return {"t": 10.0, "view": view, "ready": {"thigh_deg": thigh, "trunk_deg": trunk, "n": n},
            "measures": {"contact": {"elbow_deg": elbow, "free_wrist_h": free_h}}}


def verdict(res, rule):
    return next((v, w) for r, v, val, w in res if r == rule)


# standing tall: a rally stroke from the diagonal is assessed; front views, serves and missing legs are not
assert verdict(T.check_stroke(stroke(), {"family": "drive", "side": "FH"}, {}, None, None, "intermediate", "right"),
               "RPS-01")[0] == "issue"
assert verdict(T.check_stroke(stroke(thigh=25), {"family": "drive", "side": "FH"}, {}, None, None, "intermediate", "right"),
               "RPS-01")[0] == "ok"
v, why = verdict(T.check_stroke(stroke(view="front"), {"family": "drive", "side": "FH"}, {}, None, None, "intermediate", "right"), "RPS-01")
assert v == "na" and "front" in why
v, why = verdict(T.check_stroke(stroke(), {"family": "serve", "side": "FH"}, {}, None, None, "intermediate", "right"), "RPS-01")
assert v == "na" and "serve" in why
v, why = verdict(T.check_stroke(stroke(), {"family": "drive", "side": "FH"}, {"first_ball": ["pause"]}, None, None,
                                "intermediate", "right"), "RPS-01")
assert v == "na", "the first ball of a point is the serve stance"
v, why = verdict(T.check_stroke(stroke(n=1), {"family": "drive", "side": "FH"}, {}, None, None, "intermediate", "right"), "RPS-01")
assert v == "na" and "legs" in why
# the level moves the line: 11 deg is "tall" for an advanced player, not for an intermediate
assert verdict(T.check_stroke(stroke(thigh=11, trunk=11), {"family": "drive", "side": "FH"}, {}, None, None, "advanced", "right"),
               "RPS-01")[0] == "issue"
assert verdict(T.check_stroke(stroke(thigh=11, trunk=11), {"family": "drive", "side": "FH"}, {}, None, None, "intermediate", "right"),
               "RPS-01")[0] == "ok"

# locked backhand arm: a foreshortened forearm (pointing at the camera) can't be read
kp = np.zeros((17, 3)); kp[:, 2] = 1.0
kp[6, :2], kp[8, :2], kp[10, :2] = (100, 100), (100, 160), (100, 175)      # forearm 15 px, usually 60
usual = {"upper": 60.0, "fore": 60.0}
v, why = verdict(T.check_stroke(stroke(elbow=170), {"family": "drive", "side": "BH"}, {}, FakeDense(kp), usual, "intermediate", "right"), "BHD-03")
assert v == "na" and "forearm" in why
kp[10, :2] = (100, 220)                                                     # forearm side-on again
assert verdict(T.check_stroke(stroke(elbow=170), {"family": "drive", "side": "BH"}, {}, FakeDense(kp), usual, "intermediate", "right"),
               "BHD-03")[0] == "issue"
assert verdict(T.check_stroke(stroke(elbow=120), {"family": "drive", "side": "BH"}, {}, FakeDense(kp), usual, "intermediate", "right"),
               "BHD-03")[0] == "ok"

# free arm: forehands only (a hand near the waist is right on the backhand)
assert verdict(T.check_stroke(stroke(free_h=1.1), {"family": "drive", "side": "FH"}, {}, None, None, "intermediate", "right"),
               "BRR-12")[0] == "issue"
assert all(r != "BRR-12" for r, *_ in T.check_stroke(stroke(free_h=1.1), {"family": "drive", "side": "BH"}, {}, None, None,
                                                     "intermediate", "right"))
v, why = verdict(T.check_stroke(stroke(), {"family": "drive", "side": "FH"}, {}, None, None, "intermediate", "right"), "BRR-12")
assert v == "na" and "free hand" in why
print("technique checks test passed")
