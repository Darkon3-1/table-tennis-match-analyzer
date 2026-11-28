"""Fixes from checking the match 2 player's report frame by frame (22 Nov 2026), on made-up data: no video, no model.

- the routine before a point (one side moving, the next point right after) is not a point (points.drop_routine)
- the judging AI's "pre-serve, not a stroke" / "not a serve" notes (cvcommon.judge_flags) keep a judgement out of the
  report's judged strokes, but never remove the stroke from rallies or serves
- a swing with no moving ball and no opponent hit before it is a practice swing (rally_context._practice_swing)
- a short view stretch at the start or end of the video is a moment, not a change of ends (views.stretches)
- a toss the AI saw makes a serve only when the opponent receives after it (analyze.serve_after_toss)

python tests/test_review_fixes.py <scratch_dir>
"""
import json, sys
from pathlib import Path

PIPE = Path(__file__).resolve().parent.parent / "pipeline"
sys.path.insert(0, str(PIPE))
import cvcommon as cc  # noqa: E402
import points  # noqa: E402
import rally_context  # noqa: E402
import views  # noqa: E402

scratch = Path(sys.argv[1]); scratch.mkdir(parents=True, exist_ok=True)


def h(t, by):
    return {"t": t, "by": by}


# 1. routine before a point
groups = [[h(47.1, "opponent"), h(48.5, "opponent")],              # throwing the ball across
          [h(50.2, "player"), h(50.7, "opponent"), h(51.9, "player")],
          [h(63.2, "player")], [h(64.4, "player")],                # bouncing the ball before the serve
          [h(65.9, "player"), h(67.5, "opponent")],
          [h(101.5, "player"), h(102.2, "player")],                # a real serve nobody returned: next point 3.5 s on
          [h(105.7, "player"), h(106.9, "opponent")]]
points.PRE_POINT_S, points.PRE_POINT_MERGE = 2.5, ""        # the option (off by default: see points.py)
keep, routine = points.drop_routine(groups)
points.PRE_POINT_S = 0
assert points.drop_routine(groups)[0] == groups, "off by default"
assert [g[0]["t"] for g in keep] == [50.2, 65.9, 101.5, 105.7], keep
assert [r["t0"] for r in routine] == [47.1, 63.2, 64.4]

# 2. the judge's notes
run = scratch / "run"; run.mkdir(exist_ok=True)
(run / "ai_results.json").write_text(json.dumps({"judged": [
    {"t": 64.417, "type": "FH serve", "faults": [], "good": [], "not_judgeable": ["Pre-serve, not a stroke"]},
    {"t": 50.183, "type": "FH serve", "faults": [], "good": [], "not_judgeable": ["Rally stroke, not a serve"]},
    {"t": 73.617, "type": "FH serve", "faults": [], "good": [], "not_judgeable": ["Toss only; contact not shown"]},
    {"t": 68.25, "type": "FH loop", "faults": [], "good": [], "not_judgeable": ["Ball outcome not visible"]}]}))
flags = cc.judge_flags(run)
assert flags == {64.42: "not_stroke", 50.18: "not_serve", 73.62: "not_stroke"}, flags
(run / "strokes.json").write_text(json.dumps([{"t": t} for t in (50.183, 64.417, 68.25, 73.617)]))
(run / "classes_final.json").write_text(json.dumps([{"t": t, "is_stroke": True} for t in (50.183, 64.417, 68.25, 73.617)]))
assert len(cc.kept_strokes(run)) == 4, "the judge's notes never remove strokes from rallies or serves"

# 3. practice swings
still = {"near": 6, "near_fast": 0, "in_crop": 6, "crop_fast": 0}
moving = {"near": 3, "near_fast": 2, "in_crop": 5, "crop_fast": 3}
rally = {"family": "drive"}
assert rally_context._practice_swing(161.5, still, rally, [158.9]) is True, "no ball, last opponent hit 2.6 s before"
assert rally_context._practice_swing(120.9, still, rally, [120.0]) is False, "a receive just after the opponent's serve"
assert rally_context._practice_swing(97.7, moving, rally, [90.0]) is False, "a moving ball at the racket"
assert rally_context._practice_swing(97.7, still, {"family": "serve"}, [90.0]) is False, "never a serve"
assert rally_context._practice_swing(97.7, still, rally, []) is False, "opponent not followed: unknown"

# 4. view stretches
ts = [i * 0.5 for i in range(345)]                                  # 0 - 172 s
vs = ["front"] * 340 + ["diag"] * 5                                 # the last 2.5 s: the player turned
sts = views.stretches(ts, vs)
assert len(sts) == 1 and sts[0]["view"] == "front", sts
# 5. a toss the AI saw ("pre_serve") makes a serve only when the opponent receives 0.4 - 2 s later
sys.path.insert(0, str(PIPE.parent))
from app import analyze  # noqa: E402
pre = lambda t: {"t": t, "is_stroke": False, "family": "serve", "by": "ai", "ai_answer": {"what": "pre_serve"}}
cs = [pre(63.15), pre(132.28)]                                      # the match 2 player: ball handling at 63 s, a serve at 132 s
analyze.serve_after_toss(cs, opp=[133.6])
assert cs[0]["is_stroke"] is False and cs[1]["is_stroke"] is True and cs[1]["family"] == "serve", cs
cs = [pre(709.87), {"t": 711.03, "is_stroke": True, "family": "push", "by": "ai", "ai_answer": {"what": "stroke"}}]
analyze.serve_after_toss(cs, opp=[717.96])                          # no receive: the stroke after stays a push
assert cs[1]["family"] == "push" and "serve_from" not in cs[1], cs
cs = [pre(529.8), {"t": 530.8, "is_stroke": True, "family": "push", "by": "ai", "ai_answer": {"what": "stroke"}}]
analyze.serve_after_toss(cs, opp=[532.5])
assert cs[1]["family"] == "serve", cs
cs = [{"t": 367.75, "is_stroke": True, "family": "drive", "by": "ai"}]   # the video's own toss needs no receive
analyze.serve_after_toss(cs, opp=[], video={367.75: "ball held in the free hand for 0.40 s"})
assert cs[0]["family"] == "serve", cs
print("review fixes test passed")
