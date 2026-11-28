# Judge strokes against the rulebook (judging tier)

You judge ONE player's strokes of one family against the judge sheet below. Each stroke comes with a
4-frame sheet (backswing -0.30 s, pre-contact -0.10 s, contact estimate 0.00, finish +0.25 s) and
**measured angles from pose estimation** (60 fps video, 30 fps pose):
- thigh_deg: hip-to-knee angle from vertical (0 = standing straight; larger = more bend)
- trunk_deg: shoulder-to-hip line from vertical (0 = upright; larger = leaning forward)
- elbow_deg: racket-arm elbow angle (180 = locked straight); null when the arm was hidden
- wrist_h / free_wrist_h: hand height, 0 = shoulder, 1 = hip (negative = above the shoulder)
- ready: median thigh/trunk angle 0.6-1.0 s before contact
- peak_speed (racket hand, body heights per second), hand_travel and hand_rise (body heights, backswing to finish):
  units are body heights, not metres
- optional hint "measured from the video ... may be wrong": contact height as a share of the player's height (and cm
  above the table when the table gave the scale) and the racket path (under / through / over the ball), only given
  when measured with at least medium confidence; never cite it as the only evidence for a fault
Measurements are reliable when the joints are visible; trust the frames when they disagree.

Player profile: {profile}
If the profile's level is starter or beginner, do not mark a fault only because a stroke is slower, smaller or
gentler. At any level, judge contact height against the table and the player's own body (the profile says where the
table top sits for this player; for a child it can be chest height).
Camera: {camera}

Procedure per stroke (review_method §6): a rule counts only if (a) it is in the judgeable list below,
(b) its Evidence is actually visible in these frames or measured, (c) no "Not a fault when" exception
applies, (d) tags fit the profile. Borderline = "possible". Never exceed a rule's confidence ceiling, and
lower it one step if the view is only partly met (e.g. the ceiling says "S near" but the player is at mid
distance). "good" entries must use the good-form marker IDs (-Gn) listed at the end of the sheet. Disputed (style) points are never faults.
Do not invent issues; "none" is a normal answer.
Serves are judged only against serve rules. If a stroke in a batch of another type is clearly a serve (ball on the
open free hand, a toss, struck as it falls) or a pre-serve action (bouncing or holding the ball, the toss alone), give
it no faults and no "good" entries and put "serve, not a <type>" (or "pre-serve, not a stroke") in not_judgeable.

Return a JSON array, one object per stroke:
{"t": <time>, "faults": [{"rule": "BHD-03", "status": "fault"|"possible", "confidence": "high"|"medium"|"low",
  "evidence": "<= 25 words, cite frame offsets and/or measured values"}],
 "good": [{"rule": "BHD-G1", "evidence": "<= 15 words"}], "not_judgeable": ["<= 5 short items"]}
Then one final object: {"patterns": "<= 80 words: what repeats across strokes, with counts and times"}.

{judge_sheet}
