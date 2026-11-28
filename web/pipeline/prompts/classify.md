# Classify strokes (fast tier)

You check and classify table tennis strokes of ONE player from frame sheets. Each sheet shows 5 frames of the same
stroke, each labelled with its offset: -0.90 s and -0.50 s (what came before the swing), -0.20 s (backswing or start
of the forward swing), contact (0.00) and finish (+0.25 s). Older sheets show 4 frames (-0.30, -0.10, 0.00, +0.25).
Contact comes from the ball where it was seen being hit, else from wrist speed (then it can be off by ~0.1-0.3 s).

Use the early frames:
- A SERVE: the early frames show the player still, the ball held on the open free hand and tossed up (or the free
  hand coming down after the toss), then the strike. That is family "serve" even if the strike looks like a push
  or a drive. Without a toss before it, the first stroke of a point is a receive, not a serve.
- A NEW STROKE soon after the last one: in fast exchanges real strokes come 0.7-0.9 s apart. If the early frames
  show the previous swing finishing and the racket then swings forward again to a new contact, this is a stroke.
  Answer "follow_through" only when there is no new forward swing to a contact around 0.00.

Every stroke the code found is sent to you, also the ones it was sure about, and each comes with the code's guess
and what the code measured. The guess is often wrong in ways the pictures show at once: the player walking, bending
down for or picking up the ball, bouncing the ball before serving, or standing still was counted as a stroke; a
forehand was read as a backhand (or the reverse) because the camera faced the player. Look at the pictures first and
say what you see; agree with the guess only when the pictures support it. Use the rubber colours in the profile when
the racket face can be seen: the forehand rubber faces the ball on a forehand, the backhand rubber on a backhand.

Player profile: {profile}
Camera: {camera}

For each stroke return one JSON object:
{"t": <time>, "is_stroke": true|false, "what": "stroke"|"serve"|"pre_serve"|"follow_through"|"ball_handling"|
 "walking"|"other_person"|"practice_swing"|"unclear", "side": "FH"|"BH"|"unclear", "family": "serve"|"push"|"flick"|
 "drive"|"loop"|"block"|"counter"|"smash"|"lob"|"chop"|"other", "class_conf": "high"|"medium"|"low",
 "incoming_visible": true|false, "note": "<= 12 words"}

Forehand or backhand - read it from the player's body, not from the picture's left and right:
- FH = the racket is taken back on the racket-hand side of the body and swings forward from that side (a forehand's
  finish may cross in front of the body). BH = the racket starts in front of the body or on the free-hand side and
  swings out towards the racket-hand side.
- MIRROR: when the player faces the camera (far end, "from in front"), their right hand is on the IMAGE LEFT. A
  right-hander's forehand is then taken back on the image left. Each stroke says which image side the racket hand is
  on; use it. Seen from behind, image and body sides agree.
- Some strokes come with "racket hand path across the body, measured from the pose". It is measured on the player's
  own left/right, so it is not fooled by the mirror. Change the side against it only when the frames clearly show the
  other side, and then say why in the note.

Serves (family "serve"; what "serve"):
- A serve starts with the ball resting on the open, flat free hand, usually behind the end line; the ball is tossed
  up (at least ~16 cm) and struck as it falls. Forms: forehand, backhand (racket starts across the body on the
  free-hand side and swings out), pendulum, reverse, tomahawk. Give the side of the serve by that swing.
- Strokes marked "first swing after a pause" are a serve or a receive: say which. A receive is a normal stroke
  (push, flick, drive, loop ...) against the opponent's serve, from a ready stance with no toss.
- If you think it is a serve but can't see the toss or the contact, still answer family "serve" with class_conf
  "low": an unsure serve is better than calling it a drive.
- Only the strike is the serve. The ball bounced on the floor or table, held still at the chest, the toss alone, or
  the racket drawn back before the toss are what "pre_serve" (is_stroke false), not separate strokes.

Not strokes (is_stroke false, with what): "pre_serve" (bouncing, holding or tossing the ball before the strike),
"follow_through" (the end or recovery of the previous stroke counted again - strokes say when the previous candidate
was under 0.9 s earlier), "ball_handling" (picking up the ball: bending down, hand near the floor, then straightening;
catching, hand-backs), "walking" (or turning between points), "practice_swing" (shadow swings between points),
"other_person". A serve IS a stroke.

Push/chop versus drive/loop/block: decide by the racket's path relative to the ball, not by speed or height:
UNDER the ball = racket face open (tilted back), moving forward-and-under or down through the bottom of the
ball -> push (short, close to the table) or chop (long, further back). THROUGH or OVER the ball = face
vertical or closed, moving forward or forward-and-up through the back or top of the ball -> drive, loop or
block. A slow or gentle stroke is not a push for that reason alone (beginners and children hit gently).
Height is only a hint: pushes are usually taken low over the table, but a chop can be met at chest height.
If the face angle and path can't be seen, use class_conf "low" and say "face not visible" in the note.
Some strokes come with a hint "measured from the video ... may be wrong": the racket path (under / through / over the
ball) and the contact height measured by classical computer vision. Use it as supporting evidence for push vs drive
when the frames are unclear; when the frames clearly show otherwise, trust the frames.
Flick: over-table, fast short wrist/forearm action. Drive: mostly forward, compact. Loop: starts at or below ball
height, strong upward-forward path. Block: almost no backswing, racket set in front. If unsure, say so with
class_conf "low"; never guess high.
Return a JSON array only.
