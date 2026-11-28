# Review method

**Status: v1.0.** This file sets how a match video is analysed: how frames are
sampled, how shots are classified, what each kind of judgement needs to be visible, and how confident a
finding can be. Stroke files say *what* to look for; this file says *when you are allowed to say you
saw it*.

---

## 1. Setup per match

1. Probe: duration, resolution, fps, audio present (`ffprobe`).
2. **Camera geometry.** Classify the view of the player under review (it can differ for the near
   and far player in the same video):

   | Code | View | Typical use |
   |---|---|---|
   | `B` | End-on, from behind the player (phone behind your end) | Footwork width, lateral contact point, racket-tip direction, free arm, placement |
   | `F` | End-on, facing the player (camera behind the opponent) | Elbow-to-torso position, racket face for BH, stance width, chest orientation |
   | `S` | Side-on, roughly level with the net | Contact point in front/beside/behind, face angle, swing path, knee bend, weight transfer, ball height, timing |
   | `D` | Diagonal / corner | Mixed; treat as the closer of S or B/F, one confidence step lower |
   | `H` | Elevated (≥ 2 m) | Placement and depth; poor for face angle |

   Note distance: **near** (player fills ≥ 1/3 of frame height), **mid**, **far** (< 1/6 of
   frame height). Far players get at most `medium` confidence on any arm or racket detail.
3. **Frame-rate limits.** At 30 fps a fast arm moves 15-30 cm between frames, so the exact contact
   frame is usually not captured. Contact-point and timing judgements are therefore ±1 frame. At 25 fps
   or below, timing judgements (rising / peak / falling) are `low` unless the ball is visible in
   consecutive frames on both sides of the bounce. At 50-60 fps, contact-region judgements can reach
   `high`.
4. **Mirroring.** "Left/right of frame" is never the same as forehand/backhand. For a right-hander,
   forehand side = the racket-hand side of the body. In view `F` this appears on the *left* of the frame.
   Always state sides as FH/BH.

## 2. Rally segmentation

1. **Audio.** Band-pass 2-6 kHz and detect short transients (ball-on-racket and ball-on-table
   clicks). Within a rally, clicks alternate racket → table → racket at 0.3-1.5 s spacing. A gap over
   ~2.5 s, or a long run of non-rally sound, ends a candidate rally.
2. **Motion.** Frame-difference energy in the two player regions confirms rally activity and catches
   rallies with weak audio.
3. **Serve start.** Look for the toss pause (server still, free hand open, ball rising) in a 4 fps
   sheet before the first click.
4. **Confirm visually.** For each candidate rally, review a 4 fps contact sheet from serve to end.
   Record start/end time, server, number of strokes, outcome (who won, how), and segmentation
   confidence. Rallies whose outcome is unclear are logged as `outcome: unclear`; they are never
   guessed.

## 3. Frame sampling around each contact

Fixed intervals alone miss contacts, so sampling is anchored on contacts.

- **Context sheet per rally:** 4 fps, both players visible. Used for footwork, position and recovery.
- **Contact burst per stroke** by the player under review, using the nearest audio click or motion
  peak as t0: frames at **t0 − 400, −250, −150, −80, 0, +80, +200, +400 ms** (rounded to real frames).
  This covers preparation, backswing end, forward swing, contact, early and late follow-through, and
  recovery.
- **Full-rate burst** (every frame, t0 ± 250 ms) for strokes that are candidates for a fault finding
  or whose classification is uncertain.
- Crops: when the player is mid or far, crop to the player at full resolution before scaling the
  sheet; never upscale beyond 2× (artefacts look like detail).
- Every finding cites frame times (`m:ss.ff`) and the sheet file.

## 4. Shot classification

Classify each stroke in this order and give a classification confidence.

1. **Side:** forehand or backhand (racket-hand side of the body, face orientation at contact).
2. **Serve:** the rally's first stroke, ball tossed from an open palm.
3. **Distance and ball:** over the table (ball bounces short or is taken inside the table edge),
   close (within ~1 m), mid or far.
4. **Swing family** (from backswing height relative to the ball and direction of travel at contact):

   | Stroke | Key visible markers | Easily confused with |
   |---|---|---|
   | Push | Short stroke from in front of the body, forward and slightly under the ball, open face, ball low and short or long | Flat flick, chop at the table |
   | Flick | Over-table ball, compact backswing, forward-upward wrist/forearm action, ball travels fast and low | Push (look at path and ball speed); banana flick shows a sideways wrist curl |
   | Drive | Mostly forward swing, moderate low-to-high, compact | Loop (less upward path, less brush) |
   | Loop | Racket starts at or below ball height, strong low-to-high and forward path, closed face vs topspin, more open vs backspin | Drive; vs backspin the path is more upward |
   | Block | Very short or no backswing, racket set in front, ball redirected with incoming pace | Counter-hit (has a forward swing); chop-block (downward-sideways cut) |
   | Counter-hit | Short forward swing against topspin, flatter than a loop | Block, drive |
   | Smash | Ball high, racket starts above ball, flat face, forward-down | Fast loop off a high ball |
   | Lob | Far from table, high arcing return of an attack | Fishing (lower arc, mid-distance) |
   | Chop | High-to-low forward-downward swing, mid or far from table vs topspin | Push (push is at the table vs backspin) |

5. **Incoming ball:** inferred from the opponent's stroke type and the ball's flight, not from seeing
   rotation. State `incoming: unclear` when not judgeable.
6. **Outcome:** in play, net, long, wide, winner, missed (no contact), edge.
7. **Forced vs unforced:** unforced = a ball the player had time, position and a normal read for
   (judged against the opponent's shot quality and the player's position). If in doubt, `unclear`.

Classification confidence: `high` (side and family unambiguous in ≥ 2 frames), `medium` (one of
them inferred), `low` (best guess; such strokes count in totals but are never used as fault evidence).

## 5. Visibility requirements

A judgement may only be made when its requirement is met. Otherwise it is `not judgeable` for that
stroke. Denominators in statistics count only strokes where the judgement was judgeable.

| Judgement | Required view | Must be visible | Min fps / other | Best possible confidence |
|---|---|---|---|---|
| Elbow height / elbow lift | S, or B/F with the upper arm unobstructed by the torso | Shoulder, elbow, wrist at backswing end and contact ±1 frame | 25 | high (S, near), medium (B/F) |
| Elbow position in front of / beside torso | F or D (front), or H | Elbow and torso line | 25 | high |
| Racket **face angle** (open/closed) | S, perpendicular to the swing | Racket ≥ ~25 px long, edge-on or face-on clearly readable, at contact ±1 frame | 30 | medium (high only at ≥ 50 fps, near) |
| Racket **tip direction** (up/down/sideways) | B or F; S for up/down | Racket head and handle | 25 | high |
| Contact point in front / beside / behind body | S (front-back), B/F (lateral) | Ball, racket and torso in the same frame ±1 | 30 | high at ≥ 50 fps, else medium |
| Contact timing (rising / peak / falling) | S, table edge visible | Ball in frames either side of bounce and of contact | 50 for high; 25-30 → low | high / low |
| Swing path (low-to-high, forward) | S | Racket in ≥ 3 frames of the forward swing | 25 | high |
| Wrist use | S or B, near | Hand and forearm, ≥ 3 frames around contact | 50 | medium (low at 30 fps) |
| Stance width, foot position | Any, full body, feet not cut off by the table | Both feet | 10 | high (B/F), medium (S, feet overlap) |
| Knee bend, centre of gravity height | S or D | Hips, knees, ankles | 10 | high |
| Weight transfer | S or D | Whole body over ≥ 4 frames from backswing to follow-through | 25 | medium-high |
| Body rotation (hip/shoulder turn) | B, F or H | Both shoulders, hips | 25 | high |
| Free arm | Any | Non-playing arm through the stroke | 10 | high |
| Footwork pattern / steps | Any, full body | Feet over the whole movement (4 fps context sheet) | 10 | high |
| Recovery | Any | From follow-through to the opponent's next contact | 10 | high |
| Ready position | Any | Body between strokes | 10 | high |
| Serve toss height (≥ 16 cm, near vertical) | S or D | Free hand, ball apex, table surface level | 30 | medium; high only with a clear reference |
| Serve hiding / legality | Receiver's view or umpire's view, plus the server's body | Ball and free arm through the toss | 30 | **low at most**: only ever "possible issue", never asserted |
| Ball depth and placement | H, S or D | Bounce point on the table | 25 | high (H), medium (S/D), low (B/F) |
| Ball height over net | S | Net and ball at crossing | 25 | high |
| Incoming spin | Any | Opponent's stroke + ball flight + result of player's contact | n/a | medium at most; "unclear" is normal |
| Ball speed, rubber type | — | — | — | **Never asserted** |

## 6. Comparing a stroke with the rulebook

1. Find the stroke file via `index.json` (stroke type + situation).
2. For each candidate fault, check in order:
   (a) the visibility requirement in the rule is met;
   (b) the rule's **visible evidence** is present in the cited frames;
   (c) none of the rule's **look-alikes / "fine when"** exceptions apply (deliberate variation,
       ball-height adjustment, camera angle illusion, style-dependent point);
   (d) the player's grip, handedness and equipment match the rule's tags.
3. Only if (a) to (d) hold is the stroke counted as showing the fault. If (a) holds but (b) is borderline,
   record it as `possible` (and do not count it in the fault rate).
4. Style-dependent points (`XXX-Dn` rows in section 5 of each file) are never reported as errors;
   they go in the report's "coach disagreements" section. A rule with a **Minority view** may be
   reported, but the finding names the minority coach's view.
5. **Pattern rules** (tactics `TAC`, mental `MP`, and fundamentals rules that say "over several
   strokes") are reported only when their stated minimum sample is met; otherwise list them as
   "not enough rallies to judge".
6. No rule covers it → record it as `unruled observation` and propose a rule for the player's review.

## 7. Aggregation and cause analysis

- **Frequency:** "fault seen in N of M strokes where it was judgeable", plus how many were not
  judgeable.
- **Trend:** split the match into thirds (or games) and compare rates.
- **Situational pattern:** cross-tab against incoming ball, position, rally phase (serve, receive,
  third ball, open rally) and outcome.
- **Earliest cause first.** Walk the chain: read / anticipation → position and footwork → balance and
  stance → timing → body rotation and weight transfer → arm → wrist and racket face. Report the
  earliest link with evidence; list later links as consequences.
- **Technical vs situational:** a fault that appears only when the player is jammed, rushed or
  wrong-footed by the opponent's ball is reported as situational (fix with footwork, reading or tactics)
  unless it also appears on comfortable balls.

## 8. Confidence levels

| Level | Use when |
|---|---|
| `high` | Visibility requirement fully met; evidence clear in ≥ 2 frames per instance; for a pattern claim, seen in ≥ 3 judgeable instances with a consistent picture; no look-alike exception plausible. |
| `medium` | Requirement met only partly (e.g. diagonal view, mid distance, 30 fps for a timing call), or evidence clear but only 1-2 instances, or one plausible look-alike cannot be fully excluded. |
| `low` | Suggestive only: single blurry frame, view below requirement, or strong look-alike possible. Reported only as **"possible issue"** with the footage that would settle it (view, fps, number of examples). |

Pattern findings take the lowest confidence that applies to the majority of their instances.
Statistics carry their own uncertainty note (e.g. "±2 rallies: 3 rally ends unclear").

## 9. Things never to do

- Assert spin, ball speed or rubber type without visible evidence.
- Count a fault from a single stroke whose classification is `low`.
- Report a style-dependent point as an error.
- Invent an issue to fill a report section; say "none found with sufficient evidence".
- Annotate something on a frame that cannot actually be seen in that frame.
