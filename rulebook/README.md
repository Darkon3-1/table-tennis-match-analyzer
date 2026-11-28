# Table Tennis Rulebook

**Status: v1.0 (full synthesis, pending self-audit and the player's spot-check).** 22 files (16 strokes,
6 fundamentals), 739 rule IDs (411 faults, 94 disputed points, 234 good-form markers), built from
per-video notes on all 705 videos; 685 videos are cited.

A coaching rulebook distilled from 705 tutorial videos (10 channels). It is used to analyse
The player's match videos: a right-handed **shakehand** player, **intermediate club** level. It stands on its
own: the tutorial videos may be deleted once it is validated.

## Files

| Path | What it is |
|---|---|
| `README.md` | This file: how to use the rulebook |
| `review_method.md` | How to analyse a match: camera views, rally segmentation, frame sampling, shot classification, **visibility requirements**, confidence levels |
| `index.json` | **Retrieval map.** Strokes → file, aliases, situations, rule IDs; rule ID → file and title. Locates rules; it is not the rules |
| `sources.md` | Every cited video (channel, ID, title) and the rules and timestamps it supports |
| `fundamentals/` | `ready_position_and_stance` (RPS) · `footwork` (FW) · `balance_rotation_recovery` (BRR: weight transfer, rotation, free arm, recovery) · `grip_and_equipment` (GRE) · `spin_reading_and_timing` (SRT) · `mental_and_practice` (MP) |
| `strokes/` | `forehand_loop` (FHL) · `forehand_loop_vs_backspin` (FLB) · `backhand_loop` (BHL) · `forehand_drive` (FHD) · `backhand_drive` (BHD) · `forehand_push` (FHP) · `backhand_push` (BHP) · `forehand_flick` (FHF) · `backhand_flick` (BHF) · `forehand_block` (FHB) · `backhand_block` (BHB) · `counter_hit` (CH) · `smash` (SM) · `serves` (SRV) · `receive` (RCV) · `tactics` (TAC) |

## How to use it for a match (follow in this order)

1. Read this file, then `review_method.md` in full.
2. Read every file in `fundamentals/`. Footwork and balance are checked before arm mechanics.
3. **Open `index.json`.** Use it to find the stroke file for each stroke type you actually observe
   (match on stroke key, alias or situation). Read **only those** stroke files, and read them whole:
   the rules depend on their look-alike and limits sections.
4. For each stroke, apply the procedure in `review_method.md` §6:
   visibility requirement met → rule's **Evidence** present → no **"Not a fault when" / look-alike**
   applies → tags match the player.
5. Report findings with the rule ID, frame evidence, confidence and sources (format below).

## Structure of a rulebook file

1. **When it applies:** incoming ball, height, depth, situation; how to tell the stroke from its
   neighbours on video.
2. **What correct looks like:** preparation, contact, follow-through, recovery; legitimate variations.
3. **Look-alikes:** what you see · which fault it could be · when it is actually fine · how to tell.
   Read this before flagging anything.
4. **Faults** `XXX-NN`: Evidence · View · Cause · Ball result · Why it matters · Cues · Drills ·
   Not a fault when · Confidence ceiling · Support (independent coaches · videos) · Minority view.
   Rules marked **[both wings]** apply to forehand and backhand.
5. **Disputed points** `XXX-Dn`: coaches disagree and no side has a clear majority. These are
   **style-dependent and never reported as errors**. They go in the report's "coach disagreements"
   section with both views.
6. **Limits:** what can't be concluded from match footage, poor views or low frame rates.
7. **Good-form checklist** `XXX-Gn`: for the "what you did well" section.
8. **Tagged variants:** penhold, pips, left-hander-specific and advanced-only content. Not applied
   by default.
9. **Coverage:** sources used, single-coach rules, thin areas.

Tactics (`TAC`) and mental (`MP`) faults are **pattern rules**: they state a minimum number of rallies
or points before they may be reported.

## How disagreements between coaches are settled

- Support is counted in **independent coaches**, not videos. The Xiao Han studio (GlobalTTStudio and
  TT SpinMaster, 460 videos, several coaches) counts as **one**; all unnamed coaches on the teaching
  channel count as one; PingSkills counts as one.
- Compatible descriptions of the same movement are **reconciled** into one rule first (e.g. "fingers
  first" as a feel cue vs "legs, hips, arm" as the order of the chain).
- A real conflict becomes the **default** only when ≥ 3 independent coaches held it **and** they
  outnumbered the other side ≥ 4:1. The minority view is kept in the rule as a "Minority view" note.
- Anything closer is a disputed point (`-Dn`), never reported as an error.

## Rules for applying rules

- **No evidence, no finding.** A fault counts only when its Evidence is visible in cited frames and
  the View requirement is met. Otherwise it is "not judgeable" (if the view fails) or "possible issue" (if
  the evidence is borderline).
- **Confidence never exceeds the rule's ceiling.** Where the ceiling is `low`, the finding is always a
  "possible issue", with the footage that would settle it.
- **Tip direction ≠ face angle.** Rules say which one they mean. Never infer one from the other.
- **Tags.** Default rules are for shakehand, right-handed, inverted rubber. Rules or notes tagged
  `grip: penhold`, `equipment: long_pimples`, left-hander-specific play, `level: advanced`, and so on
  are **not** applied to the player unless the player asks.
- **Source strength.** Each rule has a **Support** line. Rules resting on one coach or one studio say
  so (their ceiling is at most medium); report them as one coach's view ("Xiao Han's studio teaches …"),
  not as consensus. When a rule has a **Minority view**, mention it in the finding.
  **Xiao Han studio note:** GlobalTTStudio and TT SpinMaster both re-upload lessons from the same
  小韩老师乒乓球 studio. Count them as **one** source.
- **No rule for it?** Record it as an *unruled observation* and propose a rule for the player's review. Don't
  improvise advice.
- **Earliest cause first:** footwork and position → balance → timing → body rotation → arm → wrist and
  racket.

## Reporting a finding (format)

```
FINDING  FHL-15  Elbow pinned to the side: cramped stroke    confidence: medium
Stroke / situation: forehand loop vs long push, rallies 3, 7, 12 …
Frequency: 6 of 14 judgeable FH loops (5 not judgeable: camera B); 4 of 6 in game 3
Evidence: 12:41.20 (R7 S3) elbow behind torso line at backswing end, racket at chest; frame frames/r07s3.png
Why: arrives late → no room to rotate (footwork first: see FW-01)
Fix: cues from FHL-15; drill: elbow-forward shadow swings, then multiball long push
Support: 4 coaches · 10 videos, e.g. Levenko [pS84oQRyK-w @ 2:50-3:25]; Horvath [C2_YtAiriZs @ 6:20-7:15]
Settle it with: a front-diagonal clip, 60 fps, 10 loops vs push
```

## Maintenance

`index.json` and `sources.md` are generated from the Markdown rule files.

## Known gaps

- No video teaches **playing** a chop or a lob (defending from distance). Smashing against lobs is
  covered in `smash.md`.
- No reverse ("strawberry") flick; little on chop blocks and kick blocks.
- Many rules rest on the Xiao Han studio alone; each file's section 9 lists them.
