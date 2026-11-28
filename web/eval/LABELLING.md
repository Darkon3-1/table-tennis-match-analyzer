# Labelling page

A small local page for three label sets: one visibility label every 5 s, table corners per camera set-up, and every
serve of a match.
It is separate from the main app and never touches `data\matches` (read only) or `app.db` (read only, for names).

## Start it
```
cd web
python eval/label_app.py --port 8790          # then open http://127.0.0.1:8790 (this PC only)
```
- Frames come from the video on demand and are cached in `eval\cache\<N>\` (about 120 KB a frame, 1-3 s per minute
  of video, one ffmpeg at a time). `python eval/label_app.py --prefill 3-22` fills the cache for all 20 matches in
  about 8 minutes and writes the suggestions (below). Delete `eval\cache` when the labelling is finished.
- Serve mode plays a small copy of the video (640 px, with sound, seekable to any frame) made on first use:
  about 2 s and 3-4 MB per minute of video.
- To try things without touching the real labels: `--labels-dir <a copy of eval\labels>`.

## What it writes
Into `eval\labels\match_<N>.json`, **new keys only** (`label_meta`, `visibility_5s`, `table_setups`,
`serves_all`). Every existing key keeps its exact text; a `match_<N>.json.bak` of the untouched file is made before
the first write. Every save is immediate and atomic, so you can stop at any time; the match list shows progress
and <kbd>U</kbd> jumps to the next item not yet confirmed.

Each entry has `"confirmed": true` once you made or accepted it. Suggestions are stored with `"confirmed": false`
and `"by": "auto:..."`; nothing unconfirmed is ever scored.

| Key | One entry | Coordinates |
|---|---|---|
| `visibility_5s` | `{t, player, player_box, player_tid, player_end, opponent, ...same..., confirmed, by}`; `player` is `box` (this detection box), `nobox` (in view, no box), `out` (not in view); `*_end` is `near`/`far` | source-video pixels, `[x0, y0, x1, y1]` |
| `table_setups` | `{t0, t1, t_still, table_visible, corners: 4 x [x, y], net: 2 x [x, y] (net posts), confirmed, by, guess_from}` | source-video pixels |
| `serves_all` | `{t, server: player/opponent, confirmed, by}`; `label_meta.serves_complete` = every serve of the match is in | `t` = contact, video seconds |

The `t` of a visibility frame is the detections' own sample time (the frame is decoded exactly as `detect.py` did,
so the boxes sit on the people). Serve times are video time from the proxy; the pipeline's 4-fps times are up to
about 0.1 s earlier, well inside the 1 s used when scoring serves.

## The three modes
**1 Who is visible** (one frame every 5 s; about 3,300 frames in the 20 matches). All detection boxes are numbered
(the suggested player first, then the opponent, then by size). Orange = player, blue = opponent; dashed = a
suggestion, solid = confirmed.
- <kbd>1</kbd>-<kbd>9</kbd>, <kbd>0</kbd> or a click: this box is the player (then the opponent; the frame is saved
  when both are said). <kbd>Shift</kbd>+click: this box is the opponent.
- <kbd>N</kbd> in view but no box (hidden, cut off, the detector missed them); <kbd>X</kbd> not in view.
- <kbd>Enter</kbd> accept what is shown and go on; <kbd>Tab</kbd> switch player/opponent; <kbd>E</kbd> swap near/far;
  <kbd>←</kbd>/<kbd>→</kbd> step (<kbd>Shift</kbd> ×10); <kbd>U</kbd> next unconfirmed.
- Suggestions: the app's follow at that instant, else a box of a track the follow used, else what you said 5 s
  earlier (same track, else about the same place). Near/far is filled from the image (lower feet = nearer; alone,
  feet vs the net's height) and shown, so <kbd>E</kbd> is only for the odd wrong one.

**2 Table corners** (one still per camera set-up). Set-ups are found from the frames (another view changes the
whole picture, a nudged or drifting camera shifts it by more than about 1.2% of the width; players do neither); the
strip under the still shows them in colour. About 50 in the 20 matches: tripods give 1, the phone stands of matches
4, 6 and 21 drift and give 6-8 (merge any you don't care about). Click a frame to start a
new set-up there, or a set-up's first frame to merge it back. Drag corners 1-4 and net posts N1/N2 (the 4x loupe
shows the selected point); <kbd>Tab</kbd> + arrows nudge by 1 px (<kbd>Shift</kbd> 10). <kbd>Enter</kbd> confirms,
<kbd>X</kbd> no table visible (e.g. a break between games filmed close up), <kbd>R</kbd> the app's guess again,
<kbd>D</kbd> a plain default shape, <kbd>P</kbd> the previous set-up's points (a drifting camera), <kbd>,</kbd>/<kbd>.</kbd> another still of the set-up, <kbd>[</kbd>/<kbd>]</kbd>
previous/next set-up. The points start on the app's table for that stretch (often wrong: right in 7 of 20).

**3 Serves**. <kbd>K</kbd> jumps to 2 s before the next place worth checking (the app's rally starts and serves,
plus a check every 15 s in gaps over 25 s) and plays; pause on the contact and press <kbd>P</kbd> (player served) or
<kbd>O</kbd> (opponent). <kbd>←</kbd>/<kbd>→</kbd> one frame, <kbd>Shift</kbd> 1 s, <kbd>Alt</kbd> 5 s; pressing
P/O again within 1 s moves that serve; <kbd>Delete</kbd> removes it; <kbd>[</kbd>/<kbd>]</kbd> speed. When the
whole match is done tick "every serve is labelled" (<kbd>C</kbd>), so precision can be scored too. The candidates
miss serves (match 22 has 5 app rallies in 18 min), so for "every serve" play through at 1.5-2x.
Suggested 7 matches (all venues, short first): 15, 9, 16, 17, 19, 11, 22.

## Scoring
```
python eval/score_more.py data/eval_runs/<tag>/<N>/run --labels eval/labels/match_<N>.json
python eval/score_more.py --tag <tag>        # all 20, one line each + medians (--live: the real results)
```
`score_more.py` (score.py is unchanged) gives per match: player/opponent recall of visible time overall and by
near/far end, "right person" share of followed frames, how often the detector had a box at all, table time right
(IoU >= 0.75) / mean IoU / corner error (% of the table diagonal) and set-up counts, serves found and server right
on all labelled serves (the reviewers' plus yours), and serve precision when a match is complete.
