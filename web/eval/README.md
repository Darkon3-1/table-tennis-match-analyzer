# Evaluation and training data

Tools for measuring the analysis against hand labels, and for building training and test labels. The tools never
change the app's own match results: they work on copies (`data/eval_runs/<tag>/`) or on training videos that are not
app matches.

## Test matches and replays

The labelled test matches are app matches with a labels file in `eval/labels/match_<N>.json`.

```
python eval/replay.py score --tag base --live            # score the app's own results (read only)
python eval/replay.py copy  --tag mytest                  # copy the run folders to data/eval_runs/mytest/
python eval/replay.py run   --tag mytest --steps strokes,strokes_ball,rallies_auto,serves,summary
python eval/replay.py score --tag mytest                  # -> eval/results/<date>_mytest.json + a summary table
python eval/replay.py compare eval/results/A.json eval/results/B.json
python eval/score.py <run_dir> [--labels eval/labels/match_<N>.json] [--match N]   # one match, all numbers
python eval/ai_replay.py --tag mytest --classify-only     # the AI stroke check on the copies (uses AI tokens)
```

- `run` uses the worker's own step commands (`app/worker.py cmd_for`), so a replay does what the app does.
- Copies take about 60 MB per match (no clips). Delete `data/eval_runs/<tag>` when done.
- `eval/label_app.py --port 8790` is a labelling page for:
  - visibility every 5 s;
  - table corners;
  - serves.

  See `LABELLING.md`. `eval/score_more.py` scores those labels, and `replay.py score` includes them.

## Measures (`score.py`)

**Consistency (no labels needed)**

| Measure | What it is |
|---|---|
| `cov_player`, `cov_opp` | share of sampled frames in which the player / opponent is followed |
| `ai_rejected`, `no_ai_mark` | strokes the AI check rejected; strokes with no recorded AI answer |
| `pairs_under_0_8s` | two strokes of one player under 0.8 s apart (double counts) |
| `rejected_in_rallies`, `rejected_as_serve`, `posture_examples_rejected` | rejected non-strokes used downstream (should be 0) |
| `serves_player_share` | share of serves given to the player (about 0.5 in a real match) |
| `impossible_values` | toss height, speed, contact height or net clearance outside physical limits |
| `table_setups` | camera set-ups the table finder reports |
| `ball_found_share` | frames with a ball |
| `report_cited_rejected` | report-cited times that are rejected strokes |
| `report_states_coverage` | the report says what it was based on |

**Against labels**

| Measure | What it is |
|---|---|
| `lab_stroke_recall`, `lab_stroke_precision` | real strokes found (within ±0.35 s) in the hand-counted rally windows; kept strokes in those windows that are real |
| `lab_followed_of_visible` | of spot-checked frames where the player is visible, the share followed |
| `lab_non_strokes_still_kept` | labelled non-strokes that the analysis keeps as strokes |
| `lab_side_right` | forehand/backhand right on the strokes whose side is labelled |
| `lab_serves_labelled` | real serves labelled as serves |
| `lab_server_right` | serves whose server is right |
| `lab_vis_cov`, `lab_right_person` | coverage and right-person rate on the 5-second visibility labels |

## Labels (`eval/labels/match_<N>.json`)

Every key is present in every file. All labels are anonymous: people are "the player" and "the opponent".

| Key | What it is |
|---|---|
| `stroke_windows` | stretches of 20-40 s with every real stroke time of the player counted |
| `serves` | serves with their server |
| `not_strokes` | moments that are not strokes (ball handling, walking...) |
| `side_truth`, `serve_truth` | checked forehand/backhand sides and checked serves |
| `visibility`, `visibility_5s` | whether and where each player is in view |
| `table_setups` | table corners per camera set-up |

## Training videos (`corpus.py`)

Training videos are not app matches: they have no match row, history or notifications, and they are only read. They
are analysed with the app's own steps and checked on the review page.

1. `python eval/corpus.py add <folder>` registers the videos (`data/corpus/<id>/info.json`). Videos are identified by
   an id and a number only.
2. `python eval/corpus.py prep [--lanes K]` finds the people and the table, and makes a first guess at the two
   players.
3. On `/admin/review`, "Confirm the players":
   - each person has three pictures (start, middle and end of their time on camera), each marked A, B or neither;
   - each player's handedness is set;
   - a video that isn't a usable singles match can be left out.
4. `python eval/corpus.py run [--lanes K]` runs the full analysis, opponent included.
5. `python eval/corpus.py ai [--limit N]` runs the AI stroke check (AI usage, recorded without a match id).
6. On `/admin/review`, "Add them to the queue", then "Start checking".

Other commands: `status`, `retry` (clears errors), `remove <id>`, `pictures` (cuts the pick screen's pictures).

## Review page (`/admin/review`)

Every candidate moment of both players, as a short clip with the person's box, pose and the ball found.

- **The proposal:** the event, side, type and toss, with the flags behind it (for example, the AI unsure, or the AI
  and the swing direction disagreeing).
- **The order:** disagreements come first. 20% of the queue is a random sample.

| Answer | What it is |
|---|---|
| Rally stroke | A hit during a rally, including the receive |
| Serve | With the toss (16 cm or more / too low / none / can't tell) and the spin |
| Ball toss only | The toss, before the racket hits the ball |
| Ball handling | Bouncing, catching, picking up or throwing the ball back |
| Practice swing | A swing with no ball |
| Same stroke again | The follow-through of the stroke just before, counted twice |
| Between points | Walking, towelling, getting ready |
| Someone else | The box is on another person |
| Can't tell | Not visible enough to say |

- **Extra fields:** strokes and serves also have a side, and rally strokes a type.
- **"Contact is at the playhead"** sets the exact contact frame.
- **"+ Add a missed moment"** records a stroke the analysis did not find.
- **Where the answers go:** the `review_items` and `review_labels` tables. `POST /admin/review/export` writes them to
  `eval/labels/review_labels.json`.
- **What they are for:** training and evaluation only. They never change a match.

## Test set (`eval/splits.json`)

Never trained on.
- `test_matches`: labelled test matches whose players do not appear in the training matches, except one player who
  also plays in one training match.
- `test_corpus`: training videos with a player who also plays in a test match.
- About `test_corpus_share` of the other training videos, chosen by id, so a video always stays on the same side.
