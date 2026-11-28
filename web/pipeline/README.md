# Analysis pipeline

Local computer vision does the bulk work; the AI model only sees compact frame sheets plus measured
angles. Every step writes its output to the run folder and can be re-run or resumed.

| # | Script | Does | Output (in the run folder) |
|---|---|---|---|
| 1 | `detect.py <video> <run>` | Detect + track every person at 4 fps (YOLO-pose + ByteTrack), clothing signature per detection | `detections.jsonl`, `detect_meta.json` |
| 2 | `select_player.py gallery <run>` | Numbered thumbnails of the longest tracks (each entry's `tile` = its [x, y, w, h] in the picture; the pick screens show each person on their own) | `gallery.jpg`, `gallery.json` |
| 2b | `select_player.py follow <run> --tracks N[,M] --exclude X[,Y]` | Follow the chosen player through cuts and occlusion (seed track + clothing signature) | `player.jsonl` |
| 3 | `dense.py <run>` | 30 fps pose on a crop around the player, only while in view | `dense.jsonl` |
| 4 | `strokes.py <run> [--hand right]` | Swings from racket-hand speed (one per swing); angles at backswing / contact / finish; ready posture | `strokes.json` |
| 5 | `stroke_frames.py <run>` | One 4-frame native-resolution sheet per stroke + measurements | `frames/`, `judge_input.json` |
| 6 | `judge_sheets.py build` / `sheet <files> --view S` | Compact, view-filtered rule sheets from the rulebook | `../judge_sheets/rules.json` |
| 7 | AI: `prompts/classify.md` (fast tier) then `prompts/judge.md` (judging tier) | Classification, then judging per stroke family | run by the worker's `ai` step |

Models: `../models/yolo11m-pose.pt` (Ultralytics). Ultralytics auto-install and online checks are
switched off in every script (`YOLO_AUTOINSTALL=false`, `YOLO_OFFLINE=true`).

Speed: on a DirectML GPU with the ONNX models (`accel.py`), about 0.10 s per sampled frame for detection (about 5 min
per 12-minute match); on the CPU about 0.4 s.

## Ball, table and racket

> Run by the worker (app/worker.py `cmd_for`, app/vision.py) after `strokes` (table, ball, ball_features, racket) and
> after `frames` (rallies_auto, serves); they never block the analysis (a failure = job 'skipped'). The app only reads
> the JSON files below, so `ball.py` can be swapped for another detector with `TT_BALL_CMD` (same output schema).
> `ball.py --detector model --model <onnx>` keeps the tracking but takes its candidates from the trained ball detector
> (`ball_model.py`; trained by `../ballmodel`, switched on on the Ball tracking model page).
> The opponent uses the player scripts with `--suffix _opp` (`select_player.py follow`, `dense.py`, `strokes.py`,
> `classify_code.py`) -> `player_opp.jsonl`, `dense_opp.jsonl`, `strokes_opp.json`, `classes_opp.json`.
> `classify_code.py` decides push vs drive from `racket.json` + `ball_features.json` when both are >= 0.5 confidence.
>
> These scripts only read the video and the run folder and write the JSON files below. They
> need `detect_meta.json`; everything else is optional (missing inputs give nulls / "unknown"). Order:
> `table.py` -> `ball.py` -> `ball_features.py` -> `racket.py` -> `rallies_auto.py` -> `serves.py`.
> Shared helpers: `cvcommon.py`. The ball colour can be forced with `ball.py --ball orange|white` (auto works but is
> a close call on short clips). Test: `tests/test_ball.py` (synthetic clip).

| Script | Output | Does |
|---|---|---|
| `table.py <run> [--start s --end s] [--every 3] [--color auto\|blue\|green\|black]` | `table.json` | table top polygon per camera set-up (median mask), net line, table edge near the player, cm scale |
| `ball.py <run> [--start --end] [--fps 60] [--ball auto\|orange\|white] [--windows all\|strokes] [--debug]` | `ball.jsonl`, `ball_tracks.json` | ball per frame, flights, bounces / hits |
| `ball_features.py <run> [--player-height-cm N]` | `ball_features.json` | per stroke: contact, contact height, ball in/out, net clearance, landing |
| `racket.py <run>` | `racket.json` | per stroke: racket blob at contact, orientation, path under / through / over |
| `rallies_auto.py <run> [--hand right]` | `rallies_auto.json` | points from both players' AI-confirmed strokes (`points.py`; version 2), hits, server, likely outcome; ball-only rallies when there are no strokes |
| `serves.py <run> [--hand] [--player-height-cm]` | `serves.json` | one serve per point: server (or none when unsure) with probability and reasons, toss (one ball track from the free hand; cm only from the table or the player's height), receive |

All coordinates are upright original-video pixels (like `dense.jsonl`), times in seconds. Every measured value has
a `conf` (0-1) and is `null` / `"unknown"` when it can't be measured.

**table.json** `{"W","H","video","sampled","window":[t0,t1],"main": index,"shots":[shot]}`; a shot = one camera set-up:
`{"t0","t1","color","polygon":[[x,y]..4-6],"on_border":[bool],"corners_visible","net":{"line":[[x,y],[x,y]],
"from":"image"|"geometry","thick_px","cover"}|null,"near_edge":{"line","kind":"end"|"side"|null,"full"}|null,
"centre_line":bool,"view":"end"|"side"|null,"px_per_cm"|null,"scale_from","homography":3x3 (table cm -> image; x along
the length from the player's end, y across)|null,"frames","stability","conf","player_hip","player_h_px"}`.
Use `cvcommon.table_at(table, t)` to get the shot for a time. `net.from = "geometry"`: the net mesh wasn't seen, the
line is where the diagonals of the four corners cross, parallel to the end lines (the net base on the table).

**ball.jsonl** one row per searched frame: `{"t","x","y","r","conf"}` (`x,y,r` null = no ball). The first/last two
frames of each window are not searched.
**ball_tracks.json** `{"fps","windows","mode","colour","colour_quality","frames","frames_with_ball","candidates",
"secs","tracks":[{"id","t0","t1","n","pieces","colour","score","speed_px_s","points":[[t,x,y,r]],
"events":[{"t","x","y","kind":"bounce"|"hit"|"turn","v_in":[vx,vy],"v_out":[vx,vy],"on_table","near_person"}],
"bounces":[event]}]}` (velocities in px/s, image y down).

**ball_features.json** `{"hand","strokes":[{"t","contact":{"t","x","y","wrist_dist_bh","how","conf"}|null,
"contact_height":{"cm_above_table","share_of_height","method","conf","player_height_cm_est"?},
"incoming"|"outgoing":{"dir_deg" (0 right, 90 up),"speed_px_s","speed_m_s" (picture plane: lower bound),"n","conf",
"vertical":"rising"|"level"|"dropping" (outgoing only)}|null,"net_clearance":{"cm","t","conf","note"}|null,
"landing":{"opponent_half":"yes"|"no"|"unknown","bounce":{"t","x","y","table_cm"}|null,"conf"},
"scale":{"px_per_cm","from","conf"}|null}]}`.

**racket.json** `{"hand","strokes":[{"t","contact_t","racket":{"x","y","colour":"red"|"dark","box":[x0,y0,x1,y1],
"ellipse":{"angle_deg","major_px","minor_px"},"frames_found"}|null,"path":"under"|"through"|"over"|"unknown","conf",
"evidence":{"racket_speed_bh_s","racket_rise" (-1..1, + = up),"racket_motion_from","racket_below_ball_bh",
"ball_out_vertical","ball_out_speed_m_s","face_angle_deg","face_open_ratio"}}]}`.

**rallies_auto.json** and **serves.json** hold points built from both players' strokes, with a server per point, its
probability and the reasons. The field lists are in the docstrings of `points.py`, `rallies_auto.py` and `serves.py`.
