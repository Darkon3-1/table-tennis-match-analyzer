# Table Tennis Match Analyzer

A self-hosted web app that analyses table tennis match videos. Upload a match, pick out the player, and the app
follows them through the video. It measures every stroke with local computer vision and has an AI model check the
strokes against a coaching rulebook. You get a report with clips, top issues, strengths and a practice plan. A player
can share a report with a coach, track progress across matches, and plan practice.

All video and analysis data stays on the computer running the app. Only cropped frame sheets and numbers are sent to
the AI provider, and only for the AI step.

---

## Contents

- [Requirements](#requirements)
- [Install](#install)
- [Run](#run)
- [Configuration](#configuration)
- [How an analysis works](#how-an-analysis-works)
- [Pages](#pages)
- [Custom training](#custom-training)
- [The rulebook](#the-rulebook)
- [Tests](#tests)
- [Project layout](#project-layout)
- [Data and privacy](#data-and-privacy)
- [Known limitations](#known-limitations)

---

## Requirements

| | |
|---|---|
| OS | Windows 10/11, the primary target. The pipeline also runs on Linux/macOS on the CPU. |
| Python | 3.13 |
| Tools on `PATH` | `ffmpeg` and `ffprobe` |
| GPU | Optional. On Windows, any DirectX 12 card through ONNX Runtime DirectML. Without one, everything runs on the CPU, more slowly. |
| AI | A ChatGPT plan (sign in from the app) or an OpenAI API key. Without one, the app runs every local step and shows the measurements, but there is no AI check or written report. |
| Disk | The uploaded videos plus about 1-3 GB of analysis files per hour of video |

## Install

```
git clone https://github.com/Darkon3-1/table-tennis-match-analyzer.git
cd table-tennis-match-analyzer/web
pip install -r requirements.txt
```

**Models.** These go in `web/models/` and are not part of the repository.

| File | Needed for | Where it comes from |
|---|---|---|
| `yolo11m-pose.pt` | person detection and pose (required) | [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) pose weights |
| `yolo11m-pose-1280.onnx`, `yolo11m-pose-480.onnx` | the same models on the GPU (recommended) | export the `.pt` file, see below |
| `osnet_ain_x1_0_msmt17.onnx` | telling look-alike people apart (optional, recommended) | OSNet-AIN x1.0 (MSMT17) in ONNX format; the original weights are at [kaiyangzhou/osnet](https://huggingface.co/kaiyangzhou/osnet) |

Export the GPU models:

```
cd web/models
yolo export model=yolo11m-pose.pt format=onnx imgsz=1280   # then rename to yolo11m-pose-1280.onnx
yolo export model=yolo11m-pose.pt format=onnx imgsz=480    # then rename to yolo11m-pose-480.onnx
```

Without the ONNX files the `.pt` model runs through PyTorch. Without OSNet, people are told apart by clothing colour
only.

## Run

From `web/`:

```
pythonw run_app.py
```

This starts the web server and the background worker, restarts either one if it stops, and writes logs to
`web/logs/`. To start it at every Windows login, use **People → This computer → Start automatically when I log in**.

The manual alternative is two terminals, both from `web/`:

```
python -m uvicorn app.main:app --host 127.0.0.1 --port 8765
python -m app.worker
```

Then:

1. Open http://127.0.0.1:8765 and choose **Continue as admin (this computer only)**.
2. Connect the AI at http://127.0.0.1:8765/settings/ai. Either **Connect ChatGPT** (from this computer only) or paste
   an OpenAI API key. Then pick a model for each step: classify, judge, report and chat.
3. Read the camera guide at `/camera`, then upload a match on the home page.

[web/SETUP.md](web/SETUP.md) covers the rest:
- reaching the app from a phone or a coach's device (Tailscale);
- Google sign-in for other people;
- the monthly AI usage limit;
- email notifications.

## Configuration

Settings go in `web/.env`. Never commit this file.

| Setting | Default | What it does |
|---|---|---|
| `TT_SESSION_SECRET` | (created by `run_app.py`) | Signs sign-in cookies. At least 32 characters. |
| `TT_PORT` | `8765` | Web server port |
| `TT_BASE_URL` | `http://127.0.0.1:8765` | The address people use (for example a Tailscale `https://…ts.net` address) |
| `TT_ALLOWED_HOSTS`, `TT_ALLOWED_ORIGINS` | the base URL, `127.0.0.1`, `localhost` | Extra host names and form-post origins to accept |
| `TT_DEV_LOGIN` | on until Google sign-in is set up | `1` / `0`: the "Continue as admin" login, which only works from this computer |
| `TT_GOOGLE_CLIENT_ID`, `TT_GOOGLE_CLIENT_SECRET` | | Google sign-in for invited people |
| `TT_ADMIN_EMAIL` | | The Google account that is admin |
| `TT_TAILSCALE_ADMIN_LOGINS` | | Tailscale logins that may sign in as admin through `tailscale serve` |
| `TT_KEY_FILE` | `%USERPROFILE%\.match_analyzer\secret.key` | Key that encrypts stored API keys and ChatGPT sign-ins |
| `TT_DATA` | `web/data` | Where the database, videos and analysis files are kept |
| `TT_MAX_UPLOAD_GB` | `8` | Largest upload |
| `TT_SMTP_HOST`, `TT_SMTP_PORT`, `TT_SMTP_USER`, `TT_SMTP_PASSWORD`, `TT_SMTP_FROM`, `TT_SMTP_TLS` | | Optional email notifications |
| `TT_TRACKER` | `bytetrack.yaml` | Person tracker used by the detection step |
| `TT_BALL_CMD` | | Replace the ball-detection step with your own command (same output files) |
| `TT_JOB_STALE_MIN` | `15` | A job whose worker has stopped reporting this long is retried |
| `TT_STEP_SILENCE_MIN` | `120` | A step with no output this long is stopped |
| `TT_SUP_INTERVAL` | `15` | Seconds between the supervisor's health checks |

## How an analysis works

Each step is a job that the worker runs in order. Every step writes its files to `web/data/matches/<id>/run/`, and an
interrupted step resumes.

1. **Upload.** Resumable, in chunks. The original video is stored read-only.
2. **People.** People are detected and tracked (YOLO pose). Tracks are split where they jump between people, and
   pictures of each person are shown so the player can pick themselves (and optionally the opponent).
3. **Follow.** The chosen player is followed through the whole match, with an appearance check against the people
   marked as someone else.
4. **Measure.** All on this computer, no AI:
   - footage quality;
   - dense pose on the player;
   - stroke detection from racket-hand speed, with angles at backswing, contact and finish;
   - the table outline;
   - ball tracking (classical, or the trained ball model);
   - the contact moment and racket path;
   - ball tosses;
   - rallies, serves and receives;
   - the same steps for the opponent.
5. **Classify.** A code classifier gives each stroke a side (forehand/backhand) and a type. Unsure strokes are
   flagged.
6. **AI check.** The AI model sees a frame sheet of each candidate stroke, decides whether it is a stroke at all and
   which one, then judges a sample of each stroke type against the rulebook.
7. **Report.** Code counts the findings and applies guard rails:
   - a pattern needs repeated evidence;
   - the confidence can never be raised;
   - sources come from the rulebook, not the model.

   One text-only AI call then writes the report.

Steps 1 to 5 use no AI tokens. The app estimates the AI cost of each match before running it, and the AI page can set
a monthly limit.

## Pages

**Player**

| Page | Address | What it does |
|---|---|---|
| Home | `/` | Upload a match (with who is playing and the ball colour); list of matches and their status |
| Match | `/matches/<id>` | Progress of each step, picking the player and opponent, footage quality, score entry, re-runs, delete |
| Report | `/matches/<id>/report` | Top issues with clips, strengths, serve and receive, opponent summary, practice plan, measured checks, limitations. Mark a finding wrong, chat about it, add it to the focus list. |
| Interactive report | `/matches/<id>/interactive` | A single offline HTML file of the report with the clips embedded |
| Print / PDF | `/matches/<id>/print` | Printable report with frame strips |
| Stroke viewer | `/matches/<id>/view` | Clip with pose overlay, frame stepping, ball and table overlay, drawing tools and notes |
| Watch any moment | `/matches/<id>/watch` | Any moment of the match, frame by frame |
| Strokes | `/matches/<id>/strokes` | Every detected stroke with measurements and a clip. Correct a stroke: not a stroke, not me, or the type. |
| Rallies | `/matches/<id>/rallies` | Rallies from the ball or from strokes, with suggested outcomes to confirm |
| Chat | `/matches/<id>/chat` | Conversation about one finding, with its rule and frames |
| Training session | `/matches/<id>/training` | Drill sessions: reps, consistency and improvement within the session |
| Progress | `/progress` | Focus list and the trend of each rule and measurement across matches |
| Plan | `/plan` | Practice plan sessions (and coach-assigned drills); `/plan.ics` exports them to a calendar |
| Compare | `/compare`, `/compare/strokes` | Two matches, or two strokes, side by side |
| Players | `/players` | Several players under one login, each with their own profile, progress and plan |
| Camera guide | `/camera` | Where to put the camera and what each position lets the app judge |
| AI settings | `/settings/ai` | Connect ChatGPT or an API key, models per step, usage and monthly limit |
| Notifications | `/notifications` | Report ready, step failed, match waiting, coach feedback; optional email |

**Coach**

| Page | Address | What it does |
|---|---|---|
| Shared with me | `/coach` | Matches players have shared with this coach |
| Coach review | `/coach/matches/<id>` | Confirm, reject or mark unsure each finding, with comments. Media can be blurred except for the player. |

**Admin**

| Page | Address | What it does |
|---|---|---|
| People | `/admin` | Invite people (player, coach or admin), revoke access, and see whether the app and worker are running |
| Ball tracking model | `/admin/ballmodel` | Check ball labels, train the ball detector on this computer, compare it with the classical tracker, switch it on |
| Review for training | `/admin/review` | Check what the analysis found, one short clip at a time, and confirm the players of training videos. See [Custom training](#custom-training). |

## Custom training

The app can learn from your own footage in two ways. All of it happens on your computer.

### 1. Ball detector (`web/ballmodel/`)

1. **Auto-label.**
   ```
   python ballmodel/autolabel.py data/ballmodel/club --videos-from club
   ```
   A general detector marks balls in short windows of your videos.
2. **Check.** On `/admin/ballmodel/review`, confirm, fix or remove the marks. Club frames can be kept apart as an
   evaluation set that is never trained on.
3. **Train.** Press **Train** on `/admin/ballmodel`, or run `python ballmodel/train.py data/ballmodel`. It trains a
   YOLO11s detector and exports it to ONNX. It uses the GPU when PyTorch can see one, otherwise the CPU.
4. **Evaluate.** `python ballmodel/evaluate.py data/ballmodel` compares the model with the classical tracker on the
   evaluation frames.
5. **Use.** Switch it on on `/admin/ballmodel`. New ball-tracking runs then use it.

### 2. Stroke, serve and toss labels (`web/eval/corpus.py` and `/admin/review`)

Training videos are videos that are not matches in the app: they have no history and no notifications, and they are
only read. They are analysed with the same steps, then checked by a person on the review page.

```
python eval/corpus.py add <folder>                    # register the videos
python eval/corpus.py prep [--lanes 1]                # people and table; a first guess at the two players
#   then on /admin/review: "Confirm the players" for each video (A / B / neither per picture)
python eval/corpus.py run [--lanes 1]                 # the full analysis
python eval/corpus.py ai [--limit N]                  # the AI stroke check (uses AI tokens)
python eval/corpus.py status                          # one line per video
python eval/corpus.py remove <id>                     # take a video out
```

**The review page** (`/admin/review`) shows each candidate moment as a short clip.
- **What's on screen:** the person's box, pose and the ball found, plus what the analysis proposes and why it might
  be wrong.
- **Approve or fix:** approve with one key, or correct it. The answer can be:
  - a rally stroke or a serve (with the toss height and spin);
  - a ball toss on its own, ball handling, a practice swing, or the same stroke again;
  - between points, someone else, or can't tell.

  You can also set whose moment it is, forehand or backhand, the stroke type, and the exact contact frame, or add a
  stroke the analysis missed.
- **The queue:** moments where the analysis disagrees with itself come first, plus a 20% random sample so the labels
  stay fair.
- **Export:** "Write the checked labels" saves them to `web/eval/labels/review_labels.json` for training and testing.

These labels are evaluation and training data only. They never change a match or its report, and they carry no
personal names.

### Measuring changes (`web/eval/`)

- **The frozen test set.** `eval/splits.json` lists the test matches and test training videos, which are never
  trained on.
- **Re-running steps.** `python eval/replay.py run --tag NAME --steps ...` re-runs steps on copies of the test
  matches.
- **Scoring.** `python eval/replay.py score --tag NAME` scores them against the labels. The scores cover:
  - stroke recall and precision;
  - forehand/backhand;
  - serves labelled and the server right;
  - non-strokes kept;
  - person tracking.

## The rulebook

`rulebook/` holds the technique rules the AI judges against, one file per stroke and per fundamental.
- Each rule gives the evidence to look for, the cause, the fix, when it is not a fault, the camera views that can
  judge it, and the confidence ceiling.
- The rules are paraphrased from public coaching videos, and `rulebook/sources.md` cites every source with timestamps.
- The app uses the judging sheets built from it (`web/judge_sheets/rules.json`).

## Tests

From `web/`:

```
python tests/run_all.py <scratch_dir>
```

- The tests use synthetic data in `<scratch_dir>`, never `web/data`.
- The AI is always faked, so the tests make no network calls.
- One end-to-end test on a real clip is optional. See the header of `tests/run_all.py`.

## Project layout

```
web/
  app/            FastAPI app: pages, worker, AI step, report, review page
  pipeline/       analysis steps (detection, tracking, pose, strokes, ball, table, serves, ...)
  eval/           scoring, test labels, test split, training-video tools
  ballmodel/      ball detector: auto-labelling, training, evaluation
  judge_sheets/   the rules in the form the AI judges with
  tests/          test suite
  run_app.py      supervisor: starts and restarts the server and worker
  SETUP.md        remote access, Google sign-in, AI, notifications
rulebook/         technique rules and their sources
```

## Data and privacy

- **What is stored where.** Everything the app stores is in `web/data/`: the database, uploaded videos (read-only)
  and analysis files. Back up that folder, together with the key file from `TT_KEY_FILE`.
- **What the AI sees.** Videos are never sent to the AI provider. The AI step sends cropped frame sheets and
  measurements, and the report call is text only.
- **Who can see what.** Access is by invitation, and players see only their own matches. Coaches see only what a
  player shares, and lose access when the sharing stops.
- **Keys.** API keys and ChatGPT sign-ins are stored encrypted.
- **Video retention.** Optional per player: uploaded videos are deleted after N days.
- **Deleting a match** removes its video copy and every file and row that belongs to it.

## Known limitations

**Accuracy.** Measured on 20 labelled test matches (league and club footage, `eval/`):

| Measure | Result |
|---|---|
| Stroke recall | 0.83 |
| Stroke precision | 0.62 (ball handling, walking and practice swings are often counted as strokes) |
| Forehand/backhand right | 62% |
| Serves labelled as serves | 62% |
| Server right | 71% |

The forehand/backhand figure comes from 52 labelled strokes (about ±13 points).

**Players and tracking**
- The player is picked by hand on each match. The picked player is followed correctly in 93-100% of sampled
  moments per test match.
- How much of the far-end player is followed depends on the camera angle: a median of 84%, but close to none in some
  end-on set-ups.
- Very crowded halls (more than about 10 people in view) are untested.

**Opponent.** The opponent's strokes come from the code only. The AI checks only the player, so the opponent's
forehand/backhand and stroke types are less reliable, and the report gives counts and patterns, not verdicts.

**Ball**
- The trained ball detector finds most balls in play: on the checked club frames, 79 of 87 against 28 for the
  classical tracker. Fast or blurred balls are missed.
- Bounces and racket paths are often "not detected".
- Height in cm needs the table for scale.
- Values with low confidence are never sent to the AI.

**Technique checks.** These use 2D pose. When the camera faces the player front-on, angles are foreshortened, and many
checks answer "not assessable".

**AI**
- An AI connection is needed for the stroke check and the written report.
- The stroke check uses about 330k input tokens per match: a median, with a range of 130k-720k.
- Only OpenAI is supported, through a ChatGPT plan or an API key. The ChatGPT sign-in works only from the computer
  running the app; other people use an API key.

**Scope**
- Remote access is through Tailscale only.
- One worker machine runs the analysis.
- There is no built-in backup: back up `web/data/` and the key file yourself.
- Coach share links don't expire; access ends when the player stops sharing.
- Reported findings are not double-checked by a second pass.
- OpenAI is the only AI provider.
