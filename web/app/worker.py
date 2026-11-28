"""Background worker: runs pipeline steps for queued jobs, one at a time, in order per match.

python -m app.worker            (from web/; Ctrl+C to stop; restart-safe: steps resume)

Reliability rules:
- one worker per machine (lock file data/worker.lock); jobs are claimed atomically, so even a second worker
  sharing the database can never run the same job twice;
- a step that fails, crashes or goes silent for too long is marked failed with its log; the steps queued behind
  it become 'blocked' until the owner presses Retry (POST /matches/{id}/retry), which re-queues them;
- an exception in one job never stops the worker loop;
- the extra ball / table / racket / opponent steps (app/vision.OPTIONAL) and quiet re-runs never block anything: if
  they fail they are marked 'skipped' (log kept) and the steps behind them carry on; they don't change the match
  status of a finished match.
"""
import json, os, socket, sqlite3, subprocess, sys, threading, time, traceback
from pathlib import Path

from . import config, db

PY = sys.executable
TRACKER = os.environ.get("TT_TRACKER", "bytetrack.yaml")
WORKER_ID = f"{socket.gethostname()}:{os.getpid()}"
HEARTBEAT_S = 30                                                   # running jobs refresh jobs.updated this often
STALE_S = float(os.environ.get("TT_JOB_STALE_MIN", "15")) * 60     # no heartbeat this long = its worker is dead
SILENCE_S = float(os.environ.get("TT_STEP_SILENCE_MIN", "120")) * 60   # a step with no output this long is stopped
AI_STEPS = ("classify", "judge", "report")                         # model choices the ai + report steps need
# stroke finding (strokes and strokes_ball, which re-runs strokes.py: both must use the same options). --rally-speed /
# --rally-window: slower swings count within 6 s of a fast stroke (pushes, blocks, the far player). Candidate recall in
# followed time on the Nov 2026 labels: 0.80 at 0.9/3 s, 0.86 at 0.7/6 s, for 35% more candidates for the AI check
# (about +20% AI tokens per match); 0.8/6 s gave 0.85 for +20%. With the new following (more pose frames) 0.7/6 s gave
# 0.856 before the AI check and 0.840 after it. 0.6/6 s gave more candidates (0.875) but 0.80 after the AI check: the
# extra slow candidates sit next to real strokes and the AI rejected the real one as a follow-through (14 vs 6)
STROKE_OPTS = ["--min-speed", "1.5", "--rally-speed", "0.7", "--rally-window", "6"]


def _ball_cmd(m, prof, run, video, colour, hand):
    """The ball step. TT_BALL_CMD swaps in another ball detector (e.g. a trained model) that writes ball.jsonl and
    ball_tracks.json in the same schema (pipeline/README.md); placeholders {python} {pipeline} {run} {video}
    {colour} {hand}. Default: the classical pipeline/ball.py, only around the strokes on videos over 2 minutes."""
    custom = os.environ.get("TT_BALL_CMD", "").strip()
    if custom:
        import shlex
        vals = {"python": PY, "pipeline": str(config.PIPELINE), "run": run, "video": video, "colour": colour, "hand": hand}
        return [x.strip('"').format(**vals) for x in shlex.split(custom, posix=False)]
    try:
        dur = float(json.loads((Path(run) / "detect_meta.json").read_text()).get("duration") or 0)
    except (OSError, ValueError):
        dur = 0
    model = active_ball_model()
    # long videos: the classical detector only around the strokes; the trained model scans the whole video sparsely
    # for play and then searches every frame of it (Nov 2026 test: around the strokes alone covered 11-66% of each
    # video, nothing during the opponent's serves or in games where the player wasn't followed)
    long_ = dur > 120 or not dur
    cmd = [PY, str(config.PIPELINE / "ball.py"), run, "--windows", ("rally" if model else "strokes") if long_ else "all",
           "--ball", colour, "--hand", hand]
    # the trained model: 30 frames a second is plenty for the ball's path and hits, and halves the time
    # --scan-fps 2: the whole-video scan for play at 2 a second keeps the labelled strokes and serves covered and cuts
    # the run (at 4 a second the ball step took 3.5x as long as before, over the plan's 2x budget; Nov 2026)
    return cmd + (["--detector", "model", "--model", model, "--fps", "30"] + (["--scan-fps", "2"] if long_ else [])
                  if model else [])


def active_ball_model():
    """The trained ball detector switched on on the Ball tracking model page (data/ballmodel/active.json), if its
    file is still there; None = the classical detector."""
    try:
        a = json.loads((config.DATA / "ballmodel" / "active.json").read_text())
    except (OSError, ValueError):
        return None
    m = a.get("model")
    return m if a.get("on") and m and Path(m).exists() else None


def cmd_for(step, m, prof):
    run, video = m["run_dir"], m["video_path"]
    P = lambda s: str(config.PIPELINE / s)
    hand = prof.get("handedness") or "right"
    if step == "table":
        cmd = [PY, P("table.py"), run]
        me, opp = json.loads(m.get("player_tracks") or "[]"), json.loads(m.get("opp_tracks") or "[]")
        if me and opp:
            # after the confirm screen: the playing table is the one between the player and the opponent
            cmd += ["--me", ",".join(map(str, me)), "--opp", ",".join(map(str, opp))]
        return cmd
    if step == "ball":
        colour = m.get("ball_colour") if m.get("ball_colour") in ("orange", "white") else "auto"
        return _ball_cmd(m, prof, run, video, colour, hand)
    if step == "strokes_ball":
        # the same options as the strokes step: strokes_ball re-runs strokes.py with the ball's contact times
        return [PY, P("strokes_ball.py"), run, "--hand", hand] + STROKE_OPTS
    if step == "ball_features":
        cmd = [PY, P("ball_features.py"), run, "--hand", hand]
        return cmd + (["--player-height-cm", str(int(prof["height_cm"]))] if prof.get("height_cm") else [])
    if step == "racket":
        return [PY, P("racket.py"), run, "--hand", hand]
    if step == "rallies_auto":
        return [PY, P("rallies_auto.py"), run, "--hand", hand]
    if step == "serves":
        cmd = [PY, P("serves.py"), run, "--hand", hand]
        return cmd + (["--player-height-cm", str(int(prof["height_cm"]))] if prof.get("height_cm") else [])
    if step.startswith("opp_"):                       # the opponent: same scripts, separate *_opp files
        from .vision import opp_hand
        opp = ",".join(map(str, json.loads(m.get("opp_tracks") or "[]")))
        if not opp:
            raise ValueError("no opponent marked")
        if step == "opp_follow":
            mine = ",".join(map(str, json.loads(m["player_tracks"] or "[]")))
            cmd = [PY, P("select_player.py"), "follow", run, "--tracks", opp, "--min-sim", "1.01", "--suffix", "_opp",
                   "--exclude", mine, "--court", "--other", mine]
            # the same identity check as for the player: stretches of an opponent track that look like someone
            # else are dropped (Nov 2026 test: a seated spectator's 70 frames became "opponent strokes")
            if (config.ROOT / "models" / "osnet_ain_x1_0_msmt17.onnx").exists():
                cmd += ["--reid"]
            return cmd
        if step == "opp_dense":
            return [PY, P("dense.py"), run, "--suffix", "_opp"]
        if step == "opp_strokes":
            return [PY, P("strokes.py"), run, "--min-speed", "1.5", "--hand", opp_hand(m), "--suffix", "_opp"]
        if step == "opp_classify":
            return [PY, P("classify_code.py"), run, "--suffix", "_opp"]
        if step == "opp_check":
            return [PY, P("opp_check.py"), run, "--hand", opp_hand(m)]
        if step == "opp_tosses":
            return [PY, P("tosses.py"), run, "--who", "opponent", "--hand", opp_hand(m)]
    if step == "probe":
        return ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height,r_frame_rate:format=duration",
                "-of", "json", "-protocol_whitelist", "file,pipe", "-i", video]
    if step == "detect":
        return [PY, P("detect.py"), video, run, "--tracker", TRACKER]
    if step == "purity":
        return [PY, P("purity.py"), run]
    if step == "gallery":
        return [PY, P("select_player.py"), "gallery", run, "--top", "18"]
    if step == "similar":
        cmd = [PY, P("select_player.py"), "similar", run, "--tracks", ",".join(map(str, json.loads(m["player_tracks"])))]
        ex = json.loads(m["excluded_tracks"] or "[]")
        return cmd + (["--exclude", ",".join(map(str, ex))] if ex else [])
    if step == "follow":
        cmd = [PY, P("select_player.py"), "follow", run, "--tracks", ",".join(map(str, json.loads(m["player_tracks"]))),
               "--min-sim", "1.01"]
        ex = json.loads(m["excluded_tracks"] or "[]")
        if not ex:
            return cmd
        cmd += ["--exclude", ",".join(map(str, ex))]
        # OSNet appearance check per 2 s of each confirmed track: drops stretches where the tracker swapped to a
        # rejected person (dry run: ~10% wrong-person frames without it, 0 of 60 sampled with it)
        if (config.ROOT / "models" / "osnet_ain_x1_0_msmt17.onnx").exists():
            cmd += ["--reid"]
        opp = json.loads(m.get("opp_tracks") or "[]")
        if opp:
            # the two players at this table: add the player's pieces at the same table that the picks missed
            # (median coverage 49% -> 69% on the Nov 2026 test, ~98% of the added pieces right; needs the opponent)
            cmd += ["--court", "--other", ",".join(map(str, opp))]
        return cmd
    if step == "quality":
        return [PY, P("quality.py"), run, "--hand", prof.get("handedness") or "right"]
    if step == "dense":
        return [PY, P("dense.py"), run]
    if step == "strokes":
        # STROKE_OPTS --rally-speed: slower swings count inside a rally (pushes, blocks, the far player): recall 0.68 -> 0.75 on the
        # Nov 2026 labels; the AI check rejects the extra candidates that aren't strokes
        return [PY, P("strokes.py"), run, "--hand", prof.get("handedness") or "right"] + STROKE_OPTS
    if step == "classify":
        return [PY, P("classify_code.py"), run]
    if step == "tosses":
        # serves seen in the video: the ball held in the free hand / tossed just before a stroke (serve labels, server)
        return [PY, P("tosses.py"), run, "--who", "player", "--hand", hand]
    if step == "contact":
        # the moment the ball meets the racket (the stroke's own time is 0-3 frames early): stroke sheets + viewer
        return [PY, P("contact.py"), run, "--hand", hand]
    if step == "frames":
        return [PY, P("stroke_frames.py"), run]
    if step == "summary":
        return [PY, P("summary.py"), run]
    if step == "ai":
        return [PY, "-m", "app.analyze", str(m["id"])]
    if step == "report":
        return [PY, "-m", "app.report", str(m["id"])]
    raise ValueError(step)


def ai_ready(user_id):
    """True when the user has an AI connection with a model chosen for every step the analysis uses."""
    c = db.one("SELECT models FROM ai_connections WHERE user_id = ?", user_id)
    if not c:
        return False
    try:
        models = json.loads(c["models"] or "{}")
    except ValueError:
        return False
    return isinstance(models, dict) and all(models.get(s) for s in AI_STEPS)


def _track_sigs(run):
    import numpy as np
    by = {}
    with open(Path(run) / "detections.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            by.setdefault(r["tid"], []).append(r["sig"])
    return {t: np.mean(v, 0) for t, v in by.items() if t >= 0}


def save_appearance(m):
    """After a confirmed selection, remember the player's clothing signature for the next match."""
    import numpy as np
    sigs = _track_sigs(m["run_dir"])
    mine = [sigs[t] for t in json.loads(m["player_tracks"]) if t in sigs]
    if mine:
        v = np.mean(mine, 0)
        from .players import for_match       # remembered for the match's player (a child looks different)
        db.run("UPDATE players SET appearance = ? WHERE id = ?", json.dumps((v / np.linalg.norm(v)).round(4).tolist()),
               for_match(m)["id"])


def suggest_from_profile(m, prof):
    """Pre-tick gallery pictures that look like the saved profile (the user still confirms)."""
    import numpy as np
    if not prof or not prof.get("appearance"):
        return
    ref = np.array(json.loads(prof["appearance"]))
    gpath = Path(m["run_dir"]) / "gallery.json"
    gal = json.loads(gpath.read_text())
    sigs = _track_sigs(m["run_dir"])
    for g in gal:
        s = sigs.get(g["tid"])
        g["looks_like_you"] = bool(s is not None and s.shape == ref.shape and
                                   float(s @ ref / (np.linalg.norm(s) + 1e-9)) >= 0.95)
    tmp = gpath.with_suffix(".tmp")
    tmp.write_text(json.dumps(gal, indent=1))
    os.replace(tmp, gpath)


# ---------------------------------------------------------------- claiming jobs
# a queued job may start once every earlier job of its match is done (a failed one blocks it until retried)
_RUNNABLE = """SELECT j.id FROM jobs j WHERE j.status = 'queued' AND NOT EXISTS (
                 SELECT 1 FROM jobs e WHERE e.match_id = j.match_id AND e.id < j.id AND e.status NOT IN ('done', 'skipped'))
               ORDER BY j.id LIMIT 1"""


def claim_job(worker_id=None):
    """Atomically take the next runnable job: it is marked running (with our worker id) in the same write
    transaction that found it, so two workers can never get the same job. Returns the job row or None."""
    with db.conn() as c:
        c.isolation_level = None                     # explicit transaction control
        c.execute("BEGIN IMMEDIATE")                 # take the write lock before reading
        try:
            row = c.execute(_RUNNABLE).fetchone()
            j = None
            if row:
                cur = c.execute("UPDATE jobs SET status = 'running', worker = ?, updated = ? "
                                "WHERE id = ? AND status = 'queued'", (worker_id or WORKER_ID, db.now(), row["id"]))
                if cur.rowcount == 1:
                    j = dict(c.execute("SELECT * FROM jobs WHERE id = ?", (row["id"],)).fetchone())
            c.execute("COMMIT")
            return j
        except BaseException:
            c.execute("ROLLBACK")
            raise


def next_job(worker_id=None):
    """The next job to run, already claimed (status 'running'), or None."""
    return claim_job(worker_id)


def requeue_orphans(startup=False):
    """Put back 'running' jobs whose worker is gone. At startup (we hold this machine's worker lock) every job of a
    worker on this host is orphaned; otherwise only jobs whose heartbeat is older than STALE_S."""
    host = socket.gethostname()
    stale = db.now() - STALE_S
    with db.conn() as c:
        n = c.execute("""UPDATE jobs SET status = 'queued', worker = NULL WHERE status = 'running' AND
                         (updated < ? OR (? AND (worker IS NULL OR worker LIKE ?)))""",
                      (stale, 1 if startup else 0, host + ":%")).rowcount
        # jobs queued behind a failed step (from before 'blocked' existed) must not look busy forever
        c.execute("""UPDATE jobs SET status = 'blocked' WHERE status = 'queued' AND EXISTS (
                       SELECT 1 FROM jobs e WHERE e.match_id = jobs.match_id AND e.id < jobs.id AND e.status = 'failed')""")
    return n


# ---------------------------------------------------------------- running a job
def _kill_tree(p):
    if os.name == "nt":       # the step's own children (ffmpeg) go too
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
    if p.poll() is None:
        p.kill()


def fail(j, log, match_id=None):
    """Mark the job failed (keeping its log), the match 'failed: <step>', and block the steps queued behind it.
    An extra step (ball, table, racket, opponent) or a quiet re-run is 'skipped' instead: nothing else is affected."""
    mid = match_id or j["match_id"]
    if _optional(j):
        db.run("UPDATE jobs SET status = 'skipped', log = ?, updated = ? WHERE id = ?", log[-20000:], db.now(), j["id"])
        return
    with db.conn() as c:
        c.execute("UPDATE jobs SET status = 'failed', log = ?, updated = ? WHERE id = ?", (log[-20000:], db.now(), j["id"]))
        c.execute("UPDATE matches SET status = ? WHERE id = ?", (f"failed: {j['step']}", mid))
        c.execute("UPDATE jobs SET status = 'blocked', updated = ? WHERE match_id = ? AND id > ? AND status = 'queued'",
                  (db.now(), mid, j["id"]))
    from . import notify
    notify.step_failed(mid, j["step"])           # bell / email (never raises)


def _optional(j):
    from .vision import OPTIONAL
    return j["step"] in OPTIONAL or bool(j.get("quiet"))


def _succeed(j, m, prof, out):
    step = j["step"]
    # conveniences: if they go wrong the step still counts as done
    try:
        if step == "gallery":
            suggest_from_profile(m, prof)
        elif step == "follow" and not m["dry_run"]:
            save_appearance(m)       # dry runs leave nothing behind in the profile
    except Exception as e:
        out += f"\n(note: {'look-alike suggestions' if step == 'gallery' else 'saving your appearance'} skipped: {e})"
    status, then = {"gallery": ("awaiting_selection", None), "similar": ("awaiting_confirm", None),
                    "summary": ("measured", "ai"), "ai": ("analysed", "report"),
                    "report": ("reported", None)}.get(step, (None, None))
    if j.get("quiet"):
        status, then = None, None    # a re-run on a finished match (e.g. 'Run ball tracking'): status stays as it is
    if then == "ai" and not ai_ready(m["user_id"]):
        then = None                  # no AI (or no models chosen yet): stop at 'measured'; Analyse starts it later
    t = db.now()
    with db.conn() as c:             # done + the match's next state in one transaction
        c.execute("UPDATE jobs SET status = 'done', log = ?, updated = ? WHERE id = ?", (out[-20000:], t, j["id"]))
        if step == "probe":
            c.execute("UPDATE matches SET meta = ? WHERE id = ?", (out, m["id"]))
        if status:
            c.execute("UPDATE matches SET status = ? WHERE id = ?", (status, m["id"]))
        if then:
            c.execute("INSERT INTO jobs (match_id, step, created, updated) VALUES (?, ?, ?, ?)", (m["id"], then, t, t))
    if status:
        from . import notify
        notify.match_state(m, status)            # report ready / the player has to pick themselves out (never raises)


def _run(j):
    m = db.one("SELECT * FROM matches WHERE id = ?", j["match_id"])
    if m is None:                    # the match was deleted meanwhile
        db.run("UPDATE jobs SET status = 'failed', log = 'match deleted', updated = ? WHERE id = ?", db.now(), j["id"])
        return
    from .players import for_match
    prof = for_match(m)              # the match's player: handedness for quality/strokes, appearance for the gallery
    if j["step"] == "ai":
        from . import budget
        if budget.hold(j, m):        # over the monthly AI limit: waits for the player's choice, no tokens used
            return
    db.run("UPDATE jobs SET status = 'running', worker = ?, updated = ? WHERE id = ?", WORKER_ID, db.now(), j["id"])
    if not _optional(j) or (m["status"] or "").startswith("running") or m["status"] == "processing":
        db.run("UPDATE matches SET status = ? WHERE id = ?", f"running: {j['step']}", m["id"])
    cmd = cmd_for(j["step"], m, prof)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    cwd = config.ROOT if j["step"] in ("ai", "report") else config.PIPELINE
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace", env=env)
    state = {"last": time.time(), "silent": False}
    stop = threading.Event()

    def heartbeat():                 # proves this job's worker is alive; stops a step that has gone silent
        while not stop.wait(HEARTBEAT_S):
            try:
                db.run("UPDATE jobs SET updated = ? WHERE id = ?", db.now(), j["id"])
            except sqlite3.Error:
                pass
            if time.time() - state["last"] > SILENCE_S:
                state["silent"] = True
                _kill_tree(p)
                return
    hb = threading.Thread(target=heartbeat, daemon=True)
    hb.start()
    log = []
    try:
        for line in p.stdout:
            line = line.rstrip()
            log.append(line)
            state["last"] = time.time()
            try:
                db.run("UPDATE jobs SET progress = ?, updated = ? WHERE id = ?", line[-200:], db.now(), j["id"])
            except sqlite3.Error:
                pass                 # progress is cosmetic; a busy database must not fail the step
        rc = p.wait()
    except BaseException:
        _kill_tree(p)
        raise
    finally:
        stop.set()
    if state["silent"]:
        log.append(f"stopped: no output for {SILENCE_S / 60:.0f} minutes")
    out = "\n".join(log)[-20000:]
    if rc == 0 and not state["silent"]:
        _succeed(j, m, prof, out)
    else:
        fail(j, out + (f"\n(exit code {rc})" if rc else ""), m["id"])


def run_job(j):
    """Run one claimed job. Never raises for a problem with the job itself: it is marked failed instead."""
    try:
        _run(j)
    except Exception:
        tb = traceback.format_exc()
        print(tb, flush=True)
        try:
            prev = (db.one("SELECT log FROM jobs WHERE id = ?", j["id"]) or {}).get("log") or ""
            fail(j, (prev + "\n" if prev else "") + "worker error:\n" + tb)
        except Exception:
            print(traceback.format_exc(), flush=True)


# ---------------------------------------------------------------- one worker per machine
_lock_file = None


def single_instance_lock(path=None):
    """Hold an exclusive lock on data/worker.lock for the life of the process. Returns the open file, or None if
    another worker on this machine already holds it."""
    path = Path(path or config.DATA / "worker.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def main():
    global _lock_file
    db.init()
    _lock_file = single_instance_lock()
    if _lock_file is None:
        print("another worker is already running on this computer; not starting a second one", flush=True)
        sys.exit(1)
    # jobs left 'running' by a crashed worker are restarted (every step is resumable)
    n = requeue_orphans(startup=True)
    print(f"worker started ({WORKER_ID})" + (f"; resuming {n} interrupted job(s)" if n else ""), flush=True)
    from . import housekeeping
    last_retention = last_orphans = 0
    while True:
        try:
            if time.time() - last_retention > 3600:
                last_retention = time.time()      # set first: a failing clean-up is retried in an hour, not at once
                try:
                    n = housekeeping.enforce_retention()
                    if n:
                        print(f"retention: deleted {n} uploaded video(s)", flush=True)
                except Exception:
                    print("retention failed:\n" + traceback.format_exc(), flush=True)
            if time.time() - last_orphans > 300:
                last_orphans = time.time()
                requeue_orphans()
                from . import budget
                budget.release_waiting()      # AI steps waiting on the monthly limit that fit now (e.g. a new month)
            j = next_job()
            if j:
                print(f"job {j['id']}: match {j['match_id']} {j['step']}", flush=True)
                run_job(j)
            else:
                time.sleep(2)
        except KeyboardInterrupt:
            raise
        except Exception:             # e.g. "database is locked": log it and keep going
            print("worker loop error:\n" + traceback.format_exc(), flush=True)
            time.sleep(5)


if __name__ == "__main__":
    main()
