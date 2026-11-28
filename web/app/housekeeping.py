"""Deleting matches and enforcing video retention. Only files under data/ are ever deleted; the player's own
original files elsewhere (e.g. the matches\\ folder) are never touched."""
import os, shutil, stat, time
from pathlib import Path

from . import config, db

MATCH_TABLES = ["jobs", "shares", "coach_feedback", "chats", "corrections", "rally_outcomes", "match_info",
                "snapshots", "viewer_notes", "coach_drills", "rally_auto_outcomes", "scouting_notes"]   # viewer_notes: voice files live in data/matches/<id>/notes/ (go with the match folder)


def _inside_data(path):
    try:
        Path(path).resolve().relative_to(config.DATA.resolve())
        return True
    except ValueError:
        return False


def _force(func, path, *exc):
    os.chmod(path, stat.S_IWRITE)      # uploaded videos are stored read-only
    func(path)


def delete_match(match_id):
    m = db.one("SELECT * FROM matches WHERE id = ?", match_id)
    if not m:
        return False
    db.run("DELETE FROM jobs WHERE match_id = ? AND status = 'queued'", match_id)   # nothing new may start
    if db.one("SELECT 1 AS x FROM jobs WHERE match_id = ? AND status = 'running'", match_id):
        raise RuntimeError("a step is still running; try again when it has finished")
    # AI usage stays in the account's totals but no longer points at this match number (a new match could reuse it)
    db.run("UPDATE ai_usage SET match_id = NULL WHERE match_id = ?", match_id)
    mdir = config.DATA / "matches" / str(match_id)
    if mdir.exists() and _inside_data(mdir):
        shutil.rmtree(mdir, onexc=_force)
    db.run("UPDATE plan_items SET match_id = NULL WHERE match_id = ?", match_id)   # keep the player's training plan
    for t in MATCH_TABLES:
        db.run(f"DELETE FROM {t} WHERE match_id = ?", match_id)
    db.run("DELETE FROM matches WHERE id = ?", match_id)
    return True


def delete_video(m):
    """Remove the uploaded video and the pictures of everyone else (gallery, look-alike grid, all-people detections).
    The report, the player's measurements and the clips already cut stay."""
    p = Path(m["video_path"])
    if p.exists() and _inside_data(p):
        os.chmod(p, stat.S_IWRITE)
        p.unlink()
    run = Path(m["run_dir"]) if m["run_dir"] else None
    if run and _inside_data(run):
        for name in ("gallery.jpg", "cand.jpg", "detections.jsonl"):
            (run / name).unlink(missing_ok=True)
    db.run("UPDATE matches SET video_deleted = 1 WHERE id = ?", m["id"])


def enforce_retention(now=None):
    """Delete uploaded videos older than each player's keep_days (only for finished matches)."""
    now = now or time.time()
    # abandoned uploads (never completed) are removed after 2 days
    for up in db.all_("SELECT * FROM uploads WHERE done = 0 AND created < ?", now - 2 * 86400):
        if _inside_data(up["path"]):
            Path(up["path"]).unlink(missing_ok=True)
        db.run("DELETE FROM uploads WHERE id = ?", up["id"])
    rows = db.all_("""SELECT m.*, p.keep_days FROM matches m JOIN profiles p ON p.user_id = m.user_id
                      WHERE p.keep_days IS NOT NULL AND m.video_deleted = 0""")   # any status once old enough
    n = 0
    for m in rows:
        if now - m["created"] > m["keep_days"] * 86400 and \
                not db.one("SELECT 1 AS x FROM jobs WHERE match_id = ? AND status IN ('queued', 'running')", m["id"]):
            delete_video(m)
            n += 1
    return n
