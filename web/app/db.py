"""SQLite storage. One file, created on first use."""
import json, sqlite3, time
from contextlib import contextmanager
from pathlib import Path

from . import config

DATA = config.DATA
DB_PATH = DATA / "app.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  id INTEGER PRIMARY KEY, email TEXT UNIQUE NOT NULL, name TEXT, role TEXT NOT NULL DEFAULT 'player',
  invited INTEGER NOT NULL DEFAULT 1, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS profiles (
  user_id INTEGER PRIMARY KEY REFERENCES users(id), handedness TEXT DEFAULT 'right', grip TEXT DEFAULT 'shakehand',
  fh_rubber TEXT, bh_rubber TEXT, level TEXT DEFAULT 'intermediate', appearance TEXT);
CREATE TABLE IF NOT EXISTS uploads (
  id TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id), filename TEXT NOT NULL,
  size INTEGER NOT NULL, received INTEGER NOT NULL DEFAULT 0, path TEXT NOT NULL, created REAL NOT NULL,
  done INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS matches (
  id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id), title TEXT NOT NULL,
  video_path TEXT NOT NULL, run_dir TEXT NOT NULL, meta TEXT, status TEXT NOT NULL DEFAULT 'queued',
  dry_run INTEGER NOT NULL DEFAULT 0, player_tracks TEXT, excluded_tracks TEXT, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS ai_connections (
  user_id INTEGER PRIMARY KEY REFERENCES users(id), kind TEXT NOT NULL, client_id TEXT, secret_enc TEXT,
  access_enc TEXT, expires REAL NOT NULL DEFAULT 0, scopes TEXT, models TEXT, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS chats (
  id INTEGER PRIMARY KEY, match_id INTEGER NOT NULL REFERENCES matches(id), user_id INTEGER NOT NULL REFERENCES users(id),
  rule TEXT NOT NULL, messages TEXT NOT NULL DEFAULT '[]', updated REAL NOT NULL, UNIQUE(match_id, user_id, rule));
CREATE TABLE IF NOT EXISTS shares (
  match_id INTEGER NOT NULL REFERENCES matches(id), coach_id INTEGER NOT NULL REFERENCES users(id),
  created REAL NOT NULL, PRIMARY KEY (match_id, coach_id));
CREATE TABLE IF NOT EXISTS coach_feedback (
  id INTEGER PRIMARY KEY, match_id INTEGER NOT NULL REFERENCES matches(id), coach_id INTEGER NOT NULL REFERENCES users(id),
  rule TEXT NOT NULL, verdict TEXT, comment TEXT, created REAL NOT NULL, UNIQUE(match_id, coach_id, rule));
CREATE TABLE IF NOT EXISTS focus_items (
  id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id), rule TEXT NOT NULL, note TEXT,
  status TEXT NOT NULL DEFAULT 'active', created REAL NOT NULL, closed REAL);
CREATE TABLE IF NOT EXISTS snapshots (
  match_id INTEGER PRIMARY KEY REFERENCES matches(id), user_id INTEGER NOT NULL REFERENCES users(id),
  created REAL NOT NULL, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS match_info (
  match_id INTEGER PRIMARY KEY REFERENCES matches(id), opponent TEXT, tags TEXT, games TEXT, notes TEXT);
CREATE TABLE IF NOT EXISTS rally_outcomes (
  match_id INTEGER NOT NULL REFERENCES matches(id), idx INTEGER NOT NULL, outcome TEXT NOT NULL,
  PRIMARY KEY (match_id, idx));
CREATE TABLE IF NOT EXISTS corrections (
  id INTEGER PRIMARY KEY, match_id INTEGER NOT NULL REFERENCES matches(id), user_id INTEGER NOT NULL REFERENCES users(id),
  t REAL, rule TEXT, kind TEXT NOT NULL, value TEXT, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS plan_items (
  id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id), match_id INTEGER, day TEXT NOT NULL,
  focus TEXT, drill TEXT NOT NULL, reps TEXT, good_rep TEXT, kind TEXT NOT NULL DEFAULT 'drill', done INTEGER NOT NULL DEFAULT 0,
  note TEXT, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS local_links (
  code TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id), expires REAL NOT NULL);
CREATE TABLE IF NOT EXISTS ai_usage (
  id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL, match_id INTEGER, step TEXT NOT NULL, model TEXT,
  input_tokens INTEGER NOT NULL DEFAULT 0, cached_tokens INTEGER NOT NULL DEFAULT 0, output_tokens INTEGER NOT NULL DEFAULT 0,
  reasoning_tokens INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL);
CREATE INDEX IF NOT EXISTS ai_usage_user ON ai_usage (user_id, created);
CREATE INDEX IF NOT EXISTS ai_usage_match ON ai_usage (match_id);
CREATE TABLE IF NOT EXISTS viewer_notes (
  id INTEGER PRIMARY KEY, match_id INTEGER NOT NULL REFERENCES matches(id), user_id INTEGER NOT NULL REFERENCES users(id),
  role TEXT NOT NULL, t REAL NOT NULL, at REAL NOT NULL, kind TEXT NOT NULL, text TEXT, shapes TEXT, audio TEXT, mime TEXT,
  dur REAL, created REAL NOT NULL);
CREATE INDEX IF NOT EXISTS viewer_notes_match ON viewer_notes (match_id, t);
CREATE TABLE IF NOT EXISTS jobs (
  id INTEGER PRIMARY KEY, match_id INTEGER NOT NULL REFERENCES matches(id), step TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'queued', progress TEXT, log TEXT, created REAL NOT NULL, updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS players (
  id INTEGER PRIMARY KEY, owner_user_id INTEGER NOT NULL REFERENCES users(id), name TEXT NOT NULL,
  handedness TEXT DEFAULT 'right', grip TEXT DEFAULT 'shakehand', fh_rubber TEXT, bh_rubber TEXT,
  level TEXT DEFAULT 'intermediate', age_group TEXT DEFAULT 'adult', height_cm INTEGER, appearance TEXT,
  is_self INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL);
CREATE UNIQUE INDEX IF NOT EXISTS players_self ON players (owner_user_id) WHERE is_self = 1;
CREATE TABLE IF NOT EXISTS user_prefs (
  user_id INTEGER PRIMARY KEY, ai_month_limit INTEGER, email_notify INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS ai_overrides (
  match_id INTEGER NOT NULL, job_id INTEGER NOT NULL, user_id INTEGER, created REAL NOT NULL, PRIMARY KEY (match_id, job_id));
CREATE TABLE IF NOT EXISTS notifications (
  id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL, kind TEXT NOT NULL, text TEXT NOT NULL, url TEXT,
  read INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL);
CREATE INDEX IF NOT EXISTS notifications_user ON notifications (user_id, read, id);
CREATE TABLE IF NOT EXISTS coach_drills (
  id INTEGER PRIMARY KEY, match_id INTEGER NOT NULL, coach_id INTEGER NOT NULL, user_id INTEGER NOT NULL, player_id INTEGER,
  rule TEXT NOT NULL, title TEXT, drill TEXT NOT NULL, how_often TEXT, weeks INTEGER NOT NULL DEFAULT 1, target TEXT,
  created REAL NOT NULL);
CREATE INDEX IF NOT EXISTS coach_drills_match ON coach_drills (match_id);
CREATE TABLE IF NOT EXISTS rally_auto_outcomes (
  match_id INTEGER NOT NULL, t0 REAL NOT NULL, t1 REAL, outcome TEXT NOT NULL, suggested TEXT, suggested_conf TEXT,
  user_id INTEGER, created REAL NOT NULL, PRIMARY KEY (match_id, t0));
CREATE TABLE IF NOT EXISTS scouting_notes (
  match_id INTEGER PRIMARY KEY, user_id INTEGER, text TEXT, updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS ball_reviews (
  img TEXT PRIMARY KEY, status TEXT, balls TEXT, eval INTEGER DEFAULT 0, user_id INTEGER, updated REAL);
CREATE TABLE IF NOT EXISTS review_items (
  id INTEGER PRIMARY KEY AUTOINCREMENT, src TEXT NOT NULL, key TEXT NOT NULL, t REAL NOT NULL, who TEXT NOT NULL,
  prop TEXT, prio REAL DEFAULT 0, bucket TEXT, split TEXT, origin TEXT DEFAULT 'auto', created REAL);
CREATE INDEX IF NOT EXISTS review_items_src ON review_items (src, key, t);
CREATE TABLE IF NOT EXISTS review_labels (
  item_id INTEGER PRIMARY KEY REFERENCES review_items(id) ON DELETE CASCADE, verdict TEXT NOT NULL, label TEXT,
  user_id INTEGER, secs REAL, updated REAL NOT NULL);
"""


@contextmanager
def conn():
    DATA.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB_PATH, timeout=30)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON")
    c.execute("PRAGMA journal_mode = WAL")
    try:
        yield c
        c.commit()
    finally:
        c.close()


MIGRATIONS = ["ALTER TABLE profiles ADD COLUMN keep_days INTEGER",
              "ALTER TABLE matches ADD COLUMN video_deleted INTEGER NOT NULL DEFAULT 0",
              "ALTER TABLE jobs ADD COLUMN worker TEXT",      # "host:pid" of the worker running the job
              # per share: blur everyone except the player in that coach's clips/stills. Shares made before this
              # option existed were promised blurring, so they keep it (new shares set it explicitly)
              "ALTER TABLE shares ADD COLUMN blur INTEGER NOT NULL DEFAULT 1",
              "ALTER TABLE users ADD COLUMN session_ver INTEGER NOT NULL DEFAULT 0",   # bumped to end all sessions
              "ALTER TABLE profiles ADD COLUMN age_group TEXT DEFAULT 'adult'",      # adult | junior
              "ALTER TABLE profiles ADD COLUMN height_cm INTEGER",                    # optional, for table height
              # players under one login (app/players.py): who is playing in each match, and whose focus list,
              # practice plan and progress a row belongs to (NULL = the user's own player)
              "ALTER TABLE matches ADD COLUMN player_id INTEGER",
              "ALTER TABLE focus_items ADD COLUMN player_id INTEGER",
              "ALTER TABLE plan_items ADD COLUMN player_id INTEGER",
              "ALTER TABLE snapshots ADD COLUMN player_id INTEGER",
              # training sessions (app/training.py): kind = match | training, drill = the session's drill focus
              "ALTER TABLE matches ADD COLUMN kind TEXT NOT NULL DEFAULT 'match'",
              "ALTER TABLE matches ADD COLUMN drill TEXT",
              # coach-assigned drills (app/routes_coachplan.py): plan sessions from a coach, and skipped sessions
              "ALTER TABLE plan_items ADD COLUMN source TEXT",
              "ALTER TABLE plan_items ADD COLUMN coach_id INTEGER",
              "ALTER TABLE plan_items ADD COLUMN assignment_id INTEGER",
              "ALTER TABLE plan_items ADD COLUMN skipped INTEGER NOT NULL DEFAULT 0",
              # ball / table / racket and the opponent (app/vision.py): re-runs that leave the match status alone,
              # the ball colour per match (and the player's last choice), the tracks marked as the opponent
              "ALTER TABLE jobs ADD COLUMN quiet INTEGER NOT NULL DEFAULT 0",
              "ALTER TABLE matches ADD COLUMN ball_colour TEXT",
              "ALTER TABLE players ADD COLUMN ball_colour TEXT",
              "ALTER TABLE matches ADD COLUMN opp_tracks TEXT"]


def init():
    with conn() as c:
        c.executescript(SCHEMA)
        for sql in MIGRATIONS:          # columns added after the first release; ignore "duplicate column"
            try:
                c.execute(sql)
            except sqlite3.OperationalError:
                pass
    from . import players               # every user gets their own player; old rows are linked to it (idempotent)
    players.migrate()


def one(sql, *args):
    with conn() as c:
        r = c.execute(sql, args).fetchone()
        return dict(r) if r else None


def all_(sql, *args):
    with conn() as c:
        return [dict(r) for r in c.execute(sql, args).fetchall()]


def run(sql, *args):
    with conn() as c:
        cur = c.execute(sql, args)
        return cur.lastrowid


def now():
    return time.time()


def jdump(x):
    return json.dumps(x, ensure_ascii=False)
