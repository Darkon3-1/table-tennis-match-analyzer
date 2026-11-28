"""Players under one login: a user (e.g. a parent) manages several players (e.g. their child), each with their own
playing profile (hand, grip, rubbers, level, age group, height, saved appearance). Every match belongs to one
player; focus list, practice plan and progress snapshots are per player. Account settings (video retention, AI
connection, coach sharing) stay per user.

Each user has exactly one "self" player (is_self = 1): their own profile, created from the old per-user `profiles`
row. Rows from before players existed (player_id NULL) count as the self player's.
"""
import re, unicodedata

from . import db

FIELDS = ("handedness", "grip", "fh_rubber", "bh_rubber", "level", "age_group", "height_cm")
PLAYER_ONLY = ("main_serve",)   # player fields with no copy in the old per-user `profiles` table
SERVES = ("", "forehand", "backhand")
COLOURS = ("", "black", "red", "blue", "green", "pink", "purple")
PLAYER_TABLES = ("matches", "focus_items", "plan_items", "snapshots")   # tables with a player_id column


def ensure_self(uid):
    """The user's own player, created from their profile (name = the user's name, or 'Me') the first time."""
    p = db.one("SELECT * FROM players WHERE owner_user_id = ? AND is_self = 1", uid)
    if p:
        return p
    prof = db.one("SELECT * FROM profiles WHERE user_id = ?", uid) or {}
    u = db.one("SELECT name FROM users WHERE id = ?", uid) or {}
    name = " ".join((u.get("name") or "").split())[:60] or "Me"
    db.run("""INSERT OR IGNORE INTO players (owner_user_id, name, handedness, grip, fh_rubber, bh_rubber, level, age_group,
              height_cm, appearance, is_self, created) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)""",
           uid, name, prof.get("handedness") or "right", prof.get("grip") or "shakehand", prof.get("fh_rubber"),
           prof.get("bh_rubber"), prof.get("level") or "intermediate", prof.get("age_group") or "adult",
           prof.get("height_cm"), prof.get("appearance"), db.now())
    return db.one("SELECT * FROM players WHERE owner_user_id = ? AND is_self = 1", uid)


def migrate():
    """Startup, idempotent: every user gets their own player from their profile, and their rows from before players
    existed (player_id NULL) are linked to it. Never deletes anything."""
    cols = {r["name"] for r in db.all_("PRAGMA table_info(players)")}
    if "main_serve" not in cols:      # plan 5.3: the main serve, confirmed by the user (app/profile_facts.py)
        db.run("ALTER TABLE players ADD COLUMN main_serve TEXT")
    for u in db.all_("SELECT id FROM users"):
        me = ensure_self(u["id"])
        with db.conn() as c:
            for t in PLAYER_TABLES:
                c.execute(f"UPDATE {t} SET player_id = ? WHERE user_id = ? AND player_id IS NULL", (me["id"], u["id"]))


def list_for(uid):
    """The user's players, their own first."""
    ensure_self(uid)
    return db.all_("SELECT * FROM players WHERE owner_user_id = ? ORDER BY is_self DESC, name COLLATE NOCASE, id", uid)


def get_owned(uid, pid):
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return None
    return db.one("SELECT * FROM players WHERE id = ? AND owner_user_id = ?", pid, uid)


def pick(uid, raw):
    """The player chosen by a ?player=<id> (only the user's own players), else the user's own player."""
    return get_owned(uid, raw) or ensure_self(uid)


def for_match(m):
    """The player of a match (whose profile the analysis, report and chat use)."""
    pid = m.get("player_id") if hasattr(m, "get") else None
    if pid:
        p = db.one("SELECT * FROM players WHERE id = ? AND owner_user_id = ?", pid, m["user_id"])
        if p:
            return p
    return ensure_self(m["user_id"])


def where(col, p):
    """SQL condition (and its args) for rows of player p; rows without a player belong to the self player."""
    return f"({col} = ? OR ({col} IS NULL AND ? = 1))", [p["id"], 1 if p["is_self"] else 0]


def who(p):
    """None for the user's own player (pages say 'you'), else the player's name."""
    return None if not p or p["is_self"] else p["name"]


def first_name(p):
    return ((p or {}).get("name") or "").split(" ")[0] or "Player"


def still_label(p):
    """The label drawn on stills: 'you', or the player's first name (ASCII, at most 12 characters)."""
    if not p or p["is_self"]:
        return "you"
    s = unicodedata.normalize("NFKD", first_name(p)).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9'\-]", "", s)[:12] or "player"


def personalise(text, p):
    """Turn 'you' wording written for the account holder into the player's name (simple sentences only)."""
    name = who(p)
    if not text or not name:
        return text
    for pat, rep in ((r"\b[Yy]ou are\b", f"{name} is"), (r"\b[Yy]ou were\b", f"{name} was"),
                     (r"\b[Yy]our\b", f"{name}'s"), (r"\b[Yy]ou\b", name)):
        text = re.sub(pat, rep, text)
    return text


def clean(form, current=None):
    """Validated player fields from a form; anything not allowed falls back to the current value or the default."""
    from .analyze import LEVELS
    cur = current or {}
    get = lambda k: str(form.get(k) if form.get(k) is not None else "")
    pick_ = lambda k, allowed, d: get(k) if get(k) in allowed else d
    hc = get("height_cm").strip()
    out = {"handedness": pick_("handedness", ("right", "left"), "right"),
           "grip": pick_("grip", ("shakehand", "penhold"), "shakehand"),
           "fh_rubber": pick_("fh_rubber", COLOURS, "") or None, "bh_rubber": pick_("bh_rubber", COLOURS, "") or None,
           "level": pick_("level", tuple(k for k, _ in LEVELS), "intermediate"),
           "age_group": pick_("age_group", ("adult", "junior"), "adult"),
           "height_cm": int(hc) if hc.isdigit() and 80 <= int(hc) <= 230 else None}
    if "main_serve" in form:          # only from a form that shows it, so other forms never clear it
        out["main_serve"] = pick_("main_serve", SERVES, "") or None
    return out


def clean_name(raw):
    return " ".join(str(raw or "").split())[:60]


def save(p, fields, name=None):
    """Update a player's profile (and name). The user's own player is mirrored into `profiles` so anything still
    reading the account profile sees the same values."""
    sets = {k: fields[k] for k in FIELDS + PLAYER_ONLY if k in fields}
    if name:
        sets["name"] = name
    if not sets:
        return
    db.run(f"UPDATE players SET {', '.join(k + ' = ?' for k in sets)} WHERE id = ?", *sets.values(), p["id"])
    if p["is_self"]:
        prof = {k: v for k, v in sets.items() if k in FIELDS}
        if prof:
            db.run("INSERT OR IGNORE INTO profiles (user_id) VALUES (?)", p["owner_user_id"])
            db.run(f"UPDATE profiles SET {', '.join(k + ' = ?' for k in prof)} WHERE user_id = ?", *prof.values(),
                   p["owner_user_id"])


def sync_self_from_profile(uid):
    """After the account profile was saved the old way (POST /settings/profile), copy it to the user's own player."""
    me = ensure_self(uid)
    prof = db.one("SELECT * FROM profiles WHERE user_id = ?", uid) or {}
    vals = {k: prof.get(k) for k in FIELDS}
    db.run(f"UPDATE players SET {', '.join(k + ' = ?' for k in vals)} WHERE id = ?", *vals.values(), me["id"])


def create(uid, name, fields):
    ensure_self(uid)
    return db.run("""INSERT INTO players (owner_user_id, name, handedness, grip, fh_rubber, bh_rubber, level, age_group,
                     height_cm, is_self, created) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)""",
                  uid, name, fields["handedness"], fields["grip"], fields["fh_rubber"], fields["bh_rubber"],
                  fields["level"], fields["age_group"], fields["height_cm"], db.now())


def match_count(p):
    cond, args = where("player_id", p)
    return db.one(f"SELECT COUNT(*) AS n FROM matches WHERE user_id = ? AND {cond}", p["owner_user_id"], *args)["n"]


def delete(p):
    """Delete a player who has no matches (the user's own player is never deleted). Returns an explanation if refused."""
    if p["is_self"]:
        return "This is your own player profile; it can't be deleted."
    n = match_count(p)
    if n:
        return (f"{p['name']} has {n} match{'es' if n != 1 else ''}. Delete those matches first (or move them to "
                f"another player on each match page), then delete {p['name']}.")
    for t in ("focus_items", "plan_items", "snapshots"):
        db.run(f"DELETE FROM {t} WHERE player_id = ?", p["id"])
    db.run("DELETE FROM players WHERE id = ? AND is_self = 0", p["id"])
    return None


def set_match_player(m, p):
    """Move a match (with its progress snapshot and its practice sessions) to another player of the same user."""
    db.run("UPDATE matches SET player_id = ? WHERE id = ?", p["id"], m["id"])
    db.run("UPDATE snapshots SET player_id = ? WHERE match_id = ?", p["id"], m["id"])
    db.run("UPDATE plan_items SET player_id = ? WHERE match_id = ?", p["id"], m["id"])
