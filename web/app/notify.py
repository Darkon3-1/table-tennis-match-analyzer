"""Notifications: in-app (bell + /notifications page, polled by static/notify.js for browser notifications) and,
if the user turned it on and SMTP is configured in web/.env, an email per notification.

Other code calls notify(user_id, kind, text, url): it never raises and never blocks (emails go through a background
thread). Texts only contain what the recipient can already see in the app (their own match titles; for a coach, the
title and player name of a match shared with them; for a player, the name of the coach who left feedback).

Kinds: report, failed, needs_you, ai_limit, coach_feedback, shared, assigned (free text; the page shows a coloured
dot per kind).
"""
import os, queue, re, smtplib, ssl, threading, time
from email.message import EmailMessage

from . import config, db       # config loads web/.env into the environment

STEP_LABELS = {"probe": "Reading the video", "detect": "Finding the people in it",
               "purity": "Telling the people apart", "gallery": "Picking out the players",
               "similar": "Finding look-alikes", "follow": "Following the player", "quality": "Checking the footage",
               "dense": "Measuring body position", "strokes": "Finding the strokes", "classify": "Sorting the strokes",
               "frames": "Preparing the stroke pictures", "summary": "Adding up the measurements",
               "ai": "AI check against the rulebook", "report": "Writing the report"}
KEEP_DAYS = 120                    # read notifications older than this are removed


def notify(user_id, kind, text, url=None, email=True):
    """Create a notification for user_id (and queue an email if they asked for them). Returns its id or None.
    An identical unread one (same kind, link and text) is replaced, so repeats don't pile up."""
    try:
        text = " ".join(str(text).split())[:300]
        url = url if isinstance(url, str) and url.startswith("/") and not url.startswith("//") else None
        with db.conn() as c:
            c.execute("DELETE FROM notifications WHERE user_id = ? AND kind = ? AND COALESCE(url, '') = ? AND text = ? "
                      "AND read = 0", (user_id, kind, url or "", text))
            nid = c.execute("INSERT INTO notifications (user_id, kind, text, url, created) VALUES (?, ?, ?, ?, ?)",
                            (user_id, kind, text, url, time.time())).lastrowid
        if email:
            _maybe_email(user_id, text, url)
        return nid
    except Exception as e:             # a notification must never break the action that caused it
        print("notification not saved:", type(e).__name__, flush=True)
        return None


# ---------------------------------------------------------------- reading
def unread_count(user_id):
    try:
        return db.one("SELECT COUNT(*) AS n FROM notifications WHERE user_id = ? AND read = 0", user_id)["n"]
    except Exception:
        return 0


def unread_since(user_id, after=0, limit=5):
    """For the poller: unread count, newest id, and the unread items newer than `after`."""
    r = db.one("SELECT COUNT(*) AS n, COALESCE(MAX(id), 0) AS last FROM notifications WHERE user_id = ? AND read = 0",
               user_id)
    last = db.one("SELECT COALESCE(MAX(id), 0) AS last FROM notifications WHERE user_id = ?", user_id)["last"]
    items = db.all_("""SELECT id, kind, text, url FROM notifications WHERE user_id = ? AND read = 0 AND id > ?
                       ORDER BY id DESC LIMIT ?""", user_id, int(after or 0), limit)
    return {"unread": r["n"], "last": last, "items": items}


_MATCH_URL = re.compile(r"^/(?:coach/)?matches/(\d+)")


def list_for(user_id, limit=100):
    """Newest first. Links to matches that no longer exist (deleted) are dropped, and old read ones cleared."""
    db.run("DELETE FROM notifications WHERE user_id = ? AND read = 1 AND created < ?", user_id, time.time() - KEEP_DAYS * 86400)
    rows = db.all_("SELECT * FROM notifications WHERE user_id = ? ORDER BY id DESC LIMIT ?", user_id, limit)
    ids = {int(mo.group(1)) for r in rows if r["url"] and (mo := _MATCH_URL.match(r["url"]))}
    live = {r["id"] for r in db.all_(f"SELECT id FROM matches WHERE id IN ({','.join('?' * len(ids))})", *ids)} if ids else set()
    for r in rows:
        mo = _MATCH_URL.match(r["url"] or "")
        if mo and int(mo.group(1)) not in live:
            r["url"] = None            # the match was deleted: keep the text, drop the dead link
    return rows


def mark_read(user_id, nid=None):
    """One notification (only the user's own) or all of them."""
    if nid is None:
        return db.run("UPDATE notifications SET read = 1 WHERE user_id = ? AND read = 0", user_id)
    with db.conn() as c:
        return c.execute("UPDATE notifications SET read = 1 WHERE id = ? AND user_id = ?", (nid, user_id)).rowcount


def get(user_id, nid):
    return db.one("SELECT * FROM notifications WHERE id = ? AND user_id = ?", nid, user_id)


# ---------------------------------------------------------------- events (called by the worker and the routes)
def _title(m):
    return "“" + (m.get("title") or f"Match {m['id']}") + "”"


def match_state(m, status):
    """The worker moved a match to a new state: report ready, or the player has to pick themselves out."""
    try:
        if status == "reported":
            notify(m["user_id"], "report", f"Report ready: {_title(m)}.", f"/matches/{m['id']}/report")
        elif status in ("awaiting_selection", "awaiting_confirm"):
            from .players import for_match, who
            name = who(for_match(m))
            what = (f"pick out {name or 'yourself'} in the video" if status == "awaiting_selection"
                    else f"confirm the look-alikes of {name or 'you'}")
            notify(m["user_id"], "needs_you", f"{_title(m)} needs you: {what}.", f"/matches/{m['id']}")
    except Exception as e:
        print("notification skipped:", type(e).__name__, flush=True)


def step_failed(match_id, step):
    try:
        m = db.one("SELECT id, user_id, title FROM matches WHERE id = ?", match_id)
        if m:
            notify(m["user_id"], "failed", f"{_title(m)}: the step “{STEP_LABELS.get(step, step)}” failed.",
                   f"/matches/{match_id}")
    except Exception as e:
        print("notification skipped:", type(e).__name__, flush=True)


def _person(u):
    return (u.get("name") or u.get("email") or "Someone").strip()


def _coach(u):
    n = _person(u)
    return n if n.lower().startswith("coach") else "Coach " + n


def coach_feedback(m, coach, rule, verdict):
    """A coach confirmed / rejected a finding or commented on a shared match: tell the match's owner."""
    if coach["id"] == m["user_id"]:
        return                         # an admin commenting on their own match
    what = {"confirm": "confirmed a finding", "reject": "rejected a finding", "unsure": "marked a finding unsure"}.get(
        verdict, "left feedback")
    if rule == "_overall":
        what = "left an overall comment" if not verdict else what
    notify(m["user_id"], "coach_feedback", f"{_coach(coach)} {what} on {_title(m)}.",
           f"/matches/{m['id']}/report" + ("" if rule == "_overall" else f"#{rule}"))


def shared(m, owner, coach_id):
    """A player shared a match with a coach: tell the coach (the player's name and the title are what the coach's
    'Shared with me' page shows anyway)."""
    try:
        from .players import for_match
        player = for_match(m)["name"]
    except Exception:
        player = _person(owner)
    notify(coach_id, "shared", f"{_person(owner)} shared {_title(m)} with you (player: {player}).",
           f"/coach/matches/{m['id']}")


def assigned(user_id, coach, what, url=None):
    """For coach-assigned work (drills, sessions): 'Coach X assigned you: <what>'."""
    return notify(user_id, "assigned", f"{_coach(coach)} assigned you: {what}", url)


# ---------------------------------------------------------------- email (optional)
SMTP_FACTORY = None                # tests: callable(cfg) -> an object with starttls/login/send_message/quit
_q = queue.Queue()
_sender = None
_start_lock = threading.Lock()


def smtp_config():
    """From web/.env (loaded into the environment by app.config). None unless host and sender are set."""
    host, sender = os.environ.get("TT_SMTP_HOST", "").strip(), os.environ.get("TT_SMTP_FROM", "").strip()
    if not host or not sender:
        return None
    tls = os.environ.get("TT_SMTP_TLS", "starttls").strip().lower()
    tls = {"1": "starttls", "true": "starttls", "yes": "starttls", "0": "none", "false": "none", "no": "none",
           "off": "none"}.get(tls, tls)
    if tls not in ("starttls", "ssl", "none"):
        tls = "starttls"
    port = os.environ.get("TT_SMTP_PORT", "").strip()
    return {"host": host, "port": int(port) if port.isdigit() else (465 if tls == "ssl" else 587), "tls": tls,
            "user": os.environ.get("TT_SMTP_USER", "").strip(), "password": os.environ.get("TT_SMTP_PASSWORD", ""),
            "sender": sender}


def email_on(user_id):
    r = db.one("SELECT email_notify FROM user_prefs WHERE user_id = ?", user_id)
    return bool(r and r["email_notify"])


def set_email(user_id, on):
    db.run("INSERT OR IGNORE INTO user_prefs (user_id) VALUES (?)", user_id)
    db.run("UPDATE user_prefs SET email_notify = ? WHERE user_id = ?", 1 if on else 0, user_id)


def _maybe_email(user_id, text, url):
    if not email_on(user_id) or not smtp_config():
        return
    u = db.one("SELECT email FROM users WHERE id = ? AND invited = 1", user_id)
    if u and "@" in (u["email"] or ""):
        queue_email(u["email"], text, url)


def queue_email(to, text, url=None):
    """Send in the background; the caller never waits and never sees an error."""
    global _sender
    with _start_lock:
        if _sender is None or not _sender.is_alive():
            _sender = threading.Thread(target=_send_loop, name="notify-email", daemon=True)
            _sender.start()
    _q.put((to, text, url))


def flush(timeout=10):
    """Wait until queued emails are handled (tests)."""
    end = time.time() + timeout
    while _q.unfinished_tasks and time.time() < end:
        time.sleep(0.02)
    return not _q.unfinished_tasks


def _send_loop():
    while True:
        to, text, url = _q.get()
        try:
            send_now(to, text, url)
        except Exception as e:         # never the password: only the kind of error and the server
            cfg = smtp_config() or {}
            print(f"notification email to the SMTP server {cfg.get('host')} failed: {type(e).__name__}", flush=True)
        finally:
            _q.task_done()


def message(cfg, to, text, url=None):
    msg = EmailMessage()
    msg["Subject"] = "Match Analyzer: " + " ".join(text.split())[:120]
    msg["From"], msg["To"] = cfg["sender"], to
    link = f"\n\nOpen it: {config.BASE_URL}{url}" if url else ""
    msg.set_content(f"{text}{link}\n\nYou get these emails because 'Email me' is on in the app's Notifications page.\n")
    return msg


def send_now(to, text, url=None):
    cfg = smtp_config()
    if not cfg:
        return False
    if SMTP_FACTORY:
        s = SMTP_FACTORY(cfg)
    elif cfg["tls"] == "ssl":
        s = smtplib.SMTP_SSL(cfg["host"], cfg["port"], timeout=20, context=ssl.create_default_context())
    else:
        s = smtplib.SMTP(cfg["host"], cfg["port"], timeout=20)
    try:
        if cfg["tls"] == "starttls":
            s.starttls(context=ssl.create_default_context())
        if cfg["user"]:
            s.login(cfg["user"], cfg["password"])
        s.send_message(message(cfg, to, text, url))
    finally:
        try:
            s.quit()
        except Exception:
            pass
    return True
