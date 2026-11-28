"""Notifications: created by the worker (report ready, step failed, waiting for the player) and by sharing / coach
feedback, the bell + unread-count API, the /notifications page (open, mark read, mark all read), access control
(users only ever see their own), dead links of deleted matches, and email through a fake SMTP server (background
queue, settings, test email, a failing server never breaks the action and never prints the password).

python tests/test_notify.py <scratch_dir>      (fresh folder; no video or model needed; never sends a real email)
"""
import base64, contextlib, io, json, os, smtplib, sys
from pathlib import Path

scratch = Path(sys.argv[1]); scratch.mkdir(parents=True, exist_ok=True)
os.environ["TT_DATA"] = str(scratch / "data")
os.environ["TT_SESSION_SECRET"] = "test"
os.environ.update(TT_TESTING="1", TT_ALLOWED_HOSTS="testserver,mypc.tailnet.ts.net", TT_KEY_FILE=str(scratch / "secret.key"))
os.environ.update(TT_SMTP_HOST="", TT_SMTP_FROM="")      # never a real mail server from web/.env in tests
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import itsdangerous
from fastapi.testclient import TestClient
from app import db, housekeeping, main, notify, worker

owner = TestClient(main.app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 50000))
assert owner.post("/login/dev", follow_redirects=False).status_code == 303
uid = db.one("SELECT id FROM users ORDER BY id LIMIT 1")["id"]
for email, role in (("coach@example.com", "coach"), ("friend@example.com", "player")):
    owner.post("/admin/invite", data={"email": email, "role": role})
coach_id = db.one("SELECT id FROM users WHERE email = 'coach@example.com'")["id"]
friend_id = db.one("SELECT id FROM users WHERE email = 'friend@example.com'")["id"]
db.run("UPDATE users SET name = 'Coach Kim' WHERE id = ?", coach_id)


def client_as(user_id):
    c = TestClient(main.app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 50100 + user_id))
    c.cookies.set("tt_session", itsdangerous.TimestampSigner("test").sign(base64.b64encode(json.dumps({"uid": user_id}).encode())).decode())
    return c


coach, friend = client_as(coach_id), client_as(friend_id)
OK_CMD = [sys.executable, "-c", "print('fine')"]
FAIL_CMD = [sys.executable, "-c", "import sys; print('boom'); sys.exit(1)"]


def new_match(title, steps, status="processing"):
    t = db.now()
    mid = db.run("INSERT INTO matches (user_id, title, video_path, run_dir, status, created) VALUES (?, ?, '', ?, ?, ?)",
                 uid, title, str(scratch / "run"), status, t)
    for s in steps:
        db.run("INSERT INTO jobs (match_id, step, created, updated) VALUES (?, ?, ?, ?)", mid, s, t, t)
    return mid


def drain():
    while (j := worker.next_job()):
        worker.run_job(j)


def notes(user_id, kind=None):
    return db.all_("SELECT * FROM notifications WHERE user_id = ?" + (" AND kind = ?" if kind else "") + " ORDER BY id",
                   user_id, *([kind] if kind else []))


(scratch / "run").mkdir(parents=True, exist_ok=True)
(scratch / "run" / "gallery.json").write_text("[]")

# ---------------------------------------------------------------- 1. the worker: needs you, report ready, step failed
worker.cmd_for = lambda step, m, prof: FAIL_CMD if step == "strokes" else OK_CMD
g = new_match("Gallery match", ["gallery"])
r = new_match("Report match", ["report"])
f = new_match("Failing match", ["dense", "strokes", "classify"])
drain()
assert [n["text"] for n in notes(uid, "needs_you")] == ["“Gallery match” needs you: pick out yourself in the video."]
assert notes(uid, "needs_you")[0]["url"] == f"/matches/{g}"
rep = notes(uid, "report")
assert len(rep) == 1 and rep[0]["url"] == f"/matches/{r}/report" and "Report match" in rep[0]["text"]
fl = notes(uid, "failed")
assert len(fl) == 1 and "Finding the strokes" in fl[0]["text"] and fl[0]["url"] == f"/matches/{f}", fl
# awaiting_confirm (look-alikes) too
s = new_match("Similar match", ["similar"]); drain()
assert any("confirm the look-alikes" in n["text"] for n in notes(uid, "needs_you"))
# the same failure twice while unread does not pile up
worker.fail({"id": db.one("SELECT id FROM jobs WHERE match_id = ? AND step = 'strokes'", f)["id"], "match_id": f,
             "step": "strokes"}, "boom again")
assert len(notes(uid, "failed")) == 1
assert not notes(coach_id) and not notes(friend_id)
print("worker notifications: ok")

# ---------------------------------------------------------------- 2. sharing and coach feedback
assert owner.post(f"/matches/{r}/share", data={"coach_id": coach_id}, follow_redirects=False).status_code == 303
sh = notes(coach_id, "shared")
assert len(sh) == 1 and sh[0]["url"] == f"/coach/matches/{r}" and "Report match" in sh[0]["text"], sh
owner.post(f"/matches/{r}/share", data={"coach_id": coach_id, "blur": 1})       # only the blur changes: no new one
assert len(notes(coach_id, "shared")) == 1
assert coach.post(f"/coach/matches/{r}/feedback", data={"rule": "RPS-01", "verdict": "confirm", "comment": "yes"},
                  follow_redirects=False).status_code == 303
fb = notes(uid, "coach_feedback")
assert len(fb) == 1 and fb[0]["text"] == "Coach Kim confirmed a finding on “Report match”." \
    and fb[0]["url"] == f"/matches/{r}/report#RPS-01", fb
assert "yes" not in fb[0]["text"], "the comment itself stays on the report page"
coach.post(f"/coach/matches/{r}/feedback", data={"rule": "_overall", "verdict": "", "comment": "Good match"})
assert notes(uid, "coach_feedback")[-1]["text"] == "Coach Kim left an overall comment on “Report match”."
n_before = len(notes(uid))
coach.post(f"/coach/matches/{r}/feedback", data={"rule": "RPS-01", "verdict": "", "comment": ""})   # cleared: nothing new
assert len(notes(uid)) == n_before
# an admin commenting on their own match doesn't notify themselves
owner.post(f"/coach/matches/{r}/feedback", data={"rule": "RPS-02", "verdict": "reject", "comment": ""})
assert len(notes(uid)) == n_before
# helper for coach-assigned work
nid = notify.assigned(uid, {"id": coach_id, "name": "Coach Kim"}, "20 forehand drives, 3 sets", "/plan")
assert nid and notes(uid, "assigned")[0]["text"] == "Coach Kim assigned you: 20 forehand drives, 3 sets"
print("share / feedback / assigned notifications: ok")

# ---------------------------------------------------------------- 3. bell, unread API, page, mark read, access control
mine = notes(uid)
unread = len([n for n in mine if not n["read"]])
d = owner.get("/api/notifications/unread").json()
assert d["unread"] == unread and d["last"] == mine[-1]["id"] and len(d["items"]) <= 5
assert owner.get("/api/notifications/unread", params={"after": mine[-1]["id"]}).json()["items"] == []
assert [i["id"] for i in owner.get("/api/notifications/unread", params={"after": mine[-2]["id"]}).json()["items"]] == [mine[-1]["id"]]
home = owner.get("/").text
assert 'id="bell"' in home and f"{unread} unread" in home and "/static/notify.js" in home
page = owner.get("/notifications").text
assert all(n["text"].replace("“", "").split("”")[0][:15] in page.replace("“", "") for n in mine[:3])
assert page.index(mine[-1]["text"][:20]) < page.index(mine[0]["text"][:20]), "newest first"
assert "Turn on browser notifications" in page and "Mark all read" in page
# open = mark read + go to its page
r1 = owner.get(f"/notifications/{mine[0]['id']}/open", follow_redirects=False)
assert r1.status_code == 303 and r1.headers["location"] == mine[0]["url"]
assert db.one("SELECT read FROM notifications WHERE id = ?", mine[0]["id"])["read"] == 1
assert owner.post(f"/notifications/{mine[1]['id']}/read", follow_redirects=False).status_code == 303
assert owner.get("/api/notifications/unread").json()["unread"] == unread - 2
# other users: never see, open or mark someone else's
assert friend.get("/api/notifications/unread").json() == {"unread": 0, "last": 0, "items": []}
fp = friend.get("/notifications").text
assert "Report match" not in fp and "No notifications yet" in fp
assert friend.get(f"/notifications/{mine[2]['id']}/open", follow_redirects=False).status_code == 404
assert friend.post(f"/notifications/{mine[2]['id']}/read", follow_redirects=False).status_code == 404
assert db.one("SELECT read FROM notifications WHERE id = ?", mine[2]["id"])["read"] == 0
cp = coach.get("/notifications").text
assert "shared “Report match” with you" in cp and "Gallery match" not in cp
assert coach.get("/api/notifications/unread").json()["unread"] == 1
# signed out: the poller gets a JSON 401, not a redirect page
anon = TestClient(main.app, base_url="http://127.0.0.1:8765")
assert anon.get("/api/notifications/unread").status_code == 401
assert anon.get("/notifications", follow_redirects=False).status_code == 303
# mark all read
assert owner.post("/notifications/read-all", follow_redirects=False).status_code == 303
assert owner.get("/api/notifications/unread").json()["unread"] == 0 and coach.get("/api/notifications/unread").json()["unread"] == 1
assert 'class="count hidden"' in owner.get("/").text
# a deleted match keeps the text but loses the dead link
housekeeping.delete_match(g)
row = next(x for x in notify.list_for(uid) if "Gallery match" in x["text"])
assert row["url"] is None
assert notify.notify(uid, "x", "bad link", "https://evil.example/") and notes(uid, "x")[0]["url"] is None
print("bell, API, page, mark read, access control: ok")

# ---------------------------------------------------------------- 4. email (fake SMTP server; nothing really sent)
page = owner.get("/notifications").text
assert "TT_SMTP_HOST" in page and "disabled" in page, "without SMTP settings the switch is disabled and explained"
owner.post("/notifications/email", data={"on": 1})
assert not notify.email_on(uid), "can't switch on without SMTP"
sent, logins, starttls = [], [], []


class FakeSMTP:
    fail = False

    def __init__(self, cfg):
        self.cfg = cfg

    def starttls(self, context=None):
        starttls.append(1)

    def login(self, user, password):
        if FakeSMTP.fail:
            raise smtplib.SMTPAuthenticationError(535, b"5.7.8 Username and Password not accepted")
        logins.append((user, password))

    def send_message(self, msg):
        sent.append(msg)

    def quit(self):
        pass


notify.SMTP_FACTORY = FakeSMTP
os.environ.update(TT_SMTP_HOST="smtp.example.com", TT_SMTP_PORT="587", TT_SMTP_USER="me@example.com",
                  TT_SMTP_PASSWORD="s3cret-pw", TT_SMTP_FROM="Match Analyzer <me@example.com>", TT_SMTP_TLS="starttls")
cfg = notify.smtp_config()
assert cfg["port"] == 587 and cfg["tls"] == "starttls" and cfg["sender"].startswith("Match Analyzer")
page = owner.get("/notifications").text
assert "TT_SMTP_HOST" not in page and ">Email me<" in page
assert owner.post("/notifications/email", data={"on": 1}, follow_redirects=False).status_code == 303
assert notify.email_on(uid) and "Stop emailing me" in owner.get("/notifications").text
worker.cmd_for = lambda step, m, prof: OK_CMD
r2 = new_match("Emailed match", ["report"]); drain()
assert notify.flush()
assert len(sent) == 1 and sent[0]["To"] == "admin@localhost" and "Report ready" in sent[0]["Subject"]
assert f"/matches/{r2}/report" in sent[0].get_content() and logins == [("me@example.com", "s3cret-pw")] and starttls
assert notes(friend_id) == [] and len(sent) == 1, "the friend didn't ask for email"
# test email button
assert owner.post("/notifications/email/test", follow_redirects=False).headers["location"].startswith("/notifications?done=test")
assert notify.flush() and len(sent) == 2 and "Test email" in sent[1]["Subject"]
# a failing server: the action still succeeds, and the password is never printed
FakeSMTP.fail = True
out = io.StringIO()
with contextlib.redirect_stdout(out):
    nid = notify.notify(uid, "report", "Report ready: “Another”.", "/")
    assert nid and notify.flush()
assert "s3cret-pw" not in out.getvalue() and "SMTPAuthenticationError" in out.getvalue(), out.getvalue()
FakeSMTP.fail = False
# header injection in a title can't add headers
notify.notify(uid, "report", "Report ready: “x\r\nBcc: evil@example.com”.", "/")
assert notify.flush() and "evil" not in str(sent[-1].get("Bcc"))
# switch off
owner.post("/notifications/email", data={"on": 0})
assert not notify.email_on(uid)
n_sent = len(sent); notify.notify(uid, "report", "quiet", "/"); notify.flush()
assert len(sent) == n_sent
print("email via fake SMTP: ok")
print("all notification tests passed")
