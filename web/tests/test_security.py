"""Security checks: Host allow-list, cross-site POST refusal, dev login only from this PC, safe redirects,
the one-time local link, and oversized request bodies.

python tests/test_security.py <scratch_dir>     (fresh, synthetic data only)
"""
import base64, json, os, shutil, sys
from pathlib import Path

scratch = Path(sys.argv[1]); shutil.rmtree(scratch, ignore_errors=True); scratch.mkdir(parents=True)
os.environ["TT_DATA"] = str(scratch / "data"); os.environ["TT_SESSION_SECRET"] = "test"
os.environ.update(TT_TESTING="1", TT_ALLOWED_HOSTS="testserver,mypc.tailnet.ts.net", TT_KEY_FILE=str(scratch / "secret.key"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import itsdangerous
from fastapi.testclient import TestClient
from app import db, main

LOCAL = "http://127.0.0.1:8765"
c = TestClient(main.app, base_url=LOCAL, client=("127.0.0.1", 50000))

# Host header allow-list (DNS rebinding): an unknown host is refused before any route runs
evil = TestClient(main.app, base_url="http://evil.example:8765", client=("127.0.0.1", 50001))
assert evil.post("/login/dev").status_code == 400, "unknown Host must be refused"

# dev login: refused through a proxy (forwarding headers) or from another machine
for h in ({"x-forwarded-for": "1.2.3.4"}, {"tailscale-user-login": "x@y"}, {"cf-connecting-ip": "1.2.3.4"}):
    r = c.post("/login/dev", headers=h, follow_redirects=False)
    assert r.status_code in (403, 404), (h, r.status_code)
remote = TestClient(main.app, base_url="https://mypc.tailnet.ts.net", client=("100.64.0.5", 50002))
assert remote.post("/login/dev", follow_redirects=False).status_code in (403, 404)
assert c.post("/login/dev", follow_redirects=False).status_code == 303
uid = db.one("SELECT id FROM users ORDER BY id LIMIT 1")["id"]

# cross-site POSTs are refused; same-origin and no-Origin (non-browser) requests pass the check
assert c.post("/ai/local-link", headers={"origin": "https://evil.example"}).status_code == 403
assert c.post("/ai/local-link", headers={"referer": "https://evil.example/x"}).status_code == 403
assert c.post("/ai/local-link", headers={"origin": LOCAL}).status_code == 200

# safe_back: only same-site relative paths
for bad in ("//evil.com", "/" + chr(92) + "evil.com", "https://evil.com", "evil.com", "", None, "/x" + chr(92) + "y"):
    assert main.safe_back(bad, "/home") == "/home", bad
assert main.safe_back("/matches/3/report#r1", "/home") == "/matches/3/report#r1"

# local link: made remotely, usable once, only on this PC, expires
db.run("DELETE FROM local_links")
remote.cookies.set("tt_session", itsdangerous.TimestampSigner("test").sign(
    base64.b64encode(json.dumps({"uid": uid}).encode())).decode())     # signed in remotely (e.g. Google)
r = remote.post("/ai/local-link"); assert r.status_code == 200
code = db.one("SELECT code FROM local_links")["code"]
assert f"/ai/local-link/{code}" in r.text
assert remote.get(f"/ai/local-link/{code}", follow_redirects=False).status_code == 403, "remote use refused"
fresh = TestClient(main.app, base_url=LOCAL, client=("127.0.0.1", 50003))
assert fresh.get(f"/ai/local-link/{code}", follow_redirects=False).status_code == 303
assert fresh.get("/settings/ai").status_code == 200
again = TestClient(main.app, base_url=LOCAL, client=("127.0.0.1", 50004))
assert again.get(f"/ai/local-link/{code}", follow_redirects=False).status_code == 404, "single use"
db.run("INSERT INTO local_links (code, user_id, expires) VALUES (?, ?, ?)", "old", uid, db.now() - 1)
assert again.get("/ai/local-link/old", follow_redirects=False).status_code == 404, "expired"

# oversized bodies are refused
assert c.post("/ai/local-link", content=b"x" * (2 * 1024 * 1024),
              headers={"content-type": "application/octet-stream"}).status_code == 413
# no public route list; security headers on every response
assert c.get("/openapi.json").status_code == 404
h = c.get("/login").headers
assert h["x-frame-options"] == "DENY" and h["x-content-type-options"] == "nosniff" and "frame-ancestors 'none'" in h["content-security-policy"]

# error text never comes from the URL (phishing text on the app's own pages)
assert "paste your key" not in c.get("/settings/ai?e=paste+your+key+at+evil.example").text

# logout ends every copy of the session (a copied cookie stops working)
c2 = TestClient(main.app, base_url=LOCAL, client=("127.0.0.1", 50005))
assert c2.post("/login/dev", follow_redirects=False).status_code == 303 and c2.get("/settings/ai").status_code == 200
copied = TestClient(main.app, base_url=LOCAL, client=("127.0.0.1", 50006))
copied.cookies.set("tt_session", c2.cookies.get("tt_session"))
assert copied.get("/settings/ai", follow_redirects=False).status_code == 200
c2.post("/logout")
assert copied.get("/settings/ai", follow_redirects=False).status_code in (303, 401), "copied cookie must stop working"

# uploads: names with unsafe characters resume; at most 2 x the size limit pending per user
c3 = TestClient(main.app, base_url=LOCAL, client=("127.0.0.1", 50007)); c3.post("/login/dev")
a = c3.post("/api/uploads", data={"filename": "Match, l'été & co.mp4", "size": 10}).json()
b = c3.post("/api/uploads", data={"filename": "Match, l'été & co.mp4", "size": 10}).json()
assert a["id"] == b["id"], "same file must resume"
big = main.config.MAX_UPLOAD_BYTES
c3.post("/api/uploads", data={"filename": "x1.mp4", "size": big})
assert c3.post("/api/uploads", data={"filename": "x2.mp4", "size": big}).status_code == 429
print("security test passed")

# ---- token usage bookkeeping (lives here: needs a fresh database, no real match)
from app import ai, usage
db.run("INSERT INTO matches (user_id, title, video_path, run_dir, status, created) VALUES (?, 'usage test', '', ?, 'reported', ?)",
       uid, str(scratch / "urun"), db.now() - 3 * 86400)
umid = db.one("SELECT id FROM matches WHERE title = 'usage test'")["id"]
ai.record_usage(uid, umid, "judge", "gpt-6.1-terra", {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 400},
                                                     "output_tokens": 50, "output_tokens_details": {"reasoning_tokens": 20}})
ai.record_usage(uid, umid, "report", "gpt-6.2-sol", {"input_tokens": 300, "output_tokens": 200})
ai.record_usage(uid, None, "chat", "gpt-6.1-terra", None)          # no usage reported: counted as a call, 0 tokens
mu = usage.for_match(umid)
assert mu["total"]["calls"] == 2 and mu["total"]["input"] == 1300 and mu["total"]["cached"] == 400 and mu["total"]["total"] == 1550, mu
su = usage.for_user(uid)
assert su["any"] and su["periods"][2][1]["calls"] == 3 and su["by_match"][0]["title"] == "usage test"
# backfill: usage recorded before the table existed, including a report.json saved in the old Windows encoding
db.run("INSERT INTO matches (user_id, title, video_path, run_dir, status, created) VALUES (?, 'old', '', ?, 'reported', ?)",
       uid, str(scratch / "orun"), db.now())
omid = db.one("SELECT id FROM matches WHERE title = 'old'")["id"]
(scratch / "orun").mkdir(exist_ok=True)
(scratch / "orun" / "ai_usage.json").write_text(json.dumps({"calls": [{"step": "classify", "usage": {"input_tokens": 7, "output_tokens": 1}}]}))
(scratch / "orun" / "report.json").write_bytes(json.dumps({"summary": "under 10°", "meta": {"usage": {"input_tokens": 5, "output_tokens": 2}}},
                                                          ensure_ascii=False).encode("cp1252"))
usage.backfill(); usage.backfill()                                 # second run must not double count
assert usage.for_match(omid)["total"]["calls"] == 2 and usage.for_match(omid)["total"]["total"] == 15
print("usage bookkeeping: ok")

# ---- review fixes (2026-11-18)
from app import housekeeping, planner
housekeeping.delete_match(umid)
assert usage.for_match(umid) is None and usage.for_user(uid)["deleted"]["calls"] == 2, "deleted match: usage detached, still counted"
assert usage.for_user(uid)["periods"][2][1]["calls"] == 5
c = TestClient(main.app, base_url=LOCAL, client=("127.0.0.1", 50008)); c.post("/login/dev")   # earlier logout ended old sessions
r = c.get("/matches/99999", headers={"accept": "text/html"})
assert r.status_code == 404 and "Back to your matches" in r.text and '{"detail"' not in r.text, "friendly HTML error page"
assert c.get("/api/matches/99999/status").json() == {"detail": "Not Found"}, "API errors stay JSON"
v = main._job_view({"step": "gallery", "status": "done", "progress": "{'n': 1, 'tid': 161}"})
assert v["label"] == "Picking out the players" and v["detail"] == "" and v["state"] == "done"
v = main._job_view({"step": "dense", "status": "running", "progress": "segment 3 of 7; 1374 frames, 0.03 s/frame"})
assert v["detail"] == "segment 3 of 7" and v["state"] == "in progress"
rep = {"practice_plan": [], "top_issues": [{"title": "Standing up", "fix": "Stay low", "drills": ["a", "b", "c"]},
                                          {"title": "Push", "drills": ["d"]}]}
items = planner.practice_items(rep)
assert [i["drill"] for i in items] == ["a", "b", "d"] and items[0]["days"] == "Mon, Thu" and items[2]["days"] == "Tue, Fri"
assert planner.practice_items({"practice_plan": [{"drill": "x"}]}) == [{"drill": "x"}]
from app.analyze import _profile_text
pj = _profile_text({"age_group": "junior", "height_cm": 125, "level": "intermediate"})
assert pj.startswith("junior") and "chest level" in pj and "gentler" not in pj, "an intermediate junior gets adult feedback"
assert "gentler" in _profile_text({"age_group": "adult", "level": "beginner"}), "level, not age, softens the judging"
pa = _profile_text({"height_cm": 178})
assert pa.startswith("adult") and "hip level" in pa
c.post("/settings/profile", data={"age_group": "junior", "height_cm": "125", "level": "elite"})
pr = db.one("SELECT age_group, height_cm FROM profiles WHERE user_id = (SELECT id FROM users WHERE email = ?)", main.config.ADMIN_EMAIL)
assert pr == {"age_group": "junior", "height_cm": 125}, pr
assert db.one("SELECT level FROM profiles WHERE user_id = (SELECT id FROM users WHERE email = ?)", main.config.ADMIN_EMAIL)["level"] == "elite"
c.post("/settings/profile", data={"age_group": "toddler", "height_cm": "9999"})
pr = db.one("SELECT age_group, height_cm FROM profiles WHERE user_id = (SELECT id FROM users WHERE email = ?)", main.config.ADMIN_EMAIL)
assert pr == {"age_group": "adult", "height_cm": None}, pr
import time as _t
assert main._default_title("IMG_9314.MOV", _t.time()).startswith("Match on ") and main._default_title("League_vs_Sam.mp4", 0) == "League vs Sam"
import datetime as _dt
n = planner.add_from_report(uid, None, {"practice_plan": [{"days": "Next practice", "drill": "once drill"},
                                                           {"days": "Mon, Thu", "drill": "twice drill"}]})
rows = db.all_("SELECT drill FROM plan_items WHERE user_id = ?", uid)
assert sum(r["drill"] == "once drill" for r in rows) == 1 and sum(r["drill"] == "twice drill" for r in rows) == 4, rows
dup = [{"step": "ai", "status": "failed"}, {"step": "probe", "status": "done"}, {"step": "ai", "status": "done"}]
assert [(j["step"], j["status"]) for j in main._latest_per_step(dup)] == [("probe", "done"), ("ai", "done")]
# keep-running helper: status card for admins; machine controls only from this computer
r = c.get("/admin")
assert r.status_code == 200 and "This computer" in r.text and "Not managed" in r.text
remote2 = TestClient(main.app, base_url="https://mypc.tailnet.ts.net", client=("100.64.0.9", 50011))
remote2.cookies.set("tt_session", c.cookies.get("tt_session"))
assert remote2.get("/admin").status_code == 200 and "only be changed in a browser on the computer" in remote2.get("/admin").text
assert remote2.post("/admin/system/autostart?on=1", headers={"origin": "https://mypc.tailnet.ts.net"}).status_code == 403
assert remote2.post("/admin/system/stop", headers={"origin": "https://mypc.tailnet.ts.net"}).status_code == 403
# sign-in page: the "this computer only" button only on this computer; through tailscale serve an explanation instead
assert "Continue as admin" in c.get("/login").text
tsr = TestClient(main.app, base_url="https://mypc.tailnet.ts.net", client=("127.0.0.1", 50020))
t = tsr.get("/login", headers={"x-forwarded-for": "100.64.0.7"}).text
assert "Continue as admin" not in t and "needs Google sign-in" in t
# stop-gap Tailscale admin sign-in: only the listed account, only through tailscale serve (loopback + .ts.net host)
main.config.TAILSCALE_ADMIN_LOGINS = {"me@example.com"}
main.config.ALLOWED_ORIGINS = sorted(set(main.config.ALLOWED_ORIGINS) | {"https://mypc.tailnet.ts.net"})   # as TT_ALLOWED_ORIGINS
H = {"x-forwarded-for": "100.64.0.7", "origin": "https://mypc.tailnet.ts.net"}
assert "Continue as admin</button>" in tsr.get("/login", headers=dict(H, **{"tailscale-user-login": "me@example.com"})).text
assert "Continue as admin" not in tsr.get("/login", headers=dict(H, **{"tailscale-user-login": "coach@example.com"})).text
assert tsr.post("/login/tailscale", headers=dict(H, **{"tailscale-user-login": "coach@example.com"})).status_code == 403
assert tsr.post("/login/tailscale", headers=H).status_code == 403, "no Tailscale identity, no sign-in"
far = TestClient(main.app, base_url="https://mypc.tailnet.ts.net", client=("192.168.1.50", 50021))
assert far.post("/login/tailscale", headers=dict(H, **{"tailscale-user-login": "me@example.com"})).status_code == 403,     "a client outside Tailscale's addresses (not via tailscale serve) is refused"
via = TestClient(main.app, base_url="https://mypc.tailnet.ts.net", client=("100.101.5.6", 50023))   # as uvicorn reports it
assert "Continue as admin</button>" in via.get("/login", headers=dict(H, **{"tailscale-user-login": "me@example.com"})).text
lo = TestClient(main.app, base_url=LOCAL, client=("127.0.0.1", 50022))
assert lo.post("/login/tailscale", headers={"tailscale-user-login": "me@example.com"}).status_code == 403, "not a .ts.net host"
r = tsr.post("/login/tailscale", headers=dict(H, **{"tailscale-user-login": "me@example.com"}), follow_redirects=False)
assert r.status_code == 303 and tsr.get("/", headers=H, follow_redirects=False).status_code == 200, "signed in as the admin"
main.config.TAILSCALE_ADMIN_LOGINS = set()
assert tsr.post("/login/tailscale", headers=dict(H, **{"tailscale-user-login": "me@example.com"})).status_code == 403, "off when empty"
print("review fixes: ok")
