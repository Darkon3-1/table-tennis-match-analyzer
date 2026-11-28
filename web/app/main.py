"""Web app (M1): login, resumable upload, match status, player selection.

Run (development, this PC only):  python -m uvicorn app.main:app --host 127.0.0.1 --port 8765
from the web/ folder, plus the worker:  python -m app.worker
"""
import json, math, re, shutil, uuid
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware

from . import ai, config, db

oauth = None
if config.GOOGLE_ENABLED:
    from authlib.integrations.starlette_client import OAuth
    oauth = OAuth()
    oauth.register("google", client_id=config.GOOGLE_CLIENT_ID, client_secret=config.GOOGLE_CLIENT_SECRET,
                   server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
                   client_kwargs={"scope": "openid email profile"})

APP_DIR = Path(__file__).resolve().parent
app = FastAPI(title="Table Tennis Match Analyzer", docs_url=None, redoc_url=None, openapi_url=None)
from starlette.middleware.trustedhost import TrustedHostMiddleware


@app.middleware("http")
async def guard(request: Request, call_next):
    """CSRF: state-changing requests must come from our own origins (Origin, else Referer). Also caps body size
    for everything except upload chunks (which have their own cap)."""
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("origin")
        if not origin and request.headers.get("referer"):
            from urllib.parse import urlparse
            r = urlparse(request.headers["referer"]); origin = f"{r.scheme}://{r.netloc}"
        if origin and origin.rstrip("/") not in config.ALLOWED_ORIGINS:
            return JSONResponse({"detail": "cross-site request refused"}, status_code=403)
        cl = request.headers.get("content-length")
        limit = config.CHUNK_BYTES + 1024 if request.url.path.startswith("/api/uploads/") else 1_000_000
        limit = 2 * 1024 ** 2 + 1024 if request.url.path.endswith("/viewer/voice") else limit   # voice notes (routes_viewer)
        if cl and cl.isdigit() and int(cl) > limit:
            return JSONResponse({"detail": "request too large"}, status_code=413)
    return await call_next(request)


app.add_middleware(TrustedHostMiddleware, allowed_hosts=config.ALLOWED_HOSTS)   # blocks DNS rebinding
app.add_middleware(SessionMiddleware, secret_key=config.SESSION_SECRET, same_site="lax",
                   https_only=config.BASE_URL.startswith("https://"), max_age=7 * 86400, session_cookie="tt_session")


@app.middleware("http")
async def security_headers(request: Request, call_next):
    r = await call_next(request)
    r.headers.update({"X-Frame-Options": "DENY", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "same-origin",
                      "Content-Security-Policy": "frame-ancestors 'none'; object-src 'none'; base-uri 'none'"})
    return r
app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")
tpl = Jinja2Templates(directory=APP_DIR / "templates")


def asset(name):
    """/static/<name>?v=<last change>: after an update the browser fetches the new file instead of running a cached
    old one (a stale viewer.js once hid a new feature)."""
    try:
        v = int((APP_DIR / "static" / name).stat().st_mtime)
    except OSError:
        v = 0
    return f"/static/{name}?v={v}"


tpl.env.globals["asset"] = asset
tpl.env.filters["num"] = lambda n: f"{int(n or 0):,}"
tpl.env.filters["tok"] = lambda n: (f"{n / 1e6:.2f}M" if n >= 1e6 else f"{n / 1e3:.1f}k" if n >= 1e4 else f"{int(n or 0):,}")
from . import routes_viewer; routes_viewer.setup(tpl); app.include_router(routes_viewer.router)   # stroke viewer + notes
db.init()
try:
    from . import usage as _usage
    _usage.backfill()                  # usage recorded before the ai_usage table existed (once per match)
    _usage.fill_models()
    _usage.detach_orphans()
except Exception as _e:
    print("usage backfill skipped:", _e)

# 'table' before the picture screen: the confirm screen shows the table outline to confirm (app/table_confirm.py)
def steps_after_confirm(with_opponent):
    """The steps after the confirm screen. With an opponent marked, the opponent's steps run BEFORE rallies and
    serves: who hit first is the strongest evidence of the server (pipeline/points.py; server right 54 of 58 where both
    players were followed, Nov 2026 test)."""
    from .vision import OPP_STEPS
    steps = list(STEPS_AFTER_CONFIRM)
    if with_opponent:
        k = steps.index("rallies_auto")
        steps[k:k] = OPP_STEPS
    return steps


STEPS_BEFORE_SELECT = ["probe", "detect", "purity", "table", "gallery"]
# table/ball/ball_features/racket/rallies_auto/serves (app/vision.py) never block the rest: a failure marks them
# 'skipped'. classify uses the racket path and contact height when they were measured confidently.
STEPS_AFTER_CONFIRM = ["table", "follow", "quality", "dense", "strokes", "table", "ball", "strokes_ball", "ball_features", "racket", "classify",
                       "contact", "tosses", "frames", "rallies_auto", "serves", "summary"]


def user(request: Request):
    uid = request.session.get("uid")
    u = db.one("SELECT * FROM users WHERE id = ? AND invited = 1", uid) if uid else None
    if u and request.session.get("ver", 0) != u["session_ver"]:
        return None                    # signed out everywhere (logout or revoke) since this cookie was issued
    return u


def _sign_in(request, uid):
    request.session.clear()            # never keep anything from before sign-in (session fixation)
    request.session["uid"] = uid
    request.session["ver"] = db.one("SELECT session_ver FROM users WHERE id = ?", uid)["session_ver"]


def _back(request, url, msg):
    """Redirect with an error shown once on the next page. Kept in the (signed) session, never in the URL, so a
    crafted link can't put text such as "paste your API key at ..." on the app's own pages."""
    request.session["err"] = str(msg)[:300]
    return RedirectResponse(url, status_code=303)


def _err(request):
    return request.session.pop("err", None)


def need_user(request: Request):
    u = user(request)
    if not u:
        raise HTTPException(401, "login required")
    return u


def view_match(u, mid):
    """(match, role): 'owner' for the player or an admin; 'coach' for a coach the match is shared with."""
    m = db.one("SELECT * FROM matches WHERE id = ?", mid)
    if not m:
        raise HTTPException(404)
    if m["user_id"] == u["id"] or u["role"] == "admin":
        return m, "owner"
    if db.one("SELECT 1 AS x FROM shares WHERE match_id = ? AND coach_id = ?", mid, u["id"]):
        return m, "coach"
    raise HTTPException(404)


CLIP_SEM = __import__("threading").BoundedSemaphore(2)   # at most 2 clip encodes at once (each is ffmpeg + OpenCV)


def _blurred(m, role, u):
    """Whether this viewer gets everyone except the player blurred: only a coach whose share asks for it
    (the player chooses per share; the player always sees the original)."""
    if role == "owner":
        return False
    s = db.one("SELECT blur FROM shares WHERE match_id = ? AND coach_id = ?", m["id"], u["id"])
    return bool(s is None or s["blur"])


def own_match(u, mid):
    m = db.one("SELECT * FROM matches WHERE id = ?", mid)
    if not m or (m["user_id"] != u["id"] and u["role"] != "admin"):
        raise HTTPException(404)
    return m


from starlette.exceptions import HTTPException as StarletteHTTPException

ERROR_TEXT = {400: "That request didn't make sense to the app.", 403: "You don't have access to this.",
              404: "This page doesn't exist, or the match was deleted.", 410: "This is no longer available.",
              413: "That upload is too large.", 429: "Too much at once: finish what's in progress first."}


@app.exception_handler(StarletteHTTPException)
async def friendly_errors(request: Request, exc):
    if exc.status_code == 401:
        return await to_login(request, exc)
    wants_html = "text/html" in request.headers.get("accept", "") and not request.url.path.startswith("/api/")
    if not wants_html:
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
    detail = exc.detail if isinstance(exc.detail, str) and exc.detail not in ("Not Found", "Bad Request", "Forbidden") else None
    return tpl.TemplateResponse(request, "error.html", {"u": user(request), "code": exc.status_code,
                                                       "text": ERROR_TEXT.get(exc.status_code, "Something went wrong."),
                                                       "detail": detail}, status_code=exc.status_code)


@app.exception_handler(401)
async def to_login(request: Request, exc):
    if request.url.path.startswith("/api/"):
        return JSONResponse({"error": "login required"}, status_code=401)
    return RedirectResponse("/login", status_code=303)


# ---------------------------------------------------------------- login
@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    return tpl.TemplateResponse(request, "login.html", {"dev": config.DEV_LOGIN and _local_request(request),
                                                        "google": config.GOOGLE_ENABLED, "remote": not _local_request(request),
                                                        "ts_admin": _tailscale_admin(request),
                                                        "error": request.query_params.get("e")})


@app.get("/auth/google")
async def google_start(request: Request):
    if not oauth:
        raise HTTPException(404)
    return await oauth.google.authorize_redirect(request, config.BASE_URL + "/auth/google/callback")


@app.get("/auth/google/callback")
async def google_done(request: Request):
    if not oauth:
        raise HTTPException(404)
    try:
        token = await oauth.google.authorize_access_token(request)
    except Exception:
        return RedirectResponse("/login?e=failed", status_code=303)
    info = token.get("userinfo") or {}
    email = (info.get("email") or "").lower()
    if not email or not info.get("email_verified"):
        return RedirectResponse("/login?e=unverified", status_code=303)
    u = db.one("SELECT * FROM users WHERE lower(email) = ?", email)
    if not u and email == config.ADMIN_EMAIL.lower():
        db.run("INSERT INTO users (email, name, role, created) VALUES (?, ?, 'admin', ?)", email, info.get("name"), db.now())
        u = db.one("SELECT * FROM users WHERE lower(email) = ?", email)
    if not u or not u["invited"]:
        return RedirectResponse("/login?e=not_invited", status_code=303)   # invite-only
    db.run("UPDATE users SET name = COALESCE(name, ?) WHERE id = ?", info.get("name"), u["id"])
    db.run("INSERT OR IGNORE INTO profiles (user_id) VALUES (?)", u["id"])
    _sign_in(request, u["id"])
    return RedirectResponse("/", status_code=303)


# ---------------------------------------------------------------- AI provider settings
def _host_id():
    p = config.DATA / "host_id.txt"
    if not p.exists():
        config.DATA.mkdir(parents=True, exist_ok=True)
        p.write_text("urn:uuid:" + str(uuid.uuid4()))
    return p.read_text().strip()


FORWARD_HEADERS = ("x-forwarded-for", "forwarded", "x-real-ip", "tailscale-user-login", "cf-connecting-ip")


def _local_request(request):
    """True only for a browser on this computer talking to the app directly: loopback peer, loopback Host header,
    and no proxy headers (tailscale serve / tunnels connect from 127.0.0.1 too, but add forwarding headers)."""
    peer = request.client.host if request.client else ""
    return (peer in ("127.0.0.1", "::1") and request.url.hostname in ("127.0.0.1", "localhost")
            and not any(h in request.headers for h in FORWARD_HEADERS))


def _tailscale_admin(request):
    """The Tailscale account of a request that came through `tailscale serve` on this computer, if it is allowed to
    sign in as the admin (TT_TAILSCALE_ADMIN_LOGINS). tailscale serve connects from loopback and sets
    Tailscale-User-Login itself (overwriting anything a browser sends); the app only listens on 127.0.0.1, so no
    other machine can reach it without going through Tailscale."""
    login = (request.headers.get("tailscale-user-login") or "").strip().lower()
    peer = request.client.host if request.client else ""
    host = request.url.hostname or ""
    # uvicorn trusts the forwarding headers of a proxy on 127.0.0.1 and reports the forwarded address as the client:
    # through tailscale serve that is the device's Tailscale address (100.64.0.0/10 or fd7a:115c:a1e0::/48)
    import ipaddress
    try:
        ip = ipaddress.ip_address(peer)
        via = ip.is_loopback or ip in ipaddress.ip_network("100.64.0.0/10") or ip in ipaddress.ip_network("fd7a:115c:a1e0::/48")
    except ValueError:
        via = False
    if login and login in config.TAILSCALE_ADMIN_LOGINS and via and host.endswith(".ts.net") \
            and host in config.ALLOWED_HOSTS:
        return login
    return None


def _admin_user():
    u = db.one("SELECT * FROM users WHERE email = ?", config.ADMIN_EMAIL)
    if not u:
        db.run("INSERT INTO users (email, name, role, created) VALUES (?, ?, 'admin', ?)",
               config.ADMIN_EMAIL, "Admin", db.now())
        u = db.one("SELECT * FROM users WHERE email = ?", config.ADMIN_EMAIL)
        db.run("INSERT OR IGNORE INTO profiles (user_id) VALUES (?)", u["id"])
    return u


def _loopback(request):
    return _local_request(request) and request.url.hostname == "127.0.0.1"


def safe_back(back, default):
    """Only same-site relative paths (no //host, no /\\host, no scheme)."""
    from urllib.parse import urlparse
    if not back or not back.startswith("/") or back.startswith("//") or "\\" in back or urlparse(back).netloc:
        return default
    return back


@app.get("/settings/ai", response_class=HTMLResponse)
def ai_settings(request: Request):
    u = need_user(request)
    return tpl.TemplateResponse(request, "ai.html", _ai_ctx(request, u))


def _ai_ctx(request, u):
    c = ai.connection(u["id"])
    models, err = [], _err(request)
    if c:
        try:
            models = ai.model_options(u["id"])
        except Exception as e:
            err = err or str(e)
    chosen = json.loads(c["models"]) if c and c.get("models") else {}
    rec = ai.recommend(models)
    waiting = db.all_("""SELECT id, title, status FROM matches WHERE user_id = ? AND status IN ('failed: ai', 'failed: report', 'measured', 'waiting: monthly limit')
                         ORDER BY created DESC LIMIT 5""", u["id"]) if chosen else []
    return {"u": u, "c": c, "models": models, "chosen": chosen, "rec": rec, "prefilled": not chosen and bool(rec),
            "steps": ai.STEPS, "step_info": ai.STEP_INFO, "loopback": _loopback(request), "error": err,
            "waiting": waiting, "usage": __import__("app.usage", fromlist=["x"]).for_user(u["id"])}


@app.post("/ai/local-link")
def local_link_create(request: Request):
    """Signed in remotely (e.g. Google on the Tailscale address): make a one-time link to open on the PC itself,
    where ChatGPT must be connected (loopback only). Valid 5 minutes, single use."""
    u = need_user(request)
    import secrets
    code = secrets.token_urlsafe(24)
    db.run("DELETE FROM local_links WHERE expires < ?", db.now())
    db.run("INSERT INTO local_links (code, user_id, expires) VALUES (?, ?, ?)", code, u["id"], db.now() + 300)
    return tpl.TemplateResponse(request, "ai.html", {**_ai_ctx(request, u), "local_link":
                                f"http://127.0.0.1:{config.PORT}/ai/local-link/{code}"})


@app.get("/ai/local-link/{code}")
def local_link_use(request: Request, code: str):
    if not _loopback(request):
        raise HTTPException(403, "open this link in a browser on the computer that runs the app")
    row = db.one("SELECT * FROM local_links WHERE code = ? AND expires > ?", code, db.now())
    db.run("DELETE FROM local_links WHERE code = ?", code)
    if not row or not db.one("SELECT 1 AS x FROM users WHERE id = ? AND invited = 1", row["user_id"]):
        raise HTTPException(404, "link expired or already used")
    _sign_in(request, row["user_id"])
    return RedirectResponse("/settings/ai", status_code=303)


@app.get("/ai/chatgpt/start")
def chatgpt_start(request: Request):
    u = need_user(request)
    if not _loopback(request):
        raise HTTPException(400, "open the app at http://127.0.0.1:8765 on the PC to connect your ChatGPT plan")
    import base64, hashlib, secrets, urllib.parse
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    state, nonce = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
    c = ai.connection(u["id"])
    client_id = c["client_id"] if c and c["kind"] == "chatgpt_plan" and c["client_id"] else "dynamic_agent_client"
    request.session["siwc"] = {"verifier": verifier, "state": state, "client_id": client_id,
                               "redirect": f"http://127.0.0.1:{request.url.port}/auth/callback"}
    q = {"client_id": client_id, "ext_agent_host_id": _host_id(), "response_type": "code",
         "redirect_uri": request.session["siwc"]["redirect"],
         "scope": "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct",
         "resource": ai.RESOURCE, "state": state, "nonce": nonce,
         "code_challenge_method": "S256", "code_challenge": challenge}
    if client_id == "dynamic_agent_client":
        q["agent_name_hint"] = "Table Tennis Match Analyzer"
    return RedirectResponse(f"{ai.AUTH}/authorize?" + urllib.parse.urlencode(q), status_code=303)


@app.get("/auth/callback")
def chatgpt_callback(request: Request):
    u = need_user(request)
    p = request.session.pop("siwc", None)
    qp = request.query_params
    if not p or qp.get("state") != p["state"] or not qp.get("code"):
        return _back(request, "/settings/ai", "sign-in did not complete")
    issued = qp.get("client_id") or p["client_id"]
    if p["client_id"] != "dynamic_agent_client" and issued != p["client_id"]:
        return _back(request, "/settings/ai", "unexpected client id")   # docs: reject a different id
    import httpx
    r = httpx.post(f"{ai.AUTH}/oauth/token", timeout=30, data={
        "grant_type": "authorization_code", "client_id": issued, "code": qp["code"],
        "code_verifier": p["verifier"], "redirect_uri": p["redirect"], "resource": ai.RESOURCE})
    if r.status_code != 200:
        return _back(request, "/settings/ai", "token exchange failed")
    try:
        ai.store_plan_tokens(u["id"], issued, r.json())
    except ai.AIError as e:
        return _back(request, "/settings/ai", e)
    return RedirectResponse("/settings/ai", status_code=303)


@app.post("/settings/ai/key")
def ai_key(request: Request, key: str = Form(...)):
    u = need_user(request)
    key = key.strip()
    if not re.fullmatch(r"sk-[A-Za-z0-9_\-]{20,}", key):
        raise HTTPException(400, "that doesn't look like an OpenAI API key")
    _revoke_plan(u["id"])
    ai.store_api_key(u["id"], key)
    return RedirectResponse("/settings/ai", status_code=303)


@app.post("/settings/ai/models")
async def ai_models(request: Request):
    u = need_user(request)
    form = await request.form()
    chosen = {s: str(form.get(s))[:100] for s in ai.STEPS if form.get(s)}
    db.run("UPDATE ai_connections SET models = ? WHERE user_id = ?", db.jdump(chosen), u["id"])
    return RedirectResponse("/settings/ai", status_code=303)


def _revoke_plan(uid):
    c = ai.connection(uid)
    if c and c["kind"] == "chatgpt_plan":
        try:
            import httpx
            from . import secrets_store
            meta = httpx.get("https://auth.openai.com/.well-known/openid-configuration", timeout=15).json()
            httpx.post(meta["revocation_endpoint"], timeout=15, data={
                "token": secrets_store.dec(c["secret_enc"]), "token_type_hint": "refresh_token", "client_id": c["client_id"]})
        except Exception:
            pass


@app.post("/settings/ai/disconnect")
def ai_disconnect(request: Request):
    u = need_user(request)
    c = ai.connection(u["id"])
    if c and c["kind"] == "chatgpt_plan":
        try:   # revoke the refresh token (best effort)
            import httpx
            meta = httpx.get("https://auth.openai.com/.well-known/openid-configuration", timeout=15).json()
            from . import secrets_store
            httpx.post(meta["revocation_endpoint"], timeout=15, data={
                "token": secrets_store.dec(c["secret_enc"]), "token_type_hint": "refresh_token", "client_id": c["client_id"]})
        except Exception:
            pass
    db.run("DELETE FROM ai_connections WHERE user_id = ?", u["id"])
    return RedirectResponse("/settings/ai", status_code=303)


# ---------------------------------------------------------------- admin: invitations
@app.get("/admin", response_class=HTMLResponse)
def admin_page(request: Request):
    u = need_user(request)
    if u["role"] != "admin":
        raise HTTPException(404)
    users = db.all_("SELECT id, email, name, role, invited FROM users ORDER BY created")
    from .routes_system import status as _system_status
    return tpl.TemplateResponse(request, "admin.html", {"u": u, "users": users, "system": _system_status(),
                                                        "here": _local_request(request), "error": _err(request)})


@app.post("/admin/invite")
def admin_invite(request: Request, email: str = Form(...), role: str = Form("player")):
    u = need_user(request)
    if u["role"] != "admin" or role not in ("player", "coach", "admin"):
        raise HTTPException(404)
    email = email.strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise HTTPException(400, "invalid email")
    db.run("INSERT INTO users (email, role, created) VALUES (?, ?, ?) ON CONFLICT(email) DO UPDATE SET invited = 1, role = excluded.role",
           email, role, db.now())
    return RedirectResponse("/admin", status_code=303)


@app.post("/admin/revoke")
def admin_revoke(request: Request, uid: int = Form(...)):
    u = need_user(request)
    if u["role"] != "admin" or uid == u["id"]:
        raise HTTPException(404)
    db.run("UPDATE users SET invited = 0, session_ver = session_ver + 1 WHERE id = ?", uid)
    return RedirectResponse("/admin", status_code=303)


@app.post("/login/dev")
def login_dev(request: Request):
    if not config.DEV_LOGIN or not _local_request(request):
        raise HTTPException(403, "development login is only available on this computer")
    _sign_in(request, _admin_user()["id"])
    return RedirectResponse("/", status_code=303)


@app.post("/login/tailscale")
def login_tailscale(request: Request):
    """Stop-gap admin sign-in through Tailscale for the accounts in TT_TAILSCALE_ADMIN_LOGINS (see _tailscale_admin)."""
    if not _tailscale_admin(request):
        raise HTTPException(403, "this Tailscale account may not sign in here")
    _sign_in(request, _admin_user()["id"])
    return RedirectResponse("/", status_code=303)


@app.post("/logout")
def logout(request: Request):
    u = user(request)
    if u:                              # a copied cookie stops working too
        db.run("UPDATE users SET session_ver = session_ver + 1 WHERE id = ?", u["id"])
    request.session.clear()
    return RedirectResponse("/login", status_code=303)


# ---------------------------------------------------------------- pages
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    u = need_user(request)
    ms = db.all_("SELECT * FROM matches WHERE user_id = ? ORDER BY created DESC", u["id"])
    if u["role"] == "coach" and not ms and request.query_params.get("own") != "1":
        return RedirectResponse("/coach", status_code=303)   # a coach starts on what was shared (no player made for them)
    from . import players
    pls = players.list_for(u["id"])                    # own player first: the upload default
    names = {p["id"]: p["name"] for p in pls}
    for m in ms:
        m["player_id"] = m.get("player_id") if m.get("player_id") in names else pls[0]["id"]
        m["player_name"] = names[m["player_id"]]
    pf = players.get_owned(u["id"], request.query_params.get("player"))   # filter: one player's matches
    if pf:
        ms = [m for m in ms if m["player_id"] == pf["id"]]
    return tpl.TemplateResponse(request, "home.html", {"u": u, "matches": [_card(m) for m in ms],
                                                       "players": pls, "pf": pf})


def _default_title(filename, when):
    """'IMG_9314.MOV' -> 'Match on 18 Nov 2026'; other names lose the extension and underscores."""
    import datetime
    stem = re.sub(r"\.[A-Za-z0-9]{2,4}$", "", filename or "").strip()
    if not stem or re.fullmatch(r"(?i)(img|vid|mvi|pxl|dsc|dji|gopr|gh\d*|mov|video|clip)[_\- ]?\d*[_\-\w]*", stem):
        return "Match on " + datetime.datetime.fromtimestamp(when).strftime("%d %b %Y").lstrip("0")
    return re.sub(r"[_]+", " ", stem)[:120]


@app.post("/matches/{mid}/title")
def rename_match(request: Request, mid: int, title: str = Form(...)):
    u = need_user(request)
    own_match(u, mid)
    title = " ".join(title.split())[:120]
    if not title:
        return _back(request, f"/matches/{mid}", "the title can't be empty")
    db.run("UPDATE matches SET title = ? WHERE id = ?", title, mid)
    return RedirectResponse(f"/matches/{mid}", status_code=303)


def _card(m):
    """What a match card on the home page shows: date, score, stroke count, top issue and a thumbnail time."""
    import datetime
    from . import matchinfo
    c = dict(m, date=datetime.datetime.fromtimestamp(m["created"]).strftime("%d %b %Y").lstrip("0"),
             games=matchinfo.info(m["id"])["games"], strokes=None, top=None, n_issues=0, thumb=None, watch=0)
    run = Path(m["run_dir"]) if m["run_dir"] else None
    try:
        if run and (run / "strokes.json").exists():
            strokes = json.loads((run / "strokes.json").read_text())
            c["strokes"] = len(strokes)
            allowed = _allowed_times(m, "owner")
            times = [round(s["t"], 2) for s in strokes if round(s["t"], 2) in allowed]
            if m["status"] == "reported" and (run / "report.json").exists():
                r = json.loads((run / "report.json").read_text(encoding="utf-8"))
                issues = r.get("top_issues", [])
                c["n_issues"] = len(issues)
                if issues:
                    c["top"] = issues[0].get("title")
                    times = [t for t in (round(float(x), 2) for x in issues[0].get("times", [])) if t in allowed] + times
                else:
                    from .report import aggregate
                    c["watch"] = len(aggregate(run, m["id"])["seen_few"])
            if times and not m["video_deleted"]:
                c["thumb"] = times[0]
    except Exception:
        pass                               # a card must never break the home page
    return c


@app.get("/matches/{mid}", response_class=HTMLResponse)
def match_page(request: Request, mid: int):
    u = need_user(request)
    m = own_match(u, mid)
    jobs = db.all_("SELECT * FROM jobs WHERE match_id = ? ORDER BY id", mid)
    run = Path(m["run_dir"])
    gallery = json.loads((run / "gallery.json").read_text()) if (run / "gallery.json").exists() else None
    similar = json.loads((run / "similar.json").read_text()) if (run / "similar.json").exists() else None
    quality = json.loads((run / "quality.json").read_text()) if (run / "quality.json").exists() else None
    gaps = None
    gp = run / "coverage_gaps.json"
    if gp.exists() and gallery and not m.get("video_deleted") and not (m["status"] or "").startswith(("awaiting", "running")):
        g = json.loads(gp.read_text())
        by_n = {c["n"]: c for c in gallery}
        if g.get("gaps") and g.get("cards"):
            gaps = {"gaps": g["gaps"], "cards": [by_n[n] for n in g["cards"] if n in by_n]}
    chosen, tables = None, None
    if m["status"] == "awaiting_confirm":
        tables = table_confirm.shots(m)
    if m["status"] == "awaiting_confirm" and gallery:
        # the picks from the picture screen, so a wrong one can still be changed before the analysis starts
        mine, opp = set(json.loads(m["player_tracks"] or "[]")), set(json.loads(m.get("opp_tracks") or "[]"))
        ids = lambda g: set(g.get("tids") or [g["tid"]])
        chosen = [dict(g, current="me" if ids(g) & mine else "opp") for g in gallery if ids(g) & (mine | opp)]
        if similar:                     # one choice per person: a pick is not offered again as a look-alike
            similar = [x for x in similar if x["tid"] not in mine | opp]
    from . import matchinfo
    from . import usage
    return tpl.TemplateResponse(request, "match.html", {"u": u, "m": m, "jobs": jobs, "gallery": gallery,
                                                        "jobv": [_job_view(j, run) for j in _latest_per_step(jobs)],
                                                        "mu": usage.for_match(mid),
                                                        "similar": similar, "chosen": chosen, "gaps": gaps, "tables": tables, "info": matchinfo.info(mid),
                                                        "quality": quality,
                                                        "opp_tags": matchinfo.OPP_TAGS,
                                                        "error": _err(request)})


@app.get("/matches/{mid}/file/{name}")
def match_file(request: Request, mid: int, name: str):
    """Serve a generated image of this match (whitelisted names only; never the original video)."""
    u = need_user(request)
    m = own_match(u, mid)
    if re.fullmatch(r"s_\d+\.\d\d\.jpg", name):
        p = Path(m["run_dir"]) / "frames" / name
    elif re.fullmatch(r"(gallery|cand)\.jpg", name):
        p = Path(m["run_dir"]) / name
    else:
        raise HTTPException(404)
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p)


@app.get("/camera", response_class=HTMLResponse)
def camera_guide(request: Request):
    return tpl.TemplateResponse(request, "camera.html", {"u": user(request)})


@app.get("/matches/{mid}/strokes", response_class=HTMLResponse)
def strokes_page(request: Request, mid: int):
    u = need_user(request)
    m = own_match(u, mid)
    run = Path(m["run_dir"])
    if not (run / "measurements.json").exists():
        return RedirectResponse(f"/matches/{mid}", status_code=303)
    meas = json.loads((run / "measurements.json").read_text())
    S = json.loads((run / "strokes.json").read_text())
    C = {c["t"]: c for c in json.loads((run / "classes.json").read_text())}
    from . import matchinfo
    skip, fixes = matchinfo.excluded_times(mid), matchinfo.type_fixes(mid)
    corr = {round(c["t"], 2): c["kind"] for c in matchinfo.corrections(mid) if c["t"] is not None}
    rows = []
    for s in S:
        c = C.get(s["t"], {}); mc = s["measures"].get("contact") or {}; mf = s["measures"].get("finish") or {}
        rows.append({"t": s["t"], "side": c.get("side"), "family": c.get("family"), "conf": c.get("conf"),
                     "needs_ai": c.get("needs_ai"), "elbow_c": mc.get("elbow_deg"), "elbow_f": mf.get("elbow_deg"),
                     "thigh_r": s["ready"].get("thigh_deg"), "trunk_r": s["ready"].get("trunk_deg"),
                     "corr": corr.get(round(s["t"], 2)), "fixed": fixes.get(round(s["t"], 2))})
    return tpl.TemplateResponse(request, "strokes.html", {"u": u, "m": m, "meas": meas, "rows": rows})


@app.get("/matches/{mid}/report", response_class=HTMLResponse)
def report_page(request: Request, mid: int):
    u = need_user(request)
    m, role = view_match(u, mid)
    if role == "coach":
        return RedirectResponse(f"/coach/matches/{mid}", status_code=303)
    if m.get("kind") == "training":                     # a training session has its own report (routes_training.py)
        return RedirectResponse(f"/matches/{mid}/training", status_code=303)
    p = Path(m["run_dir"]) / "report.json"
    if not p.exists():
        return RedirectResponse(f"/matches/{mid}", status_code=303)
    coaches = db.all_("SELECT id, email, name FROM users WHERE role = 'coach' AND invited = 1 ORDER BY email")
    shared = {r["coach_id"]: r["blur"] for r in db.all_("SELECT coach_id, blur FROM shares WHERE match_id = ?", mid)}
    fb = db.all_("""SELECT f.*, u.email, u.name FROM coach_feedback f JOIN users u ON u.id = f.coach_id
                    WHERE f.match_id = ? ORDER BY f.created""", mid)
    by_rule = {}
    for f in fb:
        by_rule.setdefault(f["rule"], []).append(f)
    from .progress import _active_focus
    focus = {f["rule"] for f in _active_focus(m)}       # the focus list of the match's player
    r = json.loads(p.read_text(encoding="utf-8"))
    from . import planner
    r["practice_plan"] = planner.practice_items(r)      # falls back to the top issues' drills
    try:                                                # code-only, from the stored AI results: no AI usage
        from .report import aggregate
        agg = aggregate(Path(m["run_dir"]), mid)
        few = {"found": agg["seen_few"], "strokes": agg["judged_strokes"]}
    except Exception:
        few = {"found": [], "strokes": None}
    return tpl.TemplateResponse(request, "report.html", {"u": u, "m": m, "r": r,
                                                         "coaches": coaches, "shared": shared, "fb": by_rule,
                                                         "focus": focus, "wrong": __import__("app.matchinfo", fromlist=["x"]).wrong_findings(mid),
                                                         "card": _card(m), "mu": __import__("app.usage", fromlist=["x"]).for_match(mid),
                                                         "few": few})


@app.get("/matches/{mid}/chat", response_class=HTMLResponse)
def chat_page(request: Request, mid: int, rule: str):
    u = need_user(request)
    m = own_match(u, mid)
    from . import chat
    if not (Path(m["run_dir"]) / "report.json").exists():
        return RedirectResponse(f"/matches/{mid}", status_code=303)
    ctx, _ = chat.context(m, rule)
    if ctx is None:
        raise HTTPException(404)
    return tpl.TemplateResponse(request, "chat.html", {"u": u, "m": m, "rule": rule, "f": ctx["finding"],
                                                       "msgs": chat.load(mid, u["id"], rule),
                                                       "error": _err(request)})


@app.post("/matches/{mid}/chat")
def chat_ask(request: Request, mid: int, rule: str = Form(...), q: str = Form(...)):
    u = need_user(request)
    m = own_match(u, mid)
    from . import chat
    import urllib.parse
    try:
        chat.ask(m, u["id"], rule, q.strip())
    except ai.AIError as e:
        return _back(request, f"/matches/{mid}/chat?rule={urllib.parse.quote(rule)}", e)
    return RedirectResponse(f"/matches/{mid}/chat?rule={urllib.parse.quote(rule)}#end", status_code=303)


@app.post("/matches/{mid}/share")
def share(request: Request, mid: int, coach_id: int = Form(...), blur: int = Form(0)):
    u = need_user(request)
    m = own_match(u, mid)
    c = db.one("SELECT * FROM users WHERE id = ? AND role = 'coach' AND invited = 1", coach_id)
    if not c:
        raise HTTPException(400, "not a coach")
    new = not db.one("SELECT 1 AS x FROM shares WHERE match_id = ? AND coach_id = ?", mid, coach_id)
    db.run("""INSERT INTO shares (match_id, coach_id, created, blur) VALUES (?, ?, ?, ?)
              ON CONFLICT(match_id, coach_id) DO UPDATE SET blur = excluded.blur""", mid, coach_id, db.now(), 1 if blur else 0)
    if new:
        __import__("app.notify", fromlist=["x"]).shared(m, u, coach_id)     # tell the coach (app/notify.py)
    return RedirectResponse(f"/matches/{mid}/report#share", status_code=303)


@app.post("/matches/{mid}/unshare")
def unshare(request: Request, mid: int, coach_id: int = Form(...)):
    u = need_user(request)
    own_match(u, mid)
    db.run("DELETE FROM shares WHERE match_id = ? AND coach_id = ?", mid, coach_id)
    return RedirectResponse(f"/matches/{mid}/report#share", status_code=303)


@app.get("/coach", response_class=HTMLResponse)
def coach_home(request: Request):
    u = need_user(request)
    rows = db.all_("""SELECT m.id, m.title, m.created, m.status, p.email, p.name, s.created AS shared
                      FROM shares s JOIN matches m ON m.id = s.match_id JOIN users p ON p.id = m.user_id
                      WHERE s.coach_id = ? ORDER BY s.created DESC""", u["id"])
    return tpl.TemplateResponse(request, "coach_home.html", {"u": u, "rows": rows})


@app.get("/coach/matches/{mid}", response_class=HTMLResponse)
def coach_report(request: Request, mid: int):
    u = need_user(request)
    m, role = view_match(u, mid)
    p = Path(m["run_dir"]) / "report.json"
    if not p.exists():
        raise HTTPException(404)
    from .report import RULES
    r = json.loads(p.read_text(encoding="utf-8"))
    player = db.one("SELECT email, name FROM users WHERE id = ?", m["user_id"])
    player["name"] = __import__("app.players", fromlist=["x"]).for_match(m)["name"]   # who is playing, not the account
    mine = {f["rule"]: f for f in db.all_("SELECT * FROM coach_feedback WHERE match_id = ? AND coach_id = ?", mid, u["id"])}
    rules = {i["rule"]: RULES.get(i["rule"], {}).get("fields", {}) for i in r.get("top_issues", []) + r.get("other_findings", [])}
    return tpl.TemplateResponse(request, "coach_report.html", {"u": u, "m": m, "r": r, "player": player,
                                                               "mine": mine, "rules": rules, "role": role,
                                                               "blur": _blurred(m, role, u)})


@app.post("/coach/matches/{mid}/feedback")
def coach_feedback(request: Request, mid: int, rule: str = Form(...), verdict: str = Form(""), comment: str = Form("")):
    u = need_user(request)
    m, role = view_match(u, mid)
    if role != "coach" and u["role"] != "admin":
        raise HTTPException(403, "only coaches give feedback")
    if verdict not in ("", "confirm", "reject", "unsure") or len(comment) > 2000 \
            or not re.fullmatch(r"[A-Z]{2,4}-[DG]?\d+[a-z]?|_overall", rule):
        raise HTTPException(400)
    db.run("""INSERT INTO coach_feedback (match_id, coach_id, rule, verdict, comment, created) VALUES (?, ?, ?, ?, ?, ?)
              ON CONFLICT(match_id, coach_id, rule) DO UPDATE SET verdict = excluded.verdict, comment = excluded.comment,
              created = excluded.created""", mid, u["id"], rule, verdict or None, comment.strip() or None, db.now())
    if verdict or comment.strip():
        __import__("app.notify", fromlist=["x"]).coach_feedback(m, u, rule, verdict)   # tell the player (app/notify.py)
    return RedirectResponse(f"/coach/matches/{mid}#{rule}", status_code=303)


@app.get("/progress", response_class=HTMLResponse)
def progress_page(request: Request):
    u = need_user(request)
    from . import players, progress
    from .report import RULES
    pl, pls = players.pick(u["id"], request.query_params.get("player")), players.list_for(u["id"])   # per player
    cond, args = players.where("player_id", pl)
    focus = db.all_(f"SELECT * FROM focus_items WHERE user_id = ? AND {cond} ORDER BY status, created", u["id"], *args)
    hist = progress.history(u["id"], pl)
    with_training = request.query_params.get("training") == "1"     # training sessions only when asked for
    n_training = sum(1 for h in hist if h.get("kind") == "training")
    hist = [h for h in hist if with_training or h.get("kind") != "training"]
    rules = [f["rule"] for f in focus if f["status"] == "active"]
    for h in hist:   # recurring top issues too
        for k, v in h["data"]["rules"].items():
            if k not in rules and v.get("hits", 0) >= 3 and len(rules) < 8:
                rules.append(k)
    series = {r: [h["data"]["rules"].get(r, {}).get("share") for h in hist] for r in rules}
    meas = {k: [h["data"]["measurements"].get(k) for h in hist] for k in ("share_tall", "free_arm_low")}
    spark = {k: progress.sparkline(v) for k, v in list(series.items()) + list(meas.items())}
    charts = {k: progress.chart(v, [h["title"] for h in hist]) for k, v in series.items()}
    titles = {r: RULES.get(r, {}).get("title", r) for r in set(rules) | {f["rule"] for f in focus}}
    return tpl.TemplateResponse(request, "progress.html", {"u": u, "focus": focus, "hist": hist, "rules": rules,
                                                           "series": series, "meas": meas, "spark": spark,
                                                           "titles": titles, "max_focus": progress.MAX_FOCUS,
                                                           "charts": charts, "pl": pl, "players": pls,
                                                           "with_training": with_training, "n_training": n_training})


@app.post("/focus/add")
def focus_add(request: Request, rule: str = Form(...), note: str = Form(""), back: str = Form(""),
              player: str = Form("")):
    u = need_user(request)
    from . import players, progress
    from .report import RULES
    if rule not in RULES:
        raise HTTPException(400, "unknown rule")
    pl = players.pick(u["id"], player)                 # each player has their own focus list
    cond, args = players.where("player_id", pl)
    active = db.all_(f"SELECT rule FROM focus_items WHERE user_id = ? AND status = 'active' AND {cond}", u["id"], *args)
    if rule not in {a["rule"] for a in active}:
        if len(active) >= progress.MAX_FOCUS:
            raise HTTPException(409, f"the focus list already has {progress.MAX_FOCUS} items: finish or remove one first")
        db.run("INSERT INTO focus_items (user_id, rule, note, created, player_id) VALUES (?, ?, ?, ?, ?)",
               u["id"], rule, note.strip()[:300] or None, db.now(), pl["id"])
    return RedirectResponse(safe_back(back, f"/progress?player={pl['id']}"), status_code=303)


@app.post("/focus/{fid}/{action}")
def focus_change(request: Request, fid: int, action: str):
    u = need_user(request)
    f = db.one("SELECT * FROM focus_items WHERE id = ? AND user_id = ?", fid, u["id"])
    if not f or action not in ("done", "remove", "reopen"):
        raise HTTPException(404)
    if action == "remove":
        db.run("DELETE FROM focus_items WHERE id = ?", fid)
    elif action == "done":
        db.run("UPDATE focus_items SET status = 'achieved', closed = ? WHERE id = ?", db.now(), fid)
    else:
        db.run("UPDATE focus_items SET status = 'active', closed = NULL WHERE id = ?", fid)
    return RedirectResponse(f"/progress?player={f['player_id']}" if f.get("player_id") else "/progress", status_code=303)


@app.post("/matches/{mid}/info")
async def match_info_save(request: Request, mid: int):
    u = need_user(request)
    own_match(u, mid)
    from . import matchinfo
    form = await request.form()
    try:
        games = matchinfo.parse_games(str(form.get("games", "")))
    except ValueError:
        return _back(request, f"/matches/{mid}#score", "games look wrong: use e.g. 11-8, 9-11, 11-6")
    matchinfo.save_info(mid, str(form.get("opponent", "")), form.getlist("tags"), games, str(form.get("notes", "")))
    return RedirectResponse(f"/matches/{mid}#score", status_code=303)


@app.get("/matches/{mid}/rallies", response_class=HTMLResponse)
def rallies_page(request: Request, mid: int):
    u = need_user(request)
    m = own_match(u, mid)
    from . import matchinfo
    return tpl.TemplateResponse(request, "rallies.html", {"u": u, "m": m, "rallies": matchinfo.rallies(m)})


@app.post("/matches/{mid}/rallies/{idx}")
def rally_outcome(request: Request, mid: int, idx: int, outcome: str = Form(...)):
    u = need_user(request)
    own_match(u, mid)
    if outcome == "clear":
        db.run("DELETE FROM rally_outcomes WHERE match_id = ? AND idx = ?", mid, idx)
    elif outcome in ("won", "lost"):
        db.run("INSERT INTO rally_outcomes (match_id, idx, outcome) VALUES (?, ?, ?) ON CONFLICT(match_id, idx) "
               "DO UPDATE SET outcome = excluded.outcome", mid, idx, outcome)
    else:
        raise HTTPException(400)
    if request.headers.get("x-requested-with") == "fetch":
        return {"ok": True}
    return RedirectResponse(f"/matches/{mid}/rallies#r{idx}", status_code=303)


@app.post("/matches/{mid}/correct")
def correct(request: Request, mid: int, kind: str = Form(...), t: float | None = Form(None),
            rule: str | None = Form(None), value: str = Form(""), back: str = Form("")):
    u = need_user(request)
    m = own_match(u, mid)
    from . import matchinfo
    from .report import RULES
    if kind not in matchinfo.CORR_KINDS:
        raise HTTPException(400)
    if kind == "serve_check":                     # the player's answer for one row of the serve table
        rows = (json.loads((Path(m["run_dir"]) / "serves.json").read_text()).get("serves", [])
                if (Path(m["run_dir"]) / "serves.json").exists() else [])
        if t is None or not any(abs(s["t"] - t) < 0.01 for s in rows) or \
                (value not in matchinfo.SERVE_CHECKS and value != "__undo__"):
            raise HTTPException(400)
        db.run("DELETE FROM corrections WHERE match_id = ? AND kind = 'serve_check' AND abs(t - ?) < 0.01", mid, t)
        if value != "__undo__":
            db.run("INSERT INTO corrections (match_id, user_id, t, kind, value, created) VALUES (?, ?, ?, ?, ?, ?)",
                   mid, u["id"], round(t, 3), kind, value, db.now())
    elif kind == "finding_wrong":
        if rule not in RULES:
            raise HTTPException(400)
        db.run("DELETE FROM corrections WHERE match_id = ? AND kind = 'finding_wrong' AND rule = ?", mid, rule)
        if value != "__undo__":
            db.run("INSERT INTO corrections (match_id, user_id, rule, kind, value, created) VALUES (?, ?, ?, ?, ?, ?)",
                   mid, u["id"], rule, kind, value.strip()[:500] or None, db.now())
    else:
        known = {round(x["t"], 2) for x in json.loads((Path(m["run_dir"]) / "strokes.json").read_text())}
        if t is None or round(t, 2) not in known:
            raise HTTPException(400)
        if kind == "type" and value not in {f"{a} {b}" for a in ("FH", "BH") for b in
                                            ("serve", "push", "flick", "drive", "loop", "block", "counter", "smash", "lob", "chop")}:
            raise HTTPException(400)
        db.run("DELETE FROM corrections WHERE match_id = ? AND t = ? AND kind IN ('not_stroke', 'not_me', 'type')", mid, t)
        if value != "__undo__":
            db.run("INSERT INTO corrections (match_id, user_id, t, kind, value, created) VALUES (?, ?, ?, ?, ?, ?)",
                   mid, u["id"], t, kind, value or None, db.now())
    if request.headers.get("x-requested-with") == "fetch":
        return {"ok": True}
    return RedirectResponse(safe_back(back, f"/matches/{mid}/strokes"),
                            status_code=303)


@app.post("/matches/{mid}/rerun/{what}")
def rerun(request: Request, mid: int, what: str):
    """Re-run the report (cheap: text only) or the AI judging + report (after stroke-type corrections)."""
    u = need_user(request)
    m = own_match(u, mid)
    steps = {"report": ["report"], "analysis": ["ai", "report"]}.get(what)
    if steps and m["status"] in ("failed: ai", "failed: report"):
        return _retry_failed(request, m)        # carry on from the step that failed
    if steps and m["status"] == "waiting: monthly limit":
        return RedirectResponse(f"/matches/{mid}#budget", status_code=303)   # the match page offers the choice
    if not steps or m["status"] not in ("reported", "analysed", "measured"):
        raise HTTPException(400)
    if not _ai_ready_or_none(m):
        return _back(request, "/settings/ai", NEED_MODELS)
    if db.one("SELECT 1 AS x FROM jobs WHERE match_id = ? AND status IN ('queued', 'running')", mid):
        return RedirectResponse(f"/matches/{mid}", status_code=303)
    t = db.now()
    jid = db.run("INSERT INTO jobs (match_id, step, created, updated) VALUES (?, ?, ?, ?)", mid, steps[0], t, t)
    __import__("app.budget", fromlist=["x"]).gate(jid)    # over the monthly AI limit: waits for the player's choice
    return RedirectResponse(f"/matches/{mid}", status_code=303)


@app.post("/matches/{mid}/retry")
def retry(request: Request, mid: int):
    """Owner retries a failed step: it and the steps blocked behind it are queued again (steps resume their work)."""
    u = need_user(request)
    return _retry_failed(request, own_match(u, mid))


NEED_MODELS = ("Choose a model for each step below (classify, judge, report), save, then press Retry or "
               "Analyse with AI on the match page.")


def _ai_ready_or_none(m):
    """The AI steps only make sense once the player has connected an AI and chosen a model for each step."""
    from .worker import ai_ready
    return ai_ready(m["user_id"])


def _retry_failed(request, m):
    mid = m["id"]
    f = db.one("SELECT id, step FROM jobs WHERE match_id = ? AND status = 'failed' ORDER BY id LIMIT 1", mid)
    if not f or not (m["status"] or "").startswith("failed"):
        return RedirectResponse(f"/matches/{mid}", status_code=303)
    if f["step"] in ("ai", "report") and not _ai_ready_or_none(m):
        return _back(request, "/settings/ai", NEED_MODELS)
    t = db.now()
    with db.conn() as c:
        c.execute("UPDATE jobs SET status = 'queued', progress = NULL, worker = NULL, updated = ? WHERE match_id = ? "
                  "AND id >= ? AND status IN ('failed', 'blocked')", (t, mid, f["id"]))
        c.execute("UPDATE matches SET status = 'processing' WHERE id = ? AND status = ?", (mid, m["status"]))
    __import__("app.budget", fromlist=["x"]).gate(f["id"])   # a retried AI step respects the monthly AI limit too
    return RedirectResponse(f"/matches/{mid}", status_code=303)


@app.get("/matches/{mid}/print", response_class=HTMLResponse)
def report_print(request: Request, mid: int):
    u = need_user(request)
    m, role = view_match(u, mid)
    if not (Path(m["run_dir"]) / "report.json").exists():
        raise HTTPException(404)
    return tpl.TemplateResponse(request, "print.html", print_context(
        u, m, role, photos=request.query_params.get("photos", "1") != "0",
        sources=request.query_params.get("sources", "1") != "0"))


def print_context(u, m, role, photos=True, sources=True, interactive=False):
    """Everything print.html shows; also used for the interactive report (app/interactive.py)."""
    mid = m["id"]
    p = Path(m["run_dir"]) / "report.json"
    from . import matchinfo
    fb = db.all_("""SELECT f.*, u.email, u.name FROM coach_feedback f JOIN users u ON u.id = f.coach_id
                    WHERE f.match_id = ?""", mid)
    if role == "coach":
        fb = [f for f in fb if f["coach_id"] == u["id"]]      # coaches don't see each other's notes
    by_rule = {}
    for f in fb:
        by_rule.setdefault(f["rule"], []).append(f)
    r = json.loads(p.read_text(encoding="utf-8"))
    prof = __import__("app.players", fromlist=["x"]).for_match(m)
    try:                                                # code-only, from the stored AI results (as on the report page)
        from .report import aggregate
        few = aggregate(Path(m["run_dir"]), mid)["seen_few"]
    except Exception:
        few = []
    if role == "coach":                                 # a coach sees only what the report cites
        few = []
    return {"u": u, "m": m, "r": r, "fb": by_rule, "role": role, "few": few, "log": _stroke_log(m, role),
            "wrong": matchinfo.wrong_findings(mid), "app_url": config.BASE_URL,
            "info": matchinfo.info(mid), "blur": _blurred(m, role, u),
            "player": dict(db.one("SELECT email, name FROM users WHERE id = ?", m["user_id"]), name=prof["name"]),
            "prof": prof, "facts": _print_facts(m, r), "photos": photos, "sources": sources, "interactive": interactive}


def _stroke_log(m, role):
    """Every judged stroke for the PDF's appendix: time, type, the faults seen (rulebook title, possible or not) and
    what was done well. The fundamentals check of the same stroke is merged in. Strokes the player rejected are left
    out; a coach gets none (they only see the strokes the report cites)."""
    if role == "coach":
        return []
    from . import matchinfo
    from .report import RULES
    try:
        res = json.loads((Path(m["run_dir"]) / "ai_results.json").read_text())
    except (OSError, ValueError):
        return []
    skip = matchinfo.excluded_times(m["id"])
    title = lambda rid: (RULES.get(rid) or {}).get("title", rid)
    rows = {}
    for j in res.get("judged", []):
        k = round(j["t"], 2)
        if k in skip:
            continue
        row = rows.setdefault(k, {"t": j["t"], "type": None, "faults": [], "good": [], "unclear": []})
        if j.get("type") and j["type"] != "fundamentals":
            row["type"] = j["type"]
        for f in j.get("faults", []):
            row["faults"].append({"rule": f.get("rule"), "title": title(f.get("rule")),
                                  "possible": f.get("status") == "possible", "evidence": f.get("evidence", "")})
        row["good"] += [title(g.get("rule")) for g in j.get("good", [])]
        row["unclear"] += j.get("not_judgeable", [])
    out = sorted(rows.values(), key=lambda x: x["t"])
    for x in out:
        x["good"] = list(dict.fromkeys(x["good"]))
    return out


def _print_facts(m, r):
    """The numbers on the PDF's cover: time followed, strokes, rallies, serves (who served), games entered, the date and
    the stroke mix judged. Everything is optional: a missing file just leaves its tile out."""
    import datetime
    from . import matchinfo
    run = Path(m["run_dir"])
    cov = r.get("coverage") or r.get("footage") or {}     # reports from before Nov 2026 only have "footage"
    meta = {}
    try:
        meta = json.loads((run / "detect_meta.json").read_text())
    except (OSError, ValueError):
        pass
    out = {"date": datetime.datetime.fromtimestamp(m["created"]).strftime("%d %b %Y").lstrip("0") if m.get("created") else "",
           "followed_s": cov.get("followed_s"), "duration_s": cov.get("duration_s") or meta.get("duration"),
           "confirmed": (cov.get("strokes_found") or 0) - (cov.get("strokes_rejected") or 0) if cov.get("strokes_found") else None,
           "judged": cov.get("strokes_judged") or (r.get("meta") or {}).get("judged_strokes")}
    if out["confirmed"] is None:
        try:                             # older reports: the strokes the AI check kept
            fin = json.loads((run / "classes_final.json").read_text())
            out["confirmed"] = sum(1 for c in fin if c.get("is_stroke") is not False)
        except (OSError, ValueError):
            pass
    if out["followed_s"] is None and (run / "player.jsonl").exists():
        ts = sorted(json.loads(l)["t"] for l in open(run / "player.jsonl", encoding="utf-8") if l.strip())
        rngs, a0 = [], None                # stretches followed (gaps over 2 s split them)
        for i, t in enumerate(ts):
            if a0 is None:
                a0 = t
            if i + 1 == len(ts) or ts[i + 1] - t > 2.0:
                rngs.append((a0, t)); a0 = None
        out["followed_s"] = round(sum(b - a for a, b in rngs), 1)
        cov = dict(cov, followed_ranges=rngs)
    try:
        sv = [s for s in matchinfo.checked_serves(m["id"], json.loads((run / "serves.json").read_text()).get("serves", []))
              if s.get("likely", True)]
        out["serves_you"] = sum(1 for s in sv if s.get("server") == "player")
        out["serves_opp"] = sum(1 for s in sv if s.get("server") == "opponent")
        out["serve_marks"] = [(round(s.get("serve_t", s["t"]), 2), s.get("server")) for s in sv if s.get("server")]
    except (OSError, ValueError):
        pass
    try:
        sc = matchinfo.score_summary(m)
        out.update(rallies=sc.get("rallies_detected"), games_won=sc.get("games_won"), games_lost=sc.get("games_lost"),
                   points_won=sc.get("points_won"), points_lost=sc.get("points_lost"))
    except Exception:
        pass
    out["followed"] = [tuple(x) for x in (cov.get("followed_ranges") or [])]
    mix = {k: v for k, v in ((r.get("meta") or {}).get("judged") or {}).items() if k != "fundamentals" and v}
    out["mix"] = sorted(mix.items(), key=lambda kv: -kv[1])[:8]
    out["mix_max"] = max(mix.values()) if mix else 1
    return out


@app.get("/admin/benchmark.json")
def benchmark_export(request: Request):
    """Accuracy benchmark material: player corrections, coach verdicts, rally outcomes (admin only)."""
    u = need_user(request)
    if u["role"] != "admin":
        raise HTTPException(404)
    return {"corrections": db.all_("SELECT match_id, t, rule, kind, value, created FROM corrections"),
            "coach_verdicts": db.all_("SELECT match_id, rule, verdict, comment, created FROM coach_feedback"),
            "rally_outcomes": db.all_("SELECT * FROM rally_outcomes"),
            "rally_auto_outcomes": db.all_("SELECT * FROM rally_auto_outcomes")}   # confirmed vs suggested (ball rallies)


@app.post("/matches/{mid}/delete")
def match_delete(request: Request, mid: int, confirm: str = Form("")):
    u = need_user(request)
    m = own_match(u, mid)
    if confirm.strip().lower() != "delete":
        return _back(request, f"/matches/{mid}#delete", "type delete to confirm")
    from . import housekeeping
    try:
        housekeeping.delete_match(mid)
    except RuntimeError as e:
        return _back(request, f"/matches/{mid}#delete", e)
    return RedirectResponse("/", status_code=303)


@app.get("/settings/profile", response_class=HTMLResponse)
def profile_page(request: Request):
    need_user(request)
    return RedirectResponse("/players", status_code=303)     # the profile page is now Players (app/routes_players.py)


@app.post("/settings/profile")
async def profile_save(request: Request):
    u = need_user(request)
    f = await request.form()
    pick = lambda k, allowed, d: (str(f.get(k)) if str(f.get(k)) in allowed else d)
    colours = ("", "black", "red", "blue", "green", "pink", "purple")
    keep = str(f.get("keep_days", ""))
    keep_days = int(keep) if keep.isdigit() and 1 <= int(keep) <= 3650 else None
    db.run("INSERT OR IGNORE INTO profiles (user_id) VALUES (?)", u["id"])
    hc = str(f.get("height_cm", "")).strip()
    height = int(hc) if hc.isdigit() and 80 <= int(hc) <= 230 else None
    db.run("""UPDATE profiles SET handedness = ?, grip = ?, fh_rubber = ?, bh_rubber = ?, level = ?, keep_days = ?,
              age_group = ?, height_cm = ? WHERE user_id = ?""",
           pick("handedness", ("right", "left"), "right"), pick("grip", ("shakehand", "penhold"), "shakehand"),
           pick("fh_rubber", colours, "") or None, pick("bh_rubber", colours, "") or None,
           pick("level", tuple(k for k, _ in __import__("app.analyze", fromlist=["x"]).LEVELS), "intermediate"), keep_days,
           pick("age_group", ("adult", "junior"), "adult"), height, u["id"])
    __import__("app.players", fromlist=["x"]).sync_self_from_profile(u["id"])   # the account's own player
    return RedirectResponse("/players?saved=1", status_code=303)


@app.post("/matches/{mid}/plan")
def plan_from_report(request: Request, mid: int):
    u = need_user(request)
    m = own_match(u, mid)
    from . import planner
    rp = Path(m["run_dir"]) / "report.json"
    if not rp.exists():
        raise HTTPException(404)
    n = planner.add_from_report(m["user_id"], mid, json.loads(rp.read_text(encoding="utf-8")))
    pid = __import__("app.players", fromlist=["x"]).for_match(m)["id"]
    return RedirectResponse(f"/plan?added={n}&player={pid}", status_code=303)


@app.get("/plan", response_class=HTMLResponse)
def plan_page(request: Request):
    u = need_user(request)
    from . import planner, players
    pl, pls = players.pick(u["id"], request.query_params.get("player")), players.list_for(u["id"])   # per player
    cond, args = players.where("player_id", pl)
    latest = db.one(f"""SELECT id, title FROM matches WHERE user_id = ? AND status = 'reported' AND dry_run = 0 AND {cond}
                       ORDER BY created DESC LIMIT 1""", u["id"], *args)
    return tpl.TemplateResponse(request, "plan.html", {"u": u, "days": planner.by_day(u["id"], player=pl),
                                                       "added": request.query_params.get("added"), "latest": latest,
                                                       "pl": pl, "players": pls})


@app.post("/plan/{pid}/{action}")
def plan_change(request: Request, pid: int, action: str, note: str = Form("")):
    u = need_user(request)
    it = db.one("SELECT * FROM plan_items WHERE id = ? AND user_id = ?", pid, u["id"])
    if not it or action not in ("done", "undo", "delete", "note"):
        raise HTTPException(404)
    if action == "delete" and it.get("source") == "coach":    # coach drills: done or skipped, never deleted by the player
        raise HTTPException(403, "a drill from your coach can be marked done or skipped, but not deleted")
    if action == "delete":
        db.run("DELETE FROM plan_items WHERE id = ?", pid)
    elif action == "note":
        db.run("UPDATE plan_items SET note = ? WHERE id = ?", note.strip()[:500] or None, pid)
    else:
        db.run("UPDATE plan_items SET done = ? WHERE id = ?", 1 if action == "done" else 0, pid)
    if request.headers.get("x-requested-with") == "fetch":
        return {"ok": True}
    return RedirectResponse(f"/plan{'?player=%d' % it['player_id'] if it.get('player_id') else ''}#d{it['day']}",
                            status_code=303)


@app.get("/plan.ics")
def plan_ics(request: Request):
    u = need_user(request)
    from fastapi.responses import Response
    from . import planner, players
    pl = players.pick(u["id"], request.query_params.get("player"))     # one player's sessions
    return Response(planner.ics(u["id"], pl), media_type="text/calendar",
                    headers={"Content-Disposition": 'attachment; filename="table-tennis-plan.ics"'})


@app.get("/matches/{mid}/clip")
def stroke_clip(request: Request, mid: int, t: float):
    u = need_user(request)
    m, role = view_match(u, mid)
    import sys
    sys.path.insert(0, str(config.PIPELINE))
    from clips import clip, clip_blurred
    if round(t, 2) not in _allowed_times(m, role):
        raise HTTPException(404)   # only clips around detected strokes, never arbitrary parts of the video
    import subprocess
    try:
        # a coach sees everyone except the player blurred only if the player chose that when sharing
        with CLIP_SEM:
            p = clip_blurred(m["run_dir"], t, json.loads(m["player_tracks"])) if _blurred(m, role, u) else clip(m["run_dir"], t)
    except (ValueError, subprocess.CalledProcessError, FileNotFoundError):
        if m.get("video_deleted"):
            raise HTTPException(410, "the uploaded video was deleted (retention); only clips watched before are kept")
        raise HTTPException(404)
    return FileResponse(p, media_type="video/mp4")


MOMENT_SPANS = (3.0, 5.0, 8.0)      # seconds either side of the chosen time


@app.get("/matches/{mid}/moment")
def moment_clip(request: Request, mid: int, t: float, span: float = 3.0):
    """Any moment of the owner's own match, the whole picture (pipeline/clips.moment): for checking serves, the
    opponent's strokes and anything the stroke clips don't cover. Owner only: a coach still gets only the strokes
    the report cites (_allowed_times), never arbitrary parts of the video."""
    u = need_user(request)
    m = own_match(u, mid)
    if not math.isfinite(t) or t < 0 or span not in MOMENT_SPANS:
        raise HTTPException(400, "t must be a time in the video, span 3, 5 or 8 s")
    import subprocess, sys
    sys.path.insert(0, str(config.PIPELINE))
    from clips import moment
    try:
        with CLIP_SEM:
            p = moment(m["run_dir"], t, span, span)
    except (ValueError, subprocess.CalledProcessError, FileNotFoundError, OSError):
        if m.get("video_deleted"):
            raise HTTPException(410, "the uploaded video was deleted (retention)")
        raise HTTPException(404)
    return FileResponse(p, media_type="video/mp4")


@app.get("/matches/{mid}/watch", response_class=HTMLResponse)
def watch_page(request: Request, mid: int, t: float = 0.0, span: float = 3.0, back: str = ""):
    """Watch any moment of the owner's own match: a clip of t +- span seconds, slow motion and frame steps."""
    u = need_user(request)
    m = own_match(u, mid)
    if span not in MOMENT_SPANS:
        span = 3.0
    dur = 0.0
    try:
        dur = float(json.loads((Path(m["run_dir"]) / "detect_meta.json").read_text()).get("duration") or 0)
    except (OSError, ValueError):
        pass
    t = max(0.0, min(t, dur)) if dur else max(0.0, t)
    strokes = sorted(_allowed_times(m, "owner"))
    near = min(strokes, key=lambda x: abs(x - t)) if strokes else None
    fps = 30.0
    try:
        fps = float(json.loads((Path(m["run_dir"]) / "detect_meta.json").read_text()).get("fps") or 30.0)
    except (OSError, ValueError):
        pass
    safe_back = back if back.startswith(f"/matches/{mid}") else f"/matches/{mid}/report"
    return tpl.TemplateResponse(request, "watch.html", {
        "u": u, "m": m, "t": round(t, 2), "span": span, "spans": MOMENT_SPANS, "dur": dur, "fps": fps,
        "start": max(0.0, round(round(t - span, 1), 1)), "stroke_near": near if near is not None and abs(near - t) <= span else None,
        "back": safe_back})


def _allowed_times(m, role):
    """Stroke times that may be shown: detected strokes minus the ones the player rejected ('not me' frames follow
    someone else, who would then be the unblurred person). Coaches only get times cited in the report."""
    from . import matchinfo
    run = Path(m["run_dir"])
    known = {round(s["t"], 2) for s in json.loads((run / "strokes.json").read_text())} - matchinfo.excluded_times(m["id"])
    if role == "coach":
        rp = run / "report.json"
        r = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}
        cited = {round(float(t), 2) for x in r.get("top_issues", []) + r.get("other_findings", []) + r.get("strengths", [])
                 for t in x.get("times", []) if isinstance(t, (int, float))}
        known &= cited
    return known


@app.get("/matches/{mid}/still")
def stroke_still(request: Request, mid: int, t: float, plain: int = 0):
    """Still at the contact moment, taken from the clip (blurred if this viewer's share asks for it); plain=1 leaves
    out the player outline (home-page thumbnails, where the cropped outline showed as stray orange bars)."""
    u = need_user(request)
    m, role = view_match(u, mid)
    if round(t, 2) not in _allowed_times(m, role):
        raise HTTPException(404)
    return FileResponse(still_file(m, t, _blurred(m, role, u), plain), media_type="image/jpeg")


def clip_file(m, t, blur):
    """The stroke's clip (blurred or not), made on first use; HTTPException 410/404 when it can't be made."""
    import subprocess, sys
    sys.path.insert(0, str(config.PIPELINE))
    from clips import clip, clip_blurred
    try:
        with CLIP_SEM:
            return clip_blurred(m["run_dir"], t, json.loads(m["player_tracks"])) if blur else clip(m["run_dir"], t)
    except (ValueError, subprocess.CalledProcessError, FileNotFoundError):
        raise HTTPException(410 if m.get("video_deleted") else 404)


def still_file(m, t, blur, plain=0):
    """The still at contact for one stroke (made from its clip on first use). Callers check _allowed_times."""
    import subprocess, sys
    sys.path.insert(0, str(config.PIPELINE))
    from clips import mark_player
    label = __import__("app.players", fromlist=["x"]).still_label(__import__("app.players", fromlist=["x"]).for_match(m))
    out = Path(m["run_dir"]) / "clips" / (f"still_{t:.2f}{'_b' if blur else ''}_p.jpg" if plain else
                                          f"still_{t:.2f}{'_b' if blur else ''}_m"      # _m: player outlined ('you')
                                          f"{'' if label == 'you' else '-' + label}.jpg")   # or the player's name
    if not out.exists():
        src = clip_file(m, t, blur)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "1.15", "-protocol_whitelist", "file,pipe", "-i", str(src), "-frames:v", "1", "-q:v", "3",
                        str(out)], check=True)
        try:
            if not plain:
                mark_player(out, m["run_dir"], t, label=label)
        except Exception:
            pass                           # an unmarked still is still useful
    return out


@app.get("/matches/{mid}/strip")
def stroke_strip(request: Request, mid: int, t: float):
    """The stroke frame by frame (five frames around contact, from the same clip as the still) for the PDF report,
    where video can't play. Same access and blurring as the still."""
    u = need_user(request)
    m, role = view_match(u, mid)
    if round(t, 2) not in _allowed_times(m, role):
        raise HTTPException(404)
    return FileResponse(strip_file(m, t, _blurred(m, role, u)), media_type="image/jpeg")


def contact_in_clip(m, t):
    """Seconds from the start of the stroke's clip to contact (clips start 1.2 s before the stroke's time)."""
    from .routes_viewer import contact_time
    return contact_time(m["run_dir"], t) - max(0.0, t - 1.2)


def strip_file(m, t, blur):
    import sys
    sys.path.insert(0, str(config.PIPELINE))
    from clips import strip
    out = Path(m["run_dir"]) / "clips" / f"strip_{t:.2f}{'_b' if blur else ''}.jpg"
    if not out.exists() and not strip(clip_file(m, t, blur), contact_in_clip(m, t), out):
        raise HTTPException(404)
    return out


from . import picks; picks.setup(tpl); app.include_router(picks.router)   # one picture + one choice per person
from . import table_confirm; app.include_router(table_confirm.router)   # "Is this the table you play at?" (plan 3.3)


@app.post("/matches/{mid}/select")
def select_player(request: Request, mid: int, me: list[int] = Form(default=[]), notme: list[int] = Form(default=[]),
                  opp: list[int] = Form(default=[]), per: dict = picks.PER_TRACK):
    u = need_user(request)
    m = own_match(u, mid)
    me, notme, opp = picks.merge(me, notme, opp, per)   # per-person radios t<track> plus the old list fields
    me, notme, opp = picks.expand(m, me), picks.expand(m, notme), picks.expand(m, opp)   # a card = all its pieces
    if not me:
        raise HTTPException(400, "choose at least one picture of yourself")
    if m["status"] != "awaiting_selection":
        raise HTTPException(409, "already selected")
    opp = set(opp) - set(me)                 # "This is the opponent" (app/vision.py): also never mixed up with the player
    db.run("UPDATE matches SET player_tracks = ?, excluded_tracks = ?, opp_tracks = ?, status = 'processing' WHERE id = ?",
           db.jdump(sorted(set(me))), db.jdump(sorted((set(notme) | opp) - set(me))), db.jdump(sorted(opp)), mid)
    t = db.now()
    db.run("INSERT INTO jobs (match_id, step, created, updated) VALUES (?, 'similar', ?, ?)", mid, t, t)
    return RedirectResponse(f"/matches/{mid}", status_code=303)


@app.post("/matches/{mid}/confirm")
def confirm_player(request: Request, mid: int, me: list[int] = Form(default=[]), notme: list[int] = Form(default=[]),
                   opp: list[int] = Form(default=[]), shown: list[int] = Form(default=[]),
                   per: dict = picks.PER_TRACK, table_form: dict = table_confirm.FORM):
    u = need_user(request)
    m = own_match(u, mid)
    me, notme, opp = picks.merge(me, notme, opp, per)
    me, notme, opp = picks.expand(m, me), picks.expand(m, notme), picks.expand(m, opp)
    if m["status"] != "awaiting_confirm":
        raise HTTPException(409, "nothing to confirm")
    # 'shown' = the earlier picks listed again on this screen ("Your choices so far"): one the player no longer marks
    # Me / Opponent is taken back (Nov 2026 test: wrong picks could only be fixed in the database)
    shown = set(picks.expand(m, shown))
    table_confirm.save(m, table_form)       # "Is this the table you play at?" (feature plan 3.3)
    mine = (set(json.loads(m["player_tracks"])) - (shown - set(me))) | set(me)
    if not mine:
        raise HTTPException(400, "choose at least one picture of yourself")
    opp = ((set(json.loads(m.get("opp_tracks") or "[]")) - (shown - set(opp))) | set(opp)) - mine
    # a pick taken back to "not sure" is no longer excluded either (an opponent is excluded from the player)
    excl = ((set(json.loads(m["excluded_tracks"] or "[]")) - (shown - set(notme))) | set(notme) | opp) - mine
    db.run("UPDATE matches SET player_tracks = ?, excluded_tracks = ?, opp_tracks = ?, status = 'processing' WHERE id = ?",
           db.jdump(sorted(mine)), db.jdump(sorted(excl)), db.jdump(sorted(opp)), mid)
    t = db.now()
    from .vision import OPP_STEPS          # the opponent's strokes (counts only), after the player's own steps
    for s in steps_after_confirm(bool(opp)):
        db.run("INSERT INTO jobs (match_id, step, created, updated) VALUES (?, ?, ?, ?)", mid, s, t, t)
    return RedirectResponse(f"/matches/{mid}", status_code=303)


@app.post("/matches/{mid}/add-pictures")
def add_pictures(request: Request, mid: int, per: dict = picks.PER_TRACK):
    """'We lost you here - are these you?' (match page, from coverage_gaps.json): the cards marked Me / Opponent /
    Not me are added to the picks and the match is measured again from the follow step (the AI check and report
    follow as after an upload). Feature plan 2.7."""
    u = need_user(request)
    m = own_match(u, mid)
    me, notme, opp = picks.merge([], [], [], per)
    me, notme, opp = picks.expand(m, me), picks.expand(m, notme), picks.expand(m, opp)
    if not (me or opp or notme):
        return _back(request, f"/matches/{mid}#lost", "Choose Me, Opponent or Not me for at least one picture")
    if db.one("SELECT 1 AS x FROM jobs WHERE match_id = ? AND status IN ('queued', 'running', 'waiting')", mid):
        return _back(request, f"/matches/{mid}#lost", "Wait until the steps in progress have finished")
    if m.get("video_deleted"):
        return _back(request, f"/matches/{mid}#lost", "The uploaded video was deleted, so it can't be measured again")
    mine = set(json.loads(m["player_tracks"] or "[]")) | set(me)
    oppt = (set(json.loads(m.get("opp_tracks") or "[]")) | set(opp)) - mine
    excl = (set(json.loads(m["excluded_tracks"] or "[]")) | set(notme) | oppt) - mine
    db.run("UPDATE matches SET player_tracks = ?, excluded_tracks = ?, opp_tracks = ?, status = 'processing' WHERE id = ?",
           db.jdump(sorted(mine)), db.jdump(sorted(excl)), db.jdump(sorted(oppt)), mid)
    gp = Path(m["run_dir"]) / "coverage_gaps.json"
    if gp.exists():
        gp.unlink()                     # follow writes a new one
    t = db.now()
    from .vision import OPP_STEPS
    for s in steps_after_confirm(bool(oppt)):
        db.run("INSERT INTO jobs (match_id, step, created, updated) VALUES (?, ?, ?, ?)", mid, s, t, t)
    return RedirectResponse(f"/matches/{mid}", status_code=303)


STEP_LABELS = {"probe": "Reading the video", "detect": "Finding the people in it",
               "purity": "Telling the people apart", "gallery": "Picking out the players",
               "similar": "Finding look-alikes for you to confirm", "follow": "Following you through the match",
               "quality": "Checking the footage", "dense": "Measuring your body position",
               "strokes": "Finding your strokes", "table": "Finding the table", "ball": "Tracking the ball",
               "strokes_ball": "Finding quiet strokes from the ball",
               "ball_features": "Measuring contact height and ball direction", "racket": "Measuring the racket path",
               "classify": "Sorting the strokes by type", "contact": "Finding the moment of contact",
               "tosses": "Looking for your serves (ball toss)", "opp_check": "Checking the opponent's strokes against the ball", "opp_tosses": "Looking for the opponent's serves (ball toss)",
               "frames": "Preparing the stroke pictures", "rallies_auto": "Finding rallies from the ball",
               "serves": "Finding serves and receives", "summary": "Adding up the measurements",
               "opp_follow": "Following the opponent", "opp_dense": "Measuring the opponent's body position",
               "opp_strokes": "Finding the opponent's strokes", "opp_classify": "Sorting the opponent's strokes",
               "ai": "AI check against the rulebook", "report": "Writing the report"}
STATE_TEXT = {"done": "done", "running": "in progress", "queued": "waiting", "failed": "failed", "blocked": "waiting",
              "skipped": "didn't work for this video (not needed for the rest)"}


def _latest_per_step(jobs):
    """One row per step (its latest run): re-runs add new job rows for the same steps."""
    last = {}
    for j in jobs:                                     # jobs come ordered by id, so later runs win
        last[j["step"]] = j
    order = list(STEP_LABELS)
    return sorted(last.values(), key=lambda j: (order.index(j["step"]) if j["step"] in order else 99))


def _job_view(j, run=None):
    """A job as the player sees it: a plain-language step name and only progress text that reads as English
    (raw program output such as dicts or lists is never shown). Finished ball/table/racket/opponent steps say what
    they found, or 'not detected' (app/vision.py)."""
    from . import vision
    if run and j["step"] in vision.OPTIONAL and j["status"] == "done":
        return {"step": j["step"], "status": j["status"], "label": STEP_LABELS.get(j["step"], j["step"]),
                "state": "done", "detail": vision.step_result(j["step"], run)[:120]}
    p = (j.get("progress") or "").strip()
    if p[:1] in "{[(" or "'" in p or p.startswith("done") and len(p) < 8:
        p = ""
    p = p.split(";")[0].strip()
    if j["status"] == "done" and j["step"] not in ("follow", "strokes", "frames"):
        p = ""
    return {"step": j["step"], "status": j["status"], "label": STEP_LABELS.get(j["step"], j["step"]),
            "state": STATE_TEXT.get(j["status"], j["status"]), "detail": p[:120]}


@app.get("/api/matches/{mid}/status")
def match_status(request: Request, mid: int):
    u = need_user(request)
    m = own_match(u, mid)
    jobs = db.all_("SELECT step, status, progress FROM jobs WHERE match_id = ? ORDER BY id", mid)
    run = Path(m["run_dir"]) if m["run_dir"] else None
    return {"status": m["status"], "jobs": [_job_view(j, run) for j in _latest_per_step(jobs)]}


# ---------------------------------------------------------------- resumable upload
SAFE = re.compile(r"[^A-Za-z0-9._ \-()\[\]]+")


@app.post("/api/uploads")
def upload_start(request: Request, filename: str = Form(...), size: int = Form(...)):
    u = need_user(request)
    if size <= 0 or size > config.MAX_UPLOAD_BYTES:
        raise HTTPException(413, "file too large")
    if not re.search(r"\.(mp4|mov|mkv|webm|m4v|avi)$", filename, re.I):
        raise HTTPException(415, "video files only")
    # resume an unfinished upload of the same file (names are stored sanitised, so compare sanitised)
    safe_name = SAFE.sub("_", filename)[:150]
    old = db.one("SELECT * FROM uploads WHERE user_id = ? AND filename = ? AND size = ? AND done = 0",
                 u["id"], safe_name, size)
    if old:
        return {"id": old["id"], "received": old["received"], "chunk": config.CHUNK_BYTES}
    pending = db.one("SELECT COALESCE(SUM(size), 0) AS s FROM uploads WHERE user_id = ? AND done = 0", u["id"])["s"]
    if pending + size > 2 * config.MAX_UPLOAD_BYTES:
        raise HTTPException(429, "finish your other unfinished uploads first (unfinished ones are cleared after 2 days)")
    uid = uuid.uuid4().hex
    part = config.DATA / "uploads" / f"{uid}.part"
    part.parent.mkdir(parents=True, exist_ok=True)
    part.touch()
    db.run("INSERT INTO uploads (id, user_id, filename, size, path, created) VALUES (?, ?, ?, ?, ?, ?)",
           uid, u["id"], safe_name, size, str(part), db.now())
    return {"id": uid, "received": 0, "chunk": config.CHUNK_BYTES}


@app.put("/api/uploads/{uid}")
async def upload_chunk(request: Request, uid: str, offset: int):
    u = need_user(request)
    up = db.one("SELECT * FROM uploads WHERE id = ? AND user_id = ?", uid, u["id"])
    if not up or up["done"]:
        raise HTTPException(404)
    if offset != up["received"]:
        return JSONResponse({"received": up["received"]}, status_code=409)   # client resumes from here
    body = bytearray()
    async for part in request.stream():
        body += part
        if len(body) > config.CHUNK_BYTES:
            raise HTTPException(413, "chunk too large")
    body = bytes(body)
    if offset + len(body) > up["size"]:
        raise HTTPException(400, "bad chunk")
    with open(up["path"], "r+b") as f:
        f.seek(offset)
        f.write(body)
    db.run("UPDATE uploads SET received = ? WHERE id = ?", offset + len(body), uid)
    return {"received": offset + len(body)}


@app.post("/api/uploads/{uid}/complete")
def upload_complete(request: Request, uid: str, title: str = Form(""), dry_run: int = Form(0), player_id: str = Form(""),
                    kind: str = Form("match"), drill: str = Form(""), ball: str = Form("")):
    u = need_user(request)
    up = db.one("SELECT * FROM uploads WHERE id = ? AND user_id = ?", uid, u["id"])
    if not up or up["done"] or up["received"] != up["size"]:
        raise HTTPException(400, "upload incomplete or already finished")
    try:                                   # a match, or a training session with its drill focus (app/training.py)
        kind, drill = __import__("app.training", fromlist=["x"]).clean_kind(kind, drill)
    except ValueError as e:
        raise HTTPException(400, str(e))
    from . import players                  # who is playing: one of this user's players (default: their own)
    pl = players.get_owned(u["id"], player_id) if player_id.strip() else players.ensure_self(u["id"])
    if not pl:
        raise HTTPException(400, "choose one of your players")
    t = db.now()
    mid = db.run("INSERT INTO matches (user_id, title, video_path, run_dir, created, dry_run, player_id) VALUES (?, ?, '', '', ?, ?, ?)",
                 u["id"], (title.strip() or _default_title(up["filename"], t).replace("Match on ", "Training on " if kind == "training" else "Match on ", 1))[:120],
                 t, 1 if dry_run else 0, pl["id"])
    db.run("UPDATE matches SET kind = ?, drill = ? WHERE id = ?", kind, drill, mid)
    __import__("app.routes_vision", fromlist=["x"]).set_ball_colour(mid, pl, ball)   # orange / white / auto (default: last)
    mdir = config.DATA / "matches" / str(mid)
    if mdir.exists():                      # left over from a deleted match with the same id: never reuse it
        from .housekeeping import _force
        shutil.rmtree(mdir, onexc=_force)
    (mdir / "run").mkdir(parents=True, exist_ok=True)
    video = mdir / up["filename"]
    shutil.move(up["path"], video)
    video.chmod(0o444)   # the original is never modified
    db.run("UPDATE matches SET video_path = ?, run_dir = ? WHERE id = ?", str(video), str(mdir / "run"), mid)
    db.run("UPDATE uploads SET done = 1 WHERE id = ?", uid)
    for s in STEPS_BEFORE_SELECT:
        db.run("INSERT INTO jobs (match_id, step, created, updated) VALUES (?, ?, ?, ?)", mid, s, t, t)
    return {"match": mid, "url": f"/matches/{mid}"}


from .routes_system import router as _system_router   # keeping the app running on its own (People page)
app.include_router(_system_router)
from .routes_players import router as _players_router   # players under one login (Players page)
app.include_router(_players_router)
from . import routes_budget; app.include_router(routes_budget.router)   # AI cost estimate + monthly limit (app/budget.py)
from . import routes_notify; app.include_router(routes_notify.router)   # notifications: bell, /notifications, email (app/notify.py)
from . import routes_training; app.include_router(routes_training.router)   # training sessions (app/training.py)
from . import routes_compare; app.include_router(routes_compare.router)   # compare matches and strokes side by side
from . import routes_coachplan; app.include_router(routes_coachplan.router)   # coach-assigned drills on the Plan page
from . import routes_vision; app.include_router(routes_vision.router)   # ball / table / racket, serves, opponent (app/vision.py)
from . import routes_ballmodel; app.include_router(routes_ballmodel.router)   # ball detector: check labels, train, switch on
from . import routes_review; app.include_router(routes_review.router)   # review page: check moments for training (admin)
from . import interactive; app.include_router(interactive.router)   # offline report file with the clips inside
