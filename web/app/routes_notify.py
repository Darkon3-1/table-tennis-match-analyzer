"""Notification centre (app/notify.py): the /notifications page (list, open, mark read, mark all read, browser
notifications switch, 'Email me' setting and test email) and the cheap JSON endpoint the bell polls."""
import datetime, time

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from . import notify
from . import main as _main            # imported by main.py at its end, so its helpers already exist

router = APIRouter()
_main.tpl.env.globals.update(unread_count=notify.unread_count)


def _ago(t):
    s = time.time() - t
    if s < 60:
        return "just now"
    if s < 3600:
        return f"{int(s // 60)} min ago"
    if s < 86400:
        return f"{int(s // 3600)} h ago"
    d = datetime.datetime.fromtimestamp(t)
    return "yesterday" if s < 2 * 86400 else d.strftime("%d %b %Y").lstrip("0")


@router.get("/notifications", response_class=HTMLResponse)
def page(request: Request):
    u = _main.need_user(request)
    rows = notify.list_for(u["id"])
    for r in rows:
        r["ago"] = _ago(r["created"])
    cfg = notify.smtp_config()
    return _main.tpl.TemplateResponse(request, "notifications.html", {
        "u": u, "rows": rows, "unread": sum(1 for r in rows if not r["read"]), "smtp": bool(cfg),
        "email_on": notify.email_on(u["id"]), "flash": request.query_params.get("done")})


@router.get("/notifications/{nid}/open")
def open_one(request: Request, nid: int):
    """Follow a notification's link (marks it read)."""
    u = _main.need_user(request)
    n = notify.get(u["id"], nid)
    if not n:
        raise HTTPException(404)
    notify.mark_read(u["id"], nid)
    return RedirectResponse(_main.safe_back(n["url"], "/notifications"), status_code=303)


@router.post("/notifications/{nid}/read")
def read_one(request: Request, nid: int):
    u = _main.need_user(request)
    if not notify.mark_read(u["id"], nid):
        raise HTTPException(404)
    if request.headers.get("x-requested-with") == "fetch":
        return {"ok": True, "unread": notify.unread_count(u["id"])}
    return RedirectResponse("/notifications", status_code=303)


@router.post("/notifications/read-all")
def read_all(request: Request):
    u = _main.need_user(request)
    notify.mark_read(u["id"])
    return RedirectResponse("/notifications", status_code=303)


@router.post("/notifications/email")
def email_setting(request: Request, on: int = Form(0)):
    u = _main.need_user(request)
    if on and not notify.smtp_config():
        return RedirectResponse("/notifications#email", status_code=303)   # the page explains what .env needs
    notify.set_email(u["id"], bool(on))
    return RedirectResponse(f"/notifications?done={'email_on' if on else 'email_off'}#email", status_code=303)


@router.post("/notifications/email/test")
def email_test(request: Request):
    u = _main.need_user(request)
    if not notify.smtp_config():
        return RedirectResponse("/notifications#email", status_code=303)
    notify.queue_email(u["email"], "Test email: notifications from Match Analyzer reach you.", "/notifications")
    return RedirectResponse("/notifications?done=test#email", status_code=303)


@router.get("/api/notifications/unread")
def unread(request: Request, after: int = 0):
    """Polled by every page (static/notify.js): unread count, newest id, unread items newer than `after`."""
    u = _main.need_user(request)
    return notify.unread_since(u["id"], after)
