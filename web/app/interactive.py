"""Interactive report: one offline HTML file with the report and the stroke clips inside (owner or shared coach).

  GET  /matches/{mid}/interactive         progress page; starts a build when there is no up-to-date file
  POST /matches/{mid}/interactive         build again
  GET  /matches/{mid}/interactive/status  {"state", "done", "total", "error"} for the progress page
  GET  /matches/{mid}/interactive/file    the finished file (download)

The page is print.html in its interactive mode: every photo, strip and time plays the stroke's clip in a slow-motion
player (speeds, frame steps, jump to contact), and the file still prints like the PDF. Clips, stills and strips are
the same ones the app shows (blurred for a coach whose share asks for it; a coach only gets the strokes the report
cites), embedded as base64; a clip that can't be made (player not followed then, video deleted) is left out and its
links say so. Builds run in a background thread, one per match and viewer kind; the file is kept in
<run>/exports/ and remade when the report changes.
"""
import base64, json, re, threading, time
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse

from . import main as _main            # imported by main.py at its end, so its helpers already exist

router = APIRouter()
_lock = threading.Lock()
BUILDS = {}                            # (mid, variant) -> {"state": building|done|failed, "done", "total", "error"}
_PIXEL = "data:image/gif;base64,R0lGODlhAQABAAAAACH5BAEKAAEALAAAAAABAAEAAAICTAEAOw=="


def _variant(m, role, u):
    if role == "owner":
        return "owner"
    return f"coach{u['id']}{'_b' if _main._blurred(m, role, u) else ''}"


def _path(m, variant):
    return Path(m["run_dir"]) / "exports" / f"interactive_{variant}.html"


def _fresh(m, variant):
    out, rep = _path(m, variant), Path(m["run_dir"]) / "report.json"
    return out.exists() and rep.exists() and out.stat().st_mtime >= rep.stat().st_mtime


def _data_uri(path, kind):
    return f"data:{kind};base64," + base64.b64encode(Path(path).read_bytes()).decode()


def build(u, m, role, progress=None):
    """Render print.html in interactive mode with every image and clip embedded; returns the file's path."""
    progress = progress or {}
    blur = _main._blurred(m, role, u)
    allowed = _main._allowed_times(m, role)
    html = _main.tpl.get_template("print.html").render(_main.print_context(u, m, role, interactive=True))
    mid = m["id"]
    times = sorted({float(t) for t in re.findall(r'data-play="([0-9.]+)"', html) if round(float(t), 2) in allowed})
    imgs = re.findall(rf'src="/matches/{mid}/(still|strip)\?t=([0-9.]+)"', html)
    progress.update(total=len(times) + len(set(imgs)), done=0)
    clips, contact = {}, {}
    for t in times:
        try:
            clips[f"{t:.2f}"] = base64.b64encode(_main.clip_file(m, t, blur).read_bytes()).decode()
            contact[f"{t:.2f}"] = round(_main.contact_in_clip(m, t), 3)
        except Exception:
            pass                                       # not followed at that moment / video gone: link says so
        progress["done"] += 1
    cache = {}

    def img(mo):
        kind, t = mo.group(1), float(mo.group(2))
        key = (kind, t)
        if key not in cache:
            try:
                if round(t, 2) not in allowed:
                    raise HTTPException(404)
                f = _main.still_file(m, t, blur) if kind == "still" else _main.strip_file(m, t, blur)
                cache[key] = _data_uri(f, "image/jpeg")
            except Exception:
                cache[key] = _PIXEL
            progress["done"] += 1
        return f'src="{cache[key]}"'

    html = re.sub(rf'src="/matches/{mid}/(still|strip)\?t=([0-9.]+)"', img, html)
    fps = 30.0
    try:
        fps = float(json.loads((Path(m["run_dir"]) / "detect_meta.json").read_text()).get("fps") or 30.0)
    except (OSError, ValueError):
        pass
    data = json.dumps({"clips": clips, "contact": contact, "fps": fps, "app": f"{_main.config.BASE_URL}/matches/{mid}"})
    html = html.replace("<!--CLIP-DATA-->", f'<script id="clip-data" type="application/json">{data}</script>', 1)
    out = _path(m, _variant(m, role, u))
    out.parent.mkdir(exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(html, encoding="utf-8")
    tmp.replace(out)
    return out


def _start(u, m, role):
    key = (m["id"], _variant(m, role, u))
    with _lock:
        if BUILDS.get(key, {}).get("state") == "building":
            return
        st = BUILDS[key] = {"state": "building", "done": 0, "total": 0, "error": None, "started": time.time()}

    def run():
        try:
            build(u, m, role, st)
            st["state"] = "done"
        except Exception as e:
            st.update(state="failed", error=f"{type(e).__name__}: {e}")
            print("interactive report failed:", st["error"], flush=True)
    threading.Thread(target=run, daemon=True, name=f"interactive-{m['id']}").start()


def _access(request, mid):
    u = _main.need_user(request)
    m, role = _main.view_match(u, mid)
    if not (Path(m["run_dir"]) / "report.json").exists():
        raise HTTPException(404)
    return u, m, role


@router.get("/matches/{mid}/interactive", response_class=HTMLResponse)
def page(request: Request, mid: int):
    u, m, role = _access(request, mid)
    v = _variant(m, role, u)
    st = BUILDS.get((mid, v))
    if not _fresh(m, v) and not (st and st["state"] in ("building", "failed")):
        _start(u, m, role)
    out = _path(m, v)
    size = out.stat().st_size if _fresh(m, v) else None
    return _main.tpl.TemplateResponse(request, "interactive.html", {"u": u, "m": m, "size": size,
                                                                     "state": (BUILDS.get((mid, v)) or {}).get("state")})


@router.post("/matches/{mid}/interactive")
def rebuild(request: Request, mid: int):
    u, m, role = _access(request, mid)
    _start(u, m, role)
    return RedirectResponse(f"/matches/{mid}/interactive", status_code=303)


@router.get("/matches/{mid}/interactive/status")
def status(request: Request, mid: int):
    u, m, role = _access(request, mid)
    v = _variant(m, role, u)
    st = dict(BUILDS.get((mid, v)) or {})
    if st.get("state") != "building" and _fresh(m, v):
        st.update(state="done", size=_path(m, v).stat().st_size)
    st.pop("started", None)
    return JSONResponse(st or {"state": "none"})


@router.get("/matches/{mid}/interactive/file")
def download(request: Request, mid: int):
    u, m, role = _access(request, mid)
    out = _path(m, _variant(m, role, u))
    if not out.exists():
        raise HTTPException(404)
    prof = __import__("app.players", fromlist=["x"]).for_match(m)
    name = re.sub(r"[^A-Za-z0-9]+", "-", f"{prof.get('name') or 'player'} {m['title']}").strip("-")[:80]
    return FileResponse(out, media_type="text/html", filename=f"{name}-interactive-report.html")
