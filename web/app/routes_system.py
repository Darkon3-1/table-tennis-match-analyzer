"""Keeping the app running on its own (People page → "This computer"): status of the supervisor (run_app.py), the
web app and the worker, and the "start when I log in" switch: a small launcher in this Windows user's Startup folder
(no admin rights; a Task Scheduler logon task would need them). Changing anything is limited to an admin on this
computer itself (loopback request)."""
import json, os, shutil, subprocess, sys, time
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import RedirectResponse

from . import config, db

router = APIRouter()
WEB = config.ROOT
NOWIN = 0x08000000 if sys.platform == "win32" else 0


def _pythonw():
    exe = shutil.which("pythonw") or sys.executable.replace("python.exe", "pythonw.exe")
    return exe


def _startup_file():
    appdata = os.environ.get("APPDATA")
    if sys.platform != "win32" or not appdata:
        return None
    return Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup" / "Match Analyzer.vbs"


def _task_exists():
    f = _startup_file()
    return None if f is None else f.exists()


def status():
    """What the People page shows."""
    sup = None
    p = config.DATA / "supervisor.json"
    if p.exists():
        try:
            sup = json.loads(p.read_text())
            sup["alive"] = time.time() - sup.get("heartbeat", 0) < 45
        except (OSError, ValueError):
            sup = None
    lock = config.DATA / "worker.lock"
    running = db.one("SELECT COUNT(*) AS n FROM jobs WHERE status = 'running'")["n"]
    queued = db.one("SELECT COUNT(*) AS n FROM jobs WHERE status = 'queued'")["n"]
    last = db.one("SELECT MAX(updated) AS t FROM jobs WHERE status IN ('running', 'done')")["t"]
    return {"supervisor": sup, "worker_lock": lock.exists(), "running": running, "queued": queued,
            "last_job": last, "autostart": _task_exists(), "windows": sys.platform == "win32",
            "run_app": str(WEB / "run_app.py")}


def _admin_here(request):
    from .main import need_user, _local_request
    u = need_user(request)
    if u["role"] != "admin":
        raise HTTPException(404)
    if not _local_request(request):
        raise HTTPException(403, "this can only be changed in a browser on the computer that runs the app")
    return u


@router.post("/admin/system/autostart")
def autostart(request: Request, on: int = 0):
    _admin_here(request)
    if sys.platform != "win32":
        raise HTTPException(400, "automatic start is set up for Windows only")
    f = _startup_file()
    try:
        if on:
            f.parent.mkdir(parents=True, exist_ok=True)
            # VBScript runs pythonw with no window at all; quotes doubled for VBScript strings
            cmd = f'"{_pythonw()}" "{WEB / "run_app.py"}"'.replace('"', '""')
            f.write_text('CreateObject("WScript.Shell").Run "' + cmd + '", 0, False' + "\r\n", encoding="utf-8")
        else:
            f.unlink(missing_ok=True)
    except OSError as e:
        from .main import _back
        return _back(request, "/admin#system", f"Windows refused: {e.strerror or e}")
    return RedirectResponse("/admin#system", status_code=303)


@router.post("/admin/system/start")
def start_now(request: Request):
    """Start the supervisor now (it takes over keeping the app and worker running)."""
    _admin_here(request)
    st = status()
    if st["supervisor"] and st["supervisor"]["alive"]:
        return RedirectResponse("/admin#system", status_code=303)
    flags = 0x00000008 | 0x00000200 if sys.platform == "win32" else 0         # DETACHED_PROCESS | NEW_PROCESS_GROUP
    subprocess.Popen([_pythonw(), str(WEB / "run_app.py")], cwd=WEB, creationflags=flags, close_fds=True)
    return RedirectResponse("/admin#system", status_code=303)


@router.post("/admin/system/stop")
def stop(request: Request):
    """Ask the supervisor to stop the app and the worker (this page will stop answering)."""
    _admin_here(request)
    (config.DATA / "supervisor.stop").write_text(str(time.time()))
    return RedirectResponse("/admin#system", status_code=303)
