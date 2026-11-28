"""Keep Match Analyzer running on its own: the web app and the worker, restarted if either stops.

    pythonw run_app.py        (no console window; what the "start when I log in" task runs)
    python run_app.py         (same, with a console)

- one supervisor per machine (data/supervisor.lock holds its PID; a second copy exits at once);
- first run creates a permanent session secret in web/.env so sign-ins survive restarts;
- logs in web/logs/ (web.log, worker.log, supervisor.log; each rolled over at 5 MB);
- status in data/supervisor.json (PIDs, start time, restarts, heartbeat every 15 s), shown on the People page.
Stop it from the People page ("Stop the app") or by ending the pythonw.exe process.
"""
import json, os, secrets, subprocess, sys, time
from pathlib import Path

WEB = Path(__file__).resolve().parent
DATA = Path(os.environ.get("TT_DATA", WEB / "data"))
LOGS = WEB / "logs"
LOCK = DATA / "supervisor.lock"
STATUS = DATA / "supervisor.json"
STOP = DATA / "supervisor.stop"
PORT = os.environ.get("TT_PORT", "8765")
PY = sys.executable.replace("pythonw.exe", "python.exe")
INTERVAL = float(os.environ.get("TT_SUP_INTERVAL", "15"))   # seconds between checks


def log(msg):
    LOGS.mkdir(exist_ok=True)
    with open(LOGS / "supervisor.log", "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


def alive(pid):
    if not pid:
        return False
    if sys.platform == "win32":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], capture_output=True, text=True,
                             creationflags=0x08000000).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def take_lock():
    DATA.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        try:
            if alive(int(LOCK.read_text().strip())):
                return False
        except ValueError:
            pass
        LOCK.unlink(missing_ok=True)
    LOCK.write_text(str(os.getpid()))
    return True


def ensure_secret():
    env = WEB / ".env"
    text = env.read_text(encoding="utf-8") if env.exists() else ""
    if "TT_SESSION_SECRET=" not in text:
        with open(env, "a", encoding="utf-8") as f:
            f.write(("\n" if text and not text.endswith("\n") else "") +
                    "# created by run_app.py so sign-ins survive restarts\nTT_SESSION_SECRET=" + secrets.token_hex(32) + "\n")
        log("created a permanent session secret in .env")


def rolled(name):
    LOGS.mkdir(exist_ok=True)
    p = LOGS / name
    if p.exists() and p.stat().st_size > 5 * 1024 * 1024:
        p.replace(p.with_suffix(".old.log"))
    return open(p, "a", encoding="utf-8")


def start(kind):
    flags = 0x08000000 if sys.platform == "win32" else 0          # CREATE_NO_WINDOW
    if kind == "web":
        cmd = [PY, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", PORT]
    else:
        cmd = [PY, "-m", "app.worker"]
    out = rolled(f"{kind}.log")
    return subprocess.Popen(cmd, cwd=WEB, stdout=out, stderr=subprocess.STDOUT, creationflags=flags)


def main():
    if not take_lock():
        print("Match Analyzer is already running")
        return
    STOP.unlink(missing_ok=True)
    ensure_secret()
    started = time.time()
    procs, restarts, backoff = {}, {"web": 0, "worker": 0}, {"web": 2.0, "worker": 2.0}
    log(f"supervisor started (pid {os.getpid()}, port {PORT})")
    try:
        while not STOP.exists():
            for kind in ("web", "worker"):
                p = procs.get(kind)
                if p is None or p.poll() is not None:
                    if p is not None:
                        restarts[kind] += 1
                        log(f"{kind} stopped (exit {p.returncode}); restarting in {backoff[kind]:.0f} s")
                        time.sleep(min(backoff[kind], INTERVAL))
                        backoff[kind] = min(backoff[kind] * 2, 120)
                    procs[kind] = start(kind)
                elif time.time() - getattr(p, "_t0", time.time()) > 300:
                    backoff[kind] = 2.0                                   # healthy for 5 min: reset the backoff
                procs[kind]._t0 = getattr(procs[kind], "_t0", time.time())
            STATUS.write_text(json.dumps({"pid": os.getpid(), "started": started, "heartbeat": time.time(),
                                          "web_pid": procs["web"].pid, "worker_pid": procs["worker"].pid,
                                          "restarts": restarts, "port": PORT}))
            for _ in range(int(INTERVAL * 4)):
                if STOP.exists():
                    break
                time.sleep(0.25)
    finally:
        for p in procs.values():
            if p and p.poll() is None:
                p.terminate()
                try:
                    p.wait(10)
                except subprocess.TimeoutExpired:
                    p.kill()
        STATUS.unlink(missing_ok=True); LOCK.unlink(missing_ok=True); STOP.unlink(missing_ok=True)
        log("supervisor stopped")


if __name__ == "__main__":
    main()
