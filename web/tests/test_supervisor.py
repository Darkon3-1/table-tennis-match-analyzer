"""run_app.py supervisor: restarts a child that stops, single instance, clean stop. Uses stand-in children that
exit by themselves (no real web app or worker, nothing is killed).

python tests/test_supervisor.py <scratch_dir>
"""
import json, os, shutil, subprocess, sys, threading, time
from pathlib import Path

scratch = Path(sys.argv[1]); shutil.rmtree(scratch, ignore_errors=True); scratch.mkdir(parents=True)
os.environ.update(TT_DATA=str(scratch / "data"), TT_SUP_INTERVAL="0.5", TT_PORT="8799")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import run_app

run_app.LOGS = scratch / "logs"
run_app.ensure_secret = lambda: None                          # never touch the real web/.env from a test
run_app.start = lambda kind: subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.3)"])
seen = []
t = threading.Thread(target=run_app.main, daemon=True); t.start()
for _ in range(60):
    time.sleep(0.25)
    if run_app.STATUS.exists():
        try:
            seen.append(json.loads(run_app.STATUS.read_text()))
        except ValueError:
            pass
    if seen and seen[-1]["restarts"]["web"] >= 2:
        break
assert seen and seen[-1]["restarts"]["web"] >= 2 and seen[-1]["restarts"]["worker"] >= 2, seen[-1:] or "no status"
assert not run_app.take_lock(), "a second supervisor must not start while one runs"
run_app.STOP.write_text("stop"); t.join(15)
assert not t.is_alive() and not run_app.LOCK.exists() and not run_app.STATUS.exists()
print("supervisor test passed")
