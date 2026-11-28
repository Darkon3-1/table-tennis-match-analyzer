"""Ball tracking model (admin only): the training data the auto-labeller made (data/ballmodel/<set>/labels.jsonl),
checking it frame by frame, adding frames from club matches, training the detector on this computer, how good it is
against the classical tracker, and switching it on.

  GET  /admin/ballmodel                  overview: training data, club footage, training, evaluation, use it
  GET  /admin/ballmodel/review           check one frame at a time (?src=club|tutorial &how=interp|det|still|none
                                         &mode=eval); JS saves with fetch and shows the next frame without a reload
  POST /admin/ballmodel/review           save a frame: JSON {img, status, balls, eval} or a plain form (no-JS fallback)
  POST /admin/ballmodel/review/undo      forget the review of one frame (JSON {img})
  GET  /admin/ballmodel/img/<path>       a frame (JPEG inside data/ballmodel only)
  POST /admin/ballmodel/club/{mid}       auto-label frames from a match's video  \
  POST /admin/ballmodel/train            start training / POST .../train/stop     > this computer only: they start
  POST /admin/ballmodel/evaluate         compare model and classical tracker     /  programs or change the analysis
  POST /admin/ballmodel/use              use the trained model for ball tracking (data/ballmodel/active.json)

Reviews go to the ball_reviews table, which ballmodel/train.py reads directly: balls = the complete set of balls in
the frame as [x, y, w, h] centre boxes in frame pixels; eval = 1 keeps the frame for checking only (never trained on).
"""
import hashlib, json, math, subprocess, sys, threading, time
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse

from . import config, db
from . import main as _main            # imported by main.py at its end, so its helpers already exist

router = APIRouter()
WEB = config.ROOT
LOGS = WEB / "logs"                    # tests point this at a scratch folder
SETS = ("auto", "club", "test")          # test = frames of whole test videos (never trained on)
HOWS = {"": "Least certain first", "interp": "Only filled-in gaps", "det": "Only found by the detector",
        "still": "Only balls lying still", "none": "Only frames with no ball found"}
BUSY = ("building", "training", "exporting")
STALE = 600                            # a training status older than this while busy = not responding
EVAL_MIN = 40                          # confirmed evaluation frames needed before the comparison means much


def _bm():
    return config.DATA / "ballmodel"


def _json(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _admin(request):
    u = _main.need_user(request)
    if u["role"] != "admin":
        raise HTTPException(404)
    return u


def _admin_here(request):
    u = _admin(request)
    if not _main._local_request(request):
        raise HTTPException(403, "this can only be started in a browser on the computer that runs the app")
    return u


# ---------------------------------------------------------------- labels.jsonl, read incrementally
# The auto-labeller appends to labels.jsonl while it runs (up to ~15k lines): keep what was parsed and read only the
# new bytes. A line still being written (no newline yet) waits for the next call; a shorter or rewritten file is
# read again from the start.
_IDX, _LOCK = {}, threading.Lock()


def _slim(r, name):
    img = str(r.get("img") or "")
    if not img.startswith("frames/") or ".." in img or "\\" in img:
        return None
    balls = [[float(b["x"]), float(b["y"]), float(b["w"]), float(b["h"]), str(b.get("how") or "det")]
             for b in r.get("balls") or [] if all(k in b for k in "xywh")]
    return {"img": f"{name}/{img}", "key": str(r.get("key") or ""), "source": "club" if r.get("source") == "club" else "tutorial",
            "video": Path(str(r.get("video") or "")).name, "t": float(r.get("t") or 0), "W": int(r.get("W") or 0),
            "H": int(r.get("H") or 0), "neg": bool(r.get("negative")) or not balls, "balls": balls,
            "maybe": [[float(v) for v in m[:4]] for m in r.get("maybe") or [] if len(m) >= 4],
            "hows": {b[4] for b in balls}}


def rows(name):
    """{img: row} for one set, in file order (img = path relative to data/ballmodel)."""
    f = _bm() / name / "labels.jsonl"
    try:
        st = f.stat()
        with open(f, "rb") as fh:
            head = fh.read(64)
    except OSError:
        return {}
    with _LOCK:
        c = _IDX.get(str(f))
        if c is None or st.st_size < c["pos"] or head != c["head"]:
            c = _IDX[str(f)] = {"pos": 0, "rows": {}, "head": head}
        if st.st_size > c["pos"]:
            with open(f, "rb") as fh:
                fh.seek(c["pos"])
                data = fh.read(st.st_size - c["pos"])
            end = data.rfind(b"\n") + 1
            for line in data[:end].splitlines():
                try:
                    r = _slim(json.loads(line), name)
                except (ValueError, TypeError, KeyError, AttributeError):
                    continue
                if r and r["W"] and r["H"]:
                    c["rows"][r["img"]] = r
            c["pos"] += end
        return c["rows"]


def all_rows():
    out = {}
    for s in SETS:
        out.update(rows(s))
    return out


def _reviews():
    return {r["img"]: r for r in db.all_("SELECT img, status, eval FROM ball_reviews")}


def _done_keys(name):
    try:
        return set((_bm() / name / "done.txt").read_text(encoding="utf-8").split())
    except OSError:
        return set()


def data_summary():
    R, rev = all_rows(), _reviews()
    by = {s: {"videos": set(), "ball": 0, "neg": 0} for s in ("tutorial", "club")}
    how = {"det": 0, "interp": 0, "still": 0}
    for r in R.values():
        b = by[r["source"]]
        b["videos"].add(r["key"])
        b["neg" if r["neg"] else "ball"] += 1
        for x in r["balls"]:
            how[x[4]] = how.get(x[4], 0) + 1
    now = time.time()
    running = []
    for s in SETS:
        try:
            if now - (_bm() / s / "labels.jsonl").stat().st_mtime < 180:
                running.append(s)
        except OSError:
            pass
    conf = [v for v in rev.values() if v["status"] == "confirmed"]
    ev = [v for v in conf if v["eval"]]
    return {"frames": len(R), "ball": sum(b["ball"] for b in by.values()), "neg": sum(b["neg"] for b in by.values()),
            "how": how, "by": {k: dict(v, videos=len(v["videos"])) for k, v in by.items()},
            "looked_at": {s: len(_done_keys(s)) for s in SETS}, "running": running or (["club"] if _alive("club") else []),
            "confirmed": len(conf), "skipped": sum(v["status"] == "skip" for v in rev.values()), "eval": len(ev),
            "eval_club": sum(1 for v in ev if R.get(v["img"], {}).get("source") == "club")}


# ---------------------------------------------------------------- programs started from the page
# Their pids are kept in data/ballmodel/ui_procs.json so a second click doesn't start a second copy.
def _procs():
    return _json(_bm() / "ui_procs.json") or {}


def _pid_alive(pid):
    if sys.platform == "win32":
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, int(pid))          # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return bool(ok) and code.value == 259                # STILL_ACTIVE
    import os
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def _alive(kind):
    p = _procs().get(kind)
    return bool(p and time.time() - p.get("started", 0) < 2 * 86400 and _pid_alive(p.get("pid", 0)))


def _python():
    exe = sys.executable                 # python.exe rather than pythonw.exe: its output goes to the log
    alt = Path(exe).with_name("python.exe")
    return str(alt) if Path(exe).name.lower() == "pythonw.exe" and alt.exists() else exe


def _spawn(kind, args, log, **extra):
    """Start a program detached from the app (it keeps running if the app restarts), output to logs/<log>."""
    LOGS.mkdir(parents=True, exist_ok=True)
    # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
    flags = 0x00000008 | 0x00000200 | 0x08000000 if sys.platform == "win32" else 0
    with open(LOGS / log, "ab") as out:
        out.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(args)}\n".encode("utf-8", "replace"))
        out.flush()
        p = subprocess.Popen([_python(), "-u", *args], cwd=WEB, stdout=out, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, creationflags=flags, close_fds=True)
    pr = _procs()
    pr[kind] = dict(pid=p.pid, started=time.time(), **extra)
    _bm().mkdir(parents=True, exist_ok=True)
    (_bm() / "ui_procs.json").write_text(json.dumps(pr), encoding="utf-8")


def train_status():
    st = _json(_bm() / "train" / "status.json")
    if not isinstance(st, dict):
        st = None
    else:
        age = time.time() - float(st.get("updated") or 0)
        busy = st.get("state") in BUSY
        st["busy"], st["stale"] = busy and age < STALE, busy and age >= STALE
        ep, eps = st.get("epoch") or 0, st.get("epochs") or 0
        st["epoch"] = min(ep, eps) if eps else ep          # the trainer counts one past the end when it finishes
        st["pct"] = max(0, min(100, round(100 * ep / eps))) if eps else (100 if st.get("state") == "done" else 0)
        st["model_ok"] = _model_ok(st.get("model"))
    return st


def _model_ok(p):
    return bool(p) and str(p).lower().endswith(".onnx") and Path(p).is_file()


def model_score(p):
    """The last check of one model (evaluate.py writes eval_<model name>.json): {"name", "found", "in_play",
    "false", "unseen_found"} as shares, or just {"name"} when it hasn't been checked."""
    if not p:
        return None
    name = Path(p).stem
    ev = _json(_bm() / f"eval_{name}.json")
    m = (ev or {}).get("model") if isinstance(ev, dict) and str(ev.get("model_path") or "").endswith(name + ".onnx") else None
    if not isinstance(m, dict):
        return {"name": name}
    tracked = (m.get("found") or 0) + (m.get("false_alarms") or 0)
    return {"name": name, "found": m.get("recall"), "in_play": m.get("recall_in_play"),
            "false": (m.get("false_alarms") or 0) / tracked if tracked else None,
            "unseen_found": (m.get("unseen") or {}).get("recall")}


def _club_matches(u):
    done = _done_keys("club")
    frames = {}
    for r in rows("club").values():
        frames[r["key"]] = frames.get(r["key"], 0) + (0 if r["neg"] else 1)
    pr = _procs().get("club") or {}
    busy = _alive("club")
    out = []
    for m in db.all_("""SELECT id, title, video_path, created FROM matches WHERE user_id = ? AND video_deleted = 0
                        AND video_path != '' ORDER BY created DESC LIMIT 200""", u["id"]):
        v = Path(m["video_path"])
        if not v.is_file():
            continue
        key = hashlib.sha1(str(v.resolve()).encode()).hexdigest()[:12]   # the auto-labeller's key for this video
        m.update(key=key, done=key in done, frames=frames.get(key, 0), running=busy and pr.get("key") == key)
        out.append(m)
    return out


# ---------------------------------------------------------------- overview page
@router.get("/admin/ballmodel", response_class=HTMLResponse)
def overview(request: Request):
    u = _admin(request)
    ev = _json(_bm() / "eval.json")
    act = _json(_bm() / "active.json") or {}
    st = train_status()
    in_use = model_score(act.get("model")) if isinstance(act, dict) and act.get("on") else None
    newest = model_score(st["model"]) if st and st.get("model_ok") else None
    if in_use and newest and in_use["name"] == newest["name"]:
        newest = None
    better = bool(newest and in_use and newest.get("in_play") is not None and in_use.get("in_play") is not None
                  and newest["in_play"] > in_use["in_play"])
    return _main.tpl.TemplateResponse(request, "ballmodel.html", {
        "in_use": in_use, "newest": newest, "newest_better": better,
        "gpu_ready": (WEB / ".venv-rocm" / "Scripts" / "python.exe").exists(),   # ballmodel/train.py find_gpu
        "u": u, "d": data_summary(), "matches": _club_matches(u), "club_busy": _alive("club"),
        "st": train_status(), "train_starting": _alive("train"), "ev": ev if isinstance(ev, dict) else None,
        "eval_running": _alive("eval"), "act": act if isinstance(act, dict) else {}, "eval_min": EVAL_MIN,
        "here": _main._local_request(request), "now": time.time(), "error": _main._err(request)})


@router.post("/admin/ballmodel/club/{mid}")
def add_club(request: Request, mid: int):
    u = _admin_here(request)
    m = next((x for x in _club_matches(u) if x["id"] == mid), None)
    if not m:
        raise HTTPException(404)
    if _alive("club"):
        return _main._back(request, "/admin/ballmodel#club", "Frames are still being added from another match: "
                                                             "wait until that finishes, then try again.")
    _spawn("club", [str(WEB / "ballmodel" / "autolabel.py"), str(_bm() / "club"), "--videos-from", m["video_path"],
                    "--windows", "20", "--candidates", "40"], "autolabel_club.log", key=m["key"], match=mid)
    return RedirectResponse("/admin/ballmodel#club", status_code=303)


@router.post("/admin/ballmodel/train")
def train_start(request: Request):
    _admin_here(request)
    st = train_status()
    if (st and st["busy"]) or _alive("train"):
        return _main._back(request, "/admin/ballmodel#train", "Training is already running.")
    (_bm() / "train").mkdir(parents=True, exist_ok=True)
    (_bm() / "train" / "stop").unlink(missing_ok=True)   # a stop request from last time must not end this run
    _spawn("train", [str(WEB / "ballmodel" / "train.py"), str(_bm())], "ball_train.log")
    return RedirectResponse("/admin/ballmodel#train", status_code=303)


@router.post("/admin/ballmodel/train/stop")
def train_stop(request: Request):
    _admin_here(request)
    (_bm() / "train").mkdir(parents=True, exist_ok=True)
    (_bm() / "train" / "stop").write_text(str(time.time()), encoding="utf-8")
    return RedirectResponse("/admin/ballmodel#train", status_code=303)


@router.post("/admin/ballmodel/evaluate")
def evaluate(request: Request):
    _admin_here(request)
    if _alive("eval"):
        return _main._back(request, "/admin/ballmodel#eval", "The check is already running.")
    _spawn("eval", [str(WEB / "ballmodel" / "evaluate.py"), str(_bm())], "ball_eval.log")
    return RedirectResponse("/admin/ballmodel#eval", status_code=303)


@router.post("/admin/ballmodel/use")
async def use_model(request: Request):
    _admin_here(request)
    form = await request.form()
    on = form.get("on") == "1"
    st = train_status()
    old = _json(_bm() / "active.json") or {}
    if on and not (st and st["model_ok"]):
        return _main._back(request, "/admin/ballmodel#use", "There is no trained model yet: train one first.")
    keep = old.get("model") if isinstance(old, dict) and _model_ok(old.get("model")) else None
    # switching back on keeps the model that was chosen; only "Use the newest model" changes it
    model = (st["model"] if form.get("newest") == "1" or not keep else keep) if on else keep
    _bm().mkdir(parents=True, exist_ok=True)
    (_bm() / "active.json").write_text(json.dumps({"on": on, "model": model, "since": time.time()}), encoding="utf-8")
    return RedirectResponse("/admin/ballmodel#use", status_code=303)


# ---------------------------------------------------------------- review
def _how_ok(r, how):
    if how == "none":
        return r["neg"]
    return not how or how in r["hows"]


def _queue(src, how, mode):
    """(frames left to check in order, checked, total) for the filter."""
    if mode == "eval":
        src = "club"
    rev = _reviews()
    sel = [r for r in all_rows().values() if (not src or r["source"] == src) and _how_ok(r, how)]
    todo = [r for r in sel if r["img"] not in rev]
    if mode == "eval":       # spread over videos and moments, not one rally after another
        todo.sort(key=lambda r: hashlib.sha1(r["img"].encode()).hexdigest())
    elif not how:            # filled-in gaps are the least certain labels
        todo.sort(key=lambda r: 0 if "interp" in r["hows"] else 1)
    return todo, len(sel) - len(todo), len(sel)


def _item(r):
    return {"img": r["img"], "src": "/admin/ballmodel/img/" + r["img"], "W": r["W"], "H": r["H"], "source": r["source"],
            "video": r["video"][:70], "t": r["t"], "balls": [b[:4] for b in r["balls"]], "hows": [b[4] for b in r["balls"]],
            "maybe": r["maybe"]}


def _next(todo, n, skip=()):
    out = []
    for r in todo:
        if r["img"] in skip or not (_bm() / r["img"]).is_file():
            continue
        out.append(_item(r))
        if len(out) >= n:
            break
    return out


def _filters(q):
    src = q.get("src") if q.get("src") in ("club", "tutorial") else ""
    how = q.get("how") if q.get("how") in HOWS else ""
    mode = "eval" if q.get("mode") == "eval" else ""
    return src, how, mode


def _qs(src, how, mode):
    from urllib.parse import urlencode
    q = urlencode({k: v for k, v in (("src", src), ("how", how), ("mode", mode)) if v})
    return "?" + q if q else ""


@router.get("/admin/ballmodel/review", response_class=HTMLResponse)
def review_page(request: Request):
    u = _admin(request)
    src, how, mode = _filters(request.query_params)
    todo, checked, total = _queue(src, how, mode)
    items = _next(todo, 6)
    ev = db.one("SELECT COUNT(*) AS n FROM ball_reviews WHERE status = 'confirmed' AND eval = 1")["n"]
    return _main.tpl.TemplateResponse(request, "ballmodel_review.html", {
        "u": u, "items": items, "first": items[0] if items else None, "checked": checked, "total": total,
        "src": "club" if mode == "eval" else src, "how": how, "mode": mode, "hows": HOWS, "n_eval": ev,
        "eval_min": EVAL_MIN, "qs": _qs(src, how, mode), "error": _main._err(request)})


def _clean_balls(balls, W, H):
    out = []
    for b in balls if isinstance(balls, list) else []:
        try:
            x, y, w, h = (float(v) for v in b[:4])
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (x, y, w, h)) or not (0 <= x <= W and 0 <= y <= H):
            continue
        w, h = min(max(w, 2.0), 0.2 * H), min(max(h, 2.0), 0.2 * H)
        out.append([round(x, 1), round(y, 1), round(w, 1), round(h, 1)])
    return out[:30]


@router.post("/admin/ballmodel/review")
async def review_save(request: Request):
    u = _admin(request)
    is_json = request.headers.get("content-type", "").startswith("application/json")
    if is_json:
        try:
            f = await request.json()
        except ValueError:
            raise HTTPException(400)
        if not isinstance(f, dict):
            raise HTTPException(400)
        status = f.get("status")
        balls = f.get("balls")
    else:
        f = dict(await request.form())
        act = f.get("act")
        status = {"ok": "confirmed", "none": "confirmed", "skip": "skip"}.get(act)
        try:
            balls = [] if act == "none" else json.loads(f.get("balls") or "[]")
        except ValueError:
            balls = []
    src, how, mode = _filters(f)
    r = all_rows().get(str(f.get("img") or ""))
    if not r or status not in ("confirmed", "skip"):
        raise HTTPException(404 if not r else 400)
    keep = status == "confirmed"
    ev = 1 if keep and str(f.get("eval") or "") in ("1", "true", "True", "on") else 0
    db.run("""INSERT INTO ball_reviews (img, status, balls, eval, user_id, updated) VALUES (?, ?, ?, ?, ?, ?)
              ON CONFLICT(img) DO UPDATE SET status = excluded.status, balls = excluded.balls, eval = excluded.eval,
              user_id = excluded.user_id, updated = excluded.updated""",
           r["img"], status, json.dumps(_clean_balls(balls, r["W"], r["H"])) if keep else None, ev, u["id"], db.now())
    if not is_json:
        return RedirectResponse("/admin/ballmodel/review" + _qs(src, how, mode), status_code=303)
    todo, checked, total = _queue(src, how, mode)
    skip = {str(x) for x in f.get("exclude") or [] if isinstance(x, str)}
    return {"ok": True, "items": _next(todo, 6, skip), "checked": checked, "total": total}


@router.post("/admin/ballmodel/review/undo")
async def review_undo(request: Request):
    _admin(request)
    try:
        f = await request.json()
    except ValueError:
        raise HTTPException(400)
    img = str(f.get("img") or "") if isinstance(f, dict) else ""
    db.run("DELETE FROM ball_reviews WHERE img = ?", img)
    return {"ok": True}


@router.get("/admin/ballmodel/img/{p:path}")
def frame(request: Request, p: str):
    _admin(request)
    parts = p.split("/")
    if (not p or "\\" in p or ":" in p or p.startswith("/") or any(x in ("", ".", "..") for x in parts)
            or not p.lower().endswith((".jpg", ".jpeg"))):
        raise HTTPException(404)
    root = _bm().resolve()
    f = (root / p).resolve()
    if not f.is_relative_to(root) or not f.is_file():
        raise HTTPException(404)
    return FileResponse(f, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})
