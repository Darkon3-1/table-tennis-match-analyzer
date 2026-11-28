"""Stroke viewer: one stroke clip with a pose skeleton overlay, frame stepping, drawings, text comments and voice notes.

Pages and endpoints (owner and the coaches a match is shared with; coaches only at the times cited in the report,
with blurred clips when their share asks for it, exactly like /clip and /still):
  GET  /matches/{mid}/view?t=<stroke time>[&n=<note id>]   the viewer page
  GET  /matches/{mid}/viewer/pose?t=                         30 fps keypoints mapped into the clip's pixels
  GET  /matches/{mid}/viewer/notes?t=                        notes on this stroke (JSON)
  POST /matches/{mid}/viewer/notes                           save a drawing or a text comment (JSON body)
  POST /matches/{mid}/viewer/voice?t=&at=&dur=               save a voice note (raw audio body, <= 2 MB, <= 60 s)
  POST /matches/{mid}/viewer/notes/{nid}/delete              author or owner
  GET  /matches/{mid}/viewer/notes/{nid}/audio               the voice note

Notes live in the viewer_notes table (db.SCHEMA); voice files under data/matches/<id>/notes/ (removed with the match).
"""
import json, math, re, subprocess, uuid
from pathlib import Path

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse

from . import config, db

router = APIRouter()
_tpl = None                      # main's Jinja2Templates (shared filters and globals); set by setup()

BEFORE, AFTER, HEIGHT = 1.2, 0.8, 540        # must match pipeline/clips.py clip() defaults
COLORS = {"#ff7a1a", "#3b82f6", "#2fd27a", "#ffc24a", "#ff6b5e", "#ffffff"}
SHAPES = {"pen": (2, 2000), "line": (2, 2), "circle": (2, 2), "angle": (3, 3)}
MAX_SHAPES, MAX_POINTS, MAX_TEXT, MAX_NOTES = 60, 8000, 1000, 400
VOICE_MAX_BYTES, VOICE_MAX_SECONDS = 2 * 1024 * 1024, 60.0
AUDIO = {"audio/webm": ".webm", "audio/ogg": ".ogg", "audio/mp4": ".m4a"}
AUDIO_NAME = re.compile(r"[0-9a-f]{32}\.(webm|ogg|m4a)")


def setup(tpl):
    """Called once from main: page templates share main's environment; the report and coach pages get
    viewer_notes(m, u) to list the notes per stroke time."""
    global _tpl
    _tpl = tpl
    tpl.env.globals["viewer_notes"] = notes_index


def _main():
    from . import main             # lazy: main imports this module while it is still loading
    return main


def _access(request, mid, t):
    """(user, match, role, blurred, t) for a viewer of stroke time t, or 404 (same rules as /clip)."""
    mn = _main()
    u = mn.need_user(request)
    m, role = mn.view_match(u, mid)
    if t is None or not math.isfinite(t) or round(t, 2) not in mn._allowed_times(m, role):
        raise HTTPException(404)
    return u, m, role, mn._blurred(m, role, u), t


def _ts(x):
    return f"{int(x // 60)}:{x % 60:05.2f}"


# ---------------------------------------------------------------- pose, mapped like clips.clip()
def clip_geometry(run_dir, t, before=BEFORE, after=AFTER, height=HEIGHT):
    """The crop and scale clips.clip() uses for stroke t, plus the dense pose rows around the clip.
    Returns dict(x0, y0, sx, sy, w, h, start, duration, fps, rows) or None if the player wasn't tracked."""
    run = Path(run_dir)
    meta = json.loads((run / "detect_meta.json").read_text())
    start = max(0.0, t - before)
    boxes, rows = [], []
    with open(run / "dense.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if t - before <= r["t"] <= t + after:
                boxes.append(r["box"])
            if start - 0.1 <= r["t"] <= start + before + after + 0.1 and r.get("kp"):
                rows.append(r)
    if not boxes:
        return None
    b = np.array(boxes)
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    h = y1 - y0; pad = 0.3 * h
    W, H = meta["W"], meta["H"]
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad); x1, y1 = min(W, x1 + pad), min(H, y1 + 0.1 * h)
    w2, h2 = int(x1 - x0) // 2 * 2, int(y1 - y0) // 2 * 2
    if w2 <= 0 or h2 <= 0:
        return None
    out_h = height
    out_w = int(round(height * w2 / h2 / 2)) * 2          # ffmpeg scale=-2:<height>
    clip_file = run / "clips" / f"c_{t:.2f}.mp4"
    if clip_file.exists():                                 # the real frame size, if this clip was cut already
        try:
            import cv2
            cap = cv2.VideoCapture(str(clip_file))
            cw, chh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            if cw > 0 and chh > 0:
                out_w, out_h = cw, chh
        except Exception:
            pass
    return {"x0": int(x0), "y0": int(y0), "sx": out_w / w2, "sy": out_h / h2, "w": out_w, "h": out_h,
            "start": start, "duration": before + after, "fps": float(meta.get("fps") or 30), "rows": rows}


@router.get("/matches/{mid}/viewer/pose")
def viewer_pose(request: Request, mid: int, t: float):
    """Keypoints (COCO-17, [x, y, confidence]) of the player only, in the clip's pixel coordinates, per pose frame
    (c = seconds into the clip). The client scales them to the displayed size."""
    u, m, role, blur, t = _access(request, mid, t)
    try:
        g = clip_geometry(m["run_dir"], t)
    except (FileNotFoundError, ValueError, KeyError):
        g = None
    if not g:
        raise HTTPException(404, "the player wasn't tracked at this time")
    frames = []
    for r in g["rows"]:
        kp = [[round((x - g["x0"]) * g["sx"], 1), round((y - g["y0"]) * g["sy"], 1), round(float(c), 2)]
              for x, y, c in r["kp"][:17]]
        frames.append({"c": round(r["t"] - g["start"], 3), "k": kp})
    frames.sort(key=lambda f: f["c"])
    from .players import for_match
    return {"w": g["w"], "h": g["h"], "fps": g["fps"], "start": round(g["start"], 3), "duration": g["duration"],
            "contact": round(contact_time(m["run_dir"], t) - g["start"], 3), "frames": frames,
            "hand": (for_match(m) or {}).get("handedness") or "right"}


CONTACT_LAG_S = 0.033   # analyses without contact.json: the wrist peaks ~1 frame (30 fps) / 2 frames (60 fps) early


def contact_time(run_dir, t):
    """The moment the ball meets the racket. The stroke's time is when the wrist moves fastest, 0-3 frames before
    contact. contact.json (pipeline/contact.py: where the ball turns at the racket, else the video's typical lag)
    gives it; older analyses use the ball tracking's hit (ball_features.json, confidence >= 0.5, within 0.15 s), else
    the stroke's time plus the typical lag."""
    try:
        for s_ in json.loads((Path(run_dir) / "contact.json").read_text()).get("strokes", []):
            if abs(s_.get("t", -9) - t) < 0.02 and s_.get("contact_t") is not None:
                return float(s_["contact_t"])
    except (OSError, ValueError):
        pass
    try:
        bf = json.loads((Path(run_dir) / "ball_features.json").read_text())
    except (OSError, ValueError):
        return t + CONTACT_LAG_S
    for s_ in bf.get("strokes", []):
        c = s_.get("contact") or {}
        if abs(s_.get("t", -9) - t) < 0.02 and c.get("t") is not None and (c.get("conf") or 0) >= 0.5 \
                and abs(c["t"] - t) <= 0.15:
            return float(c["t"])
    return t + CONTACT_LAG_S


# ---------------------------------------------------------------- notes
def _role_of(m, u):
    return "owner" if (m["user_id"] == u["id"] or u["role"] == "admin") else "coach"


def _visible(m, u, role, rows):
    """The owner sees every note; a coach sees the player's notes and their own (not other coaches'), and only
    at times they are allowed to see."""
    if role == "owner":
        return rows
    allowed = _main()._allowed_times(m, role)
    return [r for r in rows if (r["user_id"] == u["id"] or r["role"] == "owner") and round(r["t"], 2) in allowed]


def _note_view(n, m, u, role, names):
    shapes = json.loads(n["shapes"]) if n["shapes"] else []
    label = (n["text"] or "").strip()
    if not label:
        label = {"drawing": "Drawing", "voice": "Voice note", "comment": "Comment"}[n["kind"]]
    return {"id": n["id"], "t": n["t"], "at": n["at"], "ts": _ts(n["at"]), "kind": n["kind"], "text": n["text"] or "",
            "label": label[:120], "shapes": shapes, "role": n["role"], "author": names.get(n["user_id"], "?"),
            "mine": n["user_id"] == u["id"], "can_delete": n["user_id"] == u["id"] or role == "owner",
            "dur": n["dur"], "audio": f"/matches/{m['id']}/viewer/notes/{n['id']}/audio" if n["kind"] == "voice" else None,
            "created": n["created"]}


def _names():
    return {r["id"]: (r["name"] or r["email"]) for r in db.all_("SELECT id, name, email FROM users")}


class NotesIndex:
    """Visible notes of one match for one viewer, by stroke time (used by the report, coach and strokes pages)."""

    def __init__(self, by_t):
        self.by_t = by_t

    def at(self, times):
        out, seen = [], set()
        for t in times or []:
            try:
                k = round(float(t), 2)
            except (TypeError, ValueError):
                continue
            if k not in seen:
                seen.add(k)
                out += self.by_t.get(k, [])
        return sorted(out, key=lambda n: n["at"])

    def count(self, t):
        return len(self.at([t]))


def notes_index(m, u):
    try:
        role = _role_of(m, u)
        rows = db.all_("SELECT * FROM viewer_notes WHERE match_id = ? ORDER BY at, id", m["id"])
        names = _names()
        by_t = {}
        for n in _visible(m, u, role, rows):
            by_t.setdefault(round(n["t"], 2), []).append(_note_view(n, m, u, role, names))
        return NotesIndex(by_t)
    except Exception:
        return NotesIndex({})        # a notes list must never break the report


def _notes_for(m, u, role, t):
    rows = [r for r in db.all_("SELECT * FROM viewer_notes WHERE match_id = ? ORDER BY at, id", m["id"])
            if round(r["t"], 2) == round(t, 2)]
    names = _names()
    return [_note_view(n, m, u, role, names) for n in _visible(m, u, role, rows)]


@router.get("/matches/{mid}/viewer/notes")
def viewer_notes_list(request: Request, mid: int, t: float):
    u, m, role, blur, t = _access(request, mid, t)
    return {"notes": _notes_for(m, u, role, t)}


async def _body(request, cap):
    """Read the request body, refusing more than cap bytes (also for chunked bodies without a Content-Length)."""
    buf = bytearray()
    async for part in request.stream():
        buf += part
        if len(buf) > cap:
            raise HTTPException(413, "too large")
    return bytes(buf)


def _clean_text(s):
    if s is None:
        return ""
    if not isinstance(s, str):
        raise HTTPException(400, "bad text")
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", s).strip()
    if len(s) > MAX_TEXT:
        raise HTTPException(400, f"comments are limited to {MAX_TEXT} characters")
    return s


def _clean_shapes(raw):
    if not isinstance(raw, list) or len(raw) > MAX_SHAPES:
        raise HTTPException(400, "bad drawing")
    out, total = [], 0
    for s in raw:
        if not isinstance(s, dict) or s.get("type") not in SHAPES or s.get("color") not in COLORS \
                or not isinstance(s.get("pts"), list):
            raise HTTPException(400, "bad drawing")
        lo, hi = SHAPES[s["type"]]
        if not lo <= len(s["pts"]) <= hi:
            raise HTTPException(400, "bad drawing")
        pts = []
        for p in s["pts"]:
            if not (isinstance(p, list) and len(p) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                                                 and math.isfinite(v) and 0 <= v <= 1 for v in p)):
                raise HTTPException(400, "bad drawing")
            pts.append([round(float(p[0]), 4), round(float(p[1]), 4)])
        total += len(pts)
        out.append({"type": s["type"], "color": s["color"], "pts": pts})
    if total > MAX_POINTS:
        raise HTTPException(400, "drawing too detailed")
    return out


def _check_at(m, t, at):
    """A note's moment must lie inside this stroke's clip."""
    if not isinstance(at, (int, float)) or isinstance(at, bool) or not math.isfinite(at):
        raise HTTPException(400, "bad time")
    start = max(0.0, t - BEFORE)
    if not start - 0.05 <= at <= start + BEFORE + AFTER + 0.05:
        raise HTTPException(400, "that moment is outside this clip")
    return round(float(at), 3)


def _room(mid, uid):
    if db.one("SELECT COUNT(*) AS n FROM viewer_notes WHERE match_id = ? AND user_id = ?", mid, uid)["n"] >= MAX_NOTES:
        raise HTTPException(429, "too many notes on this match")


@router.post("/matches/{mid}/viewer/notes")
async def viewer_note_save(request: Request, mid: int):
    """Save a drawing (shapes in 0-1 coordinates of the clip frame, optional text) or a text comment."""
    if request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
        raise HTTPException(415, "JSON only")        # also means a plain HTML form on another site can't post here
    try:
        d = json.loads(await _body(request, 200_000))
    except ValueError:
        raise HTTPException(400, "bad JSON")
    if not isinstance(d, dict) or d.get("kind") not in ("drawing", "comment"):
        raise HTTPException(400)
    t = d.get("t")
    if not isinstance(t, (int, float)) or isinstance(t, bool):
        raise HTTPException(400)
    u, m, role, blur, t = _access(request, mid, float(t))
    at = _check_at(m, t, d.get("at"))
    text = _clean_text(d.get("text"))
    shapes = _clean_shapes(d.get("shapes") or []) if d["kind"] == "drawing" else []
    if d["kind"] == "drawing" and not shapes:
        raise HTTPException(400, "nothing drawn")
    if d["kind"] == "comment" and not text:
        raise HTTPException(400, "write a comment first")
    _room(mid, u["id"])
    nid = db.run("""INSERT INTO viewer_notes (match_id, user_id, role, t, at, kind, text, shapes, created)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""", mid, u["id"], role, t, at, d["kind"], text or None,
                 json.dumps(shapes) if shapes else None, db.now())
    n = db.one("SELECT * FROM viewer_notes WHERE id = ?", nid)
    return _note_view(n, m, u, role, _names())


def _notes_dir(mid):
    d = (config.DATA / "matches" / str(int(mid)) / "notes")
    d.resolve().relative_to(config.DATA.resolve())    # never outside data/
    return d


def _audio_seconds(path):
    """Duration from ffprobe, or None when the container doesn't say (MediaRecorder webm often doesn't)."""
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                           capture_output=True, text=True, timeout=15)
        v = float(r.stdout.strip())
        return v if math.isfinite(v) else None
    except Exception:
        return None


@router.post("/matches/{mid}/viewer/voice")
async def viewer_voice(request: Request, mid: int, t: float, at: float, dur: float):
    """A voice note recorded in the browser: the raw audio is the body (webm / ogg / mp4 audio, <= 2 MB, <= 60 s)."""
    ctype = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if ctype not in AUDIO:
        raise HTTPException(415, "audio only (webm, ogg or mp4)")
    if not math.isfinite(dur) or not 0 < dur <= VOICE_MAX_SECONDS + 0.5:
        raise HTTPException(400, "voice notes are limited to 60 seconds")
    u, m, role, blur, t = _access(request, mid, t)
    at = _check_at(m, t, at)
    data = await _body(request, VOICE_MAX_BYTES)
    head = data[:12]
    magic_ok = {"audio/webm": head[:4] == b"\x1a\x45\xdf\xa3", "audio/ogg": head[:4] == b"OggS",
                "audio/mp4": head[4:8] == b"ftyp"}[ctype]
    if len(data) < 64 or not magic_ok:
        raise HTTPException(415, "that isn't an audio recording")
    _room(mid, u["id"])
    d = _notes_dir(mid)
    d.mkdir(parents=True, exist_ok=True)
    name = uuid.uuid4().hex + AUDIO[ctype]
    p = d / name
    p.write_bytes(data)
    real = _audio_seconds(p)
    if real is not None and real > VOICE_MAX_SECONDS + 1:
        p.unlink(missing_ok=True)
        raise HTTPException(400, "voice notes are limited to 60 seconds")
    nid = db.run("""INSERT INTO viewer_notes (match_id, user_id, role, t, at, kind, audio, mime, dur, created)
                    VALUES (?, ?, ?, ?, ?, 'voice', ?, ?, ?, ?)""", mid, u["id"], role, t, at, name, ctype,
                 round(real if real is not None else dur, 1), db.now())
    return _note_view(db.one("SELECT * FROM viewer_notes WHERE id = ?", nid), m, u, role, _names())


def _note_access(request, mid, nid):
    mn = _main()
    u = mn.need_user(request)
    m, role = mn.view_match(u, mid)
    n = db.one("SELECT * FROM viewer_notes WHERE id = ? AND match_id = ?", nid, mid)
    if not n or not _visible(m, u, role, [n]):
        raise HTTPException(404)
    return u, m, role, n


@router.get("/matches/{mid}/viewer/notes/{nid}/audio")
def viewer_audio(request: Request, mid: int, nid: int):
    u, m, role, n = _note_access(request, mid, nid)
    if n["kind"] != "voice" or not n["audio"] or not AUDIO_NAME.fullmatch(n["audio"]) or n["mime"] not in AUDIO:
        raise HTTPException(404)
    p = _notes_dir(mid) / n["audio"]
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type=n["mime"], headers={"Cache-Control": "private, no-store"})


@router.post("/matches/{mid}/viewer/notes/{nid}/delete")
def viewer_note_delete(request: Request, mid: int, nid: int):
    u, m, role, n = _note_access(request, mid, nid)
    if n["user_id"] != u["id"] and role != "owner":
        raise HTTPException(403, "only the author or the player can delete this")
    if n["kind"] == "voice" and n["audio"] and AUDIO_NAME.fullmatch(n["audio"]):
        (_notes_dir(mid) / n["audio"]).unlink(missing_ok=True)
    db.run("DELETE FROM viewer_notes WHERE id = ?", nid)
    return {"ok": True}


# ---------------------------------------------------------------- page
@router.get("/matches/{mid}/view", response_class=HTMLResponse)
def viewer_page(request: Request, mid: int, t: float, n: int | None = None):
    u, m, role, blur, t = _access(request, mid, t)
    mn = _main()
    times = sorted(mn._allowed_times(m, role))
    k = round(t, 2)
    prev = max((x for x in times if x < k), default=None)
    nxt = min((x for x in times if x > k), default=None)
    run = Path(m["run_dir"])
    kind = None
    try:
        from . import matchinfo
        fixed = matchinfo.type_fixes(mid).get(k)
        c = next((c for c in json.loads((run / "classes.json").read_text()) if round(c["t"], 2) == k), {})
        side, fam = c.get("side"), c.get("family")
        kind = fixed or (f"{side} {fam}" if side and fam and "unclear" not in (side, fam) else None)
    except Exception:
        pass
    has_report = (run / "report.json").exists()
    back = (f"/coach/matches/{mid}", "Coach review") if role == "coach" else \
        ((f"/matches/{mid}/report", "Report") if has_report else (f"/matches/{mid}/strokes", "Measurements and clips"))
    return _tpl.TemplateResponse(request, "viewer.html", {
        "u": u, "m": m, "role": role, "blur": blur, "t": t, "ts": _ts(t), "kind": kind, "prev": prev, "next": nxt,
        "n_strokes": len(times), "idx": times.index(k) + 1 if k in times else None, "back": back,
        "open_note": n, "colors": ["#ff7a1a", "#3b82f6", "#2fd27a", "#ffc24a", "#ff6b5e", "#ffffff"]})
