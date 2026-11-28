"""Shared helpers for the ball / table / racket modules (table.py, ball.py, ball_features.py, racket.py,
rallies_auto.py, serves.py). Classical CV only; the video is only ever read.

All coordinates are in the UPRIGHT original video frame (detect_meta.json W x H), like dense.jsonl.
"""
import json, math, os, re, subprocess, tempfile
from pathlib import Path

import numpy as np

# COCO keypoint indices
NOSE, LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP, LKN, RKN, LAN, RAN = 0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
MINC = 0.35

TABLE_CM = (274.0, 152.5)   # length, width
TABLE_H_CM = 76.0
NET_H_CM = 15.25
BALL_CM = 4.0


def load_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


JUDGE_NOT_STROKE = re.compile(r"not a stroke|toss only|no separate (serve|stroke)|continuation of (the )?preceding", re.I)
JUDGE_NOT_SERVE = re.compile(r"not a serve", re.I)


def judge_flags(run):
    """{time (2 dp): "not_stroke" | "not_serve"} from the judging AI's own notes (ai_results.json "not_judgeable"):
    it sees the stroke's frames once more and sometimes answers "pre-serve, not a stroke", "toss only" or "rally
    stroke, not a serve" for a moment the check kept. the match 2 player, 19 Nov 2026: 14 of the 42 judged strokes, all but one
    serve-type, which the report still counted as judged strokes. Checked frame by frame (22 Nov), "pre-serve, not a
    stroke" was the ball being bounced before the serve twice but the toss of a real serve six times (the frames it
    was shown stop before the strike), and "not a serve" was a real serve once and a receive once. So these flags only
    mean "no technique was judged here" (app/report.py): they never remove strokes from rallies or serves."""
    res = load_json(Path(run) / "ai_results.json", {}) or {}
    out = {}
    for j in res.get("judged", []):
        txt = " ".join(str(x) for x in j.get("not_judgeable", []))
        k = round(j["t"], 2)
        if JUDGE_NOT_STROKE.search(txt):
            out[k] = "not_stroke"
        elif JUDGE_NOT_SERVE.search(txt) and out.get(k) != "not_stroke":
            out[k] = "not_serve"
    return out


def kept_strokes(run, suffix=""):
    """The player's strokes without the ones the AI check rejected (classes_final.json: is_stroke false = walking,
    picking up the ball, bouncing it before a serve...). Before the AI check (or without AI) all strokes count.
    Rallies, serves and the summary use this, so non-strokes never become rally hits, serves or statistics."""
    strokes = load_json(Path(run) / f"strokes{suffix}.json", []) or []
    final = load_json(Path(run) / f"classes_final{suffix}.json")
    if not final:
        return strokes
    out = {round(c["t"], 2) for c in final if c.get("is_stroke") is False}
    return [s for s in strokes if round(s["t"], 2) not in out]


def rejected_times(run, suffix=""):
    """Times of the 'strokes' the AI check rejected (sorted): a ball turning near the player's hand at such a moment
    is the ball being bounced or caught, not a hit."""
    final = load_json(Path(run) / f"classes_final{suffix}.json") or []
    return sorted(c["t"] for c in final if c.get("is_stroke") is False)


def write_json(path, obj, indent=None):
    """UTF-8, atomic (temp file + os.replace)."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def load_jsonl(path):
    out = []
    p = Path(path)
    if not p.exists():
        return out
    with open(p, encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue           # half-written last line
    return out


def meta(run):
    return load_json(Path(run) / "detect_meta.json")


class Dense:
    """30 fps pose of the selected player (dense.jsonl) with nearest-time lookup."""

    def __init__(self, run, name="dense.jsonl"):
        rows = [r for r in load_jsonl(Path(run) / name) if "kp" in r and "t" in r]   # dense_opp.jsonl: the opponent
        rows.sort(key=lambda r: r["t"])
        self.rows = rows
        self.t = np.array([r["t"] for r in rows]) if rows else np.zeros(0)
        self.kp = np.array([r["kp"] for r in rows], float) if rows else np.zeros((0, 17, 3))
        self.box = np.array([r["box"] for r in rows], float) if rows else np.zeros((0, 4))

    def near(self, t, tol=0.06):
        """Index of the pose row nearest to t (None if none within tol)."""
        if not len(self.t):
            return None
        j = int(np.searchsorted(self.t, t))
        cands = [k for k in (j - 1, j) if 0 <= k < len(self.t)]
        k = min(cands, key=lambda k: abs(self.t[k] - t))
        return k if abs(self.t[k] - t) <= tol else None

    def point(self, t, idx, tol=0.06):
        k = self.near(t, tol)
        if k is None or self.kp[k, idx, 2] < MINC:
            return None
        return self.kp[k, idx, :2].copy()

    def wrist(self, t, hand="right", tol=0.06):
        """Racket-hand wrist (falls back to the elbow)."""
        w, e = (RWR, REL) if hand == "right" else (LWR, LEL)
        p = self.point(t, w, tol)
        return p if p is not None else self.point(t, e, tol)

    def height(self, t, tol=0.2):
        k = self.near(t, tol)
        return None if k is None else float(self.box[k, 3] - self.box[k, 1])


class People:
    """Everyone from detections.jsonl (4 fps), minus the selected player (player.jsonl box, IoU > 0.4)."""

    def __init__(self, run, t0=None, t1=None):
        run = Path(run)
        mine = {}
        for r in load_jsonl(run / "player.jsonl"):
            if t0 is None or (t0 - 1 <= r["t"] <= t1 + 1):
                mine[round(r["t"], 3)] = r["box"]
        self.by_t = {}
        for r in load_jsonl(run / "detections.jsonl"):
            if t0 is not None and not (t0 - 1 <= r["t"] <= t1 + 1):
                continue
            b = mine.get(round(r["t"], 3))
            if b is not None and iou(b, r["box"]) > 0.4:
                continue
            self.by_t.setdefault(round(r["t"], 3), []).append(r)
        self.ts = np.array(sorted(self.by_t)) if self.by_t else np.zeros(0)

    def interp(self, t, tol=0.3):
        """[(track id, keypoints (17x3), box height)] at time t, linearly interpolated between the two 4 fps
        samples around t (same track id), else the nearest sample within tol."""
        if not len(self.ts):
            return []
        j = int(np.searchsorted(self.ts, t))
        a = self.ts[j - 1] if j > 0 else None
        b = self.ts[j] if j < len(self.ts) else None
        A = {r["tid"]: r for r in self.by_t[a]} if a is not None and t - a <= tol else {}
        B = {r["tid"]: r for r in self.by_t[b]} if b is not None and b - t <= tol else {}
        out = []
        for tid in set(A) | set(B):
            ra, rb = A.get(tid), B.get(tid)
            if ra is not None and rb is not None and b > a:
                w = (t - a) / (b - a)
                kp = (1 - w) * np.array(ra["kp"]) + w * np.array(rb["kp"])
                bh = (1 - w) * (ra["box"][3] - ra["box"][1]) + w * (rb["box"][3] - rb["box"][1])
            else:
                r = ra if ra is not None and (rb is None or t - a <= b - t) else rb
                if r is None or abs(t - (a if r is ra else b)) > 0.13:
                    continue
                kp, bh = np.array(r["kp"]), r["box"][3] - r["box"][1]
            out.append((tid, kp, float(bh)))
        return out

    def at(self, t, tol=0.2):
        if not len(self.ts):
            return []
        k = int(np.argmin(abs(self.ts - t)))
        return self.by_t[self.ts[k]] if abs(self.ts[k] - t) <= tol else []


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def frames(video, start=0.0, end=None, fps=None, scale=1.0, crop=None, W=None, H=None):
    """Yield (t, bgr image) decoded by ffmpeg (auto-rotated upright). crop = (x0, y0, w, h) in upright original
    pixels, applied before scaling; fps = output rate (None = native). Streams frames; never buffers the video."""
    # always resample to a constant rate: phones record variable frame rate, and frame n must be at start + n / rate
    rate = fps or probe_fps(video)
    vf = [f"fps={rate}"]
    if crop:
        x0, y0, w, h = [int(v) for v in crop]
        w, h = w // 2 * 2, h // 2 * 2
        vf.append(f"crop={w}:{h}:{x0}:{y0}")
    else:
        w, h = int(W), int(H)
    ow, oh = int(round(w * scale / 2) * 2), int(round(h * scale / 2) * 2)
    if (ow, oh) != (w, h):
        vf.append(f"scale={ow}:{oh}:flags=area")
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{max(0.0, start):.3f}"]
    if end is not None:
        cmd += ["-to", f"{end:.3f}"]
    cmd += ["-protocol_whitelist", "file,pipe", "-i", str(video), "-an", "-sn", "-dn", "-map", "0:v:0"]
    if vf:
        cmd += ["-vf", ",".join(vf)]
    cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    err = tempfile.TemporaryFile()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, bufsize=ow * oh * 3)
    n = 0
    try:
        while True:
            buf = proc.stdout.read(ow * oh * 3)
            if len(buf) < ow * oh * 3:
                break
            yield round(start + n / rate, 4), np.frombuffer(buf, np.uint8).reshape(oh, ow, 3)
            n += 1
    finally:
        proc.kill(); proc.wait(); err.close()


def probe_fps(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=r_frame_rate,avg_frame_rate", "-of", "json", "-protocol_whitelist", "file,pipe",
                          "-i", str(video)], capture_output=True, text=True).stdout
    s = json.loads(out or "{}").get("streams", [{}])[0]
    for k in ("r_frame_rate", "avg_frame_rate"):
        try:
            a, b = str(s.get(k, "0/0")).split("/")
            if float(b) and float(a):
                return float(a) / float(b)
        except ValueError:
            pass
    return 30.0


def grab(video, t, scale=1.0, crop=None, W=None, H=None):
    for _, im in frames(video, t, None, None, scale, crop, W, H):
        return im.copy()
    return None


# ---------- table helpers (table.json written by table.py) ----------

def table_at(table, t):
    """The table estimate (one camera set-up) valid at time t, or None."""
    if not table or not table.get("shots"):
        return None
    best = None
    for s in table["shots"]:
        if s["t0"] - 0.05 <= t <= s["t1"] + 0.05:
            return s if s.get("polygon") else None
        d = min(abs(t - s["t0"]), abs(t - s["t1"]))
        if best is None or d < best[0]:
            best = (d, s)
    # between samples: use the nearest set-up only if very close in time
    return best[1] if best and best[0] < 1.0 and best[1].get("polygon") else None


def in_poly(poly, p, margin=0.0):
    import cv2
    if not poly:
        return False
    return cv2.pointPolygonTest(np.array(poly, np.float32), (float(p[0]), float(p[1])), True) >= -margin


def line_y_at(line, x):
    (x0, y0), (x1, y1) = line
    if abs(x1 - x0) < 1e-6:
        return (y0 + y1) / 2
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def side_of(line, p):
    """Sign of the point relative to the directed line (cross product)."""
    (x0, y0), (x1, y1) = line
    return float(np.sign((x1 - x0) * (p[1] - y0) - (y1 - y0) * (p[0] - x0)))


def to_table_cm(shot, p):
    """Image point -> table-plane coordinates in cm (x along the length from the player's end, y across), if the
    shot has a homography; else None."""
    Hm = shot.get("homography") if shot else None
    if not Hm:
        return None
    try:
        Hi = np.linalg.inv(np.array(Hm, float))
    except np.linalg.LinAlgError:                  # a degenerate table fit (older table.json): no table position
        return None
    v = Hi @ np.array([p[0], p[1], 1.0])
    if not np.isfinite(v).all() or abs(v[2]) < 1e-12:
        return None
    return [round(float(v[0] / v[2]), 1), round(float(v[1] / v[2]), 1)]


def ppcm_at(shot, p):
    """Pixels per cm at image point p ON THE TABLE PLANE from the table homography (the less foreshortened table
    direction, ~ the vertical scale there), or None without a homography."""
    Hm = shot.get("homography") if shot else None
    if not Hm:
        return None
    Hm = np.array(Hm, float)
    q = to_table_cm(shot, p)

    def proj(u):
        v = Hm @ np.array([u[0], u[1], 1.0])
        return v[:2] / v[2]
    q = np.clip(np.array(q, float), [-60, -60], [334, 212])
    jx = np.linalg.norm(proj(q + [10, 0]) - proj(q)) / 10
    jy = np.linalg.norm(proj(q + [0, 10]) - proj(q)) / 10
    return float(max(jx, jy))


class Balls:
    """ball_tracks.json helpers: every tracked point and every event, in time order."""

    def __init__(self, run):
        self.data = load_json(Path(run) / "ball_tracks.json", {"tracks": []}) or {"tracks": []}
        pts = []
        for tr in self.data.get("tracks", []):
            for p in tr["points"]:
                pts.append((p[0], p[1], p[2], p[3], tr["id"]))
        pts.sort()
        self.pts = pts
        self.t = np.array([p[0] for p in pts]) if pts else np.zeros(0)
        self.events = sorted((dict(e, track=tr["id"]) for tr in self.data.get("tracks", []) for e in tr["events"]),
                             key=lambda e: e["t"])

    def between(self, t0, t1):
        if not len(self.t):
            return []
        i, j = np.searchsorted(self.t, t0), np.searchsorted(self.t, t1, side="right")
        return self.pts[i:j]

    def diameter_px(self, t0=None, t1=None):
        """Median ball diameter (2 r) of the tracked points, optionally in a time window."""
        ps = self.pts if t0 is None else self.between(t0, t1)
        r = [p[3] for p in ps if p[3]]
        return 2 * float(np.median(r)) if len(r) >= 5 else None


def fit_velocity(points):
    """Least-squares velocity (px/s) of [(t, x, y, ...)]; None with fewer than 2 points."""
    if len(points) < 2:
        return None
    T = np.array([p[0] for p in points]); X = np.array([p[1] for p in points]); Y = np.array([p[2] for p in points])
    if np.ptp(T) <= 0:
        return None
    return np.array([np.polyfit(T, X, 1)[0], np.polyfit(T, Y, 1)[0]])


def scale_near(table, balls, t, p):
    """(px per cm, source, confidence) for measurements near image point p at time t: table homography, else the
    tracked ball's size (4 cm), else the table edge length (a lower bound)."""
    sh = table_at(table, t)
    s = ppcm_at(sh, p) if sh else None
    if s:
        return s, "table homography", 0.7
    d = balls.diameter_px(t - 1.5, t + 1.5) if balls else None
    if d:
        return d / BALL_CM, "ball size (blur widens it: rough)", 0.35
    if sh and sh.get("px_per_cm"):
        return sh["px_per_cm"], sh.get("scale_from") or "table edge", 0.2
    return None, None, 0.0
