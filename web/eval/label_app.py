"""Hand-labelling page for the regression set (Phase 0 of the Nov 2026 feature plan): the labels still to make.

python eval/label_app.py --port 8790                       # open http://127.0.0.1:8790
python eval/label_app.py --prefill 3-22                    # extract frames + write unconfirmed suggestions
python eval/label_app.py --port 8790 --labels-dir <copy>   # label a copy of eval/labels (testing)

Three modes per match, all writing NEW keys into eval/labels/match_<N>.json (existing keys are never touched; a
match_<N>.json.bak is kept before the first write):
- visibility_5s : one frame every 5 s; which detection box is the player / the opponent, "in view but no box", or
                  "not in view"; plus which end (near/far) each is at;
- table_setups  : one still per camera set-up; 4 table corners + 2 net posts (source-video pixels);
- serves_all    : every serve of the match: contact time and server (+ label_meta.serves_complete when done).
Entries carry "confirmed": true only when the owner made or accepted them; automatic suggestions are "confirmed": false
and are never scored (eval/score_more.py reads only confirmed ones).

Read only on data/matches (the run folders and the videos). Frames and a small seekable proxy video are extracted
on demand with ffmpeg into eval/cache/<N>/ (one ffmpeg at a time: the machine is shared with batch jobs).
Binds 127.0.0.1 only. Not part of the main app.
"""
import argparse, json, os, queue, re, shutil, sqlite3, subprocess, sys, threading, time
from pathlib import Path

import numpy as np

WEB = Path(__file__).resolve().parents[1]
EVAL = WEB / "eval"
UI = EVAL / "label_ui"
CACHE = EVAL / "cache"
STEP = 5.0                                   # visibility grid (s): Phase 0 asks for one label every 5 s
CHUNK = 60.0                                 # frames are extracted in 60-s pieces, so the first ones show in ~2 s
VIS_W = 1280                                 # cached frame width (720p videos stay native)
SAMPLE_FPS = 4                               # pipeline/detect.py's sample rate (detect_meta.json "sample_fps")
PROXY_W = 640                                # serve-mode proxy video width (seekable mp4 with sound)

CFG = {"labels": EVAL / "labels", "runs": WEB / "data" / "matches", "db": WEB / "data" / "app.db"}


# ---------------------------------------------------------------- small helpers

def load(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def jsonl(p):
    out = []
    try:
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    except OSError:
        pass
    return out


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def tkey(t):
    return f"{float(t):.1f}"


def run_dir(mid):
    return Path(CFG["runs"]) / str(mid) / "run"


def labels_path(mid):
    return Path(CFG["labels"]) / f"match_{mid}.json"


def cache_dir(mid):
    d = CACHE / str(mid)
    d.mkdir(parents=True, exist_ok=True)
    return d


def match_ids():
    return sorted(int(m.group(1)) for p in Path(CFG["labels"]).glob("match_*.json")
                  if (m := re.fullmatch(r"match_(\d+)\.json", p.name)))


# ---------------------------------------------------------------- label file (same layout as the seed files)

def _compact(v):
    return json.dumps(v, ensure_ascii=False, separators=(", ", ": "))


def _value_text(v):
    """A new key's value in the seed files' layout: one list item per line."""
    if isinstance(v, list) and v:
        return "[\n" + ",\n".join("    " + _compact(it) for it in v) + "\n  ]"
    return _compact(v)


def _spans(text):
    """{key: (start, end)} of each top-level value in the JSON text."""
    dec, i, out = json.JSONDecoder(), text.index("{") + 1, {}

    def ws(j):
        while text[j] in " \t\r\n":
            j += 1
        return j
    while True:
        i = ws(i)
        if text[i] == "}":
            return out, i
        if text[i] == ",":
            i = ws(i + 1)
        k, i = dec.raw_decode(text, i)
        i = ws(i)
        assert text[i] == ":"
        i = ws(i + 1)
        _, j = dec.raw_decode(text, i)
        out[k] = (i, j)
        i = j


OWN = ("label_meta", "visibility_5s", "table_setups", "serves_all")       # the only keys this tool writes


def render_labels(text, d):
    """The file text with only OUR keys replaced or appended: every other key keeps its exact bytes (the seed files
    were written by hand, with their own number formatting)."""
    spans, close = _spans(text)
    parts, pos = [], 0
    for k, (a, b) in sorted(spans.items(), key=lambda kv: kv[1][0]):
        if k in OWN and k in d:
            parts += [text[pos:a], _value_text(d[k])]
            pos = b
    parts.append(text[pos:close])
    tail = [k for k in OWN if k in d and k not in spans]
    body = "".join(parts).rstrip()
    for k in tail:
        body += f",\n  {json.dumps(k)}: {_value_text(d[k])}"
    return body + "\n" + text[close:]


_wlock = threading.Lock()


def update_labels(mid, fn):
    """Read-modify-write of one label file. fn(d) edits only the new keys. A .bak of the untouched file is made
    before the first write ever (never overwritten later), and writes are atomic (tmp + replace)."""
    p = labels_path(mid)
    with _wlock:
        raw = p.read_bytes().decode("utf-8")          # bytes: keep the file's own line endings (LF)
        d = json.loads(raw)
        before = set(d)
        fn(d)
        missing = before - set(d)
        if missing:                                # never drop a key someone else relies on
            raise RuntimeError(f"refusing to remove keys {sorted(missing)}")
        bak = p.with_name(p.name + ".bak")
        if not bak.exists():
            shutil.copy2(p, bak)
        tmp = p.with_name(p.name + ".tmp")
        text = render_labels(raw, d)
        if json.loads(text) != d:                  # the text must say exactly what we meant to write
            raise RuntimeError("label file rendering mismatch")
        tmp.write_bytes(text.encode("utf-8"))
        os.replace(tmp, p)
        return d


def meta_of(d):
    m = d.setdefault("label_meta", {})
    m.setdefault("tool", "eval/label_app.py")
    m.setdefault("schema", 1)
    m.setdefault("serves_complete", False)
    m["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return m


# ---------------------------------------------------------------- match facts (read only)

_info = {}


def info(mid):
    if mid in _info:
        return _info[mid]
    run = run_dir(mid)
    dm = load(run / "detect_meta.json", {}) or {}
    i = {"id": mid, "video": dm.get("video"), "W": dm.get("W"), "H": dm.get("H"),
         "duration": dm.get("duration"), "fps": dm.get("fps") or 30.0, "title": f"match {mid}", "player": "player",
         "opponent": "opponent"}
    try:
        c = sqlite3.connect(f"file:{CFG['db']}?mode=ro", uri=True)
        r = c.execute("SELECT title, video_path, player_id FROM matches WHERE id = ?", (mid,)).fetchone()
        if r:
            i["title"] = r[0] or i["title"]
            i["video"] = i["video"] or r[1]
            p = c.execute("SELECT name FROM players WHERE id = ?", (r[2],)).fetchone()
            if p and p[0]:
                i["player"] = p[0]
            m = re.search(r"\bvs\.?\s+([^(,]+)", r[0] or "")
            if m:
                i["opponent"] = m.group(1).strip()
        c.close()
    except sqlite3.Error:
        pass
    if not i["video"] or not Path(i["video"]).exists():
        vids = [p for p in (run.parent).iterdir() if p.is_file() and p.suffix.lower() in (".mkv", ".mp4", ".webm", ".mov")] \
            if run.parent.exists() else []
        i["video"] = str(vids[0]) if vids else None
    if not i["W"] and i["video"]:
        i.update(_probe(i["video"]))
    _info[mid] = i
    return i


def _probe(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height:format=duration", "-of", "json", str(video)],
                         capture_output=True, text=True).stdout
    j = json.loads(out or "{}")
    s = (j.get("streams") or [{}])[0]
    return {"W": s.get("width"), "H": s.get("height"), "duration": float((j.get("format") or {}).get("duration") or 0)}


def grid_times(mid):
    dur = info(mid)["duration"] or 0
    return [round(k * STEP, 1) for k in range(int(dur // STEP) + 1) if k * STEP <= dur - 0.5]


# ---------------------------------------------------------------- detections and suggestions on the 5-s grid

def build_grid(mid):
    """{t: {"dets": [{tid, box, conf}], "sug": {...}}} for t on the 5-s grid, cached in eval/cache/<N>/grid.json.
    Suggestions (never labels): the app's own follow (player.jsonl / player_opp.jsonl) at that instant, else a
    detection whose track the follow used elsewhere ("track")."""
    cp = cache_dir(mid) / "grid.json"
    run = run_dir(mid)
    src = run / "detections.jsonl"
    g = load(cp)
    if g and g.get("src_mtime") == (src.stat().st_mtime if src.exists() else None):
        return g
    ts = grid_times(mid)
    want = {tkey(t): t for t in ts}
    dets = {k: [] for k in want}
    for r in jsonl(src):
        k = tkey(round(r["t"] / STEP) * STEP)
        if k in dets and abs(r["t"] - want[k]) < 0.13:
            dets[k].append({"tid": r.get("tid"), "box": [round(v, 1) for v in r["box"]], "conf": round(r.get("conf", 0), 2)})
    follow = {}
    for role, fn in (("player", "player.jsonl"), ("opponent", "player_opp.jsonl")):
        rows = jsonl(run / fn)
        tids = {}
        for r in rows:
            if r.get("tid") is not None:
                tids[r["tid"]] = tids.get(r["tid"], 0) + 1
        at = {}
        for r in rows:
            k = tkey(round(r["t"] / STEP) * STEP)
            if k in want and abs(r["t"] - want[k]) < 0.13:
                at[k] = r
        follow[role] = (at, {t for t, n in tids.items() if n >= 4})
    out = {}
    for k, t in want.items():
        ds = dets[k]
        sug = {}
        for role in ("player", "opponent"):
            at, tids = follow[role]
            r = at.get(k)
            if r:
                best = max(range(len(ds)), key=lambda j: iou(ds[j]["box"], r["box"]), default=None)
                if best is not None and iou(ds[best]["box"], r["box"]) >= 0.5:
                    sug[role] = {"state": "box", "i": best, "src": "follow"}
                else:
                    sug[role] = {"state": "nobox", "src": "follow (no detection box)", "box": [round(v, 1) for v in r["box"]]}
                continue
            cand = [j for j, d in enumerate(ds) if d["tid"] in tids]
            if cand:
                sug[role] = {"state": "box", "i": max(cand, key=lambda j: ds[j]["conf"]), "src": "track"}
        if sug.get("player", {}).get("i") is not None and sug.get("player", {}).get("i") == sug.get("opponent", {}).get("i"):
            # the same box can't be both: the follow beats a track guess
            if sug["opponent"]["src"] == "follow" and sug["player"]["src"] != "follow":
                del sug["player"]
            else:
                del sug["opponent"]
        out[k] = {"t": t, "dets": ds, "sug": sug}
    g = {"src_mtime": src.stat().st_mtime if src.exists() else None, "step": STEP, "frames": out}
    (cache_dir(mid) / "grid.json").write_text(json.dumps(g), encoding="utf-8")
    return g


def end_of(box, other_box, net_y):
    """near/far from the image: the person whose feet are lower in the frame is nearer the camera; alone, compare
    the feet with the net's height in the image (labelled table, else the app's guess)."""
    if not box:
        return None
    if other_box:
        return "near" if box[3] >= other_box[3] else "far"
    if net_y is not None:
        return "near" if box[3] >= net_y else "far"
    return None


# ---------------------------------------------------------------- camera set-ups and table guesses

def _sig(path):
    """A blurred, normalised 320x180 grey thumbnail (None when the frame is missing)."""
    import cv2
    if not Path(path).exists():
        return None
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        return None
    s = cv2.resize(cv2.GaussianBlur(im, (0, 0), 2), (320, 180), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (s - s.mean()) / (s.std() + 1e-6)


SETUP_CHANGE = 0.45      # median |difference| of the 64x36 thumbnails (z units): another view / a cut
SETUP_SHIFT = 4.0        # px at 320 wide (1.25% of the width, ~24 px at 1920): the camera was nudged or drifted.
                         # 2 px split drifting phone stands into 14 pieces (match 21); 4 px gives 50 set-ups in 20
SETUP_MIN_S = 10.0       # shorter pieces are merged into the next set-up


def setup_cuts(mid):
    """Camera set-up boundaries from the cached 5-s frames, two tests against the current set-up's reference (the
    median of its first frames):
    - change: the median per-pixel difference of 64x36 thumbnails. A median ignores the players (well under half
      the frame), so only another view crosses it (match 3: the camera is carried to the other end between games);
    - shift: the whole-picture translation by phase correlation (320x180). It finds a nudged tripod that the median
      misses (matches 4, 6, 21: the stand drifts and the table moves by tens of pixels; tripods: 0.0-0.6 px).
    A new set-up needs two frames in a row that agree with each other (one odd frame - someone walking past the
    lens - is not a set-up); pieces under 10 s are merged into the next one."""
    import cv2
    ts = grid_times(mid)
    d = cache_dir(mid) / "vis"
    sigs = [(t, _sig(d / f"{tkey(t)}.jpg")) for t in ts]
    sigs = [(t, s) for t, s in sigs if s is not None]
    if not sigs:
        return [], []
    win = cv2.createHanningWindow((320, 180), cv2.CV_32F)
    small = lambda a: cv2.resize(a, (64, 36), interpolation=cv2.INTER_AREA)
    change = lambda a, b: float(np.median(np.abs(small(a) - small(b))))
    shift = lambda a, b: float(np.hypot(*cv2.phaseCorrelate(a, b, win)[0]))
    differs = lambda a, b: change(a, b) > SETUP_CHANGE or shift(a, b) > SETUP_SHIFT
    cuts, ref, series = [sigs[0][0]], [sigs[0][1]], []
    for i in range(1, len(sigs)):
        t, s = sigs[i]
        r = np.median(np.stack(ref[:6]), axis=0) if len(ref) > 1 else ref[0]
        dd, sh = change(s, r), shift(r, s)
        series.append([t, round(dd, 3), round(sh, 1)])
        if (dd > SETUP_CHANGE or sh > SETUP_SHIFT) and i + 1 < len(sigs)                 and not differs(s, sigs[i + 1][1]) and differs(r, sigs[i + 1][1]):
            cuts.append(t); ref = [s]
        elif dd <= SETUP_CHANGE and sh <= SETUP_SHIFT:
            ref.append(s)
    ends = cuts[1:] + [ts[-1] + STEP]
    keep = [c for c, e in zip(cuts, ends) if e - c >= SETUP_MIN_S or c == cuts[-1]]
    if keep and keep[0] != cuts[0]:
        keep[0] = cuts[0]                         # the first set-up always starts at the start
    return keep or cuts[:1], series


def _poly_align(ref, p):
    """p's corners re-ordered (rotation / direction) to sit on ref's corners."""
    p = np.asarray(p, float)
    best = None
    for q in (p, p[::-1]):
        for k in range(4):
            r = np.roll(q, k, axis=0)
            e = float(np.linalg.norm(r - ref, axis=1).sum())
            if best is None or e < best[0]:
                best = (e, r)
    return best[1]


def table_guess(mid, t0, t1):
    """The app's table for one set-up: table.json shots inside [t0, t1] grouped by place; the group with the
    most time (x confidence) wins; median corners and net line. None when the app found nothing there."""
    tb = load(run_dir(mid) / "table.json", {}) or {}
    shots = [s for s in tb.get("shots") or [] if s.get("polygon") and len(s["polygon"]) == 4
             and s["t1"] >= t0 and s["t0"] <= t1]
    if not shots:
        return None
    W = info(mid)["W"] or 1920
    groups = []
    for s in shots:
        c = np.mean(s["polygon"], axis=0)
        w = (min(s["t1"], t1) - max(s["t0"], t0) + 0.5) * (s.get("conf") or 0.3)
        for g in groups:
            if np.linalg.norm(g["c"] - c) < 0.05 * W:
                g["m"].append(s); g["w"] += w; break
        else:
            groups.append({"c": c, "m": [s], "w": w})
    g = max(groups, key=lambda g: g["w"])
    ref = np.asarray(g["m"][0]["polygon"], float)
    poly = np.median(np.stack([_poly_align(ref, s["polygon"]) for s in g["m"]]), axis=0)
    nets = [s["net"]["line"] for s in g["m"] if (s.get("net") or {}).get("line")]
    net = np.median(np.stack([np.asarray(n, float) if n[0][1] <= n[1][1] else np.asarray(n[::-1], float)
                              for n in nets]), axis=0).tolist() if nets else None
    share = sum(min(s["t1"], t1) - max(s["t0"], t0) for s in g["m"]) / max(1.0, t1 - t0)
    H = info(mid)["H"] or 1080
    x, y = poly[:, 0], poly[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))
    if area < 0.01 * W * H:
        # a sliver (match 22: a piece of barrier) - its handles would sit on top of each other; start from the
        # default shape instead
        return None
    return {"corners": [[round(x, 1), round(y, 1)] for x, y in poly], "net": [[round(x, 1), round(y, 1)] for x, y in net] if net else None,
            "from": f"table.json: {len(g['m'])} of {len(shots)} shots agree ({min(1.0, share):.0%} of the time)"}


def default_table(mid):
    i = info(mid)
    W, H = i["W"] or 1920, i["H"] or 1080
    c = [[.36 * W, .45 * H], [.64 * W, .45 * H], [.70 * W, .68 * H], [.30 * W, .68 * H]]
    return {"corners": [[round(x, 1), round(y, 1)] for x, y in c],
            "net": [[.5 * W, .43 * H], [.5 * W, .70 * H]], "from": "no app table here: a default shape"}


def net_y_at(d, mid, t):
    for s in d.get("table_setups") or []:
        if s["t0"] <= t <= s["t1"] and s.get("net"):
            return (s["net"][0][1] + s["net"][1][1]) / 2
    return None


# ---------------------------------------------------------------- frame and proxy extraction (one ffmpeg at a time)

class Extractor(threading.Thread):
    """One worker, one ffmpeg at a time. Priority 0 = a chunk the page is waiting for, 1 = the rest of that match,
    5 = prefill / proxy video. Before a long job it waits for 3 GB free memory (shared machine, Nov 2026 brief)."""

    def __init__(self):
        super().__init__(daemon=True)
        self.q = queue.PriorityQueue()
        self.n = 0
        self.busy = None
        self.done = set()
        self.queued = set()
        self.proxy_progress = {}
        self.lock = threading.Lock()

    def want_chunk(self, mid, a, prio):
        key = ("chunk", mid, a)
        with self.lock:
            if key in self.done:
                return
            if key in self.queued and prio > 0:
                return
            self.queued.add(key)
            self.n += 1
            self.q.put((prio, self.n, key))

    def want_match(self, mid, prio=1):
        dur = info(mid)["duration"] or 0
        a = 0.0
        while a < dur:
            if not self._chunk_complete(mid, a):
                self.want_chunk(mid, a, prio)
            a += CHUNK

    def want_proxy(self, mid, prio=5):
        if (cache_dir(mid) / "proxy.mp4").exists():
            return
        key = ("proxy", mid, 0)
        with self.lock:
            if key in self.queued:
                return
            self.queued.add(key); self.n += 1
            self.q.put((prio, self.n, key))

    @staticmethod
    def _chunk_times(mid, a):
        last = grid_times(mid)[-1] if grid_times(mid) else -1
        return [a + k * STEP for k in range(int(CHUNK / STEP)) if a + k * STEP <= last]

    def _chunk_complete(self, mid, a):
        """All frames there, or the job ran (a frame ffmpeg can't give will not appear by waiting)."""
        if ("chunk", mid, a) in self.done:
            return True
        d = cache_dir(mid) / "vis"
        return all((d / f"{tkey(t)}.jpg").exists() for t in self._chunk_times(mid, a))

    def run(self):
        while True:
            prio, _, key = self.q.get()
            kind, mid, a = key
            try:
                if kind == "chunk" and not self._chunk_complete(mid, a):
                    self.busy = f"frames {mid} @{a:.0f}s"
                    self._extract_chunk(mid, a)
                elif kind == "proxy":
                    self._wait_memory()
                    self.busy = f"proxy video {mid}"
                    self._proxy(mid)
            except Exception as e:                                     # keep serving; the page shows the gap
                print(f"extract {key} failed: {e}", file=sys.stderr, flush=True)
            finally:
                with self.lock:
                    self.done.add(key) if kind == "chunk" else None
                    self.queued.discard(key)
                self.busy = None

    @staticmethod
    def _wait_memory():
        try:
            import psutil
            for _ in range(120):
                if psutil.virtual_memory().available > 3e9:
                    return
                time.sleep(5)
        except ImportError:
            pass

    def _extract_chunk(self, mid, a):
        import cv2
        sys.path.insert(0, str(WEB / "pipeline"))
        import cvcommon
        i = info(mid)
        d = cache_dir(mid) / "vis"; d.mkdir(exist_ok=True)
        W, H = i["W"], i["H"]
        scale = min(1.0, VIS_W / W)
        # The very decode pipeline/detect.py used (cvcommon.frames: ffmpeg -ss + fps=4), keeping every 20th frame, so
        # the picture is the one the detections were made on. Not ffmpeg's fps=1/5: it picks the LAST frame of each
        # 5-s window, about 2.4 s late (checked on match 15: the "15.0" frame matched the detections at 17.25 s).
        keep = int(round(STEP * SAMPLE_FPS))
        for n, (t, im) in enumerate(cvcommon.frames(i["video"], a, a + CHUNK - 1.0 / SAMPLE_FPS, SAMPLE_FPS, scale,
                                                     None, W, H)):
            if n % keep == 0:
                cv2.imwrite(str(d / f"{tkey(a + n / SAMPLE_FPS)}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 85])
        # the last grid time can fall after the last decoded frame (match 22: 1085 s of 1085.6 s): take the nearest
        for t in self._chunk_times(mid, a):
            p = d / f"{tkey(t)}.jpg"
            if not p.exists():
                im = cvcommon.grab(i["video"], max(0.0, t - 0.4), scale, None, W, H)
                if im is not None:
                    cv2.imwrite(str(p), im, [cv2.IMWRITE_JPEG_QUALITY, 85])

    def _proxy(self, mid):
        i = info(mid)
        out = cache_dir(mid) / "proxy.mp4"
        tmp = cache_dir(mid) / "proxy.tmp.mp4"
        prog = cache_dir(mid) / "proxy.progress"
        # keyframe every 0.5 s so seeking and frame-stepping in the browser are exact and quick; sound kept (the
        # click of the contact helps placing the serve contact)
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", i["video"], "-map", "0:v:0", "-map", "0:a:0?",
               "-vf", f"scale={PROXY_W}:-2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-g", "15",
               "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "64k", "-threads", "4", "-movflags", "+faststart",
               "-progress", str(prog), str(tmp)]
        p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        dur = i["duration"] or 1
        while p.poll() is None:
            time.sleep(1)
            try:
                m = re.findall(r"out_time_us=(\d+)", prog.read_text())
                if m:
                    self.proxy_progress[mid] = min(0.99, int(m[-1]) / 1e6 / dur)
            except OSError:
                pass
        if p.returncode == 0 and tmp.exists():
            os.replace(tmp, out)
            self.proxy_progress[mid] = 1.0
        else:
            self.proxy_progress[mid] = -1
            print(f"proxy {mid} failed: {p.stderr.read()[-400:]}", file=sys.stderr)
        prog.unlink(missing_ok=True)


EX = Extractor()


# ---------------------------------------------------------------- what the page needs

def serve_candidates(mid):
    """Where serves probably are: the app's rally starts and its serves (both often wrong: they are only places
    to jump to, never labels), plus a 'check' mark in every gap over 25 s with nothing in it."""
    run = run_dir(mid)
    c = []
    for r in (load(run / "rallies_auto.json", {}) or {}).get("rallies", []):
        c.append({"t": round(r["t0"], 2), "kind": "rally start"})
    for s in (load(run / "serves.json", {}) or {}).get("serves", []):
        c.append({"t": round(s["t"], 2), "kind": f"app serve ({s.get('server')})", "server": s.get("server")})
    c.sort(key=lambda x: x["t"])
    merged = []
    for x in c:
        if merged and x["t"] - merged[-1]["t"] < 4.0:        # the app's serve a few s after its rally start: one place
            merged[-1]["kind"] += " + " + x["kind"]
            merged[-1].setdefault("server", x.get("server"))
            continue
        merged.append(dict(x))
    dur = info(mid)["duration"] or 0
    pts = [0.0] + [x["t"] for x in merged] + [dur]
    for a, b in zip(pts, pts[1:]):
        k = 1
        while b - a > 25 and a + 15 * k < b - 8:
            merged.append({"t": round(a + 15 * k, 1), "kind": "gap check"}); k += 1
    merged.sort(key=lambda x: x["t"])
    return merged


def setups_for_page(mid, d):
    """The labelled set-ups if any, else the automatic ones (not written until the owner touches them)."""
    if d.get("table_setups"):
        return d["table_setups"]
    return auto_setups(mid)


def auto_setups(mid):
    cuts, _ = setup_cuts(mid)
    dur = info(mid)["duration"] or 0
    if not cuts:
        cuts = [0.0]
    out = []
    for a, b in zip(cuts, cuts[1:] + [dur]):
        g = table_guess(mid, a, b) or default_table(mid)
        mid_t = round(round((a + b) / 2 / STEP) * STEP, 1)
        out.append({"t0": round(a, 1), "t1": round(b, 1), "t_still": mid_t, "corners": g["corners"], "net": g["net"],
                    "table_visible": True, "confirmed": False, "by": "auto", "guess_from": g["from"]})
    return out


def page_data(mid):
    i = info(mid)
    d = load(labels_path(mid), {}) or {}
    g = build_grid(mid)
    EX.want_match(mid, 1)
    return {"info": {k: i[k] for k in ("id", "title", "player", "opponent", "W", "H", "duration", "fps")},
            "step": STEP, "grid": g["frames"],
            "visibility_5s": d.get("visibility_5s") or [],
            "table_setups": setups_for_page(mid, d), "table_setups_saved": bool(d.get("table_setups")),
            "serves_all": d.get("serves_all") or [], "serves_seed": d.get("serves") or [],
            "serve_candidates": serve_candidates(mid),
            "ends": d.get("ends") or {}, "label_meta": d.get("label_meta") or {},
            "proxy": (cache_dir(mid) / "proxy.mp4").exists()}


def progress(mid):
    d = load(labels_path(mid), {}) or {}
    n = len(grid_times(mid)) if info(mid)["duration"] else 0
    vis = [v for v in d.get("visibility_5s") or [] if v.get("confirmed")]
    ts = d.get("table_setups") or []
    sv = [s for s in d.get("serves_all") or [] if s.get("confirmed")]
    return {"id": mid, "title": info(mid)["title"], "duration": info(mid)["duration"], "vis_done": len(vis), "vis_total": n,
            "setups_done": sum(1 for s in ts if s.get("confirmed")), "setups": len(ts),
            "serves": len(sv), "serves_complete": bool((d.get("label_meta") or {}).get("serves_complete")),
            "frames_cached": len(list((CACHE / str(mid) / "vis").glob("*.jpg"))) if (CACHE / str(mid) / "vis").exists() else 0,
            "proxy": (CACHE / str(mid) / "proxy.mp4").exists()}


# ---------------------------------------------------------------- saving (the page sends whole entries)

VIS_FIELDS = ("player", "player_box", "player_tid", "player_end", "opponent", "opponent_box", "opponent_tid",
              "opponent_end")
STATES = {"box", "nobox", "out", None}


def clean_vis(e):
    t = round(float(e["t"]), 1)
    out = {"t": t}
    for role in ("player", "opponent"):
        st = e.get(role)
        if st not in STATES:
            raise ValueError(f"bad state {st}")
        out[role] = st
        out[f"{role}_box"] = [round(float(v), 1) for v in e[f"{role}_box"]] if st == "box" and e.get(f"{role}_box") else None
        out[f"{role}_tid"] = e.get(f"{role}_tid") if st == "box" else None
        out[f"{role}_end"] = e.get(f"{role}_end") if st in ("box", "nobox") and e.get(f"{role}_end") in ("near", "far") else None
    out["confirmed"] = bool(e.get("confirmed", True))
    out["by"] = e.get("by") or "owner"
    return out


def save_vis(mid, entries):
    entries = [clean_vis(e) for e in entries]

    def fn(d):
        cur = {tkey(v["t"]): v for v in d.get("visibility_5s") or []}
        for e in entries:
            cur[tkey(e["t"])] = e
        d["visibility_5s"] = sorted(cur.values(), key=lambda v: v["t"])
        meta_of(d)["visibility_step_s"] = STEP
    return update_labels(mid, fn)


def clean_setup(s):
    pt = lambda p: [round(float(p[0]), 1), round(float(p[1]), 1)]
    out = {"t0": round(float(s["t0"]), 1), "t1": round(float(s["t1"]), 1), "t_still": round(float(s["t_still"]), 1),
           "table_visible": bool(s.get("table_visible", True)),
           "corners": [pt(p) for p in s["corners"]] if s.get("table_visible", True) else None,
           "net": [pt(p) for p in s["net"]] if s.get("table_visible", True) and s.get("net") else None,
           "confirmed": bool(s.get("confirmed")), "by": s.get("by") or "owner"}
    if out["corners"] is not None and len(out["corners"]) != 4:
        raise ValueError("4 corners")
    if s.get("guess_from"):
        out["guess_from"] = s["guess_from"]
    return out


def save_setups(mid, setups):
    setups = sorted((clean_setup(s) for s in setups), key=lambda s: s["t0"])
    if not setups:
        raise ValueError("at least one set-up")

    def fn(d):
        d["table_setups"] = setups
        meta_of(d)
    return update_labels(mid, fn)


def save_serves(mid, serves, complete):
    clean = []
    for s in serves:
        if s.get("server") not in ("player", "opponent"):
            raise ValueError("server must be player or opponent")
        clean.append({"t": round(float(s["t"]), 2), "server": s["server"], "confirmed": bool(s.get("confirmed", True)),
                      "by": s.get("by") or "owner"})
    clean.sort(key=lambda s: s["t"])

    def fn(d):
        d["serves_all"] = clean
        meta_of(d)["serves_complete"] = bool(complete)
    return update_labels(mid, fn)


# ---------------------------------------------------------------- prefill (unconfirmed suggestions)

def prefill(mid, wait_frames=True):
    """Write the suggestions as unconfirmed entries (never overwriting a confirmed one): visibility from the app's
    own follow; camera set-ups + the app's table for each. Serve candidates stay on the page only (writing the app's
    serves as labels, even unconfirmed, would invite scoring the app against itself)."""
    if wait_frames:
        EX.want_match(mid, 5)
        while any(not EX._chunk_complete(mid, a) for a in np.arange(0, info(mid)["duration"] or 0, CHUNK)):
            if not EX.is_alive():
                break
            time.sleep(1)
    g = build_grid(mid)["frames"]
    d0 = load(labels_path(mid), {}) or {}
    tables = {"table_setups": d0.get("table_setups") or auto_setups(mid)}      # for near/far with one person
    have = {tkey(v["t"]) for v in d0.get("visibility_5s") or [] if v.get("confirmed")}
    new = []
    for k, f in g.items():
        if k in have or not f["sug"]:
            continue
        e = {"t": f["t"], "confirmed": False, "by": "auto:" + "+".join(sorted({s["src"].split(" ")[0] for s in f["sug"].values()}))}
        boxes = {}
        for role in ("player", "opponent"):
            s = f["sug"].get(role)
            if not s:
                e[role] = None
                continue
            e[role] = s["state"]
            if s["state"] == "box":
                det = f["dets"][s["i"]]
                e[f"{role}_box"], e[f"{role}_tid"] = det["box"], det["tid"]
                boxes[role] = det["box"]
            else:
                boxes[role] = s.get("box")
        for role, other in (("player", "opponent"), ("opponent", "player")):
            if boxes.get(role):
                e[f"{role}_end"] = end_of(boxes[role], boxes.get(other), net_y_at(tables, mid, f["t"]))
        new.append(e)
    have_unconf = [v for v in d0.get("visibility_5s") or [] if not v.get("confirmed")]

    def fn(d):
        cur = {tkey(v["t"]): v for v in d.get("visibility_5s") or []}
        for e in new:
            if not (cur.get(tkey(e["t"])) or {}).get("confirmed"):
                cur[tkey(e["t"])] = clean_vis(e)
        d["visibility_5s"] = sorted(cur.values(), key=lambda v: v["t"])
        if not any(s.get("confirmed") for s in d.get("table_setups") or []):
            d["table_setups"] = [clean_setup(s) for s in auto_setups(mid)]
        m = meta_of(d)
        m["visibility_step_s"] = STEP
        m["prefilled"] = time.strftime("%Y-%m-%d %H:%M")
    update_labels(mid, fn)
    return len(new), len(have_unconf)


# ---------------------------------------------------------------- web app

def make_app():
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import FileResponse, JSONResponse, Response

    app = FastAPI(title="TT labelling", docs_url=None, redoc_url=None)

    def check(mid):
        if mid not in match_ids():
            raise HTTPException(404, "no label file for this match")

    @app.get("/")
    def index():
        return FileResponse(UI / "label.html", headers={"Cache-Control": "no-store"})

    @app.get("/static/{name}")
    def static(name: str):
        p = (UI / name).resolve()
        if p.parent != UI.resolve() or not p.exists():
            raise HTTPException(404)
        return FileResponse(p, headers={"Cache-Control": "no-store"})

    @app.get("/api/matches")
    def matches():
        return [progress(m) for m in match_ids()]

    @app.get("/api/match/{mid}")
    def match(mid: int):
        check(mid)
        return page_data(mid)

    @app.get("/api/status/{mid}")
    def status(mid: int):
        check(mid)
        return {"frames_cached": progress(mid)["frames_cached"], "frames_total": len(grid_times(mid)),
                "busy": EX.busy, "proxy": (cache_dir(mid) / "proxy.mp4").exists(),
                "proxy_progress": EX.proxy_progress.get(mid), "proxy_queued": ("proxy", mid, 0) in EX.queued}

    @app.get("/frame/{mid}/{t}.jpg")
    def frame(mid: int, t: float):
        check(mid)
        p = cache_dir(mid) / "vis" / f"{tkey(t)}.jpg"
        if not p.exists():
            a = (t // CHUNK) * CHUNK
            EX.want_chunk(mid, a, 0)
            for _ in range(120):                      # a chunk takes about 2 s (more behind other jobs)
                time.sleep(0.25)
                if p.exists() or ("chunk", mid, a) in EX.done:
                    break
            if not p.exists():
                return Response(status_code=503, headers={"Retry-After": "2"})
        return FileResponse(p, headers={"Cache-Control": "no-cache"})

    @app.post("/api/proxy/{mid}")
    def make_proxy(mid: int):
        check(mid)
        EX.want_proxy(mid, 2)
        return {"ok": True}

    @app.get("/proxy/{mid}.mp4")
    def proxy(mid: int):
        check(mid)
        p = cache_dir(mid) / "proxy.mp4"
        if not p.exists():
            raise HTTPException(404, "not made yet")
        return FileResponse(p, media_type="video/mp4")

    async def body(request):
        try:
            return await request.json()
        except ValueError:
            raise HTTPException(400, "bad json")

    @app.post("/api/save/{mid}/visibility")
    async def s_vis(mid: int, request: Request):
        check(mid)
        b = await body(request)
        try:
            d = save_vis(mid, b["entries"])
        except (KeyError, ValueError, TypeError) as e:
            raise HTTPException(400, str(e))
        return {"ok": True, "n": sum(1 for v in d["visibility_5s"] if v.get("confirmed"))}

    @app.post("/api/save/{mid}/table")
    async def s_table(mid: int, request: Request):
        check(mid)
        b = await body(request)
        try:
            d = save_setups(mid, b["setups"])
        except (KeyError, ValueError, TypeError) as e:
            raise HTTPException(400, str(e))
        return {"ok": True, "table_setups": d["table_setups"]}

    @app.post("/api/save/{mid}/serves")
    async def s_serves(mid: int, request: Request):
        check(mid)
        b = await body(request)
        try:
            d = save_serves(mid, b["serves"], b.get("complete", False))
        except (KeyError, ValueError, TypeError) as e:
            raise HTTPException(400, str(e))
        return {"ok": True, "n": len(d["serves_all"])}

    @app.post("/api/guess/{mid}")
    async def guess(mid: int, request: Request):
        """The app's table for a time range (after the owner moves a set-up boundary)."""
        check(mid)
        b = await body(request)
        g = table_guess(mid, float(b["t0"]), float(b["t1"])) or default_table(mid)
        return g

    @app.exception_handler(RuntimeError)
    async def rt(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--labels-dir", help="label folder (default eval/labels); point it at a copy to try things")
    ap.add_argument("--runs-root", help="folder holding <N>/run (default data/matches; read only)")
    ap.add_argument("--prefill", help="matches to pre-fill, e.g. 3-22 or 15,22 (extracts frames, then exits)")
    ap.add_argument("--proxy", help="also make the serve-mode proxy video for these matches during --prefill")
    a = ap.parse_args()
    if a.labels_dir:
        CFG["labels"] = Path(a.labels_dir).resolve()
    if a.runs_root:
        CFG["runs"] = Path(a.runs_root).resolve()
    EX.start()
    if a.prefill:
        sys.path.insert(0, str(EVAL))
        from replay import matches as parse_ids
        for mid in parse_ids(a.prefill):
            t0 = time.time()
            n, _ = prefill(mid)
            print(f"match {mid}: {n} visibility suggestions, set-ups {len(auto_setups(mid))}, "
                  f"{time.time() - t0:.0f} s", flush=True)
        for mid in parse_ids(a.proxy) if a.proxy else []:
            EX.want_proxy(mid, 5)
            while not (cache_dir(mid) / "proxy.mp4").exists() and EX.proxy_progress.get(mid) != -1:
                time.sleep(2)
            print(f"proxy {mid}: {'ok' if (cache_dir(mid) / 'proxy.mp4').exists() else 'failed'}", flush=True)
        return
    import uvicorn
    print(f"labelling page: http://127.0.0.1:{a.port}   labels: {CFG['labels']}", flush=True)
    uvicorn.run(make_app(), host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
