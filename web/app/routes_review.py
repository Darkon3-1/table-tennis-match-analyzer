"""Review page (admin only, temporary): check what the analysis found - strokes, serves, tosses, non-strokes - one
short clip at a time, approve it or say what it really is. The answers train and test the models (app/review.py);
they never change a match.

  GET  /admin/review                         overview: progress, training videos waiting for their players, start
  POST /admin/review/build                   add the queue items of every finished run (and refresh one with ?src&key)
  POST /admin/review/export                  write eval/labels/review_labels.json
  GET  /admin/review/pick/{cid}              who are the two players? (training videos, after eval/corpus.py prep)
  POST /admin/review/pick/{cid}
  GET  /admin/review/person/{cid}/{n}/{k}.jpg  picture k (0-2) of person n of that video
  GET  /admin/review/check                   the reviewer (filters in the query string)
  GET  /admin/review/api/queue               the next items (JSON)
  GET  /admin/review/api/track/{id}          the person's box and pose, the ball, nearby candidates, for the overlay
  GET  /admin/review/clip/{id}.mp4           the clip (?span=wide for 8 s), cut on request and kept
  POST /admin/review/api/label               {id, verdict, label, secs}
  POST /admin/review/api/undo                {id}
  POST /admin/review/api/add                 {src, key, who, t, label}: a stroke / serve the analysis missed
  GET  /admin/review/api/stats               how often the analysis was right, per field
"""
import json, subprocess, threading, uuid
from collections import OrderedDict
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response

from . import config, db, review
from . import main as _main

router = APIRouter()
CLIPS = config.DATA / "review" / "clips"
BEFORE, AFTER = 1.5, 2.0               # the clip around a moment: the swing, and the ball going over / the receive
WIDE = 4.0
KINDS = {"": "Everything", "flagged": "Where the analysis disagrees with itself", "stroke": "Proposed: rally strokes",
         "serve": "Proposed: serves", "toss": "Toss seen / proposed toss", "non": "Proposed: not a stroke"}
STATUS = {"todo": "Not checked yet", "done": "Checked", "unsure": "Marked unsure / skipped", "all": "All"}
ORDERS = {"prio": "Most useful first", "time": "In time order", "random": "Random"}


def _admin(request):
    u = _main.need_user(request)
    if u["role"] != "admin":
        raise HTTPException(404)
    return u


def _filters(q):
    f = {"split": q.get("split") if q.get("split") in ("train", "test") else "",
         "src": q.get("src") if q.get("src") in ("corpus", "match") else "",
         "key": str(q.get("key") or "")[:40], "who": q.get("who") if q.get("who") in ("A", "B") else "",
         "kind": q.get("kind") if q.get("kind") in KINDS else "",
         "status": q.get("status") if q.get("status") in STATUS else "todo",
         "order": q.get("order") if q.get("order") in ORDERS else "prio"}
    return f


def _where(f):
    w, a = ["1 = 1"], []
    for col in ("split", "src", "key", "who"):
        if f[col]:
            w.append(f"i.{col} = ?"); a.append(f[col])
    if f["kind"] == "flagged":
        w.append("i.bucket = 'focus' AND i.prio >= 0.45")
    elif f["kind"] == "stroke":
        w.append("json_extract(i.prop, '$.event') = 'stroke'")
    elif f["kind"] == "serve":
        w.append("json_extract(i.prop, '$.event') = 'serve'")
    elif f["kind"] == "toss":
        w.append("(json_extract(i.prop, '$.event') = 'toss' OR json_extract(i.prop, '$.toss_seen') IS NOT NULL)")
    elif f["kind"] == "non":
        w.append("json_extract(i.prop, '$.event') NOT IN ('stroke', 'serve')")
    if f["status"] == "todo":
        w.append("l.item_id IS NULL")
    elif f["status"] == "done":
        w.append("l.verdict IN ('approved', 'corrected')")
    elif f["status"] == "unsure":
        w.append("l.verdict IN ('unsure', 'skipped')")
    return " AND ".join(w), a


def _qs(f):
    from urllib.parse import urlencode
    return urlencode({k: v for k, v in f.items() if v})


# ---------------------------------------------------------------- overview
@router.get("/admin/review", response_class=HTMLResponse)
def home(request: Request):
    u = _admin(request)
    import sys
    sys.path.insert(0, str(config.ROOT / "eval"))
    corpus = []
    for x in review._json(review.CORPUS / "index.json", []) or []:
        i = review._json(review.CORPUS / x["cid"] / "info.json", {}) or {}
        corpus.append({"cid": x["cid"], "title": review.title("corpus", x["cid"]), "state": i.get("state"),
                       "error": i.get("error"), "split": review.split_for("corpus", x["cid"])})
    states = {}
    for c in corpus:
        states[c["state"]] = states.get(c["state"], 0) + 1
    per = db.all_("SELECT i.src, i.key, i.split, COUNT(*) AS n, SUM(l.item_id IS NOT NULL) AS done, "
                  "SUM(l.verdict = 'approved') AS ok, SUM(l.verdict = 'corrected') AS fixed FROM review_items i "
                  "LEFT JOIN review_labels l ON l.item_id = i.id GROUP BY i.src, i.key ORDER BY i.src DESC, i.key")
    for p in per:
        p["title"] = review.title(p["src"], p["key"])
    tot = db.one("SELECT COUNT(*) AS n, SUM(l.item_id IS NOT NULL) AS done, SUM(l.verdict = 'approved') AS ok, "
                 "SUM(l.verdict = 'corrected') AS fixed FROM review_items i LEFT JOIN review_labels l ON l.item_id = i.id")
    built = {(p["src"], p["key"]) for p in per}
    waiting = [s for s in review.sources() if s not in built]
    return _main.tpl.TemplateResponse(request, "review_home.html", {
        "u": u, "corpus": corpus, "states": states, "per": per, "tot": tot, "waiting": len(waiting),
        "kinds": KINDS, "statuses": STATUS, "orders": ORDERS, "splits": review.splits(), "error": _main._err(request),
        "exported": review._json(config.ROOT / "eval" / "labels" / "review_labels.json", {}) or {}})


@router.post("/admin/review/build")
def build(request: Request):
    _admin(request)
    q = request.query_params
    if q.get("src") in ("corpus", "match") and q.get("key"):
        msg = review.build_items((q["src"], q["key"]))
    else:
        msg = review.build_items()
    return RedirectResponse(f"/admin/review?msg={msg}", status_code=303)


@router.post("/admin/review/export")
def export(request: Request):
    _admin(request)
    p, n = review.export()
    return RedirectResponse(f"/admin/review?msg={n} checked items written to eval/labels/{p.name}", status_code=303)


# ---------------------------------------------------------------- who are the players (training videos)
def _corpus_info(cid):
    if not cid.isalnum() or len(cid) > 20:
        raise HTTPException(404)
    i = review._json(review.CORPUS / cid / "info.json")
    if not i:
        raise HTTPException(404)
    return i


def _thirds(cid, gal):
    """Per picture of the pick screen: its three thirds (the person's samples in time order, cut in three, as
    select_player.py gallery picks the three pictures) and, per third, the clearest detection (the picture) and how
    many samples each track piece has in it. {n: [{"t", "box", "tids": {tid: count}}, x3]}; kept in the run."""
    run = review.CORPUS / cid / "run"
    f = run / "pick_thirds.json"
    have = review._json(f)
    if have is not None and all(str(g["n"]) in have for g in gal):
        return {int(k): v for k, v in have.items()}
    want = {t: g["n"] for g in gal for t in (g.get("tids") or [g["tid"]])}
    rows = {}
    try:
        with open(run / "detections.jsonl", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("tid") in want:
                    rows.setdefault(want[r["tid"]], []).append((r["t"], r["tid"], r["box"], r.get("conf") or 0))
    except OSError:
        return {}
    out = {}
    for n, rs in rows.items():
        rs.sort()
        k = max(1, len(rs) // 3)
        parts = [rs[:k], rs[k:2 * k] or rs[:k], rs[2 * k:] or rs[-k:]]
        out[n] = []
        for part in parts:
            best = max(part, key=lambda r: r[3] * (r[2][3] - r[2][1]))
            cnt = {}
            for r in part:
                cnt[str(r[1])] = cnt.get(str(r[1]), 0) + 1
            out[n].append({"t": best[0], "box": best[2], "tids": cnt})
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(out), encoding="utf-8"); tmp.replace(f)
    return out


CHOICES = ("A", "B", "")                     # "" = neither


@router.get("/admin/review/pick/{cid}", response_class=HTMLResponse)
def pick_page(request: Request, cid: str):
    u = _admin(request)
    i = _corpus_info(cid)
    gal = review._json(review.CORPUS / cid / "run" / "gallery.json", []) or []
    thirds = _thirds(cid, gal)
    saved = i.get("picks")
    if saved and saved.get("thirds"):          # what was chosen, picture by picture
        chosen = {int(k): v for k, v in saved["thirds"].items()}
    else:                                      # the first guess marks whole people
        g_me, g_opp = set((i.get("guess") or {}).get("me") or []), set((i.get("guess") or {}).get("opp") or [])
        chosen = {}
        for g in gal:
            tids = set(g.get("tids") or [g["tid"]])
            r = "A" if tids & g_me else "B" if tids & g_opp else ""
            chosen[g["n"]] = [r, r, r]
    people = [{"n": g["n"], "frames": g.get("frames"), "mixed": g.get("mixed"), "first": g.get("first"), "last": g.get("last"),
               "thirds": [{"k": k, "t": th["t"], "choice": (chosen.get(g["n"]) or ["", "", ""])[k]}
                          for k, th in enumerate(thirds.get(g["n"]) or [])]}
              for g in gal]
    nxt = None
    for x in review._json(review.CORPUS / "index.json", []) or []:
        j = review._json(review.CORPUS / x["cid"] / "info.json", {}) or {}
        if x["cid"] != cid and j.get("state") == "prepped" and not j.get("error"):
            nxt = x["cid"]; break
    return _main.tpl.TemplateResponse(request, "review_pick.html", {
        "u": u, "i": i, "people": people, "picks": saved or {}, "next": nxt, "error": _main._err(request)})


@router.post("/admin/review/pick/{cid}")
async def pick_save(request: Request, cid: str):
    _admin(request)
    i = _corpus_info(cid)
    if i.get("state") not in ("prepped", "picked"):
        raise HTTPException(409, "the analysis of this video has already started")
    form = await request.form()
    gal = review._json(review.CORPUS / cid / "run" / "gallery.json", []) or []
    thirds = _thirds(cid, gal)
    roles, chosen = {}, {}                     # track piece -> the choices of the thirds it is in
    for g in gal:
        n = g["n"]
        ch = []
        for k, th in enumerate(thirds.get(n) or []):
            v = form.get(f"p{n}_{k}")
            v = v if v in CHOICES else ""
            ch.append(v)
            for tid in th["tids"]:
                roles.setdefault(int(tid), set()).add(v)
        chosen[str(n)] = ch
        for tid in g.get("tids") or [g["tid"]]:
            roles.setdefault(int(tid), {""})
    if form.get("skip") == "1":
        i["state"], i["skipped"] = "skipped", True
    else:
        # the same choice in every third it is in: that person; different choices (a track that jumped from one
        # person to another): neither followed from nor avoided
        me = sorted(t for t, r in roles.items() if r == {"A"})
        opp = sorted(t for t, r in roles.items() if r == {"B"})
        other = sorted(t for t, r in roles.items() if r == {""})
        mixed = sorted(t for t, r in roles.items() if len(r) > 1)
        if not me or not opp:
            return RedirectResponse(f"/admin/review/pick/{cid}?error=Mark at least one picture as player A and one as player B",
                                    status_code=303)
        hand = lambda k: form.get(k) if form.get(k) in ("right", "left") else "right"
        i["picks"] = {"me": me, "opp": opp, "exclude": other, "mixed": mixed, "thirds": chosen, "me_hand": hand("hand_a"),
                      "opp_hand": hand("hand_b"), "confirmed": db.now()}
        i["state"] = "picked"
    tmp = review.CORPUS / cid / "info.json.tmp"
    tmp.write_text(json.dumps(i, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(review.CORPUS / cid / "info.json")
    nxt = form.get("next")
    return RedirectResponse(f"/admin/review/pick/{nxt}" if nxt and str(nxt).isalnum() else "/admin/review", status_code=303)


def _cut(fr, box, out):
    import cv2
    x0, y0, x1, y1 = [int(v) for v in box]
    pad = int(0.1 * (y1 - y0))
    im = fr[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
    if im.size == 0:
        return False
    s = 260 / max(1, im.shape[0])
    im = cv2.resize(im, (max(1, int(im.shape[1] * s)), 260))
    out.parent.mkdir(exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.jpg")
    cv2.imwrite(str(tmp), im, [cv2.IMWRITE_JPEG_QUALITY, 86])
    tmp.replace(out)
    return True


def make_pick_pictures(cid):
    """All pictures of the pick screen at once, in time order through one open video (eval/corpus.py prep calls this,
    so the screen opens at once instead of cutting about 50 pictures on the first visit). Returns how many were made."""
    import cv2
    i = _corpus_info(cid)
    run = review.CORPUS / cid / "run"
    gal = review._json(run / "gallery.json", []) or []
    todo = sorted((th["t"], n, k, th["box"]) for n, ths in _thirds(cid, gal).items() for k, th in enumerate(ths)
                  if not (run / "pick_pics" / f"{n}_{k}.jpg").exists())
    cap, made = cv2.VideoCapture(i["video"]), 0
    for t, n, k, box in todo:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, fr = cap.read()
        if ok and _cut(fr, box, run / "pick_pics" / f"{n}_{k}.jpg"):
            made += 1
    cap.release()
    return made


@router.get("/admin/review/person/{cid}/{n}/{k}.jpg")
def person_third(request: Request, cid: str, n: int, k: int):
    """Picture k (0-2) of person n: cut from the video at that third's clearest detection, kept in the run."""
    _admin(request)
    i = _corpus_info(cid)
    if k not in (0, 1, 2):
        raise HTTPException(404)
    import cv2
    out = review.CORPUS / cid / "run" / "pick_pics" / f"{n}_{k}.jpg"
    if not out.exists():
        gal = review._json(review.CORPUS / cid / "run" / "gallery.json", []) or []
        th = (_thirds(cid, gal).get(n) or [None, None, None])[k]
        if not th:
            raise HTTPException(404)
        cap = cv2.VideoCapture(i["video"])
        cap.set(cv2.CAP_PROP_POS_MSEC, th["t"] * 1000)
        ok, fr = cap.read()
        cap.release()
        if not ok or not _cut(fr, th["box"], out):
            raise HTTPException(404)
    return FileResponse(out, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


# ---------------------------------------------------------------- the reviewer
@router.get("/admin/review/check", response_class=HTMLResponse)
def check_page(request: Request):
    u = _admin(request)
    f = _filters(request.query_params)
    keys = db.all_("SELECT DISTINCT src, key FROM review_items ORDER BY src DESC, key")
    return _main.tpl.TemplateResponse(request, "review.html", {
        "u": u, "f": f, "qs": _qs(f), "kinds": KINDS, "statuses": STATUS, "orders": ORDERS,
        "sources": [{"src": k["src"], "key": k["key"], "title": review.title(k["src"], k["key"])} for k in keys],
        "cfg": {"events": review.EVENTS, "event_order": list(review.EVENTS), "sides": review.SIDES, "types": review.TYPES, "tosses": review.TOSSES,
                "spins": review.SPINS, "stroke_events": list(review.STROKE_EVENTS), "before": BEFORE, "after": AFTER,
                "wide": WIDE}})


def _item_json(r, titles):
    k = (r["src"], r["key"])
    if k not in titles:
        titles[k] = review.title(*k)
    _video, meta = review.video_of(r["src"], r["key"])
    t0 = max(0.0, r["t"] - BEFORE)
    return {"id": r["id"], "src": r["src"], "key": r["key"], "title": titles[k], "t": r["t"], "who": r["who"],
            "split": r["split"], "bucket": r["bucket"], "origin": r["origin"], "prop": json.loads(r["prop"] or "{}"),
            "verdict": r.get("verdict"), "label": json.loads(r["label"]) if r.get("label") else None,
            "clip": f"/admin/review/clip/{r['id']}.mp4", "clip_t0": round(t0, 3),
            "fps": meta.get("fps") or 30, "W": meta.get("W"), "H": meta.get("H")}


@router.get("/admin/review/api/queue")
def queue(request: Request):
    _admin(request)
    q = request.query_params
    f = _filters(q)
    w, a = _where(f)
    skip = [int(x) for x in str(q.get("exclude") or "").split(",") if x.isdigit()][:200]
    if skip:
        w += f" AND i.id NOT IN ({','.join('?' * len(skip))})"; a += skip
    order = {"prio": "i.prio DESC, i.id", "time": "i.src, i.key, i.t", "random": "random()"}[f["order"]]
    n = min(max(int(q.get("n") or 6), 1), 30)
    rows = db.all_(f"SELECT i.*, l.verdict, l.label FROM review_items i LEFT JOIN review_labels l ON l.item_id = i.id "
                   f"WHERE {w} ORDER BY {order} LIMIT ?", *a, n)
    left = db.one(f"SELECT COUNT(*) AS n FROM review_items i LEFT JOIN review_labels l ON l.item_id = i.id WHERE {w}", *a)["n"]
    titles = {}
    return {"items": [_item_json(r, titles) for r in rows], "left": left}


@router.get("/admin/review/api/item/{iid}")
def one_item(request: Request, iid: int):
    _admin(request)
    r = db.one("SELECT i.*, l.verdict, l.label FROM review_items i LEFT JOIN review_labels l ON l.item_id = i.id WHERE i.id = ?", iid)
    if not r:
        raise HTTPException(404)
    return _item_json(r, {})


# per-run pose files, parsed once (a few MB each); the last few runs stay in memory
_DENSE, _DLOCK = OrderedDict(), threading.Lock()


def _dense(run, who):
    f = Path(run) / ("dense.jsonl" if who == "A" else "dense_opp.jsonl")
    key = str(f)
    with _DLOCK:
        if key in _DENSE:
            _DENSE.move_to_end(key)
            return _DENSE[key]
    rows = []
    if f.exists():
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                rows.append((r["t"], [round(v, 1) for v in r["box"]],
                             [[round(p[0], 1), round(p[1], 1), round(p[2], 2)] for p in r.get("kp") or []]))
    rows.sort(key=lambda x: x[0])
    with _DLOCK:
        _DENSE[key] = rows
        while len(_DENSE) > 4:
            _DENSE.popitem(last=False)
    return rows


@router.get("/admin/review/api/track/{iid}")
def track(request: Request, iid: int):
    _admin(request)
    it = db.one("SELECT * FROM review_items WHERE id = ?", iid)
    if not it:
        raise HTTPException(404)
    span = WIDE if request.query_params.get("span") == "wide" else None
    t0 = max(0.0, it["t"] - (span or BEFORE)); t1 = it["t"] + (span or AFTER)
    run = review.run_dir(it["src"], it["key"])
    import bisect
    rows = _dense(run, it["who"])
    ts = [r[0] for r in rows]
    a, b = bisect.bisect_left(ts, t0 - 0.05), bisect.bisect_right(ts, t1 + 0.05)
    person = [{"t": round(r[0], 3), "box": r[1], "kp": r[2]} for r in rows[a:b]]
    other = _dense(run, "B" if it["who"] == "A" else "A")
    ots = [r[0] for r in other]
    a2, b2 = bisect.bisect_left(ots, t0 - 0.05), bisect.bisect_right(ots, t1 + 0.05)
    other_box = [{"t": round(r[0], 3), "box": r[1]} for r in other[a2:b2]]
    ball = []
    bt = review._json(run / "ball_tracks.json", {}) or {}
    for tr in bt.get("tracks") or []:
        if tr.get("t1", 0) < t0 or tr.get("t0", 0) > t1:
            continue
        for p in tr.get("points") or []:
            if t0 <= p[0] <= t1:
                ball.append([round(p[0], 3), round(p[1], 1), round(p[2], 1)])
    ball.sort()
    near = db.all_("SELECT i.id, i.t, i.who, json_extract(i.prop, '$.event') AS ev, l.verdict FROM review_items i "
                   "LEFT JOIN review_labels l ON l.item_id = i.id WHERE i.src = ? AND i.key = ? AND i.t BETWEEN ? AND ? "
                   "ORDER BY i.t", it["src"], it["key"], t0, t1)
    return {"t0": round(t0, 3), "t1": round(t1, 3), "person": person, "other": other_box, "ball": ball, "near": near}


_CLIP_LOCKS = {}


@router.get("/admin/review/clip/{iid}.mp4")
def clip(request: Request, iid: int):
    _admin(request)
    it = db.one("SELECT * FROM review_items WHERE id = ?", iid)
    if not it:
        raise HTTPException(404)
    video, meta = review.video_of(it["src"], it["key"])
    if not video or not Path(video).exists():
        raise HTTPException(404, "the video is not there any more")
    wide = request.query_params.get("span") == "wide"
    t0 = max(0.0, it["t"] - (WIDE if wide else BEFORE))
    dur = (WIDE * 2) if wide else (BEFORE + AFTER)
    out = CLIPS / f"{it['src']}_{it['key']}" / f"{t0:.3f}_{dur:.1f}.mp4"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        lock = _CLIP_LOCKS.setdefault(str(out), threading.Lock())
        with lock:
            if not out.exists():
                tmp = out.with_name(f"{out.stem}.{uuid.uuid4().hex[:8]}.tmp.mp4")
                h = min(1080, int(meta.get("H") or 1080))
                # dense key frames (-g 8): stepping frame by frame in the browser stays quick and exact
                p = subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}",
                                    "-protocol_whitelist", "file,pipe", "-i", video, "-an", "-dn", "-sn", "-map", "0:v:0",
                                    "-vf", f"scale=-2:{h}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
                                    "-g", "8", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)],
                                   capture_output=True, text=True)
                if p.returncode != 0 or not tmp.exists():
                    tmp.unlink(missing_ok=True)
                    raise HTTPException(500, "the clip could not be cut")
                tmp.replace(out)
    return FileResponse(out, media_type="video/mp4", headers={"Cache-Control": "private, max-age=86400"})


async def _body(request):
    try:
        f = await request.json()
    except ValueError:
        raise HTTPException(400)
    if not isinstance(f, dict):
        raise HTTPException(400)
    return f


@router.post("/admin/review/api/label")
async def label(request: Request):
    u = _admin(request)
    f = await _body(request)
    try:
        iid = int(f.get("id"))
    except (TypeError, ValueError):
        raise HTTPException(400)
    it = db.one("SELECT * FROM review_items WHERE id = ?", iid)
    if not it:
        raise HTTPException(404)
    verdict = f.get("verdict")
    if verdict not in review.VERDICTS:
        raise HTTPException(400)
    if verdict == "approved":
        lab = review.from_prop(json.loads(it["prop"] or "{}"), it["who"])
    elif verdict == "corrected":
        lab = review.clean_label(f.get("label") or {})
        if lab is None:
            raise HTTPException(400, "choose what it is")
        lab["who"] = lab.get("who") or it["who"]
    else:
        lab = {"note": str((f.get("label") or {}).get("note") or "")[:300]} if (f.get("label") or {}).get("note") else None
    try:
        secs = min(max(float(f.get("secs") or 0), 0.0), 3600.0)
    except (TypeError, ValueError):
        secs = 0.0
    db.run("INSERT INTO review_labels (item_id, verdict, label, user_id, secs, updated) VALUES (?, ?, ?, ?, ?, ?) "
           "ON CONFLICT(item_id) DO UPDATE SET verdict = excluded.verdict, label = excluded.label, "
           "user_id = excluded.user_id, secs = excluded.secs, updated = excluded.updated",
           iid, verdict, json.dumps(lab) if lab is not None else None, u["id"], secs, db.now())
    return {"ok": True, "id": iid, "verdict": verdict, "label": lab}


@router.post("/admin/review/api/undo")
async def undo(request: Request):
    _admin(request)
    f = await _body(request)
    try:
        iid = int(f.get("id"))
    except (TypeError, ValueError):
        raise HTTPException(400)
    it = db.one("SELECT origin FROM review_items WHERE id = ?", iid)
    if not it:
        raise HTTPException(404)
    db.run("DELETE FROM review_labels WHERE item_id = ?", iid)
    if it["origin"] == "user":                     # a moment the person added: undo removes it
        db.run("DELETE FROM review_items WHERE id = ?", iid)
    return {"ok": True}


@router.post("/admin/review/api/add")
async def add(request: Request):
    u = _admin(request)
    f = await _body(request)
    src, key, who = f.get("src"), str(f.get("key") or ""), f.get("who")
    if src not in ("corpus", "match") or who not in ("A", "B") or not key or not key.isalnum():
        raise HTTPException(400)
    if not db.one("SELECT 1 AS x FROM review_items WHERE src = ? AND key = ? LIMIT 1", src, key):
        raise HTTPException(404)
    try:
        t = round(float(f.get("t")), 3)
    except (TypeError, ValueError):
        raise HTTPException(400)
    lab = review.clean_label(f.get("label") or {})
    if lab is None or t != t or t < 0:
        raise HTTPException(400, "choose what it is")
    lab["who"] = who
    lab["missed"] = True
    prop = {"event": "", "side": "", "type": "", "toss": "", "ai": None, "code": "", "flags": ["added by you: the analysis missed it"]}
    now = db.now()
    iid = db.run("INSERT INTO review_items (src, key, t, who, prop, prio, bucket, split, origin, created) "
                 "VALUES (?, ?, ?, ?, ?, 0, 'user', ?, 'user', ?)", src, key, t, who, json.dumps(prop),
                 review.split_for(src, key), now)
    db.run("INSERT INTO review_labels (item_id, verdict, label, user_id, secs, updated) VALUES (?, 'corrected', ?, ?, 0, ?)",
           iid, json.dumps(lab), u["id"], now)
    return {"ok": True, "id": iid}


@router.get("/admin/review/api/stats")
def stats(request: Request):
    """How often the analysis was right on what was checked (approved vs corrected), per field, for the filters."""
    _admin(request)
    f = _filters(request.query_params)
    f["status"] = "done"
    w, a = _where(f)
    rows = db.all_(f"SELECT i.prop, i.who, l.verdict, l.label, l.secs FROM review_items i JOIN review_labels l "
                   f"ON l.item_id = i.id WHERE {w}", *a)
    out = {"checked": len(rows), "approved": 0, "event": [0, 0], "side": [0, 0], "type": [0, 0], "secs": 0.0}
    for r in rows:
        p, lab = json.loads(r["prop"] or "{}"), json.loads(r["label"] or "{}")
        out["secs"] += r["secs"] or 0
        if r["verdict"] == "approved":
            out["approved"] += 1
        if not p.get("event"):
            continue
        out["event"][1] += 1; out["event"][0] += p.get("event") == lab.get("event")
        if lab.get("event") in review.STROKE_EVENTS and p.get("event") in review.STROKE_EVENTS:
            if lab.get("side") in ("FH", "BH"):
                out["side"][1] += 1; out["side"][0] += p.get("side") == lab.get("side")
            if lab.get("type"):
                out["type"][1] += 1; out["type"][0] += p.get("type") == lab.get("type")
    return out
