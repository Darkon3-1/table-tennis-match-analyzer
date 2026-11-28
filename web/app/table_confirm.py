"""Confirm or fix the table outline (feature plan 3.3), on the confirm screen ("Is this the table you play at?").

The table finder (pipeline/table.py) is right in about 13 of the 20 test videos (Nov 2026); in the others it
outlines a neighbouring table, a barrier or someone's shirt. One still per camera set-up with the guessed outline:
"Looks right", "No table in view", or drag the 4 corners. The answers go to run/table_confirmed.json, which
table.py uses instead of guessing; everything that needs the table (the two players at the table, ball size,
bounces, serves) then rests on the right one.

  GET /matches/{mid}/table-still/{k}.jpg     the still of set-up k (cut from the video once, cached in the run)
"""
import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response

router = APIRouter()
MAX_SHOTS = 4           # set-ups shown (the longest ones); the rest keep the guess


def four_corners(poly, W, H):
    """Four draggable corners from an outline of any length: simplify it to 4 points, else the smallest rotated
    rectangle around it (clipped to the picture). A table cut by the picture edge has 5-6 outline points."""
    import cv2
    import numpy as np
    pts = np.array(poly, np.float32).reshape(-1, 1, 2)
    if len(pts) == 4:
        q = pts.reshape(-1, 2)
    else:
        q = None
        per = cv2.arcLength(pts, True)
        for eps in (0.01, 0.02, 0.04, 0.06, 0.1):
            a = cv2.approxPolyDP(pts, eps * per, True)
            if len(a) == 4:
                q = a.reshape(-1, 2); break
        if q is None:
            q = cv2.boxPoints(cv2.minAreaRect(pts))
    q = np.clip(q, [0, 0], [W, H])
    return [[round(float(x), 1), round(float(y), 1)] for x, y in q]


def shots(m):
    """The set-ups to confirm: [{"k", "t", "polygon" (original px), "W", "H", "conf", "answer"}] longest first."""
    run = Path(m["run_dir"])
    try:
        t = json.loads((run / "table.json").read_text())
    except (OSError, ValueError):
        return []
    done = confirmed(run)
    out = []
    for k, s in enumerate(t.get("shots", [])):
        if len(s.get("polygon") or []) < 3:
            continue
        out.append({"k": k, "t": round((s["t0"] + s["t1"]) / 2, 2), "dur": s["t1"] - s["t0"], "W": t["W"], "H": t["H"],
                    "polygon": s["polygon"], "corners": four_corners(s["polygon"], t["W"], t["H"]),
                    "conf": s.get("conf", 0),
                    "answer": (done.get(str(k)) or {}).get("status")})
    out.sort(key=lambda s: -s["dur"])
    return out[:MAX_SHOTS]


def confirmed(run):
    try:
        return json.loads((Path(run) / "table_confirmed.json").read_text()).get("shots", {})
    except (OSError, ValueError):
        return {}


def save(m, form):
    """Store the answers from the confirm form: table_<k> = ok | none | edit, corners_<k> = 'x,y x,y x,y x,y'."""
    run = Path(m["run_dir"])
    try:
        t = json.loads((run / "table.json").read_text())
    except (OSError, ValueError):
        return
    W, H = t["W"], t["H"]
    out = confirmed(run)
    for k, s in enumerate(t.get("shots", [])):
        ans = form.get(f"table_{k}")
        if ans not in ("ok", "none", "edit"):
            continue
        rec = {"t0": s["t0"], "t1": s["t1"], "status": "none" if ans == "none" else "confirmed"}
        poly = s.get("polygon")
        if ans == "edit":
            try:
                pts = [[float(v) for v in p.split(",")] for p in str(form.get(f"corners_{k}", "")).split()]
            except ValueError:
                pts = []
            if len(pts) != 4 or not all(0 <= x <= W and 0 <= y <= H for x, y in pts):
                continue                    # incomplete or outside the picture: keep the guess
            poly = pts
        if rec["status"] == "confirmed":
            rec["polygon"] = [[round(x, 1), round(y, 1)] for x, y in poly]
        out[str(k)] = rec
    if out:
        (run / "table_confirmed.json").write_text(json.dumps({"version": 1, "shots": out}, indent=1), encoding="utf-8")


async def _form(request: Request):
    f = await request.form()       # Starlette caches the parsed form, so the handler's Form() lists still work
    return {k: v for k, v in f.items() if k.startswith(("table_", "corners_"))}


FORM = Depends(_form)


@router.get("/matches/{mid}/table-still/{k}.jpg")
def still(request: Request, mid: int, k: int):
    from . import main             # lazy: main imports this module while it is still loading
    m = main.own_match(main.need_user(request), mid)
    run = Path(m["run_dir"])
    f = run / f"table_still_{k}.jpg"
    if not f.exists():
        if m.get("video_deleted"):
            raise HTTPException(404)
        s = next((x for x in shots(m) if x["k"] == k), None)
        if s is None:
            raise HTTPException(404)
        import cv2
        cap = cv2.VideoCapture(m["video_path"])
        cap.set(cv2.CAP_PROP_POS_MSEC, s["t"] * 1000)
        ok, fr = cap.read()
        cap.release()
        if not ok:
            raise HTTPException(404)
        sc = min(1.0, 1280 / max(fr.shape[:2]))
        if sc < 1.0:
            fr = cv2.resize(fr, (int(fr.shape[1] * sc), int(fr.shape[0] * sc)))
        cv2.imwrite(str(f), fr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return Response(f.read_bytes(), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=300"})
