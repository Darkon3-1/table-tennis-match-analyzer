"""Ball, table and racket, serves and receives, rallies from the ball, and the opponent (app/vision.py).

  POST /matches/{mid}/ball              ball colour for this match (orange / white / auto); remembered for the player
  POST /matches/{mid}/vision/rerun      "Run ball tracking": re-run the ball/table/racket steps (+ classify, summary,
                                        rallies, serves) as quiet jobs that never change the match status
  POST /matches/{mid}/opponent          mark (or clear) the opponent's pictures on a finished match, then measure them
  POST /matches/{mid}/rally-auto        confirm / change / clear the outcome of a rally found from the ball
  POST /matches/{mid}/scouting          scouting notes on the opponent (per match, never sent to the AI)
  GET  /matches/{mid}/viewer/ball?t=    ball positions + table outline in the stroke clip's pixels (viewer overlay)

Owner only, except the viewer overlay (same access as the viewer's pose: owner and the coaches the match is shared
with, at the times they may see). Also registers the template helpers vision_card(m), vision_strokes(m),
vision_report(m) and conf_word(level).
"""
import json
from pathlib import Path

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import RedirectResponse

from . import db, vision
from . import main as _main            # imported by main.py at its end, so its helpers already exist

router = APIRouter()


def _strokes_view(m):
    try:
        return vision.per_stroke(Path(m["run_dir"]))
    except Exception:
        return {}                      # a measurement problem must never break the strokes page


def _report_view(m):
    try:
        return {"serves": vision.serve_receive(m), "opp": vision.opponent(m), "scout": vision.scouting(m)}
    except Exception as e:
        print("vision report section skipped:", type(e).__name__, e, flush=True)
        return None


def _card(m):
    try:
        return vision.match_card(m)
    except Exception as e:
        print("vision card skipped:", type(e).__name__, e, flush=True)
        return None


CONF_WORD = {"high": "high confidence", "medium": "medium confidence", "low": "low confidence"}
_main.tpl.env.globals.update(vision_card=_card, vision_strokes=_strokes_view, vision_report=_report_view,
                             conf_word=lambda lv: CONF_WORD.get(lv, "not detected"), BALL_COLOURS=vision.COLOURS,
                             player_ball=lambda pl: (pl or {}).get("ball_colour") or "auto")


def set_ball_colour(mid, player, colour):
    """The match's ball colour: the given one (remembered as the player's last choice), else the player's last."""
    if colour in vision.COLOURS:
        db.run("UPDATE matches SET ball_colour = ? WHERE id = ?", colour, mid)
        if player:
            db.run("UPDATE players SET ball_colour = ? WHERE id = ?", colour, player["id"])
    else:
        db.run("UPDATE matches SET ball_colour = ? WHERE id = ?", (player or {}).get("ball_colour") or "auto", mid)


def _busy(mid):
    return db.one("SELECT 1 AS x FROM jobs WHERE match_id = ? AND status IN ('queued', 'running', 'waiting')", mid)


def _queue(mid, steps):
    t = db.now()
    for s in steps:
        db.run("INSERT INTO jobs (match_id, step, created, updated, quiet) VALUES (?, ?, ?, ?, 1)", mid, s, t, t)


@router.post("/matches/{mid}/ball")
def ball_colour(request: Request, mid: int, ball: str = Form(...)):
    u = _main.need_user(request)
    m = _main.own_match(u, mid)
    if ball not in vision.COLOURS:
        raise HTTPException(400, "ball colour: orange, white or auto")
    from .players import for_match
    set_ball_colour(mid, for_match(m), ball)
    return RedirectResponse(f"/matches/{mid}#ball", status_code=303)


@router.post("/matches/{mid}/vision/rerun")
def vision_rerun(request: Request, mid: int):
    """Run ball tracking (again) on a measured match: quiet jobs, never blocking, match status unchanged."""
    u = _main.need_user(request)
    m = _main.own_match(u, mid)
    run = Path(m["run_dir"])
    if not ((run / "strokes.json").exists() and (run / "measurements.json").exists()):
        return _main._back(request, f"/matches/{mid}#ball", "Ball tracking: needs the measurements first")
    if m.get("video_deleted"):
        return _main._back(request, f"/matches/{mid}#ball", "Ball tracking: the uploaded video was deleted (retention)")
    if _busy(mid):
        return _main._back(request, f"/matches/{mid}#ball", "Ball tracking: wait until the steps in progress have finished")
    steps = list(vision.RERUN)
    if vision._opp_tracks(m) and not (run / "classes_opp.json").exists():
        steps += vision.OPP_STEPS          # the opponent was marked but never measured (or that failed)
    _queue(mid, steps)
    return RedirectResponse(f"/matches/{mid}#ball", status_code=303)


@router.post("/matches/{mid}/opponent")
def mark_opponent(request: Request, mid: int, opp: list[int] = Form(default=[])):
    """Mark which gallery pictures are the opponent on a match that is past the selection screen."""
    u = _main.need_user(request)
    m = _main.own_match(u, mid)
    run = Path(m["run_dir"])
    gal = vision._load(run / "gallery.json", []) or []
    mine = set(json.loads(m["player_tracks"] or "[]"))
    known = {g["tid"] for g in gal}
    if any(t not in known for t in opp):
        raise HTTPException(400, "unknown picture")
    opp = sorted(set(opp) - mine)
    if not (run / "dense.jsonl").exists():
        return _main._back(request, f"/matches/{mid}#opponent", "Opponent: mark the opponent once the measurements are done")
    if _busy(mid):
        return _main._back(request, f"/matches/{mid}#opponent", "Opponent: wait until the steps in progress have finished")
    excl = sorted((set(json.loads(m["excluded_tracks"] or "[]")) | set(opp)) - mine)
    db.run("UPDATE matches SET opp_tracks = ?, excluded_tracks = ? WHERE id = ?", db.jdump(opp), db.jdump(excl), mid)
    for name in ("player_opp.jsonl", "dense_opp.jsonl", "dense_done_opp.json", "strokes_opp.json", "classes_opp.json",
                 "tosses_opp.json", "opp_check.json"):
        p = run / name                 # earlier opponent results belong to other pictures: start again
        if p.exists():
            p.unlink()
    if opp and not m.get("video_deleted"):
        _queue(mid, vision.OPP_STEPS)
    return RedirectResponse(f"/matches/{mid}#opponent", status_code=303)


@router.post("/matches/{mid}/rally-auto")
def rally_auto(request: Request, mid: int, t0: float = Form(...), outcome: str = Form(...)):
    u = _main.need_user(request)
    m = _main.own_match(u, mid)
    if outcome not in ("won", "lost", "clear"):
        raise HTTPException(400)
    try:
        r = vision.confirm_rally(m, t0, outcome, u["id"])
    except ValueError:
        raise HTTPException(404, "unknown rally")
    if request.headers.get("x-requested-with") == "fetch":
        return {"ok": True}
    return RedirectResponse(f"/matches/{mid}/rallies#r{r['idx']}", status_code=303)


@router.post("/matches/{mid}/scouting")
def scouting(request: Request, mid: int, text: str = Form("")):
    u = _main.need_user(request)
    m = _main.own_match(u, mid)
    if len(text) > 2000:
        raise HTTPException(400, "at most 2000 characters")
    vision.save_scouting(m, u["id"], text)
    return RedirectResponse(f"/matches/{mid}/report#opponent", status_code=303)


@router.get("/matches/{mid}/viewer/ball")
def viewer_ball(request: Request, mid: int, t: float):
    """Detected ball positions and the table outline for the viewer, mapped like the skeleton (clips.clip() crop)."""
    from . import routes_viewer
    u, m, role, blur, t = routes_viewer._access(request, mid, t)
    try:
        g = routes_viewer.clip_geometry(m["run_dir"], t)
    except (FileNotFoundError, ValueError, KeyError):
        g = None
    if not g:
        raise HTTPException(404, "the player wasn't tracked at this time")
    return vision.viewer_overlay(m["run_dir"], g)
