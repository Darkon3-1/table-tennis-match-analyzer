"""Training sessions (app/training.py): the session report page and changing a video between match and training.

  GET  /matches/{mid}/training      the training report (owner; a coach goes to the coach review page)
  POST /matches/{mid}/kind          kind = match | training, drill = drill focus (owner)

Also registers the template helpers drill_label(key), drill_short(key) and DRILLS (upload form, cards, match page).
"""
import json
from pathlib import Path

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from . import db, training
from . import main as _main            # imported by main.py at its end, so its helpers already exist

router = APIRouter()
_main.tpl.env.globals.update(drill_label=training.label, drill_short=training.short, DRILLS=training.DRILLS)


@router.get("/matches/{mid}/training", response_class=HTMLResponse)
def training_page(request: Request, mid: int):
    u = _main.need_user(request)
    m, role = _main.view_match(u, mid)
    if role == "coach":
        return RedirectResponse(f"/coach/matches/{mid}", status_code=303)
    if not training.is_training(m):
        return RedirectResponse(f"/matches/{mid}/report", status_code=303)
    run = Path(m["run_dir"])
    if not (run / "strokes.json").exists():
        return RedirectResponse(f"/matches/{mid}", status_code=303)
    s = training.session(m)
    r, few = None, {"found": [], "strokes": None}
    if (run / "report.json").exists():
        r = json.loads((run / "report.json").read_text(encoding="utf-8"))
        try:                                            # code-only, from the stored AI results: no AI usage
            from .report import aggregate
            agg = aggregate(run, mid)
            few = {"found": agg["seen_few"], "strokes": agg["judged_strokes"]}
        except Exception:
            pass
    coaches = db.all_("SELECT id, email, name FROM users WHERE role = 'coach' AND invited = 1 ORDER BY email")
    shared = {x["coach_id"]: x["blur"] for x in db.all_("SELECT coach_id, blur FROM shares WHERE match_id = ?", mid)}
    fb = {}
    for f in db.all_("""SELECT f.*, u.email, u.name FROM coach_feedback f JOIN users u ON u.id = f.coach_id
                        WHERE f.match_id = ? ORDER BY f.created""", mid):
        fb.setdefault(f["rule"], []).append(f)
    from .progress import _active_focus
    from . import matchinfo, usage
    return _main.tpl.TemplateResponse(request, "training.html", {
        "u": u, "m": m, "s": s, "r": r, "few": few, "card": _main._card(m), "coaches": coaches, "shared": shared,
        "fb": fb, "focus": {f["rule"] for f in _active_focus(m)}, "wrong": matchinfo.wrong_findings(mid),
        "mu": usage.for_match(mid), "error": _main._err(request)})


@router.post("/matches/{mid}/kind")
def set_kind(request: Request, mid: int, kind: str = Form("match"), drill: str = Form(""), back: str = Form("")):
    """Mark a video as a match or a training session (with its drill focus). Code-only: no re-run needed."""
    u = _main.need_user(request)
    m = _main.own_match(u, mid)
    try:
        kind, drill = training.clean_kind(kind, drill)
    except ValueError as e:
        return _main._back(request, _main.safe_back(back, f"/matches/{mid}") + "#kind", e)
    db.run("UPDATE matches SET kind = ?, drill = ? WHERE id = ?", kind, drill, mid)
    return RedirectResponse(_main.safe_back(back, f"/matches/{mid}") + "#kind", status_code=303)
