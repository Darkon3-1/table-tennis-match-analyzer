"""AI cost estimate and monthly limit (app/budget.py): the limit setting on the AI page, 'Run anyway this time' for
a match waiting on the limit, and the template helpers the match, report, AI and chat pages use."""
from fastapi import APIRouter, Form, Request
from fastapi.responses import RedirectResponse

from . import budget
from . import main as _main            # imported by main.py at its end, so its helpers already exist

router = APIRouter()


def _estimate(m):
    try:
        return budget.estimate(m)
    except Exception:
        return None                    # an estimate must never break a page


def _month(user_id):
    try:
        st = budget.state(user_id)
    except Exception:
        st = {"used": 0, "limit": None, "left": None, "pct": 0, "reached": False, "over": False, "month": ""}
    st["used_approx"], st["limit_approx"] = budget.approx(st["used"]), budget.approx(st["limit"] or 0)
    return st


_main.tpl.env.globals.update(ai_estimate=_estimate, ai_month=_month, ai_waiting=budget.WAITING)


@router.post("/settings/ai/limit")
def limit_save(request: Request, limit: str = Form("")):
    u = _main.need_user(request)
    try:
        n = budget.parse_limit(limit)
    except ValueError:
        return RedirectResponse("/settings/ai?limit=bad#limit", status_code=303)     # the form explains the format
    budget.set_limit(u["id"], n)
    budget.release_waiting(u["id"])    # matches that fit under the new limit carry on by themselves
    return RedirectResponse("/settings/ai?saved=limit#limit", status_code=303)


@router.post("/matches/{mid}/ai-limit/run")
def run_anyway(request: Request, mid: int):
    """'Run anyway this time': the analysis waiting on the monthly limit runs once; the limit stays as it is."""
    u = _main.need_user(request)
    m = _main.own_match(u, mid)
    budget.run_anyway(m)
    return RedirectResponse(f"/matches/{mid}", status_code=303)
