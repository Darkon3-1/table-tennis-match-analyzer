"""Coach-assigned drills. On the coach review page a coach assigns a drill per finding or overall (drill, how often,
for how many weeks, optional target). It is saved as an assignment (coach_drills) plus dated sessions in the match
player's practice plan (plan_items with source = 'coach'), so it shows on the player's Plan page "from Coach X".
The player can tick a session done or mark it skipped with a note, but can't delete it; the coach sees on the review
page which sessions were done or skipped, and can withdraw the drill (its open sessions go).

  POST /coach/matches/{mid}/drills                   assign (a coach the match is shared with; not the player)
  POST /coach/matches/{mid}/drills/{aid}/withdraw    the coach who assigned it
  POST /plan/session/{pid}/skip | unskip             the player (plan item owner); skip takes an optional note

If app/notify.py provides notify(user_id, kind, text, url), the player is told about a new drill.
"""
import datetime as dt
import re

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import RedirectResponse

from . import db, planner, players
from . import main as _main            # imported by main.py at its end, so its helpers already exist

router = APIRouter()
OFTEN = ["next practice", "Mon, Thu", "Tue, Fri", "Mon, Wed, Fri", "2x a week", "3x a week", "daily"]
RULE_RE = re.compile(r"[A-Z]{2,4}-[DG]?\d+[a-z]?|_overall")
MAX_SESSIONS = 28


def _coach_name(cid):
    c = db.one("SELECT name, email FROM users WHERE id = ?", cid) if cid else None
    return (c["name"] or c["email"].split("@")[0]) if c else "your coach"


def schedule(how_often, weeks, start=None):
    """Dates for a drill: 'next practice' / 'once' = one session (the first day); otherwise the weekdays named in
    how_often (planner.weekdays: 'Mon, Thu', 'daily', '3x a week', ...) for the given number of weeks."""
    start = start or dt.date.today() + dt.timedelta(days=1)
    if re.search(r"\b(next|once|one session|single|1x)\b", (how_often or "").lower()):
        return [start]
    wds = planner.weekdays(how_often)
    days = [start + dt.timedelta(days=k) for k in range(weeks * 7)]
    return [d for d in days if d.weekday() in wds][:MAX_SESSIONS]


def assign(m, coach_id, rule, title, drill, how_often, weeks, target):
    """Save an assignment and its plan sessions for the match's player. Returns (assignment id, sessions)."""
    p = players.for_match(m)
    aid = db.run("""INSERT INTO coach_drills (match_id, coach_id, user_id, player_id, rule, title, drill, how_often, weeks,
                    target, created) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                 m["id"], coach_id, m["user_id"], p["id"], rule, title, drill, how_often, weeks, target or None, db.now())
    days = schedule(how_often, weeks)
    for d in days:
        db.run("""INSERT INTO plan_items (user_id, match_id, day, focus, drill, reps, kind, created, player_id, source,
                  coach_id, assignment_id) VALUES (?, ?, ?, ?, ?, ?, 'drill', ?, ?, 'coach', ?, ?)""",
               m["user_id"], m["id"], d.isoformat(), title[:200], drill, (target or "")[:120] or None, db.now(), p["id"],
               coach_id, aid)
    return aid, len(days)


def _notify(uid, text, url):
    try:                                     # another part of the app may provide notifications; optional
        from . import notify
        notify.notify(uid, "coach_drill", text, url)
    except Exception:
        pass


def assignments(m, coach_id=None):
    """The drills assigned on a match (by one coach, or by all), each with its sessions and how many were done or
    skipped. {rule: [assignment, ...]}"""
    rows = db.all_("SELECT * FROM coach_drills WHERE match_id = ?" + (" AND coach_id = ?" if coach_id else "") +
                   " ORDER BY created", m["id"], *([coach_id] if coach_id else []))
    out = {}
    today = dt.date.today().isoformat()
    for a in rows:
        ss = db.all_("SELECT id, day, done, skipped, note FROM plan_items WHERE assignment_id = ? ORDER BY day", a["id"])
        for s in ss:
            s["state"] = "done" if s["done"] else "skipped" if s["skipped"] else "missed" if s["day"] < today else "to do"
            s["label"] = dt.date.fromisoformat(s["day"]).strftime("%a %d %b")
        a.update(sessions=ss, n_done=sum(1 for s in ss if s["state"] == "done"),
                 n_skipped=sum(1 for s in ss if s["state"] == "skipped"), coach=_coach_name(a["coach_id"]),
                 notes=[s for s in ss if s["note"]])
        out.setdefault(a["rule"], []).append(a)
    return out


def _coach_drills_for(m, u):
    """Template helper (coach review page): this coach's assignments on the match, by rule."""
    return assignments(m, u["id"]) if u else {}


_main.tpl.env.globals.update(coach_drills=_coach_drills_for, coach_name=_coach_name, DRILL_OFTEN=OFTEN)


@router.post("/coach/matches/{mid}/drills")
def coach_assign(request: Request, mid: int, rule: str = Form(...), drill: str = Form(""), how_often: str = Form(""),
                 weeks: int = Form(1), target: str = Form("")):
    u = _main.need_user(request)
    m, role = _main.view_match(u, mid)              # 404 unless owner/admin or a coach the match is shared with
    if role != "coach":
        raise HTTPException(403, "only a coach the match is shared with can assign drills")
    import json
    from pathlib import Path
    from .report import RULES
    rp = Path(m["run_dir"]) / "report.json"
    r = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}
    found = {i["rule"]: i.get("title") for i in r.get("top_issues", []) + r.get("other_findings", [])}
    if not RULE_RE.fullmatch(rule) or (rule != "_overall" and rule not in found):
        raise HTTPException(400, "unknown finding")
    drill, how_often, target = " ".join(drill.split())[:300], " ".join(how_often.split())[:60], " ".join(target.split())[:120]
    if not drill:
        return _main._back(request, f"/coach/matches/{mid}#{rule}", "write the drill first")
    if not 1 <= weeks <= 4:
        raise HTTPException(400, "1 to 4 weeks")
    how_often = how_often or "next practice"
    title = "From your coach" if rule == "_overall" else (found.get(rule) or RULES.get(rule, {}).get("title", rule))
    aid, n = assign(m, u["id"], rule, title, drill, how_often, weeks, target)
    p = players.for_match(m)
    _notify(m["user_id"], f"{_coach_name(u['id'])} assigned a drill for {p['name']}: {drill[:80]} ({how_often}"
                          f"{'' if n == 1 else f', {n} sessions'})", f"/plan?player={p['id']}")
    return RedirectResponse(f"/coach/matches/{mid}#{rule}", status_code=303)


@router.post("/coach/matches/{mid}/drills/{aid}/withdraw")
def coach_withdraw(request: Request, mid: int, aid: int):
    u = _main.need_user(request)
    m, role = _main.view_match(u, mid)
    a = db.one("SELECT * FROM coach_drills WHERE id = ? AND match_id = ? AND coach_id = ?", aid, mid, u["id"])
    if role != "coach" or not a:
        raise HTTPException(404)
    db.run("DELETE FROM plan_items WHERE assignment_id = ? AND done = 0", aid)   # sessions already done stay
    db.run("DELETE FROM coach_drills WHERE id = ?", aid)
    return RedirectResponse(f"/coach/matches/{mid}#{a['rule']}", status_code=303)


def _own_item(request, pid):
    u = _main.need_user(request)
    it = db.one("SELECT * FROM plan_items WHERE id = ? AND user_id = ?", pid, u["id"])
    if not it:
        raise HTTPException(404)
    return it


def _back_to_plan(request, it):
    if request.headers.get("x-requested-with") == "fetch":
        return {"ok": True}
    return RedirectResponse(f"/plan{'?player=%d' % it['player_id'] if it.get('player_id') else ''}#d{it['day']}",
                            status_code=303)


@router.post("/plan/session/{pid}/skip")
def plan_skip(request: Request, pid: int, note: str = Form("")):
    """The player didn't do this session; the note (optional) says why. Visible to the coach for coach drills."""
    it = _own_item(request, pid)
    note = note.strip()[:500]
    db.run("UPDATE plan_items SET skipped = 1, done = 0, note = COALESCE(?, note) WHERE id = ?", note or None, pid)
    return _back_to_plan(request, it)


@router.post("/plan/session/{pid}/unskip")
def plan_unskip(request: Request, pid: int):
    it = _own_item(request, pid)
    db.run("UPDATE plan_items SET skipped = 0 WHERE id = ?", pid)
    return _back_to_plan(request, it)
