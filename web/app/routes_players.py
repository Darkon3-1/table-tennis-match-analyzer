"""Players page (/players): the players managed under this login (e.g. a parent and their child), each with their own
playing profile; add, edit, rename, delete (only without matches); the account's video retention setting; and moving
a match to another player. Also registers the template helpers that show who is playing on match pages."""
from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from . import db, players
from . import main as _main            # imported by main.py at its end, so its helpers already exist

router = APIRouter()
MAX_PLAYERS = 60          # a coach or club keeps profiles for a whole squad and its opponents


def _who(m):
    """For templates: the match's player, plus 'who' (None for the user's own player, else the name)."""
    p = dict(players.for_match(m))
    p["who"] = players.who(p)
    return p


def _profile_pending(m, r):
    """For the report page: the profile facts this match's video suggests that are still unanswered."""
    try:
        from . import profile_facts
        return profile_facts.pending(m, r, players.for_match(m))
    except Exception:
        return []


_main.tpl.env.globals.update(player_of=_who, players_of=players.list_for, personalise=players.personalise,
                             profile_pending=_profile_pending)


def _owned(u, pid):
    p = players.get_owned(u["id"], pid)
    if not p:
        raise HTTPException(404)
    return p


@router.get("/players", response_class=HTMLResponse)
def players_page(request: Request):
    u = _main.need_user(request)
    from .analyze import LEVELS
    pls = players.list_for(u["id"])
    for p in pls:
        p["n_matches"] = players.match_count(p)
    prof = db.one("SELECT keep_days FROM profiles WHERE user_id = ?", u["id"]) or {}
    return _main.tpl.TemplateResponse(request, "players.html", {
        "u": u, "players": pls, "levels": dict(LEVELS), "keep_days": prof.get("keep_days"),
        "saved": request.query_params.get("saved"), "error": _main._err(request)})


@router.post("/players/add")
def player_add(request: Request, name: str = Form("")):
    u = _main.need_user(request)
    name = players.clean_name(name)
    if not name:
        return _main._back(request, "/players#add", "give the player a name")
    if len(players.list_for(u["id"])) >= MAX_PLAYERS:
        return _main._back(request, "/players#add", f"at most {MAX_PLAYERS} players per account")
    pid = players.create(u["id"], name, players.clean({}))
    return RedirectResponse(f"/players/{pid}?new=1", status_code=303)


@router.post("/players/retention")
def retention_save(request: Request, keep_days: str = Form("")):
    """Account setting (all players' videos): delete uploaded videos after N days; empty keeps them."""
    u = _main.need_user(request)
    keep_days = keep_days.strip()
    keep = int(keep_days) if keep_days.isdigit() and 1 <= int(keep_days) <= 3650 else None
    db.run("INSERT OR IGNORE INTO profiles (user_id) VALUES (?)", u["id"])
    db.run("UPDATE profiles SET keep_days = ? WHERE user_id = ?", keep, u["id"])
    return RedirectResponse("/players?saved=1#retention", status_code=303)


@router.get("/players/{pid}", response_class=HTMLResponse)
def player_page(request: Request, pid: int):
    u = _main.need_user(request)
    p = _owned(u, pid)
    from .analyze import LEVEL_INFO, LEVELS
    return _main.tpl.TemplateResponse(request, "profile.html", {
        "u": u, "p": p, "levels": LEVELS, "level_info": LEVEL_INFO, "n_matches": players.match_count(p),
        "saved": request.query_params.get("saved"), "new": request.query_params.get("new"), "error": _main._err(request)})


@router.post("/players/{pid}")
async def player_save(request: Request, pid: int):
    u = _main.need_user(request)
    p = _owned(u, pid)
    f = await request.form()
    name = players.clean_name(f.get("name"))
    if "name" in f and not name:
        return _main._back(request, f"/players/{pid}", "the name can't be empty")
    players.save(p, players.clean(f, p), name=name or None)
    return RedirectResponse(f"/players/{pid}?saved=1", status_code=303)


@router.post("/players/{pid}/delete")
def player_delete(request: Request, pid: int):
    u = _main.need_user(request)
    p = _owned(u, pid)
    why = players.delete(p)
    if why:
        return _main._back(request, f"/players/{pid}#delete", why)
    return RedirectResponse("/players?saved=1", status_code=303)


@router.post("/matches/{mid}/player")
def match_player(request: Request, mid: int, player_id: str = Form("")):
    """Who is playing in this match (one of the owner's players). Re-run the AI step for the new player's profile."""
    u = _main.need_user(request)
    m = _main.own_match(u, mid)
    p = players.get_owned(m["user_id"], player_id)
    if not p:
        raise HTTPException(400, "choose one of your players")
    players.set_match_player(m, p)
    return RedirectResponse(f"/matches/{mid}#who", status_code=303)


@router.post("/matches/{mid}/profile-suggestion")
async def profile_suggestion(request: Request, mid: int):
    """Yes / No to a profile fact the video suggested (app/profile_facts.py). Only "Yes" changes the profile, and only
    that field; the answer is remembered for this match either way."""
    u = _main.need_user(request)
    m = _main.own_match(u, mid)
    f = await request.form()
    from . import profile_facts
    p = players.for_match(m)
    try:
        profile_facts.decide(m, p, str(f.get("field") or ""), str(f.get("action") or ""), f)
    except ValueError as e:
        return _main._back(request, f"/matches/{mid}/report#profile-check", str(e))
    return RedirectResponse(f"/matches/{mid}/report#profile-check", status_code=303)
