"""Coach-assigned drills: assigning per finding and overall on the coach review page (only a coach the match is shared
with), dated sessions on the player's Plan "from Coach X", done / skipped with a note, the player can't delete them,
the coach sees what was done or skipped, withdrawing, re-adding the report's plan keeps them, notify hook, delete match.

python tests/test_coachplan.py <scratch_dir>      (fresh scratch folder; builds its own synthetic match)
"""
import datetime as dt, os, sys, time, types
from pathlib import Path

scratch = Path(sys.argv[1])
os.environ["TT_DATA"] = str(scratch / "data"); os.environ["TT_SESSION_SECRET"] = "test"
os.environ.update(TT_TESTING="1", TT_ALLOWED_HOSTS="testserver,mypc.tailnet.ts.net", TT_KEY_FILE=str(scratch / "secret.key"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app
from app import db, housekeeping, main, players, routes_coachplan
from tt_fixtures import client_as, make_match, stroke, user

pid_user = user("player@example.com", name="Pat")
owner = client_as(pid_user)
coach_id = user("coach@example.com", "coach", "Coach Lin")
coach2_id = user("coach2@example.com", "coach", "Coach Kim")
coach, coach2 = client_as(coach_id), client_as(coach2_id)
kid = players.get_owned(pid_user, players.create(pid_user, "Emma", players.clean({})))
m = make_match(pid_user, "Club night", time.time() - 86400, [stroke(5 + i, faults=["FHD-19"]) for i in range(5)],
               player_id=kid["id"], top=[("FHD-19", "Upright or rising")])
mid = m["id"]

# notify hook: record the calls (app/notify.py's notify() is replaced for this test; a stand-in if it doesn't exist)
calls = []
try:
    from app import notify as N
except ImportError:
    N = types.ModuleType("app.notify"); sys.modules["app.notify"] = N; app.notify = N
N.notify = lambda uid, kind, text, url=None, **k: calls.append((uid, kind, text, url))

form = {"rule": "FHD-19", "drill": "Stay low: 3 x 2 minutes of shadow topspins", "how_often": "Mon, Thu", "weeks": "2",
        "target": "10 good reps in a row"}
# ---------------------------------------------------------------- 1. who may assign
assert coach.post(f"/coach/matches/{mid}/drills", data=form).status_code == 404, "not shared yet"
owner.post(f"/matches/{mid}/share", data={"coach_id": coach_id})
assert owner.post(f"/coach/matches/{mid}/drills", data=form).status_code == 403, "the player can't assign coach drills"
assert coach2.post(f"/coach/matches/{mid}/drills", data=form).status_code == 404, "a coach it isn't shared with"
assert coach.post(f"/coach/matches/{mid}/drills", data=dict(form, rule="RPS-01")).status_code == 400, "not a finding of this match"
assert coach.post(f"/coach/matches/{mid}/drills", data=dict(form, rule="x'; DROP")).status_code == 400
assert coach.post(f"/coach/matches/{mid}/drills", data=dict(form, weeks="5")).status_code == 400
r = coach.post(f"/coach/matches/{mid}/drills", data=dict(form, drill="  "), follow_redirects=False)
assert r.status_code == 303 and not db.all_("SELECT id FROM coach_drills"), "an empty drill saves nothing"
page = coach.get(f"/coach/matches/{mid}").text
assert "Assign a drill for this" in page and 'action="/coach/matches/%d/drills"' % mid in page and "Assign to Emma" in page
assert 'value="_overall"' in page and 'list="often"' in page
assert "Assign a drill" not in owner.get(f"/coach/matches/{mid}").text, "the form is for coaches only"
print("permissions: ok")

# ---------------------------------------------------------------- 2. assign: plan sessions for the match's player
r = coach.post(f"/coach/matches/{mid}/drills", data=form, follow_redirects=False)
assert r.status_code == 303 and r.headers["location"] == f"/coach/matches/{mid}#FHD-19"
a = db.one("SELECT * FROM coach_drills WHERE match_id = ?", mid)
assert (a["coach_id"], a["user_id"], a["player_id"], a["weeks"], a["target"]) == (coach_id, pid_user, kid["id"], 2, "10 good reps in a row")
items = db.all_("SELECT * FROM plan_items WHERE assignment_id = ? ORDER BY day", a["id"])
assert len(items) == 4 and all(i["source"] == "coach" and i["coach_id"] == coach_id and i["player_id"] == kid["id"]
                               and i["user_id"] == pid_user for i in items), items
assert {dt.date.fromisoformat(i["day"]).weekday() for i in items} == {0, 3}, "Mon and Thu"
assert calls and calls[-1][0] == pid_user and calls[-1][1] == "coach_drill" and calls[-1][3] == f"/plan?player={kid['id']}" \
    and "Coach Lin" in calls[-1][2] and "Emma" in calls[-1][2]
coach.post(f"/coach/matches/{mid}/drills", data={"rule": "_overall", "drill": "30 short serves", "how_often": "next practice", "weeks": "3"})
ov = db.one("SELECT * FROM coach_drills WHERE rule = '_overall'")
assert len(db.all_("SELECT id FROM plan_items WHERE assignment_id = ?", ov["id"])) == 1, "next practice = one session"
assert len(routes_coachplan.schedule("daily", 4)) == 28 and len(routes_coachplan.schedule("3x a week", 1)) == 3
plan = owner.get(f"/plan?player={kid['id']}").text
assert "from Coach Lin" in plan and "Stay low: 3 x 2 minutes" in plan and "Target: 10 good reps in a row" in plan
assert f'action="/plan/{items[0]["id"]}/delete"' not in plan and "not deleted" in plan
assert "from Coach Lin" not in owner.get("/plan").text, "on the kid's plan, not the account holder's"
print("assign: ok")

# ---------------------------------------------------------------- 3. the player: done / skipped, never deleted
assert owner.post(f"/plan/{items[0]['id']}/delete").status_code == 403
assert db.one("SELECT id FROM plan_items WHERE id = ?", items[0]["id"]), "still there"
assert owner.post(f"/plan/{items[0]['id']}/done", headers={"x-requested-with": "fetch"}).json() == {"ok": True}
r = owner.post(f"/plan/session/{items[1]['id']}/skip", data={"note": "Knee sore"}, follow_redirects=False)
assert r.status_code == 303 and f"player={kid['id']}" in r.headers["location"]
assert db.one("SELECT skipped, done, note FROM plan_items WHERE id = ?", items[1]["id"]) == {"skipped": 1, "done": 0, "note": "Knee sore"}
other = client_as(user("other@example.com"))
assert other.post(f"/plan/session/{items[2]['id']}/skip").status_code == 404
assert coach.post(f"/plan/session/{items[2]['id']}/skip").status_code == 404, "the coach doesn't tick the player's plan"
assert coach.post(f"/plan/{items[2]['id']}/done").status_code == 404
plan = owner.get(f"/plan?player={kid['id']}").text
assert "skipped" in plan and "Undo “skipped”" in plan and "Mark as skipped" in plan
page = coach.get(f"/coach/matches/{mid}").text
assert "1 of 4 sessions done" in page and "1 skipped" in page and "Knee sore" in page and "Stay low: 3 x 2 minutes" in page
assert "30 short serves" in page and "Withdraw this drill" in page
owner.post(f"/plan/session/{items[1]['id']}/unskip")
assert db.one("SELECT skipped FROM plan_items WHERE id = ?", items[1]["id"])["skipped"] == 0
print("done / skip: ok")

# ---------------------------------------------------------------- 4. the report's own plan doesn't replace coach drills
owner.post(f"/matches/{mid}/plan")
assert len(db.all_("SELECT id FROM plan_items WHERE assignment_id = ?", a["id"])) == 4
assert db.all_("SELECT id FROM plan_items WHERE match_id = ? AND source IS NULL", mid), "the report plan was added too"
owner.post(f"/matches/{mid}/plan")
assert len(db.all_("SELECT id FROM plan_items WHERE assignment_id = ?", a["id"])) == 4, "re-adding keeps coach drills"
print("report plan: ok")

# ---------------------------------------------------------------- 5. withdraw, unshare, delete
assert coach2.post(f"/coach/matches/{mid}/drills/{a['id']}/withdraw").status_code == 404
assert owner.post(f"/coach/matches/{mid}/drills/{a['id']}/withdraw").status_code == 404, "the player can't withdraw it"
coach.post(f"/coach/matches/{mid}/drills/{a['id']}/withdraw")
left = db.all_("SELECT done FROM plan_items WHERE assignment_id = ?", a["id"])
assert left == [{"done": 1}] and not db.one("SELECT id FROM coach_drills WHERE id = ?", a["id"]), "the done session stays"
owner.post(f"/matches/{mid}/unshare", data={"coach_id": coach_id})
assert coach.post(f"/coach/matches/{mid}/drills", data=form).status_code == 404, "no access after unsharing"
assert coach.get(f"/coach/matches/{mid}").status_code == 404
housekeeping.delete_match(mid)
assert not db.all_("SELECT id FROM coach_drills WHERE match_id = ?", mid)
assert db.all_("SELECT id FROM plan_items WHERE source = 'coach'"), "sessions stay on the plan, like report sessions"
print("withdraw / delete: ok")
print("coach drills: all ok")
