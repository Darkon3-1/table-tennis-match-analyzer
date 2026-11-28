"""Drill planner: turn a report's practice plan into dated sessions over the next two weeks; calendar export."""
import datetime as dt
import re

from . import db

DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
FULL = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6}
WEEKS = 2


def weekdays(text):
    """'Mon/Wed/Fri', 'Tue, Thu', 'Mon-Fri', 'daily', 'weekdays', 'weekend', '3x a week' -> sorted weekday numbers."""
    t = (text or "").lower()
    if re.search(r"daily|every ?day", t):
        return list(range(7))
    if "weekday" in t:
        return list(range(5))
    if "weekend" in t:
        return [5, 6]
    found = set()
    for a, b in re.findall(r"\b(mon|tue|wed|thu|fri|sat|sun)\w*\s*[-–to]+\s*(mon|tue|wed|thu|fri|sat|sun)\w*", t):
        i, j = DAYS.index(a), DAYS.index(b)
        found |= set(range(i, j + 1)) if i <= j else set(range(i, 7)) | set(range(0, j + 1))
    for name, i in FULL.items():
        if name in t:
            found.add(i)
    for d in re.findall(r"\b(mon|tue|wed|thu|fri|sat|sun)", t):
        found.add(DAYS.index(d))
    if found:
        return sorted(found)
    m = re.search(r"(\d)\s*(?:x|times)\s*(?:a|per|/)?\s*week", t)
    n = int(m.group(1)) if m else 3
    return {1: [2], 2: [1, 4], 3: [0, 2, 4], 4: [0, 1, 3, 4], 5: [0, 1, 2, 3, 4]}.get(n, [0, 2, 4])


def practice_items(report):
    """The report's practice plan; if the AI didn't write one, a simple plan from the drills listed under the top
    issues (two sessions a week per issue, on different days)."""
    if report.get("practice_plan"):
        return report["practice_plan"]
    days = ["Mon, Thu", "Tue, Fri", "Wed, Sat"]
    items = []
    for k, issue in enumerate((report.get("top_issues") or [])[:3]):
        for d in (issue.get("drills") or [])[:2]:
            items.append({"days": days[k], "focus": issue.get("title", ""), "drill": d, "reps": "10 minutes",
                          "good_rep": (issue.get("fix") or "")[:200]})
    return items


def _player_id(user_id, match_id):
    """Sessions belong to the match's player (the user's own player when there is no match)."""
    from . import players
    m = db.one("SELECT * FROM matches WHERE id = ? AND user_id = ?", match_id, user_id) if match_id else None
    return (players.for_match(m) if m else players.ensure_self(user_id))["id"]


def _cond(player):
    if not player:
        return "1", []
    from .players import where
    return where("player_id", player)


def add_from_report(user_id, match_id, report, start=None):
    start = start or dt.date.today() + dt.timedelta(days=1)
    pid = _player_id(user_id, match_id)
    db.run("DELETE FROM plan_items WHERE user_id = ? AND match_id = ? AND done = 0 AND COALESCE(source, '') != 'coach'",
           user_id, match_id)  # replace (drills from a coach stay)
    done = {(r["day"], r["drill"]) for r in
            db.all_("SELECT day, drill FROM plan_items WHERE user_id = ? AND match_id = ? AND done = 1", user_id, match_id)}
    n = 0
    for item in practice_items(report):
        when = (item.get("days") or "").lower()
        once = bool(re.search(r"\b(next|once|one session|single|1x|first)\b", when))
        wds = list(range(7)) if once else weekdays(when)    # "next practice": one session, the first day
        placed = 0
        for k in range(WEEKS * 7):
            day = start + dt.timedelta(days=k)
            if once and placed:
                break
            if day.weekday() in wds and (day.isoformat(), (item.get("drill") or "drill")[:500]) not in done:
                placed += 1
                db.run("""INSERT INTO plan_items (user_id, match_id, day, focus, drill, reps, good_rep, created, player_id)
                          VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""", user_id, match_id, day.isoformat(),
                       (item.get("focus") or "")[:200], (item.get("drill") or "drill")[:500],
                       (item.get("reps") or "")[:120], (item.get("good_rep") or "")[:300], db.now(), pid)
                n += 1
    if report.get("film_next") and (( start + dt.timedelta(days=WEEKS * 7 - 1)).isoformat(), report["film_next"][:500]) not in done:
        last = start + dt.timedelta(days=WEEKS * 7 - 1)
        db.run("""INSERT INTO plan_items (user_id, match_id, day, focus, drill, kind, created, player_id)
                  VALUES (?, ?, ?, 'Film to check progress', ?, 'film', ?, ?)""",
               user_id, match_id, last.isoformat(), report["film_next"][:500], db.now(), pid)
        n += 1
    return n


def by_day(user_id, past_days=7, player=None):
    since = (dt.date.today() - dt.timedelta(days=past_days)).isoformat()
    cond, args = _cond(player)
    rows = db.all_(f"SELECT * FROM plan_items WHERE user_id = ? AND day >= ? AND {cond} ORDER BY day, kind DESC, id",
                   user_id, since, *args)
    out = {}
    for r in rows:
        out.setdefault(r["day"], []).append(r)
    today = dt.date.today().isoformat()
    return [{"day": d, "label": dt.date.fromisoformat(d).strftime("%a %d %b"), "today": d == today,
             "past": d < today, "sessions": items} for d, items in out.items()]


def _esc(s):
    s = (s or "").replace("\r", " ")      # a bare CR could start a new calendar property
    return s.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")


def ics(user_id, player=None):
    cond, args = _cond(player)
    rows = db.all_(f"SELECT * FROM plan_items WHERE user_id = ? AND done = 0 AND {cond} ORDER BY day", user_id, *args)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Match Analyzer//Practice plan//EN", "CALSCALE:GREGORIAN"]
    for r in rows:
        d = dt.date.fromisoformat(r["day"])
        desc = "; ".join(x for x in (r["reps"] and f"Reps: {r['reps']}", r["good_rep"] and f"Good rep: {r['good_rep']}") if x)
        lines += ["BEGIN:VEVENT", f"UID:plan-{r['id']}@match-analyzer", f"DTSTAMP:{stamp}",
                  f"DTSTART;VALUE=DATE:{d:%Y%m%d}", f"DTEND;VALUE=DATE:{d + dt.timedelta(days=1):%Y%m%d}",
                  f"SUMMARY:{_esc(('TT: ' + (r['focus'] + ' - ' if r['focus'] else '') + r['drill'])[:120])}",
                  f"DESCRIPTION:{_esc(desc or r['drill'])}", "END:VEVENT"]
    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"
