"""Comparisons: match vs earlier match (strokes judged, top issues and seen-once findings shared / only in A / only in B,
issue shares and measurements with the progress verdicts), strokes side by side (best-example suggestion, picking,
synced-player page), the links from report / strokes / progress / home, and access control (own matches only, same
player unless "any of my players").

python tests/test_compare.py <scratch_dir>      (fresh scratch folder; builds its own synthetic matches)
"""
import os, sys, time
from pathlib import Path

scratch = Path(sys.argv[1])
os.environ["TT_DATA"] = str(scratch / "data"); os.environ["TT_SESSION_SECRET"] = "test"
os.environ.update(TT_TESTING="1", TT_ALLOWED_HOSTS="testserver,mypc.tailnet.ts.net", TT_KEY_FILE=str(scratch / "secret.key"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastapi.testclient import TestClient
from app import db, main, players, routes_compare
from tt_fixtures import client_as, make_match, stroke, user

c = TestClient(main.app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 50000)); c.post("/login/dev")
uid = db.one("SELECT id FROM users WHERE email = 'admin@localhost'")["id"]
me = players.ensure_self(uid)
emma = players.get_owned(uid, players.create(uid, "Emma", players.clean({})))
oid = user("other@example.com")
other = client_as(oid)
now = time.time()

push = lambda t, f=(): stroke(t, side="BH", family="push", faults=f)
A = make_match(uid, "League A", now - 5 * 86400, player_id=me["id"],
               strokes=[push(10 + i, ["BHP-01"]) for i in range(5)] +
                       [stroke(20, faults=[("FHD-09", "possible")]), stroke(21, faults=["FHD-19"]),
                        stroke(22, good=["FHD-G1", "FHD-G7"]), stroke(23, good=["FHD-G1"]), stroke(24)],
               fundamentals=[(t, "RPS-01") for t in (10, 11, 12, 13, 20, 21)],
               top=[("RPS-01", "Standing up between shots"), ("BHP-01", "Push lifts the ball")],
               meas={"tall": 0.75, "free": 0.2})
B = make_match(uid, "League B", now - 86400, player_id=me["id"],
               strokes=[push(10 + i) for i in range(5)] + [stroke(20 + i, faults=["FHD-19"]) for i in range(3)] +
                       [stroke(23), stroke(24, good=["FHD-G1"])],
               fundamentals=[(t, "RPS-01" if t in (10, 11, 12) else None) for t in (10, 11, 12, 13, 14, 20, 21, 22, 23, 24)],
               top=[("RPS-01", "Standing up between shots"), ("FHD-19", "Upright or rising")],
               meas={"tall": 0.40, "free": 0.5})
E = make_match(uid, "Emma match", now - 2 * 86400, player_id=emma["id"], strokes=[stroke(5 + i) for i in range(4)])
X = make_match(oid, "Other's match", now - 3 * 86400, player_id=players.ensure_self(oid)["id"], strokes=[stroke(5 + i) for i in range(4)])

# ---------------------------------------------------------------- 1. match vs earlier match
d = routes_compare.compare(A, B)
assert [r for r, _ in d["issues"]["shared"]] == ["RPS-01"]
assert [r for r, *_ in d["issues"]["only_a"]] == ["BHP-01"]
assert [(r, x) for r, _, x in d["issues"]["only_b"]] == [("FHD-19", "seen once or twice in A")]
assert [(r, x) for r, _, x in d["few"]["only_a"]] == [("FHD-09", ""), ("FHD-19", "a top issue in B")] and not d["few"]["only_b"]
V = {x["rule"]: x["verdict"] for x in d["shares"]}
assert V["RPS-01"] == "improved" and V["BHP-01"] == "improved" and V["FHD-19"] == "worse", V
MV = {x["name"]: x["verdict"] for x in d["meas"]}
assert MV == {"Upright when waiting": "improved", "Free arm low": "worse", "Backhand elbow straight at contact": "not enough to judge"}, MV
assert {x["type"]: (x["a"], x["b"]) for x in d["judged"]} == {"BH push": (5, 5), "FH topspin (drive or loop)": (5, 5)}
assert not d["mixed"] and not d["players_differ"]
for q in (f"a={A['id']}&b={B['id']}", f"a={B['id']}&b={A['id']}"):       # the earlier match is always A
    t = c.get(f"/compare?{q}").text
    head = t[t.index("cmphead"):]
    assert head.index(">League A</a>") < head.index(">League B</a>") and "A · earlier" in t
    for x in ("In both", "Only in A", "Only in B", "Standing up between shots", "Push lifts the ball", "Upright or rising",
              "seen once or twice in A", "How often each issue was seen", "Upright when waiting", "improved", "worse",
              "not enough to judge", "Strokes judged", f"/compare/strokes?a={A['id']}&amp;b={B['id']}"):
        assert x in t, x
# back links: to the report (or match page) of each compared match, not only to all matches
from app.routes_compare import match_home
for q in (f"a={A['id']}&b={B['id']}", f"b={A['id']}"):
    t = c.get(f"/compare?{q}").text
    nav = t[t.index('aria-label="Back"'):t.index("</nav>", t.index('aria-label="Back"'))]
    assert f'href="{match_home(db.one("SELECT * FROM matches WHERE id = ?", A["id"]))}"' in nav, nav
t = c.get(f"/compare/strokes?a={A['id']}").text
assert f'href="{match_home(db.one("SELECT * FROM matches WHERE id = ?", A["id"]))}"' in t
t = c.get("/compare").text
assert "Compare two matches" in t and "League A" in t and "Emma match" not in t, "picker: the own player's matches"
assert "Emma match" in c.get("/compare?all=1").text
t = c.get(f"/compare?a={E['id']}&b={B['id']}").text
assert "two different players" in t and "A · earlier" not in t, "never across players without asking"
t = c.get(f"/compare?a={E['id']}&b={B['id']}&all=1").text
assert "A · earlier" in t and "These are two different players" in t
assert "Pick two different matches" in c.get(f"/compare?a={A['id']}&b={A['id']}").text
tr = make_match(uid, "Drill", now - 3600, [stroke(5 + i) for i in range(4)], kind="training", drill="fh_topspin", player_id=me["id"])
assert "One of these is a training session" in c.get(f"/compare?a={A['id']}&b={tr['id']}").text
print("compare matches: ok")

# ---------------------------------------------------------------- 2. access control
assert c.get(f"/compare?a={A['id']}&b={X['id']}").status_code == 404, "another user's match"
assert other.get(f"/compare?a={A['id']}&b={B['id']}").status_code == 404
assert other.get(f"/compare?a={X['id']}&b={A['id']}").status_code == 404
assert other.get(f"/compare/strokes?a={A['id']}&ta=22").status_code == 404
assert c.get(f"/compare/strokes?a={X['id']}&ta=5").status_code == 404
db.run("UPDATE matches SET status = 'awaiting_selection' WHERE id = ?", E["id"])
assert c.get(f"/compare?a={E['id']}&b={B['id']}&all=1").status_code == 404, "no measurements yet"
db.run("UPDATE matches SET status = 'reported' WHERE id = ?", E["id"])
print("access: ok")

# ---------------------------------------------------------------- 3. strokes side by side
t = c.get(f"/compare/strokes?a={B['id']}&ta=20").text
assert f"/matches/{B['id']}/clip?t=20" in t and f"/matches/{A['id']}/clip?t=22" in t, "best example: no faults, most good-form markers"
assert "no faults and 2 good-form points" in t and "/static/compare.js" in t and 'id="cs-play"' in t and 'id="cs-rate"' in t
assert 'id="cs-scrub"' in t and 'id="cs-fwd"' in t and 'id="cs-back"' in t
c.post(f"/matches/{A['id']}/correct", data={"kind": "not_me", "t": 22.0})
t = c.get(f"/compare/strokes?a={B['id']}&ta=20").text
assert f"/matches/{A['id']}/clip?t=22" not in t and f"/matches/{B['id']}/clip?t=24" in t, "a 'not me' stroke is never suggested"
t = c.get(f"/compare/strokes?a={B['id']}&ta=20&b={A['id']}&tb=23").text
assert f"/matches/{A['id']}/clip?t=23" in t and "Suggested" not in t
t = c.get(f"/compare/strokes?a={B['id']}&ta=20&b={A['id']}").text
assert f"/matches/{A['id']}/clip?t=23" in t, "a chosen match without a stroke: its best example"
assert c.get(f"/compare/strokes?a={B['id']}&ta=99").status_code == 404
assert c.get(f"/compare/strokes?a={B['id']}&ta=20&b={A['id']}&tb=22").status_code == 404, "excluded stroke"
t = c.get(f"/compare/strokes?a={B['id']}&ta=20&b={E['id']}").text
assert "another player" in t and f"/matches/{E['id']}/clip" not in t
t = c.get(f"/compare/strokes?a={B['id']}&ta=20&b={E['id']}&all=1").text
assert f"/matches/{E['id']}/clip?t=" in t
assert c.get("/compare/strokes").status_code == 200
assert routes_compare.best_example([A, B], "BH push", exclude=(B["id"], 10.0))[1] is not None
print("compare strokes: ok")

# ---------------------------------------------------------------- 4. reachable from the pages
r = c.get(f"/matches/{B['id']}/report").text
assert "Compare with an earlier match" in r and f'<option value="{A["id"]}"' in r and f'name="b" value="{B["id"]}"' in r
assert f"/compare/strokes?a={B['id']}&amp;ta=" in r, "report stills link to compare strokes"
assert f"/compare/strokes?a={A['id']}&amp;ta=23.00" in c.get(f"/matches/{A['id']}/strokes").text
p = c.get("/progress").text
assert "Compare two matches" in p and 'action="/compare"' in p
h = c.get("/").text
assert f"/compare?b={A['id']}" in h and f"/compare/strokes?a={A['id']}" in h
print("links: ok")
print("compare: all ok")
