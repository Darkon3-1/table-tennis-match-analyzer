"""Review page for training labels (app/review.py, app/routes_review.py), on a synthetic training video (a 6 s clip
made here, no pipeline run): queue items and their proposals, admin only, the queue and its filters, the overlay data,
the clip, approve / correct / unsure / undo, adding a missed moment, the stats, the "who are the players" screen
(three pictures per person, each A / B / neither; a piece with two answers is mixed), the
export. The labels never become corrections of a match.

python tests/test_review.py <scratch_dir>      (fresh, synthetic data only)
"""
import json, os, shutil, sys
from pathlib import Path

scratch = Path(sys.argv[1]); shutil.rmtree(scratch, ignore_errors=True); scratch.mkdir(parents=True)
os.environ["TT_DATA"] = str(scratch / "data"); os.environ["TT_SESSION_SECRET"] = "test"
os.environ.update(TT_TESTING="1", TT_ALLOWED_HOSTS="testserver", TT_KEY_FILE=str(scratch / "secret.key"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2, numpy as np
from fastapi.testclient import TestClient
from app import config, db, main, review
from tt_fixtures import client_as, user

CID = "abc123def0"
run = config.DATA / "corpus" / CID / "run"; run.mkdir(parents=True)
W = lambda p, x: Path(p).write_text(json.dumps(x, indent=1), encoding="utf-8")

# a 6 s, 320x180 video at 25 fps
video = scratch / "v.mp4"
vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 180))
for i in range(150):
    im = np.full((180, 320, 3), 40, np.uint8); cv2.circle(im, (20 + 2 * i, 90), 6, (255, 255, 255), -1); vw.write(im)
vw.release()
W(config.DATA / "corpus" / "index.json", [{"cid": CID, "n": 1}])
info = {"cid": CID, "n": 1, "video": str(video), "state": "analysed"}         # no title: training data has no names
W(config.DATA / "corpus" / CID / "info.json", info)
W(run / "detect_meta.json", {"video": str(video), "W": 320, "H": 180, "fps": 25.0, "duration": 6.0})
ai = lambda what, side="FH", fam="drive", conf="medium", note="": {"is_stroke": what in ("stroke", "serve"), "what": what,
                                                                  "side": side, "family": fam, "class_conf": conf, "note": note}
W(run / "classes_final.json", [
    {"t": 1.0, "is_stroke": True, "side": "FH", "family": "serve", "conf": "medium", "ai_answer": ai("serve", fam="serve")},
    {"t": 2.0, "is_stroke": True, "side": "BH", "family": "push", "conf": "low", "side_disputed": "FH",
     "ai_answer": ai("stroke", "FH", "push", "low")},
    {"t": 3.0, "is_stroke": False, "side": "FH", "family": "drive", "conf": "low", "ai_answer": ai("walking", note="walks")},
    {"t": 3.05, "is_stroke": True, "side": "FH", "family": "drive", "conf": "low"},          # the same moment twice
    {"t": 4.0, "is_stroke": True, "side": "FH", "family": "topspin (drive or loop)", "conf": "high", "ai_answer": None}])
W(run / "classes_opp.json", [{"t": 1.6, "side": "BH", "family": "push", "conf": "low"},
                             {"t": 2.6, "side": "FH", "family": "drive", "conf": "low", "is_stroke": False}])
W(run / "tosses.json", {"serves": [{"t": 1.0, "why": ["ball held in the free hand for 0.4 s"]}]})
W(run / "serves.json", {"serves": [{"t": 1.0, "server": "player", "likely": True}]})
W(run / "opp_check.json", {"strokes": [{"t": 1.6, "hit": True, "why": "ball at the racket"}]})
with open(run / "dense.jsonl", "w") as f:
    for i in range(150):
        f.write(json.dumps({"t": round(i / 25, 3), "box": [100, 40, 150, 170], "kp": [[120, 60, 0.9]] * 17}) + "\n")
with open(run / "dense_opp.jsonl", "w") as f:
    for i in range(150):
        f.write(json.dumps({"t": round(i / 25, 3), "box": [200, 30, 230, 110], "kp": [[210, 40, 0.9]] * 17}) + "\n")
W(run / "ball_tracks.json", {"tracks": [{"t0": 0.9, "t1": 1.3, "points": [[0.96, 60, 80, 4], [1.0, 62, 78, 4], [1.2, 90, 70, 4]]}]})

db.init()
c = TestClient(main.app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 50000)); c.post("/login/dev")
player = client_as(user("player@example.com"))

# ---------------------------------------------------------------- 1. the queue items
assert review.sources() == [("corpus", CID)], review.sources()
assert review.build_items() == "6 items added, 0 refreshed", "5 + 2 candidates, one a duplicate within 0.15 s"
items = {(r["who"], r["t"]): r for r in db.all_("SELECT * FROM review_items")}
P = lambda who, t: json.loads(items[(who, t)]["prop"])
assert P("A", 1.0)["event"] == "serve" and P("A", 1.0)["toss"] == "ok" and P("A", 1.0)["toss_seen"], P("A", 1.0)
assert P("A", 2.0)["side"] == "BH" and any("the AI said FH" in f for f in P("A", 2.0)["flags"]), P("A", 2.0)
assert P("A", 3.0)["event"] == "moving" and P("A", 3.0)["ai"]["note"] == "walks", "AI 'walking' -> between points"
assert P("A", 4.0)["event"] == "stroke" and P("A", 4.0)["type"] == "drive" and "the AI never checked it" in P("A", 4.0)["flags"]
assert P("B", 1.6)["event"] == "stroke" and "ball check: hit" in " ".join(P("B", 1.6)["flags"]), P("B", 1.6)
assert P("B", 2.6)["event"] == "unclear", "a rejected opponent candidate is proposed as unclear"
assert items[("A", 2.0)]["prio"] > items[("A", 1.0)]["prio"] or items[("A", 2.0)]["bucket"] == "random"
assert all(r["split"] in ("train", "test") for r in items.values())
assert review.build_items() == "0 items added, 0 refreshed", "built once; a source is not added twice"

# ---------------------------------------------------------------- 2. admin only
for path in ("/admin/review", "/admin/review/check", "/admin/review/api/queue", f"/admin/review/pick/{CID}"):
    assert player.get(path).status_code == 404, path
iid = items[("A", 1.0)]["id"]
assert player.get(f"/admin/review/clip/{iid}.mp4").status_code == 404
assert player.post("/admin/review/api/label", json={"id": iid, "verdict": "approved"}).status_code == 404
r = c.get("/admin/review"); assert r.status_code == 200 and "Review for training" in r.text and "Training video #1" in r.text, r.text[:400]
r = c.get("/admin/review/check?kind=serve"); assert r.status_code == 200 and "event_order" in r.text

# ---------------------------------------------------------------- 3. queue, filters, overlay, clip
q = c.get("/admin/review/api/queue?n=10").json()
assert q["left"] == 6 and len(q["items"]) == 6 and q["items"][0]["clip"].endswith(".mp4"), q
assert q["items"][0]["W"] == 320 and q["items"][0]["fps"] == 25.0
q = c.get("/admin/review/api/queue?kind=serve").json(); assert [i["t"] for i in q["items"]] == [1.0], q
q = c.get("/admin/review/api/queue?who=B&order=time").json(); assert [i["t"] for i in q["items"]] == [1.6, 2.6], q
q = c.get(f"/admin/review/api/queue?exclude={iid}").json(); assert iid not in [i["id"] for i in q["items"]]
tr = c.get(f"/admin/review/api/track/{iid}").json()
assert tr["t0"] == 0.0 and abs(tr["t1"] - 3.0) < 1e-6 and tr["person"][0]["box"] == [100, 40, 150, 170], tr["t0"]
assert tr["other"][0]["box"] == [200, 30, 230, 110] and [b[0] for b in tr["ball"]] == [0.96, 1.0, 1.2], tr["ball"]
assert {n["t"] for n in tr["near"]} >= {1.0, 1.6, 2.0}, tr["near"]
r = c.get(f"/admin/review/clip/{iid}.mp4"); assert r.status_code == 200 and r.headers["content-type"] == "video/mp4" and len(r.content) > 1000
assert list((config.DATA / "review" / "clips").rglob("*.mp4")), "the clip is kept"
cap = cv2.VideoCapture(str(next((config.DATA / "review" / "clips").rglob("*.mp4"))))
assert 80 <= cap.get(cv2.CAP_PROP_FRAME_COUNT) <= 90, cap.get(cv2.CAP_PROP_FRAME_COUNT)   # 0 - 3.5 s at 25 fps
cap.release()
assert c.get("/admin/review/clip/99999.mp4").status_code == 404

# ---------------------------------------------------------------- 4. approve / correct / unsure / undo
r = c.post("/admin/review/api/label", json={"id": iid, "verdict": "approved", "secs": 3.2}); assert r.status_code == 200, r.text
lab = json.loads(db.one("SELECT label FROM review_labels WHERE item_id = ?", iid)["label"])
assert lab == {"event": "serve", "who": "A", "side": "FH", "toss": "ok"}, lab
i2 = items[("A", 2.0)]["id"]
assert c.post("/admin/review/api/label", json={"id": i2, "verdict": "corrected", "label": {"event": "jump"}}).status_code == 400
assert c.post("/admin/review/api/label", json={"id": i2, "verdict": "maybe"}).status_code == 400
r = c.post("/admin/review/api/label", json={"id": i2, "verdict": "corrected", "label": {"event": "stroke", "side": "FH",
           "type": "push", "contact_t": 2.04, "note": "  forehand push  ", "toss": "ok"}})
assert r.json()["label"] == {"event": "stroke", "who": "A", "side": "FH", "type": "push", "contact_t": 2.04, "note": "forehand push"}, r.json()
i3 = items[("A", 3.0)]["id"]
c.post("/admin/review/api/label", json={"id": i3, "verdict": "corrected", "label": {"event": "bounce", "side": "FH"}})
assert json.loads(db.one("SELECT label FROM review_labels WHERE item_id = ?", i3)["label"]) == {"event": "bounce", "who": "A"}, \
    "no side for a non-stroke"
i4 = items[("A", 4.0)]["id"]
c.post("/admin/review/api/label", json={"id": i4, "verdict": "unsure"})
assert c.get("/admin/review/api/queue").json()["left"] == 2, "4 checked of 6"
assert c.get("/admin/review/api/queue?status=unsure").json()["left"] == 1
assert c.get("/admin/review/api/item/%d" % i2).json()["verdict"] == "corrected"
c.post("/admin/review/api/label", json={"id": i2, "verdict": "approved"})          # changing one's mind: one row per item
assert db.one("SELECT COUNT(*) AS n FROM review_labels WHERE item_id = ?", i2)["n"] == 1
assert c.post("/admin/review/api/undo", json={"id": i4}).json()["ok"] and not db.one("SELECT 1 AS x FROM review_labels WHERE item_id = ?", i4)
assert db.one("SELECT 1 AS x FROM review_items WHERE id = ?", i4), "undo keeps an analysis item"

# ---------------------------------------------------------------- 5. a missed moment
assert c.post("/admin/review/api/add", json={"src": "corpus", "key": CID, "who": "A", "t": 5.2, "label": {"event": "nope"}}).status_code == 400
assert c.post("/admin/review/api/add", json={"src": "corpus", "key": "zzz", "who": "A", "t": 5.2, "label": {"event": "stroke"}}).status_code == 404
assert c.post("/admin/review/api/add", json={"src": "corpus", "key": "../x", "who": "A", "t": 5.2, "label": {"event": "stroke"}}).status_code == 400
r = c.post("/admin/review/api/add", json={"src": "corpus", "key": CID, "who": "B", "t": 5.2, "label": {"event": "stroke", "side": "BH"}})
new = r.json()["id"]
row = db.one("SELECT i.origin, i.who, l.verdict, l.label FROM review_items i JOIN review_labels l ON l.item_id = i.id WHERE i.id = ?", new)
assert row["origin"] == "user" and row["who"] == "B" and row["verdict"] == "corrected" and json.loads(row["label"])["missed"], row
assert c.get("/admin/review/api/queue").json()["left"] == 3, "an added moment is already checked"
st = c.get("/admin/review/api/stats").json()
assert st["checked"] == 4 and st["approved"] == 2 and st["event"] == [2, 3] and st["side"] == [2, 2], st
c.post("/admin/review/api/undo", json={"id": new})
assert not db.one("SELECT 1 AS x FROM review_items WHERE id = ?", new), "undo removes a moment the person added"

# ---------------------------------------------------------------- 6. export: evaluation data only
p, n = review.export(scratch / "review_labels.json")
d = json.loads(p.read_text())
assert n == 3 and {x["label"]["event"] for x in d["items"]} == {"serve", "stroke", "bounce"}, d
assert not db.one("SELECT 1 AS x FROM corrections"), "review labels are never match corrections"

# ---------------------------------------------------------------- 7. who are the players
# three people: #1 = pieces 3 (first half) and 4 (second half), #2 = piece 8, #3 = piece 9; samples every 0.4 s
info["state"] = "prepped"; info["guess"] = {"me": [3], "opp": [8]}
W(config.DATA / "corpus" / CID / "info.json", info)
W(run / "gallery.json", [{"n": 1, "tid": 3, "tids": [3, 4], "frames": 12, "first": 0, "last": 4.4},
                         {"n": 2, "tid": 8, "frames": 12, "first": 0, "last": 4.4},
                         {"n": 3, "tid": 9, "frames": 12, "first": 0, "last": 4.4}])
with open(run / "detections.jsonl", "w") as f:
    for tid, x, ks in ((3, 40, range(0, 6)), (4, 200, range(6, 12)), (8, 120, range(12)), (9, 260, range(12))):
        for k in ks:
            f.write(json.dumps({"t": round(0.4 * k, 2), "tid": tid, "box": [x, 40, x + 40, 160], "conf": 0.9}) + "\n")
r = c.get(f"/admin/review/pick/{CID}"); assert r.status_code == 200 and "Training video #1" in r.text, r.text[-2000:]
assert r.text.count('name="p1_0" value="A" checked') == 1 and 'name="p1_2" value="A" checked' in r.text, "the guess marks all three"
assert 'name="p3_1" value="" checked' in r.text and "All three:" in r.text
r = c.get(f"/admin/review/person/{CID}/1/2.jpg"); assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
assert c.get(f"/admin/review/person/{CID}/1/3.jpg").status_code == 404 and c.get(f"/admin/review/person/{CID}/7/0.jpg").status_code == 404
assert c.get("/admin/review/pick/..%5Cx").status_code == 404
r = c.post(f"/admin/review/pick/{CID}", data={"p1_0": "A", "p1_1": "A", "p1_2": "A"}, follow_redirects=False)
assert "error=" in r.headers["location"], "both players are needed"
# person #1's last third is really player B (the track jumped): piece 4 -> B, piece 3 -> A. The middle third holds
# samples of both pieces (3: k=4,5; 4: k=6,7), marked A: piece 4 then has two answers -> mixed
r = c.post(f"/admin/review/pick/{CID}", data={"p1_0": "A", "p1_1": "A", "p1_2": "B", "p2_0": "B", "p2_1": "B", "p2_2": "B",
                                              "p3_0": "", "p3_1": "", "p3_2": "", "hand_b": "left"}, follow_redirects=False)
assert r.status_code == 303, r.text
i = json.loads((config.DATA / "corpus" / CID / "info.json").read_text())
assert (i["picks"]["me"], i["picks"]["opp"], i["picks"]["exclude"], i["picks"]["mixed"]) == ([3], [8], [9], [4]), i["picks"]
assert i["state"] == "picked" and i["picks"]["opp_hand"] == "left" and i["picks"]["me_hand"] == "right"
assert i["picks"]["thirds"]["1"] == ["A", "A", "B"]
r = c.get(f"/admin/review/pick/{CID}")
assert 'name="p1_2" value="B" checked' in r.text and 'name="p1_0" value="A" checked' in r.text, "saved answers come back"
r = c.post(f"/admin/review/pick/{CID}", data={"p1_0": "A", "p1_1": "A", "p1_2": "A", "p2_0": "B", "p2_1": "B", "p2_2": "B"},
           follow_redirects=False)
i = json.loads((config.DATA / "corpus" / CID / "info.json").read_text())
assert (i["picks"]["me"], i["picks"]["opp"], i["picks"]["exclude"], i["picks"]["mixed"]) == ([3, 4], [8], [9], []), i["picks"]
i["state"] = "analysed"; W(config.DATA / "corpus" / CID / "info.json", i)
assert c.post(f"/admin/review/pick/{CID}", data={"p1_0": "A", "p2_0": "B"}).status_code == 409, "too late once analysed"
print("review test passed")
