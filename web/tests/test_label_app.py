"""Labelling page (eval/label_app.py) and its scores (eval/score_more.py), on synthetic files - no video, no app.

- the label file keeps every existing key byte for byte; only the tool's own keys are added/replaced; a .bak of
  the untouched file is made once; a write that would drop a key is refused;
- visibility entries are upserted per time; set-ups and serves are replaced as a whole; bad input is a 400;
- suggestions from the app's follow land in the grid and as unconfirmed entries, never confirmed;
- score_more counts only confirmed labels (recall by end, right person, table IoU/corner error, server right).

python tests/test_label_app.py <scratch_dir>
"""
import json, shutil, sys
from pathlib import Path

scratch = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("label_test_scratch")
shutil.rmtree(scratch, ignore_errors=True)
WEB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WEB / "eval"))
import label_app as L      # noqa: E402
import score_more as SM    # noqa: E402

# ---- a synthetic match 99: 31 s, two people, the app follows the player for the first 15 s only
runs, labels = scratch / "matches", scratch / "labels"
run = runs / "99" / "run"; run.mkdir(parents=True); labels.mkdir()
(run / "detect_meta.json").write_text(json.dumps({"video": "none.mkv", "W": 1920, "H": 1080, "duration": 31.0, "fps": 30.0}))
P, O = [100, 400, 300, 1000], [900, 200, 1000, 450]           # player near (lower feet), opponent far
with open(run / "detections.jsonl", "w") as f:
    for k in range(0, 121):
        t = k / 4
        f.write(json.dumps({"t": t, "tid": 1, "box": P, "conf": 0.9}) + "\n")
        f.write(json.dumps({"t": t, "tid": 2, "box": O, "conf": 0.9}) + "\n")
with open(run / "player.jsonl", "w") as f:
    for k in range(0, 61):
        f.write(json.dumps({"t": k / 4, "tid": 1, "box": P}) + "\n")
(run / "player_opp.jsonl").write_text("")
(run / "table.json").write_text(json.dumps({"shots": [
    {"t0": 0, "t1": 30, "polygon": [[700, 500], [1200, 500], [1300, 800], [600, 800]], "conf": 0.8,
     "net": {"line": [[950, 480], [950, 820]]}}]}))
(run / "serves.json").write_text(json.dumps({"serves": [{"t": 3.0, "server": "player"}, {"t": 20.0, "server": "player"}]}))
(run / "rallies_auto.json").write_text(json.dumps({"rallies": [{"t0": 2.5}, {"t0": 19.6}]}))
seed = ('{\n  "match": 99,\n  "serves": [\n    {"t": 20.10, "server": "opponent", "note": "hand-typed 20.10"}\n  ],\n'
        '  "visibility": [],\n  "ends": {"changes_at": [], "note": ""}\n}\n')
(labels / "match_99.json").write_bytes(seed.encode())
L.CFG.update(labels=labels, runs=runs, db=scratch / "none.db")
L.CACHE = scratch / "cache"

# ---- grid + suggestions
g = L.build_grid(99)["frames"]
assert len(g) == 7 and set(g) == {f"{t:.1f}" for t in range(0, 31, 5)}, g.keys()
assert g["5.0"]["sug"]["player"] == {"state": "box", "i": 0, "src": "follow"}
assert g["20.0"]["sug"]["player"]["src"] == "track"            # not followed there, but the follow's track is there
assert "opponent" not in g["5.0"]["sug"]

# ---- prefill writes unconfirmed entries only, keeps the seed bytes, makes one .bak
n, _ = L.prefill(99, wait_frames=False)
text = (labels / "match_99.json").read_bytes().decode()
d = json.loads(text)
assert text.startswith(seed.rstrip()[:-1].rstrip()), "existing keys must keep their exact text (20.10 stays 20.10)"
assert '"t": 20.10' in text
assert n == 7 and all(v["confirmed"] is False for v in d["visibility_5s"])
assert d["visibility_5s"][1]["player_end"] == "near"             # alone: feet below the app table's net line
assert len(d["table_setups"]) == 1 and d["table_setups"][0]["confirmed"] is False
assert "serves_all" not in d                                      # app serves are never written as labels
bak = labels / "match_99.json.bak"
assert bak.read_bytes().decode() == seed

# ---- saving
L.save_vis(99, [{"t": 5, "player": "box", "player_box": P, "player_tid": 1, "player_end": "near",
                 "opponent": "box", "opponent_box": O, "opponent_tid": 2, "opponent_end": "far"}])
L.save_vis(99, [{"t": 20, "player": "box", "player_box": P, "player_tid": 1, "player_end": "near",
                 "opponent": "nobox", "opponent_end": "far"},
                {"t": 25, "player": "out", "opponent": "out"}])
L.save_vis(99, [{"t": 25, "player": "nobox", "player_end": "near", "opponent": "out"}])          # upsert
d = json.loads((labels / "match_99.json").read_text())
conf = {v["t"]: v for v in d["visibility_5s"] if v["confirmed"]}
assert set(conf) == {5.0, 20.0, 25.0} and conf[25.0]["player"] == "nobox" and conf[20.0]["opponent_box"] is None
assert len(d["visibility_5s"]) == 7                               # one entry per time, never duplicated
assert bak.read_bytes().decode() == seed                          # the .bak is never overwritten
try:
    L.clean_vis({"t": 1, "player": "maybe"}); raise AssertionError("bad state accepted")
except ValueError:
    pass
L.save_setups(99, [{"t0": 0, "t1": 30, "t_still": 15, "corners": [[700, 500], [1200, 500], [1300, 800], [600, 800]],
                    "net": [[950, 480], [950, 820]], "confirmed": True}])
L.save_serves(99, [{"t": 3.1, "server": "player"}, {"t": 20.05, "server": "opponent"}], True)
try:
    L.update_labels(99, lambda d: d.pop("ends")); raise AssertionError("key removal allowed")
except RuntimeError:
    pass
d = json.loads((labels / "match_99.json").read_text())
assert d["ends"] and d["label_meta"]["serves_complete"] is True and len(d["serves_all"]) == 2

# ---- the web API (same functions behind it)
from fastapi.testclient import TestClient   # noqa: E402
c = TestClient(L.make_app())
assert c.get("/api/matches").json()[0]["vis_done"] == 3
pd = c.get("/api/match/99").json()
assert pd["info"]["W"] == 1920 and len(pd["grid"]) == 7 and pd["table_setups_saved"]
assert [x["t"] for x in pd["serve_candidates"]] == [2.5, 19.6], pd["serve_candidates"]   # rally start + app serve merged
assert c.post("/api/save/99/serves", json={"serves": [{"t": 1, "server": "umpire"}]}).status_code == 400
assert c.post("/api/save/99/visibility", json={"entries": [{"t": 10, "player": "x"}]}).status_code == 400
assert c.post("/api/save/99/visibility", json={"entries": [{"t": 10, "player": "out", "opponent": "out"}]}).json()["n"] == 4
assert c.get("/api/match/5").status_code == 404

# ---- scores: only confirmed labels count
m = SM.score_more(run, labels / "match_99.json")
assert m["vis5_frames"] == 4
assert m["vis5_player_in_view"] == 3 and m["vis5_player_recall_all"] == round(1 / 3, 3)   # followed at 5 s only
assert m["vis5_player_recall_near"] == round(1 / 3, 3) and m["vis5_player_recall_far"] is None
assert m["vis5_player_right_person"] == 0.5      # followed at 10 s while labelled "not in view"
assert m["vis5_opp_in_view"] == 2 and m["vis5_opp_recall_all"] == 0.0
assert m["table_time_right"] == 1.0 and m["table_corner_err_pct"] == 0.0
assert m["serves_labelled"] == 2 and m["serves_found"] == 1.0 and m["server_right"] == 0.5
assert m["serves_precision"] == 1.0
print("label app: all checks passed")
