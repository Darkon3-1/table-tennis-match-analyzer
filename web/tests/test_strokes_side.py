"""Stroke side, serve label and pre-serve / follow-through handling (feature plan 4.1 label half, 4.4, 4.6).

python tests/test_strokes_side.py [<m2_scratch_dir>]

Without an argument: the pure parts (classify_code.swing_cue / serve_guess, analyze._classify_text /
_apply_classify). With the scratch dir of test_m2_flow.py: also the AI step with a fake model on that match (the
request text and how the answers are applied).
"""
import json, os, re, sys
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WEB)); sys.path.insert(0, str(WEB / "pipeline"))
if len(sys.argv) > 1:
    scratch = Path(sys.argv[1])
    os.environ["TT_DATA"] = str(scratch / "data"); os.environ["TT_SESSION_SECRET"] = "test"
    os.environ.update(TT_TESTING="1", TT_ALLOWED_HOSTS="testserver", TT_KEY_FILE=str(scratch / "secret.key"))
import classify_code as cc                     # noqa: E402
from app import analyze                        # noqa: E402


def stroke(pre, post, contact=None, **kw):
    p = {"t": 10.0, "peak_speed": 2.5, "hand_travel": 0.4, "hand_rise": 0.2, "view": "front",
         "hand_fwd": {"backswing": None, "contact": None, "finish": None},
         "hand_side": {"backswing": pre, "contact": contact if contact is not None else post, "pre": pre, "post": post},
         "measures": {"backswing": {}, "contact": {"wrist_h": 0.5}, "finish": {}}}
    p.update(kw)
    return p


# ---- 4.4 side from the swing's direction across the body (numbers from the Nov 2026 checked strokes)
# match 18 665.85: forehand taken back on the racket side, contact read across the body -> was BH, is FH
assert cc.swing_cue(stroke(1.1, -0.8))[0] == "FH"
assert cc.classify(stroke(1.1, -0.8, contact=-0.43))[0] == "FH"
# match 17 186.233 (far end, facing the camera): forehand push, hand out on the racket side throughout
assert cc.classify(stroke(1.8, 1.9))[0:1] == ("FH",) and cc.classify(stroke(1.8, 1.9))[2] != "low"
# match 10 2.2: backhand serve, racket from across the body out to the racket side -> was FH, is BH
assert cc.swing_cue(stroke(0.0, 1.73)) == ("BH", True, cc.swing_cue(stroke(0.0, 1.73))[2])
assert cc.classify(stroke(0.0, 1.73, contact=1.79))[0] == "BH"
# match 22 521.833: forehand crossing the body from 0.67 out
assert cc.swing_cue(stroke(0.67, -0.33))[0] == "FH"
# flat / unclear paths fall back to the older cues (None here)
assert cc.swing_cue(stroke(0.7, 0.6)) is None and cc.swing_cue(stroke(None, 1.0)) is None
assert cc.swing_cue({"hand_side": {"backswing": 1.0, "contact": 0.5}}) is None      # strokes.json from before

# ---- 4.1 serve label: a rally start becomes a low-confidence "serve" that the AI must check
o = {"t": 10.0, "side": "BH", "family": "push", "conf": "medium", "needs_ai": False, "why": "x"}
g = cc.serve_guess(stroke(0.0, 1.7, rally_start=True, pause_s=6.2), o)
assert g["family"] == "serve" and g["conf"] == "low" and g["needs_ai"] and g["stroke_guess"] == "BH push (medium)"
assert "6.2 s pause" in g["why"]
assert cc.serve_guess(stroke(0.0, 1.7, rally_start=False, pause_s=1.1), o) == {"rally_start": False}
assert cc.serve_guess(stroke(0.0, 1.7), o) == {"rally_start": False}                  # old strokes.json: unchanged

# ---- the request text: no "serve" anchor at a rally start; the mirror and the neighbour are spelled out
c = {"t": 10.0, "side": "BH", "family": "serve", "conf": "low", "needs_ai": True, "rally_start": True, "pause_s": 6.2,
     "stroke_guess": "BH push (medium)", "why": "swing pre=0.0 post=1.7 (opens out from across the body); first..."}
txt = analyze._classify_text(c, {"view": "front", "peak_speed": 2.0, "measures": {}}, "right")
assert txt.startswith("t=10.0 code guess: BH push (medium)") and "SERVE or a RECEIVE" in txt, txt
assert "IMAGE LEFT" in txt and "opens out from across the body" in txt, txt
assert "IMAGE RIGHT" in analyze._classify_text(c, {"view": "back"}, "right")
assert "IMAGE RIGHT" in analyze._classify_text(c, {"view": "front"}, "left")
c2 = dict(c, rally_start=False, pause_s=0.63, family="drive", conf="medium")
t2 = analyze._classify_text(c2, {"view": "side"})
assert "0.63 s earlier" in t2 and "IMAGE" not in t2 and "code guess: BH drive (medium)" in t2, t2


# ---- how the answers are applied
def code(**kw):
    d = {"t": 10.0, "side": "FH", "family": "drive", "conf": "medium", "needs_ai": False, "why": ""}
    d.update(kw)
    return d


x = code(); analyze._apply_classify(x, {"is_stroke": True, "what": "follow_through", "side": "FH", "class_conf": "medium"})
assert x["is_stroke"] is False and x["by"] == "ai", x                       # 4.6: a follow-through is not a stroke
x = code(); analyze._apply_classify(x, {"is_stroke": True, "what": "pre_serve", "class_conf": "low"})
assert x["is_stroke"] is False
x = code(family="serve", conf="low", needs_ai=True, rally_start=True)
analyze._apply_classify(x, {"is_stroke": True, "what": "serve", "side": "BH", "family": "serve", "class_conf": "low"})
assert (x["side"], x["family"], x["conf"]) == ("BH", "serve", "medium"), x   # unsure serve at a rally start: kept
x = code()                                                                   # confident code drive, unsure AI serve
analyze._apply_classify(x, {"is_stroke": True, "side": "FH", "family": "serve", "class_conf": "low"})
assert (x["family"], x["conf"]) == ("serve", "low") and x["checked"], x      # kept as serve, not judged as a drive
x = code(family="serve", conf="low", needs_ai=True, rally_start=True)        # a receive
analyze._apply_classify(x, {"is_stroke": True, "what": "stroke", "side": "BH", "family": "push", "class_conf": "medium"})
assert (x["side"], x["family"], x["conf"]) == ("BH", "push", "medium"), x
# side: a clear swing reading is not overturned by a medium AI side (match 17), but is by a high one
x = code(side_cue={"by": "swing", "strong": True})
analyze._apply_classify(x, {"is_stroke": True, "side": "BH", "family": "push", "class_conf": "medium"})
assert x["side"] == "FH" and x["side_disputed"] == "BH" and x["family"] == "push", x
x = code(side_cue={"by": "swing", "strong": True})
analyze._apply_classify(x, {"is_stroke": True, "side": "BH", "family": "push", "class_conf": "high"})
assert x["side"] == "BH" and "side_disputed" not in x
x = code(side_cue={"by": "swing", "strong": False})                          # no clear swing reading: the AI decides
analyze._apply_classify(x, {"is_stroke": True, "side": "BH", "family": "push", "class_conf": "medium"})
assert x["side"] == "BH"
x = code(); analyze._apply_classify(x, {"is_stroke": True, "side": "BH", "family": "push", "class_conf": "zzz"})
assert x["ai_answer"]["class_conf"] == "zzz" and x["side"] == "FH"           # a malformed confidence counts as low
print("side / serve / answer rules: ok")

# ---- the AI step with a fake model on the flow-test match
if len(sys.argv) > 1:
    from app import db
    m = db.one("SELECT * FROM matches WHERE title = 'flow test' ORDER BY id DESC LIMIT 1")
    run = Path(m["run_dir"])
    orig = (run / "classes.json").read_text()
    cl = json.loads(orig)
    rs = sorted(c["t"] for c in cl if c.get("is_stroke", True))[:2]
    for c in cl:                                    # make two rally starts whatever this run's strokes are
        if c["t"] in rs:
            c.update({"family": "serve", "conf": "low", "needs_ai": True, "rally_start": True, "pause_s": 5.0,
                      "stroke_guess": "FH topspin (drive or loop) (medium)"})
    (run / "classes.json").write_text(json.dumps(cl))
    texts = []

    def fake(uid, step, instructions, parts, log=None, **kw):
        ts = [float(x) for p in parts if p["type"] == "input_text" for x in re.findall(r"^t=([\d.]+)", p["text"])]
        if step == "classify":
            assert '"what"' in instructions and "MIRROR" in instructions
            texts.extend(p["text"] for p in parts if p["type"] == "input_text" and p["text"].startswith("t="))
            return json.dumps([{"t": t, "is_stroke": True, "what": "serve" if t == rs[0] else "stroke",
                                "side": "BH", "family": "serve" if t == rs[0] else "push", "class_conf": "low"}
                               for t in ts])
        return json.dumps([{"t": t, "faults": [], "good": [], "not_judgeable": []} for t in ts] + [{"patterns": ""}])
    try:
        analyze.run(m["id"], complete=fake)
        fin = {c["t"]: c for c in json.loads((run / "classes_final.json").read_text())}
        assert (fin[rs[0]]["family"], fin[rs[0]]["conf"]) == ("serve", "medium"), fin[rs[0]]
        assert fin[rs[1]]["family"] == "push" and fin[rs[1]]["conf"] == "low", fin[rs[1]]   # receive, unsure
        st = [x for x in texts if x.startswith(f"t={rs[0]} ")]
        assert st and "SERVE or a RECEIVE" in st[0] and "code guess: FH topspin" in st[0], st
        print("AI step with serve context: ok")
    finally:
        (run / "classes.json").write_text(orig)
print("strokes side test passed")
