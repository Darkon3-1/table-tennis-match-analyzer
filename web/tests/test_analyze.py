"""AI analysis step with a fake model, on the match produced by test_m2_flow.py (same scratch data dir).

python tests/test_analyze.py <m2_scratch_dir>
"""
import json, os, re, sys
from pathlib import Path

scratch = Path(sys.argv[1])
os.environ["TT_DATA"] = str(scratch / "data"); os.environ["TT_SESSION_SECRET"] = "test"
os.environ.update(TT_TESTING="1", TT_ALLOWED_HOSTS="testserver,mypc.tailnet.ts.net", TT_KEY_FILE=str(scratch / "secret.key"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import analyze, db

m = db.one("SELECT * FROM matches WHERE title = 'flow test' ORDER BY id DESC LIMIT 1")
assert m and m["status"] == "measured", "run test_m2_flow.py first"
calls = []


def fake(uid, step, instructions, parts, log=None, **kw):
    ts = [float(x) for p in parts if p["type"] == "input_text" for x in re.findall(r"^t=([\d.]+)", p["text"])]
    imgs = sum(1 for p in parts if p["type"] == "input_image")
    calls.append({"step": step, "strokes": len(ts), "images": imgs, "instr_chars": len(instructions)})
    assert imgs == len(ts), "one frame sheet per stroke"
    if log is not None:
        log.append({"step": step, "usage": {"input_tokens": 1000 * imgs + len(instructions) // 4, "output_tokens": 60 * imgs}})
    if step == "classify":
        return json.dumps([{"t": t, "is_stroke": True, "side": "BH", "family": "push", "class_conf": "medium"} for t in ts])
    assert "Judge sheet" in instructions and "Not judgeable from this view" in instructions or "## " in instructions
    res = [{"t": t, "faults": [{"rule": "BHP-01", "status": "possible", "confidence": "low", "evidence": "test"}],
            "good": [{"rule": "BHP-G2", "evidence": "test"}], "not_judgeable": ["feet"]} for t in ts]
    return json.dumps(res + [{"patterns": "test pattern"}])


tot = analyze.run(m["id"], complete=fake)
run = Path(m["run_dir"])
res = json.loads((run / "ai_results.json").read_text())
print("calls:", [(c["step"], c["strokes"]) for c in calls])
print("judged strokes:", len(res["judged"]), "| classified by AI:", len(res["classified"]), "| view:", res["view"])
print("usage:", tot)
assert all(c["strokes"] <= analyze.BATCH for c in calls)
assert res["judged"] and (run / "classes_final.json").exists() and (run / "ai_usage.json").exists()

# every stroke is checked by the AI (not only the unsure ones); a stroke it rejects is dropped; an unsure AI answer
# leaves a confident code result alone; the player's own corrections are never sent
classes_orig = (run / "classes.json").read_text()
classes = json.loads(classes_orig)
n_strokes = len([c for c in classes if c.get("is_stroke", True)])
assert sum(c["strokes"] for c in calls if c["step"] == "classify") == n_strokes, "all strokes are checked"
ts_all = sorted(c["t"] for c in classes)
reject, unsure = ts_all[0], ts_all[1]
sure_code = next(c for c in classes if c["t"] == unsure)
sure_code.update({"needs_ai": False, "conf": "medium", "side": "FH", "family": "drive"})
(run / "classes.json").write_text(json.dumps(classes))
def fake2(uid, step, instructions, parts, log=None, **kw):
    ts = [float(x) for p in parts if p["type"] == "input_text" for x in re.findall(r"^t=([\d.]+)", p["text"])]
    if step == "classify":
        return json.dumps([{"t": t, "is_stroke": t != reject, "side": "BH", "family": "push",
                            "class_conf": "low" if t == unsure else "medium", "note": "picks up the ball" if t == reject else ""}
                           for t in ts])
    return fake(uid, step, instructions, parts, log, **kw)
analyze.run(m["id"], complete=fake2)
fin = {c["t"]: c for c in json.loads((run / "classes_final.json").read_text())}
assert fin[reject]["is_stroke"] is False and "picks up" in fin[reject]["checked"]["ai"], fin[reject]
assert (fin[unsure]["side"], fin[unsure]["family"]) == ("FH", "drive"), "an unsure AI answer keeps the confident code result"
judged_t = {round(float(j["t"]), 2) for j in json.loads((run / "ai_results.json").read_text())["judged"]}
assert round(reject, 2) not in judged_t, "a rejected stroke is not judged"
# every answered stroke is marked and its answer kept, also an unsure "agree" (it used to leave no trace)
assert fin[unsure]["by"] == "ai" and fin[unsure]["ai_answer"]["class_conf"] == "low", fin[unsure]

# a stroke the reply leaves out is asked again on its own; after that every stroke has an AI mark
asked = []
def fake3(uid, step, instructions, parts, log=None, **kw):
    ts = [float(x) for p in parts if p["type"] == "input_text" for x in re.findall(r"^t=([\d.]+)", p["text"])]
    if step == "classify":
        asked.append(ts)
        keep = ts[1:] if len(ts) > 1 and len(asked) % 2 == 1 else ts      # first ask: drop the batch's first stroke
        return json.dumps([{"t": t, "is_stroke": True, "side": "BH", "family": "push", "class_conf": "medium"} for t in keep])
    return fake(uid, step, instructions, parts, log, **kw)
analyze.run(m["id"], complete=fake3)
fin3 = json.loads((run / "classes_final.json").read_text())
assert any(len(a_) == 1 for a_ in asked), "the left-out stroke was asked again"
assert all(c.get("by") in ("ai", "player") for c in fin3 if c.get("is_stroke", True)), "every stroke has an AI mark"

# a failure half way (AI service error) and Retry: the calls that succeeded are re-used from the cache, not repeated
n_judge = []
def failing(uid, step, instructions, parts, log=None, **kw):
    if step == "judge":
        n_judge.append(1)
        if len(n_judge) == 2:
            from app import ai
            raise ai.AIError("AI request failed (503, subscription_sharing_user_unavailable)")
    return fake(uid, step, instructions, parts, log, **kw)
try:
    analyze.run(m["id"], complete=failing); raise AssertionError("expected the step to fail")
except Exception as e:
    assert "503" in str(e), e
assert any((run / "ai_batches").glob("classify_*.json")), "succeeded calls are kept for the retry"
calls.clear()
analyze.run(m["id"], complete=fake)
assert not any(c["step"] == "classify" for c in calls), "the retry re-uses the classify calls"
assert sum(1 for c in calls if c["step"] == "judge") < len(n_judge) + 50 and not (run / "ai_batches").exists()
use = json.loads((run / "ai_usage.json").read_text())
assert any(c.get("reused") for c in use["calls"]), "re-used calls are counted in the usage"
(run / "classes.json").write_text(classes_orig)          # later tests share this match: put it back as it was
analyze.run(m["id"], complete=fake)
print("AI check of every stroke: ok")
print("analyze test passed")
