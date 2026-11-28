"""Report + chat with a fake model, on the match from test_m2_flow.py / test_analyze.py.

python tests/test_report.py <m2_scratch_dir>
"""
import json, os, sys
from pathlib import Path

scratch = Path(sys.argv[1])
os.environ["TT_DATA"] = str(scratch / "data"); os.environ["TT_SESSION_SECRET"] = "test"
os.environ.update(TT_TESTING="1", TT_ALLOWED_HOSTS="testserver,mypc.tailnet.ts.net", TT_KEY_FILE=str(scratch / "secret.key"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastapi.testclient import TestClient
from app import ai, chat, db, main, report

m = db.one("SELECT * FROM matches WHERE title = 'flow test' ORDER BY id DESC LIMIT 1")
run = Path(m["run_dir"])
assert (run / "ai_results.json").exists(), "run test_analyze.py first"
agg = report.aggregate(run)
print("candidates:", [(c["rule"], c["count"], c["status"]) for c in agg["candidates"]], "| good:", [g["rule"] for g in agg["good_form"]])
assert agg["candidates"], "fake judgements should give at least one candidate"
cand = agg["candidates"][0]
seen = {}


def fake(uid, step, instructions, parts, log=None, history=None, **kw):
    seen[step] = {"instr": instructions, "parts": parts, "history": history}
    if log is not None:
        log.append({"step": step, "usage": {"input_tokens": 5000, "output_tokens": 900}})
    if step == "report":
        return json.dumps({
            "summary": "Test summary.",
            "top_issues": [
                {"rule": cand["rule"], "title": cand["title"], "stroke": "BH push", "frequency": "x", "trend": "n/a",
                 "times": cand["times"][:2] + [999.0], "evidence": "e", "why": "w", "fix": "f", "drills": ["d"],
                 "confidence": "high", "status": "finding", "settle_with": "s"},
                {"rule": "ZZZ-99", "title": "invented", "times": [1.0]}],
            "strengths": [{"rule": g["rule"], "title": g["title"], "evidence": "ok", "times": g["times"][:2]}
                          for g in agg["good_form"]] + [{"rule": "NOPE-G1", "title": "invented", "evidence": "x"}],
            "other_findings": [], "repeated_mistakes": ["r"], "coach_disagreements": [], "tactics": "Not judgeable.",
            "practice_plan": [{"days": "Mon", "focus": "f", "drill": "d", "reps": "3x10", "good_rep": "g"}],
            "film_next": "side view", "limitations": ["feet hidden"]})
    return "Step in with the right foot."


rep = report.run(m["id"], complete=fake)
assert [i["rule"] for i in rep["top_issues"]] == [cand["rule"]], "invented rules must be dropped"
assert 999.0 not in rep["top_issues"][0]["times"], "times only from the evidence"
assert rep["top_issues"][0]["confidence"] == cand["confidence"] or cand["confidence"] == "high", "no confidence inflation"
assert all(s["rule"] != "NOPE-G1" for s in rep["strengths"])
assert "rule" in seen["report"]["parts"][0]["text"] or seen["report"]["parts"][0]["type"] == "input_text"
assert not any(p["type"] == "input_image" for p in seen["report"]["parts"]), "report call is text-only"
print("report: top", [i["rule"] for i in rep["top_issues"]], "| sources:", {k: len(v) for k, v in rep["sources"].items()})

ai.complete = fake
db.run("DELETE FROM chats")   # fresh conversation for this test
c = TestClient(main.app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 50000))
c.post("/login/dev")
r = c.get(f"/matches/{m['id']}/report"); assert r.status_code == 200 and "Game summary" in r.text and "Chat about this" in r.text
r = c.get(f"/matches/{m['id']}/chat", params={"rule": cand["rule"]}); assert r.status_code == 200
assert c.get(f"/matches/{m['id']}/chat", params={"rule": "ZZZ-99"}).status_code == 404
c.post(f"/matches/{m['id']}/chat", data={"rule": cand["rule"], "q": "How do I fix this?"})
c.post(f"/matches/{m['id']}/chat", data={"rule": cand["rule"], "q": "And with a robot?"})
h = seen["chat"]["history"]
assert any(p.get("type") == "input_image" for msg in h for p in (msg["content"] if isinstance(msg["content"], list) else [])), \
    "frames must be sent on every turn"
assert any(msg["role"] == "assistant" and msg["content"] == "Step in with the right foot." for msg in h), "history kept"
assert cand["rule"] in seen["chat"]["instr"], "rule context in the instructions"
r = c.get(f"/matches/{m['id']}/chat", params={"rule": cand["rule"]}); assert r.text.count("Step in with the right foot.") == 2
print("report + chat test passed")
