"""'Chat about this': a conversation about one finding, with full context (the finding, its rule, sources,
measurements, profile, and frame sheets of two cited strokes)."""
import json
from pathlib import Path

from . import ai, db
from .analyze import _camera_text, _profile_text
from .report import RULES

INSTR = """You are the player's table tennis coach, talking about ONE finding from their match report.
Use the context below: the finding (with its evidence and confidence), the coaching rule it comes from (evidence,
causes, cues, drills, exceptions, sources), the measurements, and frames of two strokes. Explain, suggest how to fix
it and how to train it, and adapt drills to what the player tells you (time, partner, robot, level).
Rules: stay consistent with the evidence; do not invent new findings about the video or raise the confidence; if the
player asks about something the footage could not show, say so and suggest what to film. Never assert spin, ball
speed or rubber type. Paraphrase the sources; quote at most 10 words. Keep answers short and practical (under 200
words unless asked for more), plain language, no headings.

Player profile: {profile}
Camera: {camera}

CONTEXT (JSON):
{context}"""


def context(m, rule):
    run = Path(m["run_dir"])
    rep = json.loads((run / "report.json").read_text(encoding="utf-8"))
    finding = next((i for i in rep.get("top_issues", []) + rep.get("other_findings", []) if i.get("rule") == rule), None)
    if finding is None:            # seen once or twice (below the pattern threshold): built from the stored AI results
        try:
            from .report import aggregate
            few = next((f for f in aggregate(run, m["id"])["seen_few"] if f["rule"] == rule), None)
        except Exception:
            few = None
        if few is None:
            return None, []
        finding = {"rule": rule, "title": few["title"], "status": "seen once or twice, not a pattern yet",
                   "confidence": few["confidence"], "frequency": f"{few['count']} of {few['judged']} strokes",
                   "evidence": " ".join(f"At {e['t']:.2f} s: {e['text']}" for e in few["evidence"]), "times": few["times"]}
    r = RULES.get(rule, {})
    ctx = {"finding": finding, "rule": {"id": rule, "title": r.get("title"), **r.get("fields", {})},
           "sources": rep.get("sources", {}).get(rule, []), "measurements": rep.get("meta", {}).get("measurements"),
           "game_summary": rep.get("summary")}
    sheets = []
    for t in finding.get("times", [])[:2]:
        p = run / "frames" / f"s_{t:.2f}.jpg"
        if p.exists():
            sheets.append((t, p))
    return ctx, sheets


def load(match_id, user_id, rule):
    c = db.one("SELECT * FROM chats WHERE match_id = ? AND user_id = ? AND rule = ?", match_id, user_id, rule)
    return json.loads(c["messages"]) if c else []


def ask(m, user_id, rule, question, complete=None):
    complete = complete or ai.complete
    from .budget import check_chat
    check_chat(user_id)                         # chats count towards the monthly AI limit (refused once reached)
    ctx, sheets = context(m, rule)
    if ctx is None:
        raise ai.AIError("this finding is not in the report")
    from .players import for_match
    prof = for_match(m)                         # the match's player (not necessarily the account holder)
    instr = INSTR.replace("{profile}", _profile_text(prof)) \
        .replace("{camera}", _camera_text(ctx["measurements"].get("camera_view", {}).get("view", "S") if ctx["measurements"] else "S")) \
        .replace("{context}", json.dumps(ctx, ensure_ascii=False))
    history = load(m["id"], user_id, rule)
    # the frames go in a fixed opening message on every turn (calls are stateless; the fixed prefix is cacheable)
    frames = []
    for t, p in sheets:
        frames += [ai.text_part(f"Frames of the stroke at {t:.2f} s (backswing, before contact, contact, finish):"),
                   ai.image_part(p)]
    prior = ([{"role": "user", "content": frames}, {"role": "assistant", "content": "I have the frames."}] if frames else [])
    prior += [{"role": h["role"], "content": h["text"]} for h in history]
    answer = complete(user_id, "chat", instr, [ai.text_part(question[:2000])], history=prior, match_id=m["id"])
    history += [{"role": "user", "text": question[:2000]}, {"role": "assistant", "text": answer}]
    db.run("""INSERT INTO chats (match_id, user_id, rule, messages, updated) VALUES (?, ?, ?, ?, ?)
              ON CONFLICT(match_id, user_id, rule) DO UPDATE SET messages = excluded.messages, updated = excluded.updated""",
           m["id"], user_id, rule, json.dumps(history), db.now())
    return answer
