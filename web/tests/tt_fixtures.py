"""Synthetic analysed matches for the training / compare / coach-drill tests (no video, no pipeline run): the files a
finished analysis leaves in run/ (strokes.json, classes.json, classes_final.json, ai_results.json, measurements.json,
report.json), written from a short list of stroke specs. Used with a scratch TT_DATA only."""
import base64, json
from pathlib import Path

import itsdangerous
from fastapi.testclient import TestClient

from app import config, db, main


def client_as(uid):
    """A test client whose (signed) session belongs to user uid, as SessionMiddleware would issue it."""
    c = TestClient(main.app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 50100 + uid))
    data = base64.b64encode(json.dumps({"uid": uid}).encode())
    c.cookies.set("tt_session", itsdangerous.TimestampSigner("test").sign(data).decode())
    return c


def user(email, role="player", name=None):
    db.run("INSERT OR IGNORE INTO users (email, name, role, created) VALUES (?, ?, ?, ?)", email, name, role, db.now())
    return db.one("SELECT * FROM users WHERE email = ?", email)["id"]


def stroke(t, side="FH", family="topspin (drive or loop)", elbow=120.0, knee=20.0, rise=0.3, finish=0.2, faults=(), good=(),
           judged=True, jtype=None):
    return dict(t=t, side=side, family=family, elbow=elbow, knee=knee, rise=rise, finish=finish, faults=list(faults),
                good=list(good), judged=judged, jtype=jtype)


def W(p, x):
    Path(p).write_text(json.dumps(x, indent=1), encoding="utf-8")


def make_match(uid, title, created, strokes, kind="match", drill=None, player_id=None, top=(), meas=None, status="reported",
               fundamentals=()):
    """A finished match. strokes: stroke() specs. top: [(rule, title)] for the report's top issues.
    fundamentals: [(t, rule or None)] strokes judged in the fundamentals pass, with their fault."""
    mid = db.run("""INSERT INTO matches (user_id, title, video_path, run_dir, status, created, player_id, kind, drill,
                    player_tracks) VALUES (?, ?, '', '', ?, ?, ?, ?, ?, '[1]')""",
                 uid, title, status, created, player_id, kind, drill)
    run = config.DATA / "matches" / str(mid) / "run"
    run.mkdir(parents=True, exist_ok=True)
    db.run("UPDATE matches SET run_dir = ?, video_path = ? WHERE id = ?", str(run), str(run.parent / "v.mp4"), mid)
    S, C, J = [], [], []
    for s in strokes:
        S.append({"t": s["t"], "peak_speed": 3.0, "hand_travel": 0.4, "hand_rise": s["rise"],
                  "hand_fwd": {"backswing": -0.2, "contact": 0.0, "finish": 0.1},
                  "measures": {"backswing": None,
                               "contact": {"thigh_deg": s["knee"], "trunk_deg": 8.0, "elbow_deg": s["elbow"], "wrist_h": 0.5,
                                           "free_wrist_h": 0.6},
                               "finish": {"thigh_deg": 10.0, "trunk_deg": 8.0, "elbow_deg": 140.0, "wrist_h": s["finish"],
                                          "free_wrist_h": 0.6} if s["finish"] is not None else None},
                  "ready": {"thigh_deg": 12.0, "trunk_deg": 8.0, "n": 3}})
        C.append({"t": s["t"], "side": s["side"], "family": s["family"], "conf": "medium", "needs_ai": False, "why": "test"})
        if s["judged"]:
            J.append({"t": s["t"], "type": s["jtype"] or f"{s['side']} {s['family']}", "not_judgeable": [],
                      "faults": [{"rule": r, "status": st, "confidence": "medium", "evidence": f"{r} seen"} for r, st in
                                 ((f if isinstance(f, tuple) else (f, "fault")) for f in s["faults"])],
                      "good": [{"rule": g, "evidence": "good"} for g in s["good"]]})
    for t, rule in fundamentals:          # rule None: judged in the fundamentals pass without a fault
        J.append({"t": t, "type": "fundamentals", "faults": [{"rule": rule, "status": "fault", "confidence": "medium",
                                                               "evidence": "tall"}] if rule else [], "good": [], "not_judgeable": []})
    W(run / "strokes.json", S)
    W(run / "classes.json", C)
    W(run / "classes_final.json", [dict(c, is_stroke=True) for c in C])
    W(run / "ai_results.json", {"view": "S", "classified": [], "judged": J, "patterns": {}})
    m = meas or {}
    W(run / "measurements.json", {
        "camera_view": {"view": "S"}, "strokes": len(S),
        "ready_posture": {"judged": m.get("ready_n", 12), "share_tall": m.get("tall", 0.5)},
        "backhand_drive_arm": {"strokes": m.get("bh_n", 1), "median_elbow_contact": 170.0, "share_locked_at_contact": m.get("bh", 1.0)},
        "free_arm": {"judged": m.get("free_n", 12), "share_low": m.get("free", 0.3)}})
    from app.report import RULES
    W(run / "report.json", {
        "summary": f"Summary of {title}.", "tactics": "Attack the backhand.",
        "top_issues": [{"rule": r, "title": tt, "stroke": "", "frequency": "often", "status": "finding", "confidence": "medium",
                        "times": [s["t"] for s in strokes if r in [f if isinstance(f, str) else f[0] for f in s["faults"]]][:3],
                        "evidence": "seen", "why": "why", "fix": "fix", "drills": ["drill one"]} for r, tt in top],
        "other_findings": [], "strengths": [], "practice_plan": [{"days": "Mon, Thu", "focus": "f", "drill": "report drill",
                                                                  "reps": "10", "good_rep": "x"}],
        "film_next": "", "limitations": [], "sources": {}, "focus_check": [],
        "meta": {"view": "S", "judged": {"FH topspin": len(S)}, "measurements": {}, "rulebook": "v1.0"}})
    assert all(r in RULES for r, _ in top), "test rules must exist in the rulebook"
    return db.one("SELECT * FROM matches WHERE id = ?", mid)
