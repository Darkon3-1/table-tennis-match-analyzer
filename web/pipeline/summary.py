"""Pass 6: match measurements summary (no AI). These are measurements, not verdicts: findings come only after the
AI checks the frames against the rulebook.

python summary.py <run_dir>
Reads strokes.json + classes.json (classes_final.json after the AI check: the strokes it rejected are left out and
its labels are used); writes <run_dir>/measurements.json. Run again after the AI check (app/analyze.py does).
Thresholds are from the benchmark video (side view) and are provisional until checked against gold labels.
"""
import json, sys
from collections import Counter
from pathlib import Path

import numpy as np

TALL_DEG = 10          # ready posture: thigh AND trunk within 10 deg of vertical = standing tall (RPS-01 evidence)
LOCKED_ELBOW = 160     # elbow >= 160 deg = arm (nearly) straight (BHD-03 / BHD-06 evidence)
FREE_ARM_LOW = 0.95    # free hand at hip height or lower at contact (BRR-12 a evidence)


def med(v):
    v = [x for x in v if x is not None]
    return round(float(np.median(v)), 1) if v else None


def camera_view(run):
    """The match's camera view: ONE value for every step. The footage check (quality.py, run before this step, from
    all followed frames) decides it; this copies it. Nov 2026 test: quality.json said "D" and measurements.json "B"
    for match 12 (and D vs F for 13, 14, 16) because each file measured the view on its own sample, with ratios
    right at the 0.6 threshold. Without a quality.json the view is measured here as before."""
    q = None
    try:
        q = json.loads((run / "quality.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    if q and q.get("view") and q["view"] != "unknown":
        return {"view": q["view"], "shoulder_torso_ratio": q.get("shoulder_torso_ratio"), "source": "quality.json",
                "stretches": q.get("view_stretches") or [],
                "note": "estimated from pose (footage check); S side, D diagonal, F facing the camera, B from behind; "
                        "'stretches' = the main view per part of the video (players change ends, so it can switch "
                        "between games)"}
    return _camera_view_dense(run)


def _camera_view_dense(run):
    """Rough camera view of the player from pose: shoulder width relative to torso length.
    Side-on (S): shoulders overlap; front/back (F/B): wide; diagonal (D) in between. F vs B from the nose."""
    ratios, nose = [], []
    with open(run / "dense.jsonl", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i % 10:
                continue
            k = np.array(json.loads(line)["kp"])
            if min(k[5][2], k[6][2], k[11][2], k[12][2]) < 0.4:
                continue
            sw = abs(k[5][0] - k[6][0]); tl = abs((k[5][1] + k[6][1]) / 2 - (k[11][1] + k[12][1]) / 2)
            if tl > 1:
                ratios.append(sw / tl); nose.append(k[0][2])
    if not ratios:
        return {"view": "unknown"}
    r = float(np.median(ratios)); n = float(np.median(nose))
    view = "S" if r < 0.35 else "D" if r < 0.6 else ("F" if n > 0.5 else "B")
    import views                                   # per stretch: matches change ends (front <-> back)
    ts, vs = [], []
    with open(run / "dense.jsonl", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i % 5 == 0:
                d = json.loads(line); ts.append(d["t"]); vs.append(views.frame_view(d["kp"]))
    sts = views.stretches(ts, vs)
    return {"view": view, "shoulder_torso_ratio": round(r, 2), "frames": len(ratios), "stretches": sts,
            "note": "estimated from pose; S side, D diagonal, F facing the camera, B from behind; 'stretches' = the "
                    "main view per part of the video (players change ends, so it can switch between games)"}


def main():
    run = Path(sys.argv[1])
    import cvcommon as cc
    S = cc.kept_strokes(run)                       # without the strokes the AI check rejected
    final = cc.load_json(run / "classes_final.json")
    C = {round(c["t"], 2): c for c in (final or json.load(open(run / "classes.json")))}
    rows = [(s, C.get(round(s["t"], 2), {})) for s in S]
    counts = Counter(f'{c.get("side", "?")} {c.get("family", "?")}' for _, c in rows)
    # the ready position BETWEEN SHOTS: only rally strokes (not the serve stance, the bounce before it or a walk
    # between points) seen from a view that shows knee bend and trunk lean (not from in front: 55% of front-view
    # ready positions read "tall" vs 15-23% from other views, Nov 2026 test). That test's "upright ready position"
    # was the top issue in 8 of 20 reports, mostly from such moments.
    import rally_context
    ctx = rally_context.context(run)
    ok_t = {k for k, i in ctx.items() if rally_context.posture_ok(i)} if ctx else None
    measured = [(s, s["ready"]) for s, _ in rows if s["ready"]["n"] >= 3 and s["ready"]["thigh_deg"] is not None
                and s["ready"]["trunk_deg"] is not None]
    ready_rows = [(s, r) for s, r in measured if ok_t is None or round(s["t"], 2) in ok_t]
    ready = [r for _, r in ready_rows]
    tall = [r for r in ready if r["thigh_deg"] < TALL_DEG and r["trunk_deg"] < TALL_DEG]
    by_view = {}
    for s, r in measured:
        v = by_view.setdefault(s.get("view") or "unknown", {"n": 0, "tall": 0})
        v["n"] += 1; v["tall"] += r["thigh_deg"] < TALL_DEG and r["trunk_deg"] < TALL_DEG
    bh_drive = [s for s, c in rows if c.get("side") == "BH" and c.get("family") == "drive" and not c.get("needs_ai")]
    el_c = [(s["measures"]["contact"] or {}).get("elbow_deg") for s in bh_drive]
    el_f = [(s["measures"]["finish"] or {}).get("elbow_deg") for s in bh_drive]
    fa = [(s["measures"]["contact"] or {}).get("free_wrist_h") for s, _ in rows]
    fa = [x for x in fa if x is not None]
    out = {
        "camera_view": camera_view(run),
        "strokes": len(rows), "by_type": dict(counts.most_common()),
        # strokes the AI looked at (after the check) / the code was unsure about (before it)
        "sent_to_ai": sum(1 for c in final if c.get("by") == "ai") if final else sum(1 for _, c in rows if c.get("needs_ai")),
        "ai_checked": bool(final),
        "ai_rejected": sum(1 for c in final if c.get("is_stroke") is False) if final else None,
        "ready_posture": {"judged": len(ready), "tall": len(tall),
                          "share_tall": round(len(tall) / len(ready), 2) if ready else None,
                          "median_thigh_deg": med([r["thigh_deg"] for r in ready]),
                          "median_trunk_deg": med([r["trunk_deg"] for r in ready]),
                          "rule": "RPS-01", "threshold": f"thigh and trunk < {TALL_DEG} deg from vertical",
                          "examples": [s["t"] for s, r in ready_rows if r in tall][:8],
                          "left_out": len(measured) - len(ready_rows), "by_view": by_view,
                          "note": "rally strokes seen from the side, diagonally or from behind only: serves, the "
                                  "moments before them and front views (which make every stance look tall) are "
                                  "left out"},
        "backhand_drive_arm": {"strokes": len(bh_drive), "median_elbow_contact": med(el_c),
                               "median_elbow_finish": med(el_f),
                               "share_locked_at_contact": round(sum(1 for x in el_c if x and x >= LOCKED_ELBOW) /
                                                                max(1, sum(1 for x in el_c if x)), 2),
                               "rule": "BHD-03 / BHD-06", "threshold": f"elbow >= {LOCKED_ELBOW} deg",
                               "examples": [s["t"] for s in bh_drive if (s["measures"]["contact"] or {}).get("elbow_deg", 0) and
                                            s["measures"]["contact"]["elbow_deg"] >= LOCKED_ELBOW][:8]},
        "free_arm": {"judged": len(fa), "low": sum(1 for x in fa if x >= FREE_ARM_LOW),
                     "share_low": round(sum(1 for x in fa if x >= FREE_ARM_LOW) / len(fa), 2) if fa else None,
                     "rule": "BRR-12", "threshold": f"free hand at hip height or lower (>= {FREE_ARM_LOW})",
                     "note": "on backhands a hand near the left waist is correct; check the frames"},
        "provisional": "thresholds from one benchmark video (side view); not yet checked against gold labels",
    }
    json.dump(out, open(run / "measurements.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("by_type",)}, indent=1)[:1500])


if __name__ == "__main__":
    main()
