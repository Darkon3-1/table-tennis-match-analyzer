"""Score one analysed match (a run folder) for consistency and, where hand labels exist, against the truth.

python eval/score.py <run_dir> [--labels eval/labels/match_<N>.json] [--match N]

Consistency checks need no labels (they find the problems of the 20-video test, Nov 2026: rejected non-strokes in
rallies/serves/statistics, double counts, impossible values, false tips, a report that doesn't say what it covered).
Label checks (eval/labels/*.json, schema in eval/README.md) give recall/precision against what was seen in the video.
Read only: never writes into the run folder.
"""
import argparse, json, sqlite3, sys
from bisect import bisect_left
from pathlib import Path

WEB = Path(__file__).resolve().parents[1]
HOLDOUT = False      # set by tools that chose picks from half of the visibility labels (eval/simpick.py)


def load(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def near(sorted_ts, t, tol):
    """True when some value of sorted_ts is within tol of t."""
    i = bisect_left(sorted_ts, t - tol)
    return i < len(sorted_ts) and sorted_ts[i] <= t + tol


def match_times(truth, found, tol):
    """Greedy one-to-one matching of times; returns the number matched."""
    used, n = set(), 0
    for t in sorted(truth):
        best = None
        for j, f in enumerate(found):
            if j not in used and abs(f - t) <= tol and (best is None or abs(f - t) < abs(found[best] - t)):
                best = j
        if best is not None:
            used.add(best); n += 1
    return n


def jsonl_times(p):
    ts = []
    try:
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    ts.append(json.loads(line)["t"])
                except (ValueError, KeyError):
                    pass
    except OSError:
        pass
    return ts


def score(run, labels=None, mid=None):
    run = Path(run)
    m = {}
    # ---- following
    samples = sorted(set(jsonl_times(run / "detections.jsonl")))
    n = len(samples) or 1
    pl, op = sorted(jsonl_times(run / "player.jsonl")), sorted(jsonl_times(run / "player_opp.jsonl"))
    m["samples"] = len(samples)
    m["cov_player"] = round(len(pl) / n, 3)
    m["cov_opp"] = round(len(op) / n, 3)

    # ---- strokes and the AI check
    strokes = load(run / "strokes.json", []) or []
    final = load(run / "classes_final.json")
    if final is not None and (run / "classes.json").exists()             and (run / "classes_final.json").stat().st_mtime < (run / "classes.json").stat().st_mtime:
        final = None                      # strokes re-run since the AI check (copies replayed without the AI)
    classes = final if final is not None else (load(run / "classes.json", []) or [])
    cls = {round(c["t"], 2): c for c in classes}
    cls_t = sorted(cls)

    def cls_near(t, tol):
        """The stroke class nearest t within tol s: labelled times come from an earlier candidate set."""
        if not cls_t:
            return {}
        i = bisect_left(cls_t, t)
        best = min((k for k in cls_t[max(0, i - 1):i + 1]), key=lambda k: abs(k - t))
        return cls[best] if abs(best - t) <= tol else {}
    rejected = sorted(c["t"] for c in classes if c.get("is_stroke") is False)
    kept = sorted(s["t"] for s in strokes if (cls.get(round(s["t"], 2)) or {}).get("is_stroke") is not False)
    m["strokes"] = len(strokes)
    m["ai_checked"] = final is not None
    m["ai_rejected"] = len(rejected)
    m["no_ai_mark"] = sum(1 for c in classes if "by" not in c) if final is not None else None
    m["kept"] = len(kept)
    m["pairs_under_0_8s"] = sum(1 for a, b in zip(kept, kept[1:]) if b - a < 0.8)
    kc = [cls.get(round(t, 2), {}) for t in kept]
    m["kept_FH"] = sum(1 for c in kc if c.get("side") == "FH")
    m["kept_BH"] = sum(1 for c in kc if c.get("side") == "BH")
    m["kept_labelled_serve"] = sum(1 for c in kc if "serve" in str(c.get("family", "")))

    # rejected strokes still used downstream
    feats = {round(s["t"], 2): s for s in (load(run / "ball_features.json", {}) or {}).get("strokes", [])}
    rej_times = set()
    for t in rejected:
        rej_times.add(round(t, 2))
        c = (feats.get(round(t, 2)) or {}).get("contact")
        if c:
            rej_times.add(round(c["t"], 2))
    rej_sorted = sorted(rej_times)
    rallies = (load(run / "rallies_auto.json", {}) or {}).get("rallies", [])
    hits = [h for r in rallies for h in (r.get("hit_list") or []) if h.get("by") == "player" and h.get("from") == "pose stroke"]
    m["rallies"] = len(rallies)
    m["rally_outcome_known"] = sum(1 for r in rallies if r.get("outcome") not in (None, "unknown"))
    m["rejected_in_rallies"] = sum(1 for h in hits if near(rej_sorted, round(h["t"], 2), 0.011))
    serves = (load(run / "serves.json", {}) or {}).get("serves", [])
    m["serves"] = len(serves)
    m["serves_player_share"] = round(sum(1 for s in serves if s.get("server") == "player") / len(serves), 2) if serves else None
    m["rejected_as_serve"] = sum(1 for s in serves if s.get("server") == "player" and near(rej_sorted, round(s["t"], 2), 0.011))
    meas = load(run / "measurements.json", {}) or {}
    ex = (meas.get("ready_posture") or {}).get("examples") or []
    m["posture_examples_rejected"] = sum(1 for t in ex if near(rejected, t, 0.011))
    m["measured_strokes"] = meas.get("strokes")
    m["measured_includes_rejected"] = bool(final is not None and meas.get("strokes") is not None and meas.get("strokes") > len(kept))

    # impossible values
    bad = 0
    for s in serves:
        h = ((s.get("toss") or {}).get("height_cm"))
        if h is not None and not (3 <= h <= 500):
            bad += 1
    for f in feats.values():
        sp = ((f.get("outgoing") or {}).get("speed_m_s"))
        ch = ((f.get("contact_height") or {}).get("cm_above_table"))
        if sp is not None and sp > 40:
            bad += 1
        if ch is not None and not (-80 <= ch <= 250):
            bad += 1
    m["impossible_values"] = bad

    # ---- table and ball
    table = load(run / "table.json", {}) or {}
    m["table_setups"] = table.get("shots") if isinstance(table.get("shots"), int) else len(table.get("shots") or [])
    bt = load(run / "ball_tracks.json", {}) or {}
    m["ball_found_share"] = round(bt["frames_with_ball"] / bt["frames"], 3) if bt.get("frames") else None
    m["ball_colour"] = bt.get("colour")
    # the ball in flight (held balls and fixed spots don't count) and how much of the video was searched (ball.py
    # rally mode, 20 Nov 2026); older runs don't have these
    m["ball_in_flight_share"] = round(bt["frames_in_flight"] / bt["frames"], 3) if bt.get("frames_in_flight") and bt.get("frames") else None
    m["ball_searched_share"] = round(bt["searched_s"] / bt["video_s"], 3) if bt.get("searched_s") and bt.get("video_s") else None

    # ---- quality tip and report
    q = load(run / "quality.json", {}) or {}
    tips = " ".join(q.get("tips") or [])
    m["tip_in_view"] = "in view only" in tips
    m["tip_aim_own_end"] = "aim the camera at your own end" in tips
    rep = load(run / "report.json")
    if rep:
        cited = sorted({round(t, 2) for k in ("top_issues", "strengths", "other_findings")
                        for it in (rep.get(k) or []) if isinstance(it, dict) for t in (it.get("times") or [])
                        if isinstance(t, (int, float))})
        m["report_cited"] = len(cited)
        m["report_cited_rejected"] = sum(1 for t in cited if near(rejected, t, 0.011))
        m["report_cited_unknown"] = sum(1 for t in cited if not near(sorted(s["t"] for s in strokes), t, 0.011))
        txt = json.dumps(rep, ensure_ascii=False)
        m["report_states_coverage"] = bool(rep.get("coverage")) or "analysed" in txt.lower() and " of " in txt
        m["report_repeats_in_view"] = "in view" in txt and "%" in txt
    else:
        m["report_cited"] = None

    # ---- steps that failed or were skipped (from the app database)
    if mid is not None:
        try:
            c = sqlite3.connect(f"file:{WEB / 'data' / 'app.db'}?mode=ro", uri=True)
            m["steps_skipped"] = [r[0] for r in c.execute(
                "SELECT step FROM jobs WHERE match_id = ? AND status IN ('skipped', 'failed')", (mid,))]
        except sqlite3.Error:
            m["steps_skipped"] = None

    # ---- against hand labels
    if labels:
        L = load(labels, {}) or {}
        # visibility every 20 s, labelled by looking at the frames (visibility_claude) and/or the owner's labelling page
        # (visibility_5s, confirmed entries only): coverage of VISIBLE time and the share of followed frames that are
        # really the player (the plan's targets: >= 85% and >= 97%)
        vis = list(L.get("visibility_claude") or [])
        if HOLDOUT:                 # only the moments eval/simpick.py did not use to choose the picks
            vis = [v for i, v in enumerate(vis) if i % 2 == 1]
        vis += [v for v in (L.get("visibility_5s") or []) if v.get("confirmed")]
        if vis:
            fol = {}
            for line in open(run / "player.jsonl", encoding="utf-8") if (run / "player.jsonl").exists() else []:
                try:
                    o = json.loads(line); fol[round(o["t"], 2)] = o["box"]
                except (ValueError, KeyError):
                    pass
            def iou(a_, b_):
                x0, y0, x1, y1 = max(a_[0], b_[0]), max(a_[1], b_[1]), min(a_[2], b_[2]), min(a_[3], b_[3])
                i = max(0, x1 - x0) * max(0, y1 - y0)
                return i / max(1e-9, (a_[2] - a_[0]) * (a_[3] - a_[1]) + (b_[2] - b_[0]) * (b_[3] - b_[1]) - i)
            def near_box(t):
                for d in (0.0, 0.25, -0.25):
                    b_ = fol.get(round(t + d, 2))
                    if b_ is not None:
                        return b_
                return None
            res = {"all": [0, 0], "near": [0, 0], "far": [0, 0]}
            prec = [0, 0]
            person = [0, 0]
            for v in vis:
                if v.get("player") == "unsure":
                    continue
                fb = near_box(v["t"])
                if v.get("player") in ("box", "nobox"):
                    ok = fb is not None and v.get("player_box") and iou(fb, v["player_box"]) >= 0.5
                    for k in ("all", v.get("end")):
                        if k in res:
                            res[k][0] += bool(ok); res[k][1] += 1
                if fb is not None:
                    prec[1] += 1
                    prec[0] += bool(v.get("player") == "box" and v.get("player_box") and iou(fb, v["player_box"]) >= 0.5)
                    # "right person" (the plan's >= 97%): a followed box that is the player even when cut off (only the
                    # upper body above the table: IoU 0.35-0.4 with the full box) counts as right; a "nobox" moment
                    # (player seen, no detection box to compare) can't be checked and is left out, unless the box is
                    # clearly the opponent's
                    pb, ob = v.get("player_box"), v.get("opp_box")
                    if v.get("player") == "box" and pb:
                        inter = max(0, min(fb[2], pb[2]) - max(fb[0], pb[0])) * max(0, min(fb[3], pb[3]) - max(fb[1], pb[1]))
                        right = iou(fb, pb) >= 0.5 or inter >= 0.7 * (fb[2] - fb[0]) * (fb[3] - fb[1])
                        person[0] += right; person[1] += 1
                    elif v.get("player") == "nobox" and not (ob and iou(fb, ob) >= 0.5):
                        pass
                    else:
                        person[1] += 1
            m["lab_vis_cov"] = round(res["all"][0] / res["all"][1], 3) if res["all"][1] else None
            m["lab_vis_cov_near"] = round(res["near"][0] / res["near"][1], 3) if res["near"][1] else None
            m["lab_vis_cov_far"] = round(res["far"][0] / res["far"][1], 3) if res["far"][1] else None
            m["lab_vis_precision"] = round(prec[0] / prec[1], 3) if prec[1] else None
            m["lab_vis_prec_k"], m["lab_vis_prec_n"] = prec          # for pooling across matches
            m["lab_right_person"] = round(person[0] / person[1], 3) if person[1] else None
            m["lab_right_person_k"], m["lab_right_person_n"] = person
            m["lab_vis_n"] = res["all"][1]
        found, real_n, match_n, kept_in = 0, 0, 0, 0
        for w in L.get("stroke_windows", []):
            inside = [t for t in kept if w["t0"] <= t <= w["t1"]]
            kept_in += len(inside)
            rt = w.get("real_times")
            rc = w.get("real_count")
            if rt:
                real_n += len(rt)
                k = match_times(rt, inside, 0.35)
                match_n += k
            elif rc is not None:
                r = sum(rc) / 2 if isinstance(rc, list) else rc
                real_n += r
                match_n += min(len(inside), r)
        m["lab_stroke_recall"] = round(match_n / real_n, 2) if real_n else None
        # the plan's measure: recall of real strokes made while the player was FOLLOWED (stroke finding, not following)
        fol_t = sorted(jsonl_times(run / "player.jsonl"))
        fr_n = fr_k = 0
        for w in L.get("stroke_windows", []):
            rt = w.get("real_times")
            if not rt:
                continue
            inside = [t for t in kept if w["t0"] - 0.5 <= t <= w["t1"] + 0.5]
            ft = [t for t in rt if near(fol_t, t, 0.5)]
            fr_n += len(ft); fr_k += match_times(ft, inside, 0.35)
        m["lab_stroke_recall_followed"] = round(fr_k / fr_n, 2) if fr_n else None
        m["lab_stroke_followed_n"] = fr_n
        m["lab_stroke_precision"] = round(match_n / kept_in, 2) if kept_in else None
        vis = [v["t"] for v in L.get("visibility", []) if v.get("player_visible")]
        m["lab_followed_of_visible"] = round(sum(1 for t in vis if near(pl, t, 0.13)) / len(vis), 2) if vis else None
        ns = [x["t"] for x in L.get("not_strokes", [])]
        m["lab_non_strokes_still_kept"] = sum(1 for t in ns if near(kept, t, 0.06))
        m["lab_non_strokes"] = len(ns)
        st = L.get("side_truth", [])
        ok = [x for x in st if cls_near(x["t"], 0.2).get("side") == x["side"]]
        m["lab_side_right"] = f"{len(ok)}/{len(st)}" if st else None
        sv = [x for x in L.get("serve_truth", []) if x.get("is_serve")]
        sr = [x for x in sv if "serve" in str(cls_near(x["t"], 0.35).get("family", ""))]
        m["lab_serves_labelled"] = f"{len(sr)}/{len(sv)}" if sv else None
        ls = L.get("serves", [])
        right = 0
        for x in ls:
            s = min(serves, key=lambda s: abs(s["t"] - x["t"])) if serves else None
            if s and abs(s["t"] - x["t"]) <= 1.0 and s.get("server") == x["server"]:
                right += 1
        m["lab_server_right"] = f"{right}/{len(ls)}" if ls else None
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--labels"); ap.add_argument("--match", type=int)
    a = ap.parse_args()
    print(json.dumps(score(a.run, a.labels, a.match), indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
