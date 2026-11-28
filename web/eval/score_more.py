"""Scores against the hand labels made with eval/label_app.py (new label keys; score.py is left as it is).

python eval/score_more.py <run_dir> --labels eval/labels/match_<N>.json      one match, all numbers
python eval/score_more.py --tag NAME [--matches 3-22] [--live]               a summary per match + medians

Only entries with "confirmed": true are scored: the label page also stores the app's own suggestions (unconfirmed),
and scoring the app against them would only measure the app against itself.

Measures (None when the match has no such labels yet):
- visibility_5s: of the labelled frames where the player (opponent) is in view, the share the run follows
  (a player.jsonl / player_opp.jsonl row within 0.13 s), overall and split by near / far end; and of the followed
  frames with a labelled box, the share whose followed box is that box (IoU >= 0.5): "right person".
  "det_box_share": of the in-view frames, how often the detector had a box on the person at all (the ceiling for
  any following fix that does not add boxes).
- table_setups: per confirmed set-up, over its time, the share covered by a table.json shot whose polygon has
  IoU >= 0.75 with the labelled table ("table_time_right"), the time-weighted mean IoU, and the median corner
  error (best corner order) as % of the labelled table's diagonal; plus the true set-up count vs the app's.
- serves: every labelled serve (the reviewers' "serves" plus confirmed "serves_all", one per 1 s): the app's
  nearest serve within 1 s and whether its server is right. When label_meta.serves_complete, also the app's serve
  precision (its serves within 1 s of a real one).
"""
import argparse, json, statistics, sys
from bisect import bisect_left
from pathlib import Path

import numpy as np

WEB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEB / "eval"))
from score import load  # noqa: E402

TOL_T = 0.13          # same tolerance as score.py lab_followed_of_visible (the 4 fps sample grid)
SERVE_TOL = 1.0       # same as score.py lab_server_right


def _rows(p):
    out = []
    try:
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    out.append((r["t"], r.get("box")))
                except (ValueError, KeyError):
                    pass
    except OSError:
        pass
    out.sort(key=lambda r: r[0])
    return out


def _at(rows, ts, t):
    i = bisect_left(ts, t - TOL_T)
    best = None
    while i < len(ts) and ts[i] <= t + TOL_T:
        if best is None or abs(ts[i] - t) < abs(ts[best] - t):
            best = i
        i += 1
    return rows[best] if best is not None else None


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def _share(a, b):
    return round(a / b, 3) if b else None


def score_visibility(run, L):
    vis = [v for v in L.get("visibility_5s") or [] if v.get("confirmed")]
    m = {"vis5_frames": len(vis)}
    if not vis:
        return m
    for role, fn in (("player", "player.jsonl"), ("opp", "player_opp.jsonl")):
        key = "player" if role == "player" else "opponent"
        rows = _rows(run / fn)
        ts = [r[0] for r in rows]
        inview = [v for v in vis if v.get(key) in ("box", "nobox")]
        m[f"vis5_{role}_in_view"] = len(inview)
        m[f"vis5_{role}_det_box_share"] = _share(sum(1 for v in inview if v[key] == "box"), len(inview))
        for end in ("all", "near", "far"):
            sel = [v for v in inview if end == "all" or v.get(f"{key}_end") == end]
            fol = [v for v in sel if _at(rows, ts, v["t"])]
            m[f"vis5_{role}_recall_{end}"] = _share(len(fol), len(sel))
            if end == "all":
                m[f"vis5_{role}_n_near"] = sum(1 for v in inview if v.get(f"{key}_end") == "near")
                m[f"vis5_{role}_n_far"] = sum(1 for v in inview if v.get(f"{key}_end") == "far")
        # right person: followed frames, judged where the label says which box it is (or that it is not there)
        judged, right = 0, 0
        for v in vis:
            r = _at(rows, ts, v["t"])
            if not r or not r[1]:
                continue
            if v.get(key) == "box" and v.get(f"{key}_box"):
                judged += 1
                right += iou(r[1], v[f"{key}_box"]) >= 0.5
            elif v.get(key) == "out":
                judged += 1                          # following someone while the person is not in view: wrong
        m[f"vis5_{role}_right_person"] = _share(right, judged)
        m[f"vis5_{role}_followed_judged"] = judged
    return m


def _poly_iou(a, b):
    import cv2
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    ha, hb = cv2.convexHull(a), cv2.convexHull(b)
    inter, _ = cv2.intersectConvexConvex(ha, hb)
    ua = cv2.contourArea(ha) + cv2.contourArea(hb) - inter
    return float(inter / ua) if ua > 0 else 0.0


def _corner_err(lab, app):
    """Mean corner distance with the best matching corner order (4 rotations x 2 directions)."""
    lab, app = np.asarray(lab, float), np.asarray(app, float)
    best = None
    for q in (app, app[::-1]):
        for k in range(4):
            e = float(np.linalg.norm(np.roll(q, k, axis=0) - lab, axis=1).mean())
            best = e if best is None else min(best, e)
    return best


def score_table(run, L):
    sets = [s for s in L.get("table_setups") or [] if s.get("confirmed")]
    m = {"table_setups_labelled": len(sets)}
    if not sets:
        return m
    shots = [s for s in (load(run / "table.json", {}) or {}).get("shots") or [] if s.get("polygon")]
    m["table_setups_true"] = len(sets) if all(s.get("confirmed") for s in L.get("table_setups") or []) else None
    m["table_setups_app"] = len((load(run / "table.json", {}) or {}).get("shots") or [])
    tot = right = iou_w = 0.0
    errs = []
    for s in sets:
        if not s.get("table_visible", True) or not s.get("corners"):
            continue
        lab = s["corners"]
        diag = max(np.linalg.norm(np.subtract(lab[0], lab[2])), np.linalg.norm(np.subtract(lab[1], lab[3])))
        dur = max(0.0, s["t1"] - s["t0"])
        tot += dur
        for sh in shots:
            ov = min(sh["t1"], s["t1"]) - max(sh["t0"], s["t0"])
            if ov <= 0:
                continue
            v = _poly_iou(lab, sh["polygon"])
            iou_w += v * ov
            right += ov if v >= 0.75 else 0
            if len(sh["polygon"]) == 4:
                errs.append((100 * _corner_err(lab, sh["polygon"]) / diag, ov))
    m["table_time_right"] = _share(right, tot)
    m["table_iou_mean"] = round(iou_w / tot, 3) if tot else None
    if errs:                                         # time-weighted median
        errs.sort()
        half, acc = sum(w for _, w in errs) / 2, 0.0
        for e, w in errs:
            acc += w
            if acc >= half:
                m["table_corner_err_pct"] = round(e, 1)
                break
    return m


def score_serves(run, L):
    lab = [dict(x, src="serves_all") for x in L.get("serves_all") or [] if x.get("confirmed")]
    for x in L.get("serves") or []:                  # the reviewers' serves, unless the owner labelled the same one
        if not any(abs(x["t"] - y["t"]) <= SERVE_TOL for y in lab):
            lab.append(dict(x, src="serves"))
    m = {"serves_labelled": len(lab)}
    if not lab:
        return m
    app = (load(run / "serves.json", {}) or {}).get("serves", [])
    found = right = 0
    for x in lab:
        s = min(app, key=lambda s: abs(s["t"] - x["t"])) if app else None
        if s and abs(s["t"] - x["t"]) <= SERVE_TOL:
            found += 1
            right += s.get("server") == x["server"]
    m["serves_found"] = _share(found, len(lab))
    m["server_right"] = _share(right, len(lab))
    m["server_right_of_found"] = _share(right, found)
    if (L.get("label_meta") or {}).get("serves_complete"):
        real = sorted(x["t"] for x in lab)
        ok = sum(1 for s in app if any(abs(s["t"] - t) <= SERVE_TOL for t in real))
        m["serves_precision"] = _share(ok, len(app))
        m["serves_complete"] = True
    return m


def score_more(run, labels):
    run = Path(run)
    L = load(labels, {}) or {}
    m = {}
    m.update(score_visibility(run, L))
    m.update(score_table(run, L))
    m.update(score_serves(run, L))
    return m


SUMMARY = ["vis5_frames", "vis5_player_recall_all", "vis5_player_recall_near", "vis5_player_recall_far",
           "vis5_player_right_person", "vis5_opp_recall_all", "vis5_opp_recall_near", "vis5_opp_recall_far",
           "vis5_opp_right_person", "table_time_right", "table_corner_err_pct", "serves_labelled", "server_right"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?"); ap.add_argument("--labels")
    ap.add_argument("--tag"); ap.add_argument("--matches", default="3-22"); ap.add_argument("--live", action="store_true")
    a = ap.parse_args()
    if a.run:
        print(json.dumps(score_more(a.run, a.labels), indent=1))
        return
    from replay import matches
    if not a.tag and not a.live:
        ap.error("give a run folder, --tag NAME or --live")
    out = {}
    for mid in matches(a.matches):
        run = WEB / "data" / ("matches" if a.live else f"eval_runs/{a.tag}") / str(mid) / "run"
        out[mid] = score_more(run, WEB / "eval" / "labels" / f"match_{mid}.json")
    short = {k: k.replace("vis5_", "").replace("recall_", "r_") for k in SUMMARY}
    print("match " + " ".join(f"{short[k]:>14}" for k in SUMMARY))
    for mid, m in out.items():
        print(f"{mid:>5} " + " ".join(f"{str(m.get(k)):>14}" for k in SUMMARY))
    med = {}
    for k in SUMMARY:
        vals = [m[k] for m in out.values() if isinstance(m.get(k), (int, float))]
        med[k] = round(statistics.median(vals), 3) if vals else None
    print("  med " + " ".join(f"{str(med[k]):>14}" for k in SUMMARY))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
