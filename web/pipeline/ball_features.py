"""Ball measurements per stroke: contact, contact height, incoming / outgoing ball, net clearance, landing.

python ball_features.py <run_dir> [--hand right] [--player-height-cm 165]

Reads strokes.json, dense.jsonl, ball_tracks.json, table.json (all optional except strokes/dense; anything missing
gives nulls). Writes <run_dir>/ball_features.json (schema in README.md). Every value comes with a confidence and is
null when it can't be measured. Image-based caveats: speeds are in the picture plane (motion towards/away from the
camera is invisible, so m/s is a lower bound); 'rising/dropping' is the direction in the picture.
"""
import argparse, math, sys
from pathlib import Path

import numpy as np

import cvcommon as cc

WIN = 0.3          # s around the stroke time searched for the contact


def wrist_at(dense, t, hand):
    return dense.wrist(t, hand, 0.05)


def contact_for(stroke_t, dense, balls, hand):
    """Ball point nearest to the racket wrist around the stroke time (prefer a 'hit' event at the player)."""
    k = dense.near(stroke_t, 0.1)
    if k is None:
        return None
    bh = float(dense.box[k, 3] - dense.box[k, 1])
    best = None
    for e in balls.events:
        if abs(e["t"] - stroke_t) <= WIN and e["kind"] in ("hit", "turn"):
            w = wrist_at(dense, e["t"], hand)
            if w is not None:
                d = math.hypot(e["x"] - w[0], e["y"] - w[1]) / bh
                if d < 0.4 and (best is None or d < best[0]):
                    best = (d, e["t"], e["x"], e["y"], "event")
    if best is None:
        for p in balls.between(stroke_t - WIN, stroke_t + WIN):
            w = wrist_at(dense, p[0], hand)
            if w is None:
                continue
            d = math.hypot(p[1] - w[0], p[2] - w[1]) / bh
            if d < 0.45 and (best is None or d < best[0]):
                best = (d, p[0], p[1], p[2], "nearest point")
    if best is None:
        return None
    d, t, x, y, how = best
    before = len(balls.between(t - 0.3, t - 0.01)); after = len(balls.between(t + 0.01, t + 0.3))
    conf = (0.35 + 0.25 * (how == "event") + 0.2 * min(1, before / 3) + 0.2 * min(1, after / 3)) * max(0.3, 1 - d)
    return {"t": round(t, 4), "x": round(x, 1), "y": round(y, 1), "wrist_dist_bh": round(d, 3), "how": how,
            "conf": round(min(1.0, conf), 2), "bh": bh}


def flight(balls, t, before):
    """Ball points on one side of the contact (same flight piece: stop at a gap > 0.1 s)."""
    if before:
        ps = balls.between(t - 0.3, t - 0.005)[::-1]
    else:
        ps = balls.between(t + 0.005, t + 0.3)
    out = []
    for p in ps:
        if out and abs(p[0] - out[-1][0]) > 0.1:
            break
        out.append(p)
    return out[::-1] if before else out


def direction(v):
    """Picture direction in degrees: 0 = right, 90 = up, 180 = left, -90 = down."""
    return round(math.degrees(math.atan2(-v[1], v[0])), 1)


# What is physically possible (Nov 2026 test: contact 11 m above the table, 126 m/s, net clearance 378 cm were shown).
# A value outside these is a tracking error: it is dropped ("not measured") rather than shown.
LIMITS = {"contact_height": ("cm_above_table", -60.0, 200.0), "incoming": ("speed_m_s", 0.0, 35.0),
          "outgoing": ("speed_m_s", 0.0, 35.0), "net_clearance": ("cm", -30.0, 250.0)}


def sanity(rec):
    """Drop impossible measurements from one stroke's record; returns how many were dropped."""
    n = 0
    for key, (field, lo, hi) in LIMITS.items():
        v = rec.get(key)
        if isinstance(v, dict) and v.get(field) is not None and not (lo <= v[field] <= hi):
            rec[key] = None
            rec.setdefault("dropped", []).append(f"{key} {v[field]} outside {lo}..{hi}")
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--hand", default=None)
    ap.add_argument("--player-height-cm", type=float, default=None)
    a = ap.parse_args()
    run = Path(a.run)
    hand = a.hand or (cc.load_json(run / "settings.json", {}) or {}).get("hand", "right")
    strokes = cc.load_json(run / "strokes.json", []) or []
    dense = cc.Dense(run)
    balls = cc.Balls(run)
    table = cc.load_json(run / "table.json")
    out = []
    for s in strokes:
        t = s["t"]
        rec = {"t": t, "contact": None, "contact_height": None, "incoming": None, "outgoing": None,
               "net_clearance": None, "landing": {"opponent_half": "unknown", "bounce": None, "conf": 0.0},
               "scale": None}
        c = contact_for(t, dense, balls, hand)
        if c is None:
            out.append(rec)
            continue
        bh = c.pop("bh")
        rec["contact"] = c
        sh = cc.table_at(table, c["t"])
        ppcm, src, sconf = cc.scale_near(table, balls, c["t"], (c["x"], c["y"]))
        if sh and sh.get("player_hip") and sh.get("homography"):
            # vertical scale at the player's end of the table (where the contact happens)
            ne = sh.get("near_edge")
            if ne:
                mid = np.mean(np.array(ne["line"]), 0)
                ppcm = cc.ppcm_at(sh, mid) or ppcm
        rec["scale"] = None if ppcm is None else {"px_per_cm": round(ppcm, 3), "from": src, "conf": sconf}
        # ---- contact height ----
        k = dense.near(c["t"], 0.06)
        kp = dense.kp[k] if k is not None else None
        top_y = float(dense.box[k, 1]) if k is not None else None
        ank = [kp[j, 1] for j in (cc.LAN, cc.RAN) if kp is not None and kp[j, 2] >= cc.MINC]
        floor_y = float(max(ank)) if ank else None
        h = {"cm_above_table": None, "share_of_height": None, "method": None, "conf": 0.0}
        table_y = None
        if sh and sh.get("near_edge"):
            (x0, y0), (x1, y1) = sh["near_edge"]["line"]
            if abs(y1 - y0) < 0.5 * abs(x1 - x0) + 1e-6:        # edge roughly level in the picture
                table_y = cc.line_y_at(sh["near_edge"]["line"], c["x"])
        if ppcm and table_y is not None:
            h.update(cm_above_table=round((table_y - c["y"]) / ppcm, 1), method="table edge near the player",
                     conf=round(min(c["conf"], sconf + 0.1), 2))
        elif ppcm and floor_y is not None:
            h.update(cm_above_table=round((floor_y - c["y"]) / ppcm - cc.TABLE_H_CM, 1),
                     method="ankles = floor, table 76 cm", conf=round(min(c["conf"], sconf), 2))
        if floor_y is not None and top_y is not None and floor_y - top_y > 20:
            h["share_of_height"] = round((floor_y - c["y"]) / (floor_y - top_y), 2)
            h["conf"] = max(h["conf"], round(0.8 * c["conf"], 2))
            h["method"] = (h["method"] + "; " if h["method"] else "") + "share: ankles to top of head"
        elif ppcm and table_y is not None and top_y is not None and h["cm_above_table"] is not None:
            # legs hidden behind the table: height = head-to-table-top + 76 cm (or the profile height)
            body_cm = a.player_height_cm or ((table_y - top_y) / ppcm + cc.TABLE_H_CM)
            h["share_of_height"] = round((cc.TABLE_H_CM + h["cm_above_table"]) / body_cm, 2)
            h["player_height_cm_est"] = round(body_cm, 0)
        rec["contact_height"] = h
        # ---- incoming / outgoing ----
        for key, before in (("incoming", True), ("outgoing", False)):
            ps = flight(balls, c["t"], before)
            v = cc.fit_velocity(ps)
            if v is None:
                continue
            sp = float(np.linalg.norm(v))
            d = {"dir_deg": direction(v), "speed_px_s": round(sp, 1),
                 "speed_m_s": round(sp / ppcm / 100, 2) if ppcm else None, "n": len(ps),
                 "conf": round(min(1.0, 0.25 + 0.15 * len(ps)) * (0.8 if ppcm else 0.6), 2),
                 "note": "picture-plane speed (lower bound)"}
            if not before:
                d["vertical"] = "rising" if v[1] < -0.15 * sp else ("dropping" if v[1] > 0.15 * sp else "level")
            rec[key] = d
        # ---- net clearance and landing (need the net line) ----
        after = [p for p in balls.between(c["t"] + 0.01, c["t"] + 1.5)]
        net = sh.get("net") if sh else None
        hip = sh.get("player_hip") if sh else None
        if net and hip and after:
            my_side = cc.side_of(net["line"], hip)
            prev = (c["t"], c["x"], c["y"])
            for p in after:
                if cc.side_of(net["line"], (p[1], p[2])) != my_side and cc.side_of(net["line"], prev[1:]) == my_side:
                    w = 0.5
                    xm, ym = prev[1] + w * (p[1] - prev[1]), prev[2] + w * (p[2] - prev[2])
                    sn = cc.ppcm_at(sh, np.mean(np.array(net["line"]), 0)) or ppcm
                    if sn:
                        base_y = cc.line_y_at(net["line"], xm)
                        clear = (base_y - ym) / sn - cc.NET_H_CM
                        side_view = sh.get("view") == "side"
                        rec["net_clearance"] = {"cm": round(clear, 1), "t": round((prev[0] + p[0]) / 2, 4),
                                                "conf": 0.45 if side_view else 0.15,
                                                "note": None if side_view else
                                                "camera looks along the table: height and depth mix in the picture"}
                    break
                prev = (p[0], p[1], p[2])
            bounces = [e for e in balls.events if e["kind"] == "bounce" and c["t"] < e["t"] <= c["t"] + 1.5]
            if bounces:
                b = bounces[0]
                opp = cc.side_of(net["line"], (b["x"], b["y"])) != my_side
                rec["landing"] = {"opponent_half": "yes" if opp else "no",
                                  "bounce": {"t": b["t"], "x": b["x"], "y": b["y"],
                                             "table_cm": cc.to_table_cm(sh, (b["x"], b["y"]))},
                                  "conf": 0.5}
        out.append(rec)
    n_bad = sum(sanity(r) for r in out)
    cc.write_json(run / "ball_features.json", {"version": 1, "hand": hand, "strokes": out}, indent=1)
    if n_bad:
        print(f"{n_bad} measurement(s) outside what is physically possible were left out")
    n = sum(1 for r in out if r["contact"])
    print(f"ball features: contact found for {n}/{len(out)} strokes")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
