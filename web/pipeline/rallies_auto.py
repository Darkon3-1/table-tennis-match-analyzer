"""Rallies (points): both players' confirmed strokes grouped into points, each with its server, hits, last hitter and
a likely outcome.

python rallies_auto.py <run_dir> [--hand right]

Points come from points.py: the player's AI-confirmed strokes plus the opponent's strokes (strokes_opp.json, when an
opponent was followed), split at pauses (2.3 s for one player twice, 1.9 s from one player to the other). Each point
gets its server from the order of the first hits, how the first stroke looks (serve or receive) and the 2-2 service
alternation (points.py). The end of a rally is the last hit plus the ball's flight after it (ball_tracks.json); the
outcome is a guess with a confidence and a one-line reason, e.g. "ball into the net after your hit", "unknown"
whenever the end isn't seen well enough. Writes <run_dir>/rallies_auto.json (README.md).

Nov 2026 test (20 videos): the old rallies were "ball activity without a 1.5 s gap" - static spots and other tables'
balls merged points, a lost ball split them (median rally 1.7 s), and the opponent's own strokes were never used.
Ball-only rallies (the old method) remain only for a run without any strokes (nobody followed).
"""
import argparse, math, sys
from pathlib import Path

import numpy as np

import cvcommon as cc
import points


def outcome(r, hits, balls, table, dense):
    """(result from the player's point of view, confidence, reason)."""
    if not hits:
        return "unknown", 0.0, "no hit seen"
    last = hits[-1]
    sh = cc.table_at(table, last["t"])
    net = sh.get("net") if sh else None
    hip = sh.get("player_hip") if sh else None
    after = balls.between(last["t"] + 0.02, r["t1"] + 0.01)
    you = last["by"] == "player"
    who = "your" if you else "the opponent's"
    if not net or not hip:
        return "unknown", 0.0, "net or table not seen well enough to judge the end of the rally"
    my_side = cc.side_of(net["line"], hip)
    hitter_side = my_side if you else -my_side
    bounces = [e for e in balls.events if e["kind"] == "bounce" and last["t"] < e["t"] <= r["t1"] + 0.05]
    if not after:
        return "unknown", 0.1, f"ball lost right after {who} hit"
    if any(cc.side_of(net["line"], (b["x"], b["y"])) == -hitter_side for b in bounces):
        res = "won" if you else "lost"
        return res, 0.45, f"{who} ball bounced on the other half and was not returned"
    end = after[-1]
    P = np.array(sh["polygon"]); span = float(np.ptp(P[:, 1]) + np.ptp(P[:, 0])) / 2
    (x0, y0), (x1, y1) = net["line"]
    nd = abs((x1 - x0) * (y0 - end[2]) - (x0 - end[1]) * (y1 - y0)) / (math.hypot(x1 - x0, y1 - y0) + 1e-9)
    if nd < 0.12 * span and cc.side_of(net["line"], (end[1], end[2])) == hitter_side:
        return ("lost" if you else "won"), 0.4, f"ball into the net after {who} hit"
    if not cc.in_poly(sh["polygon"], (end[1], end[2]), margin=0.05 * span) and not bounces:
        return ("lost" if you else "won"), 0.3, f"{who} ball went off the table without bouncing on the other half"
    return "unknown", 0.1, f"end of the rally after {who} hit not seen clearly"


def ball_rallies(run, gap, balls, dense, table):
    """The old ball-only rallies, for a run without any strokes: ball activity without a gap longer than gap s."""
    rallies, cur = [], None
    for p in balls.pts:
        if cur and p[0] - cur["t1"] <= gap:
            cur["t1"] = p[0]
        else:
            if cur:
                rallies.append(cur)
            cur = {"t0": p[0], "t1": p[0]}
    if cur:
        rallies.append(cur)
    out = []
    for r in rallies:
        npts = len(balls.between(r["t0"], r["t1"]))
        if npts < 10:
            continue                     # a few stray detections, not play
        out.append({"t0": round(r["t0"], 3), "t1": round(r["t1"], 3), "hits": 0, "hit_list": [], "ball_points": npts,
                    "last_hitter": None, "outcome": "unknown", "conf": 0.0, "reason": "no hit seen", "source": "ball",
                    "server": None})
    return out


def rally_end(last_t, next_t0, balls):
    """The end of a rally: the ball's flight after the last hit (at most END_S, never into the next point), else the
    last hit itself."""
    ps = balls.between(last_t + 0.02, min(last_t + END_S, next_t0 - 0.3))
    return max(last_t, ps[-1][0]) if ps else last_t


END_S = 1.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--gap", type=float, default=1.5, help="ball-only fallback: gap (s)")
    ap.add_argument("--hand", default=None)
    a = ap.parse_args()
    run = Path(a.run)
    hand = a.hand or (cc.load_json(run / "settings.json", {}) or {}).get("hand", "right")
    dense = cc.Dense(run)
    balls = cc.Balls(run)
    table = cc.load_json(run / "table.json")
    res = points.build(run, hand)
    pts = res["points"]
    out = []
    for i, p in enumerate(pts):
        nxt = pts[i + 1]["t0"] if i + 1 < len(pts) else float("inf")
        t0 = min(p["serve_t"], p["t0"])
        t1 = rally_end(p["t1"], nxt, balls)
        r = {"t0": t0, "t1": t1}
        hl = p["hit_list"]
        res_, conf, why = outcome(r, hl, balls, table, dense)
        out.append({"t0": round(t0, 3), "t1": round(t1, 3), "hits": len(hl),
                    "hit_list": [{"t": round(h["t"], 3), "by": h["by"], "from": h["from"]} for h in hl],
                    "ball_points": len(balls.between(t0, t1)), "last_hitter": hl[-1]["by"],
                    "outcome": res_, "conf": round(conf, 2), "reason": why, "source": "hits",
                    "server": p["server"], "server_p": p["p_player"], "serve_t": round(p["serve_t"], 3),
                    "serve_t_estimated": p["serve_t_estimated"], "server_why": p["why"],
                    "receive": p["receive"]})
    source = "hits"
    if not pts and balls.pts:
        out, source = ball_rallies(run, a.gap, balls, dense, table), "ball"
    cc.write_json(run / "rallies_auto.json", {"version": 2, "gap_s": [points.GAP_SAME_S, points.GAP_CROSS_S],
                                              "rallies": out, "implausible": 0, "source": source,
                                              "opp_followed": res["opp_followed"]}, indent=1)
    n_pl = sum(r.get("server") == "player" for r in out)
    n_op = sum(r.get("server") == "opponent" for r in out)
    print(f"rallies: {len(out)} ({sum(r['outcome'] != 'unknown' for r in out)} with a likely outcome)"
          + (f"; served by you {n_pl}, by the opponent {n_op}, unsure {len(out) - n_pl - n_op}" if source == "hits"
             else " (ball only)"))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
