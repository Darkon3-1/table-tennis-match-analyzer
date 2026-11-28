"""Serves: one per point (rallies_auto.json), with the server, the toss (height in cm, 16 cm rule) and the receive.

python serves.py <run_dir> [--hand right] [--player-height-cm N]

Reads rallies_auto.json (run rallies_auto.py first; version 2 = points with servers from points.py; an older file is
rebuilt with points.build), ball_tracks.json, dense.jsonl / dense_opp.jsonl, table.json. Writes <run_dir>/serves.json
(schema in README.md).

Server (points.py): who hit first when both players were followed, how the first stroke looks (serve or receive), and
the 2-2 service alternation. Nov 2026 test: the old "first hit the app saw = the server" gave the player 75% of all
serves (true: about half) and was right on 44% of 163 reviewed serves. `server` is null when the evidence is too even
to say (p_player within points.NULL_BAND of 0.5); `conf` grows with how one-sided it is.

Toss = in the 1.6 s before the server's own serve stroke, ONE ball track rising from within 0.25 body heights of the
server's free hand to a peak and coming down before it is struck, nearly vertically (sideways under half the rise). Nov 2026 test: the old version
took the highest point of all tracks in the window and measured 0.1 cm (a static spot's jitter) and 272 cm (two
different objects 1,000 px apart). Height in cm only from the table homography or the player's height (profile);
otherwise "couldn't measure" (null), and no legality verdict below toss confidence LEGAL_MIN_CONF.
"""
import argparse, math, sys
from pathlib import Path

import numpy as np

import cvcommon as cc
import points

RULE_CM = 16.0
MIN_CM, MAX_CM = 3.0, 400.0        # a measured toss height outside this is a tracking error
LEGAL_MIN_CONF = 0.5
TOSS_WINDOW_S = 1.6


def free_wrist(dense, t, hand):
    """(free-hand wrist xy, body height px) of a followed person at t, or (None, None)."""
    k = dense.near(t, 0.05) if dense is not None else None
    if k is None:
        return None, None
    j = cc.LWR if hand == "right" else cc.RWR
    if dense.kp[k, j, 2] < cc.MINC:
        return None, None
    return dense.kp[k, j, :2].copy(), float(dense.box[k, 3] - dense.box[k, 1])


def find_toss(balls, th, dense, hand):
    """The toss before a serve at th: one ball track's rise from the server's free hand to its peak, or None."""
    best = None
    for tr in balls.data.get("tracks", []):
        ps = [p for p in tr["points"] if th - TOSS_WINDOW_S <= p[0] <= th - 0.03]
        if len(ps) < 4:
            continue
        ys = np.array([p[2] for p in ps])
        ip = int(np.argmin(ys))                       # the peak: highest point, then the fall into the hit
        if ip == 0 or ip == len(ps) - 1:
            continue
        ir = ip                                       # release: start of the continuous rise before the peak
        while ir > 0 and ps[ir - 1][2] >= ps[ir][2] - 2 and ps[ip][0] - ps[ir - 1][0] < 0.9:
            ir -= 1
        rel, peak = ps[ir], ps[ip]
        px = rel[2] - peak[2]
        if px <= 0 or peak[0] - rel[0] < 0.08:
            continue
        w, bh = free_wrist(dense, rel[0], hand)
        if w is None or math.hypot(rel[1] - w[0], rel[2] - w[1]) > 0.25 * bh:
            continue                                  # not from the server's free hand: some other object
        if px < 0.03 * bh:
            continue                                  # a few pixels of jitter (a static spot), not a toss
        # near vertical: sideways travel under half the rise. Seen in the image the toss leans with the camera angle:
        # m7 110.6-110.8 s (frames checked) is a clean open-palm toss that drifts 22 px sideways over a 65 px rise
        vertical = abs(peak[1] - rel[1]) < 0.5 * px
        cand = {"release": {"t": rel[0], "x": rel[1], "y": rel[2]}, "peak": {"t": peak[0], "x": peak[1], "y": peak[2]},
                "px": float(px), "bh": bh, "near_free_hand": True, "vertical": bool(vertical), "n_rising": ip - ir + 1}
        if best is None or (cand["vertical"], cand["n_rising"]) > (best["vertical"], best["n_rising"]):
            best = cand
    return best


def toss_scale(table, toss, height_cm):
    """(px per cm, source, confidence): the table homography near the release, else the server's height from the
    profile (body box height in px ~ standing height), else None ("couldn't measure")."""
    sh = cc.table_at(table, toss["peak"]["t"])
    s = cc.ppcm_at(sh, (toss["release"]["x"], toss["release"]["y"])) if sh else None
    if s:
        return s, "table homography", 0.7
    if height_cm and toss.get("bh"):
        return toss["bh"] / float(height_cm), "your height", 0.5
    return None, None, 0.0


ROUTINE_NEXT_S = 5.0


def load_points(run, hand):
    ra = cc.load_json(run / "rallies_auto.json", {}) or {}
    if ra.get("version", 1) >= 2 and ra.get("source") == "hits":
        return ra.get("rallies", [])
    out = []                                           # older rallies_auto.json: build the points here
    for p in points.build(run, hand)["points"]:
        out.append({"t0": min(p["serve_t"], p["t0"]), "t1": p["t1"], "server": p["server"], "server_p": p["p_player"],
                    "serve_t": p["serve_t"], "serve_t_estimated": p["serve_t_estimated"], "server_why": p["why"],
                    "receive": p["receive"], "hit_list": p["hit_list"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--hand", default=None)
    ap.add_argument("--player-height-cm", type=float, default=None)
    a = ap.parse_args()
    run = Path(a.run)
    hand = a.hand or (cc.load_json(run / "settings.json", {}) or {}).get("hand", "right")
    rallies = load_points(run, hand)
    balls = cc.Balls(run)
    table = cc.load_json(run / "table.json")
    dense = {"player": cc.Dense(run), "opponent": points._dense(run / "dense_opp.jsonl")}
    out = []
    starts = [r["t0"] for r in rallies]
    for i, r in enumerate(rallies):
        if r.get("server_p") is None or r.get("serve_t") is None:
            continue                                   # a ball-only rally: no hit, no serve
        p = float(r["server_p"])
        server = r.get("server")                      # null when the evidence was too even (points.NULL_BAND)
        rec = {"rally_t0": r["t0"], "t": r["serve_t"], "t_estimated": bool(r.get("serve_t_estimated")),
               "server": server, "server_p": round(p, 3), "why": r.get("server_why") or [], "toss": None,
               "legal_toss": None, "receive": r.get("receive"),
               "conf": round(min(0.85, 0.2 + 0.7 * abs(2 * p - 1)), 2) if server else 0.0}
        # the ball being passed back, bounced or caught before the real serve: only one side moved and the next
        # point starts within ROUTINE_NEXT_S (the owner marked the match 2 player's 30 serve rows, 22 Nov 2026: of his 8 real
        # serves none, of his 11 non-serves 8). Kept for who-served (the league labels: 18 of 111 right serves look
        # like this, their return not seen), but shown apart and left out of the serve counts.
        sides = {h.get("by") for h in r.get("hit_list") or []}
        nxt = next((t for t in starts[i + 1:] if t > r["t0"] + 0.05), None)
        if len(sides) <= 1 and nxt is not None and nxt - r["serve_t"] < ROUTINE_NEXT_S:
            rec["likely"] = False
            rec["not_likely_why"] = "only one player moved and the next point started right after (the ball passed back or bounced)"
        else:
            rec["likely"] = True
        if server and not rec["t_estimated"]:
            # the opponent's hand isn't known (app/vision.opp_hand uses tags); a right-hander is the common case
            toss = find_toss(balls, r["serve_t"], dense[server], hand if server == "player" else "right")
            if toss:
                ppcm, src, sconf = toss_scale(table, toss, a.player_height_cm if server == "player" else None)
                cm = toss["px"] / ppcm if ppcm else None
                if cm is not None and not (MIN_CM <= cm <= MAX_CM):
                    cm = None
                tconf = round((0.6 if toss["vertical"] else 0.3) * (0.5 + sconf), 2) if cm is not None else 0.0
                rec["toss"] = {"release": {k: round(v, 3) for k, v in toss["release"].items()},
                               "peak": {k: round(v, 3) for k, v in toss["peak"].items()},
                               "height_px": round(toss["px"], 1), "height_cm": None if cm is None else round(cm, 1),
                               "scale_from": src, "near_free_hand": True, "vertical": toss["vertical"],
                               "conf": tconf}
                if cm is not None and toss["vertical"] and tconf >= LEGAL_MIN_CONF:
                    rec["legal_toss"] = {"ok": cm >= RULE_CM, "rule_cm": RULE_CM,
                                         "conf": round(tconf * (1.0 if abs(cm - RULE_CM) > 6 else 0.5), 2)}
        out.append(rec)
    cc.write_json(run / "serves.json", {"version": 2, "rule_cm": RULE_CM, "serves": out}, indent=1)
    n_pl = sum(s["server"] == "player" for s in out)
    n_op = sum(s["server"] == "opponent" for s in out)
    print(f"serves: {len(out)} ({n_pl} yours, {n_op} the opponent's, {len(out) - n_pl - n_op} unsure), "
          f"{sum(1 for s in out if s['toss'])} with a toss seen")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
