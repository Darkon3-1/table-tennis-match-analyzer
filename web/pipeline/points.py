"""Points (rallies) and who served each one, from BOTH players' confirmed strokes (rallies_auto.py, serves.py).

Not a step on its own: rallies_auto.py and serves.py call build(). Classical CV only, no video reading.

Why this exists (Nov 2026 test of 20 videos, reports/test_analysis_2026-11-20/rootcause_*.md):
- rallies were "ball activity without a 1.5 s gap", so static spots and other tables' balls merged points and lost
  balls split them; opponent hits came only from ball turns near *anyone's* wrist (umpire, spectators);
- the server was "whoever made the first hit the app saw", and that was nearly always the player (75%), because the
  opponent's own strokes (strokes_opp.json) were never read. Server right: 44% of 163 reviewed serves.

Here:
1. Hits = the player's AI-confirmed strokes (cvcommon.kept_strokes) + the opponent's strokes (strokes_opp.json, when
   an opponent was followed). A point = hits with no pause longer than GAP_SAME_S (same player twice: the other's
   hit between may be missed) / GAP_CROSS_S (one player then the other).
2. The tight pauses matter: the receiver often passes the ball back to the server 2-2.5 s before the serve, and
   that "stroke" (no AI check for the opponent) must not become the start of the point. Tried and dropped: trimming
   leading same-player hits under 0.9 s apart (it removed real receives: server right 67% -> 62%), and moving the
   serve to the last of several leading same-player hits (63-66%, below the plain rule), or to the one whose pose
   looks most like a serve (58-60%).
3. Evidence per point for "the player served" vs "the opponent served" (a log-likelihood ratio, positive = player):
   - order of the first hits when BOTH players are followed (the server hits first; the receive comes 0.5-1.5 s
     later). Reviewed serves: the opponent's stroke is within 0.7 s of 20 of 23 of the opponent's serves when they
     were followed;
   - when only one player is followed: how their first stroke looks (serve or receive): serve_score();
   - the AI's "serve" label on the first stroke (classes_final.json family, or a code "serve" family when present).
4. Service alternates every 2 points (every point at deuce). decode() is a small hidden-Markov model over the points
   of one stretch of play that combines the evidence with that rule. It is OFF by default (ALTERNATION): measured
   on the 20 test videos it gained nothing yet, because invented and missed points shift the pattern.
5. When the opponent isn't followed: whether anyone at the table swung hard just before the player's first stroke
   (other_activity, from the 4 fps detections of everyone).
"""
import math
from pathlib import Path

import numpy as np

import cvcommon as cc

GAP_SAME_S = 2.3       # same player twice: the longest pause inside a rally (reviewed windows: 2.2 s or less in
                       # 197 of 200; 2.3 beat 2.5 and 3.0 on server right: 69% vs 67% / 65%, before NULL_BAND)
GAP_CROSS_S = 1.9      # one player then the other: serve -> receive and return times are 0.5-1.6 s; a longer
                       # pause is usually the receiver passing the ball back to the server before the serve
BALL_KINDS = ()        # ball events near a followed person's wrist as extra hits: off. Nov 2026 test: with "hit"
                       # events server right 64% -> 62%, with "hit"+"turn" 60% (the ball is searched only near the
                       # player's strokes and many events are static spots); try again once the ball search covers
                       # whole rallies (plan 3.7)
AI_SERVE_W = 1.2       # the AI (or code) labelled the first stroke "serve": on the reviewed first strokes 30 of 113
                       # serves and 0 of 35 receives carry it; 2.5 or 4.0 changed nothing on the 20 videos
OTHER_ACTIVITY = True   # the busiest other person's swing just before your first stroke (other_activity)
ALTERNATION = False    # the 2-2 service alternation (decode). Tried again 22 Nov with the check-sheet serve labels: 66% -> 61%. Off: on the 163 reviewed serves it gave 105 vs 104
                       # right without the activity cue and 108 vs 111 with it - no gain, because one invented or
                       # missed point shifts the pattern for its neighbours. Worth turning on once points are clean
DROP_LONE = False      # dropping one-stroke points when the other player was followed: rally counts in the reviewed
                       # windows closer (94 vs 109, real 90) but server right 63% -> 55% (they are mostly real
                       # points whose receive was missed), so they stay
STRETCH_S = 45.0       # longer than this between points: a break (game, ends, not followed) - alternation restarts
RECEIVE_DELAY_S = 0.9  # serve contact -> receive contact (reviewed serves: median ~1.0 s, 0.3-2.2 s)
NULL_BAND = 0.08       # P(player served) within 0.5 +- this: server unknown (null). On the reviewed serves the
                       # side picked inside this band was right 7 of 13 times - a coin toss, so it isn't shown
VIDEO_SERVE_W = 2.5     # the ball seen held / tossed before a first stroke (pipeline/tosses.py): rarely seen otherwise
AI_RECEIVE_W = 1.0     # the AI judged your first stroke a receive (no toss on the check sheet; match 2, 8.4 s, 149.4 s)
SERVE_LABEL_S = 3.5    # a serve-labelled stroke of the server this soon after the point's first hit is the serve
SERVE_STARTS = True    # a serve the AI saw (toss on the check sheet) starts a point (serve_starts)
PRE_SERVE_S = 1.6      # opponent "hits" this soon before such a serve are the ball being passed back or bounced
ORDER_MARGIN_S = 0.35  # stroke times can be ~0.3 s off: closer first hits than this don't tell who started
PRE_POINT_MERGE = "merge"   # with PRE_POINT_S: the next point started by the OTHER side: "merge" = one point, "keep" =
                       # leave both, "" = drop as routine
PRE_POINT_S = 0        # OFF. A "point" where only one side moved, followed within this many s by the next point, as
                       # the routine before it (bouncing the ball before the serve, throwing it across, picking it up).
                       # Match 2, 19 Nov 2026 (frame by frame): 8 of 11 phantom serve rows went, no real serve lost. But
                       # on the 17 labelled league matches (eval/serve_decode.py, 22 Nov) server right fell 71% -> 60%
                       # (same side only 60%, merging 59%): there the dropped group was often the real serve and the
                       # AI-"seen" serve 1.6 s later the third ball. Nothing in the data tells the two orders apart;
                       # the typed game scores (a fixed point count per game) are the way to remove phantom points


class Side:
    """One followed person: confirmed strokes, 30 fps pose and the time spans in which they were followed."""

    def __init__(self, run, who, suffix=""):
        run = Path(run)
        self.who = who
        recs = cc.kept_strokes(run) if who == "player" else (cc.load_json(run / f"strokes{suffix}.json", []) or [])
        if who != "player":                             # opp_check.py: candidates that weren't hits (waiting at the
            chk = cc.load_json(run / "opp_check.json", {}) or {}         # frame edge, ball handling, follow-through)
            drop = {round(x["t"], 2) for x in chk.get("strokes", []) if x.get("hit") is False}
            recs = [s for s in recs if round(s["t"], 2) not in drop]
        self.recs = {round(s["t"], 3): s for s in recs}
        self.strokes = sorted(s["t"] for s in recs)
        self.rejected = cc.rejected_times(run) if who == "player" else []
        self.dense = _dense(run / f"dense{suffix}.jsonl")
        done = cc.load_json(run / f"dense_done{suffix}.json", {}) or {}
        segs = ((done.get("key") or {}).get("segs")) or []
        if not segs and len(self.dense.t):              # older runs: followed where the pose rows are continuous
            segs, a = [], self.dense.t[0]
            for p, q in zip(self.dense.t, self.dense.t[1:]):
                if q - p > 1.0:
                    segs.append([a, p]); a = q
            segs.append([a, self.dense.t[-1]])
        self.segs = [(float(a), float(b)) for a, b in segs]

    def followed(self, t0, t1):
        """Share of [t0, t1] in which this person was followed."""
        if t1 <= t0:
            return float(any(a <= t0 <= b for a, b in self.segs))
        cov = sum(max(0.0, min(b, t1) - max(a, t0)) for a, b in self.segs)
        return cov / (t1 - t0)


def _dense(path):
    d = cc.Dense.__new__(cc.Dense)
    rows = [r for r in cc.load_jsonl(path) if "kp" in r and "t" in r]
    rows.sort(key=lambda r: r["t"])
    d.rows = rows
    d.t = np.array([r["t"] for r in rows]) if rows else np.zeros(0)
    d.kp = np.array([r["kp"] for r in rows], float) if rows else np.zeros((0, 17, 3))
    d.box = np.array([r["box"] for r in rows], float) if rows else np.zeros((0, 4))
    return d


def ai_serve_times(run, suffix=""):
    """Times of strokes labelled as serves (AI-checked classes_final.json, else the code's classes.json, which may get
    a 'serve' family; for the opponent classes_opp.json)."""
    run = Path(run)
    cls = cc.load_json(run / f"classes_final{suffix}.json") or cc.load_json(run / f"classes{suffix}.json", []) or []
    return sorted(c["t"] for c in cls if "serve" in str(c.get("family", "")).lower() and c.get("is_stroke") is not False)


def seen_serve_times(run):
    """The player's strokes the AI labelled a serve after seeing the toss on the 5-frame check sheet (class_conf
    medium/high, or the strike right after an AI-seen toss): firm enough to start a point. The code's own low "serve"
    guesses (every rally start) are not."""
    cls = cc.load_json(Path(run) / "classes_final.json") or []
    out = []
    for c in cls:
        if c.get("is_stroke") is False or "serve" not in str(c.get("family", "")).lower():
            continue
        a = c.get("ai_answer") or {}
        if c.get("serve_from") or (c.get("by") == "ai" and a.get("class_conf") in ("medium", "high")):
            out.append(c["t"])
    return sorted(set(out) | set(video_serve_times(run)))


def seen_receive_times(run):
    """The player's strokes the AI judged a receive on the 5-frame check sheet (no toss before it; its note says
    "receive"): evidence that the opponent served that point."""
    cls = cc.load_json(Path(run) / "classes_final.json") or []
    return sorted(c["t"] for c in cls if c.get("is_stroke") is not False and c.get("by") == "ai"
                  and "serve" not in str(c.get("family", "")).lower()
                  and "receive" in str((c.get("ai_answer") or {}).get("note", "")).lower())


def video_serve_times(run, suffix=""):
    """Strokes the video saw a serve before (tosses<suffix>.json, pipeline/tosses.py: ball held in / tossed from the
    free hand): the player's or, with suffix "_opp", the opponent's."""
    d = cc.load_json(Path(run) / f"tosses{suffix}.json") or {}
    return sorted(x["t"] for x in d.get("serves", []))


def serve_starts(hits, serves, opp_serves=()):
    """A seen serve starts a point: the other side's "hits" in the PRE_SERVE_S before it (the opponent passing the
    ball back or bouncing it; the player's ready movements before the opponent's serve) are dropped, and the point is
    split there. the match 2 player, 19 Nov 2026: 4 of his 5 serves were given to the opponent because an opponent movement just
    before the toss counted as the opponent hitting first. `serves` are the player's, `opp_serves` the opponent's
    (seen in the video, pipeline/tosses.py)."""
    def one_per_serve(ts):
        out = []
        for s in sorted(ts):            # toss and strike both labelled (app/analyze.py serve_after_toss): one serve
            if not out or s - out[-1] > 1.2:
                out.append(s)
        return out
    st = {"player": one_per_serve(serves), "opponent": one_per_serve(opp_serves)}
    if not st["player"] and not st["opponent"]:
        return hits, set()
    keep, starts = [], set()
    for h in hits:
        other = "player" if h["by"] == "opponent" else "opponent"
        nxt = next((s for s in st[other] if 0 < s - h["t"] <= PRE_SERVE_S), None)
        if nxt is not None and not any(x["by"] == other and h["t"] < x["t"] < nxt - 0.05 for x in hits):
            continue                    # the other side's serve follows: this was the routine before it
        if any(abs(h["t"] - s) < 0.06 for s in st[h["by"]]):
            starts.add(round(h["t"], 3))
        keep.append(h)
    return keep, starts


# ---------------------------------------------------------------- how a stroke looks: serve or receive
def _series(dense, t, a, b, j):
    i0, i1 = np.searchsorted(dense.t, t + a), np.searchsorted(dense.t, t + b)
    if i1 - i0 < 5:
        return None
    k = dense.kp[i0:i1, j]
    ok = k[:, 2] >= cc.MINC
    if ok.sum() < 5:
        return None
    bh = float(np.median(dense.box[i0:i1, 3] - dense.box[i0:i1, 1]))
    return k[ok, :2] / max(bh, 1.0)


def pose_features(dense, stroke, hand="right"):
    """What separates a serve from a receive before a stroke at stroke["t"], in body heights (or body heights/s):
    free_rise     the free hand's largest upward travel in the last 1.2 s (the toss);
    racket_moving the racket hand's median speed 2.0-0.6 s before (the server bounces the ball, sets the grip; the
                  receiver waits with the racket still in front);
    walk          sideways path of the body 3.0-1.0 s before (the server walks back into position with the ball;
                  the receiver is already set);
    stance        how far apart the feet are 1.5-0.4 s before (the receiver waits in a wide, low stance);
    peak_speed    the stroke's own peak hand speed (strokes.json)."""
    t = stroke["t"]
    if not len(dense.t) or dense.near(t, 0.1) is None:
        return None
    fj, rj = (cc.LWR, cc.RWR) if hand == "right" else (cc.RWR, cc.LWR)
    f = {}
    fw = _series(dense, t, -1.2, -0.05, fj)
    if fw is not None:
        f["free_rise"] = float(np.max(np.maximum.accumulate(fw[:, 1]) - fw[:, 1]))
    rw = _series(dense, t, -2.0, -0.6, rj)
    if rw is not None:
        f["racket_moving"] = float(np.median(np.linalg.norm(np.diff(rw, axis=0), axis=1)) * 30)
    i0, i1 = np.searchsorted(dense.t, t - 3.0), np.searchsorted(dense.t, t - 1.0)
    if i1 - i0 >= 8:
        b = dense.box[i0:i1]
        f["walk"] = float(np.abs(np.diff((b[:, 0] + b[:, 2]) / 2)).sum() / max(float(np.median(b[:, 3] - b[:, 1])), 1.0))
    i0, i1 = np.searchsorted(dense.t, t - 1.5), np.searchsorted(dense.t, t - 0.4)
    if i1 - i0 >= 8:
        k, b = dense.kp[i0:i1], dense.box[i0:i1]
        ok = (k[:, cc.LAN, 2] > cc.MINC) & (k[:, cc.RAN, 2] > cc.MINC)
        if ok.sum() > 4:
            f["stance"] = float(np.median(np.abs(k[ok, cc.LAN, 0] - k[ok, cc.RAN, 0]))
                                / max(float(np.median(b[:, 3] - b[:, 1])), 1.0))
    if stroke.get("peak_speed") is not None:
        f["peak_speed"] = float(stroke["peak_speed"])
    return f if len(f) >= 2 else None


# logistic weights (raw units), the value used when a feature is missing (about its median) and a cap. Fitted with
# class balance on 58 points of the 20 test videos where BOTH players were followed and the order of the first two
# hits (0.45-1.6 s apart) says who served, away from the reviewed windows. On the 148 reviewed first strokes (not
# used for the fit) it separates serves from receives with AUC 0.83 (each feature alone 0.69-0.80; fitted on the
# reviewed ones instead, it scores 0.88 on the self-labelled points). Nov 2026, phase_work/serves_rallies.md.
SERVE_W = {"free_rise": (3.04, 0.07, 0.6), "peak_speed": (0.62, 2.0, 6.0), "racket_moving": (5.07, 0.24, 1.5),
           "walk": (1.44, 0.24, 1.5), "stance": (-7.24, 0.3, 0.8)}
SERVE_B = -1.45
SERVE_SCALE = 0.8      # a little less sure than the fit: the training labels are themselves inferred


def serve_score(f):
    """Log-likelihood ratio 'this first stroke is a serve' (vs a receive) from pose_features(); 0 = can't tell."""
    if not f:
        return 0.0
    z = SERVE_B
    for k, (w, dflt, cap) in SERVE_W.items():
        z += w * min(f.get(k, dflt), cap)
    return SERVE_SCALE * max(-3.0, min(3.0, z))


# ---------------------------------------------------------------- the unfollowed opponent's activity
def other_activity(people, t):
    """log of (the busiest other person's largest wrist speed 1.6-0.2 s before t) / (their usual 75th percentile),
    from detections.jsonl (4 fps, everyone but the player). The busiest person over +-15 s should usually be the
    opponent (players swing far more than spectators or an umpire; not checked frame by frame - a player at the next
    table can win). High = they just hit: the player's stroke at t is a receive. None when nobody is seen long
    enough."""
    if people is None or not len(people.ts):
        return None
    tracks = {}
    for ts in people.ts[(people.ts >= t - 15) & (people.ts <= t + 15)]:
        for r in people.by_t[ts]:
            tracks.setdefault(r["tid"], []).append((ts, r["kp"], r["box"]))
    best = None
    for rows in tracks.values():
        ws = []
        for (t1, k1, b1), (t2, k2, b2) in zip(rows, rows[1:]):
            if t2 - t1 > 0.3:
                continue
            bh = max(1.0, (b1[3] - b1[1] + b2[3] - b2[1]) / 2)
            v = max((math.hypot(k2[j][0] - k1[j][0], k2[j][1] - k1[j][1]) / bh / (t2 - t1) for j in (cc.LWR, cc.RWR)
                     if k1[j][2] > cc.MINC and k2[j][2] > cc.MINC), default=0.0)
            ws.append((t2, v))
        if len(ws) < 20:
            continue
        win = [v for tt, v in ws if t - 1.6 <= tt <= t - 0.2]
        if not win:
            continue
        act = float(np.mean([v for _, v in ws]))
        if best is None or act > best[0]:
            best = (act, max(win), float(np.percentile([v for _, v in ws], 75)))
    return None if best is None else math.log((best[1] + 0.05) / (best[2] + 0.05))


# 1-D logistic fitted like SERVE_W (58 self-labelled points, class balance): AUC 0.74 there, 0.68 on the 148
# reviewed first strokes (not used for the fit)
OTHER_A, OTHER_B = 0.22, -1.02


# ---------------------------------------------------------------- points
def ball_hits(balls, side, kinds):
    """Ball events (ball_tracks.json 'hit' / 'turn') within 0.4 body heights of this followed person's wrist and not
    within 0.4 s of one of their strokes: hits the pose missed."""
    out = []
    if side is None or not len(side.dense.t):
        return out
    st = np.array(side.strokes) if side.strokes else np.zeros(0)
    for e in balls.events:
        if e["kind"] not in kinds or (len(st) and np.min(np.abs(st - e["t"])) < 0.4):
            continue
        k = side.dense.near(e["t"], 0.05)
        if k is None:
            continue
        bh = float(side.dense.box[k, 3] - side.dense.box[k, 1])
        d = min((math.hypot(e["x"] - side.dense.kp[k, j, 0], e["y"] - side.dense.kp[k, j, 1]) for j in (cc.LWR, cc.RWR)
                 if side.dense.kp[k, j, 2] >= cc.MINC), default=None)
        if d is not None and d < 0.4 * bh and not any(abs(h["t"] - e["t"]) < 0.4 for h in out):
            out.append({"t": e["t"], "by": side.who, "from": "ball turn"})
    return out


def collect_hits(player, opp, balls=None):
    hits = [{"t": t, "by": "player", "from": "pose stroke"} for t in player.strokes]
    if opp is not None:
        hits += [{"t": t, "by": "opponent", "from": "opponent stroke"} for t in opp.strokes]
    if balls is not None and BALL_KINDS:
        rej = player.rejected
        hits += [h for h in ball_hits(balls, player, BALL_KINDS) if not any(abs(h["t"] - r) < 0.4 for r in rej)]
        hits += ball_hits(balls, opp, BALL_KINDS)
    hits.sort(key=lambda h: h["t"])
    return hits


def group(hits, starts=()):
    pts, cur = [], []
    for h in hits:
        if cur:
            gap = h["t"] - cur[-1]["t"]
            lim = GAP_SAME_S if h["by"] == cur[-1]["by"] else GAP_CROSS_S
            if gap > lim or round(h["t"], 3) in starts:
                pts.append(cur); cur = []
        cur.append(h)
    if cur:
        pts.append(cur)
    return pts


def drop_routine(groups):
    """(points kept, routine) - a group where only one side moved and the next group starts within PRE_POINT_S is the
    routine before a point (bouncing the ball before the serve, throwing it across, picking it up), not a point."""
    if not PRE_POINT_S:
        return groups, []
    keep, routine, carry = [], [], None
    for i, hl in enumerate(groups):
        if carry is not None:                     # a serve split from its receive: one point again
            hl = carry + hl; carry = None
        nxt = groups[i + 1] if i + 1 < len(groups) else None
        if len({h["by"] for h in hl}) == 1 and nxt is not None and nxt[0]["t"] - hl[-1]["t"] < PRE_POINT_S:
            if nxt[0]["by"] == hl[0]["by"] or not PRE_POINT_MERGE:
                routine.append({"t0": hl[0]["t"], "t1": hl[-1]["t"], "by": hl[0]["by"], "next_t": nxt[0]["t"]})
                continue
            if PRE_POINT_MERGE == "merge":
                carry = hl
                continue
        keep.append(hl)
    return keep, routine


def evidence(hl, player, opp, ai_p, ai_o, hand, people=None, ai_rec=(), vid_p=(), vid_o=()):
    """(log-likelihood ratio player-served vs opponent-served, list of reasons) for one point's hit list."""
    llr, why = 0.0, []
    fp = next((h["t"] for h in hl if h["by"] == "player"), None)
    fo = next((h["t"] for h in hl if h["by"] == "opponent"), None)
    t0 = hl[0]["t"]
    p_seen = player.followed(t0 - 2.0, t0 + 0.3) > 0.6
    o_seen = opp is not None and opp.followed(t0 - 2.0, t0 + 0.3) > 0.6
    if p_seen and o_seen:
        if fp is not None and (fo is None or fp < fo - ORDER_MARGIN_S):
            llr += 2.0; why.append("you hit first; the opponent was in view and hadn't hit")
        elif fo is not None and (fp is None or fo < fp - ORDER_MARGIN_S):
            llr -= 2.0; why.append("the opponent hit first; you were in view and hadn't hit")
    first = hl[0]
    # how the first stroke looks (serve or receive), for the person who made it
    side = player if first["by"] == "player" else opp
    if side is not None:
        rec = side.recs.get(round(first["t"], 3)) or {"t": first["t"]}
        sc = serve_score(pose_features(side.dense, rec, hand if first["by"] == "player" else "right"))
        if sc:
            llr += sc if first["by"] == "player" else -sc
            whose = "your" if first["by"] == "player" else "the opponent's"
            why.append(f"{whose} first stroke looks like a {'serve' if sc > 0 else 'receive'}")
    if people is not None and first["by"] == "player" and not o_seen:
        f = other_activity(people, first["t"])
        if f is not None:
            sc = OTHER_A + OTHER_B * max(-1.2, min(1.5, f))
            llr += sc
            why.append("someone at the table hit just before your first stroke" if sc < -0.5 else
                       "nobody else hit just before your first stroke" if sc > 0.5 else
                       "unclear whether someone hit just before your first stroke")
    if fp is not None and any(abs(fp - a) < 0.15 for a in ai_p) and fp <= t0 + 0.05:
        llr += AI_SERVE_W; why.append("your first stroke was labelled a serve")
    if fp is not None and any(abs(fp - a) < 0.15 for a in ai_rec) and fp <= t0 + 1.5:
        llr -= AI_RECEIVE_W; why.append("your first stroke was judged a receive (no toss before it)")
    if fo is not None and any(abs(fo - a) < 0.15 for a in vid_o) and fo <= t0 + 1.5:
        llr -= VIDEO_SERVE_W; why.append("the opponent was seen holding / tossing the ball before their first stroke")
    if fp is not None and any(abs(fp - a) < 0.15 for a in vid_p) and fp <= t0 + 1.5:
        llr += VIDEO_SERVE_W; why.append("you were seen holding / tossing the ball before your first stroke")
    if fo is not None and any(abs(fo - a) < 0.15 for a in ai_o) and fo <= t0 + 0.05:
        llr -= 0.8; why.append("the opponent's first stroke was labelled a serve")
    return llr, why


# alternation model: states (server, which of the pair) = P1, P2, O1, O2; between two detected points the service
# moves on by k real points: k=1 normally, k=2/3 when points were missed (or at deuce), k=0 for an invented point
ADVANCE = {0: 0.04, 1: 0.78, 2: 0.13, 3: 0.05}
SERVER = np.array([1, 1, 0, 0])          # 1 = player


def _transition():
    T = np.zeros((4, 4))
    for s in range(4):
        for k, p in ADVANCE.items():
            T[s, (s + k) % 4] += p
    return T


def decode(points):
    """P(player served) for every point, combining each point's evidence with the 2-2 alternation (forward-backward
    per stretch of play)."""
    T = _transition()
    out = [0.5] * len(points)
    i = 0
    while i < len(points):
        j = i + 1
        while j < len(points) and points[j]["t0"] - points[j - 1]["t1"] <= STRETCH_S:
            j += 1
        idx = list(range(i, j))
        E = []
        for k in idx:
            llr = max(-6.0, min(6.0, points[k]["llr"]))
            pp = 1 / (1 + math.exp(-llr))
            E.append(np.where(SERVER == 1, pp, 1 - pp))
        n = len(idx)
        al = np.zeros((n, 4)); be = np.ones((n, 4))
        al[0] = 0.25 * E[0]; al[0] /= al[0].sum()
        for k in range(1, n):
            al[k] = (al[k - 1] @ T) * E[k]; al[k] /= al[k].sum()
        for k in range(n - 2, -1, -1):
            be[k] = T @ (E[k + 1] * be[k + 1]); be[k] /= be[k].sum()
        for k in range(n):
            g = al[k] * be[k]; g /= g.sum()
            out[idx[k]] = float(g[SERVER == 1].sum())
        i = j
    return out


def build(run, hand="right", use_alternation=None):
    """{'points': [...], 'opp_followed': bool}. A point: t0/t1 (first/last hit), hit_list (both players, time order),
    llr + reasons, p_player (served), server ('player'|'opponent', None when unsure), serve_t,
    serve_t_estimated (the opponent's serve placed RECEIVE_DELAY_S before your receive when they weren't followed),
    receive {t, by}."""
    run = Path(run)
    player = Side(run, "player")
    opp = Side(run, "opponent", "_opp") if (run / "strokes_opp.json").exists() else None
    ai_p, ai_o = ai_serve_times(run), ai_serve_times(run, "_opp") if opp else []
    ai_rec = seen_receive_times(run)
    vid_p, vid_o = video_serve_times(run), video_serve_times(run, "_opp")
    people = cc.People(run) if OTHER_ACTIVITY and (run / "detections.jsonl").exists() else None
    pts = []
    hits, starts = collect_hits(player, opp, cc.Balls(run) if BALL_KINDS else None), set()
    if SERVE_STARTS:
        hits, starts = serve_starts(hits, seen_serve_times(run), video_serve_times(run, "_opp"))
    groups, routine = drop_routine(group(hits, starts))
    for hl in groups:
        if DROP_LONE and len(hl) == 1:
            other = opp if hl[0]["by"] == "player" else player
            if other is not None and other.followed(hl[0]["t"] - 1.0, hl[0]["t"] + 2.0) > 0.9:
                continue
        llr, why = evidence(hl, player, opp, ai_p, ai_o, hand, people, ai_rec, vid_p, vid_o)
        pts.append({"t0": hl[0]["t"], "t1": hl[-1]["t"], "hit_list": hl,
                    "llr": llr, "why": why})
    if use_alternation is None:
        use_alternation = ALTERNATION
    probs = decode(pts) if use_alternation else [1 / (1 + math.exp(-max(-6, min(6, p["llr"])))) for p in pts]
    for p, pr in zip(pts, probs):
        p["p_player"] = round(pr, 3)
        side = "player" if pr >= 0.5 else "opponent"           # the likelier side places the serve in time
        p["server"] = None if abs(pr - 0.5) < NULL_BAND else side
        hl = p["hit_list"]
        mine = next((h for h in hl if h["by"] == side), None)
        # the server's stroke labelled a serve (AI / serve rules) is the serve, not an earlier kept movement (a bounce,
        # a pass-back) that started the point: 33 of 45 labelled serves the app placed 1.5-3 s early (Nov 2026 labels)
        lab = ai_p if side == "player" else ai_o
        tagged = next((h for h in hl if h["by"] == side and h["t"] <= hl[0]["t"] + SERVE_LABEL_S
                       and any(abs(h["t"] - x) < 0.15 for x in lab)), None)
        if tagged is not None:
            p["serve_t"], p["serve_t_estimated"] = tagged["t"], False
        elif mine is not None and mine["t"] <= hl[0]["t"] + ORDER_MARGIN_S:
            p["serve_t"], p["serve_t_estimated"] = mine["t"], False
        else:                                   # the server's serve wasn't seen (not followed): just before the receive
            p["serve_t"], p["serve_t_estimated"] = round(hl[0]["t"] - RECEIVE_DELAY_S, 3), True
        rec = next((h for h in hl if h["by"] != side and h["t"] > p["serve_t"] + 0.05), None)
        p["receive"] = {"t": rec["t"], "by": rec["by"]} if rec else None
    return {"points": pts, "opp_followed": bool(opp and opp.segs), "routine": routine}
