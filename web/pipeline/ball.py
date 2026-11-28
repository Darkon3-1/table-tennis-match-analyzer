"""Ball detection and tracking with classical computer vision (no model).

python ball.py <run_dir> [--video V] [--start s] [--end s] [--fps 60] [--ball auto|orange|white]
               [--windows strokes] [--pad 1.5]

Per decoded frame (native fps, capped at --fps): three-frame differencing (after compensating a small camera
shift) gives what moved; colour (orange: saturated hue 9-24; white: pale and brighter than its surroundings), size
(minor axis vs the expected ball diameter, which allows motion-blur streaks) and shape keep ball-like blobs; heads
of the player/others and blobs that don't move are rejected. Candidates are linked into trajectories with a
constant-velocity prediction and a gate that grows with speed (a bounce or hit can turn the ball); short broken
pieces are joined, then trajectories that don't move like a ball (too short, static, jittering) are dropped.
Bounces = a sudden upward kick of the image vertical velocity on the table polygon (table.json); other sharp turns
are 'turn' events (usually hits).

--windows strokes processes only the stroke windows (strokes.json, +-pad s) instead of everything (faster).
Writes <run_dir>/ball.jsonl (one row per processed frame) and <run_dir>/ball_tracks.json (schema in README.md).
"""
import argparse, json, math, os, sys, time
from pathlib import Path

import cv2
import numpy as np

import cvcommon as cc

ORANGE = ((8, 160, 130), (24, 255, 255))         # a sharp orange ball
ORANGE_BLUR = ((6, 95, 185), (24, 255, 255))     # a motion-blurred streak (paler); skin can look like this
WHITE_S, WHITE_V, WHITE_TOP = 45, 185, 35


def pose_ball_px(table, dense, t):
    """Ball diameter (original px) from the player's size: box height of an average player ~165 cm."""
    sh = cc.table_at(table, t)
    h = dense.height(t, 0.5)
    if h is None and sh and sh.get("player_h_px"):
        h = sh["player_h_px"]
    return cc.BALL_CM * h / 165.0 if h else None


def expected_ball_px(table, dense, t):
    """Expected ball diameter in original pixels near the player at time t. The table homography's scale only when
    it agrees with the player's size within 2x (or, with no player in view, when the table is sure); else the
    player's size. Nov 2026 test: homographies fitted to a towel or a barrier said 1.9-2.2 px for a ball that is
    ~10.5 px, and every real ball was then thrown away as too big."""
    sh = cc.table_at(table, t)
    pose = pose_ball_px(table, dense, t)
    hom = cc.BALL_CM * sh["px_per_cm"] if sh and sh.get("scale_from") == "homography" and sh.get("px_per_cm") else None
    if hom and pose:
        return hom if 0.5 <= hom / pose <= 2.0 else pose
    if hom and (sh.get("conf") or 0) >= 0.6:
        return hom
    return pose


def roi_for(table, dense, t0, t1, W, H):
    xs, ys = [], []
    hs = []
    for s in (table or {}).get("shots", []):
        if s["t1"] >= t0 and s["t0"] <= t1 and s.get("polygon"):
            P = np.array(s["polygon"]); xs += [P[:, 0].min(), P[:, 0].max()]; ys += [P[:, 1].min(), P[:, 1].max()]
            if s.get("player_h_px"):
                hs.append(s["player_h_px"])
    sel = (dense.t >= t0) & (dense.t <= t1) if len(dense.t) else np.zeros(0, bool)
    if sel.any():
        B = dense.box[sel]
        xs += [np.percentile(B[:, 0], 2), np.percentile(B[:, 2], 98)]
        ys += [np.percentile(B[:, 1], 2), np.percentile(B[:, 3], 98)]
        hs.append(float(np.median(B[:, 3] - B[:, 1])))
    if not xs:
        return (0, 0, W, H)
    ph = float(np.median(hs)) if hs else 0.3 * H
    x0 = max(0, min(xs) - 0.8 * ph); x1 = min(W, max(xs) + 0.8 * ph)
    y0 = max(0, min(ys) - 0.9 * ph); y1 = min(H, max(ys) + 0.3 * ph)
    return (int(x0), int(y0), int(x1 - x0), int(y1 - y0))


class Detector:
    def __init__(self, mode, D):
        self.mode, self.D = mode, D          # D: expected diameter in processing pixels

    def shift(self, a, b):
        """Translation that maps frame b onto frame a (handheld camera), from phase correlation."""
        sa = cv2.resize(a, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA).astype(np.float32)
        sb = cv2.resize(b, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA).astype(np.float32)
        (dx, dy), resp = cv2.phaseCorrelate(sb, sa)
        if resp < 0.1 or abs(dx) > 0.25 * sa.shape[1] or abs(dy) > 0.25 * sa.shape[0]:
            return 0.0, 0.0
        return dx * 4, dy * 4

    def local_shift(self, gp, gc, cx, cy, D):
        """How the background around (cx, cy) moved from the previous frame (zoom / pan of a handheld camera moves
        different parts of the picture differently)."""
        n = int(min(max(32, 8 * D), min(gp.shape) - 2))
        n -= n % 2
        cx = min(max(cx, n / 2), gp.shape[1] - n / 2)      # keep the window inside the picture (nearby background
        cy = min(max(cy, n / 2), gp.shape[0] - n / 2)      # moves the same way)
        a = cv2.getRectSubPix(gp, (n, n), (float(cx), float(cy))).astype(np.float32)
        b = cv2.getRectSubPix(gc, (n, n), (float(cx), float(cy))).astype(np.float32)
        # blank the middle (the candidate itself) so the ball can't lock the correlation onto its own motion
        disc = np.zeros((n, n), np.uint8)
        cv2.circle(disc, (n // 2, n // 2), int(1.6 * D) + 1, 1, -1)
        for w in (a, b):
            w[disc > 0] = float(np.median(w[disc == 0]))
        if min(a[disc == 0].std(), b[disc == 0].std()) < 2.5:
            return None                    # plain background: no texture to measure the camera motion here
        (dx, dy), resp = cv2.phaseCorrelate(a, b, cv2.createHanningWindow((n, n), cv2.CV_32F))
        return (float(dx), float(dy)) if resp > 0.05 and abs(dx) < n / 3 and abs(dy) < n / 3 else None

    def warp(self, img, dx, dy):
        if abs(dx) < 0.5 and abs(dy) < 0.5:
            return img
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)

    def candidates(self, prev, cur, nxt, Dloc, prev2=None, next2=None):
        """Ball-like moving blobs in `cur`: [(x, y, r, conf, colour, length, sure)] in processing pixels.
        prev2/next2 (two frames away) reject things that are still there: balls lying on the floor that only seem
        to move because the camera shakes."""
        gp, gc, gn = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (prev, cur, nxt))
        dxp, dyp = self.shift(gc, gp); dxn, dyn = self.shift(gc, gn)
        self.cam = (-dxp, -dyp)          # how the picture moved from the previous frame to this one
        p2 = self.warp(prev, dxp, dyp); n2 = self.warp(nxt, dxn, dyn)
        d1 = cv2.absdiff(cur, p2).max(axis=2); d2 = cv2.absdiff(cur, n2).max(axis=2)
        far = []                          # aligned frames 2 before / 2 after
        for f in (prev2, next2):
            if f is not None:
                sx, sy = self.shift(gc, cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
                far.append(cv2.cvtColor(self.warp(f, sx, sy), cv2.COLOR_BGR2HSV))
        kd = max(3, int(1.4 * Dloc) | 1)
        near_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd, kd))
        motion = (np.minimum(d1, d2) > 22).astype(np.uint8)
        motion = cv2.dilate(motion, np.ones((3, 3), np.uint8))
        hsv = cv2.cvtColor(cur, cv2.COLOR_BGR2HSV)
        out = []
        masks = []
        if self.mode in ("auto", "orange"):
            strong = cv2.inRange(hsv, np.array(ORANGE[0], np.uint8), np.array(ORANGE[1], np.uint8))
            masks.append(("orange", cv2.inRange(hsv, np.array(ORANGE_BLUR[0], np.uint8),
                                                np.array(ORANGE_BLUR[1], np.uint8)) | strong, strong))
        if self.mode in ("auto", "white"):
            k = max(5, int(3 * Dloc) | 1)
            th = cv2.morphologyEx(hsv[..., 2], cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            masks.append(("white", ((hsv[..., 1] < WHITE_S) & (hsv[..., 2] > WHITE_V) & (th > WHITE_TOP))
                          .astype(np.uint8) * 255, None))
        for col, cm, strong in masks:
            # the same colour within ~0.7 ball of here 2 frames before AND after = something lying still
            still = []
            for fh in far:
                if col == "orange":
                    fm = cv2.inRange(fh, np.array(ORANGE_BLUR[0], np.uint8), np.array(ORANGE_BLUR[1], np.uint8))
                else:
                    fm = ((fh[..., 1] < WHITE_S) & (fh[..., 2] > WHITE_V)).astype(np.uint8) * 255
                still.append(cv2.dilate(fm, near_k))
            m = cm & (motion * 255)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            n, lab, st, cen = cv2.connectedComponentsWithStats(m)
            for i in range(1, n):
                area = st[i, cv2.CC_STAT_AREA]
                if area < max(3, 0.12 * Dloc * Dloc) or area > 12 * Dloc * Dloc:
                    continue
                bw, bh = st[i, 2], st[i, 3]
                if max(bw, bh) > 14 * Dloc:
                    continue
                ys, xs = np.nonzero(lab[st[i, 1]:st[i, 1] + bh, st[i, 0]:st[i, 0] + bw] == i)
                pts = np.stack([xs + st[i, 0], ys + st[i, 1]], 1).astype(np.float32)
                if len(pts) >= 5:
                    (cx, cy), (rw, rh), _ = cv2.minAreaRect(pts)
                    L, Wd = max(rw, rh), min(rw, rh)
                else:
                    cx, cy = cen[i]; L = Wd = max(bw, bh)
                Wd = max(Wd, 1.0)
                if not (0.35 * Dloc <= Wd <= 2.4 * Dloc + 1):
                    continue
                fill = area / max(1.0, L * Wd)
                if fill < 0.45:
                    continue
                if len(still) == 2:
                    sel = lab[st[i, 1]:st[i, 1] + bh, st[i, 0]:st[i, 0] + bw] == i
                    if all(np.mean(sm[st[i, 1]:st[i, 1] + bh, st[i, 0]:st[i, 0] + bw][sel] > 0) > 0.5 for sm in still):
                        continue          # the same thing is there 2 frames before and after: not flying
                size = math.exp(-abs(math.log(Wd / Dloc)))           # 1 when the width matches the ball
                sat = float(hsv[int(cy), int(cx), 1]) if col == "orange" else 255 - float(hsv[int(cy), int(cx), 1])
                conf = 0.45 * size + 0.3 * min(1.0, fill) + 0.25 * min(1.0, sat / 230)
                # 'sure' = unmistakably ball-coloured (sharp orange core); others must not sit on a body part
                sure = strong is not None and np.count_nonzero(strong[st[i, 1]:st[i, 1] + bh, st[i, 0]:st[i, 0] + bw]
                                                               & ((lab[st[i, 1]:st[i, 1] + bh, st[i, 0]:st[i, 0] + bw] == i)
                                                                  * 255).astype(np.uint8)) >= 0.3 * area
                if col == "white":        # a white ball is 'sure' when it is a small, round, solid bright dot
                    sure = L / Wd < 1.6 and 0.6 * Dloc <= Wd <= 1.6 * Dloc + 1 and fill > 0.6
                out.append((float(cx), float(cy), float(Wd / 2), round(conf, 3), col, float(L), bool(sure),
                            self.local_shift(gp, gc, cx, cy, Dloc)))
        return out


def _seg_dist(p, a, b):
    ab = b - a
    t = float(np.clip(np.dot(p - a, ab) / (ab @ ab + 1e-9), 0, 1))
    return float(np.linalg.norm(a + t * ab - p))


def reject_body(cands, kps, sc, ox, oy):
    """Drop candidates on a person: always on the head; for pale/blurred ones (not 'sure') also on the arms, hands,
    legs and torso, where skin, socks and shirt prints look like a blurred ball."""
    if not kps:
        return cands
    out = []
    for c in cands:
        p = np.array([c[0] * sc + ox, c[1] * sc + oy])
        bad = False
        for kp, bh in kps:
            ok = kp[:, 2] >= 0.3
            pts = [kp[j, :2] for j in (0, 1, 2, 3, 4) if ok[j]]
            if pts and np.linalg.norm(p - np.mean(pts, 0)) < 0.075 * bh:
                bad = True; break
            if c[6]:
                continue
            for a, b, r in ((5, 7, 0.045), (7, 9, 0.045), (6, 8, 0.045), (8, 10, 0.045), (11, 13, 0.05),
                            (13, 15, 0.045), (12, 14, 0.05), (14, 16, 0.045)):
                if ok[a] and ok[b] and _seg_dist(p, kp[a, :2], kp[b, :2]) < r * bh:
                    bad = True; break
            if not bad:
                for j, r in ((9, 0.06), (10, 0.06), (15, 0.07), (16, 0.07)):     # hands and feet
                    if ok[j] and np.linalg.norm(p - kp[j, :2]) < r * bh:
                        bad = True; break
            if not bad and all(ok[[5, 6, 11, 12]]):
                torso = np.array([kp[5, :2], kp[6, :2], kp[12, :2], kp[11, :2]], np.float32)
                if cv2.pointPolygonTest(torso, (float(p[0]), float(p[1])), False) >= 0:
                    bad = True
            if bad:
                break
        if not bad:
            out.append(c)
    return out


def bodies_at(t, dense, people):
    """{person id: (keypoints, box height)} at time t: the player (30 fps pose) and everyone else (4 fps
    detections, keypoints interpolated between samples)."""
    out = {}
    k = dense.near(t, 0.05)
    if k is not None:
        out["player"] = (dense.kp[k], float(dense.box[k, 3] - dense.box[k, 1]))
    for tid, kp, bh in people.interp(t):
        out[tid] = (kp, bh)
    return out


def follows_hand(pts, bodies, sc, ox, oy):
    """A trajectory that moves WITH a body part of anyone is not the ball: a hand or the racket (wrists), a shirt
    print (torso centre) or a foot. Test: relative to that body part, the points stay close and nearly still.
    bodies(t) -> {id: (kp, bh)}."""
    refs = {}
    for q in pts:
        p = np.array([q[1] * sc + ox, q[2] * sc + oy])
        for pid, (kp, bh) in bodies(q[0]).items():
            ok = kp[:, 2] >= cc.MINC
            parts = {"lhand": [cc.LWR], "rhand": [cc.RWR], "lfoot": [cc.LAN], "rfoot": [cc.RAN],
                     "torso": [5, 6, 11, 12]}
            for name, idx in parts.items():
                if all(ok[idx]):
                    refs.setdefault((pid, name), []).append((q[0], p - kp[idx, :2].mean(0), bh))
    for (pid, name), rel in refs.items():
        if len(rel) < max(3, 0.6 * len(pts)):
            continue
        T = np.array([r[0] for r in rel]); R = np.array([r[1] for r in rel]); bh = float(np.median([r[2] for r in rel]))
        lim = 0.25 * bh if name != "torso" else 0.35 * bh
        v = np.linalg.norm(np.diff(R, axis=0), axis=1) / np.maximum(1e-3, np.diff(T))
        # a flying ball moves >= ~2 m/s relative to the body (>1 body height/s); a print or the racket hand doesn't
        if np.median(np.linalg.norm(R, axis=1)) < lim and np.median(v) < 0.8 * bh:
            return True
    return False


def on_floor(pts, bodies, sc, ox, oy, table):
    """Most points below everyone's knees and off the table: a ball rolling on / lying on the floor (it seems to
    move when the camera does), not play."""
    low = n = 0
    for q in pts:
        knees = [kp[j, 1] for kp, bh in bodies(q[0]).values() for j in (13, 14) if kp[j, 2] >= cc.MINC]
        if not knees:
            continue
        n += 1
        p = (q[1] * sc + ox, q[2] * sc + oy)
        sh = cc.table_at(table, q[0])
        if p[1] > max(knees) and not (sh and cc.in_poly(sh["polygon"], p, 4)):
            low += 1
    return n >= 3 and low / n > 0.7


def tracklets(dets, D):
    """Smooth pieces of flight. dets: [(t, [cand])] per consecutive frame (processing px). A seed is three
    candidates in frames i < j < k (at most one frame skipped between them) on a nearly straight, evenly spaced line
    at ball speed; it is grown forward and backward while the next candidate sits where constant velocity puts it.
    A bounce or a hit breaks the line, so each tracklet is one smooth piece; link() joins them.
    Returns lists of points (t, x, y, r, conf, colour, sure)."""
    n = len(dets)
    used = [set() for _ in range(n)]
    C = [cs for _, cs in dets]
    T = [t for t, _ in dets]

    def tol(v, gap):
        return 1.2 * D + 0.25 * np.linalg.norm(v) * gap

    def find(i, pred, v, gap):
        best = None
        for ci, c in enumerate(C[i]):
            if ci in used[i]:
                continue
            d = math.hypot(c[0] - pred[0], c[1] - pred[1])
            if d <= tol(v, gap) and (best is None or d < best[0]):
                best = (d, ci)
        return best

    seeds = []
    for i in range(n):
        for ai, ca in enumerate(C[i]):
            for j in (i + 1, i + 2):
                if j >= n:
                    continue
                for bi, cb in enumerate(C[j]):
                    v = np.array([(cb[0] - ca[0]) / (j - i), (cb[1] - ca[1]) / (j - i)])
                    sp = np.linalg.norm(v)
                    if not (0.3 * D <= sp <= 40 * D):
                        continue
                    for k in (j + 1, j + 2):
                        if k >= n or k - i > 3:
                            continue
                        pred = (cb[0] + v[0] * (k - j), cb[1] + v[1] * (k - j))
                        for ki, ck in enumerate(C[k]):
                            d = math.hypot(ck[0] - pred[0], ck[1] - pred[1])
                            if d <= tol(v, k - j):
                                q = (d / tol(v, k - j) - 0.3 * (ca[6] + cb[6] + ck[6]) / 3
                                     - 0.2 * (ca[3] + cb[3] + ck[3]) / 3)
                                seeds.append((q, (i, ai), (j, bi), (k, ki)))
    seeds.sort(key=lambda s: s[0])
    out = []
    for q, *trip in seeds:
        if any(ci in used[i] for i, ci in trip):
            continue
        pts = list(trip)
        for i, ci in pts:
            used[i].add(ci)
        for direction in (1, -1):
            while True:
                seq = pts if direction == 1 else pts[::-1]
                (i1, c1), (i0, c0) = seq[-1], seq[-2]
                p1, p0 = C[i1][c1], C[i0][c0]
                v = np.array([(p1[0] - p0[0]) / (i1 - i0), (p1[1] - p0[1]) / (i1 - i0)])
                got = None
                for gap in (1, 2):
                    i2 = i1 + direction * gap
                    if not 0 <= i2 < n:
                        break
                    f = find(i2, (p1[0] + v[0] * gap, p1[1] + v[1] * gap), v, gap)
                    if f:
                        got = (i2, f[1])
                        break
                if got is None:
                    break
                used[got[0]].add(got[1])
                if direction == 1:
                    pts.append(got)
                else:
                    pts.insert(0, got)
        out.append([(T[i],) + tuple(C[i][ci][:5]) + (C[i][ci][6], C[i][ci][7]) for i, ci in pts])
    # a fast ball close to the camera may be in view for only 2 frames: accept a pair of unmistakably
    # ball-coloured ('sure') blobs in consecutive frames at ball speed
    for i in range(n - 1):
        for ai, ca in enumerate(C[i]):
            if ai in used[i] or not ca[6]:
                continue
            for bi, cb in enumerate(C[i + 1]):
                if bi in used[i + 1] or not cb[6]:
                    continue
                d = math.hypot(cb[0] - ca[0], cb[1] - ca[1])
                if 1.5 * D <= d <= 40 * D and 0.5 < (cb[2] + 1e-6) / (ca[2] + 1e-6) < 2:
                    used[i].add(ai); used[i + 1].add(bi)
                    out.append([(T[i],) + tuple(ca[:5]) + (ca[6], ca[7]), (T[i + 1],) + tuple(cb[:5]) + (cb[6], cb[7])])
                    break
    return out


def moving(pts, D, cam=None):
    """Tracklet that really travels (not a blob creeping or shaking in place, and not something lying still while
    the camera pans: its motion must differ from the picture's own shift). Returns (ok, score)."""
    if len(pts) < 2 or (len(pts) == 2 and not (pts[0][6] and pts[1][6])):
        return False, 0.0
    P = np.array([[p[1], p[2]] for p in pts])
    if len(pts) >= 3:
        rel = []
        for a, b in zip(pts, pts[1:]):
            c = b[7] if len(b) > 7 and b[7] is not None else (cam or {}).get(b[0], (0.0, 0.0))
            g = max(1.0, round((b[0] - a[0]) * 60) / round(max(1e-3, pts[1][0] - pts[0][0]) * 60))
            rel.append(math.hypot(b[1] - a[1] - c[0] * g, b[2] - a[2] - c[1] * g))
        if np.median(rel) < 0.6 * D:
            return False, 0.0
    span = float(np.linalg.norm(P[-1] - P[0]))
    if span < 2.0 * D:
        return False, 0.0
    if len(pts) >= 3 and len(_places(P, 0.5 * D)) <= 2:
        # two fixed objects detected in turn look like a fast flight (Nov 2026 test, match 10 track 0 alternated
        # between (463,290) and (405,444): "4,942 px/s"); a real flight never revisits the same 2 spots
        return False, 0.0
    steps = np.linalg.norm(np.diff(P, axis=0), axis=1)
    if np.median(steps) < 0.3 * D:
        return False, 0.0
    conf = float(np.mean([p[4] for p in pts]))
    sure = float(np.mean([p[6] for p in pts]))
    return True, (min(1.0, len(pts) / 8) * 0.5 + 0.3 * conf + 0.2 * sure) * (0.6 if len(pts) == 2 else 1.0)


def _places(P, r):
    """Distinct positions among points P (greedy clusters of radius r)."""
    out = []
    for p in P:
        if not any(math.hypot(p[0] - q[0], p[1] - q[1]) <= r for q in out):
            out.append(p)
    return out


def _vel(pts, first):
    """Velocity (px/s) from the first or last up-to-4 points of a tracklet."""
    q = pts[:4] if first else pts[-4:]
    if len(q) < 2:
        return np.zeros(2)
    t = np.array([p[0] for p in q]); x = np.array([p[1] for p in q]); y = np.array([p[2] for p in q])
    if np.ptp(t) <= 0:
        return np.zeros(2)
    return np.array([np.polyfit(t, x, 1)[0], np.polyfit(t, y, 1)[0]])


def _fit(pts, n=6):
    """Constant-acceleration fit (x and y quadratic in t, linear with < 4 points) over up to n points: in the
    picture a flying ball's path between two contacts is close to a parabola (gravity, slight perspective)."""
    q = pts[-n:] if len(pts) > n else pts
    t = np.array([p[0] for p in q]); x = np.array([p[1] for p in q]); y = np.array([p[2] for p in q])
    deg = 2 if len(q) >= 4 and np.ptp(t) > 0 else 1
    if len(q) < 2 or np.ptp(t) <= 0:
        return None
    return np.polyfit(t, x, deg), np.polyfit(t, y, deg)


def _at(fit, t):
    return float(np.polyval(fit[0], t)), float(np.polyval(fit[1], t))


def merge_smooth(tracklets, D, max_gap=0.25):
    """Join pieces of ONE flight that the tracker broke (the ball blurred out or passed behind something): B
    starts within max_gap s after A ends, A's path carried forward lands on B's first points AND B's path carried
    back lands on A's last points. No contact happened in between, so it is one piece (no event at the join)."""
    trs = sorted(tracklets, key=lambda p: p[0][0])
    changed = True
    while changed:
        changed = False
        for i, a in enumerate(trs):
            fa = _fit(a)
            if fa is None:
                continue
            for j, b in enumerate(trs):
                gap = b[0][0] - a[-1][0]
                if i == j or not (0 < gap <= max_gap) or len(b) < 2:
                    continue
                fb = _fit(b[:6])
                if fb is None:
                    continue
                v = math.hypot(*np.subtract(_at(fa, a[-1][0]), _at(fa, a[-1][0] - 1 / 60))) * 60
                tol = 1.5 * D + 0.08 * v * gap
                fwd = all(math.hypot(*np.subtract(_at(fa, q[0]), (q[1], q[2]))) <= tol for q in b[:2])
                back = all(math.hypot(*np.subtract(_at(fb, q[0]), (q[1], q[2]))) <= tol for q in a[-2:])
                if fwd and back:
                    trs[i] = a + b
                    del trs[j]
                    changed = True
                    break
            if changed:
                break
    return trs


def fill_gaps(points, frame_times, max_gap=0.25):
    """Frames inside one smooth piece where the ball wasn't seen (blur): positions on the local parabola through
    the neighbouring points. Returns [[t, x, y, r]] (never extrapolated past the ends)."""
    if len(points) < 2:
        return []
    T = [p[0] for p in points]
    have = set(round(t, 4) for t in T)
    out = []
    import bisect
    for t in frame_times:
        if round(t, 4) in have or not (T[0] < t < T[-1]):
            continue
        k = bisect.bisect_left(T, t)
        if T[k] - T[k - 1] > max_gap:
            continue
        near = points[max(0, k - 3):k + 3]
        f = _fit(near, n=6)
        if f is None:
            continue
        x, y = _at(f, t)
        out.append([round(t, 4), round(x, 1), round(y, 1), round((points[k - 1][3] + points[k][3]) / 2, 1)])
    return out


def link(tracklets, D, max_gap=0.12):
    """Join tracklets into flights: the end of A and the start of B within max_gap s and within reach of the
    ball's speed. Returns [[tracklet, ...]] in time order."""
    trs = sorted(tracklets, key=lambda p: p[0][0])
    nxt, has_prev = {}, set()
    cands = []
    for i, a in enumerate(trs):
        va = np.linalg.norm(_vel(a, False))
        for j, b in enumerate(trs):
            gap = b[0][0] - a[-1][0]
            if i == j or not (0 < gap <= max_gap):
                continue
            vb = np.linalg.norm(_vel(b, True))
            d = math.hypot(b[0][1] - a[-1][1], b[0][2] - a[-1][2])
            reach = 1.5 * D + 1.2 * (va + vb) * gap
            if d <= reach:
                cands.append((d / reach + gap / max_gap, i, j))
    for _, i, j in sorted(cands):
        if i in nxt or j in has_prev:
            continue
        nxt[i] = j
        has_prev.add(j)
    chains = []
    for i in range(len(trs)):
        if i in has_prev:
            continue
        ch = [trs[i]]
        while i in nxt:
            i = nxt[i]
            ch.append(trs[i])
        chains.append(ch)
    return chains


def _event(t, x, y, vin, vout, poly_at, people_near):
    on_table = poly_at(t, (x, y))
    near = people_near(t, (x, y), 0.25)
    sp = max(np.linalg.norm(vin), np.linalg.norm(vout), 1e-6)
    # a bounce kicks the image vertical velocity upward (the ball's fall turns into a rise); the motion away from /
    # towards the camera is unchanged, so this holds for side and end views. Seen end-on, the far player's hands are
    # over the table in the picture, so only a hand very close by makes it a hit.
    kick_up = (vout[1] - vin[1]) < -0.3 * sp
    if on_table and kick_up and not people_near(t, (x, y), 0.12):
        kind = "bounce"
    else:
        kind = "hit" if near else "turn"
    return {"t": round(float(t), 4), "x": round(float(x), 1), "y": round(float(y), 1), "kind": kind,
            "v_in": [round(float(v), 1) for v in vin], "v_out": [round(float(v), 1) for v in vout],
            "on_table": bool(on_table), "near_person": bool(near)}


def chain_events(chain, poly_at, people_near, fps):
    """Events along one flight: where one tracklet hands over to the next, and sharp kinks inside a tracklet
    (a bounce seen end-on can be gentle enough to stay in one piece). 'bounce' (on the table, vertical velocity
    kicked upward), 'hit' (next to someone's hand) or 'turn' (anything else)."""
    out = []
    for a, b in zip(chain, chain[1:]):
        vin, vout = _vel(a, False), _vel(b, True)
        t, x, y = a[-1][0], a[-1][1], a[-1][2]
        if b[0][2] > y:                       # the lowest point in the picture is where it touched
            t, x, y = b[0][0], b[0][1], b[0][2]
        out.append(_event(t, x, y, vin, vout, poly_at, people_near))
    k = 3
    for piece in chain:
        if len(piece) < 2 * k + 1:
            continue
        T = np.array([p[0] for p in piece]); X = np.array([p[1] for p in piece]); Y = np.array([p[2] for p in piece])
        best = []
        for i in range(k, len(piece) - k):
            tb, ta = T[i - k:i + 1], T[i:i + k + 1]
            if tb[-1] - tb[0] > 6 / fps or ta[-1] - ta[0] > 6 / fps:
                continue
            vb = np.array([np.polyfit(tb, X[i - k:i + 1], 1)[0], np.polyfit(tb, Y[i - k:i + 1], 1)[0]])
            va = np.array([np.polyfit(ta, X[i:i + k + 1], 1)[0], np.polyfit(ta, Y[i:i + k + 1], 1)[0]])
            sp = max(np.linalg.norm(va), np.linalg.norm(vb), 1e-6)
            # inside a smooth piece only an upward kick (bounce) or a sharp turn at someone's hand counts; a gentle
            # downward bend is gravity
            if (va[1] - vb[1]) < -0.3 * sp or (np.linalg.norm(va - vb) > 0.6 * sp and people_near(T[i], (X[i], Y[i]), 0.25)):
                best.append((np.linalg.norm(va - vb) / sp, i, vb, va))
        chosen = []
        for r in sorted(best, key=lambda r: -r[0]):
            if all(abs(r[1] - c[1]) > 4 for c in chosen):
                chosen.append(r)
        for _, i, vb, va in chosen:
            if all(abs(e["t"] - T[i]) > 3 / fps for e in out):
                out.append(_event(T[i], X[i], Y[i], vb, va, poly_at, people_near))
    out.sort(key=lambda e: e["t"])
    return out


HELD_CONF = 0.4         # model mode: a detection this sure is the ball even when it isn't flying


def held_chains(dets, D, near, hand_near=None, fixture=None):
    """Model mode: confident detections the flight tracking left out -- a ball in a hand before a serve, being
    tossed, a short or broken flight. Linked over neighbouring frames (gap <= 2, within reach of a slow ball); chains
    of >= 3 points are kept. near(t) -> flight points at t (those are not repeated here).
    hand_near(t, (x, y)) -> True when someone's hand is close; fixture(t, (x, y)) -> True on a fixed spot of the room
    (both optional). With them, a chain is kept only if it travels (>= 2 ball diameters: a toss, a slow ball) or stays
    with a hand for at least half its points, and it never sits on a fixed spot. Nov 2026 test: 53-87% of the "found"
    frames were held chains, mostly a door lock, a spare ball on the floor or a spectator's shoe.
    dets: [(t, [cand])] in the same pixels as D. Returns lists of points like tracklets()."""
    chains, open_ = [], []
    for i, (t, cs) in enumerate(dets):
        fl = near(t)
        cs = [c for c in cs if c[3] >= HELD_CONF and all(math.hypot(c[0] - x, c[1] - y) > 1.5 * D for x, y in fl)]
        used = set()
        for ch in sorted(open_, key=lambda c: -len(c)):
            j, q = ch[-1]
            if i - j > 2:
                continue
            best = None
            for k, c in enumerate(cs):
                d = math.hypot(c[0] - q[1], c[1] - q[2])
                if k not in used and d <= 3 * D + 8 * D * (i - j) and (best is None or d < best[0]):
                    best = (d, k)
            if best:
                used.add(best[1]); c = cs[best[1]]
                ch.append((i, (t,) + tuple(c[:5]) + (c[6], c[7])))
        for k, c in enumerate(cs):
            if k not in used:
                ch = [(i, (t,) + tuple(c[:5]) + (c[6], c[7]))]; chains.append(ch); open_.append(ch)
        open_ = [ch for ch in open_ if i - ch[-1][0] <= 2]
    out = []
    for ch in chains:
        pts = [q for _, q in ch]
        if len(pts) < 3:
            continue
        span = max(math.hypot(q[1] - pts[0][1], q[2] - pts[0][2]) for q in pts)
        if span < D and pts[-1][0] - pts[0][0] > 1.0:   # never moves for over a second: part of the room, not
            continue                                        # a ball in a hand (that moves with the hand)
        if fixture is not None and sum(fixture(q[0], (q[1], q[2])) for q in pts) > 0.3 * len(pts):
            continue
        if hand_near is not None and span < 2 * D and sum(hand_near(q[0], (q[1], q[2])) for q in pts) < 0.5 * len(pts):
            continue                                        # still, and in nobody's hand: not a ball in play
        out.append(pts)
    return out


def fixtures_in(dets, D, share=0.5):
    """Model mode: spots (processing px) with a detection in at least `share` of a stretch's frames that never
    move -- a sign, a lamp, a ball lying in a corner. A ball held before a serve moves with the hand. Needs >= 30
    frames (half a second) to judge."""
    if len(dets) < 30:
        return []
    cell = max(2.0, 0.8 * D)
    count = {}
    for _, cs in dets:
        seen = set()
        for c in cs:
            k = (int(c[0] // cell), int(c[1] // cell))
            if k not in seen:
                seen.add(k); count[k] = count.get(k, 0) + 1
    out = []
    for (i, j), n in count.items():
        near = sum(count.get((i + a, j + b), 0) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0))
        if n >= share * len(dets) or (n + near >= 1.2 * len(dets) and n >= 0.3 * len(dets)):
            out.append(((i + 0.5) * cell, (j + 0.5) * cell))
    return out


def windows_from_activity(run, t0, t1, min_speed=0.8, pad=0.5, wrist=10):
    """Stretches around every movement of the player's racket hand faster than min_speed body heights/s (smoothed
    over 3 frames): strokes of any kind, not the walks and pauses between points. Quiet strokes the stroke finder
    missed (blocks, pushes, swings towards the camera: ~0.8-1.1 vs its 1.5) are in here, so strokes_ball.py can find
    them from the ball. On a 3-minute club video: 109 of 175 s, all 6 hand-checked missed strokes covered."""
    d = cc.Dense(run)
    if len(d.t) < 3:
        return []
    w = np.array([p if p is not None else (np.nan, np.nan) for p in (d.point(t, wrist, 0.02) for t in d.t)], float)
    h = np.maximum(1.0, d.box[:, 3] - d.box[:, 1])
    sp = np.nan_to_num(np.r_[0.0, np.linalg.norm(np.diff(w, axis=0), axis=1) / np.maximum(1e-3, np.diff(d.t)) / h[1:]])
    sm = np.convolve(sp, np.ones(3) / 3, mode="same")
    out = []
    for i in range(1, len(sm) - 1):
        if sm[i] >= min_speed and sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1]:
            a, b = max(t0, d.t[i] - pad), min(t1, d.t[i] + pad)
            if out and a <= out[-1][1]:
                out[-1][1] = max(out[-1][1], b)
            elif b > a:
                out.append([a, b])
    return out


def union(*lists):
    ws = sorted(w for l in lists for w in l)
    out = []
    for a, b in ws:
        if out and a <= out[-1][1] + 0.2:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def windows_from_strokes(run, pad, t0, t1):
    strokes = cc.load_json(Path(run) / "strokes.json", []) or []
    ws = []
    for s in strokes:
        a, b = max(t0, s["t"] - pad), min(t1, s["t"] + pad)
        if b <= a:
            continue
        if ws and a <= ws[-1][1] + 0.2:
            ws[-1][1] = max(ws[-1][1], b)
        else:
            ws.append([a, b])
    return ws


# ---------------------------------------------------------------- whole-video helpers (model mode)

def _orig(c, sc, ox, oy):
    """A candidate from processing to original pixels (position, radius, length, local camera shift)."""
    ls = c[7]
    return (c[0] * sc + ox, c[1] * sc + oy, c[2] * sc, c[3], c[4], c[5] * sc, c[6],
            None if ls is None else (ls[0] * sc, ls[1] * sc), c[8] if len(c) > 8 else None)


def triplet_frames(video, start, end, rate, every, scale=1.0, W=None, H=None, crop=None):
    """(t, before, frame, after) around every `every`-th frame from start to end at `rate` fps. ffmpeg's select
    filter passes only those 3 of every `every` frames, so a sparse scan doesn't pay for converting the rest.
    crop = (x0, y0, w, h) in original pixels, applied before scaling."""
    import subprocess, tempfile
    w, h = int(W), int(H)
    vf = [f"fps={rate}", f"select=lt(mod(n\\,{every})\\,3)"]
    if crop and tuple(crop) != (0, 0, w, h):
        x0, y0, w, h = [int(v) for v in crop]
        w, h = w // 2 * 2, h // 2 * 2
        vf.append(f"crop={w}:{h}:{x0}:{y0}")
    ow, oh = int(round(w * scale / 2) * 2), int(round(h * scale / 2) * 2)
    if (ow, oh) != (w, h):
        vf.append(f"scale={ow}:{oh}:flags=area")
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{max(0.0, start):.3f}", "-to", f"{end:.3f}",
           "-protocol_whitelist", "file,pipe", "-i", str(video), "-an", "-sn", "-dn", "-map", "0:v:0",
           "-vf", ",".join(vf), "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    err = tempfile.TemporaryFile()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, bufsize=ow * oh * 3)
    k, trip = 0, []
    try:
        while True:
            buf = proc.stdout.read(ow * oh * 3)
            if len(buf) < ow * oh * 3:
                break
            trip.append(np.frombuffer(buf, np.uint8).reshape(oh, ow, 3))
            if len(trip) == 3:
                n = (k // 3) * every + 1
                yield round(start + n / rate, 4), trip[0], trip[1], trip[2]
                trip = []
            k += 1
    finally:
        proc.kill(); proc.wait(); err.close()


def table_sure(table, t0, t1):
    """A table outline worth trusting in [t0, t1]: 4 real corners and a confident set-up (table.py conf >= 0.6)."""
    return any(s_.get("polygon") and s_["t1"] >= t0 and s_["t0"] <= t1 and (s_.get("conf") or 0) >= 0.6
               and s_.get("corners_visible", 0) >= 4 for s_ in (table or {}).get("shots") or [])


def model_crop(area, W, H, zoom, S=1280, step=1232):
    """The part of the picture the model searches: the whole picture, or -- when the play area (table + players,
    roi_for) needs fewer of the model's 1280-px tiles -- a crop around it, widened to fill the tiles it uses. Nov 2026
    test, match 22 (720p, ball 9 px -> 1.54x): the play area fits one tile instead of two, i.e. half the run time,
    and all 200 flight points of 180-260 s lie inside it."""
    def ntiles(n):
        return 1 if n <= S else int(math.ceil((n - S) / step)) + 1

    def span(a0, a1, full):
        need = ntiles((a1 - a0) * zoom)
        if need >= ntiles(full * zoom):
            return 0, int(full)
        L = int(min(full, (S - 4 + (need - 1) * step) / zoom)) // 2 * 2
        x0 = int(min(max(0.0, (a0 + a1) / 2 - L / 2), full - L))
        return x0, L
    x0, w = span(area[0], area[0] + area[2], W)
    y0, h = span(area[1], area[1] + area[3], H)
    return (x0, y0, w, h)


def setup_of(table, t):
    """Index of the camera set-up (table.json shot) at time t; -1 = none (fixtures are then pooled over the video)."""
    best = None
    for i, s_ in enumerate((table or {}).get("shots") or []):
        if s_["t0"] - 0.05 <= t <= s_["t1"] + 0.05:
            return i
        d = min(abs(t - s_["t0"]), abs(t - s_["t1"]))
        if best is None or d < best[0]:
            best = (d, i)
    return best[1] if best and best[0] < 2.0 else -1


def fixture_map(frames, D, table, share=0.03, min_n=6, still_share=0.6, block=None):
    """Spots of the room the model takes for a ball, pooled over WHOLE camera set-ups (not per search window):
    a cell (0.5 ball) whose 3x3 neighbourhood holds a detection in >= `share` of the set-up's sampled frames
    (and >= min_n), with the detections there nearly still (>= still_share of them have a detection within 0.3 ball
    in the next or previous sampled frame) and tightly placed. Nov 2026 test: door locks, door handles, a spare ball
    on the floor, yellow wall dots and a seated spectator's shoe were 17-62% of the found positions; per window they
    were seen in too few frames to count, over the video they are always there. A ball held for a serve moves with
    the hand and sits at a different spot each serve.
    frames: [(t, [cand])] in original px, spread evenly over time (the scan) or every searched frame.
    block (s): also split each set-up into blocks of that length (a camera nudged without a new set-up moves the
    fixtures: match 11, the door lock sat 36 px further right in 0-10 s and 750-780 s).
    Returns {set-up index (or (set-up, block)): [(x, y, share)]}."""
    cell = max(1.5, 0.5 * D)
    by_setup = {}
    for t, cs in frames:
        k = setup_of(table, t)
        by_setup.setdefault(k if block is None else (k, int(t // block)), []).append((t, cs))
    out = {}
    for su, fr in by_setup.items():
        N = len(fr)
        if N < 20:
            continue
        cnt = {}
        for t, cs in fr:
            seen = set()
            for c in cs:
                if c[3] < 0.3:
                    continue
                i, j = int(c[0] // cell), int(c[1] // cell)
                for a in (-1, 0, 1):
                    for b in (-1, 0, 1):
                        seen.add((i + a, j + b))
            for k in seen:
                cnt[k] = cnt.get(k, 0) + 1
        need = max(min_n, share * N)
        cand_cells = sorted(((n, k) for k, n in cnt.items() if n >= need), reverse=True)
        spots = []
        for n, (i, j) in cand_cells:
            cx, cy = (i + 0.5) * cell, (j + 0.5) * cell
            if any(math.hypot(cx - x, cy - y) < 1.5 * D for x, y, _ in spots):
                continue
            pts, still = [], 0
            for k, (t, cs) in enumerate(fr):
                here = [c for c in cs if c[3] >= 0.3 and math.hypot(c[0] - cx, c[1] - cy) <= 1.5 * cell]
                if not here:
                    continue
                c = max(here, key=lambda c: c[3])
                pts.append((c[0], c[1]))
                nb = [fr[k + d][1] for d in (-1, 1) if 0 <= k + d < N]
                if any(math.hypot(o[0] - c[0], o[1] - c[1]) <= 0.3 * D for cs2 in nb for o in cs2):
                    still += 1
            if len(pts) < need or still < still_share * len(pts):
                continue
            P = np.array(pts)
            if float(np.median(np.linalg.norm(P - np.median(P, 0), axis=1))) > 0.4 * D:
                continue
            mx, my = np.median(P, 0)
            spots.append((float(mx), float(my), round(len(pts) / N, 3)))
        if spots:
            out[su] = spots
    return out


def at_fixture(fixtures, table, D, r=1.0, block=None):
    """f(t, (x, y)) -> True within r ball diameters of a fixed spot of that camera set-up (and time block)."""
    def f(t, p):
        k = setup_of(table, t)
        for x, y, _ in list(fixtures.get(k, ())) + list(fixtures.get((k, int(t // block)), ()) if block else ()):
            if math.hypot(p[0] - x, p[1] - y) < r * D:
                return True
        return False
    return f


FIX_BLOCK, FIX_BLOCK_SHARE = 120.0, 0.10       # per 2-minute block: a spot there >= 10% of the time


def measured_ball_px(frames, fixed, min_n=30):
    """The ball's diameter (original px) from the model's own confident boxes away from fixed spots (the model's
    boxes fit the ball: Nov 2026, 8-10.6 px in the white hall), or None with too few."""
    d = [2 * c[2] for t, cs in frames for c in cs if c[3] >= 0.5 and not fixed(t, (c[0], c[1]))]
    return float(np.median(d)) if len(d) >= min_n else None


def play_stretches(frames, D, fixed, gap=2.5, before=1.5, after=1.0, min_live=2, t0=0.0, t1=None):
    """Stretches of play from the sparse scan: samples with a confident detection that is not on a fixed spot and
    not still (no detection within 0.5 ball at the next or previous sample, ~0.25 s away: a ball in play has moved
    far). Live samples <= gap s apart form one stretch (>= min_live samples), padded for the serve before and the
    last bounce after. Returns (stretches, number of live samples)."""
    live = []
    for k, (t, cs) in enumerate(frames):
        nb = [frames[k + d][1] for d in (-1, 1) if 0 <= k + d < len(frames)]
        for c in cs:
            if c[3] < 0.4 or fixed(t, (c[0], c[1])):
                continue
            if any(math.hypot(o[0] - c[0], o[1] - c[1]) <= 0.5 * D for cs2 in nb for o in cs2):
                continue
            live.append(t)
            break
    out, cur = [], []
    for t in live:
        if cur and t - cur[-1] > gap:
            if len(cur) >= min_live:
                out.append([cur[0], cur[-1]])
            cur = []
        cur.append(t)
    if len(cur) >= min_live:
        out.append([cur[0], cur[-1]])
    t1 = t1 if t1 is not None else float("inf")
    return [[max(t0, a - before), min(t1, b + after)] for a, b in out if min(t1, b + after) > max(t0, a - before)],         len(live)


def _qfit(T, Y):
    deg = 2 if len(T) >= 4 else 1
    c = np.polyfit(T, Y, deg)
    return c, float(np.sum((np.polyval(c, T) - Y) ** 2))


def trajectory_bounces(pts, D, half=0.3, ratio_max=0.5):
    """Bounces from the shape of one flight (fix 7 of the Nov 2026 ball root-cause report): around each candidate
    breakpoint (a point, or a gap <= 0.15 s where blur hid the ball), two parabolas -- before and after -- must
    fit the picture path much better than one (residual ratio < ratio_max), and the vertical image velocity must
    kick upward (falling or level before, rising after). Works where the joins between tracked pieces don't line
    up with the bounce. pts: [(t, x, y, ...)] in time order (one flight chain).
    Returns [(t, x, y, v_in, v_out, ratio)]."""
    if len(pts) < 6:
        return []
    T = np.array([p[0] for p in pts], float); X = np.array([p[1] for p in pts], float)
    Y = np.array([p[2] for p in pts], float)
    n, out = len(T), []
    dt = float(np.median(np.diff(T))) if n > 1 else 1 / 30
    for k in range(2, n - 2):
        for shared in (True, False):            # breakpoint AT point k, or in the gap between k-1 and k
            if not shared and not (1.5 * dt < T[k] - T[k - 1] <= 0.15):
                continue                           # no real gap here (the shared case covers it), or too long
            tb = T[k] if shared else 0.5 * (T[k - 1] + T[k])
            L = [i for i in range(n) if tb - half <= T[i] <= tb and (i <= k if shared else i < k)]
            R = [i for i in range(n) if tb <= T[i] <= tb + half and i >= k]
            if len(L) < 3 or len(R) < 3:
                continue
            U = sorted(set(L) | set(R))
            (cyl, el), (cyr, er) = _qfit(T[L], Y[L]), _qfit(T[R], Y[R])
            (cxl, exl), (cxr, exr) = _qfit(T[L], X[L]), _qfit(T[R], X[R])
            _, e1 = _qfit(T[U], Y[U])
            _, e1x = _qfit(T[U], X[U])
            one, two = e1 + e1x, el + er + exl + exr
            if one < (0.35 * D) ** 2 * len(U):    # one parabola already fits within the measuring noise
                continue
            ratio = two / max(one, 1e-9)
            if ratio >= ratio_max:
                continue
            if not shared:                         # the bounce time: where the two vertical paths meet
                ts = np.linspace(T[k - 1], T[k], 7)
                tb = float(ts[np.argmin(np.abs(np.polyval(cyl, ts) - np.polyval(cyr, ts)))])
            vin = np.array([np.polyval(np.polyder(cxl), tb), np.polyval(np.polyder(cyl), tb)])
            vout = np.array([np.polyval(np.polyder(cxr), tb), np.polyval(np.polyder(cyr), tb)])
            sp = max(np.linalg.norm(vin), np.linalg.norm(vout), 1e-6)
            if not (vout[1] - vin[1] < -0.3 * sp and vin[1] > -0.15 * sp):
                continue
            if shared:
                x, y = X[k], Y[k]
            else:
                x, y = float(np.polyval(cxl, tb)), float(max(np.polyval(cyl, tb), np.polyval(cyr, tb)))
            out.append((float(tb), float(x), float(y), vin, vout, ratio))
    keep = []                                      # the best-fitting breakpoint per bounce
    for b in sorted(out, key=lambda b: b[5]):
        if all(abs(b[0] - c[0]) > 0.1 for c in keep):
            keep.append(b)
    return sorted(keep, key=lambda b: b[0])


def _ser(c):
    return [round(c[0], 1), round(c[1], 1), round(c[2], 2), c[3], c[4], round(c[5], 1), int(bool(c[6])),
            None if c[7] is None else [round(c[7][0], 2), round(c[7][1], 2)],
            None if len(c) < 9 or c[8] is None else [None if v is None else round(v, 1) for v in c[8]]]


def _deser(c):
    return (c[0], c[1], c[2], c[3], c[4], c[5], bool(c[6]), None if c[7] is None else tuple(c[7]),
            None if c[8] is None else tuple(c[8]))


def detect_window(video, w0, w1, fps, vfps, Dorig, roi, mdet, mode, table, dense, fixed_px, W, H, crop_area=None):
    """Candidates in every frame of one search window: [(t, [cand in ORIGINAL px])], {t: camera shift (orig px)}."""
    sc_down = float(np.clip(9.0 / Dorig, 0.2, 1.0))          # processing scale: ball ~9 px
    if mdet:                                                   # the model's training scale (it may enlarge)
        # at most 1.6x: enlarging more adds no detail but multiplies the tiles (12 a frame at 2.5x); the same
        # accuracy on the unseen test videos at 1.6x (31/50 found, 8 false alarms)
        sc_down = float(np.clip(mdet.ball_px / Dorig, 0.15, 1.6))
    D = Dorig * sc_down
    det = Detector(mode, D)
    if mdet and crop_area:
        roi = model_crop(crop_area, W, H, sc_down)
    ox, oy = roi[0], roi[1]
    sc = 1 / sc_down                                           # processing px -> original px
    buf, dets, cam = [], [], {}
    for t, im in cc.frames(video, w0, w1, fps=None if fps >= vfps - 0.5 else fps, scale=sc_down, crop=roi,
                           W=W, H=H):
        buf.append((t, im.copy()))
        if len(buf) < 5:                 # the first/last 2 frames of a window are not searched
            continue
        (tq, iq), (tp, ip), (tc, ic), (tn, inx), (tr_, ir) = buf[-5:]
        if mdet:                             # three-frame model: the frames ~1/30 s away (2 apart at 60 fps)
            far = int(round(fps * mdet.step_s)) >= 2
            cands = mdet.candidates(det, ip, ic, D, iq if far else ip, ir if far else inx)
        else:
            Dl = (expected_ball_px(table, dense, tc) or Dorig) * sc_down if fixed_px is None else D
            cands = det.candidates(ip, ic, inx, Dl, iq, ir)
        cam[tc] = (det.cam[0] * sc, det.cam[1] * sc)
        dets.append((tc, [_orig(c, sc, ox, oy) for c in cands]))
        buf.pop(0)
    return dets, cam


def scan_video(video, s0, s1, fps, scan_fps, Dorig, mdet, W, H, area=None):
    """Pass 1 of the whole-video search (model mode): the model on one frame (+ its neighbours) every
    1/scan_fps s over the whole video (area: the play area when the table is sure, else the whole picture).
    Returns [(t, [cand in original px])]."""
    every = max(3, int(round(fps / scan_fps)))
    zoom = float(np.clip(mdet.ball_px / Dorig, 0.15, 1.6))
    crop = model_crop(area, W, H, zoom) if area else (0, 0, W, H)
    det = Detector("auto", mdet.ball_px)
    out, last = [], s0
    for t, b, c, n in triplet_frames(video, s0, s1, fps, every, zoom, W, H, crop):
        cands = mdet.candidates(det, b, c, mdet.ball_px, b, n)
        out.append((t, [_orig(x, 1 / zoom, crop[0], crop[1]) for x in cands]))
        if t - last >= 120:
            print(f"scanning the whole video for play: {t:.0f} of {s1:.0f} s", flush=True)   # progress
            last = t
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--video", default=None)
    ap.add_argument("--start", type=float, default=0.0); ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--ball", default="auto", choices=["auto", "orange", "white"])
    ap.add_argument("--windows", default="all", choices=["all", "strokes", "rally"],
                    help="rally (model mode) = a sparse scan of the whole video finds play, then every frame of play "
                         "plus the stroke windows is searched")
    ap.add_argument("--pad", type=float, default=1.5)
    ap.add_argument("--scan-fps", type=float, default=4.0, help="--windows rally: frames a second in the scan")
    ap.add_argument("--ball-px", type=float, default=None, help="override the expected ball diameter (original px)")
    ap.add_argument("--debug", action="store_true", help="also write every candidate to ball_cands.jsonl")
    ap.add_argument("--cands-cache", default=None,
                    help="development: save every raw candidate here; the scan and any window already in it are "
                         "reused (not decoded again)")
    ap.add_argument("--scan-only", action="store_true", help="development: stop after the scan (with --cands-cache)")
    ap.add_argument("--hand", default=None, help="racket hand of the player (default: settings.json, else right)")
    ap.add_argument("--detector", default="classical", choices=["classical", "model"],
                    help="model = the trained ball detector (--model, ballmodel/train.py) finds the candidates")
    ap.add_argument("--model", default=None, help="the trained detector (.onnx) for --detector model")
    a = ap.parse_args()
    cache = Path(a.cands_cache) if a.cands_cache else None
    stored = json.loads(cache.read_text(encoding="utf-8")) if cache is not None and cache.exists() else {}
    stored_w = {tuple(round(x, 3) for x in w["w"]): w for w in stored.get("windows", [])}
    model_mode = a.detector == "model"
    _md = []

    def get_mdet():                      # loaded only when frames must be decoded (not for a reused cache)
        if model_mode and not _md:
            from ball_model import load_detector            # the YOLO model, or BlurBall (<model>.json "kind")
            _md.append(load_detector(a.model, a.ball))
            print(f"ball detector: trained model {Path(a.model).name} ({_md[0].provider})", flush=True)
        return _md[0] if _md else None
    run = Path(a.run)
    m = cc.meta(run)
    video = a.video or m["video"]
    W, H, vfps, dur = m["W"], m["H"], float(m["fps"]), float(m.get("duration") or 0)
    t_end = min(dur, a.end) if a.end else dur
    fps = min(vfps, a.fps)
    table = cc.load_json(run / "table.json")
    dense = cc.Dense(run)
    people = cc.People(run, a.start, t_end)
    hand = a.hand or (cc.load_json(run / "settings.json", {}) or {}).get("hand", "right")
    t_start = time.time()
    scan, scan_secs, play, n_live = [], 0.0, [], 0
    prior = a.ball_px or None
    if prior is None:                                          # the size prior over the video (sanity-checked)
        v = [x for x in (expected_ball_px(table, dense, t) for t in np.linspace(a.start, t_end, 41)[1:-1]) if x]
        prior = float(np.median(v)) if v else 0.012 * H

    def prepare(frames):                                       # a ball on someone's head / body is not the ball
        return [(t, reject_body(cs, list(bodies_at(t, dense, people).values()), 1.0, 0.0, 0.0)) for t, cs in frames]

    def people_near(t, p, reach=0.3):
        """Is the point within reach (body heights) of someone's wrist (player or others)?"""
        pts = []
        for kp, bh in bodies_at(t, dense, people).values():
            for w, e in ((cc.LWR, cc.LEL), (cc.RWR, cc.REL)):
                j = w if kp[w, 2] >= cc.MINC else e
                if kp[j, 2] >= cc.MINC:
                    pts.append((kp[j, :2], bh))
        return any(math.hypot(p[0] - w[0], p[1] - w[1]) < reach * bh for w, bh in pts)

    if a.windows == "rally" and model_mode:
        ts0 = time.time()
        if stored.get("scan"):
            scan = [(t, [_deser(c) for c in cs]) for t, cs in stored["scan"] if a.start <= t <= t_end]
        else:
            print(f"scanning the whole video for play ({a.scan_fps:g} frames a second)", flush=True)
            scan = scan_video(video, a.start, t_end, fps, a.scan_fps, prior, get_mdet(), W, H,
                              roi_for(table, dense, a.start, t_end, W, H) if table_sure(table, a.start, t_end) else None)
        scan_secs = time.time() - ts0
        if a.scan_only and cache is not None:
            cache.write_text(json.dumps({"scan": [[t, [_ser(c) for c in cs]] for t, cs in scan]}), encoding="utf-8")
            print(f"scan: {len(scan)} frames in {scan_secs:.0f} s (prior ball size {prior:.1f} px)")
            return
    scan_p = prepare(scan)
    # the ball's real size from the model's own boxes (the prior can be off: a wrong table, a crouching player)
    fixtures, measured = {}, None
    if scan_p:
        fixtures = fixture_map(scan_p, prior, table)
        measured = measured_ball_px(scan_p, at_fixture(fixtures, table, prior))
        if measured and not a.ball_px:
            fixtures = fixture_map(scan_p, measured, table)    # again at the real size
        fixtures.update(fixture_map(scan_p, measured or prior, table, share=FIX_BLOCK_SHARE, block=FIX_BLOCK))
    Dball = a.ball_px or measured                              # None: per window from the prior
    if a.windows == "all":
        wins = [[a.start, t_end]]
    else:
        wins = windows_from_strokes(run, a.pad, a.start, t_end)
        if model_mode and a.windows != "rally":
            # model mode: also wherever the racket hand moves (missed quiet strokes). With the scan, play covers
            # those (Nov 2026, match 22: play + strokes 74% of the video, + the racket-hand windows 76%)
            wins = union(wins, windows_from_activity(run, a.start, t_end, wrist=cc.RWR if hand == "right" else cc.LWR))
        if a.windows == "rally" and model_mode:
            # the whole match's play, not only where the player was followed (Nov 2026 test: the search covered
            # 11-66% of each video, nothing during the opponent's serves or in games where the player wasn't followed)
            Dp = Dball or prior
            play, n_live = play_stretches(scan_p, Dp, at_fixture(fixtures, table, Dp, block=FIX_BLOCK), t0=a.start, t1=t_end)
            wins = [w for w in union(wins, play) if w[1] > w[0]]
    raw_wins = []                                              # (w0, w1, Dorig, area, dets, cam)
    for wi, (w0, w1) in enumerate(wins):
        Dorig = Dball or expected_ball_px(table, dense, (w0 + w1) / 2) or prior
        roi = roi_for(table, dense, w0, w1, W, H)
        area = roi
        if model_mode:            # the model searches the whole picture: a table found in the wrong place (a barrier,
            roi = (0, 0, W, H)    # the next table) must not hide the ball; the table area is only preferred
        sw = stored_w.get((round(w0, 3), round(w1, 3)))
        if sw is not None:
            dets = [(t, [_deser(c) for c in cs]) for t, cs in sw["dets"]]
            cam = {float(k): tuple(v) for k, v in sw["cam"].items()}
            Dorig = Dball or sw["D"]
        else:
            print(f"searching for the ball in {w0:.0f}-{w1:.0f} s (part {wi + 1} of {len(wins)})", flush=True)   # progress
            # the model searches the play area only when the table is sure (a table found in the wrong place
            # must not hide the ball), and only when that saves model tiles
            dets, cam = detect_window(video, w0, w1, fps, vfps, Dorig, roi, get_mdet(), a.ball, table, dense,
                                      a.ball_px, W, H, area if table_sure(table, w0, w1) else None)
        raw_wins.append((w0, w1, Dorig, area, dets, cam))
    if cache is not None:
        cache.write_text(json.dumps({"scan": [[t, [_ser(c) for c in cs]] for t, cs in scan],
                                     "windows": [{"w": [w0, w1], "D": D_, "cam": {str(k): v for k, v in cam.items()},
                                                  "dets": [[t, [_ser(c) for c in cs]] for t, cs in dets]}
                                                 for w0, w1, D_, _, dets, cam in raw_wins]}), encoding="utf-8")
    det_secs = time.time() - t_start
    if model_mode and not scan_p and raw_wins:
        # no scan: the fixed spots and the ball's size from every searched frame, pooled over the whole video
        allf = [x for w in raw_wins for x in prepare(w[4])]
        prior_w = float(np.median([w[2] for w in raw_wins]))
        fixtures = fixture_map(allf, prior_w, table)
        measured = measured_ball_px(allf, at_fixture(fixtures, table, prior_w))
        if measured and not a.ball_px:
            fixtures = fixture_map(allf, measured, table)
            Dball = measured
        fixtures.update(fixture_map(allf, measured or prior_w, table, share=FIX_BLOCK_SHARE, block=FIX_BLOCK))
    rows, all_tracks, dbg, rejected = [], [], [], []
    frame_times, held, areas = [], [], []
    stats = {"candidates": 0, "frames": 0, "fixture_drops": 0}
    colour_votes = {"orange": 0.0, "white": 0.0}

    for w0, w1, Dorig, area, dets, cam in raw_wins:
        D = Dball or Dorig
        fixed = at_fixture(fixtures, table, D, block=FIX_BLOCK)
        dets = prepare(dets)
        if model_mode:
            areas.append((w0, w1, area))
        stats["candidates"] += sum(len(cs) for _, cs in dets)
        if a.debug:
            dbg += [{"t": tc, "c": [[round(c[0], 1), round(c[1], 1), round(c[2], 1), c[3], c[4], int(c[6])]
                                    for c in cs]} for tc, cs in dets]
        stats["frames"] += len(dets)
        if model_mode and dets:
            if fixtures:                      # fixed spots of the room, found over the whole video
                n0 = sum(len(cs) for _, cs in dets)
                dets = [(t, [c for c in cs if not fixed(t, (c[0], c[1]))]) for t, cs in dets]
                stats["fixture_drops"] += n0 - sum(len(cs) for _, cs in dets)
            fixed_w = fixtures_in(dets, D)    # and things marked at one spot in most of this window's frames
            if fixed_w:
                dets = [(t, [c for c in cs if not any(math.hypot(c[0] - x, c[1] - y) < 0.8 * D for x, y in fixed_w)])
                        for t, cs in dets]
                stats["fixtures"] = stats.get("fixtures", 0) + len(fixed_w)
        per = {}
        # the model finds balls of any colour and labels each one: track them together (a pale ball is labelled
        # orange in one frame and white in the next); the classical detector has one hypothesis per colour
        groups = ("any",) if model_mode else ("orange", "white")
        for col in groups:
            dc = dets if col == "any" else [(t, [c for c in cs if c[4] == col]) for t, cs in dets]
            ncand = sum(len(cs) for _, cs in dc)
            if not ncand:
                continue
            kept_c = []
            for pts in tracklets(dc, D):
                ok, score = moving(pts, D, cam)
                body = ok and (follows_hand(pts, lambda t: bodies_at(t, dense, people), 1.0, 0.0, 0.0)
                               or on_floor(pts, lambda t: bodies_at(t, dense, people), 1.0, 0.0, 0.0, table))
                if ok and not body:
                    kept_c.append((score, pts))
                elif a.debug and len(pts) >= 3:
                    rejected.append({"why": "body" if body else "motion", "colour": col,
                                     "points": [[q[0], round(q[1]), round(q[2])] for q in pts]})
            # quality of the colour hypothesis: ball-like trajectories, discounted by clutter (candidates/frame)
            q = sum(len(p) * s for s, p in kept_c if len(p) >= 4) / (1.0 + 3.0 * ncand / max(1, len(dc)))
            per[col] = (q, kept_c, ncand)
        colour = max(per, key=lambda c: per[c][0]) if per else None
        kept = per[colour][1] if colour else []
        if not model_mode:
            stats.setdefault("colour_quality", {}).update({c: round(v[0], 1) for c, v in per.items()})
            if colour:
                colour_votes[colour] += per[colour][0]
        else:                                 # the colour of the ball = the labels along real flights, whole video
            for s_, p in kept:
                if len(p) >= 4:
                    for q in p:
                        colour_votes[q[5]] = colour_votes.get(q[5], 0.0) + q[4]

        def to_out(p):
            return (p[0], round(p[1], 1), round(p[2], 1), round(p[3], 1), p[4], p[5], p[6])

        for s, p in kept:
            all_tracks.append((s, [to_out(q) for q in p], D))
        if model_mode:
            fl = {}
            for _, p in kept:
                for q in p:
                    fl.setdefault(q[0], []).append((q[1], q[2]))
            for p in held_chains(dets, D, lambda t: fl.get(t, []), lambda t, p: people_near(t, p, 0.3),
                                 fixed if fixtures else None):
                held.append((round(0.25 + 0.35 * float(np.mean([q[4] for q in p])), 2), [to_out(q) for q in p]))
        frame_times.extend(tc for tc, _ in dets)

    out_tracks = []
    Dmed = float(np.median([x[2] for x in all_tracks])) if all_tracks else (Dball or 10.0)

    def poly_at(t, p):
        # the ball's centre is a radius above the table and blur stretches it: up to 2 ball diameters of slack
        sh = cc.table_at(table, t)
        return bool(sh) and cc.in_poly(sh["polygon"], p, margin=max(4.0, 2.0 * Dmed))

    score_of = {id(p): sc_ for sc_, p, _ in all_tracks}
    pieces = merge_smooth([p for _, p, _ in all_tracks], Dmed)       # broken flights joined before the events
    for piece in pieces:                       # a merged piece keeps the best score of its parts
        if id(piece) not in score_of:
            score_of[id(piece)] = max((sc_ for sc_, p, _ in all_tracks if p[0] in piece and p[-1] in piece),
                                      default=0.5)
    chains = [ch for ch in link(pieces, Dmed) if sum(len(c) for c in ch) >= 3]
    n_traj = 0
    for i, chain in enumerate(chains):
        pts = [q for piece in chain for q in piece]
        ev = chain_events(chain, poly_at, people_near, fps)
        # bounces from the shape of the whole flight (two parabolas), where the joins between pieces miss them
        for tb, x, y, vin, vout, ratio in trajectory_bounces(pts, Dmed):
            if not poly_at(tb, (x, y)) or people_near(tb, (x, y), 0.12):
                continue
            near_ev = [e for e in ev if abs(e["t"] - tb) <= 0.1]
            if near_ev:
                for e in near_ev:
                    if e["kind"] == "turn":
                        e["kind"], e["from"] = "bounce", "trajectory"
                        n_traj += 1
                continue
            e = _event(tb, x, y, vin, vout, poly_at, people_near)
            e["kind"], e["from"], e["fit_ratio"] = "bounce", "trajectory", round(float(ratio), 2)
            ev.append(e)
            n_traj += 1
        ev.sort(key=lambda e: e["t"])
        # one bounce per touch: the join between two pieces and a kink inside one can both fire on the same bounce
        # (Nov 2026, match 22: pairs 0.06-0.10 s apart); a ball can't bounce twice within 0.15 s
        ev = [e for k, e in enumerate(ev) if not (e["kind"] == "bounce" and any(
            o["kind"] == "bounce" and 0 < e["t"] - o["t"] < 0.15 for o in ev[:k]))]
        P = np.array([[q[1], q[2]] for q in pts]); T = np.array([q[0] for q in pts])
        sp = np.linalg.norm(np.diff(P, axis=0), axis=1) / np.maximum(1e-3, np.diff(T))
        s_ = float(np.average([score_of[id(c)] for c in chain], weights=[len(c) for c in chain]))
        filled = [q for piece in chain for q in fill_gaps(piece, frame_times)]
        labs = [q[5] for q in pts]
        out_tracks.append({"id": i, "t0": pts[0][0], "t1": pts[-1][0], "n": len(pts), "pieces": len(chain),
                           "filled": filled,
                           "colour": max(set(labs), key=labs.count), "score": round(s_, 2),
                           "speed_px_s": round(float(np.median(sp)), 1) if len(sp) else None,
                           "points": [[q[0], q[1], q[2], q[3]] for q in pts], "events": ev,
                           "bounces": [e for e in ev if e["kind"] == "bounce"]})

    # one row per searched frame: the ball of the best flight seen in that frame (none = null)
    def near_table(t, x, y):
        """Model mode: inside the table area found for that stretch (the old search area)."""
        for w0, w1, r in areas:
            if w0 <= t <= w1:
                return r[0] <= x <= r[0] + r[2] and r[1] <= y <= r[1] + r[3]
        return True

    def rank(tr, q):                          # the confidence stays the flight's score; the choice prefers the table
        return tr["score"] * (1.0 if not model_mode or near_table(q[0], q[1], q[2]) else 0.6)

    best = {}
    for tr in out_tracks:
        for q in tr["points"]:
            if q[0] not in best or rank(tr, q) > best[q[0]][2]:
                best[q[0]] = (tr["score"], q, rank(tr, q))
    best = {t: v[:2] for t, v in best.items()}
    for tr in out_tracks:                     # then the frames filled in along a flight (lower confidence)
        for q in tr["filled"]:
            if q[0] not in best:
                best[q[0]] = (round(0.6 * tr["score"], 2), q)
    in_flight = len(best)
    held_out, hbest = [], {}
    for s_, pts in held:                      # model mode: held / tossed balls, after the flights
        held_out.append({"t0": pts[0][0], "t1": pts[-1][0], "n": len(pts), "score": s_,
                         "points": [[q[0], q[1], q[2], q[3]] for q in pts]})
        for q in pts:                         # the most likely one per frame (score, table area preferred)
            r_ = s_ * (1.0 if near_table(q[0], q[1], q[2]) else 0.6)
            if q[0] not in hbest or r_ > hbest[q[0]][2]:
                hbest[q[0]] = (s_, [q[0], q[1], q[2], q[3]], r_)
    for t_, v in hbest.items():
        if t_ not in best:
            best[t_] = v[:2]
    for tc in frame_times:
        if tc in best:
            s_, q = best[tc]
            rows.append({"t": round(tc, 4), "x": q[1], "y": q[2], "r": q[3], "conf": round(min(1.0, s_), 2)})
        else:
            rows.append({"t": round(tc, 4), "x": None, "y": None, "r": None, "conf": 0.0})
    secs = time.time() - t_start
    with open(run / "ball.jsonl.tmp", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(run / "ball.jsonl.tmp", run / "ball.jsonl")
    found = sum(1 for r in rows if r["x"] is not None)
    if a.debug:
        cc.write_json(run / "ball_rejected.json", rejected)
        with open(run / "ball_cands.jsonl", "w", encoding="utf-8") as f:
            for r in dbg:
                f.write(json.dumps(r) + "\n")
    # the ball colour of the whole video. Model mode: the labels along real flights (confidence-weighted), not the
    # last window's guess (Nov 2026 test: "white", white 0.0 / orange 0.0, for an orange ball)
    tot = sum(colour_votes.values())
    if model_mode:
        colour = max(colour_votes, key=colour_votes.get) if tot >= 10 else None
        cq = {c: round(v / tot, 2) for c, v in colour_votes.items()} if tot else {}
        if a.ball in ("orange", "white"):
            colour = a.ball
    else:
        colour = max(colour_votes, key=colour_votes.get) if tot > 0 else None
        cq = stats.get("colour_quality")
    searched = sum(w1 - w0 for w0, w1 in wins)
    cc.write_json(run / "ball_tracks.json", {
        "version": 1, "fps": fps, "windows": [[round(x, 3) for x in w] for w in wins], "mode": a.ball,
        "detector": "model:" + Path(a.model).name if model_mode else "classical",
        "frames": len(rows), "frames_with_ball": found, "frames_in_flight": in_flight,
        "candidates": stats["candidates"], "colour": colour, "colour_quality": cq,
        "ball_px": round(Dball, 1) if Dball else None, "ball_px_prior": round(prior, 1),
        "ball_px_from": ("--ball-px" if a.ball_px else "the model's boxes") if Dball else "player size / table",
        "searched_s": round(searched, 1), "video_s": round(t_end - a.start, 1),
        "scan": {"fps": a.scan_fps, "frames": len(scan), "secs": round(scan_secs, 1), "live": n_live,
                 "play": [[round(x, 2) for x in w] for w in play]} if scan else None,
        "fixtures": [{"setup": su, "x": round(x, 1), "y": round(y, 1), "share": sh_}
                     for su, spots in fixtures.items() for x, y, sh_ in spots],
        "fixture_drops": stats["fixture_drops"], "trajectory_bounces": n_traj,
        "secs": round(secs, 1), "detect_secs": round(det_secs, 1), "tracks": out_tracks,
        # model mode only: balls held or tossed -- in ball.jsonl, but not flights, so rallies, bounces and hits
        # (which read "tracks") are unchanged
        "held": held_out})
    print(f"ball: {found}/{len(rows)} frames with a ball ({in_flight} in flight), {len(out_tracks)} trajectories, "
          f"{sum(len(t['bounces']) for t in out_tracks)} bounces; searched {searched:.0f} of {t_end - a.start:.0f} s; "
          f"{secs:.1f} s ({len(rows) / max(secs, 1e-3):.0f} fps)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
