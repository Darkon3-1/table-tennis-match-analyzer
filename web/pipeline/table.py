"""Table geometry from the video: table-top polygon, net line, the table edge near the player and a cm scale.

python table.py <run_dir> [--video V] [--start s] [--end s] [--every s] [--color auto|blue|green|black]

Static camera per camera set-up: the table is found in many sampled frames (colour mask of the table top, the
component next to the player), frames are grouped into camera set-ups ("shots": a cut or a new camera position
starts a new one), and per shot the table mask is the per-pixel MEDIAN over its frames (players walking in front of
the table don't erase it). Writes <run_dir>/table.json (schema in README.md). Coordinates: upright original pixels.

Sampling: short videos (or a --start/--end window <= 40 s) are decoded at 4 fps; longer ones are sampled by
seeking every --every seconds (default 3 s).
"""
import argparse, math, sys, time
from pathlib import Path

import cv2
import numpy as np

import cvcommon as cc

PROC = 960            # longest side of the processing image

COLORS = {            # OpenCV HSV ranges (H 0-180)
    "blue": [((88, 70, 45), (130, 255, 255))],
    "green": [((40, 60, 40), (88, 255, 230))],
    "black": [((0, 0, 0), (180, 90, 55))],
    # measured on the test videos (Nov 2026), where blue/green never matched the playing table:
    "olive": [((18, 35, 90), (42, 95, 205))],     # green table under warm light (Person 18 club: H 19-39, S 41-75)
    "teal": [((72, 10, 50), (100, 60, 140))],     # dark green-teal table at a grazing angle (white hall: S 11-48)
    # pale blue / lavender / purple-blue tables under strong light (matches 8, 16, 18: H 119-165, S 28-77); hue starts at
    # 112 so the pale cyan walls of the same hall (H ~95-105) stay out
    "pale": [((112, 22, 100), (170, 95, 255))],
    "darkgreen": [((35, 12, 40), (95, 70, 150))],  # dark grey-green tables (matches 12, 14)
    # light grey-green tables under strong light (matches 12, 14: HSV ~(30, 14, 152)); grey floors and walls match too,
    # so it is only tried with table boxes (BOX_ONLY)
    "grey": [((0, 0, 105), (180, 30, 185))],
}
AUTO_COLORS = ("blue", "green", "olive", "teal", "pale", "darkgreen")   # "grey" off: it broke 8 and 10 for 0.2 IoU on 12
BOX_ONLY = ("grey",)   # colours used only when the object model's table boxes are given
# the midpoint between the two players marks the playing table, and the colour there is learned - but only with the
# players the user picked (after the confirm screen). Guessing "the two most active people" picked bystanders and led
# to barriers (matches 12, 16, 18 of the Nov 2026 test), so without picks neither is used.
USE_LEARNED = False
USE_GUESSED_PAIR = False
AREA_TIE = 0.6       # places scoring at least this share of the best compete on size (see the set-up choice)
MIN_SCORE = 0.012     # below this the best candidate is "no table" (real tables scored ~0.03; barriers, a towel 0.000-0.005)
# cut the colour mask along thin white lines (the table's edge lines) and join back only pieces that together stay a
# solid convex shape (the two halves either side of the centre line / net): the gap bridging joined the table top to
# floor or barriers of the same colour through the table's dark side band (matches 3, 6, 21 of the Nov 2026 test)
LINE_CUT = True
MERGE_SOLIDITY = 0.8
MERGE_REACH = 35       # px (processing image): pieces this close may join - across the net band (match 17, Nov 2026)
CLOSED_SOLIDITY = True # the gap between two pieces counts as filled when judging whether their union is solid
VOTE = 0.35            # a pixel is table when this share of a set-up's frames show it: players cover parts of the table
                       # (the near corner most of the time); a majority vote cut those off (matches 7, 17)
# "dining table" boxes from the general object model (COCO class 60) mark where tables are: the box holds the true
# table top in its upper part in 82% of the test frames (Nov 2026). A colour region in a box's upper part scores higher
# and is trimmed to the box (no barrier or floor beyond it); without picks the table colour is learned in the box.
BOX_MODEL = Path(__file__).resolve().parents[1] / "models" / "yolo11m.pt"
BOX_CONF = 0.1
BOX_TOP = 0.7          # the table top lies in the upper 70% of the box (legs below)


def table_boxes(model, img):
    """[(x0, y0, x1, y1), conf] of tables in the picture (processing pixels)."""
    if model is None:
        return []
    r = model(img, classes=[60], conf=BOX_CONF, verbose=False)[0]
    return [(tuple(float(v) for v in b), float(c)) for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]


def learn_lab(samples_lab):
    """The table colour in Lab from patches (see colour_patches): works for grey / charcoal tables whose hue is
    noise (matches 12 and 14 of the Nov 2026 test). Returns (centre, tolerance) or None."""
    if len(samples_lab) < 6:
        return None
    a = np.array(samples_lab, float)
    c = np.median(a, 0)
    d = np.abs(a - c)
    keep = (d[:, 0] <= 30) & (d[:, 1] <= 10) & (d[:, 2] <= 10)
    if keep.sum() < 0.4 * len(a):
        return None                       # the patches aren't one consistent surface
    a = a[keep]; c = np.median(a, 0); mad = np.median(np.abs(a - c), 0)
    tol = (max(28.0, 3.0 * mad[0]), max(7.0, 3.0 * mad[1]), max(7.0, 3.0 * mad[2]))
    return tuple(float(x) for x in c), tol


def colour_patches(img, boxes=None, mid=None, lab=False):
    """HSV medians of small patches where the playing table top should be: the players' midpoint when known, else
    two points in the upper part of the table box holding it (or the most confident box), left and right of the net."""
    h, w = img.shape[:2]
    pts = []
    if mid is not None:
        pts = [(int(mid[0]), int(mid[1]))]
    elif boxes:
        (bx0, by0, bx1, by1), _ = max(boxes, key=lambda b: b[1])
        bw_, bh_ = bx1 - bx0, by1 - by0
        pts = [(int(bx0 + f * bw_), int(by0 + g * bh_)) for f in (0.25, 0.5, 0.75) for g in (0.12, 0.22, 0.32)]
    out = []
    for x, y in pts:
        if 4 <= x < w - 4 and 4 <= y < h - 4:
            out.append(np.median(cv2.cvtColor(img[y - 4:y + 5, x - 4:x + 5], cv2.COLOR_BGR2Lab if lab
                                              else cv2.COLOR_BGR2HSV).reshape(-1, 3), 0))
    return out


LINE_QUAD = True       # outline from the white edge lines in the table box when no colour region fits a box
LINE_QUAD_SCORE = 0.04
LINE_EXTEND = True     # also extend a good colour outline to the table's white edge lines when they hold it (lines_outline)
LINE_EXTEND_HOLD = 0.85
LINE_QUAD_WEAK = 0.1   # only set-ups whose chosen place is weak: 12 / 14 chose 0.074 / 0.047, real tables >= 0.15


def line_quad(img, boxes, min_conf=0.15):
    """The table top from its white edge lines inside the largest table box, for tables whose colour can't be told
    from the floor and walls (light grey-green under strong light: matches 12, 14 of the Nov 2026 test). The longest
    near-horizontal line in the box's upper part is the near edge, the longest roughly parallel line above it (at
    least 30% as long, overlapping it) the far edge. Returns the 4 corners or None."""
    big = biggest_box(boxes, min_conf)
    if big is None:
        return None
    return quad_from_lines(line_mask(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)), big)


def biggest_box(boxes, min_conf=0.15):
    bs = [b for b, c in boxes or [] if c >= min_conf]
    return max(bs, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])) if bs else None   # the camera's own table


def quad_from_lines(ln, box):
    """See line_quad: the near and far edge lines inside the box (ln: a white-line mask, uint8 0/255)."""
    bx0, by0, bx1, by1 = box
    bw, bh = bx1 - bx0, by1 - by0
    h, w = ln.shape[:2]
    roi = np.zeros_like(ln)
    roi[int(max(0, by0 - 0.08 * bh)):int(min(h, by0 + 0.65 * bh)), int(max(0, bx0 - 0.03 * bw)):int(min(w, bx1 + 0.03 * bw))] = 1
    found = cv2.HoughLinesP(ln * roi, 1, np.pi / 180, 30, minLineLength=int(0.25 * bw), maxLineGap=8)
    if found is None:
        return None
    segs, sides = [], []
    for x1, y1, x2, y2 in found.reshape(-1, 4):
        if x2 < x1:
            x1, y1, x2, y2 = x2, y2, x1, y1
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
        seg = (math.hypot(x2 - x1, y2 - y1), ang, (int(x1), int(y1)), (int(x2), int(y2)))
        if abs(ang) < 25:
            segs.append(seg)
        elif abs(ang) < 85:
            sides.append(seg)
    if len(segs) < 2:
        return None
    segs.sort(key=lambda s_: -s_[0])
    # the near edge: the lowest of the long lines (the net tape and the far end are shorter, higher lines)
    near = max((s_ for s_ in segs if s_[0] >= 0.6 * segs[0][0]), key=lambda s_: (s_[2][1] + s_[3][1]) / 2)
    ny = (near[2][1] + near[3][1]) / 2
    far = [s_ for s_ in segs if (s_[2][1] + s_[3][1]) / 2 < ny - 0.08 * bh and s_[0] >= 0.3 * near[0]
           and abs(s_[1] - near[1]) < 15 and min(s_[3][0], near[3][0]) - max(s_[2][0], near[2][0]) > 0.3 * near[0]]
    if not far:
        return None
    far = min(far, key=lambda s_: (s_[2][1] + s_[3][1]) / 2)          # the far end: the highest (not the net tape)
    quad = np.array([near[2], near[3], far[3], far[2]], float)
    # a player in front hides part of the near edge: where the side lines are seen, the corners are where they cross
    # the near and far lines
    H3 = lambda p_: np.array([p_[0], p_[1], 1.0])
    def cross(a_, b_):
        x = np.cross(np.cross(H3(a_[2]), H3(a_[3])), np.cross(H3(b_[2]), H3(b_[3])))
        return None if abs(x[2]) < 1e-9 else x[:2] / x[2]
    fy = (far[2][1] + far[3][1]) / 2
    ok_sides = [s_ for s_ in sides if s_[0] >= 0.5 * (ny - fy) and min(s_[2][1], s_[3][1]) <= ny + 5
                and max(s_[2][1], s_[3][1]) >= fy - 5]
    cx = (bx0 + bx1) / 2
    left = [s_ for s_ in ok_sides if (s_[2][0] + s_[3][0]) / 2 < cx]
    right = [s_ for s_ in ok_sides if (s_[2][0] + s_[3][0]) / 2 >= cx]
    if left and right:
        L_, R_ = min(left, key=lambda s_: s_[2][0] + s_[3][0]), max(right, key=lambda s_: s_[2][0] + s_[3][0])
        pts = [cross(near, L_), cross(near, R_), cross(far, R_), cross(far, L_)]
        if all(p_ is not None for p_ in pts):
            q2 = np.array(pts)
            if cv2.isContourConvex(q2.astype(np.float32)) and (q2[:, 0] >= bx0 - 0.1 * bw).all()                     and (q2[:, 0] <= bx1 + 0.1 * bw).all():
                quad = q2
    return quad.round().astype(np.int32)


def lines_outline(imgs, boxes, masks, score=0.0, mids=None):
    """A set-up whose chosen outline mostly lies outside the biggest table box (a barrier or the next table won on
    colour): the outline from the white edge lines that stay put over the set-up's frames, inside that box. None when
    the chosen outline agrees with the box, or no clean pair of edge lines is found."""
    if not LINE_QUAD:
        return None
    extend = score >= LINE_QUAD_WEAK           # a good colour place: only ever extended (line_extend), never replaced
    if extend and not LINE_EXTEND:
        return None
    if mids is not None and any(m_ is not None for m_ in mids):
        # with the picked players: the box holding their midpoint (the biggest box was the next table in match 14)
        bigs = []
        for b_, m_ in zip(boxes, mids):
            if m_ is None:
                continue
            hold = [b for b, c in b_ or [] if c >= 0.15 and b[0] <= m_[0] <= b[2] and b[1] - 0.1 * (b[3] - b[1]) <= m_[1] <= b[3]]
            if hold:
                bigs.append(max(hold, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])))
        if len(bigs) < max(2, 0.3 * sum(m_ is not None for m_ in mids)):
            return None
    else:
        bigs = [biggest_box(b) for b in boxes]
        bigs = [b for b in bigs if b is not None]
        if len(bigs) < max(2, 0.5 * len(imgs)):
            return None
    box = tuple(float(v) for v in np.median(np.array(bigs), 0))
    bx0, by0, bx1, by1 = box
    inside = 0
    for m in masks:
        ys, xs = np.nonzero(m)
        if len(xs):
            cx, cy = xs.mean(), ys.mean()
            inside += bx0 <= cx <= bx1 and by0 - 0.06 * (by1 - by0) <= cy <= by0 + BOX_TOP * (by1 - by0)
    if masks and inside >= 0.5 * len(masks) and not extend:
        return None
    if extend and inside < 0.5 * len(masks):
        return None                                # a good colour place outside the box: leave it alone
    pick = imgs[:: max(1, len(imgs) // 12)][:12]
    ev = np.mean([line_mask(cv2.cvtColor(im, cv2.COLOR_BGR2HSV)) > 0 for im in pick], 0)
    q = quad_from_lines(((ev >= 0.4) * 255).astype(np.uint8), box)
    if q is None or not extend:
        return q
    # extending: the edge-line outline must hold most of the colour outline and be clearly bigger (glare or a player
    # hid part of the table from the colour: matches 7 and 17, Nov 2026); otherwise the colour outline stays
    vote = (np.mean(np.stack([m > 0 for m in masks]), 0) >= VOTE).astype(np.uint8)
    qm = np.zeros_like(vote); cv2.fillConvexPoly(qm, cv2.convexHull(q), 1)
    a_c, a_q = int(vote.sum()), int(qm.sum())
    if a_c == 0 or (vote & qm).sum() < LINE_EXTEND_HOLD * a_c or not 1.25 <= a_q / a_c <= 2.5:
        return None
    return q


def box_fit(xs, ys, boxes):
    """The most confident box holding at least 40% of these pixels in its upper part, or None."""
    best = None
    for (bx0, by0, bx1, by1), cf in boxes or []:
        bw_, bh_ = bx1 - bx0, by1 - by0
        inside = (xs >= bx0 - 0.04 * bw_) & (xs <= bx1 + 0.04 * bw_) & (ys >= by0 - 0.06 * bh_) & (ys <= by0 + BOX_TOP * bh_)
        if inside.mean() >= 0.4 and (best is None or cf > best[1]):
            best = ((bx0, by0, bx1, by1), cf, inside)
    return best


GROW_ALL = True        # grow every colour (not only blue/green) into its own paler / darker shades: glare at the table
                       # ends left only the middle of olive / grey-green tables (matches 11, 17, 22, Nov 2026)
GROW = {"blue": ((88, 22, 80), (132, 255, 255)), "green": ((38, 25, 40), (90, 255, 255))}


LAB = {}               # "learned_lab": (centre, tolerance) in OpenCV Lab, for grey / unsaturated tables (learn_lab)


def color_mask(hsv, color):
    if color in LAB:
        lab = cv2.cvtColor(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), cv2.COLOR_BGR2Lab).astype(np.int16)
        c, tol = LAB[color]
        ok = np.ones(hsv.shape[:2], bool)
        for k in range(3):
            ok &= np.abs(lab[..., k] - c[k]) <= tol[k]
        return ok.astype(np.uint8) * 255
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in COLORS[color]:
        if lo[0] > hi[0]:                 # a hue range wrapping round 180 (learned colours near red)
            m |= cv2.inRange(hsv, np.array((lo[0], lo[1], lo[2]), np.uint8), np.array((180, hi[1], hi[2]), np.uint8))
            m |= cv2.inRange(hsv, np.array((0, lo[1], lo[2]), np.uint8), np.array((hi[0], hi[1], hi[2]), np.uint8))
        else:
            m |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    return m


def learn_colour(samples_hsv):
    """The video's own table colour: the median HSV of small patches at the midpoint between the two players, over
    many frames (the playing table lies between them). Tables in the test videos were dark grey-green, pale blue,
    lavender and purple-blue under different lights - fixed ranges missed 7 of 20. Returns a range or None."""
    if len(samples_hsv) < 6:
        return None
    a = np.array(samples_hsv, float)
    # hue is circular: centre it on the most common hue before taking the median
    h0 = float(np.median(a[:, 0]))
    dh = (a[:, 0] - h0 + 90) % 180 - 90
    keep = np.abs(dh) < 25
    if keep.sum() < 0.5 * len(a):
        return None                       # the midpoint isn't on one consistent surface
    a, dh = a[keep], dh[keep]
    h = (h0 + float(np.median(dh))) % 180
    sat, val = float(np.median(a[:, 1])), float(np.median(a[:, 2]))
    hw = max(10.0, 2.0 * float(np.median(np.abs(dh - np.median(dh)))) + 6)
    sw, vw = max(25.0, 0.6 * sat), max(45.0, 0.45 * val)
    lo = ((h - hw) % 180, max(0, sat - sw), max(0, val - vw))
    hi = ((h + hw) % 180, min(255, sat + sw), min(255, val + vw))
    return [(tuple(int(round(x)) for x in lo), tuple(int(round(x)) for x in hi))]


def white_edge(hull, line_mask):
    """Share of the hull outline that has a thin white line (the table's edge lines) within a few pixels."""
    c = hull.reshape(-1, 2).astype(float)
    per = cv2.arcLength(hull, True)
    if per < 10:
        return 0.0
    near = cv2.dilate(line_mask, np.ones((7, 7), np.uint8))
    hits = n = 0
    for i in range(len(c)):
        a, b = c[i], c[(i + 1) % len(c)]
        L = np.linalg.norm(b - a)
        for s in np.arange(0, L, 6.0):
            x, y = (a + (b - a) * s / max(L, 1e-6)).astype(int)
            if 0 <= y < near.shape[0] and 0 <= x < near.shape[1]:
                n += 1; hits += near[y, x] > 0
    return hits / max(1, n)


def line_mask(hsv):
    """Thin bright, pale lines (white table edges / centre line)."""
    th = cv2.morphologyEx(hsv[..., 2], cv2.MORPH_TOPHAT, np.ones((9, 9), np.uint8))
    return ((th > 15) & (hsv[..., 1] < 90)).astype(np.uint8) * 255   # thin only: a broad white wall is not a line


def cut_and_merge(m, lines, hw):
    """Components of the mask cut along the white lines; neighbouring pieces are joined while the union stays solid
    (pixels / convex hull >= MERGE_SOLIDITY). Returns (n, labels, stats) like connectedComponentsWithStats."""
    cut = m & cv2.bitwise_not(cv2.dilate(lines, np.ones((3, 3), np.uint8)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(cut)
    order = [i for i in np.argsort(-st[:, cv2.CC_STAT_AREA]) if i > 0 and st[i, cv2.CC_STAT_AREA] >= 0.0008 * hw]
    out = np.zeros_like(lab); k = 0
    pix = {i: np.stack(np.nonzero(lab == i)[::-1], 1).astype(np.int32) for i in order}
    used = set()
    for i in order:
        if i in used:
            continue
        k += 1; used.add(i); grp = [i]; pts = pix[i]; area = len(pts)
        near = cv2.dilate((lab == i).astype(np.uint8), np.ones((MERGE_REACH, MERGE_REACH), np.uint8))
        grew = True
        while grew:
            grew = False
            for j in order:
                if j in used or not near[pix[j][:, 1], pix[j][:, 0]].any():
                    continue
                both = np.concatenate([pts, pix[j]])
                if CLOSED_SOLIDITY:
                    # the gap between the pieces (the net band, a shadow) counts as filled: solidity of the closed union
                    x0_, y0_ = both.min(0) - MERGE_REACH; x1_, y1_ = both.max(0) + MERGE_REACH
                    u = np.zeros((y1_ - y0_ + 1, x1_ - x0_ + 1), np.uint8)
                    u[both[:, 1] - y0_, both[:, 0] - x0_] = 1
                    u = cv2.morphologyEx(u, cv2.MORPH_CLOSE, np.ones((MERGE_REACH, MERGE_REACH), np.uint8))
                    sol_ = u.sum() / max(1.0, cv2.contourArea(cv2.convexHull(both)))
                else:
                    sol_ = (area + len(pix[j])) / max(1.0, cv2.contourArea(cv2.convexHull(both)))
                if sol_ >= MERGE_SOLIDITY:
                    used.add(j); grp.append(j); pts = both; area += len(pix[j]); grew = True
                    near |= cv2.dilate((lab == j).astype(np.uint8), np.ones((MERGE_REACH, MERGE_REACH), np.uint8))
        for j in grp:
            out[lab == j] = k
    st2 = np.zeros((k + 1, 5), np.int32)
    for g in range(1, k + 1):
        ys, xs = np.nonzero(out == g)
        st2[g] = (xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1, len(xs))
    return k + 1, out, st2


def candidates(mask, hip, bodyh, shape, lines=None, people=None, mid=None, boxes=None):
    """Connected components of the table-colour mask scored as 'the table this player plays at'."""
    h, w = shape
    k = max(3, int(0.035 * h)) | 1
    m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, k)))   # bridge the net
    if LINE_CUT and lines is not None:
        n, lab, st = cut_and_merge(m, lines, h * w)
    else:
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        area = st[i, cv2.CC_STAT_AREA]
        if area < 0.004 * h * w:
            continue
        ys, xs = np.nonzero(lab == i)
        fit = box_fit(xs, ys, boxes)
        if fit is not None and not fit[2].all():
            xs, ys = xs[fit[2]], ys[fit[2]]          # trimmed to the box: no barrier / floor beyond the table
            area = len(xs)
            st[i, :4] = (xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)
        pts = np.stack([xs, ys], 1).astype(np.int32)
        hull = cv2.convexHull(pts)
        ha = cv2.contourArea(hull)
        sol = area / max(1.0, ha)
        if sol < 0.55:
            continue
        score = (area / (h * w)) ** 0.5 * sol ** 2
        x0, y0, bw, bh = st[i, :4]
        if y0 <= 1 and x0 <= 1 and x0 + bw >= w - 1:
            score *= 0.3                  # a wall/backdrop spanning the whole top of the picture
        if y0 <= 0.02 * h:
            score *= 0.5                  # touching the top of the picture: usually a wall
        we = white_edge(hull, lines) if lines is not None else 0.5
        score *= 0.25 + we                # table tops are framed by white edge lines; walls and floors are not
        tex = 0.0
        if lines is not None:             # ...and smooth inside (a block wall has mortar lines all over)
            inner = cv2.erode((lab[y0:y0 + bh, x0:x0 + bw] == i).astype(np.uint8), np.ones((5, 5), np.uint8))
            tex = np.count_nonzero(lines[y0:y0 + bh, x0:x0 + bw] & (inner * 255)) / max(1, np.count_nonzero(inner))
            # only wall-like texture counts: a real table's net and centre line give 0.07-0.29 (the old 0.03 knee threw
            # the playing table out in matches 8 and 18 of the Nov 2026 test); mortar-lined walls are higher
            score *= math.exp(-max(0.0, tex - 0.15) * 10)
        score *= 0.5 + (y0 + bh / 2) / h  # table tops are below the horizon
        if y0 + bh >= h - 2:
            score *= 0.3                  # cut by the bottom of the picture: a barrier in front of the camera
        if mid is not None and cv2.pointPolygonTest(hull, (float(mid[0]), float(mid[1])), False) >= 0:
            score *= 3.0                  # the playing table lies between the two players
        if people:
            # the two players stand at the ends of the table: count standing people (everyone detected, not only
            # the followed player) whose hips are within about a body height of this component
            near_n = 0
            for ph, pbh in people:
                d = -cv2.pointPolygonTest(hull, (float(ph[0]), float(ph[1])), True)
                near_n += d < 0.8 * pbh
            score *= 1.0 + 0.6 * min(2, near_n)
        if hip is not None:
            d = -cv2.pointPolygonTest(hull, (float(hip[0]), float(hip[1])), True)   # >0 outside
            score *= math.exp(-max(0.0, d) / max(10.0, 0.6 * bodyh))
            if d < -0.35 * bodyh:
                score *= 0.3              # the player stands deep 'inside' it: a wall behind them
            # the table top is at about hip height: its top edge must be above the player's knees
            if y0 > hip[1] + 0.35 * bodyh:
                score *= 0.2
        if boxes:
            score *= (1.0 + 3.0 * min(1.0, fit[1] / 0.4)) if fit is not None else 0.5
        out.append({"score": score, "fit": None if fit is None else fit[0], "label": i, "hull": hull, "area": area, "sol": sol, "box": (x0, y0, bw, bh),
                    "white_edge": we, "texture": tex})
    out.sort(key=lambda c: -c["score"])
    return out, lab


def detect(img, color, hip=None, bodyh=None, people=None, mid=None, boxes=None):
    """Table mask for one frame (uint8 0/255, filled convex hull of the chosen component), or None."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    colors = [color] if color != "auto" else list(AUTO_COLORS) + (["learned"] if "learned" in COLORS else []) + list(LAB)
    best = None
    for c in colors:
        if c in BOX_ONLY and not boxes:
            continue
        cands, lab = candidates(color_mask(hsv, c), hip, bodyh or img.shape[0] / 3, img.shape[:2], line_mask(hsv),
                                people, mid, boxes)
        if cands and (best is None or cands[0]["score"] > best[0]["score"]):
            best = (cands[0], c)
    if best is None or best[0]["score"] < MIN_SCORE:
        return None, None, 0.0            # nothing table-like: better no table than a barrier or a towel
    hull = best[0]["hull"]
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(m, hull, 255)
    loose = None
    if best[1] in GROW:
        lo, hi = GROW[best[1]]
        loose = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    elif GROW_ALL and best[1] in COLORS:
        loose = np.zeros(img.shape[:2], np.uint8)        # the colour's own range, paler and darker
        for lo, hi in COLORS[best[1]]:
            lo2 = ((lo[0] - 4) % 180, int(lo[1] * 0.5), int(lo[2] * 0.7))
            hi2 = ((hi[0] + 4) % 180, hi[1], 255)
            if lo2[0] > hi2[0]:
                loose |= cv2.inRange(hsv, np.array((lo2[0], lo2[1], lo2[2]), np.uint8), np.array((180, hi2[1], hi2[2]), np.uint8))
                loose |= cv2.inRange(hsv, np.array((0, lo2[1], lo2[2]), np.uint8), np.array(hi2, np.uint8))
            else:
                loose |= cv2.inRange(hsv, np.array(lo2, np.uint8), np.array(hi2, np.uint8))
    if loose is not None:
        # grow into glare / shadow: paler or darker pixels of the same hue connected to the table top, bounded by
        # the white edge lines; reverted if it leaks into a background of similar colour
        loose = loose | m
        loose = cv2.morphologyEx(loose, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        if LINE_CUT:                      # not across the table's white edge lines into a floor of the same hue
            loose &= cv2.bitwise_not(cv2.dilate(line_mask(hsv), np.ones((3, 3), np.uint8))) | m
        n, lab = cv2.connectedComponents(loose)
        ids = np.unique(lab[(m > 0) & (lab > 0)])
        if len(ids):
            grown = np.isin(lab, ids)
            if best[0].get("fit") is not None:
                bx0, by0, bx1, by1 = best[0]["fit"]
                lim = np.zeros_like(grown)
                lim[max(0, int(by0 - 0.06 * (by1 - by0))):int(by0 + BOX_TOP * (by1 - by0)) + 1,
                    max(0, int(bx0 - 0.04 * (bx1 - bx0))):int(bx1 + 0.04 * (bx1 - bx0)) + 1] = True
                grown &= lim | (m > 0)
            ys, xs = np.nonzero(grown)
            h2 = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32))
            a0, a1 = best[0]["area"], np.count_nonzero(grown)
            if a1 / max(1.0, cv2.contourArea(h2)) > 0.75 and a1 < 2.2 * a0:
                m[:] = 0
                cv2.fillConvexPoly(m, h2, 255)
    return m, best[1], best[0]["score"]


DRIFT = 0.03           # a new camera set-up when the picture has drifted this share of its width from the set-up's start
SNAP_TURN = 0.0        # degrees a side may turn while snapping
SNAP = False           # off: moved sides onto barriers / floor lines more often than it fixed (15 -> 12 of 20). move each side of the outline onto the table's white edge line (see snap_to_lines)


def snap_to_lines(hull, imgs, color=None):
    """Refine a four-sided table outline: each side moves (and turns a little) onto the strongest STILL white line near
    it - the table's edge lines stay put while players move. Outward moves are preferred when the line there is about as
    strong, because colour masks under-cover tables (glare, shading, a player across half the table: matches 8, 11, 17,
    22 of the Nov 2026 test). Returns the new hull, or the old one when no clean four-sided outline comes out."""
    if not SNAP or len(imgs) < 2:
        return hull
    h, w = imgs[0].shape[:2]
    per = cv2.arcLength(hull, True)
    quad4 = None
    for eps in np.linspace(0.01, 0.1, 19):
        q = cv2.approxPolyDP(hull, eps * per, True)
        if len(q) == 4:
            quad4 = q[:, 0].astype(float); break
        if len(q) < 4:
            break
    if quad4 is None or any(on_border(p, w, h) for p in quad4):
        return hull
    pick = imgs[:: max(1, len(imgs) // 10)][:10]
    ev = np.mean([line_mask(cv2.cvtColor(im, cv2.COLOR_BGR2HSV)) > 0 for im in pick], 0)
    still = cv2.dilate((ev >= 0.4).astype(np.uint8), np.ones((3, 3), np.uint8))
    # table-likeness of a strip: the table's own colour (Lab distance from the outline's interior median)
    lab = np.median([cv2.cvtColor(im, cv2.COLOR_BGR2Lab).astype(np.int16) for im in pick[:5]], 0)
    inner = np.zeros((h, w), np.uint8); cv2.fillConvexPoly(inner, quad4.astype(np.int32), 1)
    inner = cv2.erode(inner, np.ones((7, 7), np.uint8))
    if inner.sum() < 50:
        return hull
    c_lab = np.median(lab[inner > 0], 0)
    near_col = (np.abs(lab - c_lab) <= (40, 12, 12)).all(-1)
    cen = quad4.mean(0)
    lines = []
    for i in range(4):
        a, b = quad4[i], quad4[(i + 1) % 4]
        d = (b - a) / (np.linalg.norm(b - a) + 1e-9)
        n = np.array([-d[1], d[0]])
        if np.dot((a + b) / 2 - cen, n) < 0:
            n = -n                                  # outward
        D = max(np.dot(p - a, -n) for p in quad4)   # depth of the outline behind this side
        L = np.linalg.norm(b - a)
        best = []
        for off in np.arange(0.0, 1.1 * D + 1, 2.0):
            for ang in np.radians(np.arange(-SNAP_TURN, SNAP_TURN + 0.1, 1.5)):
                dr = np.array([d[0] * math.cos(ang) - d[1] * math.sin(ang), d[0] * math.sin(ang) + d[1] * math.cos(ang)])
                m0 = (a + b) / 2 + n * off
                ss = np.linspace(-0.5 * L, 0.5 * L, max(12, int(L / 4)))
                xy = (m0[None] + ss[:, None] * dr[None]).round().astype(int)
                ok = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
                if ok.mean() < 0.8:
                    continue
                sup = still[xy[ok, 1], xy[ok, 0]].mean() * ok.mean()
                best.append((sup, off, m0, dr))
        if not best:
            return hull
        top = max(x[0] for x in best)
        here = max(x[0] for x in best if x[1] <= 4)
        if top < 0.5 or here >= 0.3:          # no clear edge line, or this side is on one already: keep it
            lines.append(((a + b) / 2, d)); continue          # no clear edge line: keep the side
        cand = [x for x in best if x[0] >= 0.8 * top]
        cand.sort(key=lambda x: -x[1])                         # outermost first
        chosen = None
        for sup, off, m0, dr in cand:
            if off <= 2:
                chosen = (m0, dr); break
            # the strip gained must look like the table (its colour, or covered by players / the net)
            strip = np.zeros((h, w), np.uint8)
            cv2.fillConvexPoly(strip, np.array([a, b, b + n * off, a + n * off]).astype(np.int32), 1)
            if strip.sum() == 0 or near_col[strip > 0].mean() >= 0.45:
                chosen = (m0, dr); break
        lines.append(chosen if chosen else ((a + b) / 2, d))
    H3 = lambda p, d: np.cross([p[0], p[1], 1.0], [p[0] + d[0], p[1] + d[1], 1.0])
    pts = []
    for i in range(4):
        x = np.cross(H3(*lines[i - 1]), H3(*lines[i]))
        if abs(x[2]) < 1e-9:
            return hull
        pts.append(x[:2] / x[2])
    new = np.array(pts)
    a0, a1 = cv2.contourArea(quad4.astype(np.float32)), cv2.contourArea(new.astype(np.float32))
    if not cv2.isContourConvex(new.astype(np.float32)) or not 0.7 <= a1 / max(1.0, a0) <= 2.6             or (new[:, 0] < -0.05 * w).any() or (new[:, 0] > 1.05 * w).any() or (new[:, 1] < -0.05 * h).any()             or (new[:, 1] > 1.05 * h).any():
        return hull
    return np.clip(new, 0, [w - 1, h - 1]).round().astype(np.int32).reshape(-1, 1, 2)


def mask_iou(a, b):
    i = np.count_nonzero(a & b); u = np.count_nonzero(a | b)
    return i / u if u else 0.0


def quad(hull, w, h):
    """Simplify a convex hull to 4-6 vertices; flag the ones on the picture border (not real corners)."""
    per = cv2.arcLength(hull, True)
    poly = hull
    for eps in np.linspace(0.01, 0.08, 15):
        poly = cv2.approxPolyDP(hull, eps * per, True)
        if len(poly) <= 6:
            # drop extra vertices that sit on the picture border only if we still have >4
            if len(poly) <= 4:
                break
            on = [p for p in poly[:, 0] if not on_border(p, w, h)]
            if len(on) <= 4 and len(poly) <= 6:
                break
    pts = poly[:, 0].astype(float)
    return pts, [on_border(p, w, h) for p in pts]


def on_border(p, w, h, m=4):
    return p[0] <= m or p[1] <= m or p[0] >= w - 1 - m or p[1] >= h - 1 - m


def long_lines(mask, min_len):
    """Elongated components of a mask: [(axis point, unit direction, length, thickness, pixel count)]."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    out = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 15:
            continue
        ys, xs = np.nonzero(lab == i)
        pts = np.stack([xs, ys], 1).astype(np.float32)
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(pts)
        L, T = max(rw, rh), max(1.0, min(rw, rh))
        if L < min_len or L / T < 4:
            continue
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        out.append(((float(x0), float(y0)), (float(vx), float(vy)), float(L), float(T), len(xs)))
    out.sort(key=lambda l: -l[2])
    return out


def clip_line(p, d, hull):
    """Segment of the infinite line p + s*d inside the convex hull."""
    pts = hull.reshape(-1, 2).astype(float)
    ss = []
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        e = b - a
        den = d[0] * (-e[1]) - d[1] * (-e[0])
        if abs(den) < 1e-9:
            continue
        r = a - np.array(p)
        s = (r[0] * (-e[1]) - r[1] * (-e[0])) / den
        u = (d[0] * r[1] - d[1] * r[0]) / den
        if -1e-6 <= u <= 1 + 1e-6:
            ss.append(s)
    if len(ss) < 2:
        return None
    s0, s1 = min(ss), max(ss)
    return [[p[0] + s0 * d[0], p[1] + s0 * d[1]], [p[0] + s1 * d[0], p[1] + s1 * d[1]]]


def angle_diff(d1, d2):
    a = abs(math.degrees(math.atan2(d1[1], d1[0]) - math.atan2(d2[1], d2[0]))) % 180
    return min(a, 180 - a)


def analyse_shot(masks, imgs, color, hip, bodyh, sc):
    """Median mask + median image of one camera set-up -> geometry dict (in original pixels)."""
    h, w = masks[0].shape
    med = (np.mean(np.stack(masks) > 0, axis=0) >= VOTE).astype(np.uint8) * 255
    if np.count_nonzero(med) < 0.003 * h * w:
        return None
    cnts, _ = cv2.findContours(med, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    hull = snap_to_lines(cv2.convexHull(c), imgs, color)
    pts, border = quad(hull, w, h)
    inner = np.zeros((h, w), np.uint8); cv2.fillConvexPoly(inner, hull, 255)
    inner_e = cv2.erode(inner, np.ones((5, 5), np.uint8))
    span = max(np.ptp(hull[:, 0, 0]), np.ptp(hull[:, 0, 1]))
    nets, cents = [], []
    pick = imgs[::max(1, len(imgs) // 8)][:8]
    for img in pick:                   # per frame (a handheld camera blurs thin lines in a median image), then vote
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        top = color_mask(hsv, color) if color in COLORS and color != "black" else np.zeros((h, w), np.uint8)
        # net: dark, not table-coloured band crossing the table (mesh); centre line: thin white line
        medv = float(np.median(hsv[..., 2][(top > 0) & (inner_e > 0)])) if np.any((top > 0) & (inner_e > 0)) else 160.0
        dark = (hsv[..., 2] < min(110, 0.6 * medv)).astype(np.uint8) * 255 & inner_e
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        # thin white lines: brighter than their surroundings (top-hat) and paler than the table top
        tophat = cv2.morphologyEx(hsv[..., 2], cv2.MORPH_TOPHAT, np.ones((9, 9), np.uint8))
        white = ((tophat > 18) & (hsv[..., 1] < 75)).astype(np.uint8) * 255 & inner_e
        for p, d, L, T, n in long_lines(dark, 0.35 * span):
            seg = clip_line(p, d, hull)
            if seg is None:
                continue
            sl = math.dist(*seg)
            if L >= 0.6 * sl:
                seg = sorted(seg)                       # left point first (stable order for the median)
                nets.append((seg, T, min(1.0, L / sl)))
                break
        for p, d, L, T, n in long_lines(white, 0.25 * span):
            if T <= 0.02 * span + 3:
                cents.append(np.array(d) * np.sign(d[0] or 1))
                break
    net = None
    if len(nets) >= max(1, 0.4 * len(pick)):
        net = {"line": np.median(np.array([x[0] for x in nets]), 0).tolist(),
               "thick": float(np.median([x[1] for x in nets])), "cover": float(np.median([x[2] for x in nets])),
               "votes": len(nets) / len(pick)}
    centre = None
    if len(cents) >= max(1, 0.3 * len(pick)):
        d = np.median(np.array(cents), 0)
        d = d / (np.linalg.norm(d) + 1e-9)
        if net is None or angle_diff(d, np.subtract(*net["line"])) > 35:
            centre = {"dir": d, "votes": len(cents) / len(pick)}
    # polygon edges, classified as end lines (parallel to the net) or side lines
    edges = []
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        if border[i] and border[(i + 1) % len(pts)] and (min(a[0], b[0]) <= 4 or max(a[0], b[0]) >= w - 5
                                                        or min(a[1], b[1]) <= 4 or max(a[1], b[1]) >= h - 5):
            if abs(a[0] - b[0]) < 6 or abs(a[1] - b[1]) < 6:   # runs along the picture border: not a table edge
                continue
        kind = None
        dvec = b - a
        if net is not None:
            kind = "end" if angle_diff(dvec, np.subtract(*net["line"])) < 25 else "side"
        elif centre is not None:
            kind = "side" if angle_diff(dvec, centre["dir"]) < 25 else "end"
        edges.append({"a": a, "b": b, "kind": kind, "full": not border[i] and not border[(i + 1) % len(pts)]})
    near = None
    if hip is not None and edges:
        def dist(e):
            a, b = e["a"], e["b"]; ab = b - a; s = np.clip(np.dot(np.array(hip) - a, ab) / (ab @ ab + 1e-9), 0, 1)
            return float(np.linalg.norm(a + s * ab - hip))
        near = min(edges, key=dist)
    true_c = [p for p, bd in zip(pts, border) if not bd]
    if net is not None:
        net["from"] = "image"
    elif len(pts) == 4 and len(true_c) == 4 and len(edges) == 4 and (near is not None or centre is not None):
        # net not seen (thin mesh): with four real corners it is where the diagonals cross, parallel to the end
        # lines (the end lines = the edges across the centre line, else the edge the player stands at + opposite)
        if centre is not None:
            ends = [k for k, e in enumerate(edges) if e["kind"] == "end"]
        else:
            k0 = next(k for k, e in enumerate(edges) if e is near)
            ends = [k0, (k0 + 2) % 4]
        if len(ends) == 2 and abs(ends[0] - ends[1]) == 2:
            H3 = lambda p: np.array([p[0], p[1], 1.0])
            e1, e2 = edges[ends[0]], edges[ends[1]]
            vp = np.cross(np.cross(H3(e1["a"]), H3(e1["b"])), np.cross(H3(e2["a"]), H3(e2["b"])))
            c = np.cross(np.cross(H3(pts[0]), H3(pts[2])), np.cross(H3(pts[1]), H3(pts[3])))
            if abs(c[2]) > 1e-9:
                c = c[:2] / c[2]
                d = (vp[:2] / vp[2] - c) if abs(vp[2]) > 1e-9 * np.linalg.norm(vp) else vp[:2]
                d = d / (np.linalg.norm(d) + 1e-12)
                seg = clip_line(c, d, hull)
                if seg is not None:
                    net = {"line": sorted(seg), "thick": 0.0, "cover": 0.0, "from": "geometry"}
                    for e in edges:
                        e["kind"] = "end" if angle_diff(e["b"] - e["a"], d) < 25 else "side"
    # homography (table cm -> image) when the four real corners and the net (or its geometric estimate) are known
    Hm, ppcm, scale_from = None, None, None
    if len(pts) == 4 and len(true_c) == 4 and net is not None and hip is not None:
        ki = [k for k, e in enumerate(edges) if e["kind"] == "end"]
        ends = [edges[k] for k in ki]
        # the two end lines must be OPPOSITE edges (as for the net above): two neighbouring edges labelled "end"
        # share a corner, the homography then uses that corner twice and is singular (matches 6 and 21, Nov 2026)
        if len(ends) == 2 and len(edges) == 4 and abs(ki[0] - ki[1]) == 2:
            ends.sort(key=lambda e: np.linalg.norm((e["a"] + e["b"]) / 2 - hip))
            ne, fe = ends
            # orient: near end a->b, far end matched so that a's are on the same side
            fa, fb = (fe["a"], fe["b"]) if np.linalg.norm(fe["a"] - ne["a"]) < np.linalg.norm(fe["b"] - ne["a"]) \
                else (fe["b"], fe["a"])
            src = np.array([[0, 0], [0, cc.TABLE_CM[1]], [cc.TABLE_CM[0], 0], [cc.TABLE_CM[0], cc.TABLE_CM[1]]],
                           np.float32)
            dst = np.array([ne["a"], ne["b"], fa, fb], np.float32)
            Hm = cv2.getPerspectiveTransform(src, dst)
            if not np.isfinite(Hm).all() or abs(np.linalg.det(Hm)) < 1e-9:
                Hm = None                           # degenerate corners: no table scale rather than a wrong one
        if Hm is not None:
            # local px/cm at the middle of the near end: the less foreshortened table direction ~ vertical scale
            m = np.array([0.0, cc.TABLE_CM[1] / 2])
            def proj(q):
                v = Hm @ np.array([q[0], q[1], 1.0]); return v[:2] / v[2]
            jx = np.linalg.norm(proj(m + [10, 0]) - proj(m)) / 10
            jy = np.linalg.norm(proj(m + [0, 10]) - proj(m)) / 10
            ppcm, scale_from = max(jx, jy), "homography"
    if ppcm is None and near is not None and near["full"] and near["kind"]:
        ppcm = np.linalg.norm(near["b"] - near["a"]) / (cc.TABLE_CM[1] if near["kind"] == "end" else cc.TABLE_CM[0])
        scale_from = f"{near['kind']} line length (foreshortened: a lower bound)"
    view = None
    if net is not None:
        nd = np.subtract(*net["line"])
        view = "end" if abs(nd[0]) > abs(nd[1]) else "side"
    elif centre is not None:
        view = "end" if abs(centre["dir"][1]) > abs(centre["dir"][0]) else "side"
    S = lambda p: [round(float(p[0]) * sc, 1), round(float(p[1]) * sc, 1)]
    out = {"color": color,
           "polygon": [S(p) for p in pts], "on_border": [bool(b) for b in border],
           "corners_visible": len(true_c),
           "net": None if net is None else {"line": [S(p) for p in net["line"]], "from": net["from"],
                                             "thick_px": round(net["thick"] * sc, 1), "cover": round(net["cover"], 2)},
           "near_edge": None if near is None else {"line": [S(near["a"]), S(near["b"])], "kind": near["kind"],
                                                   "full": near["full"]},
           "centre_line": centre is not None, "view": view,
           "px_per_cm": None if ppcm is None else round(float(ppcm) * sc, 3),
           "scale_from": scale_from,
           "homography": None if Hm is None else (np.diag([sc, sc, 1.0]) @ Hm).tolist()}
    return out


def sample_times(dur, start, end, every):
    end = min(dur, end) if end else dur
    if end - start <= 40:
        return None, start, end           # decode continuously at 4 fps
    n = int((end - start) / every)
    return [start + 0.5 + i * every for i in range(n)], start, end


def hip_at(dense, t):
    k = dense.near(t, 0.3)
    if k is None:
        return None, None
    kp = dense.kp[k]
    hs = [kp[i, :2] for i in (cc.LHIP, cc.RHIP) if kp[i, 2] >= cc.MINC]
    hip = np.mean(hs, 0) if hs else np.array([(dense.box[k, 0] + dense.box[k, 2]) / 2,
                                               dense.box[k, 1] + 0.5 * (dense.box[k, 3] - dense.box[k, 1])])
    return hip, float(dense.box[k, 3] - dense.box[k, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--video", default=None)
    ap.add_argument("--start", type=float, default=0.0); ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--every", type=float, default=3.0)
    ap.add_argument("--me", default="", help="the player's track ids (after the confirm screen)")
    ap.add_argument("--opp", default="", help="the opponent's track ids: the playing table is between the two")
    ap.add_argument("--color", default="auto", choices=["auto", "blue", "green", "black", "olive", "teal"])
    ap.add_argument("--out", default=None, help="write here instead of <run>/table.json (evaluation)")
    ap.add_argument("--box-model", default=str(BOX_MODEL), help="object model for table boxes ('' = none)")
    a = ap.parse_args()
    box_model = None
    if a.box_model and Path(a.box_model).exists():
        try:
            from ultralytics import YOLO
            box_model = YOLO(a.box_model)
        except Exception as e:                 # the table step still works on colour alone
            print(f"table boxes off: {e}")
    box_cache = {}

    def boxes_at(t, im):
        if t not in box_cache:
            box_cache[t] = table_boxes(box_model, im)
        return box_cache[t]
    run = Path(a.run)
    m = cc.meta(run)
    video = a.video or m["video"]
    W, H, dur = m["W"], m["H"], float(m.get("duration") or 0)
    sc = max(W, H) / PROC if max(W, H) > PROC else 1.0
    dense = cc.Dense(run)
    everyone = cc.People(run) if (run / "detections.jsonl").exists() else None   # all but the followed player
    t0 = time.time()
    times, s0, s1 = sample_times(dur, a.start, a.end, a.every)
    samples = []                                         # (t, image, mask, color, score, hip(proc), bodyh(proc))

    # outlines the user confirmed or fixed on the confirm screen (app/table_confirm.py): used instead of guessing
    user = []
    for rec in (cc.load_json(run / "table_confirmed.json", {}) or {}).get("shots", {}).values():
        poly = None
        if rec.get("status") == "confirmed" and rec.get("polygon"):
            poly = (np.array(rec["polygon"], np.float32) / sc).astype(np.int32)
        user.append((rec["t0"] - a.every, rec["t1"] + a.every, rec.get("status"), poly))

    # the two players: per sample, the two most active standing people (sideways movement over their whole track);
    # the midpoint between their hips lies on the playing table (end-on or side-on camera alike)
    det = cc.load_jsonl(run / "detections.jsonl")
    by_tid, by_t = {}, {}
    for r in det:
        if r.get("tid", -1) >= 0:
            by_tid.setdefault(r["tid"], []).append(r); by_t.setdefault(round(r["t"], 2), []).append(r)
    act = {}
    for tid, rs in by_tid.items():
        if len(rs) >= 8:
            cx = [(r["box"][0] + r["box"][2]) / 2 for r in rs]; hh = np.median([r["box"][3] - r["box"][1] for r in rs])
            act[tid] = float(np.std(cx)) / max(1.0, hh)   # per sample: long-tracked bystanders don't dominate
    det_ts = np.array(sorted(by_t)) if by_t else np.zeros(0)

    me = {int(x) for x in a.me.split(",") if x.strip()}
    opp = {int(x) for x in a.opp.split(",") if x.strip()}

    def players_mid(t):
        if not len(det_ts):
            return None
        k = int(np.argmin(np.abs(det_ts - t)))
        if abs(det_ts[k] - t) > 0.6:
            return None
        if me and opp:
            # the two players the user picked: the playing table is between them (reliable, unlike guessing them)
            pm = [r for r in by_t[det_ts[k]] if r["tid"] in me][:1]
            po = [r for r in by_t[det_ts[k]] if r["tid"] in opp][:1]
            rs = pm + po
        elif not USE_GUESSED_PAIR:
            return None
        else:
            rs = [r for r in by_t[det_ts[k]] if r["tid"] in act and (r["box"][3] - r["box"][1]) >= 1.3 * (r["box"][2] - r["box"][0])]
            rs = sorted(rs, key=lambda r: -act[r["tid"]])[:2]
        if len(rs) < 2:
            return None
        hips = []
        for r in rs:
            kp = np.array(r["kp"]); hs = [kp[i, :2] for i in (cc.LHIP, cc.RHIP) if kp[i, 2] >= cc.MINC]
            hips.append(np.mean(hs, 0) if hs else np.array([(r["box"][0] + r["box"][2]) / 2, (r["box"][1] + r["box"][3]) / 2]))
        return (hips[0] + hips[1]) / 2 / sc

    # learn this video's table colour from patches at that midpoint (a first pass over up to 30 frames)
    if a.color == "auto":
        tl = [t for t in (times if times is not None else list(np.arange(s0 + 0.5, s1, 1.0)))]
        patches, in_box = [], []
        for t in tl[:: max(1, len(tl) // 30)]:
            mp = players_mid(t)
            if mp is None and box_model is None:
                continue
            im = cc.grab(video, t, 1 / sc, W=W, H=H)
            if im is None:
                continue
            if mp is not None:
                patches += colour_patches(im, mid=mp)
            if box_model is not None:
                in_box += colour_patches(im, boxes_at(t, im) or None)
        lr = learn_colour(patches) if (me and opp) or USE_LEARNED else None
        src = "the players' midpoint"
        if not lr and in_box:
            lr, src = learn_colour(in_box), "table boxes"   # no picks or no consistent midpoint: the table box
        if lr:
            COLORS["learned"] = lr
            print(f"table colour learned at {src}: HSV {lr[0][0]}-{lr[0][1]}")

    def handle(t, im):
        hip, bh = hip_at(dense, t)
        u = next((x for x in user if x[0] <= t <= x[1]), None)
        hp = None if hip is None else hip / sc
        ppl = [] if hp is None else [(hp, bh / sc)]       # standing people (hip, body height), processing pixels
        for _, kp, pbh in (everyone.interp(t) if everyone is not None else []):
            hs_ = [kp[i, :2] for i in (cc.LHIP, cc.RHIP) if kp[i, 2] >= cc.MINC]
            if hs_ and pbh > 0:
                ppl.append((np.mean(hs_, 0) / sc, pbh / sc))
        if u is not None and u[2] == "none":
            mk, col, score = None, None, 0.0          # the user said there is no table in view here
        elif u is not None and u[3] is not None:
            mk = np.zeros(im.shape[:2], np.uint8)
            cv2.fillConvexPoly(mk, cv2.convexHull(u[3]), 255)
            col = detect(im, a.color, hp, None if bh is None else bh / sc, ppl, players_mid(t),
                         boxes_at(t, im) if box_model else None)[1] or "blue"
            score = 1.0                               # confirmed by the user
        else:
            mk, col, score = detect(im, a.color, hp, None if bh is None else bh / sc, ppl, players_mid(t),
                                    boxes_at(t, im) if box_model else None)
        small = cv2.cvtColor(cv2.resize(im, (64, 36) if im.shape[1] > im.shape[0] else (36, 64)), cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([small], [0, 1], None, [16, 8], [0, 180, 0, 256]).ravel()
        cut = bool(samples) and cv2.compareHist(samples[-1][7], hist, cv2.HISTCMP_CORREL) < 0.7
        # camera movement: phase correlation of the whole (mostly static) picture with the previous sample
        g = cv2.cvtColor(cv2.resize(im, (160, int(round(160 * im.shape[0] / im.shape[1])))),
                         cv2.COLOR_BGR2GRAY).astype(np.float32)
        moved = False
        if samples:
            (dx, dy), resp = cv2.phaseCorrelate(samples[-1][9], g)
            moved = resp < 0.08 or math.hypot(dx, dy) > 0.05 * g.shape[1]
        samples.append((t, im.copy(), mk, col, score, hp, None if bh is None else bh / sc, hist, cut, g, moved))

    if times is None:
        for t, im in cc.frames(video, s0, s1, fps=4, scale=1 / sc, W=W, H=H):
            handle(t, im)
    else:
        for t in times:
            im = cc.grab(video, t, 1 / sc, W=W, H=H)
            if im is not None:
                handle(t, im)
    # camera set-ups from camera MOVEMENT (a cut, or the picture shifting on two samples in a row), not from the table
    # outline: picking the outline per sample flipped between the table and a barrier/towel and gave 52-359
    # "set-ups" for cameras that moved once or twice (Nov 2026 test)
    groups, cur = [], []

    def drifted(ref, s_):
        """The picture has slowly shifted away from the set-up's first sample (a camera drifting or nudged a few % of
        the width: match 7 of the Nov 2026 test kept one set-up for three framings and voted a barrier in)."""
        (dx, dy), resp = cv2.phaseCorrelate(ref[9], s_[9])
        return resp >= 0.08 and math.hypot(dx, dy) > DRIFT * s_[9].shape[1]
    for i, s_ in enumerate(samples):
        new = s_[8] or (s_[10] and i + 1 < len(samples) and samples[i + 1][10])
        if cur and not new and DRIFT and i + 2 < len(samples) and all(drifted(cur[0], x) for x in samples[i:i + 3]):
            new = True
        if cur and new:
            groups.append(cur); cur = []
        cur.append(s_)
    if cur:
        groups.append(cur)
    shots = []
    for grp in groups:
        if times is None and len(grp) < 3 and len(groups) > 1:
            continue                     # camera moving: too few steady frames for a reliable table
        # the table is chosen ONCE per set-up: samples are grouped by where their outline lies, and the place
        # with the most score in total wins (one sample's barrier can't become the table)
        places = []
        for s_ in sorted((x for x in grp if x[2] is not None), key=lambda x: -x[4]):
            for pl in places:
                if mask_iou(pl["rep"], s_[2]) >= 0.5:
                    pl["s"].append(s_); pl["score"] += s_[4]; break
            else:
                places.append({"rep": s_[2], "s": [s_], "score": s_[4]})
        if not places:
            continue
        best = max(places, key=lambda x: x["score"])
        # the camera films its own table, usually the biggest table-like place in the picture: among places scoring
        # close to the best, take the largest (neighbouring tables and barriers scored a little higher in matches
        # 12, 14, 16, 18 of the Nov 2026 test)
        close = [x for x in places if x["score"] >= AREA_TIE * best["score"] and len(x["s"]) >= 0.25 * len(best["s"])]
        pl = max(close, key=lambda x: float(np.median([np.count_nonzero(m_) for m_ in [y[2] for y in x["s"]]])))
        ss = sorted(pl["s"], key=lambda x: x[0])
        cols = [x[3] for x in ss]
        masks = [x[2] > 0 for x in ss]
        q = lines_outline([x[1] for x in grp], [box_cache.get(x[0]) or [] for x in grp], [x[2] for x in ss],
                          float(np.mean([x[4] for x in ss])), [players_mid(x[0]) for x in grp])             if box_model is not None else None
        if q is not None:                # a weak colour place outside the table box: the table's own edge lines
            fill = np.zeros(ss[0][2].shape, np.uint8); cv2.fillConvexPoly(fill, cv2.convexHull(q), 255)
            masks = [fill > 0] * len(ss); cols = ["lines"]
        shots.append({"t0": grp[0][0], "t1": grp[-1][0], "masks": masks, "imgs": [x[1] for x in ss],
                      "color": max(set(cols), key=cols.count), "hips": [x[5] for x in ss if x[5] is not None],
                      "bh": [x[6] for x in ss if x[5] is not None], "scores": [x[4] for x in ss],
                      "agree": len(ss) / max(1, sum(1 for x in grp if x[2] is not None)), "n_samples": len(grp)})
    out_shots = []
    step = 0.25 if times is None else a.every
    for sh in shots:
        hip = np.median(np.array(sh["hips"]), 0) if sh["hips"] else None
        bh = float(np.median(sh["bh"])) if sh["bh"] else None
        g = analyse_shot([(mk.astype(np.uint8) * 255) for mk in sh["masks"]], sh["imgs"], sh["color"], hip, bh, sc)
        if g is None:
            continue
        n = len(sh["masks"])
        stab = float(np.mean([mask_iou(sh["masks"][i], sh["masks"][-1]) for i in range(n)]))
        score = float(np.median(sh["scores"]))
        conf = min(1.0, 0.25 + 0.35 * min(1.0, n / 8) + 0.2 * stab + 0.1 * (g["corners_visible"] >= 4)
                   + 0.1 * (g["net"] is not None)) * (1.0 if hip is not None else 0.7)
        conf *= min(1.0, score / 0.03) * (0.5 + 0.5 * sh["agree"])   # a weak or disputed table is not a sure one
        g.update({"confirmed": score >= 1.0,
                  "t0": round(sh["t0"], 2), "t1": round(sh["t1"], 2), "frames": n, "stability": round(stab, 2),
                  "conf": round(conf, 2), "score": round(score, 4), "agree": round(sh["agree"], 2),
                  "player_hip": None if hip is None else [round(float(v * sc), 1) for v in hip],
                  "player_h_px": None if bh is None else round(bh * sc, 1)})
        out_shots.append(g)
    # extend each set-up halfway to its neighbours' sample times so every moment has one (cuts are within a step)
    for i, g in enumerate(out_shots):
        g["t0"] = round(max(s0, g["t0"] - step / 2), 2); g["t1"] = round(min(s1, g["t1"] + step / 2), 2)
    main_shot = max(out_shots, key=lambda g: g["t1"] - g["t0"], default=None)
    res = {"version": 1, "W": W, "H": H, "video": str(video), "sampled": len(samples),
           "window": [round(s0, 2), round(s1, 2)], "shots": out_shots, "main": out_shots.index(main_shot)
           if main_shot else None, "secs": round(time.time() - t0, 1)}
    cc.write_json(Path(a.out) if a.out else run / "table.json", res, indent=1)
    print(f"table: {len(out_shots)} camera set-up(s) from {len(samples)} frames in {res['secs']} s"
          + (f"; main: {main_shot['corners_visible']} corners, net {'yes' if main_shot['net'] else 'no'}, "
             f"conf {main_shot['conf']}" if main_shot else "; no table found"))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
