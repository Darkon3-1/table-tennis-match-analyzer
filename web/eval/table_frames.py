"""Quick table-finder check on single frames against the outlines marked by eye (eval/table_truth_corners.json):
for tuning pipeline/table.py detect() without re-running whole videos.

python eval/table_frames.py --tag p2 [--per 6] [--picks] [--matches 3-22] [--show]

Per marked set-up, --per frames spread over its time (cached in eval/cache/table_frames), each run through
table.detect() with the same context the table step gives it (the followed player's hip, everyone standing, and
with --picks the midpoint of the picked player and opponent). Prints the median IoU per set-up and the matches whose
set-ups (by duration) mostly reach IoU >= 0.5.
"""
import argparse, json, math, sys
from pathlib import Path

import cv2
import numpy as np

WEB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEB / "pipeline")); sys.path.insert(0, str(WEB / "eval"))
import cvcommon as cc  # noqa: E402
import table as T  # noqa: E402
from replay import matches  # noqa: E402

MEDIAN = False
LEARN = False
LAB = False
BOXES = None           # {frame file: boxes} when --boxes (cached: eval/cache/table_frames/boxes.json)
_model = None


def boxes_for(key, im):
    global _model
    if BOXES is None:
        return None
    if key not in BOXES:
        if _model is None:
            from ultralytics import YOLO
            _model = YOLO(str(T.BOX_MODEL))
        BOXES[key] = T.table_boxes(_model, im)
    return BOXES[key]
CACHE = WEB / "eval" / "cache" / "table_frames"


def poly_iou(a, b, shape):
    ma, mb = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)
    cv2.fillPoly(ma, [np.array(a, np.int32)], 1); cv2.fillPoly(mb, [np.array(b, np.int32)], 1)
    u = np.logical_or(ma, mb).sum()
    return float(np.logical_and(ma, mb).sum() / u) if u else 0.0


def context(run, use_picks):
    dense = cc.Dense(run)
    everyone = cc.People(run) if (run / "detections.jsonl").exists() else None
    pk = cc.load_json(run / "picks.json", {}) or {}
    me, opp = set(pk.get("me", [])), set(pk.get("opp", []))
    by_t = {}
    if use_picks and me and opp:
        for r in cc.load_jsonl(run / "detections.jsonl"):
            if r.get("tid", -1) in me or r.get("tid", -1) in opp:
                by_t.setdefault(round(r["t"], 2), []).append(r)
    ts = np.array(sorted(by_t))

    def at(t, sc):
        hip, bh = T.hip_at(dense, t)
        hp = None if hip is None else hip / sc
        ppl = [] if hp is None else [(hp, bh / sc)]
        for _, kp, pbh in (everyone.interp(t) if everyone is not None else []):
            hs = [kp[i, :2] for i in (cc.LHIP, cc.RHIP) if kp[i, 2] >= cc.MINC]
            if hs and pbh > 0:
                ppl.append((np.mean(hs, 0) / sc, pbh / sc))
        mid = None
        if len(ts):
            k = int(np.argmin(np.abs(ts - t)))
            if abs(ts[k] - t) <= 0.6:
                rs = [r for r in by_t[ts[k]] if r["tid"] in me][:1] + [r for r in by_t[ts[k]] if r["tid"] in opp][:1]
                if len(rs) == 2:
                    hips = []
                    for r in rs:
                        kp = np.array(r["kp"]); hs = [kp[i, :2] for i in (cc.LHIP, cc.RHIP) if kp[i, 2] >= cc.MINC]
                        hips.append(np.mean(hs, 0) if hs else np.array([(r["box"][0] + r["box"][2]) / 2,
                                                                         (r["box"][1] + r["box"][3]) / 2]))
                    mid = (hips[0] + hips[1]) / 2 / sc
        return hp, None if bh is None else bh / sc, ppl, mid
    return at


def gray(im):
    return cv2.cvtColor(cv2.resize(im, (320, int(round(320 * im.shape[0] / im.shape[1])))), cv2.COLOR_BGR2GRAY).astype(np.float32)


def frame(mid, video, t, sc, W, H):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"m{mid}_{t:.1f}.jpg"
    if f.exists():
        return cv2.imread(str(f))
    im = cc.grab(video, t, 1 / sc, W=W, H=H)
    if im is not None:
        cv2.imwrite(str(f), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return im


def run_all(tag, per, use_picks, mids, show=None):
    truth = json.loads((WEB / "eval" / "table_truth_corners.json").read_text())
    right, rows, tiles = [], [], []
    for mid in mids:
        run = WEB / "data" / "eval_runs" / tag / str(mid) / "run"
        m = cc.meta(run); W, H = m["W"], m["H"]
        sc = max(W, H) / T.PROC if max(W, H) > T.PROC else 1.0
        at = context(run, use_picks)
        good = tot = 0.0; meds = []
        T.COLORS.pop("learned", None); T.LAB.clear()
        if LEARN:                            # as the table step: the colour at the players' midpoint, else in the box
            mp, bp, bl, ml = [], [], [], []
            for s in truth[str(mid)]:
                for t in np.linspace(s["t0"], s["t1"], 8):
                    im = frame(mid, m["video"], float(t), sc, W, H)
                    if im is None:
                        continue
                    md = at(float(t), sc)[3]
                    if md is not None:
                        mp += T.colour_patches(im, mid=md); ml += T.colour_patches(im, mid=md, lab=True)
                    bx = boxes_for(f"m{mid}_{float(t):.1f}", im) or None
                    bp += T.colour_patches(im, bx); bl += T.colour_patches(im, bx, lab=True)
            lr = T.learn_colour(mp) or T.learn_colour(bp)
            if lr:
                T.COLORS["learned"] = lr
            ll = (T.learn_lab(ml) or T.learn_lab(bl)) if LAB and not lr else None
            if ll:
                T.LAB["learned_lab"] = ll
        for s in truth[str(mid)]:
            dur = max(1.0, s["t1"] - s["t0"]); tot += dur
            tr = np.array(s["corners"]) / sc
            ious, fr = [], []
            still = frame(mid, m["video"], float(s["t"]), sc, W, H)
            g0 = gray(still)
            for t in np.linspace(s["t0"] + 0.1 * dur, s["t1"] - 0.1 * dur, per):
                im = frame(mid, m["video"], float(t), sc, W, H)
                if im is None:
                    continue
                # the outline was marked on the still at s["t"]: frames where the camera moved are shifted onto it,
                # or skipped when they show a different view
                (dx, dy), resp = cv2.phaseCorrelate(g0, gray(im))
                if resp < 0.05:
                    continue
                k = im.shape[1] / g0.shape[1]
                hp, bh, ppl, md = at(float(t), sc)
                bxs = boxes_for(f"m{mid}_{float(t):.1f}", im)
                mk, col, score = T.detect(im, "auto", hp, bh, ppl, md, bxs)
                if mk is not None and math.hypot(dx, dy) * k > 1:
                    mk = cv2.warpAffine(mk, np.float32([[1, 0, -dx * k], [0, 1, -dy * k]]), (mk.shape[1], mk.shape[0]))
                fr.append((mk, score, col, im, bxs, md))
                if MEDIAN:
                    continue
                if mk is None:
                    ious.append(0.0); continue
                cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
                ious.append(poly_iou(hull.reshape(-1, 2), tr, mk.shape))
                if show is not None and len(ious) == 1:
                    v = im.copy()
                    cv2.polylines(v, [tr.astype(np.int32)], True, (0, 255, 0), 2)
                    cv2.polylines(v, [hull], True, (0, 0, 255), 2)
                    cv2.putText(v, f"m{mid} {col} {ious[-1]:.2f}", (5, 20), 0, 0.6, (255, 255, 0), 2)
                    tiles.append(cv2.resize(v, (480, 270)))
            if MEDIAN:                       # as the table step: places by overlap, the best place's majority mask
                places = []
                for mk, score, col, _, _, _ in sorted((x for x in fr if x[0] is not None), key=lambda x: -x[1]):
                    for pl in places:
                        if T.mask_iou(pl["rep"], mk) >= 0.5:
                            pl["m"].append(mk); pl["score"] += score; break
                    else:
                        places.append({"rep": mk, "m": [mk], "score": score})
                med = 0.0
                if places:
                    best = max(places, key=lambda x: x["score"])
                    close = [x for x in places if x["score"] >= T.AREA_TIE * best["score"] and len(x["m"]) >= 0.25 * len(best["m"])]
                    pl = max(close, key=lambda x: float(np.median([np.count_nonzero(m_) for m_ in x["m"]])))
                    vote = (np.mean(np.stack(pl["m"]) > 0, 0) >= getattr(T, "VOTE", 0.5)).astype(np.uint8)
                    if vote.any():
                        cnts, _ = cv2.findContours(vote, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                        hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
                        hull = T.snap_to_lines(hull, [x[3] for x in fr])
                        if BOXES is not None and hasattr(T, "lines_outline"):
                            q = T.lines_outline([x[3] for x in fr], [x[4] for x in fr], pl["m"],
                                                pl["score"] / len(pl["m"]), [x[5] for x in fr])
                            if q is not None:
                                hull = cv2.convexHull(q)
                        med = poly_iou(hull.reshape(-1, 2), tr, vote.shape)
                        if show is not None:
                            v = frame(mid, m["video"], float(s["t"]), sc, W, H).copy()
                            cv2.polylines(v, [tr.astype(np.int32)], True, (0, 255, 0), 2)
                            cv2.polylines(v, [hull], True, (0, 0, 255), 2)
                            cv2.putText(v, f"m{mid} {med:.2f}", (5, 20), 0, 0.6, (255, 255, 0), 2)
                            tiles.append(cv2.resize(v, (480, 270)))
            else:
                med = float(np.median(ious)) if ious else 0.0
            meds.append(round(med, 2))
            good += dur * (med >= 0.5)
        ok = good >= 0.5 * tot
        right += [mid] if ok else []
        rows.append((mid, ok, meds))
        print(f"match {mid}: {'ok ' if ok else 'BAD'} median IoU per set-up {meds}", flush=True)
    print(f"table right {len(right)}/{len(mids)}; wrong {[r[0] for r in rows if not r[1]]}")
    if show and tiles:
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(show, np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="p2"); ap.add_argument("--per", type=int, default=6)
    ap.add_argument("--picks", action="store_true"); ap.add_argument("--matches", default="3-22")
    ap.add_argument("--boxes", action="store_true", help="give detect() the object model's table boxes")
    ap.add_argument("--learn", action="store_true", help="learn the table colour as the table step does")
    ap.add_argument("--lab", action="store_true", help="also learn a Lab colour in the table box (grey tables)")
    ap.add_argument("--median", action="store_true", help="score the majority mask of the frames (as the table step)")
    ap.add_argument("--show", default=None, help="write a montage (first frame of each set-up) to this file")
    a = ap.parse_args()
    global MEDIAN, BOXES, LEARN, LAB
    MEDIAN, LEARN, LAB = a.median, a.learn, a.lab
    bf = CACHE / "boxes.json"
    if a.boxes:
        BOXES = {k: [(tuple(b), c) for b, c in v] for k, v in json.loads(bf.read_text()).items()} if bf.exists() else {}
    run_all(a.tag, a.per, a.picks, matches(a.matches), a.show)
    if a.boxes:
        bf.write_text(json.dumps(BOXES))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
