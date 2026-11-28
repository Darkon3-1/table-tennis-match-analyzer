"""Pass 2: player gallery and selection, then follow the selected player through the whole video.

python select_player.py gallery <run_dir> [--top 12]
    Writes <run_dir>/gallery.jpg (one numbered thumbnail per long-lived track) and gallery.json.
python select_player.py similar <run_dir> --tracks 3 [--exclude 5] [--top 24]
    Confirm grid (cand.jpg + similar.json): look-alike tracks, each at start / middle / end.
python select_player.py follow <run_dir> --tracks 3,17 [--min-sim 0.80]
    --exclude 5,9 = tracks confirmed NOT to be the player (never chosen).
    Seeds = the chosen track ids (one or more, e.g. the same player before and after a camera cut).
    Every sampled frame gets at most one detection for the player: same seed track, or best clothing-
    signature match above --min-sim (handles cuts and re-identification after occlusion).
    --reid (needs --exclude): OSNet appearance vote per 2 s of each candidate track; stretches that look more
    like a rejected person than the player, or too unlike the player, are dropped (catches ID swaps).
    Writes <run_dir>/player.jsonl ({"t", "box", "kp", "sim", "how"}) and prints coverage.
    --suffix _opp: follow someone else (the opponent) into player_opp.jsonl instead (same method).
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def load(run):
    rows = [json.loads(l) for l in (run / "detections.jsonl").open(encoding="utf-8")]
    meta = json.load(open(run / "detect_meta.json"))
    return rows, meta


def crop(video, t, box, h=260):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, fr = cap.read()
    if not ok:
        return np.zeros((h, h // 2, 3), np.uint8)
    x0, y0, x1, y1 = [int(v) for v in box]
    pad = int(0.1 * (y1 - y0))
    im = fr[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
    s = h / max(1, im.shape[0])
    return cv2.resize(im, (max(1, int(im.shape[1] * s)), h))


MIXED_SIM = 0.90      # thirds of a track less alike than this (clothing signature): probably two people. Nov 2026 test:
                      # clean tracks 0.92-1.00, tracks that switched person 0.33-0.90 (a few up to 0.96)


def track_mixed(thirds):
    sig = [np.mean([r["sig"] for r in th if r.get("sig")], axis=0) if any(r.get("sig") for r in th) else None
           for th in thirds]
    sig = [s_ for s_ in sig if s_ is not None]
    if len(sig) < 2:
        return False
    cos = lambda x, y: float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9))
    return min(cos(sig[i], sig[j]) for i in range(len(sig)) for j in range(i + 1, len(sig))) < MIXED_SIM


GROUP_SIM = 0.80      # OSNet similarity above which two track pieces are taken to be the same person


def people_groups(run, by):
    """Group track pieces into people with the re-identification embeddings from pipeline/purity.py: greedy
    agglomerative merging of piece prototypes above GROUP_SIM, never merging two pieces seen at the same moment in
    different places (one person can't be in two places). Returns groups sorted by activity (standing samples, mostly
    in pieces that move), each {"tid": the largest piece, "tids", "rows", "score"}; [] without embeddings."""
    f = Path(run) / "reid_emb.npz"
    if not f.exists():
        return []
    z = np.load(f)
    E = defaultdict(list)
    for tid, e in zip(z["tid"], z["emb"].astype(np.float32)):
        E[int(tid)].append(e)
    unit = lambda v: v / (np.linalg.norm(v) + 1e-9)
    pieces = []
    for tid, rs in by.items():
        es = E.get(tid)
        if not es or len(rs) < 8:
            continue
        es = np.array(es)
        for _ in range(2):                    # majority prototype: robust to a missed switch near an end
            sims = es @ unit(es.mean(0))
            keep = sims >= np.quantile(sims, 0.3)
            if keep.sum() >= 3:
                es = es[keep]
        hw = [(r["box"][3] - r["box"][1]) / max(1.0, r["box"][2] - r["box"][0]) for r in rs]
        stand = sum(1 for x in hw if x >= 1.8)
        cx = np.array([(r["box"][0] + r["box"][2]) / 2 for r in rs]); h = np.median([r["box"][3] - r["box"][1] for r in rs])
        moving = float(np.std(cx)) > 0.15 * h
        pieces.append({"tid": tid, "rows": rs, "proto": unit(es.mean(0)), "n": len(rs),
                       "score": stand * (1.0 if moving else 0.2), "ts": {round(r["t"], 3): r["box"] for r in rs}})
    if not pieces:
        return []
    k = len(pieces)
    P = np.array([p["proto"] for p in pieces])
    S = P @ P.T

    def iou(a_, b_):
        x0, y0, x1, y1 = max(a_[0], b_[0]), max(a_[1], b_[1]), min(a_[2], b_[2]), min(a_[3], b_[3])
        i = max(0, x1 - x0) * max(0, y1 - y0)
        return i / max(1e-9, (a_[2] - a_[0]) * (a_[3] - a_[1]) + (b_[2] - b_[0]) * (b_[3] - b_[1]) - i)
    # seen at the same moment, in different places: EVERY such pair (checking only look-alike pairs let two people
    # join one group through other pieces - match 12: Person 15 and Person 10 in one card)
    at = defaultdict(list)
    for i, p_ in enumerate(pieces):
        for t, box in p_["ts"].items():
            at[t].append((i, box))
    together = np.zeros((k, k), np.int32)
    for t, lst in at.items():
        for x in range(len(lst)):
            for y in range(x + 1, len(lst)):
                (i, bi), (j, bj) = lst[x], lst[y]
                if iou(bi, bj) < 0.3:
                    together[i, j] += 1; together[j, i] += 1
    apart = together >= 2
    # greedy merging: the most alike pair of groups first, never two groups with a piece seen apart at the same time.
    # One row of the similarity matrix is updated per merge (the first version recomputed every pair: hours).
    W = P * np.array([p["n"] for p in pieces], float)[:, None]       # size-weighted prototype sums
    unitn = lambda M: M / (np.linalg.norm(M, axis=-1, keepdims=True) + 1e-9)
    G = unitn(W) @ unitn(W).T
    alive = np.ones(k, bool)
    members = {i: [i] for i in range(k)}
    while True:
        M = np.where(apart | ~alive[None, :] | ~alive[:, None], -1.0, G)
        np.fill_diagonal(M, -1.0)
        i, j = np.unravel_index(int(np.argmax(M)), M.shape)
        if M[i, j] <= GROUP_SIM:
            break
        W[i] += W[j]; alive[j] = False
        members[i] += members.pop(j)
        apart[i] |= apart[j]; apart[:, i] |= apart[:, j]
        G[i] = G[:, i] = unitn(W) @ unitn(W[i])
    groups = []
    for ms in members.values():
        ps = [pieces[i] for i in ms]
        rep = max(ps, key=lambda p: p["n"])
        groups.append({"tid": rep["tid"], "tids": [p["tid"] for p in ps], "score": sum(p["score"] for p in ps),
                       "rows": sorted((r for p in ps for r in p["rows"]), key=lambda r: r["t"])})
    groups.sort(key=lambda g: -g["score"])
    return groups


def gallery(a):
    run = Path(a.run)
    rows, meta = load(run)
    by = defaultdict(list)
    for r in rows:
        if r["tid"] >= 0:
            by[r["tid"]].append(r)
    groups = people_groups(run, by)
    if groups:
        # people, not tracks: the pieces of one person (after pipeline/purity.py split the tracks at switches) are
        # grouped by appearance, and people are ranked by time spent standing and moving (the players), not by
        # track length (seated spectators and posters filled the screen; the player was split into short tracks)
        ranked = [(g["tid"], g["rows"], g["tids"]) for g in groups[: a.top]]
    else:
        # no appearance embeddings (older runs): rank tracks by how long they last
        ranked = [(t, rs, [t]) for t, rs in sorted(by.items(), key=lambda kv: -len(kv[1]))[: a.top]]
    if not ranked:
        json.dump([], open(run / "gallery.json", "w"))
        print("no people found in the video")
        return
    tiles, info = [], []
    for n, (tid, rs, tids) in enumerate(ranked, 1):
        # three pictures per track (best box in its first, middle and last third): the tracker often moves a track
        # from one person to another (a player -> a seated spectator), and ONE picture made people pick the wrong
        # track or reject their own (Nov 2026 test). A track whose thirds look different is flagged.
        rs = sorted(rs, key=lambda r: r["t"])
        k = max(1, len(rs) // 3)
        thirds = [rs[:k], rs[k:2 * k] or rs[:k], rs[2 * k:] or rs[-k:]]
        picks = [max(th, key=lambda r: r["conf"] * (r["box"][3] - r["box"][1])) for th in thirds]
        crops = [crop(meta["video"], r["t"], r["box"], h=220) for r in picks]
        im = np.hstack([cv2.copyMakeBorder(c, 0, 0, 0, 4, cv2.BORDER_CONSTANT, value=(0, 0, 0)) for c in crops])
        mixed = track_mixed(thirds)
        im = cv2.copyMakeBorder(im, 34, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        cv2.putText(im, f"#{n}" + ("  2 people?" if mixed else ""), (4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 140, 255) if mixed else (0, 255, 255), 2)
        tiles.append(im)
        hgt = np.median([r["box"][3] - r["box"][1] for r in rs])
        info.append({"n": n, "tid": tid, "frames": len(rs), "first": rs[0]["t"], "last": rs[-1]["t"],
                     "median_height_px": round(float(hgt)), "thumb_t": picks[1]["t"],
                     "thumbs_t": [r["t"] for r in picks], "mixed": bool(mixed), "tids": sorted(tids)})
    H = max(t.shape[0] for t in tiles)
    rowsz = 3                       # three pictures per track: three tracks a row
    x = 0
    for i, (t, inf) in enumerate(zip(tiles, info)):   # where each picture sits: the pick screen shows it on its own
        x = 0 if i % rowsz == 0 else x
        inf["tile"] = [x, (i // rowsz) * (H + 6), t.shape[1], H]
        x += t.shape[1] + 6
    tiles = [cv2.copyMakeBorder(t, 0, H - t.shape[0], 0, 6, cv2.BORDER_CONSTANT, value=(0, 0, 0)) for t in tiles]
    lines = [np.hstack(tiles[i:i + rowsz]) for i in range(0, len(tiles), rowsz)]
    Wm = max(l.shape[1] for l in lines)
    lines = [cv2.copyMakeBorder(l, 0, 6, 0, Wm - l.shape[1], cv2.BORDER_CONSTANT, value=(0, 0, 0)) for l in lines]
    cv2.imwrite(str(run / "gallery.jpg"), np.vstack(lines))
    json.dump(info, open(run / "gallery.json", "w"), indent=1)
    for i in info:
        print(i)


def _iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    return i / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def _reid_similarity(meta, seed_rows, pool, per_track=4, n_pos=24):
    """{tid: OSNet similarity of the track (mean of a few crops) to the chosen tracks (crops from both ends)}, or {}
    when the re-ID model isn't installed (then the colour similarity is used)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import reid
        if not reid.MODEL.exists():
            return {}
    except Exception:
        return {}
    hs = np.median([r["box"][3] - r["box"][1] for r in seed_rows])
    pos = reid._spread([r for r in seed_rows if r["box"][3] - r["box"][1] < hs], n_pos // 2) +         reid._spread([r for r in seed_rows if r["box"][3] - r["box"][1] >= hs], n_pos - n_pos // 2)
    items, keys = [(r["t"], r["box"]) for r in pos], [None] * len(pos)
    for c in pool:
        for r in reid._spread(c["rs"], per_track):
            items.append((r["t"], r["box"])); keys.append(c["tid"])
    emb = {}
    npz = Path(meta.get("run") or "") / "reid_emb.npz"
    if npz.exists():                        # embeddings saved by pipeline/purity.py: no second pass over the video
        z = np.load(npz)
        known = {(round(float(t), 2), tuple(int(round(v)) for v in b)): e
                 for t, b, e in zip(z["t"], z["box"], z["emb"].astype(np.float32))}
        for i, (t, b) in enumerate(items):
            e = known.get((round(t, 2), tuple(int(round(v)) for v in b)))
            if e is not None:
                emb[i] = e
    missing = [i for i in range(len(items)) if i not in emb]
    if missing:
        ims = reid.read_crops(meta["video"], [items[i] for i in missing], sample_fps=meta.get("sample_fps", 4))
        ok_m = [i for i, im in zip(missing, ims) if im is not None]
        if ok_m:
            emb.update(zip(ok_m, reid.embed([im for im in ims if im is not None])))
    ok = sorted(emb)
    if not ok:
        return {}
    P = [emb[i] for i in ok if keys[i] is None]
    if not P:
        return {}
    p = np.mean(P, 0); p /= np.linalg.norm(p) + 1e-9
    out = defaultdict(list)
    for i in ok:
        if keys[i] is not None:
            out[keys[i]].append(emb[i])
    res = {}
    for tid, es in out.items():
        m = np.mean(es, 0); res[tid] = round(float(m @ p / (np.linalg.norm(m) + 1e-9)), 3)
    return res


def similar(a):
    """Confirm grid: tracks that look like the chosen ones, each shown at its start, middle and end
    (trackers can swap identities mid-track, so one picture per track is not enough)."""
    run = Path(a.run)
    rows, meta = load(run)
    seeds = {int(x) for x in a.tracks.split(",")}
    excl = {int(x) for x in a.exclude.split(",")} if a.exclude else set()
    by = defaultdict(list)
    for r in rows:
        if r["tid"] >= 0:
            by[r["tid"]].append(r)
    ref = np.mean([r["sig"] for t in seeds for r in by.get(t, [])], 0)
    ref /= np.linalg.norm(ref) + 1e-9
    seed_rows = [r for t in seeds for r in by.get(t, [])]
    seed_h = np.median([r["box"][3] - r["box"][1] for r in seed_rows])
    seed_at = defaultdict(list)
    for r in seed_rows:
        seed_at[round(r["t"], 3)].append(r["box"])
    pool = []
    for tid, rs in by.items():
        if tid in seeds or tid in excl or len(rs) < a.min_frames:
            continue
        # the player can't be in two places: a track seen next to a chosen track at the same moment is someone else
        both = sum(1 for r in rs if any(_iou(r["box"], b) < 0.3 for b in seed_at.get(round(r["t"], 3), [])))
        if both > 0.2 * len(rs):
            continue
        hw = np.median([(r["box"][3] - r["box"][1]) / max(1.0, r["box"][2] - r["box"][0]) for r in rs])
        if hw < 1.4:
            continue                  # seated people and wide boxes (posters, a group): not a player at the table
        s = np.mean([r["sig"] for r in rs], 0); csim = float(s @ ref / (np.linalg.norm(s) + 1e-9))
        h = float(np.median([r["box"][3] - r["box"][1] for r in rs]))
        pool.append({"tid": tid, "rs": rs, "colour": csim, "h": h})
    # rank by how alike the people look (OSNet re-identification) rather than by shirt colour alone: club-mates in
    # the same shirt ranked above the player's own tracks (match 6), and the size filter (0.33-3x) hid the player's
    # tracks at the other end of the table (Nov 2026 test). Both ends are offered: up to a third of the places go
    # to tracks of a clearly different size than the picks.
    sim = _reid_similarity(dict(meta, run=str(run)), seed_rows, pool)
    for c in pool:
        c["sim"] = sim.get(c["tid"], c["colour"])
    pool.sort(key=lambda c: -c["sim"])
    other = [c for c in pool if not (0.6 * seed_h < c["h"] < 1.6 * seed_h)][: a.top // 3]
    rest = [c for c in pool if c not in other][: a.top - len(other)]
    cands = [(c["sim"], c["tid"], c["rs"]) for c in sorted(other + rest, key=lambda c: -c["sim"])]
    tiles, info = [], []
    for n, (sim, tid, rs) in enumerate(cands, 1):
        pics = [crop(meta["video"], r["t"], r["box"], h=170) for r in (rs[0], rs[len(rs) // 2], rs[-1])]
        hh = max(p.shape[0] for p in pics)
        strip = np.hstack([cv2.copyMakeBorder(p, 0, hh - p.shape[0], 0, 3, cv2.BORDER_CONSTANT) for p in pics])
        strip = cv2.copyMakeBorder(strip, 28, 0, 0, 8, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        cv2.putText(strip, f"#{n}", (4, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(strip)
        info.append({"n": n, "tid": tid, "frames": len(rs), "first": rs[0]["t"], "last": rs[-1]["t"],
                     "similarity": round(sim, 3)})
    if not tiles:
        json.dump([], open(run / "similar.json", "w")); print("no similar tracks"); return
    W = max(t.shape[1] for t in tiles); H = max(t.shape[0] for t in tiles)
    cols = max(1, 1800 // W)
    for i, (t, inf) in enumerate(zip(tiles, info)):   # where each look-alike sits (without the 3 + 8 px right margin)
        inf["tile"] = [(i % cols) * W, (i // cols) * (H + 6), t.shape[1] - 11, H]
    tiles = [cv2.copyMakeBorder(t, 0, H - t.shape[0] + 6, 0, W - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]
    rows_ = [np.hstack(tiles[i:i + cols] + [np.zeros_like(tiles[0])] * (cols - len(tiles[i:i + cols])))
             for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(run / "cand.jpg"), np.vstack(rows_))
    json.dump(info, open(run / "similar.json", "w"), indent=1)
    print(f"{len(info)} similar tracks -> cand.jpg")


REID_SEG = 2.0


def _reid_votes(a, meta, rows, ref, seeds, excl, seed_h):
    """OSNet appearance votes for every track that could be chosen: the seed tracks (to catch identity swaps)
    and the look-alikes that pass the clothing-signature and size checks somewhere."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import reid
    by_tid = defaultdict(list)
    for r in rows:
        if r["tid"] >= 0:
            by_tid[r["tid"]].append(r)
    tids = set(seeds)
    for r in rows:
        if r["tid"] >= 0 and r["tid"] not in excl and r["tid"] not in tids:
            s = np.array(r["sig"], np.float32)
            h = r["box"][3] - r["box"][1]
            if 0.5 * seed_h < h < 2.0 * seed_h and float(s @ ref / (np.linalg.norm(s) + 1e-9)) >= a.min_sim - 0.05:
                tids.add(r["tid"])
    return reid.track_votes(meta["video"], by_tid, seeds, excl, sorted(tids), seg=REID_SEG,
                            sample_fps=meta.get("sample_fps", 4))


def follow(a):
    run = Path(a.run)
    rows, meta = load(run)
    seeds = {int(x) for x in a.tracks.split(",")}
    excl = {int(x) for x in a.exclude.split(",")} if a.exclude else set()
    seed_sigs = np.array([r["sig"] for r in rows if r["tid"] in seeds], np.float32)
    if not len(seed_sigs):
        sys.exit("no detections for those tracks")
    ref = seed_sigs.mean(0)
    ref /= np.linalg.norm(ref) + 1e-9
    # negative reference: the rejected people (tracks can swap identity when two players overlap)
    neg_sigs = np.array([r["sig"] for r in rows if r["tid"] in excl], np.float32)
    neg = neg_sigs.mean(0) / (np.linalg.norm(neg_sigs.mean(0)) + 1e-9) if len(neg_sigs) else None
    seed_h = np.median([r["box"][3] - r["box"][1] for r in rows if r["tid"] in seeds])
    by_t = defaultdict(list)
    for r in rows:
        by_t[r["t"]].append(r)
    votes, n_reid = None, 0
    if a.reid and excl:
        votes = _reid_votes(a, meta, rows, ref, seeds, excl, seed_h)
    out, n_seed, n_sig = [], 0, 0
    last = None
    for t in sorted(by_t):
        cands = []
        for r in by_t[t]:
            if r["tid"] in excl:
                continue   # confirmed "not me" tracks are never chosen
            s = np.array(r["sig"], np.float32)
            sim = float(s @ ref / (np.linalg.norm(s) + 1e-9))
            h = r["box"][3] - r["box"][1]
            size_ok = 0.5 * seed_h < h < 2.0 * seed_h
            # at the other end of the table (players change ends) the size differs 2-3x: still the player, but only
            # with a clearly stronger likeness
            far_ok = 0.33 * seed_h < h < 3.0 * seed_h
            # continuity bonus: close to the previous position
            near = 0.0
            if last is not None and t - last["t"] < 1.5:
                cx = (r["box"][0] + r["box"][2]) / 2; px = (last["box"][0] + last["box"][2]) / 2
                near = 0.05 if abs(cx - px) < 0.5 * h else 0.0
            margin = sim - float(s @ neg / (np.linalg.norm(s) + 1e-9)) if neg is not None else 1.0
            if margin < a.neg_margin and r["tid"] not in seeds:
                # looks more like the (average) rejected person than like the player. Not applied to the player's
                # own confirmed tracks any more: the average of all rejected people (seated spectators, posters)
                # was close to the player's colours and threw away 200-400 good frames a match (Nov 2026 test);
                # identity swaps inside a seed track are the re-ID vote's job below
                continue
            if votes is not None and r["tid"] >= 0:
                v = votes.get((r["tid"], int(t // REID_SEG)))
                seed = r["tid"] in seeds   # the player's own tracks: only a stretch that looks more like someone
                #                            else is dropped (no similarity floor: far-end crops fell under 0.82)
                floor = a.seed_min_sim if seed else a.reid_min_sim
                if v is not None and (v[0] < (0.0 if seed else a.reid_margin) or v[1] < floor):
                    n_reid += 1
                    continue   # this stretch of the track looks more like a rejected person (e.g. an ID swap)
            if r["tid"] in seeds:
                cands.append((2.0, sim, r, "seed"))
            elif size_ok and sim + near >= a.min_sim:
                cands.append((sim + near, sim, r, "sig"))
            elif far_ok and sim >= a.min_sim + 0.06:
                cands.append((sim, sim, r, "sig"))
        if cands:
            score, sim, r, how = max(cands, key=lambda c: c[0])
            n_seed += how == "seed"; n_sig += how == "sig"
            last = r
            out.append({"t": t, "box": r["box"], "kp": r["kp"], "sim": round(sim, 3), "how": how, "tid": r["tid"]})
    suffix = _suffix(getattr(a, "suffix", ""))
    if getattr(a, "court", False):
        # the two players at this table (pipeline/court.py): pieces at the same table that look like this person
        # and not like the other player; needs table.json, reid_emb.npz and the other player's tracks
        import court as court_mod
        other = {int(x) for x in a.other.split(",")} if a.other else set()
        add, msg = court_mod.extend(run, rows, out, seeds, excl - other, other)
        out = sorted(out + add, key=lambda o: o["t"])
        print("court: " + msg)
    with (run / f"player{suffix}.jsonl").open("w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    total = len(by_t)
    if not total:
        sys.exit("no people were detected in the video")
    print(f"{'opponent' if suffix else 'player'} found in {len(out)} of {total} sampled frames ({len(out) / total:.0%}); "
          f"seed-track {n_seed}, signature match {n_sig}" + (f"; re-ID dropped {n_reid} detections" if votes else ""))
    if not suffix:
        g = coverage_gaps(run, rows, [o["t"] for o in out], seeds, excl)
        if g["gaps"]:
            print("not followed while someone active was in view: " +
                  ", ".join(f"{x['t0']:.0f}-{x['t1']:.0f} s" for x in g["gaps"]) +
                  f" ({len(g['cards'])} picture(s) to offer)")


GAP_WIN = 30.0         # s: the stretch a coverage gap is measured over
GAP_SHARE = 0.3        # followed in less than this share of a window...
GAP_ACTIVE = 0.5       # ...while a standing, unchosen person was seen in at least this share of it


def coverage_gaps(run, rows, followed_t, seeds, excl):
    """Where the player was probably lost (feature plan 2.7): 30 s windows in which the player was followed in under
    30% of the samples while standing people that weren't chosen or rejected were seen most of the time (players
    change ends; the picks often covered one end only - Nov 2026 test: 30-60% of most matches unanalysed). Offers the
    picture-screen cards (gallery.json people) seen most in those stretches. Writes coverage_gaps.json."""
    run = Path(run)
    known = set(seeds) | set(excl)
    ts = sorted({r["t"] for r in rows})
    if not ts:
        return {"gaps": [], "cards": []}
    fol = set(round(t, 2) for t in followed_t)
    # "active" = a piece that moves sideways (players do; seated spectators don't). Box shape alone doesn't work:
    # at the far end the table hides the player's legs, so his box isn't tall (match 15)
    pts = defaultdict(list)
    for r in rows:
        if r["tid"] >= 0:
            b = r["box"]; pts[r["tid"]].append(((b[0] + b[2]) / 2, b[3] - b[1]))
    moving = {tid for tid, v in pts.items()
              if len(v) >= 8 and float(np.std([x for x, _ in v])) > 0.25 * float(np.median([h for _, h in v]))}
    active = defaultdict(int)
    for r in rows:
        if r["tid"] in moving and r["tid"] not in known:
            active[round(r["t"], 2)] = 1
    wins, t = [], ts[0]
    while t < ts[-1]:
        inw = [x for x in ts if t <= x < t + GAP_WIN]
        if inw:
            share_f = sum(1 for x in inw if round(x, 2) in fol) / len(inw)
            share_a = sum(1 for x in inw if active.get(round(x, 2))) / len(inw)
            if share_f < GAP_SHARE and share_a >= GAP_ACTIVE:
                if wins and abs(wins[-1][1] - t) < 1e-6:
                    wins[-1][1] = t + GAP_WIN
                else:
                    wins.append([t, t + GAP_WIN])
        t += GAP_WIN
    gaps = [{"t0": round(a_, 1), "t1": round(min(b_, ts[-1]), 1)} for a_, b_ in wins]
    cards = []
    try:
        gal = json.loads((run / "gallery.json").read_text())
    except (OSError, ValueError):
        gal = []
    if gaps:
        in_gap = lambda x: any(g["t0"] <= x <= g["t1"] for g in gaps)
        by = defaultdict(int)
        for r in rows:
            if in_gap(r["t"]) and r["tid"] in moving and r["tid"] not in known:
                by[r["tid"]] += 1               # active people only, in pieces not yet chosen or rejected
        for c in gal:
            # a card can mix pieces already chosen (often the player at the other end) with unchosen ones in the
            # gap: it is offered for the unchosen ones
            n = sum(by[x] for x in set(c.get("tids") or [c["tid"]]))
            if n >= 12:
                cards.append((n, c["n"]))
    out = {"gaps": gaps, "cards": [n for _, n in sorted(cards, reverse=True)[:6]],
           "followed_share": round(len(fol) / len(ts), 3)}
    (run / "coverage_gaps.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out

def _suffix(s):
    """--suffix: '' (the player, default) or e.g. '_opp' (the opponent): letters/underscore only."""
    import re
    if not re.fullmatch(r"(_[a-z]{1,10})?", s or ""):
        raise SystemExit("--suffix must be empty or like _opp")
    return s or ""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("gallery"); g.add_argument("run"); g.add_argument("--top", type=int, default=12)
    m = sp.add_parser("similar"); m.add_argument("run"); m.add_argument("--tracks", required=True)
    m.add_argument("--exclude", default=""); m.add_argument("--top", type=int, default=24)
    m.add_argument("--min-frames", type=int, default=8)
    f = sp.add_parser("follow"); f.add_argument("run"); f.add_argument("--tracks", required=True)
    f.add_argument("--min-sim", type=float, default=0.80)
    f.add_argument("--exclude", default="", help="track ids confirmed NOT to be the player")
    f.add_argument("--neg-margin", type=float, default=0.0,
                   help="required similarity margin over the rejected people's mean signature")
    f.add_argument("--reid", action="store_true",
                   help="also check each 2 s stretch of a track by appearance (OSNet) against the rejected people")
    f.add_argument("--reid-margin", type=float, default=0.03,
                   help="appearance margin a non-seed look-alike track needs over the rejected people")
    f.add_argument("--reid-min-sim", type=float, default=0.82,
                   help="minimum appearance similarity to the player (dry run: player 0.83-0.97, others <= 0.81); "
                        "catches people who look unlike every rejected track, e.g. seen from the front")
    f.add_argument("--seed-min-sim", type=float, default=0.0,
                   help="re-ID similarity floor for the chosen tracks themselves (0 = none: far-end crops of the "
                        "player fall under 0.82; the opponent follow uses a floor against spectator stretches)")
    f.add_argument("--court", action="store_true", help="add pieces of this person at the same table (pipeline/court.py)")
    f.add_argument("--other", default="", help="the other player's track ids (required for --court)")
    f.add_argument("--suffix", default="", help="'_opp': follow the opponent into player_opp.jsonl (default: the player)")
    a = ap.parse_args()
    {"gallery": gallery, "similar": similar, "follow": follow}[a.cmd](a)
