"""Person re-identification embeddings (OSNet-AIN x1.0, MSMT17; models/osnet_ain_x1_0_msmt17.onnx, MIT licence,
sha256 f11a8fa82c3980f13f563210ddf197346bbd8d1bd0dca364c4ad6c4e39794116). Runs on DirectML or CPU via onnxruntime.

embed(images_bgr) -> (N, 512) unit-length embeddings; compare with a dot product (cosine similarity).
"""
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODEL = Path(__file__).resolve().parent.parent / "models" / "osnet_ain_x1_0_msmt17.onnx"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
_sess = None


def session():
    global _sess
    if _sess is None:
        # CPU only: on DirectML (RX 6750 XT) this model's instance-norm layers return NaN; CPU takes ~8 ms a crop
        _sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    return _sess


def embed(images_bgr, batch=32):
    out = []
    for i in range(0, len(images_bgr), batch):
        x = np.stack([((cv2.cvtColor(cv2.resize(im, (128, 256), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
                        .astype(np.float32) / 255.0) - MEAN) / STD for im in images_bgr[i:i + batch]])
        e = session().run(None, {"crops": x.transpose(0, 3, 1, 2).astype(np.float32)})[0]
        out.append(e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9))
    return np.concatenate(out) if out else np.zeros((0, 512), np.float32)


def crop(frame, box, pad=0.05):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    H, W = frame.shape[:2]
    return frame[int(max(0, y0 - pad * h)):int(min(H, y1 + pad * h)), int(max(0, x0 - pad * w)):int(min(W, x1 + pad * w))]


def read_crops(video, items, sample_fps=4.0, width=1920):
    """items: [(t, box)] in source-pixel coordinates, with t on the detection grid (multiples of 1/sample_fps)
    -> list of BGR crops (None where unreadable). One sequential ffmpeg pass at sample_fps, scaled to `width`:
    seeking a 4K video once per crop is ~10x slower."""
    import subprocess
    out = [None] * len(items)
    if not items:
        return out
    cap = cv2.VideoCapture(str(video)); W = cap.get(cv2.CAP_PROP_FRAME_WIDTH); H = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    if not W or not H:
        return out
    w = min(width, int(W)) // 2 * 2; h = int(round(H * w / W)) // 2 * 2; sc = w / W
    want = {}
    for i, (t, box) in enumerate(items):
        want.setdefault(int(round(t * sample_fps)), []).append(i)
    last = max(want)
    cmd = ["ffmpeg", "-v", "error", "-protocol_whitelist", "file,pipe", "-i", str(video), "-an",
           "-vf", f"fps={sample_fps},scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        k, n = 0, w * h * 3
        while k <= last:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            if k in want:
                f = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
                for i in want[k]:
                    c = crop(f, [v * sc for v in items[i][1]])
                    out[i] = c.copy() if c.size else None
            k += 1
    finally:
        proc.kill(); proc.wait()
    return out


def embed_stream(video, items, sample_fps=4.0, width=1920, batch=64):
    """Like embed(read_crops(...)) but in ONE pass that embeds crops in small batches as the video is read, keeping
    only the 512-number embeddings: purity.py embeds ~20,000 crops a video, which as images took several GB of
    memory (the batch run was stopped for low memory on 20 Nov 2026). Returns {item index: embedding}."""
    import subprocess
    out = {}
    if not items:
        return out
    cap = cv2.VideoCapture(str(video)); W = cap.get(cv2.CAP_PROP_FRAME_WIDTH); H = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    if not W or not H:
        return out
    w = min(width, int(W)) // 2 * 2; h = int(round(H * w / W)) // 2 * 2; sc = w / W
    want = {}
    for i, (t, box) in enumerate(items):
        want.setdefault(int(round(t * sample_fps)), []).append(i)
    last = max(want)
    cmd = ["ffmpeg", "-v", "error", "-protocol_whitelist", "file,pipe", "-i", str(video), "-an",
           "-vf", f"fps={sample_fps},scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    pend_i, pend_c = [], []

    def flush():
        if pend_c:
            for i, e in zip(pend_i, embed(pend_c, batch=batch)):
                out[i] = e.astype(np.float32)
            pend_i.clear(); pend_c.clear()
    try:
        k, n = 0, w * h * 3
        while k <= last:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            if k in want:
                f = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
                for i in want[k]:
                    c = crop(f, [v * sc for v in items[i][1]])
                    if c.size:
                        pend_i.append(i); pend_c.append(cv2.resize(c, (128, 256)))
                if len(pend_c) >= batch:
                    flush()
            k += 1
        flush()
    finally:
        proc.kill(); proc.wait()
    return out


def _spread(rows, n):
    rows = [r for r in rows if r.get("conf", 1) > 0.5] or rows
    return [rows[int(i)] for i in np.linspace(0, len(rows) - 1, min(n, len(rows)))] if rows else []


def _iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    return i / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def track_votes(video, by_tid, seeds, excl, tids, seg=2.0, k=4, n_pos=24, n_neg=8, sample_fps=4.0, cooccur=True):
    """Appearance vote per (track, seg-second segment) for each track in tids: similarity to the player's
    prototype (mean of n_pos crops across the seed tracks) minus the best similarity to any rejected person's
    prototype (n_neg crops per excluded track). Averaging k crops per segment is what makes it reliable
    (single crops: ~94% right on the dry run; 4-crop averages: ~99%). One pass over the video.
    Returns {(tid, seg_index): (vote, similarity to the player)}, or None when there is nothing to compare against."""
    items, keys = [], []
    seed_rows = [r for t in seeds for r in by_tid.get(t, [])]
    # the player's prototype from BOTH ends of the table: half the crops from the smaller boxes (far end), half from
    # the bigger ones; spread evenly over the seeds it was mostly the near end and the far end was voted out
    # (Nov 2026 test: 2 of 249 small boxes kept in match 15, 0 of 531 in match 7)
    if seed_rows:
        hs = np.median([r["box"][3] - r["box"][1] for r in seed_rows])
        small = [r for r in seed_rows if r["box"][3] - r["box"][1] < hs]
        big = [r for r in seed_rows if r["box"][3] - r["box"][1] >= hs]
        for r in _spread(small, n_pos // 2) + _spread(big, n_pos - n_pos // 2):
            items.append((r["t"], r["box"])); keys.append(("pos",))
    # a rejected person counts as a negative only where they are seen AT THE SAME TIME as the player, i.e. where they
    # are provably someone else. A wrong "not me" (a track that is mostly the player) otherwise out-voted the player
    # himself: matches 6, 15, 16 of the Nov 2026 test lost 30-50% of the player's frames that way.
    seed_at = {}
    for r in seed_rows:
        seed_at.setdefault(round(r["t"], 3), []).append(r["box"])
    def apart(r):
        return all(_iou(r["box"], b) < 0.3 for b in seed_at.get(round(r["t"], 3), []))
    for t in excl:
        rows = [r for r in by_tid.get(t, []) if round(r["t"], 3) in seed_at and apart(r)] if cooccur             else by_tid.get(t, [])
        for r in _spread(rows, n_neg):
            items.append((r["t"], r["box"])); keys.append(("neg", t))
    for tid in tids:
        segs = {}
        for r in by_tid.get(tid, []):
            segs.setdefault(int(r["t"] // seg), []).append(r)
        for si, rs in segs.items():
            for r in [rs[int(i)] for i in np.linspace(0, len(rs) - 1, min(k, len(rs)))]:
                items.append((r["t"], r["box"])); keys.append(("seg", tid, si))
    ims = read_crops(video, items, sample_fps=sample_fps)
    ok = [i for i, c in enumerate(ims) if c is not None]
    if not ok:
        return None
    groups = {}
    for e, i in zip(embed([ims[i] for i in ok]), ok):
        groups.setdefault(keys[i], []).append(e)
    def mean(es):
        m = np.mean(es, 0)
        return m / (np.linalg.norm(m) + 1e-9)
    def majority(es):
        """Mean of the crops that agree with most of the others (a track that switches person part way would
        otherwise average two people, and the half that is the player out-votes the player)."""
        es = np.array(es)
        for _ in range(2):
            sims = es @ mean(es)
            keep = sims >= np.quantile(sims, 0.3)
            if keep.sum() >= 3:
                es = es[keep]
        return mean(es)
    pos = groups.pop(("pos",), None)
    negs = [majority(v) for key, v in groups.items() if key[0] == "neg"]
    if pos is None or not negs:
        return None
    # seed tracks can contain identity swaps: keep the crops that agree with the MAJORITY of the chosen tracks (drop
    # the least alike 30%, twice). Cleaning against the rejected people instead failed when one of them was partly
    # the player (a track that switches person): it threw out most of the player's own crops (match 7, Nov 2026)
    pos = np.array(pos)
    for _ in range(2):
        sims = pos @ mean(pos)
        keep = sims >= np.quantile(sims, 0.3)
        if keep.sum() >= 4:
            pos = pos[keep]
    pos = mean(pos)
    return {(key[1], key[2]): (float(mean(v) @ pos) - max(float(mean(v) @ n) for n in negs), float(mean(v) @ pos))
            for key, v in groups.items() if key[0] == "seg"}
