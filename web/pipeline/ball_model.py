"""The trained ball detector (ballmodel/train.py) as a candidate source for ball.py (--detector model).

The model was trained on frames scaled so the ball is BALL_PX across, in CROP x CROP crops; ball.py decodes at
that scale (instead of its ~9 px for the classical detector) and hands each frame here. The frame is cut into
overlapping CROP tiles, each run through the ONNX model (DirectML on the GPU, else CPU), boxes merged across tiles.
Candidates come back in ball.py's format: (x, y, r, conf, colour, length, sure, local_shift) in processing pixels,
so tracking, bounces and hits are exactly the classical pipeline's.
"""
import json
from pathlib import Path

import cv2
import numpy as np

ORANGE_H, ORANGE_S = (6, 24), 95        # a clearly orange ball (any background)
# Nov 2026 test (white hall, matches 10/11/22): the orange ball against the white walls measured H 2-11, S 50-131,
# so "S >= 95" called 3 of 7 real crops (and every door lock) "white". A paler orange counts when it is clearly more
# saturated than what is right around it (a white ball is as pale as, or paler than, its background).
PALE_H, PALE_S, PALE_V, PALE_DS = (0, 24), 45, 110, 20     # the door locks (S 53, V 64-73) are dark
GATE_FLOOR = 0.8        # the size gate never assumes a ball smaller than 0.8 x the model's training size


def colour_of(h, s, v=255, ring_s=None):
    """'orange' / 'white' from the median HSV at the ball's centre and the median saturation around it (ring_s,
    None = unknown). Hue wraps: red-orange at 170-180 counts as orange too."""
    hh = h if h < 170 else h - 180
    if ORANGE_H[0] <= hh <= ORANGE_H[1] and s >= ORANGE_S:
        return "orange"
    if PALE_H[0] - 10 <= hh <= PALE_H[1] and s >= PALE_S and v >= PALE_V and (ring_s is None or s - ring_s >= PALE_DS):
        return "orange"
    return "white"


def colour_features(hsv, x, y, r):
    """(h, s, v, ring_s): median HSV of the 3x3 core at (x, y) and the median saturation of a ring 1.6-2.6 r
    around it (the local background), all in processing pixels."""
    hh, ww = hsv.shape[:2]
    p = hsv[max(0, int(y) - 1):min(hh, int(y) + 2), max(0, int(x) - 1):min(ww, int(x) + 2)].reshape(-1, 3)
    if not len(p):
        return None
    R = max(3.0, 2.6 * r)
    x0, x1, y0, y1 = max(0, int(x - R)), min(ww, int(x + R) + 1), max(0, int(y - R)), min(hh, int(y + R) + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.hypot(xx - x, yy - y)
    ring = hsv[y0:y1, x0:x1, 1][(d >= max(2.0, 1.6 * r)) & (d <= R)]
    return (float(np.median(p[:, 0])), float(np.median(p[:, 1])), float(np.median(p[:, 2])),
            float(np.median(ring)) if ring.size else None)


class ModelDetector:
    def __init__(self, path, mode="auto", conf=0.2):
        import onnxruntime as ort
        p = Path(path)
        info = {}
        if p.with_suffix(".json").exists():
            info = json.loads(p.with_suffix(".json").read_text())
        self.ball_px = float(info.get("ball_px", 14.0))
        self.frames = int(info.get("frames", 1))          # 3 = motion model: grey before / now / after as channels
        self.step_s = float(info.get("step_s", 1 / 30))
        opts = ort.SessionOptions(); opts.enable_mem_pattern = False          # required by DirectML
        prov = [x for x in ("DmlExecutionProvider", "CPUExecutionProvider") if x in ort.get_available_providers()]
        try:
            self.sess = ort.InferenceSession(str(p), opts, providers=prov)
        except Exception:                                                      # a GPU problem: the CPU still works
            self.sess = ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.name, self.size = inp.name, int(inp.shape[2])
        self.mode, self.conf = mode, conf
        self.provider = self.sess.get_providers()[0]

    def _run(self, tile, top=50):
        x = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.sess.run(None, {self.name: x})[0][0]                       # (5, N): cx, cy, w, h, score
        out = out[:, out[4] >= self.conf].T
        if len(out) > top:                                                     # an unsure model must not stall NMS
            out = out[np.argsort(-out[:, 4])[:top]]
        return out

    def boxes(self, img):
        """[(cx, cy, w, h, score)] in img pixels."""
        S = self.size
        h, w = img.shape[:2]
        step = S - 48                                                          # overlap: a ball on a seam is seen whole
        xs = list(range(0, max(1, w - S) + 1, step)) or [0]
        ys = list(range(0, max(1, h - S) + 1, step)) or [0]
        if xs[-1] + S < w:
            xs.append(w - S)
        if ys[-1] + S < h:
            ys.append(h - S)
        found = []
        for y0 in ys:
            for x0 in xs:
                tile = np.zeros((S, S, 3), np.uint8) + 114
                part = img[max(0, y0):y0 + S, max(0, x0):x0 + S]
                tile[:part.shape[0], :part.shape[1]] = part
                r = self._run(tile)
                r = r[(r[:, 0] < part.shape[1]) & (r[:, 1] < part.shape[0])]
                found += [(float(cx) + max(0, x0), float(cy) + max(0, y0), float(bw), float(bh), float(sc))
                          for cx, cy, bw, bh, sc in r]
        if not found:
            return []
        b = [[f[0] - f[2] / 2, f[1] - f[3] / 2, f[2], f[3]] for f in found]
        idx = cv2.dnn.NMSBoxes(b, [f[4] for f in found], self.conf, 0.4)
        return [found[i] for i in np.array(idx).flatten()]

    def colour(self, hsv, x, y, r=None):
        if self.mode in ("orange", "white"):
            return self.mode
        f = colour_features(hsv, x, y, r or 3.0)
        return "white" if f is None else colour_of(*f) if r else colour_of(f[0], f[1], f[2])

    def candidates(self, det, prev, cur, Dloc, before=None, after=None):
        """ball.py candidates for frame `cur` (det = ball.py's Detector, for the camera shift). A three-frame model
        also gets the frames step_s before and after (the same order as in training: B = before, G = now,
        R = after)."""
        gp, gc = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY), cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
        dx, dy = det.shift(gc, gp)
        det.cam = (-dx, -dy)
        hsv = cv2.cvtColor(cur, cv2.COLOR_BGR2HSV)
        img = cur
        if self.frames == 3:
            if before is None or after is None:
                return []
            img = np.dstack([cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), gc, cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)])
        out = []
        # a racket or a head is far bigger than a ball. The gate never assumes a ball smaller than the model's own
        # training size: Nov 2026 test, a table found on a towel said "2 px", the gate became 11 px and threw away
        # every real ball (44/44 boxes in match 11, 20/20 in match 22, real balls scored 0.71-0.85)
        gate = 3.5 * max(Dloc, GATE_FLOOR * self.ball_px)
        for cx, cy, bw, bh, sc in self.boxes(img):
            if max(bw, bh) > gate:
                continue
            L, Wd = max(bw, bh), max(1.0, min(bw, bh))
            f = colour_features(hsv, cx, cy, Wd / 2)
            col = self.mode if self.mode in ("orange", "white") else ("white" if f is None else colour_of(*f))
            # the 9th field (colour features) lets ball.py decide the colour over the whole video
            out.append((float(cx), float(cy), float(Wd / 2), round(sc, 3), col, float(L),
                        bool(sc >= 0.5), det.local_shift(gp, gc, cx, cy, Dloc), f))
        return out


class BlurBallDetector:
    """BlurBall / WASB (third_party/blurball, MIT; exported by ballmodel/export_blurball.py) as ball.py's candidate
    source. A multi-frame HRNet trained on table tennis (white balls, fixed cameras, 1280x720 shrunk to 512x288, so
    the ball is about BALL_PX across): it takes the frame before, the frame and the frame after (RGB, ImageNet
    normalisation) and returns a heatmap per frame; blobs in the middle one above THR are the candidates. Same
    candidates() as ModelDetector; boxes() needs the three frames, so the single-picture users (contact, tosses,
    opp_check) keep the trained YOLO model. Chosen by load_detector() when <model>.json says "kind": "blurball".
    Nov 2026 hand-checked frames (ballmodel/eval_blurball.py, whole picture, one guess per frame, no tracking):
    recall 0.75 / precision 0.75 / in play 0.82, against 0.27 for the YOLO model used the same way."""
    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)
    THR = 0.5

    def __init__(self, path, mode="auto", info=None):
        import onnxruntime as ort
        info = info or {}
        self.ball_px = float(info.get("ball_px", 4.0))
        self.frames = 3
        self.step_s = float(info.get("step_s", 1 / 30))
        self.mode = mode
        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.provider = self.sess.get_providers()[0]

    def heat(self, before, cur, after):
        h, w = cur.shape[:2]
        H, W = -(-h // 32) * 32, -(-w // 32) * 32                 # the network needs multiples of 32
        chans = []
        for f in (before, cur, after):
            im = cv2.cvtColor(f, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
            im = (im - self.MEAN) / self.STD
            pad = np.zeros((H, W, 3), np.float32); pad[:h, :w] = im
            chans.append(pad.transpose(2, 0, 1))
        out = self.sess.run(None, {"frames": np.concatenate(chans, 0)[None]})[0][0, 1, :h, :w]
        return 1 / (1 + np.exp(-out))

    def blobs(self, hm):
        """[(cx, cy, length, width, peak)] of each blob above THR; length / width from the blob's spread (blur)."""
        n, lab = cv2.connectedComponents((hm > self.THR).astype(np.uint8))
        out = []
        for i in range(1, n):
            ys, xs = np.nonzero(lab == i)
            w = hm[ys, xs]
            cx, cy = float((xs * w).sum() / w.sum()), float((ys * w).sum() / w.sum())
            if len(xs) >= 3:
                ev = np.linalg.eigvalsh(np.cov(np.vstack([xs, ys])))
                L, Wd = 4 * np.sqrt(max(ev[-1], 0.25)), 4 * np.sqrt(max(ev[0], 0.25))
            else:
                L = Wd = 2.0
            out.append((cx, cy, float(max(L, self.ball_px)), float(max(Wd, self.ball_px * 0.8)), float(w.max())))
        return sorted(out, key=lambda b: -b[4])

    def candidates(self, det, prev, cur, Dloc, before=None, after=None):
        gp, gc = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY), cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
        dx, dy = det.shift(gc, gp)
        det.cam = (-dx, -dy)
        if before is None or after is None:
            return []
        hsv = cv2.cvtColor(cur, cv2.COLOR_BGR2HSV)
        out = []
        for cx, cy, L, Wd, sc in self.blobs(self.heat(before, cur, after))[:12]:
            f = colour_features(hsv, cx, cy, Wd / 2)
            col = self.mode if self.mode in ("orange", "white") else ("white" if f is None else colour_of(*f))
            out.append((cx, cy, float(Wd / 2), round(sc, 3), col, float(L), bool(sc >= 0.7),
                        det.local_shift(gp, gc, cx, cy, Dloc), f))
        return out


def load_detector(path, mode="auto"):
    """The detector for a model file: BlurBallDetector when <model>.json says "kind": "blurball", else ModelDetector."""
    p = Path(path)
    info = json.loads(p.with_suffix(".json").read_text()) if p.with_suffix(".json").exists() else {}
    if info.get("kind") == "blurball":
        return BlurBallDetector(p, mode, info)
    return ModelDetector(p, mode)
