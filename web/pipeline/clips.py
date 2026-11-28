"""Short clip around one stroke, cropped to the player (H.264 mp4, no audio). Cached; the source is only read.

python clips.py <run_dir> <t> [--before 1.2] [--after 0.8] [--height 540]
or import: clip(run_dir, t) -> path
"""
import json, subprocess, sys
from pathlib import Path

import numpy as np


def clip(run_dir, t, before=1.2, after=0.8, height=540):
    run = Path(run_dir)
    out = run / "clips" / f"c_{t:.2f}.mp4"
    if out.exists():
        return out
    out.parent.mkdir(exist_ok=True)
    meta = json.load(open(run / "detect_meta.json"))
    boxes = []
    with open(run / "dense.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if t - before <= r["t"] <= t + after:
                boxes.append(r["box"])
    if not boxes:
        raise ValueError("player not tracked at this time")
    b = np.array(boxes)
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    h = y1 - y0; pad = 0.3 * h
    W, H = meta["W"], meta["H"]
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad); x1, y1 = min(W, x1 + pad), min(H, y1 + 0.1 * h)
    w2, h2 = int(x1 - x0) // 2 * 2, int(y1 - y0) // 2 * 2
    import uuid
    tmp = out.with_name(f"{out.stem}.{uuid.uuid4().hex[:8]}.tmp.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{max(0, t - before):.3f}", "-t", f"{before + after:.3f}",
                    "-protocol_whitelist", "file,pipe", "-i", meta["video"], "-an", "-dn", "-sn", "-map", "0:v:0", "-vf", f"crop={w2}:{h2}:{int(x0)}:{int(y0)},scale=-2:{height}",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(tmp)], check=True)
    try:
        tmp.replace(out)
    except PermissionError:          # a parallel request finished the same clip first (Windows)
        tmp.unlink(missing_ok=True)
    return out


def mark_player(img_path, run_dir, t, before=1.2, after=0.8, height=540, at=1.15, label="you"):
    """Outline the player in a still taken `at` seconds into clip(run_dir, t), so it's clear who the report is about.
    Uses the same crop as clip(); does nothing if the player wasn't tracked near that moment."""
    import cv2
    run = Path(run_dir)
    meta = json.load(open(run / "detect_meta.json"))
    boxes, near = [], None
    when = t - before + at
    with open(run / "dense.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if t - before <= r["t"] <= t + after:
                boxes.append(r["box"])
                if near is None or abs(r["t"] - when) < abs(near[0] - when):
                    near = (r["t"], r["box"])
    if not boxes or near is None or abs(near[0] - when) > 0.2:
        return False
    b = np.array(boxes)
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    h = y1 - y0; pad = 0.3 * h
    W, H = meta["W"], meta["H"]
    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
    ch = int(min(H, y1 + 0.1 * h) - cy0) // 2 * 2
    im = cv2.imread(str(img_path))
    if im is None or ch <= 0:
        return False
    sc = im.shape[0] / ch
    px0, py0, px1, py1 = near[1]
    m = 0.06 * (py1 - py0)
    r0 = (int((px0 - m - cx0) * sc), int((py0 - m - cy0) * sc)); r1 = (int((px1 + m - cx0) * sc), int((py1 + m - cy0) * sc))
    r0 = (max(2, r0[0]), max(2, r0[1])); r1 = (min(im.shape[1] - 3, r1[0]), min(im.shape[0] - 3, r1[1]))
    orange = (26, 122, 255)
    cv2.rectangle(im, r0, r1, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.rectangle(im, r0, r1, orange, 3, cv2.LINE_AA)
    label = "".join(ch for ch in str(label or "you") if 32 < ord(ch) < 127)[:12] or "you"   # OpenCV draws ASCII only
    fs = max(0.5, im.shape[0] / 900)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
    lx, ly = r0[0], max(th + 8, r0[1])
    cv2.rectangle(im, (lx, ly - th - 8), (lx + tw + 10, ly), orange, -1)
    cv2.putText(im, label, (lx + 5, ly - 5), cv2.FONT_HERSHEY_SIMPLEX, fs, (2, 12, 26), 2, cv2.LINE_AA)
    cv2.imwrite(str(img_path), im, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return True


def _iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def _others_boxes(run, t0, t1, player_tids):
    """Boxes of everyone except the player, from the 4 fps detections, by sampled time. The player is recognised by
    track id AND by the followed box at that time (player.jsonl), so an unconfirmed track id never blurs the player."""
    mine = {}
    with open(run / "player.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if t0 - 0.3 <= r["t"] <= t1 + 0.3:
                mine[r["t"]] = r["box"]
    out = {}
    with open(run / "detections.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if not (t0 - 0.3 <= r["t"] <= t1 + 0.3) or r["tid"] in player_tids:
                continue
            if r["t"] in mine and _iou(r["box"], mine[r["t"]]) > 0.4:
                continue
            out.setdefault(r["t"], []).append(r["box"])
    return out


def clip_blurred(run_dir, t, player_tids=None, before=1.2, after=0.8, height=540):
    """Same clip with EVERYTHING except the player pixelated (for anything shown to someone other than the player).
    The player's box comes from the 30 fps dense pose track; frames without a tracked player are pixelated whole.
    This keeps bystanders (children in club footage) private even when the detector missed them or the tracker
    swapped identities. player_tids is unused (kept for callers)."""
    import cv2, os, uuid
    run = Path(run_dir)
    out = run / "clips" / f"c_{t:.2f}_b.mp4"
    if out.exists():
        return out
    src = clip(run_dir, t, before, after, height)
    meta = json.load(open(run / "detect_meta.json"))
    track = []
    with open(run / "dense.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if t - before - 0.2 <= r["t"] <= t + after + 0.2:
                track.append((r["t"], r["box"]))
    if not track:
        raise ValueError("player not tracked at this time")
    tt = np.array([x[0] for x in track]); bb = np.array([x[1] for x in track])
    win = bb[(tt >= t - before) & (tt <= t + after)]
    if not len(win):
        win = bb
    x0, y0, x1, y1 = win[:, 0].min(), win[:, 1].min(), win[:, 2].max(), win[:, 3].max()
    h = y1 - y0; pad = 0.3 * h
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    y1c = min(meta["H"], y1 + 0.1 * h)
    sc = height / (int(y1c - y0) // 2 * 2)   # clip() crops to an even height, then scales to `height`
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 60
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); hh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tmp = out.with_name(f"{out.stem}.{uuid.uuid4().hex[:8]}.tmp.mp4")   # unique: parallel requests can't clash
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{hh}",
                            "-r", f"{fps:.3f}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)], stdin=subprocess.PIPE)
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        ft = max(0, t - before) + i / fps; i += 1
        small = cv2.resize(fr, (max(1, w // 24), max(1, hh // 24)))
        masked = cv2.resize(small, (w, hh), interpolation=cv2.INTER_NEAREST)
        k = int(np.argmin(abs(tt - ft)))
        if abs(tt[k] - ft) <= 0.1:
            bx = bb[k]; bw, bh = bx[2] - bx[0], bx[3] - bx[1]
            X0 = int((bx[0] - 0.2 * bw - x0) * sc); X1 = int((bx[2] + 0.2 * bw - x0) * sc)
            Y0 = int((bx[1] - 0.1 * bh - y0) * sc); Y1 = int((bx[3] + 0.05 * bh - y0) * sc)
            X0, Y0, X1, Y1 = max(0, X0), max(0, Y0), min(w, X1), min(hh, Y1)
            if X1 > X0 and Y1 > Y0:
                masked[Y0:Y1, X0:X1] = fr[Y0:Y1, X0:X1]     # only the player stays sharp
        enc.stdin.write(masked.tobytes())
    cap.release(); enc.stdin.close()
    if enc.wait() != 0:
        tmp.unlink(missing_ok=True)
        raise subprocess.CalledProcessError(1, "ffmpeg encode")
    try:
        os.replace(tmp, out)
    except PermissionError:          # another request finished the same clip first (Windows): use that one
        tmp.unlink(missing_ok=True)
    return out


def moment(run_dir, t, before=3.0, after=3.0, height=720):
    """Any moment of the match, the whole picture (both players, the table), from t - before to t + after: for the
    owner's "watch any moment" page (app/main.py; coaches only get the stroke clips). Cached per 0.1 s and length."""
    run = Path(run_dir)
    meta = json.load(open(run / "detect_meta.json"))
    t0 = max(0.0, round(t - before, 1))
    dur = round(min(before + after, 20.0), 1)
    out = run / "clips" / f"m_{t0:.1f}_{dur:.1f}.mp4"
    if out.exists():
        return out
    out.parent.mkdir(exist_ok=True)
    import uuid
    tmp = out.with_name(f"{out.stem}.{uuid.uuid4().hex[:8]}.tmp.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}", "-protocol_whitelist", "file,pipe",
                    "-i", meta["video"], "-an", "-dn", "-sn", "-map", "0:v:0", "-vf", f"scale=-2:{min(height, int(meta['H']))}",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(tmp)], check=True)
    try:
        tmp.replace(out)
    except PermissionError:
        tmp.unlink(missing_ok=True)
    return out


STRIP_OFFSETS = (-0.6, -0.35, -0.15, 0.0, 0.2)     # seconds from contact: the swing in five frames


def strip(src, contact_in_clip, out, offsets=STRIP_OFFSETS, height=300):
    """Frame-by-frame strip of one stroke for the PDF report (a printed page can't play video): frames of the clip
    `src` at `offsets` around contact (`contact_in_clip` seconds into the clip) side by side, each labelled with its
    time, the contact frame outlined in orange. Writes `out` (jpg); False if the clip has no frames."""
    import cv2
    cap = cv2.VideoCapture(str(src))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
    finally:
        cap.release()
    if not frames:
        return False
    tiles = []
    for off in offsets:
        k = min(len(frames) - 1, max(0, round((contact_in_clip + off) * fps)))
        fr = frames[k]
        im = cv2.resize(fr, (max(1, round(fr.shape[1] * height / fr.shape[0])), height), interpolation=cv2.INTER_AREA)
        label = "contact" if off == 0 else f"{off:+.2f} s"
        fs = height / 520
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        cv2.rectangle(im, (0, height - th - 12), (tw + 12, height), (26, 122, 255) if off == 0 else (40, 26, 14), -1)
        cv2.putText(im, label, (6, height - 7), cv2.FONT_HERSHEY_SIMPLEX, fs,
                    (2, 12, 26) if off == 0 else (255, 255, 255), 1, cv2.LINE_AA)
        if off == 0:
            cv2.rectangle(im, (1, 1), (im.shape[1] - 2, height - 2), (26, 122, 255), 4)
        tiles.append(im)
        tiles.append(np.full((height, 4, 3), 255, np.uint8))
    cv2.imwrite(str(out), np.hstack(tiles[:-1]), [cv2.IMWRITE_JPEG_QUALITY, 86])
    return True


if __name__ == "__main__":
    a = sys.argv[1:]
    print(clip(a[0], float(a[1])))
