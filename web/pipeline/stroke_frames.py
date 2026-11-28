"""Pass 5: one compact frame sheet per stroke for the AI judge (backswing, pre-contact, contact, finish), and a wider
"check" sheet for the AI's stroke check (classify) that starts 0.9 s before contact.

python stroke_frames.py <run_dir> [--offsets -0.3,-0.1,0,0.25] [--height 360]
                                  [--check-offsets -0.9,-0.5,-0.2,0,0.25] [--check-height 300]

The check sheet shows what came before the swing: the ball held and tossed before a serve (the judging sheet starts
at -0.3 s, after the toss: 51 of 93 checked serves were called drives/pushes in the Nov 2026 test), and whether a
candidate under a second after the previous one starts a new forward swing or only finishes the last one. It is drawn
smaller so it costs about the same as the 4-frame sheet.

Reads strokes.json, dense.jsonl, detect_meta.json; writes <run_dir>/frames/s_<t>.jpg (native-resolution
crops around the player, labelled with the time) and <run_dir>/judge_input.json: per stroke the sheet path
and the measurements, ready to send to a model. Skips sheets that already exist.
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

import cv2
import numpy as np


def grab(video, t, box, height, W=None, H=None):
    """One frame cropped around the box (clamped to the W x H frame), or None if ffmpeg could not produce it."""
    x0, y0, x1, y1 = box
    hgt = y1 - y0; pad = 0.25 * hgt
    x0, y0 = int(max(0, x0 - pad)), int(max(0, y0 - pad)); x1, y1 = int(x1 + pad), int(y1 + 0.1 * hgt)
    if W:
        x1 = min(x1, int(W))
    if H:
        y1 = min(y1, int(H))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{max(0, t):.3f}", "-protocol_whitelist", "file,pipe", "-i", video,
           "-frames:v", "1",
           "-vf", f"crop={x1 - x0}:{y1 - y0}:{x0}:{y0},scale=-2:{height}", "-f", "image2pipe", "-vcodec", "png", "-"]
    data = subprocess.run(cmd, capture_output=True).stdout
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--offsets", default="-0.3,-0.1,0,0.25")
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--check-offsets", default="-0.9,-0.5,-0.2,0,0.25")
    ap.add_argument("--check-height", type=int, default=300)
    a = ap.parse_args()
    run = Path(a.run)
    meta = json.load(open(run / "detect_meta.json"))
    strokes = json.load(open(run / "strokes.json"))
    dense = []
    for l in (run / "dense.jsonl").open(encoding="utf-8"):
        try:
            dense.append(json.loads(l))
        except ValueError:
            continue                      # half-written line from an interrupted run
    dense = sorted((r for r in dense if "box" in r and "t" in r), key=lambda r: r["t"])
    dt = np.array([r["t"] for r in dense])
    offs = [float(x) for x in a.offsets.split(",")]
    coffs = [float(x) for x in a.check_offsets.split(",")] if a.check_offsets else []
    (run / "frames").mkdir(exist_ok=True)
    out, failed = [], 0
    # the contact frame: contact.json (contact.py: where the ball turns at the racket, else the video's typical lag),
    # else from the ball where it was seen being hit (ball_features.json, confidence >= 0.5): the stroke's own time
    # is when the wrist moves fastest, 0-3 frames before contact
    contact = {round(x["t"], 3): float(x["contact_t"]) for x in
               ((json.load(open(run / "contact.json")) if (run / "contact.json").exists() else {}).get("strokes") or [])
               if x.get("contact_t") is not None}
    have_cj = bool(contact)
    try:
        for x in ([] if have_cj else json.load(open(run / "ball_features.json"))["strokes"]):
            c = x.get("contact") or {}
            if c.get("t") is not None and (c.get("conf") or 0) >= 0.5 and abs(c["t"] - x["t"]) <= 0.15:
                contact[round(x["t"], 3)] = float(c["t"])
    except (OSError, ValueError, KeyError):
        pass
    last = float(meta.get("duration") or 1e9) - 1.5 / float(meta.get("fps") or 30)

    def sheet(path, t, offsets, height):
        """The frames at t + offsets side by side, cropped to the player over that window; False if a frame failed."""
        if path.exists():
            return True
        # one crop box for the whole sheet: union of the player's boxes over the window
        win = [dense[j]["box"] for j in np.where((dt >= t + min(offsets) - 0.05) & (dt <= t + max(offsets) + 0.05))[0]]
        if not win:
            return None
        b = np.array(win); box = [b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()]
        ims = []
        for o in offsets:
            tt = min(max(0.0, t + o), last)   # a stroke at the very end of the video: use its last frame for the finish
            im = grab(meta["video"], tt, box, height, meta.get("W"), meta.get("H"))
            if im is None:
                return False              # never cache (or send to the AI) a sheet with a black frame in it
            lab = f"{int(tt // 60)}:{tt % 60:05.2f} ({tt - t:+.2f})"
            cv2.rectangle(im, (0, 0), (len(lab) * 11 + 6, 22), (0, 0, 0), -1)
            cv2.putText(im, lab, (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            ims.append(im)
        h = max(i.shape[0] for i in ims)
        ims = [cv2.copyMakeBorder(i, 0, h - i.shape[0], 0, 4, cv2.BORDER_CONSTANT) for i in ims]
        ok, enc = cv2.imencode(".jpg", np.hstack(ims), [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return False
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(enc.tobytes())
        os.replace(tmp, path)             # a crash never leaves a truncated sheet that later runs would skip
        return True

    for s in strokes:
        t = contact.get(round(s["t"], 3), s["t"])
        path = run / "frames" / f"s_{s['t']:.2f}.jpg"
        ok = sheet(path, t, offs, a.height)
        if ok is None:
            continue
        if not ok:
            failed += 1
            continue
        rec = {"t": s["t"], "contact_t": round(t, 3), "sheet": str(path), "peak_speed": s["peak_speed"],
               "measures": s["measures"], "ready": s["ready"], "view": s.get("view")}   # the view: ends change
        if coffs:
            cpath = run / "frames" / f"c_{s['t']:.2f}.jpg"
            if sheet(cpath, t, coffs, a.check_height):
                rec["check_sheet"] = str(cpath)
        out.append(rec)
    json.dump(out, open(run / "judge_input.json", "w"), indent=1)
    print(f"{len(out)} stroke sheets ready" + (f"; {failed} skipped (frames could not be read)" if failed else ""))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
