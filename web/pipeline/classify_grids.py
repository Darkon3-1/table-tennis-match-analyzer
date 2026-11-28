"""Pass 5a: cheap classification grids: 24 candidate strokes per image, 2 small frames each.

python classify_grids.py <run_dir> [--per 24] [--height 200] [--offsets -0.12,0.12]

Reads strokes.json + dense.jsonl; writes <run_dir>/cls/grid_NN.jpg and cls/index.json
(grid -> [{"k": tile number, "t": stroke time}]). The fast AI tier labels each tile (stroke or not,
side, family) for ~75 image tokens per candidate.
"""
import argparse, json, subprocess, sys
from pathlib import Path

import cv2
import numpy as np


def grab(video, t, box, height):
    x0, y0, x1, y1 = box
    h = y1 - y0
    x0, y0, x1, y1 = int(max(0, x0 - 0.2 * h)), int(max(0, y0 - 0.15 * h)), int(x1 + 0.2 * h), int(y1 + 0.05 * h)
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{max(0, t):.3f}", "-protocol_whitelist", "file,pipe", "-i", video, "-frames:v", "1",
           "-vf", f"crop={x1 - x0}:{y1 - y0}:{x0}:{y0},scale=-2:{height}", "-f", "image2pipe", "-vcodec", "png", "-"]
    data = subprocess.run(cmd, capture_output=True).stdout
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    return im if im is not None else np.zeros((height, height // 2, 3), np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--per", type=int, default=24)
    ap.add_argument("--height", type=int, default=200); ap.add_argument("--offsets", default="-0.12,0.12")
    a = ap.parse_args()
    run = Path(a.run)
    meta = json.load(open(run / "detect_meta.json"))
    strokes = json.load(open(run / "strokes.json"))
    dense = sorted((json.loads(l) for l in (run / "dense.jsonl").open(encoding="utf-8")), key=lambda r: r["t"])
    dt = np.array([r["t"] for r in dense])
    offs = [float(x) for x in a.offsets.split(",")]
    out = run / "cls"; out.mkdir(exist_ok=True)
    index, tiles = {}, []

    def flush(gi):
        if not tiles:
            return
        W = 260
        cols = 6
        rows = -(-len(tiles) // cols)
        G = np.zeros((rows * (a.height + 22), cols * W, 3), np.uint8)
        for i, (k, t, im) in enumerate(tiles):
            r, c = divmod(i, cols)
            im = im[:, :W]
            G[r * (a.height + 22) + 22: r * (a.height + 22) + 22 + im.shape[0], c * W: c * W + im.shape[1]] = im
            cv2.putText(G, f"#{k} {int(t // 60)}:{t % 60:04.1f}", (c * W + 4, r * (a.height + 22) + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.imwrite(str(out / f"grid_{gi:02d}.jpg"), G, [cv2.IMWRITE_JPEG_QUALITY, 82])

    for k, s in enumerate(strokes, 1):
        t = s["t"]
        j = int(np.argmin(abs(dt - t)))
        box = dense[j]["box"]
        ims = [grab(meta["video"], t + o, box, a.height) for o in offs]
        tile = np.hstack([cv2.resize(im, (127, a.height)) for im in ims])
        gi = (k - 1) // a.per + 1
        index.setdefault(f"grid_{gi:02d}", []).append({"k": k, "t": t})
        tiles.append((k, t, tile))
        if len(tiles) == a.per:
            flush(gi); tiles.clear()
    flush((len(strokes) - 1) // a.per + 1)
    json.dump(index, open(out / "index.json", "w"), indent=1)
    print(f"{len(strokes)} candidates in {len(index)} grids")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
