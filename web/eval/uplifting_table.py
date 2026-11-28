"""Uplifting Table Tennis's HRNet table detector (third_party/UpliftingTableTennis, GPL-3.0) on the table set-ups
marked by eye (eval/table_truth_corners.json), scored like eval/table_check.py. Read-only; writes eval/uplifting_table.json.

python eval/uplifting_table.py [--frames 5] [--thr 0.1]

Per set-up: FRAMES frames around the marked still's time from the match video (data/matches/<id>/run), each resized
to the model's 1280 x 704 and ImageNet-normalised; 13 heatmaps (corners, centre line ends, net posts, end-line
centres); a keypoint per frame where the peak >= thr (refined by the weighted centre of the 5x5 around it); the median
over the frames where it was found. The 4 table corners (keypoints 0, 1, 4, 5) make the outline, compared with the
true outline by overlap (IoU) and by the mean distance of matched corners. A match is right when set-ups covering most
of its marked time have IoU >= 0.5 (as table_check.py).
"""
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np
import torch

WEB = Path(__file__).resolve().parents[1]
UP = WEB / "third_party" / "UpliftingTableTennis"
sys.path.insert(0, str(UP)); sys.path.insert(0, str(WEB / "pipeline")); sys.path.insert(0, str(WEB / "eval"))
from tabledetection.models.hrnet import MyHRNet  # noqa: E402
import cvcommon as cc  # noqa: E402
from table_check import poly_iou  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
CORNERS = (0, 1, 5, 4)          # close left, close right, far right, far left: a closed outline


def ordered(pts):
    """The 4 corners in order around their centre (a closed outline whatever the labels' left / right)."""
    c = np.mean(pts, axis=0)
    return sorted([tuple(map(float, q)) for q in pts], key=lambda q: np.arctan2(q[1] - c[1], q[0] - c[0]))


def load(name="hrnet"):
    ck = torch.load(UP / "_downloads" / "weights" / "inference_tabledetection" / name / "model.pt",
                    map_location="cpu", weights_only=True)
    res = tuple(ck["additional_info"]["image_resolution"])
    if name.startswith("segformerpp"):
        # SegFormer++ comes through torch.hub from KieDani/SegformerPlusPlus: loaded from the local clone in
        # third_party with pretrained=False (no code or ImageNet weights fetched; the trained weights replace them)
        from tabledetection.models.segformer_pp import Segformer_pp
        real_hub = torch.hub.load
        local = str(WEB / "third_party" / "SegformerPlusPlus")
        torch.hub.load = lambda repo, entry, **kw: real_hub(local, entry, source="local", **{**kw, "pretrained": False})
        try:
            m = Segformer_pp(model_size=name.split("_")[1], pretraining=False)
        finally:
            torch.hub.load = real_hub
        m.load_state_dict(ck["model_state_dict"]); m.eval()
        return m, res
    real_load = torch.load            # MyHRNet loads an ImageNet start checkpoint first; the trained weights replace
    torch.load = lambda *a, **k: {}   # all of it, so that load is skipped (no extra pickle read)
    try:
        m = MyHRNet(resolution=res, pretraining=False)
    finally:
        torch.load = real_load
    m.load_state_dict(ck["model_state_dict"]); m.eval()
    return m, res


def keypoints(model, res, frame, thr):
    W, H = res
    im = cv2.cvtColor(cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    x = torch.from_numpy(((im - MEAN) / STD).transpose(2, 0, 1)[None].copy())
    with torch.no_grad():
        hm = model(x)[0].numpy()                          # (13, h, w): w x h may be below the input size
    W, H = hm.shape[2], hm.shape[1]
    fh, fw = frame.shape[:2]
    out = []
    for c in range(hm.shape[0]):
        h = hm[c]; k = int(np.argmax(h)); y, xx = divmod(k, h.shape[1]); peak = float(h[y, xx])
        if peak < thr:
            out.append(None); continue
        y0, y1, x0, x1 = max(0, y - 2), min(h.shape[0], y + 3), max(0, xx - 2), min(h.shape[1], xx + 3)
        w = np.clip(h[y0:y1, x0:x1], 0, None); yy, xs = np.mgrid[y0:y1, x0:x1]
        cx, cy = (float((xs * w).sum() / w.sum()), float((yy * w).sum() / w.sum())) if w.sum() > 0 else (xx, y)
        out.append((cx * fw / W, cy * fh / H, peak))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--frames", type=int, default=5); ap.add_argument("--thr", type=float, default=0.1)
    ap.add_argument("--model", default="hrnet", help="hrnet | segformerpp_b0 | segformerpp_b2")
    a = ap.parse_args()
    model, res = load(a.model)
    truth = json.loads((WEB / "eval" / "table_truth_corners.json").read_text())
    results, right, n_match = {}, 0, 0
    for mid, setups in truth.items():
        run = WEB / "data" / "matches" / mid / "run"
        if not (run / "detect_meta.json").exists():
            continue
        m = cc.meta(run)
        rows, ok_s, tot_s = [], 0.0, 0.0
        for s in setups:
            dur = s["t1"] - s["t0"]
            if not s.get("corners"):
                continue
            per = []
            for k, t in enumerate(np.linspace(s["t"] - 1.0, s["t"] + 1.0, a.frames)):
                fr = next((im for _, im in cc.frames(m["video"], t, t + 0.05, fps=None, W=m["W"], H=m["H"])), None)
                if fr is not None:
                    per.append(keypoints(model, res, fr, a.thr))
            kp = []
            for c in range(13):
                v = [p[c] for p in per if p[c] is not None]
                kp.append((float(np.median([x[0] for x in v])), float(np.median([x[1] for x in v])), len(v)) if v else None)
            corners = [kp[c] for c in CORNERS]
            if any(c is None for c in corners):
                iou, dist = 0.0, None
            else:
                pred = ordered([(c[0], c[1]) for c in corners])   # the model's left/right depend on the view
                iou = poly_iou(pred, ordered(s["corners"]), m["W"], m["H"])
                tc = np.array(s["corners"], float); pc = np.array(pred, float)
                dist = float(np.mean([np.min(np.hypot(*(tc - p).T)) for p in pc]))
            rows.append({"t": s["t"], "iou": round(iou, 3), "corner_px": None if dist is None else round(dist, 1),
                         "outline": None if any(c is None for c in corners) else ordered([(c[0], c[1]) for c in corners]),
                         "found": sum(1 for c in kp if c), "net_top": [kp[9], kp[10]]})
            tot_s += dur; ok_s += dur if iou >= 0.5 else 0
        good = tot_s > 0 and ok_s / tot_s > 0.5
        right += good; n_match += 1
        results[mid] = {"right": good, "setups": rows}
        print(f"match {mid}: {'RIGHT' if good else 'wrong'}  " + "  ".join(f"t={r['t']:.0f} IoU {r['iou']:.2f} "
              f"({r['corner_px']} px, {r['found']}/13 kp)" for r in rows), flush=True)
    print(f"UPLIFTING {a.model}: {right}/{n_match} matches right")
    (WEB / "eval" / f"uplifting_table_{a.model}.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
