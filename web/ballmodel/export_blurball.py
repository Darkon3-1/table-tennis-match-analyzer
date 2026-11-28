"""Export the BlurBall / WASB table tennis ball detectors (third_party/blurball, MIT) to ONNX, once, at development time.

python ballmodel/export_blurball.py [--which blurball,wasb]

Weights: third_party/blurball/pretrained_weights/<blurball_best | wasb_midpoint_best> (from the BlurBall authors'
release, mirrored on GitHub by alissonSCA/blurball). Loaded with torch.load(weights_only=True): plain tensors only.
Writes models/blurball/<name>.onnx: input "frames" (1, 9, H, W) = 3 RGB frames [t-1, t, t+1], ImageNet-normalised,
H and W multiples of 32 (trained at 288 x 512); output "heatmaps" (1, 3, H, W) logits, one per input frame.
Checks the ONNX output against PyTorch on random input.
"""
import argparse, sys
from pathlib import Path

import numpy as np
import torch
import yaml

WEB = Path(__file__).resolve().parents[1]
BB = WEB / "third_party" / "blurball"
sys.path.insert(0, str(BB / "src"))
from models.blurball import BlurBall  # noqa: E402
from models.hrnet import HRNet  # noqa: E402

MODELS = {"blurball": (BlurBall, "blurball.yaml", "blurball_best"),
          "wasb": (HRNet, "wasb.yaml", "wasb_midpoint_best")}


class Cfg(dict):
    """The model code reads its config both as cfg["x"] and cfg.x (it was written for Hydra/OmegaConf)."""
    def __init__(self, d):
        super().__init__({k: Cfg(v) if isinstance(v, dict) else v for k, v in d.items()})

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x)[0]                   # the model returns {scale: heatmaps}; scale 0 is the full resolution


def export(name):
    cls, cfg_name, weights = MODELS[name]
    cfg = Cfg(yaml.safe_load(open(BB / "src" / "configs" / "model" / cfg_name, encoding="utf-8")))
    model = cls(cfg)
    ck = torch.load(BB / "pretrained_weights" / weights, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(ck["model_state_dict"], strict=False)
    if missing or unexpected:
        raise SystemExit(f"{name}: weights don't fit the model: missing {missing[:5]}, unexpected {unexpected[:5]}")
    net = Wrap(model).eval()
    out = WEB / "models" / "blurball" / f"{name}.onnx"
    out.parent.mkdir(parents=True, exist_ok=True)
    x = torch.randn(1, 9, 288, 512)
    torch.onnx.export(net, x, str(out), opset_version=17, input_names=["frames"], output_names=["heatmaps"],
                      dynamic_axes={"frames": {0: "n", 2: "h", 3: "w"}, "heatmaps": {0: "n", 2: "h", 3: "w"}},
                      dynamo=False)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    for shape in ((1, 9, 288, 512), (1, 9, 384, 640)):
        x = torch.randn(*shape)
        with torch.no_grad():
            ref = net(x).numpy()
        got = sess.run(None, {"frames": x.numpy()})[0]
        print(f"{name} {shape}: max |onnx - torch| = {float(np.abs(ref - got).max()):.2e}, output {got.shape}")
    print("wrote", out, f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="blurball,wasb")
    for n in ap.parse_args().which.split(","):
        export(n.strip())
