"""Model loading with GPU acceleration where available.

Ultralytics only picks CUDA/CoreML for ONNX models; on Windows with an AMD GPU we want DirectML. load() returns a
YOLO model; for an .onnx file every ONNX Runtime session it creates is given DirectML first (falls back to CPU).
On a CUDA machine (e.g. the GTX 1050 worker) use the .pt model with device=0 instead.
"""
import os

os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_OFFLINE", "true")

import onnxruntime as ort
from ultralytics import YOLO

_orig = ort.InferenceSession


class _DmlSession(_orig):
    def __init__(self, path, sess_options=None, providers=None, **kw):
        avail = ort.get_available_providers()
        if "DmlExecutionProvider" in avail:
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
            if sess_options is not None:
                sess_options.enable_mem_pattern = False   # required by DirectML
        super().__init__(path, sess_options, providers=providers, **kw)


def load(path):
    if str(path).endswith(".onnx"):
        ort.InferenceSession = _DmlSession
    return YOLO(str(path), task="pose")


def provider_of(model):
    try:
        return model.predictor.model.backend.session.get_providers()[0]
    except Exception:
        try:
            return model.predictor.model.session.get_providers()[0]
        except Exception:
            return "unknown"
